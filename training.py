import collections
import dataclasses
import datetime
import json
import math
import os
import time

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm

from dataset import PairStream, load_samples
from model import AudioDiscriminator, Codec, MelLoss, Pitch, Stream, VoiceConverter


def masked(values, mask):
    return (values * mask).sum() / mask.sum()


class Trainer:
    def __init__(self, config, rank, world):
        self.config, self.rank, self.world = config, rank, world
        self.cuda = torch.cuda.is_available()
        self.device = torch.device(f"cuda:{rank}" if self.cuda else "cpu")
        if self.cuda:
            torch.cuda.set_device(self.device)
        dist.init_process_group(
            "nccl" if self.cuda else "gloo",
            init_method=f"tcp://127.0.0.1:{config.port}",
            rank=rank,
            world_size=world,
            timeout=datetime.timedelta(hours=1),
        )
        torch.manual_seed(config.seed + rank)
        self.amp = (
            torch.bfloat16
            if not self.cuda or torch.cuda.get_device_capability(self.device)[0] >= 8
            else torch.float16
        )
        self.speakers = json.loads((config.data_dir / "speakers.json").read_text())
        self.codec = Codec(config).to(self.device)
        self.mel = MelLoss(config).to(self.device)
        self.pitch = Pitch(config)
        self.batches = PairStream(config, "train", rank, world).batches(
            config.batch_size
        )
        model = VoiceConverter(config, len(self.speakers)).to(self.device)
        discriminator = AudioDiscriminator(config).to(self.device)
        decoder = [] if model.decoder is None else list(model.decoder.parameters())
        self.optimizer = torch.optim.AdamW(
            [
                dict(
                    params=[
                        p
                        for p in model.parameters()
                        if all(p is not q for q in decoder)
                    ]
                )
            ]
            + ([dict(params=decoder, weight_decay=0.0)] if decoder else []),
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        self.disc_optimizer = torch.optim.AdamW(
            discriminator.parameters(), lr=config.disc_lr, betas=config.disc_betas
        )
        self.scaler = torch.amp.GradScaler(
            enabled=self.cuda and self.amp == torch.float16
        )
        self.checkpoint = config.output_dir / "checkpoint.safetensors"
        self.step, self.history, self.losses = 0, [], collections.defaultdict(list)
        tensors = load_file(self.checkpoint) if self.checkpoint.exists() else None
        if tensors is None:
            self.fit_statistics(model)
        else:
            model.load_state_dict(self.prefixed(tensors, "model."))
            discriminator.load_state_dict(self.prefixed(tensors, "discriminator."))
        self.ema = torch.optim.swa_utils.AveragedModel(
            model,
            multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(config.ema_decay),
        )
        if tensors is not None:
            self.resume(tensors)
        ids = [rank] if self.cuda else None
        self.model = DistributedDataParallel(model, device_ids=ids)
        self.discriminator = DistributedDataParallel(discriminator, device_ids=ids)
        if rank == 0:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            self.validation = PairStream(config, "val").fixed_batches(
                config.batch_size, config.val_batches
            )
            self.samples = load_samples(config)
            (config.output_dir / "samples" / "inputs").mkdir(
                parents=True, exist_ok=True
            )
            for sample in self.samples:
                sf.write(
                    config.output_dir / "samples" / "inputs" / f"{sample['uid']}.wav",
                    sample["audio"],
                    config.sample_rate,
                )

    @staticmethod
    def prefixed(tensors, prefix):
        return {k[len(prefix) :]: v for k, v in tensors.items() if k.startswith(prefix)}

    def autocast(self):
        return torch.autocast(self.device.type, dtype=self.amp, enabled=self.cuda)

    def extract(self, batch):
        source, target = torch.cat(
            [
                self.codec.encode(audio, {})
                for audio in torch.cat([batch["source"], batch["target"]])
                .to(self.device, non_blocking=True)
                .split(self.config.codec_batch)
            ]
        ).chunk(2)
        return (
            torch.cat([source, self.pitch(batch["source"].to(self.device), {})], -1),
            target,
            torch.arange(source.shape[1], device=self.device)[None]
            < (batch["samples"].to(self.device) // self.config.hop)[:, None],
        )

    def l1(self, model, prediction, target, valid):
        c = self.config.chunk
        return masked(
            (prediction[:, :-c].float() - model.normalize(target[:, c:]))
            .abs()
            .mean(-1),
            valid[:, c:],
        )

    def decoded(self, latents, decoder=None):
        return self.codec.decode(latents, {}, decoder)[
            :, self.config.decoder_warmup_frames * self.config.hop :
        ]

    def reference(self, batch, count=None):
        offset = (
            self.config.chunk + self.config.decoder_warmup_frames
        ) * self.config.hop
        return (
            batch["target"][:count, offset:].to(self.device),
            batch["samples"][:count].to(self.device) - offset,
        )

    def crop(self, lengths, *audio):
        size = self.config.disc_samples
        starts = [
            int(torch.randint(0, max(1, n - size + 1), ())) for n in lengths.tolist()
        ]
        return [
            torch.stack([a[i, start : start + size] for i, start in enumerate(starts)])
            for a in audio
        ]

    def passes(self, model, source, target, speaker, valid):
        c = self.config.chunk
        module = model.module if isinstance(model, DistributedDataParallel) else model

        def emitted(prediction):
            return torch.cat(
                [
                    module.silence.expand(source.shape[0], c, -1),
                    module.denormalize(prediction[:, :-c].detach().float()),
                ],
                1,
            )

        first = feedback = model(source, target, speaker, valid)
        with torch.no_grad():
            for _ in range(self.config.feedback_passes):
                feedback = model(source, emitted(feedback), speaker, valid)
        return first, model(source, emitted(feedback), speaker, valid)

    @torch.no_grad()
    def rollout(self, model, source, speaker):
        c = self.config.chunk
        caches = [{} for _ in model.blocks]
        feedback = model.silence.expand(source.shape[0], c, -1)
        outputs = []
        for start in range(0, source.shape[1] - c + 1, c):
            with self.autocast():
                outputs.append(
                    model.step(
                        source[:, start : start + c], feedback, speaker, caches, start
                    ).float()
                )
            feedback = model.denormalize(outputs[-1])
        return torch.cat(outputs, 1)

    @torch.no_grad()
    def fit_statistics(self, model):
        sums = collections.defaultdict(
            lambda: torch.zeros((), dtype=torch.float64, device=self.device)
        )
        for _ in tqdm(
            range(self.config.statistics_batches),
            desc="latent statistics",
            disable=self.rank != 0,
        ):
            source, target, valid = self.extract(next(self.batches))
            m = valid[..., None].double()
            for name, latents in (
                ("source", source[..., : self.config.latent_dim]),
                ("target", target),
            ):
                sums[name] = sums[name] + (latents.double() * m).sum((0, 1))
                sums[f"{name}_sq"] = sums[f"{name}_sq"] + (
                    latents.double() ** 2 * m
                ).sum((0, 1))
            sums["count"] = sums["count"] + valid.sum()
        for value in sums.values():
            dist.all_reduce(value)
        for name in ("source", "target"):
            mean = sums[name] / sums["count"]
            getattr(model, f"{name}_mean").copy_(mean)
            getattr(model, f"{name}_std").copy_(
                (sums[f"{name}_sq"] / sums["count"] - mean**2).clamp(min=1e-4).sqrt()
            )
        model.silence.copy_(
            self.codec.encode(
                torch.zeros(1, self.config.hop * 32, device=self.device), {}
            )[0, -1]
        )

    def load_optimizer(self, optimizer, tensors, prefix):
        state = optimizer.state_dict()
        state["state"] = collections.defaultdict(dict)
        for key, value in self.prefixed(tensors, prefix).items():
            index, name = key.split(".", 1)
            state["state"][int(index)][name] = value
        optimizer.load_state_dict(state)

    def resume(self, tensors):
        with safe_open(self.checkpoint, "pt") as f:
            metadata = f.metadata()
        self.ema.module.load_state_dict(self.prefixed(tensors, "ema."))
        self.ema.n_averaged.copy_(tensors["ema_n_averaged"])
        self.load_optimizer(self.optimizer, tensors, "optimizer.")
        self.load_optimizer(self.disc_optimizer, tensors, "disc_optimizer.")
        if json.loads(metadata["scaler"]):
            self.scaler.load_state_dict(json.loads(metadata["scaler"]))
        self.step, self.history = int(metadata["step"]), json.loads(metadata["history"])

    def learning_rate(self, step):
        return (
            self.config.lr
            * min(1.0, (step + 1) / self.config.warmup)
            * 0.5
            * (1 + math.cos(math.pi * step / self.config.steps))
        )

    def update(self, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(optimizer)
        for group in optimizer.param_groups:
            torch.nn.utils.clip_grad_norm_(group["params"], self.config.grad_clip)
        self.scaler.step(optimizer)

    def periodicity(self, audio, reference, lengths):
        with torch.autocast(self.device.type, enabled=False):
            output = self.pitch.curves(audio.float())[0]
            target = self.pitch.curves(reference.float())[0]
        voiced = self.pitch(reference, {})[..., 2] > 0
        ends = torch.arange(1, voiced.shape[1] + 1, device=self.device)
        return masked(
            (output - target).abs().mean(-1),
            voiced & (ends[None] * self.config.hop <= lengths[:, None]),
        )

    def train_step(self, batch, step):
        main, *decoder = self.optimizer.param_groups
        main["lr"] = self.learning_rate(step)
        for group in decoder:
            group["lr"] = (
                main["lr"]
                / self.config.lr
                * self.config.decoder_lr
                * (step >= self.config.adversarial_start)
            )
        model, c = self.model.module, self.config.chunk
        source, target, valid = self.extract(batch)
        speaker = batch["speaker"].to(self.device)
        speaker = torch.where(
            torch.rand(speaker.shape, device=self.device) < self.config.speaker_dropout,
            len(self.speakers),
            speaker,
        )
        with self.autocast():
            first, second = self.passes(self.model, source, target, speaker, valid)
        losses = dict(
            teacher=self.l1(model, first, target, valid),
            own=self.l1(model, second, target, valid),
        )
        audio = self.decoded(
            model.denormalize(second[: self.config.decoded_clips, :-c].float()),
            model.decoder,
        )
        reference, lengths = self.reference(batch, audio.shape[0])
        losses["mel"] = self.mel(audio, reference, lengths)
        loss = (
            losses["teacher"] + losses["own"] + self.config.mel_weight * losses["mel"]
        )
        if self.config.periodicity_weight:
            losses["periodicity"] = self.periodicity(audio, reference, lengths)
            loss = loss + self.config.periodicity_weight * losses["periodicity"]
        if self.config.adversarial_weight and step >= self.config.adversarial_start:
            n = audio.shape[0]
            real, fake = self.crop(lengths, self.decoded(target[:n, c:]), audio)
            with self.autocast():
                scores = [
                    score.float()
                    for score, _ in self.discriminator(torch.cat([real, fake.detach()]))
                ]
            losses["discriminator"] = sum(
                ((1 - score[:n]) ** 2).mean() + (score[n:] ** 2).mean()
                for score in scores
            )
            self.update(self.disc_optimizer, losses["discriminator"])
            module = self.discriminator.module.requires_grad_(False)
            with self.autocast():
                outputs = module(torch.cat([real, fake]))
            module.requires_grad_(True)
            losses["adversarial"] = sum(
                ((1 - score[n:].float()) ** 2).mean() for score, _ in outputs
            )
            losses["features"] = sum(
                (feature[:n] - feature[n:]).float().abs().mean()
                for _, features in outputs
                for feature in features
            )
            loss = (
                loss
                + self.config.adversarial_weight * losses["adversarial"]
                + self.config.feature_weight * losses["features"]
            )
        self.update(self.optimizer, loss)
        self.scaler.update()
        self.ema.update_parameters(model)
        return {k: v.item() for k, v in losses.items()}

    def train(self):
        bar = tqdm(
            range(self.step, self.config.steps),
            initial=self.step,
            total=self.config.steps,
            desc="training",
            disable=self.rank != 0,
        )
        for step in bar:
            for key, value in self.train_step(next(self.batches), step).items():
                self.losses[key].append(value)
            bar.set_postfix(
                own=f"{self.losses['own'][-1]:.4f}",
                lr=f"{self.learning_rate(step):.2e}",
            )
            if (
                step + 1
            ) % self.config.eval_every == 0 or step + 1 == self.config.steps:
                self.step = step + 1
                if self.rank == 0:
                    self.evaluate()
                self.losses = collections.defaultdict(list)
        if self.rank == 0:
            self.export()
        dist.barrier()
        dist.destroy_process_group()

    @torch.no_grad()
    def evaluate(self):
        model = self.ema.module
        val = collections.defaultdict(list)
        for batch in self.validation:
            source, target, valid = self.extract(batch)
            speaker = batch["speaker"].to(self.device)
            with self.autocast():
                first, second = self.passes(model, source, target, speaker, valid)
            val["teacher"].append(self.l1(model, first, target, valid).item())
            val["own"].append(self.l1(model, second, target, valid).item())
            rollout = self.rollout(model, source, speaker)
            val["rollout"].append(self.l1(model, rollout, target, valid).item())
            audio = self.decoded(
                model.denormalize(rollout[:, : -self.config.chunk]), model.decoder
            )
            reference, lengths = self.reference(batch)
            val["mel"].append(self.mel(audio, reference, lengths).item())
            val["periodicity"].append(
                self.periodicity(audio, reference, lengths).item()
            )
        p50, p99 = self.write_samples(model)
        self.history.append(
            dict(
                step=self.step,
                **{f"train_{k}": float(np.mean(v)) for k, v in self.losses.items()},
                **{f"val_{k}": float(np.mean(v)) for k, v in val.items()},
                chunk_ms=1000
                * self.config.chunk
                * self.config.hop
                / self.config.sample_rate,
                step_ms_p50=1000 * p50,
                step_ms_p99=1000 * p99,
            )
        )
        tqdm.write(json.dumps(self.history[-1]))
        self.plot()
        self.save()
        if self.history[-1]["val_mel"] <= min(h["val_mel"] for h in self.history):
            self.export("best.safetensors")

    @torch.no_grad()
    def write_samples(self, model):
        directory = self.config.output_dir / "samples" / f"step_{self.step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        size = self.config.chunk * self.config.hop
        times = []
        for sample in self.samples:
            audio = torch.from_numpy(sample["audio"]).to(self.device)
            audio = F.pad(audio, (0, -len(audio) % size))
            for speaker in range(min(self.config.sample_speakers, len(self.speakers))):
                with self.autocast():
                    stream = Stream(self.codec, model, speaker)
                outputs = [stream.start]
                for start in range(0, len(audio), size):
                    began = time.perf_counter()
                    outputs.append(stream(audio[start : start + size]))
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    times.append(time.perf_counter() - began)
                sf.write(
                    directory / f"{sample['uid']}_to_{self.speakers[speaker]}.wav",
                    torch.cat(outputs)[: len(sample["audio"])].cpu().numpy(),
                    self.config.sample_rate,
                )
        return np.percentile(times, 50), np.percentile(times, 99)

    def plot(self):
        fig, ax = plt.subplots(figsize=(7, 4))
        for key in ("train_teacher", "train_own", "val_own", "val_rollout"):
            ax.plot(
                [h["step"] for h in self.history],
                [h.get(key, np.nan) for h in self.history],
                label=key,
            )
        ax.set(xlabel="step", ylabel="L1 on normalized latents", yscale="log")
        ax.legend()
        fig.savefig(self.config.output_dir / "loss.png", dpi=120, bbox_inches="tight")
        plt.close(fig)

    def save(self):
        temporary = self.checkpoint.with_suffix(".tmp")
        save_file(
            {
                k: v.detach().contiguous().cpu()
                for k, v in (
                    {f"model.{k}": v for k, v in self.model.module.state_dict().items()}
                    | {f"ema.{k}": v for k, v in self.ema.module.state_dict().items()}
                    | {
                        f"discriminator.{k}": v
                        for k, v in self.discriminator.module.state_dict().items()
                    }
                    | {"ema_n_averaged": self.ema.n_averaged}
                    | {
                        f"{prefix}.{i}.{k}": v
                        for prefix, optimizer in (
                            ("optimizer", self.optimizer),
                            ("disc_optimizer", self.disc_optimizer),
                        )
                        for i, s in optimizer.state_dict()["state"].items()
                        for k, v in s.items()
                    }
                ).items()
            },
            temporary,
            metadata=dict(
                step=str(self.step),
                history=json.dumps(self.history),
                scaler=json.dumps(self.scaler.state_dict()),
            ),
        )
        os.replace(temporary, self.checkpoint)

    def export(self, name="model.safetensors"):
        save_file(
            {
                k: v.detach().contiguous().cpu()
                for k, v in self.ema.module.state_dict().items()
            },
            self.config.output_dir / name,
            metadata=dict(
                config=json.dumps(dataclasses.asdict(self.config), default=str),
                speakers=json.dumps(self.speakers),
                step=str(self.step),
            ),
        )
