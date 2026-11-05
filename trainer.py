import collections
import dataclasses
import datetime
import json
import math
import os

import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn.parallel import DistributedDataParallel
from tqdm.auto import tqdm
from vocos import Vocos

from dataset import PairStream, load_samples, resample
from model import FeatureExtractor, VoiceConverter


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
        self.features = FeatureExtractor(config).to(self.device)
        self.batches = PairStream(config, "train", rank, world).batches(
            config.batch_size
        )
        model = VoiceConverter(config, len(self.speakers)).to(self.device)
        self.optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config.lr,
            betas=config.betas,
            weight_decay=config.weight_decay,
        )
        self.scaler = torch.amp.GradScaler(
            enabled=self.cuda and self.amp == torch.float16
        )
        self.checkpoint = config.output_dir / "checkpoint.safetensors"
        self.step, self.history, self.losses = 0, [], []
        tensors = load_file(self.checkpoint) if self.checkpoint.exists() else None
        if tensors is None:
            self.fit_statistics(model)
        else:
            model.load_state_dict(self.prefixed(tensors, "model."))
        self.ema = torch.optim.swa_utils.AveragedModel(
            model,
            multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(config.ema_decay),
        )
        if tensors is not None:
            self.resume(tensors)
        self.model = DistributedDataParallel(
            model, device_ids=[rank] if self.cuda else None
        )
        if rank == 0:
            config.output_dir.mkdir(parents=True, exist_ok=True)
            self.validation = PairStream(config, "val").fixed_batches(
                config.batch_size, config.val_batches
            )
            self.samples = load_samples(config)
            self.vocoder = Vocos.from_pretrained(config.vocoder).to(self.device).eval()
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
        with self.autocast():
            return self.features(
                {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}
            )

    def loss(self, model, prediction, target, mask):
        return (
            (prediction.float() - model.normalize(target)).abs().mean(-1) * mask
        ).sum() / mask.sum()

    @torch.no_grad()
    def fit_statistics(self, model):
        sums = collections.defaultdict(
            lambda: torch.zeros((), dtype=torch.float64, device=self.device)
        )
        for _ in tqdm(
            range(self.config.statistics_batches),
            desc="input statistics",
            disable=self.rank != 0,
        ):
            source, wavlm, target, mask = self.extract(next(self.batches))
            m = mask[..., None].double()
            sums["mel"] = sums["mel"] + (target.double() * m).sum((0, 1))
            sums["mel_sq"] = sums["mel_sq"] + (target.double() ** 2 * m).sum((0, 1))
            sums["wavlm"] = sums["wavlm"] + (wavlm.double() * m).sum((0, 1))
            sums["wavlm_sq"] = sums["wavlm_sq"] + (wavlm.double() ** 2 * m).sum((0, 1))
            sums["count"] = sums["count"] + mask.sum()
        for value in sums.values():
            dist.all_reduce(value)
        for name in ("mel", "wavlm"):
            mean = sums[name] / sums["count"]
            getattr(model, f"{name}_mean").copy_(mean)
            getattr(model, f"{name}_std").copy_(
                (sums[f"{name}_sq"] / sums["count"] - mean**2).clamp(min=1e-4).sqrt()
            )

    def resume(self, tensors):
        with safe_open(self.checkpoint, "pt") as f:
            metadata = f.metadata()
        self.ema.module.load_state_dict(self.prefixed(tensors, "ema."))
        self.ema.n_averaged.copy_(tensors["ema_n_averaged"])
        state = self.optimizer.state_dict()
        state["state"] = collections.defaultdict(dict)
        for key, value in self.prefixed(tensors, "optimizer.").items():
            index, name = key.split(".", 1)
            state["state"][int(index)][name] = value
        self.optimizer.load_state_dict(state)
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

    def train_step(self, batch, step):
        for group in self.optimizer.param_groups:
            group["lr"] = self.learning_rate(step)
        source, wavlm, target, mask = self.extract(batch)
        speaker = batch["speaker"].to(self.device)
        speaker = torch.where(
            torch.rand(speaker.shape, device=self.device) < self.config.speaker_dropout,
            len(self.speakers),
            speaker,
        )
        with self.autocast():
            prediction = self.model(source, wavlm, speaker, mask)
        loss = self.loss(self.model.module, prediction, target, mask)
        self.optimizer.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.unscale_(self.optimizer)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.grad_clip)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.ema.update_parameters(self.model.module)
        return loss.item()

    def train(self):
        bar = tqdm(
            range(self.step, self.config.steps),
            initial=self.step,
            total=self.config.steps,
            desc="training",
            disable=self.rank != 0,
        )
        for step in bar:
            self.losses.append(self.train_step(next(self.batches), step))
            bar.set_postfix(
                loss=f"{self.losses[-1]:.4f}", lr=f"{self.learning_rate(step):.2e}"
            )
            if (
                step + 1
            ) % self.config.eval_every == 0 or step + 1 == self.config.steps:
                self.step = step + 1
                if self.rank == 0:
                    self.evaluate()
                self.losses = []
        if self.rank == 0:
            self.export()
        dist.barrier()
        dist.destroy_process_group()

    @torch.no_grad()
    def evaluate(self):
        model = self.ema.module
        val = []
        for batch in self.validation:
            source, wavlm, target, mask = self.extract(batch)
            with self.autocast():
                prediction = model(
                    source, wavlm, batch["speaker"].to(self.device), mask
                )
            val.append(self.loss(model, prediction, target, mask).item())
        self.history.append(
            dict(
                step=self.step,
                train=float(np.mean(self.losses)),
                val=float(np.mean(val)),
            )
        )
        tqdm.write(json.dumps(self.history[-1]))
        self.write_samples(model)
        self.plot()
        self.save()

    @torch.no_grad()
    def write_samples(self, model):
        directory = self.config.output_dir / "samples" / f"step_{self.step:06d}"
        directory.mkdir(parents=True, exist_ok=True)
        for sample in self.samples:
            audio16 = torch.from_numpy(
                resample(
                    sample["audio"], self.config.sample_rate, self.config.wavlm_rate
                )
            ).to(self.device)
            mel = self.features.mel(
                torch.from_numpy(sample["audio"]).to(self.device)[None]
            )[0]
            with self.autocast():
                wavlm = self.features.wavlm_features(
                    audio16[None],
                    torch.tensor([len(audio16)], device=self.device),
                    mel.shape[0],
                )[0]
            for speaker in range(min(self.config.sample_speakers, len(self.speakers))):
                with self.autocast():
                    converted = model.convert(mel, wavlm, speaker)
                sf.write(
                    directory / f"{sample['uid']}_to_{self.speakers[speaker]}.wav",
                    self.vocoder.decode(converted.float().T[None])[0]
                    .float()
                    .cpu()
                    .numpy(),
                    self.config.sample_rate,
                )

    def plot(self):
        fig, ax = plt.subplots(figsize=(7, 4))
        for key in ("train", "val"):
            ax.plot(
                [h["step"] for h in self.history],
                [h[key] for h in self.history],
                label=key,
            )
        ax.set(xlabel="step", ylabel="L1 on normalized mel", yscale="log")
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
                    | {"ema_n_averaged": self.ema.n_averaged}
                    | {
                        f"optimizer.{i}.{k}": v
                        for i, s in self.optimizer.state_dict()["state"].items()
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

    def export(self):
        save_file(
            {
                k: v.detach().contiguous().cpu()
                for k, v in self.ema.module.state_dict().items()
            },
            self.config.output_dir / "model.safetensors",
            metadata=dict(
                config=json.dumps(dataclasses.asdict(self.config), default=str),
                speakers=json.dumps(self.speakers),
            ),
        )
