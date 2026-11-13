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
from model import (
    AudioDiscriminator,
    Codec,
    ContentLoss,
    MelLoss,
    Pitch,
    Stream,
    VoiceConverter,
    free_phase,
    oscillate,
    settle,
)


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
        self.content = (
            ContentLoss(config).to(self.device) if config.content_weight else None
        )
        self.pitch = Pitch(config)
        self.seam_window = torch.hann_window(config.seam_size, device=self.device)
        self.flutter_window = torch.hann_window(config.flutter_size, device=self.device)
        self.batches = PairStream(config, "train", rank, world).batches(
            config.batch_size
        )
        model = VoiceConverter(config, len(self.speakers)).to(self.device)
        discriminator = AudioDiscriminator(config).to(self.device)
        decoder = [] if model.decoder is None else list(model.decoder.parameters())
        contour = [] if model.contour is None else list(model.contour.parameters())
        self.optimizer = torch.optim.AdamW(
            [
                dict(
                    name="converter",
                    params=[
                        p
                        for p in model.parameters()
                        if all(p is not q for q in decoder + contour)
                    ],
                )
            ]
            + (
                [dict(name="decoder", params=decoder, weight_decay=0.0)]
                if decoder
                else []
            )
            + ([dict(name="contour", params=contour)] if contour else []),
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
            if config.decoder_init:
                model.decoder.load_state_dict(load_file(config.decoder_init))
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
            self.renditions = PairStream(config, "val").fixed_batches(
                config.batch_size, config.val_batches, True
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

    def encode(self, audio):
        return torch.cat(
            [self.codec.encode(a, {}) for a in audio.split(self.config.codec_batch)]
        )

    def extract(self, batch, model=None):
        source, target = self.encode(
            torch.cat([batch["source"], batch["target"]]).to(
                self.device, non_blocking=True
            )
        ).chunk(2)
        source = torch.cat(
            [source, self.pitch(batch["source"].to(self.device), {})], -1
        )
        if self.config.clock:
            source = torch.cat([source, self.clock(batch, source, model)], -1)
        return (
            source,
            target,
            torch.arange(source.shape[1], device=self.device)[None]
            < (batch["samples"].to(self.device) // self.config.hop)[:, None],
        )

    def lock(self, audio, octave):
        config = self.config
        half = round(1.5 * config.sample_rate / config.pitch_range[0])
        before = self.skip * config.hop
        after = max(0, self.lead) * config.hop + config.pitch_hop
        first = (self.lead + self.skip) * (config.hop // config.pitch_hop)
        windows = F.pad(audio, (half + before, half + after)).unfold(
            -1, 2 * half + 1, config.pitch_hop
        )[:, first : first + octave.shape[1]]
        f0 = 2 ** octave[..., None]
        offsets = torch.arange(-half, half + 1, device=audio.device)
        span = 1.5 * config.sample_rate / f0
        weighted = (
            windows
            * torch.cos(0.5 * math.pi * offsets / span).square()
            * (offsets.abs() < span)
        )
        angle = 2 * math.pi * f0 * offsets / config.sample_rate
        return (
            torch.atan2(
                -(weighted * angle.sin()).sum(-1), (weighted * angle.cos()).sum(-1)
            )
            / (2 * math.pi)
            % 1
        )

    @torch.no_grad()
    def cues(self, batch):
        config = self.config
        audio = batch["target"].to(self.device).float()
        octave, _, voiced, _ = self.pitch.track(audio, {})
        ahead = (
            torch.arange(octave.shape[1], device=self.device)
            + self.lead * (config.hop // config.pitch_hop)
            + 1
        ).clamp(0, octave.shape[1] - 1)
        shifted = voiced[:, ahead]
        if self.lead < 0:
            voiced = shifted
        return (
            audio,
            torch.where(shifted > 0, octave[:, ahead], octave),
            voiced,
            torch.maximum(voiced, shifted),
        )

    @torch.no_grad()
    def clock(self, batch, source, model):
        config = self.config
        if model is None:
            audio, octave, voiced, _ = self.cues(batch)
            phase = self.lock(audio, octave)
        else:
            frames, _ = settle(
                Pitch.frames(
                    source[
                        ..., config.latent_dim : config.latent_dim + Pitch.width(config)
                    ]
                ),
                source.new_zeros(source.shape[0], Pitch.behind(config), Pitch.features),
            )
            voiced = frames[..., 2]
            octave = (
                model.pitch_mean[batch["speaker"].to(self.device)][:, None]
                + frames[..., 0]
            )
            phase = free_phase(octave.new_zeros(octave.shape[0]), octave, config)[0]
        return self.encode(oscillate(phase, octave, F.pad(voiced, (1, 0)), config))

    @torch.no_grad()
    def melody(self, model, batch, speaker):
        _, octave, voiced, known = self.cues(batch)
        known, count = known > 0, octave.shape[1]
        index = torch.arange(count, device=self.device)
        x = torch.where(known, octave - model.pitch_mean[speaker][:, None], torch.nan)
        x = torch.where(
            known,
            F.pad(x, (2, 2), value=torch.nan).unfold(1, 5, 1).nanmedian(-1).values,
            torch.nan,
        )
        known = known & ((x - x.nanmedian(1, keepdim=True).values).abs() <= 0.75)
        x = torch.where(known, x, torch.nan)
        before = torch.where(known, index, -1).cummax(1).values
        after = torch.where(known, index, count).flip(1).cummin(1).values.flip(1)
        low = x.gather(1, before.clamp(min=0))
        high = x.gather(1, after.clamp(max=count - 1))
        bridged = low + (high - low) * (index - before) / (after - before).clamp(min=1)
        reach = self.config.contour_reach / 12
        return (
            torch.where(
                (before >= 0) & (after < count),
                bridged,
                torch.where(before >= 0, low, high),
            )
            .nan_to_num()
            .clamp(-reach, reach),
            voiced,
            known,
        )

    def intonation(self, model, batch, source, speaker, valid, free):
        config = self.config
        stack = config.hop // config.pitch_hop
        contour, voiced, known = self.melody(model, batch, speaker)
        ends = contour[:, stack - 1 :: stack]
        before = F.pad(ends[:, :-1], (1, 0))
        if torch.is_grad_enabled():
            before = before + 0.025 * torch.randn_like(before) * (
                torch.rand_like(before) < 0.5
            )
        with self.autocast():
            pitches, voicing = model.intone(source, before, speaker, valid, free)
        voicing = voicing.float().flatten(1)
        place = (12 * ends[..., None] + config.contour_reach) / config.contour_step
        wanted = (
            -0.5
            * (
                (torch.arange(pitches.shape[-1], device=self.device) - place)
                / config.contour_blur
            )
            ** 2
        ).softmax(-1)
        heard = known.unflatten(1, (-1, stack)).any(-1)
        frames = valid.repeat_interleave(stack, 1)
        return dict(
            contour=masked(
                -(wanted * pitches.float().log_softmax(-1)).sum(-1),
                valid * torch.where(heard, 1.0, 0.2),
            ),
            voicing=masked(
                F.binary_cross_entropy_with_logits(voicing, voiced, reduction="none"),
                frames,
            ),
            flips=masked(((voicing > 0) != (voiced > 0)).float(), frames),
        )

    @property
    def lead(self):
        return self.config.chunk - self.config.delay

    @property
    def skip(self):
        return max(0, -self.lead)

    def emitting(self, latents):
        return latents[:, self.skip : latents.shape[1] - max(0, self.lead)]

    def emitted_frames(self, latents):
        return latents[:, max(0, self.lead) : latents.shape[1] - self.skip]

    def l1(self, model, prediction, target, valid):
        return masked(
            (
                self.emitting(prediction).float()
                - model.normalize(self.emitted_frames(target))
            )
            .abs()
            .mean(-1),
            self.emitted_frames(valid),
        )

    def decoded(self, latents, decoder=None):
        return self.codec.decode(latents, {}, decoder)[
            :, self.config.decoder_warmup_frames * self.config.hop :
        ]

    def reference(self, batch, count=None):
        hop = self.config.hop
        frames = (
            batch["target"].shape[1] // hop
            - abs(self.lead)
            - self.config.decoder_warmup_frames
        )
        offset = (max(0, self.lead) + self.config.decoder_warmup_frames) * hop
        return (
            batch["target"][:count, offset : offset + frames * hop].to(self.device),
            (batch["samples"][:count].to(self.device) - offset).clamp(max=frames * hop),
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

    def passes(self, model, source, target, speaker, valid, free=None):
        c = self.config.chunk
        module = model.module if isinstance(model, DistributedDataParallel) else model

        def emitted(prediction):
            return torch.cat(
                [
                    module.silence.expand(source.shape[0], c + self.skip, -1),
                    module.denormalize(
                        prediction[:, self.skip : prediction.shape[1] - c]
                        .detach()
                        .float()
                    ),
                ],
                1,
            )

        history = torch.cat(
            [
                module.silence.expand(source.shape[0], self.config.delay, -1),
                target[:, : target.shape[1] - self.config.delay],
            ],
            1,
        )
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and self.config.latent_weight > 0
        ):
            first = feedback = model(source, history, speaker, valid, free)
        with torch.no_grad():
            for _ in range(self.config.feedback_passes):
                feedback = model(source, emitted(feedback), speaker, valid, free)
        return first, model(source, emitted(feedback), speaker, valid, free)

    @torch.no_grad()
    def rollout(self, model, source, speaker, free=None):
        c = self.config.chunk
        caches = [{} for _ in model.blocks]
        feedback = model.silence.expand(source.shape[0], c, -1)
        outputs = []
        for start in range(0, source.shape[1] - c + 1, c):
            with self.autocast():
                outputs.append(
                    model.step(
                        source[:, start : start + c],
                        feedback,
                        speaker,
                        caches,
                        start,
                        free,
                    ).float()
                )
            feedback = (
                model.silence.expand(source.shape[0], c, -1)
                if start < self.skip
                else model.denormalize(outputs[-1])
            )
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
            batch = next(self.batches)
            source, target, valid = self.extract(batch)
            m = valid[..., None].double()
            if self.config.clock:
                octave, _, voiced, _ = self.pitch.track(
                    batch["target"].to(self.device).float(), {}
                )
                for name, values in (("pitch", octave * voiced), ("voiced", voiced)):
                    sums[name] = sums[name] + torch.zeros(
                        len(self.speakers) + 1, dtype=torch.float64, device=self.device
                    ).index_add(
                        0, batch["speaker"].to(self.device), values.sum(1).double()
                    )
            for name, latents in (
                ("source", source[..., : self.config.latent_dim]),
                ("target", target),
            ) + (
                (
                    (
                        "clock",
                        source[
                            ..., self.config.latent_dim + Pitch.width(self.config) :
                        ],
                    ),
                )
                if self.config.clock
                else ()
            ):
                sums[name] = sums[name] + (latents.double() * m).sum((0, 1))
                sums[f"{name}_sq"] = sums[f"{name}_sq"] + (
                    latents.double() ** 2 * m
                ).sum((0, 1))
            sums["count"] = sums["count"] + valid.sum()
        for value in sums.values():
            dist.all_reduce(value)
        if self.config.clock:
            model.pitch_mean.copy_(
                torch.where(
                    sums["voiced"] > 0,
                    sums["pitch"] / sums["voiced"].clamp(min=1),
                    sums["pitch"].sum() / sums["voiced"].sum(),
                )
            )
        for name in ("source", "target") + (("clock",) if self.config.clock else ()):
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

    def learning_rate(self, step, steps=None):
        steps = steps or self.config.steps
        return (
            self.config.lr
            * min(1.0, (step + 1) / self.config.warmup)
            * 0.5
            * (1 + math.cos(math.pi * min(step, steps) / steps))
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
        voiced = self.pitch.track(reference, {})[2] > 0
        ends = torch.arange(1, voiced.shape[1] + 1, device=self.device)
        return masked(
            (output - target).abs().mean(-1),
            voiced & (ends[None] * self.config.pitch_hop <= lengths[:, None]),
        )

    def seams(self, audio, lengths):
        config = self.config
        with torch.autocast(self.device.type, enabled=False):
            spectrum = (
                torch.stft(
                    audio.float(),
                    config.seam_size,
                    config.seam_hop,
                    window=self.seam_window,
                    center=False,
                    return_complex=True,
                )
                .abs()
                .add(1e-3)
                .log()
            )
        energy = spectrum.detach().exp().square().sum(1)
        loud = energy > energy.amax(1, keepdim=True) * 1e-3
        flux = (spectrum[..., 1:] - spectrum[..., :-1]).abs().mean(1)
        index = torch.arange(1, spectrum.shape[-1], device=self.device)
        mask = (
            loud[:, 1:]
            & loud[:, :-1]
            & ((index * config.seam_hop + config.seam_size)[None] <= lengths[:, None])
        ).float()
        position = F.one_hot(
            index % (config.hop // config.seam_hop), config.hop // config.seam_hop
        ).float()
        profile = torch.einsum("bt,bt,tp->p", flux, mask, position) / torch.einsum(
            "bt,tp->p", mask, position
        ).clamp(min=1)
        return (profile - profile.mean()).abs().mean() / profile.mean().detach()

    def levels(self, audio, lengths):
        config = self.config
        with torch.autocast(self.device.type, enabled=False):
            spectrum = (
                torch.stft(
                    audio.float(),
                    config.flutter_size,
                    config.flutter_hop,
                    window=self.flutter_window,
                    center=False,
                    return_complex=True,
                )
                .abs()
                .add(1e-3)
                .log()
            )
        index = torch.arange(spectrum.shape[-1], device=self.device)
        mask = (
            (index * config.flutter_hop + config.flutter_size)[None] <= lengths[:, None]
        ).float()
        position = F.one_hot(
            index % (config.hop // config.flutter_hop), config.hop // config.flutter_hop
        ).float()
        return torch.einsum("bft,bt,tp->fp", spectrum, mask, position) / torch.einsum(
            "bt,tp->p", mask, position
        ).clamp(min=1)

    def flutter(self, audio, reference, lengths):
        difference = self.levels(audio, lengths) - self.levels(reference, lengths)
        return (difference - difference.mean(-1, keepdim=True)).abs().mean()

    def innovation(self, audio, lengths):
        config = self.config
        order, block, hop = config.click_order, config.click_block, config.hop
        x = audio.float()
        blocks = x.shape[1] // block
        with torch.no_grad():
            segments = F.pad(x, (block // 2, block // 2 + block)).unfold(
                -1, 2 * block, block
            )[:, :blocks] * torch.hann_window(2 * block, device=x.device)
            r = torch.fft.irfft(
                torch.fft.rfft(segments, 4 * block).abs().square(), 4 * block
            )[..., : order + 1]
            r[..., 0] = r[..., 0] * 1.0001 + 1e-9
            lags = torch.arange(order, device=x.device)
            coefficients = torch.linalg.solve(
                r[..., (lags[:, None] - lags[None]).abs()], -r[..., 1:]
            )
        filters = torch.cat(
            [coefficients.flip(-1), coefficients.new_ones(*coefficients.shape[:2], 1)],
            -1,
        )
        history = F.pad(x, (order, 0)).unfold(-1, order + 1, 1)[:, : blocks * block]
        residual = (
            (history.unflatten(1, (blocks, block)) * filters[:, :, None])
            .sum(-1)
            .flatten(1)
        )
        frames = blocks * block // hop
        energy = residual[:, : frames * hop].unflatten(1, (frames, hop)).square()
        level = (
            x[:, : frames * hop].unflatten(1, (frames, hop)).square().mean(-1).detach()
        )
        ends = (torch.arange(1, frames + 1, device=x.device) * hop)[None]
        mask = (
            (level > level.amax(1, keepdim=True) * 1e-3)
            & (ends <= lengths[:, None])
            & (ends > order + block // 2)
        ).float()
        folded = (energy / level[..., None].clamp(min=1e-9) * mask[..., None]).sum(
            (0, 1)
        ) / mask.sum().clamp(min=1)
        return folded.unflatten(0, (config.click_bins, -1)).mean(-1)

    def clicks(self, audio, reference, lengths):
        output = self.innovation(audio, lengths)
        target = self.innovation(reference, lengths)
        return (output - target).abs().mean() / target.mean()

    def train_step(self, batch, step):
        for group in self.optimizer.param_groups:
            group["lr"] = (
                self.learning_rate(step, self.config.contour_steps)
                if group["name"] == "contour"
                else self.learning_rate(step)
                * (
                    self.config.decoder_lr
                    / self.config.lr
                    * (step >= self.config.adversarial_start)
                    if group["name"] == "decoder"
                    else 1
                )
            )
        model = self.model.module
        source, target, valid = self.extract(batch)
        speaker = batch["speaker"].to(self.device)
        speaker = torch.where(
            torch.rand(speaker.shape, device=self.device) < self.config.speaker_dropout,
            len(self.speakers),
            speaker,
        )
        free = batch["free"].to(self.device)
        with self.autocast():
            first, second = self.passes(
                self.model, source, target, speaker, valid, free
            )
        losses = dict(
            teacher=self.l1(model, first, target, valid),
            own=self.l1(model, second, target, valid),
        )
        audio = self.decoded(
            model.denormalize(
                self.emitting(second[: self.config.decoded_clips]).float()
            ),
            model.decoder,
        )
        reference, lengths = self.reference(batch, audio.shape[0])
        losses["mel"] = self.mel(audio, reference, lengths)
        loss = self.config.mel_weight * losses["mel"]
        if self.config.latent_weight:
            loss = loss + self.config.latent_weight * (
                losses["teacher"] + losses["own"]
            )
        if self.config.periodicity_weight:
            losses["periodicity"] = self.periodicity(audio, reference, lengths)
            loss = loss + self.config.periodicity_weight * losses["periodicity"]
        if self.config.seam_weight:
            losses["seams"] = self.seams(audio, lengths)
            loss = loss + self.config.seam_weight * losses["seams"]
        if self.config.click_weight:
            losses["clicks"] = self.clicks(audio, reference, lengths)
            loss = loss + self.config.click_weight * losses["clicks"]
        if self.config.flutter_weight:
            losses["flutter"] = self.flutter(audio, reference, lengths)
            loss = loss + self.config.flutter_weight * losses["flutter"]
        if self.content is not None:
            with self.autocast():
                losses["content"] = self.content(audio, reference, lengths)
            loss = loss + self.config.content_weight * losses["content"]
        if self.config.contour:
            found = self.intonation(model, batch, source, speaker, valid, free)
            losses["contour"], losses["voicing"] = found["contour"], found["voicing"]
            loss = loss + self.config.contour_weight * (
                losses["contour"] + losses["voicing"]
            )
        if self.config.adversarial_weight and step >= self.config.adversarial_start:
            n = audio.shape[0]
            real, fake = self.crop(
                lengths,
                (
                    reference
                    if self.config.real_audio
                    else self.decoded(self.emitted_frames(target[:n]))
                ),
                audio,
            )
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
            source, target, valid = self.extract(batch, model)
            speaker = batch["speaker"].to(self.device)
            free = batch["free"].to(self.device)
            with self.autocast():
                first, second = self.passes(model, source, target, speaker, valid, free)
            val["teacher"].append(self.l1(model, first, target, valid).item())
            val["own"].append(self.l1(model, second, target, valid).item())
            rollout = self.rollout(model, source, speaker, free)
            val["rollout"].append(self.l1(model, rollout, target, valid).item())
            audio = self.decoded(
                model.denormalize(self.emitting(rollout)), model.decoder
            )
            reference, lengths = self.reference(batch)
            val["mel"].append(self.mel(audio, reference, lengths).item())
            val["periodicity"].append(
                self.periodicity(audio, reference, lengths).item()
            )
            val["seams"].append(self.seams(audio, lengths).item())
            val["clicks"].append(self.clicks(audio, reference, lengths).item())
            val["flutter"].append(self.flutter(audio, reference, lengths).item())
            if self.content is not None:
                with self.autocast():
                    val["content"].append(
                        self.content(audio, reference, lengths).item()
                    )
            if self.config.contour:
                for key, value in self.intonation(
                    model, batch, source, speaker, valid, free
                ).items():
                    val[key].append(value.item())
        for batch in self.renditions:
            source, target, valid = self.extract(batch, model)
            speaker = batch["speaker"].to(self.device)
            free = batch["free"].to(self.device)
            rollout = self.rollout(model, source, speaker, free)
            val["rendition_rollout"].append(
                self.l1(model, rollout, target, valid).item()
            )
            val["rendition_mel"].append(
                self.mel(
                    self.decoded(
                        model.denormalize(self.emitting(rollout)), model.decoder
                    ),
                    *self.reference(batch),
                ).item()
            )
            if self.config.contour:
                for key, value in self.intonation(
                    model, batch, source, speaker, valid, free
                ).items():
                    val[f"rendition_{key}"].append(value.item())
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
            late = self.config.delay * self.config.hop
            audio = F.pad(audio, (0, late))
            audio = F.pad(audio, (0, -len(audio) % size))
            kinds = (
                [("", False, False)]
                + [("_free", False, True)] * bool(self.config.renditions)
                + [("_own", True, bool(self.config.renditions))]
                * bool(self.config.contour)
            )
            for speaker, (suffix, intone, free) in (
                (speaker, kind)
                for speaker in range(
                    min(self.config.sample_speakers, len(self.speakers))
                )
                for kind in kinds
            ):
                with self.autocast():
                    stream = Stream(self.codec, model, speaker, intone, free)
                outputs = [stream.start]
                for start in range(0, len(audio), size):
                    began = time.perf_counter()
                    outputs.append(stream(audio[start : start + size]))
                    if self.cuda:
                        torch.cuda.synchronize(self.device)
                    times.append(time.perf_counter() - began)
                sf.write(
                    directory
                    / f"{sample['uid']}_to_{self.speakers[speaker]}{suffix}.wav",
                    torch.cat(outputs)[late : late + len(sample["audio"])]
                    .cpu()
                    .numpy(),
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
