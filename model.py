import math

import torch
import torch.nn.functional as F
import torchaudio
import transformers
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint
from transformers.models.encodec import modeling_encodec


class Codec(nn.Module):
    def __init__(self, config):
        super().__init__()
        codec = transformers.EncodecModel.from_pretrained(config.codec)
        self.encoder, self.decoder = codec.encoder, codec.decoder
        for module in list(self.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight")
        self.train().requires_grad_(False)

    def layer(self, module, x, state):
        if isinstance(module, modeling_encodec.EncodecConv1d):
            conv = module.conv
            pad = (conv.kernel_size[0] - 1) * conv.dilation[0] + 1 - conv.stride[0]
            if pad:
                previous = state.get(module)
                x = torch.cat(
                    [
                        (
                            x.new_zeros(*x.shape[:2], pad)
                            if previous is None
                            else previous
                        ),
                        x,
                    ],
                    -1,
                )
                state[module] = x[..., x.shape[-1] - pad :]
            return conv(x)
        if isinstance(module, modeling_encodec.EncodecConvTranspose1d):
            length = x.shape[-1] * module.conv.stride[0]
            y = module.conv(x)
            if module in state:
                tail = state[module]
                y = torch.cat(
                    [y[..., : tail.shape[-1]] + tail, y[..., tail.shape[-1] :]], -1
                )
            state[module] = y[..., length:] - module.conv.bias[:, None]
            return y[..., :length]
        if isinstance(module, modeling_encodec.EncodecLSTM):
            x = x.permute(2, 0, 1)
            y, state[module] = module.lstm(x, state.get(module))
            return (y + x).permute(1, 2, 0)
        if isinstance(module, modeling_encodec.EncodecResnetBlock):
            y = x
            for inner in module.block:
                y = self.layer(inner, y, state)
            return self.layer(module.shortcut, x, state) + y
        return module(x)

    def run(self, layers, x, state):
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            for module in layers:
                x = self.layer(module, x, state)
            return x

    @torch.no_grad()
    def encode(self, audio, state):
        return self.run(self.encoder.layers, audio[:, None], state).transpose(1, 2)

    def decode(self, latents, state, decoder=None):
        return self.run(
            (self.decoder if decoder is None else decoder).layers,
            latents.transpose(1, 2),
            state,
        )[:, 0]


class Pitch(nn.Module):
    features = 3

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.shortest = round(config.sample_rate / config.pitch_range[1])
        self.longest = round(config.sample_rate / config.pitch_range[0])
        self.span = config.pitch_window - self.longest
        self.size = 1 << (config.pitch_window + self.span - 1).bit_length()

    def curves(self, audio, tail=None):
        keep = self.config.pitch_window - self.config.hop
        x = torch.cat(
            [audio.new_zeros(audio.shape[0], keep) if tail is None else tail, audio],
            -1,
        )
        frames = x.unfold(-1, self.config.pitch_window, self.config.hop)
        cross = torch.fft.irfft(
            torch.fft.rfft(frames[..., : self.span], self.size).conj()
            * torch.fft.rfft(frames, self.size),
            self.size,
        )[..., : self.longest + 1]
        power = F.pad(frames.square().cumsum(-1), (1, 0))
        energy = (
            power[..., self.span : self.span + self.longest + 1]
            - power[..., : self.longest + 1]
        )
        difference = (energy[..., :1] + energy - 2 * cross).clamp(min=0)[..., 1:]
        normalized = (
            difference
            * torch.arange(1, self.longest + 1, device=x.device)
            / difference.cumsum(-1).clamp(min=1e-9)
        )
        return normalized[..., self.shortest - 2 :], energy[..., 0], x[:, -keep:]

    @torch.no_grad()
    def forward(self, audio, state):
        config = self.config
        with torch.autocast(audio.device.type, enabled=False):
            audio = audio.float()
            window, energy, state["tail"] = self.curves(audio, state.get("tail"))
            inner = window[..., 1:-1]
            dips = (
                (inner <= window[..., :-2])
                & (inner <= window[..., 2:])
                & (inner < config.pitch_threshold)
            )
            index = torch.where(dips.any(-1), dips.float().argmax(-1), inner.argmin(-1))
            y0, y1, y2 = (
                window.gather(-1, (index + k)[..., None])[..., 0] for k in range(3)
            )
            offset = ((y0 - y2) / (2 * (y0 - 2 * y1 + y2)).clamp(min=1e-9)).clamp(-1, 1)
            octave = torch.log2(
                config.sample_rate / (self.shortest + index + offset).clamp(min=1)
            )
            loud = 10 * torch.log10(energy / self.span + 1e-12) > config.pitch_floor_db
            voiced = ((y1 < config.voicing_threshold) & loud).float()
            total = state.get("sum", audio.new_zeros(audio.shape[0], 1)) + (
                octave * voiced
            ).cumsum(-1)
            count = state.get("count", audio.new_zeros(audio.shape[0], 1)) + (
                voiced.cumsum(-1)
            )
            state["sum"], state["count"] = total[:, -1:], count[:, -1:]
            mean = (
                total + config.pitch_prior_frames * math.log2(config.pitch_prior)
            ) / (count + config.pitch_prior_frames)
            return torch.stack(
                [(octave - mean) * voiced, (1 - y1).clamp(0, 1) * loud, voiced], -1
            )


def rope_tables(positions, dim):
    angles = positions.double()[:, None] / 10000 ** (
        torch.arange(0, dim, 2, device=positions.device).double() / dim
    )
    angles = torch.cat([angles, angles], -1)
    return angles.cos().float(), angles.sin().float()


def rope(x, tables):
    half = x.shape[-1] // 2
    return x * tables[0].to(x.dtype) + torch.cat(
        [-x[..., half:], x[..., :half]], -1
    ) * tables[1].to(x.dtype)


class Block(nn.Module):
    def __init__(self, d, heads, ratio):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = [
            nn.LayerNorm(d, elementwise_affine=False, eps=1e-6) for _ in range(2)
        ]
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.fc1, self.fc2 = nn.Linear(d, d * ratio), nn.Linear(d * ratio, d)
        self.ada = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, condition, tables, mask, cache, slots):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(condition)[
            :, None
        ].chunk(6, -1)
        q, k, v = (
            self.qkv(self.norm1(x) * (1 + scale1) + shift1)
            .unflatten(-1, (3, self.heads, -1))
            .permute(2, 0, 3, 1, 4)
        )
        q, k = rope(q, tables), rope(k, tables)
        if cache is not None:
            if "k" not in cache:
                cache["k"], cache["v"] = (
                    k.new_zeros(*k.shape[:2], mask.shape[-1], k.shape[-1])
                    for _ in range(2)
                )
            cache["k"].index_copy_(2, slots, k)
            cache["v"].index_copy_(2, slots, v)
            k, v = cache["k"], cache["v"]
        x = x + gate1 * self.proj(
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            .transpose(1, 2)
            .flatten(2)
        )
        return x + gate2 * self.fc2(
            F.gelu(self.fc1(self.norm2(x) * (1 + scale2) + shift2))
        )


class VoiceConverter(nn.Module):
    def __init__(self, config, speakers):
        super().__init__()
        self.config, self.null = config, speakers
        for name, value in (
            ("source_mean", 0.0),
            ("source_std", 1.0),
            ("target_mean", 0.0),
            ("target_std", 1.0),
            ("silence", 0.0),
        ):
            self.register_buffer(name, torch.full((config.latent_dim,), value))
        self.prenet = nn.ModuleList(
            [
                nn.Linear(config.latent_dim, config.feedback_dim),
                nn.Linear(config.feedback_dim, config.feedback_dim),
            ]
        )
        self.inp = nn.Linear(
            config.latent_dim + Pitch.features + config.feedback_dim, config.d_model
        )
        self.speakers = nn.Embedding(speakers + 1, config.speaker_dim)
        self.cond = nn.Sequential(
            nn.Linear(config.speaker_dim, config.d_model),
            nn.SiLU(),
            nn.Linear(config.d_model, config.d_model),
        )
        self.blocks = nn.ModuleList(
            [
                Block(config.d_model, config.heads, config.mlp_ratio)
                for _ in range(config.layers)
            ]
        )
        self.final_norm = nn.LayerNorm(
            config.d_model, elementwise_affine=False, eps=1e-6
        )
        self.final_ada = nn.Linear(config.d_model, 2 * config.d_model)
        self.out = nn.Linear(config.d_model, config.latent_dim)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)
        self.decoder = (
            transformers.EncodecModel.from_pretrained(config.codec).decoder.train()
            if config.train_decoder
            else None
        )

    def normalize(self, latents):
        return (latents - self.target_mean) / self.target_std

    def denormalize(self, latents):
        return latents * self.target_std + self.target_mean

    def bottleneck(self, feedback):
        x = self.normalize(feedback)
        for layer in self.prenet:
            x = F.dropout(
                F.relu(layer(x)),
                self.config.feedback_dropout,
                self.training and torch.is_grad_enabled(),
            )
        return x

    def run(self, source, feedback, speaker, positions, mask, caches, slots=None):
        latents, pitch = source.split([self.config.latent_dim, Pitch.features], -1)
        x = self.inp(
            torch.cat(
                [
                    (latents - self.source_mean) / self.source_std,
                    pitch,
                    self.bottleneck(feedback),
                ],
                -1,
            )
        )
        condition = F.silu(self.cond(self.speakers(speaker)))
        tables = rope_tables(positions, self.config.d_model // self.config.heads)
        for block, cache in zip(self.blocks, caches or [None] * len(self.blocks)):
            x = (
                checkpoint(
                    block, x, condition, tables, mask, cache, slots, use_reentrant=False
                )
                if self.config.activation_checkpointing and torch.is_grad_enabled()
                else block(x, condition, tables, mask, cache, slots)
            )
        shift, scale = self.final_ada(condition)[:, None].chunk(2, -1)
        return self.out(self.final_norm(x) * (1 + scale) + shift)

    def forward(self, source, feedback, speaker, valid=None):
        positions = torch.arange(source.shape[1], device=source.device)
        index = positions // self.config.chunk
        mask = (index[None] <= index[:, None])[None, None]
        if valid is not None:
            mask = mask & valid[:, None, None, :]
        return self.run(source, feedback, speaker, positions, mask, None)

    @torch.no_grad()
    def step(self, source, feedback, speaker, caches, start):
        positions = start + torch.arange(source.shape[1], device=source.device)
        window = torch.arange(self.config.crop_frames, device=source.device)
        return self.run(
            source,
            feedback,
            speaker,
            positions,
            (window <= positions[-1])[None, None, None],
            caches,
            positions % self.config.crop_frames,
        )


def magnitude(audio, size, window):
    return (
        torch.view_as_real(
            torch.stft(audio, size, size // 4, window=window, return_complex=True)
        )
        .pow(2)
        .sum(-1)
        .add(1e-9)
        .sqrt()
        .transpose(1, 2)
    )


class MelLoss(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.sizes = config.mel_sizes
        for size in self.sizes:
            self.register_buffer(
                f"window_{size}", torch.hann_window(size), persistent=False
            )
            self.register_buffer(
                f"bank_{size}",
                torchaudio.functional.melscale_fbanks(
                    size // 2 + 1,
                    0.0,
                    config.sample_rate / 2,
                    size // 8,
                    config.sample_rate,
                ),
                persistent=False,
            )

    def spectrum(self, audio, size):
        return torch.log(
            magnitude(audio, size, getattr(self, f"window_{size}"))
            @ getattr(self, f"bank_{size}")
            + 1e-5
        )

    def forward(self, prediction, target, lengths):
        with torch.autocast(prediction.device.type, enabled=False):
            total = 0
            for size in self.sizes:
                a = self.spectrum(prediction.float(), size)
                b = self.spectrum(target.float(), size)
                mask = (
                    torch.arange(a.shape[1], device=a.device)[None] * (size // 4)
                    < lengths[:, None]
                )
                total = total + ((a - b).abs().mean(-1) * mask).sum() / mask.sum()
            return total / len(self.sizes)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 512, 512, 512)
        self.layers = nn.ModuleList(
            [
                nn.utils.parametrizations.weight_norm(
                    nn.Conv2d(a, b, (5, 1), (3, 1) if i < 4 else 1, padding=(2, 0))
                )
                for i, (a, b) in enumerate(zip(channels, channels[1:]))
            ]
        )
        self.out = nn.utils.parametrizations.weight_norm(
            nn.Conv2d(channels[-1], 1, (3, 1), padding=(1, 0))
        )

    def forward(self, audio):
        x = F.pad(audio[:, None], (0, -audio.shape[-1] % self.period), mode="reflect")
        x, features = x.unflatten(-1, (-1, self.period)), []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.out(x)
        return x.flatten(1), features + [x]


class ResolutionDiscriminator(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.size = size
        self.register_buffer("window", torch.hann_window(size), persistent=False)
        self.layers = nn.ModuleList(
            [
                nn.utils.parametrizations.weight_norm(conv)
                for conv in [nn.Conv2d(1, 32, (3, 9), padding=(1, 4))]
                + [nn.Conv2d(32, 32, (3, 9), (1, 2), padding=(1, 4)) for _ in range(3)]
                + [nn.Conv2d(32, 32, (3, 3), padding=(1, 1))]
            ]
        )
        self.out = nn.utils.parametrizations.weight_norm(
            nn.Conv2d(32, 1, (3, 3), padding=(1, 1))
        )

    def forward(self, audio):
        with torch.autocast(audio.device.type, enabled=False):
            x = magnitude(audio.float(), self.size, self.window)[:, None]
        features = []
        for layer in self.layers:
            x = F.leaky_relu(layer(x), 0.1)
            features.append(x)
        x = self.out(x)
        return x.flatten(1), features + [x]


class AudioDiscriminator(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.discriminators = nn.ModuleList(
            [PeriodDiscriminator(period) for period in config.disc_periods]
            + [ResolutionDiscriminator(size) for size in config.disc_sizes]
        )

    def forward(self, audio):
        return [discriminator(audio) for discriminator in self.discriminators]


def carry(state, update):
    for key, value in update.items():
        if key not in state:
            state[key] = value
        elif isinstance(value, tuple):
            for old, new in zip(state[key], value):
                old.copy_(new)
        else:
            state[key].copy_(value)


class Stream:
    def __init__(self, codec, model, speaker):
        self.codec, self.model, self.tracker = codec, model, Pitch(model.config)
        device = model.silence.device
        self.precision = dict(
            device_type=device.type,
            dtype=torch.get_autocast_dtype(device.type),
            enabled=torch.is_autocast_enabled(device.type),
            cache_enabled=False,
        )
        self.speaker = torch.tensor([speaker], device=device)
        self.position = torch.zeros((), dtype=torch.long, device=device)
        self.input = torch.zeros(
            1, model.config.chunk * model.config.hop, device=device
        )
        self.emitted = model.silence.expand(1, model.config.chunk, -1).clone()
        self.encoder, self.decoder, self.pitch = {}, {}, {}
        self.caches = [{} for _ in model.blocks]
        self.graph = None
        if device.type == "cuda":
            side = torch.cuda.Stream(device)
            side.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(side):
                for _ in range(3):
                    self.advance()
            torch.cuda.current_stream(device).wait_stream(side)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, capture_error_mode="thread_local"):
                self.output = self.advance()
            for state in (self.encoder, self.decoder, self.pitch, *self.caches):
                for value in state.values():
                    for tensor in value if isinstance(value, tuple) else (value,):
                        tensor.zero_()
            self.position.zero_()
            self.emitted.copy_(model.silence)
        self.start = self.render(self.emitted)

    @torch.no_grad()
    def render(self, latents):
        state = dict(self.decoder)
        audio = self.codec.decode(latents, state, self.model.decoder)[0]
        carry(self.decoder, state)
        return audio

    @torch.no_grad()
    def advance(self):
        encoder, pitch = dict(self.encoder), dict(self.pitch)
        with torch.autocast(**self.precision):
            source = torch.cat(
                [
                    self.codec.encode(self.input, encoder),
                    self.tracker(self.input, pitch),
                ],
                -1,
            )
            carry(self.encoder, encoder)
            carry(self.pitch, pitch)
            self.emitted.copy_(
                self.model.denormalize(
                    self.model.step(
                        source, self.emitted, self.speaker, self.caches, self.position
                    ).float()
                )
            )
        self.position += source.shape[1]
        return self.render(self.emitted)

    @torch.no_grad()
    def __call__(self, audio):
        self.input.copy_(audio)
        if self.graph is None:
            return self.advance()
        self.graph.replay()
        return self.output.clone()
