import torch
import torch.nn.functional as F
import torchaudio
import transformers
from torch import nn
from transformers.models.encodec import modeling_encodec


class Codec(nn.Module):
    def __init__(self, config):
        super().__init__()
        codec = transformers.EncodecModel.from_pretrained(config.codec)
        self.encoder, self.decoder = codec.encoder, codec.decoder
        self.train().requires_grad_(False)

    def layer(self, module, x, state):
        if isinstance(module, modeling_encodec.EncodecConv1d):
            pad = int(module.padding_total)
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
            return module.conv(x)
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

    def decode(self, latents, state):
        return self.run(self.decoder.layers, latents.transpose(1, 2), state)[:, 0]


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

    def forward(self, x, condition, tables, mask, cache):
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
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            cache["k"], cache["v"] = k, v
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
        self.inp = nn.Linear(2 * config.latent_dim, config.d_model)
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

    def normalize(self, latents):
        return (latents - self.target_mean) / self.target_std

    def denormalize(self, latents):
        return latents * self.target_std + self.target_mean

    def run(self, source, feedback, speaker, positions, mask, caches):
        x = self.inp(
            torch.cat(
                [
                    (source - self.source_mean) / self.source_std,
                    self.normalize(feedback),
                ],
                -1,
            )
        )
        condition = F.silu(self.cond(self.speakers(speaker)))
        tables = rope_tables(positions, self.config.d_model // self.config.heads)
        for block, cache in zip(self.blocks, caches or [None] * len(self.blocks)):
            x = block(x, condition, tables, mask, cache)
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
        prediction = self.run(
            source,
            feedback,
            speaker,
            torch.arange(start, start + source.shape[1], device=source.device),
            None,
            caches,
        )
        keep = self.config.crop_frames - self.config.chunk
        for cache in caches:
            cache["k"], cache["v"] = cache["k"][:, :, -keep:], cache["v"][:, :, -keep:]
        return prediction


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


class Stream:
    def __init__(self, codec, model, speaker):
        self.codec, self.model, self.position = codec, model, 0
        self.speaker = torch.tensor([speaker], device=model.silence.device)
        self.encoder, self.decoder = {}, {}
        self.caches = [{} for _ in model.blocks]
        self.emitted = model.silence.expand(1, model.config.chunk, -1)
        self.start = codec.decode(self.emitted, self.decoder)[0]

    @torch.no_grad()
    def __call__(self, audio):
        source = self.codec.encode(audio[None], self.encoder)
        self.emitted = self.model.denormalize(
            self.model.step(
                source, self.emitted, self.speaker, self.caches, self.position
            ).float()
        )
        self.position += source.shape[1]
        return self.codec.decode(self.emitted, self.decoder)[0]
