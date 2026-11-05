import math

import torch
import torch.nn.functional as F
import transformers
from torch import nn


def mel_filterbank(config):
    freqs = torch.linspace(0, config.sample_rate // 2, config.n_fft // 2 + 1)
    points = 700.0 * (
        10.0
        ** (
            torch.linspace(
                0.0,
                2595.0 * math.log10(1.0 + (config.sample_rate // 2) / 700.0),
                config.n_mels + 2,
            )
            / 2595.0
        )
        - 1.0
    )
    slopes = points[None] - freqs[:, None]
    widths = points[1:] - points[:-1]
    return torch.clamp(
        torch.minimum(-slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]), min=0
    )


class FeatureExtractor(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.register_buffer(
            "window", torch.hann_window(config.n_fft), persistent=False
        )
        self.register_buffer("filterbank", mel_filterbank(config), persistent=False)
        self.wavlm = transformers.WavLMModel.from_pretrained(config.wavlm)
        self.wavlm.encoder.layers = self.wavlm.encoder.layers[: config.wavlm_layer]
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    def mel(self, audio):
        with torch.autocast(audio.device.type, enabled=False):
            return torch.log(
                torch.clamp(
                    self.filterbank.T
                    @ torch.stft(
                        audio.float(),
                        self.config.n_fft,
                        self.config.hop,
                        window=self.window,
                        center=True,
                        pad_mode="reflect",
                        return_complex=True,
                    ).abs(),
                    min=1e-7,
                )
            ).transpose(1, 2)

    def wavlm_features(self, audio16, lengths16, frames):
        mask = (
            torch.arange(audio16.shape[1], device=audio16.device)[None]
            < lengths16[:, None]
        )
        count = lengths16[:, None].float()
        mean = (audio16 * mask).sum(1, keepdim=True) / count
        std = torch.sqrt(
            (((audio16 - mean) * mask) ** 2).sum(1, keepdim=True) / count + 1e-7
        )
        hidden = self.wavlm(
            (audio16 - mean) / std * mask, attention_mask=mask.long()
        ).last_hidden_state.float()
        pos = (
            (
                torch.arange(frames, device=hidden.device)
                * self.config.hop
                / self.config.sample_rate
                * self.config.wavlm_rate
                - 200
            )
            / 320
        ).clamp(0, hidden.shape[1] - 1)
        lo = pos.floor().long()
        w = (pos - lo)[None, :, None]
        return (
            hidden[:, lo] * (1 - w)
            + hidden[:, (lo + 1).clamp(max=hidden.shape[1] - 1)] * w
        )

    @torch.no_grad()
    def forward(self, batch):
        target, source = self.mel(batch["target"]), self.mel(batch["source"])
        return (
            source,
            self.wavlm_features(batch["source16"], batch["samples16"], source.shape[1]),
            target,
            torch.arange(source.shape[1], device=source.device)[None]
            < (batch["samples"] // self.config.hop + 1)[:, None],
        )


def rope_tables(length, dim, device):
    freqs = torch.arange(length, device=device).float()[:, None] / 10000 ** (
        torch.arange(0, dim, 2, device=device).float() / dim
    )
    return torch.cat([freqs, freqs], -1).cos(), torch.cat([freqs, freqs], -1).sin()


def rope(x, tables):
    half = x.shape[-1] // 2
    return x * tables[0].to(x.dtype) + torch.cat(
        [-x[..., half:], x[..., :half]], -1
    ) * tables[1].to(x.dtype)


def window_weights(start, end, length, overlap, device):
    w = torch.ones(end - start, device=device)
    ramp = torch.linspace(1e-3, 1, min(overlap, end - start), device=device)
    if start > 0:
        w[: len(ramp)] = ramp
    if end < length:
        w[-len(ramp) :] = torch.minimum(w[-len(ramp) :], ramp.flip(0))
    return w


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

    def forward(self, x, condition, tables, mask):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(condition)[
            :, None
        ].chunk(6, -1)
        q, k, v = (
            self.qkv(self.norm1(x) * (1 + scale1) + shift1)
            .unflatten(-1, (3, self.heads, -1))
            .permute(2, 0, 3, 1, 4)
        )
        x = x + gate1 * self.proj(
            F.scaled_dot_product_attention(
                rope(q, tables), rope(k, tables), v, attn_mask=mask
            )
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
        for name, dim, value in (
            ("mel_mean", config.n_mels, 0.0),
            ("mel_std", config.n_mels, 1.0),
            ("wavlm_mean", config.wavlm_dim, 0.0),
            ("wavlm_std", config.wavlm_dim, 1.0),
        ):
            self.register_buffer(name, torch.full((dim,), value))
        self.inp = nn.Linear(config.n_mels + config.wavlm_dim, config.d_model)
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
        self.out = nn.Linear(config.d_model, config.n_mels)
        nn.init.zeros_(self.final_ada.weight)
        nn.init.zeros_(self.final_ada.bias)

    def normalize(self, mel):
        return (mel - self.mel_mean) / self.mel_std

    def denormalize(self, mel):
        return mel * self.mel_std + self.mel_mean

    def forward(self, mel, wavlm, speaker, mask=None):
        x = self.inp(
            torch.cat(
                [self.normalize(mel), (wavlm - self.wavlm_mean) / self.wavlm_std], -1
            )
        )
        condition = F.silu(self.cond(self.speakers(speaker)))
        tables = rope_tables(
            x.shape[1], self.config.d_model // self.config.heads, x.device
        )
        attention = None if mask is None else mask[:, None, None, :]
        for block in self.blocks:
            x = block(x, condition, tables, attention)
        shift, scale = self.final_ada(condition)[:, None].chunk(2, -1)
        return self.out(self.final_norm(x) * (1 + scale) + shift)

    @torch.no_grad()
    def convert(self, mel, wavlm, speaker):
        length, crop = mel.shape[0], self.config.crop_frames
        out = torch.zeros(length, self.config.n_mels, device=mel.device)
        weight = torch.zeros(length, device=mel.device)
        for start in (
            [0]
            if length <= crop
            else list(range(0, length - crop, crop - self.config.window_overlap))
            + [length - crop]
        ):
            end = min(length, start + crop)
            w = window_weights(
                start, end, length, self.config.window_overlap, mel.device
            )
            out[start:end] += (
                self(
                    mel[None, start:end],
                    wavlm[None, start:end],
                    torch.tensor([speaker], device=mel.device),
                )[0].float()
                * w[:, None]
            )
            weight[start:end] += w
        return self.denormalize(out / weight[:, None])
