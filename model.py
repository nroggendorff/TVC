import math

import torch
import torch.nn.functional as F
import torchaudio
import transformers
from torch import nn
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint
from transformers.models.encodec import modeling_encodec
from transformers.models.mimi import modeling_mimi

CONVS = (modeling_encodec.EncodecConv1d, modeling_mimi.MimiConv1d)
TRANSPOSED = (
    modeling_encodec.EncodecConvTranspose1d,
    modeling_mimi.MimiConvTranspose1d,
)
RESIDUALS = (modeling_encodec.EncodecResnetBlock, modeling_mimi.MimiResnetBlock)
CHAINS = (
    nn.ModuleList,
    modeling_encodec.EncodecEncoder,
    modeling_encodec.EncodecDecoder,
    modeling_mimi.MimiEncoder,
    modeling_mimi.MimiDecoder,
    modeling_mimi.MimiEncoderModel,
    modeling_mimi.MimiDecoderModel,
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


class Codec(nn.Module):
    def __init__(self, config):
        super().__init__()
        codec = transformers.AutoModel.from_pretrained(config.codec)
        self.encoder, self.decoder = codec.encoder, codec.decoder
        self.bottleneck = nn.ModuleList(
            [
                codec.quantizer.semantic_residual_vector_quantizer,
                codec.quantizer.acoustic_residual_vector_quantizer,
            ]
            if isinstance(codec, modeling_mimi.MimiModel)
            else []
        )
        for module in list(self.modules()):
            if parametrize.is_parametrized(module, "weight"):
                parametrize.remove_parametrizations(module, "weight")
        self.train().requires_grad_(False)

    def attend(self, module, x, state):
        x = x.transpose(1, 2)
        heads = module.config.num_attention_heads
        reach = module.config.sliding_window - 1
        start = state.get(module)
        if start is None:
            start = torch.zeros((), dtype=torch.long, device=x.device)
        positions = start + torch.arange(x.shape[1], device=x.device)
        tables = rope_tables(positions, x.shape[-1] // heads)
        mask = slots = None
        for layer in module.layers:
            attention = layer.self_attn
            y = layer.input_layernorm(x)
            q, k, v = (
                projection(y).unflatten(-1, (heads, -1)).transpose(1, 2)
                for projection in (attention.q_proj, attention.k_proj, attention.v_proj)
            )
            q, k = rope(q, tables), rope(k, tables)
            if layer not in state:
                state[layer] = tuple(
                    k.new_zeros(*k.shape[:2], reach + k.shape[2], k.shape[3])
                    for _ in range(2)
                )
            keys, values = state[layer]
            if mask is None:
                size = keys.shape[2]
                slots = positions % size
                held = (
                    positions[-1]
                    - (positions[-1] - torch.arange(size, device=x.device)) % size
                )
                mask = (
                    (held >= 0)
                    & (held <= positions[:, None])
                    & (held >= positions[:, None] - reach)
                )
            keys.index_copy_(2, slots, k)
            values.index_copy_(2, slots, v)
            y = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            x = x + layer.self_attn_layer_scale(
                attention.o_proj(y.transpose(1, 2).flatten(2))
            )
            x = x + layer.mlp_layer_scale(layer.mlp(layer.post_attention_layernorm(x)))
        state[module] = start + x.shape[1]
        return x.transpose(1, 2)

    def layer(self, module, x, state):
        if isinstance(module, CONVS):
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
        if isinstance(module, TRANSPOSED):
            length = x.shape[-1] * module.conv.stride[0]
            y = module.conv(x)
            if module in state:
                tail = state[module]
                y = torch.cat(
                    [y[..., : tail.shape[-1]] + tail, y[..., tail.shape[-1] :]], -1
                )
            tail = y[..., length:]
            state[module] = (
                tail if module.conv.bias is None else tail - module.conv.bias[:, None]
            )
            return y[..., :length]
        if isinstance(module, modeling_encodec.EncodecLSTM):
            x = x.permute(2, 0, 1)
            y, state[module] = module.lstm(x, state.get(module))
            return (y + x).permute(1, 2, 0)
        if isinstance(module, RESIDUALS):
            y = x
            for inner in module.block:
                y = self.layer(inner, y, state)
            return self.layer(module.shortcut, x, state) + y
        if isinstance(module, modeling_mimi.MimiTransformerModel):
            return self.attend(module, x, state)
        if isinstance(module, CHAINS):
            for inner in module.children():
                x = self.layer(inner, x, state)
            if isinstance(module, modeling_mimi.MimiEncoderModel):
                x = sum(
                    part.output_proj(part.input_proj(x)) for part in self.bottleneck
                )
            return x
        return module(x)

    def run(self, module, x, state):
        with torch.autocast(x.device.type, enabled=False):
            return self.layer(module, x.float(), state)

    @torch.no_grad()
    def encode(self, audio, state):
        return self.run(self.encoder, audio[:, None], state).transpose(1, 2)

    def decode(self, latents, state, decoder=None):
        return self.run(
            self.decoder if decoder is None else decoder,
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

    @staticmethod
    def width(config):
        return Pitch.features * (config.hop // config.pitch_hop)

    @staticmethod
    def frames(features):
        return features.unflatten(-1, (-1, Pitch.features)).flatten(1, 2)

    @staticmethod
    def behind(config):
        return max(
            0, (config.delay - config.chunk) * (config.hop // config.pitch_hop) - 1
        )

    def curves(self, audio, tail=None):
        keep = self.config.pitch_window - self.config.pitch_hop
        x = torch.cat(
            [audio.new_zeros(audio.shape[0], keep) if tail is None else tail, audio],
            -1,
        )
        frames = x.unfold(-1, self.config.pitch_window, self.config.pitch_hop)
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
    def track(self, audio, state):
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
            return octave, (1 - y1).clamp(0, 1) * loud, voiced, mean

    def forward(self, audio, state):
        octave, periodicity, voiced, mean = self.track(audio, state)
        return (
            torch.stack([(octave - mean) * voiced, periodicity, voiced], -1)
            .unflatten(1, (-1, self.config.hop // self.config.pitch_hop))
            .flatten(2)
        )


def settle(frames, history):
    joined = torch.cat([history, frames], 1)
    return joined[:, : frames.shape[1]], joined[:, frames.shape[1] :]


def free_phase(start, octave, config):
    steps = 2 ** octave.double() * config.pitch_hop / config.sample_rate
    total = start.double()[:, None] + steps.cumsum(-1)
    return ((total - steps) % 1).float(), (total[:, -1] % 1).float()


def oscillate(phase, octave, level, config):
    n = torch.arange(config.pitch_hop, device=phase.device) / config.pitch_hop
    cycles = phase[..., None] + 2 ** octave[..., None] * n * (
        config.pitch_hop / config.sample_rate
    )
    ramp = level[:, :-1, None] + (level[:, 1:] - level[:, :-1])[..., None] * n
    harmonics = torch.arange(1, config.clock_harmonics + 1, device=phase.device)
    wave = torch.cos(2 * math.pi * cycles[..., None] * harmonics).sum(-1)
    return (config.clock_level * ramp * wave).flatten(1)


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


def trace(before, ends, config):
    stack = config.hop // config.pitch_hop
    ramp = torch.arange(1, stack + 1, device=ends.device) / stack
    return (before[..., None] + (ends - before)[..., None] * ramp).flatten(1)


class Contour(nn.Module):
    def __init__(self, config, speakers):
        super().__init__()
        self.config = config
        self.bins = round(2 * config.contour_reach / config.contour_step) + 1
        self.stack = config.hop // config.pitch_hop
        self.inp = nn.Linear(
            config.latent_dim + Pitch.width(config) + 13, config.contour_dim
        )
        self.speakers = nn.Embedding(speakers + 1, config.contour_dim)
        self.manner = nn.Embedding(2, config.contour_dim)
        self.blocks = nn.ModuleList(
            [
                Block(config.contour_dim, config.contour_heads, config.mlp_ratio)
                for _ in range(config.contour_layers)
            ]
        )
        self.norm = nn.LayerNorm(config.contour_dim)
        self.out = nn.Linear(config.contour_dim, self.bins + self.stack)

    def forward(self, cues, before, speaker, free, positions, mask, caches, slots=None):
        scaled = 12 * before[..., None] / self.config.contour_reach
        waves = scaled * math.pi * 2 ** torch.arange(6, device=cues.device)
        x = self.inp(torch.cat([cues, scaled, waves.sin(), waves.cos()], -1))
        condition = self.speakers(speaker) + self.manner(free)
        tables = rope_tables(
            positions, self.config.contour_dim // self.config.contour_heads
        )
        for block, cache in zip(self.blocks, caches or [None] * len(self.blocks)):
            x = block(x, condition, tables, mask, cache, slots)
        return self.out(self.norm(x)).split([self.bins, self.stack], -1)

    def choose(self, logits, noise, temperature):
        logits = logits.float()
        index = torch.arange(self.bins, device=logits.device)
        picked = (
            torch.searchsorted(
                (logits / temperature).softmax(-1).cumsum(-1),
                0.05 + 0.9 * noise[:, None],
            ).clamp(max=self.bins - 1)
            if temperature > 0
            else logits.argmax(-1, keepdim=True)
        )
        near = (index - picked).abs() <= 2
        centres = (index * self.config.contour_step - self.config.contour_reach) / 12
        return (logits.masked_fill(~near, -torch.inf).softmax(-1) * centres).sum(-1)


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
        if config.clock:
            self.register_buffer("clock_mean", torch.zeros(config.latent_dim))
            self.register_buffer("clock_std", torch.ones(config.latent_dim))
            self.register_buffer("pitch_mean", torch.zeros(speakers + 1))
        self.prenet = nn.ModuleList(
            [
                nn.Linear(config.latent_dim, config.feedback_dim),
                nn.Linear(config.feedback_dim, config.feedback_dim),
            ]
        )
        self.inp = nn.Linear(
            config.latent_dim * (1 + config.clock)
            + Pitch.width(config)
            + config.feedback_dim,
            config.d_model,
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
            transformers.AutoModel.from_pretrained(config.codec).decoder.train()
            if config.train_decoder
            else None
        )
        self.contour = Contour(config, speakers) if config.contour else None
        self.manner = nn.Embedding(2, config.speaker_dim) if config.renditions else None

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

    def liberty(self, speaker, free):
        return torch.zeros_like(speaker) if free is None else free

    def voice(self, speaker, free):
        voice = self.speakers(speaker)
        if self.manner is None:
            return voice
        return voice + self.manner(self.liberty(speaker, free))

    def run(self, source, feedback, speaker, free, positions, mask, caches, slots=None):
        latents, pitch, *clock = source.split(
            [self.config.latent_dim, Pitch.width(self.config)]
            + [self.config.latent_dim] * self.config.clock,
            -1,
        )
        x = self.inp(
            torch.cat(
                [
                    (latents - self.source_mean) / self.source_std,
                    pitch,
                    self.bottleneck(feedback),
                ]
                + [(c - self.clock_mean) / self.clock_std for c in clock],
                -1,
            )
        )
        condition = F.silu(self.cond(self.voice(speaker, free)))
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

    def sequence(self, source, valid):
        positions = torch.arange(source.shape[1], device=source.device)
        index = positions // self.config.chunk
        mask = (index[None] <= index[:, None])[None, None]
        if valid is not None:
            mask = mask & valid[:, None, None, :]
        return positions, mask, None

    def window(self, source, caches, start):
        positions = start + torch.arange(source.shape[1], device=source.device)
        window = torch.arange(self.config.crop_frames, device=source.device)
        return (
            positions,
            (window <= positions[-1])[None, None, None],
            caches,
            positions % self.config.crop_frames,
        )

    def forward(self, source, feedback, speaker, valid=None, free=None):
        return self.run(source, feedback, speaker, free, *self.sequence(source, valid))

    @torch.no_grad()
    def step(self, source, feedback, speaker, caches, start, free=None):
        return self.run(
            source, feedback, speaker, free, *self.window(source, caches, start)
        )

    def cues(self, source):
        latents, pitch = source[
            ..., : self.config.latent_dim + Pitch.width(self.config)
        ].split([self.config.latent_dim, Pitch.width(self.config)], -1)
        return torch.cat([(latents - self.source_mean) / self.source_std, pitch], -1)

    def intone(self, source, before, speaker, valid=None, free=None):
        return self.contour(
            self.cues(source),
            before,
            speaker,
            self.liberty(speaker, free),
            *self.sequence(source, valid),
        )

    @torch.no_grad()
    def intone_step(self, source, before, speaker, caches, start, free=None):
        return self.contour(
            self.cues(source),
            before,
            speaker,
            self.liberty(speaker, free),
            *self.window(source, caches, start),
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


class ContentLoss(nn.Module):
    rate = 16000

    def __init__(self, config):
        super().__init__()
        self.layers = config.content_layers
        self.scale = self.rate / config.sample_rate
        self.resample = torchaudio.transforms.Resample(config.sample_rate, self.rate)
        self.model = (
            transformers.AutoModel.from_pretrained(config.content_model)
            .eval()
            .requires_grad_(False)
        )
        self.stride, self.field = 1, 1
        for kernel, stride in zip(
            self.model.config.conv_kernel, self.model.config.conv_stride
        ):
            self.field += (kernel - 1) * self.stride
            self.stride *= stride

    def features(self, audio, lengths):
        with torch.autocast(audio.device.type, enabled=False):
            x = self.resample(audio.float())
        steps = torch.arange(x.shape[1], device=x.device)
        x = x * (steps[None] < lengths[:, None] * self.scale)
        hidden = self.model(x, output_hidden_states=True).hidden_states
        return [hidden[i].float() for i in self.layers]

    def forward(self, prediction, target, lengths):
        with torch.no_grad():
            targets = self.features(target, lengths)
        outputs = self.features(prediction, lengths)
        ends = (
            torch.arange(outputs[0].shape[1], device=prediction.device) * self.stride
            + self.field
        )
        mask = (ends[None] <= lengths[:, None] * self.scale).float()
        return sum(
            ((1 - F.cosine_similarity(a, b, dim=-1)) * mask).sum() / mask.sum()
            for a, b in zip(outputs, targets)
        ) / len(self.layers)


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
    def __init__(
        self, codec, model, speaker, intone=True, free=False, temperature=None
    ):
        self.codec, self.model, self.tracker = codec, model, Pitch(model.config)
        device = model.silence.device
        self.free = torch.tensor([int(free)], device=device)
        self.contours = [
            {} for _ in (model.contour.blocks if intone and model.contour else ())
        ]
        self.temperature = (
            model.config.contour_temperature if temperature is None else temperature
        )
        self.ending = torch.zeros(1, device=device)
        self.noise = torch.zeros(1, device=device)
        self.history = torch.zeros(
            1, Pitch.behind(model.config), Pitch.features, device=device
        )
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
        self.encoder, self.decoder, self.pitch, self.clock = {}, {}, {}, {}
        self.phase = torch.zeros(1, device=device)
        self.level = torch.zeros(1, 1, device=device)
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
            for state in (
                self.encoder,
                self.decoder,
                self.pitch,
                self.clock,
                *self.caches,
                *self.contours,
            ):
                for value in state.values():
                    for tensor in value if isinstance(value, tuple) else (value,):
                        tensor.zero_()
            self.position.zero_()
            self.phase.zero_()
            self.level.zero_()
            self.ending.zero_()
            self.history.zero_()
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
        config = self.model.config
        encoder, pitch, clock = dict(self.encoder), dict(self.pitch), dict(self.clock)
        with torch.autocast(**self.precision):
            features = self.tracker(self.input, pitch)
            parts = [self.codec.encode(self.input, encoder), features]
            if config.clock:
                if self.contours:
                    pitches, voicing = self.model.intone_step(
                        torch.cat(parts, -1),
                        self.ending[:, None],
                        self.speaker,
                        self.contours,
                        self.position,
                        self.free,
                    )
                    ending = self.model.contour.choose(
                        pitches[:, -1], self.noise, self.temperature
                    )
                    relative = trace(self.ending[:, None], ending[:, None], config)
                    voiced = (voicing[:, -1] > 0).float()
                    self.ending.copy_(ending)
                else:
                    frames, history = settle(Pitch.frames(features), self.history)
                    self.history.copy_(history)
                    relative, voiced = frames[..., 0], frames[..., 2]
                octave = self.model.pitch_mean[self.speaker][:, None] + relative
                starts, end = free_phase(self.phase, octave, config)
                parts.append(
                    self.codec.encode(
                        oscillate(
                            starts, octave, torch.cat([self.level, voiced], 1), config
                        ),
                        clock,
                    )
                )
                self.phase.copy_(end)
                self.level.copy_(voiced[:, -1:])
            source = torch.cat(parts, -1)
            carry(self.encoder, encoder)
            carry(self.pitch, pitch)
            carry(self.clock, clock)
            output = self.model.denormalize(
                self.model.step(
                    source,
                    self.emitted,
                    self.speaker,
                    self.caches,
                    self.position,
                    self.free,
                ).float()
            )
            if config.delay > config.chunk:
                output = torch.where(
                    self.position < config.delay - config.chunk,
                    self.model.silence,
                    output,
                )
            self.emitted.copy_(output)
        self.position += source.shape[1]
        return self.render(self.emitted)

    @torch.no_grad()
    def __call__(self, audio):
        self.input.copy_(audio)
        self.noise.uniform_()
        if self.graph is None:
            return self.advance()
        self.graph.replay()
        return self.output.clone()
