import dataclasses
import pathlib


@dataclasses.dataclass(frozen=True)
class Config:
    dataset: str = "mythicinfinity/libritts_r"
    train_splits: tuple[str, ...] = ("train.clean.100", "train.clean.360")
    reference_split: str = "dev.clean"
    sample_split: str = "test.clean"
    data_dir: pathlib.Path = pathlib.Path("/app/data")
    output_dir: pathlib.Path = pathlib.Path("/app/output")

    speakers: int = 400
    minutes_per_speaker: float = 10.0
    val_share: float = 0.02
    min_seconds: float = 1.0
    max_seconds: float = 20.0
    clips_per_shard: int = 256
    reference_speakers: int = 24
    reference_minutes: float = 5.0
    sample_clips: int = 4
    sample_seconds: tuple[float, float] = (3.0, 10.0)
    sample_speakers: int = 2

    sources_per_clip: int = 4
    teacher_share: float = 0.7
    teachers: tuple[str, ...] = (
        "voice_conversion_models/multilingual/vctk/freevc24",
        "voice_conversion_models/multilingual/multi-dataset/openvoice_v2",
        "voice_conversion_models/multilingual/multi-dataset/knnvc",
    )

    sample_rate: int = 24000
    wavlm_rate: int = 16000
    hop: int = 256
    n_fft: int = 1024
    n_mels: int = 100
    wavlm: str = "microsoft/wavlm-large"
    wavlm_layer: int = 6
    wavlm_dim: int = 1024
    vocoder: str = "charactr/vocos-mel-24khz"

    crop_frames: int = 375
    window_overlap: int = 94
    d_model: int = 512
    layers: int = 12
    heads: int = 8
    mlp_ratio: int = 4
    speaker_dim: int = 256

    batch_size: int = 32
    steps: int = 40000
    warmup: int = 1000
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    speaker_dropout: float = 0.1
    statistics_batches: int = 50
    eval_every: int = 2000
    val_batches: int = 16
    loader_threads: int = 8
    seed: int = 0
    port: int = 29500
