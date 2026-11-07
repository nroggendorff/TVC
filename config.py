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

    audit_clips: int = 64

    sample_rate: int = 24000
    codec: str = "facebook/encodec_24khz"
    hop: int = 320
    latent_dim: int = 128
    chunk: int = 1
    codec_batch: int = 16
    pitch_window: int = 960
    pitch_range: tuple[float, float] = (60.0, 500.0)
    pitch_threshold: float = 0.15
    voicing_threshold: float = 0.35
    pitch_floor_db: float = -55.0
    pitch_prior: float = 150.0
    pitch_prior_frames: float = 20.0

    crop_frames: int = 300
    d_model: int = 512
    layers: int = 12
    heads: int = 8
    mlp_ratio: int = 4
    speaker_dim: int = 256
    feedback_dim: int = 256
    feedback_dropout: float = 0.5

    batch_size: int = 32
    activation_checkpointing: bool = True
    steps: int = 40000
    warmup: int = 1000
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.98)
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    speaker_dropout: float = 0.1
    feedback_passes: int = 1
    mel_weight: float = 1.0
    mel_sizes: tuple[int, ...] = (512, 1024, 2048)
    periodicity_weight: float = 1.0
    train_decoder: bool = False
    decoder_lr: float = 1e-4
    decoded_clips: int = 8
    decoder_warmup_frames: int = 15
    adversarial_weight: float = 0.1
    feature_weight: float = 0.1
    adversarial_start: int = 2000
    disc_periods: tuple[int, ...] = (2, 3, 5, 7, 11)
    disc_sizes: tuple[int, ...] = (512, 1024, 2048)
    disc_samples: int = 16384
    disc_lr: float = 2e-4
    disc_betas: tuple[float, float] = (0.8, 0.99)
    statistics_batches: int = 50
    eval_every: int = 2000
    val_batches: int = 16
    loader_threads: int = 8
    seed: int = 0
    port: int = 29500
