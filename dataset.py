import collections
import concurrent.futures
import contextlib
import io
import json
import math
import multiprocessing
import os
import queue
import random
import shutil
import threading
import zlib

import huggingface_hub
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pyworld
import scipy.ndimage
import scipy.signal
import soundfile as sf
import torch
import torch.multiprocessing as mp
from tqdm.auto import tqdm

from config import Config

FS = huggingface_hub.HfFileSystem()
AVERAGE_SECONDS = 5.5
ROWS_PER_GROUP = 32
TARGET_SCHEMA = pa.schema(
    [
        ("uid", pa.string()),
        ("speaker", pa.string()),
        ("text", pa.string()),
        ("audio", pa.binary()),
    ]
)
PAIR_SCHEMA = pa.schema(
    [
        ("uid", pa.string()),
        ("speaker", pa.string()),
        ("speaker_index", pa.int32()),
        ("text", pa.string()),
        ("target", pa.binary()),
        ("sources", pa.list_(pa.binary())),
        ("kinds", pa.list_(pa.string())),
    ]
)
RENDITION_SCHEMA = pa.schema(
    [
        ("uid", pa.string()),
        ("sources", pa.list_(pa.binary())),
        ("kinds", pa.list_(pa.string())),
    ]
)
ALIGN_STEP = 0.02
ALIGN_CENTRE = 0.0125
WORLD_STEP = 0.005


def resample(audio, rate, target):
    if rate == target:
        return audio.astype(np.float32)
    g = math.gcd(rate, target)
    return scipy.signal.resample_poly(audio, target // g, rate // g).astype(np.float32)


def fit(audio, length):
    return np.pad(audio, (0, max(0, length - len(audio))))[:length]


def encode(audio, rate):
    buffer = io.BytesIO()
    sf.write(buffer, np.clip(audio, -1, 1), rate, format="FLAC", subtype="PCM_16")
    return buffer.getvalue()


def decode(data):
    return sf.read(io.BytesIO(data), dtype="float32")[0]


def prepare(raw, config):
    audio, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    audio = resample(audio.mean(1), rate, config.sample_rate)
    frame = config.sample_rate // 50
    if len(audio) < max(frame, config.min_seconds * config.sample_rate):
        return None
    db = 20 * np.log10(
        np.sqrt(
            np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, 1)
        )
        + 1e-8
    )
    keep = np.flatnonzero(db > db.max() - 40)
    audio = audio[keep[0] * frame : (keep[-1] + 1) * frame]
    return (
        audio
        if config.min_seconds * config.sample_rate
        <= len(audio)
        <= config.max_seconds * config.sample_rate
        else None
    )


def bounded_map(fn, items, workers):
    with concurrent.futures.ThreadPoolExecutor(workers) as executor:
        pending = collections.deque()
        for item in items:
            pending.append(executor.submit(fn, item))
            if len(pending) > workers:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def read_group(key, columns):
    with FS.open(key[0], cache_type="none") as f:
        return pq.ParquetFile(f).read_row_group(key[1], columns=columns).to_pydict()


def row_groups(path):
    with FS.open(path, cache_type="none") as f:
        return [(path, g) for g in range(pq.ParquetFile(f).num_row_groups)]


def index_split(config, split):
    groups = [
        key
        for keys in bounded_map(
            row_groups,
            sorted(FS.glob(f"datasets/{config.dataset}/data/{split}/*.parquet")),
            8,
        )
        for key in keys
    ]
    return [
        dict(path=key[0], group=key[1], row=i, speaker=str(s), uid=u)
        for key, table in zip(
            groups,
            tqdm(
                bounded_map(lambda k: read_group(k, ["speaker_id", "id"]), groups, 8),
                total=len(groups),
                desc=f"indexing {split}",
            ),
        )
        for i, (s, u) in enumerate(zip(table["speaker_id"], table["id"]))
    ]


def ranked_speakers(rows, count):
    counts = collections.Counter(r["speaker"] for r in rows)
    return sorted(counts, key=lambda s: (-counts[s], s))[:count]


def stream_audio(config, rows, quota):
    used, picked = collections.Counter(), collections.defaultdict(list)
    for r in rows:
        if used[r["speaker"]] < quota.get(r["speaker"], 0):
            used[r["speaker"]] += 1
            picked[(r["path"], r["group"])].append(r)

    def load(key):
        table = read_group(key, ["audio", "text_normalized"])
        return [
            (
                r,
                table["text_normalized"][r["row"]],
                prepare(table["audio"][r["row"]]["bytes"], config),
            )
            for r in picked[key]
        ]

    for items in bounded_map(load, list(picked), 4):
        yield from ((r, text, audio) for r, text, audio in items if audio is not None)


def capped(config, rows, speakers, seconds, desc):
    quota = int(seconds / AVERAGE_SECONDS * 1.5) + 4
    totals = collections.Counter()
    for r, text, audio in tqdm(
        stream_audio(config, rows, {s: quota for s in speakers}), desc=desc
    ):
        if totals[r["speaker"]] < seconds:
            totals[r["speaker"]] += len(audio) / config.sample_rate
            yield r, text, audio


def export_targets(config):
    if (config.data_dir / "targets.json").exists():
        return
    shutil.rmtree(config.data_dir / "targets", ignore_errors=True)
    (config.data_dir / "targets").mkdir(parents=True)
    rows = [r for split in config.train_splits for r in index_split(config, split)]
    speakers = sorted(ranked_speakers(rows, config.speakers))
    planned = len(speakers) * config.minutes_per_speaker * 60 / AVERAGE_SECONDS
    shard_counts = dict(
        train=max(1, round(planned * (1 - config.val_share) / config.clips_per_shard)),
        val=max(1, round(planned * config.val_share / config.clips_per_shard)),
    )
    writers, buffers = {}, collections.defaultdict(list)

    def flush(name):
        if name not in writers:
            writers[name] = pq.ParquetWriter(
                config.data_dir / "targets" / f"{name}.parquet", TARGET_SCHEMA
            )
        writers[name].write_table(
            pa.Table.from_pylist(buffers.pop(name), TARGET_SCHEMA)
        )

    for r, text, audio in capped(
        config, rows, speakers, config.minutes_per_speaker * 60, "target clips"
    ):
        h = zlib.crc32(r["uid"].encode())
        split = "val" if h % 10000 < config.val_share * 10000 else "train"
        name = f"{split}-{h // 10000 % shard_counts[split]:05d}"
        buffers[name].append(
            dict(
                uid=r["uid"],
                speaker=r["speaker"],
                text=text,
                audio=encode(audio, config.sample_rate),
            )
        )
        if len(buffers[name]) >= ROWS_PER_GROUP:
            flush(name)
    for name in list(buffers):
        flush(name)
    for writer in writers.values():
        writer.close()

    reference_rows = index_split(config, config.reference_split)
    pq.write_table(
        pa.Table.from_pylist(
            [
                dict(speaker=r["speaker"], audio=encode(audio, config.sample_rate))
                for r, _, audio in capped(
                    config,
                    reference_rows,
                    ranked_speakers(reference_rows, config.reference_speakers),
                    config.reference_minutes * 60,
                    "teacher reference clips",
                )
            ]
        ),
        config.data_dir / "references.parquet",
    )
    sample_rows = index_split(config, config.sample_split)
    sample_speakers = random.Random(config.seed).sample(
        sorted(set(r["speaker"] for r in sample_rows)), config.sample_clips
    )
    samples = {}
    for r, text, audio in stream_audio(
        config, sample_rows, {s: 8 for s in sample_speakers}
    ):
        if (
            r["speaker"] not in samples
            and config.sample_seconds[0]
            <= len(audio) / config.sample_rate
            <= config.sample_seconds[1]
        ):
            samples[r["speaker"]] = dict(
                uid=r["uid"],
                speaker=r["speaker"],
                text=text,
                audio=encode(audio, config.sample_rate),
            )
    pq.write_table(
        pa.Table.from_pylist(list(samples.values())),
        config.data_dir / "samples.parquet",
    )
    (config.data_dir / "speakers.json").write_text(json.dumps(speakers))
    (config.data_dir / "targets.json").write_text(
        json.dumps(dict(shards=sorted(writers)))
    )


def peaking(freq, gain_db, q, rate):
    a, w = 10 ** (gain_db / 40), 2 * math.pi * freq / rate
    alpha = math.sin(w) / (2 * q)
    den = np.array([1 + alpha / a, -2 * math.cos(w), 1 - alpha / a])
    return (
        np.array([1 + alpha * a, -2 * math.cos(w), 1 - alpha * a]) / den[0],
        den / den[0],
    )


def dsp_source(audio, rate, seed):
    rng = np.random.default_rng(seed)
    x = audio.astype(np.float64)
    if rng.random() < 0.85:
        f0, t = pyworld.dio(x, rate, frame_period=5.0)
        f0 = pyworld.stonemask(x, f0, t, rate)
        sp, ap = pyworld.cheaptrick(x, f0, t, rate), pyworld.d4c(x, f0, t, rate)
        bins, alpha = np.arange(sp.shape[1]), 2 ** rng.uniform(-0.3, 0.3)
        x = pyworld.synthesize(
            f0 * 2 ** (rng.uniform(-8, 8) / 12),
            np.ascontiguousarray([np.interp(bins / alpha, bins, row) for row in sp]),
            ap,
            rate,
            5.0,
        )
    for _ in range(rng.integers(0, 4)):
        x = scipy.signal.lfilter(
            *peaking(
                rng.uniform(100, 8000), rng.uniform(-10, 10), rng.uniform(0.5, 2), rate
            ),
            x,
        )
    if rng.random() < 0.3:
        rir = rng.standard_normal(int(rng.uniform(0.15, 0.8) * rate))
        rir *= np.exp(-6.9 * np.arange(len(rir)) / len(rir)) * rng.uniform(0.05, 0.4)
        rir[0] += 1
        x = scipy.signal.fftconvolve(x, rir / np.sqrt((rir**2).sum()))[: len(x)]
    if rng.random() < 0.3:
        up = int(rng.choice([1, 2]))
        x = scipy.signal.resample_poly(scipy.signal.resample_poly(x, up, 3), 3, up)
        if rng.random() < 0.5:
            mu = (
                np.sign(x)
                * np.log1p(255 * np.clip(np.abs(x) / (np.abs(x).max() + 1e-8), 0, 1))
                / np.log1p(255)
            )
            mu = np.round((mu + 1) * 127.5) / 127.5 - 1
            x = np.sign(mu) * np.expm1(np.abs(mu) * np.log1p(255)) / 255
    if rng.random() < 0.5:
        noise = scipy.signal.lfilter(
            [1], [1, -rng.uniform(0, 0.98)], rng.standard_normal(len(x))
        )
        x = x + noise * np.sqrt(
            (x**2).mean()
            / ((noise**2).mean() + 1e-12)
            / 10 ** (rng.uniform(10, 40) / 10)
        )
    return (
        fit(x, len(audio)) / (np.abs(x).max() + 1e-8) * rng.uniform(0.3, 0.95)
    ).astype(np.float32)


def pitch(audio, rate):
    x = audio.astype(np.float64)
    f0, t = pyworld.dio(x, rate, frame_period=5.0)
    return pyworld.stonemask(x, f0, t, rate), t


def follow_pitch(audio, reference, rate):
    x = audio.astype(np.float64)
    f0, t = pitch(x, rate)
    contour = pitch(reference, rate)[0][: len(f0)]
    if not (f0 > 0).any() or not (contour > 0).any():
        return audio
    y = pyworld.synthesize(
        np.ascontiguousarray(
            contour * np.median(f0[f0 > 0]) / np.median(contour[contour > 0])
        ),
        pyworld.cheaptrick(x, f0, t, rate),
        pyworld.d4c(x, f0, t, rate),
        rate,
        5.0,
    )
    return (fit(y, len(audio)) * np.abs(audio).max() / (np.abs(y).max() + 1e-8)).astype(
        np.float32
    )


class Teachers:
    def __init__(self, config, device):
        os.environ["COQUI_TOS_AGREED"] = "1"
        from TTS.api import TTS

        self.config, self.device = config, device
        self.models = {
            path.rsplit("/", 1)[-1]: TTS(path).to(device) for path in config.teachers
        }
        for m in self.models.values():
            m.voice_converter.vc_model.to(device).eval()
            if m.voice_converter.vocoder_model is not None:
                m.voice_converter.vocoder_model.to(device).eval()
        self.input_rates = {
            name: (
                m.voice_converter.vc_model.config.audio.sample_rate
                if name == "knnvc"
                else m.voice_converter.vc_model.config.audio.input_sample_rate
            )
            for name, m in self.models.items()
        }
        clips = collections.defaultdict(list)
        for r in pq.read_table(config.data_dir / "references.parquet").to_pylist():
            clips[r["speaker"]].append(decode(r["audio"]))
        self.speakers = sorted(clips)
        rng = random.Random(config.seed)
        self.references = {
            name: {
                s: [
                    torch.from_numpy(
                        resample(
                            np.concatenate(rng.sample(c, min(2, len(c)))),
                            config.sample_rate,
                            self.input_rates[name],
                        )
                    ).to(device)
                    for _ in range(3)
                ]
                for s, c in clips.items()
            }
            for name in self.models
            if name != "knnvc"
        }
        self.matching = (
            {
                s: self.models["knnvc"].voice_converter.vc_model.get_matching_set(
                    [
                        torch.from_numpy(
                            resample(x, config.sample_rate, self.input_rates["knnvc"])
                        ).to(device)[None]
                        for x in c
                    ],
                    vad_trigger_level=0,
                )
                for s, c in tqdm(
                    clips.items(), desc="kNN-VC matching sets", leave=False
                )
            }
            if "knnvc" in self.models
            else {}
        )

    @torch.inference_mode()
    def convert(self, name, audio, rng):
        vc = self.models[name].voice_converter
        source = torch.from_numpy(
            resample(audio, self.config.sample_rate, self.input_rates[name])
        ).to(self.device)
        speaker = rng.choice(self.speakers)
        out = (
            vc.vocoder_model.inference(
                vc.vc_model.match(
                    vc.vc_model.get_features(source), self.matching[speaker]
                )
            )
            if name == "knnvc"
            else vc.vc_model.voice_conversion(
                source, [rng.choice(self.references[name][speaker])]
            )
        )
        out = resample(
            torch.as_tensor(out).float().flatten().cpu().numpy(),
            vc.output_sample_rate,
            self.config.sample_rate,
        )
        return fit(out / max(1.0, float(np.abs(out).max())), len(audio))


def pair_worker(rank, config, todo, world, lock):
    pool = multiprocessing.get_context("fork").Pool(
        max(1, (os.cpu_count() or 1) // world)
    )
    (config.data_dir / "pairs").mkdir(exist_ok=True)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    with lock:
        teachers = Teachers(config, device)
    speakers = {
        s: i
        for i, s in enumerate(
            json.loads((config.data_dir / "speakers.json").read_text())
        )
    }
    rng = random.Random(config.seed * 1000 + rank)
    failures = collections.Counter()
    bar = tqdm(todo[rank::world], desc=f"pair shards on {device}", position=rank)
    for name in bar:
        rows = pq.read_table(
            config.data_dir / "targets" / f"{name}.parquet"
        ).to_pylist()
        audio = [decode(r["audio"]) for r in rows]
        kinds = [
            [
                (
                    rng.choice(list(teachers.models))
                    if rng.random() < config.teacher_share
                    else "dsp"
                )
                for _ in range(config.sources_per_clip)
            ]
            for _ in rows
        ]
        jobs = {
            (i, k): pool.apply_async(
                dsp_source, (audio[i], config.sample_rate, rng.randrange(2**31))
            )
            for i, row_kinds in enumerate(kinds)
            for k, kind in enumerate(row_kinds)
            if kind == "dsp"
        }
        for i, row_kinds in enumerate(kinds):
            for k, kind in enumerate(row_kinds):
                if kind == "dsp":
                    continue
                try:
                    converted = teachers.convert(kind, audio[i], rng)
                except Exception:
                    failures[kind] += 1
                    kinds[i][k] = "dsp"
                    jobs[(i, k)] = pool.apply_async(
                        dsp_source,
                        (audio[i], config.sample_rate, rng.randrange(2**31)),
                    )
                    continue
                jobs[(i, k)] = pool.apply_async(
                    follow_pitch, (converted, audio[i], config.sample_rate)
                )
        sources = [[None] * config.sources_per_clip for _ in rows]
        for (i, k), result in jobs.items():
            sources[i][k] = result.get()
        temporary = config.data_dir / "pairs" / f"{name}.parquet.tmp"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    dict(
                        uid=r["uid"],
                        speaker=r["speaker"],
                        speaker_index=speakers[r["speaker"]],
                        text=r["text"],
                        target=r["audio"],
                        sources=[encode(s, config.sample_rate) for s in row_sources],
                        kinds=row_kinds,
                    )
                    for r, row_sources, row_kinds in zip(rows, sources, kinds)
                ],
                PAIR_SCHEMA,
            ),
            temporary,
            row_group_size=ROWS_PER_GROUP,
        )
        os.replace(temporary, config.data_dir / "pairs" / f"{name}.parquet")
        (config.data_dir / "targets" / f"{name}.parquet").unlink()
        bar.set_postfix(teacher_failures=sum(failures.values()))
    pool.close()


def export_pairs(config):
    todo = [
        name
        for name in json.loads((config.data_dir / "targets.json").read_text())["shards"]
        if not (config.data_dir / "pairs" / f"{name}.parquet").exists()
    ]
    if todo:
        world = max(1, torch.cuda.device_count())
        mp.spawn(
            pair_worker,
            args=(config, todo, world, mp.get_context("spawn").Lock()),
            nprocs=world,
        )


def loudness(audio, frame):
    return 20 * np.log10(
        np.sqrt(
            np.mean(audio[: len(audio) // frame * frame].reshape(-1, frame) ** 2, 1)
        )
        + 1e-8
    )


def timing(steps, target, rate):
    frame = round(rate * WORLD_STEP)
    position = (
        np.interp(
            np.arange(len(target) // frame + 1) * WORLD_STEP,
            np.arange(len(steps)) * ALIGN_STEP + ALIGN_CENTRE,
            steps * ALIGN_STEP + ALIGN_CENTRE,
        )
        / WORLD_STEP
    )
    speed = scipy.ndimage.uniform_filter1d(np.gradient(position), 12, mode="nearest")
    held = scipy.ndimage.binary_opening(speed < 0.25, np.ones(20))
    level = loudness(target, frame)
    speaking = level > level.max() - 40
    n = min(len(held), len(speaking))
    return (
        position,
        held,
        float((held[:n] & speaking[:n]).sum() / max(1, speaking[:n].sum())),
    )


def follow_timing(audio, position, held, length, peak, rate, seed):
    rng = np.random.default_rng(seed)
    x = audio.astype(np.float64)
    f0, t = pitch(x, rate)
    sp, ap = np.log(pyworld.cheaptrick(x, f0, t, rate)), pyworld.d4c(x, f0, t, rate)
    position = np.clip(position, 0, len(f0) - 1)
    lo = np.floor(position).astype(int)
    hi = np.minimum(lo + 1, len(f0) - 1)
    w = position - lo
    contour = np.where(
        (f0[lo] > 0) & (f0[hi] > 0),
        f0[lo] * (1 - w) + f0[hi] * w,
        f0[np.where(w < 0.5, lo, hi)],
    )
    spectrum = sp[lo] * (1 - w[:, None]) + sp[hi] * w[:, None]
    bins, alpha = np.arange(sp.shape[1]), 2 ** rng.uniform(-0.15, 0.15)
    y = pyworld.synthesize(
        np.ascontiguousarray(contour * 2 ** (rng.uniform(-3, 3) / 12)),
        np.ascontiguousarray(
            np.exp([np.interp(bins / alpha, bins, row) for row in spectrum])
        ),
        np.ascontiguousarray(ap[lo] * (1 - w[:, None]) + ap[hi] * w[:, None]),
        rate,
        1000 * WORLD_STEP,
    )
    y = fit(y, length) * np.interp(
        np.arange(length) / rate,
        np.arange(len(position)) * WORLD_STEP,
        scipy.ndimage.uniform_filter1d(1.0 - held, 6, mode="nearest"),
    )
    return (y * peak / (np.abs(y).max() + 1e-8)).astype(np.float32)


class Renditions:
    def __init__(self, config, device):
        os.environ["COQUI_TOS_AGREED"] = "1"
        import librosa
        import transformers
        from TTS.api import TTS

        self.config, self.device, self.dtw = config, device, librosa.sequence.dtw
        self.voice = TTS(config.rendition_model).to(device)
        self.voices = [
            s for s in self.voice.speakers or [None] if s is None or s == s.strip()
        ]
        self.aligner = (
            transformers.AutoModel.from_pretrained(config.rendition_aligner)
            .to(device)
            .eval()
        )

    @torch.inference_mode()
    def speak(self, text, rng):
        voice = rng.choice(self.voices)
        with contextlib.redirect_stdout(io.StringIO()):
            audio = self.voice.tts(text=text, speaker=voice)
        audio = resample(
            np.asarray(audio, dtype=np.float32),
            self.voice.synthesizer.output_sample_rate,
            self.config.sample_rate,
        )
        frame = self.config.sample_rate // 50
        level = loudness(audio, frame)
        keep = np.flatnonzero(level > level.max() - 40)
        return voice, audio[keep[0] * frame : (keep[-1] + 1) * frame]

    @torch.inference_mode()
    def features(self, audio):
        hidden = self.aligner(
            torch.from_numpy(resample(audio, self.config.sample_rate, 16000)).to(
                self.device
            )[None],
            output_hidden_states=True,
        ).hidden_states[self.config.rendition_layer][0]
        return torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy()

    def align(self, target, source):
        cost = 1 - target @ source.T
        path = self.dtw(
            C=cost,
            step_sizes_sigma=np.array([[1, 1], [0, 1], [1, 0]]),
            weights_add=np.array([0, 0.1, 0.1]),
        )[1]
        steps = np.bincount(
            path[:, 0], weights=path[:, 1], minlength=len(target)
        ) / np.bincount(path[:, 0], minlength=len(target))
        return (
            np.maximum.accumulate(
                scipy.ndimage.uniform_filter1d(steps, 3, mode="nearest")
            ),
            float(cost[path[:, 0], path[:, 1]].mean()),
        )


def rendition_worker(rank, config, todo, world, lock):
    pool = multiprocessing.get_context("fork").Pool(
        max(1, (os.cpu_count() or 1) // world)
    )
    (config.data_dir / "renditions").mkdir(exist_ok=True)
    device = torch.device(f"cuda:{rank}" if torch.cuda.is_available() else "cpu")
    with lock:
        renditions = Renditions(config, device)
    label = config.rendition_model.rsplit("/", 1)[-1]
    rng = random.Random(config.seed * 1000 + rank + 500)
    rejected = 0
    bar = tqdm(todo[rank::world], desc=f"rendition shards on {device}", position=rank)
    for name in bar:
        rows = pq.read_table(
            config.data_dir / "pairs" / f"{name}.parquet",
            columns=["uid", "text", "target"],
        ).to_pylist()
        jobs = collections.defaultdict(list)
        for row in rows:
            target = decode(row["target"])
            reference = renditions.features(target)
            for _ in range(config.renditions):
                for _ in range(config.rendition_tries):
                    try:
                        voice, audio = renditions.speak(row["text"], rng)
                        steps, cost = renditions.align(
                            reference, renditions.features(audio)
                        )
                        position, held, gap = timing(steps, target, config.sample_rate)
                    except Exception:
                        rejected += 1
                        continue
                    if cost <= config.rendition_cost and gap <= config.rendition_gap:
                        jobs[row["uid"]].append(
                            (
                                f"{label}/{voice}",
                                pool.apply_async(
                                    follow_timing,
                                    (
                                        audio,
                                        position,
                                        held,
                                        len(target),
                                        float(np.abs(target).max()),
                                        config.sample_rate,
                                        rng.randrange(2**31),
                                    ),
                                ),
                            )
                        )
                        break
                    rejected += 1
        temporary = config.data_dir / "renditions" / f"{name}.parquet.tmp"
        pq.write_table(
            pa.Table.from_pylist(
                [
                    dict(
                        uid=row["uid"],
                        sources=[
                            encode(job.get(), config.sample_rate)
                            for _, job in jobs[row["uid"]]
                        ],
                        kinds=[kind for kind, _ in jobs[row["uid"]]],
                    )
                    for row in rows
                ],
                RENDITION_SCHEMA,
            ),
            temporary,
            row_group_size=ROWS_PER_GROUP,
        )
        os.replace(temporary, config.data_dir / "renditions" / f"{name}.parquet")
        bar.set_postfix(rejected=rejected)
    pool.close()


def export_renditions(config):
    todo = [
        name
        for name in json.loads((config.data_dir / "targets.json").read_text())["shards"]
        if not (config.data_dir / "renditions" / f"{name}.parquet").exists()
    ]
    if config.renditions and todo:
        world = max(1, torch.cuda.device_count())
        mp.spawn(
            rendition_worker,
            args=(config, todo, world, mp.get_context("spawn").Lock()),
            nprocs=world,
        )


def envelope(audio, rate):
    hop = rate // 1000
    frames = np.lib.stride_tricks.sliding_window_view(audio, hop * 10)[::hop]
    return np.log(np.sqrt((frames**2).mean(1)) + 1e-5)


def lag_ms(target, source, rate, limit=50):
    a, b = envelope(target, rate), envelope(source, rate)
    n = min(len(a), len(b))
    a, b = a[:n] - a[:n].mean(), b[:n] - b[:n].mean()
    return (
        int(
            np.argmax(
                [
                    np.mean(
                        a[max(0, -k) : n - max(0, k)] * b[max(0, k) : n - max(0, -k)]
                    )
                    for k in range(-limit, limit + 1)
                ]
            )
        )
        - limit
    )


def pitch_correlation(target, source, rate):
    a, b = pitch(target, rate)[0], pitch(source, rate)[0]
    n = min(len(a), len(b))
    voiced = (a[:n] > 0) & (b[:n] > 0)
    if voiced.sum() < 20:
        return float("nan")
    return float(np.corrcoef(np.log(a[:n][voiced]), np.log(b[:n][voiced]))[0, 1])


def audit(config, name="pairs", marker="audit.json"):
    path = config.data_dir / marker
    if path.exists():
        return
    rows = []
    for file in sorted((config.data_dir / name).glob("*.parquet")):
        targets = pq.read_table(
            config.data_dir / "pairs" / file.name, columns=["uid", "target"]
        ).to_pydict()
        targets = dict(zip(targets["uid"], targets["target"]))
        rows += [
            dict(row, target=targets[row["uid"]])
            for row in pq.read_table(
                file, columns=["uid", "sources", "kinds"]
            ).to_pylist()
        ]
        if len(rows) >= config.audit_clips:
            break
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in tqdm(rows[: config.audit_clips], desc=f"auditing {name}"):
        target = decode(row["target"])
        for kind, source in zip(row["kinds"], row["sources"]):
            kind = kind.split("/")[0]
            source = decode(source)
            stats[kind]["lag_ms"].append(lag_ms(target, source, config.sample_rate))
            stats[kind]["pitch_correlation"].append(
                pitch_correlation(target, source, config.sample_rate)
            )
    summary = {
        kind: dict(
            count=len(values["lag_ms"]),
            **{
                name: dict(
                    zip(
                        ("p10", "median", "p90"),
                        np.nanpercentile(values[name], [10, 50, 90]).round(3).tolist(),
                    )
                )
                for name in ("lag_ms", "pitch_correlation")
            },
        )
        for kind, values in sorted(stats.items())
    }
    tqdm.write(json.dumps(summary, indent=2))
    path.write_text(json.dumps(summary, indent=2))


def build(config):
    config.data_dir.mkdir(parents=True, exist_ok=True)
    export_targets(config)
    export_pairs(config)
    audit(config)
    export_renditions(config)
    if config.renditions:
        audit(config, "renditions", "renditions.json")


def load_samples(config):
    return [
        dict(r, audio=decode(r["audio"]))
        for r in pq.read_table(config.data_dir / "samples.parquet").to_pylist()
    ]


class PairStream:
    def __init__(self, config, split, rank=0, world=1):
        files = sorted((config.data_dir / "pairs").glob(f"{split}-*.parquet"))
        self.config, self.files = config, files[rank::world] or files
        self.seed = config.seed * 1000 + rank
        self.crop = config.crop_frames * config.hop

    def sample(self, row, rng, rendition=False):
        target = decode(row["target"])
        start = rng.randint(0, max(0, len(target) - self.crop)) if rng else 0
        target = target[start : start + self.crop]
        free = bool(row.get("renditions")) and (
            rng.random() < self.config.rendition_share if rng else rendition
        )
        sources = row["renditions" if free else "sources"]
        source = decode(sources[rng.randrange(len(sources)) if rng else 0])[
            start : start + self.crop
        ]
        if self.config.identity:
            source = target
        return dict(
            target=fit(target, self.crop),
            source=fit(source, self.crop),
            samples=len(target),
            speaker=row["speaker_index"],
            free=int(free),
        )

    def read(self, path):
        rows = pq.read_table(
            path, columns=["uid", "speaker_index", "target", "sources"]
        ).to_pylist()
        extra = self.config.data_dir / "renditions" / path.name
        if self.config.renditions and extra.exists():
            found = pq.read_table(extra, columns=["uid", "sources"]).to_pydict()
            found = dict(zip(found["uid"], found["sources"]))
            for row in rows:
                row["renditions"] = found.get(row["uid"])
        return rows

    def batches(self, batch_size):
        items = queue.Queue(maxsize=batch_size * 4)

        def produce(seed):
            rng = random.Random(seed)
            while True:
                rows = self.read(rng.choice(self.files))
                rng.shuffle(rows)
                for row in rows:
                    items.put(self.sample(row, rng))

        for t in range(self.config.loader_threads):
            threading.Thread(
                target=produce, args=(self.seed * 100 + t,), daemon=True
            ).start()
        while True:
            yield collate([items.get() for _ in range(batch_size)])

    def fixed_batches(self, batch_size, count, rendition=False):
        items = [
            self.sample(row, None, rendition)
            for path in self.files
            for row in self.read(path)
            if row.get("renditions") or not rendition
        ][: batch_size * count]
        return [
            collate(items[i : i + batch_size]) for i in range(0, len(items), batch_size)
        ]


def collate(items):
    return {k: torch.as_tensor(np.stack([it[k] for it in items])) for k in items[0]}


if __name__ == "__main__":
    build(Config())
