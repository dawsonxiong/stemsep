"""Mel-Band RoFormer vocals (Kim's checkpoint) on an A10: parity with
ZFTurbo's code, speed per setting, and quality of the hybrid against
HTDemucs alone on full MUSDB18-HQ songs.

    modal run bench/roformer.py::parity
    modal run bench/roformer.py::speed
    modal run bench/roformer.py::quality

Results in results/p7/roformer-*.json.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import modal

from images import _base, volume

app = modal.App("stemsep-roformer")

CKPT = "/models/MelBandRoformer.ckpt"
SHA = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
URL = ("https://huggingface.co/KimberleyJSN/melbandroformer/resolve/"
       "ac9b0614ab3cd7f77219e18ba494dfd93956c348/MelBandRoformer.ckpt")  # fmt: skip
image = (
    _base.uv_pip_install("beartype", "rotary-embedding-torch", "einops", "librosa")
    .run_commands(f"mkdir -p /models && python -c \"import urllib.request as u; u.urlretrieve('{URL}', '{CKPT}')\" && echo '{SHA}  {CKPT}' | sha256sum -c -")
    .add_local_dir(Path(__file__).parent / "reference", "/reference")
    .add_local_python_source("stemsep", "images")
)
SONG = "/data/testset/mixture.mp3"
DEMUCS = dict(overlap=0.10, batch_size=8, precision="fp16")


def _write(name: str, result) -> None:
    path = Path(__file__).resolve().parent.parent / "results" / "p7" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1800)
def check_parity() -> dict:
    import sys

    import librosa
    import torch

    sys.path.insert(0, "/reference")
    from mel_band_roformer import MelBandRoformer as Reference

    from stemsep.audio import decode
    import copy

    from stemsep.profile import NullProfiler
    from stemsep.roformer import KIM_CONFIG, RoformerConfig, RoformerVocals, load_kim, mel_bands

    out = {}
    lib = torch.from_numpy(librosa.filters.mel(sr=44100, n_fft=2048, n_mels=60))
    lib[0][0] = lib[-1][-1] = 1.0
    out["mel bands match librosa"] = bool(torch.equal(lib > 0, mel_bands(44100, 2048, 60)))

    state = torch.load(CKPT, map_location="cpu", weights_only=True)
    out["checkpoint keys"] = len(state)
    out["has gates"] = any(".to_gates." in k for k in state)
    ref = Reference(**KIM_CONFIG).eval()
    missing, unexpected = ref.load_state_dict(state, strict=False)
    out["reference missing/unexpected"] = [list(missing)[:5], list(unexpected)[:5]]
    ref.cuda()
    ours = load_kim(CKPT).cuda()

    mix = decode(SONG)[:, 44100 * 60 : 44100 * 60 + 352800][None].cuda()
    with torch.inference_mode():
        a = ref(mix)
        b = ours(mix)[:, 0]
        stft, x = ours.pre(mix)
        c = ours.post(stft, _half(ours, x), mix.shape[-1])[:, 0]
        # As RoformerVocals runs it: the weights cast to half, no autocast.
        d = RoformerVocals(copy.deepcopy(ours), RoformerConfig(precision="fp16"))._run(
            mix, NullProfiler())[:, None]
    from stemsep.quality import sdr

    out["fp32 vs reference: max abs diff"] = float((a - b).abs().max())
    out["fp32 vs reference: SDR dB"] = round(sdr(a[0].cpu(), b[0].cpu()), 1)
    out["fp16 autocast vs fp32: SDR dB"] = round(sdr(b[0].cpu(), c[0].cpu()), 1)
    out["fp16 weights vs fp32: SDR dB"] = round(sdr(b[0].cpu(), d[0, 0].cpu()), 1)
    print(json.dumps(out, indent=1))
    return out


def _half(model, x):
    import torch

    with torch.autocast("cuda", dtype=torch.float16):
        return model.core(x)


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, volumes={"/data": volume},
              timeout=3600)  # fmt: skip
def measure_speed(configs: list[dict]) -> list[dict]:
    import torch

    from stemsep import Config, Separator
    from stemsep.audio import ParallelMP3, decode, decode_blocks
    from stemsep.quality import sdr
    from stemsep.roformer import Hybrid, RoformerConfig, RoformerVocals, load_kim

    model = load_kim(CKPT)
    demucs = Separator("htdemucs", Config(**DEMUCS))
    wav = decode(SONG)
    rows, reference = [], None
    for cfg in configs:
        name = cfg.pop("name")
        try:
            vocals = RoformerVocals(model, RoformerConfig(**cfg), device="cuda")
            t0 = time.perf_counter()
            vocals.separate(wav)  # warm, and compile
            torch.cuda.synchronize()
            first = time.perf_counter() - t0
            torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                v = vocals.separate(wav)
                torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
            if reference is None:
                reference = v
            row = {"name": name, **cfg, "first_call_s": round(first, 2),
                   "vocals_s": round(statistics.median(times), 3),
                   "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                   "sdr_vs_first_row": round(sdr(reference, v), 1)}  # fmt: skip

            # The whole job, as bench/job.py times it, with the hybrid.
            hybrid = Hybrid(demucs, vocals)

            def job():
                first_bytes = []
                t0 = time.perf_counter()
                enc = ParallelMP3(hybrid.sources, 44100, 2, gain=0.5, workers=8,
                                  on_data=lambda n, c: first_bytes.append(time.perf_counter() - t0))  # fmt: skip
                stems = hybrid.separate_stream(decode_blocks(SONG), sink=enc.feed)
                sep = time.perf_counter() - t0
                enc.finish(stems)
                return time.perf_counter() - t0, sep, min(first_bytes)

            job()
            runs = [job() for _ in range(3)]
            row["job_s"] = round(statistics.median(r[0] for r in runs), 3)
            row["job_separate_s"] = round(statistics.median(r[1] for r in runs), 3)
            row["job_first_bytes_s"] = round(statistics.median(r[2] for r in runs), 3)
        except Exception as e:
            import traceback

            row = {"name": name, **cfg, "error": traceback.format_exc()[-1500:]}
        print(json.dumps(row))
        rows.append(row)
        torch.cuda.empty_cache()
    return rows


@app.function(image=image, gpu="A10", cpu=4.0, memory=32768, volumes={"/data": volume},
              timeout=3 * 3600)  # fmt: skip
def measure_quality(configs: list[dict], tracks: int) -> dict:
    import torch

    from stemsep import Config, Separator
    from stemsep.quality import load_fulltracks, report
    from stemsep.roformer import Hybrid, RoformerConfig, RoformerVocals, load_kim

    model = load_kim(CKPT)
    demucs = Separator("htdemucs", Config(**DEMUCS))
    systems = {"htdemucs (production)": None}
    for cfg in configs:
        name = cfg.pop("name")
        systems[name] = Hybrid(demucs, RoformerVocals(model, RoformerConfig(**cfg), device="cuda"))
    per_song: dict[str, list] = {n: [] for n in systems}
    for i, (song, mix, stems, sr) in enumerate(load_fulltracks("/data/fulltracks")):
        if i >= tracks:
            break
        blocks = lambda: (mix[:, k : k + 88200] for k in range(0, mix.shape[-1], 88200))  # noqa: E731
        for name, sep in systems.items():
            est = (demucs if sep is None else sep).separate_stream(blocks())
            r = report(stems, est, sr)
            per_song[name].append({"song": song, **{s: round(r["stems"][s]["sdr"], 3) for s in stems}})
        print(song, {n: per_song[n][-1] for n in per_song})
        torch.cuda.empty_cache()

    summary = {}
    base = per_song["htdemucs (production)"]
    for name, rows in per_song.items():
        summary[name] = {}
        for s in ("vocals", "drums", "bass", "other"):
            vals = [r[s] for r in rows]
            deltas = [r[s] - b[s] for r, b in zip(rows, base)]
            summary[name][s] = {"median_sdr": round(statistics.median(vals), 3),
                                "mean_delta_vs_htdemucs": round(statistics.mean(deltas), 3)}  # fmt: skip
    return {"summary": summary, "per_song": per_song}


@app.local_entrypoint()
def parity():
    _write("roformer-parity.json", check_parity.remote())


SPEED = [
    {"name": "fp32 ov2 b4", "precision": "fp32", "overlap": 0.5, "batch_size": 4},
    {"name": "fp16 ov2 b4", "precision": "fp16", "overlap": 0.5, "batch_size": 4},
    {"name": "bf16 ov2 b4", "precision": "bf16", "overlap": 0.5, "batch_size": 4},
    {"name": "fp16 ov2 b8", "precision": "fp16", "overlap": 0.5, "batch_size": 8},
    {"name": "fp16 ov4 b4", "precision": "fp16", "overlap": 0.75, "batch_size": 4},
]


@app.local_entrypoint()
def speed(configs_json: str = "", out: str = "roformer-speed.json"):
    configs = json.loads(configs_json) if configs_json else SPEED
    _write(out, measure_speed.remote(configs))


@app.local_entrypoint()
def quality(tracks: int = 12, configs_json: str = "", out: str = "roformer-quality.json"):
    configs = [
        {"name": "hybrid fp16 ov2", "precision": "fp16", "overlap": 0.5},
        {"name": "hybrid fp16 ov4", "precision": "fp16", "overlap": 0.75},
    ]
    if configs_json:
        configs = json.loads(configs_json)
    _write(out, measure_quality.remote(configs, tracks))


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1800)
def profile_stages(batch: int, precision: str) -> dict:
    """Seconds per stage for one batch of 8 s chunks, synchronized."""
    import torch

    from stemsep.audio import decode
    from stemsep.roformer import load_kim

    model = load_kim(CKPT).cuda()
    wav = decode(SONG)[:, : 352800 * batch].reshape(2, batch, -1).transpose(0, 1).contiguous().cuda()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(precision)
    ac = (lambda: torch.autocast("cuda", dtype=dtype)) if dtype else (lambda: torch.autocast("cuda", enabled=False))
    out: dict[str, float] = {}

    def t(name, fn):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        out[name] = out.get(name, 0.0) + time.perf_counter() - t0
        return r

    with torch.inference_mode():
        for rep in range(4):
            if rep == 1:
                out.clear()
            stft, x = t("stft", lambda: model.pre(wav))
            with ac():
                x = t("band_split", lambda: model.band_split(x))
                b, tt, f, d = x.shape
                for time_tf, freq_tf in model.layers:
                    x = t("time_transformer", lambda: time_tf(x.transpose(1, 2).reshape(b * f, tt, d)).reshape(b, f, tt, d).transpose(1, 2))
                    x = t("freq_transformer", lambda: freq_tf(x.reshape(b * tt, f, d)).reshape(b, tt, f, d))
                masks = t("mask_estimator", lambda: torch.stack([m(x) for m in model.mask_estimators], dim=1))
            t("istft", lambda: model.post(stft, masks, wav.shape[-1]))
    return {k: round(v / 3, 4) for k, v in out.items()} | {"batch": batch, "precision": precision}


@app.local_entrypoint()
def profile(batch: int = 4, precision: str = "fp16"):
    print(json.dumps(profile_stages.remote(batch, precision), indent=1))


@app.function(image=image, gpu="A10", volumes={"/data": volume}, timeout=1800)
def kernel_table(batch: int) -> str:
    """The GPU kernels one fp16 batch spends its time in."""
    import torch
    from torch.profiler import ProfilerActivity, profile

    from stemsep.audio import decode
    from stemsep.profile import NullProfiler
    from stemsep.roformer import RoformerConfig, RoformerVocals, load_kim

    model = RoformerVocals(load_kim(CKPT), RoformerConfig(precision="fp16"))
    wav = decode(SONG)[:, : 352800 * batch].reshape(2, batch, -1).transpose(0, 1).contiguous().cuda()

    def run():
        with torch.inference_mode():
            model._run(wav, NullProfiler())
        torch.cuda.synchronize()

    run()
    with profile(activities=[ProfilerActivity.CUDA, ProfilerActivity.CPU]) as prof:
        run()
    return prof.key_averages().table(sort_by="cuda_time_total", row_limit=30)


@app.local_entrypoint()
def kernels(batch: int = 4):
    print(kernel_table.remote(batch))

