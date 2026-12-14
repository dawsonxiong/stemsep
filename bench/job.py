"""The separation job as stemplayer runs it, without the network: a song
decoded block by block (`decode_blocks`) into `separate_stream`, its stems
encoded as they come off the GPU (`StreamingMP3`, stored 6 dB down), then
`finish`. Warm, median of REPEATS, on an A10 with stemplayer's 4 cores.

    modal run bench/job.py --variant '{}' --out p7/baseline.json
    modal run bench/job.py --variant '{"quality": 7}' --out p7/q7.json

Per song it reports:
- `total_s`: from opening the file to the last stem's MP3;
- `separate_s`: until `separate_stream` returns;
- `tail_s`: what encoding adds after that (`finish`);
- `first_bytes_s`: when any stem emitted bytes. Each raw run also has
  `first_by_stem_s` and `all_first_s` (last stem to start, if all four started).

A variant is a JSON object:
- `config`: stemsep.Config overrides (default stemplayer's SEPARATOR_CONFIG);
- `quality`: LAME's -q (default audio.QUALITY);
- `workers`: encoder threads per job for `ParallelMP3` (default: StreamingMP3);
- `segment_s`: seconds per parallel segment (set 15 to match stemplayer);
- `first_segment`: seconds in the first parallel segment (default 6);
- `block_s`: decoded seconds per block (default 2);
- `gpu`: US A10, L40S or H100;
- `cpu`: cores for the container (default 4, as production);
- `compile_cache`: load bench/compile_cache.py's mega-cache first.
"""

from __future__ import annotations

import json
import statistics
import time
from pathlib import Path

import modal

from images import image, volume

app = modal.App("stemsep-job-staging")
image = image.add_local_python_source("compile_cache")

REPEATS = 5
SONGS = {
    # The 245 s set every earlier timing used: MUSDB clips spliced together.
    "testset": "/data/testset/mixture.mp3",
    # A whole MUSDB18-HQ rock song, as a 320 kbps MP3 (made here with ffmpeg).
    "arise": "/data/fulltracks/arise-run-run-run/mixture.wav",
}
SEPARATOR_CONFIG = dict(overlap=0.10, batch_size=8, precision="fp16")


def _mp3(path: str) -> str:
    """`path` as an MP3, as most uploads are."""
    import subprocess

    if path.endswith(".mp3"):
        return path
    out = "/tmp/" + Path(path).parent.name + ".mp3"
    if not Path(out).exists():
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", path,
                        "-b:a", "320k", out], check=True)  # fmt: skip
    return out


@app.function(image=image, gpu="A10", region="us", cpu=4.0, memory=8192, volumes={"/data": volume},
              timeout=1800)  # fmt: skip
def run(variant: dict) -> dict:
    import os

    import torch

    from stemsep import Config, Separator, audio

    if variant.get("compile_cache"):
        from compile_cache import cache_path

        with open(cache_path(variant.get("config", {}).get("compile_mode", "max-autotune-no-cudagraphs")), "rb") as f:
            torch.compiler.load_cache_artifacts(f.read())
    sep = Separator("htdemucs", Config(**{**SEPARATOR_CONFIG, **variant.get("config", {})}))
    sources = sep.sources
    quality = variant.get("quality", audio.QUALITY)

    def encoder(on_data):
        if variant.get("workers"):
            return audio.ParallelMP3(
                sources, 44100, 2, quality=quality, gain=0.5, on_data=on_data,
                first_segment=variant.get("first_segment", 6.0),
                workers=variant["workers"], segment=variant.get("segment_s", 20.0),
            )  # fmt: skip
        return audio.StreamingMP3(sources, 44100, 2, quality=quality, gain=0.5, on_data=on_data)

    def job(path: str) -> dict:
        first: dict[str, float] = {}

        def on_data(name: str, _chunk: bytes) -> None:
            first.setdefault(name, time.perf_counter() - t0)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        enc = encoder(on_data)
        stems = sep.separate_stream(
            audio.decode_blocks(path, seconds=variant.get("block_s", 2.0)), sink=enc.feed
        )
        separated = time.perf_counter() - t0
        mp3s = enc.finish(stems)
        total = time.perf_counter() - t0
        return {
            "total_s": total,
            "separate_s": separated,
            "tail_s": total - separated,
            "first_bytes_s": min(first.values()) if first else None,
            "all_first_s": max(first.values()) if len(first) == len(sources) else None,
            "first_by_stem_s": first,
            "bytes": sum(len(b) for b in mp3s.values()),
        }

    torch.cuda.reset_peak_memory_stats()
    out = {"variant": variant, "cpus": len(os.sched_getaffinity(0)),
           "device": torch.cuda.get_device_name(0), "songs": {}}  # fmt: skip
    for name, path in SONGS.items():
        path = _mp3(path)
        job(path)  # warm: every batch shape, and the encoders' first allocations
        runs = [job(path) for _ in range(REPEATS)]
        out["songs"][name] = {
            k: round(statistics.median(r[k] for r in runs), 3)
            for k in ("total_s", "separate_s", "tail_s", "first_bytes_s")
            if all(r[k] is not None for r in runs)
        } | {
            "runs": runs,
            "total_runs_s": [round(r["total_s"], 3) for r in runs],
            "bytes": runs[0]["bytes"],
            "seconds": round(audio.decode(path).shape[-1] / 44100, 1),
        }
        print(name, json.dumps(out["songs"][name]))
    out["peak_bytes"] = torch.cuda.max_memory_allocated()
    return out


@app.local_entrypoint()
def main(variant: str = "{}", out: str = ""):
    v = json.loads(variant)
    gpu = v.get("gpu", "A10")
    assert gpu in ("A10", "L40S", "H100")
    result = run.with_options(gpu=gpu, cpu=float(v.get("cpu", 4))).remote(v)
    print(json.dumps(result, indent=2))
    if out:
        path = Path(__file__).resolve().parent.parent / "results" / out
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2) + "\n")
        print(f"wrote {path}")
