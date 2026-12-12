"""torch.compile with torch's mega-cache: compile once on an A10, save what
it made with `torch.compiler.save_cache_artifacts`, and load it in fresh
containers with `load_cache_artifacts` before the first call, as a deploy
would.

    modal run bench/compile_cache.py::build    # compile, save to the Volume
    modal run bench/compile_cache.py::cold     # 3 fresh containers: load, first call
    modal run bench/job.py --variant '{"config": {"backend": "compile"}, "compile_cache": true, "workers": 8}'

Results in results/p7/compile-*.json.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from images import image, volume

app = modal.App("stemsep-compile-cache")

CONFIG = dict(overlap=0.10, batch_size=8, precision="fp16", backend="compile")
SONG = "/data/testset/mixture.mp3"


def cache_path(mode: str = CONFIG.get("compile_mode", "max-autotune-no-cudagraphs")) -> str:
    import torch

    return f"/data/compile-cache/{torch.__version__}-{torch.cuda.get_device_name(0).replace(' ', '_')}-{mode}.bin"


def _first_calls(sep) -> dict:
    """The calls a container makes before its first song (stemplayer's warm-
    up, 20 s of noise), then a whole song streamed: every batch shape."""
    import torch

    from stemsep.audio import decode_blocks

    out = {}
    t0 = time.perf_counter()
    sep.separate(torch.randn(2, 44100 * 20) * 0.1, sink=lambda _: None)
    torch.cuda.synchronize()
    out["warm_up_call_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    sep.separate_stream(decode_blocks(SONG), sink=lambda _: None)
    torch.cuda.synchronize()
    out["first_song_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    sep.separate_stream(decode_blocks(SONG), sink=lambda _: None)
    torch.cuda.synchronize()
    out["second_song_s"] = round(time.perf_counter() - t0, 2)
    return out


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, volumes={"/data": volume},
              timeout=3600)  # fmt: skip
def build_cache(mode: str) -> dict:
    import os

    import torch

    from stemsep import Config, Separator

    t0 = time.perf_counter()
    sep = Separator("htdemucs", Config(**CONFIG, compile_mode=mode))
    out = {"mode": mode, "torch": torch.__version__, **_first_calls(sep)}
    out["compile_total_s"] = round(time.perf_counter() - t0, 1)
    t0 = time.perf_counter()
    saved = torch.compiler.save_cache_artifacts()
    assert saved is not None, "nothing to save"
    data, info = saved
    out["save_s"] = round(time.perf_counter() - t0, 2)
    out["cache_mb"] = round(len(data) / 2**20, 1)
    out["artifacts"] = {k: len(v) for k, v in vars(info).items() if isinstance(v, list)}
    path = cache_path(mode)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    volume.commit()
    out["path"] = path
    print(json.dumps(out))
    return out


@app.function(image=image, gpu="A10", cpu=4.0, memory=16384, volumes={"/data": volume},
              timeout=1800, single_use_containers=True)  # fmt: skip
def cold_start(mode: str) -> dict:
    import torch

    from stemsep import Config, Separator

    out = {"mode": mode}
    t0 = time.perf_counter()
    with open(cache_path(mode), "rb") as f:
        data = f.read()
    out["read_s"] = round(time.perf_counter() - t0, 2)
    t0 = time.perf_counter()
    torch.compiler.load_cache_artifacts(data)
    out["load_s"] = round(time.perf_counter() - t0, 2)
    sep = Separator("htdemucs", Config(**CONFIG, compile_mode=mode))
    out.update(_first_calls(sep))
    from torch._dynamo.utils import counters

    out["counters"] = {k: dict(v) for k, v in counters.items() if k in ("inductor", "aot_autograd", "stats")}
    print(json.dumps(out))
    return out


def _write(name: str, result) -> None:
    path = Path(__file__).resolve().parent.parent / "results" / "p7" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")


@app.local_entrypoint()
def build(mode: str = "max-autotune-no-cudagraphs"):
    _write(f"compile-build-{mode}.json", build_cache.remote(mode))


@app.local_entrypoint()
def cold(mode: str = "max-autotune-no-cudagraphs", n: int = 3):
    _write(f"compile-cold-{mode}.json", list(cold_start.map([mode] * n)))
