"""Research only. uv run modal run bench/sub.py"""

import json
import time
from pathlib import Path

import modal
from images import _base, volume

app = modal.App("stemsep-sub-staging")
CODE = "bf4e35aff7905c8cd43b8d7365ffd1bcc7d1df02"
WEIGHTS = "391ad82f0db325724fcefd40850d51ae27a9c115"
image = (
    _base.uv_pip_install(
        f"https://github.com/ArchiMickey/SubRoformer/archive/{CODE}.zip"
    )
    .add_local_python_source("stemsep", "images", "audit", "roformer")
    .add_local_dir(Path(__file__).parent / "reference", "/reference")
)


@app.function(
    image=image,
    region="us",
    gpu="A10",
    cpu=4,
    memory=16384,
    volumes={"/data": volume},
    timeout=1500,
    retries=0,
)
def evaluate():
    import torch
    from audit import score
    from subroformer.inference.engine import load_separator, separate_audio

    from stemsep.audio import decode, resample
    from stemsep.quality import load_fulltracks

    model, config = load_separator(device="cuda", revision=WEIGHTS)
    assert config.audio.sample_rate == 48000

    def run(mix):
        audio = resample(mix.numpy().T, 44100, 48000).T
        out = separate_audio(
            model, audio, config, hop_ratio=2, batch_size=2, amp_dtype=torch.float16
        )
        est = {
            k: torch.from_numpy(resample(v.T, 48000, 44100).T) for k, v in out.items()
        }
        assert all(
            x.shape == mix.shape and torch.isfinite(x).all() for x in est.values()
        )
        return est

    wav = decode("/data/testset/mixture.mp3")
    runs = []
    for _ in range(6):
        start = time.perf_counter()
        run(wav)
        runs.append(time.perf_counter() - start)
        print(runs[-1], flush=True)
    rows = []
    for song, mix, refs, sr in load_fulltracks("/data/fulltracks"):
        score(rows, song, refs, sr, "sub", run(mix))
    return {
        "rows": rows,
        "cold_inference": runs[0],
        "warm": runs[1:],
        "peak_bytes": torch.cuda.max_memory_allocated(),
        "code": CODE,
        "weights": WEIGHTS,
    }


@app.local_entrypoint()
def main():
    data = evaluate.remote()
    assert len(data["rows"]) == 12
    path = Path(__file__).resolve().parents[1] / "results/audit/sub.json"
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
