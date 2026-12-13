"""uv run modal run bench/aoti.py. US A10, fixed b8, eager tails."""

import json
import time
import uuid
from pathlib import Path

import modal
from images import TORCH, volume

image = (
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu24.04", add_python="3.11")
    .apt_install("ffmpeg", "g++")
    .uv_pip_install(
        f"torch=={TORCH}",
        f"torchaudio=={TORCH}",
        "demucs==4.0.1",
        "lameenc==1.8.4",
        "soundfile",
        "soxr",
        "numpy",
    )
    .run_commands(
        "python -c \"from demucs.pretrained import get_model; get_model('htdemucs')\""
    )
    .add_local_python_source("stemsep", "images")
)

app = modal.App("stemsep-aoti-staging")
COMMON = {
    "image": image,
    "gpu": "A10",
    "region": "us",
    "cpu": 4,
    "memory": 16384,
    "volumes": {"/data": volume},
    "retries": 0,
}


@app.function(**COMMON, timeout=1200)
def build(path):
    import torch

    from stemsep import Config, Separator
    from stemsep.model import example_inputs

    sep = Separator("htdemucs", Config(precision="fp16", overlap=0.1, batch_size=8))
    args = example_inputs(sep.bag.models[0], 8, device="cuda")

    class Half(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.core = sep._cores[0]

        def forward(self, x, xt):
            with torch.autocast("cuda", dtype=torch.float16):
                return self.core(x, xt)

    start = time.perf_counter()
    with torch.no_grad():
        export = torch.export.export(Half().eval(), args, strict=False)
        torch._inductor.aoti_compile_and_package(export, package_path=path)
    volume.commit()
    return {"build_s": time.perf_counter() - start, "size": Path(path).stat().st_size}


@app.function(**COMMON, timeout=300)
def measure(path):
    import torch

    from stemsep import Config, Separator, audio
    from stemsep.quality import sdr

    sep = Separator("htdemucs", Config(precision="fp16", overlap=0.1, batch_size=8))
    eager = sep._cores[0]
    start = time.perf_counter()
    compiled = torch._inductor.aoti_load_package(path)
    load = time.perf_counter() - start

    def core(x, xt):
        if len(x) != 8:
            return eager(x, xt)
        return compiled(x.contiguous(), xt.contiguous())

    def job():
        start = time.perf_counter()
        enc = audio.ParallelMP3(sep.sources, 44100, 2, gain=0.5, workers=8)
        try:
            est = sep.separate_stream(
                audio.decode_blocks("/data/testset/mixture.mp3"), sink=enc.feed
            )
            sep_s = time.perf_counter() - start
            enc.finish(est)
            return {"separate_s": sep_s, "total_s": time.perf_counter() - start}, est
        finally:
            enc.close()

    sep._cores[0] = core
    first, out = job()
    runs = [job()[0] for _ in range(5)]
    sep._cores[0] = eager
    _, ref = job()
    return {
        "load_s": load,
        "first": first,
        "runs": runs,
        "parity": {k: sdr(v, out[k]) for k, v in ref.items()},
    }


@app.local_entrypoint()
def main():
    path = "/data/audit-" + uuid.uuid4().hex + ".pt2"
    result = {"path": path}
    try:
        result.update(build.remote(path))
        result.update(measure.remote(path))
    except Exception as e:
        result["error"] = str(e)[:1500]
        raise
    finally:
        out = Path(__file__).resolve().parents[1] / "results/audit/aoti.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
