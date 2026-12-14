"""SIX=sub COMPETE=1 uv run modal run bench/six_compete.py::race"""

import json
import time

from six_models import app, image, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    gpu="H100",
    region="us",
    cpu=4,
    memory=16384,
    timeout=560,
    retries=0,
    scaledown_window=2,
    volumes={"/data": volume},
)
def compare(retry):
    from concurrent.futures import ThreadPoolExecutor

    import torch
    from six_models import load

    from stemsep.audio import decode
    from stemsep.quality import sdr
    from stemsep.sub import SubRoformer

    torch.set_num_threads(2)
    wav = decode("/data/testset/mixture.mp3")
    sub = SubRoformer("/model.safetensors", suppress_bleed=False)
    sc = load(2, 0.10, "scnet")
    torch.cuda.synchronize()

    def one(sep):
        with torch.cuda.stream(torch.cuda.Stream()):
            return sep.separate_stream(wav.split(92610, -1), sink=lambda _: None)

    data = {}
    with ThreadPoolExecutor(2) as pool:

        def both():
            a, b = pool.submit(one, sub), pool.submit(one, sc)
            x, y = a.result(), b.result()
            return {k: (x[k] + y[k]) * 0.5 for k in x}

        if retry:
            base = one(sub)
        for key, func in (
            []
            if retry
            else [("sub", lambda: one(sub)), ("sc", lambda: one(sc)), ("both", both)]
        ):
            data[key] = []
            for _ in range(6):
                t = time.perf_counter()
                out = func()
                data[key].append(time.perf_counter() - t)
            print(key, data[key], flush=True)
            if key == "sub":
                base = out
    try:
        from torchao.quantization import (
            Float8DynamicActivationFloat8WeightConfig,
            quantize_,
        )

        def eligible(m, fqn):
            return (
                isinstance(m, torch.nn.Linear)
                and min(m.in_features, m.out_features) >= 256
                and not (m.in_features % 16 or m.out_features % 16)
            )

        data["layers"] = sum(eligible(m, n) for n, m in sub.model.named_modules())
        if retry:
            for n, m in sub.model.named_modules():
                if eligible(m, n):
                    m.half()
        quantize_(
            sub.model, Float8DynamicActivationFloat8WeightConfig(), filter_fn=eligible
        )
        data["fp8"] = []
        for _ in range(6):
            t = time.perf_counter()
            out = one(sub)
            data["fp8"].append(time.perf_counter() - t)
        data["parity"] = {k: sdr(v, out[k]) for k, v in base.items()}
    except (RuntimeError, ValueError, TypeError, AssertionError) as e:
        data["error"] = repr(e)[:400]
    return data


@app.local_entrypoint()
def race(retry: bool = False):
    from six_meter import OUT, meter

    with meter("fp8-retry" if retry else "competition", "H100", 560):
        (OUT / ("fp8.json" if retry else "competition.json")).write_text(
            json.dumps(compare.remote(retry), indent=2) + "\n"
        )
