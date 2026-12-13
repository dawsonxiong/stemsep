"""SIX=sub uv run modal run bench/six_speed.py::speed"""

import json
import os
import time

from six_models import app, image, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    gpu="H100",
    cpu=4,
    memory=8192,
    region="us",
    timeout=360,
    scaledown_window=2,
    max_containers=1,
    retries=0,
    volumes={"/data": volume},
)
def compare(filtered):
    import torch

    from stemsep.audio import ParallelMP3, decode_blocks
    from stemsep.quality import sdr
    from stemsep.sub import SubRoformer

    torch.set_num_threads(3)
    sep = SubRoformer("/model.safetensors", suppress_bleed=filtered)
    mask = sep.model.predict_mask
    graph = None

    def captured(x):
        nonlocal graph
        if len(x) != 8:
            return mask(x)
        if graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                buf = x.clone()
                for _ in range(3):
                    mask(buf)
            torch.cuda.current_stream().wait_stream(stream)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out = mask(buf)
            graph = (g, buf, out)
        g, buf, out = graph
        buf.copy_(x)
        g.replay()
        return out.clone()

    def job():
        first = {}
        events = []
        start = time.perf_counter()
        enc = ParallelMP3(
            sep.sources,
            44100,
            2,
            gain=0.5,
            workers=8,
            first_segment=0.8,
            on_data=lambda k, v: first.setdefault(k, time.perf_counter() - start),
        )

        def sink(d):
            events.append([time.perf_counter() - start, len(d["vocals"][0])])
            enc.feed(d)

        try:
            est = sep.separate_stream(
                decode_blocks("/data/testset/mixture.mp3", seconds=2.1), sink=sink
            )
            separate = time.perf_counter() - start
            mp3 = enc.finish(est)
            return {
                "events": events,
                "first": first,
                "separate": separate,
                "total": time.perf_counter() - start,
                "lengths": {k: len(v) for k, v in mp3.items()},
            }, est
        finally:
            enc.close()

    first, baseline = job()
    data = {"first": first, "runs": []}
    for mode in ["eager", "graph"]:
        try:
            if mode == "graph":
                sep.model.predict_mask = captured
                data["capture"] = job()[0]
            for _ in range(5):
                row, out = job()
                row["mode"] = mode
                row["parity"] = {k: sdr(v, out[k]) for k, v in baseline.items()}
                data["runs"].append(row)
                print(mode, row["total"], row["first"], flush=True)
        except (RuntimeError, ValueError, TypeError, AssertionError) as e:
            data["error"] = repr(e)[:500]
            break
    data["peak"] = torch.cuda.max_memory_allocated()
    return data


@app.local_entrypoint()
def speed(filtered: bool = False):
    from six_meter import OUT, meter

    assert os.environ["SIX"] == "sub"
    with meter("stream-graph", "H100", 360, memory=8):
        data = compare.remote(filtered)
        (OUT / ("stream-filtered.json" if filtered else "stream.json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
