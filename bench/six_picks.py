"""Second round. Compare fixed specialist picks with the two-model blend."""

import json
from pathlib import Path

from six_models import app, cache, image, songs, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    cpu=4,
    memory=16384,
    timeout=1200,
    volumes={"/data": volume},
    scaledown_window=2,
    retries=0,
)
def picks():
    import numpy as np
    import torch
    from quality import score_streamed

    torch.set_num_threads(3)
    rows = {"musdb": [], "album": []}
    for corpus, song, mix, refs in songs():

        def read(tag, corpus=corpus, song=song):
            path = Path(cache) / tag / corpus / (song.replace("/", "_") + ".npz")
            with np.load(path) as f:
                return {k: torch.from_numpy(f[k]) for k in f}

        a = read("scnet-A10-b2-o10")
        b = read("bs-A10-b2-o10")
        s = read("sub-A10-b8-o25")
        ten = read("sub-A10-b8-o10")
        for mode in ("picks", "three", "soft", "soft-single"):
            out = {}
            for k in s:
                if mode == "soft-single":
                    out[k] = ten[k]
                elif mode == "picks":
                    out[k] = {
                        "vocals": s[k],
                        "drums": (b[k] + s[k]) / 2,
                        "bass": (a[k] + b[k]) / 2,
                        "other": (s[k] * 2 + a[k]) / 3,
                    }[k]
                else:
                    out[k] = (
                        (s[k] * 2 + a[k] + b[k]) / 4
                        if k != "vocals"
                        else (s[k] * 3 + a[k]) / 4
                    )
            if mode.startswith("soft"):
                # Attenuate very quiet estimates relative to the mixture.
                def power(x):
                    return torch.nn.functional.avg_pool1d(
                        x.square().mean(0).view(1, 1, -1), 4410, 4410, ceil_mode=True
                    )

                floor = power(mix) * 0.0004
                for k, x in out.items():
                    p = power(x)
                    gain = p / (p + floor + 1e-12)
                    out[k] = (
                        x
                        * torch.nn.functional.interpolate(
                            gain, size=x.shape[-1], mode="linear", align_corners=False
                        )[0]
                    )
            score_streamed(rows[corpus], song, refs, 44100, mode, out)
    return rows


@app.local_entrypoint()
def run():
    from six_meter import OUT, meter

    with meter("picks", None, 1200):
        (OUT / "picks.json").write_text(
            json.dumps(picks.remote(), indent=2, allow_nan=False) + "\n"
        )
