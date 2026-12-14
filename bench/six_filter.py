"""Evaluate the streaming gate from the cached full-precision outputs."""

import json
from pathlib import Path

from six_models import app, cache, image, songs, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    cpu=4,
    memory=16384,
    timeout=900,
    scaledown_window=2,
    volumes={"/data": volume},
    retries=0,
)
def score_filter():
    import numpy as np
    import torch
    from quality import score_streamed

    from stemsep.multistem import BleedFilter

    torch.set_num_threads(3)
    rows = {"album": [], "musdb": []}
    for corpus, song, mix, refs in songs():
        with np.load(
            Path(cache) / "sub-A10-b8-o10" / corpus / (song.replace("/", "_") + ".npz")
        ) as f:
            keys = list(f)
            est = torch.stack([torch.from_numpy(f[k]) for k in keys])
        filter_ = BleedFilter()
        pieces = []
        for n in range(0, mix.shape[-1], 79380):
            pieces.append(
                filter_.feed(
                    mix[:, n : n + 79380],
                    est[:, :, n : n + 79380],
                    final=n + 79380 >= mix.shape[-1],
                )
            )
        out = torch.cat(pieces, -1)
        score_streamed(
            rows[corpus],
            song,
            refs,
            44100,
            "stream-filter",
            dict(zip(keys, out, strict=True)),
        )
    return rows


@app.local_entrypoint()
def filtered():
    from six_meter import OUT, meter

    with meter("filter", None, 900):
        (OUT / "filter.json").write_text(
            json.dumps(score_filter.remote(), indent=2) + "\n"
        )
