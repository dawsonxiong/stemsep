"""CPU evaluation on cached float32 estimates. SIX=scnet uv run modal run bench/six_blend.py"""

import json
from pathlib import Path

from six_models import app, cache, image, songs, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    cpu=4,
    memory=16384,
    timeout=1400,
    volumes={"/data": volume},
    scaledown_window=2,
    retries=0,
)
def blend(tags, corpus):
    import numpy as np
    import torch
    from quality import score_streamed

    torch.set_num_threads(3)
    rows = []
    for group, song, mix, refs in songs(corpus):
        if group != corpus:
            continue
        predictions = {}
        for tag in tags:
            path = Path(cache) / tag / corpus / (song.replace("/", "_") + ".npz")
            with np.load(path) as data:
                predictions[tag] = {k: torch.from_numpy(data[k]) for k in data}
            score_streamed(rows, song, refs, 44100, tag, predictions[tag])
        for i, a in enumerate(tags):
            for b in tags[i + 1 :]:
                x, y = predictions[a], predictions[b]
                if len(x) == 1 or len(y) == 1:
                    if len(x) == 1:
                        x, y = y, x
                    if len(x) == 1:
                        continue
                    out = dict(x)
                    out["vocals"] = (x["vocals"] + y["vocals"]) * 0.5
                    out["other"] = mix - out["vocals"] - x["bass"] - x["drums"]
                else:
                    out = {k: (x[k] + y[k]) * 0.5 for k in x}
                score_streamed(rows, song, refs, 44100, a + "+" + b, out)
    return rows


@app.local_entrypoint()
def combine(tags: str, corpus: str = "musdb"):
    from six_meter import OUT, meter

    assert corpus in ("musdb", "album")
    with meter("blend-" + corpus, None, 1400):
        result = blend.remote(tags.split(","), corpus)
        (
            OUT
            / (("grid-" if len(tags.split(",")) == 1 else "blend-") + corpus + ".json")
        ).write_text(json.dumps({"blend": result}, indent=2, allow_nan=False) + "\n")
