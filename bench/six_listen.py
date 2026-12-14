"""Private paired excerpts. SIX=sub uv run modal run bench/six_listen.py::render --out /tmp/six-ab"""

import os
from pathlib import Path

from six_models import app, image, volume


@app.function(
    image=image.add_local_python_source("six_models"),
    cpu=4,
    memory=16384,
    gpu="A10",
    region="us",
    timeout=300,
    retries=0,
    scaledown_window=2,
    volumes={"/data": volume},
)
def clips(filtered):
    import io

    import soundfile
    import torch

    from stemsep import Config, Separator
    from stemsep.audio import decode
    from stemsep.sub import SubRoformer

    torch.set_num_threads(3)
    mix = decode("/data/testset/mixture.mp3")
    models = [
        Separator("htdemucs", Config(overlap=0.1, batch_size=8, precision="fp16")),
        SubRoformer("/model.safetensors", suppress_bleed=filtered),
    ]
    outs = [
        m.separate_stream(mix.split(92610, -1), sink=lambda _: None) for m in models
    ]
    result = {}
    for label, offset in [
        ("pop", 0),
        ("acoustic", 3000320),
        ("rock", 4800512),
        ("rap", 5700608),
    ]:
        for stem in ("vocals", "drums"):
            wav = torch.cat(
                [out[stem][:, offset + 44100 : offset + 44100 * 5] for out in outs], -1
            )
            buf = io.BytesIO()
            soundfile.write(buf, wav.T.numpy() * 0.5, 44100, format="WAV")
            result[label + "-" + stem] = buf.getvalue()
    return result


@app.local_entrypoint()
def render(out: str, filtered: bool = False):
    from six_meter import meter

    assert os.environ["SIX"] == "sub"
    path = Path(out)
    path.mkdir()
    with meter("listen", "A10", 300):
        for k, v in clips.remote(filtered).items():
            (path / (k + ".wav")).write_bytes(v)
