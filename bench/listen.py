"""uv run modal run bench/listen.py --out /tmp/audition
Private MUSDB excerpts only. Never put audio in results or a PR.
"""

from pathlib import Path

import modal
from roformer import CKPT, DEMUCS, image, volume

app = modal.App("stemsep-listen-staging")


@app.function(
    image=image.add_local_python_source("roformer"),
    region="us",
    gpu="A10",
    cpu=4,
    memory=16384,
    volumes={"/data": volume},
    timeout=600,
)
def render():
    import io

    import soundfile
    import torch

    from stemsep import Config, Separator
    from stemsep.quality import load_fulltracks
    from stemsep.roformer import Hybrid, RoformerConfig, RoformerVocals, load_kim

    base = Separator("htdemucs", Config(**DEMUCS))
    hybrid = Hybrid(
        base, RoformerVocals(load_kim(CKPT), RoformerConfig(), device="cuda")
    )
    clips = {}
    for song, mix, refs, sr in load_fulltracks("/data/fulltracks"):
        if not song.startswith(("AM Contra", "Arise", "Cristina", "BKS - Too Much")):
            continue
        # Select by reference energy only, same start and gain for both.
        n = sr * 4
        power = refs["vocals"].unfold(-1, n, n).square().mean((0, 2))
        start = int(power.argmax()) * n
        parts = []
        for sep in (base, hybrid):
            est = sep.separate_stream(mix.split(2 * sr, dim=-1), sink=lambda _: None)
            parts.append(est["vocals"][:, start : start + n])
        data = io.BytesIO()
        soundfile.write(
            data, torch.cat(parts, dim=-1).numpy().T * 0.5, sr, format="WAV"
        )
        clips[song + "-" + str(start // sr)] = data.getvalue()
    return clips


@app.local_entrypoint()
def main(out: str):
    path = Path(out)
    path.mkdir(exist_ok=False)
    for name, data in render.remote().items():
        (path / (name + ".wav")).write_bytes(data)
