"""Independent corpus check. uv run modal run bench/album.py
Tom McKenzie, E. Moliner and A. Wright, AlbumDB (2026), CC BY 4.0.
https://zenodo.org/records/19683001 . Group and sum mixed tracks, no masters.
"""

import json
from pathlib import Path

import modal
from images import _base, volume
from roformer import CKPT, SHA, URL
from sub import CODE, WEIGHTS

app = modal.App("stemsep-album-staging")
DATA = "/data/albumdb-audit-19683001"
source = "https://zenodo.org/records/19683001/files/stems_mixed.zip"
archive_md5 = "a6ddc38004047879622542f41ab691ed"


@app.function(
    image=_base.add_local_python_source("images", "roformer", "sub", "stemsep"),
    cpu=4,
    memory=8192,
    volumes={"/data": volume},
    timeout=1400,
)
def prepare():
    import hashlib
    import io
    import urllib.request
    import zipfile

    import numpy as np
    import soundfile as sf

    path = Path("/tmp/mixed.zip")
    urllib.request.urlretrieve(source, path)
    with path.open("rb") as f:
        assert hashlib.file_digest(f, "md5").hexdigest() == archive_md5
    folder = Path(DATA)
    folder.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        files = [
            Path(n)
            for n in z.namelist()
            if n.startswith("stems_mixed/")
            and n.endswith(".wav")
            and not Path(n).name.startswith(".")
        ]
        songs = sorted({f.parent for f in files})
        assert len(songs) == 10
        for song in songs:
            grouped = {}
            for f in files:
                if f.parent != song:
                    continue
                stem = {
                    "vox": "vocals",
                    "bass": "bass",
                    "drums": "drums",
                    "perc": "drums",
                }.get(f.stem.split("_")[0], "other")
                x, sr = sf.read(
                    io.BytesIO(z.read(str(f))), dtype="float32", always_2d=True
                )
                assert sr == 44100 and x.shape[1] in (1, 2)
                if stem not in grouped:
                    grouped[stem] = np.zeros((len(x), 2), dtype="float32")
                grouped[stem] += x
            print(song, grouped.keys(), flush=True)
            np.savez(folder / (song.name + ".npz"), **grouped)
    volume.commit()


image = (
    _base.uv_pip_install(
        f"https://github.com/ArchiMickey/SubRoformer/archive/{CODE}.zip"
    )
    .run_commands(
        f"mkdir -p /models && python -c \"import urllib.request as u; u.urlretrieve('{URL}', '{CKPT}')\" && echo '{SHA}  {CKPT}' | sha256sum -c -"
    )
    .add_local_python_source("images", "roformer", "sub", "audit", "stemsep")
    .add_local_dir(Path(__file__).parent / "reference", "/reference")
)


@app.function(
    image=image,
    gpu="A10",
    region="us",
    cpu=4,
    memory=16384,
    volumes={"/data": volume},
    timeout=1200,
    retries=0,
)
def evaluate(shard: int):
    import numpy as np
    import torch
    from audit import score
    from subroformer.inference.engine import load_separator, separate_audio

    from stemsep import Config, Separator
    from stemsep.audio import resample
    from stemsep.roformer import Hybrid, RoformerConfig, RoformerVocals, load_kim

    model, config = load_separator(device="cuda", revision=WEIGHTS)
    assert config.audio.sample_rate == 48000
    base = Separator("htdemucs", Config(overlap=0.1, batch_size=8, precision="fp16"))
    hybrid = Hybrid(
        base, RoformerVocals(load_kim(CKPT), RoformerConfig(), device="cuda")
    )
    rows = []
    for f in sorted(Path(DATA).glob("*.npz"))[shard::4]:
        with np.load(f) as d:
            refs = {k: torch.from_numpy(d[k].T.copy()) for k in d}
        mix = sum(refs.values())
        for name, sep in [("stream", base), ("cleaner", hybrid)]:
            score(
                rows,
                f.stem,
                refs,
                44100,
                name,
                sep.separate_stream(mix.split(88200, dim=-1), sink=lambda _: None),
            )
        audio = resample(mix.numpy().T, 44100, 48000).T
        out = separate_audio(
            model, audio, config, hop_ratio=2, batch_size=2, amp_dtype=torch.float16
        )
        est = {k: torch.from_numpy(resample(out[k].T, 48000, 44100).T) for k in refs}
        score(rows, f.stem, refs, 44100, "sub", est)

    return rows


@app.local_entrypoint()
def main(prepared: bool = False):
    if not prepared:
        prepare.remote()
    rows = [row for group in evaluate.map(range(4)) for row in group]
    assert len(rows) == 30
    data = {"album": rows, "archive": source, "md5": archive_md5}
    (Path(__file__).resolve().parents[1] / "results/audit/album.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )
