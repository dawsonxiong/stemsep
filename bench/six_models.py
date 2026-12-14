"""SIX=scnet uv run --locked modal run bench/six_models.py [--gpu A10 --batch 2 --overlap 0.1]"""

import json
import os
import time
from pathlib import Path

import modal
from images import _base, volume

name = os.environ.get("SIX", "scnet")
app = modal.App("stemsep-six-staging")
cache = "/data/six-outputs"
album = "/data/albumdb-audit-19683001"


def checked(asset, path):
    url, digest = asset["url"], asset["sha256"]
    assert len(digest) == 64
    return f"""python -c "import urllib.request as u; u.urlretrieve('{url}','{path}')" && echo '{digest}  {path}' | sha256sum -c -"""


def make_image():
    meta = json.loads(Path(__file__).with_name("checkpoints.json").read_text())
    img = _base.uv_pip_install(
        "ml-collections",
        "pyyaml",
        "beartype",
        "einops",
        "rotary-embedding-torch",
        "librosa",
    )
    if name in ("scnet", "mdx", "bs", "mel"):
        archive = meta["implementation"]["files"][0]
        img = img.run_commands(
            checked(archive, "/tmp/code.tgz")
            + " && mkdir /ms && tar -xzf /tmp/code.tgz --strip-components=1 -C /ms"
        )
        assert len(meta[name]["files"]) == 2
        for a in meta[name]["files"]:
            img = img.run_commands(checked(a, "/model." + a["url"].split(".")[-1]))
    elif name == "sub":
        img = img.uv_pip_install(
            "https://github.com/ArchiMickey/SubRoformer/archive/bf4e35aff7905c8cd43b8d7365ffd1bcc7d1df02.zip"
        ).run_commands(checked(meta["sub"]["files"][0], "/model.safetensors"))
        if os.getenv("COMPETE"):
            img = img.uv_pip_install("torchao==0.17.0").run_commands(
                checked(meta["implementation"]["files"][0], "/tmp/code.tgz")
                + " && mkdir /ms && tar -xzf /tmp/code.tgz --strip-components=1 -C /ms"
            )
            for a in meta["scnet"]["files"]:
                img = img.run_commands(checked(a, "/model." + a["url"].split(".")[-1]))
    elif name == "ft":
        files = meta["ft"]["files"]
        assert len(files) == 4
        img = img.run_commands(
            *[
                f"""echo '{a["sha256"]}  /root/.cache/torch/hub/checkpoints/{a["url"].split("/")[-1]}' | sha256sum -c -"""
                for a in files
            ]
        )
    else:
        raise ValueError(name)
    return (
        img.env({"SIX": name})
        .add_local_python_source("stemsep", "images", "audit", "roformer", "quality")
        .add_local_dir(Path(__file__).parent / "reference", "/reference")
    )


image = make_image() if modal.is_local() else _base


def load(batch, overlap, name=name):
    import sys

    import torch

    from stemsep.multistem import MultiStem

    if name == "ft":
        from stemsep import Config, Separator

        return Separator(
            "htdemucs_ft", Config(overlap=overlap, precision="fp16", batch_size=batch)
        )
    if name == "sub":
        from subroformer.inference.engine import load_separator

        net, cfg = load_separator(
            checkpoint_path="/model.safetensors", device="cuda", local_files_only=True
        )
        sources = list(cfg.training.instruments)
        n = cfg.audio.chunk_size
    else:
        import yaml
        from ml_collections import ConfigDict

        sys.path.insert(0, "/ms")
        cfg = ConfigDict(
            yaml.load(Path("/model.yaml").read_text(), Loader=yaml.FullLoader)
        )
        if name == "scnet":
            from models.scnet import SCNet

            net = SCNet(**cfg.model)
        elif name == "mdx":
            from models.mdx23c_tfc_tdf_v3 import TFC_TDF_net

            net = TFC_TDF_net(cfg)
        else:
            from models.bs_roformer import BSRoformer, MelBandRoformer

            net = (BSRoformer if name == "bs" else MelBandRoformer)(**dict(cfg.model))
        state = torch.load("/model.ckpt", map_location="cpu", weights_only=True)
        net.load_state_dict(state.get("state_dict", state), strict=True)
        net.cuda().eval()
        sources = ["vocals"] if name == "mel" else list(cfg.training.instruments)
        n = cfg.audio.chunk_size

    def predict(x):
        with torch.autocast("cuda", dtype=torch.float16):
            y = net(x.cuda())
        return y[:, None] if y.ndim == 3 else y

    return MultiStem(predict, sources, n, batch, overlap)


def songs(corpus="both"):
    import numpy as np
    import torch

    from stemsep.quality import load_fulltracks

    if corpus != "album":
        for song, mix, refs, _ in load_fulltracks("/data/fulltracks"):
            yield "musdb", song, mix, refs
    if corpus == "musdb":
        return
    volume.commit()
    volume.reload()
    files = sorted(Path(album).glob("*.npz"))
    assert len(files) == 10
    for f in files:
        with np.load(f) as d:
            refs = {k: torch.from_numpy(d[k].T.copy()) for k in d}
        yield "album", f.stem, sum(refs.values()), refs


@app.function(
    image=image,
    gpu="A10",
    region="us",
    cpu=4,
    memory=16384,
    scaledown_window=2,
    max_containers=1,
    timeout=1500,
    retries=0,
    volumes={"/data": volume},
)
def measure(batch, overlap, quality, tag, album_only):
    import numpy as np
    import torch
    from quality import score_streamed

    from stemsep.audio import decode, resample

    torch.set_num_threads(3)
    sep = load(batch, overlap)

    def run(mix):
        events = []
        start = time.perf_counter()
        wave = mix
        if name == "sub":
            wave = torch.from_numpy(resample(mix.numpy().T, 44100, 48000).T)

        def sink(x):
            events.append(
                [time.perf_counter() - start, next(iter(x.values())).shape[1]]
            )

        out = sep.separate_stream(wave.split(88200, -1), sink=sink)
        if name == "sub":
            out = {
                k: torch.from_numpy(resample(t.numpy().T, 48000, 44100).T)
                for k, t in out.items()
            }
        info = {"s": time.perf_counter() - start, "events": events}
        assert all(
            t.shape == mix.shape and torch.isfinite(t).all() for t in out.values()
        )
        return out, info

    fixture = decode("/data/testset/mixture.mp3")
    first = None if album_only else run(fixture)[1]
    runs = []
    for _ in range(0 if album_only else 5):
        info = run(fixture)[1]
        print(tag, info["s"], flush=True)
        runs.append(info)
    rows = {"musdb": [], "album": []}
    if quality:
        for corpus, song, mix, refs in songs("album" if album_only else "both"):
            if name == "ft" and corpus == "musdb":
                continue
            out, info = run(mix)
            # This specialist emits only vocals. Score the full set of
            # interfering references even when there is a single target.
            score_streamed(rows[corpus], song, refs, 44100, tag, out)
            folder = Path(cache) / tag / corpus
            folder.mkdir(parents=True, exist_ok=True)
            np.savez(
                folder / (song.replace("/", "_") + ".npz"),
                **{k: v.numpy() for k, v in out.items()},
            )
        volume.commit()
    return {
        "tag": tag,
        "first": first,
        "runs": runs,
        "quality": rows,
        "peak": torch.cuda.max_memory_allocated(),
        "device": torch.cuda.get_device_name(),
    }


@app.local_entrypoint()
def main(
    gpu: str = "A10",
    batch: int = 2,
    overlap: float = 0.1,
    timing_only: bool = False,
    album_only: bool = False,
):
    from six_meter import OUT, meter

    assert gpu in ("A10", "H100", "L40S")
    tag = f"{name}-{gpu}-b{batch}-o{round(overlap * 100)}"
    suffix = "-album" if album_only else ""
    with meter(tag + suffix, gpu, 1500 if gpu != "H100" else 600):
        data = measure.with_options(
            gpu=gpu, timeout=600 if gpu == "H100" else 1500
        ).remote(batch, overlap, not timing_only, tag, album_only)
        (OUT / (tag + suffix + ".json")).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n"
        )
