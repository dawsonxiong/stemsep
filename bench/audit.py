"""uv run modal run bench/audit.py [--candidate ft]"""

import json
from pathlib import Path

import modal
from roformer import CKPT, DEMUCS, image, volume

app = modal.App("stemsep-audit-staging")


def score(rows, song, refs, sr, name, est):
    import torch

    from stemsep.quality import sdr

    # Coherent leakage into each output when that target is quiet.
    # Use 1s windows below -40 dB relative to target peak window,
    # with the interferer within 20 dB of its own peak.
    def windows(x):
        return x.unfold(-1, sr, sr).transpose(0, 1).flatten(1)

    w = {k: windows(v) for k, v in refs.items()}
    power = {k: v.square().mean(1) for k, v in w.items()}
    bleed = {}
    for target in refs.keys() & est.keys():
        out = est[target]
        error = windows(out) - w[target]
        for src, x in w.items():
            if target == src:
                continue
            mask = (power[target] < power[target].max() * 1e-4) & (
                power[src] > power[src].max() * 0.01
            )
            if mask.any():
                xx = x[mask]
                energy = xx.square().sum(1)
                proj = (xx * error[mask]).sum(1).square() / energy
                bleed[src + "->" + target] = [
                    int(mask.sum()),
                    float(10 * torch.log10(proj.sum() / energy.sum() + 1e-12)),
                ]
    rows.append(
        {
            "song": song,
            "system": name,
            "bleed": bleed,
            "sdr": {k: sdr(v, est[k]) for k, v in refs.items() if k in est},
        }
    )
    print(song, name, rows[-1]["sdr"], flush=True)


@app.function(
    image=image.add_local_python_source("roformer"),
    region="us",
    gpu="A10",
    cpu=4,
    memory=16384,
    volumes={"/data": volume},
    timeout=900,
)
def evaluate(candidate: str):
    from stemsep import Config, Separator
    from stemsep.quality import load_fulltracks
    from stemsep.roformer import Hybrid, RoformerConfig, RoformerVocals, load_kim

    base = Separator("htdemucs", Config(**DEMUCS))
    vocals = RoformerVocals(load_kim(CKPT), RoformerConfig(), device="cuda")
    systems = {"stream": base, "cleaner": Hybrid(base, vocals)}
    if candidate == "h100":
        systems = {"cleaner_h100": Hybrid(base, vocals)}
    if candidate == "ft":
        ft = Separator("htdemucs_ft", Config(**DEMUCS))
        systems = {"ft": ft, "cleaner_ft": Hybrid(ft, vocals)}
    rows = []
    for song, mix, refs, sr in load_fulltracks("/data/fulltracks"):
        if not candidate:
            score(rows, song, refs, sr, "whole", base.separate(mix))
        for name, sep in systems.items():
            score(
                rows,
                song,
                refs,
                sr,
                name,
                sep.separate_stream(mix.split(2 * sr, dim=-1), sink=lambda _: None),
            )
    return rows


@app.local_entrypoint()
def main(candidate: str = ""):
    assert candidate in ("", "ft", "h100")
    rows = evaluate.with_options(gpu="H100" if candidate=="h100" else "A10").remote(candidate)
    assert len({r["song"] for r in rows}) == 12
    path = Path(__file__).resolve().parents[1] / "results/audit"
    path.mkdir(exist_ok=True)
    (path / ((candidate or "quality") + ".json")).write_text(
        json.dumps(rows, indent=2, allow_nan=False) + "\n"
    )
