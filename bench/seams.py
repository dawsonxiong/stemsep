"""Spliced MP3s against one LAME per stem, on real stems, on this machine:
whole-stem SNR against the source, the SNR of the two frames either side of
each seam against the same frames from one LAME, and LAME's -q 7 against
-q 5. CPU only; fetch the stems first:

    modal volume get stemsep-bench /fulltracks/arise-run-run-run/drums.wav /tmp/stems/arise-drums.wav
    uv run python bench/seams.py /tmp/stems/*.wav

Results in results/p7/seams.json.
"""

import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from stemsep.audio import SAMPLES_PER_FRAME, ParallelMP3, mp3_bytes

SR = 44100
DELAY = 1105


def snr(ref: np.ndarray, got: np.ndarray) -> float:
    ref, got = ref.astype(np.float64), got.astype(np.float64)
    return float(10 * np.log10((ref**2).sum() / max(((ref - got) ** 2).sum(), 1e-20)))


def decode(data: bytes) -> np.ndarray:
    return sf.read(io.BytesIO(data), dtype="float32", always_2d=True)[0][DELAY:]


def main(paths: list[str]) -> dict:
    out = {"machine": "local", "rows": []}
    for path in paths:
        x, rate = sf.read(path, dtype="float32", always_2d=True)
        assert rate == SR
        wav = torch.from_numpy(x.T.copy())
        ref = x * 0.5  # stored 6 dB down, as stemplayer does
        row = {"stem": Path(path).stem, "seconds": round(len(x) / SR, 1)}
        for q in (5, 7):
            t0 = time.perf_counter()
            data = mp3_bytes(wav, SR, quality=q, gain=0.5)
            row[f"one LAME q{q} s"] = round(time.perf_counter() - t0, 2)
            row[f"one LAME q{q} SNR dB"] = round(snr(ref, decode(data)[: len(ref)]), 3)
        whole = decode(mp3_bytes(wav, SR, gain=0.5))[: len(ref)]

        enc = ParallelMP3(["s"], SR, 2, gain=0.5, workers=8)
        t0 = time.perf_counter()
        # As separate_stream hands them out: ~14 s, then ~56 s at a time.
        cuts = [0, 14 * SR, *range(70 * SR, len(x), 56 * SR), len(x)]
        for a, b in zip(cuts, cuts[1:]):
            enc.feed({"s": wav[:, a:b]})
        data = enc.finish({"s": wav})["s"]
        row["spliced s"] = round(time.perf_counter() - t0, 2)
        spliced = decode(data)[: len(ref)]
        row["spliced SNR dB"] = round(snr(ref, spliced), 3)
        seams = enc._stems["s"].seams
        deltas = []
        for f in seams:
            a, b = (f - 1) * SAMPLES_PER_FRAME, (f + 1) * SAMPLES_PER_FRAME
            if np.abs(ref[a:b]).max() > 1e-3:
                deltas.append(snr(ref[a:b], spliced[a:b]) - snr(ref[a:b], whole[a:b]))
        row["seams"] = len(seams)
        row["seam window SNR minus one LAME's, dB"] = {
            "mean": round(float(np.mean(deltas)), 3), "median": round(float(np.median(deltas)), 3),
            "min": round(float(np.min(deltas)), 2), "max": round(float(np.max(deltas)), 2),
        }  # fmt: skip
        print(json.dumps(row))
        out["rows"].append(row)
    return out


if __name__ == "__main__":
    result = main(sys.argv[1:])
    path = Path(__file__).resolve().parent.parent / "results" / "p7" / "seams.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")
