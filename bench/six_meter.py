"""Charge wall time including setup and a teardown allowance at requested resources."""

import json
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/sixth"
RATES = json.loads((ROOT / "results/audit/cost.json").read_text())["rates"]


def rate(gpu, cpu=4, memory=16):
    hourly = (
        float(RATES["cpu_hour_cost"]) * cpu + float(RATES["mem_gib_hour_cost"]) * memory
    )
    if gpu:
        key = "a10g" if gpu == "A10" else gpu.lower()
        hourly += float(RATES["gpu_hour_cost_" + key])
    return hourly * 1.15 / 3600


@contextmanager
def meter(name, gpu, seconds, cpu=4, memory=16):
    import fcntl

    OUT.mkdir(exist_ok=True)
    with (OUT / "meter.jsonl").open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        rows = [json.loads(line) for line in f]
        reserved = sum(float(p.read_text()) for p in OUT.glob("*.reserve"))
        used = sum(r["usd"] for r in rows) + reserved
        price = rate(gpu, cpu, memory)
        limit = (seconds + 60) * price
        if limit > 2 or used + limit > 9:
            raise RuntimeError(f"budget review: {used=}, {limit=}")
        reservation = OUT / (name + ".reserve")
        with reservation.open("x") as r:
            r.write(str(limit))
        fcntl.flock(f, fcntl.LOCK_UN)
        start = time.monotonic()
        try:
            yield
        finally:
            elapsed = time.monotonic() - start
            row = {
                "run": name,
                "gpu": gpu,
                "cores": cpu,
                "GiB": memory,
                "seconds": round(elapsed, 3),
                "usd": round((elapsed + 60) * price, 6),
            }
            print(row, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row) + "\n")
            f.flush()
            reservation.unlink()
