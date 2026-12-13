"""Capture Modal's current workspace rates and staging-only charges during the audit."""

import json
import subprocess
from pathlib import Path


def billing(*args):
    return json.loads(subprocess.check_output(["modal", "billing", *args, "--json"]))


if __name__ == "__main__":
    raw = billing("rates")
    rates = {
        k: raw[k]
        for k in (
            "cpu_hour_cost",
            "mem_gib_hour_cost",
            "gpu_hour_cost_a10g",
            "gpu_hour_cost_l40s",
            "gpu_hour_cost_h100",
        )
    }
    rows = billing("report", "--for", "today", "-r", "h")
    rows = [
        {k: r[k] for k in ("description", "interval_start", "cost")}
        for r in rows
        if (
            (r["description"].startswith("stemsep-") and "-staging" in r["description"])
            or r["description"].startswith("stem-demucs-audit-")
        )
        and r["interval_start"] >= "2026-12-13T01:00:00"
    ]
    out = Path(__file__).resolve().parents[1] / "results/audit/cost.json"
    out.write_text(json.dumps({"rates": rates, "charges": rows}, indent=2) + "\n")
