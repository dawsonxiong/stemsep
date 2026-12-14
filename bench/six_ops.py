"""Summarize production-path runs, including idle time and cold starts."""

import json
from statistics import median

from six_meter import OUT, rate


def stats(xs):
    xs = list(xs)
    return {"n": len(xs), "median": median(xs), "lo": min(xs), "hi": max(xs)}


def pace(events):
    elapsed = 0
    ratios = []
    for t, samples in events:
        elapsed += samples / 44100
        ratios.append(elapsed / t)
    assert 244 < elapsed < 246
    # Prefix speed checks the buffer for uninterrupted playback. It does
    # not imply that arbitrary future samples exist on a seek.
    return min(ratios)


def main():
    results = {}
    results["confirmation_reserve_usd"] = rate("H100", memory=8) * (360 + 60 + 800 + 60)
    runs = json.loads((OUT / "a10.json").read_text())
    for gpu in ("A10", "H100", "L40S"):
        durations = (
            runs["sub-A10-b8-o10"]
            if gpu == "A10"
            else [
                r["s"]
                for r in json.loads((OUT / f"sub-{gpu}-b8-o10.json").read_text())[
                    "runs"
                ]
            ]
        )
        results[gpu] = {
            "separation_s": stats(durations),
            "cents_20s": 100 * rate(gpu, memory=8) * (median(durations) + 20),
        }

    for stage in sorted(OUT.glob("stemsep-six-staging*.json")):
        data = json.loads(stage.read_text())
        jobs = data["jobs"][1:]
        out = {
            k: stats(j[k] for j in jobs)
            for k in [
                "separate",
                "encode",
                "first_mp3",
                "r2_s",
                "elapsed_s",
                "fetch",
                "upload",
                "analysis",
            ]
        }
        for idle in (20, 60):
            out[f"cents_{idle}s"] = stats(
                rate("H100", memory=8) * (j["elapsed_s"] + idle) * 100 for j in jobs
            )
        if data["cold"]:
            out["cold_attempts"] = stats(r["s"] for r in data["cold"])
        if "verified_cold_s" in data:
            out["verified_cold_s"] = data["verified_cold_s"]
        results[stage.stem] = out
    results["filtered_b8_pooled_s"] = stats(
        row["r2_s"]
        for run_id in ("6a414812", "e67b43d5")
        for row in json.loads((OUT / f"stemsep-six-staging-{run_id}.json").read_text())[
            "jobs"
        ][1:]
    )
    results["cold"] = stats(
        p["seconds"] for p in json.loads((OUT / "cold.json").read_text())["probes"][1:]
    )
    for variant in ["stream", "stream-filtered"]:
        speed = json.loads((OUT / (variant + ".json")).read_text())
        for mode in ["graph", "eager"]:
            rows = [r for r in speed["runs"] if r["mode"] == mode]
            results[variant + "-" + mode] = {
                "first_all": stats(max(r["first"].values()) for r in rows),
                "total": stats(r["total"] for r in rows),
                "prefix": stats(pace(r["events"]) for r in rows),
                "gap": stats(
                    max(t - u for (u, _), (t, _) in zip(r["events"], r["events"][1:]))
                    for r in rows
                ),
                "parity": stats(v for r in rows for v in r["parity"].values()),
            }
    for path in OUT.glob("rows-*.jsonl"):
        rows = [json.loads(x) for x in path.read_text().splitlines()]
        warm = [r for r in rows[1:] if "landedMs" not in r]
        assert all(
            r.get("audible") and r.get("ready") and r.get("firstData") for r in warm
        )
        results[path.name] = {
            k: stats(r[k] for r in warm) for k in ["audible", "ready", "firstData"]
        }
        if path.name.startswith("rows-confirm-"):
            assert len(warm) == 5
            results[path.name]["within_10s"] = sum(r["ready"] <= 10000 for r in warm)
        results[path.name]["seeks_ms"] = [
            r["landedMs"] for r in rows if "landedMs" in r
        ]
    results["album_prepare_s"] = 1214.538048028946
    results["album_usd"] = (results["album_prepare_s"] + 60) * rate(
        None, cpu=4, memory=8
    )
    results["meter_usd"] = results["album_usd"] + sum(
        json.loads(line)["usd"]
        for line in (OUT / "meter.jsonl").read_text().splitlines()
    )
    results["confirmation_usd"] = sum(
        r["usd"]
        for r in map(json.loads, (OUT / "meter.jsonl").read_text().splitlines())
        if r["run"]
        in {"browser-stemplayer-audit-e61a73", "stemsep-six-staging-e67b43d5"}
    )
    (OUT / "ops.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
