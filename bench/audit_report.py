"""uv run python bench/audit_report.py > results/audit/summary.txt"""

import json
from decimal import Decimal
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "results/audit"


def stat(values):
    v = list(values)
    return f"{median(v):.3f} [{min(v):.3f}, {max(v):.3f}] n={len(v)}"


def quality(rows, expected=12):
    by = {}
    for r in rows:
        system = by.setdefault(r["system"], {})
        assert r["song"] not in system
        system[r["song"]] = r
        r["sdr"]["overall"] = mean(r["sdr"].values())
    base = by["stream"]
    assert len(base) == expected
    for name, songs in by.items():
        assert songs.keys() == base.keys()
        print(name)
        for k in ("overall", "vocals", "drums", "bass", "other"):
            v = [r["sdr"][k] for r in songs.values() if k in r["sdr"]]
            d = [
                r["sdr"][k] - base[s]["sdr"][k]
                for s, r in songs.items()
                if k in r["sdr"]
            ]
            print(k, stat(v), "paired", stat(d), "wins", sum(x > 0 for x in d))
        for k in sorted({key for r in songs.values() for key in r["bleed"]}):
            v = {s: r["bleed"][k][1] for s, r in songs.items() if k in r["bleed"]}
            print(
                k,
                stat(v.values()),
                "paired",
                stat(x - base[s]["bleed"][k][1] for s, x in v.items()),
            )


def main():
    cost = json.loads((ROOT / "cost.json").read_text())
    rates = {k: float(v) for k, v in cost["rates"].items()}
    print("staging USD at capture", sum(Decimal(x["cost"]) for x in cost["charges"]))
    rows, first, other, jobs = [], [], [], {}
    for path in sorted(ROOT.glob("*.json")):
        data = json.loads(path.read_text())
        if isinstance(data, list):
            rows.extend(data)
        elif "album" in data:
            print("AlbumDB (available stems per song)")
            quality(data["album"], 10)
        elif "overlap" in data:
            for mode in ("serial", "overlap", "lookahead"):
                runs = [r for r in data["overlap"] if r["mode"] == mode]
                print(
                    mode,
                    "distinct vocal hashes",
                    len({r["hashes"]["vocals"] for r in runs}),
                )
                for key in ("all_s", "encoded_s", "r2_s"):
                    print(key, stat(r[key] for r in runs))
        elif "build_s" in data:
            print(
                "AOTI",
                "build",
                data["build_s"],
                "load",
                data["load_s"],
                "warm",
                stat(r["total_s"] for r in data["runs"]),
            )
        elif "rows" in data:
            rows.extend(data["rows"])
            print(path.stem, "warm", stat(data["warm"]))
        elif "cold" in data:
            gpu = data.get("gpu", "A10")
            if gpu == "A10" or data.get("idle_probe"):
                times = {}
                for x in data["cold"]:
                    times.setdefault(x["task"], x["seconds"])
                start, *rest = times.values()
                if data.get("idle_probe"):
                    print(gpu, "spaced first", start, "later cold", stat(rest))
                else:
                    first.append(start)
                    other.extend(rest)
            for r in data.get("jobs", []):
                if r["rep"]:
                    jobs.setdefault((gpu, r["model"]), []).append(r)
        elif "songs" in data:
            runs = data["songs"]["testset"]["runs"]
            print(path.stem, data["device"])
            for key in (
                "separate_s",
                "tail_s",
                "total_s",
                "first_bytes_s",
                "all_first_s",
            ):
                print(key, stat(r[key] for r in runs))
    print("A10 first per deploy", stat(first), "later distinct tasks", stat(other))
    for (gpu, model), runs in sorted(jobs.items()):
        print(gpu, model)
        for k in (
            "fetch",
            "separate",
            "encode",
            "upload",
            "first_mp3",
            "r2_s",
            "elapsed_s",
        ):
            print(k, stat(r[k] for r in runs))
        gpu_key = "a10g" if gpu == "A10" else gpu.lower()
        hourly = (
            rates["gpu_hour_cost_" + gpu_key]
            + 4 * rates["cpu_hour_cost"]
            + 8 * rates["mem_gib_hour_cost"]
        )
        rate = 100 * 1.15 * hourly / 3600
        if (gpu, model) == ("A10", "htdemucs"):
            standard_cost = rate * (60 + median(r["elapsed_s"] for r in runs))
        print(
            "cents, elapsed + 60s idle",
            stat(rate * (60 + r["elapsed_s"]) for r in runs),
        )
        print(
            "idle seconds at A10 default budget",
            round(standard_cost / rate - median(r["elapsed_s"] for r in runs), 2),
        )
        print("fetch + upload", stat(r["fetch"] + r["upload"] for r in runs))
    print("MUSDB18-HQ")
    quality(rows)
    for path in sorted(ROOT.glob("*.jsonl")):
        runs = [json.loads(line) for line in path.read_text().splitlines()]
        # The first request after the GPU redeploy reached the old container.
        # The next one waited for model warm-up. Keep both in the raw file.
        skip = 2 if path.name == "browser-cleaner.jsonl" else 1
        print(
            path.name,
            "excluded starts",
            [(r["audible"], r["ready"]) for r in runs[:skip]],
        )
        assert all(
            r["timings"]["warmup_wait"] == 0 and r["timings"]["live_bytes"] > 0
            for r in runs[skip:]
        )
        for k in ("audible", "ready", "firstData"):
            print(k, stat(r[k] for r in runs[skip:]))


if __name__ == "__main__":
    main()
