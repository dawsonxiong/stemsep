"""Rebuild results/sixth/report.md locally from raw measurements."""

import json
from statistics import mean, median

from six_meter import OUT, rate

AUDIT = OUT.parent / "audit"


def raw(path):
    return json.loads(path.read_text())


def summarize(base, rows):
    ref = {r["song"]: r for r in base}
    assert len(rows) == len(ref) == len({r["song"] for r in rows})
    changes = {}
    for stem in ["overall", "vocals", "drums", "bass", "other"]:
        values = []
        for r in rows:
            control = ref[r["song"]]["sdr"]
            if stem == "overall":
                if r["sdr"].keys() == control.keys():
                    values.append(mean(r["sdr"].values()) - mean(control.values()))
            elif stem in r["sdr"]:
                values.append(r["sdr"][stem] - control[stem])
        changes[stem] = median(values) if values else None
    pairs = {}
    for r in rows:
        control = ref[r["song"]]["bleed"]
        for pair, (n, db) in r["bleed"].items():
            assert control[pair][0] == n
            pairs.setdefault(pair, []).append(db - control[pair][1])
    return changes, {k: (median(v), len(v)) for k, v in sorted(pairs.items())}


def progress(data):
    timings = []
    for r in data["runs"]:
        rate_in = 48000 if data["tag"].startswith("sub-") else 44100
        total = 0
        ratios = []
        for t, n in r["events"]:
            total += n / rate_in
            ratios.append(total / t)
        assert 244 < total < 246
        timings.append((r["s"], r["events"][0][0], min(ratios)))
    return list(zip(*timings, strict=True))


def table():
    old = raw(AUDIT / "quality.json")
    second = raw(AUDIT / "album.json")["album"]
    base = {
        k: [r for r in data if r["system"] == "stream"]
        for k, data in (("musdb", old), ("album", second))
    }
    scores = {
        "Kim hybrid": {
            k: [r for r in data if r["system"] == "cleaner"]
            for k, data in (("musdb", old), ("album", second))
        },
        "Sub 50%": {
            k: [r for r in data if r["system"] == "sub"]
            for k, data in (
                ("musdb", raw(AUDIT / "sub.json")["rows"]),
                ("album", second),
            )
        },
    }
    details = {}
    timing = {"Sub 50%": (raw(AUDIT / "sub.json")["warm"], "A10")}
    for key, runs in raw(OUT / "a10.json").items():
        timing[key] = (runs, "A10")
    for corpus in ("musdb", "album"):
        for r in raw(OUT / f"blend-{corpus}.json")["blend"]:
            scores.setdefault(r["system"], {"musdb": [], "album": []})[corpus].append(r)
    scores["sub-A10-b8-o25"] = {
        "musdb": raw(OUT / "grid-musdb.json")["blend"],
        "album": raw(OUT / "sub-A10-b8-o25-album.json")["quality"]["album"],
    }
    scores["ft-A10-b4-o10"] = {
        "musdb": [r for r in raw(AUDIT / "ft.json") if r["system"] == "ft"],
        "album": raw(OUT / "ft-A10-b4-o10-album.json")["quality"]["album"],
    }
    for corpus, rows in raw(OUT / "picks.json").items():
        for r in rows:
            scores.setdefault(r["system"], {"musdb": [], "album": []})[corpus].append(r)
    for p in sorted(OUT.glob("*.json")):
        data = raw(p)
        if "tag" not in data or not data["runs"]:
            continue
        name = data["tag"]
        gpu = name.split("-")[1]
        runs, first, speed = progress(data)
        timing[name] = (runs, gpu)
        details[name] = (
            f"{min(runs):.2f}–{max(runs):.2f} s, first PCM {median(first):.3f} s, minimum prefix {min(speed):.1f}×"
        )
        if data["quality"]["album"]:
            scores[name] = data["quality"]
            if name.startswith("ft-"):
                scores[name]["musdb"] = [
                    r for r in raw(AUDIT / "ft.json") if r["system"] == "ft"
                ]
    for name in ["sub-H100-b8-o10", "sub-L40S-b8-o10"]:
        scores[name] = scores["sub-A10-b8-o10"]
    scores["stream-filter"] = raw(OUT / "filter.json")
    scores["stream-filter confirmation"] = scores["stream-filter"]
    scores["stream-filter b16 timing"] = None
    scores["SCNet + Sub H100 concurrent"] = scores["scnet-A10-b2-o10+sub-A10-b8-o10"]
    scores["FP8 H100 timing"] = None
    for label, file, key in [
        ("SCNet + Sub H100 concurrent", "competition.json", "both"),
        ("FP8 H100 timing", "fp8.json", "fp8"),
    ]:
        timing[label] = (raw(OUT / file)[key][1:], "H100")
    lines = [
        "| Candidate | MUSDB | AlbumDB | Worse pairs M/A | Separate (s) | Cost (¢) |",
        "|---|---|---|---:|---:|---:|",
    ]
    lines.append(
        "| HTDemucs | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0/12, 0/12 | 3.84 R2 | 2.64 R2 |"
    )
    full = {}
    for name in dict.fromkeys([*scores, *timing]):
        changes = []
        worse = []
        for corpus in ("musdb", "album"):
            if not scores.get(name):
                changes.append("—")
                worse.append("—")
                continue
            delta, pairs = summarize(base[corpus], scores[name][corpus])
            full.setdefault(name, {})[corpus] = {"delta": delta, "pairs": pairs}
            changes.append(
                " / ".join(
                    f"{v:+.2f}" if v is not None else "–" for v in delta.values()
                )
            )
            worse.append(
                str(sum(v[0] > 0 for v in pairs.values())) + "/" + str(len(pairs))
            )
        seconds = cost = "—"
        if name == "Kim hybrid":
            seconds = "8.08 R2"
            cost = "2.80 R2"
        if name in timing:
            runs, gpu = timing[name]
            seconds = f"{median(runs):.2f}"
            cost = f"{100 * rate(gpu, memory=8) * (60 + median(runs)):.2f}"
        if (
            "+" in name
            and name not in timing
            or name in ("picks", "three", "soft", "soft-single")
        ):
            seconds = "cached"
            if "+" in name:
                constituents = name.split("+")
            elif name == "soft-single":
                constituents = ["sub-A10-b8-o10"]
            else:
                constituents = ["scnet-A10-b2-o10", "bs-A10-b2-o10", "sub-A10-b8-o25"]
            total = sum(median(timing[k][0]) for k in constituents)
            seconds = f"~{total:.2f}"
            cost = f"~{100 * rate('A10', memory=8) * (60 + total):.2f}"
        if name == "sub-H100-b8-o10" or name.startswith("stream-filter"):
            run_id = {
                "stream-filter": "6a414812",
                "stream-filter confirmation": "e67b43d5",
                "stream-filter b16 timing": "524597fe",
            }.get(name, "5caec435")
            stage = raw(OUT / f"stemsep-six-staging-{run_id}.json")["jobs"][1:]
            seconds = f"{median(r['r2_s'] for r in stage):.2f} R2"
            cost = f"{100 * rate('H100', memory=8) * (20 + median(r['elapsed_s'] for r in stage)):.2f} R2"
        label = {
            "sub-H100-b8-o10": "Sub H100 unfiltered",
            "stream-filter": "stream-filter b8 initial",
            "stream-filter confirmation": "**Cleaner · H100 stream-filter b8**",
        }.get(name, name)
        for suffix in ("-A10-b2-o10", "-A10-b4-o10", "-A10-b8-o10"):
            label = label.replace(suffix, "")
        lines.append(
            f"| {label} | {changes[0]} | {changes[1]} | {', '.join(worse)} | {seconds} | {cost} |"
        )
    (OUT / "deltas.json").write_text(json.dumps(full, indent=2) + "\n")
    return (
        "\n".join(lines)
        + "\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in details.items())
        + "\n"
    )


if __name__ == "__main__":
    (OUT / "report.md").write_text(table())
