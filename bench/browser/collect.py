"""Join private staging browser logs to Modal's per-stage timings. Omit task URLs and IDs."""

import json
import re
import subprocess
import sys
from pathlib import Path


def main(app, directory):
    if not re.fullmatch(r"stem-demucs-audit-[a-f0-9]{6}", app):
        raise ValueError("Expected audit app")
    raw = subprocess.check_output(
        ["modal", "app", "logs", app, "--tail", "1000"], text=True
    )
    timings = {}
    for line in raw.splitlines():
        if line.startswith('{"task_id":') and '"timings":' in line:
            obj = json.loads(line)
            timings[obj["task_id"]] = obj["timings"]
    output = Path(__file__).resolve().parents[2] / "results/audit"
    for filename, label in [
        ("baseline", "browser-default"),
        ("rows-chromium", "browser-cleaner"),
    ]:
        rows = []
        for line in (Path(directory) / (filename + ".jsonl")).read_text().splitlines():
            row = json.loads(line)
            task = row.pop("task")
            assert task in timings and timings[task]["model"] == row["model"]
            row["timings"] = {
                k: v for k, v in timings[task].items() if isinstance(v, (int, float))
            }
            # Browser warnings and failed fetches may contain signed URLs.
            row["console_count"] = len(row.pop("errors"))
            rows.append(row)
        (output / (label + ".jsonl")).write_text(
            "".join(json.dumps(r) + "\n" for r in rows)
        )


if __name__ == "__main__":
    main(*sys.argv[1:])
