"""Run inside the private fixture archive after fixture_worker.py and Worker deploy."""

import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from six_meter import OUT, meter


def main():
    here = Path(__file__).resolve().parent
    worker = os.environ["WORKER"]
    app = worker.replace("stemplayer-audit-", "stem-demucs-audit-")
    if (
        not worker.startswith("stemplayer-audit-")
        or app not in Path("modal/app.py").read_text()
    ):
        raise ValueError("Use a private fixture archive")
    env = {
        **os.environ,
        "AUDIT_AUTH": secrets.token_hex(32),
        "AUDIT_WEBHOOK": secrets.token_hex(32),
        "BASE": f"https://{worker}.dawsonxiong.workers.dev",
        "MODES": "1",
        "CLEANER": "1",
    }

    def run(*args, **kwargs):
        subprocess.run(
            args,
            check=True,
            env={**env, **kwargs},
            timeout=max(1, (480 if confirm else 760) - (time.monotonic() - start)),
        )

    confirm = os.environ.get("CONFIRM_FILTER") == "1"
    start = time.monotonic()
    with meter("browser-" + worker, "H100", 520 if confirm else 800, memory=8):
        try:
            run("modal", "deploy", "--name", app, "modal/app.py")
            run("modal", "run", str(here / "tickets.py"), "--worker", worker)
            for offset, browser in [(0, "chromium"), (6, "webkit")]:
                run("node", str(here / "live.mjs"), browser, "6", OFFSET=str(offset))
            for offset, browser in (
                [] if confirm else [(12, "chromium"), (13, "webkit")]
            ):
                run("node", str(here / "live.mjs"), browser, "1", OFFSET=str(offset), LIVE_SEEK="1")
        finally:
            try:
                logs = subprocess.check_output(
                    ["modal", "app", "logs", app, "--tail", "1000"],
                    text=True,
                    timeout=20,
                )
                times = {}
                for line in logs.splitlines():
                    if line.startswith('{"task_id":') and '"timings":' in line:
                        obj = json.loads(line)
                        times[obj["task_id"]] = obj["timings"]
                for path in Path(".").glob("rows-*.jsonl"):
                    rows = []
                    for line in path.read_text().splitlines():
                        row = json.loads(line)
                        task = row.pop("task")
                        row["console_count"] = len(row.pop("errors"))
                        row["timings"] = {
                            k: v
                            for k, v in times.get(task, {}).items()
                            if isinstance(v, (int, float))
                        }
                        rows.append(row)
                    (
                        OUT
                        / (
                            path.name.replace("rows-", "rows-confirm-")
                            if confirm
                            else path.name
                        )
                    ).write_text("".join(json.dumps(r) + "\n" for r in rows))
            finally:
                subprocess.run(["modal", "app", "stop", "-y", app], check=True)


if __name__ == "__main__":
    main()
