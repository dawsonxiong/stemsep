"""After the snapshot call, wait for zero active tasks before each RPC."""

import json
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import modal
from six_meter import OUT, meter
from six_stage import prepare


def tasks(name):
    apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json"]))
    return int(
        next(a for a in apps if a["description"] == name and a["state"] == "deployed")[
            "tasks"
        ]
    )


def main():
    app = "stemsep-six-cold-" + uuid.uuid4().hex[:8]
    path = OUT / "cold.json"
    with tempfile.TemporaryDirectory() as d:
        prepare(Path(d), app)
        with meter(app, "H100", 900, memory=8):
            subprocess.run(["modal", "deploy", "probe.py"], cwd=d, check=True)
            try:
                cls = modal.Cls.from_name(app, "SubSeparator")
                start = time.monotonic()
                probes = []
                for i in range(6):
                    if i:
                        time.sleep(35)
                        while tasks(app) > 0:
                            if time.monotonic() - start > 700:
                                raise TimeoutError
                            time.sleep(6)
                    if time.monotonic() - start > 720:
                        break
                    t = time.monotonic()
                    task = cls().cold.remote()
                    row = {"seconds": time.monotonic() - t, "task": task, "index": i}
                    probes.append(row)
                    print(row, flush=True)
                    path.write_text(
                        json.dumps({"app": app, "probes": probes}, indent=2) + "\n"
                    )
            finally:
                subprocess.run(["modal", "app", "stop", "-y", app], check=True)


if __name__ == "__main__":
    main()
