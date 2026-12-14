"""uv run --locked python bench/six_stage.py. Only a private copy of SubSeparator."""

import json
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import modal
from six_meter import OUT, meter
from staging import METHODS, ROOT


def tasks(name):
    apps = json.loads(subprocess.check_output(["modal", "app", "list", "--json"]))
    return int(
        next(a for a in apps if a["description"] == name and a["state"] == "deployed")[
            "tasks"
        ]
    )


def prepare(dest, app):
    src = ROOT.parent / "stemplayer/modal"
    shutil.copytree(src / "stemsep", dest / "stemsep")
    shutil.copy(src / "analysis.py", dest)
    code = (src / "app.py").read_text().split("# The 1105 samples")[0]
    assert code.count('modal.App("stem-demucs")') == 1 and "separate_api" not in code
    code = code.replace('modal.App("stem-demucs")', f'modal.App("{app}")')
    code = code.replace(
        "    image=sub_image,",
        '    volumes={"/data":modal.Volume.from_name("stemsep-bench")},\n    image=sub_image,',
    )
    methods = METHODS.replace("self.warmup.join()", "self.beats_loaded.join()").replace(
        "for model in MODELS:", 'for model in ("subroformer",):'
    )
    code = code.replace(
        "class SubSeparator(_BeatTracker):",
        "class SubSeparator(_BeatTracker):" + methods,
    )
    signature = "SubRoformer(SUB_PATH, batch_size=8, suppress_bleed=True)"
    assert code.count(signature) == 1
    if "--unfiltered" in sys.argv:
        code = code.replace(signature, "SubRoformer(SUB_PATH, suppress_bleed=False)")
    elif "--b16" in sys.argv:
        code = code.replace(
            signature, signature.replace("batch_size=8", "batch_size=16")
        ).replace("44100 * 20) * 0.1", "44100 * 34) * 0.1")
    (dest / "probe.py").write_text(code)


def main():
    app = "stemsep-six-staging-" + uuid.uuid4().hex[:8]
    target = OUT / (app + ".json")
    data = {"app": app, "cold": [], "batch": 16 if "--b16" in sys.argv else 8}
    with tempfile.TemporaryDirectory() as d:
        prepare(Path(d), app)
        confirm = "--confirm" in sys.argv
        warm_only = "--warm-only" in sys.argv or confirm
        with meter(app, "H100", 360 if warm_only else 850, memory=8):
            subprocess.run(["modal", "deploy", "probe.py"], cwd=d, check=True)
            try:
                cls = modal.Cls.from_name(app, "SubSeparator")
                start = time.monotonic()
                data["jobs"] = cls().jobs.remote()
                data["deploy_first_group_s"] = time.monotonic() - start
                target.write_text(json.dumps(data, indent=2) + "\n")
                if confirm:
                    while tasks(app):
                        if time.monotonic() - start > 280:
                            raise TimeoutError
                        time.sleep(5)
                    t = time.monotonic()
                    cls().cold.remote()
                    data["verified_cold_s"] = time.monotonic() - t
                    target.write_text(json.dumps(data, indent=2) + "\n")
                for _ in range(0 if warm_only else 5):
                    if time.monotonic() - start > 630:
                        break
                    time.sleep(35)
                    t = time.monotonic()
                    task = cls().cold.remote()
                    data["cold"].append({"task": task, "s": time.monotonic() - t})
                    print(data["cold"][-1], flush=True)
                    target.write_text(json.dumps(data, indent=2) + "\n")
            finally:
                subprocess.run(["modal", "app", "stop", "-y", app], check=True)


if __name__ == "__main__":
    main()
