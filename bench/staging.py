"""uv run python bench/staging.py from stemsep, with stemplayer next door."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
APP = "stemsep-audit-staging-" + uuid.uuid4().hex[:8]
GPU = os.environ.get("BENCH_GPU", "A10")
assert GPU in ("A10", "L40S", "H100")
OUT = ROOT / "results/audit" / (APP + ".json")
METHODS = """
    @modal.method()
    def cold(self):
        modal.experimental.stop_fetching_inputs()
        self.warmup.join()
        return os.environ.get("MODAL_TASK_ID")

    @modal.method()
    def jobs(self):
        import boto3
        import uuid
        s3 = boto3.client("s3", endpoint_url=os.environ["R2_ENDPOINT"],
                          aws_access_key_id=os.environ["R2_ACCESS_KEY"],
                          aws_secret_access_key=os.environ["R2_SECRET_KEY"], region_name="auto")
        bucket = os.environ["R2_BUCKET"]
        key = "uploads/audit-" + uuid.uuid4().hex + ".mp3"
        keys = [key]
        rows = []
        try:
            s3.upload_file("/data/testset/mixture.mp3", bucket, key)
            for model in MODELS:
                for rep in range(6):
                    task = "audit-" + uuid.uuid4().hex
                    keys.extend(f"stems/{task}/{s}.mp3" for s in STEMS)
                    keys.append(f"stems/{task}/analysis.json")
                    t0 = time.perf_counter()
                    ready = []
                    def report(url, payload):
                        if payload.get("status") == "ready":
                            ready.append(time.perf_counter() - t0)
                    global _report
                    _report = report
                    result = self.separate.local(task, "", input_r2_key=key, model=model)
                    assert result["status"] == "complete", result
                    rows.append(dict(rep=rep, r2_s=ready[0], elapsed_s=time.perf_counter()-t0,
                                     **result["timings"]))
            return rows
        finally:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": [{"Key": k} for k in keys]})
"""


def worker_source(dest, app):
    """Package the player's separation job and analysis without its web API."""
    src = ROOT.parent / "stemplayer/modal"
    shutil.copytree(src / "stemsep", dest / "stemsep")
    shutil.copy(src / "analysis.py", dest)
    for weights in src.glob("section-v*.npz"):
        shutil.copy(weights, dest)
    code = (src / "app.py").read_text()
    code = code[: code.index("# The 1105 samples")]
    assert code.count('modal.App("stem-demucs")') == 1
    assert "separate_api" not in code and "def _analyze_and_store" in code
    return code.replace('modal.App("stem-demucs")', f'modal.App("{app}")')


def prepare(dest):
    code = worker_source(dest, APP)
    code = code.replace(
        "    image=demucs_image,",
        '    volumes={"/data": modal.Volume.from_name("stemsep-bench")},\n    image=demucs_image,',
    )
    code = code.replace('gpu="A10"', f'gpu="{GPU}"')
    if "--idle" in sys.argv:
        code = code.replace("scaledown_window=60,", "scaledown_window=2,")
    # The fifth-pass control only accepts the two A10 models. Newer
    # workers share beat tracking with the separate SubRoformer pool.
    header = "class Separator:" if "class Separator:" in code else "class Separator(_BeatTracker):"
    assert code.count(header) == 1
    methods = METHODS.replace("for model in MODELS:", 'for model in ("htdemucs", "roformer"):')
    code = code.replace(header, header + methods)
    (dest / "probe.py").write_text(code)


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepare(Path(tmp))
        subprocess.run(["modal", "deploy", "probe.py"], cwd=tmp, check=True)
        try:
            cls = modal.Cls.from_name(APP, "Separator")
            data = {"app": APP, "gpu": GPU, "cold": []}
            if "--idle" in sys.argv:
                data["idle_probe"] = True
            for _ in range(1 if "--first" in sys.argv or "--jobs" in sys.argv else 20):
                start = time.perf_counter()
                task = cls().cold.remote()
                data["cold"].append(
                    {"task": task, "seconds": time.perf_counter() - start}
                )
                print(data["cold"][-1], flush=True)
                OUT.write_text(json.dumps(data, indent=2) + "\n")
                distinct = {r["task"] for r in data["cold"] if r["task"]}
                if len(distinct) >= 6:
                    break
                time.sleep(35 if "--idle" in sys.argv else 3)
            if "--first" not in sys.argv and "--idle" not in sys.argv:
                data["jobs"] = cls().jobs.remote()
            OUT.write_text(json.dumps(data, indent=2) + "\n")
        finally:
            subprocess.run(["modal", "app", "stop", "-y", APP], check=True)
