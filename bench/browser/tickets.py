"""Issue short-lived access only to new, random MP3 fixture jobs on a staging Worker."""

import json
import subprocess

import modal

app = modal.App("stemsep-tickets-staging")


@app.function(
    image=modal.Image.debian_slim().uv_pip_install("boto3==1.34.0"),
    secrets=[modal.Secret.from_name("r2-creds")],
)
def tickets():
    import os
    import uuid

    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY"],
        aws_secret_access_key=os.environ["R2_SECRET_KEY"],
        region_name="auto",
        config=Config(signature_version="s3v4"),
    )
    bundles = {}
    for i in range(16):
        task = str(uuid.uuid4())
        upload = f"uploads/{task}/input.mp3"
        urls = {}
        for key in [upload] + [
            f"stems/{task}/{name}"
            for name in (
                "vocals.mp3",
                "drums.mp3",
                "bass.mp3",
                "other.mp3",
                "analysis.json",
            )
        ]:
            urls[key] = s3.generate_presigned_url(
                "put_object" if key == upload else "get_object",
                Params={"Bucket": os.environ["R2_BUCKET"], "Key": key},
                ExpiresIn=1800,
            )
        bundles[f"TICKET_{i}"] = json.dumps({"task": task, "urls": urls})
    return bundles


@app.local_entrypoint()
def main(worker: str):
    import os
    import re

    assert re.fullmatch(r"stemplayer-audit-[0-9a-f]{6}", worker)
    payload = tickets.remote()
    payload.update(
        WEBHOOK_SECRET=os.environ["AUDIT_WEBHOOK"], BENCH_AUTH=os.environ["AUDIT_AUTH"]
    )
    subprocess.run(
        ["pnpm", "wrangler", "secret", "bulk", "--name", worker],
        input=json.dumps(payload),
        text=True,
        check=True,
    )
