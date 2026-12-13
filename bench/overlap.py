"""uv run modal run bench/overlap.py. Fixed fixture only, no user uploads."""

import json
from pathlib import Path

import modal
from images import _base, volume

app = modal.App("stemsep-overlap-staging")
image = _base.uv_pip_install("boto3==1.34.0").add_local_python_source(
    "stemsep", "images"
)


@app.function(
    image=image,
    gpu="A10",
    cpu=4,
    memory=8192,
    region="us",
    timeout=480,
    secrets=[modal.Secret.from_name("r2-creds")],
    volumes={"/data": volume},
)
def run():
    import hashlib
    import os
    import time
    import uuid
    from concurrent.futures import ThreadPoolExecutor

    import boto3

    from stemsep import Config, Separator, audio

    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ["R2_ENDPOINT"],
        aws_access_key_id=os.environ["R2_ACCESS_KEY"],
        aws_secret_access_key=os.environ["R2_SECRET_KEY"],
        region_name="auto",
    )
    bucket = os.environ["R2_BUCKET"]
    token = "audit-" + uuid.uuid4().hex
    key = f"uploads/{token}.mp3"
    path = "/data/testset/mixture.mp3"
    sep = Separator("htdemucs", Config(overlap=0.10, batch_size=8, precision="fp16"))
    keys = {k: f"stems/{token}/{k}.mp3" for k in sep.sources}
    expected = hashlib.sha256(Path(path).read_bytes()).digest()

    def get(**kw):
        return s3.get_object(Bucket=bucket, Key=key, **kw)

    def pump(body, stream):
        try:
            for chunk in body.iter_chunks(chunk_size=65536):
                stream.write(chunk)
            stream.finish()
        except Exception as exc:
            stream.fail(exc)
            raise
        finally:
            body.close()

    def job(mode, pool):
        first = {}
        start = time.perf_counter()
        if mode == "serial":
            s3.download_file(bucket, key, "/tmp/input.mp3")
            data = Path("/tmp/input.mp3").read_bytes()
            source = "/tmp/input.mp3"
        else:
            tail = pool.submit(get, Range="bytes=-128")
            response = get()
            last = tail.result()
            assert response["ETag"] == last["ETag"]
            source = audio.GrowingFile(response["ContentLength"], last["Body"].read())
            download = pool.submit(pump, response["Body"], source)
        early = mode == "lookahead"
        sep.config.first_batch = 1 if early else 2
        enc = audio.ParallelMP3(
            sep.sources,
            44100,
            2,
            workers=8,
            gain=0.5,
            first_segment=2 if early else 6,
            on_data=lambda k, b: first.setdefault(k, time.perf_counter() - start),
        )
        try:
            blocks = audio.decode_blocks(source, seconds=6 if early else 2)
            est = sep.separate_stream(blocks, sink=enc.feed)
            if mode != "serial":
                download.result()
                data = source.getvalue()
            assert hashlib.sha256(data).digest() == expected
            mp3 = enc.finish(est)
        finally:
            enc.close()
        encoded = time.perf_counter() - start

        def put(k):
            s3.put_object(
                Bucket=bucket, Key=keys[k], Body=mp3[k], ContentType="audio/mpeg"
            )

        list(pool.map(put, sep.sources))
        elapsed = time.perf_counter() - start
        assert set(first) == set(sep.sources)
        return {
            "mode": mode,
            "all_s": max(first.values()),
            "encoded_s": encoded,
            "r2_s": elapsed,
            "hashes": {k: hashlib.sha256(b).hexdigest() for k, b in mp3.items()},
        }

    modes = ["serial", "overlap", "lookahead"]
    try:
        s3.upload_file(path, bucket, key)
        with ThreadPoolExecutor(6) as pool:
            for mode in modes:
                job(mode, pool)
            return [job(modes[(i + j) % 3], pool) for i in range(6) for j in range(3)]
    finally:
        s3.delete_objects(
            Bucket=bucket,
            Delete={"Objects": [{"Key": k} for k in [key, *keys.values()]]},
        )


@app.local_entrypoint()
def main():
    path = Path(__file__).resolve().parents[1] / "results/audit/overlap.json"
    path.write_text(json.dumps({"overlap": run.remote()}, indent=2) + "\n")
