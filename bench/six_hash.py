"""Read the complete digests from the previously built Demucs benchmark image."""

import modal
from images import image

app = modal.App("stemsep-six-hash-staging")


@app.function(image=image, cpu=1, memory=1024, timeout=90, scaledown_window=2)
def hashes():
    import hashlib
    from pathlib import Path

    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in Path("/root/.cache/torch/hub/checkpoints").glob("*.th")
    }


@app.local_entrypoint()
def main():
    for f, sha in hashes.remote().items():
        print("https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/" + f, sha)
