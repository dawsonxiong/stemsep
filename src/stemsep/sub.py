"""The perceptual four-output SubRoformer, loaded only in the dedicated pool."""

from pathlib import Path

import torch

from .multistem import MultiStem, Resampled


class SubRoformer(Resampled):
    def __init__(
        self,
        checkpoint: str,
        device="cuda",
        batch_size=8,
        overlap=0.10,
        suppress_bleed=True,
    ):
        from subroformer.inference.engine import load_separator

        path = Path(checkpoint)
        if not path.is_file():
            raise FileNotFoundError(checkpoint)
        self.model, cfg = load_separator(
            checkpoint_path=path, device=device, local_files_only=True
        )
        names = list(cfg.training.instruments)
        if (
            cfg.audio.sample_rate != 48000
            or cfg.audio.chunk_size != 96000
            or names != ["vocals", "bass", "drums", "other"]
        ):
            raise ValueError("Unexpected SubRoformer config")
        self.device = torch.device(device)
        super().__init__(
            MultiStem(self.predict, names, cfg.audio.chunk_size, batch_size, overlap),
            suppress_bleed=suppress_bleed,
        )

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def predict(self, windows):
        with torch.autocast(
            "cuda", dtype=torch.float16, enabled=self.device.type == "cuda"
        ):
            return self.model(windows.to(self.device))
