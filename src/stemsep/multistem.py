"""Streaming overlap-add for fixed-window waveform models."""

from collections.abc import Iterable

import torch


class MultiStem:
    samplerate = 44100
    audio_channels = 2

    def __init__(self, predict, names, chunk, batch_size=2, overlap=0.1):
        if not 0 <= overlap < 1 or chunk < 2 or batch_size < 1:
            raise ValueError("Invalid streaming geometry")
        self.sources = list(names)
        self.predict = predict
        self.chunk = chunk
        self.stride = max(1, int(chunk * (1 - overlap)))
        self.batch_size = batch_size

    def separate(self, wav, **kwargs):
        return self.separate_stream([wav], **kwargs)

    @torch.inference_mode()
    def separate_stream(self, blocks: Iterable[torch.Tensor], sink=None):
        # The first window runs alone. Later batches share one boundary
        # with their predecessor. Keep the tail until its last contributor.
        n = self.chunk
        step = self.stride
        edge = n - step
        weight = torch.ones(n)
        if edge:
            ramp = torch.arange(1, edge + 1) / (edge + 1)
            weight = torch.minimum(
                weight, torch.nn.functional.pad(ramp, (0, step), value=1)
            )
            weight = torch.minimum(weight, weight.flip(0))
        pending = torch.empty(2, 0)
        out = torch.zeros(len(self.sources), 2, n)
        norm = torch.zeros(n)
        parts = []
        batch = 1
        seen = 0
        emitted = 0

        def emit(count):
            nonlocal emitted
            piece = out[:, :, :count] / norm[:count]
            parts.append(piece)
            emitted += count
            if sink is not None:
                sink(dict(zip(self.sources, piece, strict=True)))

        def run(size):
            nonlocal pending
            windows = pending.unfold(-1, n, step).transpose(0, 1)[:size].contiguous()
            pred = self.predict(windows).float().cpu()
            if pred.shape != (size, len(self.sources), 2, n):
                raise ValueError(f"unexpected model shape {pred.shape}")
            for piece in pred:
                out.addcmul_(piece, weight)
                norm.add_(weight)
                emit(min(step, seen - emitted))
                if edge:
                    out[:, :, :edge] = out[:, :, step:].clone()
                    norm[:edge] = norm[step:].clone()
                out[:, :, edge:].zero_()
                norm[edge:].zero_()
            pending = pending[:, size * step :]

        for block in blocks:
            if block.ndim != 2 or block.shape[0] != 2:
                raise ValueError("expected stereo blocks")
            seen += block.shape[-1]
            pending = torch.cat((pending, block), -1)
            while pending.shape[-1] >= n + (batch - 1) * step:
                run(batch)
                batch = self.batch_size
        if not seen:
            raise ValueError("empty input")
        # An exact boundary already has its final overlap. Do not add a
        # padded copy of that overlap as another prediction.
        if not emitted or pending.shape[-1] > edge:
            count = max(1, (pending.shape[-1] - edge + step - 1) // step)
            pad = n + (count - 1) * step - pending.shape[-1]
            pending = torch.nn.functional.pad(pending, (0, pad))
            run(count)
        if emitted < seen:
            emit(seen - emitted)
        result = torch.cat(parts, -1)
        if not torch.isfinite(result).all():
            raise ValueError("non-finite model output")
        return dict(zip(self.sources, result, strict=True))


class Resampled:
    """Convert once on each side of a 48 kHz separator, including the sink."""

    samplerate = 44100
    audio_channels = 2

    def __init__(self, separator, suppress_bleed=False):
        self.suppress_bleed = suppress_bleed
        self.separator = separator
        self.sources = separator.sources

    def separate(self, wav, **kwargs):
        return self.separate_stream([wav], **kwargs)

    def separate_stream(self, blocks, sink=None):
        import numpy as np
        import soxr

        up = soxr.ResampleStream(44100, 48000, 2, dtype="float32", quality="HQ")
        down = soxr.ResampleStream(
            48000, 44100, 2 * len(self.sources), dtype="float32", quality="HQ"
        )
        length = 0
        parts = []
        bleed = BleedFilter() if self.suppress_bleed else None
        buffered = torch.empty(2, 0)

        def convert():
            nonlocal length, buffered
            for block in blocks:
                if bleed is not None:
                    buffered = torch.cat((buffered, block), dim=-1)
                length += block.shape[-1]
                samples = up.resample_chunk(block.numpy().T.copy())
                if len(samples):
                    yield torch.from_numpy(samples.T.copy())
            tail = up.resample_chunk(np.empty((0, 2), dtype=np.float32), last=True)
            if len(tail):
                yield torch.from_numpy(tail.T.copy())

        def push(chunk):
            nonlocal buffered
            last = chunk is None
            if last:
                data = np.empty((0, 2 * len(self.sources)), dtype=np.float32)
            else:
                data = (
                    torch.cat([chunk[s] for s in self.sources]).T.contiguous().numpy()
                )
            result = down.resample_chunk(data, last=last)
            samples = torch.from_numpy(result.T.copy()).view(
                len(self.sources), 2, len(result)
            )
            if bleed is not None:
                mix, buffered = buffered[:, : len(result)], buffered[:, len(result) :]
                samples = bleed.feed(mix, samples, final=last)
            if samples.shape[-1]:
                parts.append(samples)
                if sink is not None:
                    sink(dict(zip(self.sources, samples, strict=True)))

        self.separator.separate_stream(convert(), sink=push)
        push(None)
        stems = torch.cat(parts, dim=-1)
        if stems.shape[-1] != length:
            raise ValueError("sample count changed during resampling")
        return dict(zip(self.sources, stems, strict=True))


class BleedFilter:
    """Reduce a quiet estimate only relative to concurrent mix power.

    Measure stereo power on fixed 100 ms intervals. Interpolate the resulting
    gain between window centres. Retain the last interval until its right
    neighbour arrives so a network batch boundary cannot create a step.
    """

    window = 4410

    def __init__(self):
        self.pending = None
        self.previous = None

    def feed(self, mix, stems, final=False):
        from torch.nn import functional as F

        w = self.window
        samples = torch.cat((mix.unsqueeze(0), stems))
        if self.pending is not None:
            samples = torch.cat((self.pending, samples), dim=-1)
        n = samples.shape[-1]
        emit = n if final else max(0, (n // w - 1) * w)
        self.pending = None if final else samples[..., emit:].clone()
        if not emit:
            return samples[1:, :, :0]
        power = F.avg_pool1d(
            samples.square().mean(1, keepdim=True), w, w, ceil_mode=True
        )
        gain = power[1:] / (power[1:] + 0.0004 * power[:1] + 1e-12)
        left = gain[..., :1] if self.previous is None else self.previous
        if not final:
            self.previous = gain[..., emit // w - 1 : emit // w].clone()
        curve = F.interpolate(
            torch.cat((left, gain), dim=-1),
            scale_factor=w,
            mode="linear",
            align_corners=False,
        )
        return samples[1:, :, :emit] * curve[..., w : w + emit]
