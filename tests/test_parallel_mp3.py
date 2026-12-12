"""Stems encoded in segments at once and spliced into one MP3."""

import io

import numpy as np
import pytest
import soundfile as sf
import torch

from stemsep import audio
from stemsep.audio import (
    ParallelMP3,
    StreamingMP3,
    _encode_segmented,
    _rescale,
    _side_info,
    mp3_bytes,
    mp3_frames,
)

SR = 44100
DELAY = 1105  # LAME's 576 plus the decoder's 529 (stemplayer's ENCODER_DELAY)


def music(seconds: float, seed: int = 0, level: float = 0.1) -> torch.Tensor:
    """Something with transients and tones, so LAME switches block types and
    leans on its bit reservoir."""
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(int(seconds * SR)) / SR
    tones = sum(torch.sin(2 * torch.pi * f * t + p) for f, p in ((110, 0), (440, 1), (1320, 2)))
    hits = (torch.rand(t.shape, generator=g) < 4 / SR).float()  # ~4 clicks a second
    decay = torch.exp(-torch.arange(2000) / 300.0)
    drums = torch.nn.functional.conv1d(hits[None, None], decay.flip(0)[None, None], padding=1999)[0, 0, : t.numel()]
    noise = torch.randn(2, t.numel(), generator=g) * drums
    return level * (0.2 * tones + noise)


def decode(data: bytes) -> np.ndarray:
    out, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    assert rate == SR
    return out


def snr(reference: torch.Tensor, data: bytes) -> float:
    ref = reference.T.double().numpy()
    got = decode(data)[DELAY : DELAY + len(ref)].astype(np.float64)
    return 10 * np.log10((ref**2).sum() / ((ref - got) ** 2).sum())


def check_reservoir(data: bytes) -> None:
    """Every frame's main data starts after the last one's ended and no
    further back than the frames before it hold: what a decoder needs, checked
    without trusting a decoder to complain."""
    end = 0  # where the previous frame's main data ended, in main-data bytes
    area = 0  # main-data bytes in the frames so far
    for f in mp3_frames(data):
        mdb, _ = _side_info(data, f)
        side = 17 if f.mono else 32
        start = area - mdb
        assert start >= end, f"frame at byte {f.pos} reaches back into the frame before's data"
        bits = _main_data_bits(data, f)
        area += f.size - (f.side - f.pos) - side
        end = start + (bits + 7) // 8
        assert end <= area, f"frame at byte {f.pos} runs past its own end"


def _main_data_bits(data: bytes, f) -> int:
    length = 17 if f.mono else 32
    v = int.from_bytes(data[f.side : f.side + length], "big")
    channels = 1 if f.mono else 2
    offset = 9 + (5 if f.mono else 3) + 4 * channels
    total = 0
    for _ in range(2 * channels):
        total += (v >> (8 * length - offset - 12)) & 0xFFF
        offset += 59
    return total


def feed_in_pieces(enc, stems: dict, sizes=(14 * SR, 30 * SR, 7, 30 * SR)):
    start, length = 0, next(iter(stems.values())).shape[-1]
    for n in [*sizes, None]:
        end = length if n is None else min(length, start + n)
        if end > start:  # a separator never hands out nothing
            enc.feed({k: v[:, start:end] for k, v in stems.items()})
        if n is None:
            break
        start = end


@pytest.mark.parametrize("seconds", [40, 9.5])
def test_spliced_like_one_encoder(seconds):
    wav = music(seconds)
    enc = ParallelMP3(["a"], SR, 2, workers=4, segment=4.0, first_segment=2.0)
    feed_in_pieces(enc, {"a": wav}, sizes=(3 * SR, 5 * SR, 11, 6 * SR))
    out = enc.finish({"a": wav})["a"]
    whole = mp3_bytes(wav, SR)
    check_reservoir(out)
    assert len(mp3_frames(out)) == len(mp3_frames(whole))
    assert len(decode(out)) == len(decode(whole))
    # The same quality: different bytes, as each segment's encoder made its
    # own choices, but no worse.
    assert snr(wav, out) > snr(wav, whole) - 0.05
    if seconds > 10:
        assert len(enc._stems["a"].seams) >= 5


def test_on_data_hands_out_the_mp3_in_order():
    wav = music(30, seed=3)
    pieces = []
    enc = ParallelMP3(["a", "b"], SR, 2, workers=3, segment=4.0, first_segment=2.0,
                      on_data=lambda name, chunk: pieces.append((name, chunk)))  # fmt: skip
    feed_in_pieces(enc, {"a": wav, "b": wav * 0.5})
    out = enc.finish({"a": wav, "b": wav * 0.5})
    for name in out:
        assert b"".join(c for n, c in pieces if n == name) == out[name]


def test_a_seam_that_wont_fit_merges_the_segments(monkeypatch):
    wav = music(30, seed=5)
    calls = []
    seam = audio._SegmentedStem._seam

    def refuse_some(self, a, b):
        calls.append(a.start)
        return None if len(calls) in (1, 3) else seam(self, a, b)

    monkeypatch.setattr(audio._SegmentedStem, "_seam", refuse_some)
    pieces = []
    enc = ParallelMP3(["a"], SR, 2, workers=4, segment=4.0, first_segment=2.0,
                      on_data=lambda _, chunk: pieces.append(chunk))  # fmt: skip
    feed_in_pieces(enc, {"a": wav})
    out = enc.finish({"a": wav})["a"]
    assert b"".join(pieces) == out
    check_reservoir(out)
    assert len(decode(out)) == len(decode(mp3_bytes(wav, SR)))
    assert snr(wav, out) > snr(wav, mp3_bytes(wav, SR)) - 0.05


def test_a_stem_that_would_clip_is_encoded_again_whole():
    quiet, loud = music(20, seed=1), music(20, seed=2, level=0.6)
    stems = {"quiet": quiet, "loud": loud}
    enc = ParallelMP3(stems, SR, 2, workers=4, segment=4.0, gain=0.5)
    ref = StreamingMP3(stems, SR, 2, gain=0.5)
    feed_in_pieces(enc, stems)
    feed_in_pieces(ref, stems)
    out, expected = enc.finish(stems), ref.finish(stems)
    assert enc.rescaled == ref.rescaled == {"loud"}
    assert enc.gains == pytest.approx(ref.gains)
    with audio.ThreadPoolExecutor(2) as pool:
        again = _encode_segmented(_rescale(loud * 0.5), pool, SR, 192, audio.QUALITY, 4.0)
    assert out["loud"] == again
    check_reservoir(out["loud"])
    assert len(decode(out["quiet"])) == len(decode(expected["quiet"]))


@pytest.mark.parametrize("length", [1, 1151, 1152, 5000, 3 * SR])
def test_tiny_stems(length):
    wav = music(4)[:, :length]
    enc = ParallelMP3(["a"], SR, 2, workers=2, segment=1.0, first_segment=1.0)
    enc.feed({"a": wav})
    out = enc.finish({"a": wav})["a"]
    whole = mp3_bytes(wav, SR)
    assert len(mp3_frames(out)) == len(mp3_frames(whole))


def test_errors_surface_and_close_is_safe():
    enc = ParallelMP3(["a"], SR, 2, workers=2, segment=1.0, first_segment=1.0)
    enc.feed({"a": torch.zeros(2, 3 * SR)})
    with pytest.raises(Exception):
        enc.feed({"a": torch.zeros(3, 3 * SR)})  # three channels
        enc.finish({"a": torch.zeros(2, 3 * SR)})
    enc.close()
    enc = ParallelMP3(["a"], SR, 2, workers=2)
    enc.feed({"a": music(10)})
    enc.close()
    enc.close()


def test_the_encoder_delay_is_one_lames():
    """stemplayer trims 1105 samples (LAME's 576 and the decoder's 529) from
    the start of every stem: impulses anywhere, seams included, land there."""
    wav = music(30, seed=7) * 0.2
    at = [20_000, 4 * SR, 4 * SR + 1152 * 3, 17 * SR + 5, 29 * SR]
    for a in at:
        wav[:, a] = 0.9
    enc = ParallelMP3(["a"], SR, 2, workers=4, segment=4.0, first_segment=2.0)
    feed_in_pieces(enc, {"a": wav})
    decoded = decode(enc.finish({"a": wav})["a"])[:, 0]
    for a in at:
        window = np.abs(decoded[a + DELAY - 50 : a + DELAY + 50])
        assert abs(int(np.argmax(window)) - 50) <= 2, a
