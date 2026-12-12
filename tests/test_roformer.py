"""The Mel-Band RoFormer and the hybrid, on the CPU with a small random
network: Kim's checkpoint is only on the bench (bench/roformer.py checks it
against ZFTurbo's code on a GPU)."""

import pytest
import torch
import torch.nn.functional as F

from stemsep import Config, Separator
from stemsep.roformer import (
    KIM_CONFIG, Hybrid, MelBandRoformer, RMSNorm, RoformerConfig, RoformerVocals, Rotary,
)  # fmt: skip

SR = 44100


def small_model() -> MelBandRoformer:
    torch.manual_seed(0)
    config = KIM_CONFIG | dict(dim=32, depth=1, heads=2, dim_head=16, mask_estimator_depth=1)
    return MelBandRoformer(**config).eval()


def test_rotary_matches_interleaved_pairs():
    rotary = Rotary(16)
    x = torch.randn(2, 3, 40, 16)
    freqs = torch.outer(torch.arange(40.0), rotary.inv_freq).repeat_interleave(2, -1)
    pairs = x.unflatten(-1, (-1, 2))
    rotated = torch.stack((-pairs[..., 1], pairs[..., 0]), -1).flatten(-2)
    expected = x * freqs.cos() + rotated * freqs.sin()
    assert torch.allclose(rotary(x), expected, atol=1e-5)
    # Its frequencies stay float32 when the model is cast.
    assert rotary.half().inv_freq.dtype == torch.float32


def test_rms_norm_in_half_precision():
    norm = RMSNorm(64)
    norm.gamma.data = torch.rand(64)
    x = torch.randn(5, 64)
    expected = F.normalize(x, dim=-1) * 8 * norm.gamma
    assert torch.allclose(norm(x), expected, atol=1e-5)
    # A silent band in float16 stays finite, though 1 / its norm can't.
    norm.half()
    out = norm(torch.cat([x, torch.full((1, 64), 1e-7)]).half())
    assert out.dtype == torch.float16 and torch.isfinite(out).all()
    # Float32 in, gamma's dtype out: how the band split takes the STFT.
    assert norm(torch.zeros(1, 64)).dtype == torch.float16


@pytest.mark.parametrize("overlap", [0.5, 0.1])
def test_stream_matches_whole_song(overlap):
    cfg = RoformerConfig(overlap=overlap, chunk=SR * 2, batch_size=3, precision="fp32")
    vocals = RoformerVocals(small_model(), cfg, device="cpu")
    torch.manual_seed(1)
    wav = torch.randn(2, SR * 9) * 0.1
    whole = vocals.separate(wav)
    assert whole.shape == wav.shape
    blocks = [wav[:, i * (SR // 3) : (i + 1) * (SR // 3)] for i in range(27)]
    pieces = list(vocals.stream(blocks))
    assert len(pieces) >= 2  # it streamed
    mix = torch.cat([m for m, _ in pieces], -1)
    streamed = torch.cat([v for _, v in pieces], -1)
    assert torch.equal(mix, wav)
    assert torch.allclose(streamed, whole, atol=1e-6)


def test_short_song():
    cfg = RoformerConfig(chunk=SR * 2, precision="fp32")
    vocals = RoformerVocals(small_model(), cfg, device="cpu")
    wav = torch.randn(2, SR // 2) * 0.1
    assert vocals.separate(wav).shape == wav.shape


@pytest.mark.slow
def test_hybrid_stems_add_up_to_the_mix():
    demucs = Separator("htdemucs", Config(batch_size=2), device="cpu")
    cfg = RoformerConfig(chunk=SR * 2, batch_size=2, precision="fp32")
    hybrid = Hybrid(demucs, RoformerVocals(small_model(), cfg, device="cpu"))
    torch.manual_seed(2)
    wav = torch.randn(2, SR * 12) * 0.1
    parts = []
    result = hybrid.separate_stream([wav[:, : SR * 5], wav[:, SR * 5 :]], sink=parts.append)
    assert list(result) == list(demucs.sources)
    assert torch.allclose(sum(result.values()), wav, atol=1e-5)
    for name in result:
        assert torch.allclose(torch.cat([p[name] for p in parts], -1), result[name], atol=1e-6)
