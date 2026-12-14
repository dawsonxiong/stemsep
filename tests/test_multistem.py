import pytest
import torch

from stemsep.multistem import MultiStem


@pytest.mark.parametrize("length", [1, 10, 11, 19, 20, 21, 27, 28, 29, 64, 103])
@pytest.mark.parametrize("overlap", [0, 0.1, 0.5, 0.75])
def test_stream(length, overlap):
    mix = torch.randn(2, length)
    sizes = []

    def predict(x):
        sizes.append(len(x))
        return torch.stack([x, -x], dim=1)

    sep = MultiStem(predict, ["a", "b"], 10, 3, overlap)
    parts = []
    est = sep.separate_stream(mix.split(3, dim=-1), sink=parts.append)
    assert sizes[0] == 1
    torch.testing.assert_close(est["a"], mix)
    torch.testing.assert_close(est["b"], -mix)
    torch.testing.assert_close(torch.cat([x["a"] for x in parts], -1), mix)


@pytest.mark.parametrize("length", [1, 47, 44101, 88203, 222222])
def test_streaming_sample_rate(length):
    from stemsep.audio import resample
    from stemsep.multistem import Resampled

    mix = torch.randn(2, length)
    sep = Resampled(
        MultiStem(lambda x: torch.stack([x, -x], dim=1), ["a", "b"], 96000, 8)
    )
    pieces = []
    est = sep.separate_stream(mix.split(773, dim=-1), sink=pieces.append)
    target = torch.from_numpy(
        resample(resample(mix.numpy().T, 44100, 48000), 48000, 44100).T
    )
    torch.testing.assert_close(est["a"], target)
    torch.testing.assert_close(torch.cat([x["b"] for x in pieces], -1), -target)


@pytest.mark.parametrize("length", [1, 4410, 8820, 9999, 32001])
def test_bleed_filter_independent_of_batch_boundaries(length):
    from stemsep.multistem import BleedFilter

    mix = torch.randn(2, length)
    pieces = torch.stack([mix, 0.001 * mix, torch.zeros_like(mix)])
    whole = BleedFilter().feed(mix, pieces, final=True)
    f = BleedFilter()
    blocks = []
    for start in range(0, length, 3521):
        blocks.append(
            f.feed(mix[:, start : start + 3521], pieces[:, :, start : start + 3521])
        )
    blocks.append(f.feed(mix[:, :0], pieces[:, :, :0], final=True))
    torch.testing.assert_close(torch.cat(blocks, -1), whole)
    assert torch.count_nonzero(whole[2]) == 0
    assert whole[1].abs().max() < pieces[1].abs().max() / 100
    torch.testing.assert_close(whole[0], mix / 1.0004)


def test_filtered_sink_is_the_same_as_whole_prediction():
    from stemsep.multistem import Resampled

    sep = Resampled(
        MultiStem(lambda x: torch.stack([x, 0.001 * x], dim=1), ["a", "b"], 96000, 8),
        suppress_bleed=True,
    )
    mix = torch.randn(2, 44100 * 18 + 73)
    chunks = []

    def blocks():
        yield mix[:, :92610]
        assert len(chunks) == 1
        yield mix[:, 92610:]

    out = sep.separate_stream(blocks(), sink=chunks.append)
    whole = sep.separate(mix)
    for k in out:
        torch.testing.assert_close(whole[k], out[k])
        torch.testing.assert_close(out[k], torch.cat([c[k] for c in chunks], dim=-1))
        assert out[k].shape == mix.shape
    assert out["b"].abs().max() < 0.0001
