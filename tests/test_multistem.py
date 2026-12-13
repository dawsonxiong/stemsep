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
