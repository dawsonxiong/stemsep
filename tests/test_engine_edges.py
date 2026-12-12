"""Edge cases of the engine and audio I/O: odd lengths, silence, batching,
bag weights, autocast scope, and decoding/encoding against demucs.

Most engine tests swap the network for a pass-through, so every stem should
come back as the input mix and only the chunking, overlap-add and
normalization are under test. A few run the real model on one or two chunks.
"""

import shutil
import subprocess

import pytest
import torch

from stemsep import Config, Separator, plan_offsets
from stemsep import model as htd

SR = 44100


@pytest.fixture(scope="module")
def sep():
    return Separator("htdemucs", Config(batch_size=2), device="cpu")


@pytest.fixture(scope="module")
def seg(sep):
    return htd.segment_length(sep.bag.models[0])


# ---- plan_offsets -------------------------------------------------------


@pytest.mark.parametrize("overlap", [0.0, 0.1, 0.25, 0.5, 0.9])
def test_plan_offsets_edges(overlap):
    seg = 343_980
    stride = int((1 - overlap) * seg)
    for length in (1, 1023, seg - 1, seg, seg + 1, seg + stride, seg + stride + 1, 600 * SR):
        offsets = plan_offsets(length, seg, overlap)
        assert offsets[0] == 0
        if length <= seg:
            assert offsets == [0]
            continue
        assert offsets[-1] + seg == length
        gaps = [b - a for a, b in zip(offsets, offsets[1:])]
        # Strictly increasing, no wider than demucs's stride (so the overlap
        # is at least what was asked), and even to within a sample.
        assert min(gaps) > 0 and max(gaps) <= stride and max(gaps) - min(gaps) <= 1
        # No more chunks than needed.
        assert len(offsets) - 1 == -(-(length - seg) // stride)


# ---- the engine with a pass-through network -----------------------------


class PassThrough(torch.nn.Module):
    """Stands in for `Core`: hands `xt` back scaled by `factor`, and records
    batch sizes and whether autocast was on."""

    def __init__(self, factor=1.0):
        super().__init__()
        self.factor = factor
        self.batches = []
        self.autocast = []

    def forward(self, x, xt):
        self.batches.append(xt.shape[0])
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        return x, xt * self.factor


@pytest.fixture
def stub(sep, monkeypatch):
    """`sep` with the network replaced: every stem is chunk * factor."""
    autocast = {"pre": [], "post": []}

    def pre(model, mix):
        autocast["pre"].append(torch.is_autocast_enabled("cpu"))
        return htd.Spec(None, mix[:, :1, None, :1], mix, None, None, None, None)

    def post(model, spec, x, xt):
        autocast["post"].append(torch.is_autocast_enabled("cpu"))
        B, C, L = xt.shape
        return xt.float()[:, None].expand(B, len(model.sources), C, L)

    monkeypatch.setattr(htd, "pre", pre)
    monkeypatch.setattr(htd, "post", post)
    saved = (sep.config, sep._cores, sep.bag.models, sep.bag.weights)
    sep._cores = [PassThrough()]
    sep.autocast_log = autocast
    yield sep
    sep.config, sep._cores, sep.bag.models, sep.bag.weights = saved


@pytest.mark.parametrize("static_batch", [False, True])
def test_overlap_add_reconstructs(stub, seg, static_batch):
    stub.config = Config(batch_size=2, static_batch=static_batch)
    torch.manual_seed(0)
    # Under a hop, under a second, exactly a chunk, a sample over, and long
    # enough for an odd number of chunks (a padded last batch).
    for length in (2, 100, SR, seg, seg + 1, 3 * seg + 12_345):
        wav = torch.randn(2, length) * 0.1 + 0.01
        out = stub.separate(wav)
        for name, est in out.items():
            assert est.shape == wav.shape
            assert torch.allclose(est, wav, atol=1e-5), (length, name)
    batches = stub._cores[0].batches
    if static_batch:
        assert set(batches) == {2}
    else:
        assert 1 in batches  # the odd last batch ran unpadded


@pytest.mark.parametrize(
    "wav",
    [
        torch.zeros(2, 50_000),  # digital silence: demucs divides by 0
        torch.full((2, 50_000), 0.25),  # DC only: std 0, mean not
        torch.stack([torch.ones(50_000), -torch.ones(50_000)]) * 0.1,  # L = -R
        torch.tensor([[0.3], [-0.1]]),  # one sample: std is NaN
    ],
    ids=["silence", "dc", "cancelling", "one_sample"],
)
def test_degenerate_songs_round_trip(stub, wav):
    stub.config = Config(batch_size=2)
    for est in stub.separate(wav).values():
        assert torch.isfinite(est).all()
        assert torch.allclose(est, wav, atol=1e-5)


def test_rejects_bad_requests(stub):
    with pytest.raises(ValueError, match="no stems"):
        stub.separate(torch.zeros(2, 100), stems=[])
    with pytest.raises(ValueError, match="unknown"):
        stub.separate(torch.zeros(2, 100), stems=["kazoo"])
    with pytest.raises(ValueError, match="empty"):
        stub.separate(torch.zeros(2, 0))
    with pytest.raises(ValueError, match="expected"):
        stub.separate(torch.zeros(1, 100))


def test_progress_counts_chunks(stub, seg):
    stub.config = Config(batch_size=2)
    seen = []
    stub.separate(torch.randn(2, 3 * seg), progress=seen.append)
    n = len(plan_offsets(3 * seg, seg, 0.25))
    assert len(seen) == -(-n // 2)
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_autocast_only_around_the_network(stub):
    stub.config = Config(batch_size=2, precision="bf16")
    stub.separate(torch.randn(2, SR))
    assert stub._cores[0].autocast == [True]
    assert stub.autocast_log == {"pre": [False], "post": [False]}

    stub._cores = [PassThrough()]
    stub.config = Config(batch_size=2, precision="fp32")
    stub.separate(torch.randn(2, SR))
    assert stub._cores[0].autocast == [False]


def test_bag_weights_and_stem_subset(stub, seg):
    """A two-model bag, weighted per stem as demucs's BagOfModels is: each
    stem is the weighted mean of the models that have a say in it."""
    m = stub.bag.models[0]
    stub.bag.models = torch.nn.ModuleList([m, m])
    stub.bag.weights = [[1.0, 0.0, 2.0, 1.0], [3.0, 1.0, 0.0, 1.0]]
    a, b = PassThrough(2.0), PassThrough(-1.0)
    stub._cores = [a, b]
    stub.config = Config(batch_size=4)
    wav = torch.randn(2, seg + 5000) * 0.1
    ref = wav.mean(0)
    centred = wav - ref.mean()

    out = stub.separate(wav)
    for k, name in enumerate(stub.sources):
        wa, wb = stub.bag.weights[0][k], stub.bag.weights[1][k]
        factor = (2.0 * wa - 1.0 * wb) / (wa + wb)
        assert torch.allclose(out[name], centred * factor + ref.mean(), atol=1e-5), name

    # Only the second model has a say in "bass", so the first never runs.
    a.batches.clear(), b.batches.clear()
    out = stub.separate(wav, stems=["bass"])
    assert list(out) == ["bass"] and not a.batches and b.batches
    assert torch.allclose(out["bass"], -centred + ref.mean(), atol=1e-5)


@pytest.mark.parametrize("static_batch", [False, True])
@pytest.mark.parametrize("first_batch", [1, 2, 3])
def test_sink_gets_each_sample_once_in_order(stub, seg, static_batch, first_batch):
    stub.config = Config(batch_size=2, static_batch=static_batch, first_batch=first_batch)
    torch.manual_seed(0)
    for length in (2, seg, seg + 1, 3 * seg + 12_345, 7 * seg + 1):
        stub._cores = [PassThrough()]
        parts = []
        out = stub.separate(torch.randn(2, length) * 0.1, sink=parts.append)
        assert all(p["vocals"].shape[-1] > 0 for p in parts)
        for name in out:
            assert torch.equal(torch.cat([p[name] for p in parts], -1), out[name])
        n = len(plan_offsets(length, seg, stub.config.overlap))
        batches = stub._cores[0].batches
        # The small first batch is only for an eager network: a compiled one
        # would see a second shape.
        if not static_batch and n > first_batch:
            assert batches[0] == first_batch and len(parts) == len(batches)
        if static_batch:
            assert set(batches) == {2}


def test_sink_gets_a_bags_result_whole(stub, seg):
    """With two models, nothing is final until the second has run."""
    m = stub.bag.models[0]
    stub.bag.models = torch.nn.ModuleList([m, m])
    stub.bag.weights = [[1.0] * 4, [1.0] * 4]
    stub._cores = [PassThrough(2.0), PassThrough(-1.0)]
    stub.config = Config(batch_size=2)
    parts = []
    out = stub.separate(torch.randn(2, 3 * seg) * 0.1, sink=parts.append)
    assert len(parts) == 1 and all(torch.equal(parts[0][n], out[n]) for n in out)


# ---- the real model -----------------------------------------------------


def test_real_model_silence_and_tiny_input(sep):
    sep.config = Config(batch_size=2)
    out = sep.separate(torch.zeros(2, 4 * SR))
    for est in out.values():
        assert torch.isfinite(est).all() and est.abs().max() == 0
    # Shorter than a hop: the chunk is zero-padded, so `_spec`'s reflect
    # padding never sees fewer samples than it needs.
    wav = torch.randn(2, 300) * 0.1
    out = sep.separate(wav)
    for est in out.values():
        assert est.shape == wav.shape and torch.isfinite(est).all()


def test_real_model_padded_batch_matches(sep, seg):
    torch.manual_seed(3)
    wav = torch.randn(2, seg + SR) * 0.1  # two chunks
    sep.config = Config(batch_size=3, static_batch=True)  # one zero chunk added
    padded = sep.separate(wav)
    sep.config = Config(batch_size=1)
    plain = sep.separate(wav)
    sep.config = Config(batch_size=2)
    for name in sep.sources:
        assert torch.allclose(padded[name], plain[name], atol=1e-4), name


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_split_forward_on_mps(sep):
    sub = sep.bag.models[0]
    mix = torch.randn(1, 2, htd.segment_length(sub)) * 0.1
    with torch.inference_mode():
        expected = htd.forward(sub, htd.Core(sub), mix)
        sub.to("mps")
        try:
            got = htd.forward(sub, htd.Core(sub), mix.to("mps"))
        finally:
            sub.to("cpu")
    assert got.device.type == "mps"
    assert torch.allclose(got.cpu(), expected, atol=1e-3)


# ---- audio I/O ----------------------------------------------------------

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")


def _tone(path, channels, rate=48_000, seconds=1):
    graph = f"sine=frequency=440:sample_rate={rate}:duration={seconds}"
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", graph,
         "-af", f"pan={channels}c|" + "|".join(f"c{i}=c0" for i in range(channels)),
         str(path)],
        check=True,
    )  # fmt: skip


@needs_ffmpeg
@pytest.mark.parametrize("channels", [1, 2, 6])
def test_decode_matches_demucs_audiofile(tmp_path, channels):
    """Mono is copied at full level and extra channels dropped, not ffmpeg's
    `-ac 2` downmix. At the file's own rate, so no resampling: that's soxr's
    here and ffmpeg's in demucs."""
    from demucs.audio import AudioFile

    from stemsep.audio import decode

    path = tmp_path / f"tone{channels}.wav"
    _tone(path, channels)
    ours = decode(str(path), 48_000, 2)
    theirs = AudioFile(path).read(streams=0, samplerate=48_000, channels=2)
    assert ours.shape == theirs.shape
    assert torch.equal(ours, theirs)


@needs_ffmpeg
@pytest.mark.parametrize("suffix", ["wav", "m4a"])
def test_decode_resamples_with_soxr(tmp_path, suffix):
    """In process or through ffmpeg, a 48 kHz file comes out as soxr makes
    it, and within a hair of ffmpeg's own resampler."""
    import numpy as np
    import soxr

    from stemsep.audio import _read_ffmpeg, decode
    from stemsep.quality import sdr

    path = tmp_path / f"tone.{suffix}"
    _tone(path, 2, seconds=3)
    native, rate = _read_ffmpeg(str(path))
    assert rate == 48_000
    ours = decode(str(path), SR, 2)
    expected = soxr.resample(native, rate, SR, quality="HQ")
    assert torch.equal(ours, torch.from_numpy(np.ascontiguousarray(expected.T, dtype=np.float32)))
    from demucs.audio import AudioFile

    theirs = AudioFile(path).read(streams=0, samplerate=SR, channels=2)
    n = min(ours.shape[-1], theirs.shape[-1])
    assert abs(ours.shape[-1] - theirs.shape[-1]) <= 1
    assert sdr(theirs[:, 1000 : n - 1000], ours[:, 1000 : n - 1000]) > 40


@needs_ffmpeg
def test_decode_errors(tmp_path):
    from stemsep.audio import DecodeError, decode

    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio at all")
    with pytest.raises(DecodeError):
        decode(str(bad))


@needs_ffmpeg
def test_encode_mp3_rescales_and_keeps_shape(tmp_path):
    from stemsep.audio import decode, encode_mp3

    t = torch.arange(3 * SR) / SR
    left = 2.0 * torch.sin(2 * torch.pi * 440 * t)  # would clip
    wav = torch.stack([left, 0.5 * left])
    path = tmp_path / "out"  # no extension: the format is given explicitly
    encode_mp3(wav, str(path), SR)
    back = decode(str(path), SR, 2)
    assert abs(back.shape[-1] - wav.shape[-1]) < SR // 10
    # Scaled down as a whole, as demucs's clip="rescale" does: just under
    # full scale, channels in the same ratio.
    peaks = back.abs().amax(-1)
    assert 0.9 < peaks[0] < 1.05
    assert abs(peaks[1] / peaks[0] - 0.5) < 0.02


@needs_ffmpeg
def test_decode_paths_agree(tmp_path):
    """MP3 at 44.1 kHz is read by libsndfile; it matches ffmpeg's decode."""
    import subprocess

    from stemsep.audio import _read_ffmpeg, decode

    path = tmp_path / "tone.mp3"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=3",
         "-ac", "2", "-ar", str(SR), "-b:a", "192k", str(path)],
        check=True,
    )  # fmt: skip
    ours = decode(str(path), SR, 2)
    theirs = torch.from_numpy(_read_ffmpeg(str(path))[0].T.copy())
    assert ours.shape == theirs.shape
    assert (ours - theirs).abs().max() < 1e-4


@needs_ffmpeg
def test_decode_resamples_through_ffmpeg(tmp_path):
    import subprocess

    from stemsep.audio import decode

    path = tmp_path / "tone48k.wav"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "sine=f=440:d=2",
         "-ar", "48000", str(path)],
        check=True,
    )  # fmt: skip
    wav = decode(str(path), SR, 2)
    assert wav.shape[0] == 2
    assert abs(wav.shape[1] - 2 * SR) < 100


@needs_ffmpeg
def test_decode_reads_a_vbr_mp3_without_a_xing_header_to_the_end(tmp_path):
    """Without the header, libsndfile guesses the length from the first
    frame's bitrate and reads no further, so a loud start cut the song short."""
    from stemsep.audio import _read_ffmpeg, decode

    path = tmp_path / "vbr.mp3"
    graph = "anoisesrc=d=2:a=0.5,apad=whole_dur=8"  # loud, then silent
    subprocess.run(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-f", "lavfi", "-i", graph,
         "-ac", "2", "-ar", str(SR), "-q:a", "0", "-write_xing", "0", str(path)],
        check=True,
    )  # fmt: skip
    assert decode(str(path), SR, 2).shape[-1] == _read_ffmpeg(str(path))[0].shape[0]


@needs_ffmpeg
def test_decode_keeps_ffmpegs_channel_order(tmp_path):
    """Vorbis orders three channels left, centre, right; ffmpeg, and so
    demucs, hands them over as left, right, centre."""
    import soundfile as sf

    from stemsep.audio import _read_ffmpeg, decode

    path = tmp_path / "three.ogg"
    t = torch.arange(SR) / SR
    tone = torch.sin(2 * torch.pi * 440 * t)[:, None] * torch.tensor([1.0, 0.5, 0.25])
    sf.write(path, tone.numpy(), SR, format="OGG", subtype="VORBIS")
    theirs = torch.from_numpy(_read_ffmpeg(str(path))[0][:, :2].T.copy())
    assert (decode(str(path), SR, 2) - theirs).abs().max() < 1e-4


@needs_ffmpeg
def test_decode_reads_a_wav_whose_header_says_its_empty(tmp_path):
    """As one left by a recorder that stopped before filling in the sizes:
    libsndfile believes the header, ffmpeg reads to the end."""
    from stemsep.audio import decode

    path = tmp_path / "unfinished.wav"
    _tone(path, 2, rate=SR)
    data = bytearray(path.read_bytes())
    at = data.find(b"data")
    data[at + 4 : at + 8] = bytes(4)
    path.write_bytes(data)
    assert decode(str(path), SR, 2).shape[-1] == SR


# ---- separate_stream -----------------------------------------------------


def _blocks(wav, size):
    for a in range(0, wav.shape[-1], size):
        yield wav[:, a : a + size]


@pytest.mark.parametrize("static_batch", [False, True])
@pytest.mark.parametrize("block", [1_000, SR, 10**9])
def test_stream_reconstructs_and_streams_each_sample_once(stub, seg, static_batch, block):
    stub.config = Config(batch_size=2, static_batch=static_batch)
    torch.manual_seed(3)
    for length in (1, 100, seg - 1, seg, seg + 1, 3 * seg + 12_345, 7 * seg):
        wav = torch.randn(2, length) * 0.1 + 0.01
        parts = []
        out = stub.separate_stream(_blocks(wav, block), sink=parts.append)
        for name, est in out.items():
            assert est.shape == wav.shape
            assert torch.allclose(est, wav, atol=1e-5), (length, name)
            streamed = torch.cat([p[name] for p in parts], -1)
            assert torch.equal(streamed, est), (length, name)
        assert all(p["vocals"].shape[-1] > 0 for p in parts)


def test_stream_starts_before_the_song_ends(stub, seg):
    """Batches run while blocks still arrive, not all at the end."""
    stub.config = Config(batch_size=2)
    wav = torch.randn(2, 10 * seg) * 0.1
    ran_before_end = []

    def blocks():
        for b in _blocks(wav, SR):
            yield b
            ran_before_end.append(len(stub._cores[0].batches))

    stub._cores[0].batches.clear()
    stub.separate_stream(blocks(), sink=lambda _: None)
    assert ran_before_end[len(ran_before_end) // 2] > 0


def test_stream_runs_each_chunk_once(stub, seg):
    stride = int(0.75 * seg)
    for length, chunks in ((seg, 1), (seg + 1, 2), (seg + 3 * stride, 4), (seg + 3 * stride + 1, 5)):
        for batch_size in (1, 2):
            stub.config = Config(batch_size=batch_size)
            stub._cores[0].batches.clear()
            stub.separate_stream(_blocks(torch.randn(2, length) * 0.1, SR))
            assert sum(stub._cores[0].batches) == chunks, (length, batch_size)


def test_stream_rejects_bad_blocks(stub):
    stub.config = Config(batch_size=2)
    with pytest.raises(ValueError):
        stub.separate_stream(iter([torch.zeros(3, 10)]))
    with pytest.raises(ValueError):
        stub.separate_stream(iter([]))


def test_stream_real_model(sep):
    torch.manual_seed(4)
    wav = torch.randn(2, SR * 12) * 0.1
    out = sep.separate_stream(_blocks(wav, SR // 2))
    assert set(out) == set(sep.sources)
    assert all(v.shape == wav.shape and torch.isfinite(v).all() for v in out.values())


@needs_ffmpeg
def test_decode_blocks_matches_decode(tmp_path):
    from stemsep.audio import NotStreamable, decode, decode_blocks

    mp3, mono, rate = tmp_path / "t.mp3", tmp_path / "m.wav", tmp_path / "r.wav"
    lavfi = ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i"]
    subprocess.run([*lavfi, "sine=f=440:d=5", "-ac", "2", "-ar", str(SR), "-b:a", "192k", str(mp3)], check=True)
    subprocess.run([*lavfi, "sine=f=330:d=3", "-ac", "1", "-ar", str(SR), str(mono)], check=True)
    subprocess.run([*lavfi, "sine=f=330:d=3", "-ar", "48000", str(rate)], check=True)
    # Its Xing header still counts every frame: the reads come up short.
    cut = tmp_path / "cut.mp3"
    cut.write_bytes(mp3.read_bytes()[: mp3.stat().st_size // 2])
    for path in (mp3, mono, cut, rate):
        whole = decode(str(path), SR, 2)
        streamed = torch.cat(list(decode_blocks(str(path), SR, 2, seconds=0.7)), -1)
        # libsndfile's MP3 reads differ in the last bit between block sizes.
        assert whole.shape == streamed.shape and torch.allclose(whole, streamed, atol=1e-6), path
    # soxr streams to the same samples as its one-shot resample.
    assert torch.equal(decode(str(rate), SR, 2), torch.cat(list(decode_blocks(str(rate), SR, 2)), -1))
    six = tmp_path / "six.wav"
    _tone(six, 6)
    with pytest.raises(NotStreamable):
        list(decode_blocks(str(six), SR, 2))
