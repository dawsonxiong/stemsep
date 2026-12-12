"""Decoding a file while it's still arriving (`GrowingFile`)."""

import subprocess
import threading
import time

import pytest
import torch

from stemsep.audio import GrowingFile, NotStreamable, decode, decode_blocks

SR = 44100


def make(tmp_path, suffix, rate=SR, seconds=20, extra=()):
    path = tmp_path / f"song.{suffix}"
    graph = f"sine=f=220:d={seconds}:sample_rate={rate},volume=0.5"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi", "-i", graph,
                    "-ac", "2", *extra, str(path)], check=True)  # fmt: skip
    return path


def arriving(data: bytes, part: int = 32768, delay: float = 0.002, size=True, tail=0):
    """A GrowingFile written `part` bytes at a time on a thread."""
    f = GrowingFile(len(data) if size else None, data[len(data) - tail :] if tail else b"")

    def write():
        for i in range(0, len(data), part):
            f.write(data[i : i + part])
            time.sleep(delay)
        f.finish()

    threading.Thread(target=write, daemon=True).start()
    return f


@pytest.mark.parametrize(
    "suffix, rate, extra",
    [("mp3", SR, ("-b:a", "192k")), ("wav", SR, ()), ("flac", SR, ()), ("ogg", SR, ("-c:a", "vorbis", "-strict", "-2")),
     ("mp3", 48000, ("-b:a", "192k")), ("wav", 48000, ())],
)  # fmt: skip
def test_decodes_as_it_arrives(tmp_path, suffix, rate, extra):
    path = make(tmp_path, suffix, rate, extra=extra)
    data = path.read_bytes()
    f = arriving(data, tail=128 if suffix == "mp3" else 0)
    blocks, seen = [], []
    for block in decode_blocks(f, SR, 2, seconds=1.0):
        blocks.append(block)
        seen.append(f.received)
    whole = decode(str(path), SR, 2)
    streamed = torch.cat(blocks, -1)
    assert streamed.shape == whole.shape
    assert torch.allclose(streamed, whole, atol=1e-6)
    if suffix == "ogg":
        # libsndfile reads an Ogg file's last page for its length when it
        # opens it, so Ogg waits for the whole file.
        return
    # The first block came from the start of the file, not after all of it.
    assert seen[0] < 0.35 * len(data), (suffix, seen[0], len(data))


def test_an_mp3_without_its_tail_waits_for_the_end(tmp_path):
    data = make(tmp_path, "mp3", extra=("-b:a", "192k")).read_bytes()
    f = arriving(data)
    seen = [f.received for _ in decode_blocks(f, SR, 2)]
    assert seen[0] == len(data)


def test_an_id3v1_tag_in_the_tail(tmp_path):
    path = make(tmp_path, "mp3", extra=("-b:a", "192k", "-write_id3v1", "1", "-metadata", "title=x"))
    data = path.read_bytes()
    assert data[-128:-125] == b"TAG"
    f = arriving(data, tail=128)
    assert torch.allclose(torch.cat(list(decode_blocks(f, SR, 2)), -1), decode(str(path), SR, 2), atol=1e-6)


def test_without_a_size_it_waits_for_the_end(tmp_path):
    data = make(tmp_path, "wav").read_bytes()
    f = arriving(data, size=False)
    blocks = list(decode_blocks(f, SR, 2))
    assert torch.cat(blocks, -1).shape[-1] == 20 * SR


def test_a_failed_upload_stops_the_reader(tmp_path):
    data = make(tmp_path, "wav").read_bytes()
    f = GrowingFile(len(data))
    f.write(data[: len(data) // 3])

    def fail():
        time.sleep(0.05)
        f.fail(OSError("upload failed"))

    threading.Thread(target=fail, daemon=True).start()
    with pytest.raises((OSError, NotStreamable)):
        list(decode_blocks(f, SR, 2))


def test_a_short_upload_is_an_error(tmp_path):
    f = GrowingFile(100)
    f.write(b"x" * 10)
    f.finish()
    with pytest.raises(OSError):
        f.getvalue()


def test_reads_past_the_end_come_up_short():
    f = GrowingFile()
    f.write(b"abc")
    f.finish()
    buf = bytearray(10)
    assert f.readinto(buf) == 3 and bytes(buf[:3]) == b"abc"
    assert f.readinto(buf) == 0
    assert f.seek(-1, 2) == 2
