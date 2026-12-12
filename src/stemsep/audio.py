"""Decoding and encoding, with ffmpeg in subprocesses.

Subprocesses rather than torchaudio: no dependency on torchaudio's shifting
I/O backends, and encoders in separate processes really do run side by side.
"""

from __future__ import annotations

import io
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator

import numpy as np
import torch


class DecodeError(RuntimeError):
    """ffmpeg couldn't read the input as audio."""


def decode(path: str, samplerate: int = 44100, channels: int = 2) -> torch.Tensor:
    """The first audio stream of `path` as a float32 [channels, length]
    tensor, remixed as demucs's AudioFile does: mono is copied to every
    channel and extra channels are dropped. ffmpeg's own `-ac` would upmix
    mono 3 dB quieter and fold surround channels in.

    MP3, WAV, FLAC and Ogg are read in process by libsndfile, which for a
    4-minute MP3 takes two thirds of the time of ffmpeg piping out 86 MB of
    samples, to within 3e-6 of the same samples. Anything else goes through
    ffmpeg. Either way a song at another rate is resampled by soxr (`HQ`),
    as `decode_blocks` does it, to the same samples."""
    read = _read_soundfile(path)
    frames, rate = read if read is not None else _read_ffmpeg(path)
    if frames.size == 0:
        raise DecodeError("no audio")
    frames = _remix(frames, channels)
    if rate != samplerate:
        frames = resample(frames, rate, samplerate)
    return torch.from_numpy(frames.T.copy())


def _remix(frames: np.ndarray, channels: int) -> np.ndarray:
    """[length, src] → [length, channels], as demucs does."""
    src = frames.shape[1]
    if src == channels:
        return frames
    if channels == 1:
        return frames.mean(axis=1, keepdims=True)
    if src == 1:
        return np.repeat(frames, channels, axis=1)
    if src > channels:
        return frames[:, :channels]
    raise DecodeError(f"can't make {channels} channels from {src}")


# soxr's high quality: 20-bit precision, flat to 91% of the band. Its one-shot
# and streaming resamplers give the same samples, to the bit.
RESAMPLE_QUALITY = "HQ"


def resample(frames: np.ndarray, rate: int, samplerate: int) -> np.ndarray:
    """[length, channels] float32 from `rate` to `samplerate`."""
    import soxr

    return np.ascontiguousarray(
        soxr.resample(frames, rate, samplerate, quality=RESAMPLE_QUALITY), dtype=np.float32
    )


class NotStreamable(Exception):
    """libsndfile can't read this file as `decode` would, so it has to be
    decoded whole, by `decode`. Raised before the first block if that's
    known up front, partway if a read fails, or after the last if the read
    came up short."""


def decode_blocks(
    source, samplerate: int = 44100, channels: int = 2, seconds: float = 2.0
) -> Iterator[torch.Tensor]:
    """`decode`, a block of `seconds` at a time, for `Separator.
    separate_stream`, so separating can start before decoding ends. Only
    what libsndfile reads as `decode` would (see `_read_soundfile`); a song
    at another rate is resampled a block at a time with soxr's streaming
    resampler, to the same samples as `decode`'s.

    `source` is a path or a binary file object that can seek and
    `readinto`, such as a `GrowingFile` still being written."""
    import soundfile as sf

    try:
        raw = open(source, "rb") if isinstance(source, (str, os.PathLike)) else source
        f = sf.SoundFile(reads := _Reads(raw))
    except Exception as e:
        raise NotStreamable(str(e)) from e
    with raw, f:
        if f.channels > 2:
            raise NotStreamable(f"{f.channels} channels")
        stream = None
        if f.samplerate != samplerate:
            import soxr

            stream = soxr.ResampleStream(f.samplerate, samplerate, channels, dtype="float32",
                                         quality=RESAMPLE_QUALITY)  # fmt: skip
        got, size = 0, int(seconds * f.samplerate)
        while True:
            # Not f.blocks(), which goes by the frame count in the header and
            # yields whole blocks even when a read comes up short, as one of
            # a truncated MP3 does: the rest of the block is left over from
            # the one before.
            try:
                block = f.read(size, dtype="float32", always_2d=True)
            except Exception as e:  # a read that fails partway: start again with decode
                raise NotStreamable(str(e)) from e
            if getattr(raw, "failed", None) is not None:
                raise raw.failed
            if not len(block):
                break
            got += len(block)
            block = _remix(block, channels)
            if stream is not None:
                block = stream.resample_chunk(block, last=False)
                if not len(block):
                    continue
            yield torch.from_numpy(block.T.copy())
        if not got:
            raise NotStreamable("no audio")
        if f.format == "MP3" and _size(raw) - reads.end > 4096:
            raise NotStreamable("libsndfile stopped short of the end")
        if stream is not None:
            block = stream.resample_chunk(np.zeros((0, channels), np.float32), last=True)
            if len(block):
                yield torch.from_numpy(block.T.copy())


def _size(raw) -> int:
    try:
        return os.fstat(raw.fileno()).st_size
    except (AttributeError, OSError, io.UnsupportedOperation):
        here = raw.tell()
        end = raw.seek(0, os.SEEK_END)
        raw.seek(here)
        return end


class GrowingFile(io.RawIOBase):
    """A file that's still arriving, as an upload read in parts while it's
    sent: reads block until the bytes they ask for are there, so
    `decode_blocks` can start on the first part. The writer calls `write`
    with each part in order, then `finish`, or `fail` to stop the reader
    with an error.

    libsndfile asks for the file's length when it opens it, so pass `size`
    if it's known up front; otherwise that waits for `finish`. For an MP3 it
    also reads the last 128 bytes, looking for an ID3v1 tag: pass them as
    `tail`, or opening waits for the whole file. Reads past the end, once
    it's known, come up short as from any file.

    An error, from `fail` or a wait that timed out, can't cross libsndfile,
    which takes it for the end of the file: it's kept in `failed`, which
    `decode_blocks` raises."""

    def __init__(self, size: int | None = None, tail: bytes = b"", timeout: float = 120.0):
        import threading

        if tail and size is None:
            raise ValueError("a tail needs the size")
        self._tail = bytes(tail)
        self.failed: BaseException | None = None
        self._data = bytearray()
        self._pos = 0
        self.size = size
        self._done = False
        self._error: BaseException | None = None
        self._timeout = timeout
        self._cond = threading.Condition()

    # ---- the writer ----------------------------------------------------------

    def write(self, data) -> int:
        with self._cond:
            self._data += data
            self._cond.notify_all()
        return len(data)

    def finish(self) -> None:
        with self._cond:
            if self.size is not None and self.size != len(self._data):
                self._error = OSError(f"expected {self.size} bytes, got {len(self._data)}")
            self.size = len(self._data)
            self._done = True
            self._cond.notify_all()

    def fail(self, error: BaseException) -> None:
        with self._cond:
            self._error = error
            self._done = True
            self._cond.notify_all()

    @property
    def received(self) -> int:
        return len(self._data)

    def getvalue(self) -> bytes:
        """Everything written, once it's finished."""
        self._wait(lambda: self._done)
        return bytes(self._data)

    # ---- the reader ----------------------------------------------------------

    def _wait(self, ready) -> None:
        with self._cond:
            if not self._cond.wait_for(lambda: ready() or self._error is not None, self._timeout):
                raise TimeoutError("no more of the file arrived")
            if self._error is not None:
                raise self._error

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_END:
            self._wait(lambda: self.size is not None)
            self._pos = self.size + offset
        else:
            self._pos = (0 if whence == os.SEEK_SET else self._pos) + offset
        return self._pos

    def readinto(self, buf) -> int:
        want = self._pos + len(buf)
        tail_start = (self.size or 0) - len(self._tail)
        if self._tail and self._pos >= tail_start and len(self._data) < want:
            chunk = self._tail[self._pos - tail_start : want - tail_start]
        else:
            try:
                self._wait(lambda: len(self._data) >= want or self._done)
            except BaseException as e:
                self.failed = e
                return 0
            with self._cond:
                chunk = self._data[self._pos : want]
        n = len(chunk)
        memoryview(buf)[:n] = chunk
        self._pos += n
        return n


def _read_soundfile(path: str) -> tuple[np.ndarray, int] | None:
    """([length, channels] float32 frames, their rate), or None if
    libsndfile can't read the file, or would read it differently from
    ffmpeg."""
    try:
        import soundfile as sf

        with open(path, "rb") as raw, sf.SoundFile(reads := _Reads(raw)) as f:
            # libsndfile keeps Vorbis's channel order, left, centre, right,
            # where ffmpeg, and so demucs, puts right second.
            if f.channels > 2:
                return None
            frames = f.read(dtype="float32", always_2d=True)
            # An MP3's length is libsndfile's guess, from its Xing header or,
            # without one, from the first frame's bitrate, and it reads no
            # further: a VBR file with no header came back a quarter of its
            # length. A whole read reaches the end of the file, short of at
            # most a tag.
            if f.format == "MP3" and os.fstat(raw.fileno()).st_size - reads.end > 4096:
                return None
            # Nothing at all may be a WAV whose header never got its sizes
            # filled in, which ffmpeg reads to the end of the file.
            return (frames, f.samplerate) if len(frames) else None
    except Exception:
        return None


class _Reads:
    """A file that remembers where its last read ended."""

    def __init__(self, f):
        self.f, self.end = f, 0

    def seek(self, *args):
        return self.f.seek(*args)

    def tell(self):
        return self.f.tell()

    def readinto(self, buf):
        n = self.f.readinto(buf)
        self.end = self.f.tell()
        return n


def _read_ffmpeg(path: str) -> tuple[np.ndarray, int]:
    """([length, channels] float32, rate) of the first audio stream, at its
    own rate: resampling is soxr's, in `decode`."""
    import tempfile

    # To a file in memory rather than a pipe: for a 4-minute song that's
    # 86 MB Python no longer has to pull through a pipe, ~0.2 s faster.
    shm = "/dev/shm" if os.path.isdir("/dev/shm") else None
    with tempfile.NamedTemporaryFile(suffix=".wav", dir=shm) as out:
        cmd = [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
            "-i", path,
            "-map", "0:a:0",
            "-c:a", "pcm_f32le", "-f", "wav", out.name,
        ]  # fmt: skip
        proc = subprocess.run(cmd, capture_output=True)
        if proc.returncode != 0:
            raise DecodeError(proc.stderr.decode(errors="replace").strip()[-500:])
        with open(out.name, "rb") as f:
            src, rate, data = _wav_samples(f.read())
    return data[: data.size // src * src].reshape(-1, src), rate


def _wav_samples(data: bytes) -> tuple[int, int, np.ndarray]:
    """(channels, rate, interleaved float32 samples) from ffmpeg's WAV. The
    size fields may be placeholders, as ffmpeg can't seek back on a pipe to
    fill them in, so the samples run to the end of the output."""
    if data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise DecodeError("no audio")
    pos, channels, rate = 12, 0, 0
    while pos + 8 <= len(data):
        tag, size = data[pos : pos + 4], int.from_bytes(data[pos + 4 : pos + 8], "little")
        body = pos + 8
        if tag == b"fmt ":
            channels = int.from_bytes(data[body + 2 : body + 4], "little")
            rate = int.from_bytes(data[body + 4 : body + 8], "little")
        elif tag == b"data" and channels:
            return channels, rate, np.frombuffer(data, "<f4", (len(data) - body) // 4, body)
        pos = body + size + (size & 1)
    raise DecodeError("no audio")


def _rescale(wav: torch.Tensor) -> torch.Tensor:
    """demucs's clip="rescale": scale the whole stem down if it would clip."""
    peak = wav.abs().max().item()
    return wav / max(1.01 * peak, 1.0)


# LAME's quality preset (its `-q`). demucs's `--mp3` uses 2. At 192 kbps, 5
# measured the same SNR against the source (25.1 dB both) and encodes about
# 1.7x faster, which made it most of the difference end to end.
QUALITY = 5


def _to_int16(wav: torch.Tensor) -> np.ndarray:
    """Interleaved int16 samples. As demucs's i16_pcm does, give or take
    0.0003 dB: it clamps first and scales by 2**15 - 1."""
    return (wav * 2**15).clamp_(-(2**15), 2**15 - 1).short().T.contiguous().numpy()


def _lame(samplerate: int, channels: int, bitrate: int, quality: int):
    import lameenc

    encoder = lameenc.Encoder()
    encoder.set_bit_rate(bitrate)
    encoder.set_in_sample_rate(samplerate)
    encoder.set_channels(channels)
    encoder.set_quality(quality)
    return encoder


def stored_gain(peak: float, gain: float = 1.0) -> float:
    """What a stem with this peak ends up scaled by, stored at `gain`: the
    gain itself, or less where `_rescale` turns it down further to keep it
    from clipping. Playing it back at 1 / this restores its level.

    A stem with a NaN in it, as from a float WAV that has one, reports
    `gain`: NaN isn't valid JSON, and a report carrying it never gets sent."""
    if math.isnan(peak):
        return gain
    return gain / max(1.01 * peak * gain, 1.0)


def mp3_bytes(
    wav: torch.Tensor,
    samplerate: int,
    bitrate: int = 192,
    quality: int = QUALITY,
    gain: float = 1.0,
) -> bytes:
    """[channels, length] float audio as CBR MP3, encoded in process with
    lameenc, as `demucs.audio.save_audio` does. lameenc releases the GIL, so
    stems encode in parallel on threads.

    `gain` scales it first: stored 6 dB down (0.5), a stem can peak at
    almost 2 before it needs `_rescale`, and loud songs' stems often do
    exceed 1. `stored_gain` says what it was scaled by in the end."""
    wav = _rescale(wav.float() * gain)
    encoder = _lame(samplerate, wav.shape[0], bitrate, quality)
    return bytes(encoder.encode(_to_int16(wav).tobytes()) + encoder.flush())


def encode_mp3(
    wav: torch.Tensor, path: str, samplerate: int, bitrate: int = 192, quality: int = QUALITY
) -> None:
    """`mp3_bytes`, written to `path`."""
    with open(path, "wb") as f:
        f.write(mp3_bytes(wav, samplerate, bitrate, quality))


class StreamingMP3:
    """Encodes stems while they're still being separated: pass `feed` as
    `Separator.separate`'s `sink`, then call `finish` with its result.

    The rescale that keeps a stem from clipping needs the stem's peak, which
    isn't known until the end. So each stem is encoded as it arrives as if it
    won't need one. A stem that turns out to need it stops there, and is
    encoded whole once the separation is done. No stem of 12 full MUSDB songs
    came close, but a loud commercial master's drums and bass both did.
    Either way the bytes are exactly `mp3_bytes`'s."""

    def __init__(
        self,
        names: Iterable[str],
        samplerate: int,
        channels: int,
        bitrate: int = 192,
        quality: int = QUALITY,
        gain: float = 1.0,
        on_data: Callable[[str, bytes], None] | None = None,
    ):
        import queue
        import threading

        self.samplerate, self.bitrate, self.quality = samplerate, bitrate, quality
        self.gain = gain
        # Called on the encoder's thread with each piece of a stem's MP3 as
        # it's made, so it can be uploading already. For a stem in `rescaled`
        # after finish, what it was handed is void: finish's bytes replace it.
        self.on_data = on_data
        self.rescaled: set[str] = set()
        # Each stem's stored_gain, once finish has run.
        self.gains: dict[str, float] = {}
        self._queues = {n: queue.Queue() for n in names}
        self._data: dict[str, bytearray] = {}
        self._peak = {n: 0.0 for n in self._queues}
        self._errors: list[BaseException] = []
        self._closed = False
        self._threads = [
            threading.Thread(target=self._run, args=(n, channels), daemon=True)
            for n in self._queues
        ]
        for t in self._threads:
            t.start()

    def feed(self, segments: dict[str, torch.Tensor]) -> None:
        for name, segment in segments.items():
            self._queues[name].put(segment)

    def _run(self, name: str, channels: int) -> None:
        segment = ...  # anything but None, until the end has been taken
        try:
            encoder = _lame(self.samplerate, channels, self.bitrate, self.quality)
            data = bytearray()
            while (segment := self._queues[name].get()) is not None:
                if self._needs_rescale(name):
                    continue  # this encoding will be thrown away; stop paying for it
                segment = segment.float() * self.gain
                self._peak[name] = max(self._peak[name], segment.abs().max().item())
                if not self._needs_rescale(name):
                    chunk = encoder.encode(_to_int16(segment).tobytes())
                    data += chunk
                    if self.on_data and chunk:
                        self.on_data(name, bytes(chunk))
            if not self._needs_rescale(name):
                chunk = encoder.flush()
                data += chunk
                if self.on_data and chunk:
                    self.on_data(name, bytes(chunk))
                self._data[name] = data
        except BaseException as e:  # surfaced by finish
            self._errors.append(e)
            # Drain to the end, freeing what's queued, so close's join
            # returns. If the flush failed, the end was already taken, and
            # waiting for another would hang it.
            while segment is not None:
                segment = self._queues[name].get()

    def _needs_rescale(self, name: str) -> bool:
        """Whether `_rescale` will scale this stem down, as far as it's been
        seen. Once true it stays true: the peak only grows."""
        return 1.01 * self._peak[name] > 1

    def close(self) -> None:
        """Stop the encoders without waiting for a result, as when the
        separation failed. Safe to call more than once."""
        if not self._closed:
            self._closed = True
            for q in self._queues.values():
                q.put(None)
        for t in self._threads:
            t.join()

    def finish(self, stems: dict[str, torch.Tensor]) -> dict[str, bytes]:
        """Each stem's MP3. `stems` is `separate`'s result, used to encode
        again any stem that turned out to need rescaling."""
        # Stems already known to clip start their real encoding now, beside
        # the encoders still finishing the rest. Loud masters often have one:
        # a commercial track's drums peaked at 1.64.
        def encode(name: str) -> bytes:
            return mp3_bytes(stems[name], self.samplerate, self.bitrate, self.quality, self.gain)

        with ThreadPoolExecutor(len(self._queues)) as pool:
            early = {n: pool.submit(encode, n) for n in self._queues if self._needs_rescale(n)}
            self.close()
            if self._errors:
                for f in early.values():
                    f.cancel()
                raise self._errors[0]
            # A stem whose peak crossed the line in its last stretch.
            late = {
                n: pool.submit(encode, n)
                for n in self._queues
                if self._needs_rescale(n) and n not in early
            }
            out = {n: bytes(d) for n, d in self._data.items() if not self._needs_rescale(n)}
            out.update({n: f.result() for n, f in {**early, **late}.items()})
        self.rescaled = set(early) | set(late)
        # A stem that stopped early stopped tracking its peak too.
        self.gains = {
            n: stored_gain(stems[n].abs().max().item() if n in early or n in late else
                           self._peak[n] / self.gain, self.gain)
            for n in self._queues
        }  # fmt: skip
        return out


# ---- encoding in parallel segments ------------------------------------------
#
# One LAME per stem is single-threaded, ~2.4 s for a 4-minute stem of drums at
# -q 5, and once separation is done that's what's left to wait for. So a stem
# is cut into segments that encode at once, each on its own LAME, and the
# frames are spliced back into one stream.
#
# Two things make a splice work. Every segment starts on the frame grid, a
# multiple of 1152 samples into the stem, a few frames early (PRE_ROLL) so its
# filterbank and psychoacoustic model have settled by the frames it keeps;
# and it runs a little past the next segment's start, so the seam can move to
# a frame where the bit reservoir lets it. A frame's main data can begin up to
# 511 bytes back, in the frame before (`main_data_begin`). At a seam the next
# segment's first frame wants its own encoder's bytes there. Where the frame
# before has room for them, the bytes the first segment kept there for its own
# next frame, which the splice drops, they're copied in. On dense music about
# 55-70% of frames have room, and every candidate on four test stems had the
# same block type on both sides, which the splice also checks, as the
# windows either side of a seam must match. The first segment starts at
# sample 0, so the encoder delay is the same as one LAME's.

SAMPLES_PER_FRAME = 1152  # MPEG-1 Layer III
_BITRATES = (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320)
_SAMPLERATES = (44100, 48000, 32000)
PRE_ROLL = 4  # frames each segment encodes before its first and throws away
SEAM_WINDOW = 24  # frames past a segment's end where the seam may fall
RUN_OUT = 4  # frames encoded past those, so the end's zero padding can't reach them


@dataclass
class _Frame:
    pos: int  # byte offset in the stream
    size: int
    side: int  # offset of the side info
    mono: bool


def mp3_frames(data: bytes) -> list[_Frame]:
    """The MPEG-1 Layer III frames of `data`, which must start on a frame and
    hold nothing else, as LAME writes it without a Xing tag."""
    frames, pos, n = [], 0, len(data)
    while pos + 4 <= n:
        h = int.from_bytes(data[pos : pos + 4], "big")
        if h >> 21 != 0x7FF or (h >> 19) & 3 != 3 or (h >> 17) & 3 != 1:
            raise ValueError(f"not an MPEG-1 Layer III frame at byte {pos}")
        bitrate = _BITRATES[(h >> 12) & 15] * 1000
        rate = _SAMPLERATES[(h >> 10) & 3]
        size = 144 * bitrate // rate + ((h >> 9) & 1)
        crc = 0 if (h >> 16) & 1 else 2
        frames.append(_Frame(pos, size, pos + 4 + crc, (h >> 6) & 3 == 3))
        pos += size
    if pos != n:
        raise ValueError("stream ends partway through a frame")
    return frames


def _side_info(data: bytes, frame: _Frame) -> tuple[int, tuple]:
    """(main_data_begin, the second granule's (window switching, block type,
    mixed) per channel)."""
    length = 17 if frame.mono else 32
    v = int.from_bytes(data[frame.side : frame.side + length], "big")
    bits = 8 * length

    def get(offset: int, n: int) -> int:
        return (v >> (bits - offset - n)) & ((1 << n) - 1)

    channels = 1 if frame.mono else 2
    offset = 9 + (5 if frame.mono else 3) + 4 * channels  # main_data_begin, private, scfsi
    blocks = []
    for granule in range(2):
        for _ in range(channels):
            if granule == 1:
                switching = get(offset + 33, 1)
                blocks.append((switching, get(offset + 34, 2), get(offset + 36, 1)) if switching else (0,))
            offset += 59
    return get(0, 9), tuple(blocks)


@dataclass
class _Segment:
    start: int  # first frame it's for
    end: int | None  # frame the next segment is for, or None for the last
    data: bytes | None = None
    frames: list[_Frame] | None = None
    first: int = 0  # the frame its first encoded frame is

    def frame(self, k: int) -> _Frame:
        return self.frames[k - self.first]

    def pos(self, k: int) -> int:
        i = k - self.first
        return self.frames[i].pos if i < len(self.frames) else len(self.data)


class _SegmentedStem:
    """One stem's MP3, encoded a segment at a time on a shared pool and
    spliced in order. Fed float audio as it's separated; `end` once it's all
    there. `on_data` gets the stream's bytes in order, on a pool thread.

    With `check_clip`, a segment that would clip (see `StreamingMP3`) stops
    the stem: `clipped` is set, nothing more is encoded or handed out, and it
    has to be encoded whole again."""

    def __init__(self, pool, samplerate: int, channels: int, bitrate: int, quality: int,
                 gain: float, segment: float, on_data=None, check_clip: bool = True,
                 first_segment: float | None = None):  # fmt: skip
        import threading

        self.pool, self.samplerate, self.channels = pool, samplerate, channels
        self.bitrate, self.quality, self.gain = bitrate, quality, gain
        self.segment = max(round(segment * samplerate / SAMPLES_PER_FRAME), SEAM_WINDOW + 2)
        # A short first segment gets the first bytes out sooner.
        first = segment if first_segment is None else first_segment
        self.first_segment = max(round(first * samplerate / SAMPLES_PER_FRAME), SEAM_WINDOW + 2)
        self.on_data, self.check_clip = on_data, check_clip
        self.pieces: list[torch.Tensor] = []
        self.offsets: list[int] = []
        self.length = 0
        self.next = 0  # the frame the next segment starts at
        self.ended = False
        self.segments: list[_Segment] = []
        self.current = 0  # the segment being handed out
        self.upto = 0  # frames handed out so far
        self.data = bytearray()
        self.peak = 0.0
        self.clipped = False
        self.stopped = False  # by close: encode and hand out nothing more
        self.seams: list[int] = []  # the frame each seam fell on
        self.lock = threading.Lock()
        self.futures: list = []
        self.errors: list[BaseException] = []

    # ---- cutting -------------------------------------------------------------

    def feed(self, piece: torch.Tensor) -> None:
        if self.clipped or self.stopped:
            return
        self.offsets.append(self.length)
        self.pieces.append(piece)
        self.length += piece.shape[-1]
        self._cut()

    def end(self) -> None:
        self.ended = True
        self._cut()

    def _cut(self) -> None:
        margin = SEAM_WINDOW + RUN_OUT
        while not self.clipped:
            size = self.first_segment if not self.segments else self.segment
            room = self.length // SAMPLES_PER_FRAME - margin - self.next
            if self.ended and self.length <= (self.next + size + margin) * SAMPLES_PER_FRAME:
                if self.length > self.next * SAMPLES_PER_FRAME or not self.segments:
                    self._submit(_Segment(self.next, None))
                self.next = None
                return
            # Not the end: a segment needs room after it for its seam, and is
            # cut no shorter than the seam window allows, or the next feed
            # will bring more.
            if room < (size if self.ended else min(size, self.first_segment)):
                return
            end = self.next + min(size, room)
            self._submit(_Segment(self.next, end))
            self.next = end

    def _submit(self, segment: _Segment) -> None:
        self.segments.append(segment)
        self.futures.append(self.pool.submit(self._encode, segment))

    def _gather(self, a: int, b: int) -> torch.Tensor:
        """Samples [a, b) of what's been fed."""
        import bisect

        i = max(0, bisect.bisect_right(self.offsets, a) - 1)
        parts = []
        while i < len(self.pieces) and self.offsets[i] < b:
            o, p = self.offsets[i], self.pieces[i]
            parts.append(p[:, max(0, a - o) : min(p.shape[-1], b - o)])
            i += 1
        return torch.cat(parts, -1) if len(parts) != 1 else parts[0]

    # ---- encoding ------------------------------------------------------------

    def _encode(self, seg: _Segment) -> None:
        try:
            if self.clipped or self.stopped:
                return
            spf = SAMPLES_PER_FRAME
            seg.first = max(0, seg.start - PRE_ROLL)
            a = seg.first * spf
            b = self.length if seg.end is None else (seg.end + SEAM_WINDOW + RUN_OUT) * spf
            wav = self._gather(a, b).float() * self.gain
            if self.check_clip:
                own = wav[:, seg.start * spf - a : None if seg.end is None else seg.end * spf - a]
                peak = own.abs().max().item() if own.numel() else 0.0
                with self.lock:
                    self.peak = max(self.peak, peak)
                    if 1.01 * self.peak > 1:  # as StreamingMP3._needs_rescale
                        self.clipped = True
                if self.clipped:
                    return
            encoder = _lame(self.samplerate, self.channels, self.bitrate, self.quality)
            data = bytes(encoder.encode(_to_int16(wav).tobytes()) + encoder.flush())
            seg.frames, seg.data = mp3_frames(data), data
            self._advance()
        except BaseException as e:  # surfaced by finish
            self.errors.append(e)

    # ---- splicing ------------------------------------------------------------

    def _emit(self, chunk: bytes) -> None:
        if chunk:
            self.data += chunk
            if self.on_data:
                self.on_data(chunk)

    def _advance(self) -> None:
        """Hand out what's ready, in order: each segment up to the frame
        before its end, then, once the next segment is in, the seam."""
        with self.lock:
            while not (self.clipped or self.stopped) and self.current < len(self.segments):
                seg = self.segments[self.current]
                if seg.data is None:
                    return
                if seg.end is None:  # the last: everything left
                    self._emit(seg.data[seg.pos(self.upto) :])
                    self.upto = seg.first + len(seg.frames)
                    self.current += 1
                    return
                # Up to the frame before the seam window, whose tail the
                # splice may rewrite.
                if self.upto < seg.end - 1:
                    self._emit(seg.data[seg.pos(self.upto) : seg.pos(seg.end - 1)])
                    self.upto = seg.end - 1
                if self.current + 1 >= len(self.segments):
                    return
                nxt = self.segments[self.current + 1]
                if nxt.data is None:
                    return
                seam = self._seam(seg, nxt)
                if seam is None:
                    self._merge()
                    return
                # Frames [end - 1, seam) from this segment, the last of them
                # with the next segment's reservoir bytes at its tail.
                tail = bytearray(seg.data[seg.pos(self.upto) : seg.pos(seam)])
                reserve, _ = _side_info(nxt.data, nxt.frame(seam))
                if reserve:
                    before = nxt.frame(seam - 1)
                    tail[-reserve:] = nxt.data[before.pos + before.size - reserve : before.pos + before.size]
                self._emit(bytes(tail))
                self.seams.append(seam)
                self.upto = seam
                self.current += 1

    def _seam(self, a: _Segment, b: _Segment) -> int | None:
        """The first frame from `a`'s end on where `b` can take over: where
        the room `a` left for its own next frame fits what `b`'s needs, and
        the block types either side match."""
        for f in range(a.end, a.end + SEAM_WINDOW):
            if f - a.first >= len(a.frames):
                break
            room, _ = _side_info(a.data, a.frame(f))
            need, _ = _side_info(b.data, b.frame(f))
            if room >= need and _side_info(a.data, a.frame(f - 1))[1] == _side_info(b.data, b.frame(f - 1))[1]:
                return f
        return None

    def _merge(self) -> None:
        """No seam fit: encode the current segment and the next as one. Its
        frames up to the old end are the same bytes, since LAME's output
        depends only on what it's been given, so handing out carries on
        where it left off."""
        a, b = self.segments[self.current], self.segments.pop(self.current + 1)
        merged = _Segment(a.start, b.end)
        self.segments[self.current] = merged
        self.futures.append(self.pool.submit(self._encode, merged))

    def wait(self) -> None:
        """Until every segment, including any merged later, is done."""
        done = 0
        while done < len(self.futures):
            self.futures[done].result()
            done += 1


def _encode_segmented(wav: torch.Tensor, pool, samplerate: int, bitrate: int, quality: int,
                      segment: float) -> bytes:  # fmt: skip
    """`wav`, already scaled to fit, as MP3, in segments on `pool`."""
    stem = _SegmentedStem(pool, samplerate, wav.shape[0], bitrate, quality, 1.0, segment,
                          check_clip=False)  # fmt: skip
    stem.feed(wav)
    stem.end()
    stem.wait()
    if stem.errors:
        raise stem.errors[0]
    return bytes(stem.data)


class ParallelMP3:
    """`StreamingMP3`, with each stem cut into segments of about `segment`
    seconds that encode at once on `workers` threads, so the encoding left
    after separation is a segment's worth rather than a stem's backlog. The
    same interface: `feed` as the separator's sink, `finish` with its result,
    `on_data` with each stem's bytes in order, and `rescaled` and `gains`.

    The bytes differ from one LAME's, at the same quality (see
    `_SegmentedStem`): the splices change nothing you can measure."""

    def __init__(
        self,
        names: Iterable[str],
        samplerate: int,
        channels: int,
        bitrate: int = 192,
        quality: int = QUALITY,
        gain: float = 1.0,
        on_data: Callable[[str, bytes], None] | None = None,
        workers: int = 8,
        segment: float = 15.0,
        first_segment: float = 6.0,
    ):
        self.samplerate, self.channels, self.bitrate, self.quality = samplerate, channels, bitrate, quality
        self.gain, self.segment, self.on_data = gain, segment, on_data
        self.rescaled: set[str] = set()
        self.gains: dict[str, float] = {}
        self._pool = ThreadPoolExecutor(workers)
        self._closed = False

        def stem(name: str) -> _SegmentedStem:
            hand = (lambda chunk: on_data(name, chunk)) if on_data else None
            return _SegmentedStem(self._pool, samplerate, channels, bitrate, quality, gain,
                                  segment, hand, first_segment=first_segment)  # fmt: skip

        self._stems = {n: stem(n) for n in names}

    def feed(self, segments: dict[str, torch.Tensor]) -> None:
        for name, piece in segments.items():
            self._stems[name].feed(piece)

    def close(self) -> None:
        """Stop without a result. Segments already running finish."""
        if not self._closed:
            self._closed = True
            for s in self._stems.values():
                s.stopped = True
            self._pool.shutdown(wait=True, cancel_futures=True)

    def finish(self, stems: dict[str, torch.Tensor]) -> dict[str, bytes]:
        try:
            for s in self._stems.values():
                s.end()
            for s in self._stems.values():
                s.wait()
            errors = [e for s in self._stems.values() for e in s.errors]
            if errors:
                raise errors[0]
            out = {n: bytes(s.data) for n, s in self._stems.items() if not s.clipped}
            # A stem that would clip, encoded whole again, scaled to fit: in
            # segments too, on the same pool.
            self.rescaled = {n for n, s in self._stems.items() if s.clipped}
            for n in self.rescaled:
                out[n] = _encode_segmented(
                    _rescale(stems[n].float() * self.gain), self._pool, self.samplerate,
                    self.bitrate, self.quality, self.segment,
                )  # fmt: skip
        finally:
            self.close()
        self.gains = {
            n: stored_gain(stems[n].abs().max().item() if n in self.rescaled else
                           s.peak / self.gain, self.gain)
            for n, s in self._stems.items()
        }  # fmt: skip
        return {n: out[n] for n in self._stems}


def encode_mp3_ffmpeg(
    wav: torch.Tensor, path: str, samplerate: int, bitrate: int = 192, quality: int = QUALITY
) -> None:
    """The same with ffmpeg's LAME in a subprocess. It takes the floats
    without an int16 step, but pays for the pipe: ~1.5x slower than
    `encode_mp3` on Modal's CPUs."""
    wav = _rescale(wav.float())
    # A byte view of the interleaved samples, not `tobytes()`: one copy of a
    # 10-minute stem (~200 MB) per encoder rather than three.
    pcm = memoryview(wav.T.contiguous().numpy()).cast("B")
    cmd = [
        "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "f32le", "-ar", str(samplerate), "-ac", str(wav.shape[0]), "-i", "-",
        "-c:a", "libmp3lame", "-b:a", f"{bitrate}k", "-compression_level", str(quality),
        "-f", "mp3", path,
    ]  # fmt: skip
    proc = subprocess.run(cmd, input=pcm, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode(errors="replace").strip()[-500:])


def encode_all(
    stems: dict[str, torch.Tensor],
    paths: dict[str, str],
    samplerate: int,
    bitrate: int = 192,
    quality: int = QUALITY,
    encoder=encode_mp3,
) -> None:
    """Encode every stem at once, one thread per stem."""
    names: Iterable[str] = list(stems)
    with ThreadPoolExecutor(max(1, len(stems))) as pool:
        futures = [
            pool.submit(encoder, stems[n], paths[n], samplerate, bitrate, quality)
            for n in names
        ]
        for f in futures:
            f.result()
