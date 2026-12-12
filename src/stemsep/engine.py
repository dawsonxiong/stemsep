"""Batched, overlap-added HTDemucs separation.

`demucs.apply.apply_model` cuts a song into training-length chunks and runs
them through the model one at a time, which leaves most of a GPU idle. Here
the chunks are cut up front, stacked, and run `batch_size` at a time; the
results are cross-faded back together with the same triangular window demucs
uses. Each chunk is normalized on its own inside the model, so batching
doesn't change what any chunk sees.
"""

from __future__ import annotations

import math
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Callable, Iterable, Literal, Sequence

import torch

from . import model as htd
from .profile import NullProfiler, Profiler

Precision = Literal["fp32", "tf32", "fp16", "bf16"]
Backend = Literal["eager", "compile", "onnx"]


@dataclass
class Config:
    # Fraction of each chunk shared with the next. demucs defaults to 0.25.
    overlap: float = 0.25
    # Chunks per forward pass.
    batch_size: int = 8
    # fp16 and bf16 run the network under autocast; the STFTs stay float32.
    # tf32 keeps float32 tensors but lets matmuls use TF32 units too. Convs
    # use them in every mode on GPUs that have them, as torch (and so demucs)
    # does by default, through torch.backends.cudnn.allow_tf32.
    precision: Precision = "fp32"
    backend: Backend = "eager"
    # torch.compile mode, for backend="compile".
    compile_mode: str = "max-autotune-no-cudagraphs"
    # Path to an exported ONNX file per sub-model, for backend="onnx".
    onnx_paths: Sequence[str] = field(default_factory=tuple)
    # Passed to OnnxCore: cuda_graph, tensorrt, and provider options.
    onnx_options: dict = field(default_factory=dict)
    # Pad the last batch up to batch_size, so a compiled or exported network
    # only ever sees one shape.
    static_batch: bool | None = None
    # With static_batch, also allow first_batch as a second shape: the small
    # first batch that gets a sink going sooner, and any last batch that fits
    # in it. On by default for compile, which compiles each shape it meets;
    # an ONNX export has one.
    static_first: bool | None = None
    # Let cuDNN time its convolution algorithms on the first batch. On an L4
    # that added ~12 s to a fresh container's first song and saved ~2% after,
    # so it's off unless containers live long or snapshot the GPU.
    cudnn_benchmark: bool = False
    # Chunks in the first batch when separate() is given a sink.
    first_batch: int = 2
    # Normalize the whole song before cutting it into chunks, as demucs's CLI
    # does. Each chunk is normalized again inside the model, so this barely
    # changes the result; turning it off means no step needs the whole song.
    normalize: bool = True

    def __post_init__(self):
        if not 0 <= self.overlap < 1:
            raise ValueError("overlap must be in [0, 1)")
        if self.batch_size < 1 or self.first_batch < 1:
            raise ValueError("batch_size and first_batch must be at least 1")
        if self.static_batch is None:
            self.static_batch = self.backend != "eager"
        if self.static_first is None:
            self.static_first = self.backend == "compile"

    def padded(self, n: int) -> int:
        """The batch size a batch of `n` chunks runs at."""
        if not self.static_batch:
            return n
        if self.static_first and n <= self.first_batch:
            return self.first_batch
        return self.batch_size

    @property
    def small_first(self) -> bool:
        """Whether a streamed separation may start with first_batch."""
        return not self.static_batch or bool(self.static_first)


def plan_offsets(length: int, segment: int, overlap: float) -> list[int]:
    """Chunk starts covering [0, length), each chunk `segment` long.

    The chunks are spread evenly so the last one ends exactly at `length`,
    rather than overhanging into padding the way demucs's do. The overlap
    between neighbours is at least `overlap`."""
    if length <= segment:
        return [0]
    stride = max(1, int((1 - overlap) * segment))
    n = math.ceil((length - segment) / stride) + 1
    return [round(i * (length - segment) / (n - 1)) for i in range(n)]


def window(segment: int, device) -> torch.Tensor:
    """demucs's triangular cross-fade weight, peaking mid-chunk."""
    half = segment // 2
    w = torch.cat(
        [
            torch.arange(1, half + 1, device=device),
            torch.arange(segment - half, 0, -1, device=device),
        ]
    ).float()
    return w / w.max()


class Separator:
    """Splits songs into stems with a pretrained HTDemucs model.

    Load once and keep: construction loads weights, and the first call on a
    compiled backend compiles."""

    def __init__(self, name: str = "htdemucs", config: Config | None = None, device=None):
        self.config = config or Config()
        self.bag = htd.load(name)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.sources: list[str] = list(self.bag.sources)
        self.samplerate: int = self.bag.samplerate
        self.audio_channels: int = self.bag.audio_channels
        self._cores: list = []
        # Process-wide, so set either way rather than inherit a neighbour's.
        torch.backends.cudnn.benchmark = self.config.cudnn_benchmark
        # Also process-wide. Set here, once, rather than set and restored per
        # call, which races when separations run concurrently in one process.
        torch.set_float32_matmul_precision(self._matmul_precision())
        self.to(self.device)

    # ---- setup -----------------------------------------------------------

    def to(self, device) -> "Separator":
        self.device = torch.device(device)
        self.bag.to(self.device)
        self._cores = [self._make_core(i, m) for i, m in enumerate(self.bag.models)]
        return self

    def _make_core(self, index: int, model):
        cfg = self.config
        core = htd.Core(model).eval()
        if cfg.backend == "eager":
            return core
        if cfg.backend == "compile":
            return torch.compile(core, mode=cfg.compile_mode, dynamic=False, fullgraph=False)
        if cfg.backend == "onnx":
            from .onnx_backend import OnnxCore

            if index >= len(cfg.onnx_paths):
                raise ValueError("backend='onnx' needs an onnx_paths entry per sub-model")
            return OnnxCore(
                cfg.onnx_paths[index], self.device, cfg.precision, **cfg.onnx_options
            )
        raise ValueError(f"unknown backend {cfg.backend!r}")

    def _autocast(self):
        cfg = self.config
        if cfg.backend == "onnx" or cfg.precision not in ("fp16", "bf16"):
            # Not autocast(enabled=False): older torch rejects device type "mps".
            return nullcontext()
        dtype = torch.float16 if cfg.precision == "fp16" else torch.bfloat16
        return torch.autocast(self.device.type, dtype=dtype)

    def _matmul_precision(self):
        return "high" if self.config.precision == "tf32" else "highest"

    # ---- separation ------------------------------------------------------

    @torch.inference_mode()
    def separate(
        self,
        wav: torch.Tensor,
        stems: Sequence[str] | None = None,
        progress: Callable[[float], None] | None = None,
        profiler: Profiler | None = None,
        sink: Callable[[dict[str, torch.Tensor]], None] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Separate `wav`, a [channels, length] float tensor at
        `self.samplerate`, into {stem: [channels, length]} float32 tensors on
        the CPU.

        `stems` limits the work to the sub-models that contribute to those
        stems, which only saves anything for a bag of specialists such as
        htdemucs_ft. `progress` is called with the fraction of chunks done.

        `sink`, if given, gets the stems as they're finished, so they can be
        encoded while the rest separates: {stem: [channels, n]} on the CPU,
        consecutive and covering the song, the same samples as the result.
        With a bag of several models nothing is final until the last one, so
        it gets the whole song at once.
        """
        prof = profiler or NullProfiler()
        # `stems or ...` would turn an empty list into every stem.
        wanted = list(self.sources if stems is None else stems)
        if not wanted:
            raise ValueError("no stems requested")
        unknown = set(wanted) - set(self.sources)
        if unknown:
            raise ValueError(f"unknown stems {sorted(unknown)}")
        if wav.dim() != 2 or wav.shape[0] != self.audio_channels:
            raise ValueError(f"expected [{self.audio_channels}, length], got {list(wav.shape)}")
        if wav.shape[-1] == 0:
            raise ValueError("empty audio")

        with prof.stage("to_device"):
            wav = wav.to(self.device, torch.float32, non_blocking=True)
            # Normalize the song as a whole, as demucs's CLI does. It divides
            # by the std alone, which is 0 for silence or channels that
            # cancel (and NaN for one sample), and every stem comes out NaN.
            # Undoing with the same `scale` keeps the round trip exact.
            if self.config.normalize:
                ref = wav.mean(0)
                mean = ref.mean()
                scale = (ref.std() if ref.numel() > 1 else ref.new_zeros(())) + 1e-8
                wav = (wav - mean) / scale
            else:
                mean, scale = wav.new_zeros(()), wav.new_ones(())

        plan = self._plan(wanted)
        total_chunks = sum(len(self._offsets(wav.shape[-1], self.bag.models[i])) for i, _ in plan)
        done = 0

        def tick(n: int) -> None:
            nonlocal done
            done += n
            if progress:
                progress(done / total_chunks)

        def emit(region: torch.Tensor) -> None:
            region = (region * scale + mean).cpu()
            sink({name: region[self.sources.index(name)] for name in wanted})

        streaming = sink is not None and len(plan) == 1
        estimate = None
        totals = torch.zeros(len(self.sources), device=self.device)
        for index, weights in plan:
            out = self._separate_one(
                self.bag.models[index], self._cores[index], wav, prof, tick,
                emit if streaming else None,
            )  # fmt: skip
            w = torch.tensor(weights, device=self.device)
            out *= w[:, None, None]
            estimate = out if estimate is None else estimate + out
            totals += w
        assert estimate is not None
        estimate /= totals.clamp_min(1e-8)[:, None, None]

        with prof.stage("to_host"):
            estimate = (estimate * scale + mean).cpu()
        result = {name: estimate[self.sources.index(name)] for name in wanted}
        if sink is not None and not streaming:
            sink(result)
        return result

    def _plan(self, wanted: list[str]) -> list[tuple[int, list[float]]]:
        """(sub-model index, weights) for each sub-model that adds to
        `wanted`, with the weights of other stems zeroed."""
        plan = []
        for index, weights in enumerate(self.bag.weights):
            weights = [
                float(w) if name in wanted else 0.0 for name, w in zip(self.sources, weights)
            ]
            if any(weights):
                plan.append((index, weights))
        return plan

    def _offsets(self, length: int, sub) -> list[int]:
        return plan_offsets(length, htd.segment_length(sub), self.config.overlap)

    def _separate_one(self, sub, core, wav, prof: Profiler, tick, emit=None) -> torch.Tensor:
        """One sub-model's output for the whole song, normalized. `emit`, if
        given, gets each stretch of it once no later chunk can change it:
        everything before the next chunk's start."""
        cfg = self.config
        seg = htd.segment_length(sub)
        length = wav.shape[-1]
        offsets = self._offsets(length, sub)

        with prof.stage("chunk"):
            padded = wav if length >= seg else torch.nn.functional.pad(wav, (0, seg - length))
            chunks = torch.stack([padded[:, o : o + seg] for o in offsets])

        out = torch.zeros(len(self.sources), wav.shape[0], max(length, seg), device=self.device)
        weight_sum = torch.zeros(max(length, seg), device=self.device)
        weight = window(seg, self.device)
        emitted = 0

        # When streaming, a small first batch gets the encoders going sooner;
        # they're slower than the GPU, so they set the pace from then on.
        sizes = []
        remaining = len(offsets)
        if emit is not None and cfg.small_first and remaining > cfg.first_batch:
            sizes.append(cfg.first_batch)
            remaining -= cfg.first_batch
        sizes += [cfg.batch_size] * (remaining // cfg.batch_size)
        if remaining % cfg.batch_size:
            sizes.append(remaining % cfg.batch_size)
        starts = [sum(sizes[:i]) for i in range(len(sizes))]

        for start, size in zip(starts, sizes):
            batch = chunks[start : start + size]
            n = batch.shape[0]
            if cfg.padded(n) > n:
                fill = batch.new_zeros(cfg.padded(n) - n, *batch.shape[1:])
                batch = torch.cat([batch, fill])

            with prof.stage("stft"):
                spec = htd.pre(sub, batch)
            with prof.stage("network"), self._autocast():
                x, xt = core(spec.x, spec.xt)
            with prof.stage("istft"):
                result = htd.post(sub, spec, x, xt)[:n]
            with prof.stage("overlap_add"):
                for i, o in enumerate(offsets[start : start + n]):
                    out[..., o : o + seg] += result[i] * weight
                    weight_sum[o : o + seg] += weight
            tick(n)
            if emit is not None and start + n < len(offsets):
                final = offsets[start + n]
                if final > emitted:
                    emit(out[..., emitted:final] / weight_sum[emitted:final])
                    emitted = final

        out /= weight_sum
        if emit is not None and emitted < length:
            emit(out[..., emitted:length])
        return out[..., :length]


    @torch.inference_mode()
    def separate_stream(
        self,
        blocks: Iterable[torch.Tensor],
        stems: Sequence[str] | None = None,
        sink: Callable[[dict[str, torch.Tensor]], None] | None = None,
        profiler: Profiler | None = None,
    ) -> dict[str, torch.Tensor]:
        """`separate`, for a song that arrives in pieces: `blocks` are
        consecutive [channels, n] tensors, as a decoder produces them.
        Separating starts as soon as there's a batch of chunks to run, so
        decoding overlaps it rather than coming first.

        Two things differ from `separate`, neither measurably:
        - No song-level normalization, which needs the whole song. The model
          normalizes every chunk itself; skipping it changed four full MUSDB
          songs' SDR by under 0.001 dB.
        - Chunks start at demucs's fixed stride, plus one last chunk flush
          with the end, rather than spread evenly over a length known up
          front: -0.00 ± 0.01 dB SDR on full songs.
        """
        prof = profiler or NullProfiler()
        wanted = list(self.sources if stems is None else stems)
        if not wanted:
            raise ValueError("no stems requested")
        unknown = set(wanted) - set(self.sources)
        if unknown:
            raise ValueError(f"unknown stems {sorted(unknown)}")
        plan = self._plan(wanted)
        if len(plan) != 1:
            # A bag's models each need the whole song in turn anyway.
            return self.separate(torch.cat(list(blocks), -1), stems, sink=sink, profiler=prof)

        cfg = self.config
        sub, core = self.bag.models[plan[0][0]], self._cores[plan[0][0]]
        seg = htd.segment_length(sub)
        stride = max(1, int((1 - cfg.overlap) * seg))
        S, C = len(self.sources), self.audio_channels
        weight = window(seg, self.device)
        names = [self.sources.index(n) for n in wanted]

        buf = torch.zeros(C, 0, device=self.device)
        out = torch.zeros(S, C, 0, device=self.device)
        weight_sum = torch.zeros(0, device=self.device)
        decoded = 0  # samples in buf
        planned = 0  # next fixed-stride chunk start
        pending: list[int] = []  # chunk starts with their audio, not yet run
        emitted = 0
        first = sink is not None and cfg.small_first

        def ensure(n: int) -> None:
            nonlocal buf, out, weight_sum
            if n <= buf.shape[-1]:
                return
            # 1.5x at a time, padded in one allocation each: a 10-minute song
            # peaked at ~3.3 GB of GPU memory doubling through torch.cat.
            grow = max(n, int(1.5 * buf.shape[-1]), seg) - buf.shape[-1]
            pad = torch.nn.functional.pad
            buf = pad(buf, (0, grow))
            out = pad(out, (0, grow))
            weight_sum = pad(weight_sum, (0, grow))

        def run(offsets: list[int]) -> None:
            batch = torch.stack([buf[:, o : o + seg] for o in offsets])
            n = batch.shape[0]
            if cfg.padded(n) > n:
                batch = torch.cat([batch, batch.new_zeros(cfg.padded(n) - n, *batch.shape[1:])])
            with prof.stage("stft"):
                spec = htd.pre(sub, batch)
            with prof.stage("network"), self._autocast():
                x, xt = core(spec.x, spec.xt)
            with prof.stage("istft"):
                result = htd.post(sub, spec, x, xt)[:n]
            with prof.stage("overlap_add"):
                for i, o in enumerate(offsets):
                    out[..., o : o + seg] += result[i] * weight
                    weight_sum[o : o + seg] += weight

        def emit(until: int) -> None:
            nonlocal emitted
            if sink is None or until <= emitted:
                return
            region = (out[:, :, emitted:until] / weight_sum[emitted:until]).cpu()
            sink({n: region[i] for n, i in zip(wanted, names)})
            emitted = until

        for block in blocks:
            if block.dim() != 2 or block.shape[0] != C:
                raise ValueError(f"expected [{C}, n] blocks, got {list(block.shape)}")
            n = block.shape[-1]
            ensure(decoded + n)
            buf[:, decoded : decoded + n] = block.to(self.device, torch.float32)
            decoded += n
            while planned + seg <= decoded:
                pending.append(planned)
                planned += stride
            size = cfg.first_batch if first else cfg.batch_size
            while len(pending) >= size:
                run(pending[:size])
                pending = pending[size:]
                first, size = False, cfg.batch_size
                # Nothing before the next chunk to run can change, nor before
                # the last chunk, which starts a chunk before the song's end
                # at the earliest, and the end is at least what's decoded.
                emit(min(pending[0] if pending else planned, decoded - seg))

        length = decoded
        if length == 0:
            raise ValueError("empty audio")
        ensure(max(length, seg))
        if length < seg:
            pending = [0]  # one chunk, zero-padded past the end
            # (Exactly seg long, chunk 0 is a stride chunk, and may have run.)
        elif (pending[-1] if pending else planned - stride) + seg < length:
            pending.append(length - seg)
        for i in range(0, len(pending), cfg.batch_size):
            run(pending[i : i + cfg.batch_size])
        out[..., :length] /= weight_sum[:length]
        if sink is not None and emitted < length:
            region = out[:, :, emitted:length].cpu()
            sink({n: region[i] for n, i in zip(wanted, names)})
        result = out[:, :, :length].cpu()
        return {n: result[i] for n, i in zip(wanted, names)}
