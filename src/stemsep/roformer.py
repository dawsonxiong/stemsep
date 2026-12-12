"""Mel-Band RoFormer vocals, and a hybrid that takes its vocals and the rest
from HTDemucs.

The model is Kimberley Jensen's Mel-Band RoFormer vocal checkpoint
(huggingface.co/KimberleyJSN/melbandroformer, MIT), whose vocals score well
above HTDemucs's. The network is ported from ZFTurbo's
Music-Source-Separation-Training (models/bs_roformer/mel_band_roformer.py,
MIT; see THIRD_PARTY_NOTICES in stemplayer), itself after lucidrains'
BS-RoFormer (MIT), keeping its module names so the checkpoint loads as is.
What changed, for inference only:
- no beartype, einops, librosa or rotary-embedding-torch: plain torch, with
  the mel bands worked out here as librosa's `filters.mel` would;
- attention through `scaled_dot_product_attention`, rotary embeddings in
  float32 as a complex multiply, RMSNorm with only its norm in float32;
- split like `model.py` into `pre` (STFT, float32), the network (its
  weights cast to half precision) and `post` (masking and iSTFT, float32).

`RoformerVocals` cuts a song into chunks and cross-fades them as
`engine.Separator` does, streaming too. `Hybrid` runs it, then HTDemucs on
what's left (the mix without the vocals) for the drums and bass, and makes
"other" the rest, so the four still add up to the mix.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Iterator, Literal

import torch
import torch.nn.functional as F
from torch import nn

from .engine import window
from .profile import NullProfiler, Profiler

# Kim's checkpoint, as published. Its sha256 is checked on load.
KIM_URL = "https://huggingface.co/KimberleyJSN/melbandroformer/resolve/ac9b0614ab3cd7f77219e18ba494dfd93956c348/MelBandRoformer.ckpt"
KIM_SHA256 = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
# config_vocals_mel_band_roformer_kj.yaml
KIM_CONFIG = dict(
    dim=384, depth=6, stereo=True, num_stems=1, time_transformer_depth=1,
    freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8,
    dim_freqs_in=1025, sample_rate=44100, stft_n_fft=2048, stft_hop_length=441,
    stft_win_length=2048, mask_estimator_depth=2,
)  # fmt: skip
KIM_CHUNK = 352800  # 8 s, what it was trained on


# ---- the network ---------------------------------------------------------------


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = dim**0.5
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        # F.normalize(x) * scale * gamma, with only the norm in float32: in
        # half precision, two passes over x instead of five in float32. The
        # output is in gamma's dtype, so the band split can take float32 in:
        # a band that's silent (above an MP3's cutoff) has a norm whose
        # reciprocal float16 can't hold.
        n = torch.linalg.vector_norm(x, dim=-1, keepdim=True, dtype=torch.float32)
        factor = self.scale / n.clamp_min(1e-12)
        if x.dtype != torch.float32:
            factor = factor.clamp(max=torch.finfo(x.dtype).max)
        return (x * factor.to(x.dtype)).to(self.gamma.dtype) * self.gamma


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4):
        super().__init__()
        inner = int(dim * mult)
        self.net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, inner), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(inner, dim), nn.Dropout(0.0),
        )  # fmt: skip

    def forward(self, x):
        return self.net(x)


class Rotary(nn.Module):
    """rotary-embedding-torch's RotaryEmbedding(dim) as the model uses it:
    interleaved pairs, theta 10000, positions 0..n-1 along dim -2, worked out
    in float32 as one complex multiply."""

    def __init__(self, dim: int):
        super().__init__()
        # Not a buffer, so casting the model to half precision leaves it be.
        self.inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2).float() / dim))
        self._cache: dict = {}

    def _cis(self, n: int, device) -> torch.Tensor:
        key = (n, device)
        if key not in self._cache:
            t = torch.arange(n, device=device, dtype=torch.float32)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cache[key] = torch.polar(torch.ones_like(freqs), freqs)
        return self._cache[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32, memory_format=torch.contiguous_format)
        pairs = torch.view_as_complex(xf.unflatten(-1, (-1, 2)))
        return torch.view_as_real(pairs * self._cis(x.shape[-2], x.device)).flatten(-2).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, dim, heads=8, dim_head=64, rotary: Rotary | None = None, gates=True):
        super().__init__()
        self.heads = heads
        inner = heads * dim_head
        self.rotary = rotary
        self.norm = RMSNorm(dim)
        self.to_qkv = nn.Linear(dim, inner * 3, bias=False)
        self.to_gates = nn.Linear(dim, heads) if gates else None
        self.to_out = nn.Sequential(nn.Linear(inner, dim, bias=False), nn.Dropout(0.0))

    def forward(self, x):
        x = self.norm(x)
        b, n, _ = x.shape
        q, k, v = self.to_qkv(x).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        if self.rotary is not None:
            q, k = self.rotary(q), self.rotary(k)
        out = F.scaled_dot_product_attention(q, k, v)
        if self.to_gates is not None:
            out = out * self.to_gates(x).transpose(1, 2).unsqueeze(-1).sigmoid()
        return self.to_out(out.transpose(1, 2).reshape(b, n, -1))


class Transformer(nn.Module):
    def __init__(self, dim, depth, dim_head, heads, rotary, gates):
        super().__init__()
        self.layers = nn.ModuleList(
            nn.ModuleList([Attention(dim, heads, dim_head, rotary, gates), FeedForward(dim)])
            for _ in range(depth)
        )
        self.norm = RMSNorm(dim)

    def forward(self, x):
        for attn, ff in self.layers:
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, dim, dim_inputs: tuple[int, ...]):
        super().__init__()
        self.dim_inputs = dim_inputs
        self.to_features = nn.ModuleList(
            nn.Sequential(RMSNorm(d), nn.Linear(d, dim)) for d in dim_inputs
        )

    def forward(self, x):
        parts = x.split(self.dim_inputs, dim=-1)
        return torch.stack([f(p) for p, f in zip(parts, self.to_features)], dim=-2)


def _mlp(dim_in, dim_out, dim_hidden, depth):
    dims = (dim_in, *((dim_hidden,) * depth), dim_out)
    layers: list[nn.Module] = []
    for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(a, b))
        if i < len(dims) - 2:
            layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class MaskEstimator(nn.Module):
    def __init__(self, dim, dim_inputs: tuple[int, ...], depth, expansion=4):
        super().__init__()
        self.to_freqs = nn.ModuleList(
            nn.Sequential(_mlp(dim, d * 2, dim * expansion, depth), nn.GLU(dim=-1))
            for d in dim_inputs
        )

    def forward(self, x):
        return torch.cat([mlp(band) for band, mlp in zip(x.unbind(dim=-2), self.to_freqs)], dim=-1)


def mel_bands(sample_rate: int, n_fft: int, n_mels: int) -> torch.Tensor:
    """[n_mels, 1 + n_fft // 2] bool: which FFT bins each band covers, as
    `librosa.filters.mel(sr, n_fft, n_mels) > 0` (Slaney's mel scale) with the
    model's two forced corners."""

    def hz_to_mel(f):
        f = torch.as_tensor(f, dtype=torch.float64)
        lin = f / (200.0 / 3)
        log = 15.0 + torch.log(f.clamp_min(1e-10) / 1000.0) / (math.log(6.4) / 27.0)
        return torch.where(f >= 1000.0, log, lin)

    def mel_to_hz(m):
        lin = m * (200.0 / 3)
        log = 1000.0 * torch.exp((math.log(6.4) / 27.0) * (m - 15.0))
        return torch.where(m >= 15.0, log, lin)

    fft = torch.linspace(0, sample_rate / 2, 1 + n_fft // 2, dtype=torch.float64)
    mels = torch.linspace(hz_to_mel(0.0), hz_to_mel(sample_rate / 2), n_mels + 2, dtype=torch.float64)
    hz = mel_to_hz(mels)
    fdiff = hz.diff()
    ramps = hz[:, None] - fft[None, :]
    lower = -ramps[:-2] / fdiff[:-1, None]
    upper = ramps[2:] / fdiff[1:, None]
    weights = torch.minimum(lower, upper).clamp_min(0).float()  # librosa stores float32
    bands = weights > 0
    bands[0, 0] = True
    bands[-1, -1] = True
    return bands


class MelBandRoformer(nn.Module):
    def __init__(self, dim, *, depth, stereo=True, num_stems=1, time_transformer_depth=1,
                 freq_transformer_depth=1, num_bands=60, dim_head=64, heads=8, dim_freqs_in=1025,
                 sample_rate=44100, stft_n_fft=2048, stft_hop_length=441, stft_win_length=2048,
                 mask_estimator_depth=1, gates=True, zero_dc=True):  # fmt: skip
        super().__init__()
        self.audio_channels = 2 if stereo else 1
        self.num_stems = num_stems
        self.zero_dc = zero_dc
        time_rotary, freq_rotary = Rotary(dim_head), Rotary(dim_head)
        self.layers = nn.ModuleList(
            nn.ModuleList([
                Transformer(dim, time_transformer_depth, dim_head, heads, time_rotary, gates),
                Transformer(dim, freq_transformer_depth, dim_head, heads, freq_rotary, gates),
            ])
            for _ in range(depth)
        )  # fmt: skip
        self.n_fft, self.hop, self.win = stft_n_fft, stft_hop_length, stft_win_length
        self.register_buffer("stft_window", torch.hann_window(stft_win_length), persistent=False)

        bands = mel_bands(sample_rate, stft_n_fft, num_bands)
        assert bands.shape[1] == dim_freqs_in and bands.any(dim=0).all()
        freqs = bands.shape[1]
        indices = torch.arange(freqs).expand(num_bands, -1)[bands]
        if stereo:
            indices = (indices[:, None] * 2 + torch.arange(2)).flatten()
        self.register_buffer("freq_indices", indices, persistent=False)
        self.register_buffer("num_bands_per_freq", bands.sum(0), persistent=False)
        per_band = tuple(2 * int(f) * self.audio_channels for f in bands.sum(1))
        self.band_split = BandSplit(dim, per_band)
        self.mask_estimators = nn.ModuleList(
            MaskEstimator(dim, per_band, mask_estimator_depth) for _ in range(num_stems)
        )

    def pre(self, audio: torch.Tensor):
        """[B, C, L] float32 audio → (complex STFT [B, F*C, T], band input
        [B, T, Σ]), float32."""
        b, c, length = audio.shape
        stft = torch.stft(audio.reshape(b * c, length), self.n_fft, self.hop, self.win,
                          window=self.stft_window, return_complex=True)  # fmt: skip
        stft = stft.reshape(b, c, *stft.shape[-2:]).transpose(1, 2).reshape(b, -1, stft.shape[-1])
        x = torch.view_as_real(stft[:, self.freq_indices])  # [B, Σf, T, 2]
        x = x.permute(0, 2, 1, 3).reshape(b, stft.shape[-1], -1)
        return stft, x

    def core(self, x: torch.Tensor) -> torch.Tensor:
        """Band input → masks [B, stems, T, Σ] (real and imaginary
        interleaved)."""
        x = self.band_split(x)  # [B, T, bands, D]
        b, t, f, d = x.shape
        for time_tf, freq_tf in self.layers:
            x = time_tf(x.transpose(1, 2).reshape(b * f, t, d)).reshape(b, f, t, d).transpose(1, 2)
            x = freq_tf(x.reshape(b * t, f, d)).reshape(b, t, f, d)
        return torch.stack([m(x) for m in self.mask_estimators], dim=1)

    def post(self, stft: torch.Tensor, masks: torch.Tensor, length: int) -> torch.Tensor:
        """Masks applied, averaged where bands overlap, back to audio:
        [B, stems, C, length], float32."""
        b, n, t, _ = masks.shape
        masks = torch.view_as_complex(masks.float().reshape(b, n, t, -1, 2).contiguous())
        masks = masks.transpose(2, 3)  # [B, n, Σf, T]
        summed = torch.zeros(b, n, *stft.shape[1:], dtype=stft.dtype, device=stft.device)
        summed.index_add_(2, self.freq_indices, masks)
        denom = self.num_bands_per_freq.repeat_interleave(self.audio_channels).clamp(min=1e-8)
        spec = stft[:, None] * (summed / denom[:, None])
        c = self.audio_channels
        spec = spec.reshape(b, n, -1, c, t).transpose(2, 3).reshape(b * n * c, -1, t)
        if self.zero_dc:
            spec[:, 0] = 0
        audio = torch.istft(spec, self.n_fft, self.hop, self.win, window=self.stft_window,
                            length=length)  # fmt: skip
        return audio.reshape(b, n, c, -1)

    def forward(self, audio):
        stft, x = self.pre(audio)
        return self.post(stft, self.core(x), audio.shape[-1])


def load_kim(path: str, check: bool = True) -> MelBandRoformer:
    """Kim's vocal model from its checkpoint at `path`, checked against the
    published sha256 first, as torch.load of a swapped file could run code."""
    import hashlib

    if check:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 24), b""):
                h.update(block)
        if h.hexdigest() != KIM_SHA256:
            raise ValueError(f"{path} isn't Kim's checkpoint (sha256 {h.hexdigest()})")
    state = torch.load(path, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    # rotary-embedding-torch keeps its frequencies as a parameter; they're the
    # standard ones, worked out here instead.
    rotary = {k: v for k, v in state.items() if "rotary_embed" in k}
    state = {k: v for k, v in state.items() if "rotary_embed" not in k}
    gates = any(".to_gates." in k for k in state)
    model = MelBandRoformer(**KIM_CONFIG, gates=gates)
    for v in rotary.values():
        if v.dim() == 1:
            expected = model.layers[0][0].layers[0][0].rotary.inv_freq
            assert torch.allclose(v.float(), expected, rtol=1e-4), "unexpected rotary frequencies"
    model.load_state_dict(state)
    return model.eval()


# ---- chunked inference ---------------------------------------------------------


Precision = Literal["fp32", "fp16", "bf16"]


@dataclass
class RoformerConfig:
    """Chosen on an A10 (results/p7/): 10% overlap rather than ZFTurbo's 50%
    for Kim's model (num_overlap=2) costs 0.04 dB of vocal SDR on 12 MUSDB18
    songs and takes 4.2 s for a 4-minute song instead of 8.2 s."""

    # Fraction of each chunk shared with the next.
    overlap: float = 0.10
    chunk: int = KIM_CHUNK
    batch_size: int = 4
    precision: Precision = "fp16"
    # Chunks in the first batch of a stream, to get its sink going sooner.
    first_batch: int = 1
    compile: bool = False


class RoformerVocals:
    """Vocals from a Mel-Band RoFormer, a song at a time."""

    def __init__(self, model: MelBandRoformer, config: RoformerConfig | None = None, device=None):
        self.config = config or RoformerConfig()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.eval()
        self.samplerate = 44100
        self.to(self.device)

    def to(self, device) -> "RoformerVocals":
        self.device = torch.device(device)
        self.model.to(self.device)
        dtype = self.dtype
        if dtype != torch.float32:
            # The network's weights in half precision once, rather than cast
            # by autocast on every call; the STFTs and masking stay float32.
            for part in (self.model.band_split, self.model.layers, self.model.mask_estimators):
                part.to(dtype)
        self._core = self.model.core
        if self.config.compile:
            self._core = torch.compile(self.model.core, dynamic=False)
        return self

    @property
    def dtype(self) -> torch.dtype:
        return {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}[
            self.config.precision
        ]

    def _run(self, batch: torch.Tensor, prof: Profiler) -> torch.Tensor:
        """[B, C, chunk] → vocals [B, C, chunk]."""
        n = batch.shape[0]
        if self.config.compile:
            # Two shapes only, so it compiles twice rather than per batch size.
            size = self.config.first_batch if n <= self.config.first_batch else self.config.batch_size
            if size > n:
                batch = torch.cat([batch, batch.new_zeros(size - n, *batch.shape[1:])])
        with prof.stage("stft"):
            stft, x = self.model.pre(batch)
        with prof.stage("network"):
            masks = self._core(x)
        with prof.stage("istft"):
            return self.model.post(stft, masks, batch.shape[-1])[:n, 0]

    @torch.inference_mode()
    def separate(self, wav: torch.Tensor, profiler: Profiler | None = None) -> torch.Tensor:
        """[C, length] → vocals [C, length] on the CPU."""
        return torch.cat([v for _, v in self.stream([wav], profiler)], -1)

    def stream(self, blocks: Iterable[torch.Tensor],
               profiler: Profiler | None = None) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:  # fmt: skip
        """Vocals for a song that arrives in `blocks`, as `Separator.
        separate_stream` takes it: yields (mix, vocals) on the CPU for each
        stretch as soon as no later chunk can change it, consecutive and
        covering the song. A generator, so another model can run on each
        stretch in turn on the same GPU."""
        prof = profiler or NullProfiler()
        cfg = self.config
        seg = cfg.chunk
        stride = max(1, int((1 - cfg.overlap) * seg))
        weight = window(seg, self.device)
        C = 2
        buf = torch.zeros(C, 0, device=self.device)
        out = torch.zeros(C, 0, device=self.device)
        weight_sum = torch.zeros(0, device=self.device)
        decoded = planned = emitted = 0
        pending: list[int] = []
        first = True

        def ensure(n: int) -> None:
            nonlocal buf, out, weight_sum
            if n <= buf.shape[-1]:
                return
            grow = max(n, int(1.5 * buf.shape[-1]), seg) - buf.shape[-1]
            buf = F.pad(buf, (0, grow))
            out = F.pad(out, (0, grow))
            weight_sum = F.pad(weight_sum, (0, grow))

        def run(offsets: list[int]) -> None:
            batch = torch.stack([buf[:, o : o + seg] for o in offsets])
            with torch.inference_mode():
                vocals = self._run(batch, prof)
            with prof.stage("overlap_add"):
                for i, o in enumerate(offsets):
                    out[:, o : o + seg] += vocals[i] * weight
                    weight_sum[o : o + seg] += weight

        def piece(until: int):
            nonlocal emitted
            vocals = out[:, emitted:until] / weight_sum[emitted:until]
            item = (buf[:, emitted:until].cpu(), vocals.cpu())
            emitted = until
            return item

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
                until = min(pending[0] if pending else planned, decoded - seg)
                if until > emitted:
                    yield piece(until)

        length = decoded
        if length == 0:
            raise ValueError("empty audio")
        ensure(max(length, seg))
        if length < seg:
            pending = [0]
        elif (pending[-1] if pending else planned - stride) + seg < length:
            pending.append(length - seg)
        for i in range(0, len(pending), cfg.batch_size):
            run(pending[i : i + cfg.batch_size])
        if length > emitted:
            yield piece(length)


def _pop(parts, n: int) -> torch.Tensor:
    """The next `n` samples from a deque of [C, k] pieces."""
    taken, got = [], 0
    while got < n:
        p = parts.popleft()
        if got + p.shape[-1] > n:
            parts.appendleft(p[:, n - got :])
            p = p[:, : n - got]
        taken.append(p)
        got += p.shape[-1]
    return taken[0] if len(taken) == 1 else torch.cat(taken, -1)


class Hybrid:
    """Four stems: vocals from a RoFormer, drums and bass from HTDemucs run
    on the mix without those vocals, and other as what's left, so the stems
    add up to the mix. The interface of `engine.Separator` that stemplayer
    uses: `separate`, `separate_stream`, `sources`, `samplerate`,
    `audio_channels`, `to`."""

    def __init__(self, demucs, vocals: RoformerVocals):
        self.demucs, self.vocals = demucs, vocals
        self.sources = list(demucs.sources)
        self.samplerate = demucs.samplerate
        self.audio_channels = demucs.audio_channels

    def to(self, device) -> "Hybrid":
        self.demucs.to(device)
        self.vocals.to(device)
        return self

    @property
    def device(self):
        return self.demucs.device

    def separate(self, wav, stems=None, progress=None, profiler=None, sink=None):
        return self.separate_stream([wav], sink=sink, profiler=profiler)

    def separate_stream(self, blocks, stems=None, sink=None, profiler=None):
        import collections

        mixes: collections.deque = collections.deque()
        vocal_parts: collections.deque = collections.deque()
        whole_mix: list = []
        whole_vocals: list = []

        def residual():
            # HTDemucs reads this as it goes, so the two models take turns on
            # the GPU, a stretch at a time.
            for mix, vocals in self.vocals.stream(blocks, profiler):
                mixes.append(mix)
                vocal_parts.append(vocals)
                whole_mix.append(mix)
                whole_vocals.append(vocals)
                yield mix - vocals

        def take(part: dict) -> None:
            n = part["drums"].shape[-1]
            mix, vocals = _pop(mixes, n), _pop(vocal_parts, n)
            if sink is not None:
                other = mix - vocals - part["drums"] - part["bass"]
                sink({"drums": part["drums"], "bass": part["bass"], "other": other, "vocals": vocals})

        result = self.demucs.separate_stream(residual(), stems=["drums", "bass"], sink=take,
                                             profiler=profiler)  # fmt: skip
        mix, vocals = torch.cat(whole_mix, -1), torch.cat(whole_vocals, -1)
        other = mix - vocals - result["drums"] - result["bass"]
        out = {"drums": result["drums"], "bass": result["bass"], "other": other, "vocals": vocals}
        return {n: out[n] for n in (stems or self.sources)}
