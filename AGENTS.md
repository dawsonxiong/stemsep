# Stemsep

Stemsep is the Python source-separation engine vendored into Stemplayer’s Modal worker. Work in this Git root for engine changes. Stemplayer owns upload, job state, cache keys, and browser playback. Read [the README and current results](README.md#results) and [sixth-pass measurements](results/sixth/README.md) before changing a performance default. Check Stemplayer’s `docs/handoff.md` and `modal/app.py` for the downstream contract.

## Local checks

Use `uv`, Python 3.11 from `.python-version`, and the checked-in `uv.lock`.

```sh
uv sync --locked
uv run --locked pytest -q -m 'not slow'
uv run --locked pytest -q
```

Use the full suite for model or backend changes. Some tests load Demucs weights or export ONNX and can take longer. The RoFormer unit tests use a small random network. Tests for audio formats can use the local `ffmpeg` binary. The browser benchmark package lives in `bench/browser/` and uses pnpm.

## Where to work

| Path | Responsibility |
| --- | --- |
| `src/stemsep/model.py` | Split HTDemucs into float32 STFT and normalization, the real-tensor `Core`, and float32 masking and iSTFT. |
| `src/stemsep/engine.py` | Batch training-length chunks, overlap-add with Demucs’s triangular window, support eager/compile/ONNX, and stream finished samples to the sink in order. |
| `src/stemsep/audio.py` | Decode with libsndfile or ffmpeg, preserve channel mapping and streaming soxr parity, handle growing inputs, and encode stems with LAME. |
| `src/stemsep/{sub,multistem}.py` | SubRoformer loading, streaming, resampling and bleed suppression for Cleaner vocals. |
| `src/stemsep/roformer.py` | Mel-Band RoFormer vocals and the legacy `Hybrid` separator. |
| `src/stemsep/{onnx_backend,quality,profile}.py` | ONNX export and runtime, SDR comparison, and synchronized timing. |
| `bench/`, `results/`, `README.md` | Reproduction scripts, raw results, and the performance history. |

## Runtime contracts

- Preserve `Separator` and `Hybrid` callers. Waveforms are `[channels, samples]` at the model sample rate. The four named stems are `drums`, `bass`, `other`, and `vocals`. Preserve sample count, ordering at the streaming sink, and behavior on silent, short, mono, and uneven final chunks.
- HTDemucs is the production default. Stemplayer sets eager fp16, overlap `0.10`, and batch size `8` for its A10 worker. The library’s `Config()` defaults also serve reference and local callers. Keep the library defaults and the deployment configuration distinct.
- Cleaner vocals is opt-in. `subroformer` runs on a separate H100 pool, predicts four stems at 48 kHz and returns 44.1 kHz audio with continuous bleed suppression. The legacy `roformer` hybrid subtracts RoFormer vocals, separates drums and bass from the remainder with HTDemucs, and assigns the residual to `other`. Keep the RoFormer checkpoint verification and the float32 STFT path for silent frequency bands.
- Preserve LAME’s 1,105-sample delay, an intact bit reservoir across parallel MP3 seams, ordered streaming bytes, and the reported per-stem gain. Stemplayer relies on those details for gapless playback and gain restoration. See the parallel MP3 and streaming tests before changing the encoder.
- Keep experimental backends optional. For a proposed default change, compare against the same baseline on full tracks, including SDR, whole-job time, first MP3 bytes, peak memory, and cold starts where relevant. [The audit](results/audit/README.md) measures the A10 default through storage and playback. [The fifth pass](results/p7/README.md) isolates decode, separation and encoding. `torch.compile` improved warm runs and incurred long cold autotuning, so warm timing alone does not establish a production win.

## Integration and benchmarks

- Run local checks before a paid Modal or deployed-browser benchmark. `bench/` scripts can invoke remote GPUs or use test-set Volumes. [The sixth-pass procedure](results/sixth/README.md#reproduction-and-raw-files) describes the live browser benchmark and its staging requirements.
- Update Stemplayer’s vendored runtime from this repo with `scripts/vendor.sh ../stemplayer/modal/stemsep` when shipping an engine change to the app. The script replaces the Python files in that destination and writes the source revision to `VENDORED`. Make engine edits here so the vendored copy remains reproducible.
- Coordinate changes to model IDs, output formats, gains, or streaming behavior with Stemplayer. A change to the split or output format can require a new output version for its cache keys.
