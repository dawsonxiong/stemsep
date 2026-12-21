# Stemsep

Stemsep separates a song into **vocals, drums, bass and other** for [Stemplayer](https://github.com/dawsonxiong/stemplayer). It streams finished audio to the encoder so playback can start while the rest of the song is still processing.

[Results](#results) · [Local use](#local-use) · [Stemplayer integration](#stemplayer-integration) · [Benchmarks](#benchmarks)

## Results

**Both modes reached first sound in about two seconds in warm Chromium runs.** Cleaner vocals improved vocal separation by 3.48 dB on MUSDB18-HQ. The four finished files took about three seconds longer to arrive.

| Player mode | Model | GPU | First sound | Files ready | Estimated compute per song |
|---|---|---|---:|---:|---:|
| [Default](results/audit/README.md) | HTDemucs | A10 | 2.169 s | 5.732 s | 2.64¢ |
| [Cleaner vocals](results/sixth/README.md) | Filtered SubRoformer | H100 | 2.064 s | 8.619 s | 4.34¢ |

[Default](results/audit/browser-default.jsonl) and [Cleaner vocals](results/sixth/rows-confirm-chromium.jsonl) timings are medians of five warm Chromium splits each in separate staging sessions on December 12–13, 2026. The 244.9 s MP3 was already in R2. Timing starts at Split and excludes upload, provider lookup and cache hits. The first Cleaner vocals split in Chromium after deployment took 23.288 s to first sound. [Warm WebKit runs](results/sixth/rows-confirm-webkit.jsonl) reached first sound in 2.089 s and file readiness in 8.276 s with Cleaner vocals.

From fetching the input in R2 to marking the files ready, the median job took [3.840 s on A10](results/audit/summary.txt) across ten runs and [7.953 s on H100](results/sixth/ops.json) across five. Cost estimates include compute through analysis and the configured idle window (60 s on A10, 20 s on H100). They exclude startup, unused prewarms and network charges.

### Separation quality

The table shows the paired median change in signal-to-distortion ratio (SDR) for Cleaner vocals versus streamed HTDemucs. Higher is better. We score each full song before MP3 encoding and average its available stems for the overall score.

| Dataset | Overall | Vocals | Drums | Bass | Other |
|---|---:|---:|---:|---:|---:|
| MUSDB18-HQ, 12 songs | +1.99 dB | +3.48 dB | +1.55 dB | +0.32 dB | +2.16 dB |
| AlbumDB, 10 songs | +1.83 dB | +4.02 dB | +0.87 dB | +0.09 dB | +2.31 dB |

The continuous filter reduced quiet leakage. None of the 12 measured [directions of bleed](results/sixth/deltas.json) worsened at the median on either set. Some pairs had few qualifying songs. AlbumDB covers one artist, training overlap is unknown, and the [checkpoint manifest](bench/checkpoints.json) records no explicit terms for the SubRoformer weights.

[Full model comparison](results/sixth/report.md) · [Methods, timing ranges and listening notes](results/sixth/README.md)

## Local use

Use Python 3.11 and run `uv sync --locked` from the repository root. Save this example as `split.py` and run `uv run --locked python split.py` with `song.mp3` in the working directory.

```python
from stemsep import Separator
from stemsep.audio import decode, encode_all

separator = Separator("htdemucs")
stems = separator.separate(decode("song.mp3"))
encode_all(stems, {name: f"{name}.mp3" for name in stems}, separator.samplerate)
```

The first run loads the model weights. Reuse the separator across songs. Each stem has shape `[channels, samples]`. The library defaults to fp32 and 25% overlap. The A10 worker uses `Config(precision="fp16", batch_size=8, overlap=0.10)`.

For streaming input, [`decode_blocks`](src/stemsep/audio.py) feeds [`separate_stream`](src/stemsep/engine.py). The sink receives samples in order once the overlapping windows are complete. The worker encodes four 192 kbps MP3s with `ParallelMP3`, reports each stem's stored gain and preserves the 1,105-sample encoder delay.

## Stemplayer integration

The [player](https://github.com/dawsonxiong/stemplayer/blob/641d46b/app/lib/separation-model.ts) and [Modal worker](https://github.com/dawsonxiong/stemplayer/blob/641d46b/modal/app.py) use separate cache versions for each model.

| Request | Implementation | Output cache version |
|---|---|---|
| `htdemucs` | [HTDemucs](src/stemsep/model.py), default | `htdemucs-mp3-192` |
| `subroformer` | [Four-output SubRoformer](src/stemsep/sub.py), Cleaner vocals | `sub-perceptual-o10-filter-v1-mp3-192` |
| `roformer` | [Kim vocal model with HTDemucs](src/stemsep/roformer.py), older clients and jobs | `mbr-htdemucs-mp3-192` |

SubRoformer runs in a dedicated H100 pool. It starts with one two-second window, then processes batches of eight at 10% overlap. The [streaming adapter](src/stemsep/multistem.py) converts 44.1 kHz stereo to 48 kHz and back, keeping the filter continuous across batches.

After an engine change, run `scripts/vendor.sh ../stemplayer/modal/stemsep` from this repository. The script copies the runtime and records its revision in `VENDORED`.

### December 20 release

[Stemplayer `641d46b`](https://github.com/dawsonxiong/stemplayer/tree/641d46b) shipped through the [Worker](https://github.com/dawsonxiong/stemplayer/actions/runs/50606758878) and [Modal](https://github.com/dawsonxiong/stemplayer/actions/runs/50606758879) deployments. All eight modules vendored at `1dfa842` matched Stemsep `f81e6b1` on December 21. The release kept the same separation code and cache versions. The measurements above predate it. [Release checks](https://github.com/dawsonxiong/stemplayer/actions/runs/50606758874) passed after a Firefox live playback rerun.

- [Shared songs](https://github.com/dawsonxiong/stemplayer/commit/b3278a4) open without another GPU job. Copy link stays in the menu and reports clipboard failures. The [loader tests](https://github.com/dawsonxiong/stemplayer/blob/641d46b/tests/e2e/history.spec.ts) check that the title and artist appear while audio loads.
- On mobile, the loading view is centered and upload help is left-aligned. Sliders clear the playback bar, key and effects controls wrap, and touch targets stay separate. Rename has Save and Cancel. The larger shortcuts dialog returns keyboard focus to the menu button.
- [Section analysis v6](https://github.com/dawsonxiong/stemplayer/blob/641d46b/docs/research/sections-set.md) keeps playback and the previous grid available during upgrades. On 100 held-out recordings, 145 of 293 predicted loops matched both ends of a reference chorus within three seconds. There were 296 reference choruses. Loop F1 rose from 42.8% for v5 to 49.2% for v6. The gain over v5 refit on the same training set (47.4%) remains uncertain.
- [Span selection](https://github.com/dawsonxiong/stemplayer/tree/641d46b/docs/research/section-study), [role naming](https://github.com/dawsonxiong/stemplayer/tree/641d46b/docs/research/roles) and [joint structure](https://github.com/dawsonxiong/stemplayer/tree/641d46b/docs/research/structure) remain offline experiments.

## Benchmarks

For the player’s end-to-end history, see [Making Stem Player fast](https://github.com/dawsonxiong/stemplayer/blob/main/docs/performance-writeup.md).

Run the tests and regenerate the summaries from committed measurements locally. These commands require no Modal jobs.

```sh
uv run --locked pytest -q
uv run --locked python bench/audit_report.py
uv run --locked python bench/six_report.py
uv run --locked python bench/six_ops.py
uv run --locked python bench/six_student.py
```

For timing, [testset.py](bench/testset.py) joins seven-second MUSDB18 excerpts. For small quality differences, use [full songs](bench/fulltracks.py) because splices can distort the comparison.

Fresh GPU and browser trials use paid infrastructure. The [audit](results/audit/README.md) and [sixth-pass procedure](results/sixth/README.md#reproduction-and-raw-files) cover fixtures, model revisions and staging setup.

| Earlier measurements | What changed |
|---|---|
| [GPU sweep](results/full/README.md) and [quality checks](results/quality/README.md) | Batching and fp16 cut A10 HTDemucs inference from 5.47 s to 1.88 s on the 245 s fixture. The original whole-song comparison stayed within 0.02 dB of Demucs. |
| [Deployed jobs](results/deployed.md) and [encoding](results/e2e/README.md) | Streaming overlapped separation and encoding. Storing stems [6 dB down](results/headroom.json) reduced re-encoding on loud songs. |
| [Browser trials](results/browser/README.md) | Moving status from KV to R2 removed [7–50 s of propagation delay](results/kv-propagation.jsonl) in the Toronto tests. Live playback let listeners start before the files were ready. |
| [Fifth pass](results/p7/README.md) | Parallel MP3 encoding cut the A10 encoding tail from 1.10 s to 0.28 s. This pass also introduced the original Kim hybrid. |
| [Sixth pass](results/sixth/README.md) | Filtered SubRoformer improved all four median stem scores on both sets. HTDemucs kept the lower cost and shorter wait for finished files. |
