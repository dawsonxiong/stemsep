# Sixth pass measurements

See [current deployments and results](../../README.md#results). Rebuild [the comparison](report.md)
from the repository root with `uv run --locked python bench/six_report.py`,
`uv run --locked python bench/six_ops.py` and `uv run --locked python bench/six_student.py`.
These read committed results, including the [fifth audit](../audit/README.md).
No audio or weights are in git. The names in the [manifest](../../bench/checkpoints.json)
pin the inputs. The [MVSEP list](https://hk.mvsep.com/en/algorithms) helped
select models. Only local evaluations contribute scores.

[Stemplayer shipped the filtered model](https://github.com/dawsonxiong/stemplayer/commit/945699a).
It attenuates quiet estimates relative to the mix over 100 ms windows and
interpolates the gain across blocks. On H100 the first comparison favoured
batches of eight (7.48 s) over sixteen (7.73 s). Pooling both batch-eight
rounds gives 7.70 s. The first MP3 segment is 0.8 s. The API spaces
prewarms for the same model at least 45 s apart within each container.

## Browser and storage timing

Five warm staging splits per browser on the 244.9 s upload. Times in seconds
from Split are medians with ranges. The file was already in R2. The
first split per browser is excluded. These trials use the filtered
model and its new cache key.

| Browser | First sound | All four files ready | Ready within 10 s |
|---|---:|---:|---:|
| Chromium | 2.064 (1.761–2.625) | 8.619 (8.423–8.947) | 5/5 |
| WebKit | 2.089 (1.823–2.152) | 8.276 (7.889–9.086) | 5/5 |

The audit's default Chromium medians were 2.169 s to sound and 5.732 s
to ready. First sound varies around the 2 s target. The first Chromium
split after deployment took 23.288 s to sound and 30.628 s to ready.

- Five warm R2 jobs took **7.953 s** median (7.599–11.954). The slowest
  included a 5.031 s upload. Storage latency can push a split past 10 s.
  The seven-second GPU job cutoff has been dropped.
- Estimated warm cost through analysis plus 20 s idle was **4.34¢**
  (4.33–4.64¢), below 5¢ in all five jobs. A minute idle would cost
  10.14¢. This excludes cold starts, unused prewarms and network charges.
  One RPC after verifying zero tasks took **10.463 s** through startup.
- In the earlier filtered runs the slowest cumulative prefix at a sink
  callback was 11.04× real time. The longest gap was 358 ms. Seeking
  straight to 80% buffered for 2.578 s in Chromium and 4.641 s in WebKit
  (one each). The confirmation runs measured uninterrupted playback.

**Modal spend** was $7.00 by the conservative runtime meter,
including AlbumDB preparation and $1.14 of the $1.86 rerun reserve.
The latter includes two failed setup attempts. The lagging billing
snapshot showed $4.63. Even with the additional $1 contingency this
stays below the $10 stop. All staging apps stopped.

## Comparing candidates

The [full comparison](report.md) lists the paired median SDR change from
streamed HTDemucs in dB, ordered **overall / vocals / drums / bass / other**.
Worse pairs count positive median leakage changes per set.

- At 10% overlap, unfiltered SubRoformer increased median bleed in one
  direction on MUSDB and three on AlbumDB. Filtering removed those
  regressions. The authors list 500 internal tracks. The checkpoint
  lacks explicit weight terms.
- The filtered three-model blend scored higher overall, but even the
  two-model SCNet/Sub blend took 8.14 s on H100 before encoding.
- On A10, changing overlap from 50% to 25% to 10% and adjusting batching
  cut separation from 33.59 s to 22.20 s to 18.43 s. Only H100 left
  room for encoding and storage within ten seconds. FP8 took 6.36 s
  against 5.58 s for fp16 in the concurrency trial.
- The [student proposal](../../docs/sixth-student.md) estimates $116.61
  including storage. No training ran.

## What a row measures

In the table, `bs` is BS-RoFormer, `mel` is the ViperX Mel-Band vocal
checkpoint, `scnet` is SCNet XL, `mdx` is MDX23C and `ft` is htdemucs_ft.
Sub uses batch size eight at 10% overlap unless marked. The 50% audit
used batch size two. Hardware defaults to A10 unless marked.

- Global waveform SDR before MP3, paired against the same song's streamed
  HTDemucs. Take the mean across available targets within each song first
  for overall, then the median difference across songs. Dashes mean no
  measurement. A grid move alone shifts scores by about ±0.02 dB.
- [deltas.json](deltas.json) has all directional differences and song
  counts. In one-second windows with the target below −40 dB relative to
  its own peak and another source within 20 dB of its peak, project the
  error on that source. A positive median change counts as worse even if
  small. Some pairs have very few qualifying songs. This is a proxy for
  coherent bleed, not a perceptual score.
- 12 full MUSDB18-HQ test songs and ten songs from Tom McKenzie's
  [AlbumDB release](https://zenodo.org/records/19683001)
  ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). Group the
  stems with bench/album.py and sum for the mixture. The last has no drums.
  One artist is a limited check. Unknown training lists and repeated
  comparisons on the same sets preclude claiming a blind test.
- Use A10 quality across hardware for the same configuration. Scoring
  uses HQ SOXR on complete arrays around the 48 kHz model. The player
  uses streaming HQ SOXR and checks the final sample count. The speed
  and listening runs use that adapter. Time five warm passes on the same
  244.9 s fixture. H100 R2 rows include fetch, encoding and upload through
  the ready callback, excluding dispatch. Their cost includes the analysis
  tail and 20 idle seconds. Audit R2 controls use 60 idle seconds. Other
  rows price separation only with 60 idle seconds. Use the audit rates
  for four CPUs, 8 GiB and US placement throughout. Actual idle and
  abandoned prewarms vary. The benchmark meter uses requested resources.
- `+` means equal means. With a vocals-only partner average vocals, keep
  the four-output model's drums and bass, and assign the residual to other.
  `picks` takes Sub vocals, averages BS and Sub drums and BS and SCNet
  bass, and weights Sub twice SCNet for other. `three` weights Sub, SCNet
  and BS 2:1:1 except vocals (3:1:0). Both use Sub at 25%. `soft` filters
  three and `soft-single` filters Sub at 10% with an offline interpolated
  gain. `stream-filter` applies the continuous version across blocks.
  Timing-only rows have no quality claim. Costs and times with ~ sum
  standalone A10 medians serially with one idle period.

## Reproduction and raw files

1. Prepare the audit Volume inputs. Use the locked uv environment.
   `SIX=scnet uv run --locked modal run bench/six_models.py --batch 2`
   selects SCNet XL. Repeat with bs and mdx at 2, ft and mel at 4,
   sub at 8 with both `--overlap 0.10` and `--overlap 0.25`. Use the
   upstream chunk geometry, including 96,000 samples for Sub. The first
   window runs alone. All images verify the pinned checkpoint digests.
   For Sub compare `--timing-only --gpu L40S` and H100 at 10%.
2. The [35 warm A10 timings](a10.json) came from console output before
   AlbumDB preparation finished. The full MUSDB predictions were already on the Volume. Use
   `--album-only` to complete the cache. FT uses the audit MUSDB scores.
   six_blend.py takes `--corpus musdb` or `--corpus album` and comma-separated
   `--tags scnet-A10-b2-o10,bs-A10-b2-o10,mel-A10-b4-o10,mdx-A10-b2-o10,sub-A10-b8-o10`.
   Use sub-A10-b8-o25 alone for grid-musdb.json. six_picks.py and
   six_filter.py also score cached float32 predictions on CPU. Remove
   temporary Volume directories after scoring.
3. With SIX=sub run six_speed.py::speed for eager and captured mask
   inference, adding --filtered for stream-filtered.json. Set COMPETE=1
   for six_compete.py::race. competition.json retains the float32 bias
   failure. --retry converts eligible layers to half before FP8. Parity
   compares outputs to fp16 on the fixture, not to reference stems.
4. With stemplayer alongside, run `uv run --locked python bench/six_stage.py --warm-only`.
   The isolated probes are 5caec435 (--unfiltered), 6a414812 (filtered),
   524597fe (--b16 with filter) and e67b43d5 (filtered --confirm, which
   includes a cold RPC after scale-down). Repetition zero warms each. Disregard
   the fixed-delay cold guesses in the first file. six_cold.py checks
   zero tasks between probes, omits snapshot creation and waits through
   beat tracker startup. It measures pool RPC readiness, not first audio.
5. Follow the [audit fixture instructions](../audit/README.md#chromium) with a
   fresh archive of Stemplayer `945699a`, Worker and KV namespace. The older
   audit revision `5f7243e` selects the Kim hybrid. Run bench/browser/six_live.py
   by absolute path from the archive with WORKER set. It issues private
   tickets and stops the test Modal app. Remove the Worker, namespace and
   fixture objects afterwards. rows-before-* uses unfiltered Sub. rows-chromium
   and rows-webkit use the filter. Set CONFIRM_FILTER=1 for rows-confirm-*
   with the shipping configuration and no seek trial. Omit the first split per browser and
   the separate seek trial. Use the audio graph's first non-silent sample
   and the ready URL transition after Split. The file has already uploaded.
   No link-provider delay included. Each seek trial clicks at 80% after
   first sound and times the slider leaving buffering near the destination.
6. The [runtime meter](meter.jsonl) and [timing summary](ops.json) include
   a one-minute allowance per call and separate AlbumDB preparation.
   The [billing snapshot](billing.json) excludes earlier passes and production.
   See the [original budget](https://github.com/dawsonxiong/stemsep/blob/f81e6b1/docs/sixth-plan.md)
   for the reserve and spending cap.

## Listening

six_listen.py::render writes private paired WAVs, default first, then
Sub, four seconds each at the same gain. Repeat with --filtered. I listened
to vocals and drums in mono at 16 kHz. These short comparisons cannot
resolve stereo or top-octave defects.

- Loud pop, AM Contra. The layered harmony stayed together. Less wash
  between the repeated syllables, with a similar kick pattern.
- Sparse acoustic, Cristina Vane. Very similar held notes and a little
  breath at the gap. No obvious missing word after filtering.
- Dense rock, Hollow Ground. The shout still sounded rough on both.
  The second drum cut had more weight and a more sustained cymbal sound.
- Rap, Little Chicago's Finest. The quiet sung pickup was easier to
  follow on the second vocal. The kick and clap were close on both.

I heard no clear extra improvement from the filter on these cuts.
