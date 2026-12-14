# Sixth pass measurements

Rebuild [the comparison](report.md) with `python3 bench/six_report.py`,
`python3 bench/six_ops.py` and `python3 bench/six_student.py` from stemsep.
These read committed results, including the [fifth audit](../audit/README.md).
No audio or weights are in git. The names in the [manifest](../../bench/checkpoints.json)
pin the inputs. The [MVSEP list](https://hk.mvsep.com/en/algorithms) helped
select models. Only local evaluations contribute scores.

**Keep HTDemucs as default.** Cleaner vocals on this branch runs the
four-output perceptual SubRoformer with the continuous bleed filter.
The filter reduces quiet estimates relative to the mix over 100 ms
windows and interpolates the gain across blocks. No directional pair
regressed by median on either set. The previous Kim hybrid still works
for old clients and jobs. Production is unchanged.

The player sends `subroformer` on pick, upload or link, and Split. Its
cache version `sub-perceptual-o10-filter-v1-mp3-192` separates both hash
and link lookups from unfiltered results. Deploy Modal before the Worker
if adopted. The H100 runs one 2 s window first and then batches of eight
at 10% overlap. The first filtered comparison favoured eight (7.48 s)
over sixteen (7.73 s). Pooling the two batch-eight rounds gives 7.70 s.
The sink returns stereo 44.1 kHz blocks to the usual encoders, gain
handling, clip guard and live relay. The first MP3 segment is 0.8 s.
The pool can sleep after 20 s, before another prewarm is allowed.

### What someone waits for

Five warm splits per browser on the 244.9 s upload. Times in seconds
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

### Which estimates held up

Paired median SDR change in dB against streamed HTDemucs, in order
**overall / vocals / drums / bass / other**. Twelve full MUSDB18-HQ
songs and ten AlbumDB songs. A grid shift moves scores by about ±0.02 dB.
Worse pairs count positive median leakage changes on each set. AlbumDB
corroborates the direction on one artist. Private training lists leave
overlap unresolved. SubRoformer's authors list 500 internal tracks and
the checkpoint lacks explicit weight terms.

A10 unless marked. BS is BS-RoFormer, mel is the ViperX Mel-Band vocal
checkpoint, scnet is SCNet XL, mdx is MDX23C and ft is htdemucs_ft.
Sub uses batch 8 at 10% unless marked (audit 50% used batch 2).
A10 scores carry over to the same recipe on other cards. R2 marks whole
jobs. Other times cover separation, with ~ for summed serial estimates
from cached blends. Costs include 60 s idle except H100 R2 at 20 s.
Dashes mean unmeasured.

| Candidate | MUSDB | AlbumDB | Worse pairs M/A | Separate (s) | Cost (¢) |
|---|---|---|---:|---:|---:|
| HTDemucs | 0 / 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 / 0 | 0/12, 0/12 | 3.84 R2 | 2.64 R2 |
| Kim hybrid | +1.21 / +3.33 / +0.35 / +0.12 / +0.83 | +1.32 / +2.99 / +0.49 / +0.16 / +1.24 | 2/12, 3/12 | 8.08 R2 | 2.80 R2 |
| Sub 50% | +2.13 / +3.73 / +1.67 / +0.51 / +2.36 | +1.88 / +4.08 / +0.98 / +0.23 / +2.33 | 1/12, 2/12 | 33.59 | 3.72 |
| scnet | +1.74 / +2.50 / +1.61 / +0.46 / +1.62 | +1.33 / +3.01 / +1.46 / -0.07 / +0.98 | 9/12, 10/12 | 10.24 | 2.79 |
| bs | +1.46 / +2.67 / +1.68 / -0.02 / +1.35 | +0.57 / +1.07 / +1.51 / -0.83 / +0.34 | 0/12, 2/12 | 9.85 | 2.77 |
| mel | – / +1.93 / – / – / – | – / +2.00 / – / – / – | 0/3, 1/3 | 14.66 | 2.96 |
| mdx | -0.63 / +0.89 / -0.98 / -2.30 / -0.09 | -1.90 / -0.02 / -2.49 / -3.58 / -1.60 | 12/12, 12/12 | 4.04 | 2.54 |
| sub | +1.98 / +3.47 / +1.53 / +0.32 / +2.16 | +1.82 / +4.01 / +0.86 / +0.09 / +2.30 | 1/12, 3/12 | 18.43 | 3.11 |
| scnet+bs | +2.11 / +3.00 / +2.02 / +1.06 / +2.02 | +1.37 / +2.66 / +1.94 / +0.10 / +1.14 | 7/12, 8/12 | ~20.09 | ~3.18 |
| scnet+mel | +1.77 / +2.81 / +1.61 / +0.46 / +1.62 | +1.52 / +3.09 / +1.46 / -0.07 / +1.22 | 8/12, 10/12 | ~24.90 | ~3.37 |
| scnet+mdx | +1.14 / +2.31 / +0.81 / -0.29 / +1.18 | +0.30 / +2.11 / -0.06 / -1.31 / +0.46 | 12/12, 11/12 | ~14.29 | ~2.95 |
| scnet+sub | +2.37 / +3.76 / +2.14 / +0.96 / +2.52 | +2.31 / +4.16 / +1.66 / +0.51 / +2.25 | 7/12, 7/12 | ~28.67 | ~3.52 |
| bs+mel | +1.57 / +2.78 / +1.68 / -0.02 / +1.31 | +0.87 / +2.48 / +1.51 / -0.83 / +0.69 | 1/12, 4/12 | ~24.51 | ~3.36 |
| bs+mdx | +0.96 / +2.29 / +0.86 / -0.38 / +1.16 | -0.08 / +1.02 / +0.12 / -1.57 / -0.01 | 12/12, 12/12 | ~13.89 | ~2.93 |
| bs+sub | +2.31 / +3.66 / +2.19 / +0.98 / +2.35 | +1.86 / +3.21 / +1.69 / +0.18 / +1.90 | 0/12, 3/12 | ~28.28 | ~3.51 |
| mel+mdx | -0.28 / +2.10 / -0.98 / -2.30 / +0.10 | -1.50 / +1.86 / -2.49 / -3.58 / -0.77 | 12/12, 12/12 | ~18.70 | ~3.13 |
| mel+sub | +1.83 / +3.60 / +1.53 / +0.32 / +1.94 | +1.67 / +3.74 / +0.86 / +0.09 / +1.96 | 4/12, 5/12 | ~33.09 | ~3.70 |
| mdx+sub | +1.26 / +2.86 / +0.97 / -0.18 / +1.59 | +0.59 / +2.44 / -0.20 / -1.25 / +1.00 | 11/12, 12/12 | ~22.47 | ~3.28 |
| sub-A10-b8-o25 | +2.07 / +3.65 / +1.62 / +0.34 / +2.28 | +1.80 / +3.97 / +0.89 / +0.18 / +2.28 | 1/12, 1/12 | 22.20 | 3.26 |
| ft | +0.25 / +0.32 / +0.24 / +0.27 / +0.18 | +0.23 / +0.23 / +0.24 / +0.30 / +0.19 | 2/12, 5/12 | 9.00 | 2.74 |
| picks | +2.35 / +3.65 / +2.24 / +1.06 / +2.63 | +2.05 / +3.97 / +1.67 / +0.10 / +2.48 | 4/12, 3/12 | ~42.28 | ~4.06 |
| three | +2.54 / +3.89 / +2.29 / +1.31 / +2.64 | +2.28 / +4.16 / +1.87 / +0.49 / +2.24 | 5/12, 3/12 | ~42.28 | ~4.06 |
| soft | +2.53 / +3.89 / +2.30 / +1.27 / +2.64 | +2.28 / +4.16 / +1.86 / +0.48 / +2.23 | 0/12, 0/12 | ~42.28 | ~4.06 |
| soft-single | +1.99 / +3.47 / +1.55 / +0.32 / +2.16 | +1.84 / +4.02 / +0.87 / +0.10 / +2.31 | 0/12, 0/12 | ~18.43 | ~3.11 |
| Sub H100 unfiltered | +1.98 / +3.47 / +1.53 / +0.32 / +2.16 | +1.82 / +4.01 / +0.86 / +0.09 / +2.30 | 1/12, 3/12 | 6.68 R2 | 4.19 R2 |
| sub-L40S-b8-o10 | +1.98 / +3.47 / +1.53 / +0.32 / +2.16 | +1.82 / +4.01 / +0.86 / +0.09 / +2.30 | 1/12, 3/12 | 11.76 | 5.14 |
| stream-filter b8 initial | +1.99 / +3.48 / +1.55 / +0.32 / +2.16 | +1.83 / +4.02 / +0.87 / +0.09 / +2.31 | 0/12, 0/12 | 7.48 R2 | 4.35 R2 |
| **Cleaner · H100 stream-filter b8** | +1.99 / +3.48 / +1.55 / +0.32 / +2.16 | +1.83 / +4.02 / +0.87 / +0.09 / +2.31 | 0/12, 0/12 | 7.95 R2 | 4.34 R2 |
| stream-filter b16 timing | — | — | —, — | 7.73 R2 | 4.30 R2 |
| SCNet + Sub H100 concurrent | +2.37 / +3.76 / +2.14 / +0.96 / +2.52 | +2.31 / +4.16 / +1.66 / +0.51 / +2.25 | 7/12, 7/12 | 8.14 | 9.89 |
| FP8 H100 timing | — | — | —, — | 6.36 | 9.63 |

## What a row measures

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
2. Album preparation finished after the first A10 trials. Retain those
   five timings per model from stdout via six_recover.py in a10.json.
   The full MUSDB predictions were already on the Volume. Use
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
5. Follow the [audit fixture instructions](../audit/README.md) with a
   fresh archive, Worker and KV namespace. Run bench/browser/six_live.py
   by absolute path from the archive with WORKER set. It issues private
   tickets and stops the test Modal app. Remove the Worker, namespace and
   fixture objects afterwards. rows-before-* uses unfiltered Sub. rows-chromium
   and rows-webkit use the filter. Set CONFIRM_FILTER=1 for rows-confirm-*
   with the shipping configuration and no seek trial. Omit the first split per browser and
   the separate seek trial. Use the audio graph's first non-silent sample
   and the ready URL transition after Split. The file has already uploaded.
   No link-provider delay included. Each seek trial clicks at 80% after
   first sound and times the slider leaving buffering near the destination.
6. See meter.jsonl and ops.json for wall time including a minute allowance
   per call and separate AlbumDB preparation. The billing snapshot uses
   six_billing.py on the run date. It excludes earlier passes and production.
   Allow $1 beyond the meter for auxiliary services, setup and storage.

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
