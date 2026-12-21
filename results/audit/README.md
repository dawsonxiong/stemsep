# Fifth pass follow-up, December 2026

Here “Cleaner vocals” means the original Kim hybrid. For the model now behind the checkbox, see [filtered SubRoformer](../sixth/README.md) and the [current results](../../README.md#results).

Starting revisions: stemsep 3cf6fc4 (same tree as 73be490), stemplayer 5f7243e.
The old request described the October pipeline. Parallel LAME, soxr and
Cleaner vocals had already landed. None is a gain from this follow-up.

## Quality

Run `uv run --locked modal run bench/audit.py`, again with `--candidate ft`,
and `uv run --locked modal run bench/sub.py`. Each reads the same full songs
from the benchmark Volume. Use `uv run --locked python bench/audit_report.py`
for [the summary](summary.txt), including ranges, paired changes and win counts.
[quality](quality.json), [specialists](ft.json), [SubRoformer](sub.json).

Global energy SDR, before MP3. Overall is the median of each track's mean
across four stems. Pair by song first, then take the median of changes.
These two summaries need not move by the same amount. Noise from shifting
the chunk grid alone is about ±0.02 dB ([grid controls](../quality/README.md)).
No parameters were fit to these tracks.

| MUSDB18-HQ, 12 songs | overall | paired | vocals | paired vocals | drums | bass | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| historical whole-song path, rerun | 8.54 | +0.02 | 9.45 | +0.01 | 7.74 | 9.26 | 6.54 |
| streamed default | 8.44 | – | 9.48 | – | 7.70 | 9.02 | 6.44 |
| existing Cleaner vocals | 9.76 | +1.21 | 12.89 | +3.33 | 8.10 | 9.26 | 7.19 |
| htdemucs_ft | 8.84 | +0.25 | 9.83 | +0.32 | 8.01 | 9.58 | 6.73 |
| Cleaner with ft drums and bass | 10.02 | +1.40 | 12.89 | +3.33 | 8.22 | 9.77 | 7.49 |
| SubRoformer, perceptual | 10.57 | +2.13 | 13.28 | +3.73 | 10.87 | 9.80 | 8.42 |

Whole-song normalization and evenly spaced chunks differ from the streamed
fixed stride and lack of global normalization. The default comparand uses
a sink, including the small first batch. The ft bag buffers the whole song
in `separate_stream` when multiple submodels contribute. Even the hybrid
with just two specialists has that problem.

SubRoformer ran the released 48 kHz four-stem model, half overlap, batch 2,
fp16 autocast. Timings include soxr conversion out and back. On the A10,
33.59 s (33.37–33.64, five warm) before encoding or transfers. It improved
mean SDR on all 12 tracks, but on Arise its drum gain of 16.69 dB comes
with a bass loss of 7.52 dB. Don't read the median as a guarantee for bass.
The per-song rows include the outlier.

### Bleed and listening

For each one-second window where the target's power is over 40 dB below
its loudest window and the interferer is within 20 dB of its own maximum,
project target error onto the interferer. Sum projected energy, divide by
interferer energy, express in dB. Each raw pair is [window count, dB].
This is a zero-lag correlation measure. It misses decorrelated artifacts,
cannot identify hi-hats separately and can attribute correlated sources to
each other. More negative is better. Against streamed Demucs:

| paired change | drums into vocals (12 songs) | vocals into other (3 songs) |
|---|---:|---:|
| Cleaner vocals | −20.06 | −3.52 |
| SubRoformer | −2.83 | −16.61 |

Only three songs had qualifying vocal windows for other. No inference about
the rest. Full directional matrix and ranges in summary.txt.

`uv run --locked modal run bench/listen.py --out /tmp/audition` renders
private A/Bs of the strongest four seconds of reference vocals. Default
then Cleaner, same gain. Listening in mono at 16 kHz, the chord behind
AM Contra's held line at 184 s receded, and the little noise after the
phrase in BKS at 108 s was quieter. The sustained note on Arise at 24 s
sounded similar in both. Cristina Vane's breath at 72 s stayed audible.
These are short vocal checks, not a blind genre test. They don't establish
a rap result or high-frequency fidelity. No copyrighted audio in Git.

### Candidates and provenance

- The [SDX challenge](https://arxiv.org/abs/2308.06979) and
  [MVSEP multisong board](https://www.mvsep.com/quality_checker/multisong_leaderboard)
  include systems with specialist ensembles. Their test sets, scoring and
  inference costs aren't interchangeable with this benchmark. No leaderboard
  score enters the table. [SCNet](https://arxiv.org/abs/2401.13276) uses
  frequency-dependent compression. [Mel-Band RoFormer](https://arxiv.org/abs/2310.01809)
  uses overlapping mel bands. SCNet XL, BS-RoFormer and MDX23C releases
  still need checkpoint-specific training inventories and weight terms.
  No speed or quality result for them here.
- [Demucs](https://github.com/facebookresearch/demucs) describes MUSDB HQ
  plus 800 extra songs. The extra tracks aren't enumerated there.
  [MUSDB](https://sigsep.github.io/datasets/musdb.html) is for research.
  The repository MIT license alone doesn't clear the additional training data.
- [Kim's weights](https://huggingface.co/KimberleyJSN/melbandroformer) are
  tagged MIT. [The author](https://github.com/KimberleyJensen/Mel-Band-Roformer-Vocal-Model)
  describes extra training data without a manifest. The existing opt-in
  mode stays unchanged.
- The [SubRoformer paper](https://arxiv.org/abs/2611.08130) describes
  target-specific models. The [released model](https://github.com/ArchiMickey/SubRoformer)
  lists 100 MUSDB training songs and 500 internal songs. The
  [weights](https://huggingface.co/archimickey/SubRoformer) lack explicit
  terms. Code and artifact revisions are in sub.json. Research only.

## What took the time

Five warm runs per US GPU and variant on the 244.9 s MP3, plus a second
A10 deployment. All medians, seconds. Full ranges, individual stages and
both songs in the JSON files. Set `--variant` on `modal run bench/job.py`
to each file's `variant` and choose a new `--out audit/name.json`.
The default segment length in job.py is 20 s. The deployed encoder uses 15 s.

| US GPU | local decode through encode | separation incl. decoding | encoding tail | first bytes from all four |
|---|---:|---:|---:|---:|
| A10 serial LAME | 3.557 | 2.442 | 1.107 | 0.310 |
| A10 parallel | 2.815 | 2.499 | 0.319 | 0.292 |
| L40S parallel | 1.851 | 1.538 | 0.313 | 0.170 |
| H100 parallel | 1.838 | 1.275 | 0.567 | 0.191 |

- **First chunk.** One chunk, 2 s first segment, 2 s decoder blocks made
  all-four latency worse (0.873 s, early.json). The model cannot emit past
  decoded length minus a segment. The first block crossing that boundary
  left too little for the MP3 seam, so the encoders waited for the next
  batch. With 6 s decoder blocks, all four started at 0.171 s (0.167–0.184),
  job 2.814 s (lookahead.json). No change to the default.
- **Overlap R2 GET with inference** (`modal run bench/overlap.py`).
  In one container, rotate three variants through six repetitions. Hash the
  full input and check the ETag of the 128-byte tail GET before decoding.
  From GET to all four encoders producing bytes, serial download 0.561 s,
  GrowingFile 0.417 s, GrowingFile with the short first batch 0.293 s.
  Through four PUTs, 4.116, 3.871 and 3.958 s. One 16.634 s outlier stays.
  This microbenchmark omits probing, analysis, relay and webhook. The hashes
  of encoded vocals varied even within the control. No bit-identity claim.
  Worth testing with the actual duration guard and fallback before using it.
- **AOTInductor** (`modal run bench/aoti.py`). A slim image lacked CUDA
  headers (aoti-slim.json). A CUDA development image built the fixed-batch
  package in 98.52 s. Use eager for every other shape. Warm 2.106 s
  (2.095–2.282), but one fresh reader took 13.72 s just to load it.
  Paired against eager output on the fixture, 54.54–61.92 dB signal-to-error.
  This checks implementation parity only. No cold distribution or full-song
  SDR gate for this backend. Reject pending an image-local load test.
  Remove the generated Volume artifact at the unique path in aoti.json.

### R2 to R2

`uv run --locked python bench/staging.py` copies stemplayer's Modal source
into a temporary directory, adds a private fixture method and removes the
web API. A callback timestamps ready locally. Analysis still runs beside
the upload, and the method waits for it after ready. The jobs don't send
live audio. Run with `BENCH_GPU=L40S` or `H100` and `--jobs` to compare.
Rep 0 warms each mode. See staging.json, repeat.json, *3f8ba1c2.json and
*4cf19c42.json. The staging worker prefetches on a thread, unlike job.py.

| GPU | default, range | Cleaner, range | default / Cleaner cents incl. idle |
|---|---:|---:|---:|
| A10 | 3.840 (3.707–4.095) | 8.084 (7.719–8.318) | 2.64 / 2.80 |
| L40S | 2.764 (2.689–2.894) | 5.281 (4.923–5.344) | 4.68 / 4.86 |
| H100 | 2.619 (2.320–63.337) | 2.993 (2.901–3.150) | 9.41 / 9.48 |

One H100 default upload took 61.496 s. Keep it. Even the fastest complete
default job missed 2 s. The H100's median default separation was 0.947 s,
but encoding added 0.548 s and fetch plus upload took 1.035 s. A faster
model alone won't fix the wait. The H100 hybrid does meet the heavier
model's 4 s ceiling. Its paired SDR rerun is in h100.json.

The estimate uses workspace hourly rates (cost.json), 4 CPUs, 8 GiB, a
1.15 US multiplier and measured elapsed time through analysis plus 60 idle
seconds. This is a warm one-song scenario. It excludes prewarm, startup,
network fees and application infrastructure. At the A10 default's budget
the H100 hybrid could afford 12.86 idle seconds, before paying for any
additional cold starts. No traffic trace to justify that trade.
[The staging bill](cost.json) covers the [original audit](https://github.com/dawsonxiong/stemsep/blob/f81e6b1/docs/fifth-audit.md). Reporting can lag.

### Cold

Time from a local Modal RPC through the background warm-up thread joining,
not the first sample. Default A10, five separate deployments including both
jobs runs and three `--first` runs, 18.323 s (10.551–62.876). Fast follow-ups
occasionally reused a task despite stop_fetching_inputs, or reached a
different task already started. Don't count these as a cold benchmark.
With `--idle`, scale down after 2 s and wait 35 s between calls. After the
initial snapshot, five distinct A10 starts took 3.657 s (2.741–61.337).
The first call of that separate protocol is also in *8581adc5.json.
No claim that deploy warming removes the actual cost of these starts.

### Chromium

The fixture went straight to R2 via presigned PUT. Each run got a fresh
context, random MP3 comment, and four seconds between upload and Split.
Measure from the DOM click to RMS over 0.0001 on the limiter and to the
ready URL, including the relay, decoder, worklet and job polling.
The ready timestamp includes scheduling delay until Playwright observes it.
The 2026-10 live results used a different build and bench. Placement,
network, fixture and player changes are confounders. No causal comparison
with October.

1. With Node 22, run `pnpm install` and `pnpm exec playwright install chromium webkit`
   in Stemsep's `bench/browser/`. Use an isolated archive of Stemplayer `5f7243e` for
   the original Kim hybrid. Create a fresh KV namespace,
   a random suffix of six hex digits and two independent random session secrets
   in memory, AUDIT_AUTH and AUDIT_WEBHOOK. In that archive run
   `python /path/to/bench/browser/fixture_worker.py stemplayer-audit-SUFFIX KV_ID MODAL_URL`.
   Use the matching stem-demucs-audit-SUFFIX endpoint. Check the region
   in the Modal deploy output. This script refuses Git checkouts.
2. Deploy only the generated staging app and Worker. Use the archive's
   dependencies and Node 22. The browser routes stay closed without
   BENCH_AUTH. Run `modal run /path/to/bench/browser/tickets.py --worker stemplayer-audit-SUFFIX`
   from that archive. With 1Password CLI unavailable, this pre-signs 16
   random jobs in Modal for 30 minutes. Only their URLs and ephemeral
   staging secrets go to Wrangler. The Worker selects a ticket in place
   of signing. The absolute timing includes Playwright routing and omits
   on-demand signing. Don't use this setup to measure upload latency.
3. With BASE set to the staging origin, MODES=1 and the 245 s MP3 under
   audio/mixture.mp3, run `OFFSET=2 node /path/to/bench/browser/live.mjs chromium 6` from the archive. Rename the
   resulting rows-chromium.jsonl to baseline.jsonl. The first two slots
   were reserved for setup. Use the Chromium bundled with Playwright 1.66.
   The two setup attempts timed
   out before upload with the old pinned browser or immediate file pick.
4. Redeploy the staging app with just the GPU changed to H100. Run again
   with CLEANER=1, OFFSET=8 and six runs, then OFFSET=14 and two runs.
   `python bench/browser/collect.py stem-demucs-audit-SUFFIX /path/to/archive`
   joins the browser rows to the job logs and drops identifiers. First
   default run excluded. First cleaner call took 6.577 s separating,
   consistent with old A10 containers still handling requests after deploy.
   The next waited 1.842 s for warm-up. Exclude both. Keep the raw rows.
5. Stop the staging Modal app. Delete only the temporary Worker by name
   outside the checkout and its isolated namespace by ID.

| warm Chromium, from Split | n | audible, seconds | ready, seconds |
|---|---:|---:|---:|
| A10 default | 5 | 2.169 (1.980–2.743) | 5.732 (5.224–6.265) |
| H100 Cleaner | 6 | 1.977 (1.752–2.962) | 5.056 (4.448–10.986) |

Both hardware and model changed. The browser differences cannot be
attributed to hardware alone. First data reached the browser at 1.926 and
1.748 s respectively. Both already exceed the one-second sound budget
before decoding. Five spaced H100 cold calls took 7.780 s (5.116–9.172).
Trading a shorter idle window for more cold starts risks a much longer wait.

## Second corpus

[AlbumDB](https://zenodo.org/records/19683001), Tom McKenzie, E. Moliner
and A. Wright, 2026, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
`uv run --locked modal run bench/album.py` verifies the mixed stem archive's
MD5 and groups vox, bass, drums plus perc, and the remaining tracks. The
mixture is their sum. Track 10 has no drums, so it contributes three scores.
Use a fresh benchmark Volume directory and remove the grouped files after
the run. No audio redistributed. [Raw rows](album.json).

| 10 full songs | overall | paired | vocals | paired vocals | paired drums | paired bass | paired other |
|---|---:|---:|---:|---:|---:|---:|---:|
| streamed default | 9.84 | – | 10.03 | – | – | – | – |
| Cleaner vocals | 10.80 | +1.32 | 12.78 | +2.99 | +0.49 | +0.17 | +1.24 |
| SubRoformer | 11.84 | +1.88 | 13.76 | +4.08 | +0.98 | +0.23 | +2.33 |

The drum leakage proxy into vocals on the nine songs with drums changed
by −8.32 dB for Cleaner but **+6.19 dB** for SubRoformer. Cleaner lost
1.20 dB on vocals on Extraordinary. This is one artist and album. It was
held out of this comparison's design, but [the recordings](https://tommckenzie.bandcamp.com/album/extraordinary)
predate the public dataset. No manifest for the private training songs,
so the second corpus corroborates the direction without clearing leakage.

## Remaining experiments

For the first second, time the Worker job lookup, Modal dispatch and relay
connection on one clock. On the faster hardware the median first data still
misses the target. Test an image-local AOT package and its restore time
before any further autotuning. A student would need licensed source mixes
and teacher outputs, a date-separated validation set and a separate budget.
No training or runtime changes in this follow-up.
