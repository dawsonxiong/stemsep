# Sixth pass measurements

Rebuild [the comparison](report.md) with `python3 bench/six_report.py`,
`python3 bench/six_ops.py` and `python3 bench/six_student.py` from stemsep.
These read committed results, including the [fifth audit](../audit/README.md).
No audio or weights are in git. The names in the [manifest](../../bench/checkpoints.json)
pin the inputs. The [MVSEP list](https://hk.mvsep.com/en/algorithms) helped
select models. Only local evaluations contribute scores.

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
   The isolated probes are 5caec435 (Cleaner), 6a414812 (--filtered) and
   524597fe (--b16 with filter). Repetition zero warms each. Disregard
   the fixed-delay cold guesses in the first file. six_cold.py checks
   zero tasks between probes, omits snapshot creation and waits through
   beat tracker startup. It measures pool RPC readiness, not first audio.
5. Follow the [audit fixture instructions](../audit/README.md) with a
   fresh archive, Worker and KV namespace. Run bench/browser/six_live.py
   by absolute path from the archive with WORKER set. It issues private
   tickets and stops the test Modal app. Remove the Worker, namespace and
   fixture objects afterwards. rows-before-* uses Cleaner, rows-chromium
   and rows-webkit use the filter. Omit the first split per browser and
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
