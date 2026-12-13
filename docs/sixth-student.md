# A small four-output student

Planning only. No training, labelling or checkpoint search ran for this plan.
[Arithmetic](../bench/six_student.py) and [inputs and outputs](../results/sixth/student.json).

## Hypothesis

Start with a smaller convolutional and dual-path recurrent model, sharing
the encoder across stems. Keep the 44.1 kHz streaming interface and the
one-window first batch. Predict all four sources jointly. Distil the
perceptual SubRoformer at 10% overlap into this model. The teacher has
the best single-model balance across both corpora for the compute.
Compare against the existing SCNet and SubRoformer blend on a validation
subset before committing to a second teacher.

Aim to retain three quarters of the measured teacher improvement. That
would mean roughly +1.5 dB overall and +2.6 vocals over streamed HTDemucs
at its inference speed. This is a design goal, not an expected measured
result. A student matching even this teacher would still miss +2.5 overall.

## Data and decision points

- Obtain 100 hours of rights-cleared stereo songs from contributing artists
  or a licensed collection, with a subset of true multitracks. Record rights,
  dates and recording IDs. Deduplicate fingerprints, versions and artist
  aliases across splits. Keep both audit sets out of training and tuning.
  Reserve a separate artist-disjoint set of newly recorded multitracks for
  blind acceptance. Do not use teacher estimates as evaluation references.
- Generate teacher estimates once, stored as four 16-bit stereo waves with
  per-song scale metadata. On true multitracks, favour reference targets.
  Mix waveform and multi-resolution STFT losses. Penalize reconstruction
  error and energy when a reference source is silent. Oversample sparse
  passages, drum transients, rap and densely layered vocals.
- Pilot on a few hours first. Stop if a short run cannot overfit a tiny
  labelled subset, if resampling shifts a reference, or if the student is
  already slower than Demucs at inference. Log validation SDR and directional
  leakage by artist. Save restartable checkpoints and optimizer state.
- Only scale up if gains survive real reference stems. Re-run full songs,
  listen blind, test seeks and clipping, and time the deployable model
  through the browser before proposing any default.

## Budget before approval

| phase | A10 hours |
|---|---:|
| pseudo-labels at measured throughput with 25% headroom | 9.41 |
| student pilot and training cap | 48 |
| validation and inference checks | 6 |
| total | 63.41 |

Using the captured US placement and A10, four cores and 16 GiB rates,
compute is approximately $95.32. Four cached stems take 236.57 GiB, or
$21.29 for a month at $0.09/GiB. **Total $116.61** assuming source data,
rights and storage for original recordings are already available. Excludes
egress and any dataset fees. Training hours are a cap, not a convergence
estimate. Resume from checkpoints if the cap is reached.

A [Kaggle notebook](https://www.kaggle.com/docs/notebooks) with free GPU
quota could cover a small pilot for $0 compute. Use only data permitted on
that platform. Start with one short shard and a throughput measurement,
save state externally between sessions, and check the available accelerator
and quota before allocating work. No assumption of A10-equivalent throughput
or enough free hours for a full run.
