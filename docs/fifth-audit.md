# Fifth pass follow-up

Start from 3cf6fc4 and stemplayer 5f7243e. Both include the initial fifth pass.
The December tail is already short. Reproduce serial and parallel LAME on
the same song, measure R2 separately and compare streamed and whole-song
SDR before deciding what to change. Browser timing needs a staging Worker
and its three secrets. Do not point it at production.

In expected return per hour, with hypotheses and spending limits (USD):

1. **Quality ceiling, $2.** Try the four fine-tuned Demucs specialists
   and just their drum and bass heads behind the existing vocal model.
   Look for another 0.3 dB over Cleaner vocals, enough to change the overall
   median. Measure paired whole-track SDR and leakage. Reject for live use
   if it buffers the whole song.
2. **One network for four stems, $3.** Try SubRoformer at 48 kHz with half
   overlap. Aim for +1.5 dB overall in one pass. Include conversion both ways,
   compare full songs and time five warmed separations. Research only.
3. **Hardware, $4.** Recheck L40S and H100 now that encoding is segmented.
   Aim to halve GPU time. Measure five runs on each US GPU. Include a minute
   of idle in single-song pricing. A faster core alone cannot justify a move.
4. **Start streaming earlier, $2.** With the new encoder, test a one-chunk
   first batch and a shorter first segment. Aim to halve time to bytes on
   all four stems. Require a staging browser result before rollout.
5. **Cold path, $3.** Count distinct tasks and deploy-first calls separately.
   Compare the cost of prewarming versus the measured first-use penalty.
   A prewarmed request cannot count as a faster cold start.
6. **Compiled core, $5.** If the transfer and encoder floor leaves room,
   test AOTInductor with a fixed batch, eager first chunk, and no runtime
   tuning. Require a fresh-container load and paired SDR before adoption.

Reserve $5 for baseline, reruns and teardown. No training in this budget.
For an independent holdout require documented recording dates later than
the weights or a training manifest. Keep weights with unclear provenance
out of product changes regardless of the measured score.
