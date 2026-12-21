# Fifth pass (P7)

The timings below are medians of five warm runs on a Modal A10 with four
requested cores. [The job](../../bench/job.py) decodes the 245 s `testset`
fixture, separates it and encodes four 192 kbps MP3s at −6 dB. Storage,
analysis and browser playback fall outside these timings. The job runs also
include MUSDB's “Arise - Run Run Run” as a 320 kbps MP3.

| 245 s song, A10 | decode to final MP3 | separate | encode tail | first MP3 bytes |
|---|--:|--:|--:|--:|
| one LAME per stem | 3.55 s | 2.45 s | 1.10 s | 0.30 s |
| parallel segments, 8 threads | 2.86 s | 2.58 s | 0.28 s | 0.28 s |
| Kim hybrid (legacy) | 6.97 s | 6.78 s | 0.19 s | 0.94 s |

| 12 MUSDB18-HQ songs, median SDR | vocals | drums | bass | other |
|---|--:|--:|--:|--:|
| HTDemucs | 9.48 | 7.70 | 9.02 | 6.44 |
| Kim hybrid (legacy) | **12.89** | 8.10 | 9.26 | 7.19 |
| mean paired Δ | +3.57 | +0.37 | +0.11 | +0.92 |

`ParallelMP3` splits each stem into roughly 15 s segments and splices
them at frames with compatible block types and enough reservoir space.
If no seam fits, it merges and re-encodes the two segments. Output stays
in order with a 1,105-sample delay. LAME `-q 7` ran faster but disabled
noise shaping. The player kept `-q 5`.

Compilation reduced warm time to 2.01 s but took 67–138 s on first use
with the cache. The Kim hybrid kept its STFT in fp32 to handle silent
bands, cast weights to fp16 once and used 10% overlap. The [sixth pass](../sixth/README.md)
replaced the hybrid for new Cleaner vocals splits.

## Raw measurements

| file | what | bench |
|---|---|---|
| `baseline.json` | the job as stemplayer ran it: one LAME per stem | `job.py` |
| `parallel-*.json` | `ParallelMP3` by threads, cores and segment length | `job.py` |
| `q7.json` | LAME `-q 7`, sequential | `job.py` |
| `seams.json` | spliced against one encode: SNR whole and around each seam, q5 against q7 | `seams.py` (local) |
| `compile-build-*.json` | building the `torch.compile` mega-cache (703 s, 405 MB) | `compile_cache.py` |
| `compile-cold-*.json` | cold containers loading it: the load is ~2.6 s, the first call 67–138 s; Inductor's counters | `compile_cache.py` |
| `compile-job-w8.json` | a warm job, compiled, with parallel encoding | `job.py` |
| `roformer-parity.json` | the port against ZFTurbo's code, and fp16 against fp32 | `roformer.py::parity` |
| `roformer-speed.json` | fp32, fp16 and bf16 under autocast, batch 4 and 8 | `roformer.py::speed` |
| `roformer-speed-compile.json` | compiled | `roformer.py::speed` |
| `roformer-speed-overlap.json` | autocast fp16 at 50%, 25% and 10% overlap | `roformer.py::speed` |
| `roformer-speed-half*.json` | the weights cast to fp16 (shipped), and a repeat on another container | `roformer.py::speed` |
| `roformer-quality*.json` | the hybrid's SDR on 12 MUSDB18-HQ songs by overlap and precision | `roformer.py::quality` |
