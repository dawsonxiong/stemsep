# Fifth pass (P7)

All on a Modal A10 with 4 requested cores, warm, unless a file says otherwise. The song is `testset` (245 s) and, for the job runs, also MUSDB's "Arise - Run Run Run" as a 320 kbps MP3. The README's "Fifth pass" section is the summary.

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
