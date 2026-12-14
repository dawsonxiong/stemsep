# stemsep

Faster [HTDemucs](https://github.com/facebookresearch/demucs) inference on Modal GPUs. It replaces `demucs.apply.apply_model` in [stemplayer](https://github.com/dawsonxiong/stemplayer)'s separation worker: same model, same weights, same quality, at about a third of the GPU time on an A10 (1.7–2.9× faster across T4, L4 and A10) and less than half the time per job.

```python
from stemsep import Config, Separator
from stemsep.audio import decode, encode_all

sep = Separator("htdemucs", Config(overlap=0.10, batch_size=8, precision="fp16"))
stems = sep.separate(decode("song.mp3"))  # {"drums": [2, L], "bass": ..., "other": ..., "vocals": ...}
encode_all(stems, {s: f"{s}.mp3" for s in stems}, sep.samplerate)
```

## Results

The production job on Modal, for a 4-minute song: download from R2, decode, separate, encode four 192 kbps MP3s, upload. Each row was measured on a separately deployed copy of the app (`results/deployed.md`).

| | GPU | warm job | cost per song¹ |
|---|---|--:|--:|
| before: demucs `apply_model`, LAME q2 | L4 | 18.4 s | 0.54¢ |
| after: stemsep fp16, 10% overlap, batch 8, LAME q5 | A10 | **7.9 s** | **0.30¢** |

¹ GPU + 4 cores + 8 GiB at Modal's per-second prices, for the job alone. Idle time while a container waits for the next song costs more than the songs themselves, so `scaledown_window` also went from 300 s to 120 s.

Separation alone, 245 s song (`results/full/`):

| GPU | demucs `apply_model` | stemsep fp16 b8 ov.10 | speedup | peak VRAM |
|---|--:|--:|--:|--:|
| T4 | 9.19 s | 3.91 s | 2.4× | 5.0 GiB |
| L4 | 4.91 s | 2.90 s | 1.7× | 4.7 GiB |
| A10 | 5.47 s | 1.88 s | 2.9× | 4.6 GiB |

Quality on 12 full MUSDB18-HQ test songs, 47 minutes (`results/quality/`):

| | median SDR | Δ vs production, paired |
|---|--:|--:|
| demucs, production settings | 8.56 | – |
| stemsep fp32, 25% overlap | 8.58 | −0.01 ± 0.01 dB |
| stemsep fp16, 10% overlap (shipped) | 8.54 | −0.02 ± 0.01 dB |
| stemsep fp32, 5% overlap | 8.46 | −0.06 ± 0.02 dB |

Moving the chunk grid alone moves a song's SDR by ±0.02 dB, so the shipped config is within noise of production.

## What was tried, and what came of it

Measured against the plan's priorities.

**Profiling (P0).** `Profiler` times each stage with the GPU synchronized at the boundaries. Its first finding changed the plan: once separation got faster, **MP3 encoding was most of the job**: 10.7 s of 14.4 s on an L4 with demucs's settings (`results/full/L4.json`). LAME's `-q 5` encodes 1.6–1.7× faster than demucs's `-q 2` at the same SNR against the source (25.1 dB both, `results/encode-cpu4.json`). In-process lameenc beat ffmpeg subprocesses by ~1.3–1.5×; lameenc releases the GIL, so four threads encode four stems at once. 8 cores barely beat 4 (3.1 s against 3.4 s for four stems, `results/encode-cpu8.json`).

**Chunk overlap (P0).** 25% → 10% runs ~16% fewer chunks for −0.01 dB. 5% saves only another ~5% and costs a measurable −0.06 dB.

**Persistent model loading and cold starts (P0).** The model already loaded once per container from a memory snapshot. The surprise was cuDNN autotuning: in a fresh container, `cudnn.benchmark` made the first song ~13 s slower and later ones no faster (`results/smoke-L4.json`), so it's off. Cold start on an L4, from the request to a 10 s separation's result (median of 8, `results/coldstart.json`):

| | median | first call in the container |
|---|--:|--:|
| no snapshot | 11.5 s | 1.5 s |
| CPU memory snapshot (stemplayer's) | 8.6 s | 1.7 s |
| GPU memory snapshot (Modal alpha) | 6.8 s | 0.4 s |

The GPU snapshot restores the model already on the GPU and warmed up. It's the obvious next step, but it's alpha, so stemplayer keeps the CPU snapshot for now. Both kinds occasionally take 20–140 s while Modal takes a fresh snapshot on a new host. End to end, a cold job on staging took 17–20 s against 29–33 s for the old code (`results/deployed.md`).

**GPU type (P0).** Compared on cost per completed song, not raw speed. Separation is cheapest on the A10, and A10 hosts also have faster CPUs, which now matters more than the GPU: end to end it's 5.7 s on an A10 against 8.1 s on an L4 and 8.5 s on a T4, at 0.20–0.24¢ per song for all three, the A10 within 10% of the T4 (`results/full/`, billed at production's 4 cores and 8 GiB).

**Batching (P1).** demucs runs one 7.8 s chunk at a time. stemsep cuts the song up front and runs 8 chunks per forward pass. Every chunk is normalized on its own inside the model, so batching changes nothing numerically: batch 8 lands 72–122 dB from batch 1. Batch 16 is 4–13% faster than 8 for nearly twice the VRAM.

**Mixed precision (P1).** The STFT and iSTFT stay float32. Only the network runs under autocast. On music, fp16 lands 57–58 dB from fp32 and bf16 37 dB, with no NaNs, and both score identically on MUSDB. fp16 is the default because the T4 has no bf16 units.

**`torch.compile` (P1).** Compiling the network (max-autotune) is another 1.7–1.9× over eager bf16 on an L4 or A10 and 1.6× over eager fp16 on a T4, but takes 5–8 minutes per GPU type. Not shipped: it would need a compile cache or a GPU snapshot that's rebuilt per deploy. It's available as `Config(backend="compile")`.

**ONNX Runtime / TensorRT (P2).** The network exports cleanly (`onnx_backend.export`; the STFTs stay in torch). On ORT's CUDA provider it's 8–28% *slower* than eager fp16 and needs 1.6–3× the VRAM, since attention isn't fused. ORT's TensorRT provider is 1.8–1.9× faster than eager fp16 at batch 4, with a quarter less VRAM (1.6× at batch 8, with ~10% more), but builds an engine for 10–13 minutes per GPU type and batch size (timed once, when the cached engines were built) and adds TensorRT's libraries to the image. Not shipped: after these changes separation is about a third of a job, so TensorRT would save ~1 s per song. It's available as `Config(backend="onnx", onnx_options={"tensorrt": ...})`, with numbers in `results/onnx/`.

**A C++/Rust rewrite (P3).** Not worth it. The network runs in cuDNN, cuBLAS and fused attention kernels either way. What's left is MP3 encoding and decoding, which are already native code. A runtime of our own would cost months to save under a second.

**Vocal-only specialist.** `separate(wav, stems=[...])` runs only the sub-models of a bag (e.g. `htdemucs_ft`) that contribute to the requested stems. stemplayer needs all four, so it uses `htdemucs`.

## Second pass: the whole job

With separation down to ~2 s, the rest of the job mattered more. Each job now logs per-stage timings. These are stemplayer's warm jobs on an A10, uploading the same 245 s song, with webhooks going to a real HTTPS endpoint (`results/deployed.md`):

| stage | before this pass | after |
|---|--:|--:|
| progress webhooks (3, blocking) | 1.05 s | 0 s: sent from a thread, in order |
| fetch from R2 | ~0.3–0.6 s | same |
| decode | 0.82 s | 0.43 s: libsndfile in process |
| separate, then encode | 1.89 s + ~3.1 s | 2.1 s, then a 1.4 s tail: encoded while separating |
| upload to R2 | overlapped with encoding | ~0.6–1.4 s |
| final webhook | ~0.3 s | ~0.2–0.6 s |
| **warm job, as the caller sees it** | **~8.1 s** | **~5.0–6.0 s** |

**Encoding while separating.** `separate(wav, sink=...)` hands each stretch of the stems to a sink as soon as no later chunk can change it. `StreamingMP3` feeds those stretches to one LAME encoder per stem. The catch is demucs's clip guard, which scales a whole stem down when its peak would clip, and the peak isn't known until the end. So stems are encoded optimistically and re-encoded whole in the rare case they need it. No stem of 12 full MUSDB songs came within 1% of clipping (`results/peaks.json`), even though every mixture peaked at full scale. Either way the bytes are identical to encoding afterwards. End to end without network that's 5.82 → 4.37 s on an A10 and 8.26 → 6.29 s on an L4 (`results/e2e/`). A small first batch (2 chunks) gets the encoders going sooner.

**Decoding in process.** libsndfile reads MP3, WAV, FLAC and Ogg directly, a third faster than ffmpeg piping 86 MB of samples out, and lands within 3e-6 of ffmpeg's samples. Anything else, or anything that needs resampling, still goes through ffmpeg.

**Cold starts.** A cold container's first separation spent ~1.2 s loading CUDA kernels. A 20 s throwaway separation now runs on a background thread right after restore, alongside the first song's download and decode, which takes most of that cost off the song. Two more starts were hiding in front of the GPU. Every song goes through stemplayer's small API endpoint before a GPU starts, and a cold one took 3–6 s to answer against ~0.65 s warm. It now stays up 20 minutes after a request, for about 0.2¢. And the Worker now asks for a GPU container as soon as someone picks a song, so it boots while the song uploads. With a 6 s head start, cold jobs took 6.4–8.0 s, about warm speed, against 9–12 s without one. In practice GPU memory snapshots were worse: on staging, cold jobs took 19–44 s against 9–25 s with the CPU snapshot, while Modal took fresh snapshots on new hosts.

What didn't help:
- **More CPU cores.** 6 or 8 instead of 4 made no difference: each stem's LAME is single-threaded, ~2.4 s for the drums at `-q 5`, and that sets the floor.
- **A faster LAME.** LAME 3.100 built with `-O3 -march=x86-64-v3` was 1% faster than lameenc's, and adding fast-math only 9% (`results/lame-build.json`).
- **VBR.** `-V 2` shrank stems only 4% overall. The drums, the slowest stem to encode, grew to 206–229 kbps, so the critical path didn't move (`results/vbr.json`).
- **R2 transfers.** Ranged parallel downloads were slower than one GET. Uploads are ~5 MB/s per connection whatever the client (boto3, requests, httpx) or socket buffer size, and R2's 5 MiB minimum part size rules out parallel parts for a 6 MB stem.

## Third pass: what the person waits for

Timing the whole loop, from picking a song to hearing it, turned up costs outside the job itself:

- **Job status was up to a minute stale.** stemplayer kept job status in Workers KV. Its webhook writes land at the Cloudflare location nearest Modal, and the person polls from theirs, which caches the key. Writes landing at LAX took **7–50 s (median ~28 s)** to show in Toronto (`results/kv-propagation.jsonl`). Job records moved to R2, which is consistent everywhere, and the browser now long-polls (stemplayer #7).
- **Polling.** Before that, the browser polled every 2 s, backing off to 5 s. With a ~5 s job that found "ready" 2–5 s late. It now polls every 1 s, and with #7 a change arrives within a quarter second.
- **Loud songs encoded twice.** A loud commercial-style track's drums peaked at 1.64 and its bass at 1.02, where no MUSDB stem had come close. demucs's clip guard scales such a stem down on its own, which left the drums 4.4 dB too quiet against the rest, and it also meant the stem had to be encoded again after separation. Two fixes:
  - a streamed stem now stops encoding as soon as it's known to clip, and is re-encoded the moment separation ends: 5.6 → 4.1 s for separate plus encode on that track;
  - stemplayer #8 stores stems 6 dB down and has the player undo it, reporting each stem's exact gain. Stems below a ~2 peak never rescale, the balance matches the song, and the MP3's fidelity changes by 0.015 dB (`results/headroom.json`). The encode tail on that track went from 3.8 to 1.25 s.
- **Decoding while separating.** `decode_blocks` reads a file a block at a time on a thread, and `separate_stream` starts separating as soon as there's a batch of chunks. That means no song-level normalization, which needs the whole song: dropping it changed four full songs' SDR by under 0.001 dB. Chunks are cut at demucs's fixed stride plus one flush with the end, −0.004 dB on six songs. It's 0.25 s faster end to end (`results/stream-decode.json`). Anything libsndfile won't read exactly as `decode` would, from m4a and webm to a short or failing read, falls back to decoding whole.
- **Which GPU, counting the wait.** With streaming, the whole job (decode, separate, encode) is 4.0 s on an A10, 5.7 s on an L4 and 6.6 s on a T4, at 0.149¢, 0.166¢ and 0.154¢ (`results/e2e/`). But the minute a container idles after its last song costs 2.26¢ on an A10, 1.75¢ on an L4 and 1.40¢ on a T4. So for one song a session a T4 would be ~36% cheaper, at 2.6 s more per song, but its cold starts are much slower: a median of 17.5 s (9.4–94 s) against 5.5 s (3.5–16 s) on an A10, with CPU memory snapshots (`results/coldstart-T4.json`, `results/coldstart-A10.json`). With a one-minute idle window most sessions start cold, so stemplayer stays on the A10.
- **Where Modal runs the GPU.** Default placement put A10 jobs in Ashburn, Columbus, Frankfurt and Osaka. Against the ENAM bucket, uploads took 0.57–1.87 s. Pinning to `region="us"` (1.15× price) would save ~0.3–0.6 s a job; that's left as a cost call (`results/deployed.md`).
- **Tried and dropped:** fetching link songs on a separate CPU container. yt-dlp was 3× slower on one core, and the extra hop cost more than the GPU boot it hid (`results/deployed.md`).

## Fourth pass: real splits in a browser

The job had become a small part of the wait, so this pass timed whole splits in Chromium against deployed copies of stemplayer: pressing Split to stems playing (`results/browser/`, scripts in `bench/browser/`).

- **Against the old stack.** stemplayer before the first pass (387164c) took 60.6 s warm and 59.9 s cold. Current `main` took 10.4 s and 9.3 s, and production 7.6 s warm. Most of the old minute was KV caching the job's status.
- **The person's uplink is now the main cost.** Once the upload is in, the rest takes ~6.5 s whatever the latency, CPU or browser (`matrix.jsonl`):

  | Condition (10 MB MP3) | Playable |
  |---|--:|
  | fast connection | 6.5 s |
  | home 50/20 Mbps | 9.4 s |
  | 4G 20/8 Mbps | 15.6 s |
  | slow home 25/5 Mbps | 21.9 s |
  | 45 MB WAV at 50/20 | 24.5 s |

  stemplayer #10 starts the upload when a song is picked, so it's often done by the time Split is pressed: 10.9 → 8.8 s at 20 Mbps up with Split 2 s after the pick.
- **Pin the GPU after all.** Modal's default placement put the bench's A10 in Frankfurt. That cost ~2 s a split against the bucket and the webhook: 10.4 s against 8.4 s pinned to `region="us"`. stemplayer #10 pins it.
- **Memory snapshots after a deploy.** Modal keeps one per kind of machine, so the first few cold starts after a deploy each take one (+6–15 s). stemplayer's deploy now warms 6 containers at once, which covers most of them.
- **YouTube refuses Oracle, and addresses rather than videos.**
  - Modal's A10s run on Oracle, where YouTube refused every attempt at a gated video. Every refusal fell to Apify: 44–168 s and 5–8.5¢ a song.
  - On Google Cloud it refuses some IP addresses, not videos, and containers in one region often share an address: us-central let 1 of 3 containers through, us-east and eu-west 3 of 3 (`region-probe.txt`).
  - Links now download on Google Cloud, and a refusal retries in three other regions at once (stemplayer #11, #14). Refused videos took 9.4–21.1 s instead of 48–125 s (`youtube-retry.jsonl`).
  - **A wider probe:** 24 containers in 6 regions, 6 videos (`results/youtube-refusals.jsonl`, `bench/browser/refusal_probe.py`). A refused address was refused for every gated video; Tokyo and Singapore refused all 8 containers. The newest yt-dlp nightly changed nothing, and no container had IPv6.
- **Downloads of link audio** prefer one-file formats over SoundCloud's HLS (0.9–8.4 s → 0.07–1.1 s). Opus and AAC now stream into `separate_stream` through ffmpeg, bit-identical to `decode`.
- **Playing while separating.** `StreamingMP3`'s `on_data` hook feeds the browser over a Cloudflare Durable Object relay, a WebSocket in from Modal and a streaming GET out. The browser decodes with `mpg123-decoder` and plays the four stems from one AudioWorklet. Sound starts at 1.5 s warm instead of 5.9 s (`live-chromium.jsonl`, stemplayer #16, #17).
  - A chunked POST into the relay was buffered whole by Cloudflare's edge.
  - An MSE player was ruled out: on iPhone, MSE audio passed through Web Audio is silent.
  - A stem that clips in its first stretch stops streaming, so the song falls back to playing from its files. `StreamingMP3(stream_through_rescale=True)` would fix that, and is next.

## Fifth pass: better vocals, a faster tail, any input

Each change was measured on its own against a baseline of the job as stemplayer runs it (`bench/job.py`: decode, separate, encode four 192 kbps MP3s at 6 dB down; warm, median of 5, A10 with 4 cores) and kept only if it won without losing SDR (`results/p7/`).

| 245 s song, A10 | whole job | separate | encode tail | first MP3 bytes |
|---|--:|--:|--:|--:|
| baseline: one LAME per stem | 3.55 s | 2.45 s | 1.10 s | 0.30 s |
| parallel segments, 8 threads | 2.86 s | 2.58 s | 0.28 s | 0.28 s |
| + RoFormer vocals (stemplayer's "Cleaner vocals") | 6.97 s | 6.78 s | 0.19 s | 0.94 s |

| 12 MUSDB18-HQ songs, median SDR | vocals | drums | bass | other |
|---|--:|--:|--:|--:|
| htdemucs (production) | 9.48 | 7.70 | 9.02 | 6.44 |
| RoFormer vocals + htdemucs on the rest | **12.89** | 8.10 | 9.26 | 7.19 |
| mean paired Δ | +3.57 | +0.37 | +0.11 | +0.92 |

- **Encoding in parallel segments** (`ParallelMP3`). The tail after separation was LAME encoding the last stem's backlog on one core. Each stem is now cut into ~15 s segments (6 s for the first, so live playback starts as soon) on 8 threads, and the segments are spliced back into one valid MP3:
  - LAME's bit reservoir lets a frame's data start up to 511 bytes back, in the frame before. A segment starts 4 frames early on the 1152-sample grid. Where it meets the next one, the splice picks the frame where the earlier segment's reservoir has room for the later one's, with matching block types. The tail of the frame before is overwritten with the bytes the next frame borrows. When no frame in 24 fits, the two segments are merged and encoded again. LAME is deterministic for the same input, so the result is the same.
  - The spliced MP3 is within ±0.01 dB SNR of encoding it in one go. Around each seam it averages +0.1 to +0.3 dB, between −1.9 and +1.5 (`seams.json`). The encoder delay stays 1105 samples, and bytes still arrive in order for live playback.
  - 4 threads were slower than one LAME per stem, because the drums' segments queued behind the rest. 8 threads on 4 requested cores came within 0.08 s of 8 cores, since Modal lets a container burst.
  - **LAME `-q 7`** was 1.8× faster than q5 and scored 1–1.6 dB *higher* SNR, but it turns off noise shaping, which SNR doesn't see and ears do. q5 stays (`q7.json`).
- **Mel-Band RoFormer vocals** (`roformer.py`). Kimberley Jensen's vocal checkpoint (MIT, pinned by sha256), run by a port of ZFTurbo's MIT code, matches that code to 79 dB SDR in fp32 (`roformer-parity.json`). The hybrid takes the RoFormer's vocals, runs htdemucs on the mix without them for drums and bass, and makes other what's left, so the four stems still add up to the song. Both models stream block by block on one GPU.
  - Eager fp16 under autocast took 13.4 s for the song. A kernel profile showed elementwise work dominating, not matmuls:
    - autocast cast every weight on every call;
    - RMSNorm promoted whole activations to fp32;
    - the rotary embedding made eight passes in fp32.
  - With the weights cast to fp16 once, RMSNorm doing only its norm in fp32, and the rotary as one complex multiply, it took 8.2 s at 50% overlap (63.8 dB SDR against fp32).
  - Overlap 10% instead of 50% cost 0.04 dB of vocal SDR and brought it to 4.2 s.
  - A silent band (above an MP3's 16 kHz cutoff) has a norm whose reciprocal fp16 can't hold, so the band split takes the STFT in fp32.
  - It passed the gate set for making it the default: at most 5 s more end to end and first audio within 1.5 s of before. It came in at +3.4 s against the baseline (+4.1 s against parallel encoding alone), with first bytes +0.66 s (`roformer-speed-half*.json`). stemplayer ships it as an opt-in "Cleaner vocals" checkbox all the same, so the default stays htdemucs alone, at the default's speed and with its cached songs.
- **`torch.compile` with Inductor's mega-cache in a Volume** (`bench/compile_cache.py`) took a warm job from 2.86 to 2.01 s, and the RoFormer from 13.4 to 6.1 s. But a cold container spent 67–138 s in its first call even with every FX graph found in the cache: Inductor still benchmarks its autotuned kernels at runtime (2083 GPU benchmarks; `compile-cold-*.json`). Not shipped. AOTInductor, which compiles ahead of time to a shared library, is the next thing to try.
- **Resampling with soxr.** `decode` reads at a file's own rate and resamples with soxr HQ, where ffmpeg's `-ar` used swresample's defaults. `decode_blocks` now streams 48 kHz, mono and any other rate through `soxr.ResampleStream`, bit-identical to resampling whole, instead of falling back to decoding everything first.
- **Decoding a file as it arrives** (`GrowingFile`). A file object whose reads block until the bytes are written, for separating while a song uploads or downloads. libsndfile seeks to the end on opening, and for MP3 reads the last 128 bytes for an ID3v1 tag, so it takes the size and those bytes up front when known. libsndfile swallows errors raised in its read callback as end of file, so a failed upload is flagged and raised from `decode_blocks`.

GPU spend for this pass: about $4 of A10 time on Modal, a third of it the `torch.compile` build and cold starts.

### Fifth pass follow-up: the full job and a second set

The December changes were already in both repos. [Raw runs, provenance,
bleed, listening and reproduction](results/audit/README.md). No new
production default. The comparison below changes both GPU and model.

| target | A10 default | H100 Cleaner vocals | goal |
|---|---:|---:|---:|
| median SDR, 12 full MUSDB18-HQ songs | 8.44 | 9.76 (+1.21 paired) | +1.50 paired |
| vocals | 9.48 | 12.89 (+3.33 paired) | +2.00 paired |
| R2 to R2, 245 s song | 3.84 s | 2.99 s | <2 s, <4 s if heavier |
| warm Chromium to sound | 2.17 s | 1.98 s | <1 s |
| warm Chromium to ready | 5.73 s | 5.06 s | <3 s |
| spaced cold starts | 3.66 s | 7.78 s | <3 s |
| first after deploy | 18.32 s | insufficient runs | <3 s |
| warm job plus a minute idle | 2.64¢ | 9.48¢ | ≤2.64¢ |

- The old 8.54 dB reproduces with whole-song inference. The deployed
  streaming path scores 8.44. Pairing uses that same stream on each song.
- SubRoformer reached 10.57 dB (+2.13 paired), vocals 13.28 (+3.73).
  On ten AlbumDB songs, +1.88 and +4.08 respectively. Its drum bleed
  into vocals worsened there. It took 33.59 s on A10 before encoding.
  Training overlap remains uncertain and the weights lack clear terms.
  Research only.
- The fine-tuned hybrid reached 10.02 dB but only +1.40 paired and buffered
  the whole song. AOTInductor took 13.72 s to load once. Overlapping GET
  and decoding with a shorter first batch brought first bytes across all
  stems from 0.56 to 0.29 s in isolation. No browser gain claimed for it.
- H100 met the heavier model's job ceiling at too high an idle cost.
  Its first browser data alone took 1.75 s. Measure dispatch and the relay
  before spending more on faster inference.

## Sixth pass (2026-12-13)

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

- Cleaner improves every stem on both sets. It misses +2.5 overall by
  0.51 and 0.67 dB and +4 vocals by 0.52 on MUSDB. AlbumDB vocals clear
  it by 0.02, about the noise floor. Unfiltered Sub increased bleed on
  one pair on MUSDB and three on AlbumDB. Filtering removed those median
  regressions without a clear SDR penalty.
- The filtered three-model blend (soft) beats the audit Sub on overall
  SDR on both sets. It misses vocals on MUSDB by 0.11 dB and overall
  on AlbumDB by 0.22. Even the two-model SCNet/Sub blend took 8.14 s
  concurrently on H100 before encoding and increased bleed. SCNet and
  BS lost bass on AlbumDB, MDX regressed overall, and neither FT nor
  ViperX matched the existing hybrid's vocal gain.
- Going from 50% to 25% to 10% brought A10 separation from 33.59 to
  22.20 to 18.43 s with the changed batching and windowing. At 10%,
  A10, L40S and H100 cost 1.53, 2.28 and 3.61¢ for separation plus
  20 idle seconds. Only H100 left room for encoding and storage inside
  10 s. Keep fp16 eager attention. CUDA graph capture moved separation
  plus encode from 6.105 to 5.918 s with filtering. FP8 took 6.36 s against 5.58 s
  for fp16 in the concurrency harness. No further compiler build or
  training ran.

**Next** measure the dispatch and upload tails and prioritize the
window at a seek. The [student plan](docs/sixth-student.md) budgets
$116.61. It targets lower inference cost with no promise of reaching
the quality bar.

**Modal spend** was $7.00 by the conservative runtime meter,
including AlbumDB preparation and $1.14 of the $1.86 rerun reserve.
The latter includes two failed setup attempts. The lagging billing
snapshot showed $4.63. Even with the additional $1 contingency this
stays below the $10 stop. All staging apps stopped.
[Methods, listening notes and raw files](results/sixth/README.md)
and [checkpoint manifest](bench/checkpoints.json).

## How it works

`model.py` splits `HTDemucs.forward` into `pre` (STFT and normalization, float32), `Core` (both encoders, the cross-transformer, both decoders) and `post` (mask and iSTFT, float32). Only `Core` changes per backend: eager, autocast, `torch.compile`, or an ONNX Runtime session bound zero-copy to torch's buffers. `engine.py` plans the chunks so the last one ends flush with the song, stacks them, runs them `batch_size` at a time, and cross-fades them back with demucs's triangular window, streaming finished stretches to a sink. `separate_stream` does the same for a song still being decoded. `audio.py` decodes with libsndfile or ffmpeg, mapping channels as demucs does and resampling with soxr, and encodes with lameenc, in parallel segments spliced at the bit reservoir (`ParallelMP3`). `roformer.py` is the Mel-Band RoFormer and `Hybrid`, which has the same interface as `Separator`.

Tests (`uv run pytest`) check the split forward against `HTDemucs.forward`, batched output against `apply_model`, edge cases (silence, one sample, mono, cancelling channels, padded batches), the ONNX backend, spliced MP3s (a valid bit reservoir at every seam, the encoder delay, forced merges), decoding a growing file, and the RoFormer's streaming on a small random network.

## Benchmarks

Everything runs on Modal (`uv run modal ...`, from `bench/`), against a Volume holding the test sets:

| | |
|---|---|
| `testset.py` | MUSDB18 7 s clips joined into one 245 s song with exact stems (timing; not for quality comparisons under ~0.2 dB, as its splices exaggerate chunk-grid effects) |
| `fulltracks.py` | 12 full MUSDB18-HQ test songs, fetched with HTTP range requests rather than the 23 GB zip |
| `gpu.py` | the config sweep per GPU, and end-to-end runs (`--sweep full`, `--sweep e2e`) |
| `quality.py` | SDR against production demucs on full songs |
| `encode.py` | MP3 encoders and LAME presets |
| `coldstart.py` | cold start with no snapshot, a CPU memory snapshot, and a GPU memory snapshot |
| `onnx_gpu.py` | ONNX Runtime CUDA and TensorRT providers |
| `job.py` | the job as stemplayer runs it: decode, separate, encode, with encoder and CPU variants |
| `seams.py` | spliced MP3 segments against one encode, SNR whole and at the seams (runs locally) |
| `compile_cache.py` | `torch.compile` mega-cache: build it into a Volume, then cold-start from it |
| `roformer.py` | the RoFormer: parity with ZFTurbo's code (`reference/`), speed, the hybrid's SDR, kernel profiles |
| `browser/` | Playwright splits through a deployed stemplayer: conditions (`matrix.sh`, `run.mjs`), live playback (`live.mjs`), YouTube refusals by region (`region_probe.py`). Run from the Mac, not Modal |

## Using it from stemplayer

The repo is private, so stemplayer vendors the runtime modules: `scripts/vendor.sh ../stemplayer/modal/stemsep`.
