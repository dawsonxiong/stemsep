# Making Stem Player fast

October 2026. A split used to take about a minute from pressing Split to hearing the stems. It now takes 6–9 s, and with live playback the song starts in about 1.5 s. The work covered [stemplayer](https://github.com/dawsonxiong/stemplayer), the app, and [stemsep](https://github.com/dawsonxiong/stemsep), the faster Demucs runner it uses.

## Results

Times are medians from Split until all four stems play in the browser, measured from Toronto.

| | Before | After |
|---|--:|--:|
| Warm split, 4 min MP3 | 60.6 s | 7.6 s |
| Cold split | 59.9 s | 9.3 s |
| First sound, with live playback | – | 1.5 s |
| YouTube link that YouTube refused | 47.6–60.8 s | 9.4–21.1 s |
| GPU job alone | 18.4 s | 5–6 s |
| Cost per song | 0.54¢ | ~0.15–0.30¢ |

Quality is unchanged: within 0.02 dB SDR of demucs on 12 MUSDB18-HQ songs.

## What changed

Most of the old minute was stale job status. Workers KV cached the job record for up to 60 s per location, so the browser kept seeing a finished job as pending. Records moved to R2 and `/api/status` long-polls them, so "ready" arrives ~0.25 s after the job ends.

Separation itself got faster. stemsep runs the same `htdemucs` weights in fp16, 8 chunks per pass with 10% overlap, and encodes the MP3s as stems come off the GPU. Separation alone went from 5.47 s to 1.88 s on an A10.

There's also less waiting before separation starts. The GPU is pinned to the US (Modal had put it in Frankfurt). The page wakes Modal on load, picking a song warms a GPU, and the upload starts when you pick the song instead of at Split. Each deploy warms the memory snapshots.

For live playback, the GPU job streams each stem's MP3 frames over a WebSocket to a Durable Object, which relays them to the browser. An AudioWorklet plays all four stems in step while separation is still running, then hands over to the finished files without a gap.

Link downloads moved to Google Cloud, since YouTube refuses many cloud IPs. When one region is refused, stand-ins in three other regions race for the download. A residential proxy and the paid Apify actor come after that. The proxy is out of data for now and skips itself in ~2 s.

## December 2026: cleaner vocals for a few seconds

Ticking "Cleaner vocals" before Split spends a few of those saved seconds on quality. The vocals then come from a Mel-Band RoFormer (Kimberley Jensen's MIT checkpoint), and htdemucs separates drums and bass from what's left. The box is unticked by default, which runs htdemucs alone as before. On 12 MUSDB18-HQ songs, the vocals' median SDR went from 9.5 to 12.9 dB, and other from 6.4 to 7.2. Drums and bass gained a little too, since htdemucs no longer has to pull the vocals out first.

Three changes win some of the time back. Running the RoFormer in fp16 without autocast cut it from 13.4 s to 8.2 s. Dropping overlap from 50% to 10% brought it to 4.2 s, for 0.04 dB. Encoding the MP3s in parallel segments, spliced at LAME's bit reservoir, cut the encoding tail from 1.1 s to 0.2–0.3 s.

In that mode the job for a 4-minute song takes 7.0 s instead of 3.5 s, and the first live audio comes 0.66 s later. The default mode also got the parallel encoding and soxr, and its job dropped to 2.9 s. Details are in stemsep's README under "Fifth pass".

## Tried and dropped

`torch.compile` (in December with Inductor's cache in a Volume as well: 0.85 s off a warm job, but over a minute of autotuning in every cold container), LAME `-q 7` (faster and higher SNR, but no noise shaping), ONNX/TensorRT, GPU memory snapshots, T4s (17.5 s cold starts), VBR and custom LAME builds, multipart stem uploads, a Media Source Extensions player (silent on iPhone), chunked POSTs to the relay (Cloudflare buffers the body), and retrying refused downloads in the same region.

## What's left

- Compiling the models ahead of time with AOTInductor could keep `torch.compile`'s speed (the RoFormer at 6.1 s rather than 13.4 s under autocast) without the cold-start autotuning.
- On slow uplinks the upload is now the biggest wait: 15 s on 25/5 Mbps and 30 s on poor mobile. Once it's in, the rest takes ~6.5 s. Two possible fixes are separating while the file uploads and shrinking WAV and FLAC in the browser.
- On loud songs, a stem that clips early stops streaming, so the song plays from the files instead. Phase 5 of the live playback plan fixes this.

Full details, measurements and gotchas are in stemplayer's [`docs/handoff.md`](https://github.com/dawsonxiong/stemplayer/blob/main/docs/handoff.md). Benchmarks and raw results are in stemsep's [README](https://github.com/dawsonxiong/stemsep#readme) and [`results/`](https://github.com/dawsonxiong/stemsep/tree/main/results).
