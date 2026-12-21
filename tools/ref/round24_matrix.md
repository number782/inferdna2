### 3.5 Round 24 bench matrix (same window; 3 runs; ctx 4096, kv f16, greedy, max-new 64)

Method: `inf bench <model> --prompt <p2> --prompt <p8> --max-new 64 --runs 3
--ctx 4096 --kv f16`; prompts are `tools\ref\bench_p2.txt` (55/56 tokens) and
`bench_p8.txt` (217/218 tokens). `inf bench` resets KV/pos per run but keeps the
MoE expert cache, so run 0 is cold and runs 1-2 are warm; medians below use the
warm runs (or the median of all three where stable). `MB/tok` in the table is
total upload bytes / generated tokens (includes prompt bytes); see the `[moe]`
summary for bytes per processed token.

**Qwen3-30B-A3B-IQ3_XXS** (ctx4096 f16, profile auto-loaded, 54 slots/layer):

| prompt | run | prefill ms (t/s) | gen t/s | ms/tok | hit% | table MB/tok |
|---|---|---|---|---|---|---|
| p2 (55 tok) | 0 | 781.5 (70.4) | 29.20 | 34.2 | 86.2 | 66.4 |
| p2 | 1 | 750.3 (73.3) | 30.20 | 33.1 | 91.9 | 51.5 |
| p2 | 2 | 762.6 (72.1) | 30.35 | 33.0 | 91.9 | 51.4 |
| p2 median (warm) | | **750.3 (73.3)** | **30.27** | **33.1** | 91.9 | 51.5 |
| p8 (217 tok) | 0 | 1329.7 (163.2) | 30.37 | 32.9 | 94.7 | 51.1 |
| p8 | 1 | 1323.9 (163.9) | 30.93 | 32.3 | 94.9 | 51.6 |
| p8 | 2 | 1321.0 (164.3) | 30.18 | 33.1 | 94.8 | 51.2 |
| p8 median | | **1323.9 (163.9)** | **30.37** | **32.9** | 94.8 | 51.2 |

Overall `[moe]`: hit 93.4 %, uploaded 20,676 MB, 15.8 ms/tok (gpu 15.3) over
1,194 processed tokens. Caveat: per-token latency is roughly flat between 55-
and 217-token prompts, while prefill throughput rises 2.2x; run 0's lower hit
rate comes from the cold expert cache, not from prompt length.

**ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS** (ctx4096 f16, **no profile** at
`S:\qwen4`, 34 slots/layer, expert 5.21 MiB):

| prompt | run | prefill ms (t/s) | gen t/s | ms/tok | hit% | table MB/tok |
|---|---|---|---|---|---|---|
| p2 (56 tok) | 0 | 1608.4 (34.8) | 17.25 | 58.0 | 40.1 | 286.5 |
| p2 | 1 | 1076.5 (52.0) | 18.04 | 55.4 | 65.4 | 216.6 |
| p2 | 2 | 1056.7 (53.0) | 17.91 | 55.8 | 66.7 | 216.4 |
| p2 median (warm) | | **1076.5 (52.0)** | **17.98** | **55.6** | 66.1 | 216.5 |
| p8 (218 tok) | 0 | 1636.9 (133.2) | 16.80 | 59.5 | 58.4 | 254.5 |
| p8 | 1 | 1623.7 (134.3) | 16.80 | 59.5 | 66.2 | 255.4 |
| p8 | 2 | 1624.2 (134.2) | 16.83 | 59.4 | 66.2 | 255.4 |
| p8 median | | **1624.2 (134.2)** | **16.80** | **59.5** | 66.2 | 255.4 |

Overall `[moe]`: hit 61.7 %, uploaded 95,030 MB, 79.2 MB per processed token
(25.6 ms/tok, gpu 25.1) over 1,200 processed tokens. ERNIE is strongly
upload-bound here (~216-255 MB per generated token including prefill; ~6 ms/tok
per 40 MB/tok at 6.9 GB/s), which is why CPU-share is more promising for
large-expert / no-profile ERNIE than for the profiled 30B IQ3_XXS run; it also
explains why the ERNIE prompt-lookup run (which adds grouped m=4 verification)
is much slower than baseline.

**Qwen3-30B-A3B-Q4_K_M:** bench failed in the current window during slot
auto-fit (40 -> 39 slots/layer, then `vkAllocateMemory` failed for an 11,408-byte
host-visible allocation; same for f16 and q8 KV). Prior-window reference:
p2 64-gen 16.9 t/s (59.3 ms/tok), p2 prompt 952 ms. Not re-measured; flag as an
auto-fit/VRAM-window caveat and retry in a clean window.

