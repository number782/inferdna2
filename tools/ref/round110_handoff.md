# Round 110 handoff — GQA-shared long-context attention (validated, not enabled) + sparse >2051 end-to-end

Third item of the approved 1→5 sequence; follow-up to round 109
(`round109_handoff.md`, `4390b0b`).

## What changed
- `shaders/qsa_attend_gqa.comp`: one workgroup per KV head (grid x = 2), 8
  wave32 subgroups per WG (`Some(32)` required subgroup size → `gl_SubgroupID`
  0..7, one query head each), q8_0 history. Each cell is decoded cooperatively
  into shared `s_k[256]`/`s_v[256]` (256 threads decode one dim each), then
  all 8 heads compute their q·K dot (8 dims/lane + `subgroupAdd`), online
  softmax (same formulation as `attn_decode.comp`, no score table) and V
  accumulation from shared V. 2 barriers/cell; K/V loaded 2× total instead of
  16× for the per-head kernel.
- `inferdna2-kernels`: `qsa_attend_gqa` (5 bindings, 16 B push, local 256,
  forced subgroup size 32).
- `qwen4_gpu.rs`: `gqa_set` in `QsaGpu`, `qsa_use_gqa(n_cells)`; default
  **off** (16-WG kernel), `INF_QWEN4_QSA_GQA=1` forces GQA, `=auto` enables
  from `QSA_GQA_MIN_CELLS=512`. GQA is used only with q8 (`fmt==0`).
- `qsa_gpu_bench`: cross-checks the two kernels at dense n=100/300/600, sparse
  2100 (q8-rounded history), dense 8 tokens vs CPU, and times both.

## Validation (GQA kernel matches; slower on this GPU)
- Kernel-vs-kernel max diff: dense n=100 1.0e-7, n=300 1.8e-7, n=600 3.7e-7;
  sparse 2100: GQA 8.4e-7 vs CPU (16-WG 6.4e-7); dense 8 tokens vs CPU both
  9.68e-4 (q8 storage); sel sets equal. Short forced GQA (`=1`) reproduces
  16-WG logits exactly (17.572979 / 16.172733 / 16.088610).
- Timing (host-visible bench, prep+select+attend): at n_sel 201/1001/2041,
  16-WG 352/1224/2331 µs vs GQA 397/1430/2816 µs; at n=51 212 vs 206 µs
  (noise). Production decode at 603 tokens: 16-WG 35.1 ms vs GQA 35.8 ms;
  at 2058 tokens: 16-WG 35.5 ms vs GQA 39.8 ms. → **GQA-shared is slower**
  on RX 6600M: 2 WGs use 2 CUs and serialize on 2 barriers/cell, while
  16-WG's q8 K/V traffic (~188 MB/token at top-k across 10 layers) is
  already served by L1/L2/Infinity cache; attention is latency-bound, not
  K/V-bandwidth-bound. Kept as an env-opt-in experiment; default stays 16-WG.

## Sparse >2051 end-to-end validation (2058-token prompt, ctx 4096)
Prompt = 2058 token ids (repeated "The capital of France is Paris. The
capital of Germany is Berlin."); runs exercise select's sparse path (top-512
pools + tail cells + sentinel) from position 2052 on.

| Run | prefill | decode/step | logits (first gen) | ids |
|---|---|---|---|---|
| host QSA f32 (`INF_QWEN4_HOST_QSA=1`, cache 90) | 127.3 s | 96.5 ms | 23.273930 / 16.921879 / 14.006200 | `[561,6511,314,9338,369,11751,13,561]` |
| GPU q8 16-WG (default, auto) | 60.5 s | **35.5 ms** | 23.651573 / 17.039284 / 14.279766 | same |
| GPU q8 GQA (`=1`) | 64.9 s | 39.8 ms | 23.693226 / 17.195621 / 14.662106 | same |
| GPU f16 16-WG (`INF_QWEN4_QSA_KV=f16`) | 62.6 s | 37.4 ms | 23.333849 / 17.255909 / 14.505426 | same |

- Sparse path is functionally correct: greedy ids identical across host f32,
  GPU q8, GPU f16 and GQA over 8 generated tokens after 2058 prefill.
- Long-prefix logit sensitivity: over a 2058-token recurrent prefill (GDN
  state + QSA history + MoE routing), tiny attention/kernel/quantization
  differences amplify to ~0.1-0.5 in raw logits: q8 vs host f32 up to 0.38,
  f16 up to 0.50, GQA vs 16-WG up to 0.38 (MoE top-8 near-ties / recurrence).
  Greedy ids stay identical on this prompt; long-context near-tie prompts
  should be checked with `INF_QWEN4_QSA_KV=f16` or host fallback.
- Long-context GPU decode is 2.7× faster than host QSA (35.5 vs 96.5 ms/step)
  and prefill 2.1× faster (60.5 vs 127.3 s); ctx 4096 q8 state 50 MiB, f16
  85 MiB, cache 90 slots (both fit).

## Tests
`cargo test --release --workspace`: engine 45 passed + 13 ignored, gguf 7,
model 1, serve 6, tokenizer 2. Bench q8/f16/GQA all validated.

## Next
- Round 111: Qwen4 prompt-prefix reuse for chat/serve (state snapshots),
  removing the `reuse = 0` special case; then femto-mini phase 1.
