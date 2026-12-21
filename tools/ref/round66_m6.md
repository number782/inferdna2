### 2.70 Round 66: qwen35moe chunked layer-major batched prefill (read speedup)

**Problem.** Same-window prompt read on qwen35moe was 3995 ms (13.5 t/s)
token-by-token vs llama.cpp b13413 1477-1484 ms (36.4-36.6 t/s): **-66%**.
Per-position profiling showed why: 54 tokens x 40 layers each paid a full
attention/GDN submit (26.9 ms/token of attention+router) plus MoE FFN
(~13-24 ms/token) and expert staging (1.45 s across 3613 misses).

**What landed** (`qwen35moe.rs`, vulkan lib, CLI help):
- **`MoeBatch`** (16 rows): `bx` residual / `bxn` post-norm rows, batched
  projection/state buffers, router `[16][256]` + host mapping, descriptor sets
  for the existing Q6_K/Q5_K/Q4_K/F32 GEMMs and q35_* shaders with `count=m`.
- **Layer-major chunked prefill** (`forward_batch_chunk`, chunks of 16):
  per layer (a) one submit runs batched attention/GDN + post-norm + router
  GEMM + **batched shared expert** (gate/up/down GEMMs + SiLU + per-row
  `q35_shexp_add`) for all m tokens; (b) router logits for all m tokens are
  read at once, top-k computed per token; (c) routed MoE (gate/up IQ2_S,
  down IQ3_XXS/IQ4_XS, reduce) runs per token with **per-row descriptor sets**
  (`MoeRowSets` binding `bx[t]`/`bxn[t]` at byte offsets - no row copies) and
  **double-buffered expert staging**: token t's command is submitted async
  (`Vulkan::submit_async`), token t+1 is staged into the other staging buffer
  while the GPU runs token t, then `wait_fence`. Expert order per layer is
  identical to token-by-token, so LRU contents/miss counts are identical.
- **Parallel staging** (`fill_staging`): misses >= 3 copy the three segments
  per expert on 4 threads (cold chunk-0 mmap->staging), and the staging
  buffers prefer `HOST_CACHED` coherent memory.
- **`prefill` / `prefill_with_snapshots`**: batch path when `!mtp_active` and
  prompt > 1 token; chunks end exactly at snapshot points and snapshots are
  taken there (pos 16/32/48 verified); falls back to token path when MTP is
  active (`--spec mtp`, pending/catch-up) and for 1-token prompts.
  `INF_Q35MOE_BATCH=0` restores token-by-token; descriptor pool raised to
  1024 sets / 4096 storage descriptors for the per-row sets.

**Measurements** (Cyber-Tiel 35B-A3B MTP IQ3_XXS, default ctx, p2 54-token
prompt, greedy, max-new 16, same window, fresh process):
- Read/prompt: batch **2857.7 / 2925.7 / 2877.6 ms** (18.9 / 18.5 / 18.8 t/s)
  vs token **3994.6 / 3995.3 ms** (13.5 t/s) -> **1.38x read speedup, -27.8%
  prompt latency**; chunk profile: 16-tok chunks 1060 / 745 / 755 ms, tail 6
  tokens 321 ms (attn+shared ~285-300 ms per 16-token chunk, stage 624/293/
  283 ms, routed-MoE loop 681/425/426 ms).
- Write/decode unchanged: batch 942.5-946.3 ms / 16 tok (16.9-17.0 t/s,
  58.9-59.1 ms/step) vs token 943.2-950.0 ms (16.8-17.0 t/s, 59.0-59.4).
- vs llama.cpp b13413 same window (read 1477-1484 ms = 36.4-36.6 t/s; write
  169.8 ms/tok = 5.89 t/s): read gap **-66% -> -49%** (still ~1.96x slower);
  write **+187%** (2.87x faster), unchanged.
- Long 162-token prompt: batch 6891.3 ms (23.5 t/s) vs token 9480.7 ms
  (17.1 t/s) = 1.38x; ids exact.
- Correctness: p2 16-gen ids exact `[561,3841,13477,37550,33075,888,279,
  15217,5388,1345,279,6797,7062,13569,4661,279]`; 5-token 8-gen ids exact;
  MTP k4 8-gen ids exact (10 drafted/7 accepted) and p2 MTP k4 16-gen ids
  exact (14/14, token path fallback). Dense `--spec off` ids unchanged;
  `inferdna2 q4 <shard1>` exit 0 (912/912 roles); `cargo test --workspace`
  passes: engine 22, gguf 7, model 1, serve 4, tokenizer 1.

**Honest limits / next.** Read is still ~2x slower than llama: remaining time
is routed MoE ~0.66 ms/layer/token (~1.4 s total; per-token IQ kernels) and
cold chunk-0 host staging ~0.6 s (3.6k unique expert loads, mmap->staging
~2.5 GiB/s). Closing the gap needs grouped/batched routed-MoE IQ kernels
(one launch per layer/chunk over tokens x experts, or a host-preload arena),
faster staging, and batch prefill for MTP-active rails (currently token path
when `--spec mtp`). Write lead is unchanged.

'''
