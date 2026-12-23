# Round 99 handoff — SWA ring wrap live-verified (>2048 tokens) + incremental KV sync for long-context speculation

Follow-up to round 98 (`tools/ref/round98_handoff.md`, commit `a52e4d2`).
Hardware still the RX 6600M; RX 6600 XT swap planned, goal is that the swap
needs **no software changes** (see §4).

## 1. What landed

- **SWA ring wrap validated end-to-end** at a ~2160-token prompt (p2 x40,
  `--ctx 4096`), the first live run past `cache_len = 2048`:
  - Hybrid default (31 + GPU head): prompt **136.4 s** (15.8 tok/s); steps
    pos 2161/2162/2163 = **332.8 / 277.7 / 283.1 ms** (first includes full ring
    KV sync ~53 ms), qkv 60.3-61.6, attn 34.2-35.0, ffn 170-178, head 11.5-12.7;
    ids `[200007,200022,140680,328]`.
  - CPU-only (`--ngl 0`): prompt **155.1 s** (13.9 tok/s); steps
    **464.2 / 457.5 / 461.9 ms** (avg 461.6); same ids. Hybrid = **1.62x**
    steady (280 vs 460), 1.14x prompt.
  - Ring geometry exercised: pos 2161, `start = 2161+1-2048 = 114`,
    `s0 = 114`; `upload_kv_all` staged tokens 114..2160 as destination ranges
    `[114, 2048)` + `[0, 113)` (2047 = cache_len-1 rows); `muse_qkprep` wrote
    slot `2161 % 2048 = 113`; `muse_attn` scanned slots `114..=2161`.
  - New 2k+ context cost vs 973 tokens: **+12 ms GPU attention** (qkv 60.6 vs
    48.5) and **+15 ms CPU-layer host attention** (attn 34.5 vs 19.8; the 21
    CPU layers scan 2048 tokens/head with parallel heads).
- **Incremental KV sync** (`upload_kv_all(kc, vc, from, pos)`):
  - SWA effective start = `max(from, pos+1-cache_len)`; tokens staged in token
    order, copy runs split at ring wraps (<=2 ranges); full layers copy
    `[from, pos)`; no-op when `from >= pos`.
  - `sync_gpu_kv(pos)` passes `from = gpu_kv_pos` when it is a valid position
    `<= pos` (speculative verify: only accepted draft rows are missing), else
    `0` (prefill from scratch, threshold crossing, snapshot restore;
    `gpu_kv_pos == usize::MAX` marks stale). Normal decode: `from == pos`, no
    upload.
  - Ring prompt-lookup (`--ctx 4096`, 2160-token prompt, `--spec prompt
    --spec-k 4 --max-new 12`): prompt 135.9 s; decode 4512.9 ms (376.1
    ms/token); drafted 5 / accepted 1 (20%); ids
    `[200007,200022,140680,328,76976,200023,954,7202,27756,92637,67072,1278]`
    (first 4 = plain ring run; greedy exact). First decode step pos=2161
    **327.9 ms** (full 2161-token sync); every later decode step **271.8-289.5
    ms** (delta sync only, no full re-upload). At 20% acceptance long-ctx
    prompt-lookup is slower than plain decode because verify is still CPU.

## 2. Verification

- Ring ids hybrid = CPU (`[200007,200022,140680,328]`); ring lookup greedy ids
  exact.
- Re-ran `r98b_verify.py all` with the new binary (slightly different window):
  short16 default 241.4 ms/step (CPU 412.1), 24-gen 236.9, p2 240.6, all ids
  exact; prompt-lookup 14/14 (3085 ms); DFlash k14 14/14 (2165 ms).
- `cargo test --release --workspace` green: engine **45 passed + 9 ignored**,
  gguf 7, model 1, serve 6, tokenizer 2.
- Qwen4 untouched: round 99 changes only `muse_cpu.rs`/`muse_gpu.rs`
  (Muse-only KV sync); no shader/shared-kernel changes. Round-98 Qwen4
  re-verification stands (ids `[11751,13,561,6511,314,9338,369,11751]`,
  logits 17.591295/16.203796/16.121712).

## 3. Research report added

- `tools/ref/r99_research_ds4.md` — `antirez/ds4` = **DwarfStar** (MIT,
  C/ObjC/CUDA/HIP/Metal, ~11k lines; 90k-line `ds4.c` monolith, no releases,
  AI-heavy, beta). It targets curated model GGUFs (DeepSeek V4/V4.1, GLM
  5.2/5.3, Qwen3.8 Flash Next, **Qwen4-35B-A3B**, Mistral 5), not general
  GGUF; Qwen4 Q4 = 23.56 GiB weights + 38.15 GiB BF16 ngram table (61.7 GiB).
  **Cannot run on 6600M/8 GB/Windows**: no Vulkan/Windows backend, no IQ3_XXS,
  CPU spill aborts, CPU backend reference-only. Transferable ideas (mostly for
  Qwen4/MTP, not Muse): MTP predictor **cache-only prefill** from trunk hidden
  states (skip predictor attention-out/MoE/head), 32 KiB/row tail retention,
  2/3-row chained verify, in-kernel state snapshots (GDN/conv/PLE/KV) instead
  of replay, 98,304-token draft-head shortlist + GPU argmax, DSpark acceptance
  scheduler (probe 4 cycles, bypass if <4 accepted/cycle), QSA block selection
  + radix top-k, GDN register-resident scan, PLE sorted 16-reader pread +
  next-chunk prefetch, Q4_K header/word register reuse, measurement methodology
  (incremental-frontier bench/snapshot restore, ABBA/BAAB + A/A + bootstrap
  CI, 1 GiB bandwidth probe/roofline). Full report has source paths/line refs.

## 4. Swap readiness (RX 6600 XT, no software changes)

- `Vulkan::new` already scores `name.contains("6600")` + discrete + AMD → the
  6600 XT is selected automatically (`6600M`, `6600`, `6600 XT` all +20).
- Layer/head fit reads `VK_EXT_memory_budget` at open; same 8 GiB on the XT,
  so default 31 + GPU head and `--ngl 40` (38 + CPU head at ctx 2048) remain.
- No code constant depends on the 6600M; kernels are generic gfx1032 Vulkan
  compute shaders (subgroup size chosen at runtime; 32-lane workgroups).
- **Expected automatic uplift**: GPU read ceiling 105-112 GB/s on this 6600M
  vs **~200-218 GB/s** on a desktop RX 6600 (llm.asm) → the ~70 ms GPU portion
  of a 239 ms short step drops to ~35-45 ms → **~205-215 ms/step short**,
  long-context ~240 ms; CPU 21 layers (~165 ms; CPU-only 409 vs llama CPU 380)
  then become the bottleneck and the next tuning target. `--ngl 40` (~8%
  faster here) should behave similarly.
- Deferred until the ceiling moves: IQ3_XXS SoA repack + 4 rows/wave/256-thread
  WG + fused gate+up+SwiGLU; Q5_K head 4-row (target ~5 ms); split-head
  `muse_attn` for ctx 2k+; consider a startup bandwidth probe to pick layout
  variants if the two cards differ in ALU/bandwidth balance.

## 5. Next levers

1. **CPU layers / dispatch**: short hybrid ~239 ms = ~165 ms CPU 21 layers +
   ~70 ms GPU; CPU-only 409 vs llama CPU-only 380. Dispatch ~28 µs x 168
   (hybrid) / 416 (CPU-only) = 4.7 / 11.6 ms → spin-barrier pool or fewer
   dispatches; GEMV already near ~25-27 GB/s.
2. **Long-context verify on GPU** (or at least faster CPU verify): ring
   prompt-lookup at 20% acceptance is 376 vs ~280 ms/token; GPU spec verify/MTP
   is the main missing feature for Muse. Ring + delta sync are now in place
   for it.
3. **GPU attention split at ctx 2k+**: currently +12 ms at 2160 and grows with
   full layers; split heads/K across WGs.
4. **After RX 6600 XT swap**: rerun `muse_gemv_bench`, `r98b_verify.py` all,
   `r98b_long.py` (1k), ring test at 2160, and `muse_gemv_bench` sustained; if
   IQ3_XXS stays below Q4_K/Q5_K GB/s on the new card, implement the llm.asm
   SoA/4-row/256-WG layout then (now measurable).
5. **Qwen4**: DLD top-5/6, FR-Spec 65k draft vocab, BF16 ngram table, and
   DwarfStar's MTP/verify ideas; test local llama `-cmoe --moe-cache-mib 4300
   --moe-cache-cpu-share 0` first.
