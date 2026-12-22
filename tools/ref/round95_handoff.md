# Round 95 handoff — Muse-Glimmer layer offload (Vulkan projections/FFN/head + AVX2 remaining layers)

Goal `goal-25cd71b8-f61c-47b7-8ffb-72f435ead5d8` ("Muse-Glimmer layer offload"),
round 1 used. User asked for layer offload after the BigMoeOnEdge/Unsloth
comparison; implemented and verified. HEAD before this round: `b3b23ac`.

## 1. What landed

- **New `crates/inferdna2-engine/src/muse_gpu.rs`**: Vulkan offload of the first
  `ngl` Muse decoder layers' projections + FFN (and optional 924 MiB Q5_K head):
  - per-layer packed VRAM weight buffer (185.8 MB: wq/wgate/wo IQ3_XXS, wk/wv
    Q4_K, ffn_gate/up/down IQ3_XXS, IQ tables appended once);
  - decode path per layer: host attn-norm -> GPU wq/wgate/wk/wv -> host
    qk-norm/rope/KV/attention/gate -> GPU wo -> host post-norm/residual ->
    GPU gate/up + `silu_mul` + down -> host post-norm/residual; persistent
    host mappings for the small I/O buffers;
  - GPU head: host final norm -> Q5_K GEMV -> host logit_scale/softcap.
- **`muse_cpu.rs`**: `new_with_ngl` / `MuseCpu::new` (env `INF_MUSE_NGL`);
  `forward_one` routes layers `0..ngl` through `forward_layer_gpu`; host
  attention, qk-norm, RoPE, f32 KV cache, snapshots, prefill (`forward_chunk_opts`)
  and speculative verify stay on CPU; `head_from_x` uses GPU head when present.
  Auto fallback: requested split -> same split with head on CPU -> `ngl-4`,
  `ngl-8`, ... down to 8; first attempt retried once after 350 ms for Windows
  VRAM reclaim; final fallback CPU-only with a message.
  Diagnostics: `INF_MUSE_GPU_PROF`, `INF_MUSE_GPU_DEBUG`, `INF_MUSE_GPU_HEAD=0`.
- **`shaders/gemv_iq.comp`**: IQ3_XXS lookup tables (ksigns 128 B + grid 1 KiB)
  cached in LDS per workgroup; IQ3_XXS GEMV ~50-59 -> ~107 GB/s effective on
  Muse FFN matrices (also re-verified Qwen4).
- **CLI/session plumbing**: `--ngl <n>` model flag (default auto = 31 when
  omitted; `--ngl 0` = CPU-only; `INF_MUSE_NGL` env also works), help text,
  `ModelConfigOpts.ngl: Option<u32>`, Muse session uses
  `MuseCpu::new_with_ngl`. `serve` accepts it through the shared model flags.
- `capabilities.rs`: Muse `offload.layer` card + updated `engine.forward` notes.
- Docs: `docs/MUSE_LAYER_OFFLOAD.md` (design/usage/limits), M6 §2.99, README,
  STRETCH, ARCHITECTURE ADR-32, ENGINE_FLOW, ORACLE note, REQUIREMENTS /
  IMPLEMENTATION_PLAN / m6_validation, QWEN4_BRINGUP_PLAN not changed (Qwen4
  only re-verified).

## 2. Measurements (RX 6600M, 2026-12-22 19:xx, same window)

llama.cpp b13171 Vulkan baseline on the same Muse GGUF:
- `-ngl 31 -c 2048 -t 8 -no-cnv --no-warmup GGML_VK_DISABLE_COOPMAT=1`:
  prompt 197-202 ms/tok, decode 200-216 ms/step (4.6-5.0 t/s), correct text.
- `-ngl 0` CPU: prompt 402-406 ms/tok, decode 387-396 ms/step.
- `-ngl 32/34/36/40`: 435-728 ms/step; `-c 4096`/`-fa on` worse.

inferdna2:
- CPU-only (`--ngl 0`): short 8-gen 450-460 ms/step; `bench` 490-547 ms/tok
  (1.9 t/s), prompt 1202-1579 ms for 6/14 tok.
- hybrid `--ngl 31` + GPU head (VRAM free, ~7.3 GiB): short 8-gen
  **251-257 ms/step**; `bench` **278-281 ms/tok** (3.6 t/s).
- hybrid `--ngl 36` + CPU head (auto fallback): short 8-gen **247 ms/step**.
- hybrid `--ngl 32` + GPU head, 24-gen: 277 ms/step vs CPU 433 ms/step (1.57x).
- VRAM busy with Chrome/Steam (~2.3 GiB dedicated): default auto falls back to
  **27 layers + CPU head**; `bench` 326-334 ms/tok (1.64x over CPU bench in the
  same window).
- Profile (`--ngl 31`, pos 6-12, VRAM free): per token ~276-300 ms; GPU+head
  ~86 ms (qkv ~13, attn/wo ~8, FFN ~55, head ~10), CPU 21 layers ~214 ms
  (qkv 28, attn 14, FFN 172). GPU FFN ~1.4-1.8 ms/layer; ~2.5 ms/layer all-in.
- Correctness: short ids exact across ngl 0/4/8/16/24/28/31/32/36 and CPU/GPU
  head `[13796,26,589,7963,323,26049,373,30827]`; 24-token greedy run exact
  24/24 vs CPU; p2 DFlash ids exact.
- Spec (verify stays CPU): prompt-lookup 15/15 accepted, 16-gen 2555 ms
  (159.7 ms/step effective); DFlash k14 p2 14/14 accepted, 16-gen 2375 ms vs
  CPU-only 2032 ms (verify CPU + taps; hybrid does not help verify).
- serve `/v1/completions` (`--ngl 31`): req1 3271 ms cold, req2 1994 ms warm,
  text correct.
- Qwen4: GPU oracle passed (ids `[11751,13,561,6511,314,9338,369,11751]`; cold
  run prompt 397 ms / 52.9 ms per step, in range). Workspace tests green
  (engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2).
- Artifacts: `tools/ref/r95_llama_muse_*.err` (llama baselines),
  `r96_*` (this round's runs: builds, sweeps, prof, bench, serve, spec, oracle,
  workspace).

## 3. Known gaps / next round candidates

1. Prompt prefill remains CPU (`forward_chunk_opts`); GPU prompt pass needs
   batched GEMM for IQ3_XXS/Q4_K/Q5_K + GPU attention/KV. Prompt is already
   comparable/faster than llama at short prompts, bigger win at long prompts.
2. Attention/KV on host: ~0.3-0.6 ms/layer host work + q/k/v/attn transfers;
   GPU attention + VRAM KV would remove it and help long contexts (state sync
   with prefill/snapshots needed).
3. DFlash/prompt-lookup verify CPU-only: DFlash p2 slower than CPU-only under
   hybrid (2.38 vs 2.03 s); GPU verify (same batched forward) would fix it and
   is the stepping stone to MTP/prompt batching.
4. IQ3_XXS kernel ~107 GB/s after LDS; llama's 2-rows/wave + 16-thread layout
   is still faster. Fusing qkv/FFN launches also saves per-layer overhead.
5. Auto-fit from actual Vulkan heap budget instead of probe/fallback walk.

## 4. How to reproduce

```powershell
$m = 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
.\target\release\inferdna2.exe run $m --prompt 'The capital of France is' --raw --max-new 8 --temp 0 --token-ids
.\target\release\inferdna2.exe run $m --prompt 'The capital of France is' --raw --max-new 8 --temp 0 --ngl 0
.\target\release\inferdna2.exe bench $m
.\target\release\inferdna2.exe run $m --prompt $p2 --raw --max-new 16 --temp 0 --ctx 2048 --spec prompt --spec-k 8 --ngl 31
```
