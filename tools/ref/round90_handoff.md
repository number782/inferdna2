# Round 90 handoff — GPU-vs-GPU baselines; fused MoE/attn; lazy dequant; Qwen3.8 & Muse assessment

New goal `goal-4a40d722-1fd8-4e37-855b-7b98daea3a9f` ("Qwen4 GPU optimization phase 2:
GPU-vs-GPU baseline, host→GPU/roundtrip cuts, GPU prefill/MTP; assess Qwen3.8-Flash-Next
& Muse") is active (round 1/8 used). User asked: 1/2/3 eke out speed; how do Qwen4 and
Muse run; what about Qwen Flash Next 3.8.

## 1. GPU-vs-GPU llama baseline (same window, b13413, no GW2)
No MTP (still wrong tokens on this IQ3_XXS model). Two GPU configs are equivalent:
| config | req0 cold | req1 warm | ids / text |
|---|---|---|---|
| `-ngl 99 -c 512 -t 16 --no-warmup` | wall 3.252 s; prompt 444.07 ms/tok; decode 140.31 ms/step | wall 1.267 s; prompt 64.36 ms/tok; decode 140.32 ms/step | `[...,524]`, ` Paris. The capital of France is not` |
| user-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` + `GGML_VK_DISABLE_COOPMAT=1` | wall 3.190 s; prompt 433.48 ms/tok; decode 140.29 ms/step | wall 1.276 s; prompt 65.84 ms/tok; decode 140.14 ms/step | same |

llama CPU-only same window: `-t 8` prompt 68.49 / decode 102.94 ms, wall 1.103 s;
`-t 16` 66.33 / 108.34 ms, wall 1.134 s; ids ending `11751` (8/8 match ours).

## 2. Qwen4 changes (all in `qwen4_gpu.rs` / `qwen4_cpu.rs`)
- **MoE one submit** (`Qwen4Gpu::moe`): cache lookup + merged DMA copies (on
  misses) + 18 gate/up GEMVs + 9 `silu_mul` dispatches (fixed `silu_sets[k]`:
  O slot 2k/2k+1 -> X slot k, k=0..8 incl. shared) + 9 down GEMVs, one command
  buffer; only 9 down outputs (72 KiB) are copied to host for weighted sum +
  shared gate. Removed old copy submit, gate/up D2H (40 KiB), h uploads
  (36 KiB), host SiLU.
- **Fused attention mHC + GDN/QSA in one submit**: `mhc_stage` writes
  `mhc_mix_dev` (device-local; new buffer + `mhc_mixed_set_dev`);
  `gdn_mix_pipe` reads it via dedicated `gdn_qkv_dev[l]`/`gdn_ba_dev_set` into
  `gdn_qkvz`/`gdn_ba` and returns `(gdn_out, inject)`; `qsa_mix_pipe` reads it
  via cached `dev_set(ty, os)` into O slots 0..4 and returns `(5 vectors, inject)`.
  Step attention block restructured: GPU path skips separate `mhc_mix_gpu` and
  calls the fused method; CPU path unchanged. Removes 40 submits/token + mixed
  D2H/U. Bug found: first GDN version wrote qkv/ba into O slots while
  `q35_conv`/`q35_delta` bind `gdn_qkvz`/`gdn_ba` -> wrong logits (isolated with
  temporary `INF_QWEN4_OLD_GDN`/`OLD_QSA` fallbacks; QSA fused matched old
  exactly); dedicated sets fixed it. Debug fallbacks removed.
- **Lazy host dequant on GPU path**: `open_impl` now opens `Qwen4Gpu` before
  loading host layers. When GPU opens, host dequantizes only HC attn/ffn norms,
  QSA `q_norm`/`k_norm`/`idx_*_norm`, `shexp_gate_inp` (plus PLE host f32 for
  `init_ple`); GDN/QSA projections, mHC down/up, router, shared-expert
  matrices, head down/up and `output.weight` stay raw GGUF. CPU path unchanged;
  `moe_layer` GPU branch errors instead of host router fallback. Host dense
  4,948 -> 0 MiB; load ~10.8 -> ~9.1 s (ready 8.9-9.1 s + 0.1 s layers); cold
  process wall 12.35-12.46 s.
- cache 80 slots (3,609 MiB allocated OK) tested: no gain (cold 436.8/61.0,
  warm 286/51.2) -> reverted to 64 (2,887 MiB).
- Removed unused `gdn_pre` import in qwen4_cpu; fixed load print to show
  `host dense 0 MiB, out head 248320 x 2048` on GPU path.

## 3. Final Qwen4 numbers (same window)
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x5 (no dump-logits) | 419.3 / 420.8 / 495.3 / 509.3 / 512.1 ms = **83.9-102.4 ms/tok** (median ~495 ms) | **57.3-57.8 ms/step** (17.3-17.5 t/s) | **0.88-0.98 s** |
| bench run0 | 487.0 / 499.8 ms | 57.4-59.6 ms/tok | — |
| warm bench run1+ | 270.6-273.7 ms = **54.1-54.7 ms/tok** (18.3-18.5 t/s) | **47.9-48.5 ms/step** (20.6-20.9 t/s) | **0.66-0.70 s** |
| serve `/v1/completions` | req0 wall 0.936 s cold; req1 0.675 s warm | | |

- **GPU-vs-GPU vs llama `-ngl 99` / user `-ngl 42 -ot`**: cold prompt
  **4.2-5.3x** faster; warm prompt **1.18-1.22x**; decode **2.4-2.9x**; cold
  total **3.3-3.7x**; warm total **1.8-1.9x** faster. Ours now faster on every
  metric, cold and warm.
- **Vs best llama CPU-only**: cold prompt 1.22-1.49x slower (bimodal 420 vs
  ~495-512 ms; expert cache misses); cold decode 1.78-1.89x / cold total
  1.13-1.28x faster; warm prompt 1.21-1.27x / warm decode 2.14-2.26x / warm
  total 1.6-1.7x faster.
- Round-90 gain over 89: cold prompt 473-476 -> 419-512; cold decode 66.2-66.6
  -> 57.3-57.8; warm prompt 312 -> 271; warm decode 55.4 -> 48.0; load ~10.8 ->
  ~9.1 s.

## 4. Correctness / tests
- Ids `[11751,13,561,6511,314,9338,369,11751]`; top5 logits `17.591293,
  16.203793, 16.121712, 15.904129, 15.318512`; **8/8 match llama CPU-only**;
  Vulkan differs only at step-8 near-tie (`524`).
- `cargo test --release --workspace`: engine 43 + 7 ignored, gguf 7, model 1,
  serve 6, tokenizer 2; exit 0.
- GPU oracle (`qwen4_gpu_oracle_matches_llama`, lazy path) **11.99 s**; CPU
  oracle 45.39 s.
- Serve multi-request: ` Paris. The capital of France is Paris`; req0 0.936 s,
  req1 0.675 s. No leftover processes (serve killed explicitly after checks;
  one leftover was killed manually).

## 5. Qwen3.8-Flash-Next (`docs/QWEN3.8_FLASH_NEXT.md`)
Same `Qwen4ExpForConditionalGeneration` family as Qwen4, larger: 48 main + 1
MTP blocks, hidden 2560, 24/2 heads x256, 512 experts top-10, moe_ff/shared 640,
hc 4/lowrank 320, GDN 16 key / 48 value heads x128, 12 QSA layers (every 4th),
PLE layer 2 (emb 2560, ngram 3 x 8), mRoPE [11,11,10], theta 1e7, context
262144, vision 27-layer ViT. Routed experts 120.8 B params. HF config fetched;
GGUF sizes from unsloth: UD-IQ1_S ~66.4 GB, UD-IQ2_XS ~75.8 GB, UD-Q2_K_XL
~79.6 GB, UD-IQ3_XXS ~83.6 GB (28.8 GB PLE shard common), Q4_K_XL larger
(4 shards). **No file on disk; nothing downloaded.** On 8 GB VRAM only ~1-2 GB
left for expert cache vs 10 active/512/layer; 96 GB RAM is tight for 28.8 GB PLE
+ 40-47 GB experts; expect RAM/page-cache-bound single-digit tok/s. mHC
per-element gate math already matches `mhc_mixed`; GDN/PLE dimensions mostly
config-derived; gaps: metadata/role mapping, QSA pool/indexer geometry, PLE table
indexing (split parts/emb), vision, MTP, arena/cache sizing. Recommendation:
treat as generalisation target on bigger hardware or download UD-IQ2_XS (~76 GB)
to S: only as a test if desired; not an 8 GB target.

## 6. Muse-Glimmer (runs on CPU AVX2 backend, not GPU)
- Command examples: `inferdna2 run S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf
  --prompt ... --raw --max-new N`; DFlash: add `--spec draft --draft
  S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-k 14`; prompt-lookup:
  `--spec prompt --spec-k 8`; vision: `--mmproj
  S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf --image <png>` (chat/serve too).
  `INF_MUSE_THREADS` default all logical CPUs (16 best); EcoQoS fix in place.
- Current smoke (round 90, short prompt): prompt **1196.5 ms** (5 tok, 239.3
  ms/tok), gen 8 tok **2877.1 ms = 359.6 ms/step**, wall 5.34 s; text `Paris.
  The capital of Italy is Rome` (known short-prompt anomaly; matches r81/DFlash).
- r81 measurements: p2 55-token prompt 3.38-3.43 s vs llama b13565 CPU 4.09 s
  (1.19x faster); short prompt 1.18 s vs llama 1.69-1.70 s (1.44x); base p2
  16-gen 6877 ms (429.8 ms/step) vs llama ~300-340 ms/step (slower); DFlash k14
  gen 2032 ms (14/14 exact); prompt-lookup k8 gen 2349 ms (15/15); snapshots /
  prefix reuse + serve verified.
- Muse text decoder is **CPU-only** (`MuseCpu`); no Vulkan path yet. 30B dense
  IQ3_XXS 11.2 GB does not fit 8 GB VRAM fully; a GPU/hybrid offload would be a
  new project (llama CPU-only is the current speed reference; prompt already
  faster, decode needs work). Not changed this round.

## 7. Next steps (goal active)
1. Residual-on-GPU + `mhc_combine` kernel (remove 2x32 KiB uploads/layer + host
   combine; enables chaining combine with next mHC read and QSA `wo`).
2. Host QSA attention/indexer math (~10 layers) and topk; QSA `wo` chaining;
   MoE weighted sum + shared gate on GPU (`moe_reduce_residual`/new kernel).
3. GPU prompt batching and Qwen4 MTP (blk.40) speculative decode (item 3;
   biggest remaining decode win, 1.1-1.3x publisher claim, needs batched verify
   or sequential draft + accept).
4. Cold-prompt misses (prefetch/CPU share/generic warmup) — 420 vs 495-512 ms
   bimodality worth investigating.
5. Optional: Qwen3.8 config/generalisation dry run if a GGUF is downloaded.

## 8. Artifacts
- Baselines: `r90_llama_ngl99.{err,out}` + `r90_llama_ngl99_{0,1}.json`,
  `r90_llama_ngl42ot.{err,out}` + `r90_llama_ngl42ot_{0,1}.json`,
  `r90_llama_query.py`; CPU-only `r89_llama_t8/t16.*`.
- Code/debug: `r90_moe_fuse.py`, `r90_fuse_attn.py`, `r90_debug_fallback.py`,
  `r90_clean.py`, `r90_lazy.py`, `r90_check*.err`, `r90_build*.err`,
  `r90_dbg_OLD_*.{out,err}`, `r90_qsadbg.err`.
- Benchmarks: `r90_run.{out,err}`, `r90_cold{1,2}.{out,err}`,
  `r90_final_cold{1..5}.{out,err}`, `r90_final_bench.err`,
  `r90_final_bench2.err`, `r90_fa_cold{1,2}.*`, `r90_fa_bench.err`,
  `r90_bench_gputrace.err`, `r90_gputrace.err`, `r90_trace.err`,
  `r90_lazy_run.*`, `r90_serve.{err,out}`, `r90_serve_query.py`.
- Tests: `r90_final_workspace.txt`, `r90_final_gpu_oracle.txt` (11.99 s),
  `r90_final_cpu_oracle.txt` (45.39 s), `r90_workspace_tests.txt`,
  `r90_gpu_oracle.txt`, `r90_cpu_oracle.txt`.
- Other: `r90_muse_short.{err,out}`, `docs/QWEN3.8_FLASH_NEXT.md`,
  `r90_docs.py`, `round90_handoff.md`.
