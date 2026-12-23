# Architecture decisions (compact)

One-line summary of every ADR; full text/rationale lives in
[HISTORY/ADR_LOG.md](HISTORY/ADR_LOG.md) (moved from the old
`ARCHITECTURE.md` §14). Architecture narrative: [ARCHITECTURE.md](ARCHITECTURE.md).
"Round" = optimization/engineering round in [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md).

## Foundations

| ADR | Decision | Outcome / note |
|---|---|---|
| 1 | `ash` + manual Vulkan, no engine crate | Exact control of descriptors, memory, pipelines; one Vulkan layer (`inferdna2-vulkan`). |
| 2 | Pure-GPU expert execution v1, pluggable seam | Expert streaming via VRAM slots + host arena; CPU-share added later as opt-in. |
| 3 | Per-layer host readback of top-8, prefetch-gated | Simple/correct baseline; later replaced by GPU-decided MoE on Qwen4 (ADR-43). |
| 4 | Uniform expert slots + optional host arena | Slot cache layout; enables DMA copies and simple LRU. |
| 5 | 32 KB LDS contract | Matches RX 6600 driver limits; no override needed. |
| 6 | `q8_0` default KV at 16K; `q4` for 128K; SealKV R&D | Fits 8 GiB; SealKV remains research (`investigate_kv_compression.md`). |
| 7 | wave32 via subgroup-size control | RDNA2 native wave32; forced subgroup size 32 where kernels rely on it. |
| 8 | Multi-architecture MoE surface, not one fixed graph | `MoeEngine` serves qwen3moe/ernie/Qwen35 etc; per-arch quirks in loaders. |
| 9 | Low-bit formats behind one table region | IQ4_XS/IQ4_NL etc join the IQ table; shared GEMV paths. |
| 10 | Modularise on repeating axes, not per architecture (round 67) | Capability/flow model in [ENGINE_FLOW.md](ENGINE_FLOW.md). |
| 11 | Imported host expert arena for streamed MoE (round 68) | Direct DMA from host memory; faster than staging. |

## Model bring-ups

| ADR | Decision | Outcome / note |
|---|---|---|
| 12 | Muse-Glimmer-1.5-30B as CPU-first text decoder (round 70) | mmap + AVX2 Q8_K kernels; llama-parity prompt/decode. |
| 13 | Muse vision as CPU CLIP tower + position-scoped injection | `--mmproj`/`--image`/serve `image_url`; no HTTP fetch. |
| 14 | Muse DFlash2 draft runtime + anchor-verified greedy speculation | `--spec draft --draft`; k14 accepted 14/14; verify CPU. |
| 15 | Tiled IQ3_XXS×Q8_K prompt GEMM, parallel elementwise, post-hoc snapshots | Muse prompt parity/ahead of llama. |
| 16 | Prompt parity: parallel Q8_K rows + hadd-tree epilogue; Q4_K×Q8_K probe | Muse prompt tuning. |
| 17 | Quiet-window parity, Q4_K×Q8_K opt-in probe, serve fixes | Parity confirmed; probes gated. |
| 18 | Block-major Q8_K activation layout | Muse prompt ahead of llama. |
| 19 | Qwen4 bring-up foundations: config, mHC, extra-IQ planning | Split GGUF loader, config, plan (`q4`). |
| 20 | Qwen4 first forward: `Qwen4Cpu` reference + CLI | 7/8 oracle ids; slow reference. |
| 21 | Qwen4 CPU parallelisation: bit-identical speedup | Threaded matvecs; ~2.97 s/step. |
| 22 | Qwen4 GPU offload (round 85): MoE + head | Arena/scratch, resident head/shared; ~0.93 s/step. |
| 23 | Qwen4 dense GPU + batched GEMVs + expert cache | Faster than llama `-t16`; ~123 ms/step. |
| 24 | Qwen4 in Runner/Session/CLI | run/bench/serve/chat wired. |
| 25 | Qwen4 GDN/mHC GPU, PLE parallel, 64-slot cache | ~99 ms/step. |
| 26 | Qwen4 GPU router + GPU PLE + load pre-warm | Cold path reduced. |
| 27 | Qwen4 single-submit MoE + fused attention + lazy dequant | Submit count down. |
| 28 | Qwen4 device residual, GPU combine/norm cache, fused QSA wo, fused head | ~50 ms/step. |
| 29 | Qwen4 all-device blocks/MoE + fused GDN attn/FFN | ~41 ms/step. |
| 30 | GEMV small-in_dim lane utilisation | Warm 40.6–41.0 ms/step (round 93). |
| 31 | MTP (`blk.40`) / prompt batching assessed, deferred | Needs batched k=3–4 verify + GDN/QSA rollback; 1.2–1.35× potential. |
| 32 | Muse layer offload: Vulkan projections/FFN/head + AVX2 host attention | `--ngl` default 31; 450→250 ms/step. |
| 33 | Muse hybrid tuning: 2-row IQ3_XXS, greedy VRAM fit, AVX2 attention, Q8_K-aligned | 234–237 ms/tok; `--ngl 40` max. |
| 34 | Muse GPU attention + VRAM KV for offloaded layers | `INF_MUSE_GPU_ATTN`; host fallback preserved. |
| 35 | Muse batched KV sync, parallel host attention/SiLU, fixed ring | Per-step overhead reduced. |
| 36 | SWA ring wrap + incremental KV sync | Long-context hybrid validated. |
| 37 | IQ3_XXS SoA repack + 256-thread WG kernels | Decode/prefill improvements; exact. |
| 38 | Q4_K 256-thread WG; Q5_K row-batching negative; GDN tuning | Q4_K gains; Q5_K probe rejected. |
| 39 | Qwen4 batched expert GEMV (grid z = expert) | Faster MoE. |
| 40 | GPU submit polling `PollSync` + opt-in DLD | Removes fence round-trips; `INF_GPU_POLL=0` fallback. |
| 41 | Qwen4 fused GDN delta+gnorm and gate+up+SwiGLU | Fewer submits; exact. |
| 42 | 8-row routed-down batch, fixed shared Q8 fusion, deferred MoE | ~0.9 ms/token; exact. |
| 43 | GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn | No router-logit host read; syncs/token ~51→13. |
| 44 | QSA attention on GPU + one host wait per token | QSA prep/select/attend; residual+PLE deferred; 48-gen 32.3–32.4 ms. |

## Rounds 108–112

| ADR | Decision | Outcome / note |
|---|---|---|
| 45 | QSA K/V history f16 then q8_0 | State 660→340→200 MiB @16k (cache 76→83→87); q8 default, `INF_QWEN4_QSA_KV=f16` near-lossless; ids exact, q8 logits drift ~0.02–0.03 short. |
| 46 | GQA-shared attention: validated but not enabled | 2-WG kernel correct (≤3.7e-7) but slower on RX 6600M (2 CUs/barriers); env opt-in; sparse >2051 validated end-to-end. |
| 47 | Qwen4 prompt-prefix reuse via full-state snapshots | `Q4SN`: GDN conv/delta, PLE hist, QSA K/V+pool, tokens; save ~40 ms/restore ~15 ms; full reuse 17/17, 64/90, same content. |
| 48 | femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1 | PTQ1_0, Inkling2/Prism config, tokenizer, Hadamard folding, f32 forward; oracle-validated ids/logits; CPU-only. |
