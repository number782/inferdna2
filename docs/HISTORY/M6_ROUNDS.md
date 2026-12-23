> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# Optimization pass — round 1 results (M4 prefill performance + M6 candidates)

> **Round 29 rename:** the project and CLI binary are now **`inferdna2`**
> (`inferdna2.exe`); workspace crates are `inferdna2-*` (`inferdna2-gguf`,
> `inferdna2-model`, `inferdna2-tokenizer`, `inferdna2-vulkan`,
> `inferdna2-kernels`, `inferdna2-engine`, `inferdna2-serve`,
> `inferdna2-cli`), and the qwen35 reference tool is `inferdna2-qwen35-ref`.
> Entries before round 29 retain the former `inf` names and historical
> command/log output. Internal debug env vars keep the legacy `INF_*` prefix;
> the `inf-gguf` crate directory keeps its historical path while its package is
> `inferdna2-gguf`.

Status: **round 112 done: femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1.** PTQ1_0 (ggml type 143: 128-weight/28-byte blocks, ternary, 1.75 bpw) block layout + dequant; `Inkling2Config`/`PrismConfig` (24 layers, core 6..17 x3 = 48 cache slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at 5/11/17/23, rel bias/sink/clip/gate, shortconv k=4, depth mix, loop control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30, vocab 200058; prism Hadamard per-weight block sizes 32/256/1024, signs 1152/2304/3072, 193 folded weights incl. attn_rel + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no BOS, `reasoning_effort=0.9`; `femto_prism.rs` (Sylvester/FWHT, forward `H(D x)`, inverse `D(H z)`), `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` full f32 token-by-token reference. Validated against a locally patched llama.cpp master 70138320 oracle (upstream lacks per-weight blocks/attn_rel/inkling2 whitelist): prompt1 greedy 8/8 ids exact `[152717,13,68014,371,151451,149879,151194,149884]`, "Hello" 16/16 exact, chat start `[200001,200008]` exact; first-step logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 overlap 20/20, argmax 152717 (27.058308 vs 27.064117; residual = oracle q8_0 expert-activation quantisation vs our f32). Tokenizer ids match oracle on ASCII/number/space/special/chat probes. CPU only (~4.3 s/token warm 16 threads; cold first prefill read 5.76 GiB ~125 s); no Vulkan/serve/bench/vision/tool parser yet; `flow` not femto-aware; snapshots <=256 positions. Tests: engine 58 + 13 ignored (new 13 femto unit tests), gguf 10 (4 PTQ1_0), model 3, serve 6, tokenizer 2. Status: **round 111 done: QSA K/V f16/q8 history, sparse >2051 validation, Qwen4 prefix-reuse snapshots.** Rounds 108-111: K/V history packed half2 (`qsa_prep`/`qsa_attend`; 660->340 MiB @16k, cache 76->83) then q8_0 (per-32 block f32 scale + 32 int8; 200 MiB @16k / 400 @32k, cache 87/82; `INF_QWEN4_QSA_KV=f16` near-lossless mode); greedy ids exact (8/24/48-gen, 30-token prompt), q8 logits drift ~0.02-0.03 short / ~0.4 at 2058-token prefill; `qsa_attend_gqa` 2-WG shared-K/V kernel validated <=3.7e-7 vs 16-WG but slower on RX 6600M (env opt-in, default 16-WG); 2058-token sparse end-to-end: host f32 vs GPU f16/q8/GQA identical greedy ids, GPU q8 35.5 ms/step vs host 96.5 ms, prefill 60.5 vs 127.3 s; Qwen4 `Q4SN` full-state snapshots (GDN conv/delta, PLE hist, QSA K/V 0..pos + pooled + raw ring, tokens) + Session prefix reuse: identical prompt cached 17/17 (315 vs 1199 ms), long-prefix turn cached 64/90 (1060 vs 3400 ms, same content), save ~40 ms/restore ~15 ms. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. Status: **round 107 done: QSA attention on GPU + one host wait per token.** `qsa_prep` (local 256, 7 bindings, 32 B push: raw-key 4-cell ring + block mean/RMSNorm/RoPE pooling, indexer q rows, K norm+RoPE, V raw, q_n + sigmoid gate; host-computed theta^(-2j/64) frequencies), `qsa_select` (dense `sel=0..n_cells-1` when n_cells <= top_k+kpool-1 = 2051; sparse indexer scores `(1/sqrt128) sum_h ReLU(qrows.pooled)` + parallel rank top-512 pools in rank order + tail cells, 3 bindings, 20 B push), `qsa_attend` (grid 16, 5 bindings, 16 B push; GQA 8, hd 256, scale 0.0625, sigmoid gate, -> `qsa_attn`). `Qwen4Gpu`: `QsaGpuCfg`/`qsa_slots`, per-layer norm buffer (768 f32) + rope-inv, fixed scratch, `prepare_qsa(ctx)` ctx-sized K/V history+pool state, `wo_qsa_set` (wo GEMV reads `qsa_attn`), `record_qsa_attn`/`qsa_layer_gpu` (whole QSA layer in one deferred ring submit). `write_residual_deferred` + `ple_pipe_deferred` (single PLE layer) -> **one host wait per token (`finish_head`)**. `open_with_ctx`/`qsa_ctx_hint`: cache auto-shrinks to leave VRAM for QSA (ctx 16384 -> 76 slots + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83; 32768 -> 59 + 1320); `INF_QWEN4_HOST_QSA=1`/ctx>32768/alloc failure -> r106 host QSA + `qsa_ffn_moe_gpu`. 48-gen A/B: GPU QSA cache76 **32.3/32.4** vs host QSA cache90 34.0/34.2 ms (r106 default; host cache76 33.6); prompt 284 vs 288 ms (~1.7-1.9 ms/token). Greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`, 24-gen identical, 48-gen identical to host (`gpu==host`), 30-token prompt 16-gen identical. Logits 17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); host fallback bit-exact 17.591295/16.203796/16.121712. New ignored `qsa_gpu_bench`: dense 8-token 6e-8; sparse 2100-cell 2.8e-7; sel sets equal. Trace 280 lines/7 tokens; ctx512 48-gen ids equal; cache90 explicit -> host fallback. Tests: engine 45 + 13 ignored, gguf 7, model 1, serve 6, tokenizer 2. Status: **round 106 done: GPU-decided MoE + deferred GDN/QSA-ffn submits.** Router top-8 + softmax + exact host-LRU-equivalent expert-cache state now run on the GPU (`moe_select`: 256-thread shared-memory top-8, lane-0 softmax/DLD/cache/meta; 64-word per-layer meta), cache misses are filled by a device copy shader (`moe_cache_copy`: arena->cache uvec4, 20 B push, grid ceil(max_matrix/4096) x 24; bench 7.09/6.98 GB/s = PCIe ceiling; arena imported with STORAGE_BUFFER), and the MoE kernels read offsets/ws/n_used from meta (`gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`, `moe_reduce_mix_dev`; generated by `tools/ref/gen_dev_moe.py`). `Qwen4Gpu` gets `router_dev`/`mhc_router_logits_set`, `moe_meta`, device `cache_ids_dev`/`cache_tick_dev`, an 8-slot async ring (`ring_acquire`/`ring_submit`), `record_moe_gpu`, `gdn_layer_gpu` (whole GDN layer in one deferred ring cmd) and `qsa_ffn_moe_gpu` (wo+combine+ffn mHC+router+select+copy+MoE deferred); `gdn_delta_gnorm`/`dispatch_dev` take a cmd. QSA host attention stays sync (10 qsa_mix waits) -> ~13 syncs/token vs ~51 in r105. 48-gen A/B: GPU **33.7/34.3** vs host r105 35.5/35.9 ms (also 33.9-34.2 vs 35.2-36.7; ~1.8-2.5 ms/token, ~5-6%); prompt neutral 289-292 ms (copy-bound; token 1 320 cold misses = 432 MB). Greedy ids exact (8/24/48-gen); 24-gen ids identical; **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) from GPU `exp` vs CPU `expf` in the 8-way softmax (ws <= 1.49e-8; CPU-model ids/cache exact over 20 near-tie steps); `INF_QWEN4_HOST_MOE=1`/`INF_QWEN4_GPU_TRACE=1` keep the bit-exact r105 path. New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss counts (steady 20-65/token on 90 slots; copy ~6-8 ms, same bytes as DMA). Status: **round 105 done: (1) 8-row/wave routed-IQ down batch `gemv_iq_down8` (from gen_down8.py; two 16-lane halves x 4 rows sharing x; 0.0519-0.0547 -> 0.0348-0.0361 ms/layer, ~0.8-1.0 ms/token; `INF_QWEN4_NO_DOWN8` fallback; extra-IQ down unchanged); (2) low-register rewrite of `gemv_q8_gateup` (0.0361 -> 0.0175-0.0184 ms/layer; old two Q8_0 GEMVs 0.0143-0.0157 + shared silu/barrier); (3) deferred MoE submit: second command buffer `moe_cmd`/`moe_fence`/`moe_pending`, `moe()` records into it and `submit_async`s; next pipe's marker/fence wait orders it on the compute queue; `moe_gate_dispatch` now takes cmd (fixed shared/extra fallback going to self.cmd); `INF_QWEN4_MOE_DEFER=0` sync fallback; trace disables defer -> 48-gen defer **35.1/36.5/37.3** vs sync 37.7/37.8/38.7 ms (~1.3-1.6 ms/token); prompt 144.7 ms; ids/logits exact, 24-gen exact, `INF_GPU_POLL=0` exact. mHC fusion (`mhc_down_lo`/`mhc_up_mixed`) tried and reverted: 0.0164 vs 0.0160 and 0.0164 vs 0.0151 ms/stage (slightly slower). New microbench `qwen4_moe_kernels_bench` (ignored, burst): old routed gate/up+silu 0.0884-0.0904 vs fused 0.061-0.064; shared 0.0143-0.0157 vs 0.0175-0.0184; down 0.0519-0.0547 vs down8 0.0348-0.0361; shared down 0.0094-0.0111.** Status: **round 104 done: Qwen4 fused GDN delta+gnorm (`q4_delta_gnorm`; 7 bindings, 36 B push; both GDN pipes; `INF_QWEN4_GDN_OLD` fallback) + fused routed-IQ gate+up+SwiGLU (`gemv_iq_gateup`, grid x=ceil(ff/8), z=expert, 64 B push) and shared Q8_0 (`gemv_q8_gateup`, 16 B push), 30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3; extra-IQ 10 layers keep old path; `INF_QWEN4_NO_GATEUP_FUSE` fallback). Both bit-identical: logits 17.591295/16.203796/16.121712 and 24-gen ids exact. Gains small under loaded desktop: gate/up fused 38.3/38.2/38.1 vs old 38.3/38.3/38.4; GDN fused 38.7/38.3 vs old 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms 48-gen (~0.1-0.3 ms/token). Negatives: LFU cache misses identical to LRU (reverted); decay-write elimination drifts 1-2 ulp (rejected); NODMA says expert DMA ~6.0 ms/token (38.3 vs 32.3/32.4). MoE non-DMA is small-kernel row work (~50-70 GB/s effective) + barriers/poll, not launch count; GDN near DRAM floor. mHC/Qwen4 shape burst bench added (Q4_K qkv 0.056/252.7, Q5_K 0.111/155.4, IQ4_XS 0.119/112.4; Q6_K out 0.029, Q5_K 0.044, Q4_K 0.026; Q8_0 mhc down 0.016/142.4, up 0.014/157.9).** Status: **round 103 done: Qwen4 GPU submit polling (`PollSync`; device-coherent marker + `WRITE_VALUE`; 48-gen 42.0/41.6/42.4/43.2 fence -> 38.6/39.0/38.9/39.6 ms poll, ~3.5 ms/token, 8%; prompt 157.5 ms; ids/logits exact; `INF_GPU_POLL=0` fallback; Muse poll neutral and reverted) + opt-in lossy DLD (`INF_QWEN4_DLD=k`; 6 -> 37.2 ms but diverges at token 5 and loops; default off) + MoE NODMA diagnostic (~6 ms/token DMA) + Muse bench burst mode (`INF_MUSE_GPU_BENCH_BURST`; true kernel times: Q8_0 201 GB/s, IQ3 132, Q4_K 151, expert gate/up 0.013 ms, down 0.008 ms, Q8_0 shared 0.009-0.010 ms).** Status: **round 102 done: batched expert GEMV for Qwen4 MoE (grid z = expert, per-expert W/X/O offsets) + expert-DMA findings.** `gemv_iq_batch.comp` / `gemv_iq_extra_batch.comp` adapt the IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL and IQ2_XXS/IQ2_XS/IQ1_M kernels (same row math/lane mapping -> bit-identical); `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch`; Qwen4 `Qwen4Gpu` prebuilds 4 batch sets (gate/down x iq/extra) and `moe()` runs 8 routed gate/up in one launch and 8 routed down in one launch (19 -> 7 GEMV launches/layer); `INF_QWEN4_NO_MOE_BATCH=1` restores per-expert; trace adds `gate_disp/down_disp/miss`. Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295/16.203796/16.121712 **exact**; 24-gen ids identical batched vs unbatched; 48-gen A/B **42.2/42.0 ms vs 42.4/42.6 ms** (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. Why small: slot sweep (`INF_QWEN4_CACHE_SLOTS`, 16 gen) 90=44.9, 24=52.4, 8=71.0, 1=93.6 ms -> expert DMA at **~6.5 GB/s PCIe**, steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; the rest is small-kernel GPU work + per-layer sync; launches are only ~1-2 us. Expert-shape bench added: gate/up 1024x2048 IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms; Q8_0 512x2048 0.065 ms (17.0 GB/s), Q8_0 2048x512 0.058 ms (19.1 GB/s) - each includes ~54 us submit_wait. Next: split cache buffers >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, opt-in DLD top-6. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 101 done: Q4_K 256-thread WG + Qwen4 GDN coalesced state + adaptive expert cache.** Q4_K r4 now runs 8 waves x 4 rows (32 rows/WG, bit-identical): bench 0.678 -> 0.619 ms/gemv, 110.3 -> 121.1 GB/s (+9.8%). Q5_K 2/4-row attempts regressed (ffn 0.887 -> 1.003/1.280 ms; head 8.45 -> 9.02/12.58 ms; reverted, 1-row stays). Bench additions: Q8_0 12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7, IQ4_XS 12288x2048 68.9, BF16 2048x2048 30.9. Qwen4: GDN state transposed to coalesced `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (same per-thread order, bit-identical) -> GDN 25 -> ~13 ms, decode **57.1 -> 45.6 ms** (8 gen; 48-gen 42.5 ms), prompt **225 -> 169 ms**; adaptive expert cache from VK_EXT_memory_budget capped by the 4 GiB u32 offset limit = 90 slots on 8 GB (neutral vs 64: 42.5 vs 42.6 ms over 48 gen); MoE ~20 ms is ~570 small GEMV launches/token (not DMA) -> batched expert GEMV is the next lever. Ids/logits exact (`[11751,13,561,6511,314,9338,369,11751]`, 17.591295/16.203796/16.121712). Muse r98b_verify: short16 221.3 (CPU 410.3, 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934 ms, DFlash 14/14 2034 ms, ids exact. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 100 done: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`).** Muse GPU IQ3_XXS weights are repacked in place at layer load to `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same 98 B/256-block, even nb=26/78/16 -> qs/gas/aux 4-aligned) and read by `gemv_iq3_soa.comp`: 256-thread WG = 8 waves, 2 rows/wave sharing x (16 rows/WG), tables once/WG, per 32-weight group 2 u32 q3 loads + 1 u32 aux load instead of 12 byte-word loads, per-group local pair sum -> **bit-identical** (ignored test `muse_iq3_soa_matches_generic`: 0 diff on 6656/19968/4096/1024). Generic `gemv_iq.comp` also moved to 256-thread WG (grid updated in `dispatch_gemv`). `muse_gemv_bench` gains `INF_MUSE_GPU_BENCH_SOA=1`. Same-window bench (N=200): gate/up 0.467 -> 0.407 ms, 109.0 -> 124.9 GB/s (+14.6%); down 0.509 -> 0.404 ms, 100.0 -> 126.0 GB/s (+26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6 GB/s); m0 copy ceiling 125.77 GB/s -> IQ3_XXS read now at the copy ceiling. End-to-end default 31+GPU head: short16 **225.7 ms/step** (was 238.5-241.4), 24-gen **222.8**, p2 **231.2**; ids exact; CPU 410.6 -> 1.82x short; 220 tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms, DFlash 14/14 2050 ms; ffn stage 155-180 (was 170-193). Qwen4 re-verified exact (ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712; 57.1 ms/step vs 60.0). Tests: engine **45 passed + 10 ignored**, gguf 7, model 1, serve 6, tokenizer 2. **round 99 done: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.** p2 x40 prompt (2160 tokens, ctx 4096): hybrid prompt 136.4 s (15.8 tok/s), steps 332.8/277.7/283.1 ms (first includes full ring sync ~53 ms; ring slots 114..2161 wrap exercised), ids [200007,200022,140680,328]; CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 ms, same ids -> hybrid 1.62x steady, 1.14x prompt. `upload_kv_all(from,pos)`: SWA starts at max(from, pos+1-cache_len), staging in token order, runs split at ring wrap; full layers [from,pos); `sync_gpu_kv` passes gpu_kv_pos when valid <=pos (spec verify), else 0 (prefill/restore). Ring prompt-lookup (--spec prompt --spec-k 4, max-new 12): prompt 135.9 s; 4512.9 ms decode (376.1/token), 5 drafted/1 accepted; ids greedy exact; first decode step 327.9 ms (full 2161-token sync), later delta steps 271.8-289.5 ms. 2k+ context overhead vs 973: +12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention (34.5 vs 19.8). Swap readiness: device scoring already picks RX 6600 XT, VRAM fit dynamic, no 6600M constants; XT expected ~2x GPU read ceiling (105-112 -> ~200-218 GB/s) automatically. ds4 research report added (`r99_research_ds4.md`). Tests green: engine 45 + 9 ignored, gguf 7, model 1, serve 6, tokenizer 2. **round 98 done: batched KV sync + parallel host attention/SiLU + fixed per-step metric + GPU ceiling probe.** batched KV sync + parallel host attention/SiLU + fixed per-step metric + GPU ceiling probe.** `MuseGpu::upload_kv_all` stages all offloaded layers active K/V in one HOST_CACHED buffer and one transfer submit with batched copy regions (SWA ring active tokens in destination-slot order; full prefix); first 1k-token decode step 280 ms vs 256-260 steady (sync ~20-24 ms, was ~130 ms), 220-token sync ~12-19 ms (was ~50 ms). Host attention heads split across the pool (`attention_par`, bit-identical, `INF_MUSE_ATTN_PAR=0`; 1k `attn` 31-35 -> 19-20 ms) and CPU-layer SiLU*up parallel (`INF_MUSE_SILU_PAR=0`); `decode_steps` fix: decode_ms divided by N-1 for non-spec runs (old N undercounted per-step by N/(N-1); round-97 numbers restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 970 316.4 vs CPU 437.9, ratio unchanged). Quiet-window results (fixed metric): short 16-gen 238.5 ms/step default vs CPU 409.1 (1.71x), 24-gen 241.0, p2 238.8; DFlash 14/14 2009 ms ≈ CPU-only 2017 ms; prompt-lookup 14/14 2929 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x); ~220 tokens 227-250 vs CPU 412-414 (1.72x); ~970 tokens prompt 55.02 vs 55.33 s, steps 280/256/260 vs CPU 423/428/426 (1.60x), ids match; llama quiet ref 633.7 long / 200-216 short. Negative results: GPU unpackUnorm/Snorm+sign table slower (0.565 vs 0.476 ms), db hoist no gain (0.497), CPU gather 18-23 vs 22-27 GB/s, 2-row pair no gain (3.77 vs 3.77 ms) - all removed. Bandwidth probe: IQ3_XXS 104-107, Q4_K 109, Q5_K 102-111, Q5_K head 111-112 GB/s, sustained 1000 iters -> ~105-112 GB/s effective DRAM ceiling on this 6600M (desktop 6600 in llm.asm: 197-218); IQ3 kernel memory-bound here, layout rewrites deferred. Qwen4 re-verified (ids/logits, 221.7 ms prompt / 60.0 ms step). Workspace green: engine 45 + 9 ignored. **round 97 done: GPU attention + VRAM KV for Muse offloaded layers. `muse_qkprep`/`muse_attn` shaders (qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid gate + `wo` in one submit; per-layer VRAM KV, SWA ring/full; host KV kept canonical). Dual-path: host attention below 64 tokens (round-96 ids exact: short 16-gen, 24-gen, p2, DFlash 14/14, prompt-lookup 14/14, serve Italy/Rome), GPU attention at/above 64. Head-first greedy fit keeps 31 + GPU head (~6.8 GiB); `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens: hybrid 237.3 vs CPU 328.4 ms/step (1.38x), ids match; ~220 tokens hybrid 234-260 ms/step; bench (short ctx) 233-250 ms/tok vs 417-458 CPU (~1.8x). prompt-lookup 3183 ms; DFlash 2403 ms (verify CPU). Qwen4 re-verified (ids/logits unchanged, 250.6 ms / 54.4 ms); workspace green (engine 44 + 8 ignored). **round 96 done: Muse hybrid tuning — 2-row IQ3_XXS GEMV with LDS tables (FFN 0.72 -> 0.48 ms, ~106 GB/s), greedy VRAM fit (default `--ngl 31` + GPU head; `--ngl 40` ~37 + CPU head), AVX2/FMA attention (ctx ~220: CPU attention 57 -> 37 ms, CPU decode 490 -> 440 ms, hybrid 300 -> 238 ms), Q8_K-aligned GPU activations. Bench with ~7.3 GiB VRAM free: CPU 414-424 ms/tok vs default 234-237 (1.78x) and `--ngl 40` 230-239 (1.80x); under ~4 GiB free greedy picked 19 layers + CPU head (362-405 vs 489-519 ms/tok = 1.32x). Default 31 matches CPU greedy ids on short 16-gen, p2 16-gen and the 24-gen run; `--ngl 40` flips near-ties; CPU-only is the strict parity reference. Long ctx ~220 tokens: CPU 438-455 vs hybrid 250-270 ms/step. Qwen4 re-verified (2-row IQ shader; model moved to S:\qwen4\qwen4-35b-iq3\); workspace green (engine 44 + 8 ignored). **round 95 done: Muse-Glimmer-1.5-30B layer offload — first `ngl` decoder layers' projections/FFN (and optional 924 MiB Q5_K head) run on Vulkan, remaining layers on AVX2 (`docs/MUSE_LAYER_OFFLOAD.md`). `--ngl N` (default 31 with automatic fallback; 0 = CPU-only); host keeps attention/qk-norm/RoPE/KV/snapshots; prompt prefill and spec verify stay CPU. IQ3_XXS GPU GEMV tables moved to LDS (~50-59 -> ~107 GB/s). Decode on Muse: 450-460 -> 247-259 ms/step (run, VRAM free), bench 278-281 ms/tok vs 535-547 CPU; when desktop apps hold ~2.3 GiB VRAM the auto split falls back to 27 layers + CPU head (326-334 ms/tok); prompt unchanged; llama b13171 Vulkan `-ngl 31 -c 2048` is 200-216 ms/step. Greedy ids exact (short, 24-gen, p2 DFlash1); prompt-lookup 15/15; DFlash p2 14/14 but verify-CPU slower than CPU-only (2375 vs 2032 ms); Qwen4 oracle re-verified; workspace green. **round 94 done: MTP (blk.40) / GPU prompt-batching feasibility assessed and documented (`docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`), not implemented; PLE-BF16 and Q4_K-r4 probes rejected; decode engine unchanged from round 93.** blk.40 is a complete extra QSA+MoE layer (29 tensors: Q4_K attn/MoE, mHC Q4_K, BF16 indexer, nextn eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2-3.7 ms (layer ~1.1-1.4 + lm_head ~2.0), but sequential target verification costs the same 40.8 ms/token, so MTP only pays with a batched verify (k=3-4 tokens in one forward + state snapshot/rollback for GDN/QSA, grouped MoE, 41st-layer MTP engine; 3-5 focused rounds, expected 1.2-1.35x decode at acceptance ~2.8 per tandem, 1.1-1.3x per llama.cpp #33626; llama MTP itself emits wrong tokens on this IQ3_XXS model). Prompt batching needs the same batched forward (5-token demo gain small, long prompts larger). Probes: BF16 PLE key/value gave no gain (PLE stayed ~0.98 ms, warm 228-229 ms/40.9-41.0 ms) -> reverted; `INF_GEMV_R4=0` 41.2 ms vs 41.1 ms -> r4 not a limiter. Final baseline re-confirmed on the HEAD-identical binary: warm prompt 228-231 ms (45.6-46.3 ms/tok), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode 50.5-55.0 ms/step, total 0.80-0.87 s; serve 0.847/0.561 s; vs llama GPU 4.7-5.8x cold prompt / 1.40-1.43x warm prompt / 3.42-3.45x decode / 3.7-4.1x cold total / 2.24-2.28x warm total; vs best CPU-only cold prompt 1.11-1.38x slower, cold decode 1.87-2.14x / total 1.27-1.41x faster, warm 1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster; ids 8/8; tests green in round 93; phase-2 summary in round94_handoff.md. **round 93 done: GEMV lane utilization for small in_dim (Q8_0 mHC up 4 rows/wave; IQ/IQ-extra MoE down 2 rows/wave); f16 mHC experiment reverted; warm decode 40.6-41.0 ms/step (24.4-24.6 t/s), warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok), cold prompt 380.5-457.3 ms, cold decode 50.5-55.0 ms/step.** The Q8_0 kernel only used 8/32 lanes for in_dim=256 (mHC up) and the IQ/extra-IQ kernels 16/32 for in_dim=512 (MoE down); new small-in_dim paths (4 rows/wave for Q8_0 nblocks<=8; 2 rows/wave for IQ nblocks<=2, half-wave shared-memory reductions, grid changes in `dispatch_gemv`/`dispatch_gemv_extra`) saved ~1 ms (gdn_ffn 25.8->25.2, moe 12.0->11.8) — these kernels are conversion/compute-bound too, not just lane-bound. An f16 mHC experiment (`gemv_f16`, f16 copies of 80 mHC down/up matrices, +680 MB VRAM) regressed to 246 ms prompt / 43.5 ms decode, load 10.5 s, and drifted logits (top-1 17.573 vs 17.591; 5th token changed) -> reverted completely. Final: cold `run` x3 prompt 457.3/398.7/380.5 ms (91.5/79.7/76.1 ms/tok), decode 51.4/50.5/55.0 ms/step, prompt+gen 0.87/0.80/0.82 s; bench run0 prompt 391.5 ms (78.3 ms/tok), gen 50.1; warm bench prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; serve 0.847 s cold / 0.561 s warm. Profile (traced ~46.1 ms): gdn_ffn 25.2, qsa_proj 2.83 + qsa_host 0.7, ffn 2.0, moe 11.8, head 2.24, ple 1.0. vs llama GPU: cold prompt 4.7-5.8x, warm prompt 1.40-1.43x, decode 3.42-3.45x, cold total 3.7-4.1x, warm total 2.24-2.28x. vs llama CPU-only: cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x / total 1.27-1.41x faster; warm prompt 1.44-1.50x, decode 2.51-2.67x, total 1.95-2.03x faster. Ids 8/8; logits 17.591295/16.203794/16.121710/15.904131/15.318512; workspace green; GPU oracle 11.91 s; CPU oracle 46.32 s. round 92 done: all-device MoE/attention blocks, GPU MoE reduce + shared gate, combined expert gate/up GEMV, fused GDN attn+FFN submit; warm decode 41.7 ms/step (24 t/s), warm prompt 235 ms (47 ms/tok), cold prompt 384-464 ms, cold decode ~51 ms.** Attention blocks (`gdn_blk_dev`/`wo_out`) and MoE output (`moe_out_dev`) stay on device; combine reads them directly (no block D2H/U); FFN mixed stays in `mhc_mix_dev` for router + MoE gate/up; new `silu_mul_multi` (1 dispatch, 8 experts+shared) and `moe_reduce_mix` (weighted sum + shared-expert sigmoid gate, shared gate vectors on GPU) make MoE all-device; expert gate|up are contiguous/same type so one `[2*ff]` GEMV per expert (8 instead of 16 dispatches); `gdn_mix_pipe(..., ffn_mats)` fuses GDN attn -> combine -> FFN mHC -> router in one submit (30 fewer submits). Numbers: warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.575-0.580 s; cold `run` x3 prompt 384.1/388.1/464.1 ms (76.8/77.6/92.8 ms/tok), decode 51.3/61.9(outlier)/51.0 ms/step, prompt+gen 0.79/0.88/0.87 s; bench run0 prompt 383.6 ms (76.7 ms/tok), gen 51.5; serve 0.849 s cold / 0.576 s warm. vs llama GPU (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444 prompt, 140.3 decode; warm 1.27 s, 64.4-65.8, 140.1-140.3): cold prompt 4.7-5.8x, warm prompt 1.37-1.40x, decode 3.34-3.36x, cold total 3.6-4.1x, warm total 2.19-2.21x. vs llama CPU-only: cold prompt 1.12-1.40x slower; cold decode 2.0-2.1x / total 1.25-1.43x faster; warm prompt 1.40-1.46x, decode 2.45-2.60x, total 1.90-1.97x faster. Ids 8/8; logits 17.591297/16.203796/16.121716/15.904131/15.318514; workspace green; GPU oracle 11.97 s; CPU oracle 45.38 s. round 91 done: device-resident residual + GPU mHC combine/norm cache, fused QSA `wo`, fused head (combine+head mHC+lm_head); warm decode 46.1 ms/step (21.7 t/s), warm prompt 260 ms (52.0 ms/tok), cold decode 55.3-55.6 ms/step.** `mhc_res` is now device-local (+`res_host` staging); all HC norms and the head norm live in one GPU buffer; `mhc_combine` runs on GPU and is fused into the next attn/ffn submit (standalone only at the PLE boundary); QSA `wo` GEMV runs inside the combine+ffn submit (attn output 4096 = 2*hidden in `wo_in`, writes device `wo_out`); `finish_head` runs combine + cached-norm head mHC (down -> `mhc_lo` -> up -> `mhc_mixed`) + lm_head in one submit. `INF_QWEN4_PROF=1` prints one per-token stage line (attn ~26.7, moe ~12.8, ffn_mix ~9.0, head ~2.25, ple ~1.1 ms with prof; step 52.1 ms traced vs 46.1 ms untraced). Note: first attempt kept `mhc_res` host-visible -> GPU PCIe reads/writes regressed warm to 313 ms prompt / 57.7 ms step; making it device-local fixed it. Also noted bench run0 cold-gen variance (56.7-67.4 ms/tok; cold prompt 409.7-498.2 ms). Final: cold `run` x2 prompt 498.2/421.2 ms (99.6/84.2 ms/tok), decode 55.3/55.6 ms/step; warm bench prompt 259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 s; bench run0 prompt 409.7 ms; serve req0 0.917 s cold, req1 0.648 s warm. Ids 8/8 match llama CPU-only; logits `17.591293, 16.203793, 16.121712, 15.904131, 15.318510`; workspace green (43+7 ignored, gguf 7, model 1, serve 6, tokenizer 2); GPU oracle 12.09 s, CPU oracle 45.48 s. round 90 done: GPU-vs-GPU baselines, single-submit MoE (gate/up + GPU SiLU + down, merged copies), fused attn mHC+GDN/QSA submit, lazy host dequant; GPU-vs-GPU llama now beaten on every metric.** Same-window llama b13413 GPU configs: `-ngl 99 -t 16` and user-style `-ngl 42 -lm auto -c 4096 -t 8 -tb 16 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` are equivalent: cold req0 wall 3.19-3.25 s (prompt 433-444 ms/tok, decode 140.3 ms/step), warm req1 wall 1.27 s (prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step), ids ending 524 (Vulkan near-tie). Qwen4 final: cold `run` prompt 419-512 ms for 5 (83.9-102.4 ms/tok; median ~99), decode 57.3-57.8 ms/step (17.3-17.5 t/s), prompt+gen 0.88-0.98 s; warm `bench` prompt 270.6-273.7 ms (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode 47.9-48.5 ms/step (20.6-20.9 t/s), total 0.66-0.70 s; serve req0 0.936 s cold / req1 0.675 s warm; load 9.0-9.2 s (lazy host dequant: host dense 0 MiB vs 4,948 MiB CPU). **Vs llama GPU**: cold prompt 4.2-5.3x faster, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x. **Vs llama CPU-only** (same window: `-t 8` 68.49/102.94, `-t 16` 66.33/108.34 ms/tok, wall 1.10-1.13 s): cold prompt 1.22-1.49x slower (cache misses), cold decode 1.78-1.89x faster, cold total 1.13-1.28x faster; warm prompt 1.21-1.27x faster, warm decode 2.14-2.26x faster, warm total 1.6-1.7x faster. Ids `[11751,13,561,6511,314,9338,369,11751]` 8/8 match llama CPU-only; logits `17.591293, 16.203793, 16.121712, 15.904129, 15.318512`. Tests: engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 11.99 s, CPU oracle 45.39 s; workspace green. Also added `docs/QWEN3.8_FLASH_NEXT.md` (same family, 48L/2560h/512 experts/top-10, PLE layer 2, ~66-84 GB GGUF; not on disk, RAM/VRAM-tight here) and recorded Muse-Glimmer status (CPU AVX2; short run 1196.5 ms prompt / 359.6 ms/step, p2/Dflash r81 numbers). round 89 done: GPU router + GPU PLE + load pre-warm; Qwen4 now beats llama.cpp CPU-only end-to-end (decode and prompt+gen, cold and warm) and on warm prompt; goal complete.** Router F32 GEMV runs inside the ffn mHC submit (`gemv_f32` reading `mhc_mix`, removing ~15-20 ms/tok of host matvec); full PLE pipeline on GPU (key/value f32 GEMVs 83 MiB, grouped RMSNorm, gate, gated norm, dilated conv + SiLU + residual; BF16 conv weights — `ple_conv_add` reads BF16 pairs; state on device, reset in `reset_gdn`); load-time pre-warm (`prefill(&[0])` then `reset()`, mirroring llama-server warmup) removes first-use descriptor/shader cost. Oracle GPU vs CPU maxdiff 1e-6; ids `[11751,13,561,6511,314,9338,369,11751]` **8/8 match llama CPU-only**; logits `17.591293, 16.203794, 16.121710, 15.904132, 15.318511`. Same-window llama CPU-only: `-t 8` wall 1.103 s, prompt 68.49 ms/tok (14.6 t/s), decode 102.94 ms/step (9.71 t/s); `-t 16` wall 1.134 s, prompt 66.33 ms/tok (15.08 t/s), decode 108.34 ms/step (9.23 t/s). Ours: **cold single query** prompt 472.9-475.7 ms (94.6-95.1 ms/tok, 10.5-10.6 t/s), decode 66.2-66.6 ms/step (15.0-15.1 t/s), total 1.00-1.01 s; **warm steady state** prompt 312.4-312.8 ms (62.5-62.6 ms/tok, 16.0 t/s), decode 55.4-55.5 ms/step (18.0 t/s), total ~0.75 s. Verdict vs best llama: cold prompt 1.38-1.43x slower (expert-cache misses), cold decode 1.55-1.64x faster, cold total 1.09-1.13x faster; warm prompt 1.06-1.10x faster, warm decode 1.86-1.95x faster, warm total 1.46-1.50x faster; vs `-ngl 99` (458/160.6 ms/tok) 4.8-7.4x prompt / 2.4-2.9x decode faster. Tests: engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 14.0 s, CPU oracle 45.6 s; serve multi-request verified (0.77 s warm wall). round 88 done: Qwen4 GPU pipelines for GDN + mHC, PLE parallel, 64-slot expert cache; decode now beats llama CPU-only, prompt still slower — goal stays active.** New `qwen4_gpu` pipelines: mHC read in one submit (grouped RMSNorm + down GEMV + SiLU/inject + up GEMV + gated mean), full GDN layer in one submit (qkv + beta/alpha GEMVs, `q35_conv`, `q35_delta`, `q4_gnorm`, ssm_out; f32 aux conv/dt/a/norm + conv/delta state resident in VRAM), PLE key/value parallel on host (`matvec_rows`), expert cache 64 slots/layer (2,887 MiB; 96 slots failed the 4.23 GiB allocation). Oracle: ids `[11751,13,561,6511,314,9338,369,11751]` — **8/8 match llama.cpp CPU-only** (`-ngl 0 -t 8/16`: same ids; step8 top5 11751 -1.094 / 524 -1.359; our GPU 11751 -0.980 / 524 -1.109); llama Vulkan `-ngl 99` differs at the step-8 near-tie (524). Timing (2 runs): prompt 485.7/495.7 ms for 5 tok = **97-99 ms/tok** (10.1-10.3 t/s), decode 790.8/800.9 ms for 8 = **98.8-100.1 ms/step** (10.0-10.1 t/s), total 1.28-1.30 s. **Baseline correction:** best llama on this machine is CPU-only: `-ngl 0 -t 8` prompt 70.31 ms/tok (14.22 t/s), decode 103.81 ms/tok (9.63 t/s), wall 1.128 s; `-t 16` prompt 66.16 ms/tok (15.12 t/s), decode 107.34 ms/tok (9.32 t/s), wall 1.139 s. So vs best llama Qwen4 is **decode 1.04-1.07x faster, prompt 1.4x slower, prompt+gen ~1.13x slower** (not yet faster overall). `--spec-type draft-mtp` in b13413 produces wrong tokens on this IQ3_XXS model (both -ngl 0 and 42) and is excluded. Previous rounds 86/87 "faster than llama" was vs `-ngl 99` (llama with expert spill); corrected here. Tests: engine 43 + 7 ignored; CPU oracle 46.2 s; GPU oracle 14.4 s; workspace green. round 87 done: Qwen4 wired through Runner/Session/CLI — `run`, `bench`, `serve`, `chat` all work; same-window faster than llama b13413 `-t 16` on prompt (2.65-3.2x), decode (1.30-1.33x) and prompt+gen total (1.85-2.08x).** `Qwen4Cpu` gained `prefill`/`decode_token`/`logits`/`pos`/`set_pos`/`max_ctx`; `Runner::Qwen4` in `runner.rs`; `Session::open` detects `qwen4exp` from the GGUF before the dense/Muse/qwen35 dispatch and `open_qwen4` builds the session (ctx default 16384 clamped native; spec off only; full prompt replay per call because GDN/QSA state has no rollback/snapshot). CLI `run` early qwen4 branch removed: `run` goes through `Session` (sampling/stop/`--dump-logits`); `bench`, `serve` and `chat` use Session too. Tokenizer strips `{%- generation -%}`/`{%- endgeneration -%}` and falls back to built-in ChatML for qwen4 Jinja until its method calls are supported. Evidence: run oracle ids unchanged `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2 near-tie), prompt 643.6 ms (7.8 t/s), gen 1000.2 ms/8 (125.0 ms/step, 8.0 t/s); bench prefill 717-863 ms/5 (5.8-7.0 t/s), gen 121-123 ms/tok (8.1-8.3 t/s); serve completion 5 prompt (869 ms) + 8 gen (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital of France is Paris`; chat (ChatML fallback) 18 prompt tok 2788 ms + 4 gen 434 ms. Same-window llama b13413 `-t 16`: prompt 2291.8 ms/5 = 458.4 ms/tok (2.18 t/s), decode 1123.9 ms/8 = 160.6 ms/tok (6.23 t/s), wall 3.47 s. Tests: workspace engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2; CPU oracle 46.6 s, GPU oracle 14.1 s. round 86 done: Qwen4-35B-A3B is faster than llama.cpp b13413 on both prompt and decode.** Dense projections (mHC 4/layer, GDN 3x30, QSA 6x10, head mixer 2) now run on Vulkan from a 1,173 MiB resident buffer (`dense_batch`: GDN qkv+beta in one submit, QSA 5 projections in one submit); routed+shared MoE batched (18 gate/up GEMVs in one submit, 9 down GEMVs in one submit) with slot-bound descriptor sets; 32-slot/layer VRAM expert cache (1,444 MiB, LRU) avoids re-copying repeated experts from the host arena (~44% hit rate at 16 slots on the 5-token prompt); GPU offload is now the **default** (`INF_QWEN4_GPU=0` forces CPU; `open_cpu`/`open_gpu`). Default CLI oracle prompt ids `[760,6511,314,9338,369]` -> ids `[11751,13,561,6511,314,9338,369,11751]` unchanged (7/8 exact, 8th top-2 near-tie); logits 17.591297/16.203793/16.121712/15.904122/15.318514. Timing (2 runs): prompt **847/894 ms** for 5 tokens = 169-179 ms/tok (5.6-5.9 t/s) vs llama `-t 16` 391.3 ms/tok (2.56 t/s) -> **2.2-2.3x faster**; decode **984/997 ms** for 8 = **123-125 ms/step** (8.0-8.1 t/s) vs llama 141.35 ms/tok (7.07 t/s) -> **1.13-1.15x faster**; prompt+gen 1.83-1.89 s vs llama 2.95 s -> **1.56-1.61x faster**; cold ready ~10.3 s (2.4 s CPU dense + 7.9 s GPU) vs llama ~14 s warm / ~49 s cold. Stage profile trace: attn 0.07 s, ffn_mix+head 0.01 s, MoE 0.06-0.08 s, PLE 0.01 s. GPU oracle test 14.2 s, CPU oracle test 46.5 s; workspace tests engine 43 + 7 ignored. Remaining: Runner/Session/serve/chat/bench wiring. round 85 done: Qwen4 GPU offload for routed/shared MoE + Q6_K head.** New `qwen4_gpu.rs` (`Qwen4Gpu`, opt-in `INF_QWEN4_GPU=1`; `Qwen4Cpu::open_gpu` for tests): all expert tensors copied to an imported host arena (11.28 GiB, 120 tensors, ready 5.8 s), 8 selected experts per layer DMA-copied to a 10.3 MiB VRAM scratch and run through the existing `gemv_*` / `gemv_iq_extra` kernels (all 13 quant types); Q6_K head (397.9 MiB) and 40 shared experts (127.5 MiB) resident in VRAM. Host keeps orchestrating mHC/GDN/QSA/PLE and routes only MoE + head to GPU. GPU oracle: ids unchanged `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2 near-tie), logits 17.591293 vs CPU 17.591288; CLI prompt 5.66 s (5 tok, 1.13 s/tok), gen 7.48 s (8 tok, **0.93 s/step**) vs CPU parallel 16.45 s / 2.97 s/step and llama `-t 16` 391/141 ms/tok; still ~6.6x slower per decode step. Stage profile: **attn (mHC+GDN/QSA) 0.72-1.02 s**, ffn_mix+head 0.14-0.18 s, MoE 0.15-0.17 s, PLE 0.01 s. Bug fixed: scratch slot must be selected-slot `k`, not expert id `ex` (OOB scratch caused 60+ s stalls). GPU ignored oracle test 24.1 s passes; workspace green; tests engine 43 + 7 ignored. round 84 done: Qwen4 CPU forward parallelized (bit-identical).** Row-parallel f32 matvecs (`matvec_rows_par`, rows independent so same per-row f32 order; `INF_QWEN4_THREADS` default all logical CPUs up to 16) for GDN/QSA/head/mHC; routed MoE experts run on 8 scoped threads; `Qwen4Cpu` uses parallel mHC read/head and head matvec. CLI oracle run: wall 70.3 -> **43.5 s**; 5-token prompt 28.0 -> **16.45 s** (3.29 s/tok); 8 gen 39.0 -> **23.76 s (2.97 s/step)**; ids bit-identical (7/8 exact, 8th top-2 near-tie), first-token logits unchanged. Stage profile (16 threads): attn 0.68 s, ffn_mix+head 0.30 s, **MoE 2.41 s** (unchanged from 1 thread: per-expert scalar dequant+matvec, 8 workers, memory/dequant bound); 1-thread step was 3.89 s (attn 1.01, ffn_mix 0.45, moe 2.41). Still ~8x slower prompt-token and ~21x slower decode than llama b13413 `-t 16` (391 ms/tok prompt, 141 ms/tok decode); GPU engine is required for the speed goal. Oracle test 75.3 -> 46.0 s; tests engine 43 + 6 ignored, model 1. round 83 done: Qwen4 CPU forward works end-to-end.** `Qwen4Cpu` (new `qwen4_cpu.rs`): dense weights dequantized to f32 (4,948 MiB, 2.4 s), selected MoE experts dequantized on demand from the mmap, full layer graph (embed -> PLE@layer1 -> mHC-attn -> GDN/QSA -> combine -> mHC-ffn -> MoE -> combine -> head mixer -> lm_head Q6_K). llama oracle `The capital of France is`: prompt ids [760,6511,314,9338,369]; generated first 7 ids exact `[11751,13,561,6511,314,9338,369]`; 8th is a near-tie (`11751` -0.980 / `524` -1.109 ours vs llama `524` -0.749 / `11751` -1.549); top-5 logprobs on steps 1-7 within ~0.1-0.2. CLI `run` handles qwen4exp via the CPU backend (greedy only): p2-short 5-token prompt 28.0 s + 8 gen 39.0 s (4.87 s/step), 70.3 s wall; `--dump-logits` top5 first token `11751 17.591 / 31586 16.204 / 1259 16.122 / 3750 15.904 / 7201 15.319`. Ignored oracle test passes (75.3 s). Not yet faster than llama (llama b13413 `-t 16` prompt 391 ms/tok, decode 141 ms/tok; `-t 8` prompt 1255 ms/tok, decode 141 ms/tok); GPU Qwen4Engine + Runner/Session wiring next. Tests engine 43 + 6 ignored, model 1. round 82 done: Qwen4 bring-up foundations (config rope/kpool, head mixer ref, extra-IQ dispatch helpers, llama reference oracle); still no Qwen4 forward engine. `Qwen4Config` parses `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0] and derives `kpool` 4; `mhc_head_mix` CPU ref added/tested; `iq_extra_ty_code`/`extra_iq_table_bytes`/`dispatch_gemv_extra` added for IQ2_XXS/IQ2_XS/IQ1_M; llama b13413 server reference captured (`The capital of France is` -> `[11751,13,561,6511,314,9338,369,524]`, logprobs; load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok; blk.40 ignored) in `docs/QWEN4_ORACLE.md`. Tests engine 43 + 5 ignored, model 1. round 81 done: Muse now beats llama on prompt (1.19×) and qwen35moe grouped prefill beats llama too. Muse block-major pre-biased Q8_K layout (`q1b[b][t][256]`, contiguous 256-byte token slices per K-block instead of 6.6 KiB-strided; bit-identical math; `INF_MUSE_TILE_R` optional) cut p2 55-token prompt **4.11 → 3.42 s** (4 runs 3.37-3.43); same-window b13565 llama 3 runs 4.090/4.093/4.090 → **1.19× faster than llama** (short prompt 1.18 s vs llama 1.69-1.70 = 1.44×); p2 base 16-gen 6.88 s, DFlash k14 wall prompt 3.68+gen 2.03 s (14/14, ids exact), prompt-lookup gen 2.35 s (15/15); greedy parity 4/5 unchanged. qwen35moe grouped routed MoE validated: fixed `moe_group_down_iq.comp` IQ3_XXS decode (had IQ3_S layout; now d/qs/aux 4-byte 7-bit signs + grid tab+32), made default on (`INF_Q35MOE_GROUP=0` opt-out); p2 prompt **1.92-1.97 s** vs llama b13413 same-window **2.07 s** = **1.05× faster**, gen 0.66 s vs 2.63 s = **4.0×**, total 1.79×; short/p2/MTP k4 ids exact. Qwen3-30B-A3B IQ3_XXS remains **5.6× faster prompt / 5.2× faster decode** than llama (~0.73 s prompt, 28-29 ms/step vs 4.10 s / 149-153 ms). Qwen4-35B-A3B still has **no forward engine** (llama b13413 runs it at 0.45 tok/s locally; 4-7 round bring-up plan documented); repo pushed to GitHub (`number782/inferdna2`, SHA-256 object format, 588 files 4.2 MB, personal identity scrubbed); r/LocalLLaMA read via Wayback snapshots (Qwen4 GSQ-RCO/quant/llama.cpp findings in `tools/ref/r81_reddit_scout.md`). round 80 done: quiet-window re-measure + serve spec/image robustness. Warm p2 55-token prompt median **4108.9 ms** (n=6, 4035-4281) vs same-window b13565 llama median **4087.0 ms** (n=4, 4077-4091) = **1.005x** (confirms round-79 parity; first run after 7.5 h idle cold 24.6 s while weights are re-read from disk/page cache, warm runs 4.0-4.3 s). Fine `INF_MUSE_PROF2` timers: qkv qnorm 5/qquant 12/qproj 555-667/qpost 20; wo wquant 9/wgemm 309-350/wpost 5; ffn fnorm 4/fquant 11/fgu 2003-2431/fsilu 23-31/fqact 32-38/fdown 923-1187/fpost 5 ms. Q4_K×Q8_K K/V AVX2 kernel implemented (`q4k_dot_q8k_avx2`/`gemm_q4k_q8k_batch`, fast test): opt-in `INF_MUSE_Q4K_Q8K=1` only, because Q8_K activations flip `primes` token 9 back to old-many ids (`...1102,954,1660`) vs llama (`...589,3321,7186`) — default stays f32 activation parity (4/5 vs b13565; short anomaly). Serve `--spec` verified (flags already accepted; help updated): DFlash2 p2 first 6.43 s / repeat 6.08 s (reuse disabled while drafting; text exact), short 5.39 s; prompt-lookup p2 first 6.73 s / repeat **2.40 s** (`cached_tokens: 55`, exact). Serve image+snapshots regression: 64x64 first 26.72 s (prompt 170) -> repeat **3.08 s** (cached 170) -> follow-up **5.16 s** (197/170 cached), outputs identical to round-76 (` to=self<|message|>Describe this image in one`, follow-up ` to=self<|message|>We need to parse conversation`), plain text 2.56 s (155/128 cached). Ignored `dflash_long_ring_smoke` passes: base=2049 (>2048 SWA ring wrap), inject 2049 synthetic taps 6.36 s, draft block 0.86 s deterministic `[2599,19925,3224,195043]`. Tests engine **41 + 5 ignored**, gguf 7, model 1, serve 6, tokenizer 2; flow 13 fast 0 gaps; round 79 done: Muse prompt prefill reaches llama parity: parallel Q8_K row quantization + hadd-tree tiled epilogue (microbench 897.7/920.1 GFLOPS vs 517/471 many) -> p2 55-token prompt **3.91-4.12 s quiet** vs same-window b13565 llama **4.06-4.07 s** (**~1.00x**, was 1.20x round 78 / 1.65-2.2x round 77 / 2.5-2.7x round 70); profile ffn 2.88-3.03 (was 3.45), qkv .65, wo .29-.35, attn .039, other .049 s; p2 base 16-gen wall 11.7 s (prompt 4.15, gen 6.39), DFlash k14 wall 10.8 s (prompt 4.33, gen 2.49, 14/14), prompt-lookup k8 gen 2.40 s (15/15), short 1.27 s; serve snapshot/prefix-reuse regression pass (completion first 4.13 s -> repeat 2.95 s cached 6; chat 153-tok first 13.47 s -> repeat 3.09 s cached 153 -> follow-up 178 tok/cached 153 5.07 s); added fast quantize_q8k_rows test + serve regression log; tests engine **40 + 4 ignored**, gguf 7, model 1, serve 6, tokenizer 2; flow 13 fast 0 gaps; round 78 done: Muse prompt prefill tiled IQ3_XXS×Q8_K AVX2 GEMM (row tile 16 rows, 8-token YMM accumulators, pre-biased q1/q8, per-block bias correction, SIGNS/GRID unpack AVX2) + parallel main-thread norms/attention/SiLU + post-hoc snapshot capture + batch 64: p2 55-token prompt 7.1-7.8 quiet / 10-11.5 loaded -> **4.7-5.1 s loaded** (b13565 llama 4.06-4.20 s same window = **1.20x**; kernel microbench 800-856 GFLOPS vs 516-525 many, 1.5-1.8x; ffn_down 1.82x); p2 base 16-gen 6.43 s gen, DFlash k14 gen **2.41 s** (2.67x, 14/14), prompt 5.12 s, wall 11.5 vs 12.4; prompt-lookup k8 gen 2.43 s (15/15); fixed worker-panic deadlock (`INF_MUSE_BATCH>16` + no snapshots OOB), `MusePool` catch/re-raise, snapshot smoke test; tiled vs many 1e-7 GEMM rounding amplifies to up to 0.53 logit diff; greedy ids match on 4/5 varied text prompts and on `primes` tiled matches b13565 while many doesn't; image64 4th token flips 2991->51212 (near-tie; `INF_MUSE_TILED=0` keeps old kernel); round 77 done: Muse DFlash2 draft runtime + Session `--spec draft` (greedy, target-exact): p2 16-gen ids exact, 14/14 drafts accepted, gen 9.51 -> 3.34 s (2.85x), n20 12.12 -> 5.85 s (2.07x), n8 2.30 s; short exact but slower (2/9 accepted; reference also slower); flow now 13 fast + 0 gaps (`gaps: none`, `next: none`); round 76 done: Muse vision complete end-to-end (CLI run/chat + serve `image_url` data:/file:/path with image cache + multi-turn history, prompt/date helper, 896x448 non-square parity vs b13565; flow 12 fast + dflash2 only gap); round 75 done: Muse vision CPU path (CLI run/chat --mmproj/--image): CPU CLIP vision tower (muse-glimmer-1.5) + smart_resize/LANCZOS/normalize + patch conv w0+w1 + 2D RoPE window/full 50-layer ViT + pixel-shuffle + adapter + image-embedding injection; 896x896 -> 1024x6656 emb in 37-48 s (llama b13565 45.5-45.6 s); numerically checked vs b13565 encode dumps (projected corners <=0.011, sum 0.02%; after_posemb/pre_ln <=5e-5) and end-to-end 16-gen text matches reference exactly; serve image_url + non-square/Lanczos exactness + date line open; Muse DFlash2 Q4_K_M draft downloaded (1.755 GiB, sha256 verified) but runtime missing); round 74 done: batched Q5_K LM-head kernel for Muse verify (`q5k_dot_q8k_many_avx2`: 176-byte block decoded once per 4-row group, head read once per verify; k8 verify 1.72 -> 1.54 s, k8 16-gen 4.01-4.18 -> 3.73-3.80 s, ids exact; serve repeated 3.7-4.0 s; q5k-many unit test); round 73 done: Muse prompt-lookup speculation (`verify_drafts` batched greedy verify; p2 16-gen decode 9.2-9.7 s -> 5.0-5.3 s k4 / 4.0-4.2 s k8 = 1.8-1.9x / 2.3-2.6x; 14/14 & 15/15 accepted; ids exact max-new 1..24 & stop-id; serve repeated p2 13.9 -> 4.0 s; vision/DFlash2 probes: b13565 CPU vision works 47-63 s encode, Muse DFlash2 draft exists online but runtime missing); round 72: tiled-lite prompt kernel rejected (no gain) + probes; round 71 done: Muse shared-decode many-token IQ3_XXS prefill kernel (p2 prompt 9.09 -> 7.1-7.8 s, A/B median M4 10.0 -> many 7.82 s = 1.28x) + Muse KV snapshots/prefix reuse (serve identical 6 cached/0 ms, extended 9 cached/4 new, chat turn2 142 cached/21-25 new; snapshot 15.1 MiB at 142 tok, 416 MiB at 4096); round 70 done: Muse-Glimmer-1.5-30B text-decoder CPU backend (AVX2 Q8_K/IQ3_XXS/Q4_K/Q5_K, NORM RoPE + 3:1 SWA/gated attention, M4 batched prefill, Windows EcoQoS fix; exact greedy ids vs llama.cpp; short prompt 1.70 vs 1.84 s, decode ~445 vs 392 ms/forward, p2 prompt 9.09 vs 2.87 s = 3.2x slower than llama tiled GEMM; vision/DFlash2 open); round 68 done — qwen35moe host-imported expert arena + direct DMA: p2 prompt 2887 -> 2214 ms (24.4 t/s), decode 59.1 -> 41.5 ms/step (24.1 t/s); vs llama same window read gap -49% -> -30%, write +391%; ids exact. Round 67 added the engine flow/capability registry + `inferdna2 flow/plan` (`docs/ENGINE_FLOW.md`). Was: round 66 — qwen35moe chunked layer-major batched prefill: prompt 3995 -> 2887 ms (1.38x, 18.7 t/s), read gap vs llama -66% -> -49%, write +187% unchanged.** MoeBatch (16 rows: bx/bxn, projections, router host read, shared-expert GEMMs+SiLU+per-row shexp_add); per layer one submit runs batched attention/GDN (q35 shaders count=m) + post-norm + router + batched shared expert for all m tokens; routed MoE per token via MoeRowSets (byte-offset bindings, no row copies) with double-buffered staging (submit_async token t, stage t+1 while GPU runs t, wait_fence); parallel fill_staging (4 threads when >=3 misses); HOST_CACHED staging; prefill/prefill_with_snapshots batch path (chunks end at snapshot points, snapshots pos16/32/48 verified; token fallback when mtp_active or 1 token); INF_Q35MOE_BATCH=0 disables; descriptor pool 1024 sets/4096 descriptors. Measurements default ctx p2 54-token 16-gen: batch prompt 2857.7/2925.7/2877.6 ms (18.9/18.5/18.8 t/s) vs token 3994.6/3995.3 ms (13.5 t/s) = 1.38x / -27.8% latency; decode unchanged 942.5-946.3 ms/16 (16.9-17.0 t/s, 58.9-59.1 ms/step); vs llama b13413 same window (read 1477-1484 ms = 36.4-36.6 t/s; write 169.8 ms/tok = 5.89 t/s): read -49% (was -66%), write +187%; long 162-token prompt batch 6891.3 ms (23.5 t/s) vs token 9480.7 ms (17.1 t/s) = 1.38x; ids exact p2/short/MTP k4 (10/7 accepted; p2 14/14). Workspace tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1); dense 8-gen ids unchanged; q4 plan 912/912, 0 missing. Remaining read gap: routed MoE ~0.66 ms/layer/token (~1.4 s) + cold chunk-0 staging ~0.6 s; next grouped/batched routed-MoE IQ kernels, faster staging, batch prefill for MTP-active rails. Round 65 final verification/status (docs/STRETCH_STATUS.md). Round 64 GDN GPU pipeline validation (1.05e-9). Round 63 verify snapshot trimming (62.8 vs 85.9 MiB). Round 62 QSA attention CPU ref. Round 61 MoE CPU ref. Round 60 per-layer expert cache 98 slots/layer. Round 59 QSA key-pool CPU ref. Round 58 GDN CPU ref. Round 57 QSA GPU score. Round 56 QSA scoring/selection CPU. Round 55 PLE GPU+table gather. Round 54 PLE CPU ref. Round 53 mHC GPU. Round 52 extra IQ GPU GEMV. Round 51 IQ dequant bit-exact. Round 50 qwen4exp config/plan+BF16+mHC ref. Round 49 qwen35moe MTP + Q3_K kernels (parity; 13/16). Round 48 dense checkpointed verify: p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41x), 32-gen 970.7/33.0 vs 1085.1/29.5 (1.12x). Round 47 dense MTP+prompt spec. Round 46 batched dense prefill 1119.8 ms/48.2 t/s vs 1828.7 token. Round 45 periodic snapshots+best LCP reuse. Prior: round 44 help; 43 boundary snapshots; 42 cache cap; 41 split GGUF; 40 fast snapshots; 39 chat reuse; 38 dual snapshots; 37 spec rejection+adaptive; 36 qwen35moe cache+chat template; 35 hybrid snapshot reuse; 34 one-submit; 33 LRU cache; 32 qwen35moe engine; 31 qwen35 engine; 30 qwen35 CPU backend; 29 rename; 28 CPU oracle; 27 IQ4_XS fix; 25 CPU-share. See §2.29–§2.73 and §5**
hot-expert preload; round 2: prompt-prefix KV cache with `cached_tokens` reporting
(chat/server continuation + repeat prompts); round 3: dense/attention-projection
GEMM rewrite (transposed X LDS tile + 2 tokens/thread) + grouped-GEMM LDS
experiment + stage profiler; round 4: grouped FFN **2-token broadcast** GEMM;
round 5: **transfer-queue DMA/compute overlap** (balanced ping-pong slot halves +
timeline semaphores) + decode stage profiling; round 6: **dense/attention GEMM
2×2** (16×32 tile, half the X-LDS loads/FMA), **decode transfer-queue overlap**
(two 4-expert halves), **expert-cache default 4608 MiB with the 4 GiB total-offset
cap removed** (31–32 slots/layer vs 29), and **default prefill chunk 512**;
round 7: decode weight-streaming kernels — q4_k GEMV/add and decode MoE gate/up
use word-load reuse (4× fewer W load instructions) + vec4 x loads; round 8: q6_k
word-load reuse — `gemv_q6_k` (lm_head ~255 MB, v) and `moe_down_accum_q6k`
(~495 MB) read qs bytes as 5-word windows via `pack4`; round 9: **value-based
final resident set** in the overlap prefill planner (keeps wanted hot/kept hit
experts instead of evicting them for cold long-tail misses; cold misses cycle
through a reusable pool; hot misses load last) — fixed the decode miss storm and
warm-run regression; **round 10: device-coherent router polling** (write_value
marker + host spin replaces fence wake latency per layer; fence fallback,
`INF_MOE_POLL=0`); **round 11: 16-token grouped FFN tiles** (`moe_group_gemm_
q4k_16t` / `q6k_16t`: 4 tokens/thread, W/dequant reused across 4 tokens, same
per-token FMA order, groups with count ≥12) — long-chunk prefill compute;
**round 12: GQA-shared q8 prefill attention** (`attn_prefill_gqa_q8.comp`: one
WG per (token, kv head, 4 q-heads), K/V loaded+unpacked once per kv head per
pos, q hoisted into registers; 4× less KV traffic; `INF_MOE_ATTN_GQA=0`
disables) — p16 attention 242 → ~97 ms; **round 13: 16×64 projection GEMM**
(`gemm_q4_k_n64.comp`: 4 tokens × 2 rows/thread, 16 tokens × 64 outputs/WG, W
byte 0.125/FMA and 4 dequant/16 FMA vs 0.25/0.5 in 16×32; same accumulation
order → bitwise identical; `INF_GEMM64=0` disables) — p16 prefill 2337 → 2229
ms (194 t/s); **round 14: 16×64 Q4_K grouped FFN tile**
(`moe_group_gemm_q4k_n64.comp`: 4 tokens × 2 rows/thread, 16 tokens × 64
outputs/WG; 0.5 X-LDS/FMA vs 1.0 in the 16×32 grouped tile; bitwise identical;
`INF_MOE_GROUP_N64=0` disables) for gate/up of big groups — p16 2227 → 2178 ms
(198.8 t/s); **round 15: expert-cache default 4608 → 5632 MiB** (36–37
slots/layer, auto-fit; 6144 gives the same 37) — fewer misses/DMA and less
decode time at every prompt; Q6 16×64 grouped tile tested and left opt-in
(32 accumulators, 3.5–5 % slower); chunk 512 re-confirmed vs 384; **round 16:
clean cold length matrix (108/216/432/864 tokens) + eager llama same window,
decode-sync headroom measured (≤0.7 ms/tok each for overlap and polling),
IQ3_XXS scoping (local IQ3_XXS models are non-Qwen3 architectures with 8+ quant
types → out of scope for this pass; block layout 98 B/256 confirmed); stopping
assessment; **round 17 (pass resumed): decode hot-protect cap**
(`protect_n = max(2, slots/8)` instead of all slots, leaving a dynamic pool;
`INF_MOE_PROTECT` overrides) + 2-rows/WG Q6_K down kernel — long-gen decode p2
64-gen 17.8 → 21.5 t/s, p8 19.7 → 22.4 t/s, miss upload −16–24 %; **round 18:
cache preload/tick experiments negative + decode breakdown** (FFN GEMVs ≈4.5
ms/tok, qkv GEMVs ≈8.8, head ≈3.0, host ≈0.3); **round 19: 4-row/WG Q4_K GEMV**
(`gemv_q4_k_r4` / `gemv_add_q4k_r4`, shared x loads, 4× fewer waves; bitwise
identical; `INF_GEMV_R4=0` disables) — small ~1 % decode gain; **round 20:
word-load qs + 3-word scale/min extraction in prefill Q4_K/Q6_K GEMMs**
(`gemm_q4_k_n64`, `moe_group_gemm_q4k_16t/n64`, `moe_group_gemm_q6k_16t`,
`moe_gate_up_silu_q4k`; bitwise identical; 8–16× fewer weight-load instructions)
— p16 prefill 2125 → 1841 ms (235 t/s), p8 1510 → 1375 ms (158 t/s), p2/p4
+8–17 % t/s, p8 8-gen decode 37.2 → 35.9 ms; **round 21: 8-token grouped
fallbacks** (`moe_group_gemm_q4k/q6k`, groups <12) word-load qs + 3-word scales
— p2 831/718 ms (66.2–76.6 t/s), p4 994/995 ms (109.7 t/s), p8 1364 ms, p16
1832 ms; small gains, pass complete; **round 22 (feature round): IQ3_XXS family
support** — `IQ3_XXS` / `IQ3_S` / `IQ2_S` grid/sign decode + `Q5_K`/`Q8_0`
kernels across dense GEMV/GEMM/dequant and MoE (experts, dense attn, embed,
lm_head) — verified vs llama.cpp on Qwen3-0.6B IQ3_XXS (32-gen ids exact; 5.6×
prefill, 1.17× decode) and a 30B-A3B IQ3_XXS model (all greedy ids exact;
prefill 2.8–4.6× and decode 5.2–5.8× vs eager llama; 64-gen 30–32 t/s).

**Round 23 (IQ prefill/profile pass + ERNIE-4.5-MoE):** 16×64 word-load IQ GEMMs
(`gemm_iq*_n64`) plus Q5_K/Q8_0 n64 and a calibrated IQ3_XXS profile cut 30B p16
prefill 3423 → 2106 ms (205.6 t/s), p8 2236 → 1367 ms, p2 1245 → 785 ms
(greedy ids unchanged); ERNIE-4.5-21B-A3B-Thinking (IQ3_XXS, 8.89 GB) is
supported with IQ4_XS/IQ4_NL and SentencePiece, matching llama.cpp token ids and
deterministic greedy prompts; 38-token chat prompt prefill 895 ms (42.4 t/s) and
128-gen decode 18.7 t/s (53.5 ms) vs llama 7.21 / 7.67 t/s.


**Measurement correction (round 10, updated round 12):** earlier "vs llama.cpp"
columns ran `llama-completion` with its **default mmap** load mode; its reported
`prompt eval time` includes lazy mmap/weight first-touch (~4–5 s fixed) inside the
prompt timer. With **`-lm none`** (eager RAM load, the tandem-style default; our
engine also preloads before the prompt timer) the round-13-window llama.cpp
numbers are: prefill **31.71 / 54.93 / 95.49 / 166.78 tok/s** at 55 / 109 / 217 /
433 tokens, decode **8.91 / 8.98 / 7.97 / 7.97 tok/s**. Fair steady-state
comparison, round 15: our prefill **61.2–68.1 / 97.1–97.7 / 143.2–143.3 /
202.9–203.2 tok/s** = **1.93–2.15× / 1.77–1.78× / 1.50× / 1.22×** (round 14:
1.83–2.0× / 1.70–1.71× / 1.45× / 1.20×; round 10 was parity 0.98× at p16 — rounds
11–15 moved p16 to 1.22× ahead); our decode **22.1–22.9 / 25.3–25.9 / 26.2–26.3 /
24.9–25.0 tok/s** = **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×**. Against default-mmap
llama
(one-shot CLI behavior, earlier windows) prompt-eval ratios were 4.9–5.3× / 4.4×
/ 3.3× / 2.5× and decode 1.9–2.6×. Dense 0.6B: prefill **~1050–1060 tok/s on
p2**, decode **228 tok/s** (was 107). All greedy ids unchanged. Raw evidence:
[M6_VALIDATION.txt](M6_VALIDATION.txt).

> **Measurement caveat:** most of this round ran while Guild Wars 2 (`Gw2-64`) was
> using the same RX 6600M (≈16% 3D + copy engine, ~1.1 GiB VRAM), which cut PCIe
> *upload* from 7.0 to 5.3–5.8 GB/s (download stayed 7.0; VRAM copy 119–150 GB/s; fp32
> ALU 4.4 TFLOPS unchanged) and reduced available VRAM. All numbers below compare
> our engine and llama.cpp in the same window under that contention; a clean idle
> re-baseline is still to do. Earlier M3/M4 absolute numbers (13.1 decode / 9.7
> prefill) were measured on an idle GPU.

## 1. Gufo survey (prior art)

Checked [gufo-org/gufo](https://github.com/gufo-org/gufo) (MIT; C++/HIP + Rust
components; AMD Strix Halo `gfx1151`, 128 GiB unified memory, one model per use
case). Details in [PRIOR_ART.md](../PRIOR_ART.md) §2.10. Not runnable on our 8 GiB
`gfx1032` Vulkan card, and its speeds (Qwen4-35B-A3B Q4 ~125 tok/s decode, ~3,300
tok/s prefill) are unified-memory, all-experts-resident numbers — not comparable.
Ideas adopted/queued:

- **Host-planned grouped MoE prefill** (their "routed MoE tiles planned from host
  per-layer expert counts") → implemented now (§2).
- **Quality-first rule** ("an optimization that changes the output isn't one") →
  every change validated with exact greedy ids + logits checks.
- **Prompt-prefix checkpoint cache** for coding agents (their 101K-token second
  turn: 280 s → 2.4 s) → designed, implementation next (§Next).
- **Speculative decoding** (DFlash2/MTP, n-gram prompt lookup) & **SSD expert
  streaming** → deferred; Qwen3-30B-A3B has no MTP head, n-gram lookup only helps
  repetitive text; SSD tier only matters for >96 GB expert sets.
- **Benchmark methodology** (prefill/depth matrix, medians) → noted for `inf bench`
  upgrades; current validation uses 13/55/109/217-token fixed prompts.

No Gufo code or text was copied; attribution added to NOTICE /
THIRD_PARTY_LICENSES.

## 2. What was implemented

### 2.1 Grouped/chunked MoE prefill (`crates/inf-engine/src/moe.rs`, new shaders)

Replaces token-by-token prefill for prompts ≥ 24 tokens (`MOE_GROUP_MIN`); shorter
prompts and `--moe-chunk 0` keep the old path. Chunk default **256 tokens**
(`--moe-chunk N`; scratch ≈ 20 MB VRAM at 256).

Per chunk of `m` tokens starting at `base_pos`:

1. **Embed** all `m` tokens into `x_batch[m][hidden]` (existing `dequant_row`).
2. **Batched attention + router** (`append_group_pre_attn`, dense-style kernels on
   the batch buffers): RMSNorm (`rmsnorm` count=m) → GEMM q/k/v (`gemm_q4_k`/
   `gemm_q6_k`; q/k Q4_K, v Q6_K on 30B) → **batched** `qk_norm_rope` (shader gained
   a token dimension: grid `(heads, m)`, position `base_pos+tok`) → `kv_store_both`
   (grid `m*n_kv_heads`) → `attn_prefill_{q8,q4,f16}` (causal over chunk + prior KV,
   GQA, one WG per head×token) → GEMM o-proj + residual add → FFN RMSNorm →
   **new `gemm_f32`** router GEMM `[m×2048] × [128×2048]^T` → copy `m×128` logits to
   host.
3. **Host routing/grouping**: top-8 softmax per token (calibration counts updated),
   build per-expert token lists `(token_index, weight)`; write them into host-visible
   coherent buffers; choose processing order = experts already cached **last**
   (protect them), misses **coldest-first** (smallest group first, so the most-used
   experts are loaded last and stay resident for the decode tokens that follow).
4. **Grouped expert FFN** (in one command buffer per layer, interleaved with the
   next layer's attention): for each non-empty expert group:
   - resolve slot (existing hit, or victim: not-needed-later → non-protected → LRU;
     direct DMA copies from the imported host arena when missing via `apply_copies`);
   - `gather_rows` the group's normalized input rows from `xn_batch` into
     `gx_batch`;
   - **new `moe_group_gemm_q4k`/`q6k`**: `8 tokens × 32 outputs` tile (256 threads,
     one output/thread, K multiple of 256, transposed `[K][8]` X tile in 8 KB LDS;
     thread mapping `ti = tid & 7`, `oi = tid >> 3` so the 8 token lanes share each
     weight address/broadcast and token lanes hit consecutive LDS banks) — gate and
     up GEMMs over the group;
   - `silu_mul` (in place on the gate buffer);
   - down GEMM over the group (Q6_K on 30B);
   - **new `moe_group_accum`**: `x_batch[idx[i]] += weight[i] * og[i]` weighted
     scatter-add.
   Each touched expert is loaded **at most once per layer per chunk** and its weight
   is reused across all tokens routed to it.
5. Last layer: final RMSNorm on the last token → `lm_head` GEMV → logits copy.

New kernels: `gemm_f32`, `moe_group_gemm_q4k`, `moe_group_gemm_q6k`, `gather_rows`,
`moe_group_accum`; `qk_norm_rope` is now batch-capable. New scratch buffers + ~25
descriptor sets; debug switch `INF_MOE_PREFILL=token|group` forces either path for
parity tests.

### 2.2 Calibrated hot-expert preload (`preload_hot`, Session open)

When a profile is loaded (`<model>.profile.json` or `--profile path`), the top
`slots_per_layer` hot experts of every layer are copied into their slots **once at
load** (≈4.5 GiB at the round-6 32 slots/layer default, less when the budget is
tighter), logged separately (`[profile] … preloaded N MiB … (one-time load)`); it
is not counted in per-token stats. With hot experts resident, grouped prefill
processes cached experts first (cached-first, round 5) and the LRU-ordered slot
halves overwrite non-hit slots before hit slots, so the hit/hot set stays resident
longest; decode starts from a warm hot set. `--profile ""` disables.

Effect (prompt B, 13 tokens, 32 generated, token path): hit **78.9%** vs 76.1%
(M3/M4 baseline without profile) and **75.2%** in a same-session no-profile run;
uploaded **221.5 MB/tok** vs 253.6 MB/tok (−12.6% DMA). This resolves the M5
finding: calibration now gives a measurable hit-rate/DMA improvement (the earlier
"no gain" was without preload; the one-time ~0.6–0.7 s / ~3.5–4 GiB preload is the
cost and is reported separately).

### 2.3 Prompt-prefix KV cache (round 2; Gufo-inspired)

`Session` now tracks the exact token sequence currently valid in the KV cache
(`kv_tokens`, positions `0..len`) and `generate` resumes from the longest common
prefix between the new prompt and that sequence (both dense `Engine::set_pos` and
`MoeEngine.pos` can resume; dense prefill already wrote `kv_store` before attention
and MoE grouped/token paths respect `base_pos`). At least the last prompt token is
always re-prefilled so the final prompt logits come from a fresh forward pass; if
the prompt is fully contained in the cached tokens, reuse is `prompt.len()-1`.
Positions after the reused prefix are overwritten by the suffix prefill before they
are read, so stale KV is harmless. After generation, `kv_tokens = prompt +
generated_tokens_actually_decoded` (the final sampled token is usually not decoded).

- `GenResult` gains `cached_tokens` and `prefill_tokens` (prompt tokens actually
  processed); `prefill_ms` measures only the suffix.
- **Chat and server keep the cache across turns/requests** (single-flight session).
  With the canonical Qwen3 chat template, the LCP with the previous turn's KV stops
  where the previous answer's content starts (the generation prompt had a
  `think` placeholder / template prefix after the assistant header that the next
  canonical prompt does not contain). So a chat continuation reuses **everything up
  to the last assistant header** — exactly Gufo's "checkpoint before the answer" —
  and re-prefills only the previous answer + the new turn, canonically. For
  `--think` the previous answer includes its reasoning; canonical means it is
  re-prefilled (unless the client re-sends the same tokens).
- **`run`, `bench`, `calibrate` stay independent**: `Session::reset()` (also clears
  the prefix cache) is called before each bench run / calibration prompt, and `run` is
  a fresh process. `bench` JSON rows include `cached_tokens`/`prefill_tokens`
  (0 / full prompt).
- **Server** usage now includes `prompt_tokens_details: {"cached_tokens": N}` (OpenAI
  usage convention); `prompt_tokens` remains the full prompt length. Streaming and
  non-streaming responses both carry it; `[serve]`/`[chat]`/`[inf]` log lines report
  `(X cached, Y new)`.
- **Speculation-safe rollback** (for a later n-gram speculative mode): since KV is
  position-addressed, rejecting drafted tokens is just `set_pos` + truncating
  `kv_tokens`.

Measured (same contended window): 30B `chat`, turn 1 prompt 18 tok cold 2453 ms;
turn 2 prompt 53 tok (**14 cached**, 39 new) 1613 ms; server dense: prompt 45 tok,
13 cached / 32 new 120 ms, immediate repeat 44 cached / 1 new **22 ms**; server 30B
repeat 47 cached / 1 new **139 ms** (vs 1390 ms with 13 cached / 35 new). On dense
0.6B the prefix-resumed turn-2 response is **byte-identical** to a cold canonical
run of the same messages; repeated requests are identical. Details §3.4.

### 2.4 Dense GEMM / attention-projection overhaul (round 3)

Stage profiling (`INF_MOE_PROF` / `INF_MOE_PROF_ATTN`, §2.5) showed the 30B
attention projections (`q/k/v/o`, dense `gemm_q4_k`/`gemm_q6_k`) were 1.53 s of the
p8 217-token prefill (93 % of attention+router, 38 % of total), while the attention
kernel itself was only 68 ms. Root cause: `gemm_q4_k`/`gemm_q6_k` staged the X tile
**token-major** (`xs[t*256 + e]`), so the 16 token lanes of a wave (sharing one W
row) all read the same LDS bank — a 16-way bank conflict on every X read — and each
thread dequantized its own W row per token.

Two changes (in `shaders/gemm_q4_k.comp`, `shaders/gemm_q6_k.comp`; bindings, push
constants and dispatch grids unchanged):

1. **Transposed X LDS tile** `xs[e*16 + t]` (256 K x 16 tokens): token lanes read
   consecutive banks; the two output lanes broadcast the same addresses. Staging
   uses `st = tid&15` (token), `sq = tid>>4` (element lane) so writes are
   conflict-free.
2. **2 tokens per thread** (128 threads, same 16x16 tile + 16-token padding): thread
   `tp = tid&7` computes tokens `2tp, 2tp+1` for output `oi = tid>>3`; each W byte /
   scale dequant is applied to both tokens, halving W traffic and dequant per FMA
   while keeping X reads at 1.0 LDS/FMA.

Result: 30B attention+router on p8 **1654 -> 400 ms** (4.1×; q/k/v/o GEMMs ~3.3×);
dense 0.6B prefill (same GEMMs) **275 -> 1008–1183 tok/s** (3.7–4.3×). Since each
output's K-accumulation order is unchanged, dense outputs are bitwise identical
(dense ids unchanged, `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`); 1-token
grouped logits (`19.070591` etc.) and p2/p4/p8/pB greedy ids unchanged.

### 2.5 Grouped FFN GEMM experiment (LDS-dequant) + stage profiler

- Replaced the grouped 8x32 broadcast kernels (256 threads, 1 token/thread,
  per-thread dequant, 1.0 X LDS read/FMA + W from global/L1) with a 128-thread,
  2-token/thread kernel that dequantizes the 32x128 W tile **once per workgroup**
  into 16 KB LDS and stages X transposed in 4 KB LDS (total 20 KB/WG), then runs
  2 tokens x 1 output per thread (1.5 LDS reads/FMA). A/B in the same window (old
  vs new, p2/p4/p8): old 1763/1694, 2527/2518, 4039 ms; LDS 1758/1691, 2516/2450,
  4007 ms — only ~1–2 % (the higher LDS-read ratio offsets the dequant savings at
  this occupancy; 20 KB/WG also limits WGs/CU). Kept (slightly better p4, parity:
  logits within 1e-4, ids unchanged); the old broadcast kernels are kept in
  `tools/ref/` for reference. The next FFN step is a 2-token **broadcast** variant
  (1.0 LDS/FMA + 0.25 W loads/FMA, 8 KB LDS) or 2x2 register blocking (1.0 LDS/FMA).
- **Profiler** (env-gated, diagnostic only; normal runs unchanged):
  `INF_MOE_PROF=1` ends the grouped FFN command buffer before the next layer's
  attention so FFN(+copies) vs attention+router GPU time can be separated and
  prints a `[moe-prof]` line; `INF_MOE_PROF_ATTN=1` additionally splits attention
  into norm+qkv, rope+kv_store, attn_prefill, o+add, ffn_norm+router+copy.
  Measurements (ms, 48 layers, same window, DMA @ ~6.7–6.9 GB/s):

| chunk | attn+router | of which qkv | of which o+add | attn kernel | rope+kv | ffn norm+router+copy | ffn+copies | DMA est | FFN compute est |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| m=109 (p4) | 192 | — | — | — | — | — | 1617 | 946 | 671 |
| m=217 (p8) | 400 | — (before round 3: 852) | — (before: 679) | 68 | 6 | 31 | 2137 | 1038 | 1099 |

  (Before round 3 the p8 attn+router total was 1636 ms: qkv 851.8, rope+kv 6.2,
  attn 68.5, o+add 678.8, ffn norm+router+copy 30.7.)

### 2.6 Grouped FFN 2-token broadcast kernel (round 4)

Round 3 left grouped FFN compute at ~1.1 s on p8: the LDS-dequant kernel had
1.5 LDS reads/FMA and 20 KB LDS/WG. `moe_group_gemm_q4k/q6k` were rewritten as
8 tokens x 32 outputs, 128 threads, 2 tokens/thread (`tp = tid&3` → tokens
`2tp, 2tp+1`; `oi = tid>>2` → output), keeping **W in global/L1** and staging only
X transposed in 8 KB LDS (`xs[e*8+t]`):

- 4 token-pair lanes of a wave share each W address (broadcast) while the 8
  output lanes broadcast the same X addresses; token-pair lanes read consecutive
  even/odd LDS banks → conflict-free.
- Per qb byte: 4 FMA (2 K elements x 2 tokens), 4 X LDS reads (1.0/FMA), 1 W load
  (0.25/FMA), 2 dequant values (0.5/FMA) — the original 1-token broadcast's
  1.0 LDS/FMA ratio with half the W/dequant work, and 8 KB LDS/WG instead of 20 KB.

Result: p8 FFN compute **~1099 → ~711 ms** (1.55×); prefill p8 2595 → 2194 ms
(83.6 → 98.9 tok/s), p4 1771–1780 → 1550–1554 ms (61 → 70 tok/s), p2 1274–1339 →
1146–1205 ms (41–43 → 46–48 tok/s). Parity: 1-token grouped logits 19.070639 etc.
(within 1e-4 of token path), p2/p4/p8 greedy ids identical
(`[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`). Stage split after round 4
(ms, 48 layers, ~6.7 GB/s DMA estimate):

| chunk | attn+router | ffn+copies | DMA est | FFN compute est | total |
|---|---:|---:|---:|---:|---:|
| m=55 (p2) | 113 | 1075 | 766 | 309 | 1205–1218 |
| m=109 (p4) | 194 | 1390 | 943 | 447 | 1550–1625 |
| m=217 (p8) | 403 | 1757 | 1037 | 720 | 2194–2219 |

### 2.7 Transfer-queue DMA/compute overlap (round 5)

Round 4 left DMA at 47–63 % of prefill (5.1–6.9 GB/chunk). Grouped prefill now
pipelines the expert uploads on the dedicated transfer queue with the grouped FFN
compute on the compute queue, using two **timeline semaphores** (T: transfer done,
C: compute done) and ping-pong **slot halves**:

- Per layer, slots are split into halves P0/P1 by **greedy balancing of hit-group
  compute weight (token counts) and slot counts**; each half is ordered by current
  LRU (just-touched hit slots last, so they are overwritten last).
- Compute event E0 = hit groups in P0, E1 = hit groups in P1; miss batches alternate
  halves: batch0→P0, batch1→P1, batch2→P0 (reuse), …; misses stay in count-ascending
  order across batches, so the accumulation order is the same as the sequential
  cached-first path (only the few hit groups are split across E0/E1; 1-token logits
  match token-path within 5e-5, all greedy ids unchanged).
- Transfer batch k waits compute event E_k (k=0: E0, k=1: E1, k≥2: the compute of
  batch k−2 that last read those slots) before overwriting its half; compute batch j
  waits transfer batch j before reading its slots. Host submits E0, T0, E1, T1,
  then for each batch j: compute E_{2+j} (waits T_j, signals C) followed by transfer
  T_{j+2} (waits E_{2+j}, signals T). The last compute event carries the fence and
  the next layer's attention+router (+router copy), so there is still one host wait
  per layer.
- `inf-vulkan` gained `submit_timeline(queue, cmd, wait, signal, fence)` and
  `wait_fence`; `MoeEngine` owns a transfer command pool, `OV_MAX_CMDS=160` command
  buffers per queue, two timeline semaphores and counters. New helpers in
  `moe.rs`: `prefill_grouped_chunk_overlap`, `overlap_batch_copies`,
  `encode_expert_group`, `encode_last_head`, `apply_copies_transfer`.
- Default **on** when `slots_per_layer ≥ 2`; `INF_MOE_OVERLAP=0` forces the
  sequential path (also used by the stage profilers, which split submits). The
  sequential path also now processes **hit groups first** (cached-first; p8 total
  bytes −2.8 %, hit 45.0 % vs 43.1 %).
- Measured (same window, 6.93 GB/s upload): p8 2213 → **1835 ms** (98.1 → 118.3
  tok/s, +20 %); p4 1550 → **1262 ms** (70.3 → 86.0 tok/s, +22 %); p2 1208 → **946–1018
  ms** (45.5 → 54–58 tok/s, +19–28 %). Sequential vs overlap on p8: ids identical.
- Warm repeated-run trade-off (bench `--runs 2`, warm slots): overlap run1 prefill
  is faster (947 vs 1146 ms) with fewer bytes, but decode is slower (898 vs 705 ms,
  different final slot composition); total is a wash (1845 vs 1851 ms). Cold prompts
  (every first request / benchmark / chat first turn) are strictly faster.
- 128K q4 (budget-capped 16 slots/layer, halves 8/8) with a 55-token prompt runs the
  overlap path: prompt 1161 ms (47.4 tok/s), decode 12.3 tok/s, coherent output.

### 2.8 Decode stage profiling (round 5) + cached-first order

`INF_MOE_PROF_DECODE=1` splits each decode layer into FFN+copies vs attention+
router(+head); with `INF_MOE_PROF_ATTN=1` the attention path is split further into
attn_norm / qkv / rope+kv / attn_decode / o+add / ffn_norm+router+copy. Measured on
prompt B (13-token context; ms per token; split mode adds ~0.07 ms per extra
fence, so per-stage numbers are inflated by ~3.4 ms each; real totals match the
unsplit 22 ms):

- **attention+router+head ≈ 22–26 ms/tok** (48 layers): q/k/v GEMVs ≈ 8.5 ms,
  o+add GEMV ≈ 7.1 ms, ffn_norm+router+copy ≈ 1.4 ms, rope+kvstore ≈ 0.2 ms,
  attn_decode ≈ 0.3 ms, attn_norm ≈ 0.5 ms, plus ~3.3 ms sync.
- **FFN+copies ≈ 40–60 ms/tok**: DMA (new bytes 136–282 MB/tok @ 6.9 GB/s ≈ 20–41
  ms) + FFN compute ≈ 20–24 ms; serialized in the same submit.
- Decode is therefore ~30 ms DMA + ~22 ms FFN compute + ~22 ms attention/router +
  sync; the levers are decoding overlap (copies with FFN/attention), GEMV
  improvements (qkv/o), and speculation (amortizes all three over multiple tokens).
- cached-first ordering: p8 total bytes 8987 → 8633 MB (−4 %; hit 45.0 % vs 43.1 %)
  with same prefill time and 12.0 tok/s decode; kept for both sequential and overlap
  paths.

### 2.9 Round 6: 2×2 dense GEMM, decode overlap, cache budget, chunk 512

**Dense/attention-projection GEMM 2×2** (`shaders/gemm_q4_k.comp`,
`gemm_q6_k.comp`): the 16 tokens × 16 outputs tile (2 tokens × 1 output/thread)
became **16 tokens × 32 outputs** (2 tokens × 2 outputs/thread; rows 2·oi,
2·oi+1). Each thread dequantizes two W rows per K step and applies each weight to
both tokens, so 4 X loads feed 8 FMAs (0.5 X-LDS load/FMA vs 1.0) and one W byte
load still feeds 4 FMAs; per-(token, output) accumulation order is unchanged
(low/high nibble accumulators summed per K block), so results are bitwise
unchanged. Tail rows are clamped for W reads and writes guarded. `dispatch_gemm`
grid: `[out_dim.div_ceil(32), m.div_ceil(16)]`. Measured: p8 1835 → **1759 ms**
(118 → 123.4 tok/s), p16 2793 → **2699 ms** (155 → 160.5); dense p2 bench 1010 →
**1063 tok/s**; dense/p8/p16/prompt-B ids identical; 1-token grouped logits
19.070646 (was 19.070646; token path 19.070700).

**Decode transfer-queue overlap**: `append_ffn` now accepts a slice (1–8 experts;
`n_use = slots.len()`), and `decode_token_inner` splits the 8 routed experts into
two 4-expert halves:
- T0/T1: copy half 0 / half 1 on the transfer queue (filtered from
  `resolve_and_stage` copies by target slot with `filter_copies_for_slots`),
  signal `tl_t` values tv+1/tv+2.
- E0: FFN half 0 on compute (waits T0, signals `tl_c` cv+1); E1: FFN half 1
  (waits T1, signals cv+2) + next-layer attention/router (or head); E1 carries
  the fence. Host waits once per layer; router read as before.
- `INF_MOE_DECODE_OV=0` disables; the decode profilers force it off. Falls back to
  the single-submit path when all 8 experts hit (no copies).
- Measured: prompt B 32-gen decode 78.1 → **74.9 ms/tok** (12.8 → 13.3 t/s; with
  prefill/profiling tweaks 73.3 ms / 13.6 t/s), p8 82.7 → **79.3 ms/tok** (12.1 →
  12.6 t/s); ids identical on/off and vs baseline (`[1052, 12163, …, 30184]`).
  Gain is modest because half-1 copies (~2–4 MB/layer) are partly shorter than
  the extra encode/submit overhead; further decode work needs GEMV/attention or
  attention+copy overlap.

**Expert cache budget 4608 MiB + cap removal**: the allocator already splits
slots into layer-group buffers of ≤1.75 GiB (per-buffer offsets only), so the
legacy total slot-offset cap (`spl_req * n_layers * slot_bytes > 0xFFF0_0000`,
≈29 slots/layer at 30B) was removed along with its post-check. Default
`--expert-cache-mib` 4096 → **4608** (32 slots/layer requested; CLI/session/MoeOpts
defaults). Measured on p8: 31–32 slots/layer (31 when the 32-slot allocation is
refused under current VRAM; 32 when it fits), hit **46.7–47.7 %** vs 45.1 %, bytes
**8300–8411 MB** vs 8630 MB (−2.5 to −3.8 %), p8 prefill 1835 → 1817–1850 ms at
31 slots before the 2×2 GEMM change. At 128K q4 the dynamic budget pre-cap still
applies (14–16 slots/layer auto-fit in the round-6 window). When the GPU is idle,
`--expert-cache-mib 5120` can reach 33–34 slots if allocation succeeds; auto-fit
falls back per slot.

**Prefill chunk default 512** (`--moe-chunk`, CLI/session defaults): 433-token p16
is now one chunk: **2793–2699 ms** (155–160.5 tok/s) vs 3308 ms at chunk 256
(−18 %); total bytes 7852 MB (prefill + 4 gen; 18.0 MB/tok) vs p8 37.6 MB/tok.
Prompts ≤512 tokens are unchanged; 128K q4 55-token prompt is unchanged (one
chunk) and still auto-fits. Grouped tile padding at 512 is small; larger chunks
reduce cold loads per token (more in-chunk reuse) but attention grows
quadratically (p16 attention ≈ 0.85–0.9 s of 2.7 s).

### 2.10 Round 7: decode weight-streaming kernel optimization

Decode reads ~1.9 GB of resident weights per token on 30B (attention q/k/v/o ≈
510 MB, lm_head ≈ 255 MB, 8 experts/layer ≈ 1.1 GB) plus missed-expert DMA; after
round 6 the per-token time (56–80 ms) implied only ~28–35 GB/s effective VRAM
bandwidth. Root cause in the decode kernels: `gemv_q4_k`, `gemv_add_q4k`,
`moe_gate_up_silu_q4k` reloaded each 32-bit qs word 4× via `w8()` (32 byte loads
for 8 words) and read x/h with 64 scalar loads per lane per block. Round 7:

- **q4_k GEMV (`gemv_q4_k.comp`) and residual add (`gemv_add_q4k.comp`)**: each
  lane reads its 32 qs bytes as 8 `uint` words (`w[(qo>>2)+g]`) and its 64 x
  floats as 16 `vec4` loads (X binding is `vec4[]`; every caller's x is
  16 B-aligned and starts at offset 0). FMA sequence per lane is unchanged
  (l=0..31: low nibble then high nibble) → bitwise same per-lane sums.
- **q6_k GEMV (`gemv_q6_k.comp`)**: X read as `vec4` (4 l values per load, same
  per-l `d*(s1*q1*a + …)` expression); W loads unchanged. Small/neutral effect
  (v/lm_head are W-bound), kept for the load reduction.
- **Decode MoE gate+up (`moe_gate_up_silu_q4k.comp`)**: both gate and up qs
  streams read as 8 `uint` words per lane; x read once as 16 `vec4` and shared
  between gate/up; same per-l accumulation order. **Decode down
  (`moe_down_accum_q6k.comp`)**: h[e*768..] read as `vec4` (4 streams), same
  per-l expression. (For models with Q6_K gate/up or Q4_K down the unoptimized
  variants remain; Qwen3-30B-A3B Q4_K_M uses Q4_K gate/up + Q6_K down + Q4_K
  q/k/o + Q6_K v/lm_head.)
- **Negative experiments (reverted, kept in `tools/ref/`):**
  - grouped FFN **2×2** (8 tokens × 64 outputs, 2 tokens × 2 outputs/thread; same
    idea as the dense GEMM): p8 1923 vs 1759 ms, p16 3159 vs 2699 ms, p4 1367 vs
    1185 ms — 9–17 % slower (probable VGPR/occupancy loss with 16 accumulators +
    two-row dequant), ids identical; reverted (`r6_group_*` backups);
  - **coalesced-lane** gate_up q4k (32 lanes read the 32 qs words of one block
    contiguously, 8 K/lane + subgroup reduction): 1800 vs 1790 ms (prompt B),
    516 vs 515 ms (p8) — no gain (L1 already coalesces the word pattern), and the
    changed reduction order moved 1-token logits by 3e-5; reverted
    (`r7_gate_up_q4k_coalesced.comp`), keeping the bitwise-ordered word version.

Measured (same window, upload 6.91 GB/s):
- prompt B 32 gen: **1827 ms (17.5 t/s, 57.1 ms/tok)**; best run 1790 ms (17.9,
  55.9) — vs round 6 2346 ms (13.6, 73.3) = **+29–31 %**; prompt 775 ms.
- p8 8 gen: **514.6 ms (15.5 t/s, 64.3 ms/tok)** vs 632.4 (12.7, 79.0) = **+23 %**.
- p2/p4 cold decode: 14.86 t/s (67.3 ms) / 13.27 (75.3) vs 12.36 (80.9) / 11.29
  (88.6) = +20 % / +17.5 %; warm bench run 1: 11.09 / 10.65 t/s (was 9.74 / 9.39).
- p16: 14.1 t/s (71.0 ms) vs 12.2 (81.6); dense 0.6B 8 gen **42.9 ms (186 t/s,
  5.4 ms/tok)** vs 74.4 ms (107 t/s) = **+73 %**; dense prefill 20.3 ms.
- Prefill unchanged (bench p2 976/879 ms, p4 1185 ms, p8 1754 ms, p16 2726 ms);
  ids identical on p2/p4/p8/p16/prompt B/dense; token-path "Hello" logits
  19.070675 vs grouped 19.070646 (3e-5; token ref 19.070700 before round 7,
  difference from q6_k vec4 codegen/contraction, ids unchanged).
- Post-round-7 decode profile (profiler mode, serialized): inner attention stages
  real ≈ qkv 2.5 ms (was 8.5), o+add 1.9 ms (was 7.1), rope/kv ≈0.2, attn decode
  ≈0.3, attn_norm ≈0.4, ffn_norm+router+copy ≈1.1; FFN+copies 33–51 ms in prof
  mode. Decode misses (new DMA 128–236 MB/token at prompt B positions 2–13 →
  18–34 ms at 6.9 GB/s) are now the largest serial component on cold-ish
  experts (~80–88 % hit during decode); lm_head (~255 MB Q6_K) + q6_k down
  (~495 MB) still use byte-load qs paths.

### 2.11 Round 8: q6_k word-load reuse (lm_head, v, down)

After round 7 the remaining byte-load qs paths were the Q6_K kernels:
`gemv_q6_k` (lm_head ≈255 MB/token + attention v) and `moe_down_accum_q6k`
(≈495 MB/token), each doing 3 `w8()` byte loads per l (48 byte loads per lane
per block, 4× redundant). Q6_K block stride is 210 B; GGUF/arena tensor starts
are 4-byte aligned and `row_bytes = nblocks*210` is even, so the qs byte offset
mod 4 is always **0 or 2** (for the 30B shapes: lm_head in_dim 2048 → nblocks 8,
down in_dim 768 → nblocks 3). Each 16-byte stream (ql at ql, ql+32, qh) is read
as a **5-word window** and each 4-byte group packed with
`pack4(a,b,sh) = sh==0 ? a : (a >> sh) | (b << ((32-sh)&31))` where
`sh = (ql & 3)*8` ∈ {0,16}: 15 word loads instead of 48 byte loads per block.
- `gemv_q6_k.comp`: ql0/ql1/qh 5-word windows + a helper `q6_dot4` that processes
  4 l values (4 x `vec4` streams) with the same per-l expression/order
  (`acc += d*(s1*q1*x0 + s2*q2*x1 + s3*q3*x2 + s4*q4*x3)`).
- `moe_down_accum_q6k.comp`: same qs windows + `q6_dot4` over the 4 `vec4` h
  streams; `p = scale[e]*acc` after subgroupAdd.
- The 5th word can reach up to 19 bytes past a 16-byte span; verified in-bounds
  within the 210-byte block for all n/l_start cases (max read boff+195 < boff+210).
- `moe_gate_up_silu_q6k` (only used when a model has Q6_K gate/up) was left on
  the byte-load path; Qwen3-30B-A3B Q4_K_M uses Q4_K gate/up.

Measured (same window, upload 6.93 GB/s):
- prompt B 32 gen: **1701.4 ms (18.8 t/s, 53.2 ms/tok)** vs round 7 1827 ms
  (17.5, 57.1) = **+7.4 %**; prompt prefill 741 ms (17.5 t/s).
- p8 8 gen: **499.1 ms (16.0 t/s, 62.4 ms/tok)** vs 514.6 (15.5, 64.3) = +3.2 %.
- p2/p4 cold decode: 15.40 t/s (64.9 ms) / 13.76 (72.7) vs 14.86 (67.3) / 13.27
  (75.3); p16 14.7 t/s (68.0 ms) vs 14.1 (71.0).
- dense 0.6B: prompt 20.0 ms (250 t/s), 8 gen **35.7 ms (224 t/s, 4.5 ms/tok)**
  vs 42.9 ms (186 t/s) = **+20 %** (lm_head/down are Q6_K in dense too).
- Prefill unchanged; ids identical on p2/p4/p8/p16/prompt B/dense; token-path
  "Hello" logits 19.070692 / 16.916065 / 16.888601 vs grouped 19.070646 /
  16.916021 / 16.888554 (4.6e-5; codegen/contraction shift, ids unchanged).
- Decode is now 53–73 ms/tok; missed-expert DMA (128–236 MB/tok ≈ 18–34 ms) is the
  largest remaining serial decode component, followed by q4_k GEMV/FFN and the
  ~3 ms sync/fence chain; lm_head/down q6_k loads are no longer byte-bound.

### 2.12 Round 9: value-based final resident set in overlap prefill

**Root cause found by decode profiling of `bench --runs 2` and per-token DMA:**
the round-5/6 overlap planner assigned every prompt miss a distinct slot and the
final cache was simply whatever the last batches left. For p2 (55 tokens, 30
misses + ~30 hit experts per layer), batches of half=16 meant half0 kept the 16
*coldest* misses and only ~2 hit experts survived; the preloaded/hot hit experts
were evicted to make room for long-tail prompt misses. Decode then missed exactly
the hot experts: run-0 p2 first decode token loaded 694 MB, run-1 (after warm
prefill) 888 MB; p8 decode averaged high DMA despite 47.7 % hit. Fix
(`prefill_grouped_chunk_overlap` planner):

- **Score candidates** and keep the top `per` (wanted set): routed expert e gets
  `count*4 + (is_hit?4:0) + (profile_hot?1:0)`; non-routed resident profile-hot
  experts are candidates with score 5 (kept over count-1 cold misses). Profile-hot
  = `hot_rank[layer][e] < slots_per_layer` (the preloaded set).
- **Kept slots** = slots whose resident expert is wanted; never overwritten. All
  routed hits (kept or evicted) are still computed in E0/E1 before copies can
  overwrite their slots. Evicted resident experts' slots + free slots form the
  **pool**; pool slots split LRU-oldest-first into ping-pong halves.
- If misses exist, trim the wanted resident count so at least
  `need_pool = min(per, 8)` pool slots remain for parallelism/transient loads
  (kept hits ≤ per−8 for 32 slots), then fill the wanted set to `per` with the
  hottest misses. Wanted misses count = pool size; all other (cold) misses are
  **transient**.
- **Batches**: cold misses first, cycling through each half's pool slots (full
  pool-half batches); wanted (hot) misses last, each filling a half's pool slots
  → final pool contents = wanted misses; kept hit/non-routed slots remain. Batch
  k still targets half k&1, so the timeline protocol (`T_k` waits `E_k`) is
  unchanged; hit halves are balanced by keeping evicted-hit weight + greedy
  kept-hit assignment. Miss compute order is cold-ascending then wanted-ascending
  (≈ count-ascending; tie order may differ → tiny numeric shifts; greedy ids
  verified identical on p2/p4/p8/p16). Kept experts are re-touched after misses
  (ascending count → hottest newest) so decode LRU evicts non-wanted slots first.
- Sequential path (`INF_MOE_OVERLAP=0`) and the profilers keep the old policy
  (not used in production defaults).

Measured (same window, upload 6.93 GB/s):
- **p8**: prefill 1756 → **1737 ms** (124.9 t/s), decode **44.0 ms/tok (22.7 t/s)**
  vs 62.4 (16.0) = **+42 %**; bytes 8300.6 → **7338.6 MB** (−11.6 %), hit 47.7 →
  48.2 %; ids `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]` identical.
- **p2** bench (runs=2): prefill 957 / 882 ms (57.5 / 62.3 t/s); gen **19.82 /
  19.97 t/s (50.4 / 50.1 ms/tok)** vs 15.40 / 11.43 — **+29 % run 0, +75 % run 1**
  (warm-run regression gone); bytes 751 / 669 MB/tok vs 843 / 917.
- **p4**: prefill 1219 / 1231 ms (89.4 / 88.5 t/s; +2.6 % vs 1187, smaller pool
  batches); gen **22.73 / 22.21 t/s (44.0 / 45.0 ms/tok)** vs 13.76 / 11.00 =
  **+65 % / +102 %**; bytes 753 / 767 MB/tok vs 947 / 1072.
- **p2/p4/p16 `run` ids**: `[576, 3974, 13876, 38835]` identical; p16 prefill
  2675 ms (161.9 t/s), decode 45.6 ms/tok (21.9 t/s) vs 68.0 (14.7) = **+49 %**;
  p16 bytes 7239.7 MB (16.6 MB/tok), hit 41.4 %.
- **prompt B** (token path, unaffected): prefill 738 ms (17.6 t/s), 32-gen
  **19.0 t/s (52.7 ms/tok)**; ids identical. Dense 0.6B unchanged: prefill 20.0 ms,
  8-gen 35.2 ms (227.6 t/s).
- **128K q4** tight-slot check: 16 slots/layer (2 buffers), prompt 1127.6 ms
  (48.8 t/s), decode 47.5 ms/tok (21.1 t/s) vs 78.4 (12.8); output " The quick"
  unchanged.
- **Warm-run decode regression fixed**: bench run 1 now equals or beats run 0
  (p2 19.97 vs 19.82 t/s; p4 22.21 vs 22.73) — the shared cache is now hot for
  decode after a warm prefill.
- llama.cpp same window: p2 11.69 / p4 20.50 / p8 37.44 tok/s prefill → ours
  **4.9–5.3× / 4.4× / 3.3×**; decode llama 8.75 / 8.82 / 7.94 t/s → ours **2.3× /
  2.6× / 2.9×**.

### 2.13 Round 10: device-coherent router polling

Per-layer host readback is a round trip: GPU finishes attention+router, copies
128 f32 to host, host reads/writes expert selection, next layer submits. M0
measured fence wait 104.7 µs vs device-coherent poll 71.8 µs per layer in the
idle window (48 layers = 5.03 vs 3.45 ms/token). Implementation:

- `MoeEngine` allocates a 4-byte marker and a router-logits buffer in
  device-coherent host-visible memory (`HOST_VISIBLE|HOST_COHERENT|
  DEVICE_COHERENT_AMD`, tries `HOST_CACHED` first; falls back to the fence path if
  the extension/buffer/kernel is unavailable, or with `INF_MOE_POLL=0`). Prints
  `[moe] router readback: device-coherent poll|fence`.
- `append_pre_attn`: after the router copy_to_host, a barrier orders the existing
  `write_value` kernel (`shaders/write_value.comp`, 16-byte push `seq`) after the
  copy; a second barrier makes both writes available to HOST_READ. The marker
  value is a monotonic per-engine `poll_seq`.
- Host helpers in `inf-vulkan`: `wait_marker(marker_ptr, seq)` (volatile spin,
  2 s safety timeout) and `submit_poll_wait(queue, cmd, fence, marker, seq)` =
  submit with fence → spin marker → wait+reset fence. For the overlap pipeline
  (E1 submitted with `submit_timeline` + fence), decode calls `wait_marker`
  before `wait_fence`. Applied in `decode_token_inner` for layer 0, the overlap
  loop's next-layer router, and the non-overlap (sequential/decode-overlap-off)
  branch; the `INF_MOE_PROF_DECODE`/`INF_MOE_PROF_ATTN` profilers keep the fence
  path (marker is still written, ignored).
- `read_router` reads the poll buffer when enabled. Fence wait still runs after
  the marker so command buffers/fences are reusable; the win is the ~30 µs/layer
  wake latency difference. Correctness is marker-independent (timeout falls back
  to fence; logits are read only after fence reset).

Measured (same session, GW2 already closed but upload unchanged at 6.93 GB/s):
- p8: ids `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]` identical with poll
  on/off; decode **42.8 ms/tok (23.4 t/s)** vs 43.4 (23.0) with `INF_MOE_POLL=0`
  (+1.4 %); prefill unchanged 1735.5 ms (125.0 t/s), bytes 7338.6 MB.
- prompt B (token path, sync-heavy): 32-gen **1639.2 ms (51.2 ms/tok, 19.5 t/s)**
  vs 1671.9 (52.2 ms, 19.1 t/s) off (+2.0 %); prefill 718.2 ms (18.1 t/s) vs
  729.7 (17.8); 32 ids identical to baseline.
- p2 `run`: decode 49.4–49.6 ms (20.1–20.3 t/s) on vs 50.2 ms (19.9) off; bench
  runs: 20.26 / 20.47 t/s; p4 bench runs: 23.38 / 22.83 t/s; p16 4-gen 44.6 ms
  (22.4 t/s), 8-gen 46.6 ms (21.5 t/s); dense 0.6B 4.4 ms/tok (228 t/s).
- llm.cpp idle-window re-baseline: default mmap p2 4692.94 ms (11.72 t/s), p4
  5307.08 (20.54), p8 5761.47 (37.66), p16 6526.66 (66.34); eager `-lm none` p2
  1724.14 ms/55 (31.35 ms/tok, 31.90 t/s), p4 2000.43/109 (18.35, 54.49), p8
  2276.14/217 (10.49, 95.34), p16 2593.90/433 (5.99, 166.93); load 5.6–6.0 s
  eager; decode eval (t8/t16) 108.09/110.13/126.79/125.23 ms = 9.25/9.08/7.89/
  7.99 t/s. Load-time note: our engine preloads before the prompt timer, so
  `-lm none` is the fair prefill baseline; mmap-mode prompt eval includes
  first-touch page-in and is only representative of one-shot CLI UX.

### 2.14 Round 11: 16-token grouped FFN tiles

Profiling the round-10 p16 prefill (2653 ms) with `INF_MOE_PROF=1
INF_MOE_PROF_ATTN=1` (sequential grouped path): attention+router ≈0.8 s
(norm+qkv 296, attn_prefill 242, o+add 224, rope 7 ms) and grouped FFN compute
≈1.4–1.5 s; p8 stages: norm+qkv 151, attn_prefill 66, o+add 115 ms. Grouped
FFN is compute-bound at 433 tokens (DMA ≈1.0 s is hidden), and the 8-token
kernel (128 threads, 2 tokens × 1 output per thread) dequantizes W once per
2 tokens: per qb byte (2 K elements) 4 FMA, 4 X LDS, 1 W byte, 2 dequant
values. Round-11 change:

- New shaders **`moe_group_gemm_q4k_16t.comp`** and **`moe_group_gemm_q6k_16t.comp`**:
  **16 tokens × 32 outputs per WG**, 128 threads, **4 tokens/thread**
  (`tp = tid&3` → tokens 4tp..4tp+3; `oi = tid>>2` → output 0..31), X staged
  transposed in 16 KB LDS (`xs[e*16 + t]`, 16 tokens × 256 K per kc block;
  each thread loads 2 token rows × 16 element lanes × 16 iterations). Per qb
  byte: **8 FMA** (2 K elements × 4 tokens), 8 X LDS (same 1.0/FMA), 1 W byte
  (**0.125/FMA**, was 0.25), 2 dequant values (**0.25/FMA**, was 0.5). Per-token
  accumulation order is identical to the 8-token kernel (`a_t` = low-nibble sum,
  `b_t` = high-nibble sum over j/l; `acc_t += a_t + b_t` per 256-K block; Q6:
  `a_t..e_t` = 4 streams, `acc_t += d*(a_t+b_t+c_t+e_t)`), so outputs are
  **bitwise identical** — verified by bench warm-cache stats matching 16t-off
  exactly (hit 77.0 %, 23 524.9 MB, p2/p4 bytes 751/669/753/767).
- `MoeEngine` picks the tile per group: `count >= group16_min` (env
  `INF_MOE_GROUP16_MIN`, default **12**) for Q4_K; Q6_K likewise with
  `INF_MOE_GROUP16_Q6K` (default on; `=0` disables) and
  `INF_MOE_GROUP16_Q6_MIN` (default follows group16_min). **Grid y must match
  the kernel selected per projection** (`ceil(count/16)` for a 16t kernel,
  `ceil(count/8)` for 8t — an early version dispatched the 8t q6 down kernel
  with the 16t grid, silently computing half the down rows; caught by warm-cache
  stat divergence and fixed). Both the sequential `encode_expert_group` path
  and the overlap inline path are wired.
- Threshold sweep (p16 / p8 prefill ms): 16t off 2653 / 1736; min 9 2529 / 1659;
  min 12 **2521** / **1658**; min 16 2532 / 1671; min 20 2536 / 1676 (q4 only).
  With fixed q6 16t on (min12): p16 **2507** / p8 **1690**; q6-min 12/16/20/24
  all within ±2 ms (p8 1690–1692, p16 2507–2508) → q6 default threshold = 12.
  (The earlier apparent q6 p8 regression was the truncated-down bug; fixed.)

Measured round-11 window (GPU idle, upload 6.93 GB/s):
- p16: prefill **2507.1–2508.6 ms (172.6–172.7 t/s)** vs round-10 2653 ms
  (163.2) = **−5.5 % (+5.8 % t/s)**; 4-gen decode 178.7–179.5 ms (44.7–44.9
  ms/tok, 22.3–22.4 t/s) unchanged; ids `[576, 3974, 13876, 38835]` identical.
- p8: prefill **1688.5–1691.4 ms (128.3–128.5 t/s)** vs 1736 ms (125.0) =
  **−2.7 %**; 8-gen decode 342.0–342.2 ms (42.8 ms/tok, 23.4 t/s) unchanged; ids
  `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]` identical.
- p2/p4 bench runs=2: p2 prefill 955.5/879.0 ms (57.6/62.6 t/s), gen 20.23/20.46
  t/s (49.4/48.9 ms); p4 prefill 1202.4/1213.8 ms (90.7/89.8; round-10
  1219/1231), gen 23.30/22.74 t/s (42.9/44.0 ms); hit 77.0 %, uploaded
  23 524.9 MB, warm bytes 669 vs 751 MB/tok — **identical to round 10**.
- p2/p4 `run` 4-gen ids `[576, 3974, 13876, 38835]` identical; prompt B ids
  identical, prefill 719.1 ms (18.1 t/s), 32-gen 1636.9 ms (19.5 t/s, 51.2
  ms/tok) unchanged; dense unchanged.
- llama.cpp eager `-lm none` same window: prefill 31.51 / 55.10 / 95.50 / 166.99
  tok/s, decode 9.09 / 8.73 / 7.89 / 8.01 tok/s → our prefill **1.8–2.0× /
  1.65× / 1.34× / 1.03×** (now ahead at all four), decode **2.2× / 2.6× / 3.0× /
  2.8×**.

### 2.15 Round 12: GQA-shared q8 prefill attention

The p16 stage profile (round 11: attn_prefill 242 ms, 66 ms at p8) and the GQA
geometry (32 q-heads, 4 kv-heads, head_dim 128) show the old `attn_prefill_q8`
kernel (one WG per (head, token), 32 lanes × 4 blocks) re-reads the same K/V row
**8×** — one copy per q-head sharing a kv-head. Traffic estimate: 144M
head-pos-layer pairs × 272 B (K/V 128+128 qs bytes + 8+8 scale bytes) ≈ 39 GB at
~150 GB/s ≈ 242 ms → the kernel is **KV-bandwidth-bound**, and it also re-read
q from global inside the pos loop (L1-cached but wasteful) and indexed `acc[8]`
dynamically.

`attn_prefill_gqa_q8.comp` (q8 KV, head_dim 128; used by grouped prefill when
`INF_MOE_ATTN_GQA` is on, default; f16/q4 KV and dense keep the old kernels):
- **One WG per (query token, kv head, group of 4 q-heads)**; grid
  `[n_kv_heads * ceil((n_heads/n_kv_heads)/4), m]` = 8 × m for 30B (was 32 × m).
  Handles any head ratio (tail heads masked), `kvh = grp / groups_per_kv`,
  `qg = grp % groups_per_kv`, heads `kvh*ratio + qg*4 + g`.
- K/V row read, int8→float and f16-scale unpack computed **once per pos**
  (`kv0..kv3`, `vv0..vv3`) and reused by the 4 q-heads → 4× less KV traffic
  (~9.8 GB), and the WG-pos count is 4× lower.
- q for the 4 heads × 4 blocks is hoisted into registers before the pos loop
  (no per-pos q global reads); accumulators are explicit `acc[4][4]` with
  `head_dim=128` hardcoded (4 blocks, unrolled).
- Same online-softmax algorithm/order; not bitwise identical to the old kernel
  (different FMA contraction in the dot chain): ids are identical on
  p2/p4/p8/p16/prompt B/dense and warm cache stats shift only 0.2 % (hit 76.9 %
  vs 77.0 %, bytes 23 617 vs 23 525 MB) — accepted as numerically equivalent
  FP reassociation (not a parity break; greedy ids unchanged).

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill: gqa off **2506.2 ms (172.8 t/s)** → gqa on **2336.9–2342.8 ms
  (184.8–185.3 t/s)** = **−6.6 % (+6.9 % t/s)**, attn_prefill 242 → ~97 ms;
  4-gen 45.1–45.2 ms/tok (22.1–22.2 t/s), ids `[576, 3974, 13876, 38835]`.
- p8: off 1691.3 ms (128.3) → on **1641.3–1684.0 ms (128.9–132.2 t/s)** (−1.4 to
  −2.6 %, run variance); 8-gen 42.7–43.6 ms/tok (22.9–23.4 t/s), ids identical
  (`[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`).
- p2/p4 bench runs=2: p2 prefill 951.1/869.4 ms (57.8/63.3 t/s), gen 20.16/19.19
  t/s (49.6/52.1 ms); p4 prefill 1193.9/1211.3 ms (91.3/90.0), gen 23.23/22.68
  (43.0/44.1 ms); overall gen 21.18 t/s; hit 76.9 %, uploaded 23 617.5 MB.
- prompt B / dense unchanged (token path / dense paths do not use the grouped
  attention kernel).
- llama.cpp eager `-lm none` same window: prefill 31.62 / 54.57 / 95.13 / 166.29
  tok/s, decode 8.40 / 8.97 / 7.90 / 7.87 tok/s → our prefill **1.83–2.0× /
  1.65–1.67× / 1.36–1.39× / 1.11–1.12×**, decode **2.3× / 2.5–2.6× / 2.9–3.0× /
  2.8×**.
- `gqa off` A/B is env-gated (`INF_MOE_ATTN_GQA=0`), stderr line shows the mode.

### 2.16 Round 13: 16×64 projection GEMM tile

After round 12 the p16 projection stages dominate the attention side (norm+qkv
296 ms, o+add 224 ms) at ~1.5 TFLOPS effective. The 16×32 `gemm_q4_k` kernel
(128 threads, 2 tokens × 2 rows/thread) does per qb byte: 8 FMA, 2 W bytes
(0.25/FMA), 4 dequant (0.5/FMA), 4 X LDS (0.5/FMA). New **`gemm_q4_k_n64.comp`**:
**16 tokens × 64 outputs/WG**, 128 threads, **4 tokens × 2 rows/thread**
(`tp = tid&3`, `oi = tid>>2` → rows 2oi, 2oi+1), same 16 KB X LDS staging; per
qb byte: **16 FMA**, 2 W bytes (0.125/FMA), 4 dequant (0.25/FMA), 8 X LDS
(0.5/FMA). Accumulation order per (token, row) is identical to 16×32 (low/high
nibble accumulators summed per 256-K block) → **bitwise identical** (verified:
warm p2/p4 bench stats exactly 76.9 %, 23 617.5 MB, same per-run bytes; ids
unchanged). Dispatched from `dispatch_gemm` for Q4_K (both MoE grouped prefill
q/k/o and the dense engine) when `INF_GEMM64` is on (default); `INF_GEMM64=0`
restores 16×32. q6_k (v projection, dense weights) keeps `gemm_q6_k` 16×32.

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill **2229.0–2230.7 ms (194.1–194.3 t/s)** vs round-12 2337–2343
  (184.8–185.3) = **−4.7 % (+5.0 % t/s)**; 4-gen 44.8–45.1 ms/tok (22.2–22.3
  t/s), ids `[576, 3974, 13876, 38835]`.
- p8 prefill **1593.1–1595.2 ms (136.0–136.2 t/s)** vs 1641–1684 (128.9–132.2)
  = **−3.5 %**; 8-gen 42.8–43.1 ms/tok (23.2–23.3 t/s), ids identical
  (`[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`).
- bench p2/p4 runs=2: p2 prefill 940.3/859.1 ms (58.5/64.0 t/s), gen 20.19/20.47
  t/s; p4 prefill 1169.0/1179.1 ms (93.2/92.4 t/s), gen 22.91/22.51 t/s; overall
  gen 21.45 t/s; hit 76.9 %, 23 617.5 MB.
- prompt B 721.6 ms prefill (18.0 t/s), 32-gen 1645.9 ms (19.4 t/s, 51.4 ms/tok),
  ids identical; dense 0.6B ids identical, prompt 20.2–22.1 ms, decode 4.4–5.0
  ms (run variance).
- llama eager `-lm none` same window: prefill 31.86 / 54.23 / 94.89 / 166.04
  tok/s, decode 8.90 / 8.68 / 7.88 / 7.43 tok/s → our prefill **1.84–2.0× /
  1.70–1.72× / 1.43× / 1.17×**, decode **2.3× / 2.6× / 2.9–3.0× / 3.0×**.

### 2.17 Round 14: 16×64 Q4_K grouped FFN tile

Round 11's 16-token grouped FFN kernel (16 tokens × 32 outputs, 4 tokens × 1
row/thread) still did **1.0 X-LDS load/FMA** (4 tokens × 2 K elements = 8 LDS
per 8 FMA). Round-13 dense projections showed the fix: 2 output rows per thread.
New **`moe_group_gemm_q4k_n64.comp`**: 16 tokens × **64 outputs**/WG, 128
threads, 4 tokens × 2 rows/thread; per qb byte 16 FMA, 1 W byte per row (same
0.125/FMA), 2 dequant per row (same 0.25/FMA), **8 X LDS per 16 FMA = 0.5/FMA**
(was 1.0); X LDS stays 16 KB (16 tokens). Accumulation order per (token, row)
identical to 16t/8t (low/high nibble accumulators per 256-K block) → **bitwise
identical** (warm bench stats exactly 76.9 %, 23 617.5 MB, same per-run bytes;
ids unchanged). Gate/up q4 use it for big groups; q6_k down keeps the 16t tile
(4 streams × 4 tokens × 2 rows would be 32 accumulators). Grid x halves:
`ff.div_ceil(64)` vs `ff.div_ceil(32)`; `INF_MOE_GROUP_N64=0` restores 16t.

Measured (idle GPU, upload 6.93 GB/s):
- p16 prefill **2178.2 ms (198.8 t/s)** vs round-13 2226.8–2231 (194.1–194.4) =
  **−2.2 %**; 4-gen 44.5 ms/tok (22.5 t/s), ids `[576, 3974, 13876, 38835]`.
- p8 prefill **1577.0 ms (137.6 t/s)** vs 1592.4–1595.2 (136.0–136.2) = **−1.0 %**;
  8-gen 42.9 ms/tok (23.3 t/s), ids identical.
- bench p2/p4 runs=2: p2 943.8/862.2 ms (58.3/63.8), p4 1174.4/1184.4 (92.8/92.0)
  — unchanged within run noise; hit 76.9 %, 23 617.5 MB identical.
- llama eager `-lm none` same window (round-13 measurements): 31.86 / 54.23 /
  94.89 / 166.04 tok/s → our prefill **1.83–2.0× / 1.70–1.71× / 1.45× / 1.20×**;
  decode **2.3× / 2.6× / 2.9–3.0× / 3.0×**.

### 2.18 Round 15: expert-cache default 5632 MiB (36–37 slots/layer) + Q6 16×64 negative

With the GPU idle the device-local budget lets more experts stay resident than
the round-6 default assumed. Sweep (`--expert-cache-mib`, p8/p16/p4):

| budget | slots/layer | expert MiB | p8 prefill / decode | p16 prefill / decode | p8 hit / bytes |
|---|---:|---:|---:|---:|---:|
| 4608 | 32 | 4482 | 1578 ms / 42.8 ms | 2178 ms / 44.6 ms | 48.1 % / 7335 MB |
| 5120 | 36 | 5042 | 1528 / 38.8 | 2148 / 40.9 | 51.9 % / 6709 MB |
| **5632** | **37** | 5182 | **1514 / 38.1** | **2133 / 40.3** | **52.8 % / 6569 MB** |
| 6144 | 37 | 5182 | same as 5632 (37 is the max fit) | — | — |

- **Default changed to 5632 MiB** in CLI/server/engine (`--expert-cache-mib`
  still overrides; auto-fit walks down when KV/VRAM is tight — e.g. 128K q4
  lands at 18 slots/layer = 2521 MiB with 2 buffers). In the default 5632 bench
  run it landed at 36 slots/layer (5042 MiB), in single runs 37 — allocator
  budget variance, auto-fit handles both.
- **Q6_K 16×64 grouped tile** (`moe_group_gemm_q6k_n64.comp`: 4 tokens × 2
  rows/thread, 32 accumulators): **negative** — p16 prefill 2179 → 2288 ms
  (+5.0 %), p8 1576 → 1631 ms (+3.5 %); register/occupancy loss. Left opt-in
  only (`INF_MOE_GROUP_Q6_N64=1`), default off; q6 down keeps the 16t tile.
- **Chunk sweep**: p16 `--moe-chunk 384` (2 chunks) 2614 ms / 9445 MB vs 512
  (1 chunk) 2178 ms / 7220 MB → 512 kept.
- **128K q4** (auto-fit 18 slots/layer, 2 buffers, 2521 MiB + KV q4 3456 MiB):
  p2 prefill 1094 ms (50.3 t/s), 4-gen 60.1 ms/tok (16.6 t/s), hit 45.0 %,
  118.7 MB/tok. (Round-9 window measured 47.5 ms / 21.1 t/s with 16 slots; the
  128K-q4 carveout leaves little cache and this window's 4-gen decode ran
  slower — reported as a range 16.6–21.1 t/s.)
- Also with 5632 default, prompt B (token path) 32-gen 21.4 t/s (46.7 ms, was
  19.4), prefill 641 ms (20.3 t/s, was 722).

Measured with default 5632 (idle GPU, upload 6.93 GB/s):
- bench p2/p4 runs=2: p2 prefill 899.1/807.2 ms (61.2/68.1 t/s), gen 22.08/22.90
  t/s (45.3/43.7 ms); p4 prefill 1115.3/1123.0 ms (97.7/97.1), gen 25.88/25.26
  (38.6/39.6 ms); overall prefill 83.2, gen **23.92 t/s** (was 21.45); hit
  81.5 %, uploaded 20 684.7 MB; bytes/tok 678/569 (p2), 665/674 (p4).
- p8: prefill **1514.5–1515.1 ms (143.2–143.3 t/s)**, 8-gen **304.4–304.9 ms
  (26.2–26.3 t/s, 38.0 ms/tok)**; hit 52.8 %, 6569 MB.
- p16: prefill **2131.3–2134.4 ms (202.9–203.2 t/s)**, 4-gen **160.3–160.5 ms
  (24.9–25.0 t/s, 40.1 ms/tok)**; hit 45.6 %, 6610 MB.
- prompt B ids identical; dense ids identical (prompt 20.1 ms, 8-gen 38.8 ms).
- llama eager `-lm none` same window: prefill 31.71 / 54.93 / 95.49 / 166.78
  tok/s, decode 8.91 / 8.98 / 7.97 / 7.97 → our prefill **1.93–2.15× /
  1.77–1.78× / 1.50× / 1.22×**, decode **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×**.

### 2.19 Round 16: cold length matrix, decode-sync headroom, IQ3_XXS scoping, stop assessment

**Clean idle length matrix.** Prompts built by repeating the 55-token p2 paragraph
2/4/8/16× (`tools/ref/bench_p2x{2,4,8,16}.txt`; 108/216/432/864 tokens), each
measured in a **fresh process** (cold cache; earlier multi-prompt `bench`
invocations warm the expert cache across prompts, so per-prompt ratios differ),
`--max-new 8`, vs `llama-completion` eager `-lm none` fresh process each, same
window:
- 108: ours prefill **1160.9 ms (93.0 t/s)**, 8-gen 324.3 ms (**24.7 t/s**,
  40.5 ms/tok), hit 61.7 %, 6177 MB; llama 1977.18 ms (54.62 t/s), 9.33 t/s →
  **1.70× / 2.65×**.
- 216: ours **1531.9 ms (141.0 t/s)**, 304.7 ms (**26.3 t/s**, 38.1 ms), hit
  53.6 %, 6793 MB; llama 2257.66 ms (95.67), 9.54 t/s → **1.47× / 2.76×**.
- 432: ours **2139.5 ms (201.9 t/s)**, 299.0 ms (**26.8 t/s**, 37.4 ms), hit
  46.7 %, 7024 MB; llama 2569.17 ms (168.15), 8.94 t/s → **1.20× / 3.00×**.
- 864 (2 chunks of 512+352): ours **3981.0 ms (217.0 t/s)**, 310.1 ms (**25.8
  t/s**, 38.8 ms), hit 64.9 %, 9194 MB (10.6 MB/tok); llama 5740.35 ms (150.51),
  7.25 t/s → **1.44× / 3.56×** (llama degrades at long context here).
- Greedy ids identical to p2xN across lengths (`[576, 3974, 13876, 38835, 34208,
  916, 279, 15678]`).

**Decode sync headroom (round 10 machinery, p8):** default 37.4 ms/tok; poll off
(`INF_MOE_POLL=0`) 38.1; decode overlap off (`INF_MOE_DECODE_OV=0`) 38.1; both off
38.6 → overlap and polling each worth only ~0.7 ms/tok now; remaining per-token
time is weight GEMV + DMA, not sync. Double-buffering the post-marker fence would
recover <1 ms → low return.

**IQ3_XXS scoping (deferred, not implemented):** local `/mnt/s/qwen4` =
`S:\qwen4` has IQ3_XXS models, but none is a drop-in for this engine:
- `Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (13.6 GB): **`qwen35moe`**
  architecture (753 tensors: 252 Q6_K, 370 F32, 37 IQ3_XXS, 80 IQ2_S, 3 IQ4_XS,
  8 Q8_0, 3 Q3_K) — hybrid/gated attention tensors (`attn_gate`, `attn_qkv`) not
  implemented here;
- `ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf`: **`ernie4_5-moe`**, 10 quant
  types incl. IQ3_S (21), IQ2_S (22), IQ4_XS (23), IQ4_NL (20), Q3_K/Q5_K/Q8_0;
- `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`: split GGUF (no split
  support), IQ3_S + IQ2_S mix.
- Block layout confirmed from file offsets: IQ3_XXS = **98 B / 256 values**
  (16 B scales + 64 B qs + 2 B d + grid/sign-packed qs), IQ2_S = 82, IQ4_XS =
  136, IQ4_NL = 18? (not all verified); support would require the IQ3_XXS
  dequant/dot lookup tables (iq3xxs_grid, ksigns) plus IQ3_XXS + IQ2_S/IQ4_XS/
  IQ4_NL/Q3_K kernels across GEMV/GEMM/grouped-MoE and the `qwen35moe`/
  `ernie4_5-moe` architectures — a multi-round feature beyond this optimization
  pass, recorded as future work.

**Stop assessment:** 16 optimization rounds landed; prefill is **1.20–1.72×**
eager llama across 108–864 tokens (1.44× at 864) and decode **2.65–3.56×**; ids
identical; gains per round are now small (round 14 −2 %, remaining sync <1 ms,
q6 16×64 and chunk 384/384 negative, IQ3_XXS out of scope). Returns have
diminished; pass complete, with remaining levers recorded in §5.

### 2.20 Round 17: decode hot-protect cap (dynamic expert pool) + 2-row Q6_K down

**Where decode time actually goes.** Aggregate stats show host overhead is only
~0.3 ms/tok; temporary skip-dispatch toggles (removed after measuring) showed
skipping both FFN GEMVs (`moe_gate_up_silu_q4k` + `moe_down_accum_q6k`) saves only
~4.5 ms of ~38 ms/tok — FFN kernels are not the bottleneck. `moe_down_accum_q6k`
leaves 20/32 lanes idle at K=768 (3 blocks × 4 subs = 12 lanes), so a 2-rows/WG
kernel (`moe_down_accum_q6k_2r.comp`: lanes 0..15 row0, 16..27 row1, 24/32
active, half the WGs) was added: at protect=4 p8 64-gen A/B 45.4 → 44.7 ms
(~1.5 %); p8 8-gen and p16 neutral; kept on (`INF_MOE_DOWN2R=0` restores).
Removing the same FFN down/up dispatches also shows the 38 ms is dominated by
**expert-miss upload over PCIe (~6.9 GB/s)**: p8 64-gen uploads 48.8 MB/tok
average, p2 64-gen 112.5 MB/tok.

**The cache-policy bug.** With a calibrated profile, `resolve_and_stage` had
`protect_n = slots_per_layer` — every resident hot expert was protected, so any
non-hot miss found no `victim_pref` and evicted a hot expert via `victim_any`.
Long generations thrashed the hot set. New rule: protect only the top
`max(2, slots_per_layer / 8)` hot experts (4 of 37 slots/layer), leaving the
rest as a dynamic LRU pool (`INF_MOE_PROTECT=<n>` overrides; stderr mode line
reports `hot protect slots/8 (min 2)`).

p8 64-gen protect sweep (fresh run each; `down2r=on`):

| protect | gen ms/tok | gen t/s | upload MB | hit % |
|---:|---:|---:|---:|---:|
| 37 (all, old) | 50.8 | 19.7 | 16 312 | 58.9 |
| 32 | 50.0 | 20.0 | 15 933 | 59.1 |
| 24 | 47.8 | 20.9 | 15 036 | 59.4 |
| 16 | 46.3 | 21.6 | 14 383 | 59.6 |
| 12 | 46.9 | 21.3 | 14 716 | 58.8 |
| **8** | 45.1 | 22.2 | 13 870 | 59.8 |
| **6** | 44.9 | 22.3 | 13 754 | 59.8 |
| **4** | **44.8** | **22.3** | **13 664** | 59.8 |
| 2 | 45.5 | 22.0 | 14 112 | 59.0 |
| 0 | 45.3 | 22.1 | 14 004 | 59.0 |

Measured with default protect=slots/8=4, down2r on (idle GPU, upload 6.93 GB/s):
- **p2 64-gen**: 56.2–57.1 → **46.5 ms/tok (21.5 t/s)**, upload 17 456 → **13 276
  MB (−24 %)**, hit 73.5 → 76.9 %.
- **p8 64-gen**: 50.8 → **44.6 ms/tok (22.4 t/s)**, upload 16 312 → **13 664 MB
  (−16 %)**, hit 58.9 → 59.8 %.
- p2/p4 bench runs=2 (8-gen): overall gen **23.92 → 24.85 t/s**; p2 gen
  22.78/24.81 t/s (43.9/40.3 ms; was 22.08/22.90), prefill 900.0/810.8 ms;
  p4 gen 26.22/25.89 t/s (38.1/38.6 ms; was 25.88/25.26), prefill 1113.8/1125.4
  ms; hit 81.9 %, uploaded 20 480.6 MB (was 20 684.7), 14.7 ms/tok.
- p8 8-gen: prefill 1515.1–1516.9 ms (143.1–143.2 t/s), 8-gen 300.7 ms
  (**26.6 t/s**, 37.6 ms), hit 52.8 %, 6575 MB; p16 4-gen: prefill 2134.3–2136.0
  ms (202.7–202.9), 158.0–158.5 ms (**25.2–25.3 t/s**, 39.5–39.6 ms), hit
  45.6 %, 6610 MB.
- prompt B (13 tok token path): prefill 649.9 → 699.3 ms (protecting fewer hot
  experts costs some prompt-token hits), 32-gen 1494.7 → **1382.3 ms (23.1 t/s,
  43.2 ms/tok; was 21.4 t/s)**, upload 7361 → 6946 MB, hit 85.1 %; net
  prompt+gen 2137 → 2082 ms. ids identical.
- 128K q4 (18 slots/layer auto-fit): protect 37 / 4 / 2 / 0 → 73.5 / 74.2 /
  73.6 / 73.1 ms/tok (16-gen) — no gain (KV/attention heavy; only 18 slots);
  prompt 1094 ms (50.3 t/s) unchanged.
- dense: ids unchanged (18.5 ms prompt, 4.4 ms/tok decode).

**64-gen vs eager `-lm none` llama same window:** llama `-n 64` eval time is
3988.88 ms / 63 runs (**63.32 ms/tok, 15.79 t/s**) on p2 and 4005.84 ms / 63
runs (**63.58 ms/tok, 15.73 t/s**) on p8 → ours **1.36× (p2) / 1.42× (p8)** at
64 tokens. (With `-n 8`, llama reports 7 runs and includes a ~0.4 s fixed eval
overhead per run, hence the earlier 8.9/8.0 t/s figures; our 8-gen ratios stay
~3.0–3.3×. Per-token decode is compared apples-to-apples at equal `-n`.)

### 2.21 Round 18: cache preload/tick experiments (negative) + decode breakdown

Two follow-ups to round 17's cache-policy work were tested and reverted:
- **Preload tick order**: `preload_hot` gave the hottest expert the oldest LRU
  tick and the least-hot preloaded expert the newest, so the 5th-hottest was
  evicted first. Reversing the ticks so LRU evicts the coldest first made p8
  64-gen **worse** (44.6 → 46.1 ms/tok, upload 13 664 → 14 384 MB, hit
  59.8 → 58.9 %); restored hottest-first ticks.
- **Fewer preloaded experts** (`INF_MOE_PRELOAD=<n>`, keeping the rest as empty
  slots) shifts bytes from the one-time preload into the prompt timer: p8 64-gen
  prompt+gen total 4484 ms with all preloaded vs 4632 (n=16), 4762 (n=8), 4855
  (n=4); decode alone looked faster (43.7–43.9 ms) because the prompt paid the
  uploads. Default remains all slots preloaded; env kept only as a tuning knob.

**Decode breakdown** (temporary skip-dispatch toggles, removed; p8 8-gen
37.2 ms/tok): removing FFN gate/up+down dispatch 37.2 → 32.8 ms (FFN GEMVs
≈4.4 ms); removing q/k/v GEMVs → 28.4 ms (qkv ≈8.8 ms); removing head (norm +
lm_head 255 MB Q6 + copy) → 34.2 ms (≈3.0 ms); removing o GEMV changed routing
(more misses, +upload) so not a clean measure; host ≈0.3 ms and remaining
~21 ms is o/attention/norms/router/copies/sync. This pointed at (a) 4-row GEMV
for qkv/o and (b) byte-load instructions in prefill GEMMs.

### 2.22 Round 19: 4-output-rows-per-wave Q4_K GEMV

`gemv_q4_k_r4.comp` and `gemv_add_q4k_r4.comp`: one wave32 per **4 output rows**
(`row0 = wg*4`), each lane keeps its K slice and loads the `x` vec4 pair once
per g, reusing it for all 4 rows; rows share wave count/4 and x-load footprint/4.
Per-row expressions, lane positions and accumulation order match the one-row
kernel → **bitwise identical** (ids, warm stats/bytes exact). Dispatched from
`dispatch_gemv` for Q4_K and the MoE o projection when `INF_GEMV_R4` is on
(default; `=0` restores). Measured A/B: p8 64-gen 44.1 → 43.7 ms, prompt B
32-gen 42.7 → 42.0 ms, p16 4-gen 39.2 → 38.8 ms, p8 8-gen 37.0 → 36.8 ms; dense
decode neutral. Gain is small (~1 %) because qkv GEMV is not x-load-bound; kept
on as a strict improvement.

### 2.23 Round 20: prefill weight loads as words + scale words (Q4_K/Q6_K)

Decode GEMVs had word-load reuse since rounds 7–8, but the **prefill GEMM
kernels still byte-loaded** every weight byte (`w8(qo+l)` = one 32-bit load per
byte, 4× redundancy) and re-read scale/min bytes several times per block. Round
20 changes (all **bitwise identical**: same per-(token,output) accumulation
order and expressions; ids + warm stats exact):
- **Q4_K projections** (`gemm_q4_k_n64.comp`): per block, d/dmin from one word
  (2 halves), 8 scales/mins from 3 words via register `scmn` (no byte loads),
  and qs read as 8 words per j-span (4 bytes per inner step).
- **Grouped Q4_K gate/up** (`moe_group_gemm_q4k_16t.comp`,
  `moe_group_gemm_q4k_n64.comp`): same word qs + 3-word scales.
- **Grouped Q6_K down** (`moe_group_gemm_q6k_16t.comp`): 16-byte ql/ql+32/qh
  spans read as 5-word windows with `pack4` (row offsets 0/2 mod 4, like
  `gemv_q6_k`), 4 scales per (n,is) extracted once from 3 words (previously each
  of 32 l re-read qs+scales bytes).
- **Decode gate/up** (`moe_gate_up_silu_q4k.comp`): d/dmin + 3-word scales per
  stream (qs were already words).
Reductions: Q4_K 32-qs-byte j-span went from 32 byte-loads to 8 word loads + 3
scale words; Q6_K block from ~192 qs byte-loads + 256 scale byte-loads to 60
packed word loads + 6 scale words.

Measured (idle GPU; 37 slots/layer; defaults):
- **p16 prefill 2121.8 → 1840.8 ms (204.1 → 235.2 t/s, −13.2 %)**; 4-gen
  38.2 ms (26.2 t/s); hit 45.6 %, 6610 MB; ids unchanged.
- **p8 prefill 1509.7 → 1375.3 ms (143.8 → 157.8 t/s, −8.9 %)**; 8-gen
  35.9–36.0 ms (27.7–27.8 t/s); hit 52.8 %, 6575 MB; ids unchanged.
- **p4 bench runs=2**: prefill 1033.8/1031.6 → **1022.0/1019.7 ms (106.7/106.9
  t/s)**; gen 28.62/27.55 t/s (34.9/36.3 ms); hit 85.2/86.9 %.
- **p2 bench runs=2**: prefill **850.2/755.0 ms (64.7/72.8 t/s)**; gen
  23.83/26.36 t/s (42.0/37.9 ms); overall bench **prefill 89.9 t/s, gen 26.47
  t/s**, hit 82.8 %, 19 807.5 MB (37 slots).
- **prompt B**: prefill 676.5 ms (19.2 t/s; was 699), 32-gen **24.0 t/s
  (41.6 ms; was 23.1)**; hit 85.1 %, 6946 MB; ids identical.
- **64-gen**: p2 22.3 t/s (44.8 ms), p8 23.4 t/s (42.8 ms); 128K q4 unchanged
  (not rerun after round 17; 18 slots).
- dense 0.6B: prompt 18.2 ms (275 t/s), decode 4.5 ms (224 t/s), ids unchanged.
- llama eager `-lm none` same window: prefill 31.90 / 54.73 / 97.80 / 171.16
  tok/s (p2/p4/p8/p16), decode 9.42 / 9.31 / 9.25 / 8.89 tok/s → our prefill
  **2.03–2.28× / 1.95× / 1.61× / 1.37×**; our decode 8-gen **2.5–2.8× / 3.0–3.1×
  / 3.0× / 2.95×**; 64-gen vs round-17 llama `-n 64` (15.7–15.8 t/s, not
  remeasured) ≈2.3× at p8 / 2.2× at p2 with the faster prefill/upload state.

### 2.24 Round 21: 8-token grouped fallbacks (final kernel round)

`moe_group_gemm_q4k.comp` / `moe_group_gemm_q6k.comp` (used for groups with
count < 12; p2/p4 small groups and p8/p16 tail groups) still byte-loaded qs and
re-read scales per l. Rewritten with the round-20 scheme: Q4_K d/dmin from one
word, 8 scales/mins from 3 words (`scmn`), qs as 8 words per j-span; Q6_K 5-word
`pack4` qs windows (offset 0/2 mod 4) + 4 scales per (n,is) from 3 words once.
Per-token accumulation order unchanged; ids identical. Warm stats shift only
0.02–0.05 % (p8 hit 45400→45395, 6574.8→6570.9 MB; p16 76338→76373, 6609.9→6628.8
MB; bench p2/p4 82.8 %, 19 807.5→19 807.8 MB) — compiler FMA contraction in the
restructured loop, accepted as FP-equivalent (same class as round-12 GQA).

Measured (idle GPU, defaults):
- p2 bench runs=2 prefill **831.0/717.6–717.7 ms (66.2/76.6 t/s)** (was 850/755;
  round 17 900/811); gen 24.03/26.11 t/s (41.6/38.3 ms).
- p4 bench runs=2 prefill **993.1/995.5 ms (109.6–109.8 t/s)** (was 1022/1020;
  round 17 1114/1125); gen 28.00/27.47 t/s (35.7/36.4 ms).
- overall bench **prefill 92.7 t/s** (was 89.9), gen 26.31 t/s; hit 82.8 %.
- p8 prefill 1375 → **1363.6 ms (159.1 t/s)**; 8-gen 35.9 ms (27.9 t/s), hit
  52.8 %, 6571 MB; ids `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`.
- p16 prefill 1841 → **1831.5 ms (236.4 t/s)**; 4-gen 38.0 ms (26.3 t/s), hit
  45.6 %, 6629 MB; ids `[576, 3974, 13876, 38835]`.
- prompt B: prefill 676.5 ms (19.2 t/s), 32-gen 1320.0 ms (**24.2 t/s, 41.3 ms**),
  hit 85.1 %, 6946 MB, ids identical.
- dense: 17.4 ms prompt (287 t/s), 4.2 ms decode (239 t/s), ids unchanged.
- eager `-lm none` llama same window (round-20 baseline 31.90 / 54.73 / 97.80 /
  171.16 prefill, 9.42 / 9.31 / 9.25 / 8.89 decode): our prefill **2.08–2.40× /
  2.00–2.01× / 1.63× / 1.38×**; decode unchanged **2.5–3.1×** (8-gen), 64-gen
  p2 22.3 / p8 23.4 t/s.

**Pass assessment (stop):** 21 rounds landed. Prefill is **1.38–2.40×** eager
`-lm none` llama across 55–864 tokens (cold matrix 98–256 t/s vs 55–168), decode
is **2.5–3.1×** at equal `-n 8` and **~1.4–1.5×** at equal `-n 64`, all greedy
ids identical. Round-21 gains are already small (+2–5 % on p2/p4 prefill, <1 % on
p8/p16); the remaining listed levers (small-group only done; q6 GEMV scale words
/ multi-row lm_head, value/rank-aware decode pool eviction + prefetch, GQA-8 /
qkv-o fusion, speculative n-gram) are individually ~1–2 % or high-risk, and
IQ3_XXS is blocked on non-Qwen3 architectures + 8–10 quant types. Returns have
diminished; the pass is complete with the remaining ideas recorded in §5.

### 2.26 Round 22: IQ3_XXS family support (`IQ3_XXS` / `IQ3_S` / `IQ2_S` + `Q5_K` / `Q8_0`)

The local IQ3_XXS models are non-Qwen3 architectures, so this round landed the
quant family in the existing dense + Qwen3-MoE engine and validated it on real
IQ3_XXS GGUFs of Qwen3-0.6B (quantized locally) and Qwen3-30B-A3B (prebuilt
bartowski `Qwen_Qwen3-30B-A3B-IQ3_XXS.gguf`, 11.65 GB — 12.2 GB HF download at
~12 MB/s; the local CPU requant of 30B was ~1 min per expert tensor, too slow).

**Formats (from llama.cpp `ggml-common.h`, build b13413):**
- IQ3_XXS 98 B/256: `d f16`, `qs[64]` = 8×(4 l × 2 grid-index bytes),
  `scales_and_signs[32]` = 8×u32 (4 × 7-bit ksigns index + 4-bit scale in top
  nibble); `db = d*(0.5+scale)*0.5`; 4-value grids from `iq3xxs_grid[256]`.
- IQ3_S 110 B/256: `d(2) qs[64] qh[8] signs[32] scales[4]`; `qh[ib]` high grid
  bits (2 bits per l per grid), direct sign bytes, `db = d*(1+2*scale_nibble)`;
  `iq3s_grid[512]`.
- IQ2_S 82 B/256: `d(2) qs[64] qh[8] scales[8]` where qs[0..31] are grid-index
  bytes and qs[32..63] sign bytes; `db = d*(0.5+scale_nibble)*0.25`;
  `iq2s_grid[1024]` u64 entries (8 bytes).
- Tables: `crates/inf-gguf/src/iq_tables.rs` (generated verbatim from
  `ggml-common.h`; ksigns 128 B, iq3xxs 256 u32, iq3s 512 u32, iq2s 1024 u64 =
  2848 words). `table_words()` is appended to the dense weights buffer and to
  the MoE resident buffer and every slot buffer; kernels take the table word
  offset as a push constant (`tab`). Q5_K (`176 B`: d/dmin, scales[12], qh[32],
  qs[128]) and Q8_0 (`34 B`: d, 32 int8) were added because the IQ3_XXS
  recipes mix them in (Qwen3-0.6B: token_embd Q5_K; 30B bartowski: attn_k
  Q8_0, attn_output/output Q5_K, token_embd IQ3_S, down experts IQ3_S/IQ3_XXS).
- Also fixed: CPU `dequant_q5_k` indexed `qh` as `qh[j*32+l]`; qh is 32 bytes
  with `qh[l]` holding all 8 high bits for position l (bits 2j/2j+1). GGUF
  tensor shapes are normalized by trimming trailing unit dims (llama.cpp writes
  4-D padded shapes).
- CPU dequant: `dequant_iq2_s`, `dequant_iq3_xxs`, `dequant_iq3_s` in
  `inf-gguf`; `block_layout` entries 82/98/110. GPU: `dequant_row_q5k`,
  `dequant_row_iq` (IQ2_S/IQ3_XXS/IQ3_S), `gemv_q8_0`, `gemv_q5k`, `gemv_iq`
  (generic ty 1/2/3), `gemm_q8_0`, `gemm_q5k`, `gemm_iq` (16×32 tile; ty 1/2/3),
  MoE `moe_gate_up_silu_iq` (IQ3_XXS, ty fixed) and `moe_down_accum_iq` (ty 2/3).
  Dense/MoE loaders accept Q8_0/Q5_K/IQ2_S/IQ3_XXS/IQ3_S; MoE dense q/k/v/o,
  embedding, lm_head and experts route through them. Grouped MoE prefill reuses
  `gemm_iq` for IQ experts (gate/up/down) instead of adding a grouped IQ tile.
  Non-Q4_K `attn_output` in MoE decode runs `dispatch_gemv` into `moe_h` + add.

**Verification (same window, idle GPU):**
- Qwen3-0.6B IQ3_XXS (`models\Qwen3-0.6B-IQ3_XXS.gguf`, 266.1 MB, 3.665 BPW;
  recipe IQ3_XXS 112, IQ2_S 56, IQ3_S 28, Q5_K 1, F32 113): with `--kv f16`
  greedy text/ids match llama exactly: `" in the same as the same as the"`,
  32-gen ids `[304, 279, 1852, 438, …]`. Ours prompt 21.8 ms (229.2 t/s) /
  32 gen 182.8 ms (175.1 t/s, 5.7 ms/step); llama prompt 121.76 ms (41.06 t/s)
  / eval 213.32 ms/32 (6.67 ms/tok, 150.0 t/s) → **5.6× prefill, 1.17× decode**.
- Isolated 0.6B override models over Q4_K_M (all match llama text/ids):
  `token_embd=Q5_K` (ids `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`),
  `attn_q/k=IQ2_S`, `attn_v=IQ3_XXS` (exact under `--kv f16`), FFN gate/up/down
  =IQ3_XXS, `attn_output=IQ3_S`, `attn_k=Q8_0`, `attn_output=Q5_K`.
- **KV-format caveat:** parity is checked with `--kv f16` (llama's default).
  Our default q8 KV legitimately changes tokens on these noisy 3-bit models;
  this is not an IQ-kernel issue: on baseline Q4_K_M prompt B 32-gen, our q8 vs
  f16 ids diverge at token 5 (`[1052, 572, 264, 3908, 883, …]` vs
  `[1052, 572, 264, 3908, 3743, …]`) and llama's own q8 vs f16 diverge too
  (`"there was a young girl named Lila. She…"` vs `"…Lila who lived…"`).
- Qwen3-30B-A3B IQ3_XXS (bartowski, 11.65 GB; recipe: IQ3_XXS 120 = gate/up 96
  + down 24, IQ3_S 25 = token_embd + down 24, IQ2_S 48 attn_q, Q8_0 48 attn_k,
  Q4_K 48 attn_v, Q5_K 49 = attn_output + output.weight, F32 241; 579 tensors):
  matches llama greedy ids on `"The capital of France is"` →
  `[12095, 13, 15920, 315, 279, 2701, 374, 279]` (same as our Q4_K_M), and on
  p2/p4/p8/p16 → `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]` (same as
  Q4_K_M); 64-gen p2/p8 prefixes identical.
- 30B speed vs eager `-lm none` llama b13413 (12 GB model > 8 GB VRAM; llama
  with `-ngl 99` offloads part to CPU — same-window hardware result, not a
  pure-kernel comparison):
  | prompt | ours prefill | llama prefill | ratio | ours 8-gen | llama 8-gen | ratio |
  |---|---:|---:|---:|---:|---:|---:|
  | 5 tok | 436 ms (11.5 t/s) | 732 ms (6.83) | 1.68× | 43.2 ms (23.1 t/s) | 175.8 ms (5.69) | ~4.1×* |
  | p2 55 | 1248 ms (44.1) | 5696 ms (9.66) | 4.56× | 30.7 ms (32.6) | 158.5 ms (6.31) | 5.2× |
  | p4 109 | 1640 ms (66.5) | 6065 ms (17.97) | 3.70× | 28.1 ms (35.6) | 160.7 ms (6.22) | 5.7× |
  | p8 217 | 2236 ms (97.1) | 7500 ms (28.93) | 3.35× | 27.8 ms (36.0) | 162.3 ms (6.16) | 5.8× |
  | p16 433 | 3423 ms (126.5) | 9657 ms (44.84) | 2.82× | 30.1 ms (33.2) | 163.4 ms (6.12) | 5.4× |
  (*llama 5-token eval 7 runs includes fixed overhead.) 64-gen: p2 ours 1254 ms
  prefill + 2109 ms gen (**30.3 t/s, 33.0 ms**, hit 49.4 %, upload 8.34 GB) vs
  llama 4662 ms prompt + 7337 ms/63 (**8.59 t/s, 116.5 ms**) = **3.72× / 3.53×**;
  p8 ours 2240 ms + 1989 ms (**32.2 t/s, 31.1 ms**, hit 21.4 %, upload 8.55 GB)
  vs llama 7293 ms + 7319 ms/63 (8.61 t/s, 116.2 ms) = **3.26× / 3.74×**.
- vs our own 30B Q4_K_M: IQ3_XXS p2 prefill 1248 ms vs ~850 ms (the new IQ/Q5_K
  prefill kernels are byte-load, 16×32; not yet word/n64-optimized), while
  64-gen decode is faster: 30.3 vs 22.3 t/s (p2) and 32.2 vs 23.4 t/s (p8)
  (smaller expert slots/misses: 46 slots/layer auto-fit, 2208 slots ×1.79 MiB
  = 3959 MiB after budget fallback from 51). Cold hits are low (10.3 % p2)
  because the new file has no calibrated `.profile.json`.
- Debugging notes: the first 30B run emitted token 0 because `append_ffn`
  pushed `[ty, tab]` to `moe_down_accum_iq` whose PC expects `[tab, ty]`
  (fixed); Q5_K's `qh[l]` layout bug affected both CPU dequant and the Q5_K
  deq/GEMV kernels (fixed).

**Local `S:\qwen4` architecture assessment (not feasible in this round):**
- `Cyber-Tiel-...-IQ3_XXS.gguf` (`qwen35moe`, 12.67 GB): 41 layers, 256 experts
  top-8; **30 SSM layers** (`ssm_a/alpha/beta/conv1d/dt/norm/out` + `attn_gate`
  + `attn_qkv`) and **11 full-attention layers** (`attn_q/k/v/o`, 256-dim
  head norm, 8192-wide q), plus `qwen35moe` shared expert (`ffn_*_shexp` Q6_K,
  gate bias) and an MTP `nextn` layer; needs a hybrid gated-delta-net/SSM
  implementation, not just quant kernels.
- `ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (`ernie4_5-moe`, 8.89 GB): 28
  layers, 64 experts top-6, dense layer 0 (`ffn_gate/up/down`), per-layer
  shared expert (`ffn_*_shexp` Q5_K/Q8_0), router bias `exp_probs_b.bias`;
  expert types are IQ3_S/IQ3_XXS and **IQ4_XS** (not yet implemented).
- `Qwen4-35B-A3B-...-IQ3_XXS-0000{1,2}-of-00002.gguf`: split shards (multi-
  file GGUF not read yet) and `qwen4`/hybrid architecture.
- `Muse-Glimmer-1.5-30B-...-IQ3_XXS.gguf`: unknown arch, not inspected (at
  round 23; text decoder implemented as the CPU backend in round 70, vision +
  DFlash2 remain open).

**Remaining:** word-load/n64 prefill kernels for IQ/Q5_K/Q8_0 (current byte
loads; 30B IQ prefill is 1.5× slower than Q4_K_M), calibrated profile for IQ
files (hot preload), IQ2_XXS/IQ4_XS/IQ4_NL/Q3_K other recipe types, and
architecture work above for the local `S:\qwen4` files.

### 2.27 Round 23: IQ prefill/profile pass + ERNIE-4.5-MoE (IQ4_XS / IQ4_NL / SPM)

**Part 1 — IQ3_XXS prefill speedup + calibrated profile (30B-A3B).**

- New 16×64-tile IQ GEMMs: generic `gemm_iq_n64.comp` and specialized
  `gemm_iq3x_n64`, `gemm_iq3s_n64`, `gemm_iq2s_n64` (generated by
  `tools/ref/gen_iq_n64.py`), 4 tokens × 2 rows/thread, `w32e` 16-bit-aligned
  word loads, `acc4`; `gemm_q5k_n64` (word-loaded ql/qh + 3-word scales) and
  `gemm_q8_0_n64` (word qs). n64 default for Q4_K/Q5_K/Q6_K/Q8_0 (`INF_GEMM64`);
  IQ n64 (`INF_IQ_GEMM64`) selected for IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL;
  16×32 `gemm_iq` fallback. Grouped and sequential MoE IQ paths use n64.
- Fixed the sequential grouped IQ path (`prefill_grouped_chunk`, used with
  `INF_MOE_OVERLAP=0` / profilers) which previously rejected IQ experts
  (`moe gate quant type IQ3_XXS unsupported`): random-read + `ty`/slot-table
  push support added; parity verified.
- Sequential p16 profile (ms): IQ before 2882.8 vs Q4_K_M 2465.5; stages before:
  norm+qkv 203.3, rope+kv 6.5, attn_prefill 199.3, o+add 143.6, FFN+copies
  2184.6 (copies ≈1040). Progress p16 total 3423 (pre) → 2673 (`gemm_iq_n64`)
  → 2426 (`gemm_q5k_n64` + `gemm_q8_0_n64`) → **2106 ms** with profile (205.6 t/s);
  IQ FFN+copies 2862 → 2185 ms, o+add 362 → 144 ms, norm+qkv 362 → 203 ms,
  attention unchanged (~199 ms).
- `inf calibrate models\Qwen3-30B-A3B-IQ3_XXS.gguf --max-new 8 --kv f16 --out
  models\Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json`: 8 prompts, 47,232
  selections, 5 s; auto-loaded. With profile: p2 **785 ms (70.1 t/s**, hit
  73.7 %, upload 2714 MB), p8 **1367 ms (158.7 t/s**, hit 58.4 %), p16
  **2106 ms (205.6 t/s**, hit 50.3 %, upload 3967 MB); greedy ids unchanged.
  64-gen with profile: p2 802 ms prompt / 2398 ms gen (**26.7 t/s, 37.5 ms/tok**,
  hit 80.7 %), p8 1382 / 2286 ms (**28.0 t/s, 35.7 ms**, hit 64.1 %). Current GPU
  window is ~1.3× slower than round 21 (Q4_K_M p2 64-gen 16.9 vs 22.3 t/s);
  same-window llama 30B IQ p2 64-gen: 4532 ms prompt, 8307 ms gen (7.58 t/s) →
  **5.65× prefill / 3.52× decode** (64-gen). 0.6B IQ3_XXS current window 19.7 ms
  prompt (253.3 t/s) / 32 gen 187.6 ms (170.6 t/s) vs llama 116.2 / 219.8 ms.
- One transient VRAM allocation failure after the fallback loop on a p8 run
  (small 11 KiB alloc); immediate retry succeeded.

**Part 2 — ERNIE-4.5-MoE + IQ4_XS/IQ4_NL + SentencePiece.**

- Model `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf` (8.89 GB,
  `ernie4_5-moe`): 28 layers, hidden 2560, 20 q / 4 kv heads (head_dim 128), no
  q/k norm, **NORM RoPE** (interleaved pairs, theta 500000), RMS eps 1e-5;
  **layer 0 dense** (IQ4_XS FFN), layers 1–27 MoE (64 experts top-6, F32 router
  + per-layer `exp_probs_b`: softmax → selection = probs + bias, weights =
  unbiased probs of selected normalized; no weight scale), always-on shared
  expert (n_ff_shexp=3072) added to MoE output, tied output (`token_embd` Q6_K).
  Per-layer types vary: q/k IQ2_S, v Q4_K, o IQ3_S; experts gate/up 16×IQ3_S +
  11×IQ3_XXS, down 10×IQ4_XS + 8×IQ3_XXS + 9×IQ3_S; shexp gate/up 5×Q5_K +
  17×IQ4_NL + 5×Q4_K, down 9×Q8_0 + 10×Q5_K + 8×Q6_K; embed/out Q6_K.
- New formats: **IQ4_XS** (136 B/256: `d` f16, `scales_h` u16, `scales_l[4]`,
  `qs[128]`; `ls = ((scales_l[ib/2]>>4*(ib%2))&0xf) | (((scales_h>>2*ib)&3)<<4)`,
  `dl = d*(ls-32)`, low/high nibbles → kvalues[0..15]/[16..31]) and **IQ4_NL**
  (18 B/32: `d` f16 + `qs[16]`) in `iq_tables.rs` (`KVALUES_IQ4NL`; table region
  2848 → 2852 words), CPU dequant, `gemv_iq` ty 4/5, `gemm_iq4xs_n64`/
  `gemm_iq4nl_n64`, `moe_down_accum_iq` ty 4, and IQ3_S gate/up in
  `moe_gate_up_silu_iq` ty 3.
- `inf-model`: arch allows `ernie4_5-moe`; fields `leading_dense_layers`,
  `n_ff_shexp`, `moe_layer_step`, `has_qk_norm`, `rope_norm_style`,
  `is_moe_layer`. New `rope_norm.comp` (interleaved-pair RoPE, one binding,
  push 36); `rmsnorm.comp` registers 8 → 16 (n ≤ 4096). `MoeEngine` generalized:
  optional q/k norms, dense layer 0 FFN, always-on shared expert (GEMV decode and
  batched GEMM grouped prefill), router bias, tied output fallback; new
  `decode_token_ernie` (sequential all layers) and `prefill_grouped_chunk_ernie`
  (grouped prefill; routed per token, grouped gemm_iq/GEMV).
- Tokenizer: SentencePiece path (`crates/inf-tokenizer/src/spm.rs`,
  `tokenizer.ggml.model=llama`): highest-score bigram merge (ties smaller left),
  tie/resegment with specials, scores, `add_bos_token` (default true),
  `add_space_prefix` (default true), byte tokens `<0xXX>` type 6, user-defined
  type 4 (incl. digits), decode rules; chat template `startswith`/`endswith`
  rewritten to minijinja functions so ERNIE templates render.
- Bug found during bring-up: `gemv_iq` computed IQ4_NL row stride as
  `nblocks*blocksz` (per-256 K-chunk) instead of `(in_dim>>5)*18` (8× too
  small), corrupting layer-2+ shared-expert gate/up; fixed and verified layer-1
  IQ3_S/IQ4_XS kernels against a CPU reference (gate/up max diff 2.3e-5;
  down/expert sum magnitudes match).
- Validation (llama.cpp b13413 eager, `--temp 0`, `--kv f16`): tokenizer ids
  exact for `"The capital of France is"` (`[1,526,9689,315,10298,357]`) and
  the 38-token chat prompt (special tokens + ` thinking`). Deterministic greedy
  prompts exact token-for-token:
  `"The first president of the United States was"` → ` George Washington, who
  served from 1` `[11024,10317,93938,1289,9887,549,93919,4]`; `"1, 2, 3, 4, 5,
  6,"` → ` 7 , 8 , 9` `[93919,10,1089,93919,11,1089,93919,12]`;
  `"def add(a, b): return a + b; print(add(2, 3)) #"` → ` Output: 5\n\nThe code`
  `[16617,93963,93919,8,23,23,700,1623]`; token path and forced grouped path
  agree on these. Open-ended bilingual/OOD continuations can pick a different
  coherent branch vs llama (raw `The capital of France is`: first 5 tokens
  ` Paris.\n为难\n` exact, then ours continues in English; chat prompt ours
  `The user asked, ...` vs llama Chinese `用户问的是…`; token path chose Chinese
  with `哪里` vs llama `什么`), consistent with near-tie branch sensitivity to
  FP summation order/backend (llama partly on CPU); no deterministic mismatch
  found. Default `--kv q8` ran clean (same first 8 chat ids as f16); parity is
  claimed with `--kv f16`.
- Speed (chat prompt 38 tokens, 128-gen, f16, profile, `--ctx 4096
  --expert-cache-mib 6144`, hit 79.8 %): prompt **895 ms (42.4 t/s)**, gen
  **6844 ms (18.7 t/s, 53.5 ms/tok)**; default 16K ctx: 1007 ms / 8111 ms
  (15.8 t/s, 63.4 ms, hit 71.6 %). Llama: 5272 ms prompt (7.21 t/s), 8209 ms/63
  (7.67 t/s, 130.3 ms) → **5.9× prefill / 2.44× decode** (5.2× / 2.07× default
  ctx). Decode is expert-miss-bandwidth-bound (5.47 MB/expert; 30 → 41
  slots/layer raises hit 71.6 → 79.8 %). `inf calibrate` ERNIE: 8 prompts,
  21,222 selections, 9 s. Cold 12-gen run: 641 ms prompt, 741 ms gen (61.8 ms).

### 2.28 Round 24: speculative decoding v1 (prompt-lookup + dense draft) + Stage-0 spikes

**Stage-0 spikes (measured first, then implemented/decided).**

- **Draft acceptance / draft cost (own engine, greedy):** Qwen3-30B-A3B-IQ3_XXS
  target + Qwen3-0.6B-IQ3_XXS dense draft, p2 ctx4096 kv f16 64-gen, k=4:
  proposed 55 tokens, accepted 50 (**90.9 %**), greedy ids identical to the
  no-draft baseline. Draft generation costs 25-29 ms per 4-token block
  (~6-7 ms/token; 0.6B dense decode is ~5.9 ms/token). Loading the draft first
  lets the target MoE auto-fit react to the draft's VRAM use; on this card the
  target fell from 54 to 45 slots/layer (ctx4096 f16), which worsened target
  misses (hit 86.2 -> 82.3 %, upload 36.0 -> 51.5 MB/tok overall).
- **CPU expert GEMV vs PCIe upload** (`tools/ref/cpu_spike*.rs`, AVX2+FMA Q4_K
  GEMV, Ryzen 7 5700X 8C/16T, upload at 6.9 GB/s, 96 GB host RAM):
  * one-thread scalar Q4_K: 2.86 ms (30B expert 2.53 MB) / 7.18 ms (ERNIE-like
    6.33 MB) vs 0.385 / 0.962 ms upload -> **7.4x slower than upload** (why a
    naive CPU-share is pointless).
  * one-thread AVX2: 0.593 / 1.449 ms vs 0.385 / 0.962 ms -> **1.5x slower**.
  * **batched experts with amortized threads** (16x30B experts / 8xERNIE
    experts per batch): 2 threads 0.81-0.84x upload, 4 threads **0.44x**, 8
    threads **0.36-0.37x** upload time. => CPU-share is positive only as a
    persistent multi-thread pool computing a batch of missed experts while the
    GPU works; per-expert thread spawning and single-thread execution are
    negative.
  * **Decision:** do not wire CPU-share into the engine in round 24. The spike
    is positive for batched multi-thread Q4_K, but upload already overlaps
    compute through the transfer queue, ERNIE's mixed IQ3_S/IQ3_XXS/IQ4_XS
    experts need additional CPU kernels, and the exposed-stall fraction must be
    measured first. Recorded as the next optimization candidate after the
    architecture work.
- **Bench matrix + hygiene** (new in this round; full numbers in section 3.5):
  * `inf bench` clears KV/position per run but **not the expert cache**. Run 0
    is therefore cold: 30B IQ3_XXS p2 hit 86.2 % on run 0 vs 91.9 % on runs 1-2;
    ERNIE p2 hit 40.1 % vs 65.4-66.7 %. Use medians of warm runs (or an explicit
    warmup) and report the cold run separately.
  * The table's `MB/tok` column divides all upload bytes of a generate call
    (prompt + decode) by generated tokens only; for long prompts it overstates
    decode bytes. The `[moe]` summary reports bytes over all processed tokens.
    Keep both columns, labelled correctly: table = upload per generated token
    including prefill; summary = bytes per processed token.
  * ERNIE at `S:\qwen4` has no calibrated profile checked in/next to it, so the
    matrix ran without hot preload (34 slots/layer, hit 61.7 % overall).
  * Qwen3-30B-A3B-Q4_K_M bench failed in the current GPU window in the
    slot-allocation fallback (40 -> 39 slots/layer, then a small 11 KiB
    host-visible allocation failed; both f16 and q8 KV). The earlier-window
    baseline was p2 64-gen 16.9 t/s (59.3 ms/tok); not re-measured this round,
    and not caused by an obvious code change (the round-24 capture buffers add
    < 6 MB). Treat as a VRAM-window/auto-fit stability caveat.

**Speculative decoding v1 (implemented; default off).**

- Engine capture path: `SPEC_MAX_DRAFTS = 8`; each engine allocates
  `[8][vocab]` f32 device/host capture buffers and exposes
  `verify_drafts(&[u32]) -> Vec<Vec<f32>>` (Runner dispatches to dense Engine /
  MoeEngine). Dense: one batched `rmsnorm(count=m)` over `xn` + batched lm_head
  GEMM (`dispatch_gemm`, 16-token tile; m <= 8) + one host copy. MoE (Qwen3 and
  ERNIE): `verify_drafts` forces the **sequential grouped** prefill chunk path
  (`prefill_grouped_chunk` / `prefill_grouped_chunk_ernie`, even when the
  overlap pipeline is default, and even below `MOE_GROUP_MIN`), and at the last
  layer replaces the last-token head with `rmsnorm(count=m)` + batched lm_head
  GEMM into the capture buffer. Existing decode/prefill head paths are
  unchanged (`want_logits` vs new `capture_logits` flag).
- Session/CLI:
  * `SpecMode { Off, Prompt, Draft, Auto }`; `--spec off|prompt|draft|auto`
    (default off), `--draft <gguf>` (alias `--draft-model`), `--spec-k` (alias
    `--spec-draft-k`, clamped 1..=8, default 4), `--spec-ngram` (default 3).
    Available on run/chat/bench/serve through the shared model flags.
  * Prompt mode: `prompt_lookup_draft(history, ngram, k)` finds the most recent
    earlier occurrence of the last `ngram` history tokens and copies up to `k`
    following tokens (overlap with the current suffix is allowed, so repeated
    patterns can extend through several blocks).
  * Draft mode: dense draft model loaded before the target; requires equal
    vocab and probe-encode-identical tokenizer (Qwen3-0.6B vs Qwen3-30B
    passes); draft Engine uses target `--ctx`/`--kv`/`--chunk` and YaRN. Draft
    KV is kept in lockstep with the target on prefill (prompt-prefix reuse
    reset/set_pos + suffix prefill), accepted drafts (fed by `verify_drafts`),
    emitted tokens and rollbacks (`set_pos`), so draft KV content always equals
    `kv_tokens`. The draft is synced even in non-spec/non-greedy runs of a
    session opened with `--draft`.
  * Greedy-only verification (pure greedy `SamplingParams::is_greedy`): draft
    block d[0..k] is verified in one target `verify_drafts` pass producing
    target logits Ld after each draft; first mismatch r is found comparing
    L0/Ld[i-1] argmax with d[i]; emitted sequence is d[0..r] + target token
    (replacement at mismatch, bonus token when all accepted). Target/draft KV
    is rolled back to `base + min(emitted, r)`, `kv_tokens` truncated to match
    and accepted drafts appended; when continuing, the replacement token is
    fed to both target and draft. Stop ids / EOS emit nothing and stop; stop
    strings emit the token, trim text and stop; `max_new` can cut a block
    short; rollback in all stop cases keeps KV equal to `kv_tokens`.
  * Non-greedy (`is_greedy` false; e.g. chat/serve default temp 0.7) or
    `--spec off` runs the original loop unchanged (no spec, no behavioral
    change); a loaded draft is still fed each decoded token so its KV stays
    valid if a later call is greedy.
  * `GenResult` gains `spec_drafted` / `spec_accepted`; CLI prints `[spec]
    drafted N, accepted M (P%)`; `INF_SPEC_DEBUG=1` prints per-step base,
    drafts, Ld argmax, r, next and draft/verify/step timings.
- **Correctness validation (greedy ids / text identical to `--spec off`):**
  * 30B IQ3_XXS p2 ctx4096 f16 64-gen, draft k=4: ids identical (64/64).
  * 30B IQ3_XXS p2 16-gen prompt-lookup: ids identical.
  * `--stop-id 3974`: both emit only `[576]`; max-new=3: both emit
    `[576,3974,13876]`; non-greedy `--temp 0.7 --seed 1` 8-gen with draft
    loaded: ids identical `[576,3974,13876,38835,34208,916,279,15678]`.
  * dense 0.6B numeric-pattern prompt 32-gen prompt-lookup: ids identical;
    repetitive-sentence prompt 64-gen: ids identical.
  * ERNIE numeric-pattern prompt 24-gen prompt-lookup (exercises
    `prefill_grouped_chunk_ernie` capture): ids identical.
  * `cargo test --workspace` passes, including 2 new `spec_tests`
    (`prompt_lookup_draft` most-recent match, overlap/miss/edge cases).
- **Measured performance - NOT a speed win with the current verifier:**
  * 30B IQ3_XXS ctx4096 f16 p2 64-gen: baseline **30.7 t/s** (2085 ms,
    32.6 ms/tok, 54 slots, hit 86.2 %) vs draft k=4 **13.8 t/s** (4632 ms,
    72.4 ms/tok, 45 slots, hit 82.3 %, accepted 50/55). `INF_SPEC_DEBUG`:
    each 5-token step = draft 25-29 ms + verify 249-270 ms + rest 35-38 ms;
    `INF_MOE_PROF` on the verify chunk m=4: attn+router 42.7 ms, FFN+copies
    264.6 ms, uploaded 590 MB (DMA ~88 ms). Compare ~163 ms for 4 baseline
    decode steps. The grouped small-m FFN path pads each expert group into an
    8- or 16-token tile (counts 1-4 here) and runs with very low occupancy;
    it is ~2x slower per token than decode, not faster.
  * 30B IQ p2 16-gen: baseline 28.7 t/s (556.8 ms, 34.8 ms/tok) vs prompt
    lookup 17.3 t/s (923.4 ms, 57.7 ms/tok).
  * ERNIE numeric prompt 24-gen (no profile, kv f16): baseline 25.4 t/s
    (944.9 ms, 39.4 ms/tok) vs prompt lookup 11.7 t/s (2044.8 ms, 85.2 ms/tok),
    drafted 28 / accepted 16 (57.1 %), ids identical.
  * dense 0.6B numeric prompt 32-gen: baseline 146.2 t/s (218.9 ms, 6.8 ms/tok)
    vs prompt lookup 92.0 t/s (348.0 ms, 10.9 ms/tok), drafted 41 / accepted 22
    (53.7 %), ids identical. Dense verify m=4 takes 24.2 ms for 4 tokens vs
    ~27 ms for 4 decode steps (the 16-token GEMM tile wastes 4x at m=4);
    draft/verify setup and rejected-draft work dominate.
  * Repetitive-sentence dense prompt 64-gen: 145.3 -> 114.5 t/s (34 drafted,
    11 accepted = 32.4 %); prompt lookup only wins when the model repeats
    verbatim, and even then the verifier must be cheaper than k decode steps.
- **Conclusion / next:** spec v1 is safe, opt-in, and greedy-exact, but is
  slower on this engine because target decode is compute/launch-bound at high
  hit and the only available verifier (batched prefill/grouped chunk) is much
  slower per token for small m than decode. A speedup would need a
  decode-shaped / fused verifier (or MTP/DFlash draft with tiny draft cost) and
  a larger effective batch; kept default-off for now. Next: revisit CPU-share
  with a persistent pool + exposed-stall measurement, then qwen35moe/MTP and
  qwen4exp/split-GGUF.

### 2.29 Round 25: CPU-share of missed MoE experts (Q4_K/Q6_K; +1.46x on Q4_K_M)

**Implementation.** Stage-0 spike (round 24) showed AVX2 Q4_K GEMV is 1.5x slower
than a 6.9 GB/s upload per expert single-threaded, but a batched 16/8-expert
multi-thread run reaches 0.36-0.44x upload time. Round 25 turns that into an
opt-in decode path:

- `crates/inf-engine/src/cpu_share.rs`: AVX2+FMA and scalar Q4_K and Q6_K row
  dot products, plus a persistent worker pool (per-worker mpsc channel, workers
  spawned once per MoeEngine). Work is split into `GateUp` (act[r] = silu(gate.x)
  * (up.x)) and `Down` (out[r] = down.act) row-range tasks, so one or two missed
  experts per layer can still occupy several worker threads. `--cpu-share <n>`
  selects n workers (0 = off, default off).
- Arena: the host arena pointer vector now also covers the fallback (non-imported)
  path (kept for CPU reads and freed in Drop), so expert weights are directly
  readable from host RAM for every layer.
- `MoeEngine`: `resolve_and_stage_ex(..., allow_cpu)` assigns missed experts on
  CPU-capable layers (gate/up/down all Q4_K/Q6_K; all 48 layers of Qwen3-30B
  Q4_K_M) to the CPU: `slots[i] = u32::MAX`, no slot allocation, no staging/
  upload; the expert is counted as a cache miss. Hits always stay on the GPU;
  non-CPU misses use the existing LRU slot + upload path. Policy: engage when a
  layer has at least `INF_CPU_SHARE_MIN` misses (default 2), take at most
  `INF_CPU_SHARE_MAX` experts per layer (default 1); both env-overridable.
- `append_pre_attn` copies the ffn-norm input `xn` (h f32 = 8-10 KB) to a mapped
  host buffer together with the router readback. Qwen3 decode branches to
  `decode_token_qwen_cpu_share` when `cpu_share > 0`: per layer, phase A submits
  the GPU FFN for hits/uploaded misses asynchronously; the CPU pool computes the
  CPU-assigned missed experts from the host arena while the GPU runs; after a
  fence wait the weighted CPU outputs are folded into an h-float host partial,
  copied to the device and added (`x += partial`, new `set_add_cpu` + `cpu_dx_*`
  buffers), then the next layer's pre-attn/router (or final head) is submitted.
  Layers without CPU experts use one command (copies + FFN + next pre-attn).
- Auto-disable: if no MoE layer has CPU-capable expert types (e.g. Qwen3-30B
  IQ3_XXS, ERNIE), `--cpu-share` logs `[moe] cpu-share: no Q4_K/Q6_K expert
  layers ...; disabled` and the normal decode path runs (no regression). IQ3_XXS
  /IQ3_S/IQ4_XS CPU kernels and the ERNIE CPU-share loop are the next step.
- `MoeStats` adds `cpu_experts` / `cpu_ms`; summary appends
  `, cpu N experts (X ms)` when nonzero; `INF_CPU_SHARE_DEBUG=1` prints per-token
  total/gpu-wait/cpu/uploaded; `INF_CPU_SHARE_MIN/MAX` override the policy.

**Correctness.**
- Qwen3-30B-A3B-Q4_K_M, p2, `--kv q8 --ctx 4096 --expert-cache-mib 3500`,
  64-gen: greedy ids identical between baseline and `--cpu-share 4` (64/64);
  ids also identical in all 16-gen policy sweeps and 8-gen spot checks.
- Kernel unit tests `q4k_avx2_matches_scalar` and `q6k_avx2_matches_scalar` pass
  (AVX2/FMA vs scalar, two-block random rows, relative 1e-2). `cargo test
  --workspace` passes.
- CPU FP arithmetic differs from the GPU kernels in general (different summation
  order); on the deterministic p2 prompt the 64-token greedy output matched
  exactly, but this is not claimed bitwise for arbitrary near-tie prompts.

**Performance (same window; Q4_K_M, p2, ctx 4096, kv q8, cache 3500 MiB = 24
slots/layer, 64-gen; baseline gen includes the same prompt/cache state):**

| config | gen 64 | t/s | ms/tok | uploaded MB | hit% | notes |
|---|---|---|---|---|---|---|
| baseline | 5864.5 ms | 10.9 | 91.6 | 24507 | 62.5 | 24 slots/layer |
| `--cpu-share 4` (default min2/max1) | **4009.6-4053.6 ms** | **15.8-16.0** | **62.7-63.3** | **18991** | 62.4 | **1.45-1.46x**; CPU 2045 experts, 1454-1478 ms CPU wall overlapped; gpu-wait 28.1-28.6 ms |

Policy sweep (16-gen, same config; baseline 1020.3 ms / 63.8 ms/tok):
`max=8` (all misses on eligible layers) 80.7 ms/tok; `max=2` 65.2 ms/tok;
`max=1` **56.4-57.3 ms/tok** (4T), 65.5 (2T), 65.6 (6T), 61.1 (8T); `min=1,max=1`
63.1 ms/tok. Why the cap matters: in-engine CPU work per 30B Q4_K_M expert is
~0.67 ms wall vs 0.42 ms to upload 2.92 MB at 6.9 GB/s, so computing a whole
burst of 7 misses per layer exceeds the GPU FFN window and becomes the critical
path; one CPU expert per multi-miss layer hides under the GPU/attention/upload
work while still removing ~22% of upload bytes. The same CPU pool is idle during
GPU-only phases, so the default is deliberately conservative.
Q4_K_M again needed `--expert-cache-mib 3500` (24 slots/layer, 2 slot buffers) in
this window; the default 5632 MiB auto-fit failure from round 24 persists
(40->39 slots then small host alloc failure). With 24 slots, Q4_K_M decode is
strongly upload-bound (~208 MB per processed token in baseline), which is why
CPU-share pays there; the profiled 30B IQ3_XXS (high hit, ~36 MB/tok) has little
upload to remove and its IQ layers are not CPU-capable yet. ERNIE (5.21 MiB
experts, no profile, 34 slots/layer) is the most upload-bound case (~79 MB per
processed token / ~216-255 MB per generated token) and is the next CPU-share
target once IQ3_S/IQ3_XXS/IQ4_XS CPU kernels are added.

- Attempted IQ CPU port (scalar IQ3_XXS/IQ3_S/IQ4_XS kernels added in
  `cpu_share.rs`, ERNIE `decode_token_ernie_cpu_share` loop): **disabled after
  the first test**. ERNIE 16-gen greedy ids diverged from baseline and scalar IQ
  cost was ~12 ms/expert wall (vs 0.76 ms upload for 5.21 MiB), giving 4.7 t/s vs
  17.3 t/s baseline. `supported()` therefore remains Q4_K/Q6_K only; the IQ
  kernels and ERNIE loop are left compiled but unreachable (`--cpu-share` on
  ERNIE logs auto-disable), to be validated against a per-expert reference and
  vectorized in the next round. (After the revert, an ERNIE retry hit the same
  VRAM auto-fit 35-slot/small-host-alloc failure seen on Q4_K_M; the earlier
  ERNIE benchmark ran at 34 slots/layer.)
**Next:** IQ3_XXS/IQ3_S/IQ4_XS CPU GEMV kernels + ERNIE CPU-share loop; reduce
per-layer pool dispatch overhead (per-worker channels, one task set per phase);
then qwen35moe/MTP and qwen4exp/split-GGUF.

### 2.30 Round 26: IQ CPU-kernel diagnosis + qwen35/qwen4 tokenizer + architecture scoping

**IQ CPU kernels: validated per type, IQ4_XS formula corrected, ERNIE stays disabled.**
- Added the diagnostic override `INF_CPU_SHARE_TYPES` (comma list of `q4_k`,
  `q6_k`, `iq3_xxs`, `iq3_s`, `iq4_xs`) to `cpu_share::supported()`. Default
  remains Q4_K/Q6_K only.
- Isolated the ERNIE CPU-share divergence (Round 25) by forcing CPU use per
  expert type on ERNIE p2 ctx4096 f16 8-gen (baseline
  `[23,23,2107,524,2348,274,1530,1597]`):
  * loop-only (all IQ types allowed, `INF_CPU_SHARE_MIN=9`, no CPU assignment):
    ids identical -> ERNIE hybrid loop ordering/dense layer/shared expert/pre-attn
    sequencing is correct.
  * `iq3_xxs` only: ids identical -> IQ3_XXS gate/up/down kernel correct.
  * `iq3_s,iq3_xxs`: ids identical -> IQ3_S gate/up kernel correct.
  * `iq3_s,iq4_xs`: diverged -> **IQ4_XS down kernel/port mismatch**.
- Root cause: the GPU decode down kernel `moe_down_accum_iq.comp` reads
  `scales_l` as one word at byte 4 and shifts by `4*(sub&1)`, while the
  `gemv_iq.comp` IQ4_XS branch and ggml's `dequantize_row_iq4_xs` use
  per-byte `scales_l[ib/2] >> 4*(ib%2)`. Porting the `gemv_iq` per-byte form
  gave wrong ERNIE ids vs the existing GPU path; using the down-kernel form
  (`whole word >> 4*(sub&1)`) reproduces baseline ids exactly. CPU IQ4_XS now
  mirrors the GPU decode formula with a comment. **Open question / potential
  GPU bug:** `moe_down_accum_iq` IQ4_XS vs the ggml reference (and
  `gemm_iq4xs_n64`) disagree on `scales_l` indexing; ERNIE decode baseline was
  not re-checked against llama with identical tokenization in this round
  (a raw llama-completion run differed because of BOS/prompt handling).
  **Resolved in round 27 (below): both GPU kernels were wrong; `gemm_iq4xs_n64`
  shared the same bug. Fixed to the per-byte form; ERNIE p2 raw 16-gen now
  matches llama exactly.**
- ERNIE CPU-share remains **disabled**: scalar IQ kernels cost ~12 ms/expert
  wall (4 threads, row-split) vs 0.76 ms upload for 5.21 MiB, giving 4.7 t/s vs
  17.3 t/s baseline on 16-gen p2. AVX2 IQ3_XXS/IQ3_S/IQ4_XS kernels would be
  needed; even then ERNIE's ~2 ms/layer GPU window leaves little margin, so
  this is lower priority than the hybrid architecture work.

**qwen35 / qwen4 tokenizer support (architecture prep).**
- `inf-tokenizer`: added `QWEN35_PRETOKENIZER` (llama.cpp
  `LLAMA_VOCAB_PRE_TYPE_QWEN35`: explicit-case contractions, Unicode marks in
  words, digit-by-digit numbers) and accept `tokenizer.ggml.pre = qwen35` and
  `qwen4` (both use the qwen35 pre-tokenizer; qwen4's `ignore_merges` flag does
  not change the tested raw ids). `qwen2`/`qwen3` unchanged.
- Verified `inf tok` ids equal `llama-tokenize --ids --no-bos` on Qwen3.5-4B
  (`Qwen3.5-4B-UD-Q5_K_XL.gguf`), qwen35moe
  (`Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`) and Qwen4 shard 1 for:
  `"The capital of France is 123."`, contractions
  (`I'm don't can't we're they'll I'd`), multi-space/newline text,
  `"1, 2, 3, 4, 5, 6,"`, `café — naïve 東京`, and a Python snippet — all
  byte-for-byte id matches (10/12/7/17/7/13 tokens).
- `inf gguf` byte-size table now covers IQ2_XXS (66 B/256), IQ2_XS (74),
  IQ1_S (50) and IQ1_M (56), so `inf gguf --verbose` can inspect the Qwen4
  split shards and all local hybrid models.

**Architecture scoping (measured from the local GGUFs; no engine work yet).**
- `qwen35` dense (`Qwen3.5-4B-UD-Q5_K_XL.gguf`, 3.15 GiB): 33 blocks
  (`blk.0..31` + MTP `blk.32`), hidden 2560, FFN 9216, 16 q / 4 kv heads,
  head_dim 256, partial RoPE (64 dims, 4 sections, theta 1e7), full attention
  every 4th layer (3,7,...,31), other layers Gated DeltaNet (`ssm_*`:
  conv_kernel 4, inner 4096, 16 k heads / 32 v heads ×128, state 128,
  dt_rank 32; `attn_qkv` 8192, `attn_gate` 4096, `ssm_out` 4096→2560),
  FFN Q5_K/Q6_K, MTP block (`nextn.eh_proj/enorm/hnorm/shared_head_norm`).
  Best stepping stone: same hybrid blocks as qwen35moe with dense FFN.
- `qwen35moe` (`Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`, 12.97 GiB):
  41 blocks (40 + MTP `blk.40`), hidden 2048, 16/2 heads ×256, full attention
  at layers 3,7,...,39, Gated DeltaNet at the rest; 256 experts top-8, FFN 512
  (gate/up IQ2_S, down IQ3_XXS; MTP layer uses Q3_K), shared expert Q6_K
  (`ffn_gate_inp_shexp`, `ffn_*_shexp`), `attn_gate`/`attn_qkv` on linear
  layers, MTP `nextn.*` + `blk.40` full attention + MoE. Needs IQ2_S MoE
  kernels, Gated DeltaNet/conv/state kernels, MTP head, Q8_0/Q3_K decode.
- `qwen4exp` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001/00002-of-00002.gguf`,
  14.8 + 20.8 GiB): 2 split shards (shard 1: 912 metadata+tensors; shard 2:
  one Q8_0 `per_layer_token_embd.weight` `[128,160003584]` = 21.76 GiB);
  arch `qwen4exp`: hidden 2048, 16/2 heads, 256 experts top-8 FFN 512,
  Gated DeltaNet + full attention every 4; **hyper_connections** (count 4,
  low_rank 256), **attention indexer** (4 heads ×128, top_k 2048),
  **PLE** (per-layer embeddings, ngram 3, 16 heads, per-layer input 128),
  IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ4_XS/Q4_K/Q5_K/Q6_K;
  `tokenizer.ggml.pre=qwen4` (tokenizer now matches). Much larger scope than
  qwen35moe: needs split-shard loader, IQ1_M/IQ2_XXS/IQ2_XS kernels,
  hyper-connections, indexer, PLE.
- Plan: implement the shared qwen35 hybrid block (Gated DeltaNet + full
  attention + MTP scaffolding) on the 3.15 GiB `Qwen3.5-4B` dense model first,
  then enable 256-expert qwen35moe (IQ2_S MoE); qwen4exp/split-GGUF later.

**Next:** qwen35 dense hybrid engine bring-up (config/validation, Gated
DeltaNet conv/recurrence/state + full attention with head_dim 256/partial
RoPE, MTP head) -> qwen35moe MoE; optionally AVX2 IQ kernels/ERNIE CPU-share
and the IQ4_XS GPU formula check; qwen4exp/split-GGUF after that.

### 2.31 Round 27: IQ4_XS `scales_l` bug fix (ERNIE parity restored)

**Bug.** IQ4_XS blocks are 136 B: `d(f16) scales_h(u16) scales_l[4] qs[128]`.
`scales_l[ib/2]` holds two 4-bit scales: low nibble for even subblock `ib`,
high nibble for odd. The ggml reference (`dequantize_row_iq4_xs`),
`gemv_iq.comp` (`w8(boff+4+(sub>>1))`) and the round-26 CPU port do this
correctly. Two GPU kernels instead read `scales_l` as one little-endian word
and shifted it by `4*(ib&1)`, which uses only the low byte's two nibbles for
all 8 subblocks:
- `shaders/moe_down_accum_iq.comp` (token-by-token decode down projection);
- `shaders/gemm_iq4xs_n64.comp` (grouped/prefill IQ4_XS down projection,
  used by ERNIE prefill).
Both were fixed to per-byte `w8(boff + 4 + (ib>>1))`; the CPU `iq4xs_dot`
kernel was returned to the same per-byte formula.

**Validation (ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS, ctx4096 f16,
cache4000, greedy; ERNIE has IQ4_XS down on 10 of 27 MoE layers).**
- p2 raw prompt (`tools/ref/bench_p2.txt`, 55 tokens): before the fix inf
  produced `"We are given a string \`"` (`[23,23,2107,524,...]`); llama.cpp
  b13413 produces `"I need to analyze this text. The user provided a long
  string of"`. After fixing **both** kernels, inf 16-gen text is exactly
  `"I need to analyze this text. The user provided a long string of"` with ids
  `[23,23,93958,1338,318,23962,501,2286,93937,526,2147,3618,274,1326,1530,315]`
  — exact 16-token match with llama. (Fixing only the decode kernel changed
  the path but still mismatched because prefill `gemm_iq4xs_n64` still used the
  old formula: `[23,93919,23,3050,...]`; both must agree.)
- Numeric prompt `"1, 2, 3, 4, 5, 6,"`: inf text `" 7 , 8 , 9"` ids
  `[93919,10,1089,93919,11,1089,93919,12]` — matches llama `-ngl 99`.
- Code prompt `"def add(a, b): return a + b; print(add(2, 3)) #"`: inf 8-gen
  ids `[16617,93963,93919,8,23,23,700,1623]`, text `" Output: 5"` / `"The code"`
  — matches llama `-ngl 99`.
- Token path vs grouped path on p2 8-gen now agree:
  `[23,23,93958,1338,318,23962,501,2286]`.
- Branch-sensitivity correction: round 23's claim that
  `"The first president of the United States was"` matched llama
  (` George Washington, who served from 1`) was obtained with the buggy
  IQ4_XS formula. After the fix inf produces a different coherent branch
  `" George Washington, and he served from 1789"`; llama itself gives
  `" George Washington, who served from 1"` with `-ngl 99` but
  `" George Washington.\n的真命题。"` with `-ngl 0`, so this prompt is
  backend/near-tie sensitive. Round-23 parity is superseded: exact matches
  confirmed on p2 (16 tokens), numeric and code prompts; first-president is not
  claimed.
- ERNIE p2 16-gen after fix (ctx4096 f16 cache4000): 1070.6 ms (14.9 t/s,
  66.9 ms/tok), uploaded 10914.7 MB, hit 13.4%.
- CPU-share IQ subsets all reproduce the fixed baseline 8-gen ids
  (`iq3_xxs` 931.5 ms; `iq3_s,iq3_xxs` 1499.1 ms; `iq3_s,iq4_xs` 1508.3 ms;
  all three 2036.3 ms) — but scalar IQ is ~12 ms/expert so ERNIE CPU-share
  remains disabled (see 2.30); `supported()` is still Q4_K/Q6_K only.

**Next:** qwen35 dense hybrid engine bring-up (Gated DeltaNet conv/state/
recurrence + full attention head_dim 256/partial RoPE + dense FFN + MTP) ->
qwen35moe (IQ2_S MoE, shared expert); qwen4exp/split-GGUF later; AVX2 IQ
kernels if ERNIE CPU-share becomes worthwhile.

### 2.32 Round 28: qwen35 CPU reference + Q6_K dequant fix (hybrid architecture bring-up)

**qwen35 CPU reference (`crates/inferdna2-cli/src/bin/qwen35_ref.rs`, now built as `inferdna2-qwen35-ref`).**
- Standalone correctness oracle for the Qwen3.5 dense hybrid architecture:
  dequantizes all main-layer weights to f32 once (~16 GiB RAM; ~6 s), then runs
  the full 32-layer forward on CPU (~0.4 s/token): RMSNorm + residual, Gated
  DeltaNet layers (`ssm` conv4 + silu, L2-normalized q/k, sigmoid beta,
  softplus+ssm_a decay gate, delta-rule state `[32][128][128]`, gated RMSNorm,
  `ssm_out`), full-attention layers every 4th block (`attn_q` joint Q+gate per
  head 512 = q256+gate256, q/k RMSNorm, partial NEOX RoPE on first 64 dims,
  GQA 16/4 x256, sigmoid gate, `attn_output`), silu FFN, tied LM head. MTP
  block `blk.32` is skipped (main 32 layers only).
- This gives a validated, inspectable implementation of the qwen35 math to
  port into the Vulkan engine; it is a reference tool, not the production path.
- Debug hooks kept for future kernel work: `QWEN35_REF_TOP` (top-8 logits),
  `QWEN35_REF_LAYERS` (per-layer norms/first values), `QWEN35_REF_L0` (layer-0
  intermediates).

**Validation vs llama.cpp b13413 (Qwen3.5-4B-UD-Q5_K_XL, greedy, raw prompt).**
- Prompt `"The capital of France is"`, 8 tokens: reference text
  `" Paris.\\nA. True\\nB"` ids
  `[11751,13,198,32,13,2912,198,33]` — exact match with llama `-ngl 99`.
- Top logprobs at the prompt: ref / llama — ` Paris` -0.645 / -0.629,
  ` located` -2.817 / -2.828, ` a` -3.157 / -3.169, ` known` -3.370 / -3.408,
  ` the` -3.466 / -3.479, ` ______` -3.762 / -3.776, ` in` -3.838 / -3.851,
  `\\n` -3.814 / -3.864 (CPU f32 vs GPU/llama accumulation order).
- Layer-0 checks via `llama-debug` under WSL (prompt `"The"`): raw input
  embedding first/last values ref `[0.001254,0.001254,-0.038862]` /
  `[0.017163,0.004450,0.011442]` vs llama `[0.0013,0.0013,-0.0389]` /
  `[0.0172,0.0044,0.0114]`; `attn_norm-0` ref
  `[0.185328,0.154079,-4.325703,0.142...]` vs llama
  `[0.1853,0.1541,-4.3257,...]`.

**Bug found and fixed: `inf-gguf` Q6_K dequant read wrong scales for the second
128-value half.** `dequant_q6_k` handled both `n128` halves but indexed
`sc[is+...]` without advancing `sc` by 8 per half (ggml: `sc += 8` inside the
`n128` loop). Every 256-value block's second half (values 128..255) therefore
used the first half's scales (`sc[0..7]` instead of `sc[8..15]`); raw token
embeddings had the last 128 dims scaled/sign-flipped, which made the whole
forward diverge (garbled top tokens). Fixed with `scb = &sc[n128*8..]`; added
unit test `q6_k_second_half_uses_its_own_scales` (synthetic block with
scales 1 vs 2 expects -32 vs -64). This path is the CPU dequantize_row used by
the reference tool and any CPU consumer; GPU kernels were unaffected (and
already matched llama on ERNIE). After the fix Q5_K/Q8_0/F32 dequant and the
hybrid math all validate against llama.

**Next:** port qwen35 dense to the Vulkan engine using the reference as oracle:
arch config/validation, full-attention kernels (head_dim 256, GQA 16/4,
q/k RMSNorm + 64-dim partial RoPE, sigmoid output gate, grouped prefill), Gated
DeltaNet (conv, L2 norm, delta recurrence/state, gated norm), then MTP head;
then qwen35moe (IQ2_S MoE + shared expert + Q3_K/Q8_0 MTP block). qwen4exp/
split-GGUF remains later.

'''
### 2.33 Round 29: project renamed to `inferdna2`

- CLI binary renamed `inf` → **`inferdna2`** (`target/release/inferdna2.exe`);
  help/usage/error strings, log prefix `[inf]` → `[inferdna2]`, OpenAI server
  model id/backend/owner `inf` → `inferdna2`, MoeProfile format
  `inferdna2-moe-profile-v1`, thread names (`inferdna2-worker`/`inferdna2-http`)
  and CPU-share pool names updated. Old `target/release/inf.exe` removed.
- Workspace crates renamed to `inferdna2-*` and Rust imports
  `inf_*` → `inferdna2_*` (the `inf-gguf` directory keeps its path — Windows
  denied the directory rename — but its package is `inferdna2-gguf`); qwen35
  CPU reference tool is now `inferdna2-qwen35-ref`
  (`crates/inferdna2-cli/Cargo.toml` explicit bin).
- Internal debug/benchmark env vars keep the legacy `INF_*` prefix
  (`INF_CPU_SHARE_*`, `INF_MOE_*`, ...) so existing scripts/tools remain valid;
  documented as legacy in README.
- Smoke checks: `inferdna2 --help`, `inferdna2 tok` Qwen3.5 ids
  `[760,6511,314,9338,369]`, Q4_K_M `--cpu-share 4` 8-gen ids
  `[576,3974,13876,38835,34208,916,279,15678]` in 450.2 ms, qwen35-ref 1-gen
  ` Paris` id `11751`; docs `README`/`ARCHITECTURE`/`REQUIREMENTS`/
  `IMPLEMENTATION_PLAN` updated to the new name. No functional change to the
  kernels/models; tests pass.

### 2.34 Round 30: qwen35 dense CPU backend wired into inferdna2 (`run`/`chat`/`bench`/`serve`)

**What landed.** The round-28 qwen35 reference forward is now a real engine backend
instead of a standalone tool:
- `crates/inferdna2-engine/src/qwen35_cpu.rs`: `Qwen35Cpu` (same validated
  Gated DeltaNet + full-attention + FFN + tied-head math; weights dequantized to
  f32 once; f32 conv/delta/KV state; ~16 GiB RAM for 4B, ~5 s load;
  ~2.4 s/token: ~0.4 s LM-head logits + ~2 s 32-layer forward). Exposes
  `new/prefill/decode_token/logits/reset/pos/set_pos`; `set_pos` replays kept
  history; `compute_logits` uses the tied token_embd.
- Tokenizer: Qwen3.5's chat template uses Python-style `startswith/endswith`
  in its multi-step-tool guard; added rewrite rules for
  `content.startswith('<tool_response>')` / `endswith` and a qwen35 fallback
  to the built-in ChatML formatter if later `split/rstrip/lstrip` calls fail.
  `inferdna2 tok Qwen3.5 --chat hi` renders 13 tokens
  `[248045,846,198,5834,248046,198,248045,74455,198,248068,271,248069,271]`;
  chat-mode `inferdna2 run --prompt hi --max-new 1 --ctx 64` -> `"Hello"`
  (13-token prompt, 31.6 s).
- `inferdna2-model`: `ModelConfig::from_gguf` accepts `qwen35` (main layers =
  `block_count - nextn_predict_layers`; common fields mapped; qwen35-specific
  SSM params are read by `Qwen35Cpu`).
- `Runner::Qwen35Cpu` arm covers config/kv/max_ctx/chunk/prefill/decode/logits/
  reset/pos/set_pos/stats/profile hooks; `verify_drafts` returns an error and
  `Session::open` rejects `--spec` on this backend cleanly. `Session` sets
  `kv=f16` for display; `--kv` is ignored (state is f32).
- `inferdna2 run --raw --max-new 8` on Qwen3.5-4B: text `" Paris.\nA. True\nB"`,
  ids `[11751,13,198,32,13,2912,198,33]` — still exact vs llama.cpp; generated
  in ~19 s (~2.4 s/token) after ~12 s prompt (5 tokens) and ~5 s load.
- `inferdna2-qwen35-ref` is now a thin wrapper over `Qwen35Cpu` (single source
  of truth); debug hooks `QWEN35_REF_TOP/LAYERS/L0`, `QWEN35_LOAD_VERBOSE` kept.
- **Correction to round 28/29 wording:** the reference is ~2.4 s/token, not
  ~0.4 s/token; 0.4 s was only the lm-head logits matmul. Load ~5 s, prompt
  5 tokens ~12 s, 8 generated tokens ~19 s (~37 s total).
- This is a CPU fallback/step toward the Vulkan hybrid engine: no GPU kernels
  for Gated DeltaNet or head_dim-256/partial-RoPE/gated full attention yet, MTP
  `blk.32` is skipped, and qwen35moe is not supported yet. `inferdna2 chat`,
  `bench`, `serve` use the same Session/Runner path and therefore work slowly
  on Qwen3.5-4B; speculative decoding is rejected for qwen35 CPU.

**Next:** implement the Vulkan `qwen35` hybrid engine (new GDN/conv/delta/gated-
norm + full-attention kernels, KV f32/f16, token-by-token first then grouped
prefill), validate against `Qwen35Cpu`/llama layer by layer; then qwen35moe
(IQ2_S gate/up MoE + IQ3_XXS down, shared Q6_K expert, Q3_K/Q8_0 MTP block).
qwen4exp/split-GGUF remains later.

### 2.35 Round 31: qwen35 Vulkan hybrid engine (Gated DeltaNet + full attention, token-by-token)

**What landed.** A real Vulkan path for the `qwen35` dense hybrid, default for
Qwen3.5-4B (CPU forward kept as `INF_QWEN35_CPU=1` fallback):
- New shaders: `q35_qprep` (joint Q+gate split per head, q RMSNorm 256, partial
  NEOX RoPE 64 dims, sigmoid gate), `q35_kprep` (k RMSNorm + partial RoPE, writes
  f32 KV cache), `q35_vstore` (V copy), `q35_attn` (GQA 16/4 x256, two-pass
  softmax over f32 KV, gate multiply), `q35_conv` (causal conv1d k=4 + SiLU over
  8192 channels with per-channel state), `q35_delta` (per V head: q/k L2 norm,
  sigmoid beta, softplus(alpha+dt)*ssm_a decay, delta rule over 32x128x128 state,
  out=S^Tq/sqrt(128)), `q35_gnorm` (gated RMSNorm). Registered in `FwdKernels`.
- `Qwen35Engine` (`crates/inferdna2-engine/src/qwen35.rs`): uploads the whole
  GGUF data section once (3141.3 MiB, 441 tensors), f32 KV cache only for the 8
  full-attention layers, conv state 32x8192x3, delta state 32x32x128x128
  (~67 MiB), scratch buffers, descriptor sets; reuses RMsNorm/GEMV(Q4_K, Q5_K,
  Q6_K, Q8_0, F32)/SiLU/residual/embedding-deq-row kernels for the rest. Token
  by token (prompt tokens run through the same decode step); no grouped prefill
  yet; MTP block skipped. Kernel assumptions validated: head_dim 256,
  ssm state/head 128, `full_attention_interval` 4, GQA mapping h/(n_head/n_kv).
- `Runner::Qwen35`; `Session::open` picks `Qwen35Engine` by default for arch
  `qwen35` (CPU fallback if `INF_QWEN35_CPU=1` or `INF_QWEN35_GPU=0`), forces
  prompt-prefix reuse off (no KV/SSM rollback yet), rejects `--spec` for qwen35.
  `inferdna2 run` logs `qwen35 Vulkan backend (token-by-token path; no grouped
  prefill/MTP yet)`.

**Validation (Qwen3.5-4B-UD-Q5_K_XL, greedy).**
- Raw prompt `"The capital of France is"`, 8-gen: text `" Paris.\\nA. True\\nB"`,
  ids `[11751,13,198,32,13,2912,198,33]` — exact vs llama.cpp b13413 (and same
  as the CPU forward). Prompt 5 tokens 157.3 ms (31.8 tok/s); gen 8 tokens
  240.4 ms (33.3 tok/s, 30.1 ms/tok) — ~80x faster than the CPU fallback
  (~2.4 s/tok).
- Prompt top-5 logits GPU: `18.197533 / 16.026127 / 15.686335 / 15.473404 /
  15.377312` (` Paris/located/a/known/the`) — identical to the validated CPU
  reference to 3 decimals and same order as llama logprobs.
- CPU vs Vulkan token-for-token: 12-gen ids both
  `[11751,13,198,32,13,2912,198,33,13,3439,198,15666]`; second prompt
  `"The first president of the United States was"` 8-gen both
  `[9565,6312,13,198,32,13,2912,198]`.
- 24-gen vs llama: first 11 tokens match; at token 11 the branch differs
  (`Answer` vs llama `\\nThinking...`). The CPU reference takes the same
  `Answer` branch, so this is model/branch sensitivity (f32 CPU/Vulkan vs
  llama), not a Vulkan-vs-CPU discrepancy; not claimed exact beyond the tested
  8-gen and prompt logits.
- Chat mode (default template, 17-token prompt), 8-gen: `"The capital of France
  is **Paris**."`; prompt 529.4 ms (32.1 tok/s), gen 239.9 ms (33.3 tok/s).

**Limitations:** token-by-token prefill (long prompts cost ~30 ms/token);
two-pass attention over the full f32 KV cache (no paged/GQA-optimized decode
kernel yet); prompt-prefix cache disabled; `--spec` rejected; MTP `blk.32`
skipped; kernel specialized to head_dim 256 / state 128; qwen35moe still
unsupported.

**Next:** qwen35moe (41 blocks incl MTP; 256 experts top-8 FFN512 IQ2_S gate/up
+ IQ3_XXS down, shared Q6_K expert with gate_inp_shexp; reuse GDN/full-attn
kernels, add IQ2_S MoE + MTP/Q3_K/Q8_0 layer), then grouped prefill/attention
optimization; qwen4exp/split-GGUF later.

'''

### 2.36 Round 32: qwen35moe (35B-A3B, IQ2_S/IQ3_XXS/IQ4_XS experts, shared expert) on Vulkan

**What landed.** `Qwen35MoeEngine` (`crates/inferdna2-engine/src/qwen35moe.rs`),
`Runner::Qwen35Moe`, selected by `Session::open` for arch `qwen35moe`
(Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf; MTP `blk.40` skipped):
- 40 main layers: 30 Gated DeltaNet + 10 full-attention (`full_attention_interval`
  4), reusing the round-31 q35 attention/GDN shaders (`q35_qprep/kprep/vstore/
  attn/conv/delta/gnorm`; GQA is 16 Q / **2** KV heads × 256 here, the shaders
  take `n_kv` from push constants). Hidden 2048, full layers `attn_q` 8192
  (joint q+gate), `attn_k/v` 512, `attn_output` 4096→2048.
- Every layer is MoE: 256 routed experts top-8, expert FFN 512 (`ffn_gate_exps`/
  `ffn_up_exps` IQ2_S, `ffn_down_exps` IQ3_XXS on 37 layers / **IQ4_XS** on
  layers 34/38/39), router `ffn_gate_inp.weight` F32 [2048,256] + softmax top-8
  renormalized; plus always-on shared expert 512 (`ffn_gate/up/down_shexp` Q6_K
  / Q8_0) scaled by `sigmoid(ffn_gate_inp_shexp · xn)` (`q35_shexp_add`).
- New kernel: IQ2_S branch (`ty=1`, 82 B/block) in `moe_gate_up_silu_iq.comp`;
  IQ3_XXS/IQ4_XS down reuses `moe_down_accum_iq.comp` (`ty=2`/`4`);
  `moe_reduce_residual.comp` sums the 8 expert outputs; new
  `q35_shexp_add.comp` (sigmoid-gated shared-expert add).
- `ModelConfig`: accepts `qwen35moe` (main layers = `block_count - nextn` = 40;
  `ffn` falls back to `expert_shared_feed_forward_length` when there is no dense
  `feed_forward_length`; expert/shared counts parsed).
- Bring-up engine design: whole GGUF is **mmap'd** (no 13 GiB copy; `Gguf` moved
  into the engine), resident non-expert tensors packed into a 2036 MiB VRAM
  buffer, and per layer the 8 selected experts are copied from the mmap into a
  host staging buffer and uploaded to a ~9.4 MiB VRAM slot buffer (one
  `cmd_copy_buffer` + IQ tables at the end of the buffer). No cross-token
  expert cache, overlap, CPU-share, or grouped prefill yet; prompt tokens run
  token-by-token; two queue submits per layer (attention+router readback, then
  expert copy+FFN+shared). `QWEN35MOE_DBG=1` prints stage diagnostics.
- Chat template: qwen35moe's GGUF template hits another `startswith` call site
  (line 256) that is not rewritten; `render_chat` falls back to built-in ChatML
  for `qwen35` pre-tokenizer (warning logged once per encode). `tok --chat`
  13 tokens; chat 4-gen `"Hi! How can"`; `--spec` rejected for qwen35 family.

**Validation (greedy; llama.cpp b13413 `-ngl 99 --temp 0`).**
- Raw `"The capital of France is"`, 16-gen: text `" Paris.\\nThe capital of
  France is Paris.\\nThe capital of France is"`, ids
  `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]` —
  exact match vs llama. Prompt 5 tokens 982.8 ms (5.1 tok/s); 16 gen tokens
  2159.7 ms (7.4 tok/s, 135.0 ms/token); model load: resident 2036.0 MiB in
  VRAM, mmap data 12.7 GiB in 1.8 s.
- p2 raw (55 tokens): output `" The quick brown fox jumps over the lazy"` (ids
  `[561,3841,13477,37550,33075,888,279,15217]`), matches llama on the same
  prompt; prompt 7533.6 ms (7.3 tok/s), 8 gen 876.3 ms (9.1 tok/s, 109.5 ms/tok).
- Chat mode (built-in ChatML fallback), 4-gen: `"Hi! How can"`; prompt 2104 ms,
  gen 470.9 ms (117.7 ms/tok).
- `--spec prompt`: `error: speculative decoding is not supported for qwen35 yet`.

**Honest limits:** no expert cache / transfer overlap / CPU-share (each token
uploads ~330 MiB of selected experts: 37×8.19 + 3×9.38 MiB); two submits/layer
and a host router readback per layer; token-by-token prompt; f32 KV only for
the 10 full layers; prompt-prefix cache disabled; MTP `blk.40` skipped (so no
MTP draft yet); qwen4exp/split-GGUF still pending. Next: expert LRU cache +
overlap (or grouped prefill) for qwen35moe, MTP block/draft, then qwen4exp +
multi-shard loader.

'''

### 2.37 Round 33: qwen35moe per-layer LRU expert cache (1.57x; 11.7 tok/s)

**What landed.** Replaced the round-32 always-upload expert slot with a per-layer
LRU expert cache in `Qwen35MoeEngine`:
- `INF_Q35MOE_CACHE_MB` (default **3072**; 0 keeps the minimum 8 slots/layer).
  Cache buffer = `n_layers x slots_per_layer x slot_stride` in VRAM, where
  `slot_stride` = 1.17 MiB (max of gate+up+down over layers, IQ4_XS down on
  34/38/39); IQ tables live at the end of the cache buffer. On this card 3072
  MiB gives **65 slots/layer x 40 layers = 3046.9 MiB**; 4096 MiB gives 87
  slots/layer (4078.1 MiB) and also allocates cleanly alongside the 2036 MiB
  resident weights.
- Each layer keeps `slot_expert` (expert id per slot, `u32::MAX` empty) and
  `slot_tick` (LRU timestamp; global tick increments per layer call). Selected
  top-8 experts hit their existing slot or take a free/LRU slot; only misses
  are copied from the mmap'd GGUF into the host staging buffer (`[i*stride]`
  gate/up/down) and uploaded with one `cmd_copy_buffer` batch (one copy per
  miss) to the cache slot. Kernel offsets (`goff/uoff/doff`) now point at the
  absolute cache slot of each selected expert. The cache persists across
  `reset()` / prompt boundaries (no reload cost after the first prompt).
- `QWEN35MOE_CACHE_DEBUG=1` prints per-token time and cumulative hit rate.

**Measured (Qwen3.5-MoE 35B-A3B, raw 5-token prompt, 16 gen, greedy; identical
ids `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]`
in every configuration):**

| `INF_Q35MOE_CACHE_MB` | slots/layer | cache MiB | gen 16 tokens | tok/s | ms/tok |
|---:|---:|---:|---:|---:|---:|
| round 32 (no cache) | — | — | 2159.7 ms | 7.4 | 135.0 |
| 0 | 8 | 375.0 | 1909.7 ms | 8.4 | 119.4 |
| 1024 | 21 | 984.4 | 1628.0 ms | 9.8 | 101.8 |
| 2048 | 43 | 2015.6 | 1405.0 ms | 11.4 | 87.8 |
| **3072 (default)** | **65** | **3046.9** | **1371.1 ms** | **11.7** | **85.7** |
| 4096 | 87 | 4078.1 | 1370.4 ms | 11.7 | 85.7 |

Default 3072 MiB improves 16-gen generation from 2159.7 ms (7.4 tok/s) to
1371.1 ms (11.7 tok/s, 85.7 ms/tok) = **1.57x**; 4096 gives no further gain on
this prompt. Per-token debug trace (3072 MiB): pos 0 = 0% hit / 262.5 ms (all
320 expert slots cold), pos 4 = 28% hit / 121.2 ms, pos 9 = 46% / 91.3 ms,
pos 15 = 61% / 69.6 ms, pos 19 = 65% / 76.0 ms; cumulative expert hit rate
reaches ~65% by token 19. Prompt 5 tokens: 1105.4 ms (4.5 tok/s; cold cache +
3 GiB zero-fill cache upload adds ~1 s load; total run ~7.3 s vs 6.1 s at
`=0`). Cache init is a single zero-filled host buffer + table upload; no
snapshot/rollback (prefix reuse remains off) and MTP/expert-overlap remain
open.

**Next:** consider expert cache + transfer overlap / router readback batching
(2 submits/layer), MTP `blk.40`/draft, or start qwen4exp + split-GGUF
(hyper-connections, PLE/indexer, IQ1_M/IQ2_XXS/IQ2_XS/Q3_...; 2 shards). Also
remaining optional items: spec rejection sampling/draft-length calibration,
ERNIE/IQ CPU-share.

'''

### 2.38 Round 34: qwen35moe single-submit layer pipeline + table-only cache init

**What landed.**
- `Qwen35MoeEngine::forward_token` restructured from 2 queue submits per layer
  (attention+router wait, then expert copy+FFN wait) to **one submit per layer**:
  submit 0 = embedding row + layer-0 attention/GDN + router-0 readback; then for
  each layer l: submit = expert-copy misses + FFN(l) + shared expert + (if
  l+1<n) attention/GDN(l+1) + router(l+1) readback; for the last layer the
  same submit also appends the final RMSNorm + LM-head + logits copy. Router
  host readback still happens between submits (needed to select experts).
  Total submits/token: 41 instead of 81; helpers `append_attn_router`,
  `stage_experts`, `append_ffn`, `append_head`, `read_router`.
- Expert cache initialization no longer zero-fills/upload the multi-GiB cache:
  only the IQ tables are copied to `cache_bytes` via `upload_at` (small host
  staging + one transfer copy). Saves ~3 GiB host allocation + ~2 s load.
- Stage debug prints (`QWEN35MOE_DBG`) were removed from the hot path by the
  refactor; `QWEN35MOE_CACHE_DEBUG=1` per-token ms/hit trace and
  `INF_Q35MOE_CACHE_MB` remain.

**Measured (Qwen35moe 35B-A3B, greedy; cache default 3072 MiB / 65 slots/layer):**
- Raw `"The capital of France is"`, 16-gen: ids unchanged exact
  `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]`;
  prompt 5 tok **818.3 ms** (6.1 tok/s), 16 gen **1328.0 ms** (12.0 tok/s,
  **83.0 ms/tok**); whole process **5.43 s** (load: resident 2036.0 MiB +
  mmap 12.7 GiB in 1.7 s). Round 33 was 1371.1 ms / 11.7 tok/s (~3% faster
  from the submit reduction); round 32 no-cache was 2159.7 ms / 7.4 tok/s
  (1.63x).
- p2 raw (55-token prompt), 8-gen: `" The quick brown fox jumps over the lazy"`,
  ids `[561,3841,13477,37550,33075,888,279,15217]` (same as llama / round 32);
  prompt **4500.6 ms** (12.2 tok/s) vs 7533.6 ms (7.3 tok/s) in round 32
  (1.67x); 8 gen **463.9 ms** (17.2 tok/s, 58.0 ms/tok) vs 876.3 ms (9.1 tok/s)
  in round 32 (1.89x). The longer prompt fills the 65-slot/layer cache, so
  generation hits are higher than on the 5-token prompt (17.2 vs 12.0 tok/s).
- Load path total run 5.43 s (16-gen) after removing the 3 GiB zero-fill.

**Still open:** no transfer/compute overlap (copy and FFN still serialize in
the same submit), no grouped prefill, no MTP `blk.40`, no CPU-share for
IQ2_S/IQ3_XXS/IQ4_XS, prompt-prefix cache disabled. qwen4exp + split-GGUF
remains the last major architecture item; MTP needs Q3_K kernels + a batched
verify path.

'''

### 2.39 Round 35: hybrid prompt-prefix reuse via full state snapshots (qwen35 / qwen35moe)

**What landed.** Hybrid engines keep f32 KV (full-attention layers) plus conv and
delta state; they had prefix reuse disabled because arbitrary rollback is not
implemented. Now `Session::generate` saves a full state snapshot at the end of
each generation and restores it when the next prompt's reused prefix length
equals the snapshot position exactly (typical multi-turn chat / repeated
completion prompts):
- `Runner::{supports_state_snapshot, snapshot_state, restore_state}`; engine
  methods on `Qwen35Engine` and `Qwen35MoeEngine`.
- Snapshot format (helpers in `lib.rs`, magic `Q35S`): header
  `[magic, pos, n_slots, kv_n, conv_elems, delta_elems]`, then per full-attention
  slot the used KV region (`pos * kv_n` floats K and V, copied from
  `slot * max_ctx * kv_n`), then the whole conv state and delta state. Only the
  used KV prefix is copied (not the full max_ctx cache). A host-visible coherent
  `snap_buf` (max of conv/delta/full-KV-slot size) stages each region with
  `COMPUTE→TRANSFER` barriers; restore copies the regions back and finishes with
  a `TRANSFER_WRITE→SHADER_READ` barrier. Snapshot bytes are verified against the
  engine layout and `pos <= max_ctx`; mismatch → fallback reset.
- `Session` has `state_snapshot: Option<(u32, Vec<u8>)>`; cleared on reset and
  errors. Reuse logic: if `reuse > 0` and snapshot position == reuse, restore
  (no reset, no `set_pos`); otherwise for arch `qwen35`/`qwen35moe` force
  reuse=0 (rebuild from position 0; CPU fallback `Qwen35Cpu` has no snapshot and
  keeps replaying via `set_pos` when not forced, but Session forces reuse=0 for
  the family when not restored).
- Cost: one snapshot per generate (only used KV + conv/delta state; e.g.
  qwen35moe at pos 12 is ~70 MiB → a few tens of ms), stored in host RAM for the
  session. No disk persistence; snapshot is overwritten after the next
  generation; partial/shorter prefixes do not restore (exact position only).

**Validation (via `inferdna2 serve`, greedy, `/v1/completions`).**
- Qwen3.5-4B dense (`--port 8099 --ctx 128`):
  - req1 prompt `"The capital of France is"` (5 tok), 8 gen: `" Paris.\nA. True\nB"`;
    log `5 prompt tok (0 cached, 5 new), 8 gen tok, 158 ms prompt, 238 ms gen
    (33.7 tok/s)`.
  - req2 prompt `"The capital of France is Paris.\nA. True\nB"` (13 tok = previous
    fed 12 + `B`), 4 gen: `". False\nAnswer"`; log `13 prompt tok (12 cached, 1
    new), 4 gen tok, **34 ms prompt** (vs 158 ms for 5 tokens), 102 ms gen
    (39.2 tok/s)`; response `cached_tokens: 12`.
- qwen35moe 35B-A3B (`--port 8098 --ctx 128`):
  - req1 prompt `"The capital of France is"` (5 tok), 8 gen:
    `" Paris.\nThe capital of France is"`; log `5 prompt tok (0 cached, 5 new),
    808 ms prompt, 636 ms gen (12.6 tok/s)`.
  - req2 prompt `"The capital of France is Paris.\nThe capital of France is"`
    (13 tok = previous fed 12 + ` is`), 8 gen: `" Paris.\nThe capital of France
    is"`; log `13 prompt tok (12 cached, 1 new), **68 ms prompt** (vs 808 ms),
    483 ms gen (16.6 tok/s, warm cache)`; response `cached_tokens: 12`.
- Both outputs match the un-cached greedy continuation; `cargo build --release`
  clean; tests pass (gguf 3, engine 4, serve 2, tokenizer 1).

**Limits:** snapshot matches only the exact previous generation-end position
(prefix shorter/longer or the identical prompt with reuse = len-1 falls back to
a full reset); no disk persistence / multiple snapshots; snapshot restore is not
used with speculative decoding (spec is rejected for the qwen35 family anyway);
CPU fallback still re-prefills from 0. MTP `blk.40`, qwen4exp + split-GGUF, and
qwen35moe copy/compute overlap remain open.

'''

### 2.40 Round 36: qwen35moe cache default 4096 MiB + real chat template rendering

**What landed.**
- qwen35moe expert cache default raised from 3072 to **4096 MiB** (87
  slots/layer = 4078.1 MiB on this model) and made allocation-safe: if
  `alloc_bytes` fails the target halves (`cache_mb /= 2`) and recomputes
  cap/bytes/tab_word until it fits, down to the 8-slot minimum; a warning is
  printed per retry and the table/cache initialization uses the final layout.
  `INF_Q35MOE_CACHE_MB` still overrides (0 → minimum 8 slots/layer; values that
  push the cache over 4 GiB are halved before allocation).
- Chat-template compatibility: `rewrite_py_str_methods` in the tokenizer now
  generically rewrites `ident.startswith(...)` / `ident.endswith(...)` (any
  simple identifier receiver) into the minijinja functions already registered
  by `render_chat`, instead of only the two hard-coded ERNIE/Qwen3.5 patterns.
  qwen35moe's GGUF template (`_rc.startswith('<tool_response>')` at line 256)
  now renders natively; the built-in ChatML fallback remains for templates that
  use unsupported Python string methods (e.g. chained `split/rstrip/lstrip` on
  assistant think text).

**Measured (qwen35moe 35B-A3B, greedy; cache 4096 MiB = 87 slots/layer):**
- Raw `"The capital of France is"`, 16-gen: ids unchanged exact
  `[11751,13,198,760,6511,314,9338,369] x2`; prompt 5 tok 900.1 ms (5.6 tok/s),
  gen 16 tok **1324.9 ms (12.1 tok/s, 82.8 ms/tok)** — same as 3072 MiB
  (1328.0 ms) within noise; whole process ~5.4 s (table-only init).
- p2 raw 55-token prompt, 8-gen: `" The quick brown fox jumps over the lazy"`
  (ids `[561,3841,13477,37550,33075,888,279,15217]`, unchanged); prompt
  **4418.7 ms (12.4 tok/s)** vs 4500.6 ms at 3072 / 7533.6 ms round 32; gen
  **426.2 ms (18.8 tok/s, 53.3 ms/tok)** vs 463.9 ms at 3072 (17.2 tok/s) and
  876.3 ms round 32 (9.1 tok/s). 4096 MiB gives ~9% gen gain on the long prompt;
  16-gen short prompt is unchanged (cache not full yet).
- Chat template: `inferdna2 tok qwen35moe --chat hi` now renders the real
  template (**192 tokens**, includes the model's built-in ~180-token system
  prompt) instead of the 13-token ChatML fallback. `inferdna2 run qwen35moe
  --prompt hi --max-new 8 --ctx 256` with the real template:
  `"Hi. What do you need?"` (7 tokens, stop); prompt 192 tok **12075.5 ms
  (15.9 tok/s, cold)**, gen 7 tok 404.0 ms (17.3 tok/s, 57.7 ms/tok).
  Dense qwen35 `tok --chat hi` remains 13 tokens.
- `cargo build --release` clean; tests pass (gguf 3, engine 4, serve 2,
  tokenizer 1).

**Notes/limits.** The real qwen35moe chat prompt is much longer (built-in
system prompt), so first-turn chat is slower; state-snapshot reuse (round 35)
makes follow-up turns cheap when the prefix matches exactly. MTP `blk.40`,
qwen4exp + split-GGUF, and qwen35moe copy/compute overlap remain open.

'''

### 2.41 Round 37: speculative rejection sampling + adaptive draft length

**What landed (optional spec-decode items; grep-exact greedy path unchanged).**
- `sampling.rs`: factored the exact filtered/normalized sampler distribution into
  `build_dist(logits, history, params) -> (ids, probs)` and added
  `prob_of`, `residual_dist` (normalized `max(0, q - p)`), `Sampler::sample_dist`
  and `Sampler::next_uniform`. `Sampler::sample` now draws from `build_dist`;
  greedy still consumes no RNG. Penalties / temperature / top-k / top-p / min-p
  semantics are unchanged. New unit test `distribution_and_residual` checks
  softmax normalization, top-p renormalization, full-rejection residual and
  partial-overlap residual.
- `Session::generate`: `spec_active` is now `Prompt => greedy only`,
  `Draft => any sampling when a draft model is loaded`. Non-greedy draft path:
  1. draft model samples each of the k drafts from its filtered distribution p_i
     (separate `Sampler` seeded `seed ^ 0x9E3779B97F4A7C15`), storing p_i;
  2. target `verify_drafts` returns logits after each draft; target distribution
     q_i is built from the logits *before* draft i (the current logits for i=0,
     `lds[i-1]` otherwise) with `history + drafts[..i]`;
  3. accept draft i with probability `min(1, q_i(x)/p_i(x))` using a uniform
     draw from the target sampler;
  4. on the first rejection at i, sample the replacement token from
     `residual_dist(q_i, p_i)`, set accepted count = i; if all k accepted, sample
     the bonus token from the target distribution after the draft block;
  5. the shared emit / KV rollback / target+draft feed tail is the same as the
     greedy path (accepted drafts are fed by verify; the replacement/bonus token
     is decoded into both caches after rollback).
- Adaptive draft length: new `Session.spec_k_cur` starts at `--spec-k` and, after
  each step, grows by 1 (up to `SPEC_MAX_DRAFTS=8`) when the whole block was
  accepted (`r == k`) or shrinks to `max(1, r)` on a rejection; used for prompt
  lookup, greedy draft and rejection sampling, and printed as `k_next` in
  `INF_SPEC_DEBUG=1`. `--spec prompt` remains greedy-only (non-greedy prompt
  mode falls through to the baseline sampling loop, bit-identical to `--spec
  off`).

**Validation.**
- Unit: `cargo test -p inferdna2-engine --lib` → 5 passed (incl.
  `distribution_and_residual`); whole workspace tests pass.
- 0.6B self-draft, greedy, `--spec-k 2`, 12-gen raw `"The capital of France
  is"`: baseline ids `[7407,304,279,1852,3082,438,279,1852,3082,438,279,1852]`
  == `--spec draft` ids (exact). `INF_SPEC_DEBUG`: r=2 k_next=3, r=3 k_next=4,
  r=4 k_next=5 (length grows on full acceptance).
- 0.6B self-draft, non-greedy `--temp 0.8 --top-p 0.9 --top-k 40 --seed 7`,
  12-gen: baseline ids `[7407,304,279,1112,937,23754,785,4226,374,279,6722,315]`;
  rejection-draft ids `[304,279,3082,315,279,32671,62,624,785,32671,62,374]`
  (different RNG stream, valid sample); debug shows r=3,4,3 accepted and
  k_next=4,5,6.
- `--spec prompt --temp 0.8 ...` non-greedy: ids identical to baseline
  `--spec off` (verified equal; prompt lookup inactive for non-greedy).
- Qwen3-30B-A3B-IQ3_XXS target + Qwen3-0.6B-IQ3_XXS draft, greedy 8-gen:
  baseline `[12095,13,15920,315,279,2701,374,279]` == `--spec draft --spec-k 2`
  ids. Real draft acceptance is low (r alternates 0/1), debug shows adaptive
  k 2→1→2→1→2→1.
- Same 30B+0.6B pair, non-greedy `--temp 0.8 --top-p 0.9 --top-k 40 --seed 7`,
  8-gen: output `" Paris. The capital of the United Kingdom"`, ids
  `[12095,13,576,6722,315,279,3639,15072]`; debug shows rejections (r=0 at
  steps 1/3/5) with residual/bonus replacements and k adaptation — the residual
  path is exercised end-to-end without errors.
- Spec remains slower than no-spec on this engine (small-m verifier; §2.28), so
  `--spec` stays opt-in/off by default. Greedy output remains exact vs `--spec
  off` for both prompt and draft modes.

**Flags:** `--spec off|prompt|draft|auto`, `--draft`, `--spec-k` (initial draft
length 1..8; now adaptive up to 8), `--spec-ngram`; `--spec prompt` greedy-only;
non-greedy drafting uses rejection sampling. `INF_SPEC_DEBUG=1` prints r/next/
k_next. MTP/DFlash-style drafters and faster verification remain future work.

'''

### 2.42 Round 38: hybrid prompt reuse for identical prompts and prefixes (dual snapshots)

**What landed.** Round-35 snapshot reuse only matched the *end-of-generation* state
exactly. `Session` now keeps **two** hybrid state snapshots (each = `pos`,
state bytes, and the logits at that position):
- `prefill_snapshot` saved right after prefill at `pos == prompt.len()` (state +
  logits for the last prompt token);
- `end_snapshot` saved at the end of `generate()` at `pos == runner.pos()` (state
  + logits for the next token).
Reuse selection: compute `lcp` between the new prompt and `kv_tokens`; try
`end_snapshot` first (extended chat prompts), then `prefill_snapshot` (identical
prompt or a prompt that is a prefix of the previous KV); restore when the
snapshot position equals `lcp` (or the legacy `reuse`). If `reuse ==
prompt.len()` the prefill suffix is empty and the stored snapshot logits are used
directly (no forward pass at all); otherwise the snapshot state is restored and
only the suffix is prefilled. Both snapshots are cleared on reset/error and
replaced after each request; snapshot/restore timing is outside the reported
`prefill_ms` (server log shows `0 ms prompt` for full reuse).

**Validation (`inferdna2 serve`, greedy `/v1/completions`, ctx 128).**
- Qwen3.5-4B dense (port 8097):
  - req1 prompt `"The capital of France is"` (5 tok): 0 cached, 5 new, **158 ms
    prompt**, 238 ms gen (33.6 tok/s), `" Paris.\nA. True\nB"`.
  - req2 identical: **5 cached, 0 new, 0 ms prompt**, 240 ms gen, identical
    output.
  - req3 extended prompt `"The capital of France is Paris.\nA. True\nB"` (13 tok):
    **12 cached, 1 new, 34 ms prompt**, 103 ms gen (39.0 tok/s),
    `". False\nAnswer"`.
  - req4 identical to req3: **13 cached, 0 new, 0 ms prompt**, 103 ms gen,
    identical output.
- qwen35moe 35B-A3B (port 8096):
  - req1 5 tok: 0 cached, 5 new, **829 ms prompt**, 651 ms gen (12.3 tok/s),
    `" Paris.\nThe capital of France is"`.
  - req2 identical: **5 cached, 0 new, 0 ms prompt**, 255 ms gen (31.4 tok/s —
    warm expert cache), identical output.
  - req3 extended 13 tok: **12 cached, 1 new, 69 ms prompt**, 490 ms gen
    (16.3 tok/s).
  - req4 identical to req3: **13 cached, 0 new, 0 ms prompt**, 255 ms gen
    (31.4 tok/s), identical output.
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Notes/limits.** Prefix reuse still requires the new prompt's common prefix with
`kv_tokens` to land exactly on a snapshot position (no arbitrary-position
rollback); if neither snapshot matches, the hybrid engine resets to position 0.
Two snapshots per session double host snapshot memory (dominated by the fixed
conv+delta state, e.g. ~70 MiB each for qwen35moe; up to ~340 MiB each for
qwen35 at ctx 4096 near full context due to the f32 KV prefix). MTP `blk.40`,
qwen4exp + split-GGUF, and qwen35moe copy/compute overlap remain open.

'''

### 2.43 Round 39: multi-turn chat prompt reuse via assistant-header boundary snapshots

**Problem.** Round 38's dual snapshots only matched the end-of-generation state or
the full prompt length. Multi-turn chat never hit either: the generation prompt
ends with the assistant header **plus the thinking scaffold**
(`<|im_start|>assistant\n thinking\n\n</think>\n\n`), while assistant messages in the
history are rendered without that scaffold, so the LCP with `kv_tokens` ends at
the assistant header (`<|im_start|>assistant\n`, 3 tokens) — before any snapshot
position. Serve tests showed `cached_tokens = 0` on every chat turn.

**What landed.** Session now records assistant-header boundaries while
prefilling:
- `assistant_header_ends(tok, prompt)` scans `prompt` for the 3-token
  `<|im_start|>assistant\n` sequence (`tok.encode(...)`) and returns the index
  right after each header.
- `Runner::prefill_with_snapshots(ids, snap_after)` (implemented in
  `Qwen35Engine`/`Qwen35MoeEngine`, fallback to plain prefill for other
  backends) saves a full state snapshot after the selected token counts during
  the suffix prefill. Session keeps at most the **last 4** header-boundary
  snapshots from the current prompt (no logits — they are only used for partial
  prefixes; a full-prompt match is still handled by the prefill/end snapshot
  which carry logits).
- Snapshot selection order: `end_snapshot` → `prefill_snapshot` →
  boundary snapshots (newest data, at most 4); restore when the snapshot
  position equals `lcp` (or legacy `reuse`). All snapshot sets are cleared on
  reset/error, and boundary snapshots are replaced by each prefill. Snapshot
  captures are included in the reported prompt time when they happen during the
  suffix prefill.

**Validation (`inferdna2 serve`, greedy `/v1/chat/completions`).**
- Qwen3.5-4B dense (port 8094, ctx 512) — 3-turn chat `hi` → `What is 2+2?` →
  `And 3+3?`:
  - turn1: 13 prompt tok, 0 cached / 13 new, 735 ms prompt, 240 ms gen; reply
    `Hello! How can I help you today`.
  - turn2: 38 prompt tok, **9 cached / 29 new**, 1239 ms prompt, 240 ms gen;
    reply `2 + 2 = **4**`.
  - turn3: 62 prompt tok, **34 cached / 28 new**, 1228 ms prompt, 240 ms gen;
    reply `3 + 3 = **6**` (was 1928 ms prompt with 0 cached before this round;
    ~1.57x faster prompt on turn 3).
- qwen35moe 35B-A3B (port 8093, ctx 512) — same 3-turn chat (real 192-token
  template):
  - turn1: 192 prompt tok, 0 cached, **11730 ms prompt**, 386 ms gen (18.2 t/s);
    reply `Hi. What do you need?`.
  - turn2: 220 prompt tok, **199 cached / 21 new**, **1503 ms prompt**, 110 ms
    gen; reply `4.` (no-reuse would be ~220 prompt tokens).
  - turn3: 242 prompt tok, **222 cached / 20 new**, **1352 ms prompt**, 88 ms
    gen; reply `6.`.
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Limits/notes.** Boundary snapshots are tied to exact assistant-header
positions; arbitrary prefix rollback is still unsupported (mismatch → reset).
Memory: up to 4 boundary + prefill + end snapshots per session (fixed
conv+delta state dominates, ~70 MiB per snapshot for qwen35moe at short context;
up to ~340 MiB each for qwen35 at ctx 4096 near full context). Snapshot
capture/restore runs synchronously and is not free; for short chat turns the
capture cost is visible in prompt time. MTP `blk.40`/`blk.32`, qwen4exp +
split-GGUF, and qwen35moe copy/compute overlap remain open.

'''

### 2.44 Round 40: fast hybrid state snapshots (host-cached staging + batched region copies)

**Diagnosis.** `INF_SNAP_DEBUG=1` on the round-39 chat path showed snapshot **save**
cost ~434 ms for a ~71 MiB dense state (stable across positions: 433.6–459.6 ms),
while restore was only ~15 ms. The staging buffer was `HOST_VISIBLE |
HOST_COHERENT` without `HOST_CACHED` (write-combined on this GPU), so mapping and
`memcpy`-ing the 70 MiB state into a host `Vec` ran at ~160 MB/s. Snapshot saves
happen up to 4× per request (boundary snapshots during suffix prefill, prefill
snapshot, end snapshot), which dominated short multi-turn chat prompt time.

**What landed.**
- `snap_buf` allocation now prefers `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`
  and falls back to plain coherent if unsupported (both `Qwen35Engine` and
  `Qwen35MoeEngine`). Map+read of the staging buffer is now cached (~24 ms for
  70 MiB instead of ~434 ms).
- Snapshot copy helpers were replaced by batched region copies:
  `snap_read_regions` / `snap_write_regions` pack as many `(offset, len)` regions
  per submit as fit in `snap_buf`, so a snapshot is 4 submits (K group, V group,
  conv, delta) instead of one submit per region (18 for dense, 22 for qwen35moe).
  In-memory snapshot layout is now header + K-used regions for all slots +
  V-used regions for all slots + conv + delta (save and restore updated
  together; snapshots are never persisted, so no compatibility concern).
- `INF_SNAP_DEBUG=1` prints `[snap]` timings for prefill boundary snapshots,
  prefill/end saves, and restores (useful for future tuning).

**Validation.** Greedy 3-turn chat (`hi` → `What is 2+2?` → `And 3+3?`), same
outputs as round 39 (`Hello! How can I help you today` / `2 + 2 = **4**` /
`3 + 3 = **6**` for dense; `Hi. What do you need?` / `4.` / `6.` for qwen35moe):
- Dense Qwen3.5-4B: snapshot save **23.5–26.6 ms** (was 433.6–459.6 ms; ~17×),
  restore 14.8–15.3 ms. Prompt times: turn1 **444 ms** (was 735), turn2 **946 ms**
  (was 1239, cached 9/29 new), turn3 **900 ms** (was 1228, cached 34/28 new;
  0-cached baseline was 1928 ms). Gen unchanged (240 ms, 33.3–33.5 t/s).
- qwen35moe 35B-A3B: snapshot save **34.8–36.6 ms** (~95 MiB state with KV at
  those positions), restore 20.1–20.4 ms. Prompt times: turn1 **11335 ms** (was
  11730), turn2 **1096 ms** (was 1503, cached 199/21 new), turn3 **938 ms** (was
  1352, cached 222/20 new). Gen unchanged (18.2–22.6 t/s).
- `cargo build --release` clean; tests pass (gguf 3, engine 5, serve 2,
  tokenizer 1).

**Notes.** Round-39 prompt times in §2.43 were measured before this fix and are
superseded by the numbers above. Snapshot staging memory is still one buffer of
`max(conv, delta, KV-slot)` (~70–95 MiB at these positions); host snapshot
storage remains up to 4 boundary + prefill + end snapshots per session. Further
ideas: reuse/copy-on-write snapshot buffers, snapshot at arbitrary prefix depth
(rolling snapshot ring), and MTP qwen35moe `blk.40` / qwen4exp + split-GGUF.

'''

### 2.45 Round 41: split-GGUF loader (`GgufSet`) + merged `gguf` inspection

**Why.** The next architecture target, `qwen4exp` (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS`),
ships as two shards (`-00001-of-00002.gguf` 14818.1 MiB with 911 tensors and all
metadata, `-00002-of-00002.gguf` 20752.4 MiB with only the 20.76 GiB
`per_layer_token_embd.weight [128,160003584] Q8_0` plus `split.*` keys). The old
`Gguf::open` only saw the shard it was given.

**What landed (`crates/inf-gguf`).**
- New `GgufSet { path, shards: Vec<Gguf>, split_count, index }`:
  - `GgufSet::open(path)` detects a split set from `split.count` metadata or the
    `<base>-0000i-of-0000N.gguf` filename convention (any shard path works);
    derives and opens all `1..=count` shards from the same directory, verifies
    `split.no` / `split.count`, and rejects duplicate tensor names across shards.
  - Metadata accessors (`value/get_str/get_u32/get_u64/get_f32/get_bool/
    get_array/get_string_array/architecture/primary`) read from the shard that
    carries the metadata (normally shard 1; split-only shards carry just
    `split.*`).
  - Tensor access is shard-transparent: `tensor(name)`, `tensor_with_shard(name)`,
    `tensor_bytes(name)` (raw quantized bytes from the owning shard's mmap),
    `tensors()` (all tensors with owning shard index), `total_tensors()`,
    `total_bytes()`, `is_split()`.
  - Unit test `split_name_parsing` covers valid names and rejects non-split /
    zero / out-of-range / wrong-width names.
- `inferdna2 gguf <file>` now uses `GgufSet`: prints a split summary (shard
  count, total tensors, per-shard file + tensor count + MiB), merged metadata /
  tokenizer / type histogram, and all tensors with an `sN` shard tag; pointing it
  at either shard resolves the complete model. Single-shard output is unchanged
  apart from "sum of shards" wording.
- Existing `Gguf`, tokenizer, and single-shard paths are untouched.

**Validation.**
- `inferdna2 gguf Qwen4-...-00001-of-00002.gguf` (and the shard-2 path):
  `split: 2 shards, 912 total tensors, 35570.5 MiB total file size`; shard 1 =
  911 tensors / 14818.1 MiB, shard 2 = 1 tensor / 20752.4 MiB; architecture
  `qwen4exp`; tensor `[911] per_layer_token_embd.weight [128, 160003584] Q8_0
  21760487424 B ... s2` merged into the listing; the 912-tensor list includes
  both shards.
- `inferdna2 tok Qwen4-...-00001-of-00002.gguf "The capital of France is"`:
  5 tokens `[760, 6511, 314, 9338, 369]`, pieces `["The","Ġcapital","Ġof",
  "ĠFrance","Ġis"]`, roundtrip ok.
- Single-shard regression: `gguf Qwen3.5-4B` → 441 tensors, 3151.7 MiB,
  architecture `qwen35`; all tests pass (`inferdna2-gguf`: 4 passed).
- `cargo build --release` clean.

**Limits / next.** This is loader groundwork for qwen4exp; no qwen4exp inference
yet. Still needed: `ModelConfig` parsing from `GgufSet` (`qwen4exp` metadata),
BF16 GEMM/dequant kernels (host dequant BF16 already exists in
`inf-gguf::dequantize_row`), mHC 4-stream residual path, PLE layer-1 table +
n-gram hashing, QSA indexer/kpool cache, and IQ1_M/IQ2_XXS/IQ2_S/IQ3_S/IQ4_XS
expert kernels (some already exist for qwen35moe). MTP `blk.40`/`blk.32` also
remains open.

'''

### 2.46 Round 42: qwen35moe expert-cache cap resilience (256 MiB fallback steps)

**Finding.** `INF_Q35MOE_CACHE_MB` values above 4096 on the 40-layer 35B-A3B model
(4352 / 4608 / 5120) previously hit the 32-bit offset cap loop, which **halved**
the target (4608→2304, 5120→2560), silently dropping to 49–54 slots/layer.
Measured p2 8-gen then fell from ~18.7 tok/s to 15.5–16.2 tok/s. 4096 MiB is in
fact the largest cache that fits the 4 GiB 32-bit table offset limit on this
model (4078.1 MiB cache + IQ tables < 4096 MiB).

**What landed.**
- Both the 4 GiB offset-reduction loop and the allocation-failure retry now
  reduce the requested cache in **256 MiB steps** (down to the 8-slot minimum)
  instead of halving, so an oversized request lands on the largest fitting size
  near the request rather than jumping down by half.
- The engine logs when a request was reduced: `[qwen35moe] cache request 5120 MiB
  exceeds the 4 GiB offset cap; reducing in 256 MiB steps to 4096 MiB`, and the
  cache line reports the effective `INF_Q35MOE_CACHE_MB=4096`.
- Default remains 4096 MiB (now known to be the effective maximum).

**Validation.**
- `INF_Q35MOE_CACHE_MB=4352`, `4608`, `5120` all settle at **87 slots/layer
  (4096 MiB)**; p2 8-gen ids exact `[561,3841,13477,37550,33075,888,279,15217]`,
  gen **427.8–429.5 ms (18.6–18.7 tok/s, 53.5–53.7 ms/tok)**, prompt
  4464–4564 ms (12.1–12.3 tok/s).
- Same requests before the change halved to 2304/2560 MiB (49/54 slots) and
  measured 515.6 ms / 15.5 tok/s and 493.5 ms / 16.2 tok/s (p2 8-gen).
- Build clean; tests pass (gguf 4, engine 5, serve 2, tokenizer 1).

**Notes.** Oversized requests now warn instead of silently halving. Further
qwen35moe speedups would need copy/compute overlap, grouped prefill or higher-
capacity cache (blocked by the 4 GiB 32-bit table offset layout; changing that
layout to 64-bit offsets would allow >4096 MiB caches if VRAM permitted).

'''

### 2.47 Round 43: preserve header-boundary snapshots across full reuse and prefix restores

**Bug.** After an identical-prompt request (which restores the prefill snapshot
and skips prefill entirely), `Session` cleared all boundary snapshots because no
new ones were captured. A following chat extension then found no snapshot at
the assistant-header LCP and reset to position 0, re-prefilling the whole
conversation. Similarly, restoring a snapshot at a mid-prompt header (multi-turn
chat) dropped boundary snapshots from the shared prefix.

**What landed (`Session::generate`).**
- Boundary snapshot selection now keeps old header-boundary snapshots whose
  position is `<= reuse` (the restored prefix) and only drops those beyond the
  restored point. When the full prompt is restored (`reuse == prompt.len()`),
  all boundary snapshots inside the prompt are preserved; the prefill snapshot
  itself still supplies the stored logits.
- After suffix prefill, preserved prefix boundaries are merged with newly
  captured suffix boundaries, sorted by position, deduplicated and capped at
  the last 4.
- Validation and debug behavior otherwise unchanged.

**Validation.** 3-turn chat `hi` → `What is 2+2?` → `And 3+3?`, then an
**identical repeat of turn 3**, then a 4th turn `And 4+4?` (greedy,
`/v1/chat/completions`, ctx 512):
- Qwen3.5-4B dense:
  - turn1: 0 cached / 13 new, 432 ms prompt; reply `Hello! How can I help you today`.
  - turn2: 9 cached / 29 new, 925 ms; reply `2 + 2 = **4**`.
  - turn3: 34 cached / 28 new, 899 ms; reply `3 + 3 = **6**`.
  - identical turn3: **62 cached / 0 new, 0 ms prompt**, 241 ms gen, same reply.
  - turn4 extension: **58 cached / 28 new, 904 ms prompt**; reply
    `4 + 4 = **8**` (without this fix the identical repeat would have cleared
    the boundary snapshots and turn4 would have reset: 0 cached / 86 new,
    ~2.6 s prompt).
- qwen35moe 35B-A3B:
  - turn1: 0 cached / 192 new, 11324 ms prompt; reply `Hi. What do you need?`.
  - turn2: 199 cached / 21 new, 1095 ms; reply `4.`.
  - turn3: 222 cached / 20 new, 940 ms; reply `6.`.
  - identical turn3: **242 cached / 0 new, 0 ms prompt**, 76 ms gen
    (26.5 tok/s), reply `6.`.
  - turn4 extension: **244 cached / 20 new, 912 ms prompt**, 88 ms gen; reply
    `8.` (would otherwise have reset to 0 cached).
- `cargo build --release` clean; tests pass (gguf 4, engine 5, serve 2,
  tokenizer 1).

**Notes.** Boundary snapshots still occupy host RAM (~70–95 MiB each at short
contexts; max 4 kept); preserving prefix boundaries can hold snapshots from
earlier turns, but the cap bounds memory. Snapshot selection still requires an
exact position match (end/prefill/boundary).

'''

### 2.48 Round 44: help refresh + final validation matrix

**Help refresh (`print_help`).** The CLI help now matches the current feature
set: `gguf` covers split GGUF sets; `run`/`chat`/`bench` list all supported
architectures (`qwen3`/`qwen3moe`/`ernie4_5-moe`/`qwen35`/`qwen35moe`); `--spec`
documents prompt-lookup greedy-only fallback and draft-mode rejection sampling
for non-greedy; `--spec-k` documents the adaptive schedule; `--expert-cache-mib`
notes qwen35moe's `INF_Q35MOE_CACHE_MB` default 4096 / 4 GiB offset max / 256 MiB
step reduction; bench-specific help notes spec rows/`[spec]` summary; an
`environment` section lists the main knobs (`INF_Q35MOE_CACHE_MB`,
`INF_QWEN35_CPU`, `INF_SNAP_DEBUG`, `INF_SPEC_DEBUG`, `INF_CPU_SHARE_DEBUG`,
`INF_MOE_PROF`, ...). No inference behavior changed in this round.

**Fresh validation matrix (current release binary).**
- Qwen3.5-4B dense, raw `"The capital of France is"`, 8-gen, ctx 256:
  ids `[11751,13,198,32,13,2912,198,33]` (`" Paris.\nA. True\nB"`), matching the
  round-31 llama/CPU parity; prompt 158.0 ms (31.6 tok/s), gen 239.5 ms
  (33.4 tok/s, 29.9 ms/tok).
- qwen35moe 35B-A3B (cache 4096 MiB / 87 slots/layer):
  - 16-gen raw: ids `[11751,13,198,760,6511,314,9338,369]` repeated twice (exact
    vs llama b13413); prompt 848.2 ms (5.9 tok/s), gen 1345.0 ms (11.9 tok/s,
    84.1 ms/tok).
  - p2 55-token prompt 8-gen: ids `[561,3841,13477,37550,33075,888,279,15217]`;
    prompt 4432.8 ms (12.2 tok/s), gen 457.3 ms (17.5 tok/s, 57.2 ms/tok). Same
    config ranged 426–457 ms / 17.5–18.8 tok/s across runs (thermal/desktop
    variance); ids stable.
- Qwen3-30B-A3B-IQ3_XXS baseline vs `--spec draft` (Qwen3-0.6B-IQ3_XXS draft,
  `--spec-k 2`, adaptive, greedy), 8-gen, `--expert-cache-mib 3500`:
  - baseline: `" Paris. Which of the following is the"`, ids
    `[12095,13,15920,315,279,2701,374,279]`, prompt 258.2 ms (19.4 tok/s),
    gen 313.0 ms (25.6 tok/s, 39.1 ms/tok).
  - spec draft: identical ids (greedy-exact), prompt 267.4 ms, gen 970.7 ms
    (8.2 tok/s, 121.3 ms/tok); `[spec] drafted 8 tokens, accepted 3 (37.5%)`.
    Spec remains slower than baseline with the small-m verifier (opt-in).
- `inferdna2 bench` with `--spec prompt --spec-k 4` on Qwen3-0.6B, 54-token p2
  prompt, 16-gen: rows report ptok/gtok and the summary prints
  `[spec] drafted 6 tokens, accepted 4 (66.7%) over 16 generated` (bench spec
  exposure confirmed end-to-end).
- `cargo test --workspace` passes (14 test binaries; unit tests: engine 5,
  gguf 4, serve 2, tokenizer 1; others 0). `cargo build --release` clean.

**Remaining (honest).** MTP heads/draft (`qwen35moe blk.40`, dense `blk.32`) and
qwen4exp inference (split-GGUF loader/tokenizer only; needs mHC, PLE, QSA
indexer, BF16 GEMM, IQ1_M/IQ2_XXS/IQ2_XS expert kernels) are not implemented;
qwen35moe transfer/compute overlap and grouped prefill are not implemented.
All mandatory roadmap items (Stage-0 spikes, speculative decoding v1 incl.
rejection sampling + adaptive draft length + bench/CLI exposure, CPU-share,
rename, docs/tests) are complete.

'''

### 2.49 Round 45: periodic prefix snapshots + best-snapshot `<= LCP` reuse

**Motivation.** Hybrid snapshot reuse previously restored only a snapshot at an
exact position matching the common prefix (end-of-generation, post-prefill,
assistant header). Completions/branches that share a prefix but diverge between
those points (e.g. two prompts sharing the first 40 tokens of a 54-token prompt)
still reset to position 0 and re-prefilled everything.

**What landed (`Session::generate`).**
- **Best snapshot at or before the LCP**: candidate selection now sorts all
  retained snapshots (`end`, `prefill`, prefix snapshots) by position descending
  and restores the greatest position `p` with `0 < p <= lcp(prompt, kv_tokens)`
  (an exact-LCP match wins naturally; `p == prompt.len()` still requires stored
  logits). The remainder `prompt[p..]` (shared prefix tail + new suffix) is
  prefilled from the restored state. Snapshots at the same position keep the
  previous priority (end, prefill, boundary/periodic).
- **Periodic snapshot points**: during suffix prefill, snapshot points are
  assistant-header ends (`assistant_header_ends`) **plus** every
  `INF_SNAP_STRIDE` tokens (default 16; `0` disables periodic points). Points
  are filtered to `reuse < p < prompt.len()`. Headers are prioritized (up to
  `INF_SNAP_KEEP`); remaining slots are filled with periodic points spread
  evenly over the suffix (`pick_spread`); points are sorted/deduped and at most
  `INF_SNAP_KEEP` (default 8, clamped 1..=16) are captured. Existing prefix
  snapshots `<= reuse` are retained and merged with the new ones (dedup by
  position, keep the latest `keep`).
- Snapshot capture cost is paid during the first prefill (each capture ~24 ms
  dense / ~35 ms qwen35moe); later branch requests restore and prefill only the
  suffix after the chosen snapshot. Periodic capture can be disabled with
  `INF_SNAP_STRIDE=0`; `INF_SNAP_KEEP` bounds host snapshot memory (up to
  `keep + 2` snapshots/session; ~70 MiB each dense, ~95 MiB qwen35moe at short
  contexts).

**Validation (`inferdna2 serve`, greedy `/v1/completions`, ctx 512, token-id
prompts: `A` = 54-token p2 prompt; `C = A[0..48] + other6`; `B = A[0..40] +
other6`).**
- Qwen3.5-4B dense:
  - `A` (54 tok): 0 cached / 54 new, prompt 1862 ms, gen 246 ms (32.5 tok/s),
    `" The quick brown fox jumps over the lazy"`.
  - `C` (54 tok, shares 48): **48 cached / 6 new, prompt 193 ms** (9.6x faster
    than A), gen 246 ms (32.5 tok/s).
  - `B` (46 tok, shares 40): **32 cached / 14 new, prompt 438 ms**.
  - `A` again after B: 32 cached / 22 new, 720 ms (largest valid snapshot
    `<= lcp=40` is 32).
- qwen35moe 35B-A3B (clean run; mmap 1.8 s):
  - `A` (54 tok): 0 cached / 54 new, prompt 4916 ms, gen 447 ms (17.9 tok/s),
    same output.
  - `C` (54 tok, shares 48): **48 cached / 6 new, prompt 275 ms** (17.9x faster),
    gen 376 ms (21.3 tok/s).
  - `B` (46 tok, shares 40): **32 cached / 14 new, prompt 524 ms**, gen 326 ms
    (24.5 tok/s).
  - (One earlier run under external load measured 21.5 s for `A`; relative
    cached-prefix gains were identical. Numbers vary with system load.)
- Chat regression (dense 3-turn + identical turn3 + turn4): cached 0/9/34,
  identical 62/0 (0 ms), turn4 58/28; replies unchanged. Capturing periodic
  points added ~50–70 ms to turns 2–4 prompt time in exchange for branch reuse.
- `snapshot_points_prioritize_headers_then_spread_periodic` unit test added
  (serve tests: 3 passed); build clean.

**Notes.** Restoring a snapshot earlier than the LCP is safe because the state
at `p` is exactly the state after the first `p` prompt tokens; the remaining
tokens are prefilled normally. Snapshots still only exist at selected positions
(headers / stride multiples / end / prefill). MTP `blk.40`/`blk.32`, qwen4exp
inference and qwen35moe overlap/grouped prefill remain unimplemented.

'''

### 2.50 Round 46: batched dense qwen35 prefill (chunked forward + count-parameterized shaders)

**Goal.** Dense qwen35 (`Qwen3.5-4B`) processed prompt tokens one at a time
(~30 ms/token); batching the weight-bound GEMMs is also the prerequisite for a
useful MTP verify path later.

**What landed.**
- **Shaders parameterized by token count**: `q35_conv` (20 B push),
  `q35_delta` (32 B), `q35_gnorm` (20 B), `q35_qprep` (24 B), `q35_kprep`
  (28 B), `q35_vstore` (12 B) and `q35_attn` (28 B) now take a trailing `count`
  and loop over batch tokens. GDN state (conv window / delta matrix) and full-
  attention KV positions advance token-by-token inside each workgroup
  (`base_pos + t`), preserving the sequential recurrence exactly; existing
  token-by-token callers pass `count = 1`. (Shared-memory reductions in delta/
  gnorm gained an end-of-token barrier.)
- **`Batch` buffers + descriptor sets** (`BATCH_MAX = 16`, matches
  `GEMM_TILE_M`) added to `Qwen35Engine`: batched activations (`bx/bxn/bproj/
  bdown`, Q/K/V/gate/attn, GDN `qkv/z/alpha/beta/conv/delta/gn`, FFN gate/up/gu)
  and all per-op descriptor sets.
- **`Qwen35Engine::forward_batch(tokens, want_last_logits)`**: embeddings dequant
  m rows; per layer: batched RMSNorm (count=m), projections/FFN via
  `dispatch_gemm` (Q4_K/Q5_K/Q6_K/Q8_0; `gemm_f32` for alpha/beta), count-m
  GDN/attention prep/attend/store shaders, batched SiLU/residual adds; head for
  the last token only (single rmsnorm offset + GEMV). Whole batch is one
  command buffer, one submit; `pos += m`.
- **Prefill chunking**: `Qwen35Engine::prefill_with_snapshots` now feeds chunks
  up to `INF_Q35_BATCH` tokens (default 16, `0` = token-by-token), always
  breaking chunks at requested snapshot positions so periodic/header snapshots
  remain exact. `prefill` delegates to it.

**Validation.**
- Token-path parity with `count=1`: dense raw 8-gen ids
  `[11751,13,198,32,13,2912,198,33]` (`" Paris.\nA. True\nB"`) and qwen35moe p2
  8-gen ids `[561,3841,13477,37550,33075,888,279,15217]` unchanged.
- Dense p2 54-token prompt, greedy 8-gen:
  - batched (default): ids `[561,3841,13477,37550,33075,888,279,15217]`, text
    `" The quick brown fox jumps over the lazy"`, prompt **1119.8 ms (48.2 t/s)**,
    gen 240.9 ms (33.2 t/s).
  - token-by-token (`INF_Q35_BATCH=0`): identical ids/text, prompt **1828.7 ms
    (29.5 t/s)**, gen 241.8 ms. Batched prompt **1.64x** faster.
- Short 5-token prompt: batched 160.2 ms vs 158.0 ms token-by-token (no gain at
  m=5; gen 237.9 ms / 33.6 t/s, ids exact).
- Serve branch reuse with batched prefill + periodic snapshots (dense, ctx 512):
  A(54) prompt **1137 ms** (was 1862 before batching), C(shares 48) 48 cached /
  6 new **170 ms**, B(shares 40) 32 cached / 14 new **249 ms** (was 438);
  outputs unchanged.
- `cargo build --release` clean; `cargo test --workspace` passes (gguf 4,
  engine 5, serve 3, tokenizer 1; others 0).

**Notes.** `INF_Q35_BATCH=0` restores the token-by-token path (also the fallback
for MTP catch-up/verify work). qwen35moe remains token-by-token. MTP (`blk.N`)
is still not executed; batch verify + MTP drafting are the next step.

'''

### 2.51 Round 47: dense qwen35 native MTP + batched verify/rollback (and prompt-lookup spec)

**Goal.** Put the dense qwen35 `blk.32` MTP head to work: target hidden + token
feed the MTP block to draft a block, and verify the whole block in one batched
target forward; also let `--spec prompt` run on dense qwen35 using the same
verify/rollback machinery.

**What landed.**
- **Batched all-logits head**: `Batch` gained device `blogits [16][vocab]` +
  host-visible copy and `set_lm_b`; `forward_batch_impl(tokens, logits_mode)` now
  has modes 0 (no head), 1 (last-token GEMV), 2 (batch RMSNorm + GEMM head over
  all tokens, copy to host); `forward_batch_logits` returns `Vec<Vec<f32>>`.
- **Verify + rollback** (`Qwen35Engine::verify_drafts` / `set_pos`): before the
  verify batch, `conv_state`/`delta_state` are copied to `conv_bak`/`delta_bak`
  (and `mtp.pending` to `mtp.pending_save`) with compute/transfer barriers.
  `set_pos(new_pos)` on a backward move restores the GDN state (and pending MTP
  hidden), then replays the accepted prefix with batched `forward_batch_impl`
  (no head) so GDN states, target KV, pending target hidden and MTP catch-up all
  match `new_pos`. All accepted leaves state untouched.
- **Native MTP block** (`Mtp` in `qwen35.rs`): detects `blk.N.nextn.eh_proj`
  (`blk.32` for Qwen3.5-4B); weights `eh_proj [5120,2560] Q8_0`, MTP decoder
  `attn_q [2560,8192] Q5_K`, `attn_k/v [2560,1024] Q5_K/Q6_K`, `attn_output
  [4096,2560] Q5_K`, FFN Q5_K, norms `nextn.{enorm,hnorm,shared_head_norm}`,
  `attn_norm`, `post_attention_norm`; own f32 K/V cache `[max_ctx][1024]`,
  `pending` target hidden, `pending_save`, chain hidden. Forward: embed token,
  RMSNorm(e, enorm) + RMSNorm(h, hnorm), concat, `eh_proj`, attn norm, QKV,
  q/k norm+RoPE, write MTP KV at `pos`, attention over `0..=pos`, output,
  residual, post norm, FFN, residual, optional `shared_head_norm` → chain
  hidden + tied `token_embd` Q6_K head.
  - **Key correction**: the target hidden fed to MTP is the **post-output-norm**
    hidden (`h_nextn` in tandem's main qwen35 graph), not the raw residual
    `x`. Pending is updated with `rmsnorm(x, output_norm)` (single) or row-wise
    `rmsnorm(bx, output_norm)` into `bxn` (batch). With raw `x`, MTP acceptance
    on the p2 prompt was ~63%; with the normalized hidden it reached 100%.
  - **Catch-up**: on every target forward the MTP block consumes each token at
    its position with the preceding target hidden: single-token decode runs
    MTP before the main layers using `pending`, then stores the new normalized
    hidden; batched prefill normalizes all rows once and runs MTP for `t=0..m`
    (t=0 uses pending, t>0 copies row `t-1`), then stores the last row.
- **Drafting**: `mtp_draft_first(token)` runs MTP at the target position using
  `pending` and returns logits; `mtp_draft_next(pos, token)` chains using the
  previous MTP `shared_head_norm` output (`chain=true`).
- **Session**: `SpecMode::Mtp` (`--spec mtp|nextn|native`), greedy only;
  `MTP_MAX_DRAFTS = 15` (verify block ≤16); drafts = `[argmax(logits)]` + `m`
  MTP drafts with `m = min(k_cur, 15, remaining-1)`; `--spec-k` up to 15; MTP
  adaptive grows to 15 on full acceptance and keeps block length on rejection.
  `supports_state_snapshot` is false while MTP is active (snapshots disabled;
  no prompt-prefix reuse), engine `reset` zeroes pending. `--spec prompt` is now
  allowed on dense qwen35 (uses `verify_drafts`); `--spec draft` remains
  rejected for qwen35, and qwen35moe speculation is still rejected. CLI help and
  the `qwen35 Vulkan backend` banner updated. Unit test for MTP mode parsing.

**Validation (dense Qwen3.5-4B-UD-Q5_K_XL, greedy, ctx 256; p2 = 54-token
`tools\ref\bench_p2.txt` prompt; all ids byte-identical to `--spec off`).**
- p2 54-token prompt + 16 generated:
  - baseline: prompt 1084.4 ms (49.8 t/s), gen **525.4 ms (30.5 t/s)**.
  - `--spec mtp --spec-k 15`: prompt 1015.5 ms (snapshots disabled saves the
    periodic captures), gen **388.8 ms (41.2 t/s)** = **1.35x** gen; drafted 16,
    accepted 16 (100%; includes x0); one verify block of 16 tokens:
    draft 69.4 + verify 325.3 ms.
  - same output text/ids `[561,3841,...,279]` (16 ids).
- p2 32 generated:
  - baseline: prompt 1117.4 ms, gen **1085.1 ms (29.5 t/s)**.
  - MTP `--spec-k 15`: prompt 1015.5 ms, gen **1406.9 ms (22.7 t/s)**; drafted
    35, accepted 29 (82.9%; MTP-only 26/33 ≈ 79%). Step1 block 16 all
    accepted (438.7 ms); step2 block 16 rejected at r=10 → rollback replay of
    10 accepted tokens (step 625.6 ms, verify 308 + draft 62 + rest 255).
  - MTP `--spec-k 8`: gen 1497.6 ms (21.4 t/s), drafted 34, accepted 28
    (82.4%).
- short prompt `"The capital of France is"` + 8 generated:
  - baseline: prompt 160.3 ms, gen 242.2 ms (33.0 t/s), ids
    `[11751,13,198,32,13,2912,198,33]`.
  - MTP `--spec-k 8`: gen 996.3 ms (8.0 t/s), drafted 16, accepted 6 (37.5%);
    two rejection rollbacks; ids exact.
- `--spec prompt` on dense qwen35 (p2, 16 gen):
  - ngram 3, k=4: gen 635.9 ms (25.2 t/s), drafted 14, accepted 14 (100%);
    ids exact; slower than baseline (525.4 ms).
  - ngram 1, k=4: gen 1009.9 ms (15.8 t/s), drafted 16, accepted 12 (75.0%);
    exercised r=0 and partial rejects; ids exact.
- `--spec mtp --spec-k 15` via `serve` (ctx 512, two requests, p2, 16 gen):
  prompt 1016/1014 ms, gen **395/386 ms (40.5/41.5 t/s)**, 0 cached (snapshots
  disabled); both completions identical to the baseline prefix.
- Regressions: `--spec off` 8-gen short ids and p2 16-gen ids unchanged; prompt
  spec still exact; `cargo build --release` clean; `cargo test --workspace`
  passes (serve unit tests now 4, engine 5, gguf 4, tokenizer 1).
- `qwen35moe` speculation still rejected (`--spec mtp`/others error).

**Honest assessment.** MTP is exact and pays off when blocks are fully
accepted (p2 16-gen: 1.35x generation). With a mid-block rejection, rollback
currently replays the accepted prefix with batched forward (~250 ms for r=10),
which makes the 32-gen p2 case slower than baseline despite 83% acceptance;
short prompts with low MTP acceptance are much slower. Next: checkpoint GDN
state inside the batched verify (avoid replay), confidence-based MTP draft
stop, then qwen35moe MTP (`blk.40` with expert routing).

'''

### 2.52 Round 48: checkpointed verify rollback (dense qwen35 MTP/prompt spec)

**Goal.** Round 47 rolled back a rejected verify block by restoring the
pre-verify state and replaying the accepted prefix (~250 ms for r=10). Replace
that replay with per-token GDN state checkpoints recorded during the batched
verify, so a rejection costs a small restore instead of a second forward pass.

**What landed.**
- **Two checkpoint GDN shaders**: `q35_conv_ck.comp` (bindings W, QKV, STATE,
  Y, CKPT; push 28) and `q35_delta_ck.comp` (bindings W, Y, ALPHA, BETA, STATE,
  OUT, CKPT; push 40) mirror `q35_conv`/`q35_delta` and additionally save the
  post-token state into checkpoint slot `t+1` (16 slots; tokens 15+ skipped
  because slot 16 is never restored). Delta state is saved transposed in
  `[hv][i/4][j][4]` groups via one `vec4` store per 4 state elements: scalar
  per-row stores were uncoalesced and cost ~87 ms per 16-token verify; the
  vectorized layout reduced checkpoint overhead to noise (~0-15 ms).
  `q35_delta_restore.comp` (CKPT, STATE; push 16) transposes a checkpoint slot
  back into row-major state on rollback (conv checkpoints are plain copies).
- **Kernels** (`inferdna2-kernels`): `q35_conv_ck` (5 bindings, 28 B push),
  `q35_delta_ck` (7 bindings, 40 B push), `q35_delta_restore` (2 bindings,
  16 B push). Existing `q35_conv`/`q35_delta` are unchanged for qwen35moe and
  non-verify forwards.
- **`Qwen35Engine`**: `Ckpt { conv, delta, set_conv, set_delta, set_restore }`
  allocated lazily on the first `verify_drafts` (16 slots × 24 GDN layers:
  delta 768 MiB + conv 36 MiB ≈ **804 MiB / 0.79 GiB** device memory for dense
  qwen35; dense snapshot buffers are disabled while MTP is active, default
  ctx 4096 still fits 8 GB). If allocation fails it logs and falls back to the
  round-47 backup + replay path. `forward_batch_impl` gained `use_ckpt`;
  `verify_drafts` passes `ckpt.is_some()`, and the GDN branch dispatches the
  checkpoint variants with per-layer checkpoint offsets in compact GDN-only
  slots. `set_pos` rollback with checkpoints restores conv state by device copy
  from slot `keep` and delta state via `q35_delta_restore`, and sets MTP
  `pending` from the verified normalized hidden row `keep-1` (or
  `pending_save` for keep=0) — no replay. `keep == self.pos` (all accepted) is
  still a no-op. Fallback path unchanged.

**Validation (dense Qwen3.5-4B-UD-Q5_K_XL, greedy, ctx 256, p2 54-token prompt;
all outputs byte-identical to `--spec off`).**
- p2 + 16 gen: baseline gen 525.4 ms (30.5 t/s); MTP `--spec-k 15`: prompt
  1013.6 ms, gen **373.1 ms (42.9 t/s)** — **1.41x** gen, 16/16 accepted.
  (Round 47 without checkpoints: 388.8 ms; checkpoint overhead within noise.)
- p2 + 32 gen: baseline gen 1085.1 ms (29.5 t/s); MTP `--spec-k 15`: prompt
  1014.8 ms, gen **970.7 ms (33.0 t/s)** — **1.12x** gen and **1.11x**
  end-to-end (1985.5 vs 2202.5 ms); drafted 35, accepted 29 (82.9%); one r=10
  rejection at step 2 now costs no replay: step 1 424.6 ms (draft 68.2 +
  verify 316.5 + rest 39.8), step 2 **356.5 ms** (draft 55.7 + verify 261.2 +
  rest 39.6) vs round 47's 625.6 ms (which included ~255 ms replay); still
  wasted drafts/verify on the rejected suffix (round 47 was 1406.9 ms / 22.7
  t/s).
- short prompt + 8 gen: MTP `--spec-k 8` 779.4 ms (10.3 t/s) vs round 47's
  996.3 ms and baseline 242.2 ms; drafted 16, accepted 6 (37.5%); two
  rejection rollbacks without replay; ids exact.
- prompt lookup on qwen35 (ngram1, k4, 16 gen): ids exact; rejection at r=0
  and partial rejects now restore from checkpoint slots (990.2 ms vs round 47
  1009.9 ms; still slower than baseline).
- default ctx (4096) MTP `--spec-k 8`, 4 gen: runs with checkpoint buffers
  (prompt 1014.3 ms, gen 219.0 ms, 4/4 accepted); no allocation failure.
- `--spec off` short 8-gen ids unchanged; `cargo build --release` clean;
  `cargo test --workspace` passes (gguf 4, engine 5, serve 4, tokenizer 1).

**Honest assessment.** Checkpointed rollback removes the dominant rejection
penalty and makes dense MTP faster than baseline on the 32-gen case too; p2
16-gen 1.41x gen / 1.16x end-to-end and p2 32-gen 1.12x gen. Remaining MTP
costs: full 16-token verify even when the MTP draft mismatches early (and
draft MTP forward cost ~55-70 ms per block); short/uncertain prompts still lose
badly (37.5% acceptance). Next: confidence/early-stop drafting to cut wasted
work, then qwen35moe MTP (`blk.40`, MoE MTP block, Q3_K experts) and qwen4exp.

'''

### 2.53 Round 49: qwen35moe native MTP (blk.40) with Q3_K MoE staging and sequential exact verify

**Goal.** Bring native MTP drafting to qwen35moe (`blk.40`), whose MTP block is
MoE (256 Q3_K routed experts + Q8_0 shared expert + F32 router) and Q8_0
attention. qwen35moe target decode is still token-by-token, so verify is
sequential and exact rather than batched; the aim is correct drafts and
rollback first, with honest timing.

**What landed.**
- **Q3_K MoE kernels** (`shaders/moe_gate_up_silu_q3k.comp`,
  `moe_down_accum_q3k.comp`; `FwdKernels` `moe_gate_up_q3k`/`moe_down_q3k`, 3
  bindings, 72 B push): one-token fused gate+up+SiLU and down+router-scale for
  Q3_K experts (110 B/256 block: `hm[32] qs[64] scales[12] d(f16)@108`; the
  12-byte scales are unpacked with the same ggml/inf-gguf 6-bit layout; each
  32-value sub-block is two 16-value groups with separate scales). Validated
  through MTP acceptance (draft predictions match target tokens; wrong math
  would only accept `x0`).
- **`MtpMoe` block** (`qwen35moe.rs`): resident (~34 MiB) Q8_0 `attn_q/k/v/o`,
  `nextn.eh_proj`, shared-expert gate/up/down, F32 `attn_norm`,
  `post_attention_norm`, `attn_q/k_norm`, `nextn.{enorm,hnorm,shared_head_norm}`,
  `ffn_gate_inp [2048,256]`, `ffn_gate_inp_shexp [2048]`; own f32 K/V cache
  `[max_ctx][512]`, `pending` post-output-norm target hidden, `pending_save`,
  chain `hidden`, router/logits host buffers. Hop-by-hop forward mirrors
  tandem's `qwen35moe` MTP graph: embed → enorm/hnorm → concat → eh_proj →
  attn_norm → Q8_0 QKV → q/k norm+RoPE → MTP KV write at `pos` → attention
  0..=pos → gate*output → residual → post_norm → router GEMV/readback →
  top-8 softmax → Q3_K MoE + shared expert → residual → shared_head_norm (+
  head via `output.weight`) when drafting.
- **Q3_K expert staging**: the 256 Q3_K experts (~346 MiB) are *not* kept in
  VRAM; each draft stages the top-8 selected experts `[gate|up|down]`
  (~10.8 MiB) from the host-mapped GGUF into a host/device staging pair inside
  the MoE command. A resident-expert version OOM'd at the default qwen35moe
  ctx 16384 on the 8 GB card; staging makes default ctx fit and costs ~10 ms
  per draft block (vs ~3.5 ms/draft resident).
- **Target MTP hooks**: `forward_token` runs MTP catch-up at the start of every
  target token (`pending` + token, no head) and writes the normalized target
  `h_nextn` (`rmsnorm(x, output_norm)`) into `pending` in the last-layer
  command. `enable_mtp` builds `MtpMoe`, zeroes pending; `reset` zeroes pending;
  snapshots are disabled while MTP is active (`supports_state_snapshot` false).
- **Sequential verify + rollback**: `verify_drafts` snapshots target state
  (KV + conv + delta via `snapshot_state`), saves `pending`, runs the target
  token-by-token for each draft (collecting logits after every draft), then
  `set_pos` on a backward move restores the snapshot, restores `pending_save`,
  and replays the accepted prefix through `forward_token` (target GDN/KV and
  MTP catch-up both rebuilt). All-accepted is a no-op.
- **Session/Runner**: `--spec mtp` now allowed for qwen35moe as well as dense
  qwen35 (other spec modes still rejected for qwen35moe); `--spec-k` 1..=15;
  same MTP draft loop (`drafts=[argmax(logits)] + m MTP`); CLI help updated.
  Dense qwen35 MTP unchanged (regression exact).

**Validation (qwen35moe `Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`, greedy,
prompt "The capital of France is" = 5 tokens, ctx 256 unless noted; ids
byte-identical to `--spec off`).**
- baseline 16-gen (warm): prompt 809.8 ms (6.2 t/s), gen **1754.0 ms (9.1 t/s,
  109.6 ms/step)**; ids `[11751,13,198,760,6511,314,9338,369]` twice.
- MTP `--spec-k 4`, 16-gen: prompt 835.6 ms, gen **1815.7 ms (8.8 t/s,
  113.5 ms/step)**; drafted 16, accepted 13 (81.2%; MTP-only 10/11 ≈ 91%);
  ids exact. Draft cost 24.8-30.1 ms per block; verify 422.6-595.1 ms
  (sequential target forwards); one r=2 rejection at step 1 rolled back via
  snapshot+replay (step 1 783.3 ms = draft 30.1 + verify 595.1 + rest 158.1).
- MTP `--spec-k 2`, 8-gen (cold): ids exact; drafted 6, accepted 5 (83.3%);
  step 1 635.0 ms (draft 6.9 + verify 473.0 + rest 155.1 resident run), step 2
  358.1 ms (draft 6.9 + verify 291.4 + rest 59.8).
- default ctx 16384, MTP k2, 4-gen: prompt 920.3 ms, gen 582.3 ms (6.9 t/s),
  drafted 3 / accepted 2, ids exact prefix `[11751,13,198,760]`; staged
  experts fit (resident-expert variant failed `vkAllocateMemory` 346 MB).
- dense regression: p2 16-gen MTP k15 prompt 1012.7 ms, gen 365.8 ms
  (43.7 t/s), 16/16 accepted, ids exact.
- `cargo build --release` clean; `cargo test --workspace` passes (gguf 4,
  engine 5, serve 4, tokenizer 1).

**Honest assessment.** MTP drafting on qwen35moe is correct and cheap (~25-30
ms per block including staging), with high acceptance (~81% overall / ~91% MTP
only on this repetitive prompt), but generation speed is at parity
(1815.7 vs 1754.0 ms) because target verification is token-by-token: each draft
costs a full target forward, and a rejected block also pays snapshot+replay.
The payoff requires batched MoE target verify (same grouped-MoE machinery that
would also speed up qwen35moe prefill). Next: grouped/batched qwen35moe verify
+ prefill; qwen4exp inference; dense MTP confidence/early-stop.

'''

### 2.54 Round 50: qwen4exp foundation beyond the split loader (config/plan, BF16 compute, mHC reference)

**Goal.** Start qwen4exp inference beyond round 41's split-GGUF loader: parse the
full architecture, validate the 912-tensor role layout on the real 2-shard
model, add the BF16 compute primitives the model needs (token_embd, attn k/v,
indexer, PLE, hc head are BF16), and port the mHC hyper-connection math as a
tested reference. Full forward (GDN, QSA sparse attention/key pool, PLE n-gram
hash+conv, MoE, MTP) is still not implemented; the plan prints the gaps.

**What landed.**
- **ModelConfig for qwen4exp** (`inferdna2-model`): metadata source trait shared
  by `Gguf` and `GgufSet` (`from_gguf` / new `from_gguf_set`); `Qwen4Config`
  with full_attention_interval, mHC count/low_rank, GDN geometry
  (ssm groups/rank/state/conv/inner), indexer heads/key_len/top_k,
  `compress_ratios` (I32 x41), `recurrent_layers` (Bool x41), PLE layers,
  ngram/heads/conv/head_dim, **64-bit n-gram hash multipliers** (the file stores
  them as U64), head offsets/vocab sizes (U64), nextn layers. `n_layers = 40`
  (`block_count 41 - nextn 1`), heads 16/2 x256, specialists 256/top-8, MoE FFN
  512 + shared 512, vocab 248320. Unit test with synthetic metadata arrays.
- **`inferdna2 q4 <model>` / `q4exp_plan`** (`qwen4exp.rs` + CLI): validates all
  required roles per block (mHC attn/FFN modules, MoE+shared expert, GDN tensors
  on recurrent blocks, QKV/q-k norms + indexer on full-attention blocks, PLE
  tensors on PLE layers, MTP block `blk.40` incl. `nextn.hc_head_*`, global
  output_hc head + PLE table) and reports quant histograms / missing ops.
  On the real 2-shard Qwen4-35B-A3B GSQ model: **912 required roles present, 0
  missing**; 912 tensors, 35560.0 MiB; quant histogram BF16:78 F32:335 IQ1_M:2
  IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37
  Q6_K:10 Q8_0:281; PLE table `per_layer_token_embd` dims [128, 160003584] Q8_0
  (20752.4 MiB, shard 2); expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11
  IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- **BF16 compute** (`shaders/dequant_row_bf16.comp`, `gemv_bf16.comp`; kernels
  `deq_bf16`/`gemv_bf16`): BF16 row dequant (round-to-nearest-even conversion in
  host helper `f32_to_bf16`/`bf16_to_f32`) and wave32-per-row BF16 GEMV wired
  into `dispatch_gemv` and `qwen35::deq_row_to`. Unit test runs both kernels on
  the GPU and matches CPU reference (`bf16_gpu_gemv_and_dequant_match_cpu`,
  skips cleanly if no Vulkan device).
- **mHC reference math** (`mhc_mix` / `mhc_combine` in `qwen4exp.rs`, exported):
  grouped RMSNorm per stream (gamma folded to 1+w by the converter), fused
  `hc_*_down_inject` projection `[lo_rank+hc, hc*hidden]` with default non-folded
  1/hc, SiLU, `hc_*_up` gate, sigmoid-gated mean over streams for the mixed
  sublayer input, and `2*sigmoid(inject)` scatter-add combine. Unit test covers
  a hand-computed hc=2 case (mix, inject, combine).
- Dense/qwen35 paths unaffected by BF16 additions; dense 8-gen ids unchanged;
  dense MTP p2 16-gen still 366.9 ms / 43.6 t/s, 16/16 accepted, ids exact.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **8**
  (was 5; +3 qwen4exp: bf16 roundtrip, mHC reference, GPU BF16 kernels), model
  **1** (new qwen4exp metadata test), gguf 4, serve 4, tokenizer 1.
- `inferdna2 q4 <qwen4exp shard1>` exit 0 with the plan above; `--help` lists it.
- Dense regression: 8-gen ids `[11751,13,198,32,13,2912,198,33]` unchanged;
  MTP p2 16-gen ids unchanged.

**Honest status / next.** qwen4exp still has no forward pass; this round adds
config, tensor-plan validation, BF16 primitives and mHC reference math. The
plan lists remaining work: mHC GPU mix/combine kernels, PLE n-gram hash+conv
(U64 multipliers now parsed), QSA indexer + key-pool sparse attention, GDN/MoE
(and decode kernels for IQ1_M/IQ2_XXS/IQ2_XS), MTP block. Also still open:
batched MoE target verify/prefill for qwen35moe (MTP parity → speedup).

'''

### 2.55 Round 51: qwen4exp IQ dequant primitives (IQ2_XXS / IQ2_XS / IQ1_M) bit-exact vs ggml

**Goal.** qwen4exp's MoE experts use IQ1_M (2 layer sets), IQ2_XXS (11), IQ2_XS
(9), IQ3_S (66), IQ3_XXS (10) etc. The engine had no CPU or GPU decoder for
IQ1_M/IQ2_XXS/IQ2_XS (and no grid tables). Add the reference decoders and
validate them against ggml's own `dequantize_row_iq*` on deterministic blocks.

**What landed.**
- **Grid tables** in `inf-gguf/src/iq_tables.rs`: `KMASK_IQ2XS`,
  `IQ2XXS_GRID[256]`, `IQ2XS_GRID[512]`, `IQ1S_GRID[2048]` extracted from
  `ggml-common.h`; verified existing `KSIGNS_IQ2XS` equals ggml `ksigns_iq2xs`
  byte-for-byte.
- **CPU dequant** in `inf-gguf/src/lib.rs` + `dequantize_row` dispatch:
  - `IQ2_XXS` (66 B / 256): f16 `d` + 32 u16 qs; per 32-value group four
    8-value grid bytes (low byte of each u16), sign selector bits in the second
    u32, 3-bit scale `(aux32[1]>>28)`.
  - `IQ2_XS` (74 B / 256): f16 `d` + 32 u16 qs + scales[8] (two 4-bit scales
    per 32-value group); grid index `qs&511`, sign selector `qs>>9`.
  - `IQ1_M` (56 B / 256): qs[32] + qh[16] + scales[8]; f16 super-scale
    assembled from the top nibbles of the four u16 scale words, two 3-bit
    group factors per 32-value group, four 8-value int8 grid rows with
    ±0.125 delta from qh bits 3/7.
- **Golden oracle**: `tools/ref/r51_iq_oracle.cpp` links tandem's
  `libggml-base.so` (`dequantize_row_iq2_xxs`, `dequantize_row_iq2_xs`,
  `dequantize_row_iq1_m`) and dumps 256 f32 per type on deterministic synthetic
  blocks (`r51_iq_golden.txt`). New `inf-gguf/src/iq_golden_tests.rs` embeds
  those vectors; each test requires **max abs diff 0.0 and all 256 values
  bit-exact**.
- `inferdna2 q4` plan wording updated: CPU reference dequant now covers
  IQ1_M/IQ2_XXS/IQ2_XS (+ existing K/IQ types); GPU decode kernels for those
  three are still missing (needed by the qwen4exp MoE GPU path).

**Validation.**
- `cargo test -p inferdna2-gguf`: **7 passed** (4 old + 3 new IQ golden tests;
  all bit-exact).
- Full `cargo test --workspace` passes: engine 8, gguf **7**, model 1, serve 4,
  tokenizer 1.
- `cargo build --release` clean; `inferdna2 q4 <qwen4exp shard1>` exit 0, plan
  unchanged (912/912 roles, 0 missing; expert formats IQ1_M:2 IQ2_S:22
  IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3).
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** These are CPU/reference decoders + tables, validated
bit-exact against ggml; qwen4exp still has no forward pass. Next for qwen4exp:
GPU decode kernels for IQ1_M/IQ2_XXS/IQ2_XS (or a generic IQ path using these
tables), PLE n-gram hash+conv, mHC GPU mix/combine, QSA indexer/key pool, GDN,
MoE, MTP. Other open items: batched MoE verify/prefill for qwen35moe.

'''

### 2.56 Round 52: qwen4exp extra IQ GPU GEMV (`gemv_iq_extra`: IQ2_XXS / IQ2_XS / IQ1_M)

**Goal.** Follow round 51's CPU dequant + tables with GPU compute: a single
token GEMV kernel for the three qwen4exp expert formats that had no GPU path
(IQ2_XXS 11 expert sets, IQ2_XS 9, IQ1_M 2), so the MoE/MTP path can read them
without dequantizing weights.

**What landed.**
- **Packed extra tables** (`iq_tables::extra_table_words()`, 5666 u32 words):
  KSIGNS_IQ2XS @ word 0 (32 words), KMASK_IQ2XS @ 32, IQ2XXS_GRID @ 34
  (512 words), IQ2XS_GRID @ 546 (1024), IQ1S_GRID @ 1570 (4096); each 64-bit
  grid entry is two little-endian u32 words. The existing `table_words()`
  layout (2852 words) used by older IQ kernels is untouched.
- **`gemv_iq_extra.comp` / `gemv_iq_extra` kernel** (bindings W, X, O, T;
  wave32 per row; push 16 = `w_byte_off, in_dim, out_dim, ty`; `ty` 0/1/2 =
  IQ2_XXS/IQ2_XS/IQ1_M): lane `grp = lane&7` owns the 32-value group `grp` of
  every 4th 256-value super-block; X is vec4; W read as raw bytes; grid/sign
  bytes fetched from T. Mirrors the CPU dequant math: IQ2_XXS aux u32 pair +
  hi>>28 scale + 7-bit sign selectors; IQ2_XS u16 q (grid q&511, signs q>>9)
  with 4-bit lo/hi scales; IQ1_M packed f16 scale union, per-group 3-bit
  factors, four int8 grid rows with ±0.125 deltas.
- **GPU validation** (`qwen4exp::tests::iq_extra_gemv_matches_cpu_dequant`):
  synthetic W rows (in_dim 512 = 2 blocks, 3 output rows per type) and an f32
  X vector; GPU result compared to CPU `dequantize_row` + dot product; all
  3 types × 3 rows pass with tolerance 1e-4·(1+|expect|). Skips cleanly if
  Vulkan is unavailable.
- `inferdna2 q4` plan wording updated: single-token GPU GEMV for IQ1_M/IQ2_XXS/
  IQ2_XS implemented; grouped/batched MoE kernels, mHC/PLE/QSA/GDN/MTP still
  missing.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **9**
  (qwen4exp: bf16, mHC, bf16 GPU, new IQ GPU), gguf 7 (IQ CPU golden),
  model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0 unchanged: 912/912 roles, 0 missing; expert
  formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** Still no qwen4exp forward. Done for qwen4exp so far:
loader/config/plan, BF16 dequant+GEMV, mHC reference, IQ2_XXS/IQ2_XS/IQ1_M CPU
dequant (bit-exact vs ggml) + single-token GPU GEMV. Next: PLE n-gram hash+conv
+ gather, mHC GPU mix/combine, QSA indexer/key-pool, GDN + grouped MoE, MTP;
and qwen35moe batched MoE verify/prefill (MTP parity → speedup).

'''

### 2.57 Round 53: qwen4exp mHC read/combine GPU pipeline (validated vs CPU reference at real geometry)

**Goal.** Port the mHC hyper-connection math (CPU reference from round 50) to
the GPU using the real qwen4exp geometry (4 streams, hidden 2048, rank 256)
and the real weight formats (hc_*_norm F32 per-stream gamma [8192],
hc_*_down_inject Q8_0 [8192,260] including the 4 inject rows, hc_*_up Q8_0
[256,8192]).

**What landed.**
- **Four elementwise kernels** (`crates/inferdna2-kernels/src/lib.rs`):
  - `mhc_norm` (`shaders/mhc_norm.comp`, X/W/O, push hidden,hc,eps): one
    workgroup per stream, 256 threads; RMSNorm over hidden per stream with the
    folded per-stream gamma `w_norm[s*hidden+i]`.
  - `mhc_lo` (P/LO/INJ, push rank,hc,inv_hc): `lo[r] = SiLU(P[r]/hc)`,
    `inject[s] = P[rank+s]/hc` (one 1/hc scale applied to the fused down+inject
    projection, matching the reference non-folded convention).
  - `mhc_mixed` (XN/GATE/OUT, push hidden,hc): `mixed[i] = (1/hc) * sum_s
    xn[s*hidden+i] * sigmoid(gate[s*hidden+i])`.
  - `mhc_combine` (RES in-out/BLK/INJ, push hidden,hc, grid [ceil(hidden/256),
    hc]): `res[s*hidden+i] += block_out[i] * 2*sigmoid(inject[s])`.
- **Down/up projections reuse existing `gemv_q8k0`** with `dispatch_gemv` and
  `MatRef`: down `[260,8192] @ xn`, up `[8192,256] @ lo`; the caller inserts
  compute→compute pipeline barriers between stages (test includes them; without
  barriers the first version was off by ~2e-3).
- **GPU validation** (`qwen4exp::tests::mhc_gpu_pipeline_matches_cpu_reference`):
  synthetic deterministic x/w_norm/weights encoded to real Q8_0 blocks (test
  encoder: f16 scale + round-to-nearest i8), full 6-stage GPU pipeline vs CPU
  `dequantize_row(Q8_0)` + `mhc_mix` + `mhc_combine`. Result:
  **max mixed diff 3.87e-7, max residual diff 2.38e-7** (tolerance 1e-5·(1+|v|));
  test runs on the RX 6600M (~0.4 s with the other qwen4exp GPU tests) and
  skips without Vulkan.
- `inferdna2 q4` plan updated: mHC read/combine GPU kernels implemented; missing
  ops now PLE n-gram hash+conv+gather, QSA indexer/key-pool sparse attention,
  GDN, grouped/batched MoE, MTP block.

**Validation.**
- `cargo build --release` clean (4 new shaders compile/validate);
  `cargo test --workspace` passes: engine **10** (qwen4exp 5), gguf 7, model 1,
  serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; expert formats
  IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3.
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** No qwen4exp forward yet; mHC is now GPU-ready as
standalone kernels + Q8_0 GEMV. Next: PLE n-gram hash+conv+gather, QSA
indexer/key pool, GDN block, grouped MoE (using BF16/extra-IQ GEMV or new
grouped kernels), MTP block. Also open: batched MoE verify/prefill for
qwen35moe (MTP parity → speedup); snapshot/memory tuning.

'''

### 2.58 Round 54: qwen4exp PLE CPU reference (n-gram hash rows, full PLE layer, dilated conv history)

**Goal.** PLE (per-layer n-gram hash embeddings) is qwen4exp's remaining
special input path: layer 1 injects a gated, conv-filtered n-gram embedding into
every mHC stream before the block. Port the reference `qwen4exp_ple_rows_of` +
`build_ple` math as a tested CPU reference, including row-id hashing, EOS-cut
window rules, grouped norms, gate, depthwise dilated conv with history, and
the residual add.

**What landed** (`qwen4exp.rs`, exported from the engine crate):
- **`ple_rows`**: for n = 2..=ngram, `mixed = (ctx[0]*m[0]) ^ ... ^
  (ctx[n-1]*m[n-1])` with u64 wrapping multiply; for each of
  `heads_per_ngram` heads at `h = (n-2)*per + g`, `row = mixed % vocab[h] +
  offset[h]` (qwen4exp: ngram 3 × 8 = 16 heads; U64 multipliers from round 50).
- **`ple_rows_for_tokens(tokens, eos, &Qwen4Config)`**: standalone-sequence
  context rule — missing predecessor before sequence start reads as EOS, an
  EOS predecessor cuts its older window, the token's own EOS does not cut its
  own context.
- **`ple_layer` + `PleWeights` + `PleShape`**: key `[hc*hidden, emb_dim]` and
  value `[hidden, emb_dim]` (real: BF16 [8192,2048] / [2048,2048]); grouped
  RMSNorm per stream (`ple_norm_key` on key, `ple_norm_query` on the residual
  streams, gamma `[hc*hidden]`); per-stream `s = key·query / sqrt(hidden)`;
  `gate = sigmoid(sign(s) * sqrt(max(|s|,1e-6)))`; value broadcast × gate;
  grouped RMSNorm with `ple_norm_conv`; depthwise causal conv with kernel 4,
  dilation = ngram 3 (history length (K-1)·dil = 9 per channel stored
  oldest→newest, updated in place); SiLU; `hidden[s][i] += gated + conv_out`.
- `inferdna2 q4` plan updated: PLE hash rows + full PLE layer CPU reference
  implemented; missing ops now PLE GPU kernels (Q8_0 table gather, BF16
  key/value, gate/conv), QSA indexer/key pool, GDN, grouped/batched MoE, MTP.

**Tests** (engine qwen4exp 8, total engine **13**):
- `ple_rows_hash_matches_reference_formula`: hand case `ctx=[2,1,4]`,
  `m=[3,5,7]` → `[13,23,61,71]`; per-head modulo/offset case `[3,1003,1,14]`;
  large u64 multiplier wrapping.
- `ple_rows_for_tokens_cut_on_eos`: tokens `[5, 2, 7]`, eos 2 →
  `[[5,5,11,11],[31,31,17,17],[31,31,17,17]]` (own EOS keeps its context;
  predecessor EOS cuts).
- `ple_layer_reference_hand_case`: hc=2, hidden=2, emb=2, kern=2, ngram=2;
  hand-derived expected residual `1 + 2·gate + silu(1)` (gate from
  `dot=2/√2`) and history `[0,1]` per channel; second call with preloaded
  lag-2 history 3.0 gives `0.5·3 + 1·1 = 2.5` → `1 + 2·gate + silu(2.5)`;
  gamma=1 with eps=1e-6 yields 0.99999976 (checked at 1e-5 tolerance).

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **13**
  (qwen4exp 8: 4 GPU + 4 CPU), gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated (PLE CPU reference in; PLE GPU + QSA/GDN/grouped MoE/MTP out).
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** PLE is CPU-reference only (no GPU path yet, no
qwen4exp forward yet). Next: PLE GPU (row hash host-side is already done by
`ple_rows`; then Q8_0 table row fetch, BF16 key/value GEMV via `gemv_bf16`,
grouped norm/gate/conv kernels), QSA indexer/key pool, GDN, grouped MoE, MTP.
Also open: batched MoE verify/prefill for qwen35moe; snapshot/memory tuning.

'''

### 2.59 Round 55: qwen4exp PLE GPU pipeline + real Q8_0 table gather

**Goal.** Round 54 gave the PLE CPU reference. Complete the PLE GPU path (BF16
key/value, grouped norms, gate, gated-value norm, dilated conv + history +
residual add) and prove it against that reference at the real geometry, and
add the real-model table gather (Q8_0 `per_layer_token_embd.weight`, 20.75 GiB
in shard 2) so hash rows become actual embeddings.

**What landed.**
- **Three new kernels** (`crates/inferdna2-kernels`, shaders):
  - `ple_gate` (K,Q,G; local 256 WG per stream; push hidden,hc,inv_sqrt):
    per-stream dot of normalized key/query, tree reduction, signed-sqrt
    sigmoid gate.
  - `ple_norm_gated` (VALUE,GATE,GAMMA,OUT; WG per stream; push hidden,hc,eps):
    gated value `value*gate` grouped RMSNorm with `ple_norm_conv` gamma.
  - `ple_conv_add` (NORM,HIST(in-out),W(bf16 bytes),VALUE,GATE,HIDDEN(in-out);
    push hidden,hc,kern,ngram,hist_len; 256-thread flat): depthwise causal conv
    kernel 4 dilated by 3 reading BF16 conv weights, SiLU, oldest→newest
    history shift, `hidden[c] += value[c%hidden]*gate[c/hidden] + SiLU(conv)`.
- **Reused kernels**: `gemv_bf16` for BF16 `ple_key` [8192,2048] / `ple_value`
  [2048,2048]; `mhc_norm` for the grouped RMSNorms of key and query (same
  per-stream gamma layout [hc*hidden]).
- **Shader pitfall fixed**: push-constant member names must not collide with
  SSBO instance names (`hidden`, `hist` → `hidden_dim`, `hist_len`).
- **CPU table gather** `ple_embedding(g, rows)`: reads `per_layer_token_embd.
  weight` rows via `GgufSet::tensor_bytes` (block-layout row size; 136 B for
  Q8_0 [128,...]), dequantizes with `dequantize_row`, applies optional F32
  `per_layer_token_embd.scale` if present (absent in the real model).
- **Real-model smoke**: `qwen4exp_ple_sample` + `inferdna2 q4 <model>
  --ple-sample`: tokens [11751,13,198,32,13], eos 248044, 16 heads → hashed
  rows all within [0,160003584); last token (13) rows `[3286719, 12386538,
  22045353, 31796564, 41553841, 54860751, 61162821, 74244853, 88881907,
  99927464, 103071944, 114123183, 122193541, 137285169, 149603867,
  156010307]`; gathers 16 rows → 2048 f32, min -0.9883 max 1.0862 mean 0.0037
  l2 14.123.
- `inferdna2 q4` plan wording updated: PLE hash + table gather + GPU kernels
  implemented; missing now QSA indexer/key pool, GDN, grouped/batched MoE,
  MTP block, engine wiring.

**Tests.**
- `ple_gpu_pipeline_matches_cpu_reference` (engine qwen4exp): real geometry
  hc=4, hidden=2048, emb=2048, kern=4, ngram=3 (hist 9); synthetic BF16-encoded
  key/value/conv weights; GPU 7-stage pipeline vs CPU `dequantize_row(BF16)` +
  `ple_layer`. Result: **max hidden diff 2.74e-6, max history diff 6.23e-6**
  (tolerance 1e-4·(1+|v|)).
- `ple_embedding` exercised on the real 2-shard model via `--ple-sample`.
- `cargo build --release` clean; `cargo test --workspace` passes: engine **14**
  (qwen4exp 9: 5 GPU + 4 CPU), gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 --ple-sample` exit 0; plan roles unchanged 912/912, 0 missing;
  dense `--spec off` 8-gen ids unchanged.

**Measured qwen35moe baseline (for the next round; no code change yet).**
`Cyber-Tiel 35B-A3B MTP`, p2 54-token prompt, 16-gen, default ctx: prompt
**4193.3 ms (12.9 tok/s)**, gen 1718.2 ms (9.3 tok/s, 107.4 ms/step), ids
[561,3841,...] same as dense; resident 2036.0 MiB, expert cache 4078.1 MiB
(87 slots/layer × 40), 1.17 MiB/expert; first token pos=0 239 ms with 320/320
expert misses, pos=1 230.8 ms (26 hits/294 misses), cache hit 51% by pos 10,
79% by pos 50. Prefill is dominated by expert misses + per-token sequential
projections → grouped prefill / batched MoE verify is the high-value next step.

**Honest status / next.** qwen4exp PLE now has CPU reference, GPU kernels and
real table gather, but still no qwen4exp forward engine. Remaining: QSA
indexer/key pool, GDN, grouped MoE, MTP, engine wiring. Also open: qwen35moe
grouped prefill / batched MoE verify (baseline measured above); snapshot/memory
tuning.

'''

### 2.60 Round 56: qwen4exp QSA indexer scoring + top-k pool block/tail selection CPU reference

**Goal.** QSA's sparse attention selects the top `top_k / compress_ratio` blocks
of pooled indexer keys plus the incomplete tail block, scoring each block by a
lightning-indexer dot product. Port the selection half of `build_qsa_sel`
(indexer scores, top-k blocks, padded/tail sentinel handling, dense mask) as a
tested CPU reference, ahead of key-pool state and GPU sparse attention.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`qsa_indexer_scores(q, keys, n_heads, idx_dim, visible)`** — matches
  ggml's CPU `ggml_compute_forward_lightning_indexer` with every head weight
  1/√idx_dim: `score[k] = (1/√idx_dim)·Σ_h ReLU(q_h·k)`; masked keys become
  `-inf`.
- **`qsa_select_cells(scores, pool_idxs, tail_idxs, kpool, top_k, n_kv)`** —
  `n_top_pool = min(n_pool, top_k / kpool)` pools by score descending (index
  tie-break); keeps each selected live pool's `kpool` member cells, appends the
  `kpool-1` tail cells, replaces padded members / invisible pools / tail
  sentinel with `n_kv`, and returns the dense `n_kv` mask (0 for live selected
  cells, `-inf` elsewhere).
- `inferdna2 q4` plan wording updated: QSA scoring + block/tail selection CPU
  reference implemented; remaining QSA key-pool state/GPU sparse attention,
  GDN, grouped/batched MoE, MTP block, engine wiring.

**Tests** (engine qwen4exp **11**, total engine **16**):
- `qsa_indexer_scores_hand_case`: n_heads=2, idx_dim=2; q heads (1,0),(0,1);
  keys (1,2)→3/√2, (3,−1)→3/√2, (1,−2)→1/√2; masked key → −inf.
- `qsa_select_cells_top_pools_tail_and_dead_slots`: kpool=4/top_k=8 →
  n_top_pool=2, scores [2,−inf,0.5] pick pools [0,2], cells
  [0,1,2,3,8,9,10,11,12,13,14], mask 0 for 0..3/8..14; padded members + tail
  sentinel (n_kv=12, tail [10,12,11]) keep only live cells in the mask; all
  invisible pools → pool cells sentinel while tail stays live; top_k=7 → one
  pool (best score).

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **16**
  (qwen4exp 11: 5 GPU + 6 CPU), gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.

**qwen35moe baseline re-measured (correcting round 55).** Repeat without
`QWEN35MOE_CACHE_DEBUG`: `Cyber-Tiel 35B-A3B MTP`, p2 54-token prompt, 16-gen,
default ctx: prompt **4140.6 ms (13.0 tok/s)**, gen **954.5 ms (16.8 tok/s,
59.7 ms/step)**; ids exact. The 1718.2 ms gen figure in round 55 was taken with
`QWEN35MOE_CACHE_DEBUG=1` set and is not reproducible on the default path;
warm-prefill decode is ~60 ms/step, so p2 prefill (~4.1 s) dominates.
`INF_Q35MOE_CACHE_MB=4608/5120` is clamped to 4096 MiB (4 GiB offset cap; 87
slots/layer × 40 layers, 4078.1 MiB) → growing the cache needs 64-bit slot
offsets; pos0 still 239 ms with 320/320 expert misses.

**Honest status / next.** Still no qwen4exp forward engine. Remaining:
QSA key-pool state + GPU sparse attention, GDN (fused qkv_gate + beta_alpha),
grouped MoE, MTP block, wiring. Also open: qwen35moe grouped prefill / batched
MoE verify (p2 baseline above); dense MTP speedup already delivered.

'''

### 2.61 Round 57: qwen4exp QSA lightning-indexer GPU score kernel (`qsa_score`)

**Goal.** Round 56 gave the QSA indexer scoring/selection CPU reference. Add the
GPU scoring kernel so the indexer query/keys can be scored on-device, and
validate it against `qsa_indexer_scores` at the real indexer geometry (4 heads
× 128 dims, masked keys).

**What landed.**
- **`shaders/qsa_score.comp` / `qsa_score` kernel** (`crates/inferdna2-kernels`):
  bindings Q [n_heads][idx_dim] f32, K [n_keys][idx_dim] f32, MASK [n_keys] f32
  (0 or -inf), O [n_keys]; push 16 = n_heads, idx_dim, n_keys, inv_sqrt_bits;
  one wave32 workgroup per key. Each lane strides `idx_dim` by 32 for every
  head, `subgroupAdd` per-head dot, accumulates `max(dot,0)`, lane 0 writes
  `acc * 1/sqrt(idx_dim) + mask[k]` — matching ggml's lightning indexer with
  uniform `1/sqrt(idx_dim)` head weights.
- `inferdna2 q4` plan wording updated: `qsa_score` GPU kernel implemented; still
  missing QSA top-k/selection GPU, key-pool state, GPU sparse attention, GDN,
  grouped/batched MoE, MTP block, engine wiring.

**Test** (engine qwen4exp **12** = 5 GPU + 7 CPU; engine total **17**):
- `qsa_score_gpu_matches_cpu_reference`: n_heads=4, idx_dim=128, n_keys=8;
  deterministic q/keys; `visible[i] = i%3 != 1` (5 visible, 3 masked). GPU
  result vs `qsa_indexer_scores`: **max diff 1.49e-7**; masked keys are `-inf`
  in both. Runs on the RX 6600M in ~0.12 s with the other QSA tests; skips
  without Vulkan.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **17**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-56 baseline stands (p2 prompt
  4140.6 ms/13.0 t/s, gen 954.5 ms/16.8 t/s, 59.7 ms/step).

**Honest status / next.** No qwen4exp forward engine yet. QSA now has CPU
scoring/selection + GPU scoring; next: GPU top-k/selection or key-pool state,
sparse attention, then GDN, grouped MoE, MTP, wiring. Also open: qwen35moe
grouped prefill / batched MoE verify (design sketch in round-56 handoff).

'''

### 2.62 Round 58: qwen4exp Gated DeltaNet (`gdn_step`) CPU reference

**Goal.** GDN is the dominant layer type in qwen4exp (30 of 40 main layers,
full attention every 4th). Port the complete single-token layer math from
`build_layer_attn_linear` / `build_qkvz` / `build_norm_gated` (reusing the
validated Qwen3.5 delta-rule formulas from the round-28 CPU oracle, with
qwen4exp's fused tensors and sigmoid output gate) as a tested CPU reference.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`GdnWeights` / `GdnShape` / `GdnState` / `gdn_step(x, w, sh, st, eps)`**:
  - fused `attn_qkv_gate` [12288,2048] matvec: qkv = first 8192 (`q` 2048 =
    groups 16 × state 128, `k` 2048, `v` 4096 = rank 32 × state 128), z = next
    4096;
  - fused `ssm_beta_alpha` [64,2048]: beta rows 0..rank, alpha rows
    rank..2·rank; `beta = sigmoid(beta)`, `gate = softplus(alpha + dt) * a`,
    decay `exp(gate)`;
  - depthwise causal conv `ssm_conv1d` [4,8192] F32 (history `(K-1)=3` per
    channel, updated in place) + SiLU; split q/k/v;
  - per-head L2 norm of q/k (128-dim, `1/sqrt(Σx²+eps)`);
  - gated delta state `[rank][state][state]` (two v-heads share a k-head via
    `hv % groups`): `row *= dec`; `delta = (v - row·k) * beta`;
    `row += delta * k`; `out = (row·q) / sqrt(state)`;
  - gated RMSNorm per v-head with `ssm_norm` [128] and **`sigmoid(z)`** output
    gate (qwen4exp's one numerical difference from Qwen3.5's SiLU gate);
  - `ssm_out` [2048,4096] matvec → `[hidden]` (to be combined by mHC).
- `inferdna2 q4` plan wording updated: GDN single-token CPU reference
  implemented; missing GDN GPU/engine, QSA key-pool/sparse attention, grouped
  MoE, MTP, wiring.

**Test** (engine qwen4exp **13** = 5 GPU + 8 CPU; engine total **18**):
- `gdn_step_hand_case`: hidden=2, groups=1, rank=2, state=2, conv=2 (key_dim 2,
  value_dim 4, conv_ch 8, qkv_out 12); q=[0,1], k=[0,1], v=[1,0,0,1], z=0,
  beta logits 0, alpha 0, a=0 (decay 1), norm ones, ssm_out rows
  [1,0,1,0]/[0,1,0,1]. Expects out `[1/√2, 1/√2]` (eps 1e-6 moves it to
  0.7070962; tolerance 1e-4), delta state entries `[1]` and `[7]` =
  `0.5·silu(1)`, all others 0, conv history `[0,1,0,1,1,0,0,1]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **18**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-56 baseline stands (p2 prompt
  4140.6 ms/13.0 t/s, gen 954.5 ms/16.8 t/s, 59.7 ms/step).

**Honest status / next.** GDN is CPU-reference only; still no qwen4exp forward
engine. Remaining: QSA key-pool state/GPU sparse attention, GDN GPU kernels
(conv/delta/gnorm are qwen35-style and already exist; qwen4exp differences are
fused qkv+z, fused beta/alpha, sigmoid output gate, BF16 beta_alpha input), MoE
(shared Q8_0 + IQ experts), MTP `blk.40` + hc_head, wiring of mHC/PLE/QSA/GDN/
MoE. Also open: qwen35moe grouped prefill / batched MoE verify.

'''

### 2.63 Round 59: qwen4exp QSA key-pool state + query/pool RoPE CPU reference

**Goal.** Round 10/11 gave QSA indexer scoring + block/tail selection. Add the
key-pool state they consume: raw indexer keys per KV cell, pooled key per
completed block of `kpool=4` cells (mean → RMSNorm → partial NeoX RoPE at the
block's first member position), indexer query rows (per-head RMSNorm + RoPE),
and the member/tail cell layout used by selection.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`rope_partial`** helper: partial NeoX RoPE on the first `n_rot` dims with
  half-pairs `(j, j+n_rot/2)` and `theta^(-2j/n_rot)` — matches qwen35/qwen4exp
  (`n_rot=64` of `hd=256`, so `idx_dim=128` rotates its first 64 dims).
- **`qsa_query_rows(q_raw, norm_q, n_heads, idx_dim, n_rot, theta, eps, pos)`**:
  per-head RMSNorm (`index_q_norm` [128]) then `rope_partial` at `pos`.
- **`QsaKeyPool`**: `push_key(raw)` appends a cell's raw indexer key; when a
  block of `kpool` cells completes it computes mean over members, RMSNorm with
  `index_k_norm` (over `idx_dim`), RoPE at block start pos, and stores the
  pooled key; `pool_cells()` returns contiguous member cells of completed
  blocks; `tail_cells(n_valid)` returns the incomplete block's existing cells
  padded with the `n_valid` sentinel to `kpool-1` entries.
- `inferdna2 q4` plan wording updated: `QsaKeyPool` implemented; missing QSA GPU
  sparse attention/top-k selection, GDN GPU/engine, grouped MoE, MTP, wiring.

**Test** (engine qwen4exp **14** = 5 GPU + 9 CPU; engine total **19**):
- `qsa_key_pool_pool_norm_rope_and_layout`: idx_dim=4, kpool=2, n_rot=2,
  theta=10000, norm_k=[1,2,1,1]. Block0 raw [1,2,0,0],[3,2,0,0] → mean
  [2,2,0,0], ms=2, r=1/√(2+eps), normed [2r,4r,0,0] (RoPE pos 0 identity).
  Block1 raw [0,1,0,0],[0,3,0,0] → mean [0,2,0,0], r1=1/√(1+eps), dim-1 gamma
  2 → [0,4r1,0,0], RoPE pos 2 → [−4r1·sin2, 4r1·cos2, 0, 0]. Query 2 heads
  [1,0,0,0]/[0,1,0,0] at pos 1 → rq=1/√(0.25+eps),
  [rq·cos1, rq·sin1, 0,0, −rq·sin1, rq·cos1, 0,0]. Layout: `pool_cells`
  [0,1] then [0,1,2,3]; `tail_cells(2)=[2]`, `tail_cells(4)=[4]`; kpool=4 with 2
  cells → `[0,1,5]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **19**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-56 baseline stands (p2 prompt
  4140.6 ms/13.0 t/s, gen 954.5 ms/16.8 t/s, 59.7 ms/step).

**Honest status / next.** Still no qwen4exp forward engine. QSA now has CPU
scoring + selection + key-pool/query state + GPU scoring; remaining QSA GPU
selection/sparse attention, GDN GPU/engine, grouped MoE, MTP `blk.40` +
hc_head, wiring. Also open: qwen35moe grouped prefill / batched MoE verify.

'''

### 2.64 Round 60: qwen35moe per-layer expert-slot strides (98 vs 87 LRU slots/layer in the same VRAM)

**Goal.** Improve qwen35moe's expert cache (objective: cache/overlap) without
touching the 4 GiB u32 offset limit. The cache previously used one uniform
`slot_stride = max(gate+up+down)` across all 40 layers, sized by the three
IQ4_XS-down layers (34/38/39), and wasted the difference on the 37 IQ3_XXS
layers.

**What landed** (`qwen35moe.rs`):
- **Per-layer stride + base**: `layer_stride[l] = align16(gate_bytes +
  up_bytes + down_bytes)` for each layer; `layer_base[l]` = byte offset of
  that layer's slot 0 in `expert_buf`. Slots of layer `l` live at
  `layer_base[l] + local * layer_stride[l]`.
- `stage_experts` now returns absolute **byte offsets** as `chosen` and
  `misses` (instead of uniform global slot indices); `fill_staging` lays the
  host staging buffer out with the layer's stride; `append_ffn` copies misses
  `src = i * layer_stride[l] → dst = byte offset` and passes `goff/uoff/doff`
  byte offsets to the fused IQ MoE kernels unchanged (kernel push contract is
  already absolute byte offsets).
- Cache sizing uses the per-slot total `sum(layer_stride)`:
  `cap = (MiB*1048576 / per_slot_total)`; staging buffer is
  `n_used * max(layer_stride)`; `tab_word = cache_bytes/4` unchanged; the
  4 GiB offset cap loop still applies.
- Default `INF_Q35MOE_CACHE_MB=4096`: **98 slots/layer** (was 87), per-slot
  total 41.38 MiB, **4055.5 MiB** (was 4078.1 MiB). 99 slots would need
  4096.9 MiB > the u32 offset cap, so 98 is the maximum in 32-bit byte
  offsets; requests above 4096 still clamp to 98.
- Log now prints `N slots/layer x 40 layers = MiB (per-slot total MiB)`.

**Measurements** (Cyber-Tiel 35B-A3B MTP, greedy, default ctx, RX 6600M):
- p2 54-token prompt, 16-gen: prompt **4076.3 ms (13.2 tok/s)** vs 4140.6 ms
  (13.0) before; gen **945.7 ms (16.9 tok/s, 59.1 ms/step)** vs 954.5 ms
  (16.8); ids exact `[561,3841,13477,37550,33075,888,279,15217,5388,1345,
  279,6797,7062,13569,4661,279]`.
- 5-token prompt baseline 8-gen: prompt 884.8 ms (5.7 tok/s), gen 655.4 ms
  (12.2 tok/s, 81.9 ms/step), ids `[11751,13,198,760,6511,314,9338,369]`.
- MTP k4 8-gen: prompt 923.4 ms, gen 1154.5 ms, drafted 10 / accepted 7
  (70.0%), ids exact same; target cache layout works on the verify path too.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine 19,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0 unchanged: 912/912 roles, 0 missing;
  expert formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10
  Q4_K:3.
- Dense `--spec off` 8-gen ids unchanged.

**Honest status / next.** Gain is modest (~12.6% more cached experts, ~1–2%
on p2 warm decode; prompt still dominated by the first-token expert fills and
sequential per-token submits). Bigger qwen35moe gains need grouped prefill /
batched MoE verify or 64-bit cache offsets. qwen4exp unchanged this round:
remaining QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP,
wiring.

'''

### 2.65 Round 61: qwen4exp MoE block (`moe_step`) CPU reference

**Goal.** Complete the qwen4exp layer-type CPU references (mHC, PLE, QSA, GDN)
with the MoE FFN that every main layer and MTP use: 256 routed experts top-8
(IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S/IQ3_XXS/IQ2_S/Q4_K in the real model) plus the
always-on shared expert (512, Q8_0) with its scalar sigmoid gate.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`MoeWeights` / `MoeShape` / `moe_step(x, w, sh)`** matching
  `build_layer_ffn`: router logits `[n_experts] = ffn_gate_inp·x`, top-`n_used`
  by descending logit (tie: expert index), softmax over the selected logits
  (`expert_weights_scale` absent → 1.0); each routed expert computes
  `down_e(SiLU(gate_e·x) * (up_e·x))` and accumulates weight·output; the shared
  expert computes `down_s(SiLU(gate_s·x) * (up_s·x))` and is added scaled by
  `sigmoid(dot(x, ffn_gate_inp_shexp))` (one scalar per token).
- `inferdna2 q4` plan wording updated: MoE block CPU reference implemented;
  missing grouped/batched MoE GPU/engine, QSA GPU selection/sparse attention,
  GDN GPU/engine, MTP, wiring.

**Test** (engine qwen4exp **15** = 5 GPU + 10 CPU; engine total **20**):
- `moe_step_hand_case`: hidden=2, ff=2, shexp_ff=2, 2 experts, x=[1,0].
  Router rows [2,0]/[0,0] → logits [2,0]; expert 0 gate rows [1,0]/[0,0], up
  rows [0.5,0.5], down identity → `[0.5·s, 0]`; expert 1 all zeros; shared
  `gate_inp` zeros → sigmoid 0.5, gate [1,0], up [0.5,0.5], down identity →
  `[0.25·s, 0]` with `s=silu(1)`. `n_used=1` → `[0.75·s, 0]`;
  `n_used=2` → weight `e²/(e²+1)` on expert 0 → `[w0·0.5·s + 0.25·s, 0]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **20**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-60 per-layer cache stands
  (p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s, 59.1 ms/step, ids
  exact; MTP k4 8-gen ids exact).

**Honest status / next.** All qwen4exp layer types now have tested CPU
references (mHC, PLE, QSA scoring/selection/key-pool, GDN, MoE) plus GPU pieces
for mHC, PLE, BF16, extra-IQ GEMV, and QSA scoring — but there is still no
qwen4exp forward engine/wiring. Remaining: QSA GPU selection + sparse
attention, GDN GPU, grouped MoE GPU, MTP `blk.40` + hc_head, engine wiring.
Also open: qwen35moe grouped prefill / batched MoE verify (or 64-bit cache
offsets); dense MTP checkpoint memory.

'''

### 2.66 Round 62: qwen4exp QSA full-attention step (`qsa_attention_step`) CPU reference

**Goal.** Close the last qwen4exp layer-type gap: one full QSA attention step
(indexer query/key + key-pool update + top-k pool/tail selection + gated GQA
attention over selected cells only + output projection), combining rounds
56/57/59/61 pieces.

**What landed** (`qwen4exp.rs`, exported from the engine):
- **`QsaAttnWeights` / `QsaAttnShape` / `qsa_attention_step(x, pos, k_hist,
  v_hist, pool, w, sh)`**:
  1. indexer query: `idx_q·x` [idx_h·idx_dim] → `qsa_query_rows` (per-head
     RMSNorm + partial NeoX RoPE at `pos`);
  2. raw indexer key `idx_k·x` pushed into `QsaKeyPool` (a completed kpool
     block is pooled: mean → RMSNorm → RoPE at first member pos);
  3. indexer scores over pooled keys (`qsa_indexer_scores`), top-k block/tail
     cell selection + dense mask (`qsa_select_cells`; tail sentinel stays in
     `sel` but is skipped by attention);
  4. current token Q (per head `q[hd]` then `gate[hd]`), K, V projections;
     per-head Q/K RMSNorm (`q_norm`/`k_norm`) + partial RoPE; gate =
     `sigmoid(gate_logits)`;
  5. GQA (n_head/n_kv groups) attention over selected live cells only
     (`k_hist`/`v_hist` hold previous cells' post-norm/RoPE K and raw V;
     current cell = `n_prev`), softmax, gate multiply, `wo` projection.
  Returns `(out[hidden], selected_cells, mask[n_cells])`.
- `inferdna2 q4` plan wording updated: QSA full-attention CPU reference
  implemented; missing QSA GPU sparse attention/top-k selection, GDN
  GPU/engine, grouped MoE GPU/engine, MTP, wiring.

**Test** (engine qwen4exp **16** = 5 GPU + 11 CPU; engine total **21**):
- `qsa_attention_step_hand_case`: hidden=2, 1 q head, 1 kv head, hd=4,
  idx_h=1 × idx_dim=4, kpool=2, top_k=2, n_rot=2; x=[1,0]; q weights row0
  [1,0], gate logits 0 (sigmoid .5), K weights zero, V row0 [1,0] →
  [1,0,0,0], `wo` row0 picks attn dim 0.
  - pos 0: no completed pool, tail cell [0] → `sel=[0]`, `mask=[0]`, out
    `[0.5, 0]`.
  - pos 1: block 0 completes (cells 0,1) and is selected; `sel=[0,1,2]`
    (pool members + tail sentinel 2), `mask=[0,0]`; both K zero, V
    [1,0,0,0] → mean V same, gate .5 → out `[0.5, 0]`.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine **21**,
  gguf 7, model 1, serve 4, tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe: no code change this round; round-60 per-layer cache stands
  (p2 prompt 4076.3 ms/13.2 t/s, gen 945.7 ms/16.9 t/s, 59.1 ms/step, ids
  exact; MTP k4 8-gen ids exact).

**Honest status / next.** All qwen4exp layer types now have complete CPU step
references: mHC, PLE, QSA attention (indexer/pool/selection/attention), GDN,
MoE — plus GPU pieces for mHC, PLE, BF16, extra-IQ GEMV and QSA scoring. Still
no qwen4exp forward engine: remaining are QSA GPU attention/selection, GDN GPU,
grouped MoE GPU, MTP `blk.40` + hc_head, and the wiring that runs the 40+1
blocks on the real 35.5 GiB split model. Also open: qwen35moe grouped prefill /
batched MoE verify (or 64-bit cache offsets); dense MTP checkpoint memory.

'''

### 2.67 Round 63: qwen35moe verify snapshot trimming (recurrent-only, no KV copy)

**Goal.** Snapshot/memory behavior for qwen35moe MTP verify: `verify_drafts`
copied the full hybrid state (used KV of all 10 full-attention layers + conv
and delta state of all 40 layers) before every verify step, even though only
the 30 recurrent layers need rollback and the KV cache is append-only.

**What landed** (`qwen35moe.rs` + `pub(crate)` snapshot helpers in `lib.rs`):
- **`snapshot_verify_state` / `restore_verify_state`**: header (20 B: magic
  `0x51525646`, pos, n_rec, conv_stride, delta_stride) + conv+delta regions of
  the 30 non-full layers only. KV cells are not copied: positions past the new
  `pos` are never read and the accepted prefix is replayed (deterministically
  rewriting the same K/V values), so rollback only needs recurrent state.
- `verify_drafts` uses the trimmed snapshot; `set_pos` rollback uses
  `restore_verify_state` and then replays the accepted prefix as before.
  Public `snapshot_state`/`restore_state` (session prompt cache) are unchanged.
- **Size at pos 54**: old 90,030,104 B (≈85.9 MiB: 2.2 MiB used KV + 3.9 MiB
  conv + 80.0 MiB delta for 40 layers) → new 65,863,700 B (≈62.8 MiB:
  30 × (96 KiB conv + 2 MiB delta)); **−27%** per verify step. At pos 1024
  old ≈130 MiB (KV 42 MiB) vs 62.8 MiB → −52%. Host allocation + GPU→host copy
  per verify drop accordingly; speed impact at p2 is small because verify is
  compute-bound.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine 21,
  gguf 7, model 1, serve 4, tokenizer 1.
- MTP k4, 5-token prompt, 8-gen: ids exact `[11751,13,198,760,6511,314,9338,
  369]`, drafted 10 / accepted 7 (70.0%) — exercises rollback + replay with
  the trimmed snapshot; gen 1223.1 ms.
- MTP k4, p2 54-token prompt, 16-gen: ids exact `[561,3841,13477,37550,33075,
  888,279,15217,5388,1345,279,6797,7062,13569,4661,279]`, drafted 14 /
  accepted 14; prompt 4198.5 ms, gen 1308.1 ms.
- Dense `--spec off` 8-gen ids unchanged; `inferdna2 q4 <shard1>` exit 0
  (912/912 roles, 0 missing).

**Honest status / next.** MTP on qwen35moe is still at parity (sequential
target verify); this round reduces snapshot copy/memory only. Bigger wins need
batched MoE verify / grouped prefill or 64-bit cache offsets. qwen4exp
unchanged this round: all layer CPU refs done; remaining QSA GPU attention/
selection, GDN GPU, grouped MoE GPU, MTP, wiring.

'''

### 2.68 Round 64: qwen4exp GDN GPU pipeline (`q4_gnorm` + `q35_conv`/`q35_delta`/`gemv_f32`) validated vs CPU `gdn_step`

**Goal.** Put qwen4exp's Gated DeltaNet on the GPU using existing qwen35
conv/delta kernels plus the one numerical difference (sigmoid output gate),
and validate the whole step against the round-58 CPU reference including the
recurrent state.

**What landed.**
- **`shaders/q4_gnorm.comp` / `q4_gnorm` kernel**: qwen35 `q35_gnorm` with
  `sigmoid(z)` instead of `SiLU(z)`, same bindings (IN, Z, W, OUT), same 20-byte
  push (`norm_f32`, eps bits, n_v_heads, hd, count), 128 threads per V head.
- **GDN GPU step assembled in a test** from existing pieces:
  `gemv_f32` for the fused `attn_qkv_gate` [qkv 8192 | z 4096] and fused
  `ssm_beta_alpha` [beta 32 | alpha 32] (f32 weight buffer with f32 offsets);
  `q35_conv` (kernel-4 history conv + SiLU on the qkv part); `q35_delta` with
  alpha bound at `ba_buf + 4` and beta at `ba_buf + 0` (qwen35 delta already
  computes `sigmoid(beta)` and `softplus(alpha+dt)*a`); `q4_gnorm` with Z bound
  at the z part of the qkv_gate output; `gemv_f32` for `ssm_out`.
- `inferdna2 q4` plan wording updated: GDN GPU pipeline implemented; remaining
  GDN engine wiring for the real IQ4_XS/BF16 projections, QSA GPU attention/
  selection, grouped MoE GPU, MTP, wiring.

**Test** (engine qwen4exp **17** = 6 GPU + 11 CPU; engine total **22**):
- `gdn_gpu_pipeline_matches_cpu_reference`: dims hidden=2, groups=1, rank=1,
  state=128, conv=2 (key_dim 128, value_dim 128, conv_ch 384, qkv_out 512) —
  q35_delta/q35_gnorm require state/hd=128. Deterministic f32 weights for all
  seven tensors; x=[1,-0.5]; GPU pipeline vs CPU `gdn_step`:
  **max out diff 1.05e-9, conv history 0.00, delta state 3.49e-10** (tolerance
  1e-4·(1+|v|)); state buffers compared elementwise (conv 384, delta 16384).

**Validation.**
- `cargo build --release` clean (new shader compiles/validates);
  `cargo test --workspace` passes: engine **22**, gguf 7, model 1, serve 4,
  tokenizer 1.
- `inferdna2 q4 <shard1>` exit 0: 912/912 roles, 0 missing; plan wording
  updated.
- Dense `--spec off` 8-gen ids unchanged.
- qwen35moe unchanged this round; round-63 verify snapshot trimming stands
  (62.8 MiB vs 85.9 MiB; MTP k4 ids exact incl. rollback), per-layer cache
  98 slots/layer.

**Honest status / next.** GDN now has CPU reference + GPU step validation
(f32 weights in the test; real model weights are IQ4_XS `attn_qkv_gate`,
BF16 `ssm_beta_alpha`, Q5_K `ssm_out`, so engine wiring needs dequant/table
plumbing). Still no qwen4exp forward engine: remaining QSA GPU attention/
selection, grouped MoE GPU, MTP `blk.40` + hc_head, wiring all layers on the
35.5 GiB split model. qwen35moe: cache/snapshot improvements done; bigger wins
need batched verify/grouped prefill or 64-bit cache offsets.

'''

### 2.69 Round 65: final objective verification and status snapshot

**Goal.** Verify the current build against every stretch objective item and
record an evidence-based status with open work (see `docs/STRETCH_STATUS.md`).

**Re-verified on the current build (rounds 1–65).**
- `cargo build --release` clean; `cargo test --workspace` passes: **engine 22**
  (qwen4exp 17 = 6 GPU + 11 CPU), **gguf 7**, model 1, serve 4, tokenizer 1.
- **Dense MTP (p2 54-token, 16-gen, ctx 256)**: baseline `--spec off` prompt
  1078.3 ms (50.1 t/s), gen **516.1 ms (31.0 t/s, 32.3 ms/step)**; MTP k15
  prompt 1013.7 ms (53.3 t/s), gen **382.3 ms (41.9 t/s, 23.9 ms/step)** =
  **1.35×** gen speedup, **16/16 accepted**, ids exact
  `[561,3841,13477,37550,33075,888,279,15217,5388,1345,279,6797,7062,13569,
  4661,279]`.
- **qwen35moe (Cyber-Tiel 35B-A3B MTP, default ctx)**: p2 54-token 16-gen
  prompt **4132.8 ms (13.1 t/s)**, gen **918.4 ms (17.4 t/s, 57.4 ms/step)**,
  expert cache **98 slots/layer × 40 = 4055.5 MiB** (per-slot total 41.38 MiB),
  ids exact; MTP k4 8-gen (5-token prompt) ids exact, **10 drafted / 7 accepted
  (70.0%)**, gen 1155.4 ms.
- **qwen4exp**: `inferdna2 q4 <shard1>` exit 0 — **912/912 required roles,
  0 missing**; 912 tensors, 35,560.0 MiB, 2 shards; quant histogram BF16:78
  F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20
  Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281; PLE table [128,160003584] Q8_0 20,752.4 MiB;
  `--ple-sample` tokens [11751,13,198,32,13] (eos 248044, 16 heads) → 16 rows
  gathered → 2048 f32 (min -0.9883 max 1.0862 mean 0.0037 l2 14.123).
- No `inferdna2` processes left running; tree clean (no git; docs/validation/
  handoffs updated each round).

**Status summary** (full table in `docs/STRETCH_STATUS.md`):
- MTP dense qwen35: **done with measured speedup** (1.35–1.41× at 16-gen);
  qwen35moe MTP: **done and exact at parity** (sequential verify; batched
  verify/grouped prefill open).
- qwen4exp beyond loader: config/plan + BF16 + IQ1_M/IQ2_XXS/IQ2_XS CPU
  bit-exact + GPU GEMV + mHC GPU pipeline + PLE CPU/GPU/table gather + QSA
  scoring/pool/selection/attention CPU + `qsa_score` GPU + GDN CPU/GPU step +
  MoE CPU — **forward engine open** (QSA GPU attention/selection, GDN
  real-weight wiring, grouped MoE GPU, MTP `blk.40` + hc_head, wiring).
- qwen35moe cache/snapshot: **improved** (98 vs 87 experts/layer; verify
  snapshot −27% at pos 54, −52% at pos 1024); batched verify/grouped prefill
  or 64-bit cache offsets open.

'''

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

### 2.71 Round 67: engine flow/capability registry (`inferdna2 flow`)

**Goal.** Stop treating every architecture as a vertical engine. Make the
repeating axes explicit (quant format, block op, memory/state service,
schedule) and let a model be a feature vector + recipe. First concrete step:
a registry of reusable modules keyed by capability, a model feature probe,
and a planner/CLI that resolves each flow step and reports reuse and gaps.

**Implemented (round 67).**

- `docs/ENGINE_FLOW.md`: design thesis, flow (`probe_features -> build_flow ->
  resolve -> report`), capability/reuse matrix (what exists where and which
  models can inherit it), status vocabulary, qwen35moe + qwen4exp examples,
  rules for adding model/format/block/optimisation, sequence.
- `crates/inferdna2-engine/src/capabilities.rs` (new, exported from
  `lib.rs`): `Status {Fast, Generic, Partial, Missing}`, `ModuleCard`,
  `module_cards()` (~40 cards), `ModelFeatures` + `probe_features(GgufSet)`
  (arch/layers/MTP, mHC, full/GDN/QSA counts, MoE experts/top-k/shared,
  formats per role, PLE, indexer, quant histogram), `resolve(cap, formats,
  arch)` (per-format best card, weakest covered status wins, uncovered
  formats -> partial/missing, arch-scoped wiring), `build_flow`, `FlowReport`
  renderer with gaps + next/reuse plan, `flow_lines`.
- `inferdna2 flow <model.gguf>` (alias `plan`): prints features, numbered
  flow table (stage, status, need, ref/method, reuse source, notes), gaps and
  next/reuse plan. Help text updated.
- Key finding surfaced by the registry: `moe.rs` already implements
  **grouped-by-expert prefill** (`encode_expert_group`/`gather_rows` +
  grouped Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS GEMMs + `moe_group_accum` + host
  arena/profile), and `gemm_iq2s_n64` already decodes IQ2_S (`ty=1`).
  qwen35moe therefore needs IQ2_S added to the grouped path + porting the
  grouped prefill/macro-chunk schedule, not new kernels from scratch.
  qwen4exp needs grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S kernels, QSA selection +
  sparse attention, and wiring of existing mHC/PLE/GDN/MoE/head primitives.

**Validation.** Build clean; workspace tests pass (engine **24**: +2
capability-resolver tests, qwen4exp 17, gguf 7, model 1, serve 4, tokenizer 1).
`inferdna2 flow` run on real models:

- qwen35moe (`Cyber-Tiel-Coder-35B...`, 1 shard, 753 tensors, 12,960 MiB):
  full=10 gdn=30 moe=40 (8/256, formats IQ2_S/IQ3_XXS/IQ4_XS, shared Q6_K,
  mtp=true). `moe.grouped` partial [missing: IQ2_S], fallback generic;
  cache/staging, chunk-16 MoeBatch, MTP parity noted; next plan names the
  `moe.rs` reuse + IQ2_S `ty=1` + port.
- qwen4exp (2 shards, 912 tensors, 35,560 MiB): mHC 4/256, full=10 gdn=30
  qsa=10, moe=40 (8/256, formats IQ1_M/IQ2_S/IQ2_XS/IQ2_XXS/IQ3_S/IQ3_XXS,
  shared Q8_0, ple=true, mtp=true). Registry covers loader/tokenizer/
  embedding/router fast; mHC/PLE/indexer score/full attention/GDN/grouped
  MoE/shared/head/state partial; mappings in `moe.rs` cover
  IQ3_S/IQ3_XXS/IQ4_XS/Q4_K/Q6_K, missing grouped IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S
  and engine wiring; QSA selection/sparse attention, expert cache/staging,
  batched schedule and MTP missing.
- Qwen3-30B-A3B-IQ3_XXS (1 shard, 579 tensors, 11,645 MiB; full=48, moe=48
  8/128, formats IQ3_S/IQ3_XXS): grouped MoE + cache/arena fast; only the
  wired-but-slower per-token fallback is generic; next plan "fast path
  complete".
- Qwen3-0.6B-Q4_K_M: dense 28 layers; gaps none; next "fast path complete".

**Honest limits.** Round 67 changes no inference path or performance; it
implements the capability registry + flow planner and records what is
reusable. `resolve()` is the seam a future dispatcher/recipe runner should
call; today the engine still runs per-arch loops. Next: generic grouped IQ
MoE + layer-major macro-chunk for qwen35moe (read), then runtime extraction
and qwen4exp recipe wiring.

### 2.72 Round 68: qwen35moe host-imported expert arena + direct DMA

**Goal.** Remove the cold-prompt bottleneck exposed in round 66/67: every
missed expert was copied mmap -> HOST_CACHED staging by the CPU, then
staging -> VRAM by the GPU (~0.36 ms/miss, ~3.1 GiB/s; ~0.6-1.3 s per cold
prompt, partly hidden under FFN). Reuse the mechanism `moe.rs` already uses:
preload experts into VirtualAlloc'd host RAM imported via
`VK_EXT_external_memory_host`, then let the GPU DMA misses directly from the
arena into VRAM slots.

**Implemented (round 68).**

- `crates/inferdna2-engine/src/qwen35moe.rs`:
  - At load, copy every `blk.*.ffn_{gate,up,down}_exps.weight` tensor
    (120 tensors, 10.35 GiB) into an imported host arena (`VirtualAlloc` +
    `vk.import_host_buffer`; 120/120 imported, ~5.2 s load-time cost; print
    `expert arena ...`). `INF_Q35MOE_ARENA=0` forces the old staging path; if
    host import is unavailable at load, the engine automatically falls back
    to staging (arena allocations freed/cleared, `use_arena=false`).
  - `stage_experts` now only resolves LRU slots and returns
    `(i, abs_slot, expert_id)` misses; no CPU memcpy. `append_ffn` issues
    three GPU `cmd_copy_buffer` calls per token (gate/up/down) from
    `arena_bufs[l]` at `expert_id * bytes` into the cache slot; staging path
    kept for `INF_Q35MOE_ARENA=0` (preallocated before the cache, so a tight
    VRAM budget cannot strand it).
  - Cache sizing: before allocating the expert cache, cap the slot count
    against `VK_EXT_memory_budget` free (`budget - usage - 1024 MiB`),
    configurable with `INF_Q35MOE_HEADROOM_MB` (default 1024). On the busy
    desktop this yields 86 slots/layer (3558.9 MiB) instead of 98, leaving
    room for the post-cache IQ-table upload, MoeBatch host buffers and
    optional arena. Without this, a 98-slot cache could consume the last
    few hundred MiB and a later 11 KiB table-upload staging allocation failed
    (`vkAllocateMemory ... type=1`); the headroom cap makes load reliable.
  - Cache growth/eviction unchanged (per-layer LRU, `INF_Q35MOE_CACHE_MB`
    still sets the target; the budget cap may reduce it).

**Measurements (same window, GPU idle, desktop ~0.8 GiB VRAM; p2 54-token
prompt, 16-gen, greedy, default ctx; cache capped to 86 slots/layer in both
A/B arms).**

| Arm | Prompt | Gen 16 | Decode/step | IDs |
|---|---:|---:|---:|---|
| staging (`INF_Q35MOE_ARENA=0`) | 2923.7 ms (18.5 t/s) | 968.0 ms (16.5 t/s) | 60.5 ms | exact |
| **host arena (default)** | **2173.9 ms (24.8 t/s)** | **652.7 ms (24.5 t/s)** | **40.8 ms** | exact |
| repeat (default) | 2213.8 ms (24.4 t/s) | 663.4 ms (24.1 t/s) | 41.5 ms | exact |
| llama.cpp b13413 same window | 1557.6 ms (34.7 t/s) | 3054.7 ms/15 = 203.65 ms/tok (4.91 t/s) | 203.65 ms | ` Paris.` |

- **Arena vs staging, same cap/window:** prompt **−25.6% latency / 1.34x**,
  decode **−32.6% / 1.48x**.
- **vs round 66** (token staging, 98 slots, 2887 ms / 59.1 ms): prompt
  **−23.3% / 1.30x**, decode **−29.8% / 1.42x** despite 12 fewer cache slots.
- **vs llama same window:** read **−30%** (was −49% round 66), write **+391%**
  (5.0x faster; 41.5 vs 203.65 ms/tok). Llama write varies across windows
  (169.8 ms/tok earlier), so report same-window ratios.
- Chunk profile (arena, `QWEN35MOE_PROF=1`): pos0 total 749 ms (attn 288,
  stage 0.5, ffn 457); pos16 544 (288/0.4/253); pos32 537 (288/0.4/245);
  m6 pos48 252 (163/0.2/88). Staging CPU time is gone from the profile;
  chunk-0 FFN is now DMA+compute bound (457 ms vs 658 ms staging).
- Remaining read cost: attention ~1.03 s (10 full layers, 4 chunks) + routed
  FFN ~1.05 s (per-token IQ kernels; grouped experts still the next lever).
  Host arena load adds ~5.2 s one-time process start (not in prompt time).

**Correctness.** p2 16-gen ids exact
`[561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388, 1345, 279, 6797,
7062, 13569, 4661, 279]`; short prompt 8-gen ids exact
`[11751, 13, 198, 760, 6511, 314, 9338, 369]`; MTP k4 p2 16-gen ids exact,
14 drafted / 14 accepted (prompt token-fallback 2629 ms, gen 908 ms; MTP has
its own staging, target path now arena). Workspace tests pass (engine 24,
gguf 7, model 1, serve 4, tokenizer 1). Dense qwen35 path untouched.

**Honest limits.** This removes staging but not grouped-expert weight reuse:
routed FFN is still per-token IQ GEMV (~1.05 s). Next: grouped-by-expert MoE
for qwen35moe (reuse `moe.rs` `encode_expert_group`/grouped IQ path + IQ2_S
`ty=1`) now that staging no longer serializes the loop; then batched
attention (BF16/GEMM tiles) to attack the ~1.0 s attention cost.

### 2.73 New defaults/flags

- `inferdna2 flow <model.gguf>` (alias `plan`): print the feature → capability
  → module flow, gaps and reuse plan for any model (round 67). No runtime
  env flags added.
- `INF_Q35MOE_ARENA=0` disables the imported host expert arena and restores
  the mmap -> HOST_CACHED staging path (round 68; default arena on).
  `INF_Q35MOE_HEADROOM_MB=<n>` sets the device-budget headroom kept free when
  capping the expert cache (default 1024; e.g. 0 on an idle GPU). Host arena
  load prints `[qwen35moe] expert arena ...`; cache cap prints
  `[qwen35moe] cache cap ...` when the headroom reduces the slot count.
- `--moe-chunk <n>` (default **512**; 0 = token-by-token MoE prefill). `--chunk`
  remains the dense prefill chunk (128).
- `--expert-cache-mib <n>` default **5632** (round 15; 36–37 slots/layer on this
  card when the GPU is idle; auto-capped by the VRAM budget / allocation
  fallback; the old ~4095 MiB total-offset cap is gone — slot buffers are
  layer-group-split, ≤1.75 GiB each).
- Env toggles: `INF_MOE_OVERLAP=0` (sequential prefill), `INF_MOE_DECODE_OV=0`
  (sequential decode), `INF_MOE_PREFILL=token|group`, `INF_MOE_PROF` /
  `INF_MOE_PROF_ATTN` / `INF_MOE_PROF_DECODE` (stage profilers; force sequential
  paths); `INF_GEMM64=0` disables the n64 Q4_K/Q5_K/Q6_K/Q8_0 GEMMs,
  `INF_IQ_GEMM64=0` disables n64 IQ GEMMs (fall back to 16×32 `gemm_iq`).
- `--profile <file>` (round 23; also auto-loaded from
  `<model>.profile.json`); `inf calibrate <model> [--max-new N] [--kv f16|q8]
  [--out file]` writes a routing profile (round 11, now used for IQ models too).
- Round 24/37 speculative decoding flags (default **off**):
  `--spec off|prompt|draft|auto`, `--draft <model.gguf>` (alias
  `--draft-model`; dense draft sharing the target tokenizer), `--spec-k <n>`
  (alias `--spec-draft-k`; initial draft length 1..8, default 4; adaptive
  thereafter: +1 up to 8 on full acceptance, `max(1, accepted)` on rejection),
  `--spec-ngram <n>` (default 3). `--spec prompt` is greedy-only; `--spec draft`
  supports any sampling: greedy uses argmax-exact verification, non-greedy uses
  rejection sampling (`sampling.rs` `build_dist`/`residual_dist`;
  accept min(1,q/p), residual replacement, target bonus). `INF_SPEC_DEBUG=1`
  prints r/next/k_next per step. Spec remains slower than baseline with the
  current small-m verifier (see 2.28), so default stays off.
- Round 25 CPU-share: `--cpu-share <threads>` (0 = off, default off; Q4_K/Q6_K
  MoE layers only, e.g. `--cpu-share 4` on Qwen3-30B Q4_K_M; with 24 slots
  ~1.46x decode at 64-gen). `INF_CPU_SHARE_MIN` (default 2 misses in a layer to
  engage), `INF_CPU_SHARE_MAX` (default 1 expert/layer), `INF_CPU_SHARE_DEBUG`.
  Auto-disables when no layer has CPU-capable experts.
- `inf gguf <model> [--verbose]` now prints the full tensor list.
- Round 26: `tokenizer.ggml.pre = qwen35|qwen4` support (QWEN35 pre-tokenizer,
  ids match llama-tokenize); `inf gguf` byte sizes for IQ2_XXS/IQ2_XS/IQ1_S/
  IQ1_M; `INF_CPU_SHARE_TYPES` diagnostic override for IQ CPU-kernel validation
  (default CPU-share still Q4_K/Q6_K only).
- Round 27: IQ4_XS `scales_l` per-byte fix in `gemm_iq4xs_n64` +
  `moe_down_accum_iq` (ERNIE p2 16-gen matches llama).
- Round 28: `inf-gguf` Q6_K dequant second-half scales fix + `qwen35_ref` CPU
  reference (`inf-cli` bin; exact 8-gen match vs llama on Qwen3.5-4B).
- Round 29: rename `inf` → `inferdna2` (binary `inferdna2`, crates
  `inferdna2-*`, helper `inferdna2-qwen35-ref`; legacy `INF_*` env prefix).
- Round 30: qwen35 dense CPU fallback in `inferdna2-engine` (`Qwen35Cpu`,
  `Runner::Qwen35Cpu`, Session branch; `--spec` rejected; ~2.4 s/token).
- Round 31: qwen35 Vulkan hybrid engine (`Qwen35Engine`, `Runner::Qwen35`,
  default for arch qwen35; `INF_QWEN35_CPU=1` fallback; token-by-token;
  ~30 ms/token on Qwen3.5-4B; MTP/qwen35moe pending).
- Round 32: qwen35moe Vulkan engine (`Qwen35MoeEngine`, `Runner::Qwen35Moe`,
  40 main layers incl. 30 GDN + 10 full attention, 256 experts top-8 IQ2_S
  gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token,
  no expert cache/MTP yet; ~110–135 ms/token on 35B-A3B; 16-gen exact vs llama).
- Round 33: qwen35moe per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default
  3072 → 65 slots/layer, ~3050 MiB); 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7
  tok/s, 1.57x), ~65% hit by token 19; ids unchanged.
- Round 34: qwen35moe single-submit-per-layer pipeline (41 submits/token vs 81)
  + table-only cache init (no 3 GiB zero-fill; total run 5.43 s). 16-gen
  1328.0 ms (12.0 tok/s, 1.63x vs round 32); p2 prompt 4500.6 ms (1.67x),
  8-gen 463.9 ms (17.2 tok/s, 1.89x); ids unchanged exact.
- Round 35: hybrid prompt-prefix reuse via full state snapshots
  (`Runner::snapshot_state/restore_state`, magic `Q35S`: used KV + conv + delta
  state; Session restores when snapshot position == reused prefix). Serve test:
  qwen35 13-token req with 12 cached → 34 ms prompt (vs 158 ms for 5 new);
  qwen35moe 13-token req with 12 cached → 68 ms prompt (vs 808 ms); identical
  greedy outputs. Exact-position match only; no disk persistence.
- Round 42: `INF_Q35MOE_CACHE_MB` over-cap/allocation-failure reduction now
  steps down 256 MiB at a time (not halving), with an explicit warning; 4096 MiB
  is the effective maximum for this model (4 GiB 32-bit table offset cap; 87
  slots/layer). 4352/4608/5120 requests settle at 4096; p2 8-gen 18.6–18.7 tok/s.
- Round 36: qwen35moe cache default 4096 MiB (87 slots/layer; round 42 changed
  the fallback from halving to 256 MiB steps); p2 gen 426.2 ms / 18.8 tok/s
  (vs 463.9 ms at 3072),
  16-gen 1324.9 ms / 12.1 tok/s. Generic chat-template rewrite for
  `ident.startswith/endswith`: qwen35moe renders its real 192-token template
  (was 13-token ChatML fallback); chat `hi` → "Hi. What do you need?"
  (prompt 12.1 s cold, gen 404 ms / 17.3 tok/s).
- Round 40: `INF_SNAP_DEBUG=1` prints `[snap]` timings for hybrid prefill
  boundary snapshots, prefill/end saves and restores (save now ~24 ms dense /
  ~35 ms qwen35moe thanks to host-CACHED coherent staging + batched region
  copies; restore ~15/~20 ms).
- Round 37: speculative rejection sampling for `--spec draft` with non-greedy
  sampling (`build_dist`/`prob_of`/`residual_dist`/`sample_dist`/`next_uniform`
  in sampling.rs; accept min(1,q/p), residual replacement, bonus from target)
  + adaptive draft length (`spec_k_cur`: +1 on full acceptance, `max(1,r)` on
  rejection, cap 8; debug `k_next`). Greedy draft output exact vs baseline on
  0.6B and 30B+0.6B; prompt non-greedy falls back to baseline exactly; 30B+0.6B
  non-greedy run exercises residual path (" Paris. The capital of the United
  Kingdom"); unit tests 5 pass. Spec still opt-in/slower.
- Round 38: hybrid prompt reuse for identical prompts and prefixes via dual
  snapshots (`prefill_snapshot` at prompt.len() with logits, `end_snapshot` at
  KV end with logits); full reuse skips prefill entirely and uses stored logits.
  Serve: dense req identical 5 cached / 0 new / 0 ms prompt (was 158 ms);
  extended 12 cached/1 new/34 ms; qwen35moe identical 5 cached/0 new/0 ms
  (was 829 ms), extended 12 cached/1 new/69 ms, identical gen 255 ms /
  31.4 tok/s; outputs identical.
- Round 39: multi-turn chat reuse via assistant-header boundary snapshots:
  `assistant_header_ends` + `Runner::prefill_with_snapshots` capture state after
  each `<|im_start|>assistant\n` during prefill (last 4 kept, no logits);
  Session tries end → prefill → boundary snapshots. Serve 3-turn chat: dense
  cached 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe cached 0/199/222
  (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new); replies
  unchanged.
- Round 40: fast state snapshots — `snap_buf` prefers host-CACHED coherent
  memory (save 434→24 ms dense; moe 35 ms) + batched region copies (4 submits
  vs 18/22; in-memory layout K-group then V-group) + `INF_SNAP_DEBUG=1` timing.
  Re-measured 3-turn chat: dense prompt 444/946/900 ms (cached 0/9/34); moe
  11335/1096/938 ms (cached 0/199/222); outputs identical. Round-39 prompt
  times superseded.
- Round 41: split-GGUF loader `GgufSet` + merged `inferdna2 gguf`: opens all
  `<base>-0000i-of-0000N` shards from any shard path, verifies split.no/count,
  unique tensor index across shards, metadata from the metadata shard,
  `tensor/tensor_with_shard/tensor_bytes/tensors/total_tensors/total_bytes`.
  qwen4exp 2-shard model: 912 tensors, 35570.5 MiB; shard2
  `per_layer_token_embd.weight [128,160003584] Q8_0` 21.76 GB listed as `s2`;
  shard1 tokenizer works (`"The capital of France is"` → 5 tokens); single-shard
  unchanged; unit test `split_name_parsing`; qwen4exp inference still pending
  (mHC/PLE/QSA/IQ kernels).
- Round 42: qwen35moe expert-cache cap resilience: over-cap requests and
  allocation failures reduce in 256 MiB steps instead of halving; warn with
  requested→effective size. 4352/4608/5120 MiB requests now settle at 4096 MiB
  (87 slots/layer, the 4 GiB offset cap maximum) and p2 8-gen runs at
  18.6–18.7 tok/s (formerly halved to 2304/2560 MiB → 15.5–16.2 tok/s).
- Round 43: preserve header-boundary snapshots across full reuse / prefix
  restores (keep old boundaries at pos <= reuse, merge with new suffix
  boundaries, dedup, cap 4). 3-turn chat + identical turn3 + turn4 extension:
  dense cached 0/9/34, identical 62/0 (0 ms prompt), turn4 58/28 (904 ms, was
  reset to 0/86 without fix); qwen35moe 0/199/222, identical 242/0 (0 ms, 76 ms
  gen), turn4 244/20 (912 ms); replies unchanged.
- Round 49: `--spec mtp` now also supported for qwen35moe (`blk.40` MoE MTP;
  greedy only; `--spec-k` 1..=15; snapshots disabled; verification is sequential
  exact, no speedup yet); other spec modes remain rejected for qwen35moe.
- Round 48: no new flags. Verify rollback uses per-token GDN checkpoints
  (`q35_conv_ck`/`q35_delta_ck`/`q35_delta_restore`; ~804 MiB lazy device
  memory; allocated on first `--spec mtp`/`prompt` verify; fallback to
  backup+replay if allocation fails).
- Round 47: `--spec mtp` (dense qwen35 native MTP drafting; greedy only;
  `--spec-k` 1..=15, default 4; snapshots disabled while MTP active) and
  `--spec prompt` enabled on dense qwen35; batched all-logits verify up to 16
  drafts.
- Round 46: `INF_Q35_BATCH` (dense qwen35 prefill batch tokens, default 16,
  clamped to 16; 0 = token-by-token). Chunks break at requested snapshot
  positions; `forward_batch` runs batched GEMM/RMSNorm/SiLU/add and count-loop
  GDN/attention shaders; head for the last token only.
- Round 45: `INF_SNAP_STRIDE` (periodic prefix snapshot spacing in tokens,
  default 16; 0 = off) and `INF_SNAP_KEEP` (max prefix snapshots kept, default 8,
  clamped 1..=16); assistant headers are prioritized, periodic points are spread
  over the suffix, and reuse restores the greatest snapshot with `pos <= LCP`
  then prefills the remainder. `INF_SNAP_STRIDE=0` keeps header-only snapshots
  (with best-<=LCP selection).
- Round 44: help refresh (all archs, split gguf, spec rejection/adaptive,
  qwen35moe cache env, bench spec stats, environment section) + final validation
  matrix: qwen35 dense 8-gen ids exact (prompt 158.0 ms, gen 239.5 ms/33.4 t/s);
  qwen35moe 16-gen ids exact (gen 1345.0 ms/11.9 t/s), p2 8-gen ids exact
  (gen 457.3 ms/17.5 t/s, range 426–457 ms across runs); 30B IQ baseline vs
  draft-spec greedy ids identical (baseline 25.6 t/s vs spec 8.2 t/s, drafted 8
  accepted 3/37.5%); bench `--spec prompt` reports drafted 6 / accepted 4
  (66.7%); `cargo test --workspace` passes.
- Round 45: periodic prefix snapshots (`INF_SNAP_STRIDE` default 16,
  `INF_SNAP_KEEP` default 8; headers prioritized, periodic points spread) and
  best snapshot reuse at greatest `pos <= LCP` (prefill remainder). Serve
  token-id branch prompts: dense `A` 54 tok 0 cached/1862 ms; `C` shares 48 →
  48 cached/6 new 193 ms; `B` shares 40 → 32 cached/14 new 438 ms. qwen35moe:
  `A` 4916 ms; `C` 48 cached/6 new 275 ms; `B` 32 cached/14 new 524 ms. Chat
  regression unchanged (0/9/34, identical 62/0, turn4 58/28); +2 periodic
  captures ≈ +50–70 ms on chat turns 2–4. Unit test for point selection.
- Round 46: batched dense qwen35 prefill (shaders take trailing `count` and
  loop batch tokens; `Batch` buffers/sets; `forward_batch` up to 16 tokens;
  `INF_Q35_BATCH` default 16, 0 = token path; chunks break at snapshot points).
  Dense p2 54-tok prompt: 1119.8 ms (48.2 t/s) vs 1828.7 ms (29.5 t/s) token,
  ids/text identical; 5-tok ids exact; serve A/C/B: A 1137 ms (was 1862),
  C(48 shared) 170 ms, B(32 shared) 249 ms (was 438); qwen35moe count=1 parity
  exact; workspace tests pass.
- Round 47: dense qwen35 native MTP (`blk.32`): batched all-logits head
  (`forward_batch_logits`), verify + GDN/pending rollback/replay, MTP block with
  own K/V cache and post-output-norm `h_nextn` pending/chain hidden, catch-up in
  single/batched forwards, drafting (`--spec mtp`, `--spec-k` up to 15, greedy
  only, snapshots disabled); `--spec prompt` enabled on dense qwen35. p2 16-gen:
  baseline gen 525.4 ms (30.5 t/s) vs MTP k15 **388.8 ms (41.2 t/s)** (1.35x;
  drafted/accepted 16/16), ids exact. p2 32-gen: baseline 1085.1 ms (29.5 t/s)
  vs MTP k15 1406.9 ms (22.7 t/s), 35 drafted/29 accepted (one r=10 rejection
  replays ~250 ms). Short 8-gen: baseline 242.2 ms vs MTP 996.3 ms (6/16
  accepted). Prompt lookup on qwen35: ngram3 635.9 ms (14/14), ngram1 1009.9 ms
  (12/16), ids exact. Serve MTP 2 requests: gen 395/386 ms (40.5/41.5 t/s),
  0 cached. Workspace tests pass (serve 4).
- Round 48: checkpointed verify rollback on dense qwen35. `q35_conv_ck`/
  `q35_delta_ck` record 16 per-token GDN state slots inside the batched verify
  (delta transposed in vec4 groups, `q35_delta_restore` on rollback; ~804 MiB
  lazy device memory); fallback to backup+replay if allocation fails. p2
  16-gen MTP k15: gen 373.1 ms (42.9 t/s) vs baseline 525.4 (30.5) = 1.41x;
  p2 32-gen MTP k15: gen 970.7 ms (33.0 t/s) vs baseline 1085.1 (29.5) = 1.12x
  (1.11x end-to-end; r=10 rejection step 356.5 ms, no replay); short 8-gen MTP
  k8 779.4 ms (vs 996.3 before, 242.2 baseline; 37.5% accepted); prompt lookup
  ngram1 990.2 ms; default ctx4096 works; ids exact everywhere; workspace tests
  pass.
- Round 49: qwen35moe native MTP (`blk.40`): Q3_K MoE kernels
  (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`), MtpMoe block (Q8_0
  attn/shared, F32 router, Q3_K experts staged per draft ~10.8 MiB, own f32
  KV, post-output-norm pending/chain hidden), target catch-up/pending hooks,
  sequential exact verify with snapshot+pending rollback and accepted-prefix
  replay; `--spec mtp` enabled for qwen35moe. qwen35moe 5-tok prompt + 16 gen:
  baseline gen 1754.0 ms (9.1 t/s) vs MTP k4 1815.7 ms (8.8 t/s; 16 drafted/13
  accepted = 81.2%, ids exact); default ctx16384 4-gen works with staged
  experts (resident 346 MiB variant OOM'd); dense MTP regression exact
  (p2 16-gen 365.8 ms/43.7 t/s, 16/16).
- Round 50: qwen4exp foundation beyond the split loader: ModelConfig for
  qwen4exp from Gguf/GgufSet (`Qwen4Config`: mHC, PLE incl. U64 n-gram hash
  multipliers, QSA indexer, GDN geometry, recurrent/compress arrays);
  `inferdna2 q4` plan validates 912/912 required roles on the real 2-shard
  model (0 missing; 35560 MiB; BF16:78 F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9
  IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20 Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281;
  PLE table [128,160003584] Q8_0 20752.4 MiB). BF16 dequant/GEMV kernels
  (GPU unit test matches CPU) wired into dispatch; mHC mix/combine reference
  math + tests. No qwen4exp forward yet.
- Round 51: qwen4exp IQ dequant primitives: grid tables (IQ2XXS_GRID[256],
  IQ2XS_GRID[512], IQ1S_GRID[2048], KMASK_IQ2XS; KSIGNS_IQ2XS verified equal
  to ggml) + CPU dequant for IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B) in
  `dequantize_row`. Golden tests compare 256 values/type against ggml
  `dequantize_row_iq*` (tandem libggml-base.so): all bit-exact (max diff 0.0);
  gguf tests 7; workspace tests pass (engine 8, model 1, serve 4, tokenizer 1).
- Round 52: qwen4exp extra IQ GPU GEMV: `extra_table_words()` (5666 u32:
  KSIGNS@0, KMASK@32, IQ2XXS_GRID@34, IQ2XS_GRID@546, IQ1S_GRID@1570; old
  table_words untouched) + `gemv_iq_extra.comp`/kernel (W,X,O,T; wave32/row;
  ty 0/1/2 = IQ2_XXS/IQ2_XS/IQ1_M; 8 lanes per 32-value group, 4 superblocks
  per wave). GPU test `iq_extra_gemv_matches_cpu_dequant` compares 3 rows x
  3 types (in_dim 512, 2 blocks) against CPU dequant+dot; all pass at 1e-4.
  Workspace tests pass (engine 9). q4 plan unchanged (912/912 roles, expert
  formats IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 Q4_K:3);
  single-token GPU GEMV now covers these 3 IQ types; grouped MoE/mHC/PLE/QSA/
  GDN/MTP still open.
- Round 53: qwen4exp mHC GPU pipeline: `mhc_norm` (per-stream RMSNorm with
  folded gamma; one WG per stream), `mhc_lo` (1/hc fused down+inject split,
  SiLU), `mhc_mixed` (gated mean over streams), `mhc_combine` (2*sigmoid(inject)
  scatter add) + existing `gemv_q8k0` for down [260,8192]/up [8192,256] with
  explicit pipeline barriers. GPU test at real geometry (hc=4, hidden=2048,
  rank=256; Q8_0-encoded synthetic weights, f16 scale) vs CPU `dequantize_row` +
  `mhc_mix`/`mhc_combine`: max mixed diff 3.87e-7, max residual diff 2.38e-7
  (tolerance 1e-5); workspace tests pass (engine 10). q4 plan unchanged
  (912/912 roles); mHC now done on GPU; PLE/QSA/GDN/grouped MoE/MTP remain.
- Round 54: qwen4exp PLE CPU reference: `ple_rows` (u64 n-gram hash per
  reference `qwen4exp_ple_rows_of`; n=2..ngram, wrapping multiply, XOR, per-head
  `% vocab + offset`), `ple_rows_for_tokens` (EOS-cut/missing rules; own EOS
  keeps context), `ple_layer` (BF16 key/value matvecs as f32 reference, grouped
  RMSNorm on key/query/conv with per-stream gamma, signed-sqrt dot gate, gated
  value broadcast, depthwise causal conv kern 4 dilated by ngram 3 with
  9-token/channel history updated in place, SiLU, residual add). Tests: hand
  hash cases ([2,1,4], m=[3,5,7] -> [13,23,61,71]; modulo/offset -> [3,1003,
  1,14]; u64 wrap), EOS-cut rows for tokens [5,2,7] eos 2, hand PLE layer case
  (hc=2/hidden=2/emb=2/kern=2/ngram=2; expected 1+2g+silu(1), lag-2 history
  3.0 -> 0.5*3+1=2.5). Workspace tests pass (engine 13; qwen4exp 8). q4 plan
  unchanged 912/912; PLE GPU/QSA/GDN/grouped MoE/MTP remain.
- Round 55: qwen4exp PLE GPU pipeline + real Q8_0 table gather: `ple_gate`
  (signed-sqrt dot gate), `ple_norm_gated` (gated-value grouped RMSNorm),
  `ple_conv_add` (BF16 depthwise causal conv kern4/dilation3, history shift,
  SiLU, residual add) + reused `gemv_bf16` key/value and `mhc_norm`; GPU test at
  real geometry (hc=4/hidden=2048/emb=2048/kern=4/ngram=3) vs CPU
  `dequantize_row(BF16)`+`ple_layer`: max hidden diff 2.74e-6, history diff
  6.23e-6; `ple_embedding` gathers real Q8_0 table rows (136 B/row,
  20.75 GiB shard2) and `q4 --ple-sample` hashes tokens [11751,13,198,32,13]
  -> rows in range, 16 rows -> 2048 f32 (min -0.988 max 1.086 l2 14.12).
  Workspace tests pass (engine 14, gguf 7, model 1, serve 4, tokenizer 1);
  q4 plan 912/912, 0 missing; remaining QSA/GDN/grouped MoE/MTP/engine wiring.
  Measured qwen35moe p2 baseline: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms
  (9.3 t/s); first-token 320/320 expert misses, 79% hit by pos 50.
- Round 56: qwen4exp QSA indexer scoring + block/tail selection CPU reference:
  `qsa_indexer_scores` (lightning indexer: score = (1/sqrt(idx_dim)) * sum_h
  ReLU(q_h.k); masked -> -inf) and `qsa_select_cells` (top_k/kpool pools by
  score desc/index tie; selected live pool member cells + kpool-1 tail cells;
  padded/invisible/tail sentinel n_kv; dense n_kv mask 0 for live selected
  cells else -inf). Tests: hand score case (3/sqrt2, 3/sqrt2, 1/sqrt2, masked
  -inf), selection with kpool4/top_k8 -> pools [0,2] + cells 0..3,8..14 and
  mask; padded members/tail sentinel; all-invisible pools -> pool cells
  sentinel while tail live; top_k=7 -> 1 pool. Workspace tests pass (engine 16,
  gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912, 0 missing. qwen35moe
  p2 baseline re-measured without debug env: prompt 4140.6 ms (13.0 t/s), gen
  954.5 ms (16.8 t/s, 59.7 ms/step); round-55 1718.2 ms gen had
  QWEN35MOE_CACHE_DEBUG=1 and is not the default; INF_Q35MOE_CACHE_MB 4608/5120
  clamped to 4096 (4 GiB offset cap; 87 slots/layer x 40).
- Round 57: qwen4exp QSA lightning-indexer GPU score kernel: `qsa_score.comp`
  (Q,K,MASK,O; wave32 per key; push n_heads/idx_dim/n_keys/inv_sqrt; per-head
  subgroupAdd dot, ReLU sum, mask add); test at 4 heads x 128 dims x 8 keys vs
  `qsa_indexer_scores`: max diff 1.49e-7, masked keys -inf. Workspace tests pass
  (engine 17; qwen4exp 12 = 5 GPU + 7 CPU); q4 plan 912/912, 0 missing; QSA
  scoring CPU+GPU done; top-k/selection GPU, key-pool state, sparse attention,
  GDN, grouped MoE, MTP, wiring remain.
- Round 58: qwen4exp GDN single-token CPU reference `gdn_step` (GdnWeights/
  GdnShape/GdnState): fused attn_qkv_gate [12288,2048] (qkv 8192 = q 2048/k
  2048/v 4096, z 4096), fused ssm_beta_alpha [64,2048] (beta 0..31, alpha
  32..63; beta=sigmoid, gate=softplus(alpha+dt)*a), conv1d kernel4 hist3 +
  SiLU, per-head L2 norm 128, delta state [32][128][128] (hv%groups, decay
  exp(gate), delta=(v-row.k)*beta, row+=delta*k, out=row.q/sqrt(state)),
  gated RMSNorm with SIGMOID output gate (qwen4exp difference vs Qwen3.5
  SiLU), ssm_out [2048,4096]. Hand test hidden2/groups1/rank2/state2/conv2:
  out [0.7070962,0.7070962] vs 1/sqrt2 (eps 1e-6, tol 1e-4), delta [1]/[7] =
  0.5*silu(1), conv history [0,1,0,1,1,0,0,1]. Workspace tests pass (engine 18;
  qwen4exp 13 = 5 GPU + 8 CPU); q4 plan 912/912, 0 missing; remaining QSA
  key-pool/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring.
- Round 59: qwen4exp QSA key-pool state + query/pool RoPE CPU reference:
  `rope_partial` (partial NeoX: first n_rot dims, half-pairs, theta^-2j/n_rot),
  `qsa_query_rows` (per-head RMSNorm index_q_norm [128] + RoPE at pos),
  `QsaKeyPool` (raw indexer keys per cell; completed kpool=4 blocks pooled as
  mean -> RMSNorm index_k_norm -> RoPE at first member pos; pool_cells
  member-cell layout; tail_cells padded with n_valid sentinel to kpool-1).
  Hand test idx_dim=4/kpool=2/n_rot=2/norm_k=[1,2,1,1]: block0 [2r,4r,0,0],
  block1 [-4r1 sin2, 4r1 cos2,0,0], query 2 heads at pos1
  [rq cos1, rq sin1,..], layout [0,1]/[0,1,2,3], tail [2]/[4]/[0,1,5].
  Workspace tests pass (engine 19; qwen4exp 14 = 5 GPU + 9 CPU); q4 plan
  912/912, 0 missing; remaining QSA GPU selection/sparse attention, GDN
  GPU/engine, grouped MoE, MTP, wiring.
- Round 60: qwen35moe per-layer expert-slot strides: `layer_stride[l] =
  align16(gate+up+down)` + `layer_base[l]` instead of one uniform stride sized
  by the IQ4_XS layers; `stage_experts` returns absolute byte offsets in
  `chosen`/`misses`, `fill_staging` uses the layer stride, `append_ffn` copies
  `i*stride -> byte offset` and passes byte offsets to the fused IQ kernels
  unchanged. Default 4096 MiB cache: 98 slots/layer (was 87), per-slot total
  41.38 MiB, 4055.5 MiB; 99 slots would exceed the u32 offset cap. p2
  54-token prompt: 4076.3 ms (13.2 t/s) vs 4140.6 (13.0); gen 945.7 ms
  (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8); ids exact. 5-token baseline
  8-gen prompt 884.8 ms, gen 655.4 ms (12.2 t/s), ids [11751,13,198,760,6511,
  314,9338,369]; MTP k4 8-gen ids exact, drafted 10/accepted 7 (70.0%).
  Workspace tests pass (engine 19, gguf 7, model 1, serve 4, tokenizer 1);
  q4 plan 912/912, 0 missing; dense 8-gen ids unchanged.
- Round 61: qwen4exp MoE block CPU reference `moe_step` (MoeWeights/MoeShape):
  router logits, top-k desc (index tie) + softmax, routed experts
  down(SiLU(gate.x)*(up.x)) weighted, shared expert with scalar
  sigmoid(dot(x, shexp_gate_inp)). Hand test hidden2/ff2/shexp2/2 experts,
  x=[1,0]: n_used=1 -> [0.75*silu(1),0]; n_used=2 -> w0=e^2/(e^2+1) on expert0
  -> [w0*0.5*s+0.25*s,0]. Workspace tests pass (engine 20; qwen4exp 15 =
  5 GPU + 10 CPU); q4 plan 912/912, 0 missing; all qwen4exp layer types now
  have CPU refs; remaining QSA GPU selection/sparse attention, GDN GPU/engine,
  grouped MoE GPU, MTP, wiring.
- Round 62: qwen4exp QSA full-attention step CPU reference
  `qsa_attention_step` (QsaAttnWeights/QsaAttnShape): indexer query
  (idx_q.x + RMSNorm + partial RoPE), raw indexer key pushed to QsaKeyPool
  (block mean/RMSNorm/RoPE), qsa_indexer_scores over pooled keys,
  qsa_select_cells (pool members + tail, sentinel skipped), current Q/K/V
  projections, per-head Q/K RMSNorm + partial RoPE, sigmoid gate on q second
  half, GQA over selected live cells only (k_hist/v_hist + current cell),
  wo. Hand test hidden2/1q/1kv/hd4/idx1x4/kpool2/topk2/n_rot2, x=[1,0]:
  pos0 sel [0] mask [0] out [0.5,0]; pos1 pool block selected sel [0,1,2]
  mask [0,0] out [0.5,0]. Workspace tests pass (engine 21; qwen4exp 16 =
  5 GPU + 11 CPU); q4 plan 912/912, 0 missing; all qwen4exp layer types now
  have complete CPU step refs; remaining QSA GPU attention/selection, GDN
  GPU, grouped MoE GPU, MTP, engine wiring.
- Round 63: qwen35moe verify snapshot trimming: `snapshot_verify_state`/
  `restore_verify_state` copy only conv+delta state of the 30 recurrent layers
  (header 20 B + 30*(96 KiB + 2 MiB) = 62.8 MiB) and skip the used-KV copy
  (append-only; accepted prefix replayed; stale cells beyond pos never read).
  At pos 54: 85.9 MiB -> 62.8 MiB (-27%); at pos 1024 ~130 MiB -> 62.8 MiB
  (-52%). MTP k4 8-gen ids exact (drafted 10/accepted 7, rollback exercised);
  p2 MTP k4 16-gen ids exact (14/14, 4198.5 ms prompt, 1308.1 ms gen); public
  snapshot_state/restore_state unchanged for prompt cache. Workspace tests
  pass (engine 21, gguf 7, model 1, serve 4, tokenizer 1); q4 plan 912/912,
  0 missing; dense 8-gen ids unchanged.
- Round 64: qwen4exp GDN GPU pipeline: `q4_gnorm` (sigmoid output gate copy
  of q35_gnorm) + reused `q35_conv`/`q35_delta`/`gemv_f32` (fused qkv_gate
  [qkv|z], fused beta_alpha [beta|alpha] via binding offsets, z bound at
  qkv_gate+z, ssm_out). Test hidden2/groups1/rank1/state128/conv2 vs CPU
  `gdn_step`: max out diff 1.05e-9, conv 0.00, delta 3.49e-10; workspace tests
  pass (engine 22; qwen4exp 17 = 6 GPU + 11 CPU); q4 plan 912/912, 0 missing;
  remaining QSA GPU attention/selection, GDN engine wiring (real IQ4_XS/BF16),
  grouped MoE GPU, MTP, wiring; dense 8-gen unchanged.
- Round 65: final verification/status (`docs/STRETCH_STATUS.md`): build clean;
  engine 22/gguf 7/model 1/serve 4/tokenizer 1; dense p2 16-gen baseline gen
  516.1 ms (31.0 t/s) vs MTP k15 382.3 ms (41.9 t/s) = 1.35x, 16/16 accepted,
  ids exact; qwen35moe p2 prompt 4132.8 ms (13.1 t/s), gen 918.4 ms
  (17.4 t/s, 57.4 ms/step), cache 98 slots/layer (4055.5 MiB), ids exact; MTP
  k4 8-gen ids exact (10/7 accepted); q4 plan 912/912 roles, 0 missing,
  35560 MiB, PLE sample gathered (min -0.988 max 1.086 l2 14.12); no processes
  left. Status: MTP dense done (speedup), qwen35moe MTP done (parity); qwen4exp
  substantially advanced (config/plan, BF16, IQ, mHC, PLE, QSA CPU+score GPU,
  GDN CPU+GPU step, MoE CPU) but forward engine still open; qwen35moe cache
  and verify snapshot improved; batched verify/grouped prefill open.
- Round 66: qwen35moe chunked layer-major batched prefill (read speedup).
  `MoeBatch` (16 rows) + batched attention/GDN/router/shared-expert per layer;
  routed MoE per token with `MoeRowSets` byte-offset bindings and double-buffer
  async staging (`submit_async`/`wait_fence`); parallel `fill_staging` (4
  threads when >=3 misses); HOST_CACHED staging; batch path in prefill and
  prefill_with_snapshots (chunks end at snapshot points; token fallback for
  MTP-active and 1-token; `INF_Q35MOE_BATCH=0` disables); descriptor pool
  1024/4096. p2 16-gen default ctx: prompt 2857.7/2925.7/2877.6 ms
  (18.5-18.9 t/s) vs token 3994.6/3995.3 ms (13.5 t/s) = 1.38x, -27.8% read
  latency; decode unchanged 942.5-946.3 ms/16 (16.9-17.0 t/s, 58.9-59.1
  ms/step); vs llama same window read gap -66% -> -49%, write +187%;
  long 162-token prompt 6891 ms vs 9481 ms (1.38x); ids exact for p2, short,
  MTP k4 (10/7 and 14/14); snapshot points pos16/32/48 verified; workspace
  tests pass (engine 22, gguf 7, model 1, serve 4, tokenizer 1); dense ids
  unchanged; q4 plan 912/912.
- Rebuilt `inferdna2` help / README accordingly.
- Round 67: engine flow/capability registry + `inferdna2 flow/plan`.
  `crates/inferdna2-engine/src/capabilities.rs` (module cards + feature probe
  + resolver + flow report), `lib.rs` exports, `main.rs` `flow`/`plan` command
  and help, `docs/ENGINE_FLOW.md`; new tests +2 capability schema/resolver;
  workspace pass (engine 24, gguf 7, model 1, serve 4, tokenizer 1); flow
  reports generated for qwen35moe/qwen4exp/qwen3-30B/dense; no inference
  change. Key reuse finding: `moe.rs` already has grouped
  Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS + `gemm_iq2s_n64` IQ2_S; qwen35moe needs
  IQ2_S grouped + port; qwen4exp registry lists grouped IQ1_M/IQ2_XXS/
  IQ2_XS/IQ2_S + QSA sparse attention + wiring as gaps.
- Round 68: qwen35moe host-imported expert arena + direct DMA.
  `qwen35moe.rs`: 10.35 GiB of expert tensors in VirtualAlloc'd RAM imported
  via VK_EXT_external_memory_host (120 buffers, ~5.2 s load); `stage_experts`
  now LRU-only, `append_ffn` copies gate/up/down arena->VRAM slots with GPU
  cmd_copy_buffer; staging kept for `INF_Q35MOE_ARENA=0` and automatic
  fallback; cache capped against `VK_EXT_memory_budget` with
  `INF_Q35MOE_HEADROOM_MB` (default 1024; 86 slots on busy desktop, was 98).
  A/B (86 slots, same window, GPU idle): staging prompt 2923.7 ms / gen
  968.0 ms (60.5 ms/step) vs arena 2173.9 ms (24.8 t/s) / 652.7 ms (24.5 t/s,
  40.8 ms/step) = 1.34x / 1.48x; repeat 2213.8 / 663.4. vs round 66:
  prompt 2887 -> 2214 ms (-23.3%, 1.30x), decode 59.1 -> 41.5 ms/step
  (-29.8%, 1.42x) despite 86 vs 98 slots. llama same window read 1557.6 ms /
  34.7 t/s, write 203.65 ms/tok / 4.91 t/s -> read gap -49% -> -30%, write
  +391% (5.0x). IDs exact p2, short 8-gen, MTP k4 14/14; tests engine 24,
  gguf 7, model 1, serve 4, tokenizer 1. Remaining: attention ~1.03 s,
  per-token routed FFN ~1.05 s; grouped MoE next.
- Round 70: Muse-Glimmer-1.5-30B text decoder CPU backend. `muse-glimmer`
  config (`ModelConfig.muse`: SWA 2048 3:1 pattern, post-norm eps 1e-8,
  logit_scale 0.196116138, tanh softcap 20), `llama4` pre-tokenizer +
  GPT-2 `add_bos_token`/`eot_token_id` and chat template rewrite in
  `inferdna2-tokenizer`; new `muse_cpu.rs` (`MuseCpu`, `Runner::MuseCpu`,
  Session/CLI/flow) with Q8_K + IQ3_XXS/Q4_K/Q5_K AVX2 kernels, NORM-style
  RoPE on SWA layers only (llama `LLAMA_ROPE_TYPE_NORM` for
  `LLM_ARCH_MUSE_GLIMMER`), causal GQA SWA attention, sigmoid output gate,
  SwiGLU, post norms, head scale/softcap. Prompt prefill batched layer-major
  (chunk 16, `INF_MUSE_BATCH`) + 4-token IQ3_XXS kernel sharing grid/sign
  decode; decode token-by-token; Windows 11 EcoQoS disabled via
  `SetProcessInformation(ProcessPowerThrottling, StateMask=0)` (without it
  windowless throughput collapses to ~2 cores after ~3 s; `INF_MUSE_ECOQOS=1`
  keeps default). Same-window vs llama b13413 CPU (`-ngl 0 -t 8`): short
  6-token prompt 1696 ms (3.5 t/s) vs 1838 ms; decode ~445 vs 391.5 ms/forward
  (1.14x), p2 55-token prompt 9089 ms (165 ms/tok) vs 2872 ms (52.2 ms/tok,
  3.2x slower; llama tiled GEMM) and decode ~484 vs 397.9 ms/forward (1.22x).
  Greedy ids exact (short 8-gen, p2 16-gen); chat 142-token prompt 22.7 s +
  coherent output; serve 200 same text; workspace tests engine 28 (+4 Muse),
  gguf 7, model 1, serve 4, tokenizer 1. Vision mmproj and DFlash2/spec remain
  open (flow gaps); round 69 grouped MoE stays opt-in/unverified. Full detail
  in 2.74.
- Round 71: Muse shared-decode prefill + KV snapshots. `muse_cpu.rs`
  `iq3xxs_dot_q8k_many_avx2` decodes each 64-weight block's grid/sign/scale once
  and reuses it for up to 16 tokens (vector float accumulators); p2 55-token
  prompt 9.09 s -> 7.08-7.82 s (7.0-7.8 t/s), interleaved A/B median 7.82 vs
  10.00 s for the 4-token kernel (1.28x / -22%); short 1696 -> 1384 ms; ids
  exact; `INF_MUSE_M4=1` keeps the old kernel for A/B. Full-state snapshots
  (pos + used f32 K+V prefix; 106,496 B/token -> 15.1 MiB at 142 tok, 416 MiB
  at 4096), `prefill_with_snapshots` batches segments between snapshot points,
  Runner/Session enable prefix cache for Muse, and `assistant_header_ends`
  recognizes `<|start|>assistant` for Muse chat. Serve identical prompt:
  6 cached / 0 ms prompt (first call 1584 ms); extended 13-token prompt:
  9 cached / 4 new / 873 ms; chat 3 turns: 142 new = 20.5 s prompt, turn2
  142 cached / 21 new = 3.7 s, turn3 163 cached / 24 new = 3.6 s. `flow`
  state.snapshot is now fast; remaining gaps vision + DFlash2. Workspace tests
  pass (engine 28, gguf 7, model 1, serve 4, tokenizer 1).
- Round 72: prompt-kernel experiment + feasibility probes. Microbench (19968x6656
  IQ3_XXS x 16 Q8_K, 16 threads): many kernel ~0.69-0.76 ms/token (349-387 GFLOPS)
  vs M4 ~0.97-1.24 ms/token; a tiled-style row kernel (unpack signed weights +
  biased q8, 8-token register accumulators) reached only ~0.96-1.21 ms/token and
  drifted 0.05-0.1 in full-model logits (16-token) -> rejected/removed; many
  remains default (`INF_MUSE_M4=1` A/B). Vision probe: local llama.cpp b13413
  cannot load Muse 1.5 mmproj (`unknown projector type muse-glimmer-1.5`);
  official b13565 CPU build works (ViT 47-63 s for 896x896 -> 1024 embeddings,
  correct red/blue/white answer; b13565 downloaded under tools/ref). DFlash2
  probe: local dflash GGUFs are DFlash1 for other targets; a Muse DFlash2 draft
  is published online (unsloth Q8_0 2.96 GB/Q4_K_M 1.88 GB; AtomicChat) but the
  runtime (encoder/conv/selector/KV injection) does not exist yet.
- Round 73: Muse prompt-lookup speculation. `MuseCpu::verify_drafts` feeds drafts
  as one batched causal/SWA chunk (shared-decode weights; Q5_K head per draft
  position), `Runner::MuseCpu` arm, Session allows `--spec prompt`/`auto`
  (greedy) for Muse, clamps k to ctx room, and keeps rollback logits valid for
  partial acceptance/stop; CLI help/capabilities updated (`spec_prompt` fast).
  p2 16-gen: baseline 9.18-9.69 s -> k4 5.02-5.27 s (1.8-1.9x) / k8 4.01-4.18 s
  (2.3-2.6x, one 3.44 s run = 2.6x), accepted 14/14 (k4) and 15/15 (k8); 24-gen
  13.55 -> 7.06 (k4) / 5.93 s (k8); ids exact max-new 1..24, stop-id 92637,
  short no-match (0 drafts), non-greedy fallback; serve repeated p2 13.9 -> 4.0 s
  (prompt 0 ms cached, gen 4.0 s vs baseline 8.8 s). `--spec draft|mtp|auto
  --draft` rejected for Muse. Workspace tests pass (engine 28 + 1 ignored
  microbench, gguf 7, model 1, serve 4, tokenizer 1); reports:
  `round72_vision_probe.md`, `round72_spec_probe.md`.
- Round 74: batched Q5_K LM head for Muse verify. `q5k_dot_q8k_many_avx2`
  (m multiple of 4, <=16): per 176-byte Q5_K block decode d/dmin/scales/qh/qs
  once, process groups of 4 tokens with named int accumulators, min/bsums term
  per token; `q5k_dot_many` wrapper; `gemm_q5k_batch` parallel over 202048 rows
  with padded rows; `forward_chunk_opts(all_logits)` for m>=2 does RMSNorm +
  Q8_K per position, one Q5_K head pass (`gemm_q5k_batch`, pad to multiple of 4),
  applies logit_scale/tanh softcap, pushes rows; m==1 keeps `head_from_x`.
  Unit test `q5k_many_matches_single` (4/8 tokens vs per-row single). Loaded
  window: baseline p2 16-gen 9.99-10.02 s; k4 4.84-4.92 s (14/14), k8 3.73-3.80 s
  (15/15, 2.63-2.69x); verify(k8) 1.72 -> 1.54 s; ids exact; k=1/2/3
  (pad-to-4 path) p2 8-gen exact; serve p2 completion first 14.48 s (prompt
  10.82 + gen 3.58), second 3.71 s (55 cached/0 ms prompt, gen 3.65 s). Tests:
  workspace pass, engine 29 + 1 ignored microbench, gguf 7, model 1, serve 4,
  tokenizer 1. Flow unchanged (11 fast + vision/dflash2 gaps).
- Round 75: Muse vision CPU path + DFlash2 asset. `muse_vision.rs` (new): PNG
  (png 0.18) / JPEG (jpeg-decoder 0.3) decode, smart_resize (28px merged
  units, max 1024), Lanczos3 antialias stretch resize, mean/std normalize,
  patch conv w0+w1 folded (`v.patch_embd.weight(.1)` [14,14,3,1536]), pos table
  32x32 (llama border-clamp bilinear; base h*32+w), LN pre, 32x32-patch window
  order, 50 layers QKV+2D NORM RoPE (0..47 w+1, 48..95 h+1) + window/full
  non-causal attention + O + GELU-erf FFN, unpermute, LN post, pixel-shuffle
  2x2 -> 6144, adapter mm0/1/2 -> 6656; `matrixmultiply::sgemm` f32 GEMMs
  across MusePool; `MuseCpu::image_ranges` + `Runner::set_image_embeddings`;
  CLI run/chat `--mmproj/--image/--image-max-tokens` + `<|patch|>` -> image_start
  + 1024 image positions (raw projected rows; weightless RMSNorm in text
  embedding path) + image_end; ChatMessage.images content-parts template render
  (+ `.get('type','')`/`.get('text','')` rewrite). Encode 896x896: 1024
  embeddings in 37-48 s (16 threads); 64x64 -> 84x84 (9 emb) 3.9-7.5 s.
  Validation vs b13565 encode dumps (`r75_vision_ref_facts.md`): after_posemb
  36 corners max 5e-5, pre_ln 4.7e-5, encoder_out 4.9e-4, after_inv_perm 4.4e-4,
  projected max 0.0113 (at 10.59; ~0.1%), sums projected 25422.15 vs 25426.59
  (0.017%); layer_out-49 sum 641.84M vs 641.83M. End-to-end `run --image
  r72_vision_test.png --prompt "What are the main colors..." --max-new 16
  --temp 0`: generated text exactly matches b13565 reference ` to=self<|message|>
  We need to answer: What are the main colors in this image` (ids [328,19669,
  200023,2991,1657,328,3168,38,2473,583,290,3081,14476,310,544,3371]); prompt
  1182 vs reference 1193 tokens (no Current date line: tokenizer lacks
  strftime_now; ~11 tokens); text prefill 322 s under GW2 load. DFlash2 asset
  downloaded to S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf (1.755 GiB,
  sha256 06617fd2...e4be9) + `r75_dflash_asset.md`; runtime open. Tests: engine
  32 passed + 2 ignored (microbench, synthetic encode), gguf 7, model 1, serve
  4, tokenizer 1. Flow: 11 fast + vision partial + dflash2 missing.
- Round 76: Muse vision completion (serve + non-square + date). `strftime_now`
  minimal strftime helper in tokenizer (Windows GetLocalTime local `%Y-%m-%d`,
  Unix UTC fallback; `%H %M %S %y %%`; unknown passthrough) so Muse template
  renders `Current date: YYYY-MM-DD` (text chat `Hello` 142 -> 153 tokens; wide
  prompt 681 = 169 base + 512 image, reference-matching). `expand_image_
  placeholders` + `decode_image_bytes` moved to engine `muse_vision` (CLI uses
  them; unit tests for positions/errors + llama smart_resize table cases
  1024x768/300x200/640x480/200x100/1500x500/1000x1000). Serve: `ServerOpts.
  mmproj`/`image_max_tokens`, `--mmproj/--image-max-tokens` serve flags; worker
  jobs carry `image_ranges` (`set_image_embeddings` before generate); chat
  parsing accepts OpenAI content parts (`text`/`input_text` + `image_url`/
  `input_image`), decodes data: base64 / file:// / local path (HTTP fetch
  rejected 400), encodes via shared `Arc<MuseVision>`, caches by URL hash
  (8 entries; multi-turn complete, add user follow-up), expands `<|patch|>` and
  installs ranges. `--mmproj` required for image input (clear 400 otherwise).
  Validation: 896x448 wide (r72_vision_test_wide.png) encode 22.9 s (512 emb;
  b13565 21.9 s) vs b13565 8-gen output both ` to=self<|message|>We need to
  answer:` (ids [328,19669,200023,2991,1657,328,3168,38]); prompt 681 tok;
  prefill 145.8 s (GW2-loaded, 4.7 t/s), gen 8 5.06 s. 64x64 serve: first 41.0 s
  (vision 4.0 s, prompt 170 tok, 8 gen, ` to=self<|message|>Describe this image
  in one`), repeat 4.8 s (image cache hit, 170 cached), follow-up 11.4 s (197
  prompt, 170 cached, cache hit), HTTP URL 400, plain text 200 (155 prompt, 128
  cached); no-mmproj image request 400 `requires serve --mmproj`. Correction:
  non-square n_out is 512 (not 128; reference `nout` column off 4x;
  `r75_vision_ref_facts.md` annotated). Tests: engine 33 + 2 ignored, gguf 7,
  model 1, serve 6, tokenizer 2; flow 12 fast + dflash2 missing.
- Round 77: Muse DFlash2 draft runtime + Session `--spec draft` (greedy).
  `muse_dflash.rs` (new): `dflash` GGUF loader (validates 5 layers/6656/19968/
  32-8x128/block16/conv2-g16/selector256-16/SWA2048/rope 500k/eps 1e-5/
  target_layers [2,14,26,38,50]/mask token), Q4_K + BF16 -> f32 weight
  dequant (~11 GiB, load 2.6-3.0 s); target taps captured in `MuseCpu`
  (channel 2,14,26,38,50 at layer input; `take_taps`), `token_embd_rows_raw`,
  `raw_head_rows` (Q5_K head, no transforms), `verify_anchor_drafts`;
  `encode_inject` (fc 33280->6656 -> enc RMSNorm -> per-layer wk/wv -> K
  per-head RMSNorm + NeoX RoPE 500k at target pos -> SWA ring 2048);
  `draft_block` (raw target embd anchor+MASK -> 5 layers LN1, dynamic conv
  in, Q/K/V, Q/K norm, NeoX RoPE, non-causal GQA 32/8 SWA attention, Wo,
  conv out, residual, LN2, conv in, SwiGLU, down, conv out, residual ->
  output_norm -> raw Q5_K logits -> top-16 candidates -> selector gate
  `selector_hidden*h`, predecessor/successor rank-256 dot, greedy walk
  S=U+<A(a)*g,B(b)>). `matrixmultiply::sgemm` output-row split across
  MusePool. Session: loads `--draft` arch dflash as `MuseDraft` (rejects
  dflash for non-Muse / non-dflash for Muse), `--spec draft|auto` greedy;
  DFlash step anchors `argmax(logits)`, drafts k<=min(spec_k,15,remaining-2,
  ctx_room-1), target verifies `[anchor]+drafts` (<=16) with all logits,
  accepts prefix, emits anchor+drafts+next, rolls back to base+1+keep, injects
  verify taps for anchor+kept drafts and decode tap for next; snapshots/prefix
  reuse disabled under DFlash; non-greedy falls back baseline; k fixed at
  `spec_k` (no adaptive). CLI help/backend banner updated; capabilities
  `schedule.spec` -> Fast; flow **13 fast + gaps none** ("fast path complete
  for this architecture"). Tests: engine 37 + 3 ignored (microbench, vision
  synthetic, dflash smoke), gguf 7, model 1, serve 6, tokenizer 2.
  Validation: b13565 server reference `--spec-type draft-dflash2 -md
  dflash-Muse...Q4_K_M --spec-draft-n-max 15`: p2 16-gen predicted 2056 ms,
  drafts 14 accepted 14; baseline server 6503 ms. Ours p2: ids exact
  [589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,
  11324,290], drafted 14 accepted 14, gen 9513 -> 3341 ms (2.85x), draft block
  756 ms (FFN 542/attn 103), prompt 10.95 vs 9.86 s; n8 exact 2.30 s (6/6);
  n20 exact [...56037,51407,341,290], 16/16 accepted, gen 12.12 -> 5.85 s
  (2.07x); stop-id 92637 -> emits [589,7202,27756] `The quick brown`; ctx61
  n6 exact 4/4; 64x64 image+DFlash ids exact [328,19669,200023,2991], 2/2
  accepted; non-greedy fallback matches baseline text/time; `--spec auto
  --draft` selects DFlash. Short 6-tok 8-gen exact ids [13796,26,589,7963,
  323,26049,373,30827] ` Paris. The capital of Italy is Rome`; gen 5.96 s vs
  baseline 4.39 s (drafted 9 accepted 2; reference DFlash also slower 5.42 vs
  2.97 s; b13565 *baseline* server short gave France/Paris unlike
  b13413/inferdna2/DFlash reference - noted).
- Round 78: Muse prompt prefill tiled IQ3_XXS×Q8_K GEMM + parallel elementwise
  + post-hoc snapshots + batch 64. `muse_cpu.rs`: tiled GEMM
  (`iq3xxs_unpack_block_tile`: 8×32-value subblocks, AVX2 grid LUT + sign
  mask -> signed weight bytes `[-62,62]`, scales `2*ls+1`, corr
  `128*Σ scale_s*Σ w`; `gemm_iq3xxs_tiled_avx2`: rows split across pool, row
  tile R=16, token group 8, prebiased activation `q1b=q8^0x80`, per K block
  `maddubs(q1,w)` + `madd(scale)` -> 8-lane int sums -> `hsum - corr` ->
  `(d*0.25)*sum*src1.d` accumulated f32; `INF_MUSE_TILED=0` keeps old many
  kernel). `gemm_iq3xxs_batch` dispatches tiled for nt>=4, fallback fixed for
  arbitrary nt (groups of 16); `gemm_q5k_batch` groups arbitrary nt too.
  `par_ranges` helper parallelizes pre/post RMSNorm, attention+gate (local
  per-job `scores`), SiLU; `scores` main-thread loop removed. Snapshots:
  `prefill_with_snapshots` now prefills in `prefill_batch()` chunks (default
  64, clamp 1..128, env `INF_MUSE_BATCH`) and captures requested snapshots
  post-hoc via `snapshot_state_at(pos)` from final KV prefix (causal KV rows
  `<p` never change); no per-16-boundary chunking. `INF_MUSE_PROF` chunk
  phase timers (`emb/qkv/attn/wo/ffn/other`), `INF_MUSE_TRACE` per-layer
  probes. **Robustness fix:** `INF_MUSE_BATCH>16` with snapshots disabled
  panicked in old fallback `refs[16]` OOB; worker panic stopped `done` send
  and deadlocked main forever — fallback groups tokens safely; `MusePool`
  wraps jobs in `catch_unwind`, records message, re-raises on caller after
  all jobs; test `muse_pool_panic_is_reported_not_deadlock`. Tests: fast
  `iq3xxs_tiled_matches_scalar` (rows 19, in 512, m 1..19 vs scalar <=3e-4),
  ignored `muse_snapshot_and_batch_smoke` (chunked post-hoc logits vs full
  <=2e-5; restore suffix <=2e-5; single-token post-hoc snapshot byte-equal
  to direct snapshot, restore+continue <=1e-6). Microbench (t=16, m55,
  loaded): 19968×6656 tiled 18.25 ms (801 GFLOPS) vs many 28.29 (517);
  6656×19968 tiled 17.07 (856) vs 31.02 (471); 4096×6656 4.30 vs 6.05;
  6656×4096 4.88 vs 5.82; m16/m8 ~equal. Prompt p2 loaded: **4.73-5.18 s**
  (profile: qkv .78, attn .05, wo .59, ffn 3.45, other .05) vs b13565 llama
  **4.06-4.20 s** same window = **1.20x** (was 7.1-7.8 quiet / 10-11.5
  loaded); DFlash p2 n16 k14: prompt 5.12 s, gen **2.41 s** (14/14), wall
  11.5 vs base 12.4 (gen 6.43 s, 2.67x); prompt-lookup k8 gen 2.43 s
  (15/15); short DFlash 5.12 s (2/9), base 3.11 s; image64 base/DFlash ids
  `[328,19669,200023,51212]` (old many 4th token 2991; tiled near-tie flip;
  base==DFlash; image prefill 15.2 s, DFlash image wall 30.7 s, 2/2).
  Parity: tiled vs llama text exact on 4/5 varied prompts (short b13565
  anomaly; tiled Italy/Rome matches DFlash/b13413); tiled vs many identical
  ids on 4/5, on `primes` tiled matches b13565 (`...589,3321,7186`), many
  doesn't (`...1102,954,1660`); same-prompt logits tiled-vs-many differ up to
  0.53 from 1e-7 GEMM rounding amplified over 52 layers (deterministic;
  `INF_MUSE_TILED=0` restores old numerics). Workspace tests: engine 39 + 4
  ignored (microbench, vision synthetic, dflash smoke, snapshot smoke),
  gguf 7, model 1, serve 6, tokenizer 2; flow 13 fast, gaps none.
- Round 79: prompt parity. `muse_cpu.rs`: `quantize_q8k_into` +
  `quantize_q8k_rows` (parallel per-token Q8_K quantization via `par_ranges`;
  used for xq_norm/xq_attn/xq_ffn/xq_act in chunk prefill; fast test
  `quantize_q8k_rows_matches_single` m=9); tiled epilogue replaced 8 per-token
  `hsum_i32` + scalar `set_epi32` with a **hadd tree** (`hadd(acc0,acc1)`...
  -> `permute2x128` lo/hi -> add -> sub corr -> cvt/mul/FMA) for full
  8-token groups. Microbench m55 t16: 19968×6656 **16.29 ms / 897.7 GFLOPS**
  (was 18.25/801; +12%); 6656×19968 **15.89 ms / 920.1 GFLOPS** (was
  17.07/856; +7.4%); ffn GEMM expected ~2.52 s/prompt. Quiet-window p2
  profile: `total 4031-4117 ms: emb 1.7, qkv 657-666, attn 39-40, wo 328-354,
  ffn 2877-3032, other 49`; prompt **3.91-4.12 s** vs same-window b13565
  llama **4.06-4.07 s** = **~1.00x** (round 78 1.20x). p2 base 16-gen:
  prompt 4.15 s, gen 6.39 s, wall 11.7 s, ids exact; DFlash k14: prompt
  4.33 s, gen 2.49 s, 14/14, wall 10.8 s, ids exact; prompt-lookup k8:
  prompt 4.06 s, gen 2.40 s, 15/15, ids exact; short base: prompt 1.27 s,
  gen 3.06 s, ids exact. **Serve regression** (`r79_serve_regression.py`):
  `/v1/completions` same prompt first 4.13 s -> repeat 2.95 s
  (`cached_tokens: 6`), same text; `/v1/chat/completions` "Hello" 153-tok
  prompt first 13.47 s -> repeat 3.09 s (`cached_tokens: 153`) -> follow-up
  178 prompt / 153 cached 5.07 s; snapshot post-hoc capture + prefix reuse
  work in serve. Tests: engine **40 + 4 ignored** (new
  `quantize_q8k_rows_matches_single`), gguf 7, model 1, serve 6, tokenizer 2;
  flow 13 fast, gaps none. Known residual: tiled-vs-many logit drift (round
  78); ffn ~0.4 s above microbench GEMM sum (silu/quantize/norm/page faults);
  same-window current llama reference is b13565 at 4.06 s (earlier quiet
  b13413 2.87 s was a different window/binary, not re-measured).
- Round 80: quiet-window parity confirmed + serve spec/image robustness.
  Morning after 7.5 h idle: first p2 prompt run **cold 24.6 s** (weights
  re-read from disk/page cache; profile ffn 18.3 s, qkv 2.9 s), warm runs
  4.18-4.24 s; 6-run steady median **4108.9 ms** (4035-4281) vs same-window
  b13565 llama 4-run median **4087.0 ms** (4077-4091) = **1.005x**. Fine
  timers `INF_MUSE_PROF2` (added): qproj 555-667 ms includes Q4_K K/V;
  wo wgemm 309-350; ffn fgu 2003-2431, fdown 923-1187 (sustained clock
  ~19-20 ms/GEMM call vs 16.29/15.89 microbench bursts), silu 23-31,
  fquant 11, fqact 32-38, norms 4-6, qpost 20. **Q4_K×Q8_K AVX2** kernel
  (`q4k_dot_q8k_avx2`, scalar fallback, `gemm_q4k_q8k_batch`, test
  `q4k_q8k_dot_avx2_matches_scalar` <=2e-5 vs scalar / <=2% vs f32):
  opt-in `INF_MUSE_Q4K_Q8K=1` only; it saves ~50-80 ms qproj but flips
  `primes` token 9 to old-many ids (`...1102,954,1660`) vs llama
  (`...589,3321,7186`), so default keeps f32 activation parity. Serve
  `--spec` verified (already accepted via model flags; help updated):
  DFlash2 p2 first 6.43 s / repeat 6.08 s (`cached_tokens: 0`, reuse disabled
  while drafting; text ` The quick brown fox...` exact), short 5.39 s
  (` Paris. The capital of Italy is Rome`); prompt-lookup p2 first 6.73 s /
  repeat **2.40 s** (`cached_tokens: 55`, exact). Serve image+snapshot
  regression (`r80_serve_image.py`, 64x64): first 26.72 s prompt 170 ->
  repeat 3.08 s cached 170 -> follow-up 5.16 s prompt 197/cached 170;
  outputs identical to round 76; plain text with mmproj 2.56 s prompt
  155/cached 128. Ignored `dflash_long_ring_smoke`: base=2049 > 2048 SWA
  ring wrap; encode+inject 2049 synthetic taps 6.36 s, draft block 0.86 s,
  deterministic drafts `[2599,19925,3224,195043]`; draft load 2.28 s.
  Tests: engine **41 + 5 ignored** (added `q4k_q8k_dot_avx2_matches_scalar`,
  `dflash_long_ring_smoke`), gguf 7, model 1, serve 6, tokenizer 2; flow 13
  fast, gaps none. Residual: semantic long-context oracle (only ring smoke),
  DFlash prefix reuse while drafting, pool panic as Session Err, further
  fusion polish (<0.1 s each).
- Round 81: Muse beats llama on prompt; qwen35moe grouped prefill beats llama;
  Qwen4 assessed; Reddit/archive survey; first GitHub push. Muse tiled Q8_K
  activation layout changed from token-major (`q1b[t][kdim]`, 6656-byte stride
  between tokens of one K-block) to block-major (`q1b[b][t][256]`): per-block
  token slice contiguous (14 KiB for nt=55), bit-identical arithmetic, tests
  green. p2 55-token prompt 4 runs **3437/3401/3381/3411 ms** (R=12) and
  **3421/3414/3428/3370 ms** (R=16) -> **3.42 s** vs same-window b13565 llama
  3 runs 4090.4/4093.4/4090.5 -> **1.19× faster** (round 80 was 1.005×
  slower); short prompt 1.18 s vs llama 1.69-1.70 s (**1.44×**); p2 base
  16-gen gen 6877 ms (429.8 ms/step), DFlash k14 prompt 3679 ms/gen
  **2032 ms** (14/14), prompt-lookup k8 prompt 3541 ms/gen 2349 ms (15/15),
  all ids exact; greedy parity 4/5 vs b13565 unchanged (primes exact; short
  known anomaly). `INF_MUSE_TILE_R` (default 16; 8/12/16/20/24/32 tuned).
  qwen35moe `moe_group_down_iq.comp` ty=2 was decoding IQ3_XXS with the
  IQ3_S layout (`qh/sc/signs` at 66/106/74, tab+288) -> wrong from token 0;
  fixed to IQ3_XXS (d + qs64 + 4-byte aux/sub: 28-bit 7-bit signs index +
  4-bit scale; grid tab+32, signs table tab). Grouped path now exact on short
  `[11751,13,198,760,6511,314,9338,369]`, p2 16-gen, MTP k4 n16; default on,
  `INF_Q35MOE_GROUP=0` disables. p2 prompt **1968 ms** (27.4 t/s; profile
  chunks 681/466/447/224, ffn 389/175/153/60) vs llama b13413 same-window
  2067-2071 ms (26.1 t/s) = **1.05× faster prompt**; gen 658 ms vs
  2633 ms = **4.0×**; total ~2.63 vs 4.71 s = 1.79×. Qwen3-30B-A3B IQ3_XXS
  p2 prompt 734-738 ms vs llama 4102-4106 ms (**5.6×**), 8-gen 227-232 ms
  (28-29 ms/step) vs llama 1045-1073 ms (149-153 ms/step) (**5.2×**).
  Qwen4: `flow` shows no forward engine; llama b13413 supports qwen4exp but
  local r69 run was 0.45 tok/s; `docs/QWEN4_BRINGUP_PLAN.md` records scout
  findings and a 4-7 round plan. Reddit: direct 403; Wayback snapshots
  Dec 1/5/7 2026 + 5 threads in `tools/ref/r81_reddit_scout.md` (Qwen4
  GSQ-RCO IQ3_XXS 99.6% / 14.03 GB GPU + 21.76 GB n-gram RAM; llama.cpp
  #33626; MTP 1.1-1.3×; Vulkan R9700; Qwen open-source commitment; no Muse
  mentions). GitHub: `https://github.com/number782/inferdna2` initial commit
  `f70ebe6` (588 files, 4.2 MB; SHA-256 repo; author number782 noreply; no
  usernames/emails/tokens; models/target/tools binaries/logs ignored;
  `tools/ref/*.md` + `*.py` tracked). Tests: engine 41 + 5 ignored, gguf 7,
  model 1, serve 6, tokenizer 2; flow Muse 13 fast gaps none.

- Round 82: Qwen4 bring-up foundations. `Qwen4Config` gained `rope_dim` (64),
  `rope_sections` ([11,11,10,0]) and `kpool` (4, derived from
  `attention.compress_ratios`); model metadata test extended. `mhc_head_mix`
  CPU reference added (`output_hc_norm` 8192 / `output_hc_down` [256,8192] /
  `output_hc_up` [8192,256], no inject, 1/hc scale, mean over streams) and
  tested equal to `mhc_mix` with zero injected rows. Extra-IQ dispatch
  foundations: `iq_extra_ty_code` (IQ2_XXS 0, IQ2_XS 1, IQ1_M 2),
  `extra_iq_table_bytes` (5666 u32 = 22,664 B), `dispatch_gemv_extra` (W/X/O/T
  set) plus size/code test. Qwen4 llama reference captured: b13413
  llama-server `-c 512 -t 8 -ngl 99 --no-warmup`; load 49.3 s; prompt
  6277 ms/5 (1255 ms/tok, 0.80 t/s); eval 984 ms/8 (140.6 ms/tok, 7.11 t/s);
  output ` Paris. The capital of France is not`; ids
  `[11751,13,561,6511,314,9338,369,524]`, per-token logprobs in
  `docs/QWEN4_ORACLE.md`; blk.40 MTP ignored. No forward engine yet; next is
  Qwen4Engine weight loading + per-token forward. Tests: engine 43 passed +
  5 ignored (new `mhc_head_mix_matches_mix_without_inject`,
  `extra_iq_dispatch_table_size_and_codes`), model 1; workspace exit 0.

- Round 83: Qwen4 CPU forward + CLI bring-up. New `crates/inferdna2-engine/
  src/qwen4_cpu.rs` (~700 lines): `Qwen4Cpu` loads the 2-shard GGUF via
  `GgufSet`, dequantizes dense weights to f32 (4,948 MiB in 2.4 s), keeps
  expert tensors mmap-backed and dequantizes only selected experts per token
  (all 13 quant formats via `dequantize_row`), and steps one token through
  embed -> PLE (layer 1) -> mHC attn mix -> GDN (30 layers) or QSA (10
  layers, `qsa_attention_step_hist` now returns post-norm/RoPE K + raw V for
  history) -> combine -> mHC ffn mix -> MoE (router top-8 + shared) ->
  combine -> `mhc_head_mix` -> `output.weight` Q6_K logits. CLI `run` branches
  on `qwen4exp` before `Session::open` and runs greedy via `Qwen4Cpu`
  (temperature > 0 rejected; stop ids / `--dump-logits` / `--token-ids`
  supported). Oracle: prompt `The capital of France is` ids
  `[760,6511,314,9338,369]` -> got `[11751,13,561,6511,314,9338,369,11751]`
  vs llama `[11751,13,561,6511,314,9338,369,524]`; first 7 exact; step 8
  top-2 near-tie (ours 11751 -0.980, 524 -1.109; llama 524 -0.749, 11751
  -1.549). First-token top5: ours 11751/31586/1259/3750/7201 vs llama
  11751/31586/1259/3750/7172. Timing: 5-token prompt 28.0 s, 8 gen 39.0 s
  (4.87 s/step), load 2.4 s; CLI wall 70.3 s. llama b13413 `-t 16`:
  prompt 1956.5 ms/5 (391 ms/tok), decode 989.4 ms/8 (141 ms/tok); `-t 8`:
  prompt 6277 ms/5 (1255 ms/tok), decode 984 ms/8; f32 KV run gives identical
  ids/logprobs. Not faster than llama yet (CPU f32 reference; GPU engine is
  the speed path). Ignored test `qwen4_cpu_oracle_matches_llama` passes with
  steps 1..7 exact + step8 top-2 acceptance (75.3 s). Tests: engine 43 + 6
  ignored (new ignored oracle test), gguf 7, model 1, serve 6, tokenizer 2;
  workspace exit 0.

- Round 84: Qwen4 CPU forward parallelization (bit-identical). `qwen4exp.rs`:
  `matvec_rows` now calls `matvec_rows_par` (row chunks over `std::thread::scope`,
  large matrices >=2M MAC; per-row accumulation unchanged) + `qwen4_threads()`
  (`INF_QWEN4_THREADS`, default available logical CPUs clamped 1..16).
  `qwen4_cpu.rs`: parallel `mhc_mix_par`/`mhc_head_mix_par` (same per-row
  order), parallel head `out_w` matvec, routed MoE experts fanned out over 8
  scoped threads (each dequantizes its expert on demand; accumulation back in
  slot order), stage timers under `INF_QWEN4_CPU_TRACE`. CLI oracle run wall
  70.3 -> 43.5 s; prompt 28.0 -> 16.45 s (3.29 s/tok); gen 39.0 -> 23.76 s
  (2.97 s/step); `--dump-logits` identical (`11751 17.591288`, ...); ids
  identical `[11751,13,561,6511,314,9338,369,11751]`. 16-thread stage
  profile: attn 0.68 s, ffn_mix+head 0.30 s, MoE 2.41 s (vs 1 thread 3.89 s
  step: attn 1.01, ffn 0.45, moe 2.41) -> MoE is dequant/memory bound with
  only 8 expert workers. Ignored oracle test 46.0 s (was 75.3). Still 8x/21x
  slower than llama `-t 16` (391/141 ms); GPU Qwen4Engine next.

- Round 85: Qwen4 GPU offload for MoE + head. New `qwen4_gpu.rs`:
  `Qwen4Gpu` opens Vulkan/FwdKernels, uploads Q6_K `output.weight` (397.9
  MiB) + 40 shared experts (Q8_0, 127.5 MiB), copies all 120 expert tensors
  into VirtualAlloc'd host RAM imported via VK_EXT_external_memory_host
  (11.28 GiB, ready 5.8 s), and allocates a 10.3 MiB device scratch + shared
  X/O mapped buffers + per-buffer descriptor sets for gemv_iq/q4k(r4)/q5k/
  q6k/q8k0/bf16/gemv_iq_extra. `Qwen4Cpu` gets `gpu: Option<Qwen4Gpu>`
  (`INF_QWEN4_GPU=1` opt-in; `open_gpu` forces/fails; `moe_layer` routes
  routed+shared experts to GPU when present; `step` routes lm_head to GPU).
  Experts: copy selected 8 to scratch slots 0..7 (fixed: slot k, not expert
  id ex), then per expert gate/up GEMV (dispatch_gemv / dispatch_gemv_extra
  for IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV, host accumulate; shared
  expert 3 GEMVs + host sigmoid gate.
  Oracle: CLI with `INF_QWEN4_GPU=1`, prompt ids [760,6511,314,9338,369] ->
  ids [11751,13,561,6511,314,9338,369,11751] unchanged (7/8 exact, 8th
  top-2 near-tie); logits 11751 17.591293 / 31586 16.203793 / 1259
  16.121710 / 3750 15.904124 / 7201 15.318508 (CPU: ...288/.773/.675/.111/
  .502). Timing: prompt 5661 ms/5 (1.13 s/tok), gen 7476 ms/8 (0.93 s/step),
  load 2.5 s CPU + 5.8 s GPU. Stage profile (no GPU trace): pos0 1.39 s
  (attn 1.02, ffn 0.18, moe 0.17), pos1-4 ~1.04 s (attn 0.72-0.76, ffn
  0.14-0.15, moe 0.15). So GPU MoE 2.41 -> 0.15 s/token, ffn+head 0.45 ->
  0.15; CPU attn 0.72 s now dominates. Still ~6.6x slower than llama -t 16
  (141 ms/tok decode, 391 ms/tok prompt). Initial run stalled >10 min because
  scratch dst/base used expert id `ex` (up to 255) instead of slot k -> OOB
  scratch; fixed to slot k. Ignored GPU oracle test 24.1 s passes; workspace
  green: engine 43 + 7 ignored (new ignored GPU oracle), gguf 7, model 1,
  serve 6, tokenizer 2.

- Round 86: Qwen4 dense GPU + batched GEMVs + VRAM expert cache -> faster than llama b13413.
  - `qwen4exp.rs`: split `gdn_step` -> `gdn_pre` (host math after qkv/beta
    projections) and `qsa_attention_step_hist` -> `qsa_attention_pre` (host
    math after idx_q/idx_k/wq/wk/wv projections, returns attn/k_n/vraw);
    CPU refs call the same pre functions (bit-identical).
  - `qwen4_gpu.rs`: resident dense buffer 1,173 MiB (mHC down/up x4/layer;
    GDN qkv/beta/out for 30 layers; QSA idx_q/idx_k/wq/wk/wv/wo for 10
    layers; head down/up) with MatRefs for all types (Q4_K/Q5_K/Q6_K/Q8_0/
    BF16/IQ4_XS). Batch machinery: X slots 9x8192 f32, O slots 20x12288 f32,
    cached descriptor sets keyed (W buffer, kernel, x_slot, o_slot),
    `put_x`, `run_jobs` (one cmd/submit for many GEMVs), `dense_batch`.
    MoE: 18 gate/up GEMVs (16 experts + 2 shared) in one submit, host SiLU,
    9 down GEMVs (8 experts + shared) in one submit. Expert cache: 32 slots/
    layer in VRAM (1,444 MiB, LRU), misses DMA arena->cache; measured reuse
    on the 5-token prompt at 16 slots: 44/320 (t1 vs t0), 138/320, 152/320,
    142/320 (later tokens) -> 32 slots used. Default GPU on (`open` auto,
    `INF_QWEN4_GPU=0` disables; `open_cpu`/`open_gpu`; CLI line updated).
  - Oracle: default CLI (no env) prompt -> `[11751,13,561,6511,314,9338,369,
    11751]` (7/8 exact, 8th top-2 near-tie); top5 logits 17.591297/16.203793/
    16.121712/15.904122/15.318514. Runs: prompt 847.4/894.4 ms (5 tok);
    gen 984.3/996.8 ms (8 tok) = 123.0/124.6 ms/step; ready 7.9 s GPU.
    llama b13413 `-t 16` prompt 1956.5 ms/5 (391.3 ms/tok, 2.56 t/s), decode
    141.35 ms/tok (7.07 t/s), total 2946 ms/13; `-t 8` prompt 1255.4 ms/tok.
  - Tests: CPU oracle 46.5 s pass; GPU oracle 14.2 s pass; workspace engine
    43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2.

- Round 87: Qwen4 wired through Runner/Session/CLI (`run`, `bench`, `serve`,
  `chat`).
  - `qwen4_cpu.rs`: `last_logits`, `max_ctx` (+ `set_max_ctx`/`max_ctx`),
    `prefill`, `decode_token`, `logits`, `pos`, `set_pos` (only position 0 /
    reset; stateful GDN/QSA has no rollback); `step` stores `last_logits`.
  - `qwen4exp` config/Runner: `Runner::Qwen4(Qwen4Cpu)` in engine
    `runner.rs` + arms (config, kv F16, max_ctx, chunk 1, prefill,
    decode_token, logits, reset, pos, set_pos; spec verify errors; no
    snapshot/calibration/profile).
  - `session.rs`: `Session::open` probes `ModelConfig::from_gguf`; on arch
    `qwen4exp` calls `open_qwen4(tok,cfg)` before creating the shared Vulkan
    context. `open_qwen4`: rejects `--spec prompt|draft|mtp` (auto -> off),
    ctx default 16384 clamped to native, `Qwen4Cpu::open(model)` (split-GGUF
    aware), sets max ctx, builds Session with `Runner::Qwen4`; `generate`
    forces `reuse=0` for `Runner::Qwen4` (full prompt replay; no prefix reuse).
  - CLI: removed early `run_qwen4_cpu` branch + helper; `run` now uses
    Session (sampling/stop/`--dump-logits`/`--prompt-ids`); `bench`, `serve`,
    `chat` all use Session.
  - tokenizer: strip `{%- generation -%}` / `{%- endgeneration -%}` tags;
    qwen4 chat template hits unsupported minijinja methods (`message.get`,
    `map.get`) -> fall back to built-in Qwen3 ChatML formatter (logged).
  - Evidence: run oracle ids unchanged `[11751,13,561,6511,314,9338,369,
    11751]`; prompt 643.6 ms (7.8 t/s), gen 1000.2 ms/8 = 125.0 ms/step
    (8.0 t/s). Bench: prefill 863.3/717.4 ms (5.8/7.0 t/s), gen 123.2/120.9
    ms/tok (8.11/8.27 t/s), overall 6.3/8.19 t/s. Serve: completion 5 prompt
    (869 ms) + 8 gen (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital
    of France is Paris`; `/health` ok; logprobs null (server doesn't
    implement). Chat: 18 prompt tok 2788 ms + 4 gen 434 ms (9.2 t/s), output
    `The capital of France`, template fallback logged.
  - Same-window llama b13413 `-t 16` (port 8100, -c512): prompt 2291.8 ms/5
    = 458.4 ms/tok (2.18 t/s), decode 1123.9 ms/8 = 160.56 ms/tok (6.23
    t/s), wall 3.474 s; ids `[...524]`. Speedups: prompt 2.65-3.2x, decode
    1.30-1.33x, total 1.85-2.08x.
  - Tests: workspace exit 0 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2); CPU oracle 46.63 s; GPU oracle 14.11 s; no leftover
    processes.

- Round 88: Qwen4 GDN + mHC GPU pipelines, PLE parallel, 64-slot cache;
  baseline correction (llama CPU-only).
  - `qwen4_gpu.rs`: mHC read pipeline (`mhc_norm` -> down GEMV -> `mhc_lo`
    -> up GEMV -> `mhc_mixed`, 1 submit; scratch res/norm/xn/proj/lo/gate/
    mix/inj; host passes norm gamma + residual, gets mixed+inject).
    GDN pipeline: f32 aux buffer per recurrent layer (ssm_conv1d, ssm_dt,
    ssm_a, ssm_norm; offsets in words), dense-buffer qkv/beta-alpha/ssm_out
    GEMVs (`gemv_iq/q4k(_r4)/q5k/q6k/bf16`), `q35_conv` + `q35_delta` +
    `q4_gnorm` (sigmoid gate), VRAM conv/delta state (2.95 MiB + 62.9 MiB,
    zeroed with `cmd_fill_buffer`, reset on `Qwen4Cpu::reset`), one submit
    per GDN layer; `Qwen4Cpu` GDN branch calls `gpu.gdn_step_pipe`.
    `CACHE_SLOTS` 32 -> 64 (2,887 MiB; 96 slots -> 4.23 GiB alloc failed,
    fallback CPU; reverted).
  - `qwen4exp.rs`: `ple_layer` key/value projections use row-parallel
    `matvec_rows` (bit-identical per-row order; PLE ~10 -> ~2 ms).
  - Oracle: default CLI ids `[11751,13,561,6511,314,9338,369,11751]`
    (8/8 match llama CPU-only); top5 logits 17.591293/16.203793/16.121712/
    15.904129/15.318514.
  - Timing (2 runs): ready 8.4-8.5 s GPU (cache 2,887 MiB) + 2.4 s CPU;
    prompt 485.7/495.7 ms (97.1/99.1 ms/tok, 10.3/10.1 t/s); gen
    790.8/800.9 ms (98.8/100.1 ms/step, 10.1/10.0 t/s); total 1.28-1.30 s.
  - llama CPU-only baseline (new): `-ngl 0 -t 8` prompt 70.31 ms/tok
    (14.22 t/s), decode 103.81 ms/tok (9.63 t/s), wall 1.128 s, ids same
    8/8 `[...,11751]`; `-t 16`: prompt 66.16 ms/tok (15.12 t/s), decode
    107.34 ms/tok (9.32 t/s), wall 1.139 s, same ids. `--spec-type
    draft-mtp` wrong tokens on IQ3_XXS (`...Germany is Berlin`) and slower
    -> excluded. llama `-ngl 99 -t 16`: prompt 458.4, decode 160.6 ms/tok
    (ours faster on both).
  - Status vs best llama: decode 1.04-1.07x faster; prompt 1.4x slower;
    prompt+gen 1.13x slower. Prior "faster than llama" (rounds 86/87) was
    vs `-ngl 99`; corrected.
  - Tests: CPU oracle 46.16 s, GPU oracle 14.44 s; workspace engine 43 + 7
    ignored, gguf 7, model 1, serve 6, tokenizer 2; no leftover processes.

- Round 89: GPU router + GPU PLE + load pre-warm; goal complete.
  - Router: F32 `ffn_gate_inp` [256,2048] per layer in one f32 buffer;
    `gemv_f32` appended to the ffn `mhc_mix_pipe` submit (reads `mhc_mix`,
    writes router_out), so host topk no longer waits on a 0.5M-MAC host
    matvec (~15-20 ms/tok saved).
  - PLE on GPU: `init_ple` uploads f32 key (8192x2048=67 MiB), value
    (2048x2048=17 MiB), conv (8192x4, encoded as **BF16 bytes** because
    `ple_conv_add` reads BF16 pairs), and gammas; `ple_pipe` runs key/value
    GEMV (`gemv_f32`) -> `mhc_norm` key/query -> `ple_gate` ->
    `ple_norm_gated` -> `ple_conv_add` in one submit; emb/hid host-visible,
    hist device (288 KiB, zeroed open/reset).
  - First PLE attempt uploaded f32 conv weights -> logits shifted
    (17.644/16.792 vs 17.591/16.204) though ids stayed; debug diff GPU vs
    CPU max 0.278; encoding conv f32->BF16 (`f32_to_bf16`) fixed it
    (maxdiff 1e-6, logits 17.591293/16.203794/16.121710/15.904132/
    15.318511).
  - Load pre-warm: after building `Qwen4Cpu`, GPU path runs
    `prefill(&[0])` then `reset()` (stateful state zeroed; expert cache
    keeps token-0 experts). Removes first-use descriptor/shader warmup from
    the first prompt; `ready` still 8.3-8.5 s.
  - Measurement note: `run --dump-logits` does an untimed extra prefill
    (`main.rs` L741-743) so its prompt is warm-cache; use `run` without it or
    `bench` run0 for cold single-query, `bench` run1+ for steady state.
  - Same-window llama CPU-only: `-t 8`: wall 1.103 s, prompt 68.49 ms/tok
    (14.6 t/s), decode 102.94 ms/step (9.71 t/s); `-t 16`: wall 1.134 s,
    prompt 66.33 ms/tok (15.08 t/s), decode 108.34 ms/step (9.23 t/s); ids
    8/8 `[11751,13,561,6511,314,9338,369,11751]`.
  - Ours: cold `run` x2 prompt 475.7/473.1 ms (95.1/94.6 ms/tok), gen
    532.8/529.6 ms (66.6/66.2 ms/step), total 1.01/1.00 s; `bench` run0
    472.9 ms (94.6 ms/tok), gen 66.3 ms/tok; warm run1-3 prompt 312.4-312.8
    ms (62.5-62.6 ms/tok, 16.0 t/s), gen 55.4-55.5 ms/tok (18.0 t/s), total
    0.755-0.757 s; serve req0 wall 1.055 s, req1/2 0.768/0.763 s.
  - Verdict: cold prompt 1.38-1.43x slower; cold decode 1.55-1.64x faster;
    cold prompt+gen 1.09-1.13x faster; warm prompt 1.06-1.10x faster; warm
    decode 1.86-1.95x faster; warm total 1.46-1.50x faster. vs `-ngl 99`:
    4.8-7.4x prompt, 2.4-2.9x decode faster. Parity 8/8 vs llama CPU-only
    (Vulkan `-ngl 99` differs at step-8 near-tie, 524).
  - Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2), GPU oracle 14.03 s, CPU oracle 45.62 s; serve multi-request
    verified; no leftover processes.

- Round 90: GPU-vs-GPU baselines; fused MoE + mHC/GDN/QSA submits; lazy dequant.
  - GPU baselines (same window, b13413): `-ngl 99 -c 512 -t 16 --no-warmup`: req0
    wall 3.252 s, prompt 444.07 ms/tok, decode 140.31 ms/step; req1 wall 1.267 s,
    prompt 64.36 ms/tok, decode 140.32 ms/tok; ids ending 524, text `... is not`.
    User-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512 -ctk
    f16 -ctv f16 -fa on -ot <blk11..40 exps=CPU>` (+GGML_VK_DISABLE_COOPMAT=1):
    req0 wall 3.190 s, prompt 433.48 ms/tok, decode 140.29; req1 wall 1.276 s,
    prompt 65.84 ms/tok, decode 140.14; same ids/text. Neither used MTP (invalid on
    this model).
  - MoE (`qwen4_gpu.rs::moe`): one submit = merged cache copies + 18 gate/up
    GEMVs + 9 `silu_mul` (fixed sets O 2k/2k+1 -> X k) + 9 down GEMVs; only 9 down
    outputs (72 KiB) D2H for weighted sum + shared gate. Cold prompt 473->434 ms,
    cold decode 66.2->59.9 ms; warm 312->287 / 55.4->51.1 ms.
  - Fused attention (`gdn_mix_pipe` / `qsa_mix_pipe` + `mhc_stage`): mHC read
    writes `mhc_mix_dev` (device-local); GDN qkv/ba GEMVs read it via dedicated
    sets into `gdn_qkvz`/`gdn_ba` (bug fixed: first tried O slots, but conv/delta
    expect dedicated buffers -> wrong logits; QSA was fine); QSA's five
    projections read it via `dev_set` into O slots 0..4; one submit per layer
    instead of two; inject returned from `mhc_inj`. Removes 40 submits/token and
    mixed D2H/U. Cold prompt 434->420 ms, decode 60->57.5; warm 287->272 /
    51.1->48.1 ms.
  - Lazy host dequant: GPU opens before host weights; on GPU path only HC norms,
    QSA norms and `shexp_gate_inp` are dequantized (host dense 4,948 MiB -> 0),
    PLE host weights kept for GPU init; CPU path unchanged. Load: ready 8.9-9.1 s
    + 0.1 s layers (was 2.4 s CPU dense + 8.4 s GPU); total cold process wall
    12.35-12.46 s.
  - cache 80 slots (3,609 MiB alloc ok) tested: no gain (cold 436.8/61.0, warm
    286/51.2) -> reverted to 64.
  - Final: cold prompt 419-512 ms (bimodal 420 vs ~495-512; median ~495),
    decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7 ms
    (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode 47.9-48.5 ms/step (20.6-20.9 t/s),
    total 0.66-0.70 s; serve 0.936 s cold / 0.675 s warm.
  - Verdict vs llama GPU: faster on all (cold prompt 4.2-5.3x, warm prompt
    1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x). Vs
    llama CPU-only: cold prompt 1.22-1.49x slower; cold decode 1.78-1.89x, cold
    total 1.13-1.28x, warm prompt 1.21-1.27x, warm decode 2.14-2.26x, warm total
    1.6-1.7x faster.
  - Qwen3.8-Flash-Next assessment: `docs/QWEN3.8_FLASH_NEXT.md`; Muse short
    smoke: 1196.5 ms prompt / 359.6 ms/step (8 gen 2877 ms), text `Paris. The
    capital of Italy is Rome` (known anomaly, matches r81).
  - Tests: workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
    tokenizer 2); GPU oracle 11.99 s; CPU oracle 45.39 s; serve outputs correct;
    no leftover processes.

- Round 91: device residual + GPU combine/norms; fused QSA wo + head.
  - `mhc_res` device-local (+`res_host` staging, `write_residual`/
    `read_residual` with buffer copy + TRANSFER->COMPUTE barrier); PLE
    `set_norm_q`/`set_conv` bind `mhc_res` directly; `ple_pipe(&emb)` no
    longer touches host residual. First attempt left `mhc_res` host-visible:
    warm prompt 313 ms / decode 57.7 ms (PCIe reads/writes); device-local
    fixed it (269/47.9 before wo/head fusion).
  - HC norms + `output_hc_norm` packed in `hc_norm_gpu` at open; per-(layer,
    mix) `mhc_norm_sets` + `mhc_head_norm_set`; `mhc_stage` no longer uploads
    residual/norm.
  - `mhc_combine` kernel (`comb_blk` host-visible) fused: `gdn_mix_pipe`/
    `qsa_mix_pipe(comb_block)` combine previous MoE block then attn mHC;
    `mhc_ffn_pipe(l, comb_block, wo)` combines attn block (or runs QSA wo ->
    `wo_out` -> `mhc_combine_wo_set`) then ffn mHC + router. Standalone
    `combine_block` only at the PLE boundary.
  - QSA `wo` fusion: `wo_in` 4096 f32 (n_head*hd = 2*hidden; fixed first
    attempt which sized it hidden -> error), device `wo_out`; QSA GPU arm
    returns attention (pre-wo); ffn submit does wo -> combine -> mHC -> router.
  - `finish_head(last_block)`: combine -> cached-norm head mHC (head down/
    `mhc_lo`/up/`mhc_mixed`) -> lm_head GEMV, one submit; removed
    `mhc_head_mix_gpu`; host `res` no longer read (head gets logits directly).
  - `INF_QWEN4_PROF=1`: one line per token (ple/attn/ffn_mix/moe/comb/head);
    warm traced step 52.1 ms: attn 26.7, moe 12.8, ffn_mix 9.0, head 2.25,
    ple 1.1, comb 0.
  - Final: cold x2 prompt 498.2/421.2 ms (99.6/84.2 ms/tok), decode 55.3/55.6
    ms/step; bench run0 prompt 409.7 ms; warm prompt 259.9-260.3 ms (52.0-52.1
    ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629 s;
    serve 0.917 s cold / 0.648 s warm. Logits 17.591293/16.203793/16.121712/
    15.904131/15.318510; ids 8/8. Tests: workspace green; GPU oracle 12.09 s;
    CPU oracle 45.48 s.

- Round 92: all-device MoE/attention blocks + fused GDN attn/FFN.
  - Device blocks: gdn_blk_dev (ssm_out), wo_out (QSA wo), moe_out_dev; combine
    sets combine_gdn/wo/moe; removed comb_blk/upload_comb_blk/combine_block.
  - ffn mixed stays in mhc_mix_dev; router reads it (mhc_router_dev_set); MoE
    gate/up read it (moe_gate_set); no mixed D2H or x upload; mhc_ffn_pipe
    returns router logits only.
  - MoE all-device: expert gate|up same type and contiguous (gate_b == ag, all
    40 layers) -> one [2*ff] GEMV per expert (8 vs 16); new silu_mul_multi
    (grid [ff/64, 9, 1], shared at O 16/17); new moe_reduce_mix (weighted sum +
    shared sigmoid gate from shexp_gate_gpu -> moe_out_dev); 21 calls vs 29;
    no host reduce/D2H. MoE remained ~12.0 ms (compute-bound; combining gate/up
    saved only ~0.2 ms).
  - gdn_mix_pipe(..., ffn_mats): GDN attn -> combine -> FFN mHC -> router in
    one submit; 30 fewer submits/token. QSA unchanged (host attention between).
  - PLE ple_pipe(emb, comb_moe) fuses combine(moe); finish_head() combines from
    moe_out_dev.
  - Bug: router read before submit_wait in fused GDN path -> NaN logits/panic;
    fixed by reading after wait. Shader push blocks must be bare (no instance
    name); reduce push via push_u32s(&pc).
  - Traps: gate/up contiguity checked at runtime; wo_in 4096 f32.
  - Profile (traced ~47.1 ms): attn 29.5 = gdn_ffn 25.8 (30 layers incl FFN +
    router) + qsa_proj 2.95 + qsa_host 0.7; ffn_mix 2.1 (10 QSA wo+combine+FFN+
    router); moe 12.0; head 2.2; ple 1.0; comb 0.
  - Final: cold x3 prompt 384.1/388.1/464.1 ms (76.8/77.6/92.8 ms/tok), decode
    51.3/61.9*/51.0 ms/step, prompt+gen 0.79/0.88/0.87 s; bench run0 prompt
    383.6 ms, gen 51.5; warm prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3
    t/s), decode 41.7-42.0 ms/step (23.8-24.0 t/s), total ~0.575-0.580 s; serve
    0.849/0.576 s. Logits 17.591297/16.203796/16.121716/15.904131/15.318514;
    ids 8/8. Workspace green; GPU oracle 11.97 s; CPU oracle 45.38 s.

- Round 93: GEMV small-in_dim lane utilization; f16 mHC reverted.
  - Q8_0 kernel: for nblocks<=8 (in_dim<=256; mHC up) one wave now does 4
    rows x 8 lanes, each lane one 32-value block, shared-memory reduction;
    grid out_dim.div_ceil(4). IQ + extra-IQ kernels: for nblocks<=2
    (in_dim<=512; MoE down) one wave does 2 rows x 16 lanes, half-wave shared
    reduction; grid out_dim.div_ceil(2). Helpers iq_block_dot/extra_block_dot.
  - Gain ~1 ms: warm prompt 235->228 ms, decode 41.7->40.8 ms; gdn_ffn
    25.8->25.2, moe 12.0->11.8. Kernels remain conversion/compute-bound.
  - f16 mHC experiment: gemv_f16 + f16 copies of 80 mHC down/up matrices
    (+680 MB VRAM, load 10.5 s) regressed to 246 ms/43.5 ms and drifted logits
    (top-1 17.573, 5th token changed) -> reverted (shader/kernel/dispatch/
    buffer/sets/type-check removed).
  - INF_QWEN4_EXP_TYPES now prints QSA types (BF16 idx/wk/wv, IQ4_XS/Q4_K wq,
    Q5_K/Q4_K wo) and GDN qkv/out types.
  - Final: cold x3 prompt 457.3/398.7/380.5 ms (91.5/79.7/76.1 ms/tok), decode
    51.4/50.5/55.0 ms/step, prompt+gen 0.87/0.80/0.82 s; bench run0 prompt
    391.5 ms, gen 50.1; warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9
    t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; serve
    0.847/0.561 s. Logits 17.591295/16.203794/16.121710/15.904131/15.318512;
    ids 8/8. Workspace green; GPU oracle 11.91 s; CPU oracle 46.32 s.

- Round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference (phase 1).
  - `inf-gguf`: PTQ1_0 `(128,28)` block layout + `dequant_ptq1_0` (qs 24B: 5 trits/byte over 16 streams 0..79 + 8 streams 80..119; qh 2B: 4 trits/byte over 2 streams 120..127; `u8` product wrap, `(q*3)>>8`, `(xi-1)*d`, d=f16 amax); 4 tests. `gguf` lists 704 tensors.
  - `inferdna2-model`: `PrismConfig` + `Inkling2Config` + `inkling2`/`inkling2_loop` parse; per-layer heads, SWA pattern, rel/tau/clip, loop, SiTU, route scale, unpadded vocab, prism per-weight block sizes/signs/inverse; fake-meta test over real femto metadata.
  - `inferdna2-tokenizer`: `pre="inkling2"` GPT4O regex + `ignore_merges`, no BOS; chat ctx `reasoning_effort=0.9`, `tojson` kwargs stripped for minijinja.
  - `femto_prism.rs`: Sylvester-Walsh Hadamard / FWHT; `HadamardFold` forward `H(D x)`, inverse `D(H z)`, per-weight blocks 32 (ffn_down)/256 (q,k,v,gate,rel,gate_up,output)/1024 (attn_output); validation of 193 folded + inverse token_embd.
  - `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` + CLI: full f32 reference: embedding inverse + norm; 24 physical layers / 48 slots; loop core 6..17 x3 passes with pass messages `[norm(out11),norm(out17)]` and `mix(bank,bank_out,msg_query)`; depth mix; relative-bias+sink+denominator-1 attention (GQA h/3, tau full layers, clips, V RMSNorm, sigmoid gate); shortconv k=4 (oldest first, un-convolved residual, sqrt(9)/sqrt(5), dynamic full-layer taps); block-start residual banking; sigmoid MoE bias/norm/route_scale 8 + SiTU; folded output head + tanh softcap 30 + unpad 200058; per-slot KV/conv state, snapshots <=256.
  - Oracle: `tools/ref/femto_oracle.md` + `femto_upstream/` (patched llama.cpp master 70138320; 4-edit `oracle_patch.diff` for weight_block_sizes/attn_rel/inkling2 whitelist/sign-width check). Ours vs oracle: prompt1 8/8 ids exact; Hello 16/16 exact; chat start `[200001,200008]` exact; logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 20/20, argmax 152717. Tokenizer probes match. Tests: engine 58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. CPU-only (~4.3 s/token warm; cold prefill ~125 s read). Limits: no Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware; EOS stop not exercised; SWA/>1024 not e2e.
- Round 111: Qwen4 prompt-prefix reuse via full-state snapshots.
  - `Q4SN` v1 in `qwen4_gpu.rs`: 16-word header (magic/version/pos/tokens/layers/qsa_n/ctx/kvw/fmt/maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), token ids, then device regions: GDN conv + delta per recurrent layer (30 layers; 60 MiB delta + 2.9 MiB conv), PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks `0..pos/4` + full 4-cell raw ring per QSA layer. Staged copies via a reusable 16 MiB host-cached buffer; restore writes + transfer->compute barrier; layout/ctx/fmt/bytes validated.
  - `qwen4_cpu.rs`: `supports_state_snapshot`, `snapshot_state`, `restore_state`, `prefill_with_snapshots`; `runner.rs` Qwen4 arms; `session.rs` removed `Qwen4 => reuse = 0`. Snapshot support only when GPU MoE + GPU QSA state active; host fallback modes keep full replay.
  - Cost/validation: snapshot ~66.4-67.4 MiB at pos 17/64/93; save ~40 ms (16 MiB staging; 56 ms at 2 MiB), restore ~15 ms. `serve` (ctx 4096, q8, temp 0): identical prompt -> restore prefill snapshot pos 17, `cached_tokens=17`, prompt 0 ms, total 315 vs 1199 ms, same content; turn2 (17-token prompt) -> restore pos 13, `cached_tokens=13/40`, total 1264 vs fresh 2057 ms, same `"The capital of Germany is **Berlin**."`; long-prefix (68-token prompt) -> restore pos 64 (QSA K/V + 16 pooled blocks + raw ring + GDN), `cached_tokens=64/90`, total 1060 vs fresh 3400 ms, `"Rome."` identical. Logits/ids unchanged: 17.572979/16.172733/16.088610, 48-gen 32.5 ms, prompt 284.4 ms.
  - Limits: multi-turn cached tokens stop at the assistant-header boundary when re-tokenized assistant text differs from generated ids (identical prompts get full reuse); GDN snapshot dominates size/time (~63 MiB, ~40 ms); ~270 MiB per 16k snapshot; host RAM for snapshot store.
- Round 110: GQA-shared long-context attention experiment + sparse >2051 end-to-end.
  - `shaders/qsa_attend_gqa.comp` (grid 2, local 256, forced wave32 -> 8 subgroups/heads per KV head, shared-decoded `s_k`/`s_v`, online softmax; q8 only), `qsa_attend_gqa` kernel, `gqa_set`, `qsa_use_gqa` (`INF_QWEN4_QSA_GQA=1/auto`; default off).
  - Validation: dense kernel-vs-kernel n=100/300/600 <=3.7e-7; sparse 2100 GQA 8.4e-7 vs CPU (16-WG 6.4e-7); short forced GQA == 16-WG logits. Slower: bench n_sel 2041 16-WG 2.33 ms vs GQA 2.82 ms; decode at 603 tokens 35.1 vs 35.8 ms; at 2058 35.5 vs 39.8 ms (2 WGs = 2 CUs, 2 barriers/cell; 16-WG q8 K/V already L2/L1-served).
  - Sparse end-to-end 2058-token prompt (ctx 4096): host f32 127.3 s/96.5 ms, q8 16-WG 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, q8 GQA 64.9 s/39.8 ms; greedy ids identical `[561,6511,314,9338,369,11751,13,561]`; raw logits differ 0.1-0.5 across these (long-prefix/MoE sensitivity; q8 vs host 0.38). Bench `qsa_gpu_bench` extended with kernel cross-check + dual-kernel timing.
- Round 109: QSA K/V history q8_0 at write time (f16 selectable).
  - `qsa_prep`/`qsa_attend`: K/V row = 8 blocks x (f32 scale + 32 int8) = 72 words; cell 144 words (576 B per K/V buffer); indexer pool f32. `shaders/qsa_prep_f16.comp`/`qsa_attend_f16.comp` + `qsa_prep_f16`/`qsa_attend_f16` kernels; `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects f16 layout/buffers; `prepare_qsa` logs format.
  - State: ctx 16384 200 MiB/cache 87 slots (f16 340/83); ctx 32768 400 MiB/cache 82 (f16 680/75). Logits q8 17.572979/16.172733/16.088610 vs f32 17.591297/16.203794/16.121712 (-0.018/-0.031/-0.033); f16 17.591164/16.203777/16.121567 (~1.3e-4). Greedy ids exact 8/24/48-gen and 30-token prompt; bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms.
- Round 108: QSA K/V history f16 at write time.
  - `qsa_prep`/`qsa_attend`: K/V history as packed half2 words (`s_k[512]` raw normalized + `s_kfin`; pack after RoPE); indexer pool/tmp f32. State 660 -> 340 MiB @16k (cache 76 -> 83), @32k 680 MiB/cache 75 (was 1320/59); `qsa_gpu_bench` validates over f16-rounded history (IEEE helpers).
  - Correctness: dense 8 tokens 1.20e-4, sparse 2100 2.38e-7; greedy ids 8/24/48-gen exact (`gpu==host` 48) and 30-token prompt identical; logits 17.591164/16.203777/16.121567 vs f32 17.591297/16.203794/16.121712. 48-gen 32.8-32.9 vs host 34.3 ms.
- Round 107: QSA attention on GPU + one wait per token.
  - `shaders/qsa_prep.comp` (local 256, 7 bindings, 32 B push): raw-key ring + block mean/RMSNorm/RoPE pooling; indexer q rows; K norm+RoPE into K hist at pos; raw V into V hist; q_n + sigmoid gate from wq; host-precomputed `theta^(-2j/64)` frequencies in a device buffer (CPU `powf` match); GPU cos/sin.
  - `shaders/qsa_select.comp` (local 256, 3 bindings, 20 B push): dense shortcut `sel=0..n_cells-1` for n_cells <= 2051 (all cells attended); sparse indexer scores in shared memory + parallel rank by (score desc, index asc) -> top 512 pools (rank order) + tail cells (sentinel n_cells).
  - `shaders/qsa_attend.comp` (local 256, 5 bindings, 16 B push, grid 16): GQA kh=h/8, hd 256, scale 0.0625, sigmoid gate -> `qsa_attn` device buffer.
  - `qwen4_gpu.rs`: `QsaGpuCfg`/`qsa_slots`, `qsa_norms` (768 f32/layer), `qsa_rope_inv`, `qsa_tmp`/`qsa_sel`/`qsa_attn`, `prepare_qsa(ctx)`, `wo_qsa_set`, `record_qsa_attn`, `qsa_layer_gpu` (combine -> attn mHC -> 5 projections -> prep/select/attend -> wo -> combine_wo -> ffn mHC -> router -> MoE; one deferred ring submit); `write_residual_deferred`, `ple_pipe_deferred`; cache reserve via `qsa_ctx_hint` in `open`.
  - `qwen4_cpu.rs`: `open_with_ctx`, `gpu_qsa` branch: QSA layer -> `qsa_layer_gpu`, residual + PLE deferred; `INF_QWEN4_HOST_QSA`/ctx>32768 -> r106 host QSA path. `session.rs` uses `open_with_ctx`.
  - Correctness: `qsa_gpu_bench` dense 8-token maxdiff 6e-8; sparse 2100-cell 2.8e-7; sel sets equal (one near-tie pool rank swap). Greedy ids exact 8/24/48-gen (`gpu==host` 48) and 30-token prompt 16-gen. Logits 17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0); host fallback bit-exact. Trace old path 280 lines; ctx512 48-gen ids equal; `INF_QWEN4_CACHE_SLOTS=90` -> QSA alloc fallback host, ids exact.
  - Perf: 48-gen GPU QSA cache76 **32.3/32.4** vs host QSA cache90 34.0/34.2 ms (host cache76 33.6); prompt 284 vs 288 ms -> **~1.7-1.9 ms/token**. QSA state: 40 KB/token f32 -> 660 MiB at ctx 16384 (cache 90 -> 76 slots); ctx 4096 -> 88 slots/165 MiB; ctx 2048 -> 90/83; ctx 32768 -> 59/1320.
  - Tests green: engine 45 + 13 ignored (new ignored `qsa_gpu_bench`), gguf 7, model 1, serve 6, tokenizer 2.
- Round 106: GPU-decided MoE (top-8 + LRU cache + device cache fill) + deferred GDN/QSA-ffn.
  - `shaders/moe_select.comp`: 256-thread shared-mem top-8 (logit desc, id asc ties), lane-0 top-8 softmax + DLD renorm + exact host-LRU cache update; meta 64 u32/layer: gate_off[8], down_off[8], ids[8], miss_mask, n_used, slots[8], ws f32 bits, miss_count. Single-thread version was 12.1 ms/token (0.3 ms/layer); parallel select ~0.2-0.5 ms.
  - `shaders/moe_cache_copy.comp`: arena->cache uvec4 copy for misses (5 bindings, 20 B push; grid ceil(max matrix/4096) x 24); 1 miss 0.191 ms (7.09 GB/s), 8 misses 1.55 ms (6.98 GB/s) = PCIe ceiling; arena now imported `TRANSFER_SRC|STORAGE_BUFFER`.
  - `gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev` (from `gen_dev_moe.py`; 4/4/5 bindings, 32/36/36 B push; grid z=8; meta offsets/n_used; same row math), `moe_reduce_mix_dev` (5 bindings, 12 B push; n_used/ws from meta). Shared fused/down unchanged.
  - `qwen4_gpu.rs`: `router_dev`/`mhc_router_logits_set`; `moe_meta`/`moe_meta_host`; device `cache_ids_dev`/`cache_tick_dev`; select/copy/dev sets; `moe_clock`; ring of 8 cmd buffers+fences (`ring_cmds`/`ring_fences`/`ring_pending`/`ring_next`, `ring_acquire`/`ring_submit`); `record_moe_gpu`; `gdn_layer_gpu`; `qsa_ffn_moe_gpu`; `gdn_delta_gnorm`/`dispatch_dev` take cmd.
  - `qwen4_cpu.rs`: `gpu_moe` flag; GDN -> `gdn_layer_gpu`; QSA -> qsa_mix (sync, host attention) then `qsa_ffn_moe_gpu`; `dld_k` pub(crate); `INF_QWEN4_MOE_STATS=1` miss stats; `INF_QWEN4_HOST_MOE=1`/trace fall back to r105 path.
  - Syncs/token ~51 -> ~13 (10 QSA proj + PLE + head). 48-gen A/B: GPU **33.7/34.3** vs host 35.5/35.9 ms; earlier window 33.9/34.0/34.2 vs 35.2/35.9/36.7 (~1.8-2.5 ms/token). Prompt neutral 289-292 ms (copy-bound: 320 cold misses = 432 MB; then 202/271/153/141).
  - Correctness: greedy ids exact 8-gen `[11751,13,561,6511,314,9338,369,11751]` and 24-gen identical; **logits drift 2-3e-6** (17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712) due GPU exp vs CPU expf; ws <= 1.49e-8; select test: ids/cache exact over 20 near-tie steps, DLD6 ids/n_used/tail exact. `INF_GPU_POLL=0` ids exact; DLD6 runs; trace old path 280 moe lines.
  - Misses (24 gen, stats): 133,82,127,68,50,44,54,43,66,61,32,42,84,34,35,46,24,65,28,21,23,23,26,24 (~20-65/token steady; copy ~6-8 ms, same bytes as r105 DMA).
  - Tests green: engine 45 passed + 12 ignored (new ignored `qwen4_select_copy_bench`), gguf 7, model 1, serve 6, tokenizer 2.
- Round 105: 8-row routed-down batch + fixed fused shared Q8 + deferred MoE submit (all exact; ~2.3 ms A/B).
  - `shaders/gemv_iq_down8.comp` (gen_down8.py): small in_dim (nblocks<=2) routed IQ down batch; 8 rows/wave (2 x 16-lane halves x 4 rows), x slice loaded once per ib per half (`iq_block_dot_x`), 17 u32 push, grid ceil(out/64) x n_exp; 16-lane in-order reduction; bit-identical. `FwdKernels.gemv_iq_down8`, `moe_down8_iq_set`; used for `ff<=512`; `INF_QWEN4_NO_DOWN8=1` fallback.
  - `shaders/gemv_q8_gateup.comp`: low-register rewrite (per-block d0/d1 + direct x loads, local s0/s1, a0 += s0); 0.0361 -> 0.0175-0.0184 ms/layer.
  - Deferred MoE: `moe_cmd` (2nd cmd buffer same pool), `moe_fence`, `moe_pending: Cell<bool>`; `moe()` uses moe_cmd; defer (default; trace/`INF_QWEN4_MOE_DEFER=0` off) ends + `submit_async`; next pipe's marker/fence wait orders it on the compute queue; next `moe()` waits/resets fence; non-defer `poll.finish(moe_cmd, moe_fence)`. `moe_gate_dispatch(cmd,...)` fix so shared/extra fallback records into moe_cmd.
  - Exact: logits 17.591295/16.203796/16.121712, ids [11751,13,561,6511,314,9338,369,11751]; 24-gen ids identical; `INF_GPU_POLL=0` exact; trace path works (defer off; 40 lines/token).
  - 48-gen A/B defer vs sync: **35.1/36.5/37.3 vs 37.7/37.8/38.7 ms** (~1.3-1.6 ms/token); prompt 144.7 vs 157.5. down8 A/B: all 39.7/39.1/39.2 vs down8-off 40.5/40.2/39.9 (earlier window; ~0.8-1.0 ms).
  - Microbench `qwen4_moe_kernels_bench` (ignored, burst 20; ms/layer): old routed gate/up+silu 0.0884-0.0904 vs fused 0.061-0.064; old shared 0.0143-0.0157 vs fused 0.0175-0.0184; down batch 0.0519-0.0547 vs down8 0.0348-0.0361; shared down 0.0094-0.0111.
  - mHC fusion tried/reverted: `mhc_down_lo` 0.0164 vs old down+lo 0.0160; `mhc_up_mixed` 0.0164 vs old up+mixed 0.0151 (separate tiny kernels are nearly free; epilogues add reg pressure).
  - Tests green: engine 45 passed + 11 ignored (new ignored bench), gguf 7, model 1, serve 6, tokenizer 2.
- Round 104: Qwen4 fused GDN delta+gnorm + fused gate/up+SwiGLU (both exact; ~0.1-0.3 ms); negatives.
  - `shaders/q4_delta_gnorm.comp`: `q35_delta` + `q4_gnorm` in one 128-thread/V-head WG (7 bindings: W,Y,ALPHA,BETA,STATE,OUT=gn,Z=gdn_qkvz@conv_ch; 36 B push adds norm_f32; writes gn directly). `gdn_delta_gnorm_set`; used by `gdn_mix_pipe` + `gdn_step_pipe`; `INF_QWEN4_GDN_OLD=1` restores q35_delta+q4_gnorm. Pass-1 decayed-state store kept: recomputing it in pass 2 drifted logits 1-2 ulp (17.591293/16.203794/16.121710) with bitcast and plain variants -> rejected.
  - `shaders/gemv_iq_gateup.comp` (generated from gemv_iq by `tools/ref/gen_gateup.py`): routed IQ gate+up+SwiGLU; grid x=ceil(ff/8) (256-thread WG/8 waves), z=n_exp; wave = gate row r + up row r sharing x slice; writes X slot e row r; push 64 B (w0..w7, gate_b, in_dim, out_dim, ty, tab, o_base, o_stride, n_exp); 3 bindings.
  - `shaders/gemv_q8_gateup.comp`: shared Q8_0 gate+up+SwiGLU, 1 wave32/row, x reused, writes X slot 8; 16 B push (g_off,u_off,in_dim,out_dim).
  - `FwdKernels` + sets `moe_gateup_iq_set` (W=cache,X=mhc_mix_dev,O=x_buf@0) and `shexp_gateup_set` (W=shared,X=mhc_mix_dev,O=x_buf@slot8). `moe()`: fused when <=8 experts, gate type in gemv_iq family, shared gate/up Q8_0, `INF_QWEN4_NO_GATEUP_FUSE` unset -> 30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3); extra-IQ layers (IQ2_XXS 5, IQ2_XS 4, IQ1_M 1) keep old batch+shared+silu; fused layers 5 kernels/2 barriers vs 7/3; calls counter dynamic.
  - Exact: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712; 24-gen ids identical fused vs old.
  - 48-gen A/B: gate/up fused 38.3/38.2/38.1 vs old 38.3/38.3/38.4; GDN fused 38.7/38.3 vs old 38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 (~0.1-0.3 ms, within loaded-desktop noise). 8-gen 42.7 ms; prompt 155.2 ms.
  - LFU cache (`cache_freq`, tie oldest): 6-gen trace misses identical to LRU (320,202,271,153,141,133,82,127,68,50,44 per token); 48-gen 38.3/38.5 vs LRU 38.4/38.4 -> reverted to LRU (steady misses compulsory at 90 slots).
  - `INF_QWEN4_MOE_NODMA=1` (timing only): 38.3 vs 32.3/32.4 -> expert DMA ~6.0 ms/token. Steady MoE trace ~17 ms/token incl. trace; hit layer ~0.2 ms, 1-miss layer ~0.4-0.5 ms.
  - Burst bench additions (N=100, BURST=20): Q4_K qkv 12288x2048 0.056 ms/252.7 GB/s (IC-warm), Q5_K 0.111/155.4, IQ4_XS 0.119/112.4; Q6_K out 2048x4096 0.029/236.0, Q5_K 0.044/130.9, Q4_K 0.026/184.1; BF16 ba 64x2048 0.009/29.6; Q8_0 mhc down 260x8192 0.016/142.4, up 8192x256 0.014/157.9.
  - Tests green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
- Round 103: Qwen4 GPU submit polling (exact, 42 -> ~39 ms) + opt-in DLD (lossy, default off).
  - `PollSync` in `lib.rs`: appends barrier (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`; compute|transfer -> compute) + 1-thread `WRITE_VALUE` marker kernel writing a monotonic seq into 16 B device-coherent host-visible memory; submit once; `submit_poll_wait` (26 us vs 54 us fence round-trip) then `wait_fence` for API safety; fallback fence when extension/alloc/kernel unavailable or `INF_GPU_POLL=0`; one timeout disables polling on that object.
  - `Qwen4Gpu.poll`: all 11 compute submits (gdn/qsa mix, mhc/ffn router, crowded GEMV, MoE, head, ...) use `poll.finish`; removes `end_cmd+submit_wait`.
  - Qwen4 48-gen interleaved A/B: poll 38.6/39.0/38.9/39.6 ms vs fence 42.0/41.6/42.4/43.2 ms (~3.1-3.5 ms/token, ~8%); prompt 157.5 ms (was ~169-174). ids/logits exact.
  - Muse poll wired then reverted: short16 poll/fence 232.4/251.9 vs 229.3/243.4 under desktop load (chrome/steam) -> no gain; Muse keeps fence waits.
  - Opt-in DLD: `INF_QWEN4_DLD=k` (1..7) -> `topk_softmax_dld` keeps top-k of 8 and renormalizes (GPU + CPU moe paths); GPU reduce push `n_used=ids.len()` (shader already generic); route batches follow ids.len(); shared slots unchanged. DLD6 48-gen 37.2/37.2 ms vs off 41.2/42.5 ms (~4-5 ms, ~11%) but diverges at token 5 (`...9338,369,11751` -> `...9564,369,19241`) and enters a 7-token loop; DLD7 diverges at token 7 (prose). Default off.
  - Diagnostics: `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only): 36.7 ms vs 42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst mode (`INF_MUSE_GPU_BENCH_BURST=N`; N dispatches per submit): true kernel times Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132, Q4_K ffn 0.495/151, Q6_K 0.014-0.030/226-246 (small/burst-cached); expert gate/up 1024x2048 0.008-0.013 ms (53-95 GB/s), down 2048x512 0.008-0.009 ms (41-56), Q8_0 shared 0.009-0.010 ms (107-127).
  - Tests green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. Muse ids unchanged (r98b_verify all run before revert; round-102 Muse code identical after revert).
- Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings.
  - `shaders/gemv_iq_batch.comp` (from gemv_iq; 256-thread WG, 8 waves, pair/non-pair/small paths; w0..w7 push, x_base/x_stride vec4, o_base/o_stride float; 17 u32 = 68 B, 3 bindings) and `gemv_iq_extra_batch.comp` (from gemv_iq_extra; 16 u32 = 64 B, 4 bindings incl extra table). Generated by transforming the 1-expert kernels so per-row math/lane mapping is unchanged.
  - `lib.rs`: `dispatch_gemv_iq_batch` / `dispatch_gemv_extra_batch` (grid x/y per-expert same as single kernels, z = n_exp); `iq_ty_code` pub(crate). `FwdKernels.gemv_iq_batch` / `gemv_iq_extra_batch`.
  - `qwen4_gpu.rs`: 4 batch sets built at open: gate iq/extra (W=cache, X=mhc_mix_dev, O=o_buf, +extra_tab), down iq/extra (W=cache, X=x_buf, O=o_buf, +extra_tab). `moe()`: 8 routed gate/up -> one batch (in=hidden, out=2*ff, x shared, o_stride=O_SLOT), 8 routed down -> one batch (in=ff, out=hidden, x_stride=X_SLOT/4, o_stride=O_SLOT); per-expert fallback (ids>8 or non-IQ); shared experts unchanged; `INF_QWEN4_NO_MOE_BATCH=1` restores; trace adds gate_disp/down_disp/miss; calls counter dynamic (g_disp+d_disp+5).
  - Qwen4 ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712 exact; 24-gen ids identical batch vs nobatch ([...11751,13,271,760,6511,314,9338,369,11751,13]).
  - A/B 48-gen: batch 42.2/42.0 ms vs nobatch 42.4/42.6 ms (~0.4 ms/token, ~1%); 24-gen 43.1 vs 43.4 ms. 8-gen known 45.5 ms (batch).
  - Trace misses (8-gen): prompt tokens 8.0/5.05/6.78/3.83/3.53 per layer avg; steady 2.05/3.18/1.70/1.25/1.10/1.35/1.08 across-all-layers? (per-layer averages from totals/40: 1.25 steady) -> ~7.6 ms/token DMA at 90 slots.
  - Slot sweep 16-gen (INF_QWEN4_CACHE_SLOTS): 90=44.9, 24=52.4, 8=71.0, 1=93.6 ms -> ~6.5 GB/s PCIe DMA; at 90 slots steady misses ~1.25/layer (~50 MB/token).
  - Bench cases added (N=200, incl. ~54 us submit_wait): IQ2_S/IQ3_S/IQ3_XXS gate/up 1024x2048 0.070/0.071/0.067 ms; down 2048x512 0.058-0.059 ms; Q8_0 512x2048 0.065 ms/17.0 GB/s; Q8_0 2048x512 0.058 ms/19.1 GB/s.
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Next MoE levers: split cache into two <4GiB buffers (lift 90-slot u32 cap to ~125 on 8 GiB; ~5.7 GiB used of 7.21), fused gate+up+SwiGLU, transfer-queue down-copy overlap (submit_async/wait_fence), GDN fusions, opt-in DLD top-6; docs state.
- Round 101: Q4_K 256-thread WG + Q5_K 2/4-row negative + Qwen4 GDN coalesced state / adaptive expert cache.
  - `gemv_q4_k_r4.comp` 256-thread WG (8 waves x 4 rows = 32 rows/WG; grid ceil(out/32)); bit-identical. Bench N=200: Q4_K ffn gate/up 0.678 -> 0.619 ms, 110.3 -> 121.1 GB/s (+9.8%); wk 256x6656 0.127 -> 0.094 ms.
  - Q5_K 2/4-row negative (reverted): 4-row 256WG ffn 1.280 ms/71.4 GB/s, head 12.58 ms/73.5; 4-row local32 1.315/69.5, 14.60/63.3; 2-row 256WG 1.003/91.1, head 9.02/102.5; 1-row stays 0.883-0.891/102.5-103.5, head 8.35-8.44/109.5-111.1 (VGPR/spill; x re-read L1-hidden here).
  - `muse_gemv_bench` cases added: Q8_0 12288x2048 0.202 ms/132.5 GB/s; Q8_0 4096x2048 0.117/76.1; BF16 2048x2048 0.272/30.9; Q6_K 2048x4096 0.106/64.7; Q6_K 2048x2048 0.114/30.2; IQ4_XS 12288x2048 0.194/68.9; IQ4_XS 2048x4096 0.116/38.5.
  - Qwen4 GDN state transposed `[layer][hv][i][j]` in q35_delta/q35_delta_ck/q35_delta_restore (thread j reads/writes consecutive j at fixed i; same per-thread arithmetic order -> bit-identical); qwen4exp GPU-vs-CPU test reads state transposed when comparing.
  - Qwen4 timings: gdn 25.0 -> ~13.0 ms; decode 57.1 -> **45.6 ms** (8 gen; prompt 225 -> 169 ms); 48-gen 42.5 ms. Ids/logits exact.
  - Qwen4 adaptive expert cache: slots from VK_EXT_memory_budget (free - 512 MiB reserve), capped so cache data < 4 GiB (MatRef.off/kernel w_byte_off are u32) -> 90 slots on 8 GiB; env INF_QWEN4_CACHE_SLOTS override; table-only upload via new `upload_bytes_at`; alloc fallback halves slots. 90 vs 64 slots in 48-gen: 42.5 vs 42.6 ms (neutral) -> MoE ~20 ms is launch overhead of ~570 small GEMVs/token, not expert DMA.
  - Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 -> 1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms; ids exact.
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Next: batched expert GEMV (grid z / per-expert weight offsets; 19 -> ~5 launches/layer) for Qwen4 MoE; Q5_K head factored/4-row on XT; Q6_K/IQ4_XS/BF16 small-matrix kernels; GPU batched prefill/verify.
- Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`); GPU IQ3_XXS read reaches the 126 GB/s copy ceiling.
  - `repack_iq3xxs_soa` (Muse `load_layer`): each IQ3_XXS row -> `[d: 2*nb][qs: 64*nb][gas: 32*nb]` in place (same bytes; nb 26/78/16 even -> 4-aligned; wk/wv Q4_K untouched; odd nb errors).
  - `gemv_iq3_soa.comp`: 256-thread WG (8 waves), 2 rows/wave sharing 8 vec4 x (16 rows/WG), LDS tables once/WG; 8 q3 index bytes = 2 u32 loads, aux = 1 u32 load (12 byte-word loads before); local `p0/p1` per 32-weight group matches generic sum grouping -> bit-identical; new ignored test `muse_iq3_soa_matches_generic` (0 diff in_dim 6656/19968/4096/1024).
  - `gemv_iq.comp` generic IQ kernel also 256-thread WG: 8 waves; pair path 16 rows/WG, single-row 8 rows/WG; `dispatch_gemv` grids updated (unit `total = out_dim.div_ceil(16)` for small/pair, `div_ceil(8)` for single-row).
  - `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1` (repack + SoA kernel).
  - Same-window bench N=200 generic -> SoA: gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s, +14.6%); down 0.509 -> 0.404 ms (100.0 -> 126.0, +26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6). Q4_K 0.680/109.9, Q5_K gate/up 0.891/102.5, Q5_K head 8.446/109.5 unchanged. m0 copy 125.77 GB/s -> IQ3_XXS at ceiling (old 105-112 was load/shift bound).
  - End-to-end default 31+GPU head (`r98b_verify all`): short16 225.7 ms/step (CPU 410.6 -> 1.82x, ids exact); 24-gen 222.8 exact; p2 231.2 exact; p2 lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; 220 tokens prompt 12.04 s, steps 224.8/231.4/236.6 (231.3 avg); short prof qkv 30-34, attn 16-19, ffn 155-180 (was 170-193), head 11.
  - Qwen4 after generic IQ 256-WG: ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712 exact; prompt 227.7 ms, decode 57.1 ms/step (399.8 ms/8 gen; prior 60.0).
  - Tests: cargo test --release --workspace green: engine 45 passed + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
  - Not yet from research: Q5_K head 4-row/factored (8.45 ms, 109.5 GB/s), Q4_K 256-WG/factored (109.9), split-head muse_attn, fused gate+up+SwiGLU, GPU batched prefill/verify (CPU prefill 15.8-18 tok/s), CPU spin pool, Qwen4 DLD/FR-Spec/MTP.
- Round 99: SWA ring wrap live-verified at ~2160 tokens + incremental KV sync for long-context speculation.
  - Hybrid p2 x40 prompt (2160 tokens, ctx 4096, default 31+GPU head): prompt 136.4 s (15.8 tok/s), steps pos 2161/2162/2163 = 332.8/277.7/283.1 ms (first includes full ring KV sync ~53 ms), qkv 60.3-61.6, attn 34.2-35.0, ffn 170-178, head 11.5-12.7; ids [200007,200022,140680,328]. CPU-only: prompt 155.1 s (13.9 tok/s), steps 464.2/457.5/461.9 (avg 461.6), same ids -> hybrid 1.62x steady, 1.14x prompt.
  - Ring geometry: pos 2161, cache_len 2048 -> start=114, s0=114; upload_kv_all staged tokens 114..2160 as ranges [114,2048)+[0,113) (2047 rows); qkprep wrote slot 2161%2048=113; muse_attn scanned 114..=2161 ring slots. Ring write/read/sync consistent across wrap.
  - 2k+ cost vs 973: qkv 60.6 vs 48.5 (+12 ms GPU attention), attn 34.5 vs 19.8 (+15 ms CPU-layer host attention).
  - `upload_kv_all(kc, vc, from, pos)`: SWA effective start = max(from, pos+1-cache_len); tokens staged in token order; runs split at ring wraps (<=2); full layers [from,pos); no-op when from>=pos. `sync_gpu_kv` passes from=gpu_kv_pos when valid <=pos (spec verify: only accepted draft rows), else 0 (prefill from scratch / threshold crossing / restore; gpu_kv_pos==MAX stale).
  - Ring prompt-lookup (ctx 4096, 2160-token prompt, --spec prompt --spec-k 4 --max-new 12): prompt 135.9 s; decode 4512.9 ms (376.1 ms/token), drafted 5 / accepted 1 (20%); ids [200007,200022,140680,328,76976,200023,954,7202,27756,92637,67072,1278] (first 4 = plain ring, greedy exact). First decode step pos=2161 327.9 ms (full 2161-token sync), subsequent decode steps 271.8-289.5 ms (delta sync); at 20% acceptance long-ctx prompt-lookup is slower than plain decode (376 vs ~280 ms/token) - verify still CPU.
  - Swap readiness: `Vulkan::new` scores name "6600"/AMD discrete -> RX 6600 XT auto-selected; VRAM fit reads VK_EXT_memory_budget at open; no 6600M constants. Expected XT uplift: GPU read ceiling 105-112 -> ~200-218 GB/s (desktop 6600 llm.asm), ~70 ms GPU portion of 239 ms short step -> ~35-45 ms (~205-215 ms/step), CPU layers (~165 ms) then bottleneck.
  - Research report `r99_research_ds4.md` added (DwarfStar: no Vulkan/Windows/IQ3_XXS, 23+ GiB models; MTP predictor cache-only prefill, 2/3-row chained verify, in-kernel GDN/KV snapshots, 98,304-token draft-head subset, DSpark scheduler, QSA radix top-k, ABBA/CI methodology).
  - Parity/tests: ring ids hybrid=CPU; short/24-gen/p2/lookup 14/14/DFlash 14/14 exact (r98b_verify all, slightly different window: 241.4/236.9/240.6, lookup 3085 ms, DFlash 2165 ms). Workspace green: engine 45 + 9 ignored, gguf 7, model 1, serve 6, tokenizer 2. Qwen4 untouched (Muse-only change; prior round re-verified).
- Round 98: batched Muse KV sync, parallel host attention/SiLU, metric fix, GPU bandwidth probe.
  - `muse_gpu.rs`: `upload_kv_all` replaces per-layer `upload_kv` (31x2 `upload_bytes` = 62 staging allocs/submits): one HOST_CACHED staging buffer (active K then V for all layers, filled via mapping) + one transfer submit with batched `cmd_copy_buffer`; SWA ring stages active tokens in token order and copies 1 range (`pos < cache_len`) or 2 wrapping slot ranges (`pos >= cache_len`); full layers contiguous prefix. `sync_gpu_kv` calls it once. First post-prefill step 1k 280.2 vs steady 255.9-260.0 ms (sync ~20-24 ms, was ~130); 220 tokens 249.9 vs 226.6-240.8 (~12-19 ms, was ~50).
  - `muse_cpu.rs`: `attention_heads` range refactor + `attention_par` (heads split over pool, `scores_par` = threads*max_ctx f32; falls back below 32*64*128 or `INF_MUSE_ATTN_PAR=0`; bit-identical, test `attention_par_matches_serial`); parallel CPU-layer SiLU*up (`INF_MUSE_SILU_PAR=0`); 1k `INF_MUSE_ATTN_PAR=0` attn 31.4-34.8 -> 19.3-20.3 ms. Cleanup: removed rejected gather/pair kernels; `microbench_iq3_row` ignored diagnostic kept (row/batch1/dispatch; dispatch 28.1 us at 16t, 15.7 us at 12t).
  - `main.rs`: `decode_steps(tokens, spec)` = N-1 non-spec else N; run/bench `decode_step avg`, `ms/tok`, `gen t/s`, JSON `decode_tps`/`ms_per_token` (adds `decode_steps`). Round-97 numbers restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563, long 316.4 vs CPU 437.9, bench 241-258; llama 633.7/200-216 unchanged.
  - Quiet-window measurements: short 16-gen 238.5 ms/step (prompt 996 ms) vs CPU 409.1 (prompt 1182) = 1.71x; 24-gen 241.0; p2 238.8 (prompt 3166); prompt-lookup 14/14 2929 ms; DFlash k14 14/14 2009 ms vs CPU-only 2017 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x), prefill 9.7 vs 9.0 tok/s; 220 tokens steps 249.9/226.6/240.8 vs CPU 412.4/414.3/411.8 (1.72x), prompt 12.17 vs 12.13 s; 970 tokens prompt 55.02 vs 55.33 s, steps 280.2/255.9/260.0 vs CPU 422.9/427.5/426.4 (1.60x), ids [200007,200022,140680,328]. `INF_MUSE_ATTN_PAR=0` 1k steps 294.0/258.4/273.0.
  - Negative/rejected: `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble LDS table slower (gate/up 0.476 -> 0.565 ms, down 0.510 -> 0.534); db hoist 0.476 -> 0.497 / 0.510 -> 0.547; CPU `vpgatherdd` 18-23 GB/s vs 22-27; CPU 2-row pair 3.77 vs 3.77 ms; all reverted/removed.
  - GPU ceiling probe (`INF_MUSE_GPU_BENCH_N`): IQ3_XXS gate/up 104-107 GB/s, down 99-100, Q4_K 109, Q5_K 102-103, Q5_K head 111-112, unchanged at 1000 iters -> ~105-112 GB/s effective device read ceiling currently on this 6600M (~224 spec; desktop 6600 llm.asm 197-218). `llm.asm` report `r99_research_llm_asm.md`, aidevgen `r99_research_aidevgen.md`, prior art `r99_research_prior_art.md`.
  - Parity: short16/24-gen/p2/DFlash/lookup exact; 220/1k ids match CPU; Qwen4 re-verified (ids [11751,13,561,6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712, prompt 221.7 ms / 60.0 ms step). Workspace green: engine 45 + 9 ignored (new ignored `microbench_iq3_row`), gguf 7, model 1, serve 6, tokenizer 2. Details `tools/ref/round98_handoff.md`.
- Round 97: GPU attention + VRAM KV for Muse offloaded layers (`muse_qkprep`/`muse_attn`).
  - Shaders: `muse_qkprep.comp` (per q/kv head: RMSNorm + NORM-RoPE on SWA + K/V write to
    VRAM cache [cache_len][n_kv][hd] + host kout/vout; SWA ring `pos % cache_len`, full
    `pos`); `muse_attn.comp` (per q head: GQA mapping, online softmax, causal/SWA range,
    sigmoid output gate). `FwdKernels` gains `muse_qkprep` (10 bindings, push 32) and
    `muse_attn` (5 bindings, push 28).
  - `MuseGpu`: per-layer VRAM KV (4 MB/SWA layer at ctx 4096 / 8 MB/full) + q/k-norm
    weights; `qkv_attn_wo` = one submit (qkv GEMVs -> qkprep -> attn -> wo; device
    q/k/v/gate/attn, host proj/kout/vout); host KV written every token; `upload_kv`
    syncs the host prefix in ring order when the VRAM cache is stale (prefill, threshold
    crossing, verify rollback, snapshot restore); `qkv_host`/`wo_host` are the short-ctx
    host path.
  - Dual path: `INF_MUSE_GPU_ATTN_MIN` default 64 (`=0` disables, `=n` overrides); below
    it host attention (round-96 numerics), at/above it GPU attention. `gpu_kv_pos` tracks
    validity; host-mode steps mark it stale so crossing the threshold uploads once.
  - Head-first greedy fit for requested `ngl <= 32` (reserve GPU head first, then layers)
    restores default 31 + GPU head under a tight budget; `--ngl 40` fills layers first
    (36 + CPU head at ctx 4096 with VRAM KV).
  - Long ctx (~970 tokens, p2 x18): CPU 328.4 ms/step (prompt 59.2 s) vs hybrid default
    237.3 ms/step (prompt 58.1 s) = 1.38x, ids match [200007,200022,140680]. ~220 tokens:
    hybrid 234-260 ms/step (qkv 42-44, attn 17-19 for CPU layers, ffn 189-211, head 10.3);
    CPU 438-455 in the earlier noisy window. Bench short ctx: 233-250 ms/tok (4.14 t/s)
    vs CPU 417-458 (2.28 t/s) ~1.8x; --ngl 40 (36+CPU head) 231-232 ms/tok.
  - Short 16-gen 247-255 ms/step; 24-gen 254 ms/step (CPU 536 round-96 window); p2 251;
    DFlash 14/14 exact 2403 ms (verify CPU); prompt-lookup 14/14 exact 3183 ms (199
    ms/step); serve "Paris. The capital of Italy is Rome" 2754 ms cold.
  - Parity: host path (<64 tok) exact round-96 ids on short 16, 24-gen, p2, DFlash,
    prompt-lookup, serve; GPU path matched CPU ids at 220 and 970 tokens. All-GPU-attention
    (no threshold) flipped 24-gen token 18; threshold keeps short checks exact. `--ngl 0`
    is the strict reference.
  - Qwen4 re-verified on moved path (`S:\qwen4\qwen4-35b-iq3\`): ids [11751,13,561,
    6511,314,9338,369,11751], logits 17.591295/16.203796/16.121712, prompt 250.6 ms /
    decode 54.4 ms. Workspace green: engine 44 + 8 ignored; gguf 7; model 1; serve 6;
    tokenizer 2. Details `tools/ref/round97_handoff.md`.
 — 2-row IQ3_XXS, greedy VRAM fit, AVX2 attention, Q8_K-aligned GPU inputs.
  - `gemv_iq.comp`: IQ3_XXS large in_dim (`> 512`) processes 2 rows/wave with the
    x slice loaded once (`iq3xxs_pair`, `subgroupAdd` per row); 4-row was slower
    (register pressure). Bench: gate/up 0.72 -> 0.48 ms (71 -> 106 GB/s), down
    0.86 -> 0.51 ms (59 -> 101 GB/s), wq 0.31 -> 0.14 ms; Q5_K head 8.3 ms.
  - `MuseGpu::open` greedy fit: allocate layers until a layer allocation fails,
    then head only if it still fits; single pass, no repeated rejected uploads.
    Session default back to 31 (31+GPU head when it fits) for id parity; `--ngl 40`
    requests max layers (37 + CPU head on an empty 8 GiB card).
  - `muse_cpu.rs` AVX2/FMA attention (`attention_avx2`, unit test vs scalar
    <2e-5): ctx ~220 CPU attention 57 -> 37 ms, CPU decode 490 -> 440, hybrid
    38 layers 300 -> 238; prompt prefill 14.2-16.6 -> 13.3 s. rmsnorm AVX2 was
    tried and reverted (shifted 24-gen token 20 near-tie, no speed gain).
  - `q8k_dequant`/`gpu_input`: feed GPU GEMVs the same Q8_K-quantized-then-
    dequantized activations the CPU kernels use; `INF_MUSE_Q8K=0` = raw f32.
    Default 31 matches CPU ids on short 16, p2 16, 24-gen, DFlash 14/14,
    prompt-lookup 15/15, serve "Italy is Rome". `--ngl 40` (37) flips short token
    6 (France vs Italy) and 24-gen token 18; `r97_scan.py` records the split
    matrix. Strict parity reference = `--ngl 0`.
  - Measurements: bench (7.3 GiB free) CPU 414-424 vs default 234-237 ms/tok
    (1.78x), `--ngl 40` 230-239 (1.80x); under ~4 GiB free default -> 19 layers
    + CPU head 362-405 vs CPU 489-519 (1.32x). Runs: default short 16-gen
    251.5 ms/step, 24-gen 259.8-275.4, p2 249.9; `--ngl 40` 230-233; long ctx
    (~220 tok) CPU 438-455 vs default 250-270 / 38 layers 234-242. llama
    b13171 `-ngl 31`: 200-216 ms/step in its quiet window (noisy later).
  - Qwen4: 2-row IQ3_XXS shader re-verified via `run` on moved model path
    (`S:\qwen4\qwen4-35b-iq3\`): ids + logits unchanged (17.591295/16.203796/
    16.121712; cold prompt 234.5 ms, decode 53.3 ms). Workspace tests green
    (engine 44 + 8 ignored; gguf 7; model 1; serve 6; tokenizer 2).
    Details `tools/ref/round96_handoff.md`.

  - `muse_gpu.rs`: first `ngl` decoder layers offloaded to Vulkan — per-layer packed
    VRAM buffer (185.8 MB: wq/wgate/wo IQ3_XXS, wk/wv Q4_K, ffn_gate/up/down IQ3_XXS,
    IQ tables appended), 3 submits/layer (qkv -> host attention -> wo -> host FFN norm
    -> gate/up + silu_mul + down), persistent I/O mappings; optional 924.6 MB Q5_K head
    (202048x6656, ~8.3 ms GPU vs ~28-30 ms CPU).
  - `muse_cpu.rs`: `new_with_ngl`, `--ngl` (default 31 auto, 0 = CPU-only), auto
    fallback (same split with CPU head -> ngl-4, ngl-8 ... down to 8, retry first attempt
    once after 350 ms); host attention/qk-norm/RoPE/f32 KV/snapshots; CPU batched
    prefill and CPU spec verify unchanged; `INF_MUSE_GPU_HEAD=0` keeps head on CPU.
  - `gemv_iq.comp`: IQ3_XXS ksigns+grid tables in LDS per workgroup; ~107 GB/s
    effective on Muse FFN matrices (was ~50-59); Qwen4 GPU oracle re-verified.
  - Measurements: CPU-only run 450-460 ms/step, bench 490-547 ms/tok; hybrid --ngl 31
    + GPU head 251-257 ms/step (run) / 278-281 ms/tok (bench) with VRAM free; --ngl 36
    + CPU head 247 ms/step; 24-gen --ngl 32 277 ms vs CPU 433 ms (1.57x); VRAM busy
    (~2.3 GiB Chrome/Steam) -> auto 27 layers + CPU head, bench 326-334 ms/tok (1.64x
    vs CPU bench same window). llama -ngl 31 = 200-216 ms/step (still ~1.25-1.35x
    faster decode); prompt comparable/faster.
  - Correctness: short ids exact for ngl 0/4/8/16/24/28/31/32/36 and CPU/GPU head;
    24-gen greedy ids 24/24; p2 DFlash ids exact; prompt-lookup 15/15; serve req
    3271/1994 ms; tests green. Details `docs/MUSE_LAYER_OFFLOAD.md`,
    `tools/ref/round95_handoff.md`.

  - Parsed blk.40 from the GGUF: 29 tensors = complete MTP QSA layer (Q4_K
    attn + 256 Q4_K experts + Q4_K shared + mHC Q4_K + BF16 indexer) plus
    nextn eh_proj [4096,2048] Q4_K, enorm [2048], hnorm [8192] (one RMS over
    hc*hidden on Qwen4), hc_head_norm [8192], hc_head_down [8192,256],
    hc_head_up [256,8192].
  - Reference math (tandem graph_mtp): hnorm+enorm -> concat 4096 -> eh_proj
    per hc stream -> full QSA layer with its own state -> head mix -> shared
    lm_head; h_nextn feeds next draft.
  - Draft cost ~3.2-3.7 ms/token; sequential verify = 40.8 ms/token -> no win;
    batched verify needs multi-token kernels for all quant types, per-token
    GDN/QSA state updates, state snapshot/rollback, 41st-layer MTP engine,
    CLI integration -> 3-5 rounds, expected 1.2-1.35x greedy decode. Prompt
    batching needs the same batched forward. Documented in
    docs/QWEN4_MTP_PREFILL_ASSESSMENT.md; no code added.
  - BF16 PLE key/value probe: logits unchanged to 6 dp but no gain (PLE stayed
    ~0.98 ms; warm 228-229 ms/40.9-41.0 ms) -> reverted.
  - INF_GEMV_R4=0: 41.2 ms vs 41.1 ms -> r4 not a limiter; Q5_K/Q6_K/IQ r4 not
    pursued; quant GEMV is dequant/conversion-bound (~30-40 GB/s vs BF16 head
    ~200 GB/s).
  - Baseline re-confirmed after revert: warm prompt 230.0-231.5 ms (bench
    runs 1-2), decode 40.8-40.9 ms/step; run0 prompt 400.2 ms. No code changes
    vs round 93 (562e4bc).

### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)

**Goal.** Add inference support for the local Muse-Glimmer model
(`S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`; 10.67 GiB, 731
tensors, arch `muse-glimmer`): 52 layers, hidden 6656, FFN 19968, GQA 32 Q /
2 KV heads x 128, vocab 202048, 3:1 SWA 2048 / NoPE pattern, gated attention,
post norms eps 1e-8, final logit_scale `0.196116138`, tanh softcap 20; weights
IQ3_XXS (body) / Q4_K (K,V) / Q5_K (head) / IQ3_S (embedding) / F32 norms. The
10.7 GiB file does not fit the 8 GiB RX 6600M, so this round implements the
text decoder as a CPU backend; vision (`mmproj`) and DFlash2 are out of scope.

**Implemented (round 70).**

- `crates/inferdna2-model/src/lib.rs`: `MuseConfig` and
  `ModelConfig.muse` (`attention.sliding_window`,
  `attention.sliding_window_pattern` length 52, `post_norm_eps`, `logit_scale`,
  `final_logit_softcapping`).
- `crates/inferdna2-tokenizer/src/lib.rs`: `tokenizer.ggml.pre = llama4`
  selects the `LLAMA4_PRETOKENIZER` regex; GPT-2 `add_bos_token` prepends BOS
  (200000), `eot_token_id` (200008) preferred over `<|im_end|>`; chat template
  `generation`/`endgeneration` tags stripped, `.get('key')` and
  `raise_exception` rewritten. `llama-tokenize` probes match exactly (BOS,
  whitespace, contractions, numbers, code, specials).
- `crates/inferdna2-engine/src/muse_cpu.rs` (new): `MuseCpu` owns mmap weights,
  a worker pool (`MusePool`), f32 K+V KV caches `[52][2][ctx][128]`
  (~208 MiB each, ~416 MiB total at 4096), and per-token scratch. Kernels: Q8_K quantizer matching ggml
  `quantize_row_q8_K_ref`; IQ3_XXS x Q8_K AVX2 (`maddubs`/`madd`, grid/sign
  tables, 0.25 scale) + scalar; Q4_K x f32 AVX2/scalar; Q5_K x Q8_K AVX2/scalar
  (qh bit planes, shuffled scales, bsums/min); IQ3_S embedding row dequant.
  Math: weightless input RMSNorm; per-head qk-norm; **NORM RoPE** (consecutive
  pairs, theta 500000) only on SWA layers (llama.cpp returns
  `LLAMA_ROPE_TYPE_NORM` for `LLM_ARCH_MUSE_GLIMMER`; full-attention layers are
  NoPE); causal GQA softmax with SWA window 2048; sigmoid output gate
  `sigmoid(wgate @ normed) * attn`; SwiGLU (`silu(gate)*up`); post-attn and
  post-FFN RMSNorm eps 1e-8; final RMSNorm + Q5_K head + logit_scale + tanh
  softcap. Unit tests compare Q8_K round-trip, IQ3_XXS AVX2 and 4-token M4
  kernel against scalar/dequant, Q5_K AVX2 against dequant, Q4_K AVX2 against
  scalar (all pass).
- Batched prompt prefill: `prefill` splits into layer-major chunks of up to 16
  tokens (`INF_MUSE_BATCH`; 0/1 restores token-by-token) and runs projections /
  FFN over the chunk with one weight pass, storing KV per position and running
  per-token causal attention. New 4-token `iq3xxs_dot_q8k_m4_avx2` decodes
  each 64-weight block's grid/sign/scale once for four tokens and reuses it for
  the per-token q8 dot. Decode stays token-by-token (`forward_one`).
- Windows 11 EcoQoS: `disable_power_throttling()` calls
  `SetProcessInformation(..., ProcessPowerThrottling, {Version=1,
  ControlMask=EXECUTION_SPEED, StateMask=0})` (same approach as tandem
  llama-moe-cache / ggml). Without it the windowless process collapses from
  ~8 busy cores to ~2 after ~3 s wall even though all 16 workers are runnable:
  observed `Get-Process CPU` 6.2 CPU-s per 0.6 s -> 1.1 CPU-s per 0.6 s; static
  microbench without sync ran 4.45 s steady; delaying thread start 4 s made it
  slow from the first iteration; a 240-iteration IQ3 loop slowed at elapsed
  ~2.9 s. After disabling EcoQoS, engine decode is stable (~444 ms/forward)
  and llama-like. `INF_MUSE_ECOQOS=1` leaves Windows' default for diagnosis.
- `runner.rs` (`Runner::MuseCpu`, kv_format F16 reporting, chunk_size 16,
  prefill/decode/logits; spec rejected, snapshots unsupported),
  `inferdna2-serve/session.rs` (Muse backend selection, kv F16, `is_muse`
  rejects `--spec`, `emit_candidate` stops on eos 200001 / eot 200008 while
  `<|eom|>` 200007 continues), CLI `run/chat/bench/serve` help + backend line.
- `capabilities.rs`: Muse cards for embedding/residual/attn/head/state.kv/
  snapshot(Generic)/schedule.prompt/engine.forward(Fast) plus
  `multimodal.vision` (Missing) and `schedule.spec` DFlash2 (Missing); `flow`
  shows 10 text-decoder steps and the two multimodal/spec gaps.
- Docs/help: README, M6 2.74, STRETCH_STATUS section 7, REQUIREMENTS,
  IMPLEMENTATION_PLAN, ARCHITECTURE ADR-12, ENGINE_FLOW section 7,
  m6_validation round 70, `tools/ref/round70_handoff.md`.

**Measurements (same window, greedy, 16 logical threads default; llama.cpp
b13413 CPU `-ngl 0 -t 8`).**

| Run | Ours | llama.cpp CPU same window |
|---|---|---|
| Short prompt "The capital of France is" (6 prompt tok) | prompt **1696 ms** (3.5 t/s) | prompt 1838 ms (306 ms/tok, 3.26 t/s) |
| Short, 8 gen | gen 3113 ms = 7 forwards -> **~445 ms/forward** (CLI avg 389 ms/tok) | eval 2741 ms / 7 = 391.5 ms/forward (2.55 t/s) |
| p2 55-token prompt (trimmed `bench_p2`) | prompt **9089 ms** (165 ms/tok) | prompt 2872 ms (52.2 ms/tok, 19.15 t/s) |
| p2, 16 gen | gen 7266 ms = 15 forwards -> **~484 ms/forward** (CLI avg 454 ms/tok) | eval 5969 ms / 15 = 397.9 ms/forward (2.51 t/s) |
| Chat "Hello" default template (142 prompt tok) | prompt 22706 ms (6.3 t/s), 24 gen 10624 ms; coherent `to=self` reasoning | not run same window (~7.4 s at 52 ms/tok) |
| Serve `/v1/completions` "The capital of France is" max_tokens 8 | HTTP 200 " Paris. The capital of Italy is Rome", finish=length, 6/8 tokens | - |

- Short prompt: ours 1.08x faster than llama; p2 prompt 3.16x slower. Reason:
  llama's prompt path uses tiled GEMM (roughly 1 TFLOPS effective); our M4
  IQ3 kernel reaches ~386 GFLOPS (19968x6656 IQ3 matvec: 0.70 ms/token at m=4/8/16
  vs 1.87 ms/token with the single-token kernel), so prefill is compute-bound
  (~147 ms/token compute + ~25 ms weight streaming amortized at chunk 16);
  decode is memory-bound (~23 vs 27 GB/s). Batched M4 cut the p2 prompt from
  23.8 s (433 ms/tok) to 9.09 s (165 ms/tok), 2.6x; short 2.94 -> 1.70 s.
- Thread sweep (`INF_MUSE_THREADS`, short prompt, EcoQoS off): 8 -> 564 ms/step
  reported avg, 12 -> 445, 16 -> 392, 20 -> 451; default changed from
  avail/2 to `avail.clamp(1,16)` (all 16 logical CPUs here).
- `decode_step avg` printed by CLI = `decode_ms / generated.len()`, so 8 gen ->
  389 ms while 7 decode forwards -> 445 ms/forward; p2 16 gen -> 454 avg vs
  ~484/forward. LLama reports per eval run (7/15) directly.
- Prefill profile (`INF_MUSE_PROF=1`, 8-thread run before EcoQoS fix):
  pos0 ~0.74-1.03 s cold (page-in), then ~0.44 s/token at 16 threads
  (qkv ~58 ms, attn ~27 ms, ffn ~326 ms, head ~30 ms).

**Correctness.**

- Short 8-gen greedy ids exact vs llama: `[13796,26,589,7963,323,26049,373,30827]`
  (" Paris. The capital of Italy is Rome").
- p2 16-gen greedy ids exact vs llama:
  `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`.
- Teacher-forced top logprobs close to llama (`INF_MUSE_TOP=1` during
  development, removed from final code): pos0 `15=-0.476` vs `-0.469`;
  pos1 `5942=-2.764` vs `-2.776`; pos5 `13796=-0.512` vs `-0.506`; pos6
  `26=-0.571` vs `-0.577`; pos8 `7963=-0.433` vs `-0.414`; pos9 `323=-0.013` vs
  `-0.013`.
- Two bugs found while validating: (1) initial NEOX half-split RoPE produced
  "Paris. The capital of France is..." vs llama "Italy" and top-1 gap growing
  with position; Muse uses NORM consecutive-pair RoPE (SWA layers only) ->
  fixed; (2) M4 kernel initially omitted the `i*QK_K` q8 block offset ->
  degenerate output; added an M4-vs-four-single-dots unit assertion -> fixed.
- Tokenizer probes match `llama-tokenize`; chat renders the real 142-token
  default xhigh template and produces coherent reasoning (`to=self` format);
  serve returns the same completion as `run`.
- `cargo test --release --workspace`: pass; engine 28 tests (24 + 4 Muse
  unit tests), gguf 7, model 1, serve 4, tokenizer 1. `flow` on Muse exits 0.

**Honest limits.**

- Vision (`mmproj-muse-glimmer-1.5-30b-f16.gguf`) is not implemented; flow
  reports `multimodal.vision missing`.
- DFlash2 / MTP draft head is not implemented; `--spec` was rejected on Muse
  in round 70 (`schedule.spec missing` in flow). Prompt-lookup speculation
  (`--spec prompt`, greedy) was added in round 73 (see 2.77).
- Snapshots: not supported in round 70 (state.snapshot generic, full re-prefill);
  round 71 added full KV snapshots + chat/serve prefix reuse (see 2.75).
- CPU only (no Vulkan/hybrid Muse path); 16 threads, ~2.2 t/s decode (per
  forward), prompt 3.2x slower than llama's tiled GEMM on 54 tokens.
- KV storage is f32 but reported as F16 (consistent with qwen35 CPU paths;
  `--kv` ignored).
- Round 69 qwen35moe grouped-MoE changes remain opt-in (`INF_Q35MOE_GROUP=1`)
  and unverified; this round does not alter qwen35moe defaults.

### 2.75 Round 71: Muse shared-decode prefill + KV snapshots / prefix reuse

**Goals.** (1) narrow the 3.2x prompt-compute gap from round 70 without a full
tiled GEMM; (2) make Muse usable in multi-turn chat/serve by adding KV state
snapshots and prefix reuse (round 70 had none).

**Prompt kernel (many-token shared decode).**

- `muse_cpu.rs::iq3xxs_dot_q8k_many_avx2` (1..=16 tokens): for each 256-weight
  block, decode the four 64-weight groups once into stack vectors (grid LUT,
  sign LUT, scale), then for each token load q8, apply signs, `maddubs`+`madd`
  and add the 8 int32 lanes into a per-token `__m256` float accumulator
  (`cvtepi32_ps` + FMA with `d_iq3*d_q8`). `hsum` runs once per row/token at the
  end instead of per block. `gemm_iq3xxs_batch` uses the many kernel for
  16-token groups (remainder single); `INF_MUSE_M4=1` selects the round-70
  4-token kernel for A/B. Unit test `iq3xxs_avx2_matches_scalar` now also checks
  a 7-token many-vs-seven-single-dots comparison.
- Rejected variant: pre-applying signs to weights and XOR-shifting q8 to unsigned
  with a `128*sum(weights)` correction was 9.4-9.6 s on the p2 prompt (slower;
  extra stack/correction work) and was reverted.
- Measured same window (p2 55-token prompt, `--max-new 1`, 16 threads;
  interleaved A/B): many **7822.1 / 7082.5 / 7313.4 ms** (median 7822.1) vs M4
  **10000.4 / 9458.9 / 9422.6 ms** (median 10000.4) = **1.28x / -21.8%**.
  Final p2 16-gen run: prompt **7269.7 ms** (7.6 t/s) vs round-70 9088.8 ms;
  short 6-token prompt **1383.5 ms** (4.3 t/s) vs round-70 1696.4 ms; short
  8-gen ids `[13796,26,589,7963,323,26049,373,30827]` and p2 16-gen ids exact;
  decode unchanged (~460 ms CLI avg for 16 gen = ~490 ms/forward for 15
  forwards). `INF_MUSE_THREADS` 16 remains best.

**Snapshots / prefix reuse.**

- `MuseCpu::snapshot_state`: header `MUSE` + pos u32 + max_ctx u32, then for
  each layer and KV head the K and V prefix `[0..pos][128]` as raw f32. Size
  is 106,496 B/token (~104 KiB): pos 6 = 638,988 B, pos 16 = 1,703,948 B,
  pos 142 = 15,122,444 B, pos 163 = 17,358,860 B, ~416 MiB (K+V) at pos 4096.
- `MuseCpu::restore_state`: validates magic/ctx/size, copies K/V prefixes back
  and sets `pos`; logits are stored separately by Session.
- `MuseCpu::prefill_with_snapshots`: splits the suffix at requested offsets,
  prefills each segment with the same batched chunked path (a snapshot boundary
  does not force token-by-token), returns `(absolute pos, snapshot)`.
- Runner: `supports_state_snapshot` true for Muse; `snapshot_state`,
  `restore_state`, `prefill_with_snapshots` arms; error message updated.
- Session: snapshot/prefix-reuse path enabled when the runner supports state
  snapshots (Muse); `assistant_header_ends` now takes the arch and uses
  `<|start|>assistant` for Muse (strips GPT-2 BOS from the marker; ChatML
  sequence unchanged for qwen35/qwen35moe).
- Capabilities: Muse `state.snapshot` card -> Fast; `state.kv` note corrected
  to ~208 MiB per K/V (~416 MiB K+V) at 4096; `flow` now reports only vision
  and DFlash2 gaps.
- Validation (serve, `INF_SNAP_DEBUG=1`):
  - Identical prompt "The capital of France is" (6 tok): first call prompt
    1584 ms; second restores pos 6 in 0.1 ms, **6 cached / 0 new / 0 ms
    prompt**, same text " Paris. The capital of Italy is Rome"; wall 1612 vs
    3189 ms.
  - Extended prompt (13 tok shared first 9): restores pos 9, **9 cached / 4
    new / 873 ms prompt**, same continuation " Berlin. The capital...".
  - Multi-turn chat (Hello / How are you? / What is 2+2?, max_tokens=4):
    turn1 142 new, 20.5 s prompt (wall 22.1 s); turn2 **142 cached / 21 new**,
    3.68 s prompt (wall 5.34 s); turn3 **163 cached / 24 new**, 3.57 s prompt
    (wall 5.24 s). Snapshot saves 1.5-3.8 ms (15-20 MB), restore 1.4-1.6 ms.
  - Round-70 longer chat generation remains coherent (`to=self<|message|>...`
    reasoning format); the short snapshot test used max_tokens=4.

**Honest limits.**

- Prompt still **2.5-2.7x slower** than llama CPU tiled GEMM (7.1-7.8 s vs
  2.87 s for 55 tokens): tiled GEMM or an M8/M16 register-tiled kernel is the
  next lever; decode is near memory bandwidth (~490 vs 398 ms/forward).
- Snapshot memory: 106,496 B/token; with `INF_SNAP_KEEP=8` at ctx 4096 the
  session could hold several hundred MiB to ~3.3 GiB of snapshots in RAM.
  Snapshots are in-process raw f32 only (no persistence/compression/versioning)
  and restore requires the same `max_ctx`.
- Vision mmproj: CLIP encoder, 810 tensors, 3.67 GiB, image 896/patch 14,
  hidden 1536, 50 blocks, 16 heads, spatial merge 2, projector
  `muse-glimmer-1.5` -> 6656; not wired (flow `multimodal.vision missing`).
- DFlash2: needs a DFlash2 draft GGUF with dflash conv/selector metadata (see
  `src/models/dflash2.cpp`: `dflash_selector_rank`, `dflash_block_size`,
  `dflash_selector_top_k`, `dflash_conv_kernel_size/group_size`); the local
  `dflash-*` files are for Nemotron/Qwen3.5-4B, not Muse. `--spec` remains
  rejected (`schedule.spec missing`).
- Round 69 qwen35moe grouped-MoE work remains opt-in/unverified; unchanged.

### 2.76 Round 72: prompt-kernel experiment + feasibility probes

**Prompt kernel experiment (not landed).** A tiled-style row kernel for IQ3_XXS
x Q8_K was prototyped to attack the 2.5-2.7x prompt gap from round 71:

- Microbench (`cargo test --release -p inferdna2-engine microbench_iq3_batch --
  --ignored --nocapture`, matrix 19968x6656, m=16 tokens, 16 threads,
  `INF_MUSE_MICRO_M/ROWS/ITERS`): many kernel ~0.69-0.76 ms/token (349-387
  GFLOPS); M4 ~0.97-1.24 ms/token; machine was heavily loaded (GW2 game using
  CPU since 22:00, ~20% variance), so use ratios within a window.
- Tiled-lite: decode each 256-weight block once per row into signed-byte weights
  + per-32 scale vectors, pre-bias q8 activations (`q8+128`), 8 named int
  accumulators per token group, one correction vector per block, explicit
  8-token dots; 0.96-1.21 ms/token (slower than many; LLVM kept spilling even
  after named registers + black_box loop). A correctness test vs singles passed,
  but full-model logits drifted 0.05-0.1 and ranks 3/4 swapped (16-token p2)
  because pre-biased/corrected accumulation order differs. Rejected and removed;
  many kernel stays default (`INF_MUSE_M4=1` only for A/B).
- Note: during the experiment a WIP default-tiled build briefly produced repeated
  `200007` tokens; a prompt whose generated stream contains reasoning/stop
  markers can end at a literal `<|eom|>`/eos stop. That was the stale
  experimental binary, not the many kernel.

**Vision probe** (`round72_vision_probe.md`, logs `r72_vision_*`):
- Local llama.cpp b13413 fails to load the Muse 1.5 mmproj:
  `load_hparams: unknown projector type: muse-glimmer-1.5` (only knows 1.0
  `muse-glimmer`; `--override-kv` does not reach `mtmd_init_from_file`).
- Official CPU build b13565 (commit 223a76a1f, downloaded to
  `tools/ref/r72_vision_llama/b13565`)
  loads it: `-dev none -ngl 0 --no-mmproj-offload` on an 896x896 red/blue/white
  test image encodes in **47-63 s** and answers correctly ("red, blue, white";
  layout description). That is CPU ViT ~15.4 TFLOPs for 1024 image embeddings.
- mmproj: 3.67 GiB, 810 tensors: `mm.0 [6144,4096]`, `mm.1 [4096,4096]`,
  `mm.2 [4096,6656]`; patch weights `v.patch_embd.weight` and `.1`
  `[14,14,3,1536]` (conv2d w0+w1 fold), `v.position_embd [1536,1024]`
  (32x32, bilinear per patch grid, no W/H swap in 1.5), pre/post LN eps 1e-5,
  50 blocks `{attn_q/k/v/out,ffn_up/down,ln1/ln2}` (hidden 1536, heads 16x96,
  FFN 8960), 2D RoPE interleaved pairs (dims 0-47 x+1, 48-95 y+1, theta 10000),
  non-causal attention, 37 window layers (32x32-patch windows) / 13 global
  (`il==49` or `(il+1)%4==0`), LayerNorm, GELU-erf, pixel-shuffle 2x2 ->
  6144 (`out[4*c+s]` order), mm0->gelu->mm1->gelu->mm2 -> 6656, then weightless
  RMSNorm eps 1e-5 as for token embeddings.
- Preprocessing: RGB, `smart_resize(H,W, patch_hw=28, max_tokens=1024)`,
  stretch resize with PIL LANCZOS antialias, rescale 1/255, normalize 0.5;
  patchify 14x14, temporal=2 duplicated. 896x896 -> 4096 ViT tokens -> **1024
  image embeddings** of 6656; wide 896x448 -> 512. Chat template emits one
  `<|patch|>` (200092) per image; HF/llama expand to `<|image_start|>` (200080) +
  N x `<|patch|>` + `<|image_end|>` (200081); `<|image|>` (200090) unused by the
  template. `inferdna2 tok` round-trips all these ids.
- Plan in report: new `muse_vision.rs` CPU ViT + mmproj loader, image decode
  (no PNG/JPEG crate currently in workspace), smart_resize/Lanczos/normalize,
  fold patch weights, 32x32 window attention, pixel-shuffle/adapter/RMSNorm,
  expand image markers and feed image vectors at consecutive text positions
  (skip token_embd lookup, apply weightless RMSNorm), validate against b13565
  debug dumps (`llama-mtmd-debug`) and deterministic captions. Not landed.

**DFlash2 / speculation probe** (`round72_spec_probe.md`, logs `r72_spec_*`):
- Local `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (5 layers, hidden 2560,
  target_layers [6,12,18,24,36]) and `Qwen3.5-4B-DFlash-Q8_0.gguf` (6 layers,
  hidden 2560, target_layers [2..30]) are DFlash1 drafts for other models, not
  Muse and not DFlash2 (no selector/conv tensors).
- Muse target GGUF has no target_layers/dflash keys; taps come from the draft.
  A Muse-Glimmer-1.5 DFlash2 drafter is published: `meta-models/Muse-Glimmer-
  1.5-30B-assistant` (DFlash2DraftModel, 5 layers hidden 6656, block 16,
  mask 201818, target_layer_ids [1,13,25,37,49], conv 2/16, selector rank 256 /
  top-k 16) and GGUF sidecars (`unsloth/Muse-Glimmer-1.5-30B-GGUF` Q8_0 2.96 GB /
  Q4_K_M 1.88 GB; `AtomicChat/...` Q8_0/Q4_0). **Blocked on a new runtime**
  (dflash arch loader, encoder/conv/selector, non-causal draft block, target
  head over block rows, KV injection); local `--spec draft` only loads dense
  `Runner::Dense` and no asset is downloaded. Not started (needs ~2-3 GB
  download + a dedicated round; open questions in report).

### 2.77 Round 73: Muse prompt-lookup speculative decoding

**Implementation.**
- `MuseCpu::verify_drafts(drafts)`: validates k<=16, feeds drafts as one
  `forward_chunk_opts(..., all_logits=true)` pass (same batched layer-major
  path; causal mask/SWA per position is naturally correct because attention at
  position p reads only keys <= p), then computes `head_from_x` at every token
  position and returns `logits_after_draft[i]` (logits for the token after
  draft i). KV for all drafts is appended; `pos += k`. No new field added to
  snapshots. `forward_chunk` refactored to `forward_chunk_opts(tokens,
  want_last, all_logits)`; `verify_logits` scratch field on `MuseCpu`.
- `Runner::MuseCpu` verify arm forwards to `verify_drafts`; `Session::open`
  allows Muse `Off|Prompt|Auto` (Auto only without `--draft`), rejects
  `Draft`/`Mtp`/`Auto --draft` with "muse-glimmer CPU supports only --spec
  prompt (greedy; no draft model/MTP)"; the CPU-backend rejection is narrowed
  to `Qwen35Cpu`; spec loop clamps `k_eff` to `ctx - kv_tokens.len()`.
- **End-snapshot logits fix**: after speculative rollback the Session sets local
  `logits = keep_drafts==0 ? pre-verify logits : lds[keep_drafts-1]` and the
  end snapshot stores that local `logits` (not `runner.last_logits`, which may
  still point at the last rejected draft or a stop token). Prevents a wrong
  end-snapshot restore after partial acceptance / stop-in-draft for Muse and
  any backend with batched verify.
- Capabilities: new Muse `schedule.spec_prompt` Fast card / flow step
  (`spec_prompt`), Muse `engine.forward` notes updated, DFlash2 gap stays
  Missing; flow now 11 fast steps + vision/dflash2 gaps. CLI help/backend line
  updated; `--spec-k` default 4, adaptive to 8 on full acceptance; ngram 3.

**Correctness / edge tests** (CLI, `--token-ids`, greedy):
- p2 16-gen ids exact vs baseline for k4 and k8: `[589,7202,27756,92637,67072,
  1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`; spec acceptance
  14/14 (k4), 15/15 (k8), identical text; base24 ids also match 24-gen spec.
- max-new boundaries 1,2,3,4,5,7,11,24 (k4) and 1,2,3,4,5,7,11,24 (k8): all ids
  equal baseline prefix/full24 (k8 max-new 24 = 22/22 accepted; k4 = 21/21) --
  covers partial-block emission at max_new and k_eff=0 at remaining=1.
- `--stop-id 92637` (stop token inside a fully accepted draft block): k4 and k8
  emit exactly `[589,7202,27756]`, same as baseline; 4/4 and 8/8 accepted;
  partial `keep_drafts=3<k` path exercised.
- short prompt no-match: drafted 0, ids `[13796,26,589,7963,323,26049,373,
  30827]` exact (no overhead beyond baseline path).
- non-greedy `--temp 0.7 --seed 1`: base and `--spec prompt` ids identical
  (`[13796,26,589,7963,323,290,6048,6471]`; spec_active false -> baseline).
- `--spec auto` p2 max-new 2: ids exact, 2/2 accepted; `--spec draft`, `--spec
  mtp`, `--spec draft --draft ...`, `--spec auto --draft ...` all fail fast with
  the Muse message.
- serve (`--spec prompt --spec-k 8`, `INF_SNAP_DEBUG=1`): completions on p2:
  first wall 13.9 s (prompt 9.78 s + gen 4.01 s), next two identical requests
  restore prefill pos55 in 0.6 ms, 55 cached/0 new, 0 ms prompt, wall 4.0 s
  each; same text. 3-turn chat with spec enabled: turn1 142 new prompt 24.4 s
  (loaded window) + gen 1.6 s, turn2 142 cached/21 new prompt 4.2 s + gen 2.2 s;
  snapshots save pos142/163/end correctly (no spec drafts matched in chat).
- workspace tests pass: engine 28 passed + 1 ignored microbench, gguf 7, model
  1, serve 4, tokenizer 1; flow shows 11 fast + 2 gaps.

**Performance (GW2 desktop game running; baseline inflated to 9.18-9.69 s for
p2 16-gen vs 7.36 s in round 71; all A/B same loaded window, greedy, 16 threads):**
- p2 55-token prompt + 16-gen, interleaved A/B (2 rounds; plus earlier runs):

  | mode | gen 16 s | speedup | accepted |
  |---|---|---|---|
  | baseline | 8.86 / 9.18 / 9.69 (median 9.18) | 1.0x | - |
  | `--spec prompt -k4` | 4.75 / 5.02 / 5.27 (median 5.02) | **1.83-1.93x** | 14/14 (100%) |
  | `--spec prompt -k8` | 3.44 / 4.01 / 4.18 (median 4.01) | **2.30-2.58x** | 15/15 (100%) |

- p2 24-gen (single A/B): baseline 13.55 s -> k4 7.06 s (1.92x, 21/21) / k8
  5.93 s (2.29x, 22/22).
- verify cost: k=8 verify 1.72 s for 8 positions (~215 ms/pos incl. Q5_K head),
  second verify ~1.5 s + bonus feed ~0.6 s; head is ~35-45 ms/token unbatched.
  Batched Q5_K head (landed in round 74, §2.78; verify k8 1.72 -> 1.54 s).
- end-to-end includes unchanged prompt (9-10 s this window): p2 16-gen wall
  19.4-21.5 s baseline -> 14.1-14.9 s k8 (1.36-1.45x); with cached prompt
  (serve repeat) 13.9 s -> 4.0 s (3.4x; gen-only 8.8 -> 4.0 = 2.2x).
- no-match prompts draft 0 tokens and take the baseline path; a false match at
  k=4 can cost ~15-35% on one step (opt-in default off, adaptive k drops to 1);
  greedy-only; non-greedy falls back to baseline. Muse verify uses the default
  many kernel (not the rejected tiled experiment).

**Honest limits.** Prompt compute still 2.5-2.7x slower than llama tiled GEMM
(tiled-lite rejected); batched Q5_K head landed in round 74 (§2.78); DFlash2 runtime + asset
download not done at round 73 (DFlash2 asset downloaded round 75; vision added round 75, see 2.79); snapshots raw
f32 in-process (416 MiB at ctx 4096); `--spec prompt` only for Muse (draft/MTP
still rejected); prompt-lookup only helps repeated/continuable text.

### 2.78 Round 74: batched Q5_K LM head for Muse verify

**Problem.** `verify_drafts(k)` computed the Q5_K head (`output.weight`
[6656,202048] = 924.6 MB) once per draft position via `head_from_x`: 8 tokens
read the head 8 times (~0.28-0.35 s in k8 verify alone). The prompt prefill
already shares weight blocks across tokens; the head did not.

**Implementation.**
- `q5k_dot_q8k_many_avx2(row, xs, out)` (m multiple of 4, 4..=16): per 176-byte
  Q5_K block decode d/dmin/scales/qh and the `q5bits` layers once; the Q5 high
  bit planes are split into `q5_0`/`q5_1`, scales shuffled to per-32 vectors;
  min/bsums term is per token (q8 bsums differ), then groups of 4 tokens use
  four named int accumulators (`maddubs`+`madd`+`add`), one `hsumi` per token
  per block, scaled by `xs[t].d[i]*d_row`, plus `summs`. `q5k_dot_many` falls
  back to `q5k_dot_q8k` for non-multiples/small m (not used in the head path).
- `gemm_q5k_batch(pool, output, base, xs, out, vocab, m_pad)`: rows split
  across the MusePool like other GEMMs; per row pads `refs` to a multiple of 4
  with the last token (ignored), writes `[token][row]`.
- `forward_chunk_opts(all_logits=true)`: for m>=2 does RMSNorm + `quantize_q8k`
  into a `Vec<Q8K>` for every position, one `gemm_q5k_batch` call (pad
  `m.div_ceil(4)*4`), applies `logit_scale` and tanh softcap per row, pushes
  each row into `verify_logits`. m==1 keeps `head_from_x`. Prompt/prefill
  (`want_logits` last-only) unchanged.
- Unit test `q5k_many_matches_single`: random 2-block Q5_K rows, 4- and 8-token
  groups vs per-token `q5k_dot_q8k` within 2e-3 relative (passes; engine tests
  29 passed + 1 ignored microbench).

**Measured (loaded window; GW2 running; baseline p2 16-gen 9.99-10.02 s):**

| run | gen 16 s | vs base | accepted |
|---|---|---|---|
| baseline | 9.99 / 10.02 | 1.0x | - |
| `--spec prompt -k4` | 4.84 / 4.92 | 2.05x | 14/14 |
| `--spec prompt -k8` | 3.73 / 3.80 | **2.65-2.69x** | 15/15 |

- `verify(k=8)` first step: 1.72 s (round 73) -> **1.54 s**; k8 gen 4.01-4.18 ->
  3.73-3.80 s (~0.25-0.35 s saved per 16-gen). Head now ~0.1-0.15 s per k8
  verify instead of ~0.3 s (remaining head cost is Q8_K quantization per token /
  per-row Q5 head compute; rows are read once per verify).
- Parity: p2 16-gen ids exact for k4/k8; 8-gen exact for `--spec-k 1` (single
  head path), `-k 2` and `-k 3` (pad-to-4 `gemm_q5k_batch`), all 6/5/7 drafts
  accepted; earlier max-new 1..24/stop-id cases unchanged by head-only change
  (same sign/scale/math order per token; only accumulation order differs).
- Serve (`--spec prompt -k8`, INF_SNAP_DEBUG=1): p2 completion first wall 14.48 s
  (prompt 10.82 s + gen 3.58 s, 55 prompt tok); repeated request restores pos55
  0.8 ms, 55 cached/0 new, wall 3.71 s (gen 3.65 s), same text. Flow unchanged:
  11 fast + vision/dflash2 gaps.
- Tests: workspace pass; engine 29 passed + 1 ignored microbench, gguf 7,
  model 1, serve 4, tokenizer 1.

**Honest limits.** Batched head is memory-read efficient but still per-row Q5_K
compute; Q8_K quantization and RMSNorm per position are separate (~small).
Prompt compute remains 349-387 GFLOPS (2.5-2.7x behind llama tiled GEMM); DFlash2
and vision still open. The batched head also does not help baseline decode (one
token: `head_from_x` unchanged).

### 2.79 Round 75: Muse-Glimmer-1.5 vision tower (CPU) + DFlash2 asset

**Goal.** Add the Muse-Glimmer-1.5 mmproj vision path (`S:\qwen4\mmproj-muse-
glimmer-1.5-30b-f16.gguf`, project type `muse-glimmer-1.5`, 3.67 GiB, 810
tensors, CLIP vision encoder + 3-layer adapter) for CLI run/chat, validated
against the official llama.cpp b13565 CPU reference, and start DFlash2 by
obtaining a Muse-compatible draft asset.

**Reference facts** (`tools/ref/r75_vision_ref_facts.md`, logs `r75_vision_ref_*`):
- b13413 rejects `muse-glimmer-1.5`; official b13565 works. Its `-p encode -n
  896 --image gray|cb|red` dumps 1794 graph nodes (corner samples + sums, not
  full arrays; corners exact to 5e-5, sums naive f32 ~0.2-0.5% bias). Caption
  run `-n 16 --temp 0 --top-k 1 --seed 1 --jinja` produced ` to=self<|message|>
  We need to answer: What are the main colors in this image` (prompt 1193 tok).
- ggml pos embedding = bilinear **border clamp** (base memory `h*32+w`; target
  token (h,w) reads base (h,w)); HF zero-pads instead (corner differs 0.0487).
- Patch embed: conv kernel `[oc,ic,kh,kw]`, kw=x/kh=y, w0+w1 summed; verified
  all 1536 channels on gray/red/cb.
- Window = 32x32 patches (448 px); 896² -> 2x2 windows x 1024; global layers
  il=3,7,...,47,49; 2D RoPE adjacent pairs: dims 0..47 use w+1, 48..95 h+1,
  theta 10000^(-j/24); GGUF Q/K already NORM-permuted.
- Pixel shuffle `out[4c+s]` s=TL,TR,BL,BR fastest; adapter mm.0->GELU(erf)->
  mm.1->GELU(erf)->mm.2; weightless RMSNorm eps 1e-5 **not** in `projected`
  (applied where image rows enter the text embedding norm).
- smart_resize ties: llama picks larger token count (32² -> 56, 128² -> 140;
  HF set-order differs); 896²/448 cases agree.

**Implementation.**
- `crates/inferdna2-engine/src/muse_vision.rs` (new; deps `matrixmultiply 0.3`,
  `png 0.18`, `jpeg-decoder 0.3`): `MuseVision::open` validates `clip` +
  `muse-glimmer-1.5` + geometry (1536/8960/50/16x96/merge2/6656/32x32 pos);
  `encode_rgb`/`encode_file`: PNG/JPEG RGB decode, smart_resize (28px cells,
  max_tokens default 1024), Lanczos-3 antialias stretch resize (f32 separable,
  u8 round), normalize mean/std 0.5 from metadata, patchify `[c][ky][kx]` (588),
  folded patch weights `[1536][588]` from w0+w1, f16->f32 parallel conversion,
  `matrixmultiply::sgemm` tiled f32 GEMMs split by tokens across MusePool,
  border-clamp pos resample, LN(eps 1e-5), window permutation, 50 layers
  (LN1 -> Q/K/V + biases -> 2D NORM RoPE -> 16-head non-causal attention
  (window groups or full image; in-place flash-free f32 scores/softmax) ->
  O+bias residual -> LN2 -> up 8960 GELU-erf -> down residual), unpermute,
  LN post, 2x2 pixel shuffle -> `[n_out][6144]`, mm0/1/2 GELU adapter ->
  `[n_out][6656]` raw projected rows. Dump hooks `INF_VISION_DUMP`; timings
  `INF_VISION_PROGRESS`; threads `INF_VISION_THREADS`/`INF_MUSE_THREADS`.
- `MuseCpu`: `image_ranges: Vec<(start_pos, rows)>`; embedding step copies
  image rows at absolute positions (instead of token_embd), then applies the
  existing weightless RMSNorm (once, matching text input norm); `Runner::
  set_image_embeddings`; works with prefill chunks, snapshots/prefix reuse, and
  spec verify because ranges are absolute text positions.
- CLI: `--mmproj <gguf> --image <png|jpg>` (repeatable) `--image-max-tokens
  <n>` on `run` and `chat`; `<|patch|>` (200092) expands to `<|image_start|>`
  (200080) + n_out `<|patch|>` + `<|image_end|>` (200081) and records image
  row positions; `ChatMessage.images` renders content parts (`image` -> one
  `<|patch|>`; text part appended) with `.get('type','')`/`.get('text','')`
  rewritten for minijinja; `chat --image` keeps the first message's image(s)
  across turns (history parts re-expanded each turn; embeddings recomputed at
  current positions); `/clear` drops images; `--raw --image` rejected; missing
  `--mmproj` or non-Muse `--image` errors; debug `INF_VISION_ONLY=1` encodes
  without the text run.
- Help/capabilities: `multimodal.vision` -> **Partial** (run/chat wired; serve
  `image_url` + non-square/Lanczos exactness open), `flow` shows 11 fast +
  vision partial + dflash2 missing.

**Numeric validation vs b13565 encode dumps (gray raw 0.5, 896²; our dump vs
reference corners/sums):**
- after_posemb: 36 corners max |diff| 0.00005 (print rounding); sum -595600.0
  vs -595567.1 (f32 sum bias).
- pre_ln: 36 corners max 0.000047; sum 111367.4 vs 111496.0.
- after_inv_perm/encoder_out (our post-LN `encoder_out`): corners max 0.00044;
  sum 1732.50 vs 1732.08.
- projected: corners max 0.0113 at value 10.594 (~0.1%; f32 vs llama
  flash-attn f16 K/V); sum 25422.15 vs 25426.59 (0.017%).
- layer_out-49 sum 641.84M vs 641.83M; corners ~0.6 at ~500 (0.1%).
  Structural flow, pos table, conv, window/full attention, RoPE, shuffle and
  adapter are therefore correct within f32/f16 rounding; bit exactness is not
  expected (llama uses flash-attn f16 K/V + BF16-prec matmuls).
- Note `after_sp_perm`/window order is not visible in the 6-token reference
  corners (all fixed points); verified by unit test (`window_plan_64`) and
  end-to-end output parity.

**Performance / end-to-end:**
- 896x896 encode: 37.1-47.9 s (16 threads; loaded GW2 window) vs llama b13565
  no-callback 45.5-45.6 s; llama debug encode 72-79 s. 64x64 -> 84x84 (9 emb):
  3.9-7.5 s. Vision memory: 3.67 GiB mmap + f32 weights/tile temporaries;
  full-attention scores up to ~1 GiB transient (16 heads x 4096² f32 when
  parallel).
- End-to-end `run --image r72_vision_test.png --prompt "What are the main
  colors in this image? Reply in one short sentence." --max-new 16 --temp 0`:
  generated text **exactly matches** b13565's reference 16-token output (` to=
  self<|message|>We need to answer: What are the main colors in this image`);
  ids `[328,19669,200023,2991,1657,328,3168,38,2473,583,290,3081,14476,310,544,
  3371]`; vision 47.9 s, prompt 1182 tokens (reference 1193: our renderer omits
  `Current date: 2026-12-21.` because `strftime_now` is not defined; 11 tokens;
  output still identical), text prefill 322 s (3.7 t/s under GW2 load; prompt
  compute still 2.5-2.7x behind llama), 16-gen 12.9 s (806 ms avg).
- 64x64 smoke: `run --image` prompt 161 tokens, ids `[328,19669,200023,2991,
  1657,328,10536,3371]`; `chat --image` first turn works (`prompt 160 tok`,
  ` to=self<|message|>We`); guards verified.

**DFlash2 asset (downloaded; runtime open).** `S:\qwen4\dflash-Muse-Glimmer-
1.5-30B-Q4_K_M.gguf` (1,883,987,232 B = 1.755 GiB, HF LFS sha256 `06617fd2
...e4be9` verified; URL `unsloth/Muse-Glimmer-1.5-30B-GGUF/resolve/main/
dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`) per `tools/ref/r75_dflash_asset.md`:
arch `dflash`, 81 tensors (Q4_K 36, BF16 13, F32 32), 5 layers hidden 6656/FFN
19968, 32/8 heads x128, block 16, conv 2/16, selector rank 256/top-k 16,
target_layers [2,14,26,38,50] (inputs to 0-based target layers; residual taps
at top of those loops), mask token 201818, all-SWA 2048, rope 500000; shares
Muse token_embd/output; no local tokenizer use. No runtime/loader yet.

**Honest limits / next.**
- Vision: serve `/v1/chat/completions` `image_url`/data-URL + multi-image
  history not wired; non-square resize/Lanczos exactness and HF border-vs-zero
  pos-embed divergence unvalidated (square 896² only); adapter/pipeline
  validated by corners/sums + one caption, not full-array max-abs; b13565
  flash-attn uses f16 K/V so bit parity not expected; `Current date` line
  omitted (11 tokens); no crop/pad/segmented image handling; multi-image
  vision token cost is N*1024 text positions + 45 s/image.
- DFlash2: needs draft runtime (loader + fc/encoder taps + conv/selector +
  non-causal block + KV injection + target head) and Session `--spec draft`
  wiring; selector uses raw target logits (no scale/softcap) per GGUF absence;
  block 16 needs SPEC_MAX_DRAFTS>8 for full draft (currently 8).
- Prompt compute remains 2.5-2.7x slower than llama tiled GEMM; a real tiled
  int8 GEMM is still the main text speed lever.

### 2.80 Round 76: Muse vision serve `image_url`, current-date prompt, non-square parity

**Goal.** Finish Muse vision end-to-end (serve + non-square validation + exact
reference prompt count), leaving DFlash2 runtime and tiled prompt GEMM as the
only open items.

**Changes.**
- **Tokenizer** (`inferdna2-tokenizer`): registered `strftime_now` (minimal
  `%Y %m %d %H %M %S %y %%`; Windows `GetLocalTime` local civil time, Unix UTC
  fallback; unknown directives passed through). Muse's template now renders
  `Current date: 2026-12-21.`: text chat `Hello` 142 -> 153 tokens; wide image
  prompt 681 = 169 base + 512 image positions, matching the reference base.
- **Engine sharing**: `decode_image_bytes` (PNG/JPEG bytes -> RGB8, no
  preprocessing) and `expand_image_placeholders` moved from CLI into
  `muse_vision.rs` and re-exported; CLI now calls the engine helper. Fast unit
  tests: placeholder expansion positions/mismatch errors; llama `smart_resize`
  cases 1024x768→1008x756, 300x200→308x196, 640x480→644x476, 200x100→224x112,
  1500x500→1512x504, 1000x1000→896x896.
- **Serve vision** (`server.rs`, `base64 = "0.22"`):
  - `ServerOpts.mmproj` / `image_max_tokens` (`serve --mmproj <gguf>
    --image-max-tokens <n>`); startup opens one shared `Arc<MuseVision>` (Muse
    arch only) and prints `[serve] vision mmproj ...`.
  - `Job` carries `image_ranges`; worker calls `set_image_embeddings` before
    `generate` (cleared to empty for text-only jobs).
  - `/v1/chat/completions` parses string content or OpenAI parts
    (`text`/`input_text` concatenated; `image_url`/`input_image`/`image` with
    `image_url.url`, `image_url` string, `url`, or `image`). Image parts only in
    user messages. `image_url` supports `data:image/...;base64,...`, `file://`
    and plain local paths; HTTP(S) fetch is rejected (400, deliberate).
  - Per-server URL-hash image cache (8 entries): repeated/multi-turn histories
    reuse embeddings; worker snapshot prefix cache reuses KV for the image
    tokens. Multi-turn requests resend full history; images are re-encoded from
    the prompt parts in message order (image parts render before that message's
    text, as in CLI/chat).
  - Errors: no `--mmproj` → 400 `image input requires serve --mmproj ...`;
    malformed data URL/bad base64/missing file → 400 with index; template/expand
    mismatch → 400; text-only requests unchanged.
- **CLI help** documents serve `--mmproj`/`--image-max-tokens` and image URL
  forms.

**Validation.**
- **896x448 non-square** (`tools/ref/r72_vision_test_wide.png`, same prompt):
  our encode 896x448 -> 32x64 patch grid -> **512 emb** in 22.9 s; b13565 encode
  21.89 s. Generated 8 tokens **exactly match** b13565:
  ` to=self<|message|>We need to answer:` (ids `[328,19669,200023,2991,1657,328,
  3168,38]`); prompt 681 tokens; text prefill 145.8 s (4.7 t/s GW2-loaded, 16
  threads), gen 8 5.06 s; wall 175.9 s vs b13565 72.7 s (text prompt still
  slower; vision encode equal). Reference logs `r75_vision_ref_r76_wide_llama.*`,
  ours `r76_wide_ours.txt`.
- **Correction to the r75 facts**: non-square `n_out = (W/28)*(H/28)` = merged
  cell count: 896x448 -> 512, not 128. The r75 table's `nout` column divided
  the merged grid by 2 twice (off 4×); 512 is confirmed by the dump shape for
  896² (1024), the 681-token prompt and byte-identical 8-token output.
  `r75_vision_ref_facts.md` annotated.
- **Serve 64x64** (`r76_serve_vision.py`, server `--port 8097 --mmproj ...`):
  - first request: 200, 41.0 s wall (vision 4.0 s; 170 prompt tokens; 8 gen) ->
    ` to=self<|message|>Describe this image in one`;
  - identical repeat: 200, **4.8 s** (image cache hit; 170 cached/0 ms prompt;
    8 gen 4.8 s);
  - follow-up (history + assistant + new question): 200, 11.4 s (image cache
    hit; 170 cached + 27 new; 8 gen) -> ` to=self<|message|>We need to parse
    conversation`;
  - `http://` image URL: 400 `image_url must be a data: base64 URL, file:// URL,
    or local path (HTTP fetch not supported)`; plain text: 200, 155 prompt
    tokens (128 cached), 2 gen;
  - `serve` without `--mmproj`: image request -> 400 `image input requires
    serve --mmproj <mmproj.gguf>`.
- **Token drift check**: after date helper, wide prompt 681 matches expected
  reference base (169) + 512 image tokens; text chat `tok --chat Hello` 153
  tokens includes the `Current date` line.

**Tests.** engine 33 passed + 2 ignored (microbench, synthetic encode), gguf 7,
model 1, serve 6 (added `image_url_bytes_data_and_paths`,
`image_url_missing_file_errors`), tokenizer 2 (added `strftime_now_formats_
local_date`). Flow: **12 fast + dflash2 missing** (`r76_muse_flow.txt`).

**Limits / next.** Vision is complete for llama-parity scope; remaining known
deltas: HF zero-pad vs llama border-clamp pos (llama parity chosen), Lanczos vs
Pillow exactness on arbitrary non-896 sizes, images within a message render
before text, HTTP image fetch intentionally unsupported, no image crop/pad.
Next: DFlash2 draft runtime (asset local), real tiled prompt GEMM, snapshot/
robustness tests, optional `Image` content ordering.

### 2.81 Round 77: Muse DFlash2 draft runtime + `--spec draft` (greedy, target-exact)

**Goal.** Close the last `flow` gap: load the downloaded Muse DFlash2 draft
(`S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, 1.755 GiB, 81 tensors)
and run greedy speculative drafting + target verification in Session/CLI,
with exact greedy output parity against the target baseline.

**Reference behaviour (b13565 `llama-server` CPU, `-dev none -ngl 0`, port
8099/8100; logs `r77_llama_dflash_ref*.json`, `r77_llama_base_*`).**
- `--spec-type draft-dflash2 -md <draft> --spec-draft-n-max 15`:
  - short "The capital of France is": predicted 8 tokens in 5416 ms
    (773.8 ms/tok; `draft_n=10`, `draft_n_accepted=4`), text
    ` Paris. The capital of Italy is Rome`.
  - p2 55-token prompt: predicted 16 tokens in 2056 ms (137.1 ms/tok;
    `draft_n=14`, `draft_n_accepted=14`), text ` The quick brown fox jumps
    over the lazy dog while the sun sets slowly behind the`.
- baseline server (no draft): short 2971 ms (424 ms/tok), text ` Paris. The
  capital of France is Paris`; p2 6503 ms (433.6 ms/tok), same p2 text.
  (Note: b13565 **baseline** server differs from inferdna2/b13413 on the
  short prompt; DFlash reference gives Italy/Rome, matching inferdna2. b13565
  `llama-completion` crashed 0xC0000409 in this build; server used as oracle.)
  Prompt eval in b13565 server: p2 5333-5482 ms (~97-100 ms/tok).

**Implementation.**
- `crates/inferdna2-engine/src/muse_dflash.rs` (new):
  - Loader validates `dflash` arch and the fixed geometry: 5 layers, hidden
    6656, FFN 19968, 32 Q / 8 KV heads x128, block 16, conv kernel 2/group 16,
    selector rank 256/top-k 16, SWA 2048, rope base 500000, RMS eps 1e-5,
    `dflash.target_layers=[2,14,26,38,50]`, non-causal, mask token (201818).
    Q4_K (36 tensors) and BF16 (13: 10 conv projections + selector hidden/
    predecessor/successor) are dequantized to row-major f32 (F32 copied):
    ~11.1 GiB resident (10.2 GiB Q4_K + 0.86 GiB BF16) + 84 MiB draft KV ring;
    load 2.6-3.0 s. (Future optimization: keep Q4_K compressed and do
    row-dequant batched dots; f32 bring-up chosen for exactness/simplicity.)
  - `encode_inject(target, taps, positions)`: input taps `[n][5][6656]`
    (layers 2,14,26,38,50 in ascending order) -> `fc` [6656,33280] -> RMSNorm
    `enc.output_norm` -> per layer `K=wk@inp_g`, `V=wv@inp_g` -> K per-head
    RMSNorm (`attn_k_norm`) + NeoX RoPE at target position -> K/V ring
    `[layer][8][2048][128]`.
  - `draft_block(target, anchor, base, n_draft)`:
    * tokens `[anchor, MASK x n_draft]` at positions `base..base+n`; inputs =
      raw target `token_embd` IQ3_S rows (no norm/scale);
    * per layer: RMSNorm attn_norm -> `attn_conv_proj` (6656->1664) ->
      DFlash2 dynamic conv side 0 -> Q/K/V (no biases) -> per-head Q/K RMSNorm
      -> NeoX RoPE (base 500000) -> non-causal attention (32 Q / 8 KV GQA,
      scale 1/sqrt(128), context ring positions `j >= p-2047` plus all block
      positions) -> Wo -> dynamic conv side 1 -> residual -> RMSNorm ffn_norm
      -> `ffn_conv_proj` -> conv side 0 -> SwiGLU (`silu(gate)*up`) -> down ->
      conv side 1 -> residual;
    * dynamic conv exact `out[t,ch] = sum_tap (base[ch,tap,side] +
      dyn[t, side*832 + tap*416 + ch/16]) * values[t-tap,ch]` (tap 1 zero at
      block start);
    * final `output_norm` -> h; raw target Q5_K head (no logit_scale/softcap)
      on rows 1..n_draft (`raw_head_rows` uses Q8_K hidden) -> top-16
      candidates (descending logit, tie by id) -> selector `gate =
      selector_hidden @ h`; greedy walk starts `pred=anchor`, for i=1..n:
      `S(b) = U_i(b) + <A(pred)*gate_i, B(b)>`, argmax -> emitted candidate;
      `A`/`B` from BF16 selector tables (row-major f32 `[vocab][256]`).
  - `matrixmultiply::sgemm` split over output rows across `MusePool`
    (`INF_DFLASH_THREADS`/`INF_MUSE_THREADS`, max 16).
- `MuseCpu`/`Runner`: `TARGET_TAP_LAYERS=[2,14,26,38,50]`, `tap_capture` +
  `taps` (residual x at layer top in both `forward_chunk_opts` and
  `forward_one`), `set_tap_capture`/`take_taps`; `token_embd_rows_raw`,
  `raw_head_rows` (raw Q5_K, no transforms), `verify_anchor_drafts` (feed
  `[anchor]+drafts`, <=16, returns per-token logits rows); Runner wrappers.
- Session (`session.rs`): `muse_draft: Option<MuseDraft>`; draft load checks
  arch (`dflash` requires Muse target, Muse requires dflash); `--spec draft|
  auto` with `--spec-k` capped to 15; `dflash` greedy branch:
  - anchor=`argmax(logits)` at `base=kv_tokens.len()`; k=min(spec_k,15,
    remaining-2, ctx_room-1); draft block; target verify `[anchor]+drafts`;
    accept prefix r by comparing target logits `lds[0..k]` against drafts,
    next=argmax(lds[r]); emit anchor, accepted drafts, next; rollback target
    to `base+1+keep` (keep=emitted accepted drafts <=r), `kv_tokens` =
    prefix+anchor+drafts[..keep], logits=lds[keep]; inject verify taps for
    anchor+kept drafts; when continuing feed `next`, capture/inject its tap;
  - stop/max boundary handled (anchor always kept in target KV; emitted-next
    unfed state matches generic spec); single-token fallback when k=0;
  - snapshots/prefix reuse disabled under DFlash (`hybrid=false`, reuse=0);
    non-greedy falls back to baseline loop (tap capture off); DFlash k is
    fixed at `spec_k` (no adaptive growth/shrink).
- CLI: `--spec draft --draft <dflash.gguf> --spec-k 1..15` works on `run`,
  `bench`, and `chat` (greedy: pass `--temp 0`); `--spec auto --draft` selects
  DFlash; help/backend banner updated. Capabilities: `schedule.spec` -> Fast;
  `flow` now **13 fast, `gaps: none`, next: none ("fast path complete for this
  architecture")**.

**Validation (same loaded window; output ids/text compared with baseline).**
- p2 16-gen (`--spec draft --spec-k 14`): ids exact
  `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,
  11324,290]`; drafted 14 / accepted 14 (100%); gen 9513.4 -> **3341.5 ms
  (2.85x)**; draft block 14=755.6 ms (FFN 542.4, attn 102.6, emb 0.2); prompt
  10.95 vs 9.86 s (injection included; GW2 noise); wall 19 vs 21 s.
  Reference b13565 DFlash p2: 2056 ms vs baseline 6503 ms (3.16x).
- p2 8-gen: ids exact, 6/6 accepted, gen 2.30 s.
- p2 20-gen: ids exact `[...,56037,51407,341,290]`; round1 k=14 14/14, then
  base71 anchor=56037 k=2 drafts [51407,341] 2/2 next=290; total 16/16;
  gen 12.12 -> **5.85 s (2.07x)**.
- p2 stop-id 92637: emits `[589,7202,27756]`, text `The quick brown`,
  finish stop (14/14 accepted before stopping).
- short 6-token prompt 8-gen: ids exact `[13796,26,589,7963,323,26049,373,
  30827]`, text ` Paris. The capital of Italy is Rome`; drafted 9 / accepted 2
  (22.2%); gen 5.96 s vs baseline 4.39 s -> **slower** (reference DFlash also
  slower on short: 5.42 vs 2.97 s; low acceptance + draft/verify overhead).
- ctx boundary `--ctx 61 --max-new 6`: ids exact `[589,7202,27756,92637,
  67072,1278]`, 4/4 accepted, gen 1.93 vs 3.19 s.
- 64x64 image + DFlash (`--ctx 1024 --max-new 4 --spec-k 3`): ids exact
  `[328,19669,200023,2991]` vs baseline; 2/2 accepted; gen 1.78 vs 2.00 s;
  vision+prompt ~33 s wall (GW2-loaded).
- non-greedy (`--temp 0.7 --seed 1`, short): fallback baseline text/time
  identical (`Paris. The capital of the United States`, gen 4.374 vs 4.372 s).
- `--spec auto --draft`: selects DFlash, p2 n8 exact (2.31 s gen, 6/6).
- `bench --spec draft`: reports `drafted 9 accepted 2 (22.2%) over 8
  generated`.
- Draft smoke (engine ignored test): 6-token prompt prefill 1.88 s + taps
  199,680 floats; draft load 3.0 s; encode+inject 53 ms; block n=6 680 ms;
  verify 1/6 accepted on this short prompt.
- Workspace tests: engine **37 passed + 3 ignored** (new fast tests: Q4_K
  dequant block, top-k order/ties, dynamic conv formula, NeoX RoPE; ignored:
  microbench, vision synthetic encode, `dflash_smoke_short_prompt`), gguf 7,
  model 1, serve 6, tokenizer 2. Flow `r77_muse_flow.txt`: 13 fast, gaps none.

**Honest limits / next.**
- Short/low-accept prompts are slower (draft ~0.6-0.76 s/block + verify
  overhead); fixed k (`--spec-k 14` for best p2 result); no adaptive/disable.
  `--spec prompt` remains better for short repeats? (k8 p2 16-gen was 3.73-3.80 s
  in round 74 vs DFlash 3.34 s; DFlash also works without ngram matches.)
- Draft raw selector logits use Q8_K-quantized hidden (`raw_head_rows`), while
  b13565 uses f32 hidden x Q5_K; acceptance can differ on uncertain prompts
  (short 2/9 vs ref 4/10) though greedy output is always target-exact.
- Draft weights dequantized to f32 (~11 GiB + 84 MiB ring; ~2.7 s load); a
  Q4_K-compressed draft path would cut memory/bandwidth; draft block 16 still
  ~0.8 s + target verify ~2.4 s vs reference's 2.06 s total p2 (reference CPU
  target/head faster).
- only single sequence; draft SWA boundary at >2048 context not directly
  tested (ring logic `j >= p-2047`); snapshots/prefix reuse disabled under
  DFlash (every request re-prefills prompt); `serve` has no `--spec`/`--draft`
  flags; non-greedy DFlash is baseline fallback, no rejection sampling yet;
  only DFlash2 (no DFlash1/DSpark/LiliCorr).
- b13565 baseline server short-prompt disagreement noted above; inferdna2
  baseline + DFlash reference output (Italy/Rome) agree.
- Remaining objective items: real tiled int8 prompt GEMM (prompt still
  2.5-2.7x behind llama; p2 DFlash wall dominated by ~10 s prompt under GW2),
  Vulkan Muse path, snapshot/robustness test suite, optional vision polish.

### 2.82 Round 78: Muse tiled IQ3_XXS×Q8_K prompt GEMM + parallel elementwise + post-hoc snapshots

**Goal.** Close the prompt-prefill gap: round-71 shared-decode many kernel
left p2 55-token prompt at 7.1-7.8 s quiet / 10-11.5 s loaded (2.5-2.7x behind
llama's 2.87 s quiet / 4.06-4.20 s same loaded window). Round 72's tiled-lite
probe rejected a naive tile; this round implements a real row×token tiled
IQ3_XXS×Q8_K GEMM and removes single-threaded prefill overheads.

**What landed (all in `crates/inferdna2-engine/src/muse_cpu.rs`).**
- **Tiled IQ3_XXS×Q8_K GEMM** (used by `gemm_iq3xxs_batch` for `nt>=4`,
  `INF_MUSE_TILED=0` keeps the old many kernel for A/B):
  - `iq3xxs_unpack_block_tile`: per 256-value weight block, per 32-value
    subblock: 8 `IQ3XXS_GRID` lookups -> 4 u64 groups, 4 `KSIGNS_IQ2XS`
    lookups -> AVX2 sign mask, `sign_epi8` -> **signed weight bytes**
    `[-62,62]`; scale `2*ls+1`; activation-bias correction
    `corr = 128 * Σ_s scale_s * Σ w_s` accumulated with `maddubs(1,w)` +
    `madd(scale)` and one horizontal sum.
  - `gemm_iq3xxs_tiled_avx2`: builds pre-biased activations
    `q1b = q8 ^ 0x80` (unsigned 1..255) and `sd[b][t]` (block-major src1
    scales) once; rows split across pool; **row tile R=16** so each K block's
    `nt*256`-byte token slice (14 KiB at nt=55) stays in L1 across 16 rows;
    per row/block unpack; token groups of 8 in 8 YMM accumulators; per block
    `maddubs(q1b,w)` -> `madd(scale)` -> 8-lane int sums -> `hsum - corr` ->
    `(f16(d)*0.25) * sum * src1.d` accumulated in f32; vector epilogue for
    full 8-token groups, scalar tail. Accumulators+weights+temps fit in 16
    YMMs (old many kernel held 16 weight/sign vectors and spilled).
  - **Microbench** (`microbench_iq3_batch`, t=16, m=55, under GW2 load):
    | shape (rows×in) | tiled | many | speedup |
    |---|---|---|---|
    | 19968×6656 (ffn gate/up) | 18.25 ms / 801 GFLOPS | 28.29 ms / 517 | 1.55x |
    | 6656×19968 (ffn down) | 17.07 ms / 856 GFLOPS | 31.02 ms / 471 | 1.82x |
    | 4096×6656 (wq/wgate) | 4.30 ms / 698 | 6.05 ms / 496 | 1.41x |
    | 6656×4096 (wo) | 4.88 ms / 615 | 5.82 ms / 515 | 1.19x |
    m=16: ~equal (7.4-8.5 vs 7.7-8.2 ms); m=8 equal. m55 gains come from
    amortizing unpack + L1 q1 reuse.
- **Parallel elementwise/main-thread hotspots** via `par_ranges` (one job per
  worker): pre/post RMSNorm + residual add, attention + gate sigmoid (each
  job allocates its own `scores`, reads shared K/V raw pointers), SiLU gate*up.
  Attention phase fell from 0.34-1.31 s to **~0.05 s**; SiLU/norms no longer
  serialize. `INF_MUSE_PROF` chunk timers (`emb/qkv/attn/wo/ffn/other`) and
  `INF_MUSE_TRACE` per-layer probes added.
- **Post-hoc snapshot capture + batch 64.** `prefill_with_snapshots` no longer
  forwards a separate 16-token segment at every periodic/header snapshot
  boundary; it prefills the whole suffix in `prefill_batch()` chunks (default
  **64**, clamp 1..128, env `INF_MUSE_BATCH`) and afterwards captures each
  requested snapshot with `snapshot_state_at(pos)` (KV rows `<pos` are final
  once their causal chunk ran; later chunks only write `>=` positions and do
  not alter earlier K/V). `snapshot_state_at` slices `[layer][kv][0..pos]`
  with header pos. This lets one prompt chunk reuse each weight row once
  instead of once per 16 tokens (p2: 4 chunks -> 1). Correctness validated by
  the ignored `muse_snapshot_and_batch_smoke`:
  - chunked (batch 64) post-hoc snapshots at 2/4: logits vs direct full
    prefill max diff <= 2e-5; restore pos2 + suffix prefill vs full chunk
    <= 2e-5;
  - single-token path (`INF_MUSE_BATCH=1`): post-hoc snapshot bytes at pos2
    **exactly equal** `snapshot_state()` after prefilling only 2 tokens;
    restore pos2 + suffix equals full single-token prefill <= 1e-6.
- **Robustness fixes found while testing batch>16:**
  - `INF_MUSE_BATCH=32/55` with `INF_SNAP_STRIDE=0` hung: old fallback
    `gemm_iq3xxs_batch` filled `refs[16]` for `0..nt` (OOB panic in a pool
    worker); worker died without sending `done`, main blocked forever on
    `done_rx.recv()`. Fixed fallback to group tokens in <=16 chunks (M4 path
    too); tiled kernel handles arbitrary nt; `gemm_q5k_batch` also groups
    arbitrary nt (pads each <=16 group to multiple of 4 for AVX2 many).
  - `MusePool` workers now wrap jobs in `catch_unwind`; messages are collected
    in a shared `Mutex<Vec<String>>`, all jobs still send `done`, and `run`
    re-raises the first message on the caller thread after the barrier (no
    deadlock; pool remains usable). Fast test
    `muse_pool_panic_is_reported_not_deadlock`.
- **Tests:** fast `iq3xxs_tiled_matches_scalar` (rows 19, in 512, m=1..19
  incl. every tail vs scalar <=3e-4); fast pool-panic test; ignored
  `muse_snapshot_and_batch_smoke`; existing tests green. Workspace: engine
  **39 passed + 4 ignored**, gguf 7, model 1, serve 6, tokenizer 2; `flow`
  unchanged: 13 fast, gaps none.

**Measured results (same window; GW2 still on CPU/GPU).**
- **p2 prompt** (55 tokens): profile `total 4918 ms: emb 1.7, qkv 782, attn 49,
  wo 588, ffn 3448, other/logits 49`; full run prompt 4.73-5.18 s. Same-window
  b13565 `llama-server` p2 prompt **4.06-4.20 s** -> **1.20x** (round 77 load:
  ours 8-11.5 s vs llama 4.2-5.3 s = 1.65-2.2x). Quiet-window comparison
  pending (GW2); round-77 quiet many was 7.1-7.8 s vs llama 2.87 s.
- **p2 base 16-gen**: prompt 4.73 s, gen 6.43 s (401 ms/tok, 2.5 t/s), ids
  exact `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,
  29756,11324,290]`; wall 12.4 s.
- **p2 DFlash k14 16-gen**: prompt 5.12 s, gen **2.41 s** (14/14 accepted),
  ids exact, wall 11.5 s (vs base 12.4 s); round-77 same test was gen 3.34 s
  / wall 19 s.
- **p2 prompt-lookup k8 16-gen**: prompt 5.05 s, gen 2.43 s (15/15), ids exact
  (round-74 many verify 3.7-3.8 s).
- **short 6-tok**: prompt 1.27-1.30 s (was 1.78 s); base 8-gen 3.11 s ids
  exact; DFlash 8-gen 5.12 s, 2/9 accepted, ids exact, wall 10.4 s.
- **64x64 image**: base wall 21.8 s (prompt 15.23 s), ids
  `[328,19669,200023,51212]`; DFlash 3 drafts: wall 30.7 s, 2/2 accepted,
  same ids. Round-77 many kernel gave `[...2991]` as 4th token; see below.
- **Greedy parity vs b13565 llama** on 5 varied text prompts
  (`r78_llama_parity.json`, `r78_tiled_parity.json`): `math` (`2+2=`),
  `primes` (`List the first five prime numbers: 2, 3,`), `story` (`Once upon
  a time, in a small village by the sea,`), `fox` (`The quick brown fox`)
  exact text match; `short` differs only by the known b13565 baseline anomaly
  (ours ` Paris. The capital of Italy is Rome` matches DFlash/b13413
  reference). Tiled vs many greedy ids: identical on short/math/story/fox;
  on `primes` they diverge at token 9 — **tiled matches llama**
  (`... 589,3321,7186` = ` prime...`), many does not (`...1102,954,1660`).
- **Numerical sensitivity (honest limit):** tiled GEMM matches many/scalar
  per matrix to 5e-6, but different FP association (int block sums then
  scalar f32 vs f32 lane accumulation per block) is amplified through 52
  layers (RMSNorm/attention): same-prompt logits max diff up to 0.53
  (deterministic per kernel; e.g. 64x64 image prompt token 4: 2991 many vs
  51212 tiled; baseline and DFlash agree within each kernel). Both kernels
  are valid f32 implementations; tiled matches llama on primes, so default
  tiled; `INF_MUSE_TILED=0` restores round-77 numerics/old logits. Near-tie
  greedy flips on arbitrary prompts remain possible with any kernel change.

**Remaining / next.**
- Prompt is now 1.20x llama under load; ffn is 3.45 s of 4.92 s (microbench
  sum implies ~2.8 s GEMM): remaining ~0.6 s is Q8_K quantize (single-thread
  per token), silu (now parallel), residual norms, memory/page faults, plus
  qkv q4k K/V/norms (0.78 s vs ~0.45 s expected). Further: fuse wq+wgate and
  ffn gate+up tiled calls (share q1b + one pool barrier), vectorize/parallelize
  `quantize_q8k`, tune row tile/threads under GW2 load, possibly Q4_K tiled
  K/V.
- Robustness: serve/chat snapshot reuse tests after post-hoc capture; long
  >2048-SWA DFlash tests; pool errors currently re-panic on caller (could
  become Session `Err`); more greedy parity prompts against llama including
  images; quiet-window re-measure vs llama 2.87 s.
- DFlash memory/adaptive-k/f32 raw head, Vulkan Muse path remain open.

### 2.83 Round 79: prompt parity (parallel Q8_K rows + hadd-tree epilogue; serve reuse regression)

**Goal.** Close the last prompt gap: round 78's tiled GEMM put p2 prompt at
4.73-5.18 s vs same-window llama 4.06-4.20 s (1.20x); profile showed ffn
3.45 s, qkv 0.78 s, wo 0.59 s against microbench GEMM sums ~2.8 s and
main-thread quantization/norms.

**What landed (`muse_cpu.rs`).**
- **Parallel Q8_K row quantization**: `quantize_q8k_into` (writes caller
  buffers) + `quantize_q8k_rows(pool, x, m, dim)` (preallocates `Q8K` rows,
  one `par_ranges` job per worker over token ranges, raw pointers to
  disjoint rows; m=1 uses scalar). Chunk prefill now uses it for `xq_norm`,
  `xq_attn`, `xq_ffn`, `xq_act`; `forward_one` still uses `quantize_q8k`.
  Fast test `quantize_q8k_rows_matches_single` (m=9, dim=512; d/qs/bsums
  bit-equal to single-row quantization).
- **Hadd-tree epilogue** in `iq3xxs_tiled_add_block` for full 8-token
  groups: replaces 8 per-token `hsum_i32` + scalar `_mm256_set_epi32`
  packing (~50 ops/block/group) with
  `h1..h4 = hadd(acc[2i],acc[2i+1])`, `q1/q2 = hadd(h1,h2)/(h3,h4)`,
  `lo/hi = permute2x128(q1,q2,0x20/0x31)`, `sum = lo+hi`, then
  sub corr -> cvt -> mul d -> mul sd -> add outrow. Unit test
  `iq3xxs_tiled_matches_scalar` (m=1..19) still passes; tail groups keep the
  scalar path.
- **Microbench** (`microbench_iq3_batch`, t=16, m=55, current window):
  19968×6656 (ffn gate/up) **16.29 ms / 897.7 GFLOPS** (round 78 18.25 ms /
  801; +12%); 6656×19968 (ffn down) **15.89 ms / 920.1 GFLOPS** (17.07 /
  856; +7.4%). Expected ffn GEMM sum 2×16.29+15.89 = 48.5 ms/layer ->
  ~2.52 s/prompt (round 78 ~2.79 s).
- **No new env knobs**; existing `INF_MUSE_TILED`, `INF_MUSE_BATCH`,
  `INF_MUSE_PROF`, etc. unchanged. CLI/help/capabilities unchanged; `flow`
  still **13 fast, gaps none**.

**Measured results (current window; CPU observed idle 0-2% during samples;
GW2 not running now; same-window b13565 llama reference used).**
- **p2 55-token prompt**: 3 runs `total 4031, 4076, 4117 ms` (profile r1:
  emb 1.7, qkv 657.6, attn 39.0, wo 354.2, ffn 2930.1, other 48.6); full
  prompt **3.91-4.12 s**. Same-window b13565 `llama-server` (16 threads,
  port 8100) p2 prompt: **4060.9 / 4064.5 ms** -> **~1.00x** (round 78:
  4.73-5.18 vs 4.06-4.20 = 1.20x; round 77 loaded 10-11.5 vs 4.2-5.3 =
  1.65-2.2x; round 70 quiet 2.5-2.7x). Prompt prefill gap closed on
  same-window measurement. (Earlier Round-70 quiet b13413 2.87 s was a
  different window/binary and was not re-measured; note for honesty.)
- **p2 base 16-gen**: wall 11.7 s, prompt 4.15 s, gen 6.39 s (399 ms/step),
  ids exact `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,
  9240,29756,11324,290]`.
- **p2 DFlash k14 16-gen**: wall 10.8 s, prompt 4.33 s, gen **2.49 s**,
  14/14 accepted, ids exact. Prompt-lookup k8: prompt 4.06 s, gen **2.40 s**,
  15/15, ids exact; wall 7.7 s. Short base 8-gen: prompt 1.27 s, gen 3.06 s,
  ids exact `[13796,26,589,7963,323,26049,373,30827]`.
- **Serve snapshot/prefix-reuse regression** (`r79_serve_regression.py`,
  server on 8099 with `--ctx 2048 --quiet`; `r79_serve_regression.json`):
  - `/v1/completions` "The capital of France is": first **4.13 s**, repeat
    **2.95 s** (`usage.prompt_tokens_details.cached_tokens = 6`), identical
    text ` Paris. The capital of Italy is Rome`.
  - `/v1/chat/completions` "Hello": 153-token prompt first **13.47 s**,
    repeat **3.09 s** (`cached_tokens = 153`), identical content; follow-up
    (assistant + "Name a color.") 178 prompt tokens / **153 cached**,
    **5.07 s**.
  This validates post-hoc snapshot capture + restore in the real server
  (completion + multi-turn chat), closing the round-78 "not tested in serve"
  gap.
- **Tests**: engine **40 passed + 4 ignored** (added
  `quantize_q8k_rows_matches_single`; ignored: microbench, vision synthetic,
  dflash smoke, snapshot smoke), gguf 7, model 1, serve 6, tokenizer 2;
  `cargo test --release --workspace` exit 0 (`r79_workspace_tests.txt`);
  `flow` 13 fast / gaps none (`r79_muse_flow.txt`).
- **Greedy parity**: unchanged from round 78 (tiled default: 4/5 varied text
  prompts exact vs b13565, short known anomaly; tiled matches llama on
  `primes` where many did not; tiled-vs-many logit drift <=0.53 documented;
  `INF_MUSE_TILED=0` old kernel; image64 token-4 near-tie 2991->51212).

**Residual / optional (not blocking the stated objective).**
- Prompt: ffn 2.88-3.03 s vs microbench GEMM 2.52 s -> ~0.4-0.5 s in
  silu/quantize/norm/page faults/KV; further gains possible by fusing
  wq+wgate and ffn gate+up tiled calls, fusing SiLU into up epilogue,
  prefetch/row-tile tuning, and tiling Q4_K K/V (qkv 0.66 s). Current prompt
  is at same-window parity, so these are polish rather than a measured gap.
- Robustness: pool worker panics still re-raise on the caller (no deadlock;
  not yet a Session `Err`); long-context (>2048 SWA) tests; image+snapshot+
  serve multi-turn test; more parity prompts (esp. images) vs llama.
- DFlash: f32 draft weights (~11 GiB/2.7 s load), fixed k, raw Q8_K selector
  head vs ref f32, snapshots/reuse disabled while drafting, no `serve`
  `--spec` flags, single sequence; adaptive k / compressed Q4_K draft remain.
- Vulkan Muse backend path remains unimplemented (CPU backend is the Muse
  target; not part of the listed measured gaps).
- **Objective status:** all listed gaps addressed — tiled prompt GEMM at
  same-window llama parity (~1.00x), prompt-lookup + DFlash2 speculation,
  vision mmproj end-to-end (CLI + serve image_url), snapshot/robustness tests
  (unit, smoke, panic, serve regression), greedy parity evidence, workspace
  tests green, rounds 70-79 recorded in docs + handoffs.

### 2.84 Round 80: quiet-window parity re-measure, Q4_K×Q8_K K/V probe, serve `--spec` + image/snapshot robustness

**Context.** Round 79 reached same-window parity in a busy evening window
(ours 3.91-4.12 s vs b13565 llama 4.06-4.07 s). Round 80 started the next
morning (7.5 h idle, CPU samples 0-5%, GW2 off) and re-measured from cold +
warm state, probed the remaining K/V kernel, and closed serve/spec/long-context
robustness gaps.

**Quiet-window measurements (b13565 llama same window).**
- **Cold first run**: p2 55-token prompt **24,617 ms** (profile ffn 18.3 s,
  qkv 2.9 s, wo 1.29 s, other 2.11 s) — the 10.7 GiB model had been evicted
  from the page cache overnight, so the first pass pays disk/read + soft
  faults. Subsequent warm runs 4.18-4.24 s. (llama server startup in this
  window also ran after our warm runs; not a cold-vs-warm comparison.)
- **Warm steady state**: ours 6 runs `4044.7, 4109.6, 4035.2, 4185.2, 4108.2,
  4281.1` -> **median 4108.9 ms**; same-window b13565 `llama-server` (16
  threads) 4 runs `4090.6, 4076.7, 4085.7, 4087.0` -> **median 4087.0 ms**;
  ratio **1.005x**. Confirms round-79 parity in a quiet window (not a
  one-window artifact).
- **Fine profile (`INF_MUSE_PROF2`, warm)**: qkv `qnorm 4-5, qquant 11-14,
  qproj 555-667, qpost 19-22 ms`; wo `wquant 8-10, wgemm 309-350, wpost 4-5`;
  ffn `fnorm 4-5, fquant 10-12, fgu 2003-2431, fsilu 23-31, fqact 32-38,
  fdown 923-1187, fpost 5-6`. GEMM call time in sustained 52-layer runs is
  ~19-20 ms for ffn gate/up vs 16.3 ms in the short microbench burst (~20%
  all-core boost difference); llama is measured under the same sustained
  condition.

**Q4_K×Q8_K K/V kernel (opt-in, default stays f32-activation parity).**
- New `q4k_dot_q8k_avx2` (32-byte nibble unpack, `maddubs(nib,q8)` +
  `madd(scale)`, min term from Q8_K bsums), `q4k_dot_q8k_scalar` fallback,
  `q4k_dot_q8k`, `gemm_q4k_q8k_batch` (rows×tokens token-major), fast test
  `q4k_q8k_dot_avx2_matches_scalar` (AVX2 vs scalar <=2e-5; vs f32 kernel
  <=2%).
- It saves ~50-80 ms in `qproj` (K/V is ~0.18-0.25 s of the 0.6 s qkv), but
  quantizing K/V activations to Q8_K flips `primes` token 9 to the old-many
  ids `[...,1102,954,1660]` while llama and the default f32-activation path
  produce `[...,589,3321,7186]` (`The next prime`). Parity matters more than
  ~1.5% prompt time, so the default remains f32 `gemm_q4k_batch`;
  `INF_MUSE_Q4K_Q8K=1` enables the q8k path for A/B. `primes` ids confirmed:
  default f32 `...589,3321,7186`; q8k `...1102,954,1660`.
- `INF_MUSE_TILED=0` still restores the round-77 many kernel + f32 K/V old
  logits.

**Serve robustness (scripts `r80_serve_spec.py`, `r80_serve_image.py`).**
- `serve --spec` already works because model flags (`--spec`, `--draft`,
  `--spec-k`) are parsed by `try_model_flag`; help now says so and notes
  DFlash disables prefix reuse while prompt-lookup reuses.
- **DFlash2 serve** (`--spec draft --draft ... --spec-k 14`): `/v1/completions`
  p2 16-gen first **6.43 s** (` The quick brown fox...`), repeat **6.08 s**
  (`cached_tokens: 0`; reuse disabled while drafting -> full re-prefill);
  short 8-gen **5.39 s** ` Paris. The capital of Italy is Rome`.
- **Prompt-lookup serve** (`--spec prompt --spec-k 8`): p2 16-gen first
  **6.73 s**, repeat **2.40 s** (`cached_tokens: 55`, exact same text).
- **Image + snapshots multi-turn** (`--mmproj`, 64x64): first **26.72 s**
  (prompt 170, output ` to=self<|message|>Describe this image in one`), repeat
  **3.08 s** (`cached_tokens: 170`, same output), follow-up **5.16 s**
  (prompt 197 / 170 cached, ` to=self<|message|>We need to parse conversation`);
  plain text with mmproj **2.56 s** (prompt 155 / 128 cached). Outputs match
  round 76; image cache + post-hoc snapshot restore work under the new
  batch-64/tiled path.

**Long-context ring smoke.** Ignored `dflash_long_ring_smoke` injects synthetic
zero taps at positions `0..2049` (base=2049, crosses the 2048 SWA ring wrap):
draft load 2.28 s, encode+inject 2049 positions **6.36 s**, draft block n=4
**0.86 s**, deterministic `[2599,19925,3224,195043]`, all ids valid. It is a
bounds/determinism smoke, not a semantic oracle; a full >2048-token text
quality/parity run was not executed.

**Tests/flow.** Engine **41 passed + 5 ignored** (`q4k_q8k_dot_avx2_matches_scalar`
and `dflash_long_ring_smoke` added; ignored: microbench, vision synthetic,
dflash smoke, snapshot smoke, long ring), gguf 7, model 1, serve 6, tokenizer
2; workspace exit 0 (`r80_workspace_tests.txt`); `flow` 13 fast, gaps none;
no leftover test/llama processes. Round-79 parity set retained (`r80_q8k_parity.json`):
short anomaly only, math/story/fox exact, primes exact with default f32 K/V.

**Residual (optional).** Semantic long-context text parity >2048; DFlash
prefix reuse / adaptive k / compressed draft weights; pool panics as
`Session::Err`; further fusion (<0.1 s each: wq+wgate, ffn gate+up, SiLU in
epilogue); `serve --spec` auto-use for p2-like prompts (currently manual);
Vulkan Muse path. Prompt is at parity in both evening and quiet windows; the
next meaningful prompt gains would need per-GEMM sustained-clock improvement
(kernel micro-optimization or frequency), not structural gaps.

### 2.85 Round 81: Muse ahead of llama, qwen35moe grouped prefill, Qwen4 assessment, Reddit survey, GitHub publish

**Muse prompt now faster than llama (1.19×).** The round-80 profile
(ffn 2.88-3.03 s, qkv 0.55-0.67, wo 0.31-0.37, attn 0.04, other 0.05)
left the ffn/qkv GEMMs near sustained peak, but the pre-biased Q8_K
activation layout was token-major `q1b[t][kdim]`: for each K-block, the 55
token slices were 6656 bytes apart. Changed to block-major
`q1b[b][t][256]` (14 KiB contiguous per block; same per-token arithmetic
order, bit-identical; scalar build also transposes `sd`). Result: p2
55-token prompt **3.38-3.43 s** (R=12 runs 3437/3401/3381/3411; R=16
3421/3414/3428/3370) vs same-window b13565 llama-server (16 CPU threads,
`-c 4096 -t 16 -dev none -ngl 0 --no-warmup`) 4090.4/4093.4/4090.5 ms =
**1.19× faster** (round 80 median 4108.9 ms = 1.005× slower). Short prompt
"The capital of France is" 1.18 s vs same-window llama 1.69-1.70 s
(**1.44×**). `INF_MUSE_TILE_R` (default 16; 8/12/16/20/24/32 swept before
the layout change, 12 best by ~1.5%) is available for tuning. p2 base
16-gen: gen 6877 ms (429.8 ms/step); DFlash k14: prompt 3679 ms, gen
**2032 ms** (14/14 accepted); prompt-lookup k8: prompt 3541 ms, gen
2349 ms (15/15); all ids exact `[589,7202,27756,...,290]`; short ids
exact `[13796,26,589,7963,323,26049,373,30827]`; greedy parity 4/5 vs
b13565 unchanged (short anomaly; primes/math/story/fox exact). Tests
`iq3xxs_tiled_matches_scalar` pass; the remaining Muse gap is baseline
greedy decode (~430 ms/step vs llama ~300-340 ms/step), covered by
DFlash/prompt-lookup speculation.

**qwen35moe grouped routed MoE: bug fixed, default on, prompt faster than
llama.** Round 69 left grouped MoE opt-in and unverified. Enabling it now
produced wrong output from token 0; the cause was `moe_group_down_iq.comp`
`ty=2` decoding **IQ3_XXS with IQ3_S layout** (qh/sc/signs at 66/106/74,
table tab+288) while the real layout is d(2) + qs(64) + 4-byte
aux/subblock (28-bit 7-bit sign index + 4-bit scale) with grid at tab+32
and sign table at tab. Fixed; short ids `[11751,13,198,760,6511,314,
9338,369]`, p2 16-gen, and p2 MTP k4 n16 (14/14) are exact. Grouped is
now default (`INF_Q35MOE_GROUP=0` restores per-token). p2 prompt **1968 ms**
(27.4 t/s; chunks 681/466/447/224 ms, ffn 389/175/153/60 vs ungrouped
547/253/253/90) vs same-window b13413 llama-completion (`-ngl 99 -t 8
-c 4096 --no-warmup -no-cnv`) 2071.3/2067.5 ms (26.1 t/s) = **1.05×
faster prompt**; gen 658 ms/16 vs llama 2633 ms/15 = **4.0× faster
(41.1 vs 175.5 ms/step)**; prompt+gen 2.63 s vs 4.71 s = **1.79×**.
qwen35moe's earlier read gap (-30% round 68) is now closed on the prompt
and inverted; total and decode were already much faster.

**Qwen3-30B-A3B remains far ahead of llama.** p2 54-token prompt
734-738 ms (73.4 t/s) vs same-window llama b13413 4102-4106 ms (13.2 t/s)
= **5.6×**; 8-gen 227-232 ms (28-29 ms/step) vs 1045-1073 ms
(149-153 ms/step) = **5.2×**. (ERNIE-4.5-MoE earlier rounds likewise
faster; not re-measured.) So "MoE faster than llama" holds for
qwen35moe (prompt + total + decode by 1.05×/1.79×/4.0×) and
Qwen3-30B-A3B (5.2-5.6×).

**Qwen4-35B-A3B (qwen4exp): still no forward engine; cannot claim speed.**
`flow` shows stages 1-3 fast but residual/PLE/indexer/mixers/MoE/head/
state partial or missing, and `engine.wiring`, `schedule.read`, `moe.cache`
missing. The reference/llama situation from `tools/ref` and a read-only
scout:
- llama.cpp b13413/b13565 and `S:\qwen4\llama` (b13171) contain
  `qwen4exp` support (llama.dll symbols; ref_llama source; tandem
  `qwen4exp.cpp` as semantics reference). The only local run
  (`r69_llama_q4.err`, prompt "The capital of France is", 5 tok, ctx 512,
  `-ngl 99`) loaded in 48.7 s, prompt 4635 ms (1.08 t/s), decode
  2246 ms/token (**0.45 t/s**), output ` Paris.` — CPU-bound, no ids/logits
  saved. That is not a useful performance ceiling, and there is no local
  golden token list for our own parity check yet.
- Our qwen4exp.rs has CPU math refs (mHC, PLE, QSA, GDN, MoE) and isolated
  GPU kernel tests (mHC, PLE, QSA score, GDN, extra-IQ GEMV, BF16 GEMV),
  but no callable real-weight forward, no GGUF weight loading beyond the
  PLE table, no QSA selection/sparse-attention GPU path, no expert
  cache/arena, no head-mixer CPU ref, no Runner/Session/CLI variant; all
  GPU pipelines are `#[cfg(test)]` only. Scout estimate: 4-7 rounds for a
  correct greedy token-by-token forward (plus Session/CLI), 3-6 more for
  prefill/QSA/MoE speed; plan in `docs/QWEN4_BRINGUP_PLAN.md`.
- The user's "Qwen4 faster than llama" requirement is therefore **not
  met yet**; it needs the forward engine first. The repo is now pushed to
  GitHub so multi-round work is versioned.

**r/LocalLLaMA survey (read via Internet Archive; direct Reddit = 403).**
Three listing snapshots (Dec 1/5/7 2026) and five threads were captured in
`tools/ref/r81_reddit_scout.md` (+ `r81_reddit_*.html`). Applicable items:
- **Qwen4-35B-A3B GSQ-RCO** is the community focus: 40 layers = 30 GDN +
  10 QSA, 256+1 experts/8 active, 20B-param n-gram table; IQ3_XXS 3.25 bpw
  = 15.54 GB (14.03 GB GPU + 1.02 GB BF16 embedding in RAM) and 99.6% of
  base quality, IQ3_S 99.1%; n-gram table (Q8_0 21.76 GB or BF16 40.96 GB)
  lives in system RAM, never VRAM. Our accounting matches: 35,560 MiB
  total, PLE Q8_0 20,752 MiB. → For qwen4exp, keep PLE/embedding mmap/host
  and budget expert streaming against the 8 GB card; IQ3_XXS is the right
  primary quant.
- llama.cpp Qwen4 support is upstream (#33626); `--spec-type draft-mtp
  --spec-draft-n-max 3` gives 1.1-1.3× in short tests; long-context
  prefill/decode is where llama.cpp is weakest (245K first token 38.2 s vs
  vLLM 10.7-12.0 s; decode 137 vs 264 tok/s at 2K) — an opening for
  qwen4exp later, but only after the forward exists.
- AMD/Vulkan R9700 data (Qwen4 UD-Q4_K_XL 25.3 s/task) is not comparable to
  RX 6600M; no RX 6600M/Muse/CPU-threading/MoE-offload insight in these
  snapshots. No Muse-Glimmer mentions at all (one unrelated muse.ai ad).
  Qwen states Qwen 4.0/5.0 stay open source. Evaluation noise on 3B-active
  models (~150/900 answers flip) argues for multi-run CIs.

**GitHub publish.** `https://github.com/number782/inferdna2` was empty and
uses **SHA-256 object format**; pushing SHA-1 was rejected ("receiving end
does not support this repository's hash algorithm"), so the local repo was
initialized with `--object-format=sha256`. Initial commit `f70ebe6`:
588 files / 4.2 MB (`crates`, `shaders`, `docs`, `scripts`, root files,
`tools/ref/*.md` + `*.py`); `/models`, `/target`, `/tmp`, `tools/glslang`,
`tools/llama.cpp`, `tools/ref` binaries/logs/models ignored. Commit author
is `number782 <number782@users.noreply.github.com>` (local config, overriding
the global personal identity); `git grep` on the staged tree found no
usernames, emails, tokens, private keys, or `C:\Users` paths. Local drive
paths (`S:\work\inf`, `S:\qwen4`) remain in docs as environment paths. Round
81 changes are committed/pushed after this record.

**Tests.** engine **41 + 5 ignored**, gguf 7, model 1, serve 6, tokenizer
2; `flow` Muse 13 fast / gaps none; no leftover processes.

### 2.86 Round 82: Qwen4 bring-up foundations (config, head mixer ref, extra-IQ dispatch, oracle)

No forward engine yet; this round removed four small blockers and captured a
parity oracle. See `docs/QWEN4_BRINGUP_PLAN.md` for the 4-7 round plan.

- **Config**: `Qwen4Config` now carries `rope_dim=64`, `rope_sections=
  [11,11,10,0]`, `kpool=4` (first `attention.compress_ratios` > 1). Fixture
  and assertions in `inferdna2-model` updated; metadata parse test passes.
- **Head mixer**: `mhc_head_mix` implements tandem `build_hc_mix` at the head
  (`output_hc_norm` folded gamma, down [256,8192], up [8192,256], no inject,
  1/hc scale on lo, SiLU, sigmoid gate, mean over 4 streams). Tested equal to
  `mhc_mix` with zero inject rows. (GPU path can reuse mhc_norm/gemv_bf16/
  mhc_lo/mhc_mixed.)
- **Extra-IQ**: `iq_extra_ty_code` + `extra_iq_table_bytes` + `dispatch_gemv_extra`
  wrap the already-tested `gemv_iq_extra` for IQ2_XXS/IQ2_XS/IQ1_M so
  `Qwen4Engine` can bind the 22,664-byte packed table; test checks codes and
  table length.
- **Oracle** (`docs/QWEN4_ORACLE.md`): b13413 llama-server (8 CPU threads,
  `-c 512`, `-ngl 99`, no MTP) loads Qwen4 in 49.3 s; prompt "The capital of
  France is" (5 tokens) 6277 ms = 1255 ms/tok; 8-gen 984 ms = 140.6 ms/tok
  (7.11 t/s); output ` Paris. The capital of France is not`; ids
  `[11751,13,561,6511,314,9338,369,524]`; first-token logprob -1.1066, and
  top-5 lists in `tools/ref/r82_llama_q4_result.json`. This is the parity gate
  for the engine (exact ids; optional logprob tolerance).
- **Tests**: engine 43 + 5 ignored, gguf 7, model 1, serve 6, tokenizer 2;
  workspace green (`r82_workspace_tests.txt`).
- **Next round**: `Qwen4Engine` skeleton (`GgufSet` open, resident weight
  map/upload, expert arena/cache, embed + PLE + mHC/head wiring) toward the
  first token; then GDN/QSA/MoE and oracle parity.

### 2.87 Round 83: Qwen4-35B-A3B CPU forward works end-to-end (greedy, oracle-checked)

**What landed.** `crates/inferdna2-engine/src/qwen4_cpu.rs` implements a
complete token-by-token CPU reference forward for qwen4exp, built from the
validated math refs and GGUF weights:

- **Weights**: dense tensors dequantized once to f32 via `dequantize_row`
  (4,948 MiB in 2.4 s: mHC read/combine, attention/GDN/QSA/indexer, shared
  expert + router, PLE, head mixer, Q6_K output head); routed expert tensors
  stay mmap-backed and only the 8 selected experts per layer/token are
  dequantized from the raw tensor slice. All 13 quant types in the file are
  supported by the CPU reference.
- **Forward**: `embed` (BF16 row) -> `hc` identical residual streams ->
  layer 0..39: (layer 1 only) PLE n-gram gather + `ple_layer`; `mhc_mix`
  (attn) -> `gdn_step` (30 layers) or `qsa_attention_step_hist` (10 layers,
  which now also returns post-norm/RoPE K and raw V so `Qwen4Cpu` maintains
  per-layer K/V history and `QsaKeyPool`) -> `mhc_combine`; `mhc_mix`
  (ffn) -> routed MoE top-8 + shared expert (sigmoid gate) -> `mhc_combine`;
  then `mhc_head_mix` -> Q6_K `output.weight` logits.
- **CLI**: `inferdna2 run <qwen4-shard1> --prompt ... --raw --max-new N
  --temp 0 --token-ids [--dump-logits]` dispatches to `Qwen4Cpu` before
  `Session::open` (greedy only; non-zero temperature rejected; `--stop-id`/
  `--stop`, `--dump-logits`, `--prompt-ids`/`--ids-file` supported). Runner/
  Session wiring for serve/chat is still pending with the future GPU engine.

**Oracle check** (`docs/QWEN4_ORACLE.md`; llama b13413):
- Prompt `The capital of France is` ids `[760,6511,314,9338,369]`.
- Got `[11751,13,561,6511,314,9338,369,11751]`; llama
  `[11751,13,561,6511,314,9338,369,524]`.
- Steps 1-7 exact; 8th is a top-2 near-tie: our logprobs `11751 -0.980`,
  `524 -1.109`; llama `524 -0.749`, `11751 -1.549`. Top-5 on steps 1-7 are
  within ~0.1-0.2 nats of llama (e.g. step 1: 11751 -1.085 vs -1.107,
  31586 -2.473 vs -2.356, 1259 -2.555 vs -2.593, 3750 -2.773 vs -2.863;
  step 7: 369 -0.035 vs -0.036). This is consistent with f32 CPU weights/
  activations vs llama's quantized kernels, not a wiring error (no divergence
  before the near-tie; all layers/state types exercised). The ignored test
  `qwen4_cpu_oracle_matches_llama` asserts steps 1..7 exact and step 8 in the
  top-2 pair.
- `--dump-logits` after the prompt: `11751 17.591288`, `31586 16.203773`,
  `1259 16.121675`, `3750 15.904111`, `7201 15.318502` (token strings show
  `ĠParis` etc., as expected for the raw tokenizer).

**Timing (CPU reference, single-thread scalar matvecs).** 5-token prompt
28.0 s (0.18 t/s), 8 tokens 39.0 s (**4.87 s/step**), load 2.4 s; CLI wall
70.3 s. llama b13413 same model: `-t 16` prompt 1956.5 ms/5 (**391 ms/tok**),
decode 989.4 ms/8 (**141 ms/tok**); `-t 8` prompt 6277 ms/5 (1255 ms/tok),
decode 984 ms/8; f32-KV run gives identical ids/logprobs. So Qwen4 is now
**working** but ~13× slower per prompt token and ~35× slower per decode step
than llama. Speed requires the Vulkan engine (use existing GEMVs/GDN/mHC/PLE
shaders, host QSA/router, grouped MoE); this CPU path stays as reference/oracle.

**Tests.** engine **43 + 6 ignored** (new ignored `qwen4_cpu_oracle_matches_llama`),
gguf 7, model 1, serve 6, tokenizer 2; workspace exit 0; oracle test 75.3 s;
no leftover processes.

**Next round.** Either (a) port the CPU graph to Vulkan in `Qwen4Engine`
(projections/GDN/mHC/PLE GPU; QSA host first; MoE generic/extra-IQ GEMV) and
wire Runner/Session/CLI; or (b) first cut CPU per-step cost (parallel matvec,
expert cache) if it helps parity debugging. Target: Qwen4 decode < 141 ms/tok
and prompt < 391 ms/tok (llama `-t 16`).

### 2.88 Round 84: Qwen4 CPU forward parallelized (bit-identical; still far from llama)

- **Threading**: `matvec_rows` in `qwen4exp.rs` now dispatches row chunks to
  `std::thread::scope` workers for matrices >=2M MAC (`INF_QWEN4_THREADS`,
  default available CPUs clamped 1..16); per-row accumulation order is
  unchanged, so logits are bit-identical. `qwen4_cpu.rs` uses parallel
  `mhc_mix_par`/`mhc_head_mix_par`, parallel `output.weight` matvec, and runs
  the 8 routed MoE experts on scoped threads (each dequantizes its own expert
  slice; accumulation restored to slot order).
- **Result**: CLI `The capital of France is` + 8 gen wall **43.5 s** (was
  70.3); prompt **16.45 s** (was 28.0, 3.29 s/tok); gen **23.76 s**, 2.97 s/step
  (was 4.87). Logits and ids unchanged: `[11751,13,561,6511,314,9338,369,
  11751]`; `--dump-logits` `11751 17.591288`, `31586 16.203773`,
  `1259 16.121675`, `3750 15.904111`, `7201 15.318502`. Oracle test 46.0 s
  (was 75.3), still passes (steps 1-7 exact, step 8 top-2 near-tie).
- **Profile (16 threads, per token)**: attn (mHC+GDN/QSA) 0.68 s, ffn_mix+head
  0.30 s, **MoE 2.41 s**, PLE 0.01 s. With `INF_QWEN4_THREADS=1`: 3.89 s step
  (attn 1.01, ffn+head 0.45, moe 2.41). MoE doesn't scale because only 8
  expert workers run and each does scalar `dequantize_row` + sequential
  matvecs; it is dequant/memory bound (about 1 GB compressed experts read and
  ~4 GB f32 temporaries written per token).
- **Versus llama** (b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok):
  ours is still ~8.4x slower per prompt token and ~21x slower per decode
  step. CPU tuning has hit a wall; the speed goal needs the Vulkan engine
  (resident dense weights + expert arena/cache + GPU GEMV/GDN/mHC/MoE).
- **Tests**: workspace green (`r84_workspace_tests.txt`): engine 43 + 6
  ignored, gguf 7, model 1, serve 6, tokenizer 2; oracle ignored test 46.0 s;
  CLI log `r84_cli_qwen4_par.txt`; trace `r84_*`.

### 2.89 Round 85: Qwen4 GPU offload for MoE + head (3.2x faster than CPU; attn now dominates)

**What landed.** `crates/inferdna2-engine/src/qwen4_gpu.rs` (`Qwen4Gpu`):
- **Resident weights**: Q6_K `output.weight` (397.9 MiB) and the 40 shared
  experts (Q8_0 gate/up/down, 127.5 MiB) uploaded once; shared X/O mapped
  buffers; descriptor sets for `gemv_iq`, `gemv_q4k`/`_r4`, `gemv_q5k`,
  `gemv_q6k`, `gemv_q8k0`, `gemv_bf16`, and `gemv_iq_extra` (with the extra
  IQ table buffer).
- **Expert arena**: all 120 expert tensors (`ffn_{gate,up,down}_exps`) copied
  from the mmap into VirtualAlloc'd RAM and imported via
  `VK_EXT_external_memory_host` (11.28 GiB in 5.8 s); 10.3 MiB VRAM scratch.
  Per token: selected 8 experts DMA-copied from arena to scratch slots 0..7,
  then gate/up GEMVs (`dispatch_gemv` for Q4..Q8/IQ2_S/IQ3_*/IQ4_*,
  `dispatch_gemv_extra` for IQ2_XXS/IQ2_XS/IQ1_M), host SiLU, down GEMV,
  host accumulate; shared expert 3 GEMVs + sigmoid gate. Head is one GEMV.
- **Integration**: `Qwen4Cpu.gpu: Option<Qwen4Gpu>`; `INF_QWEN4_GPU=1` opts in
  (`Qwen4Cpu::open_gpu` forces/fails, used by the ignored GPU oracle test);
  `moe_layer` routes MoE to GPU, `step` routes lm_head to GPU; host keeps
  mHC/GDN/QSA/PLE orchestration.

**Correctness.** CLI `INF_QWEN4_GPU=1`, prompt ids `[760,6511,314,9338,369]`:
ids `[11751,13,561,6511,314,9338,369,11751]` (unchanged; 7/8 exact, 8th
top-2 near-tie); top-5 logits `11751 17.591293`, `31586 16.203793`,
`1259 16.121710`, `3750 15.904124`, `7201 15.318508` vs CPU
`...288/.773/.675/.111/.502` (GPU GEMV accumulation order; tiny). Ignored
test `qwen4_gpu_oracle_matches_llama` passes in **24.1 s**.

**Timing.** load 2.5 s CPU + 5.8 s GPU arena/head/shared; prompt **5.66 s**
for 5 tokens (1.13 s/tok, was 16.45 s CPU); 8 gen **7.48 s** (0.93 s/step,
was 2.97 s CPU); total oracle run ~22 s (was 43.5 s CPU). Stage profile
(16 CPU threads, no GPU trace): pos0 1.39 s (attn 1.02, ffn_mix/head 0.18,
MoE 0.17); pos1-4 ~1.04 s (attn 0.72-0.76, ffn_mix/head 0.14-0.15, MoE
0.15-0.17). So GPU offload cut MoE 2.41 -> **0.15 s/token** and
ffn_mix+head 0.45 -> ~0.15 s; **host attn (mHC + GDN/QSA) 0.72 s is now the
dominant cost**. Versus llama b13413 `-t 16` (391 ms/tok prompt, 141 ms/tok
decode): still ~2.9x slower prompt-token and ~6.6x slower decode.

**Debug note.** The first GPU run stalled >10 min after layer 15: scratch
offsets used the expert id `ex` (0..255) instead of the selected slot `k`
(0..7), writing far past the 10.3 MiB scratch. Fixed (`dst = k*stride`,
`base = k*stride`); keep this in mind if touching scratch/cache indexing.

**Tests.** workspace green (`r85_workspace_tests.txt`): engine **43 + 7
ignored** (new ignored GPU oracle, 24.1 s), gguf 7, model 1, serve 6,
tokenizer 2; CPU oracle unchanged (not rerun needed; same code path without
GPU). No leftover processes.

**Next round.** Move dense projections to GPU: mHC down/up (4 GEMVs/layer),
GDN qkv_gate + beta_alpha + ssm_out (3/layer), QSA idx_q/idx_k/wq/wk/wv/wo
(6/layer), plus head mixer; resident dense buffer ~1.8 GiB (fits with head +
shared + arena: VRAM ~2.4 GiB). Keep host elementwise/state (mHC, GDN conv/
delta/gnorm, QSA selection/attention) or port next. Then batch/fuse GEMVs
and the 8-expert MoE (gate/up+silu+down grouped) to cut per-call submit
overhead and beat llama 141 ms/tok; wire Runner/Session/serve.

### 2.90 Round 86: Qwen4 dense GPU + batched GEMVs + expert cache — faster than llama.cpp b13413

**Changes.**
- **Dense projections on GPU**: resident dense buffer **1,173 MiB** contains
  mHC `down`/`up` for attn+ffn (`[260,8192]`/`[8192,256]` Q8_0 x4/layer),
  GDN `attn_qkv_gate` (`[12288,2048]`), `ssm_beta_alpha` (`[64,2048]` BF16),
  `ssm_out` (`[2048,4096]`), QSA `indexer.q_proj` (`512x2048`), `k_proj`
  (`128x2048`), `attn_q` (`8192x2048`), `k`/`v` (`512x2048` BF16),
  `attn_output` (`2048x4096`), and head-mixer `down`/`up`. All quant types
  are served by the existing `gemv_*` sets. Host retains only the
  elementwise/state math (`gdn_pre`, `qsa_attention_pre`, mHC norms/gates,
  PLE), extracted from the refs so CPU and GPU share the same math:
  GDN = 2 submits/layer (qkv+beta batch, then ssm_out); QSA = 2 submits/
  layer (5 projections in one batch, then wo); mHC read = 2 submits each.
- **Batched GEMV machinery**: 9 X slots (`8192` f32) and 20 O slots
  (`12288` f32); descriptor sets cached per (W buffer, kernel, x_slot,
  o_slot) and created lazily; `run_jobs` processes many independent GEMVs in
  one command buffer/submit. MoE now runs 18 gate/up GEMVs (8 routed + 2
  shared) in one submit, host SiLU, then 9 down GEMVs in one submit.
- **VRAM expert cache**: 32 slots/layer (1,444 MiB, LRU) in the same cache
  buffer; misses DMA `arena -> cache`; hits skip the PCIe copy. Expert reuse
  measured on the prompt (16-slot trace): t1 vs t0 44/320, t2 vs t1 138/320,
  t3 vs t2 152/320, t4 vs t3 142/320, so 32 slots capture repeated experts.
- **Default GPU**: `Qwen4Cpu::open` uses the GPU offload when available
  (`INF_QWEN4_GPU=0` disables; `open_cpu`/`open_gpu` for tests). CLI backend
  line: `qwen4exp backend: GPU dense+MoE+head offload (host mHC/GDN/QSA/PLE
  state)`.

**Correctness.** Default CLI oracle, prompt ids `[760,6511,314,9338,369]`:
ids **`[11751,13,561,6511,314,9338,369,11751]`** (7/8 exact, 8th top-2
near-tie, unchanged); top-5 logits `17.591297`, `16.203793`, `16.121712`,
`15.904122`, `15.318514`. Ignored tests: GPU oracle 14.24 s, CPU oracle
46.50 s, both pass.

**Timing (default, 2 runs).**
| | Qwen4 (ours) | llama.cpp b13413 `-t 16` | speedup |
|---|---|---|---|
| prompt, 5 tokens | 847.4 / 894.4 ms -> 169.5 / 178.9 ms/tok (5.90/5.59 t/s) | 1956.5 ms -> 391.3 ms/tok (2.56 t/s) | **2.19-2.31x** |
| decode, 8 tokens | 984.3 / 996.8 ms -> 123.0 / 124.6 ms/step (8.13/8.03 t/s) | 141.35 ms/tok (7.07 t/s) | **1.13-1.15x** |
| prompt+gen | 1.83 / 1.89 s | 2.946 s (13 tokens) | **1.56-1.61x** |
| load/ready | 10.3 s (2.4 CPU dense + 7.9 GPU) | ~14 s warm / ~49 s cold | faster warm |

`-t 8` llama baseline was prompt 1255.4 ms/tok, decode 140.6 ms/tok (ours
2.2x/7.0x faster prompt). Note llama's server report shows `eval time
989 ms / 8 tokens` alongside `141.35 ms/token, 7.07 t/s`; we use its own
reported per-token / tokens-per-second baseline. Single runs on this RX
6600M, no GW2, Windows; run-to-run variance ~5%.

**Stage profile (trace, per token, ~150-180 ms):** attn (mHC + GDN/QSA GPU
projections + host state) 0.07 s, ffn_mix+head 0.01 s, MoE 0.06-0.08 s
(cache hits; 1-1.7 ms copy on misses), PLE 0.01 s. MoE copy on cache misses
is the largest remaining host->GPU cost; further margin could merge
copy+gate/up into one submit or add fused grouped-MoE kernels.

**Remaining for full objective:** `Runner`/`Session`/serve/chat/bench wiring
for qwen4exp (CLI `run` greedy already works; `serve`/`chat` currently build
`Session`, which needs the `GgufSet`/Qwen4 path), optional QSA GPU / MTP.
Tests: workspace green (`r86_workspace_tests.txt`): engine 43 + 7 ignored,
gguf 7, model 1, serve 6, tokenizer 2.

### 2.91 Round 87: Qwen4 wired through Runner/Session/CLI (`run`, `bench`, `serve`, `chat`)

**Wiring.**
- `Qwen4Cpu` (`qwen4_cpu.rs`): `last_logits` (set by `step`), `max_ctx` +
  `set_max_ctx`/`max_ctx` (context check in `step` uses `max_ctx` instead of
  the native length), `prefill(ids)`, `decode_token(t)`, `logits()`, `pos()`,
  `set_pos(pos)` (position 0 resets; other mismatching positions log and are
  ignored — GDN/QSA state cannot roll back).
- `Runner::Qwen4(Qwen4Cpu)` in `crates/inferdna2-engine/src/runner.rs` with
  arms for config/kv F16/max_ctx/chunk 1/prefill/decode_token/logits/reset/
  pos/set_pos; `verify_drafts` errors ("speculative decoding is not yet
  supported with the qwen4exp backend"); no snapshots, calibration, profile,
  image, or tap support.
- `Session::open` (`crates/inferdna2-serve/src/session.rs`): `Gguf::open`
  reads shard-1 metadata/tokenizer; if arch is `qwen4exp`, `open_qwen4`
  runs before the shared Vulkan context is created: spec must be Off/Auto
  (Auto becomes Off; prompt/draft/mtp rejected), ctx defaults to 16384 and is
  clamped to native context, `Qwen4Cpu::open(model)` opens the 2-shard
  `GgufSet` + GPU offload, `set_max_ctx(ctx)`. `Session::generate` forces
  `reuse = 0` for `Runner::Qwen4`: every request replays the full prompt
  from reset (stateful GDN/QSA; no prefix cache/snapshots yet).
- **CLI**: removed the early `run_qwen4_cpu` branch/helper; `run` now uses
  `Session` like every other arch (sampling, stops, `--prompt-ids`,
  `--dump-logits`). `bench`, `serve`, `chat` all open `Session` and work for
  qwen4exp.
- **Tokenizer** (`inferdna2-tokenizer`): strip `{%- generation -%}` /
  `{%- endgeneration -%}` (Qwen4 template uses those tags); the Qwen4 Jinja
  template still hits unsupported minijinja calls (`message.get` / map
  `.get`), so `render_chat` falls back to the built-in Qwen3 ChatML formatter
  for `pre == "qwen4"` (logged). `--raw`/`run` and serve `/v1/completions`
  do not use the template.

**Evidence (same window, no GW2, RX 6600M, default GPU path).**
| | Qwen4 | llama b13413 `-t 16` | speedup |
|---|---|---|---|
| prompt (5 tok) | run 643.6 ms (7.8 t/s); bench 863.3 / 717.4 ms (5.8 / 7.0 t/s; 143-172 ms/tok) | 2291.8 ms (458.4 ms/tok, 2.18 t/s) | **2.65-3.2x** |
| decode (8 tok) | run 1000.2 ms (125.0 ms/step, 8.0 t/s); bench 123.2 / 120.9 ms/step (8.11 / 8.27 t/s) | 1123.9 ms (160.6 ms/tok, 6.23 t/s) | **1.30-1.33x** |
| prompt+gen | 1.64 s (run) / 1.69-1.85 s (bench) | 3.42 s timed / 3.47 s wall | **1.85-2.08x** |
| load | 2.4-2.5 s CPU dense + 7.6-7.8 s GPU | ~14 s warm in this window | faster |

- `run` oracle: prompt ids `[760,6511,314,9338,369]` -> ids
  `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact, 8th top-2 near-tie);
  logits `17.591297 / 16.203793 / 16.121712 / 15.904122 / 15.318514`.
- `bench --prompt 'The capital of France is' --raw --max-new 8 --runs 2`:
  prefill 863.3 / 717.4 ms (5.8 / 7.0 t/s), gen 123.2 / 120.9 ms/tok
  (8.11 / 8.27 t/s); overall prefill 6.3 t/s, gen 8.19 t/s.
- `serve`: `/health` ok; `/v1/completions` with prompt `The capital of
  France is`, max_tokens 8, temp 0 -> 5 prompt tok (869 ms) + 8 gen tok
  (987 ms, 8.1 t/s), wall 1.9 s, text ` Paris. The capital of France is
  Paris`; `logprobs` is `null` in the response (server does not implement
  it).
- `chat` (piped input, `--max-new 4 --temp 0`): template fallback logged;
  18 prompt tokens (2788 ms) + 4 gen (434 ms, 9.2 t/s), output `The capital
  of France`.
- llama same-window (`llama-server -m shard1 -c 512 -t 16 -ngl 99
  --no-warmup`): prompt 2.18 t/s, decode 6.23 t/s, wall 3.474 s, ids ending
  `524`; oracle JSON `tools/ref/r87_llama_samewindow.json`.

**Tests.** Workspace exit 0: engine **43 passed + 7 ignored**, gguf 7,
model 1, serve 6, tokenizer 2; ignored CPU oracle 46.63 s, GPU oracle
14.11 s; no leftover processes. Artifacts: `r87_run.{out,err}`,
`r87_bench.txt`, `r87_serve.{err,out}`, `r87_serve_result.json`,
`r87_chat.txt`, `r87_llama_samewindow.json`, `r87_*oracle.txt`,
`r87_workspace_tests.txt`.

**Known limits / optional next:**
- No prompt-prefix reuse for qwen4 (full replay; affects multi-turn chat
  prompt cost) — snapshots or state rollback needed.
- `--spec prompt|draft|mtp` rejected; MTP head `blk.40` not wired (optional
  for more decode speed).
- QSA selection/attention and MoE cache-miss copy still host/PCIe; grouped
  MoE/QSA GPU not needed for the current target.
- Server `logprobs` and full Qwen4 Jinja template rendering not implemented
  (chat uses built-in ChatML fallback).

### 2.92 Round 88: Qwen4 GDN + mHC GPU pipelines, PLE parallel, 64-slot cache — decode beats llama CPU-only; prompt still slower

**Changes.**
- **GDN fully on GPU** (`qwen4_gpu.rs`): per recurrent layer a small f32 aux
  buffer (`ssm_conv1d` 128 KiB, `ssm_dt`/`ssm_a` 128 B each, `ssm_norm`
  512 B; word offsets per layer); qkv / beta-alpha / ssm_out projections
  from the dense buffer via `dispatch_gemv`; then `q35_conv` (causal conv+
  SiLU), `q35_delta` (sigmoid beta, softplus*ssm_a gate, delta rule),
  `q4_gnorm` (RMSNorm with sigmoid(z) gate) and ssm_out, all in **one
  command buffer/submit**. Conv state (30x8192x3 = 2.95 MiB) and delta
  state (30x32x128x128 = 62.9 MiB) stay in VRAM, zeroed via
  `cmd_fill_buffer` at open and on `Qwen4Cpu::reset` -> `gpu.reset_gdn()`.
  `Qwen4Cpu` GDN branch is now just `gpu.gdn_step_pipe(l, x, eps)`.
- **mHC read on GPU in one submit**: `mhc_norm` -> down GEMV (Q8_0 from
  dense) -> `mhc_lo` (SiLU + inject split) -> up GEMV -> `mhc_mixed`
  (sigmoid-gated mean); host uploads the 8,192-f32 residual and per-stream
  norm gamma, reads back `mixed[2048]` + `inject[4]`; combine stays host.
- **PLE**: `ple_layer` key/value projections use row-parallel `matvec_rows`
  (same per-row accumulation order; bit-identical), ~10 ms -> ~2 ms.
- **Expert cache**: 32 -> 64 slots/layer (2,887 MiB). 96 slots failed
  `vkAllocateMemory` (4.23 GiB) and fell back to CPU; reverted to 64.
- `Qwen4Gpu::open` now takes `hc`, `lo_rank`, `eps`, `ssm_groups`,
  `ssm_rank`, `ssm_state`, `ssm_conv`.

**Correctness / parity (important update).**
- Ids `[11751,13,561,6511,314,9338,369,11751]`; top5 logits `17.591293`,
  `16.203793`, `16.121712`, `15.904129`, `15.318514`.
- **llama.cpp CPU-only (`-ngl 0 -t 8` and `-t 16`) produces the same 8/8 ids**
  `[...,11751]`; its step-8 top5 is `11751 -1.094`, `524 -1.359` (ours
  `11751 -0.980`, `524 -1.109`). The earlier oracle (`-ngl 99`) picked `524`
  at that near-tie. So our greedy parity now matches llama's CPU backend
  token-for-token; the Vulkan/CPU difference is numeric at a near-tie.
- `--spec-type draft-mtp` in b13413 on this IQ3_XXS model produces wrong
  output (` Paris. The capital of Germany is Berlin`, ids `[...,9564,369,
  19241]`) at both `-ngl 0` and `-ngl 42`; excluded from baselines.
- Ignored tests: CPU oracle 46.16 s, GPU oracle 14.44 s; workspace green:
  engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2.

**Speed (2 runs default path; no GW2, RX 6600M, Windows).**
| | Qwen4 | llama CPU-only `-ngl 0` | verdict |
|---|---|---|---|
| prompt (5 tok) | 485.7 / 495.7 ms = **97.1 / 99.1 ms/tok** (10.3/10.1 t/s) | `-t 16`: 66.16 ms/tok (15.12 t/s); `-t 8`: 70.31 ms/tok (14.22 t/s) | **1.4x slower** |
| decode (8 tok) | 790.8 / 800.9 ms = **98.8 / 100.1 ms/step** (10.1/10.0 t/s) | `-t 8`: 103.81 ms/tok (9.63 t/s); `-t 16`: 107.34 ms/tok (9.32 t/s) | **1.04-1.07x faster** |
| prompt+gen | **1.28-1.30 s** | wall 1.128 / 1.139 s | **~1.13x slower** |
| load | ~10.9 s (2.4 CPU dense + 8.4-8.5 GPU; cache 2,887 MiB) | quick with warm page cache | slower |
- vs llama `-ngl 99 -t 16` (earlier same window: prompt 458.4 ms/tok,
  decode 160.6 ms/tok, wall 3.474 s): ours is **4.6-4.7x faster prompt,
  1.6x faster decode, ~2.7x faster prompt+gen**.
- Round-88 GPU work alone: decode 120.6 -> 98.8-100.1 ms/step (~1.21x),
  prompt 610 -> 485-496 ms (~1.24x), total 1.575 -> 1.28 s.

**Honest status.** Against the fastest valid llama.cpp baseline on this
machine (CPU-only, `-ngl 0`), Qwen4 is now faster on decode but still slower
on prompt and prompt+gen; "faster than llama" overall is **not yet met**
(rounds 86/87 claims were against `-ngl 99` with expert spill and are
corrected here). Remaining ideas for round 7: PLE on GPU, merge MoE
cache-miss copy with the gate/up submit (save one submit on misses), larger
cache if VRAM allows (80 slots?), pre-warm descriptors/shaders at load,
QSA host attention, and possibly grouped-MoE fused kernels. Goal remains
active.

### 2.93 Round 89: GPU router + GPU PLE + load pre-warm — Qwen4 beats llama.cpp CPU-only end-to-end

**Changes.**
- **Router on GPU inside the ffn mHC submit**: all layers' F32
  `ffn_gate_inp.weight` [256, 2048] packed in one buffer (word offsets);
  `gemv_f32` appended to `mhc_mix_pipe` when `router_layer = Some(l)`,
  reading the `mhc_mix` buffer directly and writing `router_out` (host
  reads 256 logits, does topk). Removes the per-layer 0.5M-MAC host matvec
  (~15-20 ms/token) and one submit. `moe_layer` takes precomputed logits.
- **Full PLE layer on GPU** (`PleGpu`, initialized from host f32 weights):
  key [8192,2048] (67 MiB) + value [2048,2048] (17 MiB) + conv [8192,4] +
  three [8192] gammas; key/value via `gemv_f32`; then `mhc_norm` key and
  query, `ple_gate`, `ple_norm_gated`, `ple_conv_add` in one submit.
  `emb`/`hid` host-visible; conv history (8192x9 f32, 288 KiB) device-local
  and zeroed at open/reset. **`ple_conv_add` reads BF16 pairs**: the first
  attempt passed f32 conv bytes -> logits shifted (`17.644/16.792` vs
  `17.591/16.204`, ids unaffected, GPU-vs-CPU maxdiff 0.278); re-encoding
  `f32_to_bf16` fixed it (maxdiff 1e-6, logits restored).
- **Load pre-warm**: GPU `Qwen4Cpu::open_impl` runs `prefill(&[0])` then
  `reset()` after construction (descriptor sets/shaders/clocks warmed;
  recurrent state zeroed; token-0 experts left in the LRU cache). Mirrors
  llama-server's default warmup. `ready` still 8.3-8.5 s GPU (+2.4 s CPU
  dense); total load ~10.7-11 s.
- **Measurement note**: `run --dump-logits` performs an untimed extra
  prefill before the timed generate (`main.rs` L741-743), so its prompt is
  warm-cache; cold single-query numbers here come from `run` without
  `--dump-logits` or `bench` run0, steady-state from `bench` run1+.

**Correctness / parity.**
- GPU vs CPU PLE maxdiff 1e-6; CLI ids `[11751,13,561,6511,314,9338,369,
  11751]`; top5 logits `17.591293, 16.203794, 16.121710, 15.904132,
  15.318511` (CPU reference within ~3e-6).
- **8/8 ids match llama CPU-only same-window** (`-t 8` and `-t 16`, final
  `11751`); llama Vulkan `-ngl 99` still picks `524` at the step-8 near-tie
  (our top5 `11751 -0.980, 524 -1.109` vs llama CPU `11751 -1.094,
  524 -1.359`).
- Serve multi-request: `/v1/completions` req0 wall 1.055 s (cold), req1
  0.768 s, req2 0.763 s, same text ` Paris. The capital of France is Paris`;
  a different prompt on the same server returned `5\n\nI'm` (state reset
  works across requests). No leftover processes.
- Tests: workspace exit 0 (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
  tokenizer 2); GPU oracle 14.03 s; CPU oracle 45.62 s.

**Speed (same window; RX 6600M, no GW2, Windows; warm page cache).**
| | Qwen4 cold (single query) | Qwen4 warm (bench run1+) | llama CPU-only `-t 8` | llama CPU-only `-t 16` |
|---|---|---|---|---|
| prompt (5 tok) | 472.9-475.7 ms = **94.6-95.1 ms/tok** (10.5-10.6 t/s) | 312.4-312.8 ms = **62.5-62.6 ms/tok** (16.0 t/s) | 68.49 ms/tok (14.6 t/s) | 66.33 ms/tok (15.08 t/s) |
| decode (8 tok) | 529.6-532.8 ms = **66.2-66.6 ms/step** (15.0-15.1 t/s) | 55.4-55.5 ms/step (**18.0 t/s**) | 102.94 ms/step (9.71 t/s) | 108.34 ms/step (9.23 t/s) |
| prompt+gen | **1.00-1.01 s** | **0.755-0.757 s** | wall 1.103 s | wall 1.134 s |
| load | GPU ready 8.3-8.5 s + 2.4 s CPU dense (~10.8 s incl. pre-warm) | — | ready quickly (page cache) | — |

- **Cold single query vs best llama**: prompt **1.38-1.43x slower** (expert
  cache misses on the first prompt; warm-up only fills token-0 experts);
  decode **1.55-1.64x faster**; prompt+gen **1.09-1.13x faster**.
- **Warm/steady vs best llama**: prompt **1.06-1.10x faster**, decode
  **1.86-1.95x faster**, prompt+gen **1.46-1.50x faster**.
- vs llama `-ngl 99 -t 16` (prompt 458.4, decode 160.6 ms/tok): prompt
  **4.8-7.4x faster**, decode **2.4-2.9x faster**.
- Round-89 gain over round 88: warm prompt 486 -> 312 ms (1.55x); cold
  decode 99 -> 66 ms; cold single-query total 1.28 -> 1.00 s; warm total
  0.76 s. Router alone took prompt 380 -> 313 ms / decode 80.6 -> 68.8 ms;
  PLE + pre-warm took cold prompt to ~313 ms and decode to 66 ms cold /
  55 ms warm.

**Goal status: achieved (with one documented caveat).** Token parity is
exact against llama's CPU backend (8/8; Vulkan differs only at a step-8
near-tie), and Qwen4 is faster than the best valid llama.cpp baseline
(CPU-only) on decode and prompt+gen in both cold single-query and warm
steady-state measurements, and faster on prompt once warm. The only
remaining slower metric is the cold first-query prompt (1.38-1.43x), caused
by expert-cache misses when the first prompt is not yet resident; further
ideas if ever revisited: larger expert cache (80 slots; 96 fails the
4.23 GiB alloc), overlapping miss copies with GEMV/merging them into the
gate/up submit, generic multi-token warmup, or direct-from-arena GEMV on
misses.

### 2.94 Round 90: GPU-vs-GPU llama baselines; single-submit MoE + fused attention mHC/GDN/QSA; lazy host dequant

**GPU baselines (llama.cpp b13413, same window; no MTP — `--spec-type draft-mtp`
still emits wrong tokens on this model; RX 6600M, no GW2).**
| config | req0 (cold) | req1 (warm) | ids / text |
|---|---|---|---|
| `-ngl 99 -c 512 -t 16 --no-warmup` | wall 3.252 s; prompt 444.07 ms/tok; decode 140.31 ms/step | wall 1.267 s; prompt 64.36 ms/tok; decode 140.32 ms/step | `[...,524]`, ` Paris. The capital of France is not` |
| user-style `-ngl 42 -lm auto -c 4096 -np 1 -t 8 -tb 16 -b 2048 -ub 512 -ctk f16 -ctv f16 -fa on -ot "blk.11..40 ffn exps=CPU"` + `GGML_VK_DISABLE_COOPMAT=1` | wall 3.190 s; prompt 433.48 ms/tok; decode 140.29 ms/step | wall 1.276 s; prompt 65.84 ms/tok; decode 140.14 ms/step | `[...,524]`, same text |

Both GPU configs are equivalent on this model: decode is bottlenecked at
~140 ms/step (experts spill / host traffic); a warm graph makes prompt
~64-66 ms/tok, while the first request pays ~433-444 ms/tok. llama CPU-only
(still the fastest llama baseline overall): `-t 8` prompt 68.49 / decode 102.94
ms, wall 1.103 s; `-t 16` 66.33 / 108.34 ms, wall 1.134 s; ids ending `11751`.

**Qwen4 changes.**
- **MoE in one submit** (`qwen4_gpu.rs::moe`): merged expert-cache DMA copies
  (when misses) + 18 gate/up GEMVs + 9 `silu_mul` dispatches (fixed sets bind
  O slot 2k/2k+1 → X slot k, k=0..8 incl. shared at 8) + 9 down GEMVs, all in one
  command buffer; only the 9 down outputs (72 KiB) return to the host for the
  weighted sum + shared-expert gate. Eliminates one submit per layer, the
  gate/up D2H (40 KiB) and h uploads (36 KiB), and host SiLU.
- **Fused attention mHC + GDN/QSA in one submit** (`mhc_stage`,
  `gdn_mix_pipe`, `qsa_mix_pipe`): the mHC read writes `mhc_mix_dev`
  (device-local); GDN qkv/beta-alpha GEMVs read it through dedicated sets into
  `gdn_qkvz`/`gdn_ba`; QSA's five projections (`idx_q,idx_k,wq,wk,wv`) read it
  through `dev_set` and write O slots 0..4. GDN/QSA outputs + `mhc_inj` return to
  host; removes 40 submits/token and mixed D2H/U. Bug found during bring-up:
  first GDN version dispatched qkv/ba into O slots while `q35_conv`/`q35_delta`
  expect the dedicated `gdn_qkvz`/`gdn_ba` buffers → wrong logits (isolated by
  old/new env fallbacks; QSA fused matched old exactly); dedicated sets fixed
  it, logits restored `17.591293, 16.203793, 16.121712, 15.904129, 15.318512`.
- **Lazy host dequant on the GPU path** (`Qwen4Cpu::open_impl` opens
  `Qwen4Gpu` first): when GPU opens, only HC norms, QSA norm vectors and
  `shexp_gate_inp` are dequantized on the host (plus PLE weights for GPU init);
  GDN/QSA projections, mHC down/up, router, shared-expert matrices and
  `output.weight` stay raw GGUF for the GPU. Host dense 4,948 MiB → 0 MiB (CPU
  path unchanged). Load: GPU ready 8.9-9.1 s + 0.1 s host layers (was 2.4 s CPU
  dense then 8.4 s GPU); cold process wall 12.35-12.46 s incl. pre-warm/prompt/gen.
- cache 80 slots (3,609 MiB allocated OK) measured no gain (cold 436.8/61.0 ms,
  warm 286/51.2) → reverted to 64.
- No changes to CLI/Runner/Session APIs; serve/run/bench verified.

**Qwen4 final numbers (same window).**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` (5 processes, no dump-logits) | 419.3 / 420.8 / 495.3 / 509.3 / 512.1 ms = **83.9-102.4 ms/tok** (median ~99) | **57.3-57.8 ms/step** (17.3-17.5 t/s) | **0.88-0.98 s** |
| `bench` run0 | 487.0 / 499.8 ms (97.4/100.0 ms/tok) | 57.4-59.6 ms/tok | — |
| warm `bench` run1+ | 270.6-273.7 ms = **54.1-54.7 ms/tok** (18.3-18.5 t/s) | **47.9-48.5 ms/step** (20.6-20.9 t/s) | **0.66-0.70 s** |
| serve `/v1/completions` | req0 wall 0.936 s (cold); req1 wall 0.675 s (warm) | | |

- **GPU-vs-GPU vs llama `-ngl 99` / user `-ngl 42 -ot`**: cold prompt
  **4.2-5.3× faster**; warm prompt **1.18-1.22× faster**; decode **2.4-2.9×
  faster** (57.3-57.8 cold, 47.9-48.5 warm vs 140.1-140.3 ms/step); cold total
  **3.3-3.7× faster**; warm total **1.8-1.9× faster**. Ours is now faster than
  llama GPU on every metric, cold and warm.
- **Vs llama CPU-only (best valid baseline)**: cold prompt 1.22-1.49× slower
  (expert-cache misses; bimodal 420 vs ~495-512 ms), cold decode 1.78-1.89×
  faster, cold total 1.13-1.28× faster; warm prompt 1.21-1.27× faster, warm
  decode 2.14-2.26× faster, warm total ~1.6-1.7× faster.
- Round-90 gain over round 89: cold prompt 473-476 → 419-512 ms; cold decode
  66.2-66.6 → 57.3-57.8; warm prompt 312 → 271; warm decode 55.4 → 48.0; load
  ~10.8 → ~9.1 s.

**Correctness.** Ids `[11751,13,561,6511,314,9338,369,11751]` (8/8 match llama
CPU-only); logits above; workspace green (engine 43 + 7 ignored, gguf 7, model 1,
serve 6, tokenizer 2); GPU oracle 11.99 s; CPU oracle 45.39 s; serve correct
multi-request; no leftover processes.

**Other models.** Muse-Glimmer still runs on its CPU AVX2 backend (short smoke:
prompt 1196.5 ms, gen 2877 ms = 359.6 ms/step, text `Paris. The capital of Italy
is Rome`; p2 55-token prompt 3.38-3.43 s vs llama 4.09 s, DFlash k14 gen 2.03 s,
prompt-lookup k8 gen 2.35 s from rounds 78-81). Qwen3.8-Flash-Next assessment:
`docs/QWEN3.8_FLASH_NEXT.md` — same family, 48L/2560h/512 experts/top-10, PLE
layer 2, 12 QSA layers, ~66-84 GB GGUF (none on disk); 8 GB VRAM likely leaves
only ~1-2 GB expert cache and 96 GB RAM is tight for the 28.8 GB PLE table +
40-47 GB experts; recommended to treat as a generalisation target on bigger
hardware, not an 8 GB target.

**Remaining (goal active).** Host QSA attention/indexer math, mHC combine,
top-3/softmax; residual-on-GPU + combine-in-submit; QSA `wo` chaining; MoE
weighted-sum/shared-gate GPU reduction; GPU prompt batching and Qwen4 MTP
(blk.40) speculative decode; cold-prompt cache misses (prefetch/CPU share/
warm-up policy).

### 2.95 Round 91: device-resident residual + GPU combine/norm cache, fused QSA `wo`, fused head

**Changes.**
- **Residual on device**: `mhc_res` is device-local (`res_host` staging for
  per-token initial upload / final read); PLE's gated-norm and conv-add bind
  `mhc_res` directly; `ple_pipe(&emb)` no longer copies residual to/from host.
  An intermediate attempt leaving `mhc_res` host-visible was ~10-20% slower
  (GPU reads/writes over PCIe) and was replaced before keeping the round.
- **HC norms + head norm on GPU**: all `hc_attn_norm`/`hc_ffn_norm`/
  `output_hc_norm` values packed in one `hc_norm_gpu` buffer at open, with one
  `mhc_norm` descriptor set per (layer, attn/ffn) and one for the head;
  `mhc_stage` no longer uploads residual or norm gamma per read.
- **GPU `mhc_combine` + fusion**: `mhc_combine` kernel (`comb_blk` host-visible
  8 KiB, `mhc_inj`) is fused as the leading step of the next submit:
  - `gdn_mix_pipe(l, mhc_mats, comb_block, eps)`: optional combine(previous
    MoE block) -> attn mHC -> GDN -> `gdn_out`.
  - `qsa_mix_pipe(l, qsa_mats, mhc_mats, comb_block)`: optional combine ->
    attn mHC -> 5 projections.
  - `mhc_ffn_pipe(l, comb_block, wo)`: either combine(attn block) or QSA
    `wo` GEMV (host attn 4096 f32 -> `wo_in` -> device `wo_out`) -> combine ->
    ffn mHC -> router; returns `(mixed, router_logits)`.
  Standalone `combine_block` runs only at the PLE boundary (layer 1) and is
  no longer needed at head time.
- **Fused head** (`finish_head(last_moe_block)`): one submit = combine(last
  MoE) -> head mHC with cached norm (head down GEMV -> `mhc_lo` -> head up
  GEMV -> `mhc_mixed`) -> lm_head GEMV into `o_buf`; host reads logits.
  Removed `mhc_head_mix_gpu` (host-side head mixer); `INF_QWEN4_PROF=1` prints
  one per-token stage line.

**Profile (warm, traced; step 52.1 ms traced vs 46.1 ms untraced):**
attn 26.7 ms (51%), moe 12.8 (25%), ffn_mix 9.0 (17%), head 2.25 (4%), ple 1.09
(2%), comb 0.00. Remaining: host QSA attention/indexer math inside attn; MoE
gate/up+down dispatch; QSA mHC still two submits per QSA layer (proj + wo/ffn).

**Numbers (same window; no GW2).**
- Cold `run` x2: prompt 498.2 / 421.2 ms = 99.6 / 84.2 ms/tok; decode
  **55.3 / 55.6 ms/step** (18.0-18.1 t/s); prompt+gen 0.94 / 0.87 s.
- `bench` run0: prompt 409.7 ms (81.9 ms/tok); cold-gen 67.4 ms/tok (outlier;
  earlier 56-58).
- `bench` run1-3: prompt 259.9-260.3 ms = **52.0-52.1 ms/tok** (19.2 t/s);
  decode **46.1-46.2 ms/step** (21.7 t/s); prompt+gen **~0.629 s**.
- serve `/v1/completions`: req0 0.917 s cold; req1 0.648 s warm.
- Round-91 gain vs round 90: warm prompt 271 -> 260 ms, warm decode 48.0 ->
  46.15 ms, cold decode 57.3-57.8 -> 55.3-55.6 ms; serve 0.936/0.675 ->
  0.917/0.648 s.
- vs llama GPU (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, 433-444 ms/tok
  prompt, 140.3 ms/step decode; warm 1.27 s, 64.4-65.8 ms/tok, 140.1-140.3):
  cold prompt 4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total
  3.4-3.7x, warm total ~2.0x faster.
- vs best llama CPU-only (prompt 66.3-68.5 ms/tok, decode 102.9-108.3
  ms/step, wall 1.10-1.13 s): cold prompt 1.22-1.50x slower; cold decode
  1.85-1.96x / cold total 1.15-1.30x faster; warm prompt 1.27-1.32x, warm
  decode 2.23-2.35x, warm total 1.75-1.80x faster.

**Correctness.** Ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591293, 16.203793, 16.121712, 15.904131, 15.318510` (8/8 match llama
CPU-only). Workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6,
tokenizer 2); GPU oracle 12.09 s; CPU oracle 45.48 s; serve outputs correct;
no leftover processes.

**Still open (goal active).** Host QSA attention/indexer math + top-k; GPU
prompt batching and Qwen4 MTP (blk.40) speculative decode; cold-prompt expert
misses (420 vs ~495-512 ms bimodal); PLE fused into layer-1 submit; MoE
weighted-sum/shared-gate GPU reduction.

### 2.96 Round 92: all-device MoE/attention blocks, GPU MoE reduce, fused GDN attn+FFN

**Changes.**
- **Blocks stay on device**: GDN `ssm_out` -> `gdn_blk_dev`; QSA `wo` ->
  `wo_out`; MoE -> `moe_out_dev`. `mhc_combine` reads those directly
  (`mhc_combine_gdn_set`/`_wo_set`/`_moe_set`); host-visible `comb_blk`,
  `upload_comb_blk`, `combine_block` removed. No attention-block or MoE-output
  D2H, no block uploads.
- **FFN mixed stays on device**: `mhc_ffn_pipe(l, wo, comb_gdn)` writes
  `mhc_mix_dev`; router reads it (`mhc_router_dev_set`); MoE gate/up read it
  (`moe_gate_set`). No mixed D2H, no x upload; returns router logits only.
- **MoE all-device**: expert `gate|up` are the same quant type and contiguous
  in the LRU slot (`gate_b == ag`, verified all 40 layers: IQ1_M/IQ2_XXS/
  IQ2_XS/IQ2_S/IQ3_S/IQ3_XXS), so one `[2*ff, hidden]` GEMV per expert writes
  `[gate|up]` into O slot k (8 dispatches vs 16). New `silu_mul_multi.comp`
  (grid `[ff/64, 9, 1]`): experts read O slot k (gate at k*12288, up at +ff),
  shared reads O 16/17, writes X slots. Downs unchanged. New
  `moe_reduce_mix.comp` (4 bindings, local 256, push 44): `out = sum ws[k]*D[k]
  + sigmoid(dot(x, gatevec))*D[8]` into `moe_out_dev`; shared gate vectors are
  packed in `shexp_gate_gpu` at open. 21 device calls/layer vs 29; no host
  reduce. MoE time stayed ~12.0 ms/token => compute/dequant-bound (combining
  gate/up saved only ~0.2 ms; trace: build ~0.0 ms, GPU wait ~0.3 ms/layer).
- **Fused GDN attn+FFN**: `gdn_mix_pipe(l, mhc_attn_mats, comb_moe, eps,
  ffn_mats)` continues after `ssm_out` with combine -> FFN mHC -> router and
  returns the router logits; GDN layers have no host work between attn and FFN
  (30 fewer submits/token). QSA layers keep `qsa_mix_pipe` -> host attention ->
  `mhc_ffn_pipe(wo)`.
- **PLE / head**: `ple_pipe(emb, comb_moe)` fuses the leading combine(moe);
  `finish_head()` takes no block and combines from `moe_out_dev`.
- Bugs: router logits read before `submit_wait` in the first fused GDN path ->
  NaN -> `--dump-logits` panic; fixed. New shaders: push-constant blocks must
  be bare (glslang rejected an instance name); reduce push through
  `push_u32s(&pc)`.

**Profile (warm, `INF_QWEN4_PROF=1`; traced 47.1 ms vs 41.7 ms untraced):**
attn 29.5 = gdn_ffn 25.8 (30 GDN layers; includes FFN mHC+router) + qsa_proj
2.95 + qsa_host 0.7 (10 QSA layers); ffn_mix 2.1 (QSA wo+combine+FFN+router);
moe 12.0; head 2.2; ple 1.0; comb 0.

**Numbers.**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 384.1 / 388.1 / 464.1 ms (76.8 / 77.6 / 92.8 ms/tok) | 51.3 / 61.9* / 51.0 ms/step | 0.79 / 0.88 / 0.87 s |
| bench run0 | 383.6 ms (76.7 ms/tok) | 51.5 ms/tok | — |
| warm bench run1-4 | 234.6-235.8 ms = **46.9-47.2 ms/tok** (21.2-21.3 t/s) | **41.7-42.0 ms/step** (23.8-24.0 t/s) | **~0.575-0.580 s** |
| serve | req0 0.849 s cold; req1 0.576 s warm | | |
*one cold gen outlier (61.9 ms/step, 494.8 ms); typical cold decode 51 ms.

- Round-92 vs 91: warm prompt 260 -> 235 ms (-9.6%); warm decode 46.15 ->
  41.75 ms (-9.5%); warm total 0.629 -> 0.577 s (-8.3%); cold prompt 421-498
  -> 384-464 ms; cold decode 55.4 -> 51.2 ms; serve 0.917/0.648 ->
  0.849/0.576 s.
- **vs llama GPU** (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, prompt
  433-444 ms/tok, decode 140.3 ms/step; warm 1.27 s, prompt 64.4-65.8, decode
  140.1-140.3): cold prompt **4.7-5.8x**, warm prompt **1.37-1.40x**, decode
  **3.34-3.36x**, cold total **3.6-4.1x**, warm total **2.19-2.21x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3,
  wall 1.10-1.13 s): cold prompt 1.12-1.40x slower; cold decode **2.0-2.1x**
  (outlier 1.66x) / cold total **1.25-1.43x** faster; warm prompt
  **1.40-1.46x**, warm decode **2.45-2.60x**, warm total **1.90-1.97x** faster.

**Correctness.** ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591297, 16.203796, 16.121716, 15.904131, 15.318514` (tiny +4e-6 drift from
combined gate/up reduction; ids/rank identical, 8/8 match llama CPU-only).
Workspace green (engine 43 + 7 ignored, gguf 7, model 1, serve 6, tokenizer 2);
GPU oracle 11.97 s; CPU oracle 45.38 s; serve correct; no leftovers.

**Remaining (goal active).** Kernel efficiency: dense+expert stream ~1.5 GB/token
in 41.7 ms (~36 GB/s); mHC Q8_0 (80 reads x 4.2 MB = 336 MB), GDN Q4_K/Q5_K/
IQ4_XS (~390 MB), QSA, MoE IQ (~320 MB) are dequant/compute-bound in generic
GEMV kernels (subgroup/int8 dot, grouped IQ MoE are the levers). Qwen4 MTP
(blk.40) / GPU prompt batching not implemented (need batched verifier over
stateful GDN/QSA to pay off); cold prompt 384-464 vs warm 235 ms (expert-cache
miss copies).

### 2.97 Round 93: GEMV lane utilization for small in_dim; f16 mHC experiment reverted

**Changes.**
- `gemv_q8_0.comp`: for `nblocks <= 8` (`in_dim <= 256`, the mHC up projection)
  the old one-row-per-wave path left 24/32 lanes idle. It now runs 4 rows per
  wave (8 lanes per row, each lane owns one 32-value block, shared-memory
  reduction over the 8 lanes). `dispatch_gemv` uses grid
  `out_dim.div_ceil(4)` for `Q8_0 && in_dim <= 256`.
- `gemv_iq.comp` / `gemv_iq_extra.comp`: for `nblocks <= 2` (`in_dim <= 512`,
  MoE down) the old path left 16/32 lanes idle. Per-block bodies moved into
  `iq_block_dot` / `extra_block_dot` helpers; small path runs 2 rows per wave
  (16 lanes per row, half-wave shared-memory reduction). `dispatch_gemv` /
  `dispatch_gemv_extra` use grid `out_dim.div_ceil(2)` for `in_dim <= 512`.
- `INF_QWEN4_EXP_TYPES` now also prints QSA types (`idx_q/idx_k/wk/wv BF16`,
  `wq IQ4_XS/Q4_K`, `wo Q5_K/Q4_K`) and GDN qkv/out types.

**f16 mHC experiment (reverted).** Hypothesis: 80 mHC down/up reads
(336 MB/token Q8_0) dominate; f16 copies + a pair-load `gemv_f16` might run at
memory speed. Built f16 copies of all 80 layer mHC down/up matrices (+680 MB
VRAM; load 10.5 s) and a `gemv_f16` kernel. Result: **worse** — warm prompt
246 ms, decode 43.5 ms (vs 228/40.7), and logits drifted (top-1 17.573 vs
17.591; 5th token changed) from f16 rounding. Reverted completely (shader,
kernel, F16 dispatch, buffer/sets, type check).

**Profile (warm, `INF_QWEN4_PROF=1`; traced ~46.1 ms vs 40.8 ms untraced):**
gdn_ffn 25.2 (30 GDN layers incl. FFN+router), qsa_proj 2.83 + qsa_host 0.7
(10 QSA layers), ffn_mix 2.0 (QSA wo+combine+FFN+router), moe 11.8, head 2.24,
ple 1.0, comb 0. BF16 head GEMV runs near memory speed (~200 GB/s) while quant
GEMV kernels run ~30-40 GB/s => quant dequant/conversion is the limit.

**Numbers.**
| | prompt (5 tok) | decode (8 tok) | prompt+gen |
|---|---|---|---|
| cold `run` x3 | 457.3 / 398.7 / 380.5 ms (91.5 / 79.7 / 76.1 ms/tok) | 51.4 / 50.5 / 55.0 ms/step | 0.87 / 0.80 / 0.82 s |
| bench run0 | 391.5 ms (78.3 ms/tok) | 50.1 ms/tok | — |
| warm bench run1-4 | 227.9-229.8 ms = **45.6-46.0 ms/tok** (21.8-21.9 t/s) | **40.6-41.0 ms/step** (24.4-24.6 t/s) | **~0.558-0.566 s** |
| serve | req0 0.847 s cold; req1 0.561 s warm | | |

- Round-93 vs 92: warm prompt 235 -> 228 ms (-3.0%); warm decode 41.75 ->
  40.8 ms (-2.3%); warm total 0.577 -> 0.562 s; cold prompt 384-464 ->
  381-457 ms; serve 0.849/0.576 -> 0.847/0.561 s.
- **vs llama GPU** (`-ngl 99`/user `-ngl 42 -ot`: cold 3.19-3.25 s, prompt
  433-444 ms/tok, decode 140.3 ms/step; warm 1.27 s, prompt 64.4-65.8, decode
  140.1-140.3): cold prompt **4.7-5.8x**, warm prompt **1.40-1.43x**, decode
  **3.42-3.45x**, cold total **3.7-4.1x**, warm total **2.24-2.28x** faster.
- **vs best llama CPU-only** (prompt 66.3-68.5 ms/tok, decode 102.9-108.3,
  wall 1.10-1.13 s): cold prompt 1.11-1.38x slower; cold decode **1.87-2.14x**
  / cold total **1.27-1.41x** faster; warm prompt **1.44-1.50x**, warm decode
  **2.51-2.67x**, warm total **1.95-2.03x** faster.

**Correctness.** ids `[11751,13,561,6511,314,9338,369,11751]`; logits
`17.591295, 16.203794, 16.121710, 15.904131, 15.318512` (+/-2e-6 from reduction
order; 8/8 match llama CPU-only). Workspace green (engine 43 + 7 ignored, gguf
7, model 1, serve 6, tokenizer 2); GPU oracle 11.91 s; CPU oracle 46.32 s;
serve correct; no leftovers.

**Remaining (goal active).** MTP (blk.40)/GPU prompt batching not implemented
(draft head is feasible; needs batched verify over stateful GDN/QSA); kernel
throughput (quant GEMV ~30-40 GB/s vs BF16 ~200 GB/s; r4-style Q5_K/Q6_K/IQ
variants, int8-dot with quantized x would change numerics); cold prompt misses
(381-457 vs 228 ms warm); PLE 1.0 ms (F32 key/value ~83 MB/token).

### 2.98 Round 94: MTP / GPU prompt-batching feasibility assessment; rejected probes

**Decision.** MTP speculative decode (`blk.40`) and GPU prompt batching are
**not implemented**; they are assessed with a concrete tensor list, cost model,
requirements and a continuation plan in
[docs/QWEN4_MTP_PREFILL_ASSESSMENT.md](notes/QWEN4_MTP_PREFILL_ASSESSMENT.md). This
round added no decode-path code; the engine is identical to round 93
(`562e4bc`).

**Evidence.**
- `blk.40` is a complete extra layer (29 tensors parsed from the GGUF): QSA
  projections Q4_K (attn_q 2048×8192, k/v 2048×512, output 4096×2048), BF16
  indexer q/k, 256 Q4_K routed experts + Q4_K shared expert (ff 512), mHC
  Q4_K (down_inject 8192×260, up 256×8192), plus `nextn.eh_proj` Q4_K
  4096×2048, `enorm` [2048], `hnorm` [8192] (one RMS over hc*hidden on
  Qwen4), `hc_head_norm` [8192], `hc_head_down` [8192,256], `hc_head_up`
  [256,8192]. Reference: tandem `graph_mtp` (hnorm+enorm -> concat 4096 ->
  eh_proj per hc stream -> QSA layer with its own state -> head mix -> shared
  lm_head; `h_nextn` feeds the next draft).
- Cost: draft step ~3.2–3.7 ms (MTP layer 1.1–1.4 + lm_head ~2.0 + nextn/head
  mix ~0.1–0.2). Sequential target verification costs the same 40.8 ms/token,
  so verification must be batched (k=3–4 in one forward) to pay: expected
  ~1.2–1.35× greedy decode at acceptance ~2.8 (tandem's 2.78–2.81; llama.cpp
  #33626 claims 1.1–1.3×). It needs batched GEMV→GEMM for Q4_K/Q5_K/Q6_K/
  IQ4_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ1_M/IQ2_XXS/IQ2_XS/Q8_0/BF16/F32, per-token
  GDN conv/delta + QSA KV/indexer state updates, GDN/QSA state
  snapshot/rollback for rejected drafts, grouped MoE, the 41st-layer MTP
  engine and Runner/CLI integration — 3–5 focused rounds. Llama's own
  `--spec-type draft-mtp` emits wrong tokens on this IQ3_XXS model, so there is
  no valid MTP baseline here.
- Prompt batching requires the same batched forward (no rollback); the 5-token
  demo prompt would gain only ~0.1–0.2 s at best, long prompts much more.
- Rejected probes: (a) **BF16 PLE key/value matrices** gave identical logits
  to 6 dp and no timing change (PLE 0.93–0.98 ms, warm prompt 228.2–229.1 ms,
  decode 40.9–41.0 ms) -> reverted (`qwen4_gpu.rs` back to f32 PLE path);
  (b) **Q4_K r4 vs one-row** (`INF_GEMV_R4=0`): 41.2 ms vs 41.1 ms -> r4 is
  not a limiter; Q5_K/Q6_K/IQ r4 variants not pursued. Quant GEMV is
  dequant/conversion-bound (~30–40 GB/s) while BF16 head runs ~200 GB/s; a
  real kernel win needs int8-dot with quantized activations (changes logits).
  QSA host attention/indexer is only 0.5–0.7 ms/token, not worth a GPU rewrite;
  QSA `wo` and mHC/combine are already on GPU.

**Baseline re-confirmed (HEAD-identical binary after revert):** warm prompt
228–231.5 ms (45.6–46.3 ms/tok), decode **40.6–41.0 ms/step** (24.4–24.6 t/s),
total ~0.558–0.566 s; cold prompt 380–457 ms, decode 50.5–55.0 ms/step, total
0.80–0.87 s; serve 0.847/0.561 s. vs llama GPU 4.7–5.8× cold prompt /
1.40–1.43× warm prompt / 3.42–3.45× decode / 3.7–4.1× cold total / 2.24–2.28×
warm total; vs best CPU-only cold prompt 1.11–1.38× slower, cold decode
1.87–2.14× / total 1.27–1.41× faster, warm 1.44–1.50× / 2.51–2.67× /
1.95–2.03× faster. Ids 8/8; logits 17.591295 / 16.203794 / 16.121710 /
15.904131 / 15.318512. Workspace green in round 93 (engine 43 + 7 ignored,
gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 11.91 s; CPU oracle 46.32 s).

**Phase-2 outcome (rounds 90–94).** Warm decode 55.4 → 40.8 ms/step (−26%);
warm prompt 312 → 228 ms (−27%); cold decode ~66 → ~51 ms/step; cold prompt
~474 → 380–457 ms; serve 1.02 s → 0.847 s cold / 0.68 → 0.56 s warm. Faster
than llama GPU on every metric; faster than best llama CPU-only on
decode/total/warm prompt. Remaining future work: batched forward
(MTP/prompt), int8-dot quant kernels, cold-prompt expert misses.

### 2.99 Round 95: Muse-Glimmer layer offload (Vulkan projections/FFN/head + AVX2 remaining layers)

**What.** `docs/MUSE_LAYER_OFFLOAD.md` + `crates/inferdna2-engine/src/muse_gpu.rs`:
the first `ngl` Muse decoder layers' projections and FFN (and optionally the
924 MiB Q5_K LM head) execute on Vulkan, the remaining layers on the AVX2 CPU
backend. Attention, qk-norm, RoPE, the f32 KV cache and snapshots stay on the
host, so prefix reuse, vision and prompt-lookup/DFlash2 keep their existing
state format. `--ngl N` selects the split (`0` = CPU-only); the default is 31
with automatic fallback to the same split with the head on CPU and then to
smaller splits; `INF_MUSE_GPU_HEAD=0` keeps the head on CPU (lets 36 layers fit
when VRAM is free). A layer is one 185.8 MB packed VRAM allocation (8 matrices
+ IQ tables); the head is 924.6 MB. Per layer, decode does three submits:
q/k/v/gate GEMVs -> host qk-norm/RoPE/KV/attention/gate -> `wo` -> host FFN
norm -> gate/up + `silu_mul` + down. Prompt prefill (`forward_chunk_opts`) and
speculative verify stay CPU.

**Kernel.** `gemv_iq.comp` now caches the IQ3_XXS ksigns (128 B) + grid (1 KiB)
tables in shared memory per workgroup; IQ3_XXS GEMV rose from ~50-59 GB/s to
~107 GB/s effective on Muse FFN matrices (also used by Qwen4).

**Results (RX 6600M, same window).** CPU-only: run 450-460 ms/step; bench
490-547 ms/tok. Hybrid: `--ngl 31` + GPU head 251-257 ms/step (run) and
278-281 ms/tok (bench) when ~7.3 GiB VRAM is free; `--ngl 36` + CPU head
247 ms/step; 24-gen `--ngl 32` 277 ms/step vs CPU 433 (1.57x). When Chrome/Steam
hold ~2.3 GiB (only ~5.3 GiB allocatable) the auto split selects 27 layers +
CPU head: bench 326-334 ms/tok (1.64x over CPU-only bench in the same window).
llama.cpp b13171 Vulkan `-ngl 31 -c 2048` remains 200-216 ms/step (4.6-5.0 t/s);
prompt 197-202 ms/tok; our prompt prefill is unchanged by offload (1.39-1.45 s
for 14 tokens). GPU stage profile at `--ngl 31`: qkv ~13 ms, attn/wo ~8 ms,
FFN ~55 ms, head ~10 ms; 21 CPU layers ~214 ms.

**Correctness.** Short greedy ids `[13796,26,589,7963,323,26049,373,30827]`
identical across `--ngl 0/4/8/16/24/28/31/32/36` and CPU/GPU head; a 24-token
greedy run matched CPU-only 24/24 ids; p2 DFlash ids exact; prompt-lookup
15/15 accepted (16-gen 2555 ms); DFlash k14 p2 14/14 accepted but 2375 ms vs
2032 ms CPU-only because verify and taps are CPU. serve `/v1/completions` req1
3271 ms / req2 1994 ms, correct text. Qwen4 GPU oracle re-run after the shared
IQ3_XXS shader change: ids `[11751,13,561,6511,314,9338,369,11751]`; cold run
prompt 397 ms / 52.9 ms per step (in range). Workspace tests green (engine 43 +
7 ignored, gguf 7, model 1, serve 6, tokenizer 2).

**Still open.** GPU prompt pass (batched GEMM + GPU attention/KV), GPU verify
for DFlash/spec, faster IQ3_XXS (2 rows/wave, 16-thread block), fused qkv/FFN
launches, auto-fit from the Vulkan heap budget. Full detail/usage/limits in
[docs/MUSE_LAYER_OFFLOAD.md](MUSE_OFFLOAD.md).

### 2.100 Round 96: Muse hybrid tuning — 2-row IQ3_XXS, greedy VRAM fit, AVX2 attention, Q8_K-aligned GPU inputs

**What.** Follow-up to round 95 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_OFFLOAD.md)).
- `gemv_iq.comp`: for IQ3_XXS with `in_dim > 512`, two output rows per wave
  share one x load (`iq3xxs_pair`); 4-row was tried and was slower. Microbench:
  gate/up 0.72 -> 0.48 ms (71 -> 106 GB/s), down 0.86 -> 0.51 ms (59 -> 101
  GB/s), wq 0.31 -> 0.14 ms; Q5_K head unchanged (8.3 ms / 111 GB/s).
- `MuseGpu::open`: greedy VRAM fit (allocate layers until failure, then head
  only if it fits); one pass, no repeated rejected uploads. Session default =
  31 layers + GPU head when it fits; `--ngl 40` = max layers (37 + CPU head on
  an empty 8 GiB card); `--ngl 0` = CPU-only.
- `muse_cpu.rs`: AVX2/FMA attention (`attention_avx2`; unit test vs scalar
  <2e-5) for CPU decode/prefill and GPU-layer host attention; at ctx ~220 ms
  CPU attention stage 57 -> 37 ms, CPU decode 490 -> 440 ms, hybrid 38 layers
  300 -> 238 ms, long prompt prefill 14.2-16.6 -> 13.3 s. rmsnorm AVX2 was
  tried and reverted (24-gen token-20 near-tie flipped, no speed gain).
- Q8_K-aligned GPU activations (`q8k_dequant`/`gpu_input`; `INF_MUSE_Q8K=0` =
  raw f32): the GPU receives the same block-scaled int8 activation values the
  CPU IQ3_XXS/Q5_K kernels use.

**Results (RX 6600M, ~7.3 GiB free).** `bench`: CPU 414-424 ms/tok vs default
`--ngl 31` **234-237 ms/tok** (4.24 t/s, 1.78x) and `--ngl 40` 230-239 ms/tok
(1.80x); prompt unchanged (924-1271 ms for 6/14 tok). Under ~4 GiB free VRAM
(Chrome/Steam) greedy selected 19 layers + CPU head: 362-405 vs 489-519 ms/tok
(1.32x). Runs: default short 16-gen 251.5 ms/step, 24-gen 259.8-275.4, p2 base
249.9; `--ngl 40` 231-232 ms/step. Long ctx (~220 tokens, ctx 2048): CPU
438-455 ms/step vs default 250-270 / 38 layers 234-242; prompt ~13.3 s both.
Spec: prompt-lookup 15/15 (2544 ms); DFlash k14 p2 14/14, exact, 2504 ms
(verify CPU). Serve default: "Paris. The capital of Italy is Rome", 2919 ms
cold. llama b13171 Vulkan `-ngl 31`: 200-216 ms/step in its quiet window
(prompt 197-202 ms/tok); later windows were system/VRAM-noisy (347-374 ms/step)
so no clean same-window head-to-head. Our best hybrid (218-246 ms/step) is
within ~5-15% of llama's best window.

**Parity.** Default `--ngl 31` matches CPU greedy ids on short 16-gen (Italy/
Rome...), p2 16-gen, the 24-gen run, DFlash 14/14 and prompt-lookup 15/15.
`--ngl 40` (37 layers + CPU head) flips the short prompt's token 6 (France vs
Italy near-tie) and 24-gen token 18; `--ngl 30/32/36` flip 24-gen token 18;
`--ngl 27/34` flip short. Hybrid is f32 GEMV + host f32 attention vs CPU
integer Q8_K dots, so near-ties can flip depending on the split; `--ngl 0` is
the strict parity reference. `r97_scan.py` records the matrix.

**Verification.** Workspace green: engine **44 + 8 ignored** (new
`attention_avx2_matches_scalar`; `muse_gemv_bench` ignored), gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified on the moved model path
(`S:\qwen4\qwen4-35b-iq3\`): ids `[11751,13,561,6511,314,9338,369,11751]`,
logits 17.591295/16.203796/16.121712 (<=2e-6 drift), cold prompt 234.5 ms /
decode 53.3 ms. Artifacts + next levers: `tools/ref/round96_handoff.md`.

### 2.101 Round 97: GPU attention + VRAM KV for Muse offloaded layers, dual-path parity

**What.** Follow-up to rounds 95-96 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_OFFLOAD.md)).
- `shaders/muse_qkprep.comp`: per q/kv head (wave32, 4 dims/lane) RMSNorm with the
  layer's q/k-norm weights + eps, NORM-RoPE on SWA layers, K/V write into the
  layer VRAM cache (`[cache_len][n_kv][hd]`; SWA ring slot `pos % cache_len`,
  full layers slot `pos`), and host staging copies (post-norm/rope K, raw V).
- `shaders/muse_attn.comp`: per query head, GQA mapping, online softmax (no
  score buffer, any ctx), causal/SWA range, sigmoid output gate.
- `MuseGpu`: per-layer VRAM KV + norm weights; `qkv_attn_wo` is one submit
  (qkv GEMVs -> qkprep -> attn -> wo; device q/k/v/gate/attn; host reads
  proj/kout/vout); host KV still written each token (snapshots/rollback/CPU
  layers canonical); `upload_kv` uploads the host prefix in ring order when the
  VRAM cache is stale (first GPU-attn token, threshold crossing, verify
  rollback, snapshot restore).
- Dual path: host attention below `INF_MUSE_GPU_ATTN_MIN` (default 64) keeps
  round-96 numerics/ids; GPU attention at/above it. `INF_MUSE_GPU_ATTN=0` =
  host only.
- Greedy fit: requested `ngl <= 32` reserves the GPU head first (default stays
  31 + GPU head under tight VRAM); `--ngl 40` fills layers first (36 + CPU head
  at ctx 4096 with VRAM KV).

**Results.** Long-context head-to-head: llama b13171 Vulkan `-ngl 31 -c 2048 -t 8`
at the same ~973-token prompt: prompt 78.84 s (81.0 ms/tok), decode **633.7
ms/token** (1.58 t/s), load 78.8 s. Our hybrid: prompt 58.1 s (16.7 tok/s),
decode **237.3 ms/step**, load ~5.5 s -> **2.7x faster decode and 1.36x faster
prefill at ~1k ctx**; at the short prompt llama is still faster (200-216 vs
233-250 ms/step). Short ctx bench: default 31 + GPU head 233-250 ms/tok (4.14 t/s)
vs CPU 417-458 (2.28 t/s) = ~1.8x; `--ngl 40` (36 + CPU head) 231-232 ms/tok.
Runs: short 16-gen 247-255 ms/step; 24-gen 254 (CPU 536 round-96 window); p2
~251; DFlash 14/14 exact 2403 ms; prompt-lookup 14/14 exact 3183 ms (199
ms/step); serve "Italy is Rome" 2754 ms cold. **Long context (~970 tokens,
ctx 2048):** CPU 328.4 ms/step (prompt 59.2 s) vs hybrid 237.3 ms/step (prompt
58.1 s) = **1.38x**, ids match. At ~220 tokens: hybrid 234-260 ms/step (qkv
42-44, attn 17-19, ffn 189-211, head 10.3; GPU attention inside qkv) vs CPU
438-455 in the earlier noisy window; at 1k tokens the 21 CPU layers' host
attention is ~37 ms/step while the 31 GPU layers pay ~15-35 ms total.

**Parity.** Host path (<64 tokens) reproduces round-96 ids exactly on short
16-gen, 24-gen, p2, DFlash, prompt-lookup and serve; GPU path matched CPU ids at
220 and 970 tokens. All-GPU-attention without the threshold flipped 24-gen token
18 (near-tie), hence the threshold; `--ngl 0` remains the strict reference.

**Verification.** Workspace green: engine **44 + 8 ignored**, gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified on the moved path: ids
`[11751,13,561,6511,314,9338,369,11751]`, logits 17.591295/16.203796/16.121712,
prompt 250.6 ms / decode 54.4 ms. Ring wrap at ctx > 2048 reviewed but not
exercised live. Artifacts + next levers: `tools/ref/round97_handoff.md`.

### 2.102 Round 98: Batched Muse KV sync, parallel host attention/SiLU, per-step metric fix, GPU ceiling probe

**What.** Follow-up to round 97 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_OFFLOAD.md)).
- `MuseGpu::upload_kv_all` (replaces per-layer `upload_kv`): one HOST_CACHED
  staging buffer for all offloaded layers' active K then V tokens (filled
  through the mapping) and one transfer submit with batched `cmd_copy_buffer`
  regions. SWA layers stage active ring tokens in token order and copy them
  into destination ring slots (1 range when `pos < cache_len`, 2 wrapping
  ranges otherwise); full layers copy the contiguous prefix; the current
  token's slot is written by `muse_qkprep`. `sync_gpu_kv` calls it once.
- `attention_par` (with `attention_heads` range refactor): splits query heads
  over the Muse pool using per-worker `scores_par` scratch (`threads *
  max_ctx` f32); same AVX2/scalar per-head math and order -> bit-identical
  (`attention_par_matches_serial` test); serial below 32 heads x 64 tokens x
  128 dim or `INF_MUSE_ATTN_PAR=0`.
- `forward_one` CPU-layer SiLU*up parallel across pool (`INF_MUSE_SILU_PAR=0`
  disables); elementwise exact.
- `main.rs`: `decode_steps(tokens, spec)` = N-1 non-spec else N; fixes
  `decode_step avg`/bench `ms/tok`/`gen t/s`/JSON (`decode_steps` added).
  Round-97 values restated: short16 272-280, 24-gen 265, p2 268, DFlash 2563,
  long 970 hybrid 316.4 vs CPU 437.9 (ratio 1.38x unchanged), bench 241-258;
  llama 633.7/200-216 already per-pass.

**Results (quiet window, fixed metric, ctx 2048).** First 1k-token decode step
280.2 ms vs 255.9-260.0 steady (KV sync ~20-24 ms, was ~130 ms); 220-token
first step 249.9 vs 226.6-240.8 (~12-19 ms, was ~50 ms). Short 16-gen default
**238.5 ms/step** (prompt 996 ms) vs CPU 409.1 (1.71x); 24-gen 241.0; p2 238.8
(prompt 3166 ms); DFlash k14 14/14 **2009 ms** vs CPU-only 2017 ms; prompt
lookup 14/14 2929 ms; bench 239-242 vs CPU 411.5 ms/step (1.72x; prefill 9.7 vs
9.0 tok/s). ~220 tokens: steps 249.9/226.6/240.8 vs CPU 412.4/414.3/411.8
(1.72x), prompt 12.17 vs 12.13 s. ~970 tokens: prompt 55.02 vs 55.33 s, steps
280.2/255.9/260.0 (avg 265.9) vs CPU 422.9/427.5/426.4 (avg 426.1) = **1.60x**,
ids `[200007,200022,140680,328]`. `INF_MUSE_ATTN_PAR=0`: 1k `attn` 31.4-34.8
vs 19.3-20.3 ms, steps 294.0/258.4/273.0. llama reference (round-97 quiet
window): 633.7 ms/step long, 78.84 s prompt, 200-216 short.

**Max-layer `--ngl 40` (ctx 2048, ~7.3 GiB free).** Fits **38 layers + CPU
head**; short 16-gen **226.1 ms/step**, p2 **219.3**, 24-gen **220.9** (~8%
faster than default 245.6/238.8/241.0 in the same window). Short and p2 ids
exact; 24-gen flips token 18 (`...20614,26,4802...` vs `...20614,24,341...`) -
known f32-vs-Q8_K near-tie of the 38-layer split. Default stays 31 + GPU head
for parity.

**Rejected / probe.** GPU `unpackUnorm4x8`/`unpackSnorm4x8` + sign-nibble
table slower (gate/up 0.476 -> 0.565 ms); db hoist 0.497; CPU gather 18-23 vs
22-27 GB/s; CPU 2-row pair 3.77 vs 3.77 ms; all removed. Bandwidth probe
(`INF_MUSE_GPU_BENCH_N`, up to 1000 iters): IQ3_XXS 104-107, Q4_K 109, Q5_K
102-103, Q5_K head 111-112 GB/s -> **~105-112 GB/s effective read ceiling on
this 6600M**; desktop 6600 in `llm.asm` reaches 197-218 GB/s
(`r99_research_llm_asm.md`), so layout rewrites are deferred until the GPU
power/memory state allows. Reports: `r99_research_aidevgen.md`,
`r99_research_prior_art.md`.

**Verification.** Short16/24-gen/p2/prompt-lookup/DFlash ids exact; 220/1k ids
match CPU. Workspace green: engine **45 passed + 9 ignored**, gguf 7, model 1,
serve 6, tokenizer 2. Qwen4 re-verified: ids `[11751,13,561,6511,314,9338,369,
11751]`, logits 17.591295/16.203796/16.121712, prompt 221.7 ms / 60.0 ms step.

### 2.103 Round 99: SWA ring wrap live-verified (>2048 tokens) + incremental KV sync for long-context speculation

**What.** Follow-up to round 98 ([docs/MUSE_LAYER_OFFLOAD.md](MUSE_OFFLOAD.md)).
- Ring-wrap test: p2 x40 prompt (~2160 tokens, `--ctx 4096`) on hybrid default
  and CPU-only; exercises SWA `cache_len` 2048 wrap (`start = pos+1-2048`,
  `pos % 2048` slot, 2-range ring upload, `muse_attn` ring scan).
- `upload_kv_all(kc, vc, from, pos)`: SWA effective start
  `max(from, pos+1-cache_len)`, tokens staged in token order, copy runs split at
  ring wraps (<=2 ranges); full layers copy `[from, pos)`; no-op when
  `from >= pos`. `sync_gpu_kv` passes `gpu_kv_pos` when valid `<= pos`
  (speculative verify: only accepted draft rows missing), else `0` (prefill
  from scratch, threshold crossing, snapshot restore).

**Results.** Hybrid 2160-token prompt: **136.4 s** prefill (15.8 tok/s); steps
**332.8 / 277.7 / 283.1 ms** (first includes full ring sync ~53 ms), qkv
60.3-61.6, attn 34.2-35.0, ffn 170-178, head 11.5-12.7; ids
`[200007,200022,140680,328]`. CPU-only: 155.1 s prefill (13.9 tok/s); steps
**464.2 / 457.5 / 461.9 ms**; same ids -> hybrid **1.62x** steady, 1.14x
prompt. Ring wrap consistent: pos 2161, `start=114`, `s0=114`, staged 114..2160
as `[114,2048)+[0,113)`, qkprep slot 113, attn 114..=2161. 2k+ overhead vs 973:
+12 ms GPU attention (qkv 60.6 vs 48.5), +15 ms CPU-layer host attention
(34.5 vs 19.8). Ring prompt-lookup (--spec prompt --spec-k 4, max-new 12):
prompt 135.9 s; 4512.9 ms decode (376.1 ms/token), 5 drafted/1 accepted, ids
greedy exact; first decode step 327.9 ms (full 2161-token sync), later delta
steps 271.8-289.5 ms. At 20% acceptance long-ctx prompt-lookup is slower than
plain decode (verify still CPU).

**Swap readiness.** `Vulkan::new` already scores "6600"/AMD discrete (so a
6600 XT is picked automatically), VRAM fit reads `VK_EXT_memory_budget` at
open, and no code constant depends on the 6600M. Expected automatic uplift on
the XT: GPU read ceiling 105-112 -> ~200-218 GB/s (desktop 6600 per llm.asm),
so ~70 ms GPU portion -> ~35-45 ms (~205-215 ms/step short); CPU 21 layers
(~165 ms; CPU-only 409 vs llama CPU 380) become the bottleneck. Kernel layout
work stays queued until the measured ceiling moves.

**Verification.** Ring ids hybrid=CPU; short/24-gen/p2/prompt-lookup 14/14/
DFlash 14/14 exact (r98b_verify all: 241.4/236.9/240.6 ms/step, lookup 3085 ms,
DFlash 2165 ms). Workspace green: engine **45 passed + 9 ignored**, gguf 7,
model 1, serve 6, tokenizer 2. Qwen4 untouched (Muse-only change; round-98
re-verification stands). Research report `r99_research_ds4.md` added.

### 2.104 Round 100: research-derived IQ3_XXS SoA repack + 256-thread WG kernels (`llm.asm`)

**What.** Round 98's IQ3_XXS kernel ran at 105-112 GB/s on this 6600M while
`r99_research_llm_asm.md` reported 197-218 GB/s on a desktop RX 6600 with a
zero-size SoA repack + 256-thread WGs. Applied to Muse GPU layers:
- `repack_iq3xxs_soa` (`muse_gpu.rs`): in-place row repack to
  `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same 98 B per 256-block; Muse nb 26/78/16
  even keeps qs/gas/aux 4-aligned; Q4_K wk/wv untouched; odd nb errors).
- `gemv_iq3_soa.comp`: 256-thread WG = 8 wave32 subgroups, 2 rows/wave sharing
  the x slice (16 rows/WG), LDS tables once/WG; per 32-weight group the 8 q3
  index bytes are two u32 loads and aux one u32 load (was 12 byte-word loads).
  Local `p0/p1` per 32-weight group then row add -> bit-identical to generic.
- New ignored test `muse_iq3_soa_matches_generic` (0 diff on in_dim
  6656/19968/4096/1024); `muse_gemv_bench` `INF_MUSE_GPU_BENCH_SOA=1`.
- Generic `gemv_iq.comp` also moved to 256-thread WGs (8 waves; 16 rows/WG pair,
  8 rows/WG single) with tables once/WG; `dispatch_gemv` grid rules updated;
  Qwen4/qwen35moe share it and Qwen4 was re-verified below.

**Bench (N=200, same window).** generic -> SoA: IQ3_XXS gate/up 0.467 ->
**0.407 ms/gemv**, 109.0 -> **124.9 GB/s** (+14.6%); down 0.509 -> **0.404 ms**,
100.0 -> **126.0 GB/s** (+26.0%); wq 0.161 -> 0.146 ms (64.7 -> 71.6 GB/s).
Unchanged: Q4_K 0.680 ms/109.9, Q5_K gate/up 0.891/102.5, Q5_K head
8.446 ms/109.5. `m0` device-local copy = 125.77 GB/s -> IQ3_XXS read sits at
the copy ceiling of this card (the old ~105-112 floor was load/shift bound).

**End-to-end (default 31+GPU head).** short16 **225.7 ms/step** (was
238.5-241.4; CPU-only 410.6 -> 1.82x), 24-gen **222.8** (was 236.9-241.0), p2
**231.2** (was 238.8-240.6), all ids exact. 220 tokens: prompt 12.04 s, steps
224.8/231.4/236.6 (231.3 avg). p2 lookup 14/14 2957 ms; DFlash k14 14/14
2050 ms. Stage profile short: qkv 30-34, attn 16-19, **ffn 155-180** (was
170-193), head 11. Qwen4: ids `[11751,13,561,6511,314,9338,369,11751]` and
logits 17.591295/16.203796/16.121712 exact; prompt 227.7 ms, decode
**57.1 ms/step** (was 60.0). Tests green: engine **45 passed + 10 ignored**,
gguf 7, model 1, serve 6, tokenizer 2. Still queued: Q5_K head 4-row/factored,
Q4_K 256-WG/factored, split-head `muse_attn`, fused gate+up+SwiGLU, GPU batched
prefill/verify, CPU spin pool, Qwen4 DLD/FR-Spec/MTP.

### 2.105 Round 101: Q4_K 256-thread WG, Q5_K 2/4-row negative, Qwen4 GDN state transpose + adaptive expert cache

**Q4_K 256-thread WG (applied).** `gemv_q4_k_r4.comp`: 256-thread WG = 8
wave32 waves x 4 rows = 32 rows/WG; `dispatch_gemv` grid `ceil(out_dim/32)`;
per-row math/lane order unchanged (bit-identical). Bench N=200: Q4_K ffn
gate/up 19968x6656 0.678 -> **0.619 ms/gemv**, 110.3 -> **121.1 GB/s**
(+9.8%); Q4_K wk 256x6656 0.127 -> 0.094 ms. Muse end-to-end is noise (Q4_K is
only wk/wv there); `r98b_verify all`: short16 221.3 ms/step (CPU 410.3, 1.85x),
24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14 2034.5 ms;
all ids exact.

**Q5_K 2/4-row negative (reverted).** On this 6600M (126 GB/s copy ceiling)
sharing x across Q5_K rows regresses: 4-row/256-WG ffn 0.887 -> 1.280 ms
(71.4 GB/s), head 8.45 -> 12.58 ms; 4-row/local-32 1.315 ms, head 14.60 ms;
2-row/256-WG 1.003 ms (91.1), head 9.02 ms. 1-row stays: 0.883-0.891 ms
(102.5-103.5 GB/s), head 8.35-8.44 ms (109.5-111.1). Per-row Q5_K state raises
VGPR/spill pressure; the 1-row x re-read is L1-hidden. Retry only with a
factored terminal + repacked layout or on the RX 6600 XT.

**Bench additions.** Q8_0 12288x2048 0.202 ms / **132.5 GB/s**; Q8_0 4096x2048
0.117 / 76.1; BF16 2048x2048 0.272 / 30.9; Q6_K 2048x4096 0.106 / 64.7; Q6_K
2048x2048 0.114 / 30.2; IQ4_XS 12288x2048 0.194 / 68.9; IQ4_XS 2048x4096
0.116 / 38.5.

**Qwen4 GDN state transpose (applied).** Profiling (INF_QWEN4_PROF=1) after
round 100's generic IQ 256-WG: step 45-90 ms, GDN ~25 ms, MoE ~20-33 ms,
QSA proj ~2.8, head ~2.2, ffn_mix ~2.0. `q35_delta` had thread j (= state row)
looping over i with `state[j*hd+i]`, i.e. a 512 B stride across lanes at each
i (severely uncoalesced). Layout transposed to `[layer][hv][i][j]` in
`q35_delta`, `q35_delta_ck` (checkpoint stays `[hv][i/4][j][4]`) and
`q35_delta_restore`; thread j still loops i in the same order with the same
expression -> bit-identical outputs. Result: GDN **25.0 -> ~13.0 ms**; Qwen4
decode **57.1 -> 45.6 ms** (8 gen; prompt 225 -> 169 ms), 48-gen 42.5 ms/step;
ids `[11751,13,561,6511,314,9338,369,11751]` and logits 17.591295 / 16.203796
/ 16.121712 exact. `qwen4exp` GPU-vs-CPU GDN test updated to compare the
transposed GPU state (`cpu[hv][j][i] == gpu[hv][i][j]`).

**Adaptive expert cache (applied; neutral on 8 GB).** Qwen4's 64 slots x 30
layers cache was 2887 MiB. Round 101 sizes slots from
`VK_EXT_memory_budget` at open (free minus 512 MiB reserve), capped so cache
data stays below 4 GiB (MatRef.off / kernel w_byte_off are u32; the 109-slot
auto choice wrapped offsets and produced NaN before the cap, and a 4.8 GiB
full-buffer staging upload failed). On 8 GiB it chooses **90 slots** (4060
MiB); `INF_QWEN4_CACHE_SLOTS` overrides; only the IQ table tail is uploaded
(new `upload_bytes_at`), alloc failure halves slots; ready 7.5 s. 90 vs 64
slots over 48 gen: **42.5 vs 42.6 ms** -> expert DMA is not the MoE bottleneck.
MoE (~20 ms/token) is ~570 tiny GEMV launches (30 layers x 19: 8 gate+up, 8
down, 3 shared) at ~35 us each. Next: batched expert GEMV (grid z=8 with
per-expert weight offsets and shared x / per-expert x slots), 19 -> ~5 launches
per layer.

**Tests.** cargo test --release --workspace green: engine **45 passed + 10
ignored**, gguf 7, model 1, serve 6, tokenizer 2. qwen35 ck/restore kernels were
updated consistently with the transposed state but no Qwen35 model is present
locally for a live verify (Qwen4 exercises q35_delta only).

### 2.106 Round 102: batched expert GEMV for Qwen4 MoE (grid z = expert) + expert-DMA findings

**What.** Routed experts ran 19 small GEMV launches/layer (8 fused gate+up,
8 down, 3 shared). Added `gemv_iq_batch.comp` and `gemv_iq_extra_batch.comp`
(transformed from `gemv_iq`/`gemv_iq_extra`; grid z = expert; `w0..w7` push
offsets into bound W; X offsets in vec4 units, O in float units; bit-identical
row math). `dispatch_gemv_iq_batch`/`dispatch_gemv_extra_batch` in `lib.rs`;
Qwen4 prebuilds 4 batch sets; `moe()` runs 8 routed gate/up in one launch and
8 routed down in one launch (per-expert fallback for >8/non-IQ; shared Q8_0
unchanged); `INF_QWEN4_NO_MOE_BATCH=1` restores per-expert; trace reports
`gate_disp/down_disp/miss`.

**Results.** Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
17.591295/16.203796/16.121712 exact; 24-gen ids identical batched/unbatched.
48-gen A/B: **42.2/42.0 ms batched vs 42.4/42.6 ms unbatched** (~0.4 ms/token,
~1%); 24-gen 43.1 vs 43.4 ms. So 19 -> 7 GEMV launches/layer is real but
small (launches ~1-2 us each).

**Why small (expert DMA).** Cache-slot sweep, 16-gen (`INF_QWEN4_CACHE_SLOTS`):
90 = **44.9 ms**, 24 = 52.4, 8 = 71.0, 1 = 93.6. Delta for ~7 extra
misses/layer x 1.13 MB x 40 layers = ~316 MB -> **~6.5 GB/s** PCIe DMA.
Trace steady misses ~1.25/layer -> ~50 MB/token -> ~7.6 ms/token DMA at 90
slots; the other ~14 ms MoE is small-kernel GPU work + per-layer barriers/
submit. Expert-shape microbench (N=200, each includes ~54 us submit_wait):
gate/up 1024x2048 IQ2_S/IQ3_S/IQ3_XXS 0.070/0.071/0.067 ms; down 2048x512
0.058-0.059 ms; Q8_0 512x2048 0.065 ms (17.0 GB/s), Q8_0 2048x512 0.058 ms
(19.1 GB/s).

**Next levers.** (1) split cache into two <4 GiB buffers to break the u32
offset cap: 90 -> ~120-125 slots on 8 GiB (usage ~5.7 of 7.21 GiB) ->
~2-3 ms; (2) fused gate+up+SwiGLU (write X directly; drop O roundtrip/silu/
half rows); (3) overlap down-expert DMA on transfer queue with gate/up compute
(`submit_async`/`wait_fence`); (4) GDN fusions (fold decay write, delta+gnorm);
(5) opt-in DLD top-6 (lossy, ~25% MoE). Tests green: engine 45 + 10 ignored,
gguf 7, model 1, serve 6, tokenizer 2.

### 2.107 Round 103: Qwen4 GPU submit polling (exact) + opt-in DLD

**Polling.** Qwen4 issues ~90-110 tiny compute submits/token (2-3 per layer +
head). `PollSync` (lib.rs) replaces `end_cmd + submit_wait` with: memory
barrier -> 1-thread `WRITE_VALUE` marker kernel writing a monotonic seq to a
16 B device-coherent host-visible u32 -> submit -> `submit_poll_wait`
(~26 us vs ~54 us fence round-trip) -> `wait_fence` for safety. Fallback fence
if unsupported/`INF_GPU_POLL=0`; one timeout disables polling. All 11 Qwen4
compute submits use it. 48-gen interleaved A/B: **poll 38.6/39.0/38.9/39.6 vs
fence 42.0/41.6/42.4/43.2 ms/step (~3.1-3.5 ms/token, ~8%)**; prompt 157.5 ms
vs ~169-174; ids/logits exact. Muse wired and reverted (short16 232.4/251.9
poll vs 229.3/243.4 fence under load -> no gain).

**Opt-in DLD.** `INF_QWEN4_DLD=k` (1..7; default off) keeps top-k of the 8
experts and renormalizes weights; reduce shader already takes `n_used` (GPU
push fixed to `ids.len()`); shared slots unchanged. DLD6 48-gen 37.2/37.2 ms
vs off 41.2/42.5 ms (~4-5 ms, ~11%), but greedy diverges at token 5 and loops
(7-token cycle); DLD7 diverges at token 7. Explicitly lossy, not default.

**Diagnostics.** `INF_QWEN4_MOE_NODMA=1` (stale cache, timing only): 36.7 vs
42.6-43.3 ms fence -> expert DMA ~6 ms/token. `muse_gemv_bench` burst mode
(`INF_MUSE_GPU_BENCH_BURST=N`): Q8_0 12288x2048 0.133 ms/201 GB/s; IQ3_XXS ffn
0.385/132; Q4_K ffn 0.495/151; expert gate/up 1024x2048 0.008-0.013 ms, down
2048x512 0.008-0.009, Q8_0 shared 0.009-0.010. Tests green: engine 45 + 10
ignored, gguf 7, model 1, serve 6, tokenizer 2.

### 2.108 Round 104: fused GDN delta+gnorm and fused gate+up+SwiGLU (exact, small gains)

**Fused GDN.** `q4_delta_gnorm.comp` runs Qwen4's delta rule and gated RMSNorm
in one 128-thread/V-head workgroup, writing `gdn_gn` directly (7 bindings incl.
Z at `gdn_qkvz+conv_ch`, 36 B push). Pass-1 decayed-state store kept:
recomputing `state*decay` in pass 2 drifted logits 1-2 ulp (bitcast and plain)
-> rejected. `INF_QWEN4_GDN_OLD=1` fallback; qwen35/Muse kernels untouched.

**Fused gate+up+SwiGLU.** `gemv_iq_gateup.comp` (generated from gemv_iq by
`tools/ref/gen_gateup.py`): 256-thread WG, grid x=ceil(ff/8), z=expert; a wave
computes gate row r and up row r sharing x and writes X slot e row r; 64 B
push. `gemv_q8_gateup.comp`: shared Q8_0, one wave/row, writes X slot 8.
`moe()` uses them for 30/40 layers (IQ3_S 18, IQ2_S 9, IQ3_XXS 3); extra-IQ
layers (IQ2_XXS 5, IQ2_XS 4, IQ1_M 1) keep the old path; `INF_QWEN4_NO_GATEUP_FUSE`
fallback. Fused layers: 5 kernels / 2 barriers vs 7 / 3. Exact: logits
17.591295/16.203796/16.121712, 24-gen ids identical.

**Measured (48-gen, loaded desktop, interleaved).** Gate/up fused 38.3/38.2/
38.1 vs old 38.3/38.3/38.4 ms; GDN fused 38.7/38.3 vs old 38.8/38.8; combined
**38.2/38.5/38.2 vs 38.5/38.4/38.3** -> ~0.1-0.3 ms/token. 8-gen 42.7 ms,
prompt 155.2 ms.

**Why small.** `INF_QWEN4_MOE_NODMA=1` (timing only): 38.3 vs 32.3/32.4 ms ->
expert DMA ~6.0 ms/token. Trace steady MoE ~17 ms/token incl. trace overhead:
all-hit layer ~0.2 ms, 1-miss layer ~0.4-0.5 ms. Non-DMA MoE is small-kernel
row work (gate/up ~7.2 MB + down ~3.6 MB + shared ~3.3 MB per layer at ~50-70
GB/s effective) + barriers/poll; launch/barrier counts no longer limit.
LFU cache gave identical misses to LRU (reverted). GDN (12.6 ms) is near its
DRAM/copy floor; burst bench: Q4_K qkv 0.056/252.7, Q5_K 0.111/155.4, IQ4_XS
0.119/112.4; Q6_K out 0.029/236.0, Q5_K 0.044/130.9, Q4_K 0.026/184.1; Q8_0
mhc down 0.016/142.4, up 0.014/157.9; BF16 ba 0.009/29.6. Tests green: engine
45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.

### 2.109 Round 105: faster routed down, fixed shared Q8 fusion, deferred MoE submit

**Microbench first.** New ignored `qwen4_moe_kernels_bench` (burst 20, Qwen4
shapes) showed the round-104 fused shared-Q8 kernel was 0.0361 ms/layer vs
0.0147 for the two old GEMVs (holding `xs[8]` across both dots), cancelling the
routed gain; routed down ran at 68 GB/s (0.054 ms/layer).

**Down8.** `gemv_iq_down8.comp` (gen_down8.py): 8 rows/wave (two 16-lane
halves x 4 rows), x slice loaded once per ib per half, in-order 16-lane
reduction -> bit-identical; 17 u32 push, grid ceil(out/64) x n_exp. Routed IQ
down 0.0519-0.0547 -> **0.0348-0.0361 ms/layer** (-35%, ~103 GB/s); 48-gen A/B
all 39.7/39.1/39.2 vs down8-off 40.5/40.2/39.9 (~0.8-1.0 ms/token).
`INF_QWEN4_NO_DOWN8=1` fallback; extra-IQ down unchanged.

**Shared Q8 fix.** Low-register `gemv_q8_gateup` (per-block d0/d1, direct x
loads, local s0/s1): 0.0361 -> 0.0175-0.0184 ms/layer; fused gate/up path now
old routed+silu+shared 0.103 vs fused 0.064+0.018 = 0.082 ms/layer on 30
layers (~0.6-0.7 ms/token).

**Deferred MoE submit.** MoE output is consumed only on device by the next
pipe. Added a second command buffer `moe_cmd` (+`moe_fence`, `moe_pending`);
`moe()` records into it and `submit_async`s (default; off under trace or
`INF_QWEN4_MOE_DEFER=0`); the next pipe's marker/fence wait orders it on the
compute queue; next `moe()` waits/resets the fence. Fixed `moe_gate_dispatch`
to take the cmd (shared/extra fallback had gone to `self.cmd`). 48-gen A/B:
**defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms** (~1.3-1.6 ms/token); prompt
144.7 vs 157.5 ms. Exact: logits 17.591295/16.203796/16.121712, 24-gen ids
identical, `INF_GPU_POLL=0` exact.

**mHC fusion negative.** `mhc_down_lo` (down GEMV + lo epilogue) and
`mhc_up_mixed` (up GEMV + mixed) measured 0.0164 vs 0.0160 and 0.0164 vs
0.0151 ms/stage -> slightly slower; reverted. The separate 1-3 us mHC kernels
are nearly free; epilogues add register pressure.

**Total.** Exact r104 fusions + shared fix + down8 + defer: 48-gen ~35-37 ms
vs pre-r104 ~39-40 ms (relative deltas: down8 ~0.9, defer ~1.4, shared fix
~0.5, gate/up+GDN ~0.3 ms/token). Tests: engine 45 + 11 ignored, gguf 7,
model 1, serve 6, tokenizer 2.

### 2.110 Round 106: GPU-decided MoE and deferred GDN/QSA-ffn submits

**Idea.** After r105, each layer still read the 256 router logits to the host
for top-k + cache lookup (30 GDN pipes and 10 QSA projection pipes waited), so
only the MoE submit could be deferred. Moving top-8 + softmax + expert-cache
LRU + cache fill to the GPU removes those host reads and lets the GDN layer
and QSA ffn+MoE block run as deferred ring submits.

**Kernels.** `moe_select` (256-thread shared-mem top-8, lane-0 softmax/DLD/
host-LRU-equivalent cache update, 64-word meta/layer); `moe_cache_copy`
(arena->cache uvec4; grid ceil(max matrix/4096) x 24; 7.09/6.98 GB/s =
PCIe ceiling; arena imported `STORAGE_BUFFER|TRANSFER_SRC`); dev GEMV
variants generated from the r105 kernels by `gen_dev_moe.py`
(`gemv_iq_gateup_dev`, `gemv_iq_down8_dev`, `gemv_iq_extra_batch_dev`;
grid z=8, offsets/n_used from meta) and `moe_reduce_mix_dev` (n_used/ws from
meta). Shared fused/down and the extra-layer shared path are unchanged.

**Pipeline.** `Qwen4Gpu` gains `router_dev`/`mhc_router_logits_set`,
`moe_meta`, device cache LRU state, an 8-slot async ring, `record_moe_gpu`,
`gdn_layer_gpu` (combine+attn mHC+GDN+ffn mHC+router+select+copy+MoE in one
deferred cmd) and `qsa_ffn_moe_gpu` (deferred after the host QSA attention).
Syncs/token drop from ~51 to ~13 (10 QSA projection pipes, PLE, head).
QSA sparse attention stays on the host; moving it to the GPU is the next
lever (would remove the last 10 syncs + ~0.7 ms `qsa_host`).

**Findings.**
- The first select kernel (one thread doing 8x256 argmax + LRU) cost
  **12.1 ms/token** (0.3 ms/layer); the 256-thread top-8 cut it to
  ~0.2-0.5 ms/token (new 49.3 -> 38.4 ms in that window).
- Shader cache fill runs at the PCIe ceiling (7.0-7.25 GB/s), the same as
  the old DMA copies; the miss bytes are unchanged (cold token 1: 320 misses
  = 432 MB; steady 20-65/token on the 90-slot cache, 24-gen sweep recorded
  in MUSE round 106). So cache fill is not a regression, but it is not a win
  either; >90 slots would need u64 cache offsets.
- 48-gen A/B: **33.7/34.3 vs 35.5/35.9 ms** (host r105; earlier window
  33.9-34.2 vs 35.2-36.7; ~1.8-2.5 ms/token, ~5-6%). Prompt neutral
  (289-292 ms, copy-bound).
- Correctness: greedy ids exact (8/24/48-gen; 24-gen ids identical); logits
  drift 2-3e-6 (17.591293/16.203793/16.121712 vs 17.591295/16.203796/
  16.121712) because GPU `exp` != CPU `expf` in the 8-way softmax (ws <=
  1.49e-8; UCRT expf itself is 1 ulp off correctly-rounded on ~8e-5 of
  inputs, so exact bit parity is not achievable with any GPU exp). The
  select test confirms ids/cache state match the CPU LRU exactly (20
  near-tie steps) and DLD6 ids/n_used/tail match. `INF_QWEN4_HOST_MOE=1`
  keeps the bit-exact r105 path; `INF_QWEN4_GPU_TRACE=1` implies it.
- Tests: engine 45 + 12 ignored (new `qwen4_select_copy_bench`), gguf 7,
  model 1, serve 6, tokenizer 2.

### 2.111 Round 107: QSA attention on GPU and one wait per token

**Idea.** After r106 the QSA projection pipe still synced on every QSA layer
(10/token) because the CPU computed the sparse QSA attention from the five
projection vectors, and the residual copy + PLE pipe were still sync submits.
The QSA math is small and regular, so moving it to the GPU removes the last
projection syncs and the host attention.

**Kernels.** `qsa_prep` (raw-key ring/block pool, indexer q, K norm+RoPE, V,
q_n + gate; host-computed RoPE frequencies); `qsa_select` (dense `sel=0..n-1`
when n_cells <= 2051; sparse indexer scores + parallel rank top-512 pools +
tail); `qsa_attend` (16 WGs, GQA 8, hd 256, scale 0.0625, sigmoid gate ->
`qsa_attn`). `wo` GEMV reads `qsa_attn` directly; `qsa_layer_gpu` records the
whole QSA layer in one deferred ring submit. `write_residual_deferred` and
`ple_pipe_deferred` defer the remaining sync submits -> a token waits only at
`finish_head`.

**Memory.** QSA f32 K/V history is 40 KB/token (10 layers x 2 KV heads x 256
x K+V); 660 MiB at ctx 16384. The 4 GiB u32 cache cap normally fills 90 slots
and leaves only ~160-200 MiB free on the 8 GB card, so `open_with_ctx` tells
the cache auto-sizer the context up front and it reserves space: ctx 16384 ->
76 slots; 4096 -> 88; 2048 -> 90; 32768 -> 59. `INF_QWEN4_HOST_QSA=1` or
ctx > 32768 keeps the host attention path (`--ctx 32768` fits with 59 slots).
Explicit `INF_QWEN4_CACHE_SLOTS` overrides (and may force the host fallback).

**Validation.** New ignored `qsa_gpu_bench`: dense 8 tokens maxdiff 6e-8 vs
CPU `qsa_attention_pre`; sparse 2100-cell history 2.8e-7; selected cell sets
equal (one near-tie pool rank swap from indexer FMA). End-to-end: greedy ids
exact 8/24/48-gen (`gpu==host` 48), 30-token prompt 16-gen exact; logits
17.591297/16.203794/16.121712 vs r106 17.591293/16.203793/16.121712
(+4e-6/+1e-6/0; GPU exp/cos/sin + FMA); 30-token prompt 23.300217 vs
23.300215 and 15.661877 vs 15.661871. `INF_QWEN4_HOST_MOE=1` keeps the
bit-exact r105 path 17.591295/16.203796/16.121712.

**Measured** (48-gen, same window): GPU QSA cache 76 **32.3/32.4 ms** vs
r106 default (host QSA cache 90) 34.0/34.2 ms; host QSA cache 76 33.6 ms;
prompt 284.0/284.1 vs 287.8/288.1 ms -> **~1.7-1.9 ms/token**, ~4 ms prompt.
Remaining: long-context QSA attention (16 heads re-read K/V 8x; a GQA-shared
2-WG kernel would cut K/V traffic 8x at the top-k limit), MoE cache-miss copy
(~6-8 ms; >90 slots needs u64 offsets), bit-exact only via host path.

### 2.112 Round 108: QSA K/V history f16 at write time
K/V history packed half2 (one u32 word = 2 values); indexer pool stays f32.
State 660 -> 340 MiB at ctx 16384 (cache 76 -> 83 slots), 680 MiB/75 slots at
ctx 32768 (was 1320/59). Greedy ids exact (8/24/48-gen, 30-token prompt);
f16 rounding drift ~1.3e-4 logits; bench dense 1.2e-4 / sparse 2.4e-7; 48-gen
32.8-32.9 vs host 34.3 ms.

### 2.113 Round 109: QSA K/V history q8_0 at write time
Per-KV-head row: 8 blocks of 32 values, each block = f32 scale + 32 signed int8
(9 words, 1.125 B/value); cell 144 words; K/V buffers 200 MiB total at ctx
16384 (cache 87 slots), 400 MiB/82 slots at 32768. `INF_QWEN4_QSA_KV=f16`
selects the round-108 near-lossless f16 layout. Greedy ids exact; q8 logits
drift -0.018/-0.031/-0.033 short context (up to ~0.4 at 2058-token prefill,
ids identical); bench dense 9.7e-4, sparse 6.4e-7; 33.0-33.2 vs host 34.2-34.5
ms.

### 2.114 Round 110: GQA-shared attention experiment + sparse >2051 end-to-end
`qsa_attend_gqa` (2 WGs, 8 wave32 subgroups, shared-decoded K/V, online
softmax) matches the 16-WG kernel to <=3.7e-7 (dense n=600) and 8.4e-7 sparse
vs CPU, but is slower on RX 6600M (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs
35.5 ms decode at 2058 tokens): only 2 CUs + 2 barriers/cell, while 16-WG q8
K/V is already L1/L2-served. Default stays 16-WG; `INF_QWEN4_QSA_GQA=1/auto`
opts in. 2058-token prompt (ctx 4096): host f32 QSA 127.3 s prefill / 96.5 ms
decode; GPU q8 60.5 s / 35.5 ms; f16 62.6 s / 37.4 ms; GQA 64.9 s / 39.8 ms;
all greedy ids `[561,6511,314,9338,369,11751,13,561]`. Raw logits differ
0.1-0.5 across these runs (long-prefix/MoE near-tie sensitivity; q8 vs host
f32 0.38) while ids agree.

### 2.115 Round 111: Qwen4 prompt-prefix reuse via full-state snapshots
`Q4SN` v1: GDN conv + delta per recurrent layer (30 x 2 MiB delta + 2.9 MiB
conv), PLE conv history, QSA K/V cells `0..pos`, completed pooled blocks +
4-cell raw ring per QSA layer, tokens; 16 MiB staged copies. `Runner`/`Session`
snapshot hooks; Qwen4 `reuse=0` special case removed. Snapshot ~67 MiB at
short prefixes (~270 MiB at full 16k); save ~40 ms, restore ~15 ms.
Validation (serve, ctx 4096, q8, temp 0): identical prompt full reuse
(`cached_tokens=17`, prompt 0 ms, 315 vs 1199 ms, same content); turn2
`cached_tokens=13/40` (1264 vs fresh 2057 ms, same "Berlin" answer); long
prefix `cached_tokens=64/90` (1060 vs 3400 ms, "Rome." identical). Host
fallback modes keep full replay.

### 2.116 Round 112: femto-mini-1.0_26B (inkling2_loop) CPU reference phase 1
A new model family: Thinking Machines' Inkling-2 looped MoE (24 physical
layers, core 6..17 x3 passes = 48 cache slots, hidden 2304, 24 q/8 kv x 128,
128 experts top-8, 128-wide rel bias + sink + qk/rel L2 clip + sigmoid output
gate, shortconv k=4, depth residual mix, loop control MLPs, SiTU + sigmoid
routing with route_scale 8, softcap 30, vocab 201024 padded/200058 usable;
Hadamard-folded weights with 193-folded set incl. attn_rel and inverse-only
token embedding; PTQ1_0 ternary experts at 1.75 bpw). Added PTQ1_0 loader/
dequant, `Inkling2Config`/`PrismConfig`, tokenizer `inkling2` +
`ignore_merges`, `femto_prism` fold utilities and a full f32 CPU reference
(`Runner::FemtoCpu`). Validated against a locally patched llama.cpp master
70138320 oracle (upstream does not yet support the model's per-weight prism
block sizes / attn_rel folding): prompt1 greedy 8/8 ids, "Hello" 16/16 ids,
chat start exact; first-step logits r=0.999970 with mean|diff| 0.028 (oracle
uses q8_0-quantised expert activations; ours is f32). CPU only (~4.3 s/token
warm); loader/config/tokenizer/prism unit tests added (58 engine + 13 ignored,
gguf 10, model 3). Next phase: Vulkan PTQ1_0 kernels/MoE cache, serve/bench,
long-context SWA validation, Inkling chat/tool parser.

## 3. Results (same measurement window; GW2 sharing the GPU)

### 3.1 Prefill (prompt eval, cold-ish process, greedy)

| Prompt | Tokens | Old token-by-token | Round 4 | Round 5 | **Round 6** | llama.cpp same window | vs old | vs llama |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B "Once upon a time…" | 13 | 1177 ms (11.0 tok/s) | 1079 ms (12.1) | 1064 ms (12.2) | **991 ms (13.1 tok/s)** | 885 ms (14.7, t8; earlier window) | — | 0.8–0.9× |
| p2 repeated paragraph | 55 | 5734 ms (9.6) | 1146–1205 ms (46–48) | 946–1018 ms (54–58) | **880–975 ms (56–63 tok/s)** | 4698 ms (11.71, t8) | **5.9–6.5×** | **4.8–5.3×** |
| p4 ×4 | 109 | 12837 ms (8.5) | 1550–1554 ms (70) | 1262–1268 ms (86) | **1185 ms (92.0 tok/s)** | 5335 ms (20.43, t8) | **10.8×** | **4.5×** |
| p8 ×8 | 217 | 23026 ms (9.4) | 2194–2219 ms (98–99) | 1835–1839 ms (118) | **1759 ms (123.4 tok/s)** | 5823 ms (37.27, t16) | **13.1×** | **3.3×** |
| p16 ×16 | 433 | — | — | 3308 ms (131; chunk 256) | **2699 ms (160.5 tok/s)** | — | — | — |

(Earlier rounds for reference: round 1–2 29.9 / 40.5 / 53.4 tok/s; round 3 41–43 /
61 / 78–84; round 4 46–48 / 70 / 98–99; round 5 54–58 / 86 / 118. llama.cpp prompt
eval here is 11.71 / 20.43 / 37.27 tok/s; its speed is non-monotonic with prompt
length due to CPU expert batching/cache. Our old token-by-token prefill was
9.4–9.6 tok/s. Overlap sequential-vs-overlap A/B on p8 (round 5): 2213 → 1835 ms;
p16 chunk 256 → 512: 3308 → 2699–2793 ms; ids identical in all A/Bs. Round 7
changed decode kernels only; round-7 window prefill: p2 976/879, p4 1185, p8 1754,
p16 2726 ms; llama.cpp same window 11.68 / 20.34 / 37.32 tok/s → p2 4.8–5.4×,
p4 4.5×, p8 3.3×. Round 8 also changed decode kernels only; round-8 window
prefill: p2 975/880, p4 1187, p8 1756, p16 2718 ms; llama same window
11.63 / 20.44 / 37.12 tok/s → p2 4.8–5.4×, p4 4.5×, p8 3.3×. Round-9 window
prefill: p2 957/882, p4 1219/1231, p8 1737, p16 2675 ms; llama.cpp same window
11.69 / 20.50 / 37.44 → p2 4.9–5.3×, p4 4.4×, p8 3.3×; p4 prefill is ~2.6 %
slower from smaller pool batches, the other prompts equal/faster. Round-10
window (poll on): p2 957/881, p4 1219/1231, p8 1736, p16 2653 ms; eager llama
`-lm none` 31.90 / 54.49 / 95.34 / 166.93 tok/s → **1.8–2.0× / 1.64× / 1.31× /
0.98×**; default-mmap llama 11.72 / 20.54 / 37.66 / 66.34 → 4.9–5.3× / 4.4× /
3.3× / 2.5×. Round-11 window: p2 955/879, p4 1202/1214, p8 1690, p16 2507 ms;
eager llama 31.51 / 55.10 / 95.50 / 166.99 → **1.8–2.0× / 1.65× / 1.34× / 1.03×**;
default-mmap 11.72 / 20.54 / 37.66 / 66.34 → 4.9–5.3× / 4.4× / 3.3× / 2.5×.
Round-12 window (GQA prefill attention): p2 951/869, p4 1194/1211, p8
1641–1684, p16 **2337–2343** ms; eager llama 31.62 / 54.57 / 95.13 / 166.29 →
**1.83–2.0× / 1.65–1.67× / 1.36–1.39× / 1.11–1.12×**. Round-13 window (16×64
projection GEMM): p2 940/859, p4 1169/1179, p8 **1593–1595**, p16 **2229–2231**
ms; eager llama 31.86 / 54.23 / 94.89 / 166.04 → **1.84–2.0× / 1.70–1.72× /
1.43× / 1.17×**. Round-14 window (16×64 grouped FFN): p2 944/862, p4 1174/1184,
p8 **1577**, p16 **2178** ms; eager llama same window → **1.83–2.0× / 1.70–1.71×
/ 1.45× / 1.20×**. Round-17 window (protect cap, 8-gen): p2 900/811, p4 1114/1125,
p8 1515–1517, p16 2134–2136 ms; eager llama 31.71 / 54.93 / 95.49 / 166.78 →
**1.93–2.15× / 1.77–1.78× / 1.50× / 1.22×**. Round-20 window (word-load GEMMs +
gate_up): p2 **850/755**, p4 **1022/1020**, p8 **1375**, p16 **1841** ms; eager
llama 31.90 / 54.73 / 97.80 / 171.16 → **2.03–2.28× / 1.95× / 1.61× / 1.37×**;
decode 8-gen ours 23.8–26.4 / 27.6–28.6 / 27.8 / 26.2 t/s vs llama 9.42 / 9.31 /
9.25 / 8.89 → **2.5–2.8× / 3.0–3.1× / 3.0× / 2.95×**; 64-gen ours 22.3 (p2) /
23.4 (p8) t/s. Round-21 window (8t fallback word loads): p2 **831/718**, p4
**994/996**, p8 **1364**, p16 **1832** ms; eager llama same window as round 20
(31.90 / 54.73 / 97.80 / 171.16) → **2.08–2.40× / 2.00–2.01× / 1.63× / 1.38×**.)
Round-22 IQ3_XXS models (separate files, `--kv f16`): 0.6B Qwen3 IQ3_XXS prompt
21.8 ms (229 t/s) / 5.7 ms decode (175 t/s) vs llama 121.8 ms (41.1) / 6.67 ms
(150.0); 30B-A3B IQ3_XXS p2–p16 prefill **44.1–126.5 t/s** vs llama 9.66–44.84,
8-gen decode **32.6–36.0 t/s** vs 6.12–6.31, 64-gen **30.3–32.2 t/s** vs
8.59–8.61.

Round-23 IQ3_XXS / ERNIE models (`--kv f16`): 30B IQ3_XXS with calibrated
profile p2/p8/p16 prefill **785 / 1367 / 2106 ms (70.1 / 158.7 / 205.6 t/s)**;
64-gen decode p2/p8 **26.7 / 28.0 t/s (37.5 / 35.7 ms)**; same-window llama 30B
IQ p2 64-gen 4532 ms prompt (12.14 t/s) + 8307 ms gen (7.58 t/s) → **5.65×
prefill / 3.52× decode**; 0.6B IQ3_XXS 19.7 ms (253.3 t/s) / 32 gen 187.6 ms
(170.6 t/s) vs llama 116.2 / 219.8 ms (5.9× / 1.17×). ERNIE-4.5-21B chat prompt
(38 tokens) 128-gen: 895 ms prefill (42.4 t/s) + 6844 ms (18.7 t/s, 53.5 ms)
vs llama 5272 ms (7.21) + 8209 ms (7.67, 130.3 ms) → **5.9× / 2.44×** (ctx 4096
+ profile; 5.2× / 2.07× at default 16K ctx). Current GPU window is ~1.3× slower
than round 21 (Q4_K_M p2 64-gen 16.9 vs 22.3 t/s); ratios are same-window where
noted.

> **Fair-baseline caveat (round 10):** all `llama.cpp` numbers above were taken
> with `llama-completion`'s default **mmap** load mode, whose reported `prompt
> eval time` includes lazy first-touch weight page-in: idle-window mmap prompt
> eval is p2 4693 ms (11.72 t/s), p4 5307 (20.54), p8 5761 (37.66), p16 6527
> (66.34), roughly a ~4.8–5.0 s fixed cost + ~3.4 ms/token steady state. With
> **`-lm none`** (eager RAM load, tandem-style default; our engine also preloads
> before its prompt timer) the same prompts cost p2 1724 ms (31.90 t/s), p4 2000
> (54.49), p8 2276 (95.34), p16 2594 (166.93). Steady-state prefill is therefore
> **not** 3.3–5.4×: round-10 prefill (57.5–62.4 / 89.4 / 125.0 / 163.2 tok/s) was
> 1.8–2.0× / 1.64× / 1.31× / 0.98× vs eager llama, round-11 (57.6–62.6 / 90.7 /
> 128.4 / 172.7) is **1.8–2.0× / 1.65× / 1.34× / 1.03×**, and round-12
> (57.8–63.3 / 90.0–91.3 / 128.9–132.2 / 184.8–185.3) is **1.83–2.0× / 1.65–1.67×
> / 1.36–1.39× / 1.11–1.12×** vs eager llama same window (31.62 / 54.57 / 95.13 /
> 166.29 tok/s) — now clearly ahead at all four prompts. The
> "vs llama" ratios in rounds 1–9 are one-shot CLI prompt-eval ratios (what a user
> sees when the model is not preloaded), not pure kernel ratios. Decode is
> unaffected by load mode (eager llama 9.25 / 9.08 / 7.89 / 7.99 t/s vs ours
> 20.3–23.4 = 2.2–3.0×). Raw: validation §18–19.

- Round-3 gain sources: attention projections 1654 → 400 ms on p8 (transposed X
  LDS tile + 2 tokens/thread, §2.4); grouped FFN experiment only ~1–2 % (§2.5).
- Dense 0.6B prefill (same dense GEMMs): **1008 tok/s at 55 tok / 1183 tok/s at
  109 tok** (overall 1118 tok/s, was 275) — 3.7–4.3× faster; prompt 18.3 ms
  (273 tok/s) on the short "The capital of France is" prompt.
- Chunk 256 vs 128 at 217 tokens (round 1, same kernel): 4179 ms (51.9 tok/s) vs
  5205 ms (41.7 tok/s), same ids.
- Preload effect at 109 tokens (round 1): 3640 ms (29.9) without → 2689 ms (40.5).
- Small prompt B (13 tokens): token path still slightly slower than llama.cpp
  (1070 vs 885 ms in its window); grouped for 13 tokens was ~1421 ms cold (tile
  padding), hence the 24-token threshold.
- 128K q4 sanity after round 3: runs; budget allowed 19 slots/layer requested 29 →
  auto-fit fallback to 16 slots/layer (preload 2223 MiB), output ` Paris. The
  capital`, ids `[12095, 13, 576, 6722]` unchanged.

### 3.2 Decode (8 generated tokens after the prompt; greedy)

| Prompt | Ours (round 10, poll on) | llama.cpp eager `-lm none` | llama.cpp mmap default |
|---|---:|---:|---:|
| B 13 tok (32 gen) | **19.5 tok/s (51.2 ms/tok)** | — (not run) | — (p2 8.59 t/s shown for reference) |
| p2 55 tok | **20.26 tok/s (49.4 ms/tok)** | 9.25 tok/s (108.1 ms) | 8.59 tok/s (116.4 ms) |
| p4 109 tok | **23.38 tok/s (42.8 ms/tok)** | 9.08 tok/s (110.1 ms) | 8.82 tok/s (113.4 ms) |
| p8 217 tok | **23.4 tok/s (42.8 ms/tok)** | 7.89 tok/s (126.8 ms) | 7.91 tok/s (126.5 ms) |
| p16 433 tok | **22.4 tok/s (44.6 ms/tok)** | 7.99 tok/s (125.2 ms) | 7.89 tok/s (126.7 ms) |

Ours is **2.2–3.0× faster decode** vs eager llama (2.2× / 2.6× / 3.0× / 2.8×;
essentially the same vs mmap because decode happens after weights are warm).
Round 10's coherent polling (§2.13) adds ~1–2 %: p8 43.4 → 42.8 ms, prompt B
52.2 → 51.2 ms. Round 9's value-based resident set (§2.12) was the big step: p8
62.4 → 44.0 ms (+42 %), p2 64.9 → 50.4, p4 72.7 → 44.0, p16 68.0 → 45.6. **Warm
`bench --runs 2` run 1 matches/beats run 0**: p2 20.26 vs 20.47 t/s (50.4/49.4 ms
round-9 window; warm previously 11.43), p4 23.38 vs 22.83 (42.8/43.8 ms). Bytes
p8 8301 → 7339 MB, p2 843 → 751 MB/tok (run 0) / 669 (run 1), p4 947 → 753/767.
Cumulative decode round 6 → 10: prompt B 73.3 → 51.2 ms (+43 % t/s; 13.6 → 19.5),
p8 79.0 → 42.8 (+85 %; 12.7 → 23.4), p2 80.9 → 49.4 (+64 %), p4 88.6 → 42.8
(+107 %), p16 81.6 → 44.6 (+83 %); dense 0.6B 9.4 → 4.4 ms (107 → 228 t/s).
Round-6 decode overlap and rounds 7–8 load work remain in place; ids identical
throughout. Post-round-10 decode: DMA largely amortized (bytes/tok down);
remaining serial cost is FFN+attention compute, ~3.5–5 ms/tok sync, residual
misses; 128K q4 tight-slot runs at ~21 t/s decode. Prompt-prefix reuse (round 2)
makes repeat prompts and chat continuations much faster than any cold numbers.

### 3.3 Prompt-prefix cache checks (round 2)

- 30B `inf chat` ("My name is Bob." → "What is my name?"), greedy: turn 1 prompt
  18 tok (0 cached) 2453 ms → answer "Hi, Bob! …"; turn 2 prompt 53 tok (14 cached,
  39 new) 1613 ms → answer "My name is Bob. 😊" (7 tok, 868 ms). Reuse is up to the
  last assistant header; suffix re-prefilled canonically.
- Server dense 0.6B (`/v1/chat/completions`, temp 0, `enable_thinking:false`):
  r1 prompt 17 tok (0 cached, 76 ms); r2 45 tok (13 cached, 32 new, 120 ms);
  r2 repeat 45 tok (**44 cached, 1 new, 22 ms**), content identical to r2; r2 after
  an unrelated conversation got 3 cached / 42 new (153 ms) and content **identical**
  to the 13-cached run (canonical equivalence).
- Server 30B: r1 17 tok (0 cached, 2054 ms); r2 48 tok (13 cached, 35 new, 1390 ms);
  repeat 48 tok (**47 cached, 1 new, 139 ms**), content identical.
- `inf bench 30B --prompt p2 --runs 2`: both runs cold (`cached_tokens: 0`,
  1843/1750 ms); `bench --json` rows include `cached_tokens`/`prefill_tokens`.
- Prompt B `run` after the change: 32/32 greedy ids unchanged and hit/bytes
  unchanged (prefix cache empty at process start).
- Round-5 re-check (overlap prefill + prefix reuse, 30B chat, temp 0): turn 1 prompt
  18 tok (0 cached) 2041 ms; turn 2 prompt 53 tok (**14 cached, 39 new**) **854 ms**
  (grouped overlap path at base_pos=14), answer "My name is Bob. 😊"; gen 12.3 /
  9.2 tok/s. Multi-chunk overlap (p16 ~433 tokens, 2 chunks): prompt 3308 ms
  (130.9 tok/s) vs sequential 4135 ms (104.7), ids identical
  `[576, 3974, 13876, 38835]`; generated 4 tokens 335.5 ms (11.9 tok/s).

### 3.4 Other checks

- **128K q4 still runs**: with GW2 holding ~1.1 GiB, the budget allowed 8
  slots/layer (384 slots = 1120 MiB) + KV q4 3456 MiB + resident 951 MiB (budget
  5.88 GiB); preload 1046 MiB; output ` Paris. The capital`, ids
  `[12095, 13, 576, 6722]` (same prefix as before). (Idle, the budget allowed
  16 slots/layer.)
- **Dense 0.6B**: output/ids unchanged (` Paris. The capital of France is also`,
  ids `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`); round-3 prefill 18.3 ms
  (273 tok/s) vs 26.8 ms (186) before, bench 1008–1183 tok/s, decode ~91 tok/s
  (round-1 record: 26.8 ms / 186 tok/s, 84.4 ms for 8 tokens).
- **Greedy-id parity**:
  - prompt B 32 tokens identical to M3/M5 baseline ids;
  - p8 grouped chunk 128 vs 256 vs token-by-token: identical ids
    `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`;
  - p2/p4 grouped vs token path: identical ids;
  - 1-token prompt forced grouped vs token: logits within ~1e-4;
  - prompt B grouped vs token logits differ by ~0.08 (max, relative ~0.3%) from
    attention/GEMM summation order; greedy ids identical (16/16);
  - p4/p8 grouped ids match the token-path output (and prompt B's ids match the
    llama.cpp reference from M3).
- **Round-6 checks**:
  - dense 0.6B prompt ids unchanged `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`
    (2×2 GEMM); dense p2 bench 1063 tok/s; 8-gen decode 107 tok/s (small run);
  - p8 ids `[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`, p16 ids
    `[576, 3974, 13876, 38835]` — identical after 2×2 GEMM, chunk 512 and 4608 MiB
    cache; prompt B 32 ids identical to baseline; 1-token grouped logits
    19.070646 / 16.916021 / 16.888554 (token path 19.070700 / 16.916075 /
    16.888613) — same as round 5;
  - 128K q4 with defaults: budget hint ~19 slots/layer, allocation auto-fit **14
    slots/layer** (1961 MiB) in the round-6 check (dynamic VRAM; 16 in round 5);
    prompt 55 tok 1157 ms (47.5 tok/s), 2 gen 12.8 t/s, output " The quick";
  - `INF_MOE_DECODE_OV=0` A/B (prompt B 32 gen): ids equal; 78.1 → 74.9 ms/tok;
  - p8 slot allocation with default 4608: tried 32 → refused → 31 slots (4342
    MiB), hit 46.7 %, bytes 8411 MB; earlier moment got 32 slots, hit 47.7 %,
    bytes 8301 MB — allocation outcome varies with the shared GPU's VRAM.
- **Round-7 checks**:
  - prompt B 32 gen ids identical to baseline; p2/p4/p8/p16 ids identical
    (`[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`; p16 4-token prefix);
    dense ids unchanged `[12095, 13, 576, 6722, 315, 9625, 374, 1083]`;
  - `Hello` token-path logits 19.070675 / 16.916046 / 16.888584 vs forced-grouped
    19.070646 / 16.916021 / 16.888554 (3e-5; token ref before round 7 was
    19.070700 / 16.916075 / 16.888613; shift from q6_k/down vec4 codegen, ids
    unchanged);
  - grouped FFN 2×2 A/B: p8 1922.8 vs 1758.6 ms, p16 3159.2 vs 2698.5, p4 1367.4
    vs 1185 ms; ids and 1-token logits identical → reverted;
  - coalesced gate_up A/B: prompt B 1800.4 vs 1790.4 ms, p8 516.4 vs 514.5; Hello
    logits moved to 19.070675 → reverted;
  - decode A/B progression (prompt B 32 gen / p8 8 gen): round 6 73.3 / 79.0
    ms/tok → +gemv q4k word/vec4 60.7 / 69.3 → +gemv q6k vec4 61.8 / 68.6 →
    +gate_up word + down vec4 55.9 / 64.3; dense 9.4 → 5.4 ms/tok;
  - regression sanity: p8/p16/p4 prefill ids/time unchanged; dense prefill
    20.3 ms (246 tok/s).
- **Round-8 checks**:
  - q6_k word reuse (5-word windows + `pack4`) builds and runs; prompt B 32 ids
    identical to baseline; p2/p4/p8/p16 ids identical; dense ids unchanged;
  - token-path `Hello` logits 19.070692 / 16.916065 / 16.888601 vs forced-grouped
    19.070646 / 16.916021 / 16.888554 (4.6e-5; ids unchanged);
  - decode progression round 7 → 8 (prompt B 32 gen / p8 8 gen): 57.1 / 64.3 →
    **53.2 / 62.4 ms/tok**; p2 67.3 → 64.9; p4 75.3 → 72.7; p16 71.0 → 68.0; dense
    5.4 → 4.5 ms/tok (186 → 224 t/s); dense prompt 20.0 ms (250 t/s);
  - prefill unchanged: p2 975/880, p4 1187, p8 1756, p16 2718 ms; ids same.
- **Round-9 checks**:
  - value-based planner builds; p2/p4/p8/p16 ids identical
    (`[576, 3974, 13876, 38835, 34208, 916, 279, 15678]`; `run` 4-gen prefix
    `[576, 3974, 13876, 38835]`); prompt B 32 ids identical; dense ids unchanged;
  - per-token decode profile `bench p2 --runs 2` before: run0 DMA 694/299/363/
    195/148/289/239 MB (first 7 tokens), run1 888/581/575/412/267/422/395 MB;
    after: bytes/tok 843 → 751 (run0), 917 → 669 (run1); total uploaded p2 14091
    → 23525 MB over the 2-run bench (includes p4) — hit overall 68.4 → 77.0 %;
  - decode: p8 44.0 ms (22.7 t/s), p2 50.2–50.4 (19.8–20.0), p4 44.0–45.0
    (22.2–22.7), p16 45.6 (21.9), prompt B 52.7 (19.0); dense 4.4 ms (228 t/s);
  - prefill: p2 957/882, p8 1737, p16 2675 ms (same/slightly faster); p4
    1219/1231 ms (+2.6 % vs 1187, smaller pool batches);
  - 128K q4 tight slots: 16 slots/layer (2 buffers), prompt 1128 ms (48.8 t/s),
    decode 47.5 ms/tok (21.1 t/s), output " The quick";
  - warm `bench --runs 2` run 1 decode now equals run 0 (p2 19.97 vs 19.82 t/s,
    p4 22.21 vs 22.73); regression gone.
- **Round-10 checks**:
  - coherent poll on/off: p8 ids identical (`[576, 3974, 13876, 38835, 34208,
    916, 279, 15678]`), prompt B 32 ids identical, p2/p16/dense ids unchanged;
  - p8 decode 42.8 ms/tok (23.4 t/s) poll on vs 43.4 (23.0) `INF_MOE_POLL=0`;
    prompt B 51.2 ms (19.5 t/s) vs 52.2 (19.1); p2 `run` 49.4–49.6 (20.1–20.3) vs
    50.2 (19.9) off; prefill unchanged (p8 1735.5 ms, prompt B 718 vs 730 ms);
  - stderr shows `[moe] router readback: device-coherent poll` (fence when
    `INF_MOE_POLL=0`); M0 idle-window sync: fence 104.72 µs, poll 71.78 µs;
  - bench p2/p4 runs=2: p2 20.26/20.47 t/s (49.4/48.8 ms), p4 23.38/22.83
    (42.8/43.8 ms), overall gen 21.65 t/s; p16 4-gen 44.6 ms (22.4), 8-gen 46.6
    (21.5); dense 4.4 ms (228 t/s), prompt 19.5–22.2 ms;
  - idle-window llama.cpp (GW2 closed; upload still 6.93 GB/s): eager `-lm none`
    prompt 1724/2000/2276/2594 ms = 31.90/54.49/95.34/166.93 t/s; decode 9.25/
    9.08/7.89/7.99 t/s; default mmap prompt 4693/5307/5761/6527 ms = 11.72/20.54/
    37.66/66.34 t/s; decode 8.59/8.82/7.91/7.89 t/s. Fair prefill ratios
    1.8–2.0× / 1.64× / 1.31× / 0.98×; decode 2.2× / 2.6× / 3.0× / 2.8×.
- **Round-11 checks**:
  - `moe_group_gemm_q4k_16t` / `q6k_16t` (4 tokens/thread, 16 KB X LDS) build and
    produce bitwise-identical results: bench p2/p4 runs=2 with 16t on reproduces
    the 16t-off (`INF_MOE_GROUP16_MIN=999`) cache stats exactly — hit 77.0 %
    (105307/136704), uploaded 23524.9 MB, p2 bytes 751/669, p4 753/767 MB/tok,
    gen 20.23/20.46 and 23.30/22.74 t/s;
  - ids identical (p2/p4/p8/p16/prompt B/dense): `[576, 3974, 13876, 38835,
    34208, 916, 279, 15678]` / 4-gen prefix; p16 `[576, 3974, 13876, 38835]`;
  - prefill gains: p16 **2507.1/2508.6 ms (172.6–172.7 t/s)** vs 2653 (163.2) =
    −5.5 %; p8 **1688.5–1691.4 ms (128.3–128.5 t/s)** vs 1736 (125.0) = −2.7 %; p4
    1202/1214 ms (90.7/89.8) vs 1219/1231; p2 955.5/879.0 (57.6/62.6); decode
    unchanged (p8 42.8 ms / 23.4 t/s, p16 44.7–44.9 / 22.3–22.4, p4 42.9/44.0, p2
    49.4/48.9); prompt B 719.1 ms prefill / 1636.9 ms 32-gen (19.5 t/s); dense
    unchanged;
  - threshold sweep (p16 / p8 ms): 16t off 2653/1736; q4 min9 2529/1659; min12
    2521/1658; min16 2532/1671; min20 2536/1676; with fixed q6 16t on (min12)
    2507/1690; q6 min 12/16/20/24 all 2507–2508 / 1690–1692; q6 disabled
    2578/1720. Earlier mid-size q6 p8 "regression" was the grid bug below;
  - bug caught by warm-cache stat divergence: 8-token Q6_K down kernel was
    dispatched with `ceil(count/16)` for big groups (half the rows); fixed with
    per-projection `gy_gu`/`gy_dn`, after which stats match 16t-off exactly;
  - llama.cpp eager `-lm none` same window: prefill 1745.56/1978.21/2272.30/
    2593.05 ms = 31.51/55.10/95.50/166.99 t/s; decode 110.03/114.59/126.74/124.80
    ms = 9.09/8.73/7.89/8.01 t/s → our prefill **1.8–2.0× / 1.65× / 1.34× /
    1.03×** (now ahead at all four), decode **2.2× / 2.6× / 3.0× / 2.8×**.
- **Round-12 checks**:
  - GQA kernel A/B (`INF_MOE_ATTN_GQA=0/1`): p16 2506.2 → **2336.9/2342.8 ms**
    (172.8 → 184.8–185.3 t/s, −6.6 %), p8 1691.3 → **1641.3/1666.5/1684.0 ms**
    (128.3 → 128.9–132.2 t/s, −1.4 to −2.6 %), ids identical on p2/p4/p8/p16
    and prompt B/dense; 8-gen decode 42.7–43.6 ms, 4-gen 45.1–45.2 ms unchanged;
  - warm bench p2/p4 runs=2: p2 prefill 951.1/869.4, gen 20.16/19.19 t/s; p4
    1193.9/1211.3, gen 23.23/22.68; hit 76.9 % (105075/136704), 23617.5 MB vs
    77.0 % / 23524.9 MB before — 0.2 % routing shift from FP reassociation in the
    new dot chain (ids unchanged; documented, not a parity failure);
  - llama eager `-lm none` same window: 1739.34/1997.57/2281.02/2603.93 ms =
    31.62/54.57/95.13/166.29 t/s; decode 119.11/111.48/126.55/126.99 ms =
    8.40/8.97/7.90/7.87 t/s → our prefill **1.83–2.0× / 1.65–1.67× / 1.36–1.39× /
    1.11–1.12×**, decode **2.3× / 2.5–2.6× / 2.9–3.0× / 2.8×**.
- **Round-13 checks**:
  - 16×64 Q4_K projection tile (`INF_GEMM64=0/1`): p16 2340.4 → **2229.0/2230.7
    ms** (185.0 → 194.1–194.3 t/s, −4.7 %), p8 1649.6 → **1593.1/1595.2 ms**
    (131.5 → 136.0–136.2 t/s, −3.5 %), ids identical on p2/p4/p8/p16/prompt B/
    dense; 8-gen decode 42.8–43.1 ms, 4-gen 44.8–45.1 ms unchanged;
  - bitwise parity: bench p2/p4 runs=2 with `INF_GEMM64=1` reproduces `=0` stats
    exactly (hit 76.9 % 105075/136704, 23617.5 MB, same per-run MB/tok); p2/p4
    prefill 940/859 vs 954/872 and 1169/1179 vs 1198/1208 ms;
  - prompt B 721.6 ms prefill / 1645.9 ms 32-gen (19.4 t/s, 51.4 ms), ids same;
    dense ids same, prompt 20.2–22.1 ms, decode 4.4–5.0 ms (variance);
  - llama eager `-lm none` same window: 1726.29/2010.08/2286.84/2607.74 ms =
    31.86/54.23/94.89/166.04 t/s; decode 112.38/115.20/126.87/134.52 ms =
    8.90/8.68/7.88/7.43 → our prefill **1.84–2.0× / 1.70–1.72× / 1.43× / 1.17×**,
    decode **2.3× / 2.6× / 2.9–3.0× / 3.0×**.
- **Round-14 checks**:
  - grouped 16×64 Q4_K tile (`INF_MOE_GROUP_N64=0/1`): p16 2226.8 → **2178.2 ms**
    (194.4 → 198.8 t/s, −2.2 %), p8 1592.4 → **1577.0 ms** (136.3 → 137.6, −1.0 %),
    p2/p4 bench 944/862 and 1174/1184 ms unchanged within noise; ids identical
    on p2/p4/p8/p16; decode 42.9 / 44.5 ms unchanged;
  - bitwise parity: bench p2/p4 runs=2 with `INF_MOE_GROUP_N64=1` reproduces `=0`
    stats exactly (hit 76.9 %, 23 617.5 MB, same per-run bytes);
  - llama eager `-lm none` round-13 window (unchanged): 31.86 / 54.23 / 94.89 /
    166.04 tok/s → our prefill **1.83–2.0× / 1.70–1.71× / 1.45× / 1.20×**; decode
    **2.3× / 2.6× / 2.9–3.0× / 3.0×**.
- **Round-15 checks**:
  - cache default 5632 MiB (auto-fit 36–37 slots/layer; bench run 36, single runs
    37; 6144 → same 37): p8 prefill 1578 → **1514–1515 ms (143.3 t/s)**, decode
    42.8 → **38.0–38.1 ms (26.2–26.3 t/s)**, hit 48.1 → 52.8 %, 7335 → 6569 MB;
    p16 prefill 2178 → **2131–2134 ms (202.9–203.2 t/s)**, decode 44.6 →
    **40.1 ms (24.9–25.0 t/s)**, hit 41.4 → 45.6 %, 7220 → 6610 MB; p4 prefill
    1169/1179 → **1115/1123 ms**, decode 22.9/22.5 → **25.9/25.3 t/s**, bytes
    6830 → 6047 MB; p2 bench gen **22.08/22.90 t/s** (was 20.2/20.5), prefill
    940/862 → 899/807 ms; overall bench gen **23.92 t/s** (was 21.45);
  - Q6 16×64 grouped tile negative: p16 2179 → 2288 ms (+5.0 %), p8 1576 → 1631
    (+3.5 %); opt-in `INF_MOE_GROUP_Q6_N64=1` only, default off;
  - chunk 384 on p16: 2614 ms / 9445 MB vs 512: 2178 ms / 7220 MB → 512 kept;
  - prompt B 641 ms prefill / 32-gen 1494.7 ms (21.4 t/s, 46.7 ms), ids identical;
  - dense ids identical (prompt 20.1 ms, 8-gen 38.8 ms);
  - 128K q4 auto-fit 18 slots/layer (2 buffers, 2521 MiB + KV 3456 MiB): prompt
    1094 ms (50.3 t/s), 4-gen 60.1 ms/tok (16.6 t/s), hit 45.0 %, 118.7 MB/tok
    (round-9 window: 47.5 ms / 21.1 t/s with 16 slots — range 16.6–21.1 t/s);
  - llama eager `-lm none` same window: 1734.39/1984.35/2272.57/2596.18 ms =
    31.71/54.93/95.49/166.78 t/s; decode 112.19/111.39/125.55/125.51 ms =
    8.91/8.98/7.97/7.97 t/s → our prefill **1.93–2.15× / 1.77–1.78× / 1.50× /
    1.22×**, decode **2.5–2.6× / 2.8–2.9× / 3.3× / 3.1×**.
- **Round-16 checks**:
  - cold fresh-process length matrix 108/216/432/864 tokens: ours prefill
    **93.0 / 141.0 / 201.9 / 217.0 t/s**, decode **24.7 / 26.3 / 26.8 / 25.8
    t/s** (40.5 / 38.1 / 37.4 / 38.8 ms/tok), hit 61.7 / 53.6 / 46.7 / 64.9 %,
    bytes 6177 / 6793 / 7024 / 9194 MB; eager llama prefill 54.62 / 95.67 /
    168.15 / 150.51 t/s, decode 9.33 / 9.54 / 8.94 / 7.25 t/s → ratios
    **1.70× / 1.47× / 1.20× / 1.44×** prefill, **2.65× / 2.76× / 3.00× / 3.56×**
    decode; greedy ids identical at all lengths;
  - decode sync headroom p8: default 37.4 ms/tok vs poll off 38.1 / overlap off
    38.1 / both off 38.6 → ~0.7 ms each, low return;
  - IQ3_XXS models in `S:\qwen4` inspected (`tools/ref/scan_gguf.py`): qwen35moe
    753 tensors with 8 quant types, ernie4_5-moe 10 types, Qwen4 split IQ3_XXS +
    IQ3_S; block 98 B/256 confirmed → out of scope, see §2.19.
- **Round-17 checks**:
  - protect sweep (p8 64-gen, 8 fresh runs 2–37 + 0 + default) vs old
    `protect_n = slots`: **4–8** optimum; default `max(2, slots/8)` = 4;
    p8 64-gen 50.8 → **44.6–44.8 ms/tok (22.3–22.4 t/s)**, upload 16 312 → 13 664
    MB (−16 %); p2 64-gen 56.2–57.1 → **46.5 ms/tok (21.5 t/s)**, upload 17 456 →
    13 276 MB (−24 %), hit 73.5 → 76.9 %;
  - short-gen unchanged: p8 8-gen 37.6 ms/26.6 t/s, prefill 1515–1517 ms; p16
    4-gen 39.5–39.6 ms/25.2–25.3 t/s, prefill 2134–2136 ms; p2/p4 bench runs=2
    overall gen **23.92 → 24.85 t/s**, p2 gen 22.78/24.81, p4 26.22/25.89; hit
    81.9 %, uploaded 20 480.6 MB (was 20 684.7);
  - prompt B: prefill 650 → 699 ms tradeoff, 32-gen 1494.7 → **1382.3 ms
    (23.1 t/s, 43.2 ms)**, net 2137 → 2082 ms; ids identical;
  - 128K q4 protect 37/4/2/0: 73.5/74.2/73.6/73.1 ms/tok (16-gen) — no gain;
    prompt 1094 ms (50.3 t/s); dense ids same (18.5 ms / 4.4 ms);
  - down2r A/B at protect=4 (p8 64-gen): 45.4 → 44.7 ms (~1.5 %); p16 4-gen /
    p8 8-gen neutral; kept on; ids identical;
  - llama `-n 64` eager same window: p2 3988.88 ms/63 = 63.32 ms/tok (15.79
    t/s); p8 4005.84/63 = 63.58 ms/tok (15.73 t/s) → our 64-gen **1.36× / 1.42×**;
    -n 8 llama numbers (fixed ~0.4 s/run eval overhead) remain 8.91/8.98/7.97/
    7.97 t/s → our 8-gen 2.5–3.3× ratios.
- **Round-18 checks**: reversed preload ticks (p8 64-gen 44.6 → 46.1 ms, upload
  13 664 → 14 384 MB) and `INF_MOE_PRELOAD=4/8/16` (p8 prompt+gen 4484 vs
  4855/4762/4632 ms) both worse → reverted; decode breakdown via temporary
  skip toggles (removed): noFFN 32.8 ms, noQKV 28.4, noHEAD 34.2 from 37.2 ms.
- **Round-19 checks**: 4-row Q4_K GEMV A/B (`INF_GEMV_R4=0/1`): p8-64 44.1 →
  43.7 ms, prompt B 42.7 → 42.0 ms, p16 39.2 → 38.8 ms, p8-8 37.0 → 36.8 ms;
  ids + warm bytes identical; dense neutral. Kept on.
- **Round-20 checks**: word-load + scale-word kernels (bitwise identical; ids
  and warm stats exact on p8 8-gen 52.8 %/6575 MB, p16 45.6 %/6610 MB, bench
  p2/p4 82.8 %/19 807.5 MB with 37 slots): p16 prefill **2122 → 1841 ms
  (−13.2 %)**, p8 **1510 → 1375 ms (−8.9 %)**, p4 **1114 → 1022 ms**, p2
  **900 → 850/755 ms**; p8 8-gen decode 37.0 → 35.9–36.0 ms; prompt B prefill
  699 → 676.5 ms, 32-gen 43.2 → 41.6 ms (24.0 t/s); dense ids unchanged; llama
  eager same window 31.90/54.73/97.80/171.16 prefill, decode 9.42/9.31/9.25/8.89
  → our prefill **2.03–2.28× / 1.95× / 1.61× / 1.37×**, decode **2.5–3.1×**.
- **Round-21 checks**: 8-token fallback word-load kernels: p2 prefill 850/755 →
  **831.0/717.6 ms (66.2/76.6 t/s)**; p4 1022/1020 → **993.1/995.5 ms (109.6–
  109.8 t/s)**; p8 1375 → **1363.6 ms (159.1)**; p16 1841 → **1831.5 ms (236.4)**;
  overall bench prefill **89.9 → 92.7 t/s**, gen 26.31 t/s; ids identical (p8/p16/
  prompt B/dense); warm stats shift 0.01–0.05 % (p8 45400→45395 hits, 6574.8→
  6570.9 MB; p16 76338→76373, 6609.9→6628.8; bench 82.8 %, 19 807.5→19 807.8 MB)
  — compiler FMA contraction in reordered loop (FP-equivalent, documented).
- **Round-22 checks** (IQ3_XXS family; see §2.26 for format details and full
  tables): tables match `ggml-common.h` (2848 words); 0.6B Qwen3 IQ3_XXS ids
  exact vs llama with `--kv f16` (`[304, 279, 1852, 438, …]` 32-gen); isolated
  Q5_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S override models exact; 30B-A3B IQ3_XXS ids
  exact on `"The capital of France is"` and p2/p4/p8/p16 (`[576, 3974, 13876,
  38835, 34208, 916, 279, 15678]`); 64-gen prefixes exact. Speed: 0.6B 5.6×
  prefill / 1.17× decode; 30B p2–p16 prefill 2.82–4.56×, decode 5.2–5.8×,
  64-gen 30.3–32.2 t/s vs llama 8.59–8.61. Q8 KV legitimately changes tokens
  on noisy IQ models (both engines); q8 parity is not claimed for IQ3_XXS.

- **Round-23 checks** (IQ prefill/profile + ERNIE-4.5-MoE / IQ4_XS / IQ4_NL /
  SPM): tables IQ4_XS 136 B/256 and IQ4_NL 18 B/32 match `ggml-common.h`
  (table region 2852 words). IQ prefill/profile: 30B IQ3_XXS greedy ids exact
  for `"The capital of France is"` and p2/p4/p8/p16 (`[576, 3974, 13876,
  38835, 34208, 916, 279, 15678]`); 64-gen prefixes unchanged; profile does not
  change ids. 0.6B IQ3_XXS 32-gen ids unchanged. ERNIE: tokenizer exact;
  deterministic greedy token-id matches vs llama on `"The first president of
  the United States was"`, `"1, 2, 3, 4, 5, 6,"`, `"def add(a, b): return a + b;
  print(add(2, 3)) #"` on both token and grouped prefill paths. ERNIE layer-1
  CPU reference: IQ3_S gate/up matches (max diff 2.3e-5). SPM unit test
  (`spm_merge_and_byte_fallback`) added; `cargo test --workspace` passes.
  `inf calibrate` works for both 30B IQ3_XXS and ERNIE.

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

## 4. Analysis / remaining bottlenecks

Round-21 final state (GPU idle, upload 6.93 GB/s; cache default 5632 → 36–37
slots/layer; hot-protect 4; down2r on; 4-row GEMV; word-load prefill GEMMs):
8-gen runs prefill **66.2–76.6 / 109.6–109.8 / 159.1 / 236.4 tok/s** and decode
**24.0–26.1 / 27.5–28.0 / 27.9 / 26.3 tok/s (35.9–41.6 ms/tok)**; 64-gen decode
**22.3 t/s (44.8 ms) at p2**, **23.4 t/s (42.8 ms) at p8** (miss-upload bound).
Prefill is **1.38–2.40× eager `-lm none` llama** (2.08–2.40× p2, 2.00–2.01× p4,
1.63× p8, 1.38× p16); decode is **2.5–3.1×** at equal `-n 8` and **~1.4–1.5×**
at equal `-n 64` (round-17 llama baseline). Cold matrix 108/216/432/864:
98.4 / 154.4 / 232.3 / 256.3 t/s prefill, 25.8–28.2 t/s decode. Prefill balance:

| chunk | total | attention+router (not overlapped) | FFN/DMA pipeline | DMA / compute balance |
|---|---:|---:|---:|---|
| m=55 (p2) | 718–831 ms | ~95 ms | ~0.62–0.73 s | DMA-bound |
| m=109 (p4) | 994–996 ms | ~155 ms | ~0.84 s | DMA-bound |
| m=217 (p8) | 1364 ms | ~275 ms | ~1.09 s | DMA ≈ FFN compute |
| m=433 (p16, one chunk) | 1832 ms | ~0.56 s (qkv ~250, attn ~97, o+add ~190, rope/norm) | ~1.27 s | **FFN compute ≈1.0–1.15 s ≈ DMA ≈0.95 s** |

(Round-5 state: p2 946–1018 [attn 113 + pipeline 0.83–0.90, DMA 0.77]; p4 1262–1268
[194 + 1.06, 0.94]; p8 1835–1839 [403 + 1.43, 1.04]. Round-4 serialized split:
p2 113/1075 [DMA 766, compute 309]; p4 194/1390 [943, 447]; p8 403/1757 [1037, 720].)

- **Short/medium cold prefill is still upload-bandwidth-bound** (p8: ~0.93–1.0 s
  DMA hidden under ~1.24 s pipeline; p4 ~0.8 s; p2 ~0.7 s). Round 15's cache
  default 5632 MiB lifted the cache to 36–37 slots/layer (was 31–32), cutting
  bytes: p8 7335 → 6569 MB (29.3 MB/tok), p16 7220 → 6610 MB (15.2 MB/tok),
  p4 6830 → 6047 MB, p2 751/664 → 678/569 MB/tok; hit 48.1 → 52.8 % (p8), 41.4 →
  45.6 % (p16), 78.4/81.2 → 83.5/85.7 % (p4), 63.2/79.6 → 67.1/83.9 % (p2).
  **Long chunks flip the balance:** at 433 tokens the grouped FFN compute
  (~1.4–1.5 s; 2-token broadcast, 1 X-LDS/FMA) exceeds DMA (~1.1 s) and the
  attention+router tail grows to ~0.9 s (attention kernel O(m²): ~271 ms vs 68 ms
  at p8), so p16 is compute/attention-bound — and is where llama.cpp matches us.
- **Long-chunk FFN compute: round-11 16-token tile works** (16 tokens × 32
  outputs, 128 threads, 4 tokens/thread, 16 KB X LDS; 8 FMA per qb byte with 2
  dequant values → halves W/dequant work per FMA vs the 8-token tile; bitwise
  same per-token order). Threshold 12 wins: p16 2653 → **2507 ms** (−5.5 %), p8
  1736 → **1690 ms** (−2.7 %), p4 ~1219 → ~1202–1214, p2 unchanged; decode and
  warm-cache stats identical. The earlier **grouped 2×2** (round 7) was 9–17 %
  slower on p4/p8/p16 despite halving X-LDS/FMA — likely VGPR/occupancy loss with
  16 accumulators or reduced WG count; reverted. Coalesced-lane gate_up was
  neutral (L1 already absorbs the word pattern). Attention+router is now ~0.8 s
  at p16 (≈32 % of prefill: norm+qkv 296, attn_prefill 242, o+add 224 ms) and is
  the next long-chunk target: **round-12 GQA-shared attention** (one WG per
  token/kv-head/4 q-heads, K/V loaded+unpacked once per kv head per pos, q
  hoisted) cut attn_prefill 242 → **~97 ms** at p16 (39 GB → ~9.8 GB KV traffic)
  and 66 → ~40 ms at p8; p16 prefill 2507 → **2337–2343 ms (185 t/s)**. Remaining
  attention cost is now the projections (norm+qkv 296, o+add 224 ms) — next:
  qkv/o fusion or wider GEMM tiles, GQA-8 / 2-token attention WG, q4/f16 GQA
  variants, a 4-row FFN tail for small groups; chunk sweep 384/512/640.
  **Round-13 16×64 Q4_K projection tile** (4 tokens × 2 rows/thread, W byte
  0.125/FMA and dequant 0.25/FMA; bitwise identical) cut the projection stages
  ~15–20 % (norm+qkv ~296 → ~250, o+add ~224 → ~190 ms estimated from the
  −111 ms p16 total): p16 prefill 2337 → **2229 ms (194 t/s, 1.17× eager
  llama)**, p8 1641–1684 → **1593–1595 ms (136 t/s)**. A matching 16×64 Q6_K
  projection tile (v, dense lm_head? lm_head is GEMV) is the next easy
  extension for Q6_K weights.
  **Round-15 cache default 5632 MiB** (36–37 slots/layer, auto-fit; 6144 same 37)
  is the largest single decode lever since round 9: p8 42.8 → **38.0 ms (26.2
  t/s)**, p16 44.6 → **40.1 ms (25.0 t/s)**, p4 43.8 → **38.6–39.6 ms (25.3–25.9
  t/s)**, p2 49.5 → **43.7–45.3 ms (22.1–22.9 t/s)**; prefill also −3–8 %
  (p2 940→899/807, p4 1169→1115, p8 1577→1514, p16 2178→2132 ms). Q6 16×64
  grouped tile was 3.5–5 % slower (32 acc) → opt-in only. 128K q4 auto-fits to
  18 slots (16.6–21.1 t/s decode across windows). Next: `inf bench` matrix
  (synthetic length/depth + medians), residual decode sync/AOT, then IQ3_XXS.
  **Round-14 16×64 Q4_K grouped FFN tile** (4 tokens × 2 rows/thread; same
  W/dequant per FMA as 16t, 0.5 X-LDS/FMA vs 1.0; bitwise identical) cut p16
  prefill 2227 → **2178 ms (198.8 t/s, 1.20× eager llama)** and p8 1592 →
  **1577 ms (137.6, 1.45×)**; p2/p4 unchanged. Next FFN variants: q6 down
  (4-stream) lower-accumulator split or 8 tokens/thread for q4 gate/up with
  2×K staging; q6 16×64 projection tile; then decode double-buffer sync and the
  bench matrix before IQ3_XXS.
- **Decode is now 42.8–49.4 ms/tok (20.3–23.4 t/s)** after rounds 7–10:
  attention+router ≈ 6–8 ms real (qkv 2.5, o+add 1.9, norms/router ≈1.5,
  rope+attn ≈0.5; was ~22 ms), FFN+copies 33–51 ms serialized in prof mode.
  Round 8's q6_k word-load reuse cut lm_head/down/v weight loads to 15 word
  loads/block: p8 64.3 → 62.4 ms. **Round 9's value-based resident set** (§2.12)
  was the big step: p8 62.4 → 44.0 ms, p2 64.9 → 50.4, p4 72.7 → 44.0, p16 68.0 →
  45.6; bytes p8 8301 → 7339 MB, p2 843 → 751 cold / 669 warm MB/tok. Round 10's
  coherent poll (§2.13) adds ~1–2 % (p8 43.4 → 42.8, prompt B 52.2 → 51.2 ms).
  Remaining decode cost: FFN+attention compute, sync (fence wake ~5.0 ms/tok
  before polling; poll ~3.45 ms/tok floor; the residual fence wait after marker
  can be removed with double-buffered E1 commands), residual missed DMA, GQA reads.
- **Warm repeated runs** (bench `--runs 2`): run 1 decode matches/beats run 0 (p2
  20.26 vs 20.47 t/s; p4 23.38 vs 22.83), run 1 prefill faster (p2 881 vs 957 ms);
  warm-cache regression fixed in round 9. Bytes p2 751 cold / 669 warm MB/tok.
- Dense 0.6B: prefill **~1050–1060 tok/s** on p2 (prompt 19.5–22.2 ms; run
  variance), decode **228 t/s (4.4 ms/tok)** vs 107 before round 7; ids unchanged.
- Prompt B (13 tokens, token path): prefill 718 ms (18.1 t/s); 32-gen decode
  **19.5 t/s (51.2 ms/tok)**; token path uses polling too.
- Prefill trade for round 9: essentially neutral (p2 975 → 957, p8 1756 → 1736,
  p16 2718 → 2653 ms); p4 +2.6 % (1187 → 1219 ms) from smaller pool batches
  (pool min 8 → 4 slots/half). Could tune `need_pool` per prompt length/chunk.
- Measurement: GW2 closed before round 10; upload unchanged at 6.93 GB/s. Mmap
  vs `-lm none` baseline caveat documented in §3.1.

- **IQ3_XXS-family models (round 22):** IQ3_XXS/IQ3_S/IQ2_S + Q5_K/Q8_0 are
  supported across dense and MoE. 0.6B IQ3_XXS (3.665 BPW) matches llama with
  `--kv f16`; 30B-A3B IQ3_XXS (bartowski 11.65 GB) matches greedy ids on all
  tested prompts; decode is **30–36 t/s** (8/64-gen) due to 1.79 MB expert
  slots (46/layer auto-fit, 2208 slots) — faster than our Q4_K_M long-gen
  (22–23 t/s) and 3.5–5.8× llama in the same window (llama 12 GB > 8 GB VRAM
  with `-ngl 99` partly on CPU). Prefill is currently **slower than Q4_K_M**
  (p2 1248 vs ~850 ms; p16 3423 vs 1832 ms) because the new IQ/Q5_K/Q8_0
  GEMM/GEMV kernels are byte-load, 16×32 tiles without word-load/n64
  optimizations; cold hit rates are low without a calibrated profile.

Round-23 state (GPU window ~1.3× slower than round 21; 30B IQ3_XXS with profile):
prefill is **faster than Q4_K_M in the same window** (p2 802 vs 952 ms, p8
1382 vs 1364 ms; p16 2106 ms at 205.6 t/s vs Q4_K_M ~1841–2178 ms) after n64
word-load IQ GEMMs + calibration. Decode remains expert-miss-bandwidth-bound:
p2/p8 64-gen 26.7/28.0 t/s (37.5/35.7 ms, hit 80.7/64.1 %, upload 57/24 MB/tok)
vs Q4_K_M 16.9 t/s (59.3 ms) in the same window; 30B IQ slots are 5.47 MB vs
~3 MB for Q4_K_M, 16–19 slots/layer. ERNIE-4.5-MoE: expert slots 5.47 MB,
28 MoE layers, top-6/64; hit 79.8 % with 41 slots/layer (ctx 4096 + 6144 MiB
cache) and profile; decode 53.5 ms/tok is dominated by ~20 % misses
(~0.2×168×5.47 MB ≈ 184 MB/tok ≈ 27 ms) plus ~25 ms compute; prompt prefill
42.4 t/s scales with n64 IQ GEMMs (attention 20 heads / 4 KV). ERNIE chat
template and SPM tokenizer behave as llama. Remaining gaps: expert cache
capacity / next-layer prefetch for decode, `qwen35moe` + Qwen4 split shards,
other IQ recipes, profile calibration for new models.

## 5. Next (optimization pass, in order)

**Rounds 17–21 closed the Q4_K/Q6_K kernel-optimization pass; round 22 added the
IQ3_XXS family (feature).** Round 17 fixed decode hot-protection; round 18 was
negative/breakdown work; round 19 added 4-row Q4_K GEMV; round 20 converted
prefill Q4_K/Q6_K GEMMs from byte loads to word loads + 3-word scales; round 21
did the same for the 8-token grouped fallbacks. Final Q4_K/Q6_K state (idle
GPU): 8-gen prefill **66.2–76.6 / 109.6–109.8 / 159.1 / 236.4 t/s** on
p2/p4/p8/p16 (**1.38–2.40×** eager llama), cold matrix 98.4 / 154.4 / 232.3 /
256.3 t/s at 108/216/432/864 tokens (1.38–1.80×); decode 8-gen **24.0–26.1 /
27.5–28.0 / 27.9 / 26.3 t/s (35.9–41.6 ms)**, 64-gen **22.3 / 23.4 t/s (44.8 /
42.8 ms)** on p2/p8. Decode's long-gen limit is expert-miss upload over PCIe
(~6.9 GB/s); prefill's long-chunk limit is FFN compute + attention (~1.0–1.15 s
FFN) ≈ DMA. Round-21 gains were small (+2–5 % p2/p4 prefill, <1 % p8/p16) →
**optimization pass complete**; round 22 shifted focus to IQ3_XXS support.

Remaining work (future rounds):

1. **IQ-family performance / remaining formats**: round 23 added the n64
   word-load IQ GEMMs, Q5_K/Q8_0 n64 and a calibrated IQ3_XXS profile (30B IQ
   prefill now at/above Q4_K_M in the same window). Still open: `gemv_iq`/
   `gemv_q5k` 2/4-row decode (expert misses remain the decode floor),
   `IQ2_XXS`/`IQ1_S`/`Q3_K`/`IQ3_M` if needed, and profile calibration for new
   models.
2. **Architecture support for the remaining local `S:\qwen4` models**:
   `qwen35moe` (Cyber-Tiel: 41 layers, 30 SSM + 11 attention, 256 experts,
   shared expert + MTP), `qwen4` split shards and Muse-Glimmer are still not
   implemented (at round 23; Muse-Glimmer text decoder was added in round 70,
   vision/DFlash2 open) (`ernie4_5-moe` is done in round 23). Requires new architecture
   loaders/forward paths; split-GGUF (multi-shard) reading also still needed.
3. **Decode**: `gemv_q6_k` scale words + multi-row/2-row lm_head (head ≈3 ms/tok),
   value/rank-aware eviction in the dynamic pool, next-layer miss prefetch
   during compute, `INF_MOE_PRELOAD` tuning; PCIe ~6.9 GB/s is the hard floor.
4. **Attention/FFN tails**: GQA-8 or 2-token attention WGs (attn ~97 ms at
   p16), 8 tokens/thread Q4_K gate/up with 2×K staging, qkv/o fusion,
   speculative n-gram, q4/f16 GQA versions, long-context KV policy.
5. **q4-quality work** (KIVI/per-channel + seal3/seal2) and `inf bench`
   synthetic prompt-length/depth matrix + medians.

<details><summary>Earlier round-15 ordered list</summary>

Round-15 position: decode is **22.1–26.3 t/s (38–45 ms/tok)** at 36–37 slots;
prefill **61–68 / 97 / 143 / 203 t/s** (1.93–2.15× / 1.77× / 1.50× / 1.22× eager
llama). Remaining near-term: `inf bench` matrix (synthetic prompt length/depth,
medians), decode post-marker fence double-buffer + residual misses at cold
cache, cache prefetch/eviction tuning, IQ3_XXS feature round, then q4-quality
work.

1. **Long-chunk / long-prompt prefill compute** (round 14: 1.20× eager llama at
   p16, 1.45× at p8; projections ~0.56 s, FFN ~1.30–1.42 s):
   **16×64 Q6_K grouped down tile** (4 streams; e.g. 2 tokens × 2 rows × 4
   streams = 16 acc, or split stream pairs), **16×64 Q6_K projection tile**
   (v/dense), 8 tokens/thread q4 gate/up with 2×K staging, 4-row tail for small
   groups, int8-dot4 if unpack amortizes), GQA-8 / 2-token attention WG,
   q4/f16 GQA attention variants, qkv/o fusion, chunk sweep 384/512/640.
2. **Decode** (42.8–49.4 ms/tok; compute + sync + residual DMA):
   - double-buffer E1/attn command flow to avoid the post-marker fence wait
     (~1–1.5 ms/tok more), fuse norms/scales, GQA KV sharing at depth;
   - speculative n-gram prompt lookup (amortizes expert DMA over draft tokens;
     rollback safe, §2.3; verification reuses grouped prefill): greedy-only first,
     reported separately (Gufo rule); note grouped verify padding to 8 tokens per
     group limits benefit unless accepted drafts are long — measure;
   - residual cold-cache/hit prefetch; larger cache when idle; smaller items: q6_k
     word loads in Q6_K gate/up kernels (other quants), coalesced-lane GEMV test.
3. **Cold bytes / cache retention** (prefill floor at short/medium prompts):
   - default 4608 MiB → 31–32 slots/layer; idle test `--expert-cache-mib 5120`
     (33–34 slots) and retune `need_pool`; confidence-gated next-chunk/layer
     prefetch; 128K q4 tight-slot behaviour (16 slots: ~21 t/s decode, 48.8 t/s
     prefill).
4. **`inf bench` upgrades**: synthetic prompt lengths (`--n-prompt`), depth
   (`--n-depth`), medians; **always report eager `-lm none` llama baseline** plus
   mmap one-shot numbers separately; measure `llama-bench`-style steady state if
   available in b13413.
5. **Expert cache tuning**: calibrate/preload on tighter caches (128K/8–16 slots,
   small `--expert-cache-mib`); prefetch policy; online adaptation; CPU cold-expert
   experiment if hit rate stays low.
6. **Future feature round: IQ3_XXS support** (user request; handy for big 35B-class
   models such as Qwen4-35B-A3B where llama.cpp/tandem run IQ3_XXS). Needs the
   GGUF IQ3_XXS block decode tables (`iq3xxs_grid`/`ksigns_iq3xxs`, 256-entry grid
   + sign masks), loader/type support, f32 dequant, and kernels across dense
   GEMV/GEMM, MoE grouped prefill, decode GEMV/add/gate-up/down, embeddings and
   lm_head. Expected: fewer bytes (3.06 bpw vs Q4_K 4.5) → helps upload/stream-
   bound prefill/decode, but lookup-table dequant adds ALU per weight and may
   slow compute-bound prefill (433-token / long prompts) — implement and measure
   both regimes; also 256-expert routing/groups exist generically but need
   verification. Also consider CPU/RAM tradeoffs (34.7 GiB model on 8 GiB VRAM).
7. Then: q4 KIVI/seal quality, server cancellation/keep-alive, multi-slot prefix
   cache, MTP/draft-model speculation, long-position 128K timing/YaRN parity,
   q4 calibration prefetch/online adaptation.

</details>

## 6. Files changed

- `shaders/`: new `gemm_f32.comp`, `moe_group_gemm_q4k.comp`,
  `moe_group_gemm_q6k.comp` (round 4: 8×32 2-token broadcast, 128 threads, 8 KB
  X LDS; round 3's LDS-dequant variant kept in `tools/ref/lds_group_*`; original
  broadcast in `tools/ref/old_group_*`), `gather_rows.comp`, `moe_group_accum.comp`;
  `qk_norm_rope.comp` token dimension; **round 3:** `gemm_q4_k.comp`,
  `gemm_q6_k.comp` (transposed X LDS tile + 128-thread 2-token compute);
  **round 6:** both dense GEMMs are 16 tokens × 32 outputs with 2 tokens × 2
  outputs/thread (previous 16×16 kernels backed up as
  `tools/ref/r5_gemm_q4_k.comp` / `r5_gemm_q6_k.comp`); **round 7:** decode
  kernels `gemv_q4_k.comp`, `gemv_add_q4k.comp`, `gemv_q6_k.comp`,
  `moe_gate_up_silu_q4k.comp`, `moe_down_accum_q6k.comp` use word-load reuse and; **round 17:** `moe_down_accum_q6k_2r.comp` (2 rows/WG Q6_K down) added, `moe_group_gemm_q6k_n64.comp` opt-in
  vec4 x/h loads (originals in `tools/ref/r6_gate_up_q4k.comp`,
  `r6_down_q6k.comp`; intermediate `r7_gate_up_q4k_word.comp`; reverted
  experiments `r6_group_q4k/q6k.comp`, `r7_gate_up_q4k_coalesced.comp`);
  **round 8:** `gemv_q6_k.comp` and `moe_down_accum_q6k.comp` use 5-word qs
  windows + `pack4` (15 word loads vs 48 byte loads per block); previous
  versions in `tools/ref/r7_gemv_q6_k.comp`, `r7_down_q6k.comp`; **round 10**
  reuses the existing `write_value.comp` (16-byte push `u32`) as the router
  readback marker; **round 11** adds `moe_group_gemm_q4k_16t.comp`,
  `moe_group_gemm_q6k_16t.comp` (16 tokens × 32 outputs, 128 threads, 4
  tokens/thread, 16 KB X LDS, 4-token broadcast; same per-token FMA order);
  **round 12:** `attn_prefill_gqa_q8.comp` (one WG per token/kv-head/4 q-heads,
  K/V shared across 4 heads, q hoisted; head_dim=128); **round 13:**
  `gemm_q4_k_n64.comp` (16 tokens × 64 outputs, 4 tokens × 2 rows/thread);
  **round 14:** `moe_group_gemm_q4k_n64.comp` (grouped 16×64 Q4_K tile).
- `crates/inf-kernels/src/lib.rs`: new kernel handles (`moe_group_gemm_q4k_16t`,
  `moe_group_gemm_q6k_16t`, `attn_prefill_gqa_q8`, `gemm_q4k_n64`,
  `moe_group_gemm_q4k_n64`).
- `crates/inf-vulkan/src/lib.rs`: **round 5:** `submit_timeline(queue, cmd, wait,
  signal, fence)` (timeline-semaphore wait/signal + optional fence) and
  `wait_fence`; **round 10:** `wait_marker(marker: *const u32, seq)` (volatile
  spin, 2 s fallback timeout) and `submit_poll_wait(queue, cmd, fence, marker,
  seq)` (submit → spin marker → wait+reset fence).
- `crates/inf-engine/src/moe.rs`: `MoeOpts.chunk`; batch scratch buffers/sets;
  `append_group_pre_attn`, `prefill_grouped_chunk`, `slot_offsets`,
  `resolve_group_slot`, `barrier_compute_to_transfer`, `preload_hot`,
  `hot_order`; `prefill` dispatch (`INF_MOE_PREFILL=token|group`); **round 3:**
  `prof_split`/`prof_stage_ns` env-gated stage profiler (`INF_MOE_PROF`,
  `INF_MOE_PROF_ATTN`); **round 5:** transfer cmd pool + `ov_t_cmds`/`ov_c_cmds`,
  `tl_t`/`tl_c` timeline semaphores + counters, `prefill_grouped_chunk_overlap`,
  `overlap_batch_copies`, `encode_expert_group`, `encode_last_head`,
  `apply_copies_transfer`; default-on overlap with `INF_MOE_OVERLAP=0` fallback;
  cached-first processing order; decode profiling (`INF_MOE_PROF_DECODE`,
  `INF_MOE_PROF_ATTN` splits decode stages too); **round 6:** `append_ffn` takes an
  expert slice (`n_use = slots.len()`), `filter_copies_for_slots`, decode overlap
  in `decode_token_inner` (T0/T1 + E0/E1, `INF_MOE_DECODE_OV=0` fallback), removed
  the 4 GiB total slot-offset cap (layer-group buffers ≤1.75 GiB already),
  `MoeOpts.expert_cache_mib` default 4608; **round 9:** value-based final
  resident set in the `prefill_grouped_chunk_overlap` planner — candidate
  scores (`count*4 + hit*4 + hot_rank<per`), wanted set top-`per`, kept-slot
  masks, reusable pool with `need_pool = min(per, 8)` split into ping-pong
  halves, cold-miss cycles then wanted-miss fill batches, kept-expert recency
  touch; **round 10:** device-coherent router polling fields (`poll_on`,
  `poll_seq`, `poll_marker`/`poll_marker_ptr`, `poll_router_host`/
  `poll_router_host_ptr`, `poll_kernel`, `poll_set`), allocation with
  `DEVICE_COHERENT_AMD` + `INF_MOE_POLL=0` fallback and stderr readback mode,
  marker + barriers at the end of `append_pre_attn`, `read_router` from the poll
  buffer, polling in `decode_token_inner` (layer 0, overlap E1 next-router,
  non-overlap branch) while profilers keep the fence path; **round 11:**
  `group16_min` / `group16_q6` / `group16_q6_min` (`INF_MOE_GROUP16_MIN` default
  12, `INF_MOE_GROUP16_Q6K` default on, `INF_MOE_GROUP16_Q6_MIN` defaults to
  group16_min), per-projection tile choice + `gy_gu`/`gy_dn` grids in both
  `encode_expert_group` and the overlap loop; **round 12:** `attn_gqa` field
  (`INF_MOE_ATTN_GQA=0` disables) and grouped-prefill dispatch to
  `attn_prefill_gqa_q8` with grid `[n_kv_heads * ceil(ratio/4), m]` when q8 KV
  and head_dim=128. New env `INF_MOE_POLL=0`, `INF_MOE_GROUP16_*`,
  `INF_MOE_ATTN_GQA` overrides.
- `crates/inf-engine/src/runner.rs`: `preload_profile`, `pos`/`set_pos`.
- `crates/inf-serve/src/session.rs`: `ModelConfigOpts.moe_chunk`; hot preload at
  open; log line; **round 2:** `kv_tokens` prefix cache, `common_prefix_len`,
  resume in `generate`, `GenResult.cached_tokens`/`prefill_tokens`, `reset` clears
  the prefix cache, `cached_prefix_len` diagnostic.
- `crates/inf-engine/src/lib.rs`: dense `Engine::pos`/`set_pos`; **round 13:**
  `dispatch_gemm` selects `gemm_q4k_n64` for Q4_K with `INF_GEMM64` default on
  (tile N 64 vs `GEMM_TILE_N` 32; `INF_GEMM64=0` falls back); **round 6:**
  `dispatch_gemm` grid `GEMM_TILE_N=32` outputs / `GEMM_TILE_M=16` tokens.
- `crates/inf-cli/src/main.rs`, `crates/inf-serve/src/session.rs`: **round 6:**
  defaults `--moe-chunk 512`, `--expert-cache-mib 4608`; help text updated;
  **round 15:** `--expert-cache-mib` default 5632 (also `MoeOpts::default` in
  moe.rs and the help/usage text); `moe_group_gemm_q6k_n64` opt-in via
  `INF_MOE_GROUP_Q6_N64=1` (default off, negative experiment).
- `crates/inf-serve/src/server.rs`: `prompt_tokens_details.cached_tokens` in usage;
  `[serve]` log lines report cached/new prompt tokens.
- `crates/inf-cli/src/main.rs`: `--moe-chunk` (round-1 default 256; round-6 default 512), help; `(X cached, Y
  new)` logs; bench/calibrate reset the prefix cache between runs; bench JSON
  `cached_tokens`/`prefill_tokens`.
- `docs/`: this file, `M6_VALIDATION.txt`, `PRIOR_ART.md` §2.10, README,
  ARCHITECTURE, REQUIREMENTS, IMPLEMENTATION_PLAN, M4_RESULTS/M5_RESULTS notes,
  NOTICE/THIRD_PARTY_LICENSES (Gufo attribution).

- **Round 22 (IQ3_XXS family):** `crates/inf-gguf/src/iq_tables.rs` (new,
  generated verbatim from llama.cpp `ggml-common.h`: `KSIGNS_IQ2XS[128]`,
  `IQ3XXS_GRID[256]`, `IQ3S_GRID[512]`, `IQ2S_GRID[1024]`, `table_words()` =
  2848 words); `crates/inf-gguf/src/lib.rs` (`dequant_iq2_s`,
  `dequant_iq3_xxs`, `dequant_iq3_s`, block layouts 82/98/110, fixed Q5_K CPU
  `qh[l]` indexing, trailing unit dims trimmed in GGUF tensor shapes);
  `shaders/`: new `dequant_row_q5k.comp`, `dequant_row_iq.comp`,
  `gemv_q5k.comp`, `gemv_iq.comp`, `gemv_q8_0.comp`, `gemm_iq.comp`,
  `gemm_q5k.comp`, `gemm_q8_0.comp`, `moe_gate_up_silu_iq.comp`,
  `moe_down_accum_iq.comp`; `crates/inf-kernels/src/lib.rs` (kernels
  `gemv_q5k`, `gemv_iq`, `gemv_q8k0`, `deq_q5k`, `deq_iq`, `gemm_iq`,
  `gemm_q5k`, `gemm_q8k0`, `moe_gate_up_iq`, `moe_down_iq`; push sizes 16/20/24/
  76/80); `crates/inf-engine/src/lib.rs` (weights buffer gains appended tables +
  `tab_word`, table `gemm_iq`/`gemv_iq`/`q5k`/`q8_0` dispatch, Q8_0/Q5_K/IQ
  types accepted, `dispatch_deq_row`); `crates/inf-engine/src/moe.rs` (tables
  appended to resident + every slot buffer, `res_tab_word`/`slot_tab_word`,
  MoE dense q/k/v/o + embed + head routing, non-Q4_K o via separate GEMV+add
  sets `set_o_iq`/`set_add_o_iq`, IQ3_XXS/IQ3_S experts in `append_ffn` and
  grouped prefill via reused `gemm_iq`, Q8_0/Q5_K/IQ accepted).
  Test artifacts: `models\Qwen3-0.6B-IQ3_XXS.gguf` (local requant with
  `tools\ref\im06.gguf`), isolated `models\test_{q5k,q5km,iq2s,iq3x_v,iq3x_ffn,
  iq3s_o,q8k,q5ko}.gguf`, `models\Qwen3-30B-A3B-IQ3_XXS.gguf` (bartowski
  prebuilt); helper scripts `tools\ref\gen_iq_tables.py`, `scan_iq3.py`,
  `scan_im.py`, `gen_im30.py`; raw logs `tools\ref\iq3_*`, `t_*`.

- **Round 23 (IQ prefill/profile + ERNIE-4.5-MoE / IQ4_XS / IQ4_NL / SPM):**
  shaders `gemm_iq_n64`, `gemm_iq3x_n64`, `gemm_iq3s_n64`, `gemm_iq2s_n64`,
  `gemm_q5k_n64`, `gemm_q8_0_n64`, `gemm_iq4xs_n64`, `gemm_iq4nl_n64`,
  `rope_norm`; `crates/inf-kernels/src/lib.rs`; `crates/inf-engine/src/lib.rs`
  (`iq_ty_code`, dispatch, n64/IQ toggles), `crates/inf-engine/src/moe.rs`
  (ERNIE arch, dense layer 0, shared expert, router bias, NORM RoPE, IQ4_XS/
  IQ4_NL/IQ3_S experts, `decode_token_ernie`, `prefill_grouped_chunk_ernie`,
  sequential grouped IQ support); `crates/inf-model/src/lib.rs`; `inf-gguf`
  (IQ4_XS/IQ4_NL layouts + `KVALUES_IQ4NL`); `crates/inf-tokenizer/src/lib.rs`
  + new `spm.rs` (SentencePiece, template startswith/endswith); helper scripts
  `tools/ref/gen_iq_n64.py`, `scan_ernie.py`, `ernie_ref_layer1.py`,
  `ernie_tok5.py`; artifacts `models/Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json`,
  `tools/ref/ernie.profile.json`, `tools/ref/ernie_*`, `tools/ref/iq3_*`.
