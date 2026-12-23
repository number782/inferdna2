# Qwen4-35B-A3B (`qwen4exp`) — mHC + Gated DeltaNet / QSA hybrid MoE

Current-state reference for the `qwen4exp` backend. Round history and raw measurements: [M6_ROUNDS.md §2.86–2.116](../HISTORY/M6_ROUNDS.md), [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md), and the round 107–112 handoffs under [tools/ref/](../../tools/ref/round111_handoff.md).

## At a glance

| | |
|---|---|
| Architecture | `qwen4exp` (`qwen4_moe_text`), "Qwen4 35B A3B GSQ-RCO": 40 main layers + 1 MTP layer (`blk.40`, unwired); hidden 2048; 16 q / 2 kv heads, head_dim 256, partial RoPE 64 dims, theta 1e7; 256 experts top-8, MoE FFN 512 + shared 512; mHC 4 streams / rank 256; PLE layer 1; GDN at 30 layers, QSA full attention every 4th layer (3,7,…,39 = 10) |
| Params / size | 35B-A3B class (256 experts, top-8, ~3 B active). 2 shards: 15.5 GB + 21.8 GB = 37.3 GB / 34.7 GiB; 912 tensors, metadata in shard 1; shard 2 is the 20.3 GiB Q8_0 `per_layer_token_embd` PLE table |
| Local model | `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (either shard path resolves the set) |
| Backend | Vulkan default: projections, MoE, head, mHC, GDN, QSA, PLE on GPU; one host wait/token at `finish_head`. f32 CPU reference via `INF_QWEN4_GPU=0` |
| Context | Default 16384; native 1,048,576; GPU QSA up to 32,768 (32k run ids exact r107; 4k long-prompt run r110); above 32,768 attention falls back to host |
| Quant / KV | Mixed IQ3_XXS recipe (13 types: IQ1_M/IQ2_XXS/XS/S/IQ3_S/XXS/IQ4_XS/Q4_K/Q5_K/Q6_K/Q8_0/BF16/F32). QSA K/V: **q8_0** default; `INF_QWEN4_QSA_KV=f16`; generic `--kv` unused here |
| Status | Validated reference path: greedy ids exact vs host fallback and llama.cpp b13413 CPU-only (8/8); 48-gen q8 32.5–33.2 ms/step, 5-token prompt ~284 ms; real GGUF chat template renders (round 114); `Q4SN` snapshot reuse live (28/28 cached on an identical 28-token real-template prompt); spec off; token-by-token prefill; no MTP |

## Architecture

- **Schedule.** 40 blocks in 4-stream mHC residuals: layers 3,7,…,39 are QSA full attention (10), the rest Gated DeltaNet (30); layer 1 is the PLE layer. Then head mHC mix and Q6_K `output.weight` (248,320 rows).
- **mHC.** 4 identical residual streams from the BF16 embedding. Attn and FFN each read them via a rank-256 mix: per-stream RMSNorm (`mhc_norm`) → down `[260,8192]` (256 rank + 4 inject rows) → `1/hc` scale → SiLU on the rank part → up `[8192,256]` → sigmoid gate → mean over streams (`mhc_mixed`). `mhc_combine` adds `2·sigmoid(inject_s)·block_out` to each stream; per-stream norms live in `hc_norm_gpu`. Head: `mhc_head_mix` (same pattern with `output_hc_norm`, no inject/combine, mean of streams).
- **GDN (30 layers).** Gated DeltaNet: 16 key / 32 value heads × 128, conv k=4, state 128, 16 groups, time-step rank 32, inner 4096; `attn_qkv_gate [12288,2048]`, `ssm_beta_alpha [64,2048]` BF16, `ssm_out [2048,4096]`. Pipeline: `q35_conv` → `q35_delta` (sigmoid beta, softplus·`ssm_a` gate, delta rule) → `q4_gnorm`/`q4_delta_gnorm` (RMSNorm + sigmoid gate) → `ssm_out`, deferred on the ring. VRAM state: conv `30×8192×3` f32 = 2.95 MiB; delta `30×32×128×128` f32 = 62.9 MiB, layout `[layer][hv][i][j]` (coalesced, r101).
- **QSA (10 layers) — history / selection.** Full attention with an indexer over pooled key history: 16 q / 2 kv heads (GQA 8), head_dim 256, scale 0.0625, partial NeoX RoPE on 64 dims, output sigmoid gate from `attn_q` (q + gate). Raw K/V per position for attention (K gets per-head RMSNorm + RoPE); separately the indexer key (`indexer.k_proj`) is pooled per 4-cell block (mean → `indexer.k_norm` → partial RoPE) and `indexer.q_proj` gives 4×128 query rows; `top_k=2048`, `kpool=4`. Dense shortcut when `n_cells ≤ 2051` (= top-512 pools + 3 tail cells = all cells); else indexer scores pools, top 512 pools in rank order, incomplete tail sentinel-padded.
- **QSA — storage / attention.** Default q8_0 at write time: 8 blocks of 32 values, each f32 scale + 32 int8 (9 words); 72 words/KV-head row, 144/cell. `INF_QWEN4_QSA_KV=f16` uses packed half2 (128/256 words); indexer pool, `qrows`, `q_n`, `gate` stay f32. `qsa_attend` = 16 WGs (one per query head), softmax then `gate·Σp·V`. `qsa_attend_gqa` (2 WGs × 8 wave32 subgroups, shared-decoded K/V, online softmax) is opt-in (`INF_QWEN4_QSA_GQA=1|auto`, auto from 512 cells) and **slower** here.
- **PLE (layer 1).** N-gram per-layer embeddings: lookup in the 20.3 GiB Q8_0 `per_layer_token_embd` table (ngram 3, 16 heads, 128-dim per-layer input, conv 4, eos 248044) → key/value projections → `mhc_norm` key/query → `ple_gate` → `ple_norm_gated` → `ple_conv_add` (288 KiB device conv history), gated into the residual. `emb`/`hid` host-visible; the rest is one deferred pipe.
- **MoE.** F32 router `ffn_gate_inp [256,2048]`. GPU-decided: `moe_select` (256-thread top-8 + softmax + exact LRU state) → `moe_cache_copy` (arena→VRAM uvec4, ~7 GB/s) → meta-driven batched GEMVs (`gemv_iq_batch`/`_extra_batch`, fused gate+up+SwiGLU over 30/40 layers, `gemv_iq_down8`, shared Q8_0 gate/up) → `moe_reduce_mix_dev`. 30 IQ layers (IQ3_S/IQ2_S/IQ3_XXS), 10 extra-IQ layers (IQ2_XXS/IQ2_XS/IQ1_M). Resident: 40 shared experts Q8_0 (128 MiB), Q6_K head (398 MiB). Misses DMA from an **11.28 GiB host arena** (`VK_EXT_external_memory_host`); MoE submits deferred on a second `moe_cmd`/`moe_fence` waited by the next pipe.
- **Cache.** Auto-fit from `VK_EXT_memory_budget`, capped <4 GiB by u32 offsets (90 slots on 8 GB; `INF_QWEN4_CACHE_SLOTS` overrides). Auto with QSA reserve: 90 slots @4k, 87 @16k, 82 @32k (q8).
- **Pipeline.** GDN/mHC, QSA, residual copies and PLE are deferred ring submits; one host wait/token at `finish_head` (combine + head mHC + lm_head). `--dump-logits` runs an extra untimed prefill before the timed generate.

## Running

```powershell
$m = 'S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
.\target\release\inferdna2.exe gguf $m      # 2 shards, 912 tensors, arch qwen4exp
.\target\release\inferdna2.exe q4   $m      # qwen4exp plan: mHC/PLE/QSA/MoE roles, quant gaps
.\target\release\inferdna2.exe tok  $m "The capital of France is"    # [760,6511,314,9338,369]
.\target\release\inferdna2.exe run  $m --prompt "The capital of France is" --raw --max-new 8 --token-ids
.\target\release\inferdna2.exe run  $m --prompt "The capital of France is" --raw --max-new 8 --dump-logits
.\target\release\inferdna2.exe bench $m --prompt "The capital of France is" --raw --max-new 8 --runs 2
.\target\release\inferdna2.exe serve $m --port 8080                 # /v1/completions, /v1/chat/completions
.\target\release\inferdna2.exe chat $m --max-new 4 --temp 0         # real GGUF template (round 114; 28-token prompt)
```

Expected raw greedy ids `[11751,13,561,6511,314,9338,369,11751]` → `" Paris. The capital of France is Paris"`. `--raw` is raw continuation; `chat` and `/v1/chat/completions` render the GGUF template (`<|im_start|>system\nReasoning effort is set to off.<|im_end|>…`, 28 tokens; `--think` sets effort `high`). Round-114 sample `run $m --prompt "The capital of France is" --max-new 8 --token-ids` → `[760,6511,314,9338,369,2972,57590,159034]` = `"The capital of France is **Paris**."`; earlier rounds used the built-in ChatML fallback because `message.get` was unsupported (generic `.get` rewrite added round 114).

- **Context / cache / history.** `--ctx` default 16384 (clamped to native); GPU QSA ≤32,768, `INF_QWEN4_HOST_QSA=1` forces host attention, >32,768/alloc failure falls back. `INF_QWEN4_CACHE_SLOTS=<n>` overrides auto slots (≤256, <4 GiB; may force host QSA if state no longer fits). `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects f16 history; `INF_QWEN4_QSA_GQA=1|auto` opts into GQA attention.
- **Fallbacks / bit-exact.** `INF_QWEN4_HOST_QSA=1` = host QSA + GPU MoE (r106 numerics); `INF_QWEN4_HOST_MOE=1` = r105 host-MoE path with **bit-exact** logits (17.591295/16.203796/16.121712); `INF_QWEN4_GPU_TRACE=1` implies it and prints MoE traces; `INF_QWEN4_GPU=0` = f32 CPU reference (not a perf path).
- **Ablations / diagnostics.** `INF_GPU_POLL=0`, `INF_QWEN4_MOE_DEFER=0`, `INF_QWEN4_NO_DOWN8=1`, `INF_QWEN4_NO_GATEUP_FUSE=1`, `INF_QWEN4_GDN_OLD=1`, `INF_QWEN4_NO_MOE_BATCH=1`, `INF_QWEN4_MOE_NODMA=1` (timing), `INF_QWEN4_DLD=k` (lossy top-k, off by default, diverges), `INF_QWEN4_PROF=1`, `INF_QWEN4_MOE_STATS=1`. Snapshots: `INF_SNAP_DEBUG=1`, `INF_SNAP_STRIDE` (16), `INF_SNAP_KEEP` (8, 1..16).
- **Not for this path.** `--spec prompt|draft|mtp` (only off/auto), `--expert-cache-mib`, `--moe-chunk`, `--chunk`, `--kv`, `--profile`/`calibrate`, `--cpu-share`, `--ngl`, image/vision; server `logprobs` unsupported.
- **Tests.** `cargo test --release --workspace` (round 117: engine 60 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4). Qwen4 ignored: `qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`, `qwen4_select_copy_bench`, `qsa_gpu_bench`, `qwen4_moe_kernels_bench`. The two oracle tests resolve the model via `INF_QWEN4_MODEL`, else the current `qwen4-35b-iq3\...` shard 1, else the old `S:\qwen4\...` path (round 115); run them explicitly when touching Qwen4 math/arena code.

## Performance

RX 6600M 8 GB (gfx1032), 16 CPU threads, 96 GB RAM, **loaded desktop**; same-window A/B, ~5 % variance; greedy.

| Measurement | q8 default | f16 (`QSA_KV=f16`) | Host-QSA |
|---|---|---|---|
| 48-gen, 5-token prompt (q8) | **32.5–33.2 ms/step**, prompt **~284 ms** | 32.8–32.9 ms/step | 34.2–34.5 ms/step |
| 2058-token prompt, ctx 4096 | prefill **57.2 s** (r117 headless; 60.5 s before), decode **35.5 ms/step** | 62.6 s, 37.4 ms/step | 127.3 s, 96.5 ms/step |
| 2058-token prompt, GQA opt-in | 64.9 s, 39.8 ms/step | — | — |

- Long context: GPU decode **2.7×** host (35.5 vs 96.5 ms/step), prefill **2.1×** (57.2 vs 127.3 s; round 117). GQA-shared is slower (2 WGs on 2 CUs, 2 barriers/cell; 16-WG K/V traffic is L1/L2/Infinity-cache-served), so default stays 16-WG.
- **Headless prefill (round 117):** non-final prompt tokens skip the 248,320-logit mHC/head + device readback (and its per-token host wait); the deferred queue is drained before the next token's host uploads (`Qwen4Gpu::wait_deferred`). Same-window A/B: 512-token prompt **14.79 → 13.54 s** (−1.25 s); 2058-token prompt **62.36 → 57.20 s** (−5.16 s, **−8.3 %**); 8-gen continuation identical (`" Paris. The capital of France is Paris"`), 2058-prompt 2-gen identical; decode unchanged (28.7 vs 28.8 ms short; 36.3 ms at 2058); serve snapshot reuse revalidated: repeat identical 28/28 **294 ms**, short turn-2 35/53 **893 ms**, same content. Round-111/114 pre-r117 60.5 s baseline used the per-token head path.
- Earlier llama.cpp b13413 baselines on this box (r88/r90 windows): CPU-only `-ngl 0` ~66–70 ms/token prompt, ~103–108 ms/token decode; `-ngl 99` ~140 ms/token decode (experts spill); full tables in [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md).

## Memory & scaling

Host: **11.28 GiB** expert arena (raw tensors copied from the mmap; import ~5.8 s) + shard mmaps + snapshot copies. Load: GPU ready **~8.9–9.1 s**; GPU path skips host dense dequant (lazy ~0.1 s), CPU path dequantizes ~4,948 MiB in ~2.4 s. QSA state and auto cache slots move together on the 8 GB card:

| QSA history | ctx 4096 | ctx 16384 | ctx 32768 |
|---|---|---|---|
| q8_0 default | 50 MiB, 90 slots | 200 MiB, 87 slots | 400 MiB, 82 slots |
| f16 | 85 MiB, 90 slots | 340 MiB, 83 slots | 680 MiB, 75 slots |
| f32 (pre-r108) | — | 660 MiB, 76 slots | 1320 MiB, 59 slots |

- q8 11.5 KiB/token, f16 20 KiB/token, pool ~5 KiB/token (10 layers). f16 vs q8 costs +140 MiB at 16k (340 vs 200 MiB) and cuts short-context drift from ~0.02–0.03 to ~1.3e-4.
- Expert cache: 90 slots max on 8 GB (u32 cap); >90 needs u64 offsets. Slot sweep (r102, 16-gen): 90=44.9, 24=52.4, 8=71.0, 1=93.6 ms → expert DMA ~6.5 GB/s PCIe, ~1.25 misses/layer steady. Fresh-cache first prompt: up to ~320 cold misses = ~432 MB; steady ~30–40 misses/token (~6–8 ms/token).
- Snapshots (`Q4SN` v1): GDN delta 60 MiB + conv 2.9 MiB + PLE ~0.1 MiB + QSA K/V cells `0..pos` + pooled blocks + raw ring. **~67 MiB** short prefixes (pos 17/64/93), **~270 MiB** at a full 16k q8 prefix; save **~40 ms**, restore **~15 ms**; staged via a 16 MiB buffer. Session keeps prefill, end and ≤8 boundary snapshots.

## Correctness & oracle

Reference: llama.cpp b13413 (`-ngl 99 -t 8 -c 512`, Vulkan+CPU); captures and full tables in [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md). Prompt "The capital of France is" = `[760,6511,314,9338,369]`; the `-ngl 99` oracle generated `[11751,13,561,6511,314,9338,369,524]`.

- **Ids.** Ours `[11751,13,561,6511,314,9338,369,11751]` match **llama.cpp CPU-only (`-ngl 0`)** 8/8 — the token-exact reference. The `-ngl 99` oracle's last token `524` vs `11751` is a top-2 near-tie (ours `11751 -0.980`, `524 -1.109`; llama CPU `11751 -1.094`, `524 -1.359`; llama Vulkan picks `524`). **Greedy ids exact** on 8/24/48-gen, a 30-token prompt (16 gen), and the 2058-token sparse prompt (8 gen); identical across q8/f16/GQA/host-QSA on the long prompt and host-MoE on the short checks.
- **Logits.** Short ctx: host f32 `17.591295/16.203796/16.121712`; q8 `17.572979/16.172733/16.088610` (**−0.018/−0.031/−0.033**); f16 `17.591164/16.203777/16.121567` (~1.3e-4); GPU `exp`/`cos`/`sin`/FMA adds ~4e-6. After the 2058-token recurrent prefill raw gaps vs host grow to **~0.38 (q8)** and **~0.50 (f16)** (GQA vs 16-WG ~0.38) — recurrence/MoE near-tie amplification, not just K/V rounding; greedy ids stayed identical. Use f16/host when a long-context near-tie matters. **Bit-exact** only via `INF_QWEN4_HOST_MOE=1` (r105); GPU paths are id-exact, not bit-exact.
- **QSA/sparse.** `qsa_gpu_bench` — q8 dense 8 tokens 9.68e-4 vs CPU, sparse 2100-cell 6.41e-7 over the same q8-rounded history, selected cell sets equal (one near-tie pool rank swap); f16 dense 1.20e-4 / sparse 2.38e-7; f32 (r107) 6e-8 / 2.8e-7. `qwen4_select_copy_bench` matches GPU `moe_select` cache state to CPU LRU over 20 near-tie steps.
- **Snapshots / reuse** (serve, ctx 4096, q8, temp 0; round 111 used the built-in ChatML fallback prompt): identical prompt → restore pos=17, `cached_tokens=17`, prompt 0 ms, **315 vs 1199 ms**, same content; turn 2 → `cached_tokens=13/40`, **~1.26 s vs fresh 2057 ms**, same `"The capital of Germany is **Berlin**."`; long prefix → `cached_tokens=64/90`, **1060 vs 3400 ms**, `"Rome."` identical. Restores at non-multiple-of-4 positions (13/17/64) and full-replay 2058-token sparse are covered; content identical to a fresh run.
- **Snapshots with the real template (round 114, serve, ctx 4096, q8):** chat prompt `"The capital of France is"` is 28 tokens. Identical prompt: req1 **1548 ms**, `cached_tokens=0` → req2 **297 ms**, `cached_tokens=28`, prompt 0 ms, same `"The capital of France is **Paris**."`; log `prefill save pos=28 43.9 ms`, `end save pos=35 40.5 ms`, `restore pos=28 16.4 ms`. Multi-turn: turn 1 `"The capital of France is"` → turn 2 adding `"The capital of Germany is"`: prompt 53 tokens, restore pos=35 (turn-1 `end save`), **`cached_tokens=35/53`**, **971 ms** vs fresh full turn-2 **2430 ms**, both `"The capital of Germany is **Berlin**."` (restore 15.5 ms; saves 37.5/36.2 ms). Long-prefix with the real template (round 115): user1 is 72 tokens (six-fact Europe paragraph + system/header); assistant reply 6 tokens `"These are all correct! Here"`; turn 2 adds `"The capital of Italy is"` (95-token prompt): restore pos=77, **`cached_tokens=77/95`**, **989 ms** vs fresh full replay **3864 ms**, both `"The capital of Italy is **Rome"` (8-token limit); restore 15.2 ms; saves 40.0/38.9 ms (67.1 MB snapshots). Round-111 fallback-prompt equivalents were 17/17, 13/40, 64/90.

## Limitations / not done

- **Spec / MTP off**: `--spec` other than off/auto rejected; `blk.40` (29-tensor MTP QSA+MoE layer) unwired. Draft step ~3.2–3.7 ms/token but needs a batched verifier + 41st-layer engine (r94); deferred. Round-117 verified prior art: **Citron/Citri** (Vulkan Qwen4) runs **DFlash2 default-on** with an 0.8 GB drafter (5 layers, block 8, 2048 ring, selector rank 256/top-16, taps at 20/24/28/32/36; Q8 drafter ~272 MiB + 242.5 MiB host selector tables) — **8 GB fit, not acceptance, is the blocker** (streaming 272 MiB/round ≈42 ms is not viable); Talus also runs Qwen4 DFlash2 (104–172 tok/s on gfx1151), Radiance has QSA/GDN/DFlash2 kernels. "Deferred-commit" is a verifier scheduling trick (fold accepted-prefix restore into the next target submit), not a draftless scheme. Plan: build batched verify first; MTP first unless ≥0.3 GiB free at ctx 4096, DFlash2 second. See [PRIOR_ART.md](../PRIOR_ART.md) §6 + [scan_qwen4_prefill_spec.md](../../tools/ref/scan_qwen4_prefill_spec.md).
- **No prompt batching**: prefill is still token-by-token; round 117 removed the per-token head/readback for non-final prompt tokens (2058 tokens = **57.2 s** GPU, 127.3 s host; 512 tokens 13.54 s). Remaining: batch B=8..32 on the existing 16-token GEMMs (only BF16 GEMM missing) + grouped token-expert loads (2058-token estimate ~12–20 s), row-oriented QSA attention (8 query heads/KV head, 16 cells × 16 residues, split-K; attacks decode 35.5 ms and verify rows), and tiled/radix `qsa_select` for ≥4k (PolyStrata RDNA1 +27.4 % at 157k). 5-token ~284 ms and 48-gen ~32.5–33.2 ms/step are steady-state.
- **QSA GPU limit**: `QSA_MAX_CTX = 32768`; above (or alloc failure) → host attention, ~2.7× slower decode at 2k. Native 1M context not exercised.
- **q8 long-context drift**: up to ~0.4 raw-logit movement after a 2k-token recurrent prefill (ids still exact on the tested prompt); use f16 or host fallback for conservative long-context near-ties.
- **Snapshots only on the full GPU path**: `HOST_MOE`, `HOST_QSA`, `GPU_TRACE`, `GPU=0` replay fully. Multi-turn `cached_tokens` stops at the assistant-header boundary when re-tokenized assistant text differs from generated ids; matching ids would need the server to keep token ids with messages.
- **Cache-miss copy** remains a main PCIe-bound cost (~6–8 ms/token steady at 90 slots; ~432 MB cold first prompt); >90 slots needs u64 offsets. `INF_QWEN4_CACHE_SLOTS` may force host-QSA fallback if state no longer fits.
- **GQA-shared kernel slower** on this GPU: opt-in only; default 16-WG. Host fallbacks are debug/bit-exact paths with no snapshot reuse and host attention (~96.5 ms/step at 2058 tokens).
- **Chat / serving**: the GGUF template now renders (round 114 generic `.get` rewrite); tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs` unsupported; no image/vision (mmproj asset exists, unwired); no calibration/profile or CPU-share. `flow` now reports the current Qwen4 wiring (fast engine/QSA/snapshots; gaps = grouped prompt prefill, batched prefill, MTP). Ignored oracle tests use the `INF_QWEN4_MODEL`/auto path since round 115.

## Source map

- **Config / metadata**: `crates/inferdna2-model/src/lib.rs` (`Qwen4Config`, `qwen4exp` parse from `GgufSet`).
- **CPU math refs + tests**: `crates/inferdna2-engine/src/qwen4exp.rs` (mHC, PLE, GDN, QSA indexer/selection/attention, MoE, head mixer).
- **Runners**: `crates/inferdna2-engine/src/qwen4_cpu.rs` (`Qwen4Cpu`, `open_with_ctx`, headless `prefill`/`step_inner`, snapshots, oracle tests); `qwen4_gpu.rs` (`Qwen4Gpu`, arena + cache, MoE select/copy/reduce, GDN/QSA/mHC/PLE pipes, `Q4SN` snapshots, `wait_deferred`, ignored benches).
- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active), `crates/inferdna2-engine/src/runner.rs` (`Runner::Qwen4`), `crates/inferdna2-cli/src/main.rs` (`q4`, `INF_LOGITS_OUT`).
- **Shaders**: `qsa_prep.comp`, `qsa_prep_f16.comp`, `qsa_select.comp`, `qsa_attend.comp`, `qsa_attend_f16.comp`, `qsa_attend_gqa.comp`; `q35_conv.comp`, `q35_delta.comp`, `q35_delta_ck/restore.comp`, `q4_gnorm.comp`, `q4_delta_gnorm.comp`; `mhc_norm/lo/mixed/combine.comp`; `ple_gate/ple_norm_gated/ple_conv_add.comp`; `moe_select.comp`, `moe_cache_copy.comp`, `moe_reduce_mix_dev.comp`, `gemv_iq_batch.comp`, `gemv_iq_extra_batch*.comp`, `gemv_iq_gateup*.comp`, `gemv_iq_down8*.comp`, `gemv_q8_gateup.comp`, `silu_mul_multi.comp`, plus shared `gemv_*`/`gemm_*`.
- **History / evidence**: [M6_ROUNDS.md §2.86–2.116](../HISTORY/M6_ROUNDS.md) (bring-up 2.86–2.90, wiring 2.91+, pipelines 2.92–2.111, K/V 2.112–2.114, snapshots 2.115); [QWEN4_ORACLE.md](../HISTORY/QWEN4_ORACLE.md); handoffs [107](../../tools/ref/round107_handoff.md), [108](../../tools/ref/round108_handoff.md), [109](../../tools/ref/round109_handoff.md), [110](../../tools/ref/round110_handoff.md), [111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md), [115](../../tools/ref/round115_handoff.md), [117](../../tools/ref/round117_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6 (round-116 scan + round-117 verified deep reads: Citri Vulkan Qwen4/DFlash2, QSA prefill, Magnitude, PrismML); [scan_qwen4_prefill_spec.md](../../tools/ref/scan_qwen4_prefill_spec.md); [ADR_LOG.md](../HISTORY/ADR_LOG.md), [README_OLD.md](../HISTORY/README_OLD.md).
