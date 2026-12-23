> **ARCHIVED (historical record, rounds 1-112).** Active current state: [STATUS.md](../STATUS.md), [INDEX.md](../INDEX.md), [MODELS/](../MODELS/). Old-path mapping: [INDEX.md](../INDEX.md). Original text below is preserved; some links may use pre-restructure paths.

# inferdna2 — a Vulkan inference engine for the RX 6600 XT

**Status: implementation phases M0–M5 complete (functionally); optimization pass
rounds 1–68 done + rounds 70-111 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + DFlash2/prompt-lookup speculation + vision + round 112 femto-mini inkling2_loop CPU reference (round 68 added the qwen35moe host-imported expert arena + direct DMA: p2 54-token prompt 2887→2214 ms (24.4 t/s), decode 59.1→41.5 ms/step (24.1 t/s), vs llama same window read gap −49%→−30% / write +391%, ids exact, tests pass; round 67 added the engine flow/capability registry (`docs/ENGINE_FLOW.md`, `inferdna2 flow/plan <model>`): feature probe → capability → reusable module/gaps for qwen3/qwen3moe/ernie/qwen35/qwen35moe/qwen4exp; rounds 1–21 closed the Q4_K/Q6_K kernel pass; round 22 added the IQ3_XXS family; round 23 added the IQ prefill/profile pass and ERNIE-4.5-MoE + IQ4_XS/IQ4_NL/SPM; round 24 added opt-in speculative decoding v1 and Stage-0 spikes; round 25 added opt-in CPU-share of missed MoE experts for Q4_K/Q6_K layers: +1.46x on Qwen3-30B Q4_K_M decode; round 26 added qwen35/qwen4 tokenizer support, IQ CPU-kernel validation/diagnosis and qwen35moe/qwen4exp architecture scoping; round 27 fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (`gemm_iq4xs_n64`, `moe_down_accum_iq`) - ERNIE p2 16-gen now matches llama exactly; round 28 added a qwen35 hybrid CPU reference (`inferdna2-qwen35-ref`) validated against llama (exact 8-gen match on Qwen3.5-4B) and fixed an `inferdna2-gguf` Q6_K dequant second-half scales bug; round 29 renamed the project and CLI binary to **`inferdna2`**; round 30 wired the qwen35 CPU backend into `inferdna2-engine` (`run`/`chat`/`bench`/`serve` work on Qwen3.5-4B at ~2.4 s/token; exact llama ids; `--spec` rejected; Vulkan hybrid engine landed in round 31 (token-by-token, ~30 ms/token on Qwen3.5-4B)) - see `docs/M6_RESULTS.md` §2.29/§2.30/§2.31/§2.32/§2.33/§2.34/§2.35).** Round 31 added the qwen35 Vulkan hybrid engine (`Qwen35Engine`: Gated DeltaNet + full-attention, token-by-token, default; CPU fallback `INF_QWEN35_CPU=1`; MTP still pending). Round 32 added the qwen35moe Vulkan engine (`Qwen35MoeEngine`: 40 main layers, 256 experts top-8 IQ2_S gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0 expert; token-by-token; exact 16-gen and p2 vs llama). Round 33 added a per-layer LRU expert cache (`INF_Q35MOE_CACHE_MB`, default 3072 → 65 slots/layer): 16-gen 2159.7 → 1371.1 ms (7.4 → 11.7 tok/s, 1.57x). Round 34 cut submits to one per layer (41 vs 81) and made cache init table-only (no 3 GiB zero-fill; whole 16-gen run 5.43 s): 16-gen 1328.0 ms (12.0 tok/s, 83.0 ms/tok, 1.63x vs no-cache); p2 prompt 4500.6 ms (1.67x), 8-gen 463.9 ms (17.2 tok/s, 1.89x); ids exact. Round 35 added hybrid prompt-prefix reuse via full state snapshots (`Runner::snapshot_state/restore_state`, used KV + conv + delta state; Session restores when the snapshot position matches the reused prefix): serve test with 12 cached tokens → qwen35 prompt 34 ms (vs 158 ms for 5 new) and qwen35moe prompt 68 ms (vs 808 ms), identical greedy outputs; exact-position match only, no disk persistence; MTP/overlap still open. Round 36 raised the qwen35moe expert cache default to 4096 MiB (87 slots/layer, allocation-halving fallback): p2 8-gen 426.2 ms / 18.8 tok/s (vs 463.9 ms at 3072), 16-gen 1324.9 ms / 12.1 tok/s, ids exact; and made the tokenizer rewrite `ident.startswith/endswith` generically so qwen35moe renders its real 192-token chat template (chat `hi` → "Hi. What do you need?"). Round 37 added speculative rejection sampling for non-greedy `--spec draft` (draft distribution p, target q, accept min(1,q/p), residual replacement max(0,q-p), target bonus; `build_dist/residual_dist/sample_dist/next_uniform` in sampling.rs) and adaptive draft length (`--spec-k` initial; grows to 8 on full acceptance, shrinks to max(1,accepted) on rejection; `INF_SPEC_DEBUG` prints `k_next`). Greedy draft output stays exact vs baseline on 0.6B and 30B+0.6B; `--spec prompt` non-greedy falls back to baseline exactly; 30B+0.6B non-greedy exercised the residual path. Round 38 extended hybrid prompt reuse to identical prompts and prefixes via dual snapshots (post-prefill snapshot with logits + end-of-generation snapshot with logits): identical prompts are fully cached (0 ms prefill, stored logits), extended chat prompts restore the end snapshot and prefill only the suffix. Serve: dense qwen35 identical 5-token prompt 5 cached / 0 new / 0 ms (was 158 ms); extended 12 cached / 1 new / 34 ms; qwen35moe identical 5 cached / 0 new / 0 ms (was 829 ms), extended 12 cached / 1 new / 69 ms, and identical requests generate at 31.4 tok/s with a warm expert cache; outputs identical. Round 39 added multi-turn chat prompt reuse: Session scans the prompt for `<|im_start|>assistant\n` headers and saves state snapshots after each during prefill (`Runner::prefill_with_snapshots`, last 4 kept); snapshots are tried end → prefill → header-boundary. Serve 3-turn chat cached tokens: dense 0/9/34 (turn3 prompt 1928→1228 ms); qwen35moe 0/199/222 (turn1 11730 ms; turn2 1503 ms for 21 new; turn3 1352 ms for 20 new). Round 40 made hybrid state snapshots fast: the staging buffer now prefers host-CACHED coherent memory (snapshot save 434→24 ms for 70 MiB; restore 15 ms) and region copies are batched (K all slots, V all slots, conv, delta per submit group; 4 submits instead of 18/22). Re-measured 3-turn serve chat: dense prompt 444/946/900 ms (cached 0/9/34, was 735/1239/1228); qwen35moe 11335/1096/938 ms (cached 0/199/222, was 11730/1503/1352); outputs unchanged. `INF_SNAP_DEBUG=1` prints snapshot timings. Round 41 added split-GGUF support: `GgufSet` opens all `<base>-0000i-of-0000N.gguf` shards from any shard path, verifies split metadata, merges tensor indexing across shards (metadata from the metadata shard), and `inferdna2 gguf` prints the merged model with `sN` shard tags. On the 2-shard qwen4exp model this lists 912 tensors / 35570.5 MiB including the 21.76 GB shard-2 `per_layer_token_embd.weight`; shard-1 tokenizer works. qwen4exp inference (mHC/PLE/QSA/IQ kernels) is still pending. Round 42 hardened the qwen35moe expert cache cap: `INF_Q35MOE_CACHE_MB` above 4096 (or an allocation failure) now reduces in 256 MiB steps instead of halving, so 4352/4608/5120 MiB requests settle at the 4 GiB offset-cap maximum 4096 MiB (87 slots/layer) with a warning, keeping p2 8-gen at 18.6–18.7 tok/s instead of dropping to 15.5–16.2 tok/s at 2304/2560 MiB. Round 43 fixed boundary-snapshot retention across full-reuse/prefix restores: identical requests and mid-prompt restores now keep assistant-header snapshots at or before the restored prefix (merged with newly captured ones, capped at 4). In a 3-turn chat followed by an identical turn3 and a 4th turn: dense cached 0/9/34 → 62/0 (0 ms prompt) → 58/28 (904 ms prompt, previously reset to 0/86 after the repeat); qwen35moe 0/199/222 → 242/0 (0 ms prompt, 76 ms gen) → 244/20 (912 ms prompt); replies unchanged. Round 44 refreshed CLI help (all supported architectures, split GGUF, draft rejection sampling + adaptive k, qwen35moe cache env, bench spec stats, environment knobs) and ran a final validation matrix: qwen35 dense 8-gen ids exact (gen 33.4 tok/s); qwen35moe 16-gen ids exact (gen 11.9 tok/s) and p2 8-gen IDs exact (17.5 tok/s this run, 17.5–18.8 across runs); 30B IQ baseline vs draft-spec greedy ids identical (25.6 vs 8.2 tok/s; drafted 8 accepted 3); bench `--spec prompt` reports drafted 6 / accepted 4 (66.7%); `cargo test --workspace` passes. Round 45 generalized hybrid prompt reuse: periodic prefix snapshots (`INF_SNAP_STRIDE` default 16 tokens, `INF_SNAP_KEEP` default 8, assistant headers prioritized) and restoring the greatest snapshot at or before the prompt LCP (prefill only the remaining tokens). Serve token-id branch prompts: dense 54-token A 0 cached/1862 ms → C (shares 48) 48 cached/6 new 193 ms → B (shares 40) 32 cached/14 new 438 ms; qwen35moe A 4916 ms → C 48 cached/6 new 275 ms → B 32 cached/14 new 524 ms; chat regression unchanged (cached 0/9/34, identical 62/0, turn4 58/28). `INF_SNAP_STRIDE=0` restores header-only behavior. Round 66 added qwen35moe chunked layer-major batched prefill: `MoeBatch` (up to 16 rows) with batched attention/GDN/router and batched shared expert per layer, per-token routed MoE via per-row descriptor sets and double-buffered async staging (`submit_async`/`wait_fence`), parallel host staging, and batch paths in `prefill`/`prefill_with_snapshots` (chunk boundaries at snapshot points; token fallback for MTP-active/1-token; `INF_Q35MOE_BATCH=0` disables). p2 54-token prompt (default ctx, 16-gen): **2858–2926 ms (18.5–18.9 t/s) vs 3995 ms token (13.5 t/s) = 1.38×**, decode unchanged (~59 ms/step, 17 t/s); vs llama.cpp same window the read gap narrows from −66% to **−49%**, write stays **+187%**. Long 162-token prompt 6891 vs 9481 ms (1.38×); ids exact for p2/short/MTP k4; snapshots pos 16/32/48 verified. Engine tests 22, q4 plan 912/912; remaining read gap is routed-MoE per-token IQ kernels (~1.4 s) + cold chunk-0 staging (~0.6 s). Round 65 final verification/status (`docs/STRETCH_STATUS.md`): dense p2 16-gen baseline gen 516.1 ms (31.0 t/s) vs MTP k15 382.3 ms (41.9 t/s) = 1.35×, 16/16 accepted, ids exact; qwen35moe p2 prompt 4132.8 ms (13.1 t/s), gen 918.4 ms (17.4 t/s, 57.4 ms/step), cache 98 slots/layer (4055.5 MiB), ids exact; MTP k4 8-gen ids exact (10/7 accepted); q4 plan 912/912 roles, 35560 MiB, PLE sample gathered; engine tests 22, gguf 7, model 1, serve 4, tokenizer 1. Status: MTP dense done with speedup, qwen35moe MTP done exact at parity; qwen4exp advanced beyond loader but forward engine open; qwen35moe cache+snapshot improved, grouped prefill/batched verify open. Round 64 added the qwen4exp GDN GPU pipeline validation: `q4_gnorm` (q35_gnorm with sigmoid output gate) + reused `q35_conv`/`q35_delta`/`gemv_f32` (fused qkv_gate and beta/alpha via binding offsets); a GPU test at hidden2/groups1/rank1/state128/conv2 matches the CPU `gdn_step` reference to 1.05e-9 (out), 0 (conv), 3.49e-10 (delta state). Engine tests 22 (qwen4exp 17). q4 plan unchanged (912/912 roles). Remaining: QSA GPU attention/selection, GDN engine wiring for real IQ4_XS/BF16 weights, grouped MoE GPU, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 63 trimmed the qwen35moe MTP verify snapshot: `snapshot_verify_state`/`restore_verify_state` copy only conv+delta state of the 30 recurrent layers and skip the append-only KV copy (accepted prefix replayed; positions past new pos never read). Snapshot at pos 54 drops from 85.9 MiB to 62.8 MiB (−27%; ~130→62.8 MiB at pos 1024). MTP k4 ids exact on 5-token 8-gen (10 drafted/7 accepted, rollback) and p2 16-gen (14/14); engine tests 21. q4 plan unchanged (912/912). Round 62 added the qwen4exp QSA full-attention step CPU reference `qsa_attention_step`: indexer query + key-pool push + pooled-key scoring + top-k pool/tail selection, gated GQA attention over selected live cells only, and output projection; a hand test covers pos 0 (tail-only) and pos 1 (completed block selected). All qwen4exp layer types now have complete CPU step references (mHC, PLE, QSA attention, GDN, MoE); engine tests 21 (qwen4exp 16). q4 plan unchanged (912/912 roles). Remaining: QSA GPU attention/selection, GDN GPU, grouped MoE GPU, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 61 added the qwen4exp MoE block CPU reference `moe_step`: router logits, top-k softmax, routed experts `down(SiLU(gate·x)·(up·x))` weighted, shared expert gated by `sigmoid(dot(x, ffn_gate_inp_shexp))`; hand test covers `n_used=1` and `n_used=2` softmax weights. All qwen4exp layer types now have CPU references (mHC, PLE, QSA, GDN, MoE) alongside the GPU pieces; engine tests 20 (qwen4exp 15). q4 plan unchanged (912/912 roles). Remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE GPU, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 60 improved the qwen35moe expert cache with per-layer slot strides: `layer_stride[l] = align16(gate+up+down)` and `layer_base[l]` replace one uniform stride sized by the IQ4_XS-down layers; expert staging returns absolute byte offsets and the fused IQ kernels are unchanged. Default 4096 MiB now holds 98 slots/layer (was 87; 4055.5 MiB, per-slot total 41.38 MiB; 99 would exceed the 4 GiB u32 offset cap). p2 54-token prompt 4076.3 ms (13.2 t/s) vs 4140.6 (13.0), gen 945.7 ms (16.9 t/s, 59.1 ms/step) vs 954.5 (16.8), ids exact; 5-token baseline 8-gen and MTP k4 8-gen ids exact. Engine tests 19; q4 plan unchanged (912/912). Round 59 added the qwen4exp QSA key-pool state + query/pool RoPE CPU reference: `rope_partial` (partial NeoX on first 64 of 128 dims), `qsa_query_rows` (per-head RMSNorm + RoPE), and `QsaKeyPool` (raw keys per cell; completed kpool=4 blocks pooled as mean → RMSNorm → RoPE at first member position; `pool_cells`/`tail_cells` layout), with a hand-computed test; engine tests 19 (qwen4exp 14). q4 plan unchanged (912/912 roles). Remaining: QSA GPU selection/sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 58 added the qwen4exp Gated DeltaNet single-token CPU reference `gdn_step`: fused `attn_qkv_gate` (12288 → qkv 8192 + z 4096), fused `ssm_beta_alpha` (32 beta + 32 alpha), kernel-4 causal conv with history + SiLU, per-head L2 norm, delta state [32][128][128] with `hv%groups` sharing, and qwen4exp's sigmoid-gated RMSNorm output (vs Qwen3.5's SiLU gate), then `ssm_out`. A hand-computed small case checks out [1/√2, 1/√2], delta entries and conv history; engine tests 18 (qwen4exp 13). q4 plan unchanged (912/912 roles). Remaining: QSA key-pool/GPU sparse attention, GDN GPU/engine, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 57 added the qwen4exp QSA lightning-indexer GPU score kernel: `qsa_score` (Q,K,MASK,O; one wave32 per key; per-head subgroup dot → ReLU sum → ×1/√idx_dim + mask); GPU test at real indexer geometry (4 heads × 128 dims, 8 keys, 3 masked) matches `qsa_indexer_scores` to 1.49e-7, masked keys −inf. Engine tests 17 (qwen4exp 12); q4 plan unchanged (912/912 roles). Still open: QSA top-k/selection GPU, key-pool state, sparse attention, GDN, grouped MoE, MTP, wiring; qwen35moe grouped prefill/batched verify. Round 56 added the qwen4exp QSA indexer/selection CPU reference: lightning-indexer scores (`qsa_indexer_scores`: (1/√dim)·Σ_h ReLU(q_h·k), masked → −inf) and top-k pool block + tail selection (`qsa_select_cells`: `top_k/kpool` pools by score, live member cells, kpool−1 tail, sentinel n_kv for padded/invisible/missing slots, dense n_kv mask), with hand tests. Engine tests 16; q4 plan unchanged (912/912 roles). Re-measured qwen35moe p2 baseline without debug flags: prompt 4140.6 ms (13.0 t/s), gen 954.5 ms (16.8 t/s, 59.7 ms/step), ids exact; cache requests >4096 MiB are clamped (4 GiB offset cap, 87 slots/layer). Remaining: QSA key-pool state/GPU sparse attention, GDN, grouped MoE, MTP, engine wiring; qwen35moe grouped prefill/batched verify. Round 55 completed the qwen4exp PLE GPU path + real table gather: `ple_gate`, `ple_norm_gated` and `ple_conv_add` kernels (BF16 conv kern4/dilation3 with history, SiLU, residual), reusing `gemv_bf16` for key/value and `mhc_norm` for grouped norms; GPU test at real geometry (hc=4/hidden=2048/emb=2048/kern=4/ngram=3) matches the CPU `ple_layer` reference (max hidden diff 2.74e-6, history 6.23e-6). `ple_embedding` gathers real Q8_0 `per_layer_token_embd` rows (136 B/row; 20.75 GiB in shard 2), and `inferdna2 q4 <model> --ple-sample` hashes tokens [11751,13,198,32,13] with EOS 248044 into 16 rows/token, gathering 16 rows into 2048 f32. Engine tests 14; q4 plan 912/912 roles; QSA/GDN/grouped MoE/MTP + engine wiring remain. Measured qwen35moe p2 baseline for next round: prompt 4193.3 ms (12.9 t/s), gen 1718.2 ms (9.3 t/s); expert cache 4078.1 MiB, pos0 320/320 misses. Round 54 added the qwen4exp PLE CPU reference: n-gram row hashing (`ple_rows`, u64 wrapping multiply/XOR, per-head vocab+offset; EOS-cut context rules in `ple_rows_for_tokens`) and the full PLE layer (`ple_layer`: key/value projections, grouped RMSNorm, signed-sqrt gate, gated value broadcast, kernel-4 dilation-3 depthwise causal conv with 9-token/channel history, SiLU, residual add). Hand-computed tests cover hash/modulo/EOS cases and a small PLE layer (incl. conv history); engine tests 13. q4 plan unchanged (912/912 roles); PLE GPU, QSA/GDN/grouped MoE/MTP still open; dense 8-gen ids unchanged. Round 53 added the qwen4exp mHC GPU pipeline: `mhc_norm` (per-stream RMSNorm with folded gamma), `mhc_lo` (1/hc fused down+inject split + SiLU), `mhc_mixed` (gated mean over streams) and `mhc_combine` (2·sigmoid(inject) scatter add) plus existing `gemv_q8k0` for the Q8_0 down [260,8192]/up [8192,256] projections with explicit pipeline barriers. A GPU test at real geometry (hc=4, hidden=2048, rank=256, Q8_0-encoded synthetic weights) matches the CPU reference (`mhc_mix`/`mhc_combine`): max mixed diff 3.87e-7, max residual diff 2.38e-7; engine tests 10. q4 plan unchanged (912/912 roles); PLE/QSA/GDN/grouped MoE/MTP still open; dense 8-gen ids unchanged. Round 52 added qwen4exp extra IQ GPU GEMV: `extra_table_words()` packs the IQ2_XXS/IQ2_XS/IQ1_S(M) grids + sign/mask tables (5666 u32 words), and the new `gemv_iq_extra` kernel (W,X,O,T; one wave32 per row; ty 0/1/2) computes single-token GEMV for IQ2_XXS (66 B), IQ2_XS (74 B) and IQ1_M (56 B). GPU test compares 3 rows × 3 types (in_dim 512) against CPU dequant+dot and passes within 1e-4; workspace tests pass (engine 9, gguf 7, model 1, serve 4, tokenizer 1). q4 plan unchanged (912/912 roles); grouped MoE, mHC/PLE/QSA/GDN/MTP still open; dense 8-gen ids unchanged. Round 51 added qwen4exp IQ dequant primitives: grid tables (IQ2XXS_GRID[256], IQ2XS_GRID[512], IQ1S_GRID[2048], KMASK_IQ2XS) and CPU `dequantize_row` for IQ2_XXS (66 B), IQ2_XS (74 B) and IQ1_M (56 B), validated bit-exact (max diff 0.0, all 256 values) against ggml `dequantize_row_iq*` via golden tests. `inferdna2 q4` plan unchanged (912/912 roles, 0 missing); GPU decode kernels for these IQ types; no qwen4exp forward yet. Round 50 advanced qwen4exp beyond the split loader: `ModelConfig` for qwen4exp (from `Gguf`/`GgufSet`; `Qwen4Config` with mHC, PLE incl. U64 n-gram multipliers, QSA indexer, GDN geometry, recurrent/compress arrays), a new `inferdna2 q4 <model>` plan command that validates 912/912 required tensor roles on the real 2-shard Qwen4-35B-A3B (0 missing) and reports quant/op gaps, BF16 row-dequant + GEMV GPU kernels (unit test matches CPU), and mHC `mhc_mix`/`mhc_combine` reference math with tests. Full qwen4exp forward (mHC/PLE/QSA/GDN/MoE/MTP kernels) is next; dense 8-gen and dense MTP p2 16-gen regressions exact (366.9 ms, 43.6 t/s). Round 49 added native MTP drafting for qwen35moe (`--spec mtp`): new Q3_K MoE kernels (`moe_gate_up_silu_q3k`/`moe_down_accum_q3k`), `MtpMoe` block (`blk.40`: Q8_0 attention/shared experts, F32 router, Q3_K routed experts staged per draft ~10.8 MiB, own f32 KV, post-output-norm target hidden pending/chain), MTP catch-up hooks in target decode, and sequential exact verify (target snapshot + pending rollback, accepted-prefix replay). 5-token prompt + 16 gen: baseline gen 1754.0 ms (9.1 t/s) vs MTP k4 1815.7 ms (8.8 t/s) — parity because verify is token-by-token; drafted 16/accepted 13 (81.2%), ids exact. Default ctx 16384 fits thanks staging (resident 346 MiB version OOM'd); dense MTP regression exact (p2 16-gen 365.8 ms, 43.7 t/s, 16/16). Round 48 added checkpointed verify rollback for dense qwen35 MTP/prompt-lookup spec: `q35_conv_ck`/`q35_delta_ck` save 16 per-token GDN state slots during the batched verify (delta checkpoints transposed in vec4 groups + `q35_delta_restore`, ~804 MiB lazy device memory; fallback to backup+replay if allocation fails); `set_pos` restores the accepted slot + pending hidden row with no replay. p2 54-token prompt + 32 gen: MTP k15 gen 970.7 ms (33.0 t/s) vs baseline 1085.1 ms (29.5 t/s) — 1.12x gen, 1.11x end-to-end (1985.5 vs 2202.5 ms), 35 drafted/29 accepted, r=10 rollback step 356.5 ms (was 625.6); p2 + 16 gen: gen 373.1 ms (42.9 t/s) vs 525.4 ms (30.5 t/s) — 1.41x; short-prompt MTP 779.4 ms (was 996.3, baseline 242.2; 6/16 accepted); default ctx 4096 works; ids exact. Round 47 added dense qwen35 native MTP speculative drafting (`--spec mtp`, greedy only, `--spec-k` up to 15, snapshots disabled): `blk.32` MTP block with its own f32 KV cache, post-output-norm target-hidden pending/chain state and catch-up in batched/single forwards; batched all-logits head and `verify_drafts` with GDN/pending backup + accepted-prefix replay on rollback. p2 54-token prompt + 16 gen: gen 388.8 ms (41.2 t/s) vs baseline 525.4 ms (30.5 t/s) — 1.35x, 16/16 drafts accepted, ids exact; p2 32-gen MTP is slower (1406.9 vs 1085.1 ms) because an r=10 rejection costs a ~250 ms replay; short-prompt MTP (6/16 accepted) is much slower. `--spec prompt` on dense qwen35 now works via the same verify path (ngram3 14/14, 635.9 ms; ngram1 12/16, 1009.9 ms; ids exact, slower than baseline). Serve MTP 2 requests: gen 395/386 ms, snapshots disabled (0 cached). qwen35moe speculation still rejected; workspace tests pass (serve 4). Round 46 added batched dense qwen35 prefill: qwen35 GDN/attention shaders take a `count` and loop batch tokens in-workgroup; new `Batch` buffers + `forward_batch` run batched projections/FFN GEMMs, RMSNorm, SiLU and residual adds for up to 16 tokens per submit (`INF_Q35_BATCH` default 16, 0 = token-by-token; chunks break at snapshot points). Dense p2 54-token prompt: prompt 1119.8 ms / 48.2 t/s vs 1828.7 ms / 29.5 t/s token-by-token, identical ids/text; 5-token ids exact; serve A(54) 1137 ms, C (48 shared) 48 cached/6 new 170 ms, B (32 shared) 32 cached/14 new 249 ms; qwen35moe count=1 parity exact; workspace tests pass. M0 hardware spike, M1 GGUF/tokenizer/dense bring-up, M2 paged KV +
prefill + split-K attention, M3 Qwen3-30B-A3B MoE expert streaming, M4 long context
(`q4` KV, YaRN, 128K run), M5 CLI (`chat`, `bench`, `calibrate`, `serve`), sampling,
GGUF chat-template rendering, calibration profiles and an OpenAI-compatible HTTP
server. Optimization rounds (see [docs/M6_RESULTS.md](M6_ROUNDS.md)):
**1** grouped/chunked MoE prefill + calibrated hot-expert preload; **2**
prompt-prefix KV cache with `cached_tokens` (chat/server resume from the longest
common prefix with the tokens in KV; canonical chat reuses everything up to the
last assistant header; repeated prompts near-free); **3** dense/attention-projection
GEMM rewrite (transposed conflict-free X LDS tile + 2 tokens/thread; attention+
router on p8 1654 → 400 ms) + stage profiler; **4** grouped FFN 2-token broadcast
GEMM (FFN compute p8 1099 → 720 ms); **5** transfer-queue DMA/compute overlap
(balanced ping-pong slot halves + timeline semaphores; p8 2213 → 1835 ms) +
cached-first ordering + decode stage profiler; **6** dense/attention GEMM **2×2**
(16×32 tile, half the X-LDS loads/FMA), **decode transfer-queue overlap** (two
4-expert halves), expert cache **5632 MiB default / 36–37 slots** (4 GiB cap removed),
and default prefill **chunk 512**; **7** decode weight-streaming kernels (word-load
reuse in q4_k GEMV/add + gate/up, vec4 x/h loads in q6_k GEMV/down and q4_k GEMV;
FMA order kept); **8** q6_k word-load reuse in `gemv_q6_k` (lm_head, v) and
`moe_down_accum_q6k` (5-word qs windows + `pack4`, 15 word loads vs 48 byte loads
per block); **9** value-based final resident set in the overlap prefill planner
(keeps wanted hot/hit experts instead of evicting them for cold long-tail misses;
cold misses cycle through a reusable pool; hot misses loaded last) — fixes decode
miss storms and the warm-run regression; **10** device-coherent router polling
(write_value marker + host spin replaces the fence wake latency per layer;
`INF_MOE_POLL=0` disables; ~1–2 % decode/prefill); **11** 16-token grouped FFN
tiles (`moe_group_gemm_q4k_16t`/`q6k_16t`: 4 tokens/thread, W/dequant reused
across 4 tokens, same per-token FMA order → bitwise identical; groups count ≥12)
— long-chunk prefill compute; **12** GQA-shared q8 prefill attention
(`attn_prefill_gqa_q8`: one WG per token/kv-head/4 q-heads, K/V loaded+unpacked
once and shared, q hoisted; 4× less KV traffic; `INF_MOE_ATTN_GQA=0` disables);
**13** 16×64 Q4_K projection GEMM tile (`gemm_q4_k_n64`: 4 tokens × 2 rows/thread,
W byte 0.125/FMA + dequant 0.25/FMA; bitwise identical; `INF_GEMM64=0` disables)
— projections and long-chunk prefill; **14** 16×64 Q4_K grouped FFN tile
(`moe_group_gemm_q4k_n64`: 4 tokens × 2 rows/thread, 0.5 X-LDS/FMA vs 1.0;
bitwise identical; `INF_MOE_GROUP_N64=0` disables) — FFN compute; **15**
**expert-cache default 4608 → 5632 MiB** (36–37 slots/layer on this card,
auto-fit; 6144 gives the same 37) — fewer misses/DMA and less decode time at
every prompt; Q6 16×64 grouped tile tested and left opt-in (3.5–5 % slower);
chunk 512 re-confirmed vs 384; **16** cold fresh-process length matrix (108/216/432/864 tokens), eager llama same window, decode-sync headroom (~0.7 ms/tok each for overlap/poll), IQ3_XXS scoping (local IQ3_XXS models are qwen35moe/ernie4_5-moe/split-GGUF with 8–10 quant types → deferred); **17** decode hot-protect cap (`max(2, slots/8)` = 4 of 37 hot experts protected, rest dynamic LRU pool — was all 37 protected so every miss evicted hot; `INF_MOE_PROTECT` overrides) + 2-row/WG Q6_K down kernel — long-gen decode p2 64-gen 17.8→21.5 t/s, p8 19.7→22.4 t/s, upload −16–24 %; **18** preload tick/preload-count experiments negative + decode breakdown (FFN GEMVs ~4.5, qkv ~8.8, head ~3.0 ms of 37.2); **19** 4-row/WG Q4_K GEMV (`gemv_q4_k_r4`/`gemv_add_q4k_r4`, shared x loads, 4× fewer waves; bitwise identical; `INF_GEMV_R4=0` disables) ~1 % decode; **20** word-load qs + 3-word scale/min extraction in prefill Q4_K/Q6_K GEMMs and decode gate/up (bitwise identical; 8–16× fewer weight-load instructions) — p16 prefill 2125→1841 ms (235 t/s), p8 1510→1375 ms (158 t/s), p8 8-gen decode 37.0→35.9 ms; **21** 8-token grouped fallback word loads (`moe_group_gemm_q4k/q6k`, groups <12) — p2 850/755→831/718 ms (66.2–76.6 t/s), p4 1022/1020→994/996 ms (109.6–109.8), p8 1364 ms, p16 1832 ms; final kernel round, pass complete; **22 (feature)** **IQ3_XXS family support** — `IQ3_XXS`/`IQ3_S`/`IQ2_S` grid/sign decode + `Q5_K`/`Q8_0` kernels across dense GEMV/GEMM/dequant and MoE (experts, dense attn, embed, lm_head), validated on Qwen3-0.6B IQ3_XXS (32-gen ids exact; 5.6× prefill, 1.17× decode) and 30B-A3B IQ3_XXS (ids exact; prefill 2.8–4.6×, decode 5.2–5.8×; 64-gen 30–32 t/s). **23** IQ prefill/profile pass (`gemm_iq*_n64` 16×64 word loads + `gemm_q5k_n64`/`gemm_q8_0_n64`, sequential grouped IQ path fix) + calibrated IQ3_XXS profile (p16 3423→2106 ms, p8 1367 ms, p2 785 ms; 64-gen 26.7–28.0 t/s in a ~1.3× slower GPU window) and **ERNIE-4.5-MoE** support (`ernie4_5-moe`, IQ4_XS/IQ4_NL, NORM RoPE, dense layer 0 + 64-expert top-6 MoE + shared expert, router bias, tied output, SentencePiece tokenizer, chat template): deterministic greedy prompts match llama.cpp token-for-token; chat prompt 895 ms prefill (42.4 t/s) + 18.7 t/s decode vs llama 7.21/7.67.

**Name:** `inferdna2` (renamed from `inf` in round 29). CLI binary: `inferdna2.exe`; qwen35 reference tool: `inferdna2-qwen35-ref.exe`. Workspace crates are `inferdna2-*` (`inferdna2-gguf`, `inferdna2-model`, `inferdna2-tokenizer`, `inferdna2-vulkan`, `inferdna2-kernels`, `inferdna2-engine`, `inferdna2-serve`, `inferdna2-cli`). Internal debug/benchmark env vars keep the legacy `INF_*` prefix, and the `inf-gguf` crate directory keeps its historical path while its package is `inferdna2-gguf`.

**Numbers and the llama.cpp baseline (round-10 correction, round-22 update).**
Current idle-window numbers (greedy, GPU idle, upload 6.93 GB/s): prefill
**66.2–76.6 / 109.6–109.8 / 159.1 / 236.4 tok/s** on 55 / 109 / 217 / 433-token
prompts; 8-gen decode **23.8–26.4 / 27.6–28.6 / 27.8 / 26.2 tok/s (35.9–42.0 ms/tok)**;
64-gen decode **22.3 t/s (44.8 ms) on p2 / 23.4 t/s (42.8 ms) on p8** (miss-upload
bound); prompt B 13 tok: 676.5 ms prefill (19.2 t/s), 32-gen **24.2 tok/s (41.3 ms/tok)**;
dense 0.6B prefill ~**1050 tok/s** on p2, decode **~210–228 tok/s** (was 107); warm
`bench --runs 2` run 1 matches/beats run 0 (overall prefill 92.7 t/s, gen 26.31 t/s).
llama.cpp b13413 in the same window has two load modes:
- **eager `-lm none`** (weights read into RAM before the prompt timer, tandem-style
  default; our engine also preloads before its prompt timer — the **fair
  steady-state baseline**): prefill **31.90 / 54.73 / 97.80 / 171.16 tok/s** → ours
  **2.08–2.40× / 2.00–2.01× / 1.63× / 1.38×** (p16 went 0.98× at round 10 → 1.03× →
  1.12× → 1.17× → 1.20× → 1.22× → 1.37× → 1.38× by round 21); decode **9.42 / 9.31 /
  9.25 / 8.89 tok/s** → ours **2.5–2.8× / 3.0–3.1× / 3.0× / 2.95×** (8-gen).
- **default mmap** (one-shot CLI): prompt eval includes ~4.8–5.0 s of lazy
  first-touch page-in (11.7 / 20.5 / 37.7 / 66.3 t/s), so one-shot prompt-eval
  ratios look like 4.9–5.3× / 4.4× / 3.3× / 2.5× — that is CLI wall-clock
  behavior, not kernel speed. Earlier M6 tables compared against this mode; §3.1
  records the correction. At equal `-n 8` decode is ~2.5–3.1× either way; at
  equal `-n 64` (llama eval ~63 ms/tok = 15.7–15.8 t/s, round-17 window; `-n 8`
  includes a ~0.4 s fixed eval overhead) ours is ~1.4–1.5×.
**Cold fresh-process length matrix (p2 paragraph ×2/4/8/16, `--max-new 8`, eager
`-lm none` llama fresh each, round-20 window):** 108 tokens ours **1097.2 ms /
98.4 t/s prefill / 25.8 t/s gen** vs llama 1973.57 ms / 54.72 → **1.80× / 2.76×**;
216 ours **1399.2 ms / 154.4 / 27.6** vs 2257.61 / 95.68 → **1.61× / 2.96×**; 432
ours **1859.8 ms / 232.3 / 28.2** vs 2574.18 / 167.82 → **1.38× / 2.97×**; 864 ours
**3371.2 ms / 256.3 (2 chunks, 9.18 GB) / 27.3** vs 5140.85 / 168.07 → **1.52× /
2.98×**; greedy ids identical at all lengths. Decode's remaining cost is **expert-miss
upload over PCIe (~6.9 GB/s)**, not FFN GEMVs (~4.5 ms/tok) or host (~0.3 ms/tok);
rounds 17/protect cap cut 64-gen upload 16–24 %. Remaining levers: small-group
8-token fallback kernels (byte loads), q6 GEMV scale words / lm_head multi-row,
further decode miss-cost reduction (value/rank-aware pool eviction, next-layer miss
prefetch), attention/FFN tails (GQA-8, qkv/o fusion, 8 tokens/thread), **`qwen35moe`
(hybrid SSM/attn, 256 experts, MTP), Qwen4 split shards; Muse-Glimmer text decoder done in round 70 (vision/DFlash2 open)**
(deferred; ERNIE-4.5-MoE + IQ4_XS/IQ4_NL are done in round 23), other IQ recipes
(IQ2_XXS/IQ1_S/Q3_K/IQ3_M), q4 KIVI/seal quality — see
[docs/M6_RESULTS.md](M6_ROUNDS.md) §5 and
[docs/IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md) §Immediate next actions.


**IQ3_XXS family (round 22, separate models; --kv f16 parity).** Qwen3-0.6B
IQ3_XXS (266 MB, 3.665 BPW; recipe IQ3_XXS + IQ2_S + IQ3_S + Q5_K): greedy text/ids
match llama.cpp (" in the same as the same as the", 32-gen [304, 279, 1852, 438, …]);
ours prefill **21.8 ms (229 t/s)** / decode **175.1 t/s (5.7 ms)** vs llama 121.8 ms
(41.1) / 150.0 t/s (6.67 ms) = **5.6× / 1.17×**. Qwen3-30B-A3B IQ3_XXS
(bartowski 11.65 GB; IQ3_XXS/IQ3_S/IQ2_S/Q8_0/Q4_K/Q5_K recipe): all greedy ids
exact ("The capital of France is" → [12095, 13, 15920, 315, 279, 2701, 374, 279];
p2/p4/p8/p16 → [576, 3974, 13876, 38835, 34208, 916, 279, 15678]; 64-gen prefixes
exact). Same-window vs eager llama (12 GB model partial CPU offload on 8 GB card):
prefill **44.1/66.5/97.1/126.5 t/s** vs 9.66/17.97/28.93/44.84 = **4.56×/3.70×/3.35×/2.82×**;
8-gen decode **32.6/35.6/36.0/33.2 t/s** vs 6.31/6.22/6.16/6.12 = **5.2×/5.7×/5.8×/5.4×**;
64-gen **30.3 t/s (p2) / 32.2 t/s (p8)** vs 8.59/8.61 = **3.5–3.7×**. Cache auto-fit 46 slots/layer (2208 × 1.79 MiB = 3959 MiB). Round-23 IQ
update: 16×64 word-load IQ GEMMs + Q5_K/Q8_0 n64 + calibrated profile
`models\Qwen3-30B-A3B-IQ3_XXS.gguf.profile.json` (8 prompts, 47,232 selections,
5 s, auto-loaded) cut p2/p8/p16 prefill to **785 / 1367 / 2106 ms (70.1 / 158.7 /
205.6 t/s)** (hits 73.7 / 58.4 / 50.3 %), greedy ids unchanged; 64-gen decode
**26.7 t/s (37.5 ms) p2 / 28.0 t/s (35.7 ms) p8** (hits 80.7 / 64.1 %). In the
same GPU window (~1.3× slower than round 21: Q4_K_M p2 64-gen 16.9 vs 22.3
t/s) llama 30B IQ p2 64-gen took 4532 ms prompt + 8307 ms gen (7.58 t/s) →
ours **5.65× prefill / 3.52× decode**; prefill is now at/above Q4_K_M in
the same window (p2 802 vs 952 ms, p8 1382 vs 1364 ms). 0.6B IQ3_XXS 19.7 ms
prompt (253.3 t/s) / 32 gen 187.6 ms (170.6 t/s) vs llama 116.2 / 219.8 ms.
Parity holds with `--kv f16`; q8 KV legitimately flips noisy IQ tokens in both
engines.

**ERNIE-4.5-MoE (round 23; `S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf`,
8.89 GB, `--kv f16` parity).** 28 layers (layer 0 dense IQ4_XS FFN; layers 1–27:
64 experts top-6, F32 router + per-layer `exp_probs_b` selection bias, weights =
normalized unbiased probs; always-on shared expert n_ff=3072; tied Q6_K output),
hidden 2560, 20/4 GQA, no q/k norm, **NORM RoPE** (interleaved pairs, theta
500000); per-layer attn/expert types mix IQ2_S/Q4_K/IQ3_S/IQ3_XXS/IQ4_XS and
Q5_K/IQ4_NL/Q4_K/Q8_0/Q6_K (shared expert). New IQ4_XS (136 B/256) and IQ4_NL
(18 B/32) kernels plus SentencePiece tokenizer (`tokenizer.ggml.model=llama`,
scores, byte/user-defined tokens, chat template). Tokenizer ids exact vs
llama-tokenize; deterministic greedy prompts exact token-for-token (e.g.
`"The first president of the United States was"` → ` George Washington, who
served from 1` `[11024,10317,93938,1289,9887,549,93919,4]`; `"1, 2, 3, 4, 5, 6,"`
→ ` 7 , 8 , 9`; `"def add(a, b): ... #"` → ` Output: 5\n\nThe code`;
token and grouped prefill agree). Open-ended bilingual continuations can pick a
different coherent branch vs llama (near-tie FP sensitivity; llama partly CPU).
Chat prompt (38 tokens, 128-gen, `--ctx 4096 --expert-cache-mib 6144` + profile,
hit 79.8 %): **895 ms prefill (42.4 t/s)**, **6844 ms gen (18.7 t/s, 53.5 ms)**
vs llama 5272 ms (7.21 t/s) / 8209 ms (7.67 t/s, 130.3 ms) = **5.9× / 2.44×**
(default 16K ctx: 5.2× / 2.07×). Decode is expert-miss-bandwidth-bound
(30→41 slots/layer raises hit 71.6→79.8 %).
Working today:

- **femto-mini-1.0_26B (`inkling2_loop`) CPU reference (round 112)**: `gguf`,
  `tok`, `run`/`chat --raw` work; PTQ1_0 experts, Hadamard-folded weights,
  looped core + depth mix + relative-bias attention + shortconv + SiTU MoE;
  greedy ids match a patched llama.cpp master oracle (prompt1 8/8, Hello
  16/16), first-step logits r=0.99997. CPU-only reference (~4.3 s/token,
  16 threads); no serve/bench/Vulkan/vision yet.

- **Dense Qwen3 + MoE Qwen3-30B-A3B** GGUF inference (`inferdna2 run`), greedy by default,
  exact greedy-id parity vs llama.cpp b13413 on the validation prompts (32/32 tokens)
  and vs an independent numpy reference for dense 0.6B.
- **MoE expert streaming**: resident attention/router/embed/lm_head in VRAM, expert
  weights streamed from an imported host arena (direct DMA) into a per-layer LRU VRAM
  slot cache; idle M3 baseline 13.1 tok/s decode at 76 % hit rate / 253 MB per token,
  5.73 GiB VRAM (llama.cpp best on this box: 11.8–12.1 tok/s decode with CPU experts;
  its GPU expert-cache modes 3.2–8.4 tok/s). **Optimization rounds 1–22** (rounds
  1–9 measured while a game shared the GPU; rounds 10–22 with the GPU idle, upload
  unchanged at 6.93 GB/s): **grouped/chunked prefill** + hot preload + dense GEMM
  rewrite + FFN 2-token broadcast + **transfer-queue DMA overlap** +
  **dense/attention GEMM 2×2** + **decode overlap** + cache/chunk defaults +
  **decode weight-streaming kernel load optimization** (q4_k + q6_k word-load reuse
  + vec4 x/h loads) + **value-based post-prefill cache residency** +
  **device-coherent router polling** + **16-token grouped FFN tiles** (4 tokens/
  thread, W/dequant reuse; bitwise-safe) + **GQA-shared q8 prefill attention**
  (4 q-heads/WG share K/V; 4× less KV traffic; q hoisted) + **16×64 Q4_K
  projection tile** + **16×64 Q4_K grouped FFN tile** + **expert-cache default
  4608 → 5632 MiB** (36–37 slots/layer, auto-fit) + **decode hot-protect cap**
  (round 17: protect only top `max(2, slots/8)=4` hot experts/layer, rest is a
  dynamic LRU pool; was all 37 protected so every miss evicted hot) + **2-row/WG
  Q6_K down kernel** + **4-row/WG Q4_K GEMV** (round 19) + **word-load qs +
  3-word scale extraction in prefill Q4_K/Q6_K GEMMs and gate/up** (round 20;
  8–16× fewer weight-load instructions, bitwise identical) now give **66.2–76.6
  / 109.6–109.8 / 159.1 / 236.4 tok/s** on 55 / 109 / 217 / 433-token prompts
  (old token-by-token path 9.4–9.6 tok/s → ~6.9–16.0× faster), with identical
  greedy ids. Head-to-head vs llama.cpp b13413 in the idle window: **eager
  `-lm none`** (fair steady-state; weights preloaded before the timer) llama
  prefill **31.90 / 54.73 / 97.80 / 171.16 tok/s** → ours **2.08–2.40× / 2.00–2.01× /
  1.63× / 1.38×** (ahead at all four); default-mmap llama prompt eval **11.7 /
  20.5 / 37.7 / 66.3 tok/s** (includes ~4.8–5.0 s lazy first-touch) → one-shot
  CLI ratios 4.9–5.3× / 4.4× / 3.3× / 2.5×. 8-gen decode **23.8–26.4 / 27.6–28.6
  / 27.8 / 26.2 tok/s (35.9–42.0 ms/tok)** vs eager llama **9.42 / 9.31 / 9.25 /
  8.89** = **2.5–2.8× / 3.0–3.1× / 3.0× / 2.95×**; 64-gen decode **22.3 t/s
  (44.8 ms) on p2 / 23.4 t/s (42.8 ms) on p8** (vs llama `-n 64` ~63 ms/tok in
  the round-17 window → ~1.4–1.5×). Prompt B 32-gen **24.2 t/s (41.3 ms)**
  (prefill 676.5 ms / 19.2 t/s). 13-token prompt still uses the token path.
  Warm `bench --runs 2` matches/beats run 0 (p2 26.11 vs 24.03 t/s, p4 27.47 vs
  28.00; prefill 718 vs 831, 996 vs 993 ms; overall prefill 92.7 t/s, gen
  **26.31 t/s**). Dense 0.6B prefill ~**1050 tok/s** on p2 (same dense GEMMs; was
  275), decode **~210–239 tok/s** (was 107). At 55–217 tokens cold prefill is
  upload-bandwidth-bound: ~5.1–7.5 GB of cold expert DMA per chunk at ~6.9 GB/s
  is overlapped with FFN compute; round 21 cut p16 prefill to 1832 ms (FFN
  ≈1.0–1.15 s ≈ DMA ≈0.95 s). Attention kernel is ~97 ms from 242 ms via GQA
  sharing. Decode's remaining cost is **expert-miss upload over PCIe (~6.9 GB/s)**,
  not kernels or sync: temporary skip-dispatch showed FFN GEMVs total only
  ~4.5 ms/tok, host overhead ~0.3 ms/tok, and overlap/poll ~0.7 ms each; p8
  64-gen still uploads 13 664 MB total (round 17 cut it from 16 312 MB, −16 %),
  p2 64-gen 13 276 MB (was 17 456, −24 %). Rounds 9–10 cut p8 bytes 8301 → 7339
  MB and p2 cold 843 → 751 MB/tok; round 15 (5632 MiB default) cut p8 7339 →
  6569 MB (hit 48.1 → 52.8 %), p16 7220 → 6610 MB (41.4 → 45.6 %), p4 6830 →
  6047 MB, p2 751/664 → 678/569 MB/tok.
- **Long context**: `--kv q8|f16|q4` (q4 = 4-bit blocks, 432 MiB at 16K / 3456 MiB at
  128K on 30B), YaRN RoPE scaling auto-enabled beyond the native context (HF/Qwen3
  formula; factor 4 / orig 32768), and a working `--ctx 131072 --kv q4` run on 30B.
- **CLI**: `info`, `m0`, `gguf`, `tok`, `run`, `chat` (multi-turn REPL, streaming,
  `/exit` `/clear` `/think`), `bench` (alias `profile`), `calibrate`, `serve`.
- **Sampling**: temperature, top-k, top-p, min-p, repetition / presence / frequency
  penalties, seeded RNG, stop strings / token ids (CLI defaults stay greedy; chat/serve
  default temperature 0.7, top-p 0.8, top-k 20).
- **Chat template** rendered from the GGUF `tokenizer.chat_template` via `minijinja`
  (Qwen3 ChatML, `enable_thinking` toggle; built-in fallback if the GGUF has none).
  ERNIE-4.5 templates (`startswith`/`endswith` tool guards mapped to minijinja
  functions) render too; SentencePiece tokenizers (`tokenizer.ggml.model=llama`,
  scores, byte/user-defined tokens) are supported alongside GPT-2 BPE.
- **OpenAI-compatible server** (`inferdna2 serve`): `GET /health`, `GET /v1/models`
  (models-directory listing), `POST /v1/chat/completions` (SSE stream + non-stream),
  `POST /v1/completions` (SSE stream + non-stream), usage token counts with
  `prompt_tokens_details.cached_tokens`, single-flight queue (one engine worker;
  requests queue in order).
- **Prompt-prefix KV cache**: each `Session` tracks the exact tokens in its KV cache
  and a new prompt resumes from the longest common prefix, re-prefilling only the
  suffix (at least the last prompt token, so logits are fresh). Chat/server keep the
  cache across turns/requests: a canonical Qwen3 chat continuation reuses everything
  up to the last assistant header (the previous answer + new turn are re-prefilled
  canonically; dense 0.6B output is byte-identical to a cold run), and an immediate
  repeat reuses `prompt.len()-1` tokens (server 30B: 47/48 cached, 139 ms prompt vs
  1390–2054 ms cold). `run`/`bench`/`calibrate` stay independent (cold KV per run).
  Measured: 30B chat turn 2 prompt 53 tok (14 cached, 39 new) 1613 ms; dense server
  45 tok: 120 ms cold → 22 ms cached repeat. `cached_tokens` in `GenResult`, CLI
  logs, bench JSON and server usage.
- **Calibration + hot preload**: `inferdna2 calibrate` writes `<model>.profile.json`
  (per-layer routing counts + hot order), auto-loaded at Session open; the top
  `slots_per_layer` hot experts are **preloaded into slots once at load** (one-time
  ~3.5–4 GiB copy, logged separately) and protected from LRU eviction. Measured on
  prompt B (32 gen): hit **78.9 %** vs 76.1 % baseline, uploaded **221.5 MB/tok** vs
  253.6 MB/tok (−12.6 % DMA) — calibration now gives a measurable gain (the earlier
  no-gain result was without preload; the one-time load cost is the trade).

`inferdna2` is a from-scratch Rust LLM inference engine built for exactly one GPU: the AMD
Radeon RX 6600 XT (Navi 23, `gfx1032`, RDNA2, 8 GiB GDDR6, 128-bit bus, 32 MB Infinity
Cache, wave32). Vulkan compute only. No CUDA, no ROCm/HIP, no multi-vendor abstraction,
no multi-GPU split. Every constant, kernel layout and scheduling decision is made for
this card and this card alone.

Primary workload: GGUF MoE models of the `qwen3_moe` family, reference model
**Qwen3-30B-A3B** (48 layers, 128 experts, top-8, ~30.5 B total / ~3.3 B active). The
model does not fit in 8 GiB; the engine keeps attention/router/embeddings and the
hottest experts in VRAM, and streams the remaining experts from system RAM over PCIe.

Deliverables: Rust library (`inferdna2-*` crates), CLI (`inferdna2`), OpenAI-compatible HTTP server,
benchmark and calibration tooling.

## Documents

- [docs/REQUIREMENTS.md](../REQUIREMENTS.md) — agreed requirements, hardware profile,
  VRAM budget envelope, measurable acceptance targets, measured M3–M5 status.
- [docs/PRIOR_ART.md](../PRIOR_ART.md) — survey of llama.cpp, ik_llama.cpp, ExLlamaV3,
  Strata / PolyStrata, RustingStrata, BigMoeOnEdge, Basalt, seppia and related work;
  what is borrowed, from where, under which licence, and what is rejected.
- [docs/ARCHITECTURE.md](../ARCHITECTURE.md) — the engine: Vulkan layer, expert slot
  cache and scheduler, KV formats (q8/f16/q4, SealKV notes, YaRN), kernels,
  prefill/decode dataflow, server/CLI/tokenizer, calibration, performance model.
- [docs/IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md) — milestones M0–M6,
  outcomes, exit criteria, validation methodology, risk register, next optimization
  actions.
- [docs/M0_RESULTS.md](milestones/M0_RESULTS.md) — measured hardware numbers (PCIe ~6.9 GB/s,
  int8 dot4 ~21–24 TOPS, fp16x2 slower than fp32, 35 µs coherent-readback poll, 97 %
  compute/transfer overlap) and the plan changes they forced.
- [docs/M1_RESULTS.md](milestones/M1_RESULTS.md) — GGUF/tokenizer/dense forward, exact parity
  vs a numpy reference, 17/17 tokenizer parity, 0.6B timings.
- [docs/M2_RESULTS.md](milestones/M2_RESULTS.md) — paged KV (f16/q8), batched GEMM prefill,
  prefill/split-K decode attention, parity at 64–520 tokens, 4K-context measurements.
- [docs/M3_RESULTS.md](milestones/M3_RESULTS.md) — Qwen3-30B-A3B MoE expert streaming: imported
  host arena, per-layer LRU slot cache, fused MoE/attention kernels, exact greedy parity
  vs llama.cpp, measured head-to-head table (ours vs llama.cpp modes).
- [docs/M4_RESULTS.md](milestones/M4_RESULTS.md) — `q4` KV format/kernels, YaRN RoPE scaling
  (HF/Qwen3 formula), 128K `q4` context run, budget auto-fit, findings and deferred
  prefill/quality work.
- [docs/M5_RESULTS.md](milestones/M5_RESULTS.md) — sampling, chat template, `chat`/`bench`/
  `calibrate`/`serve`, OpenAI-compatible server tests, calibration profile results and
  limitations.
- [docs/M6_RESULTS.md](M6_ROUNDS.md) — optimization pass rounds 1–23 (IQ3_XXS prefill/profile + ERNIE-4.5-MoE): Gufo
  prior-art review; grouped/chunked MoE prefill kernels; calibrated hot preload;
  prompt-prefix KV cache; dense/attention GEMM rewrite + 2×2; grouped FFN 2-token
  broadcast; transfer-queue DMA/compute overlap (prefill + decode); cached-first
  order; expert cache 5632 MiB + cap removal; chunk 512; decode weight-streaming
  kernel load optimization (q4_k/q6_k word-load reuse + vec4 x/h); value-based
  post-prefill resident set (hot-expert retention); device-coherent router
  polling; 16-token grouped FFN tiles (4 tokens/thread, bitwise parity);
  GQA-shared q8 prefill attention; 16×64 Q4_K projection and grouped FFN tiles;
  head-to-head prefill/decode vs llama.cpp (with the round-10
  eager-`-lm none` vs mmap baseline correction), parity, profiling, negative
  experiments, analysis and next steps (incl. IQ3_XXS as a future feature round).
- [docs/M6_VALIDATION.txt](M6_VALIDATION.txt) — raw optimization-round evidence.
- Raw evidence: [m1_validation.txt](milestones/m1_validation.txt),
  [m2_validation.txt](milestones/m2_validation.txt),
  [m3_validation.txt](milestones/m3_validation.txt),
  [m4_validation.txt](milestones/m4_validation.txt),
  [m5_validation.txt](milestones/m5_validation.txt).
- [THIRD_PARTY_LICENSES](../../THIRD_PARTY_LICENSES) and [NOTICE](../../NOTICE) — third-party
  notices and attributions.

## Quick start (current state)

```powershell
cargo build --release          # glslang in tools/glslang (vendored) or PATH
# bring-up model: Qwen3-0.6B-Q4_K_M.gguf (Unsloth, 378 MB) in models/
.\target\release\inferdna2.exe info
.\target\release\inferdna2.exe gguf models\Qwen3-0.6B-Q4_K_M.gguf
.\target\release\inferdna2.exe tok  models\Qwen3-0.6B-Q4_K_M.gguf "Hello, world!"
.\target\release\inferdna2.exe tok  models\Qwen3-0.6B-Q4_K_M.gguf "hi" --chat --think
.\target\release\inferdna2.exe run  models\Qwen3-0.6B-Q4_K_M.gguf --prompt "What is 2+2?" --max-new 32
.\target\release\inferdna2.exe run  models\Qwen3-0.6B-Q4_K_M.gguf --prompt "Hello" --raw --max-new 8 --dump-logits --token-ids
.\target\release\inferdna2.exe run  models\Qwen3-0.6B-Q4_K_M.gguf --prompt "Write a sentence." --raw --temp 0.8 --top-p 0.9 --top-k 40 --seed 42 --max-new 32
.\target\release\inferdna2.exe run  models\Qwen3-0.6B-Q4_K_M.gguf --prompt "The capital of France is" --raw --stop "France" --max-new 16
.\target\release\inferdna2.exe run  models\Qwen3-0.6B-Q4_K_M.gguf --ids-file ids.txt --max-new 4 --kv q8 --ctx 8192
.\target\release\inferdna2.exe m0   # M0 microbenchmarks
```

Interactive chat (dense or 30B MoE; streams tokens, multi-turn history, `/exit`):
```powershell
.\target\release\inferdna2.exe chat models\Qwen3-0.6B-Q4_K_M.gguf --max-new 128
.\target\release\inferdna2.exe chat models\Qwen3-30B-A3B-Q4_K_M.gguf --think --max-new 256
```

Benchmark table / JSON (prefill + decode tok/s, ms/token, hit %, MB/token):
```powershell
.\target\release\inferdna2.exe bench models\Qwen3-0.6B-Q4_K_M.gguf --runs 2 --max-new 32
.\target\release\inferdna2.exe bench models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "The capital of France is" --runs 1 --max-new 8 --json
```

Calibrate the 30B expert profile (writes `models\Qwen3-30B-A3B-Q4_K_M.gguf.profile.json`,
auto-loaded on later runs; disable with `--profile ""`, or set an explicit path):
```powershell
.\target\release\inferdna2.exe calibrate models\Qwen3-30B-A3B-Q4_K_M.gguf --max-new 8
```

OpenAI-compatible server (see M5_RESULTS for curl examples):
```powershell
.\target\release\inferdna2.exe serve models\Qwen3-30B-A3B-Q4_K_M.gguf --port 8080
# GET  /health, GET /v1/models, POST /v1/chat/completions, POST /v1/completions
# request fields: model, messages/prompt, temperature, top_p, top_k, min_p, max_tokens,
#   seed, stop, stream, presence_penalty, frequency_penalty, repetition_penalty,
#   enable_thinking / chat_template_kwargs.enable_thinking
```

30B MoE examples (needs `models\Qwen3-30B-A3B-Q4_K_M.gguf`, 17.28 GiB):
```powershell
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "The capital of France is" --raw --max-new 16 --token-ids
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "Once upon a time, in a small village by the sea," --raw --max-new 32 --kv q4
.\target\release\inferdna2.exe run models\Qwen3-30B-A3B-Q4_K_M.gguf --prompt "The capital of France is" --raw --max-new 8 --ctx 131072 --kv q4 --token-ids
```

`inferdna2 --help` lists every flag. Defaults: `--kv q8`, `--ctx 16384` for MoE / `4096` for
dense, `--chunk 128` (dense), `--moe-chunk 512` (MoE grouped prefill), `--expert-cache-mib 5632`
(auto-fitted to the VRAM budget; 32 slots/layer requested), greedy sampling for `run`/`bench`/`calibrate`,
temperature 0.7 / top-p 0.8 / top-k 20 for `chat`/`serve`, YaRN off unless `--ctx`
exceeds the model's native context (40960 for 30B) or `--yarn-factor` is given. A
calibrated `<model>.profile.json` (if present) is auto-loaded and its hot experts are
preloaded into slots once at load; `--profile ""` disables it.

CPU-share of missed MoE experts (round 25; **default off**, Q4_K/Q6_K layers
only): `--cpu-share <threads>` computes a capped share of missed experts on a
persistent CPU worker pool (AVX2/FMA Q4_K/Q6_K) while the GPU runs cached/uploaded
experts, avoiding their PCIe upload; CPU partials are added on the GPU. Default
policy takes one missed expert on layers with >=2 misses (`INF_CPU_SHARE_MIN` /
`INF_CPU_SHARE_MAX` override). Measured on Qwen3-30B-A3B-Q4_K_M (p2, ctx4096,
`--kv q8 --expert-cache-mib 3500`, 64-gen): 91.6 -> **62.7 ms/tok (1.46x)**,
uploaded bytes -22.5%, greedy ids identical (`--cpu-share 4`). All-miss CPU is
slower (CPU expert ~0.67 ms vs 0.42 ms upload); the default is deliberately
capped so CPU work hides under GPU time. Models whose expert tensors are not
Q4_K/Q6_K (e.g. Qwen3-30B IQ3_XXS, ERNIE IQ3_S/IQ4_XS) auto-disable with a log;
IQ CPU kernels are next. `INF_CPU_SHARE_DEBUG=1` prints per-token timing.

Speculative decoding (rounds 24/37; **default off**):
`--spec off|prompt|draft|auto`, `--draft <model.gguf>` (dense draft model sharing
the target tokenizer, e.g. `models\Qwen3-0.6B-IQ3_XXS.gguf` for Qwen3-30B),
`--spec-k <n>` (initial draft tokens/step, 1..8, default 4; adaptive: +1 up to 8
on full acceptance, `max(1, accepted)` on rejection — `INF_SPEC_DEBUG=1` prints
`k_next`), `--spec-ngram <n>` (prompt lookup order, default 3). `prompt` uses
n-gram prompt lookup (greedy-only; non-greedy falls back to baseline exactly);
`draft` verifies a draft block in one target pass and works with **any**
sampling: greedy is argmax-exact vs `--spec off`, non-greedy uses rejection
sampling (draft filtered distribution p, target q, accept `min(1,q/p)`, residual
replacement `max(0,q-p)` on rejection, target bonus when all accepted;
`build_dist`/`residual_dist` in sampling.rs). Draft KV is kept in lockstep with
the target and rollback is exact. **Measured slower than baseline on this
engine** (small-m verification is inefficient; see `docs/M6_RESULTS.md` §2.28
for numbers and spike results), so it is kept opt-in for experimentation and
future MTP/DFlash-style drafters. Example:
`inferdna2 run models\Qwen3-30B-A3B-IQ3_XXS.gguf --prompt "The capital of France is" --raw --max-new 32 --kv f16 --ctx 4096 --spec draft --draft models\Qwen3-0.6B-IQ3_XXS.gguf --spec-k 4 --token-ids`.

Current engine scope: dense `qwen3` and MoE `qwen3moe`; Q4_K/Q6_K matrix weights + F32
norms/router; tied or untied lm_head; paged 64-token KV in `q8` (default), `f16` or `q4`;
dense chunked batched prefill (`--chunk`, default 128); MoE **grouped/chunked prefill**
(`--moe-chunk`, default 512; prompts < 24 tokens and `--moe-chunk 0` use token-by-token);
split-K decode attention; GGUF chat template via minijinja; OpenAI-compatible server;
calibration profiles with hot-expert preload at load, a prompt-prefix KV cache
(auto across chat turns and server requests; `cached_tokens` reported),
transfer-queue **DMA/compute overlap** for grouped prefill (default on;
`INF_MOE_OVERLAP=0` disables; timeline semaphores + ping-pong slot halves) and
**decode overlap** (two 4-expert halves; `INF_MOE_DECODE_OV=0` disables), dense/
attention GEMM 2×2, decode weight-streaming kernels with q4_k/q6_k word-load reuse
+ vec4 x/h loads (rounds 7–8), a **value-based post-prefill resident set** that
keeps wanted hot/hit experts and cycles cold misses through a reusable pool
(round 9; fixes decode miss storms and warm-run regression), **device-coherent
router polling** for per-layer readback (round 10; `INF_MOE_POLL=0` falls back to
fence), **16-token grouped FFN tiles** for groups ≥12 (round 11; 4 tokens/thread,
W/dequant reused 4×, bitwise identical; `INF_MOE_GROUP16_MIN`, `INF_MOE_GROUP16_Q6K`),
**word-load qs + 3-word scales in prefill Q4_K/Q6_K GEMMs** (round 20; bitwise identical) and **4-row/WG Q4_K GEMV** (round 19; `INF_GEMV_R4=0` disables); **GQA-shared q8 prefill attention** (round 12; 4 q-heads/WG share K/V, q hoisted;
attn kernel 242 → ~97 ms at p16; `INF_MOE_ATTN_GQA=0` disables; q8 + head_dim 128),
**16×64 Q4_K projection GEMM tile** (round 13; 4 tokens × 2 rows/thread, W byte
0.125/FMA + dequant 0.25/FMA, bitwise identical; `INF_GEMM64=0` disables),
**16×64 Q4_K grouped FFN tile** (round 14; 0.5 X-LDS/FMA vs 1.0, bitwise
identical; `INF_MOE_GROUP_N64=0` disables), and **expert cache default 5632
MiB** (round 15; 36–37 slots/layer on this card, auto-fitted; was 4608), **decode hot-protect cap** (round 17; protect only top max(2, slots/8)=4 hot experts, dynamic LRU pool; `INF_MOE_PROTECT` overrides) + 2-row Q6_K down kernel.
**Round-23 update / known gaps:** IQ prefill now uses 16×64 word-load GEMMs
(`gemm_iq_n64` + specialized IQ3_XXS/IQ3_S/IQ2_S, `gemm_q5k_n64`, `gemm_q8_0_n64`,
`gemm_iq4xs_n64`, `gemm_iq4nl_n64`) and a calibrated IQ3_XXS profile; IQ4_XS and
IQ4_NL formats plus ERNIE-4.5-MoE (`ernie4_5-moe`) and SentencePiece are
implemented. Still open: `qwen35`/`qwen35moe` (Gated DeltaNet + full attention
every 4th layer, 256 experts, MTP; round 26 added `qwen35`/`qwen4` pre-tokenizer
support matching llama-tokenize, round 28 added a validated CPU reference for
the hybrid math (`inferdna2-qwen35-ref`, exact 8-gen match vs llama on Qwen3.5-4B),
round 30 wired that CPU backend into `inferdna2 run/chat/bench/serve` as a
fallback (~2.4 s/token); round 31 added the **Vulkan hybrid engine**
(`Qwen35Engine`: Gated DeltaNet + full attention, token-by-token, ~30 ms/token
on Qwen3.5-4B, default; CPU fallback `INF_QWEN35_CPU=1`); round 32 added
qwen35moe main 40 layers (`Qwen35MoeEngine`, token-by-token; exact 16-gen and p2
vs llama; rounds 33–34 added a per-layer LRU expert cache, default 3072 MiB,
and a one-submit-per-layer pipeline: 16-gen 1328 ms / 12.0 tok/s, p2 gen
17.2 tok/s; exact ids; round 35 added exact-position state-snapshot prompt reuse for qwen35/qwen35moe; round 36 raised the expert cache default to 4096 MiB and enabled qwen35moe's real chat template; round 38 added dual prefill/end snapshots so identical prompts skip prefill and extended prompts reuse the end state; round 41 added the split-GGUF loader (`GgufSet`) so the 2-shard qwen4exp model loads as one 912-tensor logical model). Still open: MTP head/draft (`blk.40`), qwen35moe
transfer overlap + grouped prefill, grouped prefill / faster qwen35 attention, `qwen4exp`
inference (hyper-connections, attention indexer, PLE, IQ1_M/IQ2_XXS/etc; split
shards now load, engine still pending) and Muse-Glimmer vision/DFlash2 (the text decoder CPU backend is done in round 70); other IQ recipes (Q3_K/IQ3_M);
decode expert-miss bandwidth (eviction/prefetch, 2/4-row `gemv_iq`), `inferdna2 bench`
synthetic length/depth matrix + medians, decode double-buffer sync, residual
missed-expert DMA/prefetch, further FFN variants (8 tokens/thread, int8-dot4), q4
KIVI/per-channel + seal3/seal2, long-position 128K/YaRN parity, calibration online
adaptation, server keep-alive/cancellation, a decode-shaped/fused small-m verifier
(round-24 speculative v1 is greedy-exact but slower than baseline with the
batched-prefill verifier; MTP/DFlash drafters would need it), CPU-share of missed
experts now implemented for Q4_K/Q6_K (round 25: +1.46x on Q4_K_M); IQ3_XXS/
IQ3_S/IQ4_XS scalar CPU kernels were validated per type in round 26, and round 27
fixed the IQ4_XS `scales_l` indexing bug in both GPU kernels (ERNIE p2 16-gen
now matches llama exactly; numeric/code prompts match). ERNIE CPU-share stays
disabled (~12 ms/expert scalar vs 0.76 ms upload). Lower pool dispatch overhead
and AVX2 IQ kernels remain open.
**IQ3_XXS family is now implemented** for Qwen3 dense + Qwen3-MoE (round 22):
grid/sign tables, IQ3_XXS/IQ3_S/IQ2_S + Q5_K/Q8_0 kernels, dense and MoE paths;
the local `S:\qwen4` files still need the above architectures (see
35B-class models like Qwen4-35B-A3B; fewer bytes but lookup-table dequant is
heavier — measure compute-bound prefill vs bandwidth-bound decode). Env-gated
diagnostics: `INF_MOE_PROF=1` / `INF_MOE_PROF_ATTN=1` print prefill stage timings
(they force the sequential path), `INF_MOE_PROF_DECODE=1` (+`INF_MOE_PROF_ATTN=1`)
prints decode stage timings, `INF_MOE_PREFILL=token|group` forces the MoE prefill
path for parity tests.

**Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 speculation + tiled prompt GEMM (rounds 70-111, CPU backend + Vulkan layer offload + GPU attention/KV + ring/delta KV + SoA IQ3_XXS + Q4_K 256-WG).** Added support for
`S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (52 layers, hidden 6656,
FFN 19968, GQA 32/2x128, vocab 202048, 3:1 SWA 2048 / NoPE layers, gated
attention, Q5_K output, IQ3_XXS/Q4_K body, IQ3_S embedding):

- **Layer offload (rounds 95-111)**: `muse_gpu.rs` keeps the first `ngl` decoder
  layers' projections + FFN (and the 924 MiB Q5_K head when VRAM allows) in VRAM;
  round 97 also runs qk-norm/RoPE, causal GQA/SWA attention and the KV cache for
  those layers on the GPU when the context reaches `INF_MUSE_GPU_ATTN_MIN`
  (default 64); below that the host attention path keeps round-96 numerics for
  id parity. Default `--ngl 31` + GPU head (greedy fit; the head is reserved
  first for requests <= 32 layers); `--ngl 0` = CPU-only; `--ngl 40` = max
  layers (~36 + CPU head at ctx 4096 with VRAM KV, faster but near-ties can
  flip; at ctx 2048 `--ngl 40` now fits 38 layers + CPU head = ~8% faster
  (short 226, p2 219 ms/step) with short/p2 ids exact but 24-gen token 18
  flipping). Round 96 adds a 2-row IQ3_XXS GEMV with LDS tables (~106 GB/s),
  AVX2/FMA host attention and Q8_K-aligned GPU activations. Round 98 batches
  the VRAM KV sync into one staged transfer (`upload_kv_all`; first 1k-token
  step sync ~20-24 ms, was ~130 ms), parallelizes host attention heads
  (`attention_par`) and CPU-layer SiLU*up, and fixes the per-step metric
  (`decode_steps` = N-1 non-spec; old numbers undercounted by N/(N-1)).
  Quiet-window results (fixed metric, ctx 2048): short 16-gen **238.5
  ms/step** vs CPU 409.1 (1.71x); 24-gen 241.0; bench **239-242** vs CPU 411.5
  (1.72x); ~220 tokens 227-250 vs CPU 412-414 (1.72x); **~970 tokens: prompt
  55.02 vs 55.33 s, steps 256-280 vs CPU 423-428 (1.60x)**, ids
  `[200007,200022,140680,328]` match; DFlash k14 14/14 **2009 ms** (CPU-only
  2017 ms), prompt-lookup 14/14 2929 ms. llama b13171 quiet window: 200-216
  ms/step short, 633.7 long / 78.8 s prompt -> hybrid ~2.3-2.5x faster decode
  and 1.43x faster prefill at ~1k, ~12-20% slower on short prompts. Default 31
  ids exact short/p2/24-gen/DFlash/prompt-lookup; serve Italy/Rome. GPU
  bandwidth probe: ~105-112 GB/s effective read ceiling on this 6600M across
  IQ3_XXS/Q4_K/Q5_K/Q5_K-head kernels (desktop 6600 `llm.asm`: 197-218 GB/s);
  details `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102. Round 99 live-validates the
  SWA ring at ~2160 tokens (ctx 4096): hybrid prompt 136.4 s / steps 333, 278,
  283 ms vs CPU-only 155.1 s / 464, 458, 462 ms = 1.62x steady, ids
  `[200007,200022,140680,328]`; incremental `upload_kv_all(from, pos)` uploads
  only accepted draft rows after speculative verify (ring prompt-lookup first
  decode step 328 ms full sync, later 272-290 ms delta; 5 drafted/1 accepted;
  greedy ids exact). Ring probe: +12 ms GPU attention + 15 ms CPU-layer host
  attention at 2k+ vs 973. Swap-ready: `Vulkan::new` scores RX 6600/XT, VRAM
  fit is dynamic, no 6600M constants -> XT's ~2x GPU read bandwidth converts
  automatically (CPU 21 layers then bottleneck). Research:
  `r99_research_ds4.md`. M6 §2.103. Round 100 applies the `llm.asm` IQ3_XXS
  SoA repack + 256-thread-WG layout: IQ3_XXS weights are repacked in place
  (`[d][qs][gas]`, same bytes, even nb 26/78/16) at layer load; per 32-weight
  group 2 u32 q3 loads + 1 u32 aux load replace 12 byte-word loads; 8 waves/WG
  load LDS tables once; bit-identical (ignored test `muse_iq3_soa_matches_generic`).
  Bench (N=200, generic -> SoA): gate/up 0.467 -> **0.407 ms** (109.0 ->
  **124.9 GB/s**), down 0.509 -> **0.404 ms** (100.0 -> **126.0 GB/s**), wq
  0.161 -> 0.146 ms; `m0` copy ceiling 125.77 GB/s -> IQ3_XXS read now at the
  ceiling (was load/shift bound, not only DRAM). Generic `gemv_iq` also moved
  to 256-thread WG (grid updated; Qwen4 re-verified ids/logits exact, 57.1
  ms/step vs 60.0). End-to-end default: short16 **225.7 ms/step** (was 238.5-
  241.4; CPU 410.6 -> 1.82x), 24-gen **222.8**, p2 **231.2**, ids exact; 220
  tokens 224.8/231.4/236.6 (prompt 12.04 s); lookup 14/14 2957 ms; DFlash k14
  14/14 2050 ms; short ffn stage 155-180 (was 170-193). Still researched but
  not yet applied: Q5_K head 4-row/factored (8.45 ms, 109.5 GB/s), Q4_K
  256-WG/factored (109.9), split-head `muse_attn`, fused gate+up+SwiGLU, GPU
  batched prefill/verify (CPU prefill 15.8-18 tok/s), CPU spin pool, Qwen4
  DLD/FR-Spec/MTP. Swap: SoA removes load/shift pressure; on the XT rerun
  `INF_MUSE_GPU_BENCH_SOA=1` and test 4 rows/wave. `muse_gemv_bench`
  `INF_MUSE_GPU_BENCH_SOA=1`. M6 §2.104. Round 101: Q4_K r4 moved to 256-thread
  WGs (8 waves x 4 rows = 32 rows/WG, bit-identical) -> bench 0.678 -> 0.619
  ms, 110.3 -> **121.1 GB/s** (+9.8%); Q5_K 2/4-row regressed (ffn 1.003/1.280
  ms, head 9.02/12.58 ms; reverted, 1-row stays best at 110 GB/s here). Bench
  additions: Q8_0 12288x2048 132.5 GB/s, Q6_K 2048x4096 64.7, IQ4_XS
  12288x2048 68.9, BF16 2048x2048 30.9. Muse `r98b_verify all`: short16 **221.3
  ms/step** (CPU 410.3, 1.85x), 24-gen 221.0, p2 226.9; lookup 14/14 2934 ms,
  DFlash 14/14 2034 ms, ids exact. **Qwen4** (M6 §2.105): GDN state transposed
  to coalesced `[layer][hv][i][j]` (q35_delta/ck/restore; bit-identical) -> GDN
  25 -> ~13 ms, decode **57.1 -> 45.6 ms**, prompt **225 -> 169 ms**, 48-gen
  42.5 ms; ids/logits exact. Adaptive expert cache from `VK_EXT_memory_budget`
  capped at 4 GiB u32 offsets = 90 slots on 8 GiB (neutral vs 64: 42.5 vs
  42.6 ms over 48 gen) -> MoE ~20 ms is ~570 small GEMV launches/token; batched
  expert GEMV is the next lever. M6 §2.105. Round 102: batched expert GEMV
  (`gemv_iq_batch`/`gemv_iq_extra_batch`; grid z = expert with per-expert
  W/X/O offsets, bit-identical): 8 routed gate/up -> 1 launch, 8 routed down
  -> 1 launch (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
  restores). Qwen4 ids `[11751,13,561,6511,314,9338,369,11751]` and logits
  17.591295/16.203796/16.121712 exact; 24-gen ids identical batch vs no-batch;
  48-gen **42.2/42.0 vs 42.4/42.6 ms** (~0.4 ms/token, ~1%). Small because
  expert DMA dominates: slot sweep 1/8/24/90 = 93.6/71.0/52.4/44.9 ms (16 gen)
  -> ~6.5 GB/s PCIe; steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots;
  next: split cache >4 GiB u32 cap (~125 slots), fused gate+up+SwiGLU,
  transfer-queue down-copy overlap, GDN fusions, DLD. Bench adds expert
  shapes: gate/up 1024x2048 ~0.067-0.071 ms; down 2048x512 ~0.058 ms; Q8_0
  512x2048 0.065 ms. M6 §2.106. Round 103: `PollSync` (barrier +
  `WRITE_VALUE` marker in device-coherent memory -> `submit_poll_wait`) replaces
  fence waits for all Qwen4 compute submits: 48-gen **poll 38.6/39.0/38.9/39.6
  vs fence 42.0/41.6/42.4/43.2 ms/step** (~3.5 ms/token, ~8%), prompt 157.5 ms,
  ids/logits exact; `INF_GPU_POLL=0` fallback; Muse poll neutral, reverted.
  Opt-in lossy DLD `INF_QWEN4_DLD=6`: 37.2 ms but diverges at token 5 and loops
  (default off). `INF_QWEN4_MOE_NODMA` (timing only) shows ~6 ms/token DMA;
  bench burst mode (`INF_MUSE_GPU_BENCH_BURST`): Q8_0 201 GB/s, IQ3 132, Q4_K
  151; expert gate/up 0.008-0.013 ms, down 0.008-0.009. M6 §2.107. Round 104:
  Qwen4 fused GDN delta+gnorm (`q4_delta_gnorm`, 30 layers) and fused
  gate+up+SwiGLU (`gemv_iq_gateup` IQ routed 30/40 layers + `gemv_q8_gateup`
  shared Q8_0; 5 kernels/2 barriers vs 7/3; extra-IQ layers old path). Both
  **bit-identical**: logits 17.591295/16.203796/16.121712, 24-gen ids exact.
  Gains small: gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4; GDN 38.7/38.3 vs
  38.8/38.8; combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms 48-gen (~0.1-0.3
  ms). LFU cache misses identical to LRU (reverted); decay-write elimination
  1-2 ulp (rejected); NODMA DMA ~6.0 ms/token (38.3 vs 32.3); non-DMA MoE is
  small-kernel row work (~50-70 GB/s); GDN near DRAM floor. Burst bench adds
  Qwen4 shapes (Q4_K qkv 0.056/252.7, Q5_K 0.111/155.4, Q6_K out 0.029, mhc
  down 0.016, up 0.014). M6 §2.108. Round 105: microbench `qwen4_moe_kernels_bench`
  (burst): old routed gate/up+silu 0.088 vs fused 0.062; shared Q8 rewrite
  0.036 -> 0.018 ms/layer; new `gemv_iq_down8` (8 rows/wave, x reused x4) down
  0.054 -> 0.036 ms/layer (~0.9 ms/token; `INF_QWEN4_NO_DOWN8`); deferred MoE
  submit on a second `moe_cmd`/`moe_fence` waited by the next pipe in queue
  order (~1.4 ms/token; defer **35.1/36.5/37.3** vs sync 37.7/37.8/38.7 ms
  48-gen; prompt 144.7 vs 157.5; `INF_QWEN4_MOE_DEFER=0`; `moe_gate_dispatch`
  takes cmd); ids/logits exact, 24-gen exact, poll-off exact. mHC fusion tried
  and reverted (0.0164 vs 0.0160/0.0151 ms/stage). M6 §2.109. Round 106:
  GPU-decided MoE (`moe_select` 256-thread top-8 + softmax + exact LRU cache
  state; `moe_cache_copy` arena->cache uvec4 at 7.0-7.25 GB/s; meta-driven
  `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/`gemv_iq_extra_batch_dev`/
  `moe_reduce_mix_dev`) + deferred GDN (`gdn_layer_gpu`) and QSA-ffn
  (`qsa_ffn_moe_gpu`) submits on an 8-slot async ring; syncs/token ~51 ->
  ~13. 48-gen **33.7/34.3 vs 35.5/35.9 ms** host r105 (~1.8-2.5 ms/token);
  prompt neutral 289-292 ms. Greedy ids exact (8/24/48-gen; 24-gen identical);
  logits drift 2-3e-6 (17.591293/16.203793/16.121712; GPU exp vs CPU expf in
  softmax, ws <= 1.49e-8); `INF_QWEN4_HOST_MOE=1` keeps bit-exact r105.
  New ignored `qwen4_select_copy_bench`; `INF_QWEN4_MOE_STATS=1` miss stats.
  M6 §2.110. Round 107: QSA attention on GPU (`qsa_prep` RoPE/pool/history,
  `qsa_select` dense shortcut <=2051 cells or indexer top-512 pools,
  `qsa_attend` 16-head GQA, `wo` reads `qsa_attn`) + deferred residual/PLE ->
  **one host wait per token (head)**. QSA f32 K/V 40 KB/token (660 MiB at ctx
  16384); cache auto-reserved 90 -> 76 slots (ctx 32768 -> 59; 2048 -> 90).
  48-gen **32.3/32.4 vs 34.0/34.2 ms** r106 default; prompt 284 vs 288 ms
  (~1.7-1.9 ms/token). Greedy ids exact (8/24/48-gen; 30-token prompt
  identical; gpu==host 48 ids); logits 17.591297/16.203794/16.121712
  (+4e-6/+1e-6/0 vs r106); `INF_QWEN4_HOST_QSA=1`/ctx>32768 -> r106 host
  attention. New ignored `qsa_gpu_bench` (dense 6e-8, sparse 2100-cell
  2.8e-7). M6 §2.111.

- `inferdna2-model`: `muse-glimmer` arch, `ModelConfig.muse` (SWA window/pattern,
  post-norm eps 1e-8, logit_scale 0.196116138, tanh softcap 20).
- `inferdna2-tokenizer`: `tokenizer.ggml.pre = llama4` (LLAMA4 regex), GPT-2
  `add_bos_token` (BOS 200000), `eot_token_id` 200008; chat template tags
  `generation`/`endgeneration` stripped, `.get('key')`/`raise_exception` handled;
  probes match `llama-tokenize` exactly.
- `inferdna2-engine` `muse_cpu.rs` (`MuseCpu`, `Runner::MuseCpu`, Session branch):
  Q8_K AVX2 + IQ3_XXS / Q4_K / Q5_K kernels, rmsnorm/qk-norm, **NORM-style RoPE on
  SWA layers only**, causal GQA SWA attention, sigmoid output gate, SwiGLU,
  post-attn/FFN norms, head scale + softcap. Prompt prefill is batched layer-major
  (chunk 16) with a shared-decode many-token IQ3_XXS kernel (grid/sign/scale
  decoded once per block for up to 16 tokens; `INF_MUSE_M4=1` selects the earlier
  4-token kernel); decode is token-by-token.
- **Snapshots / prefix reuse (round 71)**: `MuseCpu::snapshot_state/restore_state`
  save position + used f32 K+V prefix (~104 KiB/token; 15.1 MiB at 142 tokens,
  416 MiB at 4096), and `prefill_with_snapshots` batches segments between
  snapshot points. Session prefix cache is enabled for Muse: identical serve
  prompt 6 cached/0 ms (was 1584 ms), extended prompt 9 cached/4 new 873 ms,
  multi-turn chat turn 2 142 cached/21-25 new (3.7 s prompt vs 20.5 s).
- **Prompt-lookup speculation (round 73; batched head round 74)**:
  `MuseCpu::verify_drafts` feeds a draft block as one batched causal/SWA chunk
  (shared-decode weights; Q5_K head at every draft position; round 74
  `q5k_dot_q8k_many_avx2` + `gemm_q5k_batch` decodes each 176-byte Q5_K head
  block once for up to 8 draft rows, so the 924 MB head is read once per verify
  instead of k times), `Runner::MuseCpu` verify arm, Session allows
  `--spec prompt`/`auto` (greedy) for Muse, clamps k to the context room, and
  keeps rollback logits valid for partial acceptance/stop; CLI help updated.
  p2 16-gen (loaded window; baseline 9.2-10.0 s): **k4 4.8-5.3 s (1.8-2.1x), k8
  3.4-4.2 s (2.3-2.7x)**, accepted 14/14 (k4) and 15/15 (k8); round-74 batched
  head cuts k8 verify 1.72 -> 1.54 s and k8 gen ~4.0 -> 3.8 s; 24-gen 13.55 ->
  7.06 (k4) / 5.93 s (k8); ids exact across max-new 1..24, `--stop-id 92637`
  (draft stop, partial keep), short no-match (0 drafts), non-greedy fallback,
  `--spec-k 1/2/3`; serve repeated p2: first 13.9-14.5 s -> cached 3.7-4.0 s
  (prompt 0 ms, gen 3.6-4.0 s vs baseline 8.8-10.0 s); `--spec
  draft|mtp|auto --draft` rejected with a clear message.
- **Round 72 probes**: a tiled-style IQ3_XXS row kernel was prototyped and
  rejected (slower than the many-token kernel; logit drift 0.05-0.1 -> removed).
  llama.cpp b13413 fails Muse 1.5 mmproj (`unknown projector type
  muse-glimmer-1.5`); the official b13565 CPU build works (ViT encode 47-63 s,
  1024 image embeddings for 896x896, correct red/blue/white answer). A Muse
  DFlash2 draft exists online (unsloth `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`
  2.96 GB; not local) but needs a new draft runtime (encoder/conv/selector/KV
  injection); see `tools/ref/round72_vision_probe.md`,
  `tools/ref/round72_spec_probe.md`.
- **Vision (rounds 75-76, CPU CLIP tower; complete for llama-parity scope)**: `muse_vision.rs` loads the
  `muse-glimmer-1.5` mmproj and runs PNG/JPEG decode -> smart_resize (28px
  merged cells, max 1024) -> Lanczos antialias -> 0.5/0.5 normalize -> patch
  conv w0+w1 -> 32x32 border-clamp pos table -> LN -> 50 ViT layers (2D NORM
  RoPE w/h, 37 window + 13 full non-causal attention, GELU-erf FFN) ->
  pixel-shuffle 2x2 -> adapter mm0/1/2 -> 1024x6656 image rows. CLI `run`/`chat`
  take `--mmproj <gguf> --image <png|jpg>` (repeatable; chat rendering, no
  `--raw`), expand `<|patch|>` to `<|image_start|>+N<|patch|>+<|image_end|>`,
  and inject rows via `MuseCpu` image ranges (weightless RMSNorm applied in the
  text embedding path). `serve --mmproj` accepts OpenAI `image_url` content
  parts (`data:` base64, `file://`, local path; no HTTP fetch), caches encoded
  images by URL hash, and reuses prompt KV snapshots across turns. 896x896
  encode **37-48 s** (16 threads; llama b13565 45.5-45.6 s); numerically
  checked against b13565 encode dumps: after_posemb/pre_ln corners <=5e-5,
  encoder_out corners <=5e-4, projected corners <=0.011 (sum 0.017%),
  flow/structure exact within f32-vs-flash-f16 rounding. End-to-end 16-gen
  output on the test image **matches the b13565 reference text exactly**
  (` to=self<|message|>We need to answer: What are the main colors in this
  image`). Round 76 added `strftime_now` (template `Current date:` line; text
  chat 142 -> 153 tokens, wide prompt 681 = 169 base + 512 image) and
  **896x448 non-square parity**: 512 emb in 22.9 s (b13565 21.9 s), 8-gen
  output exact (` to=self<|message|>We need to answer:`, ids [328,19669,
  200023,2991,1657,328,3168,38]). Serve 64x64: first request 41.0 s (vision
  4.0 s, 170 prompt tokens), identical repeat 4.8 s (image cache + 170 cached
  KV), follow-up 11.4 s (cache hit; 170 cached + 27 new); `http://` URLs
  rejected 400, no-mmproj image request 400. Facts/validation:
  `tools/ref/r75_vision_ref_facts.md` (+ r76 `nout` correction: 896x448 = 512),
  `r75_vision_compare.py`, `r76_serve_vision.py`.
- **Muse DFlash2 speculation (round 77, greedy, target-exact)**: `muse_dflash.rs`
  loads `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (arch `dflash`,
  1.755 GiB; Q4_K/BF16 dequantized to ~11 GiB f32 in ~2.7 s) and runs target
  taps (layers 2,14,26,38,50) -> fc/enc norm -> per-layer K/V (K norm + NeoX
  RoPE 500k) -> 5-layer dynamic-conv/QK-norm/NeoX/non-causal-SWA block ->
  raw Q5_K head -> top-16 selector lattice. CLI `run`/`bench`/`chat`:
  `--spec draft --draft <dflash.gguf> --spec-k 1..15` (greedy; `--spec auto
  --draft` selects it; non-greedy falls back baseline). Session anchors
  `argmax(logits)`, drafts k, verifies `[anchor]+drafts` in one target forward,
  emits anchor+accepted+next, rolls back to base+1+keep, injects verify/decode
  taps. p2 16-gen ids exact, 14/14 accepted, gen **9.51 -> 3.34 s (2.85x)**;
  p2 20-gen exact 12.12 -> 5.85 s (2.07x); n8 2.30 s; stop-id/ctx-boundary/
  image+DFlash/non-greedy-fallback verified; short prompts exact but slower
  (2/9 accepted; reference DFlash also slower there). Snapshots/prefix reuse
  are disabled while DFlash drafting. `flow` is now **13 fast + gaps none**
  ("fast path complete for this architecture"). Details: M6 §2.81,
  `tools/ref/round77_handoff.md`, reference server logs `r77_llama_*`.
- **Muse tiled prompt GEMM + parallel elementwise + post-hoc snapshots
  (round 78)**: `muse_cpu.rs` now has a real tiled IQ3_XXS×Q8_K AVX2 GEMM:
  AVX2 grid/sign weight unpack to signed bytes, pre-biased activations
  (`q8^0x80`), 16-row × K-block tile so each block's token slice stays in L1
  across 16 rows, 8-token YMM accumulators, per-block bias correction
  (`128·Σ scale·Σw`), `(d·0.25)·sum·src1.d`. Microbench m55 t16: 801-856
  GFLOPS vs 517-471 old many (ffn 1.55-1.82x); m16/m8 equal. Pre/post
  RMSNorm, attention+gate (per-job `scores`), SiLU parallelized with
  `par_ranges` (attention 0.34-1.31 s -> ~0.05 s). `prefill_with_snapshots`
  prefills in batch-64 chunks and captures snapshots post-hoc from the final
  KV prefix (`snapshot_state_at`), so snapshot boundaries no longer force
  16-token chunks. p2 55-token prompt: **4.73-5.18 s** loaded (profile: ffn
  3.45, qkv 0.78, wo 0.59, attn 0.05, other 0.05) vs b13565 llama **4.06-4.20 s**
  same window = **1.20x** (was 7.1-7.8 quiet / 10-11.5 loaded); p2 16-gen
  DFlash gen **2.41 s** (14/14), base gen 6.43 s (2.67x), wall 11.5 vs 12.4;
  prompt-lookup k8 gen 2.43 s (15/15); short prompt 1.27 s; image64 prompt
  15.2 s (wall 21.8 base / 30.7 DFlash, 2/2 accepted). Fixed `INF_MUSE_BATCH>16`
  worker-panic deadlock (old fallback OOB -> `MusePool` catch/re-raise;
  `muse_pool_panic_is_reported_not_deadlock`); snapshot smoke ignored test
  verifies chunked post-hoc logits/restore (<=2e-5) and single-token exact
  snapshot bytes/restore (<=1e-6). Limits: tiled vs many per-matrix rounding
  (~5e-6) amplifies to <=0.53 logit diff; greedy text parity vs llama on 4/5
  prompts (short = known b13565 anomaly), on `primes` tiled matches llama
  while many doesn't; 64x64 image token 4 flips 2991 (many) -> 51212 (tiled,
  base==DFlash); `INF_MUSE_TILED=0` restores old numerics. Details M6 §2.82 /
  `tools/ref/round78_handoff.md`.
- **Prompt at llama parity + serve snapshot regression (round 79)**: parallel
  Q8_K row quantization (`quantize_q8k_rows`, per-token jobs over the chunk for
  xq_norm/xq_attn/xq_ffn/xq_act; `quantize_q8k_rows_matches_single` test) and a
  hadd-tree epilogue in the tiled kernel (replaces 8 per-token hsums + scalar
  packing for full 8-token groups). Microbench m55 t16: **898 / 920 GFLOPS**
  (19968×6656 / 6656×19968; was 801/856 round 78, 517/471 many). p2 55-token
  prompt **3.91-4.12 s** vs same-window b13565 llama **4.06-4.07 s** =
  **~1.00x** (round 78 1.20x, round 77 loaded 1.65-2.2x); profile ffn
  2.88-3.03, qkv 0.66, wo 0.33-0.35, attn 0.04, other 0.05 s. p2 base 16-gen
  wall 11.7 s (prompt 4.15, gen 6.39, ids exact); DFlash k14 wall 10.8 s
  (prompt 4.33, gen 2.49, 14/14); prompt-lookup k8 gen 2.40 s (15/15); short
  prompt 1.27 s. **Serve reuse regression** (`r79_serve_regression.py`):
  `/v1/completions` same prompt first 4.13 s -> repeat 2.95 s (cached 6);
  `/v1/chat/completions` "Hello" 153-tok first 13.47 s -> repeat 3.09 s
  (cached 153) -> follow-up 178 tok / 153 cached 5.07 s; identical outputs.
  Tests engine **40 passed + 4 ignored**, gguf 7, model 1, serve 6, tokenizer
  2; flow 13 fast, gaps none. Residual optional work: prompt fusion polish
  (wq+wgate, ffn gate+up, SiLU in epilogue, Q4_K tiled K/V), DFlash
  memory/adaptive-k/serve spec, long-context & image snapshot tests, pool
  error as `Session::Err`, Vulkan Muse path. Details M6 §2.83 /
  `tools/ref/round79_handoff.md`.
- **Quiet-window parity + serve evidence (round 80)**: morning re-measure
  after 7.5 h idle: first p2 prompt run **cold 24.6 s** (10.7 GiB weights
  re-read from disk/page cache), then warm; 6-run median **4108.9 ms** vs
  same-window b13565 llama 4-run median **4087.0 ms** = **1.005x** (quiet
  window confirms round-79 parity). Fine `INF_MUSE_PROF2` timers split qkv
  (qproj 555-667 ms incl. Q4_K K/V), wo (wgemm 309-350) and ffn (fgu
  2003-2431, fdown 923-1187, silu 23-31, quantize 32-38, norms 4-6 ms).
  Q4_K×Q8_K AVX2 K/V kernel (`q4k_dot_q8k_avx2` + `gemm_q4k_q8k_batch`, fast
  test) is **opt-in** via `INF_MUSE_Q4K_Q8K=1`: it saves ~50-80 ms qproj but
  flips `primes` token 9 away from llama, so default stays f32 K/V (parity
  4/5: math/story/fox/primes exact; short known anomaly). Serve
  `--spec` works via model flags: DFlash2 p2 16-gen first 6.43 s / repeat
  6.08 s (reuse disabled while drafting), short 5.39 s; prompt-lookup p2
  first 6.73 s / repeat **2.40 s** (`cached_tokens: 55`). Serve image
  multi-turn: 64x64 first 26.72 s -> repeat **3.08 s** (cached 170) ->
  follow-up **5.16 s** (197/170), outputs identical to round 76. Ignored
  `dflash_long_ring_smoke` passes across the >2048 SWA ring wrap (base 2049;
  encode 2049 synthetic taps 6.36 s, draft 0.86 s, deterministic). Tests:
  engine **41 passed + 5 ignored**, gguf 7, model 1, serve 6, tokenizer 2;
  `flow` 13 fast, gaps none. Details M6 §2.84 / `tools/ref/round80_handoff.md`.
- **Muse ahead of llama + qwen35moe grouped MoE + Qwen4/Reddit/GitHub (round
  81)**: Muse tiled activation `q1b` changed from token-major (`[t][kdim]`,
  6.6 KiB strides per K-block) to block-major (`[b][t][256]`, contiguous token
  slices; bit-identical) -> p2 55-token prompt **3.38-3.43 s** vs same-window
  b13565 llama **4.09 s** = **1.19x faster** (short 1.18 vs 1.69 s = 1.44x;
  round 80 was 1.005x slower); DFlash k14 gen **2.03 s** (prompt 3.68,
  14/14), prompt-lookup gen 2.35 s (15/15), p2/base ids exact, parity 4/5.
  `INF_MUSE_TILE_R` (default 16). qwen35moe grouped routed MoE: fixed
  `moe_group_down_iq` IQ3_XXS decode (was IQ3_S layout), default on
  (`INF_Q35MOE_GROUP=0` disables) -> p2 prompt **1.92-1.97 s** vs llama
  b13413 **2.07 s** (1.05x faster), gen 0.66 vs 2.63 s (4.0x), total 1.79x;
  short/p2/MTP k4 exact. Qwen3-30B-A3B remains 5.6x prompt / 5.2x decode vs
  llama. Qwen4-35B-A3B still has no forward engine: reference run 0.45 tok/s
  (llama b13413), scout + 4-7 round plan in `docs/QWEN4_BRINGUP_PLAN.md`;
  not yet faster than llama. r/LocalLLaMA read via Wayback snapshots
  (`tools/ref/r81_reddit_scout.md`): Qwen4 GSQ-RCO quant/quality and
  llama.cpp #33626 findings; no Muse mentions. Published to
  `https://github.com/number782/inferdna2` (SHA-256 repo; 588 files 4.2 MB;
  author `number782 <number782@users.noreply.github.com>`; no personal
  usernames/emails/tokens; models/target/logs/binaries ignored). Details M6
  §2.85 / `tools/ref/round81_handoff.md`.
- **Qwen4 bring-up foundations (round 82)**: `Qwen4Config` parses
  `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0] and derives
  `kpool` 4; `mhc_head_mix` CPU reference added/tested (head mixer
  `output_hc_*`, no inject); `iq_extra_ty_code` + `extra_iq_table_bytes` +
  `dispatch_gemv_extra` added for IQ2_XXS/IQ2_XS/IQ1_M. Captured llama.cpp
  b13413 reference oracle: `The capital of France is` ->
  `[11751,13,561,6511,314,9338,369,524]`, logprobs, load 49.3 s,
  prompt 1255 ms/tok, decode 140.6 ms/tok (blk.40 ignored) in
  `docs/QWEN4_ORACLE.md`. Still no Qwen4 forward engine; plan in
  `docs/QWEN4_BRINGUP_PLAN.md`. Tests engine 43 + 5 ignored.
- **Qwen4-35B-A3B CPU forward works (round 83)**: new `qwen4_cpu.rs`
  (`Qwen4Cpu`) runs the full token graph on CPU (dense f32 weights 4,948 MiB;
  selected experts dequantized on demand; PLE/mHC/GDN/QSA/MoE/head mixer/
  Q6_K lm_head) and CLI `run` dispatches qwen4exp to it (greedy). Against the
  llama b13413 oracle `The capital of France is`: prompt ids
  `[760,6511,314,9338,369]` -> generated
  `[11751,13,561,6511,314,9338,369,11751]`; **steps 1-7 exact**, step 8
  top-2 near-tie (`11751` -0.980 / `524` -1.109 vs llama `524` -0.749 /
  `11751` -1.549). Timing: 28.0 s prompt (5 tok) + 39.0 s gen (4.87 s/step),
  load 2.4 s; llama `-t 16` prompt 391 ms/tok, decode 141 ms/tok. Working
  but ~13x/35x slower than llama → Vulkan Qwen4Engine + Runner/Session next.
  Oracle test ignored passes (75.3 s); tests engine 43 + 6 ignored, model 1;
  M6 §2.87 / `tools/ref/round83_handoff.md`.
- **Qwen4 CPU parallelized (round 84)**: row-parallel f32 matvecs
  (`INF_QWEN4_THREADS`, default ≤16), parallel mHC/head, 8-thread routed
  experts; bit-identical logits/ids. CLI oracle wall 70.3 -> **43.5 s**;
  prompt 28.0 -> **16.45 s**; gen 39.0 -> **23.76 s (2.97 s/step)**; stage
  profile attn 0.68, ffn+head 0.30, **MoE 2.41 s** (scalar expert dequant
  bound). Still ~8x/21x slower than llama `-t 16` (391/141 ms); GPU
  `Qwen4Engine` is the next required step. M6 §2.88 /
  `tools/ref/round84_handoff.md`.
- **Qwen4 GPU offload for MoE + head (round 85)**: new `qwen4_gpu.rs`
  (`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB VRAM
  scratch, resident Q6_K head + shared experts; routed/shared MoE and lm_head
  run through existing `gemv_*`/`gemv_iq_extra` kernels, host keeps
  mHC/GDN/QSA/PLE. Ids/logits unchanged (GPU oracle 24.1 s, 7/8 exact + 8th
  near-tie); prompt 5.66 s, gen **0.93 s/step** (CPU 2.97); stage profile:
  attn 0.72 s, ffn+head 0.15 s, MoE 0.15 s -> dense offload next.
  M6 §2.89 / `tools/ref/round85_handoff.md`.
- **Qwen4 faster than llama.cpp b13413 (round 86)**: dense projections on GPU
  (1,173 MiB resident), batched GEMVs (MoE 18 gate/up in one submit, 9 down in
  one; GDN qkv+beta, QSA 5 projections in one), 32-slot VRAM expert cache
  (1,444 MiB), GPU default (`INF_QWEN4_GPU=0` forces CPU). Default CLI oracle:
  ids unchanged; prompt 169-179 ms/tok vs llama `-t 16` 391.3 (2.2-2.3x),
  decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen 1.83-1.89 s vs
  2.95 s (1.56-1.61x); GPU oracle 14.2 s, CPU 46.5 s. M6 §2.90 /
  `tools/ref/round86_handoff.md`.
- **Qwen4 Runner/Session/CLI wiring (round 87)**: `Runner::Qwen4` +
  `Session::open_qwen4`; `run`, `bench`, `serve` and `chat` all work for
  qwen4exp (split GGUF, default GPU path; spec off only, full prompt replay;
  Qwen4 chat uses built-in ChatML fallback). Same-window vs llama b13413
  `-t 16`: prompt 2.65-3.2x, decode 1.30-1.33x, prompt+gen 1.85-2.08x;
  ids unchanged. M6 §2.91 / `tools/ref/round87_handoff.md`.
- **Qwen4 GDN/mHC GPU pipelines + PLE parallel + 64-slot cache (round 88)**:
  GDN layer in one submit (qkv/beta/conv/delta/gnorm/out, VRAM state), mHC
  read in one submit, PLE key/value parallel, cache 2,887 MiB. Oracle ids
  **8/8 match llama CPU-only** (`-ngl 0`); llama Vulkan (`-ngl 99`) differs
  at the step-8 near-tie (524). Timing: prompt 97-99 ms/tok, decode
  **98.8-100.1 ms/step** (10.0-10.1 t/s), total 1.28-1.30 s. **Baseline
  correction:** best llama here is CPU-only (`-ngl 0`): prompt 66-70 ms/tok,
  decode 104-109 ms/step, wall 1.13 s; `--spec-type draft-mtp` is wrong on
  this model. So vs best llama: decode **1.04-1.07x faster**, prompt 1.4x
  slower, prompt+gen ~1.13x slower — overall target still open. M6 §2.92 /
  `tools/ref/round88_handoff.md`.
- **Qwen4 GPU router + GPU PLE + load pre-warm (round 89)**: router F32 GEMV
  inside the ffn mHC submit; full PLE on GPU (key/value 83 MiB, conv as BF16
  pairs, state on device); load pre-warm (`prefill([0])` + reset). Ids
  **8/8 match llama CPU-only**; GPU-vs-CPU PLE maxdiff 1e-6; logits
  `17.591293 / 16.203794 / 16.121710 / 15.904132 / 15.318511`. Cold single
  query: prompt 94.6-95.1 ms/tok, decode **66.2-66.6 ms/step**, total
  **1.00-1.01 s**; warm: prompt 62.5-62.6 ms/tok, decode **55.4-55.5
  ms/step** (18.0 t/s), total **0.755-0.757 s**; serve warm wall ~0.77 s.
  Same-window llama CPU-only: `-t 8` prompt 68.49, decode 102.94 ms/tok,
  wall 1.103 s; `-t 16` prompt 66.33, decode 108.34 ms/tok, wall 1.134 s.
  Verdict: cold prompt 1.38-1.43x slower (cache misses); cold decode
  1.55-1.64x faster, cold total 1.09-1.13x faster; warm prompt 1.06-1.10x
  faster, warm decode 1.86-1.95x faster, warm total 1.46-1.50x faster; vs
  `-ngl 99` 4.8-7.4x/2.4-2.9x faster. **Goal complete.** M6 §2.93 /
  `tools/ref/round89_handoff.md`.
- **Qwen4 GPU-vs-GPU baselines, single-submit MoE + fused attention, lazy host
  dequant (round 90)**: GPU llama b13413 `-ngl 99 -t 16` and user-style
  `-ngl 42 -lm auto ... -ot "blk.11..40 ffn exps=CPU"` are equivalent (req0 wall
  3.19-3.25 s, prompt 433-444 ms/tok, decode 140.3 ms/step; warm req1 wall
  1.27 s, prompt 64.4-65.8 ms/tok, decode 140.1-140.3 ms/step; ids ending 524).
  Ours: MoE one submit (copies + gate/up + `silu_mul` + down); attn mHC+GDN/QSA
  one submit (`mhc_mix_dev`); lazy host dequant (host dense 0 MiB vs 4,948 MiB;
  load ~9.1 s). Cold `run`: prompt 419-512 ms (83.9-102.4 ms/tok, median ~99),
  decode **57.3-57.8 ms/step**, total 0.88-0.98 s. Warm `bench`: prompt
  270.6-273.7 ms (54.1-54.7 ms/tok, 18.3-18.5 t/s), decode **47.9-48.5
  ms/step** (20.6-20.9 t/s), total 0.66-0.70 s. Serve 0.936 s cold / 0.675 s
  warm. **Vs llama GPU: faster on every metric** (cold prompt 4.2-5.3x, warm
  prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm total 1.8-1.9x).
  Vs llama CPU-only: cold prompt 1.22-1.49x slower, cold decode 1.78-1.89x and
  cold total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x / 1.6-1.7x faster.
  Ids 8/8 match llama CPU-only. See also
  [docs/QWEN3.8_FLASH_NEXT.md](notes/QWEN3.8_FLASH_NEXT.md) (same family, larger;
  ~66-84 GB GGUF, not on disk; RAM/VRAM-tight here). M6 §2.94 /
  `tools/ref/round90_handoff.md`.
- **Qwen4 device residual + GPU combine/norms + fused QSA wo + fused head
  (round 91)**: `mhc_res` device-local (+host staging), HC/head norms cached on
  GPU, `mhc_combine` fused into next attn/ffn submit, QSA `wo` in combine+ffn
  submit, `finish_head` = combine + head mHC + lm_head one submit;
  `INF_QWEN4_PROF=1` per-token stage line (traced: attn 26.7, moe 12.8, ffn 9.0,
  head 2.25, ple 1.1 ms). Cold `run`: prompt 421-498 ms (84-100 ms/tok), decode
  **55.3-55.6 ms/step**; bench run0 prompt 409.7 ms; warm: prompt 259.9-260.3 ms
  (52.0-52.1 ms/tok, 19.2 t/s), decode **46.1-46.2 ms/step** (21.7 t/s), total
  ~0.629 s; serve 0.917 s cold / 0.648 s warm. Vs llama GPU: cold prompt
  4.3-5.4x, warm prompt 1.24-1.27x, decode 2.5-3.0x, cold total 3.4-3.7x, warm
  total ~2.0x faster. Vs llama CPU-only: cold prompt 1.22-1.50x slower; cold
  decode 1.85-1.96x / cold total 1.15-1.30x faster; warm prompt 1.27-1.32x,
  decode 2.23-2.35x, total 1.75-1.80x faster. Ids 8/8. M6 §2.95 /
  `tools/ref/round91_handoff.md`.
- **Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN (round 92)**:
  `gdn_blk_dev`/`wo_out`/`moe_out_dev` + combine sets; ffn mixed stays in
  `mhc_mix_dev` for router + MoE; `silu_mul_multi` (9-way) and `moe_reduce_mix`
  (weighted sum + shared sigmoid gate, shared gates on GPU); expert `gate|up`
  contiguous -> one `[2*ff]` GEMV each (8 vs 16); `gdn_mix_pipe(..., ffn_mats)`
  fuses GDN attn+combine+FFN+router (30 fewer submits). Warm: prompt
  234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode **41.7-42.0 ms/step**
  (23.8-24.0 t/s), total ~0.577 s; cold: prompt 384-464 ms (77-93 ms/tok),
  decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve 0.849 s
  cold / 0.576 s warm. Vs llama GPU: 4.7-5.8x cold prompt, 1.37-1.40x warm
  prompt, 3.34-3.36x decode, 3.6-4.1x cold total, 2.19-2.21x warm total. Vs
  llama CPU-only: cold prompt 1.12-1.40x slower, cold decode 2.0-2.1x / total
  1.25-1.43x faster; warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. Ids 8/8.
  M6 §2.96 / `tools/ref/round92_handoff.md`.
- **Qwen4 GEMV small-in_dim lane utilization (round 93)**: Q8_0 mHC up
  (in_dim=256) 4 rows/wave instead of 8/32 lanes; IQ/IQ-extra MoE down
  (in_dim=512) 2 rows/wave instead of 16/32 lanes. Warm prompt 227.9-229.8 ms
  (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode **40.6-41.0 ms/step** (24.4-24.6
  t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode 50.5-55.0 ms/step,
  total 0.80-0.87 s; serve 0.847/0.561 s. f16 mHC experiment regressed
  (246 ms/43.5 ms, logits drifted) and was reverted. Vs llama GPU: 4.7-5.8x
  cold prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode. Vs llama CPU-only:
  cold prompt 1.11-1.38x slower; cold decode 1.87-2.14x / total 1.27-1.41x
  faster; warm 1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster. Ids 8/8. M6 §2.97 /
  `tools/ref/round93_handoff.md`.
- **Qwen4 MTP / GPU prompt-batching assessment (round 94)**: documented in
  `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; not implemented. `blk.40` is a
  complete MTP QSA+MoE layer (29 tensors; Q4_K attn/MoE/mHC + nextn
  eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2–3.7 ms, but sequential
  verify costs 40.8 ms/token, so MTP needs a batched k=3–4 verify with GDN/QSA
  state snapshot/rollback and a 41st-layer engine (3–5 rounds, expected
  1.2–1.35× greedy decode). Prompt batching needs the same batched forward.
  Probes rejected: BF16 PLE key/value (no gain, reverted), Q4_K r4 variants
  (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> r4 not a limiter). Baseline unchanged
  from round 93. M6 §2.98 / `tools/ref/round94_handoff.md`.

Round 95 (Muse-Glimmer layer offload): `--ngl` default 31 auto; first 31/52
layers + Q5_K head on Vulkan; decode 450-460 -> 247-259 ms/step, bench
278-281 vs 535-547 ms/tok; fallback 27 layers + CPU head under VRAM pressure
(326-334 ms/tok); llama -ngl 31 200-216 ms/step; ids exact; M6 §2.99,
`docs/MUSE_LAYER_OFFLOAD.md`, `tools/ref/round95_handoff.md`.

Round 96 (Muse hybrid tuning): 2-row IQ3_XXS LDS GEMV; greedy VRAM fit (default
31+GPU head, `--ngl 40` max layers); AVX2 attention; Q8_K-aligned GPU
activations; bench 234-237 ms/tok vs 414-424 CPU when VRAM free (1.78x), 362-405
vs 489-519 under VRAM pressure (1.32x); default 31 ids exact on short/p2/24-gen;
`--ngl 40` flips near-ties; M6 §2.100, `round96_handoff.md`.

Round 112 (femto-mini-1.0_26B / `inkling2_loop` CPU reference; prompt1 8/8 +
"Hello" 16/16 greedy ids exact vs patched llama.cpp oracle; logits r=0.99997):
new `inf-gguf` PTQ1_0 (type 143: 128-weight/28-byte ternary blocks, 5/4 trits
per byte, f16 amax) dequant; `Inkling2Config`/`PrismConfig` (24 layers, loop
core 6..17 x3 = 48 slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at
5/11/17/23, rel bias/sinks/qk+rel clips, shortconv k=4, depth mix, loop control
MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30, vocab 200058; prism
Hadamard per-weight blocks 32/256/1024, signs 1152/2304/3072, 193 folded incl.
attn_rel + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no
BOS, reasoning_effort 0.9; `femto_prism.rs` (Sylvester/FWHT, forward `H(D x)`,
inverse `D(H z)`); `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto`
full f32 token-by-token reference (per-slot KV/conv, snapshots <=256). Oracle:
locally patched llama.cpp master 70138320 (upstream lacks these prism fields) —
prompt1 ids `[152717,13,68014,371,151451,149879,151194,149884]`, Hello 16/16,
chat start `[200001,200008]`; first-step logits mean|diff| 0.028, top-20 20/20
(residual = oracle q8_0 expert activation quantisation). Tokenizer probes
match. CPU only (~4.3 s/token warm 16 threads; cold first prefill ~125 s); no
Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware. Tests: engine
58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. M6 §2.116,
`round112_handoff.md` (details `tools/ref/femto_oracle.md`,
`round112_femto.md`).

Round 111 (Qwen4 prompt-prefix reuse via full-state snapshots; `cached_tokens`
17/17, 64/90, same content):
`Q4SN` v1 in `qwen4_gpu.rs`/`qwen4_cpu.rs`: header + tokens + GDN conv/delta
per recurrent layer (30 x 2 MiB delta + 2.9 MiB conv) + PLE conv history +
QSA K/V cells `0..pos` + completed pooled blocks + 4-cell raw ring per QSA
layer; 16 MiB host-cached staging. `Runner`/`Session` snapshot hooks (removed
Qwen4 `reuse=0`); support only when GPU MoE + GPU QSA state active (host
fallback modes replay). Save ~40 ms / restore ~15 ms; snapshot ~67 MiB short
prefix (~270 MiB at 16k). Serve (ctx 4096, q8, temp 0): identical prompt ->
`cached_tokens=17`, prompt 0 ms, total 315 vs 1199 ms, same content; turn2 ->
`cached_tokens=13/40`, 1264 vs fresh 2057 ms, same `"Berlin"` answer;
long-prefix -> `cached_tokens=64/90`, 1060 vs 3400 ms, `"Rome."` identical.
Logits/ids unchanged. Limits: re-tokenized assistant text stops LCP at the
header boundary; GDN state dominates snapshot size/time. M6 §2.115,
`round111_handoff.md`.

Round 110 (GQA-shared attention experiment + sparse >2051 end-to-end):
`shaders/qsa_attend_gqa.comp` (2 WGs, 8 wave32 subgroups, shared-decoded K/V,
online softmax, q8 only) + `qsa_attend_gqa` kernel / `gqa_set` /
`INF_QWEN4_QSA_GQA=1|auto` (default off: 16-WG is faster on RX 6600M). Kernel
cross-check <=3.7e-7 dense n=600, 8.4e-7 sparse vs CPU; slower at every tested
n (2.82 vs 2.33 ms at n_sel 2041; 39.8 vs 35.5 ms decode at 2058 tokens).
2058-token prompt (ctx 4096): host f32 QSA 127.3 s/96.5 ms, GPU q8 60.5 s/
35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; greedy ids identical
`[561,6511,314,9338,369,11751,13,561]`; raw logits 0.1-0.5 apart (long-prefix
sensitivity). M6 §2.114, `round110_handoff.md`.

Round 109 (QSA K/V history q8_0; f16 selectable):
K/V row = 8 blocks x (f32 scale + 32 signed int8) = 72 words; cell 144 words
(576 B/buffer); `qsa_prep`/`qsa_attend`; f16 variants kept as
`qsa_prep_f16.comp`/`qsa_attend_f16.comp`, `INF_QWEN4_QSA_KV=f16` (near
lossless). State 200 MiB @16k / 400 @32k, cache 87/82 slots (was 340/83 and
680/75 f16; 660/76 and 1320/59 f32). Greedy ids exact (8/24/48-gen, 30-token
prompt); q8 logits -0.018/-0.031/-0.033 vs f32 short context; bench dense
9.68e-4, sparse 6.41e-7; 48-gen 33.0-33.2 vs host 34.2-34.5 ms. M6 §2.113,
`round109_handoff.md`.

Round 108 (QSA K/V history f16 at write time):
K/V history packed half2; indexer pool f32. State 660 -> 340 MiB @16k (cache
76 -> 83 slots), 680 MiB/75 @32k; logits drift ~1.3e-4; greedy ids exact
(8/24/48-gen; 30-token prompt); bench dense 1.20e-4, sparse 2.38e-7; 48-gen
32.8-32.9 vs host 34.3 ms. M6 §2.112, `round108_handoff.md`.

Round 107 (QSA attention on GPU + one wait per token; ids exact, logits ~4e-6):
`shaders/qsa_prep.comp` (7 bindings, 32 B push: raw-key ring/block
mean+RMSNorm+RoPE pool, indexer q rows, K norm+RoPE, V, q_n + sigmoid gate;
host-precomputed `theta^(-2j/64)` freq buffer), `qsa_select.comp` (3
bindings, 20 B push: dense `sel=0..n-1` for n_cells <= 2051; sparse indexer
scores + parallel rank top-512 pools + tail), `qsa_attend.comp` (5 bindings,
16 B push, grid 16: GQA 8, hd 256, scale 0.0625, sigmoid gate -> device
`qsa_attn`); `wo_qsa_set`; `qsa_layer_gpu` (one deferred ring submit per QSA
layer); `write_residual_deferred` + `ple_pipe_deferred` -> only `finish_head`
waits. QSA f32 K/V 40 KB/token -> 660 MiB at ctx 16384; `open_with_ctx`
auto-shrinks cache 90 -> 76 slots (ctx 4096 -> 88, 2048 -> 90, 32768 -> 59);
`INF_QWEN4_HOST_QSA=1` or ctx>32768 -> r106 host attention. 48-gen
**32.3/32.4 vs 34.0/34.2 ms** r106 default (host cache76 33.6); prompt 284 vs
288 ms. Greedy ids exact 8/24/48-gen; `gpu==host` 48 ids; 30-token prompt
16-gen identical; logits 17.591297/16.203794/16.121712 vs 17.591293/
16.203793/16.121712. Ignored `qsa_gpu_bench`: dense 6e-8, sparse 2100-cell
2.8e-7, sel sets equal. `--ctx 512` 48-gen ids equal; trace old 280 lines;
`INF_QWEN4_HOST_MOE=1` bit-exact. Tests: engine 45 + 13 ignored, gguf 7,
model 1, serve 6, tokenizer 2. M6 §2.111, `round107_handoff.md`.

Round 106 (GPU-decided MoE + deferred GDN/QSA-ffn; ids exact, logits 2-3e-6):
`shaders/moe_select.comp` (256-thread top-8, lane-0 softmax/DLD/CPU-LRU-
equivalent cache update, 64-word meta/layer), `moe_cache_copy.comp` (device
arena->cache uvec4 fill for misses; 7.0-7.25 GB/s; arena imported
`STORAGE_BUFFER`), `gemv_iq_gateup_dev`/`gemv_iq_down8_dev`/
`gemv_iq_extra_batch_dev` (from `gen_dev_moe.py`; meta offsets/n_used, grid
z=8), `moe_reduce_mix_dev`; `router_dev`, `moe_meta`, device cache LRU
state, 8-slot async ring; `record_moe_gpu`, `gdn_layer_gpu` (one deferred
submit per GDN layer), `qsa_ffn_moe_gpu` (deferred; QSA host attention still
syncs); syncs/token ~51 -> ~13. 48-gen **33.7/34.3 vs 35.5/35.9 ms** host
r105 (also 33.9-34.2 vs 35.2-36.7); prompt neutral 289-292 ms (copy-bound:
320 cold misses = 432 MB; steady 20-65/token on 90 slots). Greedy ids exact:
`[11751,13,561,6511,314,9338,369,11751]`; 24-gen ids identical; logits
17.591293/16.203793/16.121712 vs 17.591295/16.203796/16.121712 (GPU exp vs
CPU expf; ws <= 1.49e-8). `INF_QWEN4_HOST_MOE=1`/trace keep bit-exact r105
path; `INF_GPU_POLL=0` ids exact; `INF_QWEN4_DLD=6` works; `INF_QWEN4_MOE_STATS=1`
miss counts. New ignored test `qwen4_select_copy_bench`. Tests: engine 45 +
12 ignored, gguf 7, model 1, serve 6, tokenizer 2. M6 §2.110,
`round106_handoff.md`.

Round 105 (8-row routed-down batch + fixed shared Q8 fusion + deferred MoE):
`shaders/gemv_iq_down8.comp` (gen_down8.py; 8 rows/wave = 2 halves x 4 rows,
x slice reused, 17 u32 push, grid ceil(out/64) x n_exp; 0.054 -> 0.036 ms/layer,
~0.9 ms/token; `INF_QWEN4_NO_DOWN8=1`); `gemv_q8_gateup` low-register rewrite
(0.036 -> 0.018 ms/layer); deferred MoE submit (`moe_cmd`/`moe_fence`/
`moe_pending`; `moe()` records into moe_cmd, `submit_async`; next pipe's
marker/fence wait orders it on the compute queue; next moe resets fence;
`INF_QWEN4_MOE_DEFER=0` sync; trace disables defer; `moe_gate_dispatch(cmd)`):
48-gen defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms; prompt 144.7 vs 157.5;
exact logits/ids, 24-gen exact, poll-off exact. mHC fusion (`mhc_down_lo`,
`mhc_up_mixed`) tried and reverted (slightly slower: 0.0164 vs 0.0160/0.0151
ms/stage). New ignored microbench `qwen4_moe_kernels_bench`. Tests green:
engine 45 + 11 ignored, gguf 7, model 1, serve 6, tokenizer 2. M6 §2.109,
`round105_handoff.md`.

Round 104 (Qwen4 fused GDN delta+gnorm + fused gate+up+SwiGLU; exact, small):
`shaders/q4_delta_gnorm.comp` (delta+gnorm, 7 bindings, 36 B push, 30 GDN
layers; `INF_QWEN4_GDN_OLD=1`), `shaders/gemv_iq_gateup.comp` (generated by
`tools/ref/gen_gateup.py`; grid x=ceil(ff/8), z=expert, 64 B push) and
`shaders/gemv_q8_gateup.comp` (shared Q8_0; 16 B push); sets
`moe_gateup_iq_set`/`shexp_gateup_set`; fused for 30/40 IQ layers (IQ3_S 18,
IQ2_S 9, IQ3_XXS 3; extra-IQ 10 old path; `INF_QWEN4_NO_GATEUP_FUSE`).
Exact logits/ids; A/B: gate/up 38.3/38.2/38.1 vs 38.3/38.3/38.4, GDN 38.7/38.3
vs 38.8/38.8, combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms (~0.1-0.3 ms).
Negatives: LFU identical misses (reverted), decay-write recompute 1-2 ulp
(rejected). NODMA DMA ~6.0 ms/token; non-DMA MoE small-kernel row work; GDN
near DRAM floor. GDN/mHC burst bench added. Tests green: engine 45 + 10
ignored, gguf 7, model 1, serve 6, tokenizer 2. M6 §2.108,
`round104_handoff.md`.

Round 103 (Qwen4 GPU submit polling + opt-in DLD): `PollSync` in engine lib
(appends memory barrier + 1-thread `WRITE_VALUE` marker to 16 B device-coherent
host-visible u32; submit once; `submit_poll_wait` then fence; fallback
`INF_GPU_POLL=0`/unsupported; one timeout disables). All 11 Qwen4 compute
submits use it -> 48-gen poll 38.6/39.0/38.9/39.6 vs fence 42.0/41.6/42.4/43.2
ms (~3.5 ms/token, 8%); prompt 157.5 ms; ids/logits exact. Muse poll neutral
(232/252 vs 229/243) and reverted. `INF_QWEN4_DLD=k` (1..7) opt-in lossy:
top-k of 8 renormalized, GPU reduce push `n_used=ids.len()`; DLD6 37.2 ms but
diverges at token 5 / loops; default off. `INF_QWEN4_MOE_NODMA` (timing only)
-> ~6 ms/token DMA. `muse_gemv_bench` burst mode (`INF_MUSE_GPU_BENCH_BURST`):
true kernel times Q8_0 12288x2048 0.133 ms/201 GB/s, IQ3_XXS ffn 0.385/132,
Q4_K 0.495/151; expert gate/up 0.008-0.013 ms, down 0.008-0.009, Q8_0 shared
0.009-0.010. Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6,
tokenizer 2. M6 §2.107, `round103_handoff.md`.

Round 102 (batched expert GEMV for Qwen4 MoE + DMA findings): `gemv_iq_batch`
(grid z = expert; w0..w7 byte offsets, x_base/x_stride vec4, o_base/o_stride
float; 68 B push) and `gemv_iq_extra_batch` (64 B push, +extra table), both
transformed from the 1-expert kernels (bit-identical per row); Qwen4 prebuilds
4 batch sets and `moe()` runs 8 routed gate/up in one launch and 8 routed down
in one launch (19 -> 7 GEMV launches/layer; `INF_QWEN4_NO_MOE_BATCH=1`
fallback; trace gate_disp/down_disp/miss). ids/logits exact; 24-gen ids
identical batch/no-batch; 48-gen 42.2/42.0 vs 42.4/42.6 ms (~0.4 ms gain, ~1%).
Slot sweep 16-gen slots 90/24/8/1 = 44.9/52.4/71.0/93.6 ms -> expert DMA
~6.5 GB/s PCIe, steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; MoE
non-DMA ~14 ms is small-kernel GPU + per-layer sync (launches only ~1-2 us).
Bench adds expert shapes (gate/up 1024x2048 0.067-0.071 ms; down 2048x512
0.058 ms; Q8_0 512x2048 0.065 ms). Next: split cache buffers >4 GiB u32 cap,
fused gate+up+SwiGLU, transfer-queue down-copy overlap, GDN fusions, DLD.
Tests green: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2.
M6 §2.106, `round102_handoff.md`.

Round 101 (Q4_K 256-WG + Qwen4 GDN transpose + adaptive expert cache): Q4_K r4
256-thread WG (8 waves x 4 rows, 32 rows/WG, bit-identical): bench 0.678 ->
0.619 ms, 110.3 -> 121.1 GB/s (+9.8%); wk 0.127 -> 0.094 ms. Q5_K 2/4-row
negative (ffn 0.887 -> 1.003/1.280 ms, head 8.45 -> 9.02/12.58 ms; reverted,
1-row stays 102.5-103.5 ffn / 109.5-111.1 head GB/s). Bench additions: Q8_0
12288x2048 132.5 GB/s; Q6_K 2048x4096 64.7; IQ4_XS 12288x2048 68.9; BF16
2048x2048 30.9. Muse r98b_verify all: short16 221.3 ms/step (CPU 410.3 ->
1.85x), 24-gen 221.0, p2 226.9, lookup 14/14 2934.3 ms, DFlash k14 14/14
2034.5 ms; ids exact. Qwen4: GDN state transposed `[layer][hv][i][j]` in
q35_delta/q35_delta_ck/q35_delta_restore (coalesced; same per-thread math ->
bit-identical): GDN 25.0 -> ~13.0 ms, decode 57.1 -> 45.6 ms (8 gen; prompt 225
-> 169 ms), 48-gen 42.5 ms; ids/logits exact. Adaptive expert cache: slots from
VK_EXT_memory_budget minus 512 MiB reserve, capped <4 GiB (u32 MatRef.off) =
90 slots on 8 GiB; INF_QWEN4_CACHE_SLOTS override; table-only upload via
`upload_bytes_at`; 90 vs 64 slots 42.5 vs 42.6 ms over 48 gen (neutral) -> MoE
~20 ms is ~570 small GEMV launches/token, not DMA; batched expert GEMV next.
Tests: engine 45 + 10 ignored, gguf 7, model 1, serve 6, tokenizer 2. M6
§2.105, `round101_handoff.md`.

Round 100 (research-derived IQ3_XXS SoA + 256-thread WG, `llm.asm`): Muse
IQ3_XXS rows repacked in place to `[d][qs][gas]` (same bytes), `gemv_iq3_soa`
256-thread WG (8 waves, 2 rows/wave sharing x, tables once/WG, 2 u32 q3 + 1 u32
aux loads per 32 weights; bit-identical, ignored test `muse_iq3_soa_matches_generic`);
generic `gemv_iq` also 256-WG (grid updated). Bench N=200 generic -> SoA:
gate/up 0.467 -> 0.407 ms (109.0 -> 124.9 GB/s), down 0.509 -> 0.404 ms (100.0
-> 126.0 GB/s), wq 0.161 -> 0.146; m0 copy 125.77 GB/s -> IQ3_XXS read at
ceiling. Default 31+GPU head: short16 225.7 ms/step (CPU 410.6, 1.82x; ids
exact), 24-gen 222.8, p2 231.2; 220 tokens prompt 12.04 s, steps
224.8/231.4/236.6; lookup 14/14 2957 ms; DFlash k14 14/14 2050 ms; ffn 155-180
(was 170-193). Qwen4 re-verified exact after generic IQ 256-WG: ids/logits
unchanged, 57.1 ms/step vs 60.0. Tests: engine 45 + 10 ignored, gguf 7, model 1,
serve 6, tokenizer 2. Swap: rerun `INF_MUSE_GPU_BENCH_SOA=1`, test 4 rows/wave.
M6 §2.104, `round100_handoff.md`.

Round 99 (Muse ring wrap + delta KV sync): ~2160-token p2 x40 prompt at ctx
4096 (SWA ring wrap): hybrid prompt 136.4 s, steps 332.8/277.7/283.1 ms vs
CPU-only prompt 155.1 s, steps 464.2/457.5/461.9 = 1.62x steady, ids
`[200007,200022,140680,328]`; ring prompt-lookup (k4, 12 gen) first decode step
327.9 ms (full 2161-token sync) then 271.8-289.5 ms (delta sync of accepted
draft rows); 5 drafted/1 accepted, greedy exact; 2k+ costs +12 ms GPU attention
(qkv 60.6 vs 48.5) and +15 ms CPU-layer host attention (34.5 vs 19.8). Swap
readiness: device scoring picks RX 6600 XT, VRAM fit dynamic; XT ~2x GPU read
ceiling expected automatically. Preview: `--ngl 40`=38+CPU head at ctx 2048
gives 226.1/219.3/220.9 ms/step (short/p2/24-gen; ~8% faster than default;
short/p2 exact, 24-gen token 18 flips). ds4 research report.
M6 §2.103, `round99_handoff.md`.

Round 98 (Muse batched KV sync + parallel host path + metric fix): `upload_kv_all`
(one staging buffer + one transfer submit; SWA ring ranges; sync 1k ~20-24 ms vs
~130 ms, first step 280 vs 256 steady, 220-token ~12-19 ms), `attention_par`
(bit-identical head split; 1k attn 31-35 -> 19-20 ms), parallel CPU-layer SiLU,
`decode_steps` metric fix (round-97 numbers restated: short16 272-280, 24-gen
265, DFlash 2563, long 316.4 vs CPU 437.9; ratio unchanged). Quiet window:
short16 238.5 ms/step (CPU 409.1, 1.71x), 24-gen 241.0, p2 238.8, DFlash
2009 ms vs CPU-only 2017 ms, lookup 14/14; bench 239-242 vs CPU 411.5 ms/step;
220 tokens 227-250 vs CPU 412-414; 970 tokens prompt 55.02 vs 55.33 s, steps
256-280 vs CPU 423-428 (1.60x), ids match; llama quiet ref 633.7/200-216.
Negative: GPU unpack/sign-table (0.565 vs 0.476 ms), db hoist (0.497), CPU
gather/pair (no gain). GPU ceiling ~105-112 GB/s (llama/llm.asm desktop 6600
197-218). Research: `r99_research_llm_asm.md`, `r99_research_aidevgen.md`,
`r99_research_prior_art.md`. M6 §2.102, `round98_handoff.md`.

Round 97 (Muse GPU attention + VRAM KV): `muse_qkprep`/`muse_attn` in one submit
per layer; VRAM KV per layer (SWA ring/full) + host KV canonical; dual path
(host attention < 64 tokens, GPU above) keeps short/p2/24-gen/DFlash ids exact;
long ctx ~970 tokens hybrid 237 vs CPU 328 ms/step (1.38x), ids match; head-first
fit restores 31 + GPU head; bench 233-250 vs 417-458 ms/tok; M6 §2.101,
`round97_handoff.md`.

- **Muse-Glimmer layer offload (round 95)**: `--ngl` (default 31 with automatic
  fallback; `0` = CPU-only) runs the first `ngl` decoder layers' projections/FFN
  and the optional Q5_K head on Vulkan; the rest stay on AVX2. `muse_gpu.rs`
  packs each layer into one 185.8 MB VRAM buffer; IQ3_XXS GPU GEMV tables moved
  to LDS (~107 GB/s). Decode 450-460 -> **247-259 ms/step** (run, VRAM free) and
  bench 278-281 ms/tok vs 535-547 CPU; under ~2.3 GiB desktop VRAM the auto split
  falls back to 27 layers + CPU head (326-334 ms/tok); prompt unchanged; llama
  b13171 `-ngl 31` is 200-216 ms/step. Greedy ids exact (short, 24-gen, p2
  DFlash); prompt-lookup 15/15; DFlash p2 14/14 but verify-CPU slower than
  CPU-only; Qwen4 oracle re-verified after the shared IQ3_XXS shader change.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.99 / `tools/ref/round95_handoff.md`.

- **Muse hybrid tuning (round 96)**: 2-row IQ3_XXS GEMV with LDS tables (~106
  GB/s on FFN matrices), greedy VRAM fit (default 31 + GPU head; `--ngl 40` max
  layers), AVX2/FMA attention (long ctx CPU attention 57 -> 37 ms, hybrid 300 ->
  238 ms), Q8_K-aligned GPU activations. Bench with VRAM free: CPU 414-424 vs
  default **234-237 ms/tok** (1.78x) and `--ngl 40` 230-239 (1.80x); under
  desktop VRAM pressure 19 layers + CPU head 362-405 vs 489-519 (1.32x). Default
  31 matches CPU ids on short 16/p2/24-gen; DFlash 14/14; `--ngl 40` flips
  near-ties (r97_scan.py). Long ctx ~220: CPU 438-455 vs hybrid 250-270 ms/step.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.100 / `tools/ref/round96_handoff.md`.

- **femto-mini-1.0_26B (`inkling2_loop`) CPU reference (round 112)**: PTQ1_0
  type-143 loader/dequant, Inkling2 config + prism Hadamard folding,
  tokenizer `inkling2`/`ignore_merges`, full f32 reference (loop x3, 48 slots,
  rel-bias/sink/clip attention, shortconv, depth mix, loop control, sigmoid
  MoE + SiTU, softcap/unpad). Validated vs locally patched llama.cpp master
  70138320 oracle: prompt1 8/8 and "Hello" 16/16 greedy ids exact, logits
  r=0.99997. CPU only (~4.3 s/token); no Vulkan/serve/vision yet.
  `docs/MUSE_LAYER_OFFLOAD.md` (round 112), M6 §2.116 / `round112_handoff.md`.

- **Qwen4 prefix reuse + QSA K/V f16/q8 + sparse/GQA validation (rounds 108-111)**:
  QSA K/V history f16 (340 MiB @16k) -> q8_0 (200 MiB @16k, 400 @32k; cache
  87/82 slots); `INF_QWEN4_QSA_KV=f16` near-lossless mode; GQA-shared kernel
  validated but slower (env opt-in); 2058-token sparse end-to-end ids identical
  (GPU q8 35.5 vs host 96.5 ms/step); Qwen4 `Q4SN` full-state snapshots +
  Session prefix reuse (`cached_tokens` 17/17, 13/40, 64/90; same content;
  save ~40 ms/restore ~15 ms). `docs/MUSE_LAYER_OFFLOAD.md` (rounds 108-111),
  M6 §2.112-2.115 / `round108..111_handoff.md`.

- **Qwen4 QSA attention on GPU + one wait per token (round 107)**: QSA
  prep/select/attend on GPU, whole QSA layer deferred, residual+PLE deferred;
  48-gen 32.3/32.4 vs 34.0/34.2 ms (~1.7-1.9 ms/token); greedy ids exact
  (8/24/48-gen), logits drift ~4e-6; QSA K/V 660 MiB at ctx 16384 (cache
  90 -> 76 slots); `INF_QWEN4_HOST_QSA=1` fallback. `docs/MUSE_LAYER_OFFLOAD.md`
  (round 107), M6 §2.115 / `tools/ref/round111_handoff.md` (also round108-110 handoffs).

- **Qwen4 GPU-decided MoE + deferred GDN/QSA-ffn (round 106)**: top-8 +
  softmax + cache LRU + cache fill on GPU; GDN and QSA-ffn deferred;
  48-gen 33.7/34.3 vs 35.5/35.9 ms (~2 ms/token); greedy ids exact, 24-gen
  exact; logits drift 2-3e-6 (GPU exp); host fallback bit-exact.
  `docs/MUSE_LAYER_OFFLOAD.md` (round 106), M6 §2.110 /
  `tools/ref/round106_handoff.md`.

- **Qwen4 down8 + shared-Q8 fix + deferred MoE submit (round 105)**: exact;
  down 0.054 -> 0.036 ms/layer (~0.9 ms/token), shared fusion fixed 0.036 ->
  0.018, deferred MoE ~1.4 ms/token (48-gen 35.1/36.5/37.3 vs 37.7/37.8/38.7
  sync; prompt 144.7 ms); mHC fusion negative and reverted; microbench added.
  `docs/MUSE_LAYER_OFFLOAD.md` (round 105), M6 §2.109 /
  `tools/ref/round105_handoff.md`.

- **Qwen4 fused GDN delta+gnorm + fused gate+up+SwiGLU (round 104)**: exact
  fusions (`q4_delta_gnorm`, `gemv_iq_gateup`, `gemv_q8_gateup`); 30/40 layers
  5 kernels/2 barriers vs 7/3 -> ~0.1-0.3 ms only (DMA ~6 ms, small-kernel row
  work, GDN near DRAM floor). LFU/decay-write negatives. Burst bench adds Qwen4
  GDN/mHC shapes. `docs/MUSE_LAYER_OFFLOAD.md` (round 104), M6 §2.108 /
  `tools/ref/round104_handoff.md`.

- **Qwen4 GPU submit polling + opt-in DLD (round 103)**: `PollSync` coherent
  marker polling replaces fence waits in all Qwen4 compute submits -> 48-gen
  42 -> ~39 ms/step (~8%, exact); prompt 157.5 ms. Muse poll neutral, reverted.
  `INF_QWEN4_DLD` opt-in lossy DLD (37.2 ms, diverges; default off); bench burst
  mode gives true kernel times. `docs/MUSE_LAYER_OFFLOAD.md` (round 103),
  M6 §2.107 / `tools/ref/round103_handoff.md`.

- **Qwen4 MoE batched expert GEMV + DMA findings (round 102)**: grid z =
  expert batch kernels for IQ/extra-IQ routed experts (bit-identical; 19 -> 7
  GEMV launches/layer) -> 48-gen 42.6 -> 42.2 ms (~1%); ids/logits exact.
  Slot sweep proves expert DMA (~6.5 GB/s PCIe, ~7.6 ms/token at 90 slots) is
  the MoE limiter; next split cache >4 GiB u32 cap (~125 slots), fused
  gate+up+SwiGLU, down-copy overlap. `docs/MUSE_LAYER_OFFLOAD.md` (round 102),
  M6 §2.106 / `tools/ref/round102_handoff.md`.

- **Q4_K 256-WG + Qwen4 GDN transpose / cache (round 101)**: Q4_K r4
  256-thread WG (bit-identical; 110.3 -> 121.1 GB/s); Q5_K 2/4-row negative
  (reverted); Qwen4 GDN state transposed coalesced (25 -> ~13 ms) -> decode
  57.1 -> 45.6 ms, prompt 225 -> 169 ms, ids/logits exact; adaptive cache 90
  slots/8 GB neutral vs 64; MoE ~20 ms = ~570 GEMV launches -> batched expert
  GEMV next. `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.105 /
  `tools/ref/round101_handoff.md`.

- **Muse SoA IQ3_XXS + 256-thread WG (round 100)**: research-derived
  (`llm.asm`) zero-size IQ3_XXS SoA repack + 256-thread WG; generic IQ kernel
  also 256-WG. Bit-identical ignored test `muse_iq3_soa_matches_generic`; bench
  gate/up 109.0 -> 124.9 GB/s, down 100.0 -> 126.0 GB/s (=125.77 copy ceiling);
  short16 225.7 ms/step (CPU 410.6, 1.82x; ids exact), 24-gen 222.8, p2 231.2;
  Qwen4 exact 57.1 ms/step. `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.104 /
  `tools/ref/round100_handoff.md`.

- **Muse ring wrap + delta KV sync (round 99)**: ~2160-token p2 x40 at ctx
  4096 (ring wrap live): hybrid 136.4 s prompt / 278-333 ms steps vs CPU-only
  155.1 s / 458-464 ms (1.62x), ids exact; `upload_kv_all(from, pos)` delta sync
  after spec verify (ring lookup first decode 328 ms full sync, later 272-290 ms
  delta; greedy ids exact). 2k+ costs +12 ms GPU attention, +15 ms CPU-layer
  host attention. Swap readiness verified (6600 XT auto-selected, dynamic VRAM
  fit, no 6600M constants); XT expected ~2x GPU read automatically.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.115 / `tools/ref/round111_handoff.md` (also round108-110 handoffs).

- **Muse batched KV sync + parallel host path (round 98)**: `upload_kv_all`
  (one HOST_CACHED staging buffer + one transfer submit; SWA ring ranges; 1k
  sync ~20-24 ms vs ~130, first step 280 vs 256 steady), `attention_par`
  (bit-identical head split, 1k attn 31-35 -> 19-20 ms), parallel CPU-layer
  SiLU, `decode_steps` metric fix (round-97 restated: short16 272-280, DFlash
  2563, long 316.4 vs CPU 437.9). Quiet window: short 238.5 vs CPU 409.1
  (1.71x); 970 tokens 256-280 vs CPU 423-428 (1.60x), prompt 55.02 vs 55.33 s;
  DFlash 2009 ms ≈ CPU-only 2017 ms; lookup 14/14; ids exact. Rejected GPU
  unpack/db-hoist and CPU gather/pair; GPU read ceiling ~105-112 GB/s.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.102 / `tools/ref/round98_handoff.md`.

- **Muse GPU attention + VRAM KV (round 97)**: `muse_qkprep`/`muse_attn` shaders
  run qk-norm/RoPE/KV write + causal GQA/SWA online-softmax attention + sigmoid
  gate + `wo` in one submit per offloaded layer, with per-layer VRAM KV (SWA
  ring/full) and the host KV kept canonical; dual path (host attention below 64
  tokens for exact short ids, GPU above). Head-first greedy fit keeps default
  31 + GPU head; `--ngl 40` = 36 + CPU head at ctx 4096. Long ctx ~970 tokens:
  hybrid **237.3 vs CPU 328.4 ms/step** (1.38x), ids match; ~220 tokens hybrid
  234-260 (CPU 438-455 earlier window); bench short ctx 233-250 vs 417-458
  (~1.8x); DFlash 14/14 2403 ms; prompt-lookup 14/14 3183 ms; serve Italy/Rome.
  `docs/MUSE_LAYER_OFFLOAD.md`, M6 §2.101 / `tools/ref/round97_handoff.md`.
- `SetProcessInformation(ProcessPowerThrottling, StateMask=0)` disables Windows 11
  EcoQoS for the process: without it a windowless process collapses to ~2 cores
  after ~3 s (CPU time delta 6.2 -> 1-2 cores; 444 ms -> ~1.9 s/token), with
  unchanged tokenizer/model code. `INF_MUSE_ECOQOS=1` keeps Windows' default for
  diagnosis.
- Knobs: `INF_MUSE_THREADS` (default all logical CPUs, max 16; 16 measured best:
  444 ms/step vs 564 at 8), `INF_MUSE_BATCH` (prompt chunk, default **64**,
  clamp 1..128; 1 = token-by-token), `INF_MUSE_TILE_R` (tiled row tile, default
  16), `INF_MUSE_TILED=0` (old many kernel for
  A/B / round-77 numerics), `INF_MUSE_Q4K_Q8K=1` (opt-in Q4_K×Q8_K K/V path;
  default f32 K/V for parity), `INF_MUSE_M4=1` (old 4-token prefill kernel A/B),
  `INF_MUSE_PROF=1` / `INF_MUSE_PROF2` (chunk stage + fine qkv/wo/ffn timings),
  `INF_MUSE_TRACE=1` (per-layer
  probes), `INF_MUSE_MICRO_{M,ROWS,IN,ITERS}` (microbench), `INF_SNAP_DEBUG=1` (snapshot
  save/restore sizes and times), `INF_SNAP_STRIDE`/`INF_SNAP_KEEP` (snapshot
  spacing/limit; default 16/8). `INF_Q35MOE_GROUP=0` disables qwen35moe grouped
  routed prefill (default on).
  Vision: `INF_VISION_THREADS` (default INF_MUSE_THREADS/avail, max 16),
  `INF_VISION_PROGRESS=1` (layer/total timings), `INF_VISION_ONLY=1`
  (encode+dump without text run), `INF_VISION_DUMP=<dir>` (raw f32 tensors for
  reference diffs).
- `inferdna2 flow` resolves the Muse text decoder as fast
  (embedding/attention/head/KV/snapshot/schedule/spec_prompt/engine/vision/
  dflash2; **13 steps, 0 gaps**; `next: none`).

Same-window greedy vs llama.cpp b13413 CPU (`-ngl 0 -t 8`): short prompt "The
capital of France is" 6-token prompt **1384 ms (4.3 t/s)** vs 1838 ms (3.26 t/s),
ids `[13796,26,589,7963,323,26049,373,30827]` / " Paris. The capital of Italy is
Rome" exact; p2 55-token prompt **7.1-7.8 s** (best 7.08, median 7.82; 7.0-7.8
t/s) vs 2872 ms (52.2 ms/tok) = 2.5-2.7x slower (llama uses a tiled GEMM; round
70 was 9.09 s / 3.2x); A/B interleaved M4 median 10.0 s vs many-token 7.82 s
(1.28x, -22%). Decode **~445 ms/forward** vs 391.5 ms (1.14x) on short and
**~490 ms** vs 397.9 ms (1.23x) on p2 (CLI prints `decode_step avg` =
decode_ms/generated tokens = 431/460 ms). Chat default template prompt 142
tokens 20.5 s + coherent reasoning output; turn 2 21 new tokens 3.7 s prompt
(142 cached); turn 3 24 new 3.6 s (163 cached); serve `/v1/completions` identical
prompt 6 cached/0 ms, extended 9 cached/4 new 873 ms, same text. Decode
speculation (rounds 73-74, same loaded window; baseline gen ~9.2-10.0 s for 16):
prompt-lookup `--spec prompt --spec-k 4|8` gives **1.8-2.1x / 2.3-2.7x** decode
on p2, ids exact; repeated serve completion: prompt cached 0 ms + gen 3.6-4.0 s
(wall 3.7-4.0 s vs 13.9-14.5 s first, baseline gen 8.8-10.0 s). Vision
(rounds 75-76, loaded window): 896x896 image -> 1024x6656 embeddings in 37-48 s
+ 1193-token prompt (with date line; 322 s text prefill under GW2 for 1182
before the date fix; prompt still 2.5-2.7x behind llama) + 16 generated tokens
in 12.9 s; generated text exactly equals b13565's reference output. 896x448
wide: 512 emb in 22.9 s (b13565 21.9 s), prompt 681, 8-gen ids exact
(` to=self<|message|>We need to answer:`), prefill 145.8 s loaded + gen 5.1 s.
Serve 64x64 `image_url` (round 76 pre-tiled): first 41.0 s, repeat 4.8 s (image
cache hit + 170 cached KV), follow-up 11.4 s; HTTP URLs/no-mmproj rejected 400.
DFlash2 speculation (round 77): p2 16-gen `--spec draft --draft
dflash-Muse...Q4_K_M.gguf --spec-k 14` ids exact, **14/14 accepted**, gen
9.51 -> 3.34 s; p2 20-gen exact; stop-id/ctx61/non-greedy/auto verified;
short exact but slower (2/9; b13565 DFlash also slower). Round 78 tiled IQ3_XXS
prompt GEMM + parallel elementwise + post-hoc snapshots: p2 prompt 4.73-5.18 s
vs llama 4.06-4.20 (1.20x); 801-856 GFLOPS microbench. Round 79 parallel Q8_K
rows + hadd-tree epilogue: **898-920 GFLOPS**; p2 prompt **3.91-4.12 s** vs
same-window llama **4.06-4.07 s** (~1.00x); p2 base 16-gen wall 11.7 s, DFlash
k14 wall 10.8 s (gen 2.49, 14/14), prompt-lookup k8 gen 2.40 s (15/15);
serve reuse regression: completion 4.13 -> 2.95 s (cached 6), chat 153-tok
13.47 -> 3.09 s (cached 153), follow-up 5.07 s. Round 80 quiet-window
re-measure: first run after idle **cold 24.6 s** (10.7 GiB weights re-read
from disk/page cache), warm 6-run median **4108.9 ms** vs same-window b13565
llama median **4087.0 ms** = **1.005x**; `INF_MUSE_PROF2` splits qkv/wo/ffn
(qproj 555-667, wgemm 309-350, fgu 2003-2431, fdown 923-1187, silu 23-31,
quantize 32-38 ms). Q4_K x Q8_K K/V kernel implemented but opt-in
(`INF_MUSE_Q4K_Q8K=1`): saves ~50-80 ms but flips `primes` away from llama;
default f32 K/V retains 4/5 parity (math/story/fox/primes exact; short known
b13565 anomaly; `primes` ids `...589,3321,7186`). Serve `--spec` verified:
DFlash p2 first 6.43 / repeat 6.08 s (reuse disabled while drafting), short
5.39 s; prompt-lookup p2 first 6.73 / repeat **2.40 s** (cached 55). Serve
image multi-turn: 64x64 first 26.72 s -> repeat **3.08 s** (cached 170) ->
follow-up **5.16 s** (197/170), outputs match round 76. `dflash_long_ring_smoke`
passes across the >2048 SWA ring wrap (base 2049, draft 0.86 s, deterministic).
Round 81: **Muse prompt now beats llama 1.19x**: block-major pre-biased Q8_K
layout (`q1b[b][t][256]`, contiguous 14 KiB per K-block instead of 6.6 KiB
token strides; bit-identical) cuts p2 55-token prompt to **3.38-3.43 s** vs
same-window b13565 llama 4.09 s (short prompt 1.18 vs 1.69 = 1.44x); DFlash
k14 prompt 3.68 s + gen **2.03 s** (14/14), prompt-lookup gen 2.35 s (15/15),
ids exact, parity 4/5 unchanged. **qwen35moe grouped routed MoE fixed**
(`moe_group_down_iq` IQ3_XXS decode was using IQ3_S layout; now default on via
`INF_Q35MOE_GROUP`, 0 disables): p2 prompt **1.92-1.97 s** vs same-window
llama b13413 **2.07 s** = 1.05x faster, gen 0.66 vs 2.63 s = 4.0x, total
1.79x; short/p2/MTP k4 ids exact. Qwen3-30B-A3B remains **5.6x prompt / 5.2x
decode** vs llama. **Qwen4-35B-A3B** runs end-to-end on the default GPU path, with Runner/
Session/CLI wired (`run`, `bench`, `serve`, `chat`; round 87; GDN/mHC GPU
pipelines round 88; GPU router + PLE + load pre-warm round 89; single-submit
MoE + fused attn mHC/GDN/QSA + lazy host dequant round 90; device residual +
GPU combine/norm cache + fused QSA wo + fused head round 91; all-device
MoE/attention blocks + GPU MoE reduce + fused GDN attn/FFN round 92; GEMV
small-in_dim lane utilization round 93). Token parity is exact against llama's
CPU backend (8/8 ids; Vulkan differs only at the step-8 near-tie `524`;
`--spec-type draft-mtp` is wrong on this model). **GPU-vs-GPU vs llama b13413
`-ngl 99` / user-style `-ngl 42 -ot`** (cold wall 3.19-3.25 s, prompt 433-444
ms/tok, decode 140.3 ms/step; warm wall 1.27 s, prompt 64.4-65.8 ms/tok, decode
140.1-140.3 ms/step): ours cold prompt 380-457 ms (76-92 ms/tok), decode
**50.5-55.0 ms/step**, prompt+gen **0.80-0.87 s**; warm prompt 227.9-229.8 ms
(45.6-46.0 ms/tok, 21.8-21.9 t/s), decode **40.6-41.0 ms/step** (24.4-24.6
t/s), prompt+gen **~0.558-0.566 s** — faster on every metric (cold prompt
4.7-5.8x, warm prompt 1.40-1.43x, decode 3.42-3.45x, cold total 3.7-4.1x, warm
total 2.24-2.28x). Against the best valid llama baseline (CPU-only `-ngl 0`:
prompt 66.3-68.5, decode 102.9-108.3 ms/tok, wall 1.10-1.13 s): cold prompt
1.11-1.38x slower (expert-cache misses), cold decode **1.87-2.14x** and cold
total **1.27-1.41x** faster; warm prompt **1.44-1.50x**, warm decode
**2.51-2.67x**, warm total **1.95-2.03x** faster. Load ~9.2 s (lazy host
dequant). `docs/QWEN4_ORACLE.md`, `docs/QWEN3.8_FLASH_NEXT.md`, `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` / M6 §2.98.
r/LocalLLaMA read via Wayback snapshots (`tools/ref/r81_reddit_scout.md`):
Qwen4 GSQ-RCO IQ3_XXS 99.6% quality / 14.03 GB GPU + 21.76 GB n-gram RAM,
llama.cpp #33626, MTP 1.1-1.3x; no Muse mentions. Repo published at
`https://github.com/number782/inferdna2` (SHA-256 repo, 588 files 4.2 MB,
author number782 noreply, personal identifiers scrubbed).
Tests: workspace green (engine **41** + 5 ignored [microbench, vision
synthetic, dflash smoke, snapshot smoke, dflash long ring], gguf 7, model 1,
serve 6, tokenizer 2); `flow` 13 fast, 0 gaps. Limits: tiled vs many per-matrix
rounding ~5e-6 amplifies to <=0.53 logits (deterministic; image64 4th token
2991->51212 near-tie; `INF_MUSE_TILED=0` restores old numerics); worker panics
re-raise on caller (no deadlock; not Session Err); DFlash f32 weights ~11
GiB/2.7 s, fixed k, snapshots/reuse disabled while drafting, single sequence;
semantic long-context (>2048) text parity not run (ring smoke only); vision
known deltas (HF zero-pad vs llama border-clamp pos, Lanczos/Pillow non-square
exactness, image parts before text, HTTP image fetch disabled). Residual
optional: fusing wq+wgate & ffn gate+up, SiLU in epilogue, DFlash compressed
weights/adaptive k/f32 raw head/prefix reuse, pool error as Session Err,
Vulkan Muse prefill/attention/verify path (layer offload landed round 95). See M6 sections 2.74-2.116 and `tools/ref/round70_handoff.md`,
`round71_handoff.md`, `round72_handoff.md`, `round73_handoff.md`,
`round74_handoff.md`, `round75_handoff.md`, `round76_handoff.md`,
`round77_handoff.md`, `round78_handoff.md`, `round79_handoff.md`,
`round80_handoff.md`, `r75_vision_ref_facts.md`, `r75_dflash_asset.md`.
Round 81 details M6 §2.85, `tools/ref/round81_handoff.md`,
`tools/ref/r81_reddit_scout.md`, `docs/QWEN4_BRINGUP_PLAN.md`.
Round 82 (Qwen4 prep): config rope/kpool + head-mixer ref + extra-IQ dispatch
helpers + llama oracle (`docs/QWEN4_ORACLE.md`); tests engine **43** + 5
ignored, model 1; M6 §2.86, `tools/ref/round82_handoff.md`.
Round 83 (Qwen4 CPU forward): `qwen4_cpu.rs` + CLI `run` path; 7/8 oracle ids
exact, 8th near-tie; 4.87 s/step; tests engine **43 + 6 ignored**; M6 §2.87,
`tools/ref/round83_handoff.md`.
Round 84 (Qwen4 parallel CPU): `INF_QWEN4_THREADS` row-parallel matvecs + MoE
experts; bit-identical; 2.97 s/step / 16.45 s prompt; M6 §2.88,
`tools/ref/round84_handoff.md`.
Round 85 (Qwen4 GPU MoE+head offload): arena/scratch + resident head/shared;
0.93 s/step / 5.66 s prompt; oracle unchanged; tests engine **43 + 7
ignored**; M6 §2.89, `tools/ref/round85_handoff.md`.
Round 86 (Qwen4 dense GPU + batching + expert cache): prompt 169-179 ms/tok,
decode 123-125 ms/step, faster than llama `-t 16` (391/141 ms/tok); oracle
unchanged; M6 §2.90, `tools/ref/round86_handoff.md`.
Round 87 (Qwen4 Runner/Session/CLI): run/bench/serve/chat wired; same-window
llama `-t 16` prompt 2.65-3.2x, decode 1.30-1.33x, total 1.85-2.08x; ids
unchanged; M6 §2.91, `tools/ref/round87_handoff.md`.
Round 88 (Qwen4 GDN/mHC GPU + cache64): decode 98.8-100.1 ms/step (llama
CPU-only 103.8-107.3), prompt 97-99 ms/tok (llama 66-70), total 1.28-1.30 s
(llama 1.13); ids 8/8 match llama CPU-only; baseline correction; M6 §2.92,
`tools/ref/round88_handoff.md`.
Round 89 (Qwen4 GPU router + GPU PLE + pre-warm): cold prompt 94.6-95.1
ms/tok, decode 66.2-66.6 ms/step, total 1.00-1.01 s; warm prompt 62.5-62.6,
decode 55.4-55.5 ms/step (18.0 t/s), total 0.755-0.757 s; llama CPU-only
same-window prompt 66.3-68.5, decode 102.9-108.3 ms/step, wall 1.10-1.13 s
-> cold decode 1.55-1.64x / total 1.09-1.13x faster, warm prompt 1.06-1.10x
/ decode 1.86-1.95x / total 1.46-1.50x faster; cold prompt 1.38-1.43x
slower; ids 8/8 match llama CPU-only; M6 §2.93, `tools/ref/round89_handoff.md`.
Round 90 (Qwen4 GPU-vs-GPU baselines + fused MoE/attn + lazy dequant): GPU
llama `-ngl 99` / user `-ngl 42 -ot` = cold wall 3.19-3.25 s (prompt 433-444,
decode 140.3 ms/tok), warm wall 1.27 s (prompt 64.4-65.8, decode 140.1-140.3);
ours cold prompt 419-512 ms (median ~495), decode 57.3-57.8 ms/step, total
0.88-0.98 s; warm prompt 270.6-273.7 ms, decode 47.9-48.5 ms/step, total
0.66-0.70 s -> faster than llama GPU on every metric; vs llama CPU-only cold
decode 1.78-1.89x / total 1.13-1.28x faster, warm 1.21-1.27x / 2.14-2.26x /
1.6-1.7x faster, cold prompt 1.22-1.49x slower; ids 8/8; load ~9.1 s; M6
§2.94, `tools/ref/round90_handoff.md`.
Round 91 (Qwen4 device residual/combine/norms + fused wo/head): warm prompt
259.9-260.3 ms (52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s),
total ~0.629 s; cold prompt 421-498 ms, decode 55.3-55.6 ms/step; bench run0
prompt 409.7 ms; serve 0.917/0.648 s; profile attn 26.7/moe 12.8/ffn 9.0/head
2.25/ple 1.1 ms; vs llama GPU 4.3-5.4x / 1.24-1.27x / 2.5-3.0x; vs CPU-only cold
prompt 1.22-1.50x slower, cold decode 1.85-1.96x, warm 1.27-1.32x/2.23-2.35x/
1.75-1.80x faster; ids 8/8; M6 §2.95, `tools/ref/round91_handoff.md`.
Round 92 (Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN): warm
prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0
ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms, decode
51.0-51.5 ms/step (one 61.9 outlier); serve 0.849/0.576 s; profile gdn_ffn 25.8
+ qsa 3.7 + ffn 2.1 + moe 12.0 + head 2.2 + ple 1.0 ms; vs llama GPU 4.7-5.8x /
1.37-1.40x / 3.34-3.36x; vs CPU-only cold prompt 1.12-1.40x slower, cold decode
2.0-2.1x / total 1.25-1.43x faster, warm 1.40-1.46x / 2.45-2.60x / 1.90-1.97x
faster; ids 8/8; M6 §2.96, `tools/ref/round92_handoff.md`.
Round 93 (Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted): warm
prompt 227.9-229.8 ms (45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0
ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode
50.5-55.0 ms/step, total 0.80-0.87 s; serve 0.847/0.561 s; profile gdn_ffn
25.2 / qsa 3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms; vs llama GPU
4.7-5.8x / 1.40-1.43x / 3.42-3.45x; vs CPU-only cold prompt 1.11-1.38x slower,
cold decode 1.87-2.14x / total 1.27-1.41x faster, warm 1.44-1.50x / 2.51-2.67x
/ 1.95-2.03x faster; ids 8/8; M6 §2.97, `tools/ref/round93_handoff.md`.
Round 94 (MTP/prompt-batching assessment; PLE-BF16/r4 probes rejected): no
decode-path code changes (engine == round 93); baseline re-confirmed warm
prompt 228-231.5 ms, decode 40.6-41.0 ms/step, cold 380-457 ms / 50.5-55.0
ms/step; `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; M6 §2.98,
`tools/ref/round94_handoff.md`.

## Target in one paragraph

Rust + raw Vulkan (`ash`), wave32-only shaders compiled offline with `glslc`, int8
`dot4` for quantized GEMM/GEMV, 16 KB/LDS tiles within the driver's 32 KB workgroup
limit, a dedicated transfer queue for expert uploads, per-layer host readback of the
top-8 routing, and a VRAM expert slot cache sized from the `VK_EXT_memory_budget` heap
at load time. Default KV format `q8_0` at 16K context; `q4` (and SealKV
`seal3`/`seal2` later) for 128K context. Single-stream decode first; continuous
batching later.

## Working name

`inferdna2` is a placeholder (from the workspace directory). Rename freely — the crate
prefix and binary name are the only places it appears.
