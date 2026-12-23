# Round 107 handoff — QSA attention on GPU and one host wait per token

Follow-up to round 106 (`round106_handoff.md`, commit `d5f8f6a`). User asked
"QSA attention on GPU next". Done: the whole QSA layer (projections + prep/
RoPE/pool + indexer top-k + GQA + `wo` + ffn mHC + router + MoE) is one
deferred ring submit, and the residual copy + PLE pipe are deferred too, so a
token has **one host wait (`finish_head`)**. 48-gen is **32.3/32.4 ms** vs
34.0/34.2 ms for the round-106 default (host QSA, cache 90); ~1.7-1.9 ms/token.
Greedy ids stay exact (8/24/48-gen, 30-token prompt, `gpu==host` 48 ids);
logits drift grows slightly to ~4e-6 (17.591297/16.203794/16.121712 vs
17.591293/16.203793/16.121712). Still RX 6600M, desktop loaded; same-window
A/B. `cargo test --release --workspace` green.

## 1. What landed

### New kernels (all local 256, `None` subgroup control)
- `shaders/qsa_prep.comp` (7 bindings, 32 B push): per token:
  - raw indexer key -> 4-cell ring; on block completion mean -> RMSNorm
    (`indexer.k_norm`) -> partial NeoX RoPE at block start -> pooled key;
  - indexer query rows (RMSNorm `indexer.q_norm` + RoPE at pos);
  - K per-head RMSNorm (`attn_k_norm`) + RoPE into K history cell `pos`;
  - raw V into V history cell `pos`;
  - `q_n` (RMSNorm `attn_q_norm` + RoPE) and sigmoid `gate` from `qg`;
  - host-precomputed `theta^(-2j/64)` frequencies in a device buffer (matches
    CPU `powf`; `cos/sin` are GPU); `n_rot=64`.
- `shaders/qsa_select.comp` (3 bindings, 20 B push):
  - **dense shortcut**: when `n_cells <= top_k + kpool - 1 = 2051` (all pools
    selected + tail = every cell), fills `sel = 0..n_cells-1` directly; no
    indexer scores are computed.
  - **sparse**: indexer scores `(1/sqrt(128)) * sum_h ReLU(qrows_h . pooled_p)`
    in shared memory (up to 8192 pools), parallel rank by (score desc, index
    asc), top 512 pools (`top_k/kpool`) in rank order, then incomplete tail
    cells padded with sentinel `n_cells` to `kpool-1 = 3`.
- `shaders/qsa_attend.comp` (5 bindings, 16 B push; grid x = 16): one WG per
  query head; GQA `kh = h/8`; `scale = 0.0625`; scores = q_n . K_hist[cell];
  softmax; `attn[h] = gate * sum p * V_hist[cell]` -> device `qsa_attn`.

### Pipeline / state (`qwen4_gpu.rs`, `qwen4_cpu.rs`, `qwen4-serve/session.rs`)
- `QsaGpuCfg` + `qsa_slots`; per-layer norm buffer (`q_norm` 256, `k_norm`
  256, `idx_q_norm` 128, `idx_k_norm` 128 = 768 f32/layer); `qsa_rope_inv`;
  fixed scratch (`qsa_tmp` qrows/qn/gate, `qsa_sel`, `qsa_attn`).
- `prepare_qsa(ctx)` allocates ctx-sized K/V history + pool state and builds
  the three sets; `wo_qsa_set` runs the `wo` GEMV reading `qsa_attn` directly;
  `record_qsa_attn` + `qsa_layer_gpu` record the whole QSA layer in one
  deferred ring submit (combine -> attn mHC -> 5 projections -> prep/select/
  attend -> wo -> combine_wo -> ffn mHC -> router -> `record_moe_gpu`).
- `write_residual_deferred` (copy on the ring) and `ple_pipe_deferred` (single
  PLE layer, Qwen4 layer 1; host `p.emb` upload cannot race because there is
  only one PLE layer per token) -> only `finish_head` waits per token
  (previously ~13 after r106, ~51 before).
- `Qwen4Cpu::open_with_ctx(path, ctx)` (Session passes `--ctx`); `Qwen4Gpu::open`
  takes `qsa_ctx_hint` and auto-shrinks the expert cache so the QSA state fits:
  ctx 16384 -> **76 slots** + 660 MiB; 4096 -> 88 + 165; 2048 -> 90 + 83;
  32768 -> 59 + 1320. `INF_QWEN4_CACHE_SLOTS` overrides the auto size (and may
  make QSA fall back to host if it no longer fits).
- `INF_QWEN4_HOST_QSA=1`, `--ctx > 32768`, alloc failure, or `INF_QWEN4_HOST_MOE`
  / `INF_QWEN4_GPU_TRACE` -> round-106 host QSA attention + `qsa_ffn_moe_gpu`
  (or the r105 host path for HOST_MOE/trace).

## 2. Correctness

- `qsa_gpu_bench` (new ignored test in `qwen4_gpu.rs`):
  - dense: 8 tokens vs CPU `qsa_attention_pre`, max diff **5.96e-8**;
  - sparse: 2100-cell synthetic history, max diff **2.76e-7**; selected cell
    *sets* equal; one near-tie pool pair swapped rank from indexer FMA
    rounding (first 12 sel entries identical);
  - timing in that test uses host-visible buffers (not representative of VRAM
    production) and is not a performance number.
- End-to-end greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen ids identical to baseline; 48-gen ids identical to host-QSA
  (`INF_QWEN4_HOST_QSA=1`, cache 76) over all 48 tokens; a 30-token prompt
  16-gen ids identical.
- Logits: 17.591297 / 16.203794 / 16.121712 vs round-106 default
  17.591293 / 16.203793 / 16.121712 (+4e-6/+1e-6/0). 30-token prompt first
  logits 23.300217 vs 23.300215, 18.476009 same, 15.661877 vs 15.661871.
  Sources: GPU `exp`/`cos`/`sin` and FMA contraction in indexer/GQA dots.
  Bit-exact reference: `INF_QWEN4_HOST_MOE=1` (17.591295/16.203796/16.121712).
- Fallbacks verified: `INF_QWEN4_HOST_QSA=1` (host attention + GPU MoE);
  `--ctx 512` (48-gen ids equal); explicit `INF_QWEN4_CACHE_SLOTS=90` at
  ctx 16384 -> QSA alloc fails -> host fallback, ids exact; trace path old
  (280 moe lines / 7 tokens); `--ctx 32768` with auto 59 slots -> QSA fits,
  ids exact; `--ctx 2500`/4096/8192 fine.
- Tests: engine 45 passed + 13 ignored (new `qsa_gpu_bench`), gguf 7, model 1,
  serve 6, tokenizer 2.

## 3. Performance (loaded desktop, same-window interleaved, 48-gen)

- GPU QSA + cache 76: **32.3/32.4 ms/step**, prompt 284.0/284.1 ms.
- Host QSA + cache 76: 33.6 ms, prompt 287-288 ms.
- Host QSA + cache 90 (= r106 default): 34.0/34.2 ms, prompt 287.8/288.1 ms.
- Net vs r106: **~1.7-1.9 ms/token**, prompt ~4 ms. QSA itself ~1.2-1.3 ms;
  the cache 90 -> 76 reserve costs little on this (skewed) prompt.
- 8-gen average is ~37.4 ms because the first ~8 tokens are cold-cache copy
  bound; 48-gen steady is 32.4 ms.
- QSA memory: 40 KB/token f32 (10 layers x 2 KV heads x 256 x K+V) = 660 MiB
  at ctx 16384; 1320 MiB at ctx 32768 (needs cache 59).

## 4. Remaining levers / known limits

1. **Long-context QSA attention**: at the top-k limit the 16-head GQA kernel
   re-reads K/V 8x (2 KV heads) -> ~650 MB/token at pos ~2048 (10 layers),
   ~6-8 ms/token at 100 GB/s. A GQA-shared kernel (2 WGs, 8 query heads per
   KV head; K loaded once per cell, V multiplied into 8 accumulators) would
   cut K/V traffic ~8x. Short-context dense attention is cheap.
2. **MoE cache-miss copy** (~6-8 ms/token steady, ~30-40 misses/token on 90
   slots): unchanged; >90 slots needs u64 cache offsets. Cache 76 vs 90 looks
   ~free on the repetitive prompt; could cost more on less-skewed workloads.
3. **QSA state precision**: K/V history is f32 (660 MiB @16k). f16 or q8
   history (round 108 candidate; see `tools/ref/investigate_kv_compression.md`)
   would free ~330-500 MiB at 16k, allow cache back toward 90, or larger ctx
   (with accuracy tradeoff to measure).
4. **Bit-exact**: only host path (`INF_QWEN4_HOST_MOE=1`). GPU QSA adds
   cos/sin/exp/FMA drift (~4e-6 logits; ids exact).
5. Sparse selection path (>2051 tokens) is validated only in `qsa_gpu_bench`
   (2100-cell synthetic); an end-to-end >2k-token prompt has not been run
   (prefill cost).
