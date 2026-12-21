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
