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
