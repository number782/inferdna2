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
