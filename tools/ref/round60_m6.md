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
