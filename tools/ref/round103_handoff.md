# Round 103 handoff — Qwen4 GPU submit polling (exact, ~8%) + opt-in DLD (lossy)

Follow-up to round 102 (`round102_handoff.md`, commit `b999f54`). User said
"lever away" (continue the next levers). Still RX 6600M (8 GB), no hardware
swap; desktop Chrome/Steam were running, so timings are noisy but A/B were
interleaved in the same window.

## 1. What landed

### PollSync — device-coherent marker polling for compute submits (`lib.rs`)
- New `pub(crate) struct PollSync`:
  - After the queued commands, appends a **memory barrier**
    (`SHADER_WRITE|TRANSFER_WRITE` -> `SHADER_WRITE|HOST_READ`, stages
    compute|transfer -> compute) and a 1-thread `WRITE_VALUE` marker kernel
    writing a monotonic seq into 16 B of
    `DEVICE_COHERENT|HOST_VISIBLE|HOST_COHERENT` (prefer `HOST_CACHED`) memory.
  - Submits once on the compute queue and calls `submit_poll_wait`
    (m0: ~26 µs poll vs ~54 µs fence round-trip); `submit_poll_wait` still
    `wait_fence`s afterwards for API safety (immediate once the marker is seen).
  - Falls back to `end_cmd + submit_wait` when the coherent extension is
    missing, allocation/kernel creation fails, or `INF_GPU_POLL=0`; one marker
    timeout permanently disables polling for that object.
- `Qwen4Gpu.poll`: all 11 compute submits (GDN/QSA mix, mHC/ffn router, crowded
  GEMV batch, MoE, head, ...) now call `self.poll.finish(&self.vk, self.cmd,
  self.fence)`; no raw `end_cmd+submit_wait` remains in `qwen4_gpu.rs`.

### Muse: wired then reverted
- `MuseGpu` was wired to `PollSync`; interleaved short16 under desktop load:
  **poll 232.4 / 251.9 vs fence 229.3 / 243.4 ms/step** — no gain (Muse's per
  submit GPU work is long enough that fence wake latency is hidden, and the
  marker adds a launch+barrier). Reverted; Muse stays on fences.

### Opt-in DLD (`INF_QWEN4_DLD=k`, k=1..7; default off/exact)
- `topk_softmax_dld` in `qwen4_cpu.rs` (OnceLock env parse): take exact top-8
  softmax ids/weights, keep the top-k, renormalize weights over k. Used by both
  GPU and CPU MoE paths.
- GPU `moe()`: reduce push `n_used = ids.len()` (the `moe_reduce_mix` shader
  already looped `k < n_used`; shared expert stays at O slot 8 and X slot 8);
  routed gate/up and down batches already use `ids.len()`. Shared path and
  fallbacks unchanged.
- **Default off is bit-identical** (verified: ids/logits exact below).

### Diagnostics added
- `INF_QWEN4_MOE_NODMA=1`: skip expert-cache copies (stale cache -> **wrong
  logits**; timing only) to split DMA vs compute+sync.
- `muse_gemv_bench` burst mode: `INF_MUSE_GPU_BENCH_BURST=N` issues N
  dispatches per submit (default 1 = old behavior) so small kernels are timed
  without one `submit_wait` (~54 µs) each.

## 2. Results

### Qwen4 (48-gen, interleaved, same window; `--prompt 'The capital of France is' --temp 0`)
| mode | ms/step |
|---|---|
| poll (default) | **38.6 / 39.0 / 38.9 / 39.6** |
| fence (`INF_GPU_POLL=0`) | 42.0 / 41.6 / 42.4 / 43.2 |

-> **~3.1-3.5 ms/token (~8%)** from polling. Prompt **157.5 ms** (fence baseline
~169-174). Exact: ids `[11751,13,561,6511,314,9338,369,11751]`, logits
17.591295 / 16.203796 / 16.121712. Progression: 57.1 (r100) -> 45.6 (r101) ->
42.2 (r102) -> **~39 ms (r103)**, ~1.46× since round 100.

### Opt-in DLD
| mode | 48-gen ms/step | output |
|---|---|---|
| off (exact) | 41.2 / 42.5 | baseline |
| DLD6 | **37.2 / 37.2** (~4-5 ms, ~11%) | diverges at token 5: `...6511,314,9338,369,11751` -> `...314,9564,369,19241`, then repeats a 7-token cycle |
| DLD7 | ~43 (noisy) | diverges at token 7 (still prose) |

DLD is explicitly lossy and **not default**; keep as an experimental knob only
(needs task-level quality eval before any default).

### DMA diagnostic
`INF_QWEN4_MOE_NODMA=1` at the round-102 fence baseline: **36.7 ms vs 42.6-43.3
ms** -> expert DMA ~6 ms/token; the rest of MoE is tiny-kernel GPU work +
submit/barrier latency, which polling now reduces.

### Burst-bench true kernel times (expert/shared shapes; `INF_MUSE_GPU_BENCH_BURST=20`, N=200)
- Q8_0 12288x2048: 0.133 ms / **201.1 GB/s** (burst reuses in IC; copy ceiling
  is 125.8 GB/s read+write); Q4_K ffn 0.495 / 150.9; IQ3_XXS ffn 0.385 / 132.2;
  Q6_K 2048x4096 0.030 / 225.7.
- Expert: IQ2_S/IQ3_S/IQ3_XXS gate/up 1024x2048 **0.013/0.013/0.008 ms**
  (53/70/95 GB/s); down 2048x512 **0.008/0.008/0.009 ms** (41/56/42 GB/s);
  Q8_0 shared 512x2048 0.009 ms (127), 2048x512 0.010 ms (107).
- So routed gate/up+down kernels ~0.16 ms/layer; shared ~0.028 ms.

### Muse
r98b_verify all run during the round (with the temporary poll binary): ids
exact; short16 248.9 under heavy desktop load (earlier idle 221-225); lookup
14/14 2934 ms; DFlash 14/14 2035.6 ms. Final Muse code equals round 102 after
poll revert; workspace tests green.

### Tests
`cargo test --release --workspace`: engine **45 passed + 10 ignored**, gguf 7,
model 1, serve 6, tokenizer 2.

## 3. Next levers (updated)

1. **Fused gate+up+SwiGLU** for routed experts (and shared): for non-pair IQ
   types one wave computes gate row r + up row r sharing x, writes X slot
   directly, drops O roundtrip + silu launch/barriers; pair types (IQ3_XXS)
   same wave count but drops silu/barrier; est ~2-3 ms. High shader effort.
2. **GDN fusions** (~1-2 ms): fold delta decay-state write (pass1 store
   removed; pass2 recompute `state*decay`, bit-identical with `precise`),
   fuse q4_gnorm into delta (separate qwen4-only fused kernel to avoid qwen35
   binding changes; z from gdn_qkvz), possibly conv into delta.
3. **Split expert cache into two <4 GiB buffers** (~1-2 ms): lift u32 offset
   cap 90 -> ~114-120 slots on 8 GB (usage ~5.7 of 7.21 GiB; reserve 512 MiB).
   With round-103 poll, steady misses ~1.25/layer -> ~0.7-0.8.
4. **DLD default?** No: DLD6/7 break greedy parity. Only with a real quality
   harness (KL / task eval); otherwise leave opt-in.
5. **Polling elsewhere**: only useful where submits are short; Muse was
   neutral; could retry Qwen4 poll with transfer-queue down-copy overlap, or
   test whether a cheaper marker (e.g. no HOST_READ barrier) shaves more.
6. Qwen35 engine path was not touched; no local Qwen35 model for validation.

## 4. Swap / hardware note
Still RX 6600M. Polling gains are WDDM/fence-latency-driven and should hold or
grow on the XT (same driver; more short submits otherwise hidden by a faster
GPU? actually faster GPU makes fence wake a larger share -> poll more useful).
DLD/bench numbers are hardware-specific. No software changes needed for swap.
