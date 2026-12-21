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
