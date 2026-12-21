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
