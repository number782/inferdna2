### 2.51 Round 47: dense qwen35 native MTP + batched verify/rollback (and prompt-lookup spec)

**Goal.** Put the dense qwen35 `blk.32` MTP head to work: target hidden + token
feed the MTP block to draft a block, and verify the whole block in one batched
target forward; also let `--spec prompt` run on dense qwen35 using the same
verify/rollback machinery.

**What landed.**
- **Batched all-logits head**: `Batch` gained device `blogits [16][vocab]` +
  host-visible copy and `set_lm_b`; `forward_batch_impl(tokens, logits_mode)` now
  has modes 0 (no head), 1 (last-token GEMV), 2 (batch RMSNorm + GEMM head over
  all tokens, copy to host); `forward_batch_logits` returns `Vec<Vec<f32>>`.
- **Verify + rollback** (`Qwen35Engine::verify_drafts` / `set_pos`): before the
  verify batch, `conv_state`/`delta_state` are copied to `conv_bak`/`delta_bak`
  (and `mtp.pending` to `mtp.pending_save`) with compute/transfer barriers.
  `set_pos(new_pos)` on a backward move restores the GDN state (and pending MTP
  hidden), then replays the accepted prefix with batched `forward_batch_impl`
  (no head) so GDN states, target KV, pending target hidden and MTP catch-up all
  match `new_pos`. All accepted leaves state untouched.
- **Native MTP block** (`Mtp` in `qwen35.rs`): detects `blk.N.nextn.eh_proj`
  (`blk.32` for Qwen3.5-4B); weights `eh_proj [5120,2560] Q8_0`, MTP decoder
  `attn_q [2560,8192] Q5_K`, `attn_k/v [2560,1024] Q5_K/Q6_K`, `attn_output
  [4096,2560] Q5_K`, FFN Q5_K, norms `nextn.{enorm,hnorm,shared_head_norm}`,
  `attn_norm`, `post_attention_norm`; own f32 K/V cache `[max_ctx][1024]`,
  `pending` target hidden, `pending_save`, chain hidden. Forward: embed token,
  RMSNorm(e, enorm) + RMSNorm(h, hnorm), concat, `eh_proj`, attn norm, QKV,
  q/k norm+RoPE, write MTP KV at `pos`, attention over `0..=pos`, output,
  residual, post norm, FFN, residual, optional `shared_head_norm` → chain
  hidden + tied `token_embd` Q6_K head.
  - **Key correction**: the target hidden fed to MTP is the **post-output-norm**
    hidden (`h_nextn` in tandem's main qwen35 graph), not the raw residual
    `x`. Pending is updated with `rmsnorm(x, output_norm)` (single) or row-wise
    `rmsnorm(bx, output_norm)` into `bxn` (batch). With raw `x`, MTP acceptance
    on the p2 prompt was ~63%; with the normalized hidden it reached 100%.
  - **Catch-up**: on every target forward the MTP block consumes each token at
    its position with the preceding target hidden: single-token decode runs
    MTP before the main layers using `pending`, then stores the new normalized
    hidden; batched prefill normalizes all rows once and runs MTP for `t=0..m`
    (t=0 uses pending, t>0 copies row `t-1`), then stores the last row.
- **Drafting**: `mtp_draft_first(token)` runs MTP at the target position using
  `pending` and returns logits; `mtp_draft_next(pos, token)` chains using the
  previous MTP `shared_head_norm` output (`chain=true`).
- **Session**: `SpecMode::Mtp` (`--spec mtp|nextn|native`), greedy only;
  `MTP_MAX_DRAFTS = 15` (verify block ≤16); drafts = `[argmax(logits)]` + `m`
  MTP drafts with `m = min(k_cur, 15, remaining-1)`; `--spec-k` up to 15; MTP
  adaptive grows to 15 on full acceptance and keeps block length on rejection.
  `supports_state_snapshot` is false while MTP is active (snapshots disabled;
  no prompt-prefix reuse), engine `reset` zeroes pending. `--spec prompt` is now
  allowed on dense qwen35 (uses `verify_drafts`); `--spec draft` remains
  rejected for qwen35, and qwen35moe speculation is still rejected. CLI help and
  the `qwen35 Vulkan backend` banner updated. Unit test for MTP mode parsing.

**Validation (dense Qwen3.5-4B-UD-Q5_K_XL, greedy, ctx 256; p2 = 54-token
`tools\ref\bench_p2.txt` prompt; all ids byte-identical to `--spec off`).**
- p2 54-token prompt + 16 generated:
  - baseline: prompt 1084.4 ms (49.8 t/s), gen **525.4 ms (30.5 t/s)**.
  - `--spec mtp --spec-k 15`: prompt 1015.5 ms (snapshots disabled saves the
    periodic captures), gen **388.8 ms (41.2 t/s)** = **1.35x** gen; drafted 16,
    accepted 16 (100%; includes x0); one verify block of 16 tokens:
    draft 69.4 + verify 325.3 ms.
  - same output text/ids `[561,3841,...,279]` (16 ids).
- p2 32 generated:
  - baseline: prompt 1117.4 ms, gen **1085.1 ms (29.5 t/s)**.
  - MTP `--spec-k 15`: prompt 1015.5 ms, gen **1406.9 ms (22.7 t/s)**; drafted
    35, accepted 29 (82.9%; MTP-only 26/33 ≈ 79%). Step1 block 16 all
    accepted (438.7 ms); step2 block 16 rejected at r=10 → rollback replay of
    10 accepted tokens (step 625.6 ms, verify 308 + draft 62 + rest 255).
  - MTP `--spec-k 8`: gen 1497.6 ms (21.4 t/s), drafted 34, accepted 28
    (82.4%).
- short prompt `"The capital of France is"` + 8 generated:
  - baseline: prompt 160.3 ms, gen 242.2 ms (33.0 t/s), ids
    `[11751,13,198,32,13,2912,198,33]`.
  - MTP `--spec-k 8`: gen 996.3 ms (8.0 t/s), drafted 16, accepted 6 (37.5%);
    two rejection rollbacks; ids exact.
- `--spec prompt` on dense qwen35 (p2, 16 gen):
  - ngram 3, k=4: gen 635.9 ms (25.2 t/s), drafted 14, accepted 14 (100%);
    ids exact; slower than baseline (525.4 ms).
  - ngram 1, k=4: gen 1009.9 ms (15.8 t/s), drafted 16, accepted 12 (75.0%);
    exercised r=0 and partial rejects; ids exact.
- `--spec mtp --spec-k 15` via `serve` (ctx 512, two requests, p2, 16 gen):
  prompt 1016/1014 ms, gen **395/386 ms (40.5/41.5 t/s)**, 0 cached (snapshots
  disabled); both completions identical to the baseline prefix.
- Regressions: `--spec off` 8-gen short ids and p2 16-gen ids unchanged; prompt
  spec still exact; `cargo build --release` clean; `cargo test --workspace`
  passes (serve unit tests now 4, engine 5, gguf 4, tokenizer 1).
- `qwen35moe` speculation still rejected (`--spec mtp`/others error).

**Honest assessment.** MTP is exact and pays off when blocks are fully
accepted (p2 16-gen: 1.35x generation). With a mid-block rejection, rollback
currently replays the accepted prefix with batched forward (~250 ms for r=10),
which makes the 32-gen p2 case slower than baseline despite 83% acceptance;
short prompts with low MTP acceptance are much slower. Next: checkpoint GDN
state inside the batched verify (avoid replay), confidence-based MTP draft
stop, then qwen35moe MTP (`blk.40` with expert routing).

'''
