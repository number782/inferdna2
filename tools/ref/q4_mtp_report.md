# Qwen4 MTP (`--spec mtp`) bring-up — draft engine, exact semantics, measured greedy acceptance, verify requirements

Task: finding #2 of `qwen4_q6xl_replication.md` — make Qwen4 MTP drafting work with the separate
`c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf` file, ideally with batched target verification, preserving
greedy parity. Worktree: `S:\work\inf\tools\ref\scan_work\q4_mtp_wt` (branch `q4-mtp`, based on
`f1747c6`). Work was limited to ~75 min; this report is honest about what is and is not delivered.
Committed on `q4-mtp`: **`cb446b4`** ("Qwen4 MTP: host reference draft engine + mtpcheck acceptance probe");
unit test `qwen4_mtp::tests::rmsnorm_global_matches_manual` passes (`cargo test --release -p inferdna2-engine qwen4_mtp`).

**Verdict.** The hard semantic question is answered and implemented: a host reference MTP engine
runs the standalone Q8_0 MTP GGUF end-to-end over target residuals, and greedy acceptance on
Q6_K_XL is **65–93 % per drafted token** (including the anchor), **3.25–4.25 emitted tokens/round**
at `--spec-draft-n-max 3`, on three prompts. That is strong evidence the math/layout is right
(wrong MTP math yields near-zero acceptance). **`--spec mtp` is not end-to-end wired yet**: target
verification still needs a batched multi-token Qwen4 forward plus GDN/QSA/MTP state rollback, and
the host draft reference costs ~500 ms/draft so it is a correctness oracle only. The measured
acceptance and cost model say MTP at k=3 needs a verify pass ~**1.25–1.4×** cheaper per token than
decode to win; the existing `prefill_batch` path will not provide that at m=4 (evidence below).

## 1. Exact MTP semantics (verified against pinned llama.cpp)

Sources read: `tools/ref/scan_work/llama_pinned/src/models/qwen4exp.cpp` (`graph_mtp`, main graph
`t_h_nextn` at L616-619, `build_inp_embd_state`), `common/speculative.cpp`
`common_speculative_impl_draft_mtp` (L1982-2512), `llama-context.cpp` h_nextn rows; also
`docs/HISTORY/notes/QWEN4_MTP_PREFILL_ASSESSMENT.md` and the HF/GGUF tensor dump.

Market: both the target Q6_K_XL file and the standalone `mtp-Qwen4-35B-A3B-Q8_0.gguf` contain an
identical Q8_0 `blk.40.*` MTP block (plus Q8_0 `token_embd.weight` and `output.weight`); the
standalone file is 32 tensors / 1.87 GB and also matches the user's `-md` argument. Target has 911
tensors = 40 main + `blk.40` + heads/embedding/PLE. Only the 40 main layers run per target token;
the MTP layer is a separate 1-layer Qwen4 + draft head with its **own** QSA K/V history and indexer
pool.

For target token sequence `x_0..x_{N-1}` and target residual streams
`h_p = t_h_nextn(p)` (the wide mHC residual **after** all 40 layers, before the final head mixer;
shape `[hc=4][hidden=2048]`):

1. **Pairing (shift by one).** MTP position `p` consumes target hidden `h_{p-1}` and token `x_p`
   and predicts `x_{p+1}`. `p=0` uses zero hidden. In llama.cpp `process()` pairs each target batch
   token with the previous row's `h_nextn`; `draft()` starts at `pos0` with `pending_h` (target h
   of the last processed token) and `id_last` (the anchor token sampled from the target).
2. **NextN input.** `e = RMSNorm(embed(x_p), nextn.enorm)` (2048), repeated over 4 streams.
   `hn = RMSNorm(h_{p-1}, nextn.hnorm)` is **one RMS over all hc*hidden = 8192** (the `[8192]`
   weight) then reshaped `[2048, hc]`. Per stream `s`:
   `res[s] = nextn.eh_proj @ concat(e, hn[s])`; `eh_proj` is `[4096, 2048]` (Q8_0 here), input
   order `e` first then `hn[s]`.
3. **One Qwen4 QSA layer (`blk.40`)**: mHC attention read (`hc_attn_norm/down_inject/up`,
   Q8_0), QSA attention (16 q / 2 kv heads × 256, partial RoPE 64, 4 indexer heads × 128, top-2048
   from kpool=4; own KV history + indexer pool), mHC combine, mHC FFN read, routed MoE (256 experts,
   top-8; **all Q8_0 here**) + shared expert + sigmoid shared gate, mHC combine.
4. **Draft head / chain.** `hc_head_norm` (grouped RMS per stream) → `hc_head_down [8192,256]` →
   `/hc` → SiLU → `hc_head_up [256,8192]` → sigmoid-gated mean over streams (same shape family as
   target `mhc_head_mix`), then the MTP file's **own** `output.weight` (Q8_0, 248320×2048). The
   final residual `h_mtp(p)` feeds the **next chained draft**: draft `p` uses `(h_{p-1}, x_p)`,
   draft `p+1` uses `(h_mtp(p), drafted_token)`.
5. **Verify catch-up.** Target verification processes anchor + drafts at positions `p..p+k`; the
   MTP state must then be advanced with **target** hidden pairs `(h_{q-1}, x_q)` for accepted
   positions, overwriting draft-time MTP cells. A draft-chain hidden is only for speculative
   steps. Our offline simulation reproduces this: committed state advances only over accepted
   tokens with target `h`; each round's draft chain runs on a snapshot/restore copy.

The Qwen4 target side is otherwise unchanged: `t_h_nextn` is exactly `mhc_res` after `finish_head`'s
final MoE combine (`Qwen4Cpu::last_residual()` reads it; GPU path `read_residual`, CPU path saves
it). The layer's K/V/pool are per-MTP and do not touch the 40 main layers' state.

## 2. Implemented (mergeable on `q4-mtp`)

- **`crates/inferdna2-engine/src/qwen4_mtp.rs`** (new):
  - `Qwen4Mtp::open(&target_cfg, mtp_path)`: validates metadata/shapes, dequantizes the small dense
    MTP tensors (attention, mHC, nextn, shared expert, router, head mix; ~220 MB f32), keeps
    `token_embd`, routed experts and `output.weight` as Q8_0 mmap slices with row-by-row dequant +
    dot. Uses the **target's** `ModelConfig`: the standalone MTP GGUF has no PLE metadata
    (`from_gguf_set` on it fails), only geometry.
  - `forward(h_in, token, pos, need_logits) -> {h, logits}`: the full semantics of §1; own QSA
    state; reuses `qwen4exp::{qsa_attention_step_hist, mhc_combine, topk_softmax_rows}` and the
    CPU reference `mhc_mix_par`/`mhc_head_mix_par` for identical per-row accumulation order.
  - `evaluate_mtp(...)`: llama.cpp-style greedy round simulation over a target trajectory and
    target residual rows; reports per-round accepted/drafted, tokens/round, draft timing, and the
    batched-verify budget. Also the testable API for future Session integration.
- **`Qwen4Cpu::last_residual()`** in `qwen4_cpu.rs` (reads GPU residual or saved CPU residual);
  visibility changes for `dequant_tensor`, `mhc_mix_par`, `mhc_head_mix_par`, `topk_softmax_rows`.
  No `qwen4_gpu.rs` edits → no conflict with the Q6_K GPU-MoE work.
- **`inferdna2 mtpcheck`** CLI (`crates/inferdna2-cli/src/main.rs`): runs the target greedy
  trajectory (head on every token so every `h_nextn` row exists), then probes the MTP file and
  prints acceptance + cost model. Flags: `--mtp`, `--prompt`/`--prompt-ids`, `--max-new`, `--ctx`,
  `--draft-k` (drafts after the anchor; default 3 = llama `--spec-draft-n-max 3`), `--debug`.

Run recipe for the Q6_K_XL pack:

```powershell
$env:INF_QWEN4_HOST_MOE='1'; $env:INF_QWEN4_CACHE_SLOTS='32'
target\release\inferdna2.exe mtpcheck c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf `
  --mtp c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf --prompt "The capital of Germany is" `
  --max-new 16 --ctx 4096 --draft-k 3 --debug
```

Serialized GPU runs used `python tools/ref/scan_work/gpu_lock.py 600 -- <command>`; target load
is still ~41 s in host-MoE mode, so each probe is ~70 s.

## 3. Measured greedy acceptance (Q6_K_XL target, standalone Q8_0 MTP, ctx 4096, host-MoE, 32 slots)

| prompt | target greedy | rounds | accepted / drafted (incl. anchor) | emitted tok/round | MTP-only accepted after anchor | target ms/tok (loaded window) |
|---|---|---:|---|---:|---:|---:|
| `The capital of France is` | `" Paris. The capital of Spain is Madrid. The capital of"` | 4 | 9/13 = **69.2 %** | 3.25 | 5 (1.25/round) | 62.3 |
| `The capital of Germany is` | `" ____________.\n\nThe capital of Germany is **Berlin**.\n\nIt serves as"` | 4 | 13/14 = **92.9 %** | 4.25 | 9 (2.25/round) | 64.9 |
| `Write a short Python function that returns the sum of two numbers.` | `"\n\nThe function takes two parameters, `a` and `b`, and returns their sum using the"` | 6 | 15/23 = **65.2 %** | 3.50 | 9 (1.5/round) | 73.5 |

`draft_k=3` = 4 verify items per round (anchor + 3 drafts); accepted includes the anchor (always a
target argmax). Per-round accepted/drafted: France `2/4 2/4 4/4 1/1`; Germany
`4/4 4/4 3/4 2/2`; Python `1/4 1/4 4/4 4/4 2/4 3/3`.

Target greedy ids on France match the documented Q6_K_XL trajectory
`[11751, 13, 561, 6511, 314, 17163, 369, 23327, 13, 561, 6511, 314]` (first 8 from
`qwen4_q6xl_replication.md` §3), so the target path is unchanged and deterministic across runs.
Logs: `q4_mtp_run1.log`, `q4_mtp_run2.log`, `q4_mtp_run3.log`.

Interpretation: acceptance is prompt-dependent (65–93 %); the Germany prompt also shows a 4/4
draft round for a full 5-token emission (anchor + 3 drafts + bonus). The 2nd/3rd rounds of France
and the first two rounds of Python (1/4) are where the chain loses — later tokens diverge near
near-ties, consistent with the target's own near-tie sensitivity. More prompts would be needed for
a stable mean; these three give **~76 % overall** (37/50) at k=3.

## 4. Draft cost and what production needs

Host reference draft: **~500 ms/draft** (6555 ms / 13 drafts France; 7135/14 Germany;
11548/23 Python), dominated by row-by-row scalar dequant + f32 dot of the 540 MB Q8_0
`output.weight` (plus ~220 MB dense and 28 MB selected experts). That makes the host path a
correctness oracle only (cost model prints a negative verify budget).

Production draft must run on the GPU; estimated **~4–6 ms/draft** once built:
- one QSA layer + mHC + 8 Q8_0 experts (dense ~40 MB, experts ~28 MB per draft; can stream or keep
  resident — Q8_0 MTP dense+head ~660 MB if kept resident; experts small enough to stream);
- 540 MB Q8_0 `output.weight` GEMV via existing `gemv_q8k0` (or Q6_K head if reusing the target
  head? Note MTP has its own Q8_0 head; llama -md uses it);
- optional: a dedicated 1-layer `MtpGpu` reusing `qwen4_gpu`'s QSA/mHC shader plumbing rather than
  teaching `Qwen4Gpu` about a 41st layer. The host `Qwen4Mtp` is the numeric oracle.
This is the next implementation step (roughly 1–2 focused days), independent of target verify.

## 5. Batched target verification — feasibility and evidence

`Qwen4Cpu` currently has no `verify_drafts`; `Runner::Qwen4` returns "speculative decoding is not
yet supported". State rollback is the other half: Qwen4 has 30 GDN recurrent layers (conv +
32×128×128 delta state, 65.9 MiB) and 10 QSA layers with append-only K/V history + indexer pool.
Accepting a draft prefix requires restoring the pre-verify state (or per-row checkpoints +
QSA pool snapshot), and the MTP layer's own QSA state must be rolled back to the accepted prefix.
`--spec mtp` in `Session` also disables snapshots (qwen35 precedent).

Can the existing layer-major `prefill_batch` be used as verify? Measured evidence says **not yet**:

- IQ3 GSQ-RCO target (same geometry, GPU-decided MoE + GPU QSA; host-MoE Q6_K cannot run batch
  prefill): warm repeated 5-token prompt, forced `INF_QWEN4_BATCH=1`, **119.5 ms**
  (23.9 ms/token, log `q4_mtp_iq3_bench_batch.log`). The token-path warm comparison was interrupted
  for GPU-lock coordination; from r131/r132 the token path at 2058 is 24.8 ms/token and batch
  reduces it only **−7.2 %** (47.35 s vs 51.02 s); 24/32-token prompts are −5.4 %/−6.6 %. Cold
  4-token probes gave token 222.7 ms vs batch 234.3 ms (includes per-request startup; not a clean
  steady-state comparison).
- Reason: batch currently amortizes dense GDN/QSA projections, but routed MoE (`record_moe_gpu`),
  QSA attention/select and the head remain per-row. At m=4 the verify cost is ≈ four token steps
  minus a small dense saving, not the 1.25–1.4× needed.
- A real verify path needs: (a) batched dense GEMMs (already in `gemm_*` for Q6_K/Q8_0/IQ,
  BF16 gaps as noted in `qwen4_batch_mtp_assessment.md`), (b) **grouped routed MoE for m=4** with
  unique-expert DMA once + route-order reduction (Q6_K support is exactly root's in-flight work),
  (c) batched head (`gemm_q6k`/`gemm_q8k0` for 4 rows), (d) GDN count=m/checkpoints + QSA
  per-row bounds + pool/ring snapshot/restore, (e) MTP state rollback/overwrite to accepted prefix.
  Item (b) is the dominant gap; root's Q6_K GPU-MoE support is the prerequisite for GPU QSA/batch
  on this pack at all.

**Break-even math** (from the measured target step and accepted tokens/round, k=3, 4 verify rows;
GPU draft assumed 5 ms/draft = 20 ms/round):

| prompt | D (ms/tok) | emitted/round | baseline/round | verify budget/round | budget/row | required verify speedup vs decode |
|---|---:|---:|---:|---:|---:|---:|
| France | 62.3 | 3.25 | 202.5 ms | 182.5 ms | 45.6 ms | **1.37×** |
| Germany | 64.9 | 4.25 | 275.7 ms | 255.7 ms | 63.9 ms | **1.02×** |
| Python | 73.5 | 3.50 | 257.3 ms | 237.3 ms | 59.3 ms | **1.24×** |

So at k=3 a verify that is ~1.3–1.5× faster per token than decode yields roughly **1.05–1.25×
end-to-end** (Germany-like acceptance best; France/Python need ~1.25–1.4×). Because the current
target is slow host-MoE, draft overhead is a relatively small share; if root's Q6_K GPU-MoE cuts
target decode to ~30 ms/tok, the same acceptance requires ~1.4–1.6× verify speedup (draft 20 ms vs
emitted 3.25–4.25 tokens × 30 ms = 98–128 ms), so verify batching quality matters even more.
Adaptive k (grow on full accept, as `Session` already does for MTP) helps the high-acceptance
prompts; `draft_k=2` would reduce draft cost and raise the acceptance rate but lowers tokens/round.

**llama.cpp comparison.** The replication check measured llama-server with the user's MTP flags at
**~20.5 tok/s warm short / ~26 tok/s warm cached-long** versus **~16.2 tok/s** for llama without
MTP (≈ +26 % on warm short), and `inferdna2` Q6_K_XL host-MoE at **~15–19 tok/s** today. These MTP
draft results are **consistent with recovering that ~+25–30 %** if verify reaches ~1.3–1.5×
per-row throughput; they are not evidence of exceeding llama. No side-by-side llama MTP run was
made in this pass (GPU lock reserved for the lead's bench/CPU-share matrix; llama numbers are taken
from `qwen4_q6xl_replication.md`).

## 6. What remains for `--spec mtp` end-to-end

1. **GPU MTP draft engine** (1-layer Qwen4 + head) using existing Qwen4 shaders or a small
   dedicated GPU module; validate its logits against `Qwen4Mtp` host reference (same tokens/hidden).
2. **Qwen4 `verify_drafts`** with `m = k+1` target rows; grouped Q6_K MoE + batched head; return
   logits per row; preserve greedy parity (the anchor argmax must equal the pre-verify logits).
3. **State rollback/checkpoints**: GDN conv/delta per-row checkpoints (or snapshot), QSA pool/ring
   snapshot; MTP state advanced with accepted target-h pairs; `Runner`/`Session` MTP arm already
   exists (qwen35) — copy its structure, add `Runner::Qwen4` MTP methods and residual plumbing
   (`last_residual` is the hook), gate `--spec mtp` on `qwen4exp` + `--mtp` path, disable snapshots
   while active, greedy-only.
4. **Acceptance measurement end-to-end**: compare `--spec mtp` output ids against `--spec off` on
   the oracles (France 12-token ids above, Germany, Python, 61/2058-token prompts), accepting only
   when ids match; report ms/tok on warm runs.

Merge notes: branch `q4-mtp` adds **no** changes to `qwen4_gpu.rs`, `session.rs`, docs or the
target's 40-layer path; it should merge on top of the Q6_K GPU-MoE work with only `lib.rs`
re-export/CLI help conflicts at worst. Worktree: `S:\work\inf\tools\ref\scan_work\q4_mtp_wt`.

## 7. Evidence index

- `q4_mtp_run1.log` (France, 12 gen, debug), `q4_mtp_run2.log` (Germany, 16 gen),
  `q4_mtp_run3.log` (Python, 20 gen).
- `q4_mtp_iq3_batch4.log`, `q4_mtp_iq3_tok4.log` (cold 4-token probes),
  `q4_mtp_iq3_bench_batch.log` (warm 5-token batch bench; token-path warm bench not completed).
- Reference sources: `tools/ref/scan_work/llama_pinned/src/models/qwen4exp.cpp`,
  `common/speculative.cpp`; `qwen4_q6xl_replication.md`; `qwen4_batch_mtp_assessment.md`;
  `qwen4_batch_r131.md`, `qwen4_batch_r132.md`, `qwen4_batch_r133.md`.
- Code: `crates/inferdna2-engine/src/qwen4_mtp.rs`, `qwen4_cpu.rs`, `qwen4exp.rs`, `lib.rs`,
  `crates/inferdna2-cli/src/main.rs` (commit `cb446b4` on `q4-mtp`; not pushed).
