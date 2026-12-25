# r133 — Qwen35-MoE MTP: batched verify (task-31)

Date: 2026-12-25 (round 133). Clean HEAD `6eb92ae`. Owner: `qwen35-mtp`.
Scope: `crates/inferdna2-engine/src/qwen35moe.rs` (+ no new shaders). Model:
`S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB).
**HALTED mid-validation by user order (stop GPU runs). Final state: `qwen35moe.rs` reverted to HEAD; patch saved at `tools/ref/scan_work/r133_q35mtp/qwen35moe_batched_verify.patch`; nothing landed; defaults unchanged.**

## TL;DR

- MTP verify path is `Qwen35MoeEngine::verify_drafts` (`qwen35moe.rs`): target `forward_token` per draft token (sequential), full recurrent-state host snapshot (62.8 MiB) per step, rollback restores the snapshot and replays accepted drafts token-by-token.
- Implemented **batched MTP verify** in an isolated HEAD worktree: one layer-major batched target chunk over all draft tokens (`BatchOut::All`: grouped routed MoE + batched q35 attention/GDN + per-token logits via one `gemm_q6k` head GEMM), device-side GDN backups (conv/delta) instead of host snapshot, one batched replay chunk on rejection, and MTP catch-up (`mtp_forward` for accepted positions with pre-verify pending + batch `bxn` hidden rows) in `set_pos`. Sequential verify kept behind `INF_Q35MOE_MTP_SEQ=1` / fallback.
- **It ran end-to-end and was greedy-exact on 3 prompts** (32/32/32 generated tokens, identical text to the `--spec off` baseline; 19 spec steps, 10 partial/zero-acceptance rollbacks exercised). The built binary is preserved at `tools/ref/scan_work/r133_q35mtp/inferdna2_batched.exe`.
- **But it is not a net speedup yet → REVERTED (not landed).** Batched target verify is 15–27 % faster than sequential per block on P1, but MTP catch-up (m × `mtp_forward`, ~5–9 ms each, now in `set_pos`/`rest`) + rollback replay eat the gain: P1 end-to-end flat (16.9 vs 16.9 tok/s). On P2/P3 (story/prose, low draft acceptance 28.9 % / 62.2 %) MTP is much slower than `--spec off`; the batched verify does not fix the MTP economics there.
- Incomplete before HALT: sequential MTP baseline for P2/P3 (`before_mtp_k4/k8` killed), `after_mtp_k8` (only P1 + part of P2), `after_mtp_k4_seq`, explicit token-id parity runs, execution of the added ignored test, `cargo test --release --workspace`.

## (1) Current MTP verify path (inspection, DONE)

- `session.rs` spec loop (`SpecMode::Mtp`): `drafts = [x0] + m` where `x0 = argmax(logits)` and `m = spec_k_cur.min(15).min(remaining-1)`; drafts built by `mtp_draft_first` / `mtp_draft_next`; `verify_drafts(&drafts)` returns target logits after every draft; greedy compares `drafts[i]` vs `argmax(logits / lds[i-1])`; `set_pos(base+keep)` rolls back; `decode_token(next)` feeds the bonus/replacement token; `k_cur` grows to 15 on full acceptance, **stays at the requested block length on rejection** (comment assumed flat batched verify cost).
- `qwen35moe.rs` (HEAD): `verify_drafts` = `snapshot_verify_state()` (host read of all non-full layers' conv+delta, 62.8 MiB) + per-draft `forward_token(d, true)` (which also runs `mtp_forward(pos, token, false, false)` MTP catch-up for every draft) + `lds.push(self.logits())`. `set_pos` restores the snapshot + `pending_save`, replays `keep` accepted drafts with `forward_token(d, false)`.
- **Latent rollback bug found in HEAD `set_pos`:** replay ran with `self.pos` still at `base + m` (end of verified block), not at `base`; replayed accepted tokens were fed at wrong positions (GDN math is position-independent but full-attention layers attended the wrong/verify KV, and replay wrote KV at wrapped positions). Dense `qwen35` correctly sets `self.pos = vs.base` before replay. Fixed in the (unlanded) patch for both batched and sequential branches. On P1 the old binary's output happened to match the baseline 32/32 tokens (see below), so this is reported as a code-inspection finding, not an observed failure.

## (2) Measurements (RX 6600M, arena=1, ctx default 16384, `bench --runs 1 --max-new 32`, 3 prompts, greedy)

Prompts: P1 `The capital of France is` (5 tok), P2 `Once upon a time, in a small village by the sea,` (13 tok), P3 `Write a Python function that returns the sum of two integers.` (12 tok).
`before_*` = HEAD binary `inferdna2_before.exe` (old sequential verify). `after_mtp_k4` = patched binary (batched verify default, `--spec mtp --spec-k 4`). Raw: `before_off.json/.err`, `after_mtp_k4.json/.err`, `base_mtp_k4.log`.

### End-to-end (bench)

| Config | P1 decode ms / tok/s | P2 decode ms / tok/s | P3 decode ms / tok/s | drafted / accepted | text vs off |
|---|---|---|---|---|---|
| before `--spec off` | 1941.8 / **15.96** | 2249.6 / **13.78** | 1114.3 / **27.82** | – | baseline |
| before `--spec mtp --spec-k 4` (seq) | **1892.2 / 16.9** (run, `base_mtp_k4.log`) | *not measured (killed)* | *not measured (killed)* | P1 31/28 (90.3 %) | P1 ids identical |
| after `--spec mtp --spec-k 4` (batched) | 1893.2 / **16.9** | 3938.6 / **8.12** | 2506.3 / **12.77** | P1 31/28 (90.3 %); P2 76/22 (28.9 %); P3 45/28 (62.2 %) | **3/3 identical** |

Per-prompt prefills (after): 648.5 / 794.7 / 551.8 ms (higher than before-off 311/401/315 ms because MTP-active prefill is token-by-token + `mtp_forward` catch-up; pre-existing MTP limitation, not changed by this patch).

### Per-block verify: sequential vs batched (P1, same prompt/steps m=5,5,6,7,8)

| step (base) | m | sequential verify_ms (incl. catch-up) | batched verify_ms (target batch + head) | batched `rest` (set_pos catch-up + replay + emit + next decode) | seq verify+rest | batched verify+rest |
|---|---|---|---|---|---|---|
| 5 | 5 (r=2 rejected) | 269.3 | 247.7 | 159.1 | 391.9 (rest 122.6) | 406.8 |
| 8 | 5 (r=5) | 207.1 | 178.5 | 76.4 | 251.1 (rest 44.0) | 254.9 |
| 14 | 6 (r=6) | 256.8 | 203.2 | 71.2 | 300.0 (rest 43.2) | 274.4 (**−8.5 %**) |
| 21 | 7 (r=7) | 291.9 | 217.6 | 65.5 | 337.7 (rest 45.8) | 283.1 (**−16.2 %**) |
| 29 | 8 (r=8) | 315.3 | 231.6 | 174.9* | – | – |
| mean | | **268.1** (target+catch-up) | **215.7** (target only) | | | |

\* last step rest includes emit/break overhead; no next decode. Note `verify_ms` in the old path already contains per-draft MTP catch-up (`~7 ms × m`), whereas the batched path moves catch-up to `set_pos` (`rest`). Net for fully-accepted blocks: −8.5 % / −16.2 %; the zero/low-acceptance step (r=2, first step also cold MTP staging 214 ms draft) is slightly worse because rollback now replays one batched chunk + catch-up for `keep` accepted positions.

Other batched verify samples: P2 m=9: 157.5–219.3 ms (11 accepted/73); P3 m=9–10: 228.9–296.5 ms. `after_mtp_k8` (k=8 → blocks grow to 9/10/11/12; partial, killed after P2): P1 m=9: 304.6, m=9: 215.5, m=10: 260.2, m=8: 231.5; P2 m=12: 305.3, 254.6, 253.7, 245.6, 243.1, 225.7 — i.e. a 12-token batched verify costs ~226–305 ms (≈19–25 ms/token) vs off decode 35.9 ms/token on P3. Draft block cost 53–102 ms (6–8 ms/draft).

### Why P2/P3 lose vs off

- P2/P3 draft acceptance is poor (P2 22/76 = 28.9 %, P3 28/45 = 62.2 %) and `bench` does not reset `spec_k_cur` between prompts, so P1's growth (4→8) makes P2/P3 start at k=8 → blocks of 9–12 drafts, most rejected, each rejection paying replay + catch-up. Per step: draft 40–140 ms + verify 200–300 ms + rest 100–205 ms ≈ 340–580 ms for 3–7 emitted tokens = 55–120 ms/token vs 35.9–72.6 ms/token off.
- Sequential MTP on P2/P3 was not measured before HALT, so the split between "MTP is bad on these prompts" and "batched verify is worse than sequential there" is **unverified**. What is measured: batched verify alone is faster per block than sequential on P1; end-to-end P1 is flat; P2/P3 are slower than off.

## (3) Parity / rollback evidence (DONE for texts, partial for explicit ids)

- `after_mtp_k4` ran to completion (`exit 0`): generated text **identical to `before_off` on all 3 prompts** (128/133/116 chars; 32/32/32 tokens). P1 = ` Paris.\nThe capital of France is Paris.\n…` loop; P2/P3 exact match too. Steps: 19 total; P1 r=[2,5,6,7,8]; P2 r=[4,3,2,1,1,2,4,2,3] (every step partial/zero-accept → rollback+replay+catch-up exercised); P3 r=[5,9,2,5,7]. Greedy temp 0.
- P1 explicit ids: `base_mtp_k4.log` (old seq) ids `[11751,13,198,760,6511,314,9338,369]×4` == `before_off` P1 text; batched P1 produced the same 32 tokens (same text; emitted reconstruction from `after_mtp_k4.err` matches the same sequence).
- Batched vs sequential **token-id** runs across 3 prompts (`inner_parity.ps1`: old off / old seq / new batched / new seq, arena=0, `--token-ids`): **killed by HALT before producing output** (`par_*` files absent). `after_mtp_k4_seq` and `after_mtp_k8` incomplete (only `after_mtp_k8.err` up to P2 partway; `.json` empty).
- Rollback/snapshot: MTP disables prefix snapshots (`supports_state_snapshot` false while `mtp_active`), so no snapshot interaction to test in MTP mode. Rollback correctness is covered by the 3-prompt exact parity above (10 rollbacks, keep from 0..5).

## (4) Focused test (added + compiled, NOT executed before HALT; not landed)

`qwen35moe_mtp_batched_verify_rollback_matches_sequential` (`#[ignore]`, in the saved patch): one engine instance; prefill P1; draft 5; batched verify; force keep=2 rollback; feed token 369; record greedy target logit argmax + next MTP draft argmax; `reset()`; prefill; replay accepted prefix + 369 token-by-token; assert same argmaxes, draft argmax, and `max|dlogit| < 0.05`. Compiled (`cargo test --release -p inferdna2-engine --lib --no-run`, worktree, exit 0); test binary built at `S:\work\q35mtp_wt\target\release\build\inferdna2-engine\3063d16586ab67e8\out\inferdna2_engine-3063d16586ab67e8.exe` (worktree removed per HALT; binary not preserved).

## (5) Build / tests

- Isolated HEAD worktree `S:\work\q35mtp_wt` (removed per HALT): `cargo build --release -p inferdna2-cli` green (needed `INF_GLSLANG=S:\work\inf\tools\glslang\bin\glslang.exe`; `tools/glslang` is untracked).
- **Not run:** `cargo test --release --workspace`. Blocked in the shared tree: `crates/inferdna2-engine/src/femto_gpu.rs` was mid-edit by a concurrent teammate (`E0609/E0560 UploadScratch` fields `staging`/`cmd`/`fence`) so the workspace did not compile; `target/release/inferdna2.exe` was also locked by other agents' runs. Under HALT, no further builds/tests were attempted.
- Not run: cuda/vulkan smoke of the patch on main tree; nothing was landed.

## Per-item status

| # | Item | Status |
|---|---|---|
| 1 | Inspect MTP verify path | **DONE** — sequential per-draft `forward_token`, 62.8 MiB host state snapshot/step, replay rollback; latent rollback-position bug found (replay at `base+m`) |
| 2 | Baseline benchmark (seq MTP + off) | **PARTIAL** — off (3 prompts) + seq MTP k4 P1 (`base_mtp_k4.log`) measured; seq MTP k4/k8 for P2/P3 killed by HALT before running (`before_mtp_k4.json` empty, `before_mtp_k8` never started) |
| 3 | Batched verify implementation | **DONE then REVERTED (not landed)** — implemented + ran; 15–27 % faster target verify per block, but P1 end-to-end flat and P2/P3 slower than off → not a net win; patch saved, file reverted to HEAD |
| 4 | Greedy id parity (≥3 prompts) | **PARTIAL/DONE for text** — batched MTP text == off baseline text exactly on P1/P2/P3 (32 tokens each, 10 rollbacks); explicit `--token-ids` triple + new-seq leg killed before output; no id mismatch observed |
| 5 | Rollback/snapshot correctness | **DONE (via parity)** — rollback paths exercised on all 3 prompts; snapshots are disabled with MTP; ignored test compiled but not executed |
| 6 | Focused test | **BLOCKED (not executed)** — added/compiled in patch; HALT stopped before run |
| 7 | `cargo test --release --workspace` + build on main tree | **BLOCKED** — shared tree broken by concurrent `femto_gpu.rs` WIP at the time; exe file locked by other agents; HALT forbids further builds |

## Recommendation / next steps (for follow-up, not done)

1. Keep default MTP behavior unchanged (as now, HEAD). If batched verify is revisited, land it **opt-in** (`INF_Q35MOE_MTP_BATCH=1`) only after: P1/P2/P3 same-window A/B vs `--spec off` and vs sequential MTP, explicit token-id parity, and the ignored rollback test passing.
2. The real lever for MTP on MoE is not verify alone: reduce catch-up cost (batch or skip MTP catch-up for accepted tokens? current catch-up = m × `mtp_forward` ≈ 5–9 ms each), shrink `spec_k_cur` on rejection (currently kept at 8–12 → 9–12 drafts verified per step with 20–60 % acceptance), and reset `spec_k_cur` between prompts in `bench`. Batched m=12 verify is ~226–305 ms; with low acceptance it cannot pay for draft+catch-up+replay.
3. Rollback-position fix (`self.pos = vs.base` before replay) is independently correct and worth landing with the test, even if batched verify is not.

## Artifacts (`tools/ref/scan_work/r133_q35mtp/`)

- `qwen35moe_batched_verify.patch` (26 KB; full unlanded patch: batched verify, catch-up, rollback fix, ignored test)
- `inferdna2_before.exe` (HEAD binary), `inferdna2_batched.exe` (patched binary built from clean HEAD + patch at 20:21:40; worktree removed)
- `before_off.json/.err` (3 prompts, off, old binary); `base_mtp_k4.log` (P1 seq MTP k4, old binary)
- `after_mtp_k4.json/.err` (3 prompts, batched MTP k4, complete); `after_mtp_k8.err` (partial: P1 + P2 steps, killed); `after_mtp_k4_seq.err` (load only, killed)
- `analyze.py`, `smoke_p1.ps1`, `inner_after.ps1`, `inner_parity.ps1`, `before_bench.ps1`, `before_mtp.ps1`, `after_bench.ps1`, `build_wt.log`, `build_test.log`, `check1.log`
- Empty `/ absent`: `before_mtp_k4.json`, `before_mtp_k8.*`, `par_*`, `new_p1_*`, `old_p1_*` (jobs killed before completion)
