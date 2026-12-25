# Round 134 handoff — Tier 1 completion: Muse verify default-on, prompt logprobs + think history, schema unions/Unicode, Qwen35 MTP negative, femto pool

**Scope:** the round-133 "what's left / Tier 1" list, completed before any new
recommendations. One GPU / one `inferdna2` at a time; root ran final checks
sequentially after GPU agents released the lock. Main tree commit is round 134
(see `git log -1`). Detailed evidence: [round134_verify.md](round134_verify.md);
per-task reports: `muse_verify_r134.md`, `serve_r134.md`, `json_schema_r134.md`,
`qwen35_mtp_r134.md`, `femto_gpu_r134.md`.

## Landed in main tree

| # | Change | Files | Evidence |
|---|--------|-------|----------|
| 1 | **Muse GPU verify default-on** with auto gate + near-tie fallback (rollback-journal replay on CPU-baseline path) | `muse_cpu.rs` (+588/−60), `muse_gpu.rs` (+33/−4) | 19/19 sweep exact incl. r131 short-DFlash case; p2 DFlash n16 gen 1960.4→1748.5 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), ids identical; short prompts stay CPU baseline; forced `=1` exact (1 fallback, verify2 CPU==GPU maxdiff 0.0); env `=0/off/false/no/empty` allocation-free CPU; ignored parity test passes on main build (38.4 s) |
| 2 | **Completions `echo:true` + `logprobs`/`top_logprobs` prompt-position logprobs** (was 400) | `session.rs`, `server.rs` | Qwen3 live A1–A9 PASS: arrays aligned P+G, first prompt token null, prompt j≥1 exact log-softmax from token-by-token replay; echo+logprobs:0 off; echo:false unchanged; streaming n=1/n=2 echo chunks; greedy tokens/top-1 equal to normal prefill, first Δ 0.003858 / max Δ 0.036059 (Qwen3), Qwen4 short 0 / long 0.001982; replay deterministic; cost 44-tok prompt 28→278 ms |
| 3 | **Think-turn raw full-turn token history for Qwen3/Qwen3-MoE** (Qwen4 effort-high/Qwen3.5 excluded with template evidence) | `history.rs`, `server.rs`, `session.rs` | Qwen3 live: turn1 146 gen; turn2 prompt 188 cached **168** (ON) vs 22 (OFF); `record think ids=146 reencode=146 equal=true`; edited content → canonical fallback 200; `think=false` follow-up fallback 200; Qwen4/Qwen3.5 template blockers in `serve_r134.md` |
| 4 | **JSON Schema object/array `anyOf`/`oneOf`/`allOf` + regex `\p{...}`/`\P{...}`, `\b`/`\B`, latent UTF-8 pending-range fix; soundness fixes** | `json_grammar.rs` (+2568/−126), `Cargo.toml` + `regex-syntax 0.8` (cached; Cargo.lock edge) | json_grammar **58** tests (46+12), serve **116**; live r133 script **54/54**, new `r134_schema_live2.py` **16/16** (object anyOf/oneOf/allOf, array anyOf/allOf, `^\p{L}+$`, `^\bcat\b$`, 400 matrix); lookaround/backrefs stay 400 with documented blockers |
| 5 | **Donor snapshot sharing: closed, no code** | — | 9 restores median **14.8 ms / 63.9 MiB** (~4.5 GB/s), saves ~53 ms; restore = 4.4 % full-reuse wall, 0.6–1.3 % cold/turn-2; pool already gives cross-track reuse → not worth it |
| 6 | **Femto 64-gen / pool 4096 validation: closed, no code** | — | 64-gen @3072 5771–5905 ms, 217 evictions, ids identical 3×; @3584 (2157 slots) 0 evictions, 5960 ms, same ids; 3840/4096 **alloc fail** (`size=800232 type=3`); keep 3072; 4096 unsafe |

Tests on merged main: **203 passed / 25 ignored / 0 failed** (engine 63+25i,
gguf 10, model 3, serve 116, tokenizer 11); build green. Logs
`r134_main_tests1.log`, `r134_main_build1.log`.

## Negative / closed with evidence

- **Qwen35-MoE batched MTP retry — NOT landed** (`qwen35_mtp_r134.md`):
  opt-in `INF_Q35MOE_MTP_BATCH=1` patch (44 KB, worktree + saved
  `tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch`) implements
  k adaptation (grow on full accept, shrink on rejection), per-prompt k reset,
  cheap catch-up (keep−1), resident MTP experts (330 MiB). ABBA 3 prompts
  32-gen at 3072 cache: batch vs seq **+3.7 % P1, +22.7 % P2, −7.1 % P3;
  aggregate +7.6 % slower**; MTP still slower than `--spec off` on all 3.
  Batched verify wins only at block m≥6; rollback replay ~99–128 ms flat vs
  35–40 ms/token; P2 has 8 rollbacks keep 1–4. Default-cache caveat: at 86
  slots resident slab + 84 MiB rollback backups don't fit → batch silently
  degraded to sequential. Parity exact (all 14 runs + r133 off ids, rollback
  keep 1–5 + full accepts); ignored test passed 97.7 s. **Default stays
  sequential MTP; no main-tree change.**
- **Regex lookaround/backrefs remain 400** (soundness blockers: backrefs
  non-regular/unbounded capture tracking; lookahead needs product
  construction with continuation; lookbehind reverse automaton). Unicode
  properties, scripts, binary props, `\b`/`\B` landed. `not` on
  object/array and sibling allOf+anyOf/oneOf now clear 400 (were silently
  ignored in r133).
- **Think history Qwen4 effort-high / Qwen3.5** blocked by template scaffold
  evidence (Qwen4 history emits `assistant\n thinking` + fixed ` réponse`
  while generation has reasoning then ` resposta`; Qwen3.5 history strips
  think scaffold). Qwen3/Qwen3-MoE supported.
- **Prompt logprobs**: generated logprobs under `echo:true` come from the
  token-by-token replay pass and differ numerically from batched-prefill
  logprobs by ≤0.036 (Qwen3) / ≤0.002 (Qwen4) while greedy tokens/top-1 are
  equal; prompt logprobs are exact on the replay path. `echo+logprobs` forces
  full replay (`reuse=0`), so prompt cost is token-by-token (~10× batched
  prefill for 44 tokens).
- **Muse caveats**: threshold 0.5 empirical (19-case/35-chunk sweep; max GPU
  margin at a flip 0.0765); auto gate `start>=32` heuristic (context 20–54
  untested); end snapshots while state dirty hold GPU-derived KV rows and
  `restore_state` clears the journal (within-generation rollback exactness
  not proven across reused dirty snapshots; p2 margins ≥2.4); draft taps
  from non-fallback chunks could in principle change a draft list.
- **Donor sharing**: not implemented by decision (measurement above).

## Residual after round 134 (not a promise list)

1. Qwen4 MTP/DFlash2 (blk.40 + batched verify + no local oracle) — research backlog.
2. Qwen4 grouped/async MoE, multi-row mHC-down, u64 cache slots >90.
3. Muse draft-on-GPU (VRAM), faster IQ3_XXS GEMM variants (all tested variants negative/noise).
4. Qwen35-MoE batched MTP: only worth revisiting if a block-rollback scheme
   cheaper than flat 99–128 ms or higher acceptance at k≥6 is found; k
   adaptation/resident/catch-up improvements are in the saved patch.
5. Regex lookaround/backrefs; Qwen4/Qwen3.5 think history; multi-track donor
   sharing (measured not worth it); prompt-logprob replay cost if batched
   prompt scoring becomes available.

## Artifacts

- Reports (tracked): `muse_verify_r134.md`, `serve_r134.md`,
  `json_schema_r134.md`, `qwen35_mtp_r134.md`, `femto_gpu_r134.md`,
  `round134_verify.md`, `round134_handoff.md`.
- Logs/scripts in `tools/ref/scan_work/`: `r134_main_tests1.log`,
  `r134_main_build1.log`, `r134_schema_live_run.log`,
  `r134_schema_live2_run2.log`, `r134_serve_live_root.log`,
  `r134_r133_serve_live_root.log`, `r134_serve_donor.log`,
  `r134_muse_root_run.log`, `r134_muse_ignored_root.log`,
  `r134_q35mtp/` (bench JSONs, `bench_ab.ps1`, `parity_r134.py`, patch,
  `test_ignored.log`), `r134_muse/` (sweeps), `r134_muse_verify.patch`,
  `r134_q35mtp_report.md`, `r134_femto_pool_report.md`, `r134_schema_live2.py`.
- Worktrees removed; `gpu.lock` absent; no agent/inferdna2 processes.
