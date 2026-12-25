# Round 134 — root sequential verification (Tier 1 completion)

Tier 1 from the round-133 "what's left" list: Muse verify default-on, Qwen35
batched MTP retry, serving gaps (prompt logprobs, think-turn history, donor
sharing decision), JSON Schema object/array unions + regex extensions, femto
64-gen/pool-4096 validation. One GPU / one `inferdna2` at a time; root ran
final checks sequentially after the GPU agents released the lock.

## Landed in main tree (commit round 134)

- **Muse verify default-on** (`muse_cpu.rs`, `muse_gpu.rs`): unset env → GPU
  verify ON; `INF_MUSE_GPU_VERIFY=0/off/false/no/empty` → CPU baseline
  (allocation-free). Auto gate: GPU verify only for chunks `start >= 32` by
  default; explicit `=1` forces all chunks; `INF_MUSE_GPU_VERIFY_MIN_CTX`
  overrides. Near-tie fallback: margin threshold **0.5**
  (`INF_MUSE_GPU_VERIFY_MARGIN`, 0 disables), with rollback-journal replay on
  the CPU-baseline path (plain same-chunk replay measured insufficient; see
  `muse_verify_r134.md`).
- **Serving** (`session.rs`, `server.rs`, `history.rs`):
  - completions `echo:true` + `logprobs`/`top_logprobs` now **200** with
    prompt-position logprobs (first prompt token null; prompt j>=1 =
    log_softmax(logits after j-1)[prompt[j]]; token-by-token replay forced,
    `reuse=0`; streaming echo chunk carries prompt entries; n>1 per-choice
    echo chunks; echo+logprobs:0 off; echo:false unchanged). Generated
    logprobs are self-consistent with the replay pass: greedy tokens/top-1
    equal to normal prefill; first Δ 0.003858 / max Δ 0.036059 (Qwen3-0.6B),
    Qwen4 short exact / long 0.001982; documented, bounded, not faked.
  - think-turn raw full-turn token history for **Qwen3/Qwen3-MoE** (records
    full raw ids incl. hidden reasoning; runtime-gated by
    `think_template_compatible`; replay at assistant content when current
    request thinks and content matches exactly; canonical fallback for
    unmatched/edited think history). Qwen4 effort-high and Qwen3.5 remain
    excluded with template evidence (`r134_tmpl_qwen4.txt`,
    `r134_tmpl_qwen35_4b.txt`).
  - donor snapshot sharing: **measured, not worth it** — 9 restores median
    14.8 ms / 63.9 MiB (~4.5 GB/s); saves ~53 ms; restore = 4.4 % of median
    full-reuse wall, 0.6–1.3 % of cold/turn-2; snapshot pool already gives
    cross-track reuse. No code.
- **JSON Schema** (`json_grammar.rs` + `regex-syntax = "0.8"` already locked):
  object/array `anyOf`/`oneOf`/`allOf` (union machine; oneOf only when
  branches provably disjoint; object/array merge with required/additional/
  min-max properties/items; distribution of unions under allOf); regex
  `\p{...}`/`\P{...}` (general categories, scripts, binary props, Unicode
  16 via cached regex-syntax), `\b`/`\B`, fixed latent `utf8_pending_range`
  bug; soundness fixes (`not` on object/array now 400; sibling
  allOf+anyOf/oneOf now 400). Lookaround/backrefs remain clear 400 with
  documented blockers (non-regular / product-construction work).
- **Femto**: no code; 64-gen/pool validation only (report `femto_gpu_r134.md`).

## Final build / tests (main tree, merged)

- `cargo test --release --workspace` → **203 passed / 25 ignored / 0 failed**
  (engine **63** + 25 ignored, gguf 10, model 3, serve **116**, tokenizer 11);
  release build green. Logs `r134_main_tests1.log`, `r134_main_build1.log`.
- `cargo test --release -p inferdna2-serve` = 116 passed (was 98 in r133;
  +18 serving/schema tests). `json_grammar` = 58 passed (was 46).

## Live verification on the merged build (`target/release/inferdna2.exe`)

- **Schema**: `r133_schema_live.py` → **54/54 checks passed**
  (`r134_schema_live_run.log`; updated 2 stale 400 expectations + new
  oneOf-object-overlap case). New `r134_schema_live2.py` → **16/16**
  (`r134_schema_live2_run2.log`): object anyOf `{kind:a,a:100}`, object
  oneOf `{kind:y,y:true}`, object allOf `{a:123,b:"..."}`, array anyOf
  `["1","2"]`, array allOf `[10,15,20]`, `^\p{L}+$` → `mer`, `^\bcat\b$` →
  `cat`, allOf string `apple`; 400s: oneOf-object-overlap `may overlap`,
  lookahead, backref, not-object, allOf incompatible, bad Unicode property,
  uniqueItems objects. (First run 12/16 was 3 wrong test needles + 2
  unsatisfiable test schemas — allOf closed branches with disjoint props and
  items missing `type`; fixed test, 16/16.)
- **Serving**: `r134_serve_live.py` → **ALL ROUND-134 SERVE LIVE ASSERTIONS
  PASSED** (`r134_serve_live_root.log`): A1–A9 prompt logprobs (arrays aligned,
  first null, top-k determinism, token-id prompts, echo+logprobs:0/echo:false/
  echo+top_logprobs, streaming n=1/n=2 echo chunks, kept 400s), B think ON
  (turn1 146 gen; turn2 prompt 188 cached 168; `record think ids=146
  reencode=146 equal=true`, `think sanitize total_overrides=1`), ON-edit
  canonical fallback, OFF cached 22; ON 168 > OFF 22. `r133_serve_live.py`
  updated matrix → **ALL ROUND-133 SERVE LIVE ASSERTIONS PASSED**
  (`r134_r133_serve_live_root.log`; echo+logprobs 200, echo+top_logprobs 200,
  n>1+stream+logprobs 200). `r134_serve_donor.py` (Qwen4) PASS: 9 restores
  median 14.8 ms, full-reuse wall 303–342 ms, restore 4.4 %.
- **Muse** (`r134_sweep.py` on merged build, `r134_muse_root_run.log`):
  - short r131 case paris n8: off ids `[13796,26,589,7963,323,11698,373,
    13796]`; default (auto gate, CPU chunks) same ids, fallbacks 0, gen
    2541.4→2533.6 ms.
  - p2 DFlash n16: ids identical `[589,7202,…,290]`; off gen 1960.4 ms /
    verify 1413 ms → default **1748.5 ms / 1206 ms (−10.8 % gen, −14.7 %
    verify)**, fallbacks 0.
  - `muse_gpu_verify_matches_cpu` ignored test on main build: **passed**
    38.42 s (`r134_muse_ignored_root.log`); forced mode fallback line
    `gpu_top1=26049 gpu_margin=0.0765 < threshold 0.5000`; verify2 rows
    CPU==GPU maxdiff **0.000000**, top1 11698 margin 0.001802; log
    `[muse] GPU verify: on (chunks start>=32, default auto gate; near-tie
    fallback margin 0.50)`.

## Qwen35-MoE batched MTP retry — **negative, not landed** (`qwen35_mtp_r134.md`)

Worktree `r134_q35_wt` @9936388; patch
`tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch` (44 KB,
qwen35moe.rs + session.rs; `git apply --check` clean; not applied to main).
Opt-in `INF_Q35MOE_MTP_BATCH=1`; k adaptation (grow on full accept, shrink to
max(1,accepted) on rejection); per-prompt k reset; cheap catch-up (keep−1
forwards); resident MTP experts (330 MiB). ABBA (off1,seq1,batch1,batch2,
seq2,off2), 3 prompts, 32-gen, `INF_Q35MOE_CACHE_MB=3072` (74 slots),
resident ON, decode mean of 2 runs:

| config | P1 | P2 | P3 | drafted/accepted |
|---|---|---|---|---|
| off | 1055 ms / 34.0 ms/tok | 1011 / 32.6 | 1172 / 37.8 | – |
| seq MTP (default) | 1519 / 47.5 | 2185 / 68.3 | 1834 / 57.3 | 30/27, 32/22, 30/27 |
| batch ON | 1575 / 49.2 | 2682 / 83.8 | 1703 / 53.2 | same |

Batch vs seq: **+3.7 % P1, +22.7 % P2, −7.1 % P3; aggregate 5960 vs 5538 ms
= +7.6 % slower**. Batched verify only wins at block m≥6; batched rollback
replay ~99–128 ms flat for keep 1–5 vs token replay 35–40 ms/token; P2 has 8
rollbacks keep 1–4. k adaptation worked (P2 drafted 32 vs r133 76, acceptance
68.8 % vs 28.9 %; P3 30 vs 45, 90.0 % vs 62.2 %). At default 86-slot cache
the 330 MiB resident slab + 84 MiB rollback backups don't fit → batched runs
silently degraded to sequential. Parity: all 14 runs + r133 off ids identical
on P1/P2/P3 (covers keep 1–5 and full accepts); ignored test passed (97.7 s,
max|dlogit| ≤ 1e-5). MTP (both modes) still slower than `--spec off` on all
3 prompts. Default remains sequential MTP; no main-tree change.

## Femto 64-gen / pool 4096 (`femto_gpu_r134.md`)

64-gen ctx128: default 3072 pool (1849 slots) gen 5771–5905 ms, 217
evictions, 3.43 GB upload, ids identical across 3 runs + ctx2048. 3584 pool
(2157 slots) → **0 evictions**, 5960 ms, same 64 ids (no speed gain). 3840
and 4096 pools **alloc fail** (`vkAllocateMemory size=800232 type=3`) at
token 4 / load; ctx4096 + 3072 pool failed at load in this window (r133
earlier succeeded; co-tenant-sensitive). Keep default 3072; 4096 unsafe.

## Cleanup

- Worktrees `r134_muse_wt`, `r134_q35_wt` removed; `gpu.lock` absent; no
  `inferdna2`/agent processes remain. Main tree: Muse + serving + schema
  changes only (Qwen35 patch saved outside main).
