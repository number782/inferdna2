def read(p):
    return open(p, encoding='utf-8').read()


def write(p, s):
    open(p, 'w', encoding='utf-8', newline='').write(s)


def rw(p, pairs):
    s = read(p)
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    write(p, s)


def rline(p, needle, new_line):
    s = read(p)
    lines = s.splitlines(True)
    hit = [i for i, l in enumerate(lines) if needle in l]
    assert hit, f'{p}: line not found: {needle!r}'
    nl = '\n' if lines[hit[0]].endswith('\n') else ''
    lines[hit[0]] = new_line + nl
    write(p, ''.join(lines))


def rtail(p, start, new):
    s = read(p)
    i = s.index(start)
    write(p, s[:i] + new)


# ================================================================== STATUS
rline('docs/STATUS.md', '| Qwen35-MoE (`qwen35moe`) |',
      '| Qwen35-MoE (`qwen35moe`) | `S:\\qwen4\\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB) | Vulkan hybrid MoE + hybrid GDN/attention + native MTP | Mature; ~39 ms/step; **r134 batched-MTP opt-in retry negative** (P1 +3.7 %, P2 +22.7 %, P3 −7.1 %; aggregate +7.6 % slower than sequential MTP; k-adaptation/resident-MTP/catch-up patch saved, default sequential MTP unchanged; MTP still slower than `--spec off` on all 3 test prompts) |')
rline('docs/STATUS.md', '| Muse-Glimmer-1.5-30B (`muse-glimmer`) |',
      '| Muse-Glimmer-1.5-30B (`muse-glimmer`) | `S:\\qwen4\\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf` (10.42 GiB) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` + `mmproj` | CPU AVX2 + Vulkan offload (`--ngl`), **GPU verify default ON since r134** (auto gate start≥32 + margin-0.5 rollback fallback), GPU prefill opt-in; packed Q4_K DFlash draft (r133) | Mature; 230–250 ms/step; **r134 verify default: p2 DFlash n16 gen 1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), 19/19 exact**; short prompts (<32 ctx) CPU baseline; packed draft −22 % draft/−8.2 % 16-gen, 2.5 GiB RAM |')
rline('docs/STATUS.md', '| femto-mini-1.0_26B (`inkling2_loop`) |',
      '| femto-mini-1.0_26B (`inkling2_loop`) | `S:\\qwen4\\femto-mini-1.0_26B.gguf` (5.76 GiB) | CPU reference (`FemtoCpu`) + **GPU default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` CPU ref) | Oracle ids; GPU Hello16 120.9 ms/tok (−16.3 % vs r132); **r134 64-gen: 5771–5905 ms, 217 evictions @3072, ids identical; @3584 0 evictions but same speed; 3840/4096 alloc-fail → keep 3072**; 1849 slots/3072 MiB; replay cached 0 |')
rline('docs/STATUS.md', '| OpenAI-compatible serve:',
      '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics`, SSE streaming; `logprobs`/`top_logprobs` non-stream + streaming (r132; one entry per generated token); `json_object` + `json_schema` subset (r129/132/133/134: `const`, Unicode lengths, exact-decimal bounds, property counts, `pattern`, `format`, `multipleOf`, scalar `uniqueItems`, scalar+object/array `anyOf`/`oneOf`/`allOf`, `not` literal exclusion, regex `\\p{...}`/`\\b`, 32-byte leading-whitespace cap; live 54/54 + 16/16); `tools`/`tool_choice` incremental stream + enforcement (r131/133); `n` 1..=8 non-stream/stream (r130/133); **`echo` completions incl. prompt-position logprobs (r134)**; `logit_bias`; assistant token-id history: content (r131/132), Qwen4 tool-call turns (r133), **Qwen3 think turns (r134)**; donor snapshot sharing measured not worth it (restore 14.8 ms/4.4 % wall) | Yes; single-flight worker, no auth; no general JSON Schema beyond subset; lookaround/backrefs 400; Qwen4 effort-high/Qwen3.5 think history excluded; tools+stream+logprobs, constrained+logprobs, spec+logprobs 400; prompt logprobs use token-by-token replay (~10× prompt cost) |')

# milestone
rw('docs/STATUS.md', [
    ('Full round index:',
     '''  - **134 — Tier 1 completion: Muse verify default-on, prompt logprobs, Qwen3 think history, schema unions/Unicode, Qwen35 MTP negative, femto pool:**
  - **Muse GPU verify default-on (`muse_cpu.rs`, `muse_gpu.rs`):** unset env
    → GPU verify ON; `0/off/false/no/empty` → CPU baseline (allocation-free).
    Auto gate: GPU verify only for chunks `start >= 32`; explicit `=1` forces
    all chunks (`INF_MUSE_GPU_VERIFY_MIN_CTX` overrides). Near-tie fallback
    margin **0.5** (`INF_MUSE_GPU_VERIFY_MARGIN`, 0 disables) with a
    rollback-journal replay on the CPU-baseline path (plain same-chunk replay
    measured insufficient). **19/19 sweep exact** incl. r131 short-DFlash
    case; p2 DFlash n16 off 1960.4/1413 ms → default **1748.5/1206 ms
    (−10.8 % gen, −14.7 % verify)**, ids identical; short prompts stay CPU
    baseline; forced `=1` exact (14 fallbacks/35 chunks, 40 %, all short
    prompts; slower short cases); opt-out ids equal CPU. Ignored parity test
    on main build passed (38.4 s; verify2 CPU==GPU maxdiff 0.0, top1 11698
    margin 0.001802). Report `muse_verify_r134.md`.
  - **Serving (`session.rs`, `server.rs`, `history.rs`):** (a) completions
    `echo:true`+`logprobs`/`top_logprobs` now 200: prompt-position logprobs
    (first prompt token null; prompt j≥1 exact log-softmax from token-by-token
    replay; forced `reuse=0`; streaming echo chunk carries prompt entries;
    n>1 per-choice echo chunks; echo+logprobs:0 off; echo:false unchanged).
    Generated logprobs self-consistent with replay; greedy tokens/top-1 equal
    normal prefill; first Δ 0.003858 / max Δ 0.036059 Qwen3, Qwen4 short 0 /
    long 0.001982; replay deterministic; cost 44-tok 28→278 ms. (b) **Qwen3/
    Qwen3-MoE think-turn raw full-turn history** (full raw ids incl. hidden
    reasoning; runtime-gated by `think_template_compatible`; ON turn2 cached
    **168** vs OFF 22; edited content → canonical fallback; `think=false`
    follow-up fallback; Qwen4 effort-high/Qwen3.5 excluded with template
    evidence). (c) donor sharing measured: 9 restores median **14.8 ms /
    63.9 MiB** (~4.5 GB/s), saves ~53 ms, restore 4.4 % full-reuse wall /
    0.6–1.3 % cold/turn-2 → **not worth it, no code**. Live: `r134_serve_live.py`
    A1–A9 + think ON/OFF/ON-edit/OFF PASS; updated `r133_serve_live.py`
    matrix PASS (echo+logprobs 200, echo+top_logprobs 200, n>1+stream+logprobs
    200); `r134_serve_donor.py` PASS. Report `serve_r134.md`.
  - **JSON Schema (`json_grammar.rs`, `regex-syntax 0.8` cached):** object/
    array `anyOf`/`oneOf`/`allOf` (union machine; oneOf only when branches
    provably disjoint; object/array merge; union distribution under allOf);
    regex `\\p{...}`/`\\P{...}` (categories/scripts/binary props Unicode 16),
    `\\b`/`\\B`; fixed latent `utf8_pending_range` bug; soundness fixes (`not`
    on object/array and sibling allOf+anyOf/oneOf now clear 400). Lookaround/
    backrefs stay 400 with documented blockers. json_grammar **58** tests
    (46+12), serve **116**; live `r133_schema_live.py` **54/54** + new
    `r134_schema_live2.py` **16/16** (object anyOf/oneOf/allOf, array anyOf/
    allOf, `^\\p{L}+$`, `^\\bcat\\b$`, 400 matrix). Report `json_schema_r134.md`.
  - **Qwen35-MoE batched MTP retry — negative, not landed:** opt-in
    `INF_Q35MOE_MTP_BATCH=1` patch (k adaptation, per-prompt reset, cheap
    catch-up keep−1, resident MTP experts 330 MiB). ABBA 3 prompts 32-gen
    @3072 cache: batch vs seq **+3.7 % P1, +22.7 % P2, −7.1 % P3; aggregate
    +7.6 % slower**; batched verify only wins at block m≥6; batched rollback
    replay flat 99–128 ms vs 35–40 ms/token; P2 has 8 rollbacks keep 1–4;
    at default 86 slots resident+backups don't fit → silently degraded. k
    adaptation worked (P2 drafted 32 vs 76, acceptance 68.8 % vs 28.9 %; P3
    30 vs 45, 90.0 % vs 62.2 %); MTP still slower than `--spec off` on all 3.
    Parity exact (14 runs + r133 off ids; rollback keep 1–5 + full accepts);
    ignored test passed 97.7 s. Patch saved
    `r134_q35mtp/r134_qwen35_mtp_batch.patch`; report `qwen35_mtp_r134.md`.
  - **femto 64-gen/pool validation (no code):** 64-gen ctx128 @3072 gen
    5771–5905 ms, 217 evictions, 3.43 GB upload, ids identical 3×; @3584
    (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/4096
    alloc-fail (`vkAllocateMemory 800232 type=3`); ctx4096+3072 failed at
    load in this window; keep 3072, 4096 unsafe. Report `femto_gpu_r134.md`.
  - **Tests/build (merged main):** engine **63 passed + 25 ignored**, gguf 10,
    model 3, **serve 116**, tokenizer 11 → **203 passed / 25 ignored / 0
    failed**; release build green. Logs `r134_main_tests1.log`,
    `r134_main_build1.log`. Worktrees removed; no lock/processes.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round133_handoff.md`; details for\n114–133: `tools/ref/round114_handoff.md` … `round133_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round134_handoff.md`; details for\n114–134: `tools/ref/round114_handoff.md` … `round134_handoff.md`; research:'),
])

rtail('docs/STATUS.md', '## Residual / not done (explicit decisions — no rolling promise list)',
'''## Residual / not done (explicit decisions — no rolling promise list)

Round 134 completed the Tier-1 list (Muse verify default-on, prompt logprobs,
Qwen3 think history, object/array schema unions + Unicode properties, Qwen35
batched-MTP retry, donor measurement, femto 64-gen/pool validation). What
remains is deliberately parked, not pending:

1. **Qwen4 MTP / DFlash2 — research backlog (not scheduled):** 41st layer
   `blk.40` (464 MiB Q4_K QSA+MoE+nextn), batched verify/rollback, no local
   oracle (llama.cpp MTP produced wrong tokens on this conversion). Est. weeks.
2. **Qwen4 grouped/async MoE, multi-row mHC-down, cache slots >90:** concrete
   blockers measured (≈660k per-row MoE dispatches at 2058; mHC-down 9-WG/low
   occupancy + per-row copies; hard u32 4 GiB−1 MiB cache offset cap at 90
   slots). Needs new multi-row kernels/u64 offsets.
3. **Muse:** draft-on-GPU does not fit VRAM (1.75 GB > free ~1.2 GB); IQ3_XXS
   GEMM variants (LDS/aligned/n32/m8) all parity-clean but slower/noise →
   r131 kernel kept; chunk attention ~30 ms. Verify default-on is landed, with
   empirical margin 0.5 and auto gate start≥32 (context 20–54 untested; dirty
   snapshot cross-reuse caveat in `muse_verify_r134.md`).
4. **Qwen35-MoE batched MTP:** retry with k adaptation/resident/catch-up still
   net slower (+7.6 % aggregate; P2 +22.7 %); patch saved. Only worth
   revisiting if rollback replay becomes cheaper than flat 99–128 ms or
   acceptance at k≥6 rises. Default sequential MTP; MTP still slower than
   `--spec off` on tested prompts.
5. **Regex lookaround/backrefs** stay 400 (backrefs non-regular; lookahead
   product construction; lookbehind reverse automaton). **Qwen4 effort-high /
   Qwen3.5 think history** excluded by template evidence. **Prompt logprobs**
   use token-by-token replay (~10× prompt cost; generated-logprob drift ≤0.036
   Qwen3 / ≤0.002 Qwen4, greedy/top-1 equal). **Donor snapshot sharing** closed
   by measurement (restore 14.8 ms/4.4 % wall).
6. **Qwen3 6144 default** validated on 128-gen; near-tie layout caveat
   documented (`--expert-cache-mib 5632` for exact old long-greedy output);
   prefetch wiring remains do-not-wire per r129 held-out calibration.
''')

# ================================================================== PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  multi-track donor sharing. Keep single-flight contract documented.',
     '  multi-track donor sharing. Keep single-flight contract documented. **Round-134\n  done:** completions `echo`+`logprobs` prompt-position logprobs (token-by-\n  token replay; first prompt null; generated drift ≤0.036/≤0.002, greedy/top-1\n  equal; ~10× prompt cost), Qwen3/Qwen3-MoE think-turn raw full-turn history\n  (ON cached 168 vs OFF 22; Qwen4 effort-high/Qwen3.5 excluded by template\n  evidence), schema object/array anyOf/oneOf/allOf + `\\p{...}`/`\\b` (live\n  54/54 + 16/16), donor sharing measured not worth it (restore 14.8 ms/4.4 %\n  wall). Still open by design: lookaround/backrefs, Qwen4/Qwen3.5 think,\n  prompt-logprob replay cost.'),
    ('  Parked unless a new kernel/VRAM tradeoff appears; CPU verify still the\n  reference.',
     '  **Round-134:** GPU verify **default ON** (auto gate start≥32 + margin-0.5\n  rollback-journal fallback): 19/19 sweep exact, p2 DFlash n16 gen\n  1960→1749 ms (−10.8 %), verify 1413→1206 ms (−14.7 %), short prompts CPU\n  baseline; forced `=1` exact; opt-out allocation-free. Parked: draft-on-GPU\n  (VRAM), GEMM variants (all tested negative/noise), chunk attention (~30 ms);\n  CPU verify still the reference.'),
    ('  speculation for qwen35 targets is rejected for now.',
     '  speculation for qwen35 targets is rejected for now. **Round-134 retry:**\n  k adaptation + per-prompt reset + cheap catch-up + resident MTP experts\n  (330 MiB) implemented in a saved opt-in patch; ABBA 3 prompts: batch vs\n  seq +3.7 % P1, +22.7 % P2, −7.1 % P3 (aggregate +7.6 % slower); batched\n  verify only wins at block m≥6; rollback replay flat 99–128 ms; at 86 slots\n  resident+backups don\'t fit → degraded. Parity exact; default sequential\n  MTP unchanged; patch `r134_q35mtp/r134_qwen35_mtp_batch.patch`.'),
    ('   (blocked/negative evidence in `femto_gpu_r133.md`).',
     '   (blocked/negative evidence in `femto_gpu_r133.md`). **Round-134 64-gen/\n   pool validation:** @3072 5771–5905 ms, 217 evictions, ids identical 3×;\n   @3584 0 evictions, 5960 ms, same ids; 3840/4096 alloc-fail → keep 3072,\n   4096 unsafe (`femto_gpu_r134.md`).'),
])

# ================================================================== PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('*Closed/parked:* Qwen4 MTP/DFlash2',
     '*Round 134:* Muse GPU verify default-on with auto gate + near-tie rollback\n   fallback (19/19 exact; p2 DFlash n16 gen −10.8 %/verify −14.7 %); completions\n   `echo`+`logprobs` prompt-position logprobs (token-by-token replay; first\n   prompt null; drift ≤0.036/≤0.002, greedy/top-1 equal); Qwen3/Qwen3-MoE\n   think-turn raw full-turn history (ON cached 168 vs OFF 22; Qwen4/Qwen3.5\n   excluded by template evidence); JSON Schema object/array anyOf/oneOf/allOf\n   + `\\p{...}`/`\\b` (live 54/54 + 16/16); donor snapshot sharing measured not\n   worth it (restore 14.8 ms/4.4 % wall); femto 64-gen/pool validation (4096\n   unsafe; 3584 0 evictions no gain; keep 3072); Qwen35-MoE batched-MTP retry\n   negative (+7.6 % aggregate; k-adaptation/resident/catch-up patch saved;\n   default sequential). *Closed/parked:* Qwen4 MTP/DFlash2'),
])

# ================================================================== ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = read(p).replace('# Round index — rounds 1–112 + follow-ups 113–133', '# Round index — rounds 1–112 + follow-ups 113–134', 1)
if '## Round 134' not in s:
    s = s.rstrip() + '''

## Round 134 — Tier 1 completion: Muse verify default-on, prompt logprobs, Qwen3 think history, schema unions/Unicode, Qwen35 MTP negative, femto pool

- **Scope:** round-133 "what's left / Tier 1" list completed before any new
  recommendations; one GPU / one `inferdna2` at a time, root ran final checks
  sequentially after GPU agents released the lock.
- **Muse verify default-on** (`muse_cpu.rs` +588/−60, `muse_gpu.rs` +33/−4):
  unset env → on; `0/off/false/no/empty` → CPU baseline (allocation-free);
  auto gate `start >= 32`; explicit `=1` forces all chunks; near-tie fallback
  margin 0.5 (`INF_MUSE_GPU_VERIFY_MARGIN`) with rollback-journal replay on
  CPU-baseline path. 19/19 sweep exact incl. r131 short-DFlash case; p2 DFlash
  n16 off 1960.4/1413 → default 1748.5/1206 ms (−10.8 % gen, −14.7 % verify),
  ids identical; short prompts CPU baseline; forced `=1` exact (14 fallbacks/
  35 chunks, 40 %, short prompts); ignored parity test on main passed 38.4 s
  (verify2 CPU==GPU maxdiff 0.0, top1 11698 margin 0.001802). Report
  `muse_verify_r134.md`.
- **Serving** (`session.rs`, `server.rs`, `history.rs`): completions
  `echo:true`+`logprobs`/`top_logprobs` now 200 — prompt-position logprobs
  (first prompt token null; prompt j≥1 exact log-softmax from token-by-token
  replay; forced `reuse=0`; streaming echo chunk carries prompt entries; n>1
  per-choice echo chunks; echo+logprobs:0 off; echo:false unchanged);
  generated logprobs self-consistent, greedy/top-1 equal normal prefill
  (first Δ 0.003858 / max 0.036059 Qwen3; Qwen4 short 0 / long 0.001982);
  replay deterministic; cost 44-tok 28→278 ms. Qwen3/Qwen3-MoE think-turn raw
  full-turn history (full raw ids incl. hidden reasoning; runtime-gated
  `think_template_compatible`; ON turn2 cached **168** vs OFF 22; edited
  content → canonical fallback; `think=false` follow-up fallback; Qwen4
  effort-high/Qwen3.5 excluded by template evidence). Donor snapshot sharing
  measured: 9 restores median 14.8 ms/63.9 MiB (~4.5 GB/s), saves ~53 ms,
  restore 4.4 % full-reuse wall / 0.6–1.3 % cold/turn-2 → not worth it, no
  code. Live: `r134_serve_live.py` A1–A9 + think PASS; updated
  `r133_serve_live.py` matrix PASS; `r134_serve_donor.py` PASS. Report
  `serve_r134.md`.
- **JSON Schema** (`json_grammar.rs` +2568/−126, `regex-syntax 0.8` cached):
  object/array `anyOf`/`oneOf`/`allOf` (union machine; oneOf only when
  branches provably disjoint; object/array merge; distribution under allOf);
  `\\p{...}`/`\\P{...}` (general categories/scripts/binary props, Unicode 16);
  `\\b`/`\\B`; fixed latent `utf8_pending_range` bug; `not` on object/array
  and sibling allOf+anyOf/oneOf now clear 400. Lookaround/backrefs stay 400
  with documented blockers. json_grammar **58** tests (46+12), serve **116**;
  live `r133_schema_live.py` **54/54** + new `r134_schema_live2.py` **16/16**
  (object anyOf/oneOf/allOf, array anyOf/allOf, `^\\p{L}+$`, `^\\bcat\\b$`,
  400 matrix). Report `json_schema_r134.md`.
- **Qwen35-MoE batched MTP retry — negative, not landed** (worktree
  `r134_q35_wt`; patch `r134_q35mtp/r134_qwen35_mtp_batch.patch`, 44 KB,
  qwen35moe.rs + session.rs): opt-in `INF_Q35MOE_MTP_BATCH=1`; k adaptation
  (grow on full accept, shrink to max(1,accepted)), per-prompt k reset, cheap
  catch-up (keep−1), resident MTP experts (330 MiB). ABBA 3 prompts 32-gen
  @3072: off 34.0/32.6/37.8 ms/tok; seq 47.5/68.3/57.3; batch 49.2/83.8/53.2
  → batch vs seq **+3.7 % P1, +22.7 % P2, −7.1 % P3; aggregate +7.6 %
  slower**; batched verify only wins at m≥6; rollback replay flat 99–128 ms
  vs 35–40 ms/token; P2 has 8 rollbacks keep 1–4; at 86 slots resident+
  backups don't fit → silently degraded. k adaptation worked (P2 drafted 32
  vs 76, acceptance 68.8 % vs 28.9 %; P3 30 vs 45, 90.0 % vs 62.2 %); MTP
  still slower than `--spec off` on all 3. Parity exact (14 runs + r133 off
  ids; rollback keep 1–5 + full accepts); ignored test passed 97.7 s
  (max|dlogit| ≤1e-5). Default sequential MTP; no main-tree change. Report
  `qwen35_mtp_r134.md`.
- **femto 64-gen/pool validation (no code):** 64-gen ctx128 @3072 gen
  5771–5905 ms, 217 evictions, 3.43 GB upload, ids identical 3× + ctx2048;
  @3584 (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/
  4096 alloc-fail (`vkAllocateMemory size=800232 type=3`); ctx4096+3072 failed
  at load in this window; keep 3072, 4096 unsafe. Report `femto_gpu_r134.md`.
- **Tests/build (merged main):** engine **63 passed + 25 ignored**, gguf 10,
  model 3, serve **116**, tokenizer 11 → **203 passed / 25 ignored / 0
  failed**; release build green (`r134_main_tests1.log`, `r134_main_build1.log`).
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, muse/qwen35/femto model
  pages, STATUS (milestone 134 + residual), PLAN, PRIOR_ART, ROUNDS, tools
  README, `round134_handoff.md`, `round134_verify.md`, reports
  `muse_verify_r134.md`, `serve_r134.md`, `json_schema_r134.md`,
  `qwen35_mtp_r134.md`, `femto_gpu_r134.md`.
'''
    write(p, s)

# ================================================================== tools/ref README
rw('tools/ref/README.md', [
    ('| 113–133 | `round113_handoff.md` … `round133_handoff.md` |',
     '| 113–134 | `round113_handoff.md` … `round134_handoff.md` |'),
    ('Qwen35 MTP rollback fix (batched verify negative) |',
     'Qwen35 MTP rollback fix (batched verify negative), Muse verify default-on + near-tie rollback fallback (19/19 exact; p2 −10.8 % gen/−14.7 % verify), completions echo+logprobs prompt-position logprobs (token-by-token replay; drift ≤0.036/≤0.002, greedy/top-1 equal), Qwen3 think-turn raw full-turn history (ON cached 168 vs OFF 22; Qwen4/Qwen3.5 excluded), JSON Schema object/array anyOf/oneOf/allOf + `\\p{...}`/`\\b` (live 54/54 + 16/16), donor sharing measured not worth it, femto 64-gen/pool 4096 validation (4096 unsafe; keep 3072), Qwen35 batched-MTP retry negative (+7.6 % aggregate; patch saved) |'),
])

print('STATUS/PLAN/PRIOR/ROUNDS/tools round134 updated')
