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
rline('docs/STATUS.md', '| OpenAI-compatible serve:',
      '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics` (round 119), SSE streaming, `logprobs`/`top_logprobs` non-stream and **streaming (round 132; chat content entries + completions tokens/token_logprobs/top_logprobs, one entry per generated token; same entry builders as non-stream)**, `response_format: json_object` constrained decoding (round 123), `json_schema` subset (round 129; **round 132 adds scalar `const`, Unicode code-point `minLength`/`maxLength`, exact-decimal `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` incl. draft-04 boolean form, `minProperties`/`maxProperties`, exact prefix pruning**), OpenAI `tools`/`tool_choice` pass-through + `<tool_call>` parsing into `tool_calls` (prose around calls kept as `content` since round 129) + tool round-trips + incremental streaming tool deltas (round 131: prose as generated, JSON name/start + argument fragments at close, XML calls at block close), `logit_bias` (round 127), `n` choices 1..=8 non-streaming chat/completions (round 130), assistant token-id history (round 131; `INF_TOKEN_HISTORY=0` off; round-132 non-canonical Qwen4 demo +23 cached, canonical delta 0), sampling, `usage.cached_tokens`, stop strings/ids | Yes; single-flight worker, no auth, no general JSON Schema beyond subset; streaming logprobs baseline/non-tools/non-spec only; token history only helps non-canonical tokenizations; one model per process |')
rline('docs/STATUS.md', '| MoE |',
      '| MoE | Expert streaming from host arena, per-layer LRU VRAM cache, calibration hot-expert profile, CPU-share of missed experts (`--cpu-share`), grouped/chunked prefill, Qwen4 GPU-decided top-8/LRU/cache-fill + deferred GDN/QSA/ffn ring. **Round 132: Qwen3 `--expert-cache-mib` default 6144** (CLI + serve; IQ3_XXS 68–69 slots, −3–4 % step, identical ids; Q4_K_M auto-caps 41 slots vs 40: misses −6.7 %, upload −4.5 %, ids identical); `INF_MOE_CACHE_FIT=1` stays opt-in auto-fit; policy tweaks no gain. |')
rline('docs/STATUS.md', '| Qwen4 |',
      '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 round 122; tiled scorer + radix top-k round 124; row-oriented 8-heads/KV default on round 128, `INF_QWEN4_QSA_ROWS=0` off), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (round 117); decode keeps one host wait per token. **Round-130 batched prefill** (`INF_QWEN4_BATCH`, GDN qkv_gate+ssm_out batched, QSA/PLE/MoE per row): 2058 −7.8 %, 4096 −7.1 %, identical greedy. **Round 132: default ON for prompt chunks ≥24 tokens** (`=0` off, `=1` forces; short 8/16 stay token path; threshold from clean r130 sweep), device-local `batch_x`/`batch_o` scratch (host staging only for public batch API); same-window 2058 off 56,021.2 → default 46,284.9 ms (loaded window; quiet gain −7–8 %; batch ≈ r130, scratch neutral-to-small); 4096/snapshot-restore/cache-slot stretch not re-run. r131 QSA-projection/batched-mHC attempts were +2.2–2.7 s slower → reverted (BF16 QSA projections, staging/barriers). |')
rline('docs/STATUS.md', '| Muse |',
      '| Muse | GPU layer offload + GPU attention/KV (`--ngl`); DFlash2/prompt-lookup; vision; **opt-in GPU verify/prefill** (`INF_MUSE_GPU_VERIFY=1`: p2 verify 1916→1351 ms, 16-gen 2729→2163 ms, 14/14, ids identical; `INF_MUSE_GPU_PREFILL=1`: **m≤16 gate default** via `INF_MUSE_GPU_PREFILL_MAX` 1..64, short prompt −17.4 %, p2 55-tok stays CPU; prompt-lookup gen 2927→2391 ms; near-tie caveat → opt-in; r132 LDS/SoA GEMM variant parity-clean but not a reliable win → reverted) |')
rline('docs/STATUS.md', '| femto-mini |',
      '| femto-mini | Phase 1 CPU reference: PTQ1_0 (type 143) loader/dequant, Inkling2/Prism config, tokenizer `inkling2`+`ignore_merges`, Hadamard folding, full f32 forward, snapshots ≤256 positions. **GPU engine** (`--femto-gpu`/`INF_FEMTO_GPU=1`, default off + CPU fallback; serve via env only): LRU expert-slice cache; round 131 wired + 143–145 ms/tok (Hello 16/16 + prompt1 8/8 exact); **round 132 speed:** merged `phase2(i)+phase1(i+1)` submit, direct-mapped host router meta, default pool **3072 MiB/1849 slots** (0 evictions), **Hello16 121.2–123.5 ms/tok** (vs 145.0), prompt1 97.4–100.0 (vs 181.6), default-ctx Hello4 119.1 (vs 132.9), 8/8-hit visit 1.31 ms; 7/7 ignored GPU tests + alloc-fallback live (1849→924); GPU snapshots unsupported (replay); token-stage split/true-r131 A/B not measured. |')

rw('docs/STATUS.md', [
    ('''    **151 passed / 25 ignored**; release build green.

Full round index:''',
     '''    **151 passed / 25 ignored**; release build green.
- **132 — Qwen4 batch default-on, femto speed, Muse prefill gate, cache default, JSON Schema extras, streaming logprobs, history demo:**
  - **Qwen4 batch (`INF_QWEN4_BATCH` default ON ≥24 tokens; device-local scratch):**
    policy in `qwen4_cpu.rs` (`=0/off/false/no` off, `=1`/other forces,
    `INF_QWEN4_BATCH_DEBUG=1` logs `policy: mode=default|off|forced on=… ids=…
    default_min=24`); `batch_x`/`batch_o` moved device-local, host-visible
    staging (`+1.31 MiB`) only for public `batch_gemm`/`batch_project` API.
    Same-window 2058 ctx8192: off (70.9 s cold load) **56,021.2 ms** → default
    (11.9 s load) **46,284.9 ms (44.5 tok/s)** → forced **46,284.4 ms**, all
    `" The capital"`; loaded off inflates ratio (−17.4 %), expected quiet
    −7–8 %; batch ≈ r130 46.6–47.4 s → scratch neutral-to-small. Short default:
    8/16 token path (texts equal off), 24/32 batch (` Paris.`; d24 895.4 vs
    946.7 ms, d32 1068.8 vs 1144.3, different windows). Threshold 24 from
    clean r130 sweep (5 +5.2 %, 8 +2.0 %, 12 +1.0 %, 16 −4.2 %, 24 −2.4 %,
    32 −0.9 % noisy; earlier 32 −5.8 %). Not re-run: 4096 (r130 −7.1 % stands),
    snapshot restore, cache slots. Report `qwen4_batch_r132.md`.
  - **femto GPU speed round:** host-visible `HOST_CACHED` router meta direct
    map (no staging alloc/transfer submit), `phase2(i)+phase1(i+1)` merged
    into one submit (`pending_phase2`), default pool 2048→**3072 MiB/1849
    slots** (ctx64 free 6525; ctx4096 free 5013 → ~1.9 GiB left; c3072 0
    evictions vs 16/10), token-stage trace under `INF_FEMTO_GPU_TRACE=1`.
    **Hello16 121.2–123.5 ms/tok** (vs r131 145.0; −15–16 %), **prompt1 97.4–
    100.0** (vs 181.6; −45–46 %), default-ctx Hello4 119.1 (vs 132.9; −10.4 %);
    8/8-hit visit 1.97→1.31 ms (mixed-tree base; r131 quiet 1.7 → predicted
    ~1.0–1.1 quiet); upload ~2.83/visit; Hello16/prompt1/ctx4096 exact;
    `expert_cache_lru_policy` + **7/7 ignored GPU tests**; alloc-fallback
    exercised live (1849-slot alloc failed under co-tenant VRAM → 924 slots);
    7/7 tests passed. Not measured: token-stage split, c3072 counters, true-r131
    same-window A/B (`r132_target` was a mixed-tree build; r131 recorded refs
    used). Report `femto_gpu_r132.md`.
  - **Muse prefill gate + re-validation (LDS shader negative):** `muse_cpu.rs`
    only (+14/−2): `INF_MUSE_GPU_PREFILL=1` gated to chunks **m≤16** by default
    (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131); p2 55-tok stays CPU
    (`gpu_layers=0`), short m=6 1401.7→1157.1 ms (−17.4 %), id `[13796]`.
    Back-to-back r132 on r131 55-tok prompt: DFlash k14 OFF→ON verify
    **1916.0→1350.9 ms (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**,
    14/14 both, ids identical/equal r131; prompt-lookup gen 2927.1→2391.1,
    verify 1302.5→1048.3; p2 prefill gate = CPU path (window noise 4142.7 vs
    4772.4; MAX=64 GPU 3711.9, not clean). LDS/SoA IQ3_XXS GEMM variant:
    parity bit-identical (`neq=0/max_diff=0e0`, 4 shapes) but **not a reliable
    win** (verify 1350.9 vs 1368, gen 2163.4 vs 2196, ffn 449.3 vs 457.6;
    chunk +1.3 %, wo +20 %, short GPU layers +25 %) → **reverted** to r131
    shader; only gate landed. Both flags remain opt-in; n24/n32/short-DFlash/
    chat parity not re-run. Report `muse_gpu_r132.md`.
  - **Qwen3-30B cache default 6144:** CLI default + help (`cli/src/main.rs`)
    and serve default (`session.rs` line 111) 5632→6144; `moe.rs` comment only;
    `INF_MOE_CACHE_FIT` stays opt-in. IQ3_XXS: 68–69 slots, 36.0–37.4
    misses/tok, upload 2333–2425 MB (vs 2671.5), ids identical. **Q4_K_M**
    (2.92 MiB/slot, 16.35 GiB arena): auto-caps 43→**41 slots** (2 failed;
    vs 40 at 5632), 46.7 misses/tok (−6.7 %), upload 6452 MB (−4.5 %), hit
    75.0 %, ids identical; Q4 decode IO-confounded (142–146 ms/step fast vs
    646–813 paged; expected ~142–150 vs ~145–152), wall dominated by 39–145 s
    preload. Near-tie caveat for long runs. Report `qwen3_cache_r132.md`.
  - **JSON Schema extras (`json_grammar.rs`):** scalar `const` (canonical
    bytes; `const`+`enum` intersection; escape-equivalents rejected);
    `minLength`/`maxLength` in **Unicode code points** (raw UTF-8, escapes,
    surrogate pair=1; strict UTF-8/no lone surrogates); **exact-decimal**
    `minimum`/`maximum`/`exclusiveMinimum`/`exclusiveMaximum` for number/
    integer (draft-07 numeric + draft-04 boolean; tightest wins; integer bounds
    normalized; no f64; >2^53 exact); `minProperties`/`maxProperties` (emitted
    count; order/required); exact prefix-reachability pruning. Still 400:
    oneOf/anyOf/allOf/not/$ref/pattern/format/multipleOf/uniqueItems/...;
    behavior change `{"type":"integer","enum":[1.0]}`/const 1.0 now 400.
    Tests: serve **74** (json_grammar 32: 26+6). Live Qwen3-0.6B: 79 checks,
    77 ok (9/10 gen requests stop with constraints verified incl. streaming;
    const/unicode/int/number/props/exclusive/SSE); 2 fails from one prompt
    emitting 130 spaces until `max_tokens` (not a violation; leading whitespace
    allowed, can eat budget); 16/16 malformed/unsupported 400s. Report
    `json_schema_r132.md`.
  - **Streaming logprobs (`server.rs`+`session.rs`):** `Session::
    generate_with_logprobs` (2-arg `generate` unchanged for CLI);
    `Event::Token` carries `Option<TokenLogprob>`; shared `chat_logprobs_with`/
    `completion_logprobs_with` builders; `StreamText` buffers entries across
    held-back/merged/stop-trimmed deltas → one entry per generated token;
    trailing empty-delta chunk for pending entries; role/finish `logprobs:null`
    when requested; non-logprobs shapes unchanged. 400: tools+stream+logprobs,
    constrained json+logprobs (stream+non-stream), n>1+stream, spec+logprobs
    existing error. 3 new tests; live Qwen3-0.6B **22 requests all pass**
    (chat 8 incl. top 0/20/25-clamp/stop/emoji/numeric; completions 6 incl.
    stop/emoji merge (12 entries/11 chunks, 2 map collisions) + top clamp;
    non-stream vs stream entries/content exact, count == completion_tokens,
    max|Δlogprob|=0; plain streams unchanged; 400 matrix). Report
    `streamlogprobs_r132.md`.
  - **Token-history positive demo:** Qwen4 turn1 `logit_bias {"284":25}`
    (token `"is"`) temp 0.6 seed 1 ×24 → content `"is"×24`, `ids=24
    reencode=12 equal=false`; turn2 cached **ON 59 vs OFF 36 (+23)**, prompt
    81 vs 69, new 22 vs 33, identical content (`The capital of Italy is
    Rome.`), `sanitize overrides=1`. Canonical generations still delta 0;
    Qwen3 non-think still no gain (scaffold; cached 21 both, overrides=1).
    Report `token_history_r132.md` (no code change beyond r131).
  - **Tests/build:** engine **62 passed + 25 ignored**, gguf 10, model 3,
    **serve 74**, tokenizer 11 → **160 passed / 25 ignored / 0 failed**;
    release build green. Logs `r132_logprobs_workspace_tests2.log`,
    `r132_tests_final.log`, `r132_final_build.txt`.

Full round index:'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round131_handoff.md`; details for\n114–131: `tools/ref/round114_handoff.md` … `round131_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round132_handoff.md`; details for\n114–132: `tools/ref/round114_handoff.md` … `round132_handoff.md`; research:'),
])

rtail('docs/STATUS.md', '## Next steps (ranked; details in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md))',
'''## Next steps (ranked; details in [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md))

1. **femto-mini GPU:** r132 opt-in engine at **121–124 ms/tok** Hello16
   (prompt1 97–100; default ctx 119.1; pool 3072/1849 slots; merged
   `phase2+phase1` submit; direct-mapped router meta). Remaining: token-stage
   split (quiet trace) to see embedding/Q3_K head/readback vs upload; overlap
   upload; pool 4096 for long runs; GPU-side router→gather; batched visits;
   serve-env live test; auto-enable for long generations.
2. **Qwen4 long-context/perf:** r132 `INF_QWEN4_BATCH` default ON ≥24 tokens
   (2058 46.3 s; −7–8 % quiet; 4096 −7.1 % r130; device-local scratch
   neutral-to-small). Next: re-run 4096 + snapshot-restore with default-on;
   device-local QSA prep input + BF16 batch GEMM for QSA wq+wo; dedicated
   multi-row mHC-down/row-strided offsets; grouped/async MoE; Qwen4 cache-slot
   tuning; MTP first (blk.40 30 tensors/464 MiB), DFlash2 second.
3. **Serving:** r132 lands streaming logprobs + JSON Schema `const`/length/
   exact numeric bounds/property counts + cache default. Remaining:
   `tool_choice` enforcement (`required`/named), `n>1` streaming, `echo`/
   prompt logprobs, `pattern`/`format`/`multipleOf`/`uniqueItems`/unions,
   leading-whitespace budget guard (live model emitted 130 spaces once),
   tools/think token-history shapes, non-canonical history measurement more
   broadly; keep streaming-logprobs/tools restrictions documented.
4. **Muse:** opt-in `INF_MUSE_GPU_VERIFY=1` (p2 verify 1916→1351 ms, 16-gen
   2729→2163 ms; 14/14; ids identical) and `INF_MUSE_GPU_PREFILL=1` (m≤16
   gate default; short −17.4 %; p2 stays CPU); LDS/SoA GEMM variant reverted
   (parity-clean, not a reliable win). Next: aligned-load-only / 8-token tile /
   n=32 GEMM variants in a quiet window; chunk attention/KV (~30 ms only);
   quiet-window A/B; near-tie sweep incl. short DFlash + n24/n32/chat before
   any default-on; draft on GPU.
5. **Docs/goal 6:** keep active docs current; archive round notes as they land.
6. **Prior-art follow-ups ([PRIOR_ART §6](PRIOR_ART.md), PLAN P7):** Qwen4
   batch default-on/device-local r132; QSA/mHC r131 negative; Magnitude
   prefetch held-out r129 → TUNE/do not wire; Qwen3 cache default 6144 r132
   (Q4_K_M validated); femto GPU engine 121–124 ms/tok r132; Muse GPU
   verify/prefill opt-in + gate r131/r132; multi-track donor sharing/small
   serving wins remain.
''')

# ================================================================== PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  helps only non-canonical tokenizations); remaining: general JSON Schema\n  features (order/format/pattern/numeric/length/etc.), `tool_choice`\n  enforcement, `n>1` streaming, `echo`/prompt logprobs, streaming logprobs,\n  tools/think history shapes; keep single-flight contract documented.',
     '  helps only non-canonical tokenizations; round-132 Qwen4 non-canonical demo\n  +23 cached); **round-132:** streaming `logprobs` chat+completions (one entry\n  per generated token; tools+stream+logprobs, constrained+logprobs, n>1+\n  stream, spec+logprobs still 400); JSON Schema `const`, Unicode\n  `minLength`/`maxLength`, exact-decimal numeric bounds (draft-07 + draft-04\n  boolean), `minProperties`/`maxProperties`, exact prefix pruning (still no\n  pattern/format/multipleOf/uniqueItems/unions); remaining: general JSON\n  Schema features, `tool_choice` enforcement, `n>1` streaming, `echo`/prompt\n  logprobs, tools/think history shapes, leading-whitespace budget guard; keep\n  single-flight contract documented.'),
    ('   byte-identical to a7ab820. Next: device-local staging, dedicated multi-row\n   mHC-down kernel/row-strided offsets, grouped/async MoE, then QSA wq+wo;\n   estimate 12–20 s needs grouped MoE; row kernel default on r128; MTP verify\n   next.',
     '   byte-identical to a7ab820. **Round-132:** `INF_QWEN4_BATCH` default ON\n   for prompt chunks >=24 tokens (`=0` off, `=1` forces; debug\n   `INF_QWEN4_BATCH_DEBUG=1`); device-local `batch_x`/`batch_o` (host staging\n   only for public batch API); same-window 2058 off 56,021.2 → default\n   46,284.9 ms (loaded off; quiet gain −7–8 %; batch ≈ r130; scratch\n   neutral-to-small); short 8/16 token path, 24/32 batch; 4096/snapshot-\n   restore/cache slots not re-run. Next: device-local QSA prep input + BF16\n   batch GEMM for QSA wq+wo; dedicated multi-row mHC-down kernel/row-strided\n   offsets; grouped/async MoE; 4096+snapshot re-verify; estimate 12–20 s needs\n   grouped MoE; row kernel default on r128; MTP verify next.'),
    ('- **GPU prompt/DFlash verify:** round-131 opt-in paths done (`INF_MUSE_GPU_VERIFY=1`:\n  verify chunks m≤16, p2 verify 1883→1368 ms −27 %, 16-gen 2651→2196 ms\n  −17 %; `INF_MUSE_GPU_PREFILL=1`: prompt m≤64, short-prompt −22 %, p2\n  neutral/slower; ids identical on tested shapes; near-tie caveat → opt-in).\n  Next: faster IQ3_XXS GEMM (~0.8 TFLOPS; ffn 458 ms of 648 ms GPU stage),\n  chunk attention/KV on GPU, auto m≤16 prefill gate, near-tie sweep, CPU\n  verify still the reference.',
     '- **GPU prompt/DFlash verify:** round-131/132 opt-in paths: `INF_MUSE_GPU_VERIFY=1`\n  (verify m≤16; r132 back-to-back p2 verify 1916→1351 ms −29.5 %, 16-gen\n  2729→2163 ms −20.7 %, 14/14, ids identical; prompt-lookup 2927→2391 ms);\n  `INF_MUSE_GPU_PREFILL=1` now **m≤16 gate default** (`INF_MUSE_GPU_PREFILL_MAX`\n  1..64; short −17.4 %; p2 55-tok stays CPU); LDS/SoA GEMM variant\n  parity-clean but not a reliable win → reverted; near-tie caveat → opt-in.\n  Next: aligned-load-only / 8-token tile / n=32 GEMM variants, chunk\n  attention/KV on GPU (~30 ms only), quiet-window A/B, near-tie sweep incl.\n  short DFlash + n24/n32/chat; CPU verify still the reference.'),
    ('   frees if sharing lands.\n5. **femto phase 2** (P1): round-130 GPU forward prototype (`FemtoGpuForward`)\n   matched CPU logits/argmax/greedy; **round-131 GPU engine** adds LRU\n   expert-slice cache (1232 slots/2046 MiB default; 79.7 % hits, upload\n   129.6 MB/tok −80.6 %), `FemtoCpu.gpu` dispatch + CPU fallback, CLI\n   `--femto-gpu`/`INF_FEMTO_GPU=1`; **143–145 ms/tok** (2.0× r130), Hello\n   16/16 + prompt1 8/8 exact, 7 ignored + 1 new non-ignored test; GPU snapshots\n   unsupported (replay), serve-env untested. Remaining: merge phase2(i)+\n   phase1(i+1) submits / batched visits (~82 ms/tok per-visit floor), wider\n   pool, serve live test, fallback-force test. PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +',
     '   frees if sharing lands.\n5. **femto phase 2** (P1): round-130 GPU forward prototype; **round-131 GPU\n   engine** (LRU expert-slice cache 1232/2046 MiB, `FemtoCpu.gpu` dispatch +\n   CPU fallback, `--femto-gpu`/`INF_FEMTO_GPU=1`; 143–145 ms/tok; Hello 16/16 +\n   prompt1 8/8); **round-132 speed round:** merged phase2(i)+phase1(i+1)\n   submit, direct-mapped host router meta, default pool **3072 MiB/1849\n   slots** (0 evictions), **Hello16 121.2–123.5 ms/tok**, prompt1 97.4–100.0,\n   default-ctx Hello4 119.1, 8/8-hit visit 1.31 ms; 7/7 ignored tests, alloc\n   fallback exercised (1849→924 slots). Remaining: token-stage split quiet\n   (embedding/Q3_K head/readback), upload overlap, pool 4096, GPU-side\n   router→gather, batched visits, serve-env live test, auto-enable long gens.\n   PrismML Vulkan PTQ1_0 shader pair exists (f32/f16 +'),
    ('   wired round 131 (live cached delta 0 on canonical generations). Still open:\n   grammar/JSON general features, and (only if snapshot copy cost matters)',
     '   wired round 131 (live cached delta 0 on canonical generations; r132\n   non-canonical Qwen4 demo +23 cached). Still open: grammar/JSON general\n   features (r132 added const/length/exact numeric bounds/property counts),\n   and (only if snapshot copy cost matters)'),
])

# ================================================================== PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('   verify/prefill (p2 verify −27 %, 16-gen −17 %). *Next:* Qwen4 device-local\n   staging/dedicated mHC-down + grouped MoE; femto batched visits; tool_choice\n   / n>1 streaming / general schema; MTP verify; Muse faster IQ3 GEMM.',
     '   verify/prefill (p2 verify −27 %, 16-gen −17 %). *Round 132:* Qwen4 batch\n   default ON ≥24 tokens + device-local scratch (2058 46.3 s; scratch\n   neutral-to-small); femto speed round (121–124 ms/tok Hello16, merged\n   phase2+phase1 submit, pool 3072); Muse prefill m≤16 gate (LDS GEMM variant\n   reverted, parity-clean but not a win); Qwen3 cache default 6144 validated on\n   Q4_K_M (41 slots); JSON Schema const/length/exact numeric bounds/property\n   counts; streaming logprobs; token-history non-canonical Qwen4 demo (+23\n   cached). *Next:* Qwen4 QSA wq+wo with device-local prep/BF16 batch GEMM,\n   multi-row mHC-down, grouped MoE; femto head/readback + upload overlap; Muse\n   aligned/8-token-tile GEMM + near-tie sweep; tool_choice / n>1 streaming /\n   echo / general schema; MTP verify.'),
])

# ================================================================== ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = read(p)
s = s.replace('# Round index — rounds 1–112 + follow-ups 113–131', '# Round index — rounds 1–112 + follow-ups 113–132', 1)
if '## Round 132' not in s:
    s = s.rstrip() + '''

## Round 132 — Qwen4 batch default-on, femto speed, Muse prefill gate, cache default 6144, JSON Schema extras, streaming logprobs, history demo

- **Qwen4 batched prefill default-on + device-local scratch (`batch3`):**
  `INF_QWEN4_BATCH` unset/empty → ON for prompt chunks **≥24 tokens**; `=0`/
  `off`/`false`/`no` → off; `=1`/other → forced on; debug
  `INF_QWEN4_BATCH_DEBUG=1` (`policy: mode=default|off|forced on=… ids=…
  default_min=24`). Threshold from clean r130 short sweep: 5 +5.2 %, 8 +2.0 %,
  12 +1.0 %, 16 −4.2 %, 24 −2.4 %, 32 −0.9 % (noisy; earlier 32 −5.8 %);
  short default d08/d16 token path, d24/d32 batch (texts equal explicit-off;
  d24 895.4 vs 946.7 ms, d32 1068.8 vs 1144.3, different windows). Device-local
  `batch_x`/`batch_o`; host-visible `batch_x_host`/`batch_o_host` (+1.31 MiB)
  only for public `batch_gemm`/`batch_project` API (upload→copy→GEMM→copy→
  download + barriers); e2e row staging no longer touches PCIe. Same-window
  2058 ctx8192 (14:57–15:01, greedy, identical `" The capital"`): off (`=0`,
  70.9 s cold load) **56,021.2 ms** → default (11.9 s load) **46,284.9 ms**
  (44.5 tok/s, wall 64.05 s) → forced `=1` **46,284.4 ms**; loaded off inflates
  ratio (−17.4 %), expected quiet −7–8 %; batch absolute ≈ r130 46.6–47.4 s →
  device-local scratch neutral-to-small. r131 QSA/mHC attempts (negative,
  +2.2–2.7 s) not repeated; 4096, default-on snapshot restore, cache-slot
  tuning not re-run. Report `qwen4_batch_r132.md`.
- **femto GPU speed round (`femto3`):** (1) router meta direct-mapped
  `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` (no per-visit staging alloc/transfer
  submit; was 0.58 ms/visit); (2) `phase2(i)+phase1(i+1)` merged into one
  command buffer/submit (`pending_phase2`, flush before prelude/pass copies/
  postlude/head); (3) default pool 2048→**3072 MiB/1849 slots** (`min(free−
  384,3072)`; ctx64 free 6525, ctx4096 free 5013; 0 evictions vs 16/10 at
  2048; 4096 not default); (4) token-stage trace under `INF_FEMTO_GPU_TRACE=1`.
  **Hello16 121.2–123.5 ms/tok** (1,938.5/16, 1,976.6/16; vs r131 145.0:
  −15.2–16.4 %), **prompt1 97.4–100.0 ms/tok** (778.8/8, 800.2/8; vs 181.6:
  −44.9–46.4 %), **default-ctx Hello4 119.1** (476.6/4 vs 132.9: −10.4 %);
  trace 8/8-hit visit 1.97→1.31 ms (mixed-tree `r132_target` base, structural
  only; r131 quiet 1.7 → predicted ~1.0–1.1 quiet), upload>0 4.68→4.02.
  Hello 16/16, prompt1 8/8, ctx4096 Hello4 exact; `expert_cache_lru_policy` +
  **7/7 ignored GPU tests** pass; alloc-fallback live (1849-slot alloc failed
  under co-tenant VRAM → 924 slots). r132_target base numbers discarded
  (mixed-tree/polluted); r131 recorded refs used. Token-stage split/c3072
  counters/true-r131 A/B not measured. Report `femto_gpu_r132.md`.
- **Muse prefill gate + re-validation (`muse2`):** `muse_cpu.rs` only
  (+14/−2): `INF_MUSE_GPU_PREFILL=1` applies only to chunks **m≤16** by default
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all-chunks); p2 55-tok prompt
  takes CPU path (`gpu_layers=0`), so r131's p2 regression no longer applies;
  short m=6 1401.7→1157.1 ms (−17.4 %, id `[13796]`). Back-to-back r132 on the
  r131 55-tok prompt (`bench_p2_trim.txt`): DFlash k14 OFF→ON verify
  **1916.0→1350.9 ms (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**, draft
  755.9→752.6, accepted 14/14 both, ids identical/equal r131; prompt-lookup
  k8 n16 gen 2927.1→2391.1 ms, verify 1302.5→1048.3, ids identical; p2 prefill
  gate = CPU path (4142.7 off vs 4772.4 gated, window noise; MAX=64 GPU
  3711.9, opposite to r131 +2–5 %, not clean). **LDS/SoA IQ3_XXS GEMM variant**
  (LDS tables 17.1 KB/WG, dword-aligned rows) parity bit-identical
  (`muse_gemm_iq3_soa_matches_generic`: neq=0/max_diff=0e0 on 4 shapes) but
  **not a reliable win**: verify 1350.9 vs r131 1368, gen 2163.4 vs 2196, ffn
  449.3 vs 457.6 (−1.3/−1.5/−1.8 %, noise), chunk 1350.1 vs 1332.6 (+1.3 %),
  wo 50.5 vs 41.9 (+20 %), short GPU layers 496.4 vs 398.2 (+25 %) → **reverted
  to r131 shader** (saved at `scan_work/r132_muse_gemm_iq3_soa_lds.comp`).
  Both flags opt-in; n24/n32/short-DFlash near-tie/chat parity not re-run.
  Report `muse_gpu_r132.md`.
- **Qwen3-30B cache default 6144 (`cache-fit`):** CLI default/help
  (`cli/src/main.rs`) and serve default (`session.rs` `expert_cache_mib:
  6144`) flipped; `moe.rs` comments only; `INF_MOE_CACHE_FIT` opt-in kept.
  IQ3_XXS: 68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4 misses/tok,
  upload 2333–2425 MB vs 2671.5, ids identical. **Q4_K_M** (2.92 MiB/slot,
  16.35 GiB pageable arena): 40 slots at 5632 → auto-caps 43 requested→**41
  slots** (2 fails), misses 50.04→46.7/tok (−6.7 %), upload 6753.6→6452.2 MB
  (−4.5 %), hit 74.2→75.0 %, ids identical; Q4 decode IO-confounded (142–146
  ms/step fast vs 646–813 paged; expected ~142–150 at 41 vs ~145–152 at 40),
  Q4 wall dominated by 39–145 s arena preload. `INF_MOE_CACHE_FIT=1` lands same
  slots with more failed allocs (69/41) → opt-in confirmed. Near-tie caveat for
  long runs. Report `qwen3_cache_r132.md`.
- **JSON Schema extras (`serve-schema`, json_grammar.rs only):** scalar `const`
  (canonical JSON bytes; type check; `const`+`enum` intersection numeric
  equality; escape-equivalents rejected); `minLength`/`maxLength` in Unicode
  code points (raw UTF-8, simple escapes, `\\uXXXX` and surrogate pair each 1;
  strict UTF-8 / no lone surrogates); exact-decimal `minimum`/`maximum`/
  `exclusiveMinimum`/`exclusiveMaximum` for number/integer (draft-07 numeric +
  draft-04 boolean; tightest wins; integer bounds normalized; no f64; 2^53+1/
  u64-max exact); `minProperties`/`maxProperties` (emitted count; required/
  order); exact prefix-reachability pruning in token mask. Still 400:
  oneOf/anyOf/allOf/not/$ref/$defs/pattern/format/multipleOf/uniqueItems/
  nullable/...; const object/array or const+constraints; enum+constraints;
  unsatisfiable bounds/counts. Behavior change: integer enum/const `1.0` now
  400. Tests: serve **74** (json_grammar 32 = 26+6). Live Qwen3-0.6B: 79
  checks, 77 ok (9/10 generation requests stop with constraints verified incl.
  streaming: const+int, unicode const, int/number bounds, props, const+enum,
  exclusive, exact-2-props, SSE 18 chunks; 16/16 malformed/unsupported 400s);
  2 fails from one prompt emitting 130 spaces until `max_tokens` (not a
  violation; leading whitespace allowed by grammar, can eat budget). Report
  `json_schema_r132.md`.
- **Streaming logprobs (`serve-logprobs`, server.rs+session.rs):** new
  `Session::generate_with_logprobs` (2-arg `generate` delegates, CLI untouched;
  baseline loop builds `TokenLogprob` before emit, values bit-identical;
  spec paths pass None; spec+logprobs still rejected); `Event::Token` carries
  `Option<TokenLogprob>`; shared `chat_logprob_entry`/`chat_logprobs_with`/
  `completion_logprobs_with` builders for non-stream + stream; `StreamText`
  buffers entries across held-back U+FFFD/merged/stop-trimmed deltas → one
  entry per generated token; trailing empty-delta (chat)/empty-text
  (completions) chunk flushes pending entries before finish; role/finish
  `logprobs:null` when requested; non-logprobs shapes unchanged (chat no key,
  completions null). 400: tools+stream+logprobs, constrained json+logprobs
  (stream+non-stream), n>1+stream, spec+logprobs existing Session error.
  3 new synthetic tests. Live Qwen3-0.6B **22 requests all pass**: chat 8
  (greedy top3, temp0.8 top2, top0, top20, top25→20, stop `\\n` 24 entries
  incl trimmed stop token, emoji, numeric logprobs=2), completions 6 (top
  1/2/3/20-clamp/stop/emoji: 12 entries/11 content chunks, 2 map collisions
  from U+FFFD decode; assembled arrays == non-stream), non-stream vs stream
  content exact, entry count == completion_tokens everywhere, max|Δlogprob| =
  0.00e+00; plain streams unchanged; 400s checked. Report
  `streamlogprobs_r132.md`.
- **Token-history positive demo (root):** Qwen4 turn1 `logit_bias {"284":25}`
  (token `"is"`) temp 0.6 seed 1 max 24 → `"is"×24`, `record ids=24
  reencode=12 equal=false`; turn2 with that assistant content: ON prompt 81 /
  cached **59** / new 22 vs OFF prompt 69 / cached **36** / new 33 — **+23
  cached**, identical turn-1 and turn-2 content (`The capital of Italy is
  Rome.`), `sanitize overrides=1`. Qwen3 non-think still 21/21 (scaffold not
  in history rendering; overrides=1). Canonical delta 0 unchanged. Report
  `token_history_r132.md`; no code change.
- **Tests/build:** `cargo test --release --workspace` green — engine **62
  passed + 25 ignored**, gguf 10, model 3, **serve 74**, tokenizer 11 →
  **160 passed / 25 ignored / 0 failed**; release build green. Logs
  `r132_logprobs_workspace_tests2.log`, `r132_tests_final.log`,
  `r132_final_build.txt`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3, qwen4, femto, muse,
  STATUS, PLAN, PRIOR_ART, ROUNDS, tools README, `round132_handoff.md`,
  `qwen4_batch_r132.md`, `femto_gpu_r132.md`, `muse_gpu_r132.md`,
  `qwen3_cache_r132.md`, `json_schema_r132.md`, `streamlogprobs_r132.md`,
  `token_history_r132.md`; `session.rs` serve default 6144.
'''
    write(p, s)

# ================================================================== tools/ref README
rw('tools/ref/README.md', [
    ('| 113–131 | `round113_handoff.md` … `round131_handoff.md` |',
     '| 113–132 | `round113_handoff.md` … `round132_handoff.md` |'),
    ('Qwen4 QSA/mHC batch experiments (negative; r130 retained) |',
     'Qwen4 QSA/mHC batch experiments (negative; r130 retained), Qwen4 batch default-on + device-local scratch, femto GPU speed round (merged submit, pool 3072, 121–124 ms/tok), Muse prefill m≤16 gate (LDS variant negative), Qwen3 cache default 6144 (Q4_K_M validated), JSON Schema const/length/exact numeric bounds/property counts, streaming logprobs, token-history non-canonical demo |'),
])

print('round 132 docs part 2 updated')
