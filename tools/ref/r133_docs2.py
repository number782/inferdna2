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
      '| OpenAI-compatible serve: `/health`, `/v1/models`, `/v1/chat/completions`, `/v1/completions`, diagnostics `/slots` + `/metrics`, SSE streaming; `logprobs`/`top_logprobs` non-stream + streaming (r132; one entry per generated token); `json_object` + `json_schema` subset (r129/132/133: `const`, Unicode `minLength`/`maxLength`, exact-decimal numeric bounds incl. draft-04 boolean, `minProperties`/`maxProperties`, `pattern`, `format` date-time/date/time/email/uuid/ipv4/ipv6/hostname, `multipleOf`, scalar `uniqueItems`, `anyOf`/`oneOf`/`allOf`/`not` scalar subsets, 32-byte leading-whitespace cap; live 53/53); `tools`/`tool_choice` with incremental streaming tool deltas (r131) + **`tool_choice` enforcement** (r133: `required`/named, 3 attempts, Qwen3 JSON + Qwen4 XML, non-stream + stream, failure 500/SSE error); `n` 1..=8 non-stream (r130) and **streaming (r133)**; **`echo`** completions (r133; `echo+logprobs` 400); `logit_bias`; assistant token-id history (r131/132/133: content + Qwen4 tool-call turns, canonical delta 0, non-canonical demo +23 cached, think excluded) | Yes; single-flight worker, no auth; no general JSON Schema beyond subset; prompt-position logprobs not available (`echo+logprobs` 400); tools+stream+logprobs, constrained+logprobs, spec+logprobs 400; n>1+stream supported; one model per process |')
rline('docs/STATUS.md', '| MoE |',
      '| MoE | Expert streaming from host arena, per-layer LRU VRAM cache, calibration hot-expert profile, CPU-share of missed experts, grouped/chunked prefill, Qwen4 GPU-decided top-8/LRU/cache-fill + deferred GDN/QSA/ffn ring. **Qwen3 cache default 6144 since r132, 128-gen validated r133:** IQ3 69 slots 31.3 ms/step, misses 18.90→15.46 (−18.2 %), upload 5245→4332 MB (−17.4 %), 128/128 ids identical; Q4_K_M 42 slots 41.1 ms, misses −12.8 %, upload −11.3 %, 128/128 identical; Q4 64-gen flips at 41 slots (layout-deterministic), `--expert-cache-mib 5632` if exact old long output needed; `INF_MOE_CACHE_FIT` stays opt-in. |')
rline('docs/STATUS.md', '| Qwen4 |',
      '| Qwen4 | GPU QSA attention (split-K r122, tiled scorer/radix top-k r124, rows default on r128), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks. **Batch prefill default ON ≥24 tokens (r132)**; **round-133 QSA fast path** (device-local `qsa_in` rows, batched wq/wo, per-row BF16 + attention output sets): 2058 45.0→41.5 s (**−7.8 %**), 4096 96.9→86.9 s (**−10.3 %**), 32 ids and `The capital`/`is Paris` identical, snapshot serve PASS (cached 62/62 etc). Cache slots >90 blocked by u32 4 GiB cap; grouped/async MoE, multi-row mHC-down, MTP/DFlash2 (blk.40 + batched verify, no local oracle) not implemented — research backlog. |')
rline('docs/STATUS.md', '| Muse |',
      '| Muse | GPU layer offload + GPU attention/KV (`--ngl`); DFlash2/prompt-lookup; vision; **packed Q4_K DFlash draft (r133, automatic):** 2.5 GiB RAM vs 11, draft 778→605 ms (−22 %), 16-gen 2168→1990 ms (−8.2 %; base 2177→1789/1766), 14/14 ids exact; **opt-in GPU verify/prefill:** `INF_MUSE_GPU_VERIFY=1` p2 verify 1916→1351 ms, 16-gen 2729→2163 ms, ids identical; `INF_MUSE_GPU_PREFILL=1` m≤16 gate default; GEMM variants (LDS/aligned/n32/m8) parity-clean but slower/noise → r131 kernel kept; verify stays opt-in (short-DFlash near-tie flip); draft-on-GPU VRAM-blocked. |')
rline('docs/STATUS.md', '| femto-mini |',
      '| femto-mini | Phase 1 CPU reference + **GPU engine default for run/chat/serve since r133** (`--femto-cpu`/`INF_FEMTO_GPU=0` = CPU ref; Vulkan/alloc fallback); **upload overlap** double-buffered HOST_CACHED staging + parallel memcpy (4 threads): Hello16 **144.8→120.9 ms/tok (−16.3 %)**, prompt1 148.0, default-ctx Hello4 141.2, exact ids; merged phase2+phase1 submit + direct-mapped router meta; pool 3072 MiB/1849 slots; **serve replay fix** (`cached_tokens=0`, deterministic repeats); 7/7 ignored GPU tests pass serialized; 121–124 ms/tok r132; trace warm floor ~60 ms compute/head + upload ~73 ms, cold 758 ms/fwd disk-bound. |')

# ================================================================== PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('   grouped MoE; row kernel default on r128; MTP verify next.',
     '   grouped MoE; row kernel default on r128; MTP verify next. **Round-133\n   QSA fast path landed:** device-local `qsa_in` rows + batched wq/wo +\n   per-row BF16/attention-output sets; clean A/B 2058 45.0→41.5 s (−7.8 %),\n   4096 96.9→86.9 s (−10.3 %), 32 ids/snapshot serve PASS. Closed: cache\n   slots >90 (hard u32 cap), grouped/async MoE (needs multi-row router/union\n   copy/grouped GEMM), mHC-down mini-row kernel; MTP/DFlash2 parked research\n   (blk.40 + batched verify + no local oracle).'),
    ('  pattern/format/multipleOf/uniqueItems/unions); remaining: general JSON\n  Schema features, `tool_choice` enforcement, `n>1` streaming, `echo`/prompt\n  logprobs, tools/think history shapes, leading-whitespace budget guard; keep\n  single-flight contract documented.',
     '  pattern/format/multipleOf/uniqueItems/unions). **Round-133 done:** `n>1`\n  streaming, `tool_choice` enforcement (required/named, 3 attempts, Qwen3+\n  Qwen4, stream+non-stream), `echo` (completions; echo+logprobs 400), Qwen4\n  tool-call history, schema pattern/format/multipleOf/uniqueItems/oneOf/\n  anyOf/allOf/not subsets + 32-byte leading-whitespace cap; live 22+Qwen4+\n  53/53 pass. Remaining by design: prompt-position logprobs (unavailable),\n  think history (unsafe), object/array unions + lookaround/backrefs 400,\n  multi-track donor sharing. Keep single-flight contract documented.'),
    ('  Next: aligned-load-only / 8-token tile / n=32 GEMM variants, chunk\n  attention/KV on GPU (~30 ms only), quiet-window A/B, near-tie sweep incl.\n  short DFlash + n24/n32/chat; CPU verify still the reference.',
     '  **Round-133:** packed Q4_K DFlash draft landed (2.5 GiB RAM vs 11; draft\n  −22 %, 16-gen −8.2 %, 14/14 exact); GEMM variants aligned/n32/m8/LDS\n  parity-clean but slower/noise → r131 kernel kept; verify stays opt-in\n  (short-DFlash near-tie CPU 11698 vs GPU 26049; GPU == base greedy);\n  draft-on-GPU blocked VRAM; chunk attention ~30 ms; CPU 21 layers ~560 ms.\n  Parked unless a new kernel/VRAM tradeoff appears; CPU verify still the\n  reference.'),
    ('- Qwen35-MoE MTP verify is exact but sequential (no speedup yet): batched\n  verify is the follow-up. Draft-model speculation for qwen35 targets is\n  rejected for now.',
     '- Qwen35-MoE MTP verify is exact but sequential: **round-133 batched\n  verify implemented/parity-exact (3 prompts, 32/32 ids) and 15–27 % faster\n  per block, but catch-up + high k made it net flat/worse vs sequential →\n  reverted** (patch saved); rollback-position fix landed (`self.pos =\n  vs.base` before replay). Revisit opt-in with k adaptation. Draft-model\n  speculation for qwen35 targets is rejected for now.'),
    ('   fallback exercised (1849→924 slots). Remaining: token-stage split quiet\n   (embedding/Q3_K head/readback), upload overlap, pool 4096, GPU-side\n   router→gather, batched visits, serve-env live test, auto-enable long gens.',
     '   fallback exercised (1849→924 slots). **Round-133:** GPU default for\n   run/chat/serve (`--femto-cpu`/`INF_FEMTO_GPU=0` CPU ref); upload-overlap\n   double buffer (Hello16 **144.8→120.9 ms/tok, −16.3 %**, exact); serve replay\n   fix (cached 0, deterministic; stale looped state bug fixed); 7/7 ignored\n   serialized; trace warm floor ~60 ms compute/head + upload ~73 ms, cold\n   758 ms/fwd disk-bound; pool 4096/GPU router-gather/batched visits parked\n   (blocked/negative evidence in `femto_gpu_r133.md`).'),
])
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('   wired round 131 (live cached delta 0 on canonical generations; r132\n   non-canonical Qwen4 demo +23 cached). Still open: grammar/JSON general\n   features (r132 added const/length/exact numeric bounds/property counts),\n   and (only if snapshot copy cost matters)',
     '   wired round 131 (live cached delta 0 on canonical generations; r132\n   non-canonical Qwen4 demo +23 cached; r133 Qwen4 tool-call turns); schema\n   general features r132/r133 (const/length/exact numeric bounds/property\n   counts/pattern/format/multipleOf/uniqueItems/scalar unions/not/whitespace\n   guard); remaining by design: prompt-position logprobs, think history,\n   object/array unions. Not attempted: (only if snapshot copy cost matters)'),
])

# ================================================================== PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('   echo / general schema; MTP verify.',
     '   echo / general schema; MTP verify. *Round 133:* Qwen4 QSA fast path\n   landed (2058 45.0→41.5 s −7.8 %, 4096 96.9→86.9 s −10.3 %, snapshots\n   PASS); femto upload overlap + default GPU (Hello16 144.8→120.9 ms/tok\n   −16.3 %, replay fix); Muse packed Q4_K DFlash draft (draft −22 %, 16-gen\n   −8.2 %, 2.5 GiB RAM); serving n>1 streaming, tool_choice enforcement,\n   echo, tool-call history; JSON Schema pattern/format/multipleOf/\n   uniqueItems/scalar unions + whitespace cap (live 53/53); Qwen3 128-gen\n   6144 validation (ids identical, misses −18 %); Qwen35 MTP rollback fix +\n   batched verify negative/reverted. *Closed/parked:* Qwen4 MTP/DFlash2\n   (blk.40 + batched verify + no oracle), grouped MoE/mHC-down/u64 cache\n   offsets, Muse verify default-on (near-tie) / draft-on-GPU (VRAM), donor\n   snapshot sharing, prompt-position logprobs.'),
])

# ================================================================== ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = read(p).replace('# Round index — rounds 1–112 + follow-ups 113–132', '# Round index — rounds 1–112 + follow-ups 113–133', 1)
if '## Round 133' not in s:
    s = s.rstrip() + '''

## Round 133 — Qwen4 QSA fast path, femto upload overlap + default GPU, Muse packed draft, serving n>1/tool_choice/echo, JSON Schema pattern/format/etc, Qwen3 128-gen, Qwen35 MTP rollback fix

- **Process:** user ordered no parallel `inferdna2`/GPU runs (one GPU, bad
  cross-contamination); all subagent GPU jobs cancelled ~20:24 and every
  inference/GPU check below run sequentially by root (`round133_verify.md`).
- **Qwen4 QSA fast path (landed after clean sequential A/B):** `qwen4_gpu.rs`
  only (+371/−8 from saved WIP patch): device-local per-row `qsa_in` rows (5
  O slots), per-row prep/attention-output descriptor sets → attention writes
  `batch_x` rows, batched `wo`, per-row BF16 `idx_q/idx_k/wk/wv`, batched
  `wq`→`batch_o`→`qsa_in` copy burst, per-row combine reads `batch_o`; old
  loop fallback; log `QSA fast path`. 2058 ctx8192: base 45,176.8/45,039.9 →
  new **41,632.5/41,535.0 ms (−7.8 %)**, identical `The capital`; 4096
  default-on **86,900.8 ms** vs r132 96,945.8 (**−10.3 %**), `is Paris`; 32
  ids `[11751,13]` same; snapshot/default serve PASS (long1 cached 16/46,
  long2 62/62 0 ms, follow-up 67/21 token path). 4096/default batch/snapshot
  verified. Closed: cache slots >90 hard u32 4 GiB cap; grouped/async MoE;
  mHC-down; MTP/DFlash2 (research backlog).
- **femto GPU default + upload overlap + replay fix:** `FemtoCpu::
  open_default_gpu` (CLI/serve default GPU; `--femto-cpu`/`INF_FEMTO_GPU=0`
  CPU ref; `--femto-gpu` force; fallback); `upload_regions` double-buffered
  HOST_CACHED staging (4 MiB chunks, split >3 MiB), async transfer ∥ host
  memcpy, parallel 4 threads (`INF_FEMTO_GPU_UPLOAD_{THREADS,CHUNK_KB,
  SPLIT_MIN_KB}`, `_PIPE=0`, `_TRACE=1`). Clean sequential A/B Hello16 ctx64:
  **144.8/144.5 → 120.9/121.0 ms/tok (−16.3 %)**, exact ids; prompt1 148.0
  ms/tok exact 8/8; ctx4096 Hello4 141.2 exact. Serve replay fix
  (`session.rs`): `inkling2*` without state snapshots forces full replay
  (`cached_tokens=0`); before fix cached-33 stale state changed greedy output
  (`The user asks "And France` → `The user asks: "What`); now deterministic.
  7/7 ignored GPU tests pass serialized (`--test-threads=1`); alloc fallback
  live 1849→924. Trace warm: emb 0.24, layers 137.5 (sub1 54.5, upload 72.7),
  out+head 5.24, read 0.99 ms/fwd; cold 758 ms/fwd (upload 678, disk-bound).
  Pool 4096 not default.
- **Muse packed Q4_K DFlash draft:** `muse_dflash.rs` + `muse_cpu.rs`: Q4_K
  weights stay packed (1.44 GiB) + RG8 tiled dequant + AVX2 dot; BF16
  selector tables raw; RAM **2.5 GiB vs ~11 GiB**; draft 778.6→604.7 ms
  (−22 %), 16-gen 2168→1990 ms (−8.2 %); root base 2177.4 → new 1789.2/
  1765.8 ms, ids identical `[589,…,290]`, 14/14. GEMM variants aligned/n32/m8
  bit-exact but slower e2e (n32 ffn +10–18 %) → reverted; r132 LDS variant
  noise → r131 kernel. Verify stays opt-in: short-DFlash near-tie (CPU 11698
  margin 0.0018 vs GPU 26049 0.0765; GPU == base greedy); draft-on-GPU
  blocked VRAM; chunk attention ~30 ms; CPU 21 layers ~560 ms.
- **Serving (`server.rs` + `session.rs`):** n>1 streaming chat/completions
  (sequential choices, per-choice indexed chunks/finish, final `choices:[]`
  usage + `[DONE]`; n=1 unchanged); `tool_choice` enforcement required/named
  (3 attempts, directive + validate Qwen3/Qwen4, stream buffered per attempt
  then incremental; failure 500 / SSE error + `[DONE]`; auto/none unchanged);
  `echo` completions (non-stream + first stream chunk per choice; n>1/stop;
  echo+logprobs/top_logprobs 400, not faked); Qwen4 tool-call token history
  (tool sanitize overrides 1/2/1, answers/calls identical ON/OFF, cached
  ON==OFF 245/308 canonical; think excluded unsafe). Live Qwen3 + Qwen4 all
  assertions passed (`r133_serve_live_run4.log`, `r133_serve_qwen4_live_run2.log`).
- **JSON Schema (`json_grammar.rs` only; 7,766→10,931 lines):** `pattern`
  (code-point NFA over decoded content; regex subset; lookaround/backrefs/
  flags/`\p`/lazy/`[]` 400), `format` (date-time/date/time/email/uuid/ipv4/
  ipv6/hostname), `multipleOf` exact decimal, `uniqueItems` scalar arrays,
  `anyOf`/`oneOf`/`allOf`/`not` scalar-literal subsets, **leading-whitespace
  cap 32 bytes** in json_object+json_schema. Still 400: object/array unions,
  non-literal not, etc. Tests json_grammar **46** (32+14), serve **98**; live
  Qwen3 **53/53** (`r133_schema_live_run.log`; r132 77/79). Report
  `json_schema_r133.md`.
- **Qwen3 128-gen closeout (33 runs, no code change):** IQ3 5632/65 32.2
  ms, 18.90 misses/tok, 5245.5 MB → 6144/69 **31.3 ms, 15.46 (−18.2 %),
  4332.1 MB (−17.4 %)**, 128/128 ids identical to r130; Q4 40→42 43.3→
  **41.1 ms**, misses 43.24→37.72 (−12.8 %), upload 18.8→16.7 GB (−11.3 %),
  128/128 identical; clean Q4 decode 42–46 ms/step. Near-tie: 24-gen 11/11
  identical; Q4 64-gen 41-slot flips at 61–63 (5/5); IQ3 p2 67/68-slot flips
  at 124/36 — layout-deterministic/coherent. `--expert-cache-mib 5632` if
  exact old long-greedy output needed; auto-fit stays opt-in. Report
  `qwen3_cache_r133.md`.
- **Qwen35-MoE MTP:** batched verify implemented, parity-exact on 3 prompts
  (32/32 ids), 15–27 % faster per block, but MTP catch-up + high k → net
  flat/worse vs sequential → **reverted**; **rollback-position fix landed**
  (`set_pos`: `self.pos = vs.base` before replay; latent HEAD bug). After
  fix, MTP k4 ids == off ids on P1/P2/P3 (32/32 each); MTP runs on this card
  sometimes need `INF_Q35MOE_CACHE_MB=3072` under co-tenant VRAM. Report
  `qwen35_mtp_r133.md`; patch saved.
- **Tests/build:** engine **62 passed + 25 ignored**, gguf 10, model 3,
  **serve 98**, tokenizer 11 → **184 passed / 25 ignored / 0 failed**; build
  green. Logs `r133_final_tests4.log`, `r133_final_build3.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3/qwen4/qwen35/femto/
  muse, STATUS (milestone 133 + residual decisions), PLAN, PRIOR_ART, ROUNDS,
  tools README, `round133_handoff.md`, `round133_verify.md`, reports
  `{qwen4_batch,femto_gpu,muse_gpu,qwen35_mtp,qwen3_cache,json_schema,serve}_r133.md`.
'''
    write(p, s)

# ================================================================== tools/ref README
rw('tools/ref/README.md', [
    ('| 113–132 | `round113_handoff.md` … `round132_handoff.md` |',
     '| 113–133 | `round113_handoff.md` … `round133_handoff.md` |'),
    ('JSON Schema const/length/exact numeric bounds/property counts, streaming logprobs, token-history non-canonical demo |',
     'JSON Schema const/length/exact numeric bounds/property counts, streaming logprobs, token-history non-canonical demo, Qwen4 QSA fast path (2058 −7.8 %, 4096 −10.3 %), femto upload overlap + default GPU (Hello16 −16.3 %), Muse packed Q4_K DFlash draft (−22 % draft, −8.2 % 16-gen, 2.5 GiB), serving n>1 streaming, tool_choice enforcement, echo, tool-call history, JSON Schema pattern/format/multipleOf/uniqueItems/scalar unions + 32-byte whitespace cap (live 53/53), Qwen3 128-gen cache validation, Qwen35 MTP rollback fix (batched verify negative) |'),
])

print('round 133 docs part 2 updated')
