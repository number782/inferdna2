def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:120]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ qwen4.md
q45_old = '`INF_QWEN4_QSA_ROWS=1` enables the round-126 row-oriented 8-heads/KV attention (`qsa_attend_rows` + merge; default **off**, q8 only, `n_sel >= 256`; `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto splits 8/<1500 cells, 12/≥1500). 2058-prompt same-window A/B (rows off→on, radix on): prefill **52,134.3 → 50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1 → 29.4 ms**, both `" The capital"` (single pair; default stays off pending a 4096 A/B). Round-127 4096/8k A/B and 16k/32k e2e were **blocked**: Qwen4 GPU init failed `vkAllocateMemory` even at ctx 512 while desktop/game apps held VRAM (no valid full-GPU run); rerun when the GPU is free.'
q45_new = '`INF_QWEN4_QSA_ROWS=0` disables the round-126 row-oriented 8-heads/KV attention (`qsa_attend_rows` + merge; **default on since round 128**, q8 only, `n_sel >= 256`); `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto splits 8/<1500 cells, 12/≥1500. E2E A/B rows off→on (radix on, identical outputs): 2058 **52,134→50,905 ms** (−2.4 %), decode 30.1→29.4 ms; 4096 **109,150→104,812 ms** (−4.0 %), decode 31.4→30.2 ms; 8000 quiet **224.1→213.3 s** (−4.8 %), decode 33.0–34.0→32.2 ms. Round-128 long prompts (rows on): 16000 = **451.8 s** / 34.5 ms; 32000 = __T32_SHORT__.'

rw('docs/MODELS/qwen4.md', [
    (q45_old, q45_new),
    ('| 4096-token prompt, ctx 8192 | prefill **110.4 s** (r125; 113.7 s radix-off), decode **31.3 ms/step** (34.8 radix-off) | — (not measured) | — (not measured) |',
     '| 4096-token prompt, ctx 8192 | prefill **104.8 s** (r128 rows on; 109.2 s rows-off; r125 110.4 s), decode **30.2 ms/step** (31.4 rows-off) | — (not measured) | — (not measured) |'),
    ('| 8000-token prompt, ctx 8192 | prefill **299.2 s** (r126, radix on; 26.7 tok/s), decode **32.9 ms/step** | — (not measured) | — (not measured) |',
     '| 8000-token prompt, ctx 8192 | prefill **213.3 s** (r128 quiet, rows on; 224.1 s rows-off; r126 299.2 s under external load), decode **32.2 ms/step** (33.0–34.0 rows-off) | — (not measured) | — (not measured) |\n| 16000-token prompt, ctx 16384 | prefill **451.8 s** (r128, rows on; 35.4 tok/s), decode **34.5 ms/step** | — (not measured) | — (not measured) |\n| 32000-token prompt, ctx 32768 | __T32_TABLE__ | — (not measured) | — (not measured) |'),
    ('8000 = **299.2 s** round 126, 32.9 ms decode; 16k/32k e2e unrun).',
     '8000 = **213.3 s** / 32.2 ms quiet r128 rows-on (224.1 s rows-off; r126 299.2 s under external load); 16000 = **451.8 s** / 34.5 ms; 32000 = __T32_SHORT__).'),
    ('row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch, e2e A/B pending);',
     'row-oriented `qsa_attend_rows` **default on r128** (1.1–1.3× attention dispatch; e2e −2.4 % / −4.0 % / −4.8 % prefill at 2058/4096/8000, identical outputs);'),
    ('Default OFF; e2e A/B pending. **Round-126 8k prompt:** 8000 tokens ctx 8192 radix-on e2e 299.2 s prefill / 32.9 ms decode / `" The capital"` (full GPU QSA, 100 MiB state); 16k/32k prompt runs not run (scaling implies ~15 / ~45–50 min per run).',
     '**Default ON since r128** (`INF_QWEN4_QSA_ROWS=0` disables); e2e A/B: 4096 109.2→104.8 s / decode 31.4→30.2 ms; 8000 quiet 224.1→213.3 s / 33.0–34.0→32.2 ms, identical outputs. **Round-128 long prompts:** 8000 quiet rows-on 213.3 s / 32.2 ms / `" The capital"` (r126 299.2 s was under external load); 16000 (ctx 16384, 200 MiB state) **451.8 s** / 34.5 ms; 32000 (ctx 32768, 400 MiB state) __T32_SHORT__; all outputs `" The capital"`.'),
    ('`cargo test --release --workspace` (round 127: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).',
     '`cargo test --release --workspace` (round 128: engine **61 passed + 19 ignored**, gguf 10, model 3, serve **37**, tokenizer 7; 118 passed total).'),
    ('[126](../../tools/ref/round126_handoff.md), [127](../../tools/ref/round127_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6',
     '[126](../../tools/ref/round126_handoff.md), [127](../../tools/ref/round127_handoff.md), [128](../../tools/ref/round128_handoff.md); [PRIOR_ART.md](../PRIOR_ART.md) §6'),
])

# ------------------------------------------------------------------ README
rw('README.md', [
    ('4096-tok ctx8192: 31.3 ms/step, prefill 110.4 s (r125 radix; 113.7 s off); 8000-tok ctx8192: 32.9 ms/step, prefill 299.2 s (r126 radix on) |',
     '4096-tok ctx8192: 30.2 ms/step, prefill 104.8 s (r128 rows on; 109.2 s rows-off); 8000-tok ctx8192: 32.2 ms/step, prefill 213.3 s (r128 quiet; 224.1 s rows-off); 16000-tok ctx16384: 34.5 ms/step, prefill 451.8 s; 32000-tok ctx32768: __T32_README__ |'),
    ('**Status: M0–M5 functionally complete; optimization rounds 1–127 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–128 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------ OPERATIONS
rw('docs/OPERATIONS.md', [
    ('Round-126 8000-token prompt (ctx 8192, radix on): prefill 299.2 s\n(26.7 tok/s), decode 32.9 ms/step, output `" The capital"`; 16k/32k not run\n(scaling implies ~15 / ~45–50 min per run).',
     'Round-128 quiet 8000-token prompt (ctx 8192, rows+radix on): prefill 213.3 s\n(37.5 tok/s), decode 32.2 ms/step (224.1 s rows-off); 16000-token (ctx 16384):\n451.8 s (35.4 tok/s), decode 34.5 ms/step; 32000-token (ctx 32768): __T32_OP__;\nall output `" The capital"` (round-126 299.2 s 8k run was under external load).'),
    ('`INF_QWEN4_QSA_ROWS=1` enables the round-126\n  row-oriented 8-heads/KV attention (default off; q8, `n_sel>=256`;\n  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` overrides auto 8/12; 2058-prompt same-window\n  A/B off→on: prefill 52,134→50,905 ms, decode 30.1→29.4 ms, output identical).',
     'Round-126\n  row-oriented 8-heads/KV attention is **default on since round 128** (q8,\n  `n_sel>=256`; `INF_QWEN4_QSA_ROWS=0` disables; `INF_QWEN4_QSA_ROWS_SPLITS=2..32`\n  overrides auto 8/12). E2E A/B off→on (identical outputs): 2058 prefill\n  52,134→50,905 ms / decode 30.1→29.4 ms; 4096 109,150→104,812 ms / 31.4→30.2 ms;\n  8000 quiet 224.1→213.3 s / 33.0–34.0→32.2 ms.'),
])

# ------------------------------------------------------------------ STATUS
rw('docs/STATUS.md', [
    ('| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122; tiled scorer + radix top-k select round 124), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |',
     '| Qwen4 | GPU QSA attention (prep/RoPE/pool/select/attend; split-K q8 attention round 122; tiled scorer + radix top-k select round 124; row-oriented 8-heads/KV attention default on round 128, `INF_QWEN4_QSA_ROWS=0` off), GDN/mHC/PLE/head on GPU, prompt-prefix snapshots, q8/f16 QSA K/V, host fallbacks (`INF_QWEN4_HOST_QSA=1`, `INF_QWEN4_HOST_MOE=1`). Prompt non-final tokens skip the head/readback (headless prefill, round 117); decode keeps one host wait per token. |'),
    ('8000-token\n  prompt (ctx 8192, round 126, radix on): prefill **299.2 s** (26.7 tok/s),\n  decode 32.9 ms/step, output `" The capital"`; 16k/32k prompt runs not run\n  (measured scaling implies ~15 / ~45–50 min per run).',
     '8000-token\n  prompt (ctx 8192, round 128 quiet, rows+radix on): prefill **213.3 s**\n  (37.5 tok/s), decode **32.2 ms/step** (224.1 s / 33.0–34.0 ms rows-off; r126\n  299.2 s was under external load); 16000-token (ctx 16384): **451.8 s**\n  (35.4 tok/s), decode **34.5 ms/step**; 32000-token (ctx 32768): __T32_SHORT__;\n  all outputs `" The capital"`.'),
    ('''  - **Prefetch longer-trace follow-up (partially salvaged):** planned 64-slot''',
     '''  - **Round-128 rows default + long context (see round128 handoff):**
    quiet same-window e2e A/B rows off→on (radix on, identical outputs):
    2058 52,134→50,905 ms (−2.4 %), decode 30.1→29.4 ms; 4096 109,150→104,812 ms
    (−4.0 %), decode 31.4→30.2 ms; 8000 224.1→213.3 s (−4.8 %), decode
    33.0–34.0→32.2 ms (first 8k on sample 251.9 s was under external load; rerun
    quiet = 213.3 s; three off samples 224.0/224.0/224.3 s). `qsa_attend_rows`
    **now default on** (`INF_QWEN4_QSA_ROWS=0` opts out). Long prompts rows on:
    16000 = **451.8 s** / 34.5 ms (`ctx=16384, 200 MiB`), 32000 (ctx 32768,
    400 MiB) = __T32_SHORT__. Tests unchanged 118 passed / 19 ignored.
  - **Prefetch longer-trace follow-up (partially salvaged):** planned 64-slot'''),
    ('rounds: `tools/ref/round108_handoff.md` … `round127_handoff.md`; details for\n114–127: `tools/ref/round114_handoff.md` … `round127_handoff.md`; research:',
     'rounds: `tools/ref/round108_handoff.md` … `round128_handoff.md`; details for\n114–128: `tools/ref/round114_handoff.md` … `round128_handoff.md`; research:'),
    ('2. **Qwen4 long-context quality/perf:** 8k prompt e2e done round 126 (299.2 s,\n   32.9 ms decode); 16k/32k e2e still unrun (est. 15 / 45–50 min each).\n   **Batched prefill B=16 is the top perf item** (assessment: target 12–20 s\n   for 2058; dense types covered except BF16; grouped IQ MoE is main gap);\n   row-oriented `qsa_attend_rows` done behind env (1.1–1.3× attention dispatch;\n   2058 e2e −2.4 % prefill/−2.3 % decode; 4096/8k A/B + 16k/32k **blocked by\n   GPU `vkAllocateMemory` failures** in r127, rerun when VRAM free); `qsa_select`\n   radix done r124/125; MTP first (blk.40 30',
     '2. **Qwen4 long-context quality/perf:** long prompts done r128: 8k quiet\n   213.3 s / 32.2 ms, 16k **451.8 s** / 34.5 ms, 32k __T32_SHORT__ (rows+radix\n   on; 8k/16k outputs identical); 4096 104.8 s / 30.2 ms. **Batched prefill B=16\n   is the top perf item** (assessment: target 12–20 s for 2058; dense types\n   covered except BF16; grouped IQ MoE is main gap); `qsa_attend_rows` **default\n   on r128** (−2.4/−4.0/−4.8 % prefill at 2058/4096/8000, identical); `qsa_select`\n   radix done r124/125; MTP first (blk.40 30'),
    ('Qwen4 prefill: headless/split-K/8k e2e done, next batched prefill + rows e2e\n   + MTP verify;',
     'Qwen4 prefill: headless/split-K/rows(default on)/4k–32k e2e done, next batched\n   prefill + MTP verify;'),
])

# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('**Round 126:** 8000-token prompt ctx 8192 =\n   299.2 s prefill / 32.9 ms decode / `" The capital"` (16k/32k unrun; ~15 /\n   ~45–50 min est.); own row-oriented 8-heads/KV kernel `qsa_attend_rows`\n   validated (≤5.2e-7) and bench 1.28–1.30× split4 attention dispatch at\n   2040/2050 cells (default off);',
     '**Round 126:** 8000-token prompt ctx 8192 =\n   299.2 s prefill / 32.9 ms decode / `" The capital"` under external load; own\n   row-oriented 8-heads/KV kernel `qsa_attend_rows` validated (≤5.2e-7) and\n   bench 1.28–1.30× split4 attention dispatch at 2040/2050 cells. **Round 128:**\n   quiet rows off→on e2e: 2058 −2.4 %, 4096 109.2→104.8 s (−4.0 %), 8000\n   224.1→213.3 s (−4.8 %), outputs identical; **default on** (`=0` off); long\n   prompts rows+radix on: 8000 213.3 s/32.2 ms, 16000 451.8 s/34.5 ms, 32000\n   __T32_SHORT__;'),
    ('*Also round\n   126:* 8k prompt e2e 299.2 s; `qsa_attend_rows` bench; batched/MTP/DFlash2\n   assessment; prefetch replay verdict TUNE; femto PTQ1_0+FWHT slice; tools +\n   FSM fuzz. *Next:* batched Qwen4 prefill B=16 on',
     '*Also round\n   126:* 8k prompt e2e 299.2 s; `qsa_attend_rows` bench; batched/MTP/DFlash2\n   assessment; prefetch replay verdict TUNE; femto PTQ1_0+FWHT slice; tools +\n   FSM fuzz. *Round 128:* rows default on + quiet 4k/8k/16k/32k e2e. *Next:*\n   batched Qwen4 prefill B=16 on'),
    ('(2058-token estimate ~12–20 s); row-oriented 8-head QSA\n   geometry (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention\n   + verify rows; tools/JSON-schema.',
     '(2058-token estimate ~12–20 s); row multi-head QSA now default on\n   (long/verify rows still per-head); tools/JSON-schema + incremental tool deltas.'),
])

# ------------------------------------------------------------------ PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('Remaining: row-oriented 8-heads/KV geometry (16 cells × 16 residues)\n  for more K/V reuse; f16 path still 16-WG. GQA-shared 2-WG remains slower\n  (opt-in only).',
     'Row-oriented 8-heads/KV `qsa_attend_rows` is **default on** since round 128\n  (e2e −2.4/−4.0/−4.8 % prefill at 2058/4096/8000, decode −2.3/−3.8/−2.4 %;\n  `INF_QWEN4_QSA_ROWS=0` off); f16 path still 16-WG. GQA-shared 2-WG remains\n  slower (opt-in only).'),
    ('token-expert loads (estimate ~12–20 s); row-oriented 8-heads/KV QSA geometry\n  (16 cells × 16 residues, ~8 KiB LDS) for the remaining attention/verify\n  work.',
     'token-expert loads (estimate ~12–20 s); rows attention now default on for\n  long/verify rows; remaining attention work is per-head verify rows + batched\n  step.'),
])

print('round 128 docs part 1 updated (__T32__ placeholders)')
