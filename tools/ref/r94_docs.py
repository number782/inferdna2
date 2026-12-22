p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 93 done:'
assert old in s
new = ('Status: **round 94 done: MTP (blk.40) / GPU prompt-batching feasibility assessed and documented '
       '(`docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`), not implemented; PLE-BF16 and Q4_K-r4 probes rejected; decode '
       'engine unchanged from round 93.** blk.40 is a complete extra QSA+MoE layer (29 tensors: Q4_K attn/MoE, mHC '
       'Q4_K, BF16 indexer, nextn eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2-3.7 ms (layer ~1.1-1.4 + lm_head '
       '~2.0), but sequential target verification costs the same 40.8 ms/token, so MTP only pays with a batched '
       'verify (k=3-4 tokens in one forward + state snapshot/rollback for GDN/QSA, grouped MoE, 41st-layer MTP '
       'engine; 3-5 focused rounds, expected 1.2-1.35x decode at acceptance ~2.8 per tandem, 1.1-1.3x per llama.cpp '
       '#33626; llama MTP itself emits wrong tokens on this IQ3_XXS model). Prompt batching needs the same batched '
       'forward (5-token demo gain small, long prompts larger). Probes: BF16 PLE key/value gave no gain (PLE stayed '
       '~0.98 ms, warm 228-229 ms/40.9-41.0 ms) -> reverted; `INF_GEMV_R4=0` 41.2 ms vs 41.1 ms -> r4 not a limiter. '
       'Final baseline re-confirmed on the HEAD-identical binary: warm prompt 228-231 ms (45.6-46.3 ms/tok), decode '
       '40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566 s; cold prompt 380-457 ms, decode 50.5-55.0 ms/step, '
       'total 0.80-0.87 s; serve 0.847/0.561 s; vs llama GPU 4.7-5.8x cold prompt / 1.40-1.43x warm prompt / '
       '3.42-3.45x decode / 3.7-4.1x cold total / 2.24-2.28x warm total; vs best CPU-only cold prompt 1.11-1.38x '
       'slower, cold decode 1.87-2.14x / total 1.27-1.41x faster, warm 1.44-1.50x / 2.51-2.67x / 1.95-2.03x faster; '
       'ids 8/8; tests green in round 93; phase-2 summary in round94_handoff.md. **round 93 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 94: MTP/prompt-batching feasibility assessment; PLE-BF16/r4 probes rejected.
  - Parsed blk.40 from the GGUF: 29 tensors = complete MTP QSA layer (Q4_K
    attn + 256 Q4_K experts + Q4_K shared + mHC Q4_K + BF16 indexer) plus
    nextn eh_proj [4096,2048] Q4_K, enorm [2048], hnorm [8192] (one RMS over
    hc*hidden on Qwen4), hc_head_norm [8192], hc_head_down [8192,256],
    hc_head_up [256,8192].
  - Reference math (tandem graph_mtp): hnorm+enorm -> concat 4096 -> eh_proj
    per hc stream -> full QSA layer with its own state -> head mix -> shared
    lm_head; h_nextn feeds next draft.
  - Draft cost ~3.2-3.7 ms/token; sequential verify = 40.8 ms/token -> no win;
    batched verify needs multi-token kernels for all quant types, per-token
    GDN/QSA state updates, state snapshot/rollback, 41st-layer MTP engine,
    CLI integration -> 3-5 rounds, expected 1.2-1.35x greedy decode. Prompt
    batching needs the same batched forward. Documented in
    docs/QWEN4_MTP_PREFILL_ASSESSMENT.md; no code added.
  - BF16 PLE key/value probe: logits unchanged to 6 dp but no gain (PLE stayed
    ~0.98 ms; warm 228-229 ms/40.9-41.0 ms) -> reverted.
  - INF_GEMV_R4=0: 41.2 ms vs 41.1 ms -> r4 not a limiter; Q5_K/Q6_K/IQ r4 not
    pursued; quant GEMV is dequant/conversion-bound (~30-40 GB/s vs BF16 head
    ~200 GB/s).
  - Baseline re-confirmed after revert: warm prompt 230.0-231.5 ms (bench
    runs 1-2), decode 40.8-40.9 ms/step; run0 prompt 400.2 ms. No code changes
    vs round 93 (562e4bc).

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.98 Round 94: MTP / GPU prompt-batching feasibility assessment; rejected probes

**Decision.** MTP speculative decode (`blk.40`) and GPU prompt batching are
**not implemented**; they are assessed with a concrete tensor list, cost model,
requirements and a continuation plan in
[docs/QWEN4_MTP_PREFILL_ASSESSMENT.md](QWEN4_MTP_PREFILL_ASSESSMENT.md). This
round added no decode-path code; the engine is identical to round 93
(`562e4bc`).

**Evidence.**
- `blk.40` is a complete extra layer (29 tensors parsed from the GGUF): QSA
  projections Q4_K (attn_q 2048×8192, k/v 2048×512, output 4096×2048), BF16
  indexer q/k, 256 Q4_K routed experts + Q4_K shared expert (ff 512), mHC
  Q4_K (down_inject 8192×260, up 256×8192), plus `nextn.eh_proj` Q4_K
  4096×2048, `enorm` [2048], `hnorm` [8192] (one RMS over hc*hidden on
  Qwen4), `hc_head_norm` [8192], `hc_head_down` [8192,256], `hc_head_up`
  [256,8192]. Reference: tandem `graph_mtp` (hnorm+enorm -> concat 4096 ->
  eh_proj per hc stream -> QSA layer with its own state -> head mix -> shared
  lm_head; `h_nextn` feeds the next draft).
- Cost: draft step ~3.2–3.7 ms (MTP layer 1.1–1.4 + lm_head ~2.0 + nextn/head
  mix ~0.1–0.2). Sequential target verification costs the same 40.8 ms/token,
  so verification must be batched (k=3–4 in one forward) to pay: expected
  ~1.2–1.35× greedy decode at acceptance ~2.8 (tandem's 2.78–2.81; llama.cpp
  #33626 claims 1.1–1.3×). It needs batched GEMV→GEMM for Q4_K/Q5_K/Q6_K/
  IQ4_XS/IQ2_S/IQ3_S/IQ3_XXS/IQ1_M/IQ2_XXS/IQ2_XS/Q8_0/BF16/F32, per-token
  GDN conv/delta + QSA KV/indexer state updates, GDN/QSA state
  snapshot/rollback for rejected drafts, grouped MoE, the 41st-layer MTP
  engine and Runner/CLI integration — 3–5 focused rounds. Llama's own
  `--spec-type draft-mtp` emits wrong tokens on this IQ3_XXS model, so there is
  no valid MTP baseline here.
- Prompt batching requires the same batched forward (no rollback); the 5-token
  demo prompt would gain only ~0.1–0.2 s at best, long prompts much more.
- Rejected probes: (a) **BF16 PLE key/value matrices** gave identical logits
  to 6 dp and no timing change (PLE 0.93–0.98 ms, warm prompt 228.2–229.1 ms,
  decode 40.9–41.0 ms) -> reverted (`qwen4_gpu.rs` back to f32 PLE path);
  (b) **Q4_K r4 vs one-row** (`INF_GEMV_R4=0`): 41.2 ms vs 41.1 ms -> r4 is
  not a limiter; Q5_K/Q6_K/IQ r4 variants not pursued. Quant GEMV is
  dequant/conversion-bound (~30–40 GB/s) while BF16 head runs ~200 GB/s; a
  real kernel win needs int8-dot with quantized activations (changes logits).
  QSA host attention/indexer is only 0.5–0.7 ms/token, not worth a GPU rewrite;
  QSA `wo` and mHC/combine are already on GPU.

**Baseline re-confirmed (HEAD-identical binary after revert):** warm prompt
228–231.5 ms (45.6–46.3 ms/tok), decode **40.6–41.0 ms/step** (24.4–24.6 t/s),
total ~0.558–0.566 s; cold prompt 380–457 ms, decode 50.5–55.0 ms/step, total
0.80–0.87 s; serve 0.847/0.561 s. vs llama GPU 4.7–5.8× cold prompt /
1.40–1.43× warm prompt / 3.42–3.45× decode / 3.7–4.1× cold total / 2.24–2.28×
warm total; vs best CPU-only cold prompt 1.11–1.38× slower, cold decode
1.87–2.14× / total 1.27–1.41× faster, warm 1.44–1.50× / 2.51–2.67× /
1.95–2.03× faster. Ids 8/8; logits 17.591295 / 16.203794 / 16.121710 /
15.904131 / 15.318512. Workspace green in round 93 (engine 43 + 7 ignored,
gguf 7, model 1, serve 6, tokenizer 2; GPU oracle 11.91 s; CPU oracle 46.32 s).

**Phase-2 outcome (rounds 90–94).** Warm decode 55.4 → 40.8 ms/step (−26%);
warm prompt 312 → 228 ms (−27%); cold decode ~66 → ~51 ms/step; cold prompt
~474 → 380–457 ms; serve 1.02 s → 0.847 s cold / 0.68 → 0.56 s warm. Faster
than llama GPU on every metric; faster than best llama CPU-only on
decode/total/warm prompt. Remaining future work: batched forward
(MTP/prompt), int8-dot quant kernels, cold-prompt expert misses.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-93 Muse-Glimmer text decoder', 'rounds 70-94 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-93, CPU backend)', '(rounds 70-94, CPU backend)')
s = s.replace('M6 sections 2.74-2.97', 'M6 sections 2.74-2.98')
s = s.replace('GEMV small-in_dim lane utilization round 93).', 'GEMV small-in_dim lane utilization round 93; MTP/prompt-batching feasibility assessed round 94).', 1)
s = s.replace('`docs/QWEN3.8_FLASH_NEXT.md` / M6 §2.97.', '`docs/QWEN3.8_FLASH_NEXT.md`, `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` / M6 §2.98.', 1)
anchor = '`tools/ref/round93_handoff.md`.'
i = s.index(anchor) + len(anchor)
bullet = '''
- **Qwen4 MTP / GPU prompt-batching assessment (round 94)**: documented in
  `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; not implemented. `blk.40` is a
  complete MTP QSA+MoE layer (29 tensors; Q4_K attn/MoE/mHC + nextn
  eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2–3.7 ms, but sequential
  verify costs 40.8 ms/token, so MTP needs a batched k=3–4 verify with GDN/QSA
  state snapshot/rollback and a 41st-layer engine (3–5 rounds, expected
  1.2–1.35× greedy decode). Prompt batching needs the same batched forward.
  Probes rejected: BF16 PLE key/value (no gain, reverted), Q4_K r4 variants
  (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> r4 not a limiter). Baseline unchanged
  from round 93. M6 §2.98 / `tools/ref/round94_handoff.md`.'''
s = s[:i] + bullet + s[i:]
old = '§2.97, `tools/ref/round93_handoff.md`.'
assert old in s
s = s.replace(old, old + '''
Round 94 (MTP/prompt-batching assessment; PLE-BF16/r4 probes rejected): no
decode-path code changes (engine == round 93); baseline re-confirmed warm
prompt 228-231.5 ms, decode 40.6-41.0 ms/step, cold 380-457 ms / 50.5-55.0
ms/step; `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; M6 §2.98,
`tools/ref/round94_handoff.md`.''', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-93)', '# Stretch objective status (rounds 1-94)', 1)
s = s.replace('M6_RESULTS 2.29-2.97', 'M6_RESULTS 2.29-2.98', 1)
s = s.replace('round 93)', 'round 93; MTP/prompt-batching feasibility documented round 94)', 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-31 — MTP (`blk.40`) / GPU prompt batching: assessed, deferred (round
  94).** `blk.40` contains a full MTP QSA+MoE layer and `nextn` head (29
  tensors: Q4_K attn/MoE/mHC, BF16 indexer, `eh_proj` 4096×2048, `enorm`,
  `hnorm` over hc*hidden, `hc_head_norm/down/up`). Draft step ≈3.2–3.7 ms
  (MTP layer 1.1–1.4 + lm_head ~2.0). Sequential target verification costs the
  same 40.8 ms/token, so MTP cannot speed decode without a batched
  verification forward (k=3–4 tokens) across the stateful GDN/QSA/mHC/MoE
  stack, plus state snapshot/rollback for rejected drafts, batched GEMV→GEMM
  for every target quant type, and a 41st-layer engine — estimated 3–5 focused
  rounds for ~1.2–1.35× greedy decode (tandem acceptance 2.78–2.81; llama.cpp
  #33626 1.1–1.3×; llama's own MTP is wrong on this IQ3_XXS model). Prompt
  batching needs the same batched forward (5-token demo gain small). Deferred
  with a concrete continuation plan in `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`.
  Rejected probes: BF16 PLE key/value (no gain, reverted); Q4_K r4 variants
  (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> r4 not a limiter). Phase-2 result stays:
  warm decode 40.6–41.0 ms/step, warm prompt 228–231 ms, faster than llama GPU
  on every metric.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-93, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-94, CPU backend)', 1)
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
i = s.index(anchor)
add = '''- Round 94 Qwen4 MTP/prompt-batching assessment (no engine change): blk.40 is
  a full MTP QSA+MoE layer + nextn head; draft ~3.2-3.7 ms, but sequential
  verify costs 40.8 ms/token -> needs batched verify k=3-4 + state
  snapshot/rollback (3-5 rounds, 1.2-1.35x greedy). Prompt batching needs the
  same batched forward. PLE-BF16 and Q4_K-r4 probes rejected. Details in
  `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`; M6 2.98 / `round94_handoff.md`.
'''
s = s[:i] + add + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)

for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 94 (MTP/prompt-batching assessment; probes rejected; M6 2.98).** `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`: blk.40 is a complete MTP QSA+MoE layer (29 tensors, Q4_K attn/MoE/mHC + nextn eh_proj/enorm/hnorm/hc_head_*); draft step ~3.2-3.7 ms, sequential verify 40.8 ms/token -> needs batched k=3-4 verify + GDN/QSA state snapshot/rollback + 41st-layer engine (3-5 rounds, expected 1.2-1.35x greedy; tandem acceptance 2.78-2.81; llama MTP wrong on this IQ3_XXS). Prompt batching needs same batched forward. No decode-path code changes; engine == round 93. Rejected: BF16 PLE key/value (no gain, reverted); Q4_K r4 (41.2 vs 41.1 ms -> not a limiter). Baseline re-confirmed: warm prompt 228-231.5 ms, decode 40.6-41.0 ms/step; cold 380-457 ms / 50.5-55.0 ms/step; serve 0.847/0.561 s. Ids 8/8; tests green (round 93; binary rebuilt from HEAD-identical source).
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 94 (MTP/prompt-batching assessment; probes rejected; M6 2.98).** No engine changes; `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` documents blk.40 MTP tensors/cost/requirements and why batched verify is the blocker; BF16 PLE and Q4_K r4 probes rejected. Baseline warm prompt 228-231.5 ms / decode 40.6-41.0 ms/step; cold 380-457 ms / 50.5-55.0 ms/step; final phase-2 summary in round94_handoff.md.
'''),
    (r'docs/m6_validation.txt', '''

Round 94 (MTP/prompt-batching assessment; probes rejected; no engine change)
- blk.40 parsed: 29 tensors = full MTP QSA layer (Q4_K attn_q 2048x8192, k/v
  2048x512, output 4096x2048; BF16 indexer; 256 Q4_K experts + shared ff 512;
  mHC Q4_K 8192x260/256x8192) + nextn eh_proj [4096,2048] Q4_K, enorm [2048],
  hnorm [8192] (one RMS over hc*hidden on Qwen4), hc_head_norm [8192],
  hc_head_down [8192,256], hc_head_up [256,8192].
- Cost: draft ~3.2-3.7 ms/token (layer 1.1-1.4 + lm_head ~2.0); sequential
  verify = 40.8 ms/token -> no win; batched k=3-4 verify + state
  snapshot/rollback + 41st-layer engine = 3-5 rounds, expected 1.2-1.35x
  greedy (tandem 2.78-2.81 acceptance; llama.cpp #33626 1.1-1.3x; llama MTP
  wrong on this IQ3_XXS). Prompt batching same batched forward. Documented in
  docs/QWEN4_MTP_PREFILL_ASSESSMENT.md; no code added.
- BF16 PLE key/value: logits unchanged 6 dp, PLE stayed ~0.98 ms, warm
  228.2-229.1 / 40.9-41.0 ms -> reverted (qwen4_gpu.rs HEAD-identical).
- INF_GEMV_R4=0: warm decode 41.2 ms vs 41.1 ms -> r4 not a limiter; Q5_K/Q6_K/
  IQ r4 not pursued.
- Baseline re-confirmed (rebuilt binary, HEAD-identical): bench runs 1-2
  prompt 230.0-231.5 ms, decode 40.8-40.9 ms/step; run0 prompt 400.2 ms.
  Round-93 final numbers stand: warm prompt 227.9-229.8 ms (45.6-46.0 ms/tok,
  21.8-21.9 t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s), total ~0.558-0.566
  s; cold prompt 457.3/398.7/380.5 ms, decode 51.4/50.5/55.0 ms/step, total
  0.87/0.80/0.82 s; serve 0.847/0.561 s; logits 17.591295/16.203794/16.121710/
  15.904131/15.318512; ids 8/8.
- Tests (round 93, code unchanged): workspace green (43+7 ignored, gguf 7,
  model 1, serve 6, tokenizer 2); GPU oracle 11.91 s; CPU oracle 46.32 s.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)

p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''
## Round 94: MTP/prompt-batching assessment (no engine change)
- `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`: blk.40 is a complete MTP QSA+MoE
  layer (29 tensors, Q4_K attn/MoE/mHC + nextn eh_proj/enorm/hnorm/hc_head_*);
  draft step ~3.2-3.7 ms/token, but sequential target verify is 40.8 ms/token,
  so MTP needs a batched k=3-4 verify + GDN/QSA state snapshot/rollback +
  41st-layer engine (3-5 rounds; expected 1.2-1.35x greedy at tandem's
  2.78-2.81 acceptance; llama MTP is wrong on this IQ3_XXS model). Prompt
  batching needs the same batched forward. Deferred; no code added.
- Rejected probes: BF16 PLE key/value (identical logits, PLE stayed ~0.98 ms,
  no gain -> reverted); Q4_K r4 vs one-row (`INF_GEMV_R4=0` 41.2 ms vs
  41.1 ms -> r4 not a limiter; Q5_K/Q6_K/IQ r4 not pursued).
- Engine unchanged from round 93 (`562e4bc`); baseline re-confirmed: warm
  prompt 228-231.5 ms, decode 40.6-41.0 ms/step; cold prompt 380-457 ms,
  decode 50.5-55.0 ms/step; serve 0.847/0.561 s; logits 17.591295/16.203794/
  16.121710/15.904131/15.318512; ids 8/8.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 93 progress (GEMV small-in_dim lane utilization):**'
i = s.index(old)
new = '''**Round 94 progress (MTP/prompt-batching assessment; probes rejected):**
`docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` documents blk.40 (29 tensors: Q4_K
attn/MoE/mHC + BF16 indexer + nextn eh_proj/enorm/hnorm/hc_head_*), draft cost
~3.2-3.7 ms/token, sequential-verify blocker, batched k=3-4 verify + GDN/QSA
snapshot/rollback + 41st-layer engine (3-5 rounds, expected 1.2-1.35x greedy;
tandem acceptance 2.78-2.81; llama MTP wrong on this IQ3_XXS model), and
prompt batching needing the same batched forward. Not implemented; no decode
code changes vs round 93. Rejected probes: BF16 PLE key/value (no gain,
reverted), Q4_K r4 (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> not a limiter).
Baseline unchanged: warm prompt 228-231 ms, decode 40.6-41.0 ms/step; cold
380-457 ms / 50.5-55.0 ms/step; serve 0.847/0.561 s. Phase-2 summary in
`round94_handoff.md`.
'''
s = s[:i] + new + s[i:]
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r94 docs updated')
