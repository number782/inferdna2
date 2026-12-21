# ARCHITECTURE
p=r'docs/ARCHITECTURE.md'
s=open(p,encoding='utf-8').read()
anchor='''  identity; no personal identifiers found in the staged tree).'''
assert anchor in s
add='''
- **ADR-19 — Qwen4 bring-up foundations: config, head mixer, extra-IQ
  dispatch, oracle (round 82).** Qwen4 is still unwired, but four blockers
  are removed. (1) `Qwen4Config` now carries `rope_dim` (64),
  `rope_sections` ([11,11,10,0]) and `kpool` (4, first
  `attention.compress_ratios` > 1); fixture/assertions updated. (2)
  `mhc_head_mix` CPU reference matches tandem's head `build_hc_mix`:
  `output_hc_norm` 8192 gamma, `output_hc_down` [256,8192],
  `output_hc_up` [8192,256], no inject rows, 1/hc lo scale, SiLU, sigmoid
  gate, mean over 4 streams; test equals `mhc_mix` with zero inject rows.
  (3) Extra-IQ dispatch helpers: `iq_extra_ty_code` (IQ2_XXS 0, IQ2_XS 1,
  IQ1_M 2), `extra_iq_table_bytes` (5,666 u32 = 22,664 B, packed
  KSIGNS/KMASK/IQ2XXS/IQ2XS/IQ1S), `dispatch_gemv_extra` (W/X/O/T set).
  (4) Reference oracle in `docs/QWEN4_ORACLE.md`: b13413 llama-server
  `-c 512 -t 8 -ngl 99 --no-warmup` loads in 49.3 s, prompt
  "The capital of France is" 6277 ms/5 tokens (1255 ms/tok), 8-gen 984 ms
  (140.6 ms/tok), output ` Paris. The capital of France is not`, ids
  `[11751,13,561,6511,314,9338,369,524]`, first-token logprob -1.1066,
  blk.40 ignored. Tests engine 43 + 5 ignored, model 1. Next:
  `Qwen4Engine` weight loading + first token.
'''
s=s.replace(anchor,anchor+add,1)
open(p,'w',encoding='utf-8',newline='').write(s)

# ENGINE_FLOW
p=r'docs/ENGINE_FLOW.md'
s=open(p,encoding='utf-8').read()
anchor='''   - The flow's fast/missing split records the reusable capability pattern and'''
assert anchor in s
add='''- Round 82 Qwen4 foundations: `Qwen4Config` rope_dim 64 / rope_sections
  [11,11,10,0] / kpool 4; `mhc_head_mix` CPU ref (= mhc_mix without inject);
  extra-IQ dispatch helpers (`iq_extra_ty_code`/`extra_iq_table_bytes`/
  `dispatch_gemv_extra`); llama b13413 oracle `docs/QWEN4_ORACLE.md`
  (`[11751,13,561,6511,314,9338,369,524]`, load 49.3 s, prompt 1255 ms/tok,
  decode 140.6 ms/tok). Still no Qwen4 forward engine; tests engine 43 + 5
  ignored; M6 2.86 / `round82_handoff.md`.
'''
s=s.replace(anchor,add+anchor,1)
s=s.replace('## 4b. Example: muse-glimmer (rounds 70-81, CPU backend)','## 4b. Example: muse-glimmer (rounds 70-82, CPU backend)',1)
open(p,'w',encoding='utf-8',newline='').write(s)

enc='utf-8'
for path,txt in [
 (r'docs/REQUIREMENTS.md','''

**Round 82 (Qwen4 bring-up foundations; M6 2.86).** `Qwen4Config` parses `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0], derives `kpool` 4; `mhc_head_mix` CPU ref added/tested; extra-IQ helpers (`iq_extra_ty_code`, `extra_iq_table_bytes`, `dispatch_gemv_extra`) for IQ2_XXS/IQ2_XS/IQ1_M; llama b13413 server oracle captured in `docs/QWEN4_ORACLE.md` (ids `[11751,13,561,6511,314,9338,369,524]`, load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok). Still no Qwen4 forward engine. Tests engine 43 + 5 ignored, model 1; workspace green.
'''),
 (r'docs/IMPLEMENTATION_PLAN.md','''

**Round 82 (Qwen4 prep; M6 2.86).** Config rope/kpool, head-mixer ref, extra-IQ dispatch helpers, llama oracle (`docs/QWEN4_ORACLE.md`); no forward engine yet; next `Qwen4Engine` loading/forward. Tests engine 43+5 ignored.
'''),
 (r'docs/m6_validation.txt','''

Round 82 (Qwen4 foundations: config, head mixer, extra-IQ dispatch, oracle)
- Qwen4Config: rope_dim=64, rope_sections=[11,11,10,0], kpool=4 (first compress
  ratio>1); model metadata test updated/passes.
- mhc_head_mix: equals mhc_mix with zero inject rows (test passes); output_hc
  shapes 8192 / [256,8192] / [8192,256].
- extra_iq_ty_code (IQ2_XXS=0, IQ2_XS=1, IQ1_M=2), extra_iq_table_bytes len
  5666*4=22664, dispatch_gemv_extra (W/X/O/T set); size/code test passes.
- Oracle (b13413 llama-server -c 512 -t 8 -ngl 99 --no-warmup, Qwen4 shard1):
  ready 49.3 s; prompt 6277.23 ms/5 (1255.45 ms/tok, 0.80 t/s); eval 984.22
  ms/8 (140.60 ms/tok, 7.11 t/s); text ' Paris. The capital of France is not';
  ids [11751,13,561,6511,314,9338,369,524]; logprobs [-1.1066,-0.5572,-1.5937,
  -0.1376,-0.0193,-1.3365,-0.0361,-0.7493]; blk.40 tensors ignored. Saved
  tools/ref/r82_llama_q4_result.json + docs/QWEN4_ORACLE.md.
- Tests: workspace exit 0; engine 43 passed + 5 ignored, gguf 7, model 1,
  serve 6, tokenizer 2 (r82_workspace_tests.txt).
''')]:
    open(path,'a',encoding=enc,newline='').write(txt)
print('arch/flow/plan/validation updated')
