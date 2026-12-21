p=r'docs/QWEN4_BRINGUP_PLAN.md'
s=open(p,encoding='utf-8').read()
old='''(35,560 MiB, 912 tensors, 40 main layers + blk.40 MTP) but cannot generate.
`flow` marks stages 1–3 fast;'''
new='''(35,560 MiB, 912 tensors, 40 main layers + blk.40 MTP) but cannot generate.
**Round 82 progress:** `Qwen4Config` now parses `rope.dimension_count` (64),
`rope.dimension_sections` ([11,11,10,0]) and derives `kpool` (4) from
`compress_ratios`; `mhc_head_mix` CPU reference added/tested (equals
`mhc_mix` with zero inject rows; `output_hc_norm/down/up` 8192/256/8192);
extra-IQ helpers (`iq_extra_ty_code`, `extra_iq_table_bytes`,
`dispatch_gemv_extra`) added for IQ2_XXS/IQ2_XS/IQ1_M; llama server oracle
captured in `docs/QWEN4_ORACLE.md` (ids `[11751,13,561,6511,314,9338,369,
524]`, load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok, blk.40 ignored).
Still no engine/forward; next is `Qwen4Engine` weight loading + per-token
forward.
`flow` marks stages 1–3 fast;'''
assert old in s
s=s.replace(old,new,1)
old='''  `S:\\qwen4\\llama` (b13171) all contain `qwen4exp` symbols. Only local run:
  `tools\\ref\\r69_llama_q4.err` — prompt "The capital of France is", 5 tokens,
  ctx 512, `-ngl 99 -t 8`: load 48.7 s, prompt 4635 ms (1.08 t/s), decode
  2246 ms/token (0.45 t/s), output ` Paris.`; blk.40 MTP ignored. CPU-bound
  on 8 GB VRAM / 35.5 GB model; no ids/logits dump saved. Treat as an output
  smoke oracle only; no trustworthy speed ceiling.'''
new='''  `S:\\qwen4\\llama` (b13171) all contain `qwen4exp` symbols. Local runs:
  - `r69_llama_q4.err` (llama-completion, `-n 2`, ctx 512, `-ngl 99 -t 8`):
    load 48.7 s, prompt 4635 ms/5 (1.08 t/s), decode 2246 ms/token
    (0.45 t/s), output ` Paris.`; blk.40 ignored.
  - Round 82 server (b13413 llama-server, `-c 512 -t 8 -ngl 99 --no-warmup`):
    load 49.3 s, prompt 6277 ms/5 (1255 ms/tok, 0.80 t/s), decode 984 ms/8
    (140.6 ms/tok, 7.11 t/s), output ` Paris. The capital of France is not`,
    ids/logprobs captured in `docs/QWEN4_ORACLE.md` and
    `tools/ref/r82_llama_q4_result.json`. Use this as the baseline.
  Both are CPU-bound on 8 GB VRAM / 35.5 GB model; neither is a ceiling.'''
assert old in s
s=s.replace(old,new,1)
s=s.replace('- No local golden token ids/logits for qwen4exp yet.','- Golden ids/logprobs for one short prompt now exist (`docs/QWEN4_ORACLE.md`).')
s=s.replace('- **Config/plumbing**: parse `rope.dimension_count` (64) and\n   `rope.dimension_sections`; derive kpool=4 from `attention.compress_ratios`;','- **Config/plumbing** (done round 82): parse `rope.dimension_count` (64) and\n   `rope.dimension_sections`; derive kpool=4 from `attention.compress_ratios`;')
open(p,'w',encoding='utf-8',newline='').write(s); print('plan updated')
