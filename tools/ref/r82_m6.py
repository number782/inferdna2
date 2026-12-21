p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 81 done:'
assert old in s
new = ('Status: **round 82 done: Qwen4 bring-up foundations (config rope/kpool, head mixer ref, '
       'extra-IQ dispatch helpers, llama reference oracle); still no Qwen4 forward engine. '
       '`Qwen4Config` parses `rope.dimension_count` 64, `rope.dimension_sections` [11,11,10,0] and derives '
       '`kpool` 4; `mhc_head_mix` CPU ref added/tested; `iq_extra_ty_code`/`extra_iq_table_bytes`/'
       '`dispatch_gemv_extra` added for IQ2_XXS/IQ2_XS/IQ1_M; llama b13413 server reference captured '
       '(`The capital of France is` -> `[11751,13,561,6511,314,9338,369,524]`, logprobs; load 49.3 s, '
       'prompt 1255 ms/tok, decode 140.6 ms/tok; blk.40 ignored) in `docs/QWEN4_ORACLE.md`. '
       'Tests engine 43 + 5 ignored, model 1. round 81 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 82: Qwen4 bring-up foundations. `Qwen4Config` gained `rope_dim` (64),
  `rope_sections` ([11,11,10,0]) and `kpool` (4, derived from
  `attention.compress_ratios`); model metadata test extended. `mhc_head_mix`
  CPU reference added (`output_hc_norm` 8192 / `output_hc_down` [256,8192] /
  `output_hc_up` [8192,256], no inject, 1/hc scale, mean over streams) and
  tested equal to `mhc_mix` with zero injected rows. Extra-IQ dispatch
  foundations: `iq_extra_ty_code` (IQ2_XXS 0, IQ2_XS 1, IQ1_M 2),
  `extra_iq_table_bytes` (5666 u32 = 22,664 B), `dispatch_gemv_extra` (W/X/O/T
  set) plus size/code test. Qwen4 llama reference captured: b13413
  llama-server `-c 512 -t 8 -ngl 99 --no-warmup`; load 49.3 s; prompt
  6277 ms/5 (1255 ms/tok, 0.80 t/s); eval 984 ms/8 (140.6 ms/tok, 7.11 t/s);
  output ` Paris. The capital of France is not`; ids
  `[11751,13,561,6511,314,9338,369,524]`, per-token logprobs in
  `docs/QWEN4_ORACLE.md`; blk.40 MTP ignored. No forward engine yet; next is
  Qwen4Engine weight loading + per-token forward. Tests: engine 43 passed +
  5 ignored (new `mhc_head_mix_matches_mix_without_inject`,
  `extra_iq_dispatch_table_size_and_codes`), model 1; workspace exit 0.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.86 Round 82: Qwen4 bring-up foundations (config, head mixer ref, extra-IQ dispatch, oracle)

No forward engine yet; this round removed four small blockers and captured a
parity oracle. See `docs/QWEN4_BRINGUP_PLAN.md` for the 4-7 round plan.

- **Config**: `Qwen4Config` now carries `rope_dim=64`, `rope_sections=
  [11,11,10,0]`, `kpool=4` (first `attention.compress_ratios` > 1). Fixture
  and assertions in `inferdna2-model` updated; metadata parse test passes.
- **Head mixer**: `mhc_head_mix` implements tandem `build_hc_mix` at the head
  (`output_hc_norm` folded gamma, down [256,8192], up [8192,256], no inject,
  1/hc scale on lo, SiLU, sigmoid gate, mean over 4 streams). Tested equal to
  `mhc_mix` with zero inject rows. (GPU path can reuse mhc_norm/gemv_bf16/
  mhc_lo/mhc_mixed.)
- **Extra-IQ**: `iq_extra_ty_code` + `extra_iq_table_bytes` + `dispatch_gemv_extra`
  wrap the already-tested `gemv_iq_extra` for IQ2_XXS/IQ2_XS/IQ1_M so
  `Qwen4Engine` can bind the 22,664-byte packed table; test checks codes and
  table length.
- **Oracle** (`docs/QWEN4_ORACLE.md`): b13413 llama-server (8 CPU threads,
  `-c 512`, `-ngl 99`, no MTP) loads Qwen4 in 49.3 s; prompt "The capital of
  France is" (5 tokens) 6277 ms = 1255 ms/tok; 8-gen 984 ms = 140.6 ms/tok
  (7.11 t/s); output ` Paris. The capital of France is not`; ids
  `[11751,13,561,6511,314,9338,369,524]`; first-token logprob -1.1066, and
  top-5 lists in `tools/ref/r82_llama_q4_result.json`. This is the parity gate
  for the engine (exact ids; optional logprob tolerance).
- **Tests**: engine 43 + 5 ignored, gguf 7, model 1, serve 6, tokenizer 2;
  workspace green (`r82_workspace_tests.txt`).
- **Next round**: `Qwen4Engine` skeleton (`GgufSet` open, resident weight
  map/upload, expert arena/cache, embed + PLE + mHC/head wiring) toward the
  first token; then GDN/QSA/MoE and oracle parity.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('m6 updated')
