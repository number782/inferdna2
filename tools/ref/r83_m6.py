p = r'docs/M6_RESULTS.md'
s = open(p, encoding='utf-8').read()
old = 'Status: **round 82 done:'
assert old in s
new = ('Status: **round 83 done: Qwen4 CPU forward works end-to-end.** '
       '`Qwen4Cpu` (new `qwen4_cpu.rs`): dense weights dequantized to f32 (4,948 MiB, 2.4 s), '
       'selected MoE experts dequantized on demand from the mmap, full layer graph '
       '(embed -> PLE@layer1 -> mHC-attn -> GDN/QSA -> combine -> mHC-ffn -> MoE -> combine -> '
       'head mixer -> lm_head Q6_K). llama oracle `The capital of France is`: prompt ids '
       '[760,6511,314,9338,369]; generated first 7 ids exact '
       '`[11751,13,561,6511,314,9338,369]`; 8th is a near-tie (`11751` -0.980 / `524` -1.109 '
       'ours vs llama `524` -0.749 / `11751` -1.549); top-5 logprobs on steps 1-7 within ~0.1-0.2. '
       'CLI `run` handles qwen4exp via the CPU backend (greedy only): p2-short 5-token prompt '
       '28.0 s + 8 gen 39.0 s (4.87 s/step), 70.3 s wall; `--dump-logits` top5 first token '
       '`11751 17.591 / 31586 16.204 / 1259 16.122 / 3750 15.904 / 7201 15.319`. '
       'Ignored oracle test passes (75.3 s). Not yet faster than llama (llama b13413 `-t 16` '
       'prompt 391 ms/tok, decode 141 ms/tok; `-t 8` prompt 1255 ms/tok, decode 141 ms/tok); '
       'GPU Qwen4Engine + Runner/Session wiring next. Tests engine 43 + 6 ignored, model 1. '
       'round 82 done:')
s = s.replace(old, new, 1)
old2 = '### 2.74 Round 70: Muse-Glimmer-1.5-30B text decoder (CPU backend)'
assert old2 in s
log = '''- Round 83: Qwen4 CPU forward + CLI bring-up. New `crates/inferdna2-engine/
  src/qwen4_cpu.rs` (~700 lines): `Qwen4Cpu` loads the 2-shard GGUF via
  `GgufSet`, dequantizes dense weights to f32 (4,948 MiB in 2.4 s), keeps
  expert tensors mmap-backed and dequantizes only selected experts per token
  (all 13 quant formats via `dequantize_row`), and steps one token through
  embed -> PLE (layer 1) -> mHC attn mix -> GDN (30 layers) or QSA (10
  layers, `qsa_attention_step_hist` now returns post-norm/RoPE K + raw V for
  history) -> combine -> mHC ffn mix -> MoE (router top-8 + shared) ->
  combine -> `mhc_head_mix` -> `output.weight` Q6_K logits. CLI `run` branches
  on `qwen4exp` before `Session::open` and runs greedy via `Qwen4Cpu`
  (temperature > 0 rejected; stop ids / `--dump-logits` / `--token-ids`
  supported). Oracle: prompt `The capital of France is` ids
  `[760,6511,314,9338,369]` -> got `[11751,13,561,6511,314,9338,369,11751]`
  vs llama `[11751,13,561,6511,314,9338,369,524]`; first 7 exact; step 8
  top-2 near-tie (ours 11751 -0.980, 524 -1.109; llama 524 -0.749, 11751
  -1.549). First-token top5: ours 11751/31586/1259/3750/7201 vs llama
  11751/31586/1259/3750/7172. Timing: 5-token prompt 28.0 s, 8 gen 39.0 s
  (4.87 s/step), load 2.4 s; CLI wall 70.3 s. llama b13413 `-t 16`:
  prompt 1956.5 ms/5 (391 ms/tok), decode 989.4 ms/8 (141 ms/tok); `-t 8`:
  prompt 6277 ms/5 (1255 ms/tok), decode 984 ms/8; f32 KV run gives identical
  ids/logprobs. Not faster than llama yet (CPU f32 reference; GPU engine is
  the speed path). Ignored test `qwen4_cpu_oracle_matches_llama` passes with
  steps 1..7 exact + step8 top-2 acceptance (75.3 s). Tests: engine 43 + 6
  ignored (new ignored oracle test), gguf 7, model 1, serve 6, tokenizer 2;
  workspace exit 0.

'''
s = s.replace(old2, log + old2, 1)
old3 = '## 3. Results (same measurement window; GW2 sharing the GPU)'
assert old3 in s
sec = '''### 2.87 Round 83: Qwen4-35B-A3B CPU forward works end-to-end (greedy, oracle-checked)

**What landed.** `crates/inferdna2-engine/src/qwen4_cpu.rs` implements a
complete token-by-token CPU reference forward for qwen4exp, built from the
validated math refs and GGUF weights:

- **Weights**: dense tensors dequantized once to f32 via `dequantize_row`
  (4,948 MiB in 2.4 s: mHC read/combine, attention/GDN/QSA/indexer, shared
  expert + router, PLE, head mixer, Q6_K output head); routed expert tensors
  stay mmap-backed and only the 8 selected experts per layer/token are
  dequantized from the raw tensor slice. All 13 quant types in the file are
  supported by the CPU reference.
- **Forward**: `embed` (BF16 row) -> `hc` identical residual streams ->
  layer 0..39: (layer 1 only) PLE n-gram gather + `ple_layer`; `mhc_mix`
  (attn) -> `gdn_step` (30 layers) or `qsa_attention_step_hist` (10 layers,
  which now also returns post-norm/RoPE K and raw V so `Qwen4Cpu` maintains
  per-layer K/V history and `QsaKeyPool`) -> `mhc_combine`; `mhc_mix`
  (ffn) -> routed MoE top-8 + shared expert (sigmoid gate) -> `mhc_combine`;
  then `mhc_head_mix` -> Q6_K `output.weight` logits.
- **CLI**: `inferdna2 run <qwen4-shard1> --prompt ... --raw --max-new N
  --temp 0 --token-ids [--dump-logits]` dispatches to `Qwen4Cpu` before
  `Session::open` (greedy only; non-zero temperature rejected; `--stop-id`/
  `--stop`, `--dump-logits`, `--prompt-ids`/`--ids-file` supported). Runner/
  Session wiring for serve/chat is still pending with the future GPU engine.

**Oracle check** (`docs/QWEN4_ORACLE.md`; llama b13413):
- Prompt `The capital of France is` ids `[760,6511,314,9338,369]`.
- Got `[11751,13,561,6511,314,9338,369,11751]`; llama
  `[11751,13,561,6511,314,9338,369,524]`.
- Steps 1-7 exact; 8th is a top-2 near-tie: our logprobs `11751 -0.980`,
  `524 -1.109`; llama `524 -0.749`, `11751 -1.549`. Top-5 on steps 1-7 are
  within ~0.1-0.2 nats of llama (e.g. step 1: 11751 -1.085 vs -1.107,
  31586 -2.473 vs -2.356, 1259 -2.555 vs -2.593, 3750 -2.773 vs -2.863;
  step 7: 369 -0.035 vs -0.036). This is consistent with f32 CPU weights/
  activations vs llama's quantized kernels, not a wiring error (no divergence
  before the near-tie; all layers/state types exercised). The ignored test
  `qwen4_cpu_oracle_matches_llama` asserts steps 1..7 exact and step 8 in the
  top-2 pair.
- `--dump-logits` after the prompt: `11751 17.591288`, `31586 16.203773`,
  `1259 16.121675`, `3750 15.904111`, `7201 15.318502` (token strings show
  `ĠParis` etc., as expected for the raw tokenizer).

**Timing (CPU reference, single-thread scalar matvecs).** 5-token prompt
28.0 s (0.18 t/s), 8 tokens 39.0 s (**4.87 s/step**), load 2.4 s; CLI wall
70.3 s. llama b13413 same model: `-t 16` prompt 1956.5 ms/5 (**391 ms/tok**),
decode 989.4 ms/8 (**141 ms/tok**); `-t 8` prompt 6277 ms/5 (1255 ms/tok),
decode 984 ms/8; f32-KV run gives identical ids/logprobs. So Qwen4 is now
**working** but ~13× slower per prompt token and ~35× slower per decode step
than llama. Speed requires the Vulkan engine (use existing GEMVs/GDN/mHC/PLE
shaders, host QSA/router, grouped MoE); this CPU path stays as reference/oracle.

**Tests.** engine **43 + 6 ignored** (new ignored `qwen4_cpu_oracle_matches_llama`),
gguf 7, model 1, serve 6, tokenizer 2; workspace exit 0; oracle test 75.3 s;
no leftover processes.

**Next round.** Either (a) port the CPU graph to Vulkan in `Qwen4Engine`
(projections/GDN/mHC/PLE GPU; QSA host first; MoE generic/extra-IQ GEMV) and
wire Runner/Session/CLI; or (b) first cut CPU per-step cost (parallel matvec,
expert cache) if it helps parity debugging. Target: Qwen4 decode < 141 ms/tok
and prompt < 391 ms/tok (llama `-t 16`).

## 3. Results (same measurement window; GW2 sharing the GPU)'''
s = s.replace(old3, sec, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('m6 updated')
