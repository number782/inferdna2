import io

# Oracle doc: add CPU result section
p = r'docs/QWEN4_ORACLE.md'
s = open(p, encoding='utf-8').read()
s += '''

## Round 83 CPU forward result (`Qwen4Cpu`, f32 dense weights)
- Prompt ids `[760,6511,314,9338,369]`; generated
  `[11751,13,561,6511,314,9338,369,11751]` vs oracle
  `[11751,13,561,6511,314,9338,369,524]` — **steps 1-7 exact**.
- Step 8 is a top-2 near-tie: our logprobs `11751 -0.980`, `524 -1.109`;
  llama `524 -0.749`, `11751 -1.549`.
- Step 1 top-5: ours `11751 -1.085, 31586 -2.473, 1259 -2.555, 3750 -2.773,
  7201`; llama `11751 -1.107, 31586 -2.356, 1259 -2.593, 3750 -2.863, 7172`.
  Steps 1-7 top-5 agree to ~0.1-0.2 nats (f32 CPU vs llama quantized path).
- `--dump-logits` first-token logits: `11751 17.591288, 31586 16.203773,
  1259 16.121675, 3750 15.904111, 7201 15.318502`.
- CPU timing: 5-token prompt 28.0 s, 8 gen 39.0 s (4.87 s/step), load 2.4 s.
  llama b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; `-t 8`:
  prompt 1255 ms/tok, decode 141 ms/tok. f32 KV llama run: same ids/logprobs.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# Bring-up plan progress
p = r'docs/QWEN4_BRINGUP_PLAN.md'
s = open(p, encoding='utf-8').read()
old = '**Round 82 progress:**'
assert old in s
new = '''**Round 83 progress (CPU forward works):** new `qwen4_cpu.rs` implements a
token-by-token CPU reference forward (dense f32 weights 4,948 MiB; selected
experts dequantized on demand from mmap; full layer graph incl. PLE, mHC,
GDN/QSA state, MoE, head mixer, Q6_K lm_head). CLI `run` handles qwen4exp via
this greedy backend; oracle steps 1-7 exact and step 8 is a top-2 near-tie
(`11751` vs `524`); 4.87 s/decode step (vs llama 141 ms). Next: Vulkan
`Qwen4Engine` for speed + Runner/Session wiring. **Round 82 progress:**'''
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# README
p = r'README.md'
s = open(p, encoding='utf-8').read()
s = s.replace('rounds 70-82 Muse-Glimmer text decoder', 'rounds 70-83 Muse-Glimmer text decoder')
s = s.replace('(rounds 70-82, CPU backend)', '(rounds 70-83, CPU backend)')
s = s.replace('See M6 sections 2.74-2.86 and', 'See M6 sections 2.74-2.87 and')
old = '''  `docs/QWEN4_BRINGUP_PLAN.md`. Tests engine 43 + 5 ignored.
  - `SetProcessInformation'''
# do a safer anchor
old = '''  `docs/QWEN4_ORACLE.md`. Still no Qwen4 forward engine; plan in
  `docs/QWEN4_BRINGUP_PLAN.md`. Tests engine 43 + 5 ignored.'''
assert old in s
new = '''  `docs/QWEN4_ORACLE.md`. Still no Qwen4 forward engine; plan in
  `docs/QWEN4_BRINGUP_PLAN.md`. Tests engine 43 + 5 ignored.
- **Qwen4-35B-A3B CPU forward works (round 83)**: new `qwen4_cpu.rs`
  (`Qwen4Cpu`) runs the full token graph on CPU (dense f32 weights 4,948 MiB;
  selected experts dequantized on demand; PLE/mHC/GDN/QSA/MoE/head mixer/
  Q6_K lm_head) and CLI `run` dispatches qwen4exp to it (greedy). Against the
  llama b13413 oracle `The capital of France is`: prompt ids
  `[760,6511,314,9338,369]` -> generated
  `[11751,13,561,6511,314,9338,369,11751]`; **steps 1-7 exact**, step 8
  top-2 near-tie (`11751` -0.980 / `524` -1.109 vs llama `524` -0.749 /
  `11751` -1.549). Timing: 28.0 s prompt (5 tok) + 39.0 s gen (4.87 s/step),
  load 2.4 s; llama `-t 16` prompt 391 ms/tok, decode 141 ms/tok. Working
  but ~13x/35x slower than llama → Vulkan Qwen4Engine + Runner/Session next.
  Oracle test ignored passes (75.3 s); tests engine 43 + 6 ignored, model 1;
  M6 §2.87 / `tools/ref/round83_handoff.md`.'''
s = s.replace(old, new, 1)
old = '''Round 82 (Qwen4 prep): config rope/kpool + head-mixer ref + extra-IQ dispatch
helpers + llama oracle (`docs/QWEN4_ORACLE.md`); tests engine **43** + 5
ignored, model 1; M6 §2.86, `tools/ref/round82_handoff.md`.'''
new = '''Round 82 (Qwen4 prep): config rope/kpool + head-mixer ref + extra-IQ dispatch
helpers + llama oracle (`docs/QWEN4_ORACLE.md`); tests engine **43** + 5
ignored, model 1; M6 §2.86, `tools/ref/round82_handoff.md`.
Round 83 (Qwen4 CPU forward): `qwen4_cpu.rs` + CLI `run` path; 7/8 oracle ids
exact, 8th near-tie; 4.87 s/step; tests engine **43 + 6 ignored**; M6 §2.87,
`tools/ref/round83_handoff.md`.'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# STRETCH
p = r'docs/STRETCH_STATUS.md'
s = open(p, encoding='utf-8').read()
s = s.replace('# Stretch objective status (rounds 1-82)', '# Stretch objective status (rounds 1-83)', 1)
s = s.replace('M6_RESULTS 2.29-2.86', 'M6_RESULTS 2.29-2.87', 1)
old = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **no forward engine**; round 82 prep: rope/kpool config, head-mixer ref, extra-IQ dispatch helpers | b13413 server (round 82): load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok (7.11 t/s); ids `[11751,13,561,6511,314,9338,369,524]` (`docs/QWEN4_ORACLE.md`) | **not working yet; parity oracle captured** |'
assert old in s
new = '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **CPU forward works (round 83)**: `Qwen4Cpu` + CLI `run` greedy; prompt 28.0 s/5 tok, gen 4.87 s/step; ids 7/8 exact, 8th top-2 near-tie | b13413 `-t 16`: prompt 391 ms/tok, decode 141 ms/tok; 8th oracle id 524; `docs/QWEN4_ORACLE.md` | **working but ~13x/35x slower; Vulkan engine next** |'
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# ARCHITECTURE
p = r'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
s += '''
- **ADR-20 — Qwen4 first working forward: `Qwen4Cpu` reference + CLI run
  (round 83).** `qwen4_cpu.rs` wires the validated CPU refs into a complete
  token-by-token qwen4exp graph: dense tensors dequantized to f32 once
  (4,948 MiB, 2.4 s), routed experts dequantized per selected expert from the
  mmap (all 13 formats via `dequantize_row`), state per layer (`GdnState`,
  QSA K/V history + `QsaKeyPool`, PLE conv history, token history for n-gram
  rows). Layer order follows tandem: embed -> hc identical residual copies ->
  layer 0..39: PLE at layer 1 -> mHC attn read -> GDN or QSA -> mHC combine ->
  mHC ffn read -> routed top-8 MoE + shared expert -> combine; head mixer ->
  Q6_K `output.weight`. `qsa_attention_step_hist` returns post-norm/RoPE K
  and raw V for the history (old wrapper unchanged). CLI `cmd_run` branches
  on `qwen4exp` before `Session::open` and generates greedily (temp>0
  rejected; `--dump-logits`, stop ids, prompt ids supported). Oracle result:
  steps 1-7 exact `[11751,13,561,6511,314,9338,369]`, step 8 near-tie
  (`11751` -0.980 / `524` -1.109 vs llama `524` -0.749 / `11751` -1.549);
  timing 28.0 s/5-token prompt + 4.87 s/step (CPU f32 scalar), vs llama
  b13413 `-t 16` 391 ms/tok prompt / 141 ms/tok decode (f32-KV run gives
  identical oracle ids). So Qwen4 now runs but is not yet fast; the Vulkan
  `Qwen4Engine` (GPU GEMV/GDN/mHC/PLE, host QSA/router, grouped MoE) and
  Runner/Session wiring are next. Ignored oracle test passes; tests engine
  43 + 6 ignored, model 1, workspace green.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# ENGINE_FLOW
p = r'docs/ENGINE_FLOW.md'
s = open(p, encoding='utf-8').read()
s = s.replace('## 4b. Example: muse-glimmer (rounds 70-82, CPU backend)', '## 4b. Example: muse-glimmer (rounds 70-83, CPU backend)', 1)
old = '''  -> Gemini-like fast path?'''
# add before the flow split marker
anchor = "   - The flow's fast/missing split records the reusable capability pattern and"
assert anchor in s
add = '''- Round 83 Qwen4 CPU forward: `qwen4_cpu.rs` (`Qwen4Cpu`) runs the complete
  token graph (embed, PLE, mHC, GDN/QSA state, MoE, head mixer, Q6_K head);
  CLI `run` dispatches qwen4exp to it (greedy). Oracle: 7/8 ids exact, 8th
  top-2 near-tie (`11751` vs `524`); CPU 4.87 s/step vs llama 141 ms/tok
  (`-t 16`); next Vulkan `Qwen4Engine` + Runner/Session. M6 2.87 /
  `round83_handoff.md`; tests engine 43 + 6 ignored.
'''
s = s.replace(anchor, add + anchor, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# REQUIREMENTS / PLAN / validation
for path, txt in [
    (r'docs/REQUIREMENTS.md', '''

**Round 83 (Qwen4 CPU forward + CLI; M6 2.87).** New `qwen4_cpu.rs` (`Qwen4Cpu`) implements the full token graph on CPU (dense f32 4,948 MiB; selected experts on-demand; PLE/mHC/GDN/QSA/MoE/head/lm_head); CLI `run` dispatches qwen4exp greedily. Oracle: prompt ids `[760,6511,314,9338,369]` -> 7/8 generated ids exact `[11751,13,561,6511,314,9338,369]`, 8th top-2 near-tie (`11751` vs llama `524`, logprobs within ~0.1-0.2 on steps 1-7); CPU 4.87 s/step vs llama 141 ms/tok (`-t 16`); working, not yet faster. Tests engine 43 + 6 ignored, model 1.
'''),
    (r'docs/IMPLEMENTATION_PLAN.md', '''

**Round 83 (Qwen4 CPU forward + CLI; M6 2.87).** `Qwen4Cpu` full token graph + CLI `run` greedy; oracle 7/8 exact + step8 near-tie; 4.87 s/step; next Vulkan Qwen4Engine + Runner/Session. Tests engine 43+6 ignored.
'''),
    (r'docs/m6_validation.txt', '''

Round 83 (Qwen4 CPU forward + CLI, oracle-checked)
- New qwen4_cpu.rs: dense f32 4948 MiB (load 2.4s); on-demand selected-expert
  dequant (all 13 formats); full graph (embed/PLE@1/mHC/GDN/QSA/MoE/head/Q6_K).
- Oracle prompt [760,6511,314,9338,369] -> got [11751,13,561,6511,314,9338,
  369,11751] vs llama [...,524]; steps 1-7 exact; step8 top2 near-tie
  (ours 11751 -0.980, 524 -1.109; llama 524 -0.749, 11751 -1.549).
- CLI: 5-token prompt 28.0 s + 8 gen 39.0 s (4.87 s/step), wall 70.3 s;
  --dump-logits first top5 logits 11751 17.591, 31586 16.204, 1259 16.122,
  3750 15.904, 7201 15.319.
- llama ref: -t 8 prompt 6277 ms/5 (1255 ms/tok), decode 984 ms/8 (141 ms/tok);
  -t 16 prompt 1956.5 ms/5 (391 ms/tok), decode 989.4 ms/8 (141 ms/tok);
  f32 KV same ids/logprobs. Not faster than llama yet.
- Tests: workspace exit 0; engine 43 + 6 ignored (ignored oracle test passes
  in 75.3 s), gguf 7, model 1, serve 6, tokenizer 2 (r83_workspace_tests.txt);
  CLI r83_cli_qwen4_oracle.txt.
''')]:
    open(path, 'a', encoding='utf-8', newline='').write(txt)
print('docs updated')
