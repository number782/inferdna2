def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('docs/MODELS/qwen4.md', [
    ('- **Snapshots with the real template (round 114, serve, ctx 4096, q8):** chat prompt `"The capital of France is"` is 28 tokens. Request 1: **1548 ms**, `cached_tokens=0`; request 2 identical: **297 ms**, `cached_tokens=28`, prompt 0 ms, same `"The capital of France is **Paris**."`; server log `[snap] prefill save pos=28 43.9 ms`, `end save pos=35 40.5 ms`, `restore pos=28 16.4 ms`. The round-111 multi-turn numbers (13/40, 64/90) were not re-run after the template switch; positions shift by the same prefix budget, but the LCP/assistant-header boundary logic is unchanged.',
     '- **Snapshots with the real template (round 114, serve, ctx 4096, q8):** chat prompt `"The capital of France is"` is 28 tokens. Identical prompt: req1 **1548 ms**, `cached_tokens=0` → req2 **297 ms**, `cached_tokens=28`, prompt 0 ms, same `"The capital of France is **Paris**."`; log `prefill save pos=28 43.9 ms`, `end save pos=35 40.5 ms`, `restore pos=28 16.4 ms`. Multi-turn: turn 1 `"The capital of France is"` → turn 2 adding `"The capital of Germany is"`: prompt 53 tokens, restore pos=35 (turn-1 `end save`), **`cached_tokens=35/53`**, **971 ms** vs fresh full turn-2 **2430 ms**, both `"The capital of Germany is **Berlin**."` (restore 15.5 ms; saves 37.5/36.2 ms). The round-111 long-prefix `64/90` reuse was not re-run with the real template (round-111 numbers above used the ChatML fallback).'),
])

rw('docs/STATUS.md', [
    ('- **Qwen4 prefix reuse:** restored state + suffix gives content identical to a\n  fresh full replay in serve tests (identical prompt, 13/40 turn, 64/90\n  long-prefix turn with the round-111 ChatML-fallback prompt; round 114 with\n  the real 28-token template: identical prompt cached 28/28, 1548 → 297 ms,\n  same `"The capital of France is **Paris**."`).',
     '- **Qwen4 prefix reuse:** restored state + suffix gives content identical to a\n  fresh full replay in serve tests. Round 111 (ChatML-fallback prompt):\n  identical prompt 17/17 cached (315 vs 1199 ms), turn-2 13/40 (~1.26 s vs\n  fresh 2057 ms), long-prefix 64/90 (1060 vs 3400 ms). Round 114 (real 28-token\n  template): identical prompt cached 28/28 (1548 → 297 ms); turn-2\n  `cached_tokens=35/53` (971 ms vs fresh 2430 ms), both\n  `"The capital of Germany is **Berlin**."`.'),
    ('- **114:** `flow` registry updated for Qwen4/Qwen35-MoE/femto (Qwen4: engine/QSA/GDN/MoE/snapshots fast; gaps grouped+batched prefill, MTP; Qwen35-MoE grouped fast; femto features + CPU-ref generics + phase-2 gaps); Qwen4 real GGUF chat template now renders via a generic `.get` rewrite (`tok --chat` 28 tokens; `--think` sets effort high), validated end-to-end: `run` chat output `"The capital of France is **Paris**."`, serve 1548 → 297 ms with `cached_tokens=28`, snapshots 44 ms save / 16 ms restore; tokenizer regression tests for `reasoning_effort` injection and map-get rewrite. Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.',
     '- **114:** `flow` registry updated for Qwen4/Qwen35-MoE/femto (Qwen4: engine/QSA/GDN/MoE/snapshots fast; gaps grouped+batched prefill, MTP; Qwen35-MoE grouped fast; femto features + CPU-ref generics + phase-2 gaps); Qwen4 real GGUF chat template now renders via a generic `.get` rewrite (`tok --chat` 28 tokens; `--think` sets effort high), validated end-to-end: `run` chat output `"The capital of France is **Paris**."`; serve identical prompt 1548 → 297 ms (`cached_tokens=28`), turn-2 `cached_tokens=35/53` (971 ms vs fresh 2430 ms, same `"Berlin"` answer), snapshots 44/41 ms save, 16 ms restore; tokenizer regression tests for `reasoning_effort` injection and map-get rewrite (round 114 also fixed `flow qwen35` GDN Q8_0 card and added multi-turn real-template validation). Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.'),
])

rw('docs/OPERATIONS.md', [
    ('  Qwen4 chat prompts use the real GGUF template (round 114: 28 tokens for\n  `"The capital of France is"`, system line `Reasoning effort is set to off.`;\n  `--think` sets effort high). Serve test: req1 1548 ms (`cached_tokens=0`),\n  identical req2 297 ms (`cached_tokens=28`, prompt 0 ms); prefill/end snapshot\n  save ≈ 44/41 ms, restore ≈ 16 ms. Round-111 multi-turn numbers (13/40,\n  64/90) were measured with the built-in ChatML fallback prompt.',
     '  Qwen4 chat prompts use the real GGUF template (round 114: 28 tokens for\n  `"The capital of France is"`, system line `Reasoning effort is set to off.`;\n  `--think` sets effort high). Serve tests: req1 1548 ms (`cached_tokens=0`),\n  identical req2 297 ms (`cached_tokens=28`, prompt 0 ms); multi-turn turn 2\n  (53-token prompt) restores pos=35 → `cached_tokens=35/53`, 971 ms vs fresh\n  2430 ms, same `"The capital of Germany is **Berlin**."`; prefill/end snapshot\n  save ≈ 38–44 ms, restore ≈ 16 ms. Round-111 multi-turn numbers (13/40,\n  64/90) were measured with the built-in ChatML fallback prompt; long-prefix\n  64/90 was not re-run with the real template.'),
    ('identical prompt, `cached_tokens=28`); round-111 fallback-prompt equivalents:\n17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached ≈ 1.06 s vs\n3.40 s fresh. First Muse request after a cold boot can be dominated by\nmmap/disk reads (~9.6 s prompt).',
     'identical prompt, `cached_tokens=28`); multi-turn turn-2 (53 tokens) 971 ms\nwith `cached_tokens=35/53` vs 2430 ms fresh. Round-111 fallback-prompt\nequivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached\n≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can be\ndominated by mmap/disk reads (~9.6 s prompt).'),
])

rw('tools/ref/round114_handoff.md', [
    ('- **Not re-run:** round-111 multi-turn turn-2 (`cached_tokens=13/40`) and\n  long-prefix (`64/90`) reuse with the real 28-token prompt; those used the\n  ChatML fallback prompt. Positions shift; snapshot/LCP logic unchanged.',
     '- Multi-turn with the real template: turn 1 `"The capital of France is"`\n  (28-token prompt, 8 gen `The capital of France is **Paris**.`) → turn 2\n  adding `"The capital of Germany is"` (53-token prompt): restore pos=35\n  (turn-1 `end save`), `cached_tokens=35/53`, **971 ms** vs fresh full turn-2\n  **2430 ms**; both `"The capital of Germany is **Berlin**."`; restore 15.5 ms,\n  saves 37.5/36.2 ms. (Round-111 fallback-prompt turn-2 was 13/40, 1264 vs\n  2057 ms.)\n- **Not re-run:** round-111 long-prefix `64/90` reuse with the real 28-token\n  prompt; it used the ChatML fallback prompt. Long-prefix positions shift by\n  the same prefix budget; snapshot/LCP logic is unchanged.'),
    ('- Re-run Qwen4 multi-turn 13/40 + long-prefix 64/90 reuse with the real\n  template; update numbers if they differ.',
     '- Re-run Qwen4 long-prefix 64/90 reuse with the real template (turn-2 is\n  done: 35/53, 971 vs 2430 ms); update docs if it differs.'),
])

rw('docs/HISTORY/ROUNDS.md', [
    ('  (`"The capital of France is **Paris**."`); serve identical prompt 1548 ->\n  297 ms with `cached_tokens=28/28`, snapshot save 43.9/40.5 ms, restore\n  16.4 ms.',
     '  (`"The capital of France is **Paris**."`); serve identical prompt 1548 ->\n  297 ms with `cached_tokens=28/28`, snapshot save 43.9/40.5 ms, restore\n  16.4 ms; multi-turn turn-2 (53-token prompt) restore pos=35,\n  `cached_tokens=35/53`, 971 ms vs fresh 2430 ms, both `"The capital of\n  Germany is **Berlin**."`. Round-111 long-prefix 64/90 was not re-run with\n  the real template.'),
])
print('multi-turn results added to docs')
