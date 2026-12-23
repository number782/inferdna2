def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–114 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–115 done; docs restructured (goal 6).**'),
])

rw('docs/MODELS/qwen4.md', [
    ('Qwen4 ignored: `qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`, `qwen4_select_copy_bench`, `qsa_gpu_bench`, `qwen4_moe_kernels_bench`; the two oracle tests still hardcode the old `S:\\qwen4\\Qwen4-...` path (model now under `qwen4-35b-iq3\\`).',
     'Qwen4 ignored: `qwen4_cpu_oracle_matches_llama`, `qwen4_gpu_oracle_matches_llama`, `qwen4_select_copy_bench`, `qsa_gpu_bench`, `qwen4_moe_kernels_bench`. The two oracle tests resolve the model via `INF_QWEN4_MODEL`, else the current `qwen4-35b-iq3\\...` shard 1, else the old `S:\\qwen4\\...` path (round 115); run them explicitly when touching Qwen4 math/arena code.'),
    ('(restore 15.5 ms; saves 37.5/36.2 ms). The round-111 long-prefix `64/90` reuse was not re-run with the real template (round-111 numbers above used the ChatML fallback).',
     '(restore 15.5 ms; saves 37.5/36.2 ms). Long-prefix with the real template (round 115): user1 is 72 tokens (six-fact Europe paragraph + system/header); assistant reply 6 tokens `"These are all correct! Here"`; turn 2 adds `"The capital of Italy is"` (95-token prompt): restore pos=77, **`cached_tokens=77/95`**, **989 ms** vs fresh full replay **3864 ms**, both `"The capital of Italy is **Rome"` (8-token limit); restore 15.2 ms; saves 40.0/38.9 ms (67.1 MB snapshots). Round-111 fallback-prompt equivalents were 17/17, 13/40, 64/90.'),
    ('`flow` now reports the current Qwen4 wiring (fast engine/QSA/snapshots; gaps = grouped prompt prefill, batched prefill, MTP). Ignored oracle tests still hardcode the old model path.',
     '`flow` now reports the current Qwen4 wiring (fast engine/QSA/snapshots; gaps = grouped prompt prefill, batched prefill, MTP). Ignored oracle tests use the `INF_QWEN4_MODEL`/auto path since round 115.'),
    ('[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md);',
     '[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md), [115](../../tools/ref/round115_handoff.md);'),
])

rw('docs/STATUS.md', [
    ('Round 114 with the real 28-token Qwen4 template: serve req1 1548 ms → req2 297 ms, `cached_tokens=28` (round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt). |',
     'Round 114/115 with the real Qwen4 template: identical prompt 1548 → 297 ms (`cached_tokens=28`); short turn-2 `cached_tokens=35/53` (971 vs 2430 ms); long-prefix turn `cached_tokens=77/95` (989 vs 3864 ms). Round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt. |'),
    ('  `cached_tokens=35/53` (971 ms vs fresh 2430 ms), both\n  `"The capital of Germany is **Berlin**."`.',
     '  `cached_tokens=35/53` (971 ms vs fresh 2430 ms), both\n  `"The capital of Germany is **Berlin**."`. Round 115 long-prefix (72-token\n  user1, 95-token turn 2): restore pos=77, `cached_tokens=77/95`, 989 ms vs\n  fresh 3864 ms, same `"The capital of Italy is **Rome"` (8-token limit).'),
    ('  `cached_tokens=35/53` (971 ms vs fresh 2430 ms, same `"Berlin"` answer), snapshots 44/41 ms save, 16 ms restore; tokenizer regression tests for `reasoning_effort` injection and map-get rewrite (round 114 also fixed `flow qwen35` GDN Q8_0 card and added multi-turn real-template validation). Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.',
     '  `cached_tokens=35/53` (971 ms vs fresh 2430 ms, same `"Berlin"` answer), snapshots 44/41 ms save, 16 ms restore; tokenizer regression tests for `reasoning_effort` injection and map-get rewrite (round 114 also fixed `flow qwen35` GDN Q8_0 card and added multi-turn real-template validation). Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.\n- **115:** Qwen4 long-prefix reuse with the real template: 72-token user1 / 95-token turn-2 → `cached_tokens=77/95`, **989 ms vs fresh 3864 ms**, same `"The capital of Italy is **Rome"`; restore 15.2 ms, saves 40.0/38.9 ms (67.1 MB). Ignored Qwen4 oracle tests now resolve `INF_QWEN4_MODEL` → current shard path → old path. New `tools/ref/smoke_models.py` cross-model smoke (tokenizer ids/chat counts, `flow` wiring, optional short raw8 ids); `--gen` = 32/32 PASS.'),
])

# STATUS milestone ordering + 115 entry.
p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
start = s.index('## Recent milestones (rounds 108–114)')
end = s.index('Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md).')
new_block = '''## Recent milestones (rounds 108–115)

- **108:** QSA K/V history f16 (660→340 MiB @16k, cache 76→83; ids exact,
  logits ~1.3e-4).
- **109:** QSA K/V history q8_0 default (200 MiB @16k, cache 87; 400 @32k,
  cache 82; `INF_QWEN4_QSA_KV=f16` near-lossless mode); ids exact, q8 logits
  drift ~0.02–0.03 short.
- **110:** GQA-shared long-context attention kernel validated (≤3.7e-7) but
  slower on RX 6600M → env opt-in; sparse >2051 path validated end-to-end on a
  2058-token prompt (host f32 / f16 / q8 / GQA identical greedy ids; GPU q8
  35.5 ms/step vs host 96.5 ms; prefill 60.5 s vs 127.3 s).
- **111:** Qwen4 `Q4SN` full-state snapshots + Session prefix reuse (identical
  prompt 17/17 cached, 315 vs 1199 ms; turn2 13/40, 1264 vs 2057 ms;
  long-prefix 64/90, 1060 vs 3400 ms; content identical to fresh replay; all
  with the then-active ChatML fallback prompt).
- **112:** femto-mini-1.0_26B (`inkling2_loop`) phase 1 CPU reference:
  PTQ1_0, Inkling2/Prism config, tokenizer, Hadamard folding, full f32
  forward; validated vs locally patched llama.cpp oracle (prompt1 8/8, Hello
  16/16 ids exact; logits r=0.99997).
- **113 (goal 6):** docs restructured: README 1433→~130 lines, active docs vs
  `docs/HISTORY/` archive, canonical STATUS/INDEX/OPERATIONS, per-model pages,
  compact ADR table, round index; all active/archive links checked. Also fixed
  a round-112 chat-template regression: `reasoning_effort => 0.9` is now
  injected only for `inkling2`, so Muse chat/serve/vision templates render
  again (verified `tok --chat`); Qwen4 startup log no longer claims no
  prefix reuse. Build/tests green.
- **114:** `flow` registry updated for Qwen4/Qwen35-MoE/femto (Qwen4:
  engine/QSA/GDN/MoE/snapshots fast; gaps grouped+batched prefill, MTP;
  Qwen35 dense GDN Q8_0; Qwen35-MoE grouped fast; femto features + CPU-ref
  generics + phase-2 gaps); Qwen4 real GGUF chat template now renders via a
  generic `.get` rewrite (`tok --chat` 28 tokens; `--think` sets effort high),
  validated end-to-end: `run` chat output `"The capital of France is
  **Paris**."`; serve identical prompt 1548 → 297 ms (`cached_tokens=28`),
  turn-2 `cached_tokens=35/53` (971 vs fresh 2430 ms, same `"Berlin"`
  answer), snapshots 44/41 ms save, 16 ms restore; tokenizer regression tests
  for `reasoning_effort` injection and map-get rewrite. Tests: engine 60 + 13
  ignored, gguf 10, model 3, serve 6, tokenizer 4.
- **115:** Qwen4 long-prefix reuse with the real template: 72-token user1 /
  95-token turn-2 → `cached_tokens=77/95`, **989 ms vs fresh 3864 ms**, same
  `"The capital of Italy is **Rome"`; restore 15.2 ms, saves 40.0/38.9 ms
  (67.1 MB snapshots); exercises QSA cells 0..77 + ~19 pooled blocks + GDN/PLE.
  Ignored Qwen4 oracle tests now resolve `INF_QWEN4_MODEL` → current shard
  path → old path. New `tools/ref/smoke_models.py` cross-model smoke
  (tokenizer ids/chat counts, `flow` wiring, optional raw8 ids);
  `--gen` = 32/32 PASS. Tests unchanged and green.

'''
s = s[:start] + new_block + s[end:]
open(p, 'w', encoding='utf-8', newline='').write(s)

rw('docs/OPERATIONS.md', [
    ('  save ≈ 38–44 ms, restore ≈ 16 ms. Round-111 multi-turn numbers (13/40,\n  64/90) were measured with the built-in ChatML fallback prompt; long-prefix\n  64/90 was not re-run with the real template.',
     '  save ≈ 38–44 ms, restore ≈ 16 ms. Long-prefix real-template test (round\n  115): 72-token user1 / 95-token turn-2 restores pos=77 →\n  `cached_tokens=77/95`, 989 ms vs fresh 3864 ms, same content; 67.1 MB\n  snapshot, restore 15.2 ms. Round-111 numbers (17/17, 13/40, 64/90) were\n  measured with the built-in ChatML fallback prompt.'),
    ('identical prompt, `cached_tokens=28`); multi-turn turn-2 (53 tokens) 971 ms\nwith `cached_tokens=35/53` vs 2430 ms fresh. Round-111 fallback-prompt\nequivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached\n≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can be\ndominated by mmap/disk reads (~9.6 s prompt).',
     'identical prompt, `cached_tokens=28`); multi-turn turn-2 (53 tokens) 971 ms\nwith `cached_tokens=35/53` vs 2430 ms fresh; long-prefix turn-2 (95 tokens)\n989 ms with `cached_tokens=77/95` vs 3864 ms fresh. Round-111 fallback-prompt\nequivalents: 17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached\n≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can be\ndominated by mmap/disk reads (~9.6 s prompt).'),
    ('`INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the',
     '`INF_QWEN4_MODEL <path>` — model path for the ignored Qwen4 oracle tests\n  (`cargo test --release -p inferdna2-engine qwen4_ -- --ignored`).\n- `INF_QWEN4_CACHE_SLOTS <n>` — explicit expert-cache slots (overrides the'),
    ('```powershell\ncargo build --release\ncargo test --release --workspace\npython tools/ref/check_links.py --all\n',
     '```powershell\ncargo build --release\ncargo test --release --workspace\npython tools/ref/check_links.py --all\npython tools/ref/smoke_models.py --gen        # cross-model tokenizer/flow/raw8 smoke\n'),
])

rw('docs/IMPLEMENTATION_PLAN.md', [
    ('  validate against identical-prompt + canonical chat cases. (Qwen4 now uses the\n  real GGUF template — round 114 — so re-run the round-111 multi-turn 13/40 and\n  64/90 reuse checks; identical 28-token prompt already passes 28/28.)',
     '  validate against identical-prompt + canonical chat cases. (Qwen4 real\n  template — round 114–115 — validated: identical 28/28, short turn-2 35/53,\n  long-prefix 77/95 with 989 vs 3864 ms; old 17/17, 13/40, 64/90 were the\n  ChatML-fallback prompt.)'),
    ('- **Done round 113–114:** docs restructure (goal 6), `flow` now Qwen4/\n  Qwen35-MoE/Muse/femto-aware, Qwen4 real chat template, tokenizer\n  `reasoning_effort`/map-get regression tests, Muse template fix.\n- Open: fix stale plain-text old paths inside archive prose (links are fixed;\n  mapping in [INDEX.md](INDEX.md)); optional cross-model smoke-test script\n  (Qwen3-0.6B, Qwen35-4B, Muse short, Qwen4 short, femto short).',
     '- **Done round 113–115:** docs restructure (goal 6), `flow` now Qwen4/\n  Qwen35-MoE/Muse/femto-aware, Qwen4 real chat template, tokenizer\n  `reasoning_effort`/map-get regression tests, Muse template fix, Qwen4\n  long-prefix real-template reuse validation (77/95), ignored Qwen4 oracle\n  test path resolver, cross-model smoke script\n  (`tools/ref/smoke_models.py`; `--gen` 32/32 PASS).\n- Open: fix stale plain-text old paths inside archive prose (links are fixed;\n  mapping in [INDEX.md](INDEX.md)); Qwen4/ERNIE template tool branches are\n  unvalidated end-to-end (no server tools API; ERNIE model file absent).'),
])

rw('tools/ref/README.md', [
    ('| 113–114 | `round113_handoff.md`, `round114_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template regression tests |',
     '| 113–115 | `round113_handoff.md` … `round115_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template tests, long-prefix reuse validation, cross-model smoke |'),
    ('- `*.py` — analysis/comparison scripts used across rounds (`check_links.py`,\n  `dump_chat_template.py`, `compare_logits.py`,',
     '- `*.py` — analysis/comparison scripts used across rounds (`smoke_models.py`\n  cross-model smoke, `check_links.py`, `dump_chat_template.py`,\n  `compare_logits.py`,'),
])

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 115' not in s:
    s = s.rstrip() + '''

## Round 115 — long-prefix real-template reuse, oracle test path, smoke script

- **Qwen4 long-prefix with the real template (serve, ctx 4096, q8, temp 0):**
  72-token user1 (six-fact Europe paragraph + system/header), turn-1
  assistant 6 tokens `"These are all correct! Here"`; turn 2 adds
  `"The capital of Italy is"` (95-token prompt): restore pos=77,
  **`cached_tokens=77/95`**, **989 ms** vs fresh full replay **3864 ms**,
  both `"The capital of Italy is **Rome"`; snapshot 67.1 MB; restore 15.2 ms;
  saves 40.0/38.9 ms. Exercises QSA cells 0..77 + ~19 pooled blocks + raw
  ring + GDN/PLE state. Round-111 fallback equivalent was 64/90, 1060 vs
  3400 ms.
- **Ignored Qwen4 oracle tests:** `qwen4_cpu.rs` helper resolves
  `INF_QWEN4_MODEL` → `S:\\qwen4\\qwen4-35b-iq3\\Qwen4-...-00001-of-00002.gguf`
  → old `S:\\qwen4\\Qwen4-...`; both ignored tests use it (not re-run; load
  34.7 GiB).
- **Cross-model smoke script:** new `tools/ref/smoke_models.py` — default
  tokenizer ids/chat counts (Qwen3 17, Qwen35 17, Muse 157, Qwen4 28
  real-template, femto 20 + effort 0.9), `flow` assertions (Qwen4 3 gaps +
  fast engine/QSA/cache/snapshot; femto loop/prism/shortconv/rel + gaps;
  Qwen35-MoE grouped fast; Qwen3/Muse gaps none); `--gen` adds raw8 ids for
  Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`
  run: 32/32 PASS.
- Docs: qwen4/STATUS/OPERATIONS/PLAN/README/tools-ref/ROUNDS updates;
  `round115_handoff.md`. Tests unchanged (engine 60 + 13 ignored, gguf 10,
  model 3, serve 6, tokenizer 4); links 0 issues.
'''
    if s.startswith('# Round index'):
        s = s.replace('# Round index — rounds 1–112', '# Round index — rounds 1–112 + follow-ups 113–115', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('r115 docs updated')
