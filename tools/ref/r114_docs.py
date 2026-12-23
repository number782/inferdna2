# Round 114 docs updates: flow registry accurate for Qwen4/Qwen35-MoE/femto,
# Qwen4 real chat template + serve snapshot validation, tokenizer tests,
# test-count refresh (engine 60+13 ignored, gguf 10, model 3, serve 6,
# tokenizer 4).

def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ---------------------------------------------------------------- qwen4 page
rw('docs/MODELS/qwen4.md', [
    ('| Status | Validated reference path: greedy ids exact vs host fallback and llama.cpp b13413 CPU-only (8/8); 48-gen q8 32.5–33.2 ms/step, 5-token prompt ~284 ms; `Q4SN` snapshot reuse live; spec off; token-by-token prefill; no MTP |',
     '| Status | Validated reference path: greedy ids exact vs host fallback and llama.cpp b13413 CPU-only (8/8); 48-gen q8 32.5–33.2 ms/step, 5-token prompt ~284 ms; real GGUF chat template renders (round 114); `Q4SN` snapshot reuse live (28/28 cached on an identical 28-token real-template prompt); spec off; token-by-token prefill; no MTP |'),
    ('chat $m --max-new 4 --temp 0         # ChatML fallback, see limits',
     'chat $m --max-new 4 --temp 0         # real GGUF template (round 114; 28-token prompt)'),
    ('Expected greedy ids `[11751,13,561,6511,314,9338,369,11751]` → `" Paris. The capital of France is Paris"`. Use `--raw` for raw continuations; `chat` and `/v1/chat/completions` fall back to the built-in ChatML template.',
     'Expected raw greedy ids `[11751,13,561,6511,314,9338,369,11751]` → `" Paris. The capital of France is Paris"`. `--raw` is raw continuation; `chat` and `/v1/chat/completions` render the GGUF template (`<|im_start|>system\\nReasoning effort is set to off.<|im_end|>…`, 28 tokens; `--think` sets effort `high`). Round-114 sample `run $m --prompt "The capital of France is" --max-new 8 --token-ids` → `[760,6511,314,9338,369,2972,57590,159034]` = `"The capital of France is **Paris**."`; earlier rounds used the built-in ChatML fallback because `message.get` was unsupported (generic `.get` rewrite added round 114).'),
    ('- **Tests.** `cargo test --release --workspace` (round 112: engine 58 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2).',
     '- **Tests.** `cargo test --release --workspace` (round 114: engine 60 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4).'),
    ('- **Snapshots / reuse** (serve, ctx 4096, q8, temp 0): identical prompt → restore pos=17, `cached_tokens=17`, prompt 0 ms, **315 vs 1199 ms**, same content; turn 2 → `cached_tokens=13/40`, **~1.26 s vs fresh 2057 ms**, same `"The capital of Germany is **Berlin**."`; long prefix → `cached_tokens=64/90`, **1060 vs 3400 ms**, `"Rome."` identical. Restores at non-multiple-of-4 positions (13/17/64) and full-replay 2058-token sparse are covered; content identical to a fresh run.',
     '- **Snapshots / reuse** (serve, ctx 4096, q8, temp 0; round 111 used the built-in ChatML fallback prompt): identical prompt → restore pos=17, `cached_tokens=17`, prompt 0 ms, **315 vs 1199 ms**, same content; turn 2 → `cached_tokens=13/40`, **~1.26 s vs fresh 2057 ms**, same `"The capital of Germany is **Berlin**."`; long prefix → `cached_tokens=64/90`, **1060 vs 3400 ms**, `"Rome."` identical. Restores at non-multiple-of-4 positions (13/17/64) and full-replay 2058-token sparse are covered; content identical to a fresh run.\n- **Snapshots with the real template (round 114, serve, ctx 4096, q8):** chat prompt `"The capital of France is"` is 28 tokens. Request 1: **1548 ms**, `cached_tokens=0`; request 2 identical: **297 ms**, `cached_tokens=28`, prompt 0 ms, same `"The capital of France is **Paris**."`; server log `[snap] prefill save pos=28 43.9 ms`, `end save pos=35 40.5 ms`, `restore pos=28 16.4 ms`. The round-111 multi-turn numbers (13/40, 64/90) were not re-run after the template switch; positions shift by the same prefix budget, but the LCP/assistant-header boundary logic is unchanged.'),
    ('- **Chat / serving**: Qwen4\'s GGUF Jinja template hits unsupported minijinja calls (`message.get`), so chat uses built-in ChatML; server `logprobs` unsupported; no image/vision (mmproj asset exists, unwired); no calibration/profile or CPU-share; `flow` is generic (use `q4` for the Qwen4 plan). Ignored oracle tests still hardcode the old model path.',
     '- **Chat / serving**: the GGUF template now renders (round 114 generic `.get` rewrite); tool-call/JSON ordering branches are approximated (no server tools API anyway); server `logprobs` unsupported; no image/vision (mmproj asset exists, unwired); no calibration/profile or CPU-share. `flow` now reports the current Qwen4 wiring (fast engine/QSA/snapshots; gaps = grouped prompt prefill, batched prefill, MTP). Ignored oracle tests still hardcode the old model path.'),
    ('- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, snapshot arms; its open log line still says "no prompt-prefix reuse yet" — stale),',
     '- **Session / runner / CLI**: `crates/inferdna2-serve/src/session.rs` (`open_qwen4`, snapshot arms; open log says prefix snapshots when GPU MoE+QSA active),'),
    ('[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md);',
     '[111](../../tools/ref/round111_handoff.md), [112](../../tools/ref/round112_handoff.md), [114](../../tools/ref/round114_handoff.md);'),
])

# --------------------------------------------------------------- qwen35 page
rw('docs/MODELS/qwen35.md', [
    ('4. **Capability/flow reporting is conservative:** `flow qwen35moe` still lists `moe.grouped` as partial (missing IQ2_S) and an MTP parity gap even though grouped prefill is default and exact and MTP is wired; see [ENGINE_FLOW.md](../ENGINE_FLOW.md).',
     '4. **Flow reporting (updated round 114):** `flow qwen35moe` now lists grouped routed MoE as fast (GrpBatch, all IQ2_S/IQ3_XXS/IQ4_XS formats) and only reports `schedule.spec` as generic — matching limitation 2 (MTP is wired/exact but sequential, no speedup yet). See [ENGINE_FLOW.md](../ENGINE_FLOW.md).'),
])

# ---------------------------------------------------------------- femto page
rw('docs/MODELS/femto.md', [
    ('- **Unsupported / bounded.** `--spec off` only (`auto` becomes off; prompt/draft/MTP rejected); no `bench`, `serve`, `calibrate`, `--kv` selection, `--profile`, image/vision flags, or CPU-share. `flow` runs but prints a generic, non-femto-aware capability table. The `chat` REPL goes through the same chat template (multi-turn reuse not exercised end-to-end).',
     '- **Unsupported / bounded.** `--spec off` only (`auto` becomes off; prompt/draft/MTP rejected); no `bench`, `serve`, `calibrate`, `--kv` selection, `--profile`, image/vision flags, or CPU-share. `flow` is femto-aware since round 114: it prints the looped/MoE/rel-bias/prism features, marks wired CPU-reference pieces `generic`, and lists the phase-2 gaps (`moe.grouped`, `moe.cache`, `state.snapshot` partial, `engine.gpu`). The `chat` REPL goes through the same chat template (multi-turn reuse not exercised end-to-end).'),
    ('- **Tests.** `cargo test --release --workspace` (round 112: engine **58 passed + 13 ignored**, gguf 10, model 3, serve 6, tokenizer 2).',
     '- **Tests.** `cargo test --release --workspace` (round 114: engine **60 passed + 13 ignored**, gguf 10, model 3, serve 6, tokenizer 4).'),
    ('- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected; `flow` not femto-aware. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work.',
     '- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work. `flow` (round 114) shows these as phase-2 gaps.'),
    ('- **Runner / session / CLI**: `crates/inferdna2-engine/src/runner.rs` (`Runner::FemtoCpu` + snapshot arms; `verify_drafts` unsupported),',
     '- **Flow / capabilities**: `crates/inferdna2-engine/src/capabilities.rs` — inkling2 feature probe (loop 12x3=48 slots, shortconv, rel bias, prism, fused `ffn_gate_up_exps` PTQ1_0) + `flow` cards (round 114; tests cover the femto recipe).\n- **Runner / session / CLI**: `crates/inferdna2-engine/src/runner.rs` (`Runner::FemtoCpu` + snapshot arms; `verify_drafts` unsupported),'),
])

# -------------------------------------------------------------------- STATUS
rw('docs/STATUS.md', [
    ('| Chat templates | GGUF Jinja (Qwen3/Qwen35/ERNIE/Muse/Qwen4) + Inkling template (plain text; tool branches approximate); fallback Qwen3 template |',
     '| Chat templates | GGUF Jinja (Qwen3/Qwen35/ERNIE/Muse/Qwen4) + Inkling template; Qwen4 real template renders since round 114 (generic `.get` rewrite), Muse effort fixed round 113, Inkling effort `0.9` only for `inkling2`; tool branches approximate; fallback Qwen3 template |'),
    ('| Prefix reuse / snapshots | Legacy KV rollback for Qwen3/30B; full-state snapshots for Qwen35/Qwen35-MoE/Muse; **Qwen4** `Q4SN` snapshots (GDN conv/delta, PLE hist, QSA K/V+pool, tokens; save ~40 ms, restore ~15 ms). Identical prompts: full reuse; multi-turn: LCP/assistant-header boundary. |',
     '| Prefix reuse / snapshots | Legacy KV rollback for Qwen3/30B; full-state snapshots for Qwen35/Qwen35-MoE/Muse; **Qwen4** `Q4SN` snapshots (GDN conv/delta, PLE hist, QSA K/V+pool, tokens; save ~40 ms, restore ~15 ms). Identical prompts: full reuse; multi-turn: LCP/assistant-header boundary. Round 114 with the real 28-token Qwen4 template: serve req1 1548 ms → req2 297 ms, `cached_tokens=28` (round-111 17/17, 13/40, 64/90 used the earlier ChatML fallback prompt). |'),
    ('| KV formats | `q8` default (16K / Muse), `f16`, `q4` (128K path for Qwen3-30B); Qwen4 uses its own QSA history (q8 default, f16 via `INF_QWEN4_QSA_KV=f16`); YaRN auto when `--ctx` > native (Qwen3/Qwen35/dense; not wired for Qwen4/Muse). |',
     '| KV formats | `q8` default (16K / Muse), `f16`, `q4` (128K path for Qwen3-30B); Qwen35/Muse use f32 KV only (`--kv` not wired); Qwen4 uses its own QSA history (q8 default, f16 via `INF_QWEN4_QSA_KV=f16`); YaRN auto when `--ctx` > native for Qwen3 dense/MoE only (not wired for Qwen35/Qwen4/Muse). |'),
    ('| `flow` capability table | Generic/not femto-aware; does not yet reflect femto capabilities. |',
     '| `flow` capability table | Updated round 114: Qwen4 GPU paths (engine/QSA/GDN/PLE/MoE/snapshots fast; gaps = grouped/batched prefill + MTP), Qwen35-MoE grouped fast (only MTP-generic), femto CPU reference (loop/shortconv/prism/rel-bias features; generic CPU pieces + phase-2 gaps), Muse unchanged. `Generic`/`Partial`/`Missing` rows appear under `gaps`; still a wiring diagnostic, not a speed report (e.g. femto CPU reference is `generic`). |'),
    ('- **Qwen4 prefix reuse:** restored state + suffix gives content identical to a\n  fresh full replay in serve tests (identical prompt, 13/40 turn, 64/90\n  long-prefix turn).',
     '- **Qwen4 prefix reuse:** restored state + suffix gives content identical to a\n  fresh full replay in serve tests (identical prompt, 13/40 turn, 64/90\n  long-prefix turn with the round-111 ChatML-fallback prompt; round 114 with\n  the real 28-token template: identical prompt cached 28/28, 1548 → 297 ms,\n  same `"The capital of France is **Paris**."`).'),
    ('- `cargo test --release --workspace` green at round 112: engine 58 passed +\n  13 ignored (pre-existing GPU/microbench `#[ignore]`s), gguf 10, model 3,\n  serve 6, tokenizer 2.',
     '- `cargo test --release --workspace` green at round 114: engine 60 passed +\n  13 ignored (pre-existing GPU/microbench `#[ignore]`s; +2 flow/capability\n  tests), gguf 10, model 3, serve 6, tokenizer 4 (+2 chat-template tests).'),
    ('- **112:** femto-mini-1.0_26B (`inkling2_loop`) phase 1 CPU reference:',
     '- **114:** `flow` registry updated for Qwen4/Qwen35-MoE/femto (Qwen4: engine/QSA/GDN/MoE/snapshots fast; gaps grouped+batched prefill, MTP; Qwen35-MoE grouped fast; femto features + CPU-ref generics + phase-2 gaps); Qwen4 real GGUF chat template now renders via a generic `.get` rewrite (`tok --chat` 28 tokens; `--think` sets effort high), validated end-to-end: `run` chat output `"The capital of France is **Paris**."`, serve 1548 → 297 ms with `cached_tokens=28`, snapshots 44 ms save / 16 ms restore; tokenizer regression tests for `reasoning_effort` injection and map-get rewrite. Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.\n- **112:** femto-mini-1.0_26B (`inkling2_loop`) phase 1 CPU reference:'),
    ('## Recent milestones (rounds 108–113)', '## Recent milestones (rounds 108–114)'),
    ('Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round112_handoff.md`.',
     'Full round index: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md). Handoffs for these\nrounds: `tools/ref/round108_handoff.md` … `round114_handoff.md`; details for\n114: `tools/ref/round114_handoff.md`.'),
    ('   long-context SWA validation, Inkling chat/tool parser, vision (`inkling2v`).',
     '   long-context SWA validation, Inkling chat/tool parser, vision (`inkling2v`);\n   `flow femto` already names these as phase-2 gaps.'),
])

# ----------------------------------------------------------------- OPERATIONS
rw('docs/OPERATIONS.md', [
    ('| `inferdna2 flow <model.gguf>` | feature → capability → reusable module flow + gaps (generic; not femto-aware) |',
     '| `inferdna2 flow <model.gguf>` | feature → capability → reusable module flow + gaps (round 114: Qwen4/Qwen35-MoE/Muse/femto-aware; `generic`/`partial`/`missing` rows are listed under gaps; wiring diagnostic, not a speed report) |'),
    ('- **Prefix/KV reuse:** Qwen3/30B/Qwen35/Muse use KV rollback/snapshots; Qwen4\n  uses `Q4SN` full-state snapshots (identical prompt ≈ full reuse; multi-turn\n  reuse to the assistant-header boundary; `INF_SNAP_DEBUG=1` logs save/restore\n  positions, bytes, ms). Host fallbacks for Qwen4 disable snapshots.',
     '- **Prefix/KV reuse:** Qwen3/30B/Qwen35/Muse use KV rollback/snapshots; Qwen4\n  uses `Q4SN` full-state snapshots (identical prompt ≈ full reuse; multi-turn\n  reuse to the assistant-header boundary; `INF_SNAP_DEBUG=1` logs save/restore\n  positions, bytes, ms). Host fallbacks for Qwen4 disable snapshots.\n  Qwen4 chat prompts use the real GGUF template (round 114: 28 tokens for\n  `"The capital of France is"`, system line `Reasoning effort is set to off.`;\n  `--think` sets effort high). Serve test: req1 1548 ms (`cached_tokens=0`),\n  identical req2 297 ms (`cached_tokens=28`, prompt 0 ms); prefill/end snapshot\n  save ≈ 44/41 ms, restore ≈ 16 ms. Round-111 multi-turn numbers (13/40,\n  64/90) were measured with the built-in ChatML fallback prompt.'),
    ('Typical timings on the dev box (loaded desktop): Qwen3-0.6B 17-token chat +\n8 gen ≈ 0.10 s (repeat ≈ 0.096 s, 16/17 cached); Qwen3-30B IQ3 8-gen ≈ 0.4 s\nafter prompt; Qwen4 17-token chat + 8 gen ≈ 1.0 s cold / 0.64 s warm; repeat\nidentical prompt ≈ 0.32 s (`cached_tokens=17`); Qwen4 90-token turn-2 with\n64 cached ≈ 1.06 s vs 3.40 s fresh. First Muse request after a cold boot can\nbe dominated by mmap/disk reads (~9.6 s prompt).',
     'Typical timings on the dev box (loaded desktop): Qwen3-0.6B 17-token chat +\n8 gen ≈ 0.10 s (repeat ≈ 0.096 s, 16/17 cached); Qwen3-30B IQ3 8-gen ≈ 0.4 s\nafter prompt; Qwen4 28-token chat + 8 gen ≈ 1.55 s cold / 0.30 s warm (repeat\nidentical prompt, `cached_tokens=28`); round-111 fallback-prompt equivalents:\n17-token 1.0 s cold / 0.64 s warm, 90-token turn-2 with 64 cached ≈ 1.06 s vs\n3.40 s fresh. First Muse request after a cold boot can be dominated by\nmmap/disk reads (~9.6 s prompt).'),
    ('`cargo test --release --workspace` at round 112: engine 58 passed + 13 ignored\n(GPU/microbench `#[ignore]`s), gguf 10, model 3, serve 6, tokenizer 2; all\nother crates 0. See `tools/ref/round108_handoff.md` … `round112_handoff.md` and\n`docs/HISTORY/M6_VALIDATION.txt` for the validation trail.',
     '`cargo test --release --workspace` at round 114: engine 60 passed + 13 ignored\n(GPU/microbench `#[ignore]`s), gguf 10, model 3, serve 6, tokenizer 4; all\nother crates 0. See `tools/ref/round108_handoff.md` … `round114_handoff.md`\nand `docs/HISTORY/M6_VALIDATION.txt` for the validation trail.'),
    ('```powershell\ncargo build --release\ncargo test --release --workspace\n',
     '```powershell\ncargo build --release\ncargo test --release --workspace\npython tools/ref/check_links.py --all\n\\target\\release\\inferdna2.exe tok <qwen4> "The capital of France is" --chat   # 28-token real template\n\\target\\release\\inferdna2.exe flow <model.gguf>                               # Qwen4/Qwen35-MoE/Muse/femto-aware\n'),
])

# ---------------------------------------------------------------- ENGINE_FLOW
rw('docs/ENGINE_FLOW.md', [
    ('`inferdna2 flow <model.gguf>` prints the generic capability table; it is not\nyet femto-aware and is a diagnostic aid, not the source of truth\n([STATUS.md](STATUS.md) is).',
     '`inferdna2 flow <model.gguf>` prints the capability table from the registry\nin `crates/inferdna2-engine/src/capabilities.rs` (round 114: Qwen4,\nQwen35-MoE, Muse and femto-mini are all modelled; femto shows the looped/\nshortconv/prism/rel-bias features, the wired CPU reference as `generic`, and\nphase-2 gaps `moe.grouped`, `moe.cache`, `state.snapshot` partial,\n`engine.gpu`). `generic`/`partial`/`missing` rows are listed under `gaps`, so\nit is a wiring diagnostic, not a speed report; [STATUS.md](STATUS.md) and\nthe model pages remain the source of truth.'),
    ('| Qwen35-MoE | Qwen35 + routed/shared experts, host arena, grouped prefill, MTP | Vulkan hybrid MoE + `MoeEngine` |',
     '| Qwen35-MoE | Qwen35 + routed/shared experts, host arena, grouped routed prefill (`GrpBatch`), MTP (sequential verify) | Vulkan hybrid MoE + `MoeEngine` |'),
    ('| Qwen4 | split GGUF 2-shard, mHC, GDN recurrent state, QSA (sparse attention) + PLE + MoE on GPU, deferred submit ring, `Q4SN` snapshots, q8/f16 QSA K/V | `Qwen4Gpu` (`Qwen4Cpu` reference, host fallbacks) |',
     '| Qwen4 | split GGUF 2-shard, mHC, GDN recurrent state, QSA (sparse attention) + PLE + GPU-decided MoE, deferred submit ring, `Q4SN` snapshots, q8/f16 QSA K/V; real GGUF chat template (round 114) | `Qwen4Gpu` (`Qwen4Cpu` reference, host fallbacks); `flow` gaps: grouped/batched prefill, MTP |'),
])

# ---------------------------------------------------------------------- PLAN
rw('docs/IMPLEMENTATION_PLAN.md', [
    ('### P3 — Serving usability\n- **Better multi-turn `cached_tokens`:** retain generated token ids/history so\n  assistant text re-tokenisation does not stop LCP at the header boundary;\n  validate against identical-prompt + canonical chat cases.',
     '### P3 — Serving usability\n- **Better multi-turn `cached_tokens`:** retain generated token ids/history so\n  assistant text re-tokenisation does not stop LCP at the header boundary;\n  validate against identical-prompt + canonical chat cases. (Qwen4 now uses the\n  real GGUF template — round 114 — so re-run the round-111 multi-turn 13/40 and\n  64/90 reuse checks; identical 28-token prompt already passes 28/28.)'),
    ('### P6 — Docs / engineering hygiene (goal 6)\n- Keep active docs current each round; archive round logs in HISTORY and\n  `tools/ref/roundNN_handoff.md`; regenerate/refresh\n  [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md) when new rounds land.\n- Optional: make `flow` capability output model-aware (including femto);\n  fix stale paths inside archived docs (mapping in [INDEX.md](INDEX.md)).\n- Add cross-model smoke-test script (Qwen3-0.6B, Qwen35-4B, Muse short, Qwen4\n  short, femto short) for shared-kernel/session changes.',
     '### P6 — Docs / engineering hygiene (goal 6)\n- Keep active docs current each round; archive round logs in HISTORY and\n  `tools/ref/roundNN_handoff.md`; refresh [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md)\n  when new rounds land; run `python tools/ref/check_links.py --all`.\n- **Done round 113–114:** docs restructure (goal 6), `flow` now Qwen4/\n  Qwen35-MoE/Muse/femto-aware, Qwen4 real chat template, tokenizer\n  `reasoning_effort`/map-get regression tests, Muse template fix.\n- Open: fix stale plain-text old paths inside archive prose (links are fixed;\n  mapping in [INDEX.md](INDEX.md)); optional cross-model smoke-test script\n  (Qwen3-0.6B, Qwen35-4B, Muse short, Qwen4 short, femto short).'),
])

# ---------------------------------------------------------------------- README
rw('README.md', [
    ('**Status: M0–M5 functionally complete; optimization rounds 1–112 done; docs restructured (goal 6).**',
     '**Status: M0–M5 functionally complete; optimization rounds 1–114 done; docs restructured (goal 6).**'),
])

# ------------------------------------------------------------------- ROUNDS
p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 114' not in s:
    s = s.rstrip() + '''

## Round 114 — flow registry refresh, Qwen4 real chat template, template tests

- **`flow` / capabilities (`crates/inferdna2-engine/src/capabilities.rs`):**
  rewrote the stale Qwen4/Qwen35-MoE cards and added femto (`inkling2_loop`)
  cards + feature probe (fused `ffn_gate_up_exps`, loop 12x3=48 slots,
  shortconv 4, rel bias, prism; `residual.depth`, `mixer.loop`,
  `mixer.shortconv`, `state.loop_slots`, `prism.hadamard`, `engine.gpu`).
  Current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/
  snapshots `fast`; gaps `moe.grouped` (partial, not on token path),
  `schedule.read` (generic, token-by-token prefill), `schedule.spec`
  (missing, MTP). Qwen35-MoE = grouped routed MoE `fast` (GrpBatch, all
  IQ2_S/IQ3_XXS/IQ4_XS); only MTP `generic` (sequential, no speedup).
  femto = CPU reference pieces `generic`, phase-2 gaps (`moe.grouped`,
  `moe.cache`, `state.snapshot` partial, `engine.gpu`); feature line shows
  `loop: 12 core layers x3 passes = 48 slots; shortconv k=4; rel_bias=true;
  prism=true`. Muse unchanged (all fast). Capabilities tests: 2 -> 4 (qwen4
  wiring, femto recipe, muse complete).
- **Qwen4 real chat template (`crates/inferdna2-tokenizer/src/lib.rs`):**
  generic `rewrite_py_map_get`: `.get('key')` -> `['key']`,
  `.get('key', default)` -> `['key'] | default(default)`. Qwen4's template
  now renders instead of falling back to built-in ChatML:
  `<|im_start|>system\\nReasoning effort is set to off.<|im_end|>…` (28 tokens
  for "The capital of France is"; `--think` sets effort `high`). Validated:
  `run --prompt` → `[760,6511,314,9338,369,2972,57590,159034]`
  (`"The capital of France is **Paris**."`); serve identical prompt 1548 ->
  297 ms with `cached_tokens=28/28`, snapshot save 43.9/40.5 ms, restore
  16.4 ms.
- **Tokenizer context helper + tests:** `chat_template_context` injects
  `reasoning_effort => 0.9` only for `pre == "inkling2"`; +2 tests (Muse-style
  strict enum sees `xhigh`, Inkling sees `0.9`; map-get rewrite cases).
  Tokenizer tests 2 -> 4.
- Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.
- Handoff: `tools/ref/round114_handoff.md`.
'''
    open(p, 'w', encoding='utf-8', newline='').write(s)

# ---------------------------------------------------------------- tools/ref
rw('tools/ref/README.md', [
    ('| 108–112 | `round108_handoff.md` … `round112_handoff.md` | QSA K/V f16/q8, GQA experiment + sparse validation, Qwen4 prefix snapshots, femto-mini phase 1 |',
     '| 108–112 | `round108_handoff.md` … `round112_handoff.md` | QSA K/V f16/q8, GQA experiment + sparse validation, Qwen4 prefix snapshots, femto-mini phase 1 |\n| 113–114 | `round113_handoff.md`, `round114_handoff.md` | docs restructure (goal 6); flow registry (Qwen4/Qwen35-MoE/femto), Qwen4 real chat template, template regression tests |'),
    ('- `*.py` — analysis/comparison scripts used across rounds (`compare_logits.py`,',
     '- `*.py` — analysis/comparison scripts used across rounds (`check_links.py`,\n  `dump_chat_template.py`, `compare_logits.py`,'),
])
print('r114 docs updated')
