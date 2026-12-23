# Round 114 handoff — flow registry refresh, Qwen4 real chat template, template tests

Follow-up to round 113 (goal 6 docs restructure, `ef42938`). Three follow-up
items from `round113_handoff.md` plus doc updates.

## 1. `flow` / capabilities registry brought up to date

`crates/inferdna2-engine/src/capabilities.rs` was stale from the bring-up
plans: `flow qwen4` reported `engine.forward`, `moe.cache`, `attn.sparse_indexer`
etc. as **missing** and made Qwen4 look unimplemented; `flow qwen35moe`
reported grouped routed MoE as partial with `IQ2_S` missing; `flow femto`
reported almost everything `missing` (experts were not detected because
Inkling-2 fuses `ffn_gate_up_exps.weight`, and the loop/shortconv/rel-bias/
prism features were not probed).

**Changes**
- Rewrote the Qwen4, Qwen35-MoE and general cards; added `inkling2_loop`
  (femto) cards: `prism.hadamard`, `residual.depth`, `mixer.loop`,
  `mixer.shortconv`, `state.loop_slots`, `engine.gpu`, plus femto-specific
  embedding/head/attn/MoE/state/schedule/engine cards.
- `ModelFeatures` gained `loop_layers`, `loop_passes`, `loop_slots`,
  `shortconv`, `rel_bias`, `prism`; `probe_features` reads them from
  `cfg.inkling2`/`cfg.prism`, sets `residual="depth-mix"`, and detects fused
  `ffn_gate_up_exps.weight` as MoE (femto: 24 MoE layers, PTQ1_0).
- `build_flow` adds `prism.hadamard`, `residual.depth`, `mixer.loop`,
  `mixer.shortconv`, `state.loop_slots`, and `engine.gpu` (femto phase-2 gap);
  `render_lines` prints a `loop: …; shortconv …; rel_bias …; prism …` line.
- Current `flow` output (same release binary):
  - **Qwen4:** `engine.forward` **fast** (`Qwen4Gpu`), `attn.full` /
    `attn.indexer.score` / `attn.sparse_indexer` / `mixer.gdn` / `residual.hyper`
    / `embedding.ple` / `moe.router` / `moe.per_token` / `moe.shared` /
    `moe.cache` / `state.kv` / `state.gdn` / `state.indexer` / `state.ple` /
    `state.snapshot` / `head` **fast**; `moe.grouped` **partial** (not used on
    the Qwen4 token path; grouped/batched prefill open), `schedule.read`
    **generic** (GPU token-by-token prefill, one host wait/token; no batched
    prompt prefill), `schedule.spec` **missing** (MTP `blk.40` not wired).
    Gaps = those three.
  - **Qwen35-MoE:** `moe.grouped` **fast** (`GrpBatch`, IQ2_S/IQ3_XXS/IQ4_XS);
    only `schedule.spec` **generic** (MTP sequential, exact, no speedup yet).
  - **femto (`inkling2_loop`):** features `blocks=24`, moe 24 layers, 128
    experts top-8, PTQ1_0; `loop: 12 core layers x3 passes = 48 slots;
    shortconv k=4; rel_bias=true; prism=true`. Loader/tokenizer/prism **fast**;
    CPU reference pieces (`embedding`, `residual.depth`, `mixer.loop`,
    `mixer.shortconv`, `attn.full`, `moe.router`, `moe.per_token`, `head`,
    `state.kv`, `state.loop_slots`, `schedule.read`, `engine.wiring`)
    **generic**; `state.snapshot` **partial** (≤256 positions, reuse not
    validated); phase-2 gaps `moe.grouped` missing, `moe.cache` missing,
    `engine.gpu` missing (Vulkan PTQ1_0 + MoE cache + GPU attention/shortconv).
  - **Qwen35 dense:** GDN card gained `Q8_0` (dense `attn_qkv_gate`/`ssm_out` etc)
    so `flow qwen35` is now fast except `schedule.spec` generic (MTP only wins
    on p2).
  - **Muse:** unchanged (all fast; `offload.layer` card present, DFlash2/
    prompt-lookup/vision fast).
- Capabilities tests: 2 → **4**: `grouped_moe_resolution_matches_current_wiring`,
  `qwen4_flow_reports_current_wiring_and_real_gaps`,
  `femto_flow_reports_cpu_reference_and_phase2_gaps`,
  `muse_flow_stays_complete` (old bring-up expectations updated).

## 2. Qwen4 real chat template + generic `.get` rewrite

Qwen4's GGUF template failed in minijinja at `message.get('role')`
(`chat:129`), so chat/serve used the built-in ChatML fallback (17-token prompt
for "The capital of France is"; round-111 reuse numbers used that). Added
`rewrite_py_map_get` in `crates/inferdna2-tokenizer/src/lib.rs` after the
explicit rewrites:
`.get('key')` → `['key']`, `.get('key', default)` → `['key'] | default(default)`.
Single-quoted literal keys only; non-literal calls untouched.

Rendered Qwen4 prompt (28 tokens):
`<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nThe capital of France is<|im_end|>\n<|im_start|>assistant\n Thinking\n\n</think>`;
`--think` → `Reasoning effort is set to high.` and `assistant\n Thinking`
(no closing think).

Validation:
- `tok --chat` Qwen4: no fallback warning; 28 tokens. Muse 157 tokens (same
  as round 113), femto 20 tokens (Inkling effort `0.9`), Qwen3-0.6B 17,
  Qwen3-30B 17, Qwen35-4B renders ChatML (`<|im_start|>` tokens, 17).
- `run <qwen4> --prompt "The capital of France is" --max-new 8 --token-ids`
  (non-`--raw`, real template) → `[760,6511,314,9338,369,2972,57590,159034]`,
  text `"The capital of France is **Paris**."`; prompt 1309 ms (21.4 t/s),
  decode 35.0 ms/step (28.6 t/s) warm.
- Serve (ctx 4096, q8, temp 0, `INF_SNAP_DEBUG=1`):
  - req1 chat "The capital of France is", max_tokens 8: **1548 ms**,
    `cached_tokens=0`, `prompt_tokens=28`, content
    `"The capital of France is **Paris**."`;
  - req2 identical: **297 ms**, `cached_tokens=28`, prompt 0 ms, same content;
  - log: `prefill save pos=28 43.9 ms (66537648 B)`, `end save pos=35 40.5 ms`,
    `restore pos=28 16.4 ms`.
- Raw path unchanged (verified after changes): prompt1 raw ids
  `[11751,13,561,6511,314,9338,369,11751]`, top logit `11751 17.572979`,
  same as round 109.
- Multi-turn with the real template: turn 1 `"The capital of France is"`
  (28-token prompt, 8 gen `The capital of France is **Paris**.`) → turn 2
  adding `"The capital of Germany is"` (53-token prompt): restore pos=35
  (turn-1 `end save`), `cached_tokens=35/53`, **971 ms** vs fresh full turn-2
  **2430 ms**; both `"The capital of Germany is **Berlin**."`; restore 15.5 ms,
  saves 37.5/36.2 ms. (Round-111 fallback-prompt turn-2 was 13/40, 1264 vs
  2057 ms.)
- **Not re-run:** round-111 long-prefix `64/90` reuse with the real 28-token
  prompt; it used the ChatML fallback prompt. Long-prefix positions shift by
  the same prefix budget; snapshot/LCP logic is unchanged.

## 3. Tokenizer context helper + tests

`render_chat` now calls `chat_template_context(pre, msgs, enable_thinking)`:
only `pre == "inkling2"` gets `reasoning_effort => 0.9` (round-113 fix);
Muse/others get no `reasoning_effort`, so Muse defaults to `xhigh`.
New unit tests (tokenizer 2 → **4**):
- `reasoning_effort_only_injected_for_inkling2` (Muse-like strict enum sees
  `xhigh`; Inkling sees `0.9`);
- `py_map_get_rewrite_handles_role_and_defaults` (`.get('role')`,
  `.get('text', '')`, chained `.get`, non-literal untouched).

## 4. Docs / counts

Updated active docs for round 114: `STATUS.md` (templates/KV/reuse/flow rows,
Qwen4 28/28 serve result, tests, recent milestone, next steps),
`MODELS/qwen4.md` (real template, 28-token prompt, serve snapshot numbers,
tests, source map, flow), `MODELS/qwen35.md` (flow limitation resolved),
`MODELS/femto.md` (flow aware; feature/gaps; tests/source map),
`OPERATIONS.md` (flow, Qwen4 real-template reuse/timings, verification
commands), `ENGINE_FLOW.md` (flow status, Qwen4/Qwen35 recipes),
`IMPLEMENTATION_PLAN.md` (P3 re-run note, P6 done/open), `README.md` status,
`HISTORY/ROUNDS.md` round 114, `tools/ref/README.md` handoff range/scripts.

Tests: `cargo test --release --workspace` green at round 114:
**engine 60 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4**;
all other crates 0. `cargo build --release` OK. `check_links.py --all` →
36 files, 0 problems.

## Files changed

- `crates/inferdna2-engine/src/capabilities.rs` (cards/probe/flow/tests)
- `crates/inferdna2-tokenizer/src/lib.rs` (map-get rewrite; context helper;
  tests)
- docs: `README.md`, `docs/STATUS.md`, `docs/OPERATIONS.md`,
  `docs/ENGINE_FLOW.md`, `docs/IMPLEMENTATION_PLAN.md`,
  `docs/MODELS/{qwen4,qwen35,femto}.md`, `docs/HISTORY/ROUNDS.md`,
  `tools/ref/README.md`
- tools: `tools/ref/{r114_caps,r114_tok,r114_docs}.py`,
  `tools/ref/dump_chat_template.py`, `tools/ref/round114_handoff.md`

## Remaining follow-ups

- Re-run Qwen4 long-prefix 64/90 reuse with the real template (turn-2 is
  done: 35/53, 971 vs 2430 ms); update docs if it differs.
- Fix the two ignored Qwen4 oracle tests' hardcoded `S:\qwen4\Qwen4-...` path.
- Optional: validate Qwen4's tool-call template branches (now render, but
  server has no tools API); generic map-get handles simple defaults only.
- Stale plain-text old doc paths inside archived prose (links fixed; mapping
  in `docs/INDEX.md`).
- Cross-model smoke-test script (Qwen3-0.6B, Qwen35-4B, Muse short, Qwen4
  short, femto short) for shared tokenizer/session/kernel changes; the new
  tokenizer tests cover the template context/rewrite pieces.
- ERNIE-4.5 model file absent on disk; only unit/general reasoning for its
  template (generic map-get rewrite should also help ERNIE tool branches).
