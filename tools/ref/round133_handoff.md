# Round 133 handoff — Qwen4 QSA fast path, femto upload/default GPU, Muse packed draft, serving n>1/tool_choice/echo, JSON Schema extensions, Qwen3 128-gen, Qwen35 MTP rollback fix

**Rule for this round:** one GPU / one `inferdna2` at a time. All subagent
inference/GPU jobs were cancelled ~20:24 and every measurement below was run
**sequentially by the root** (`tools/ref/round133_verify.md`). Non-GPU work
(tests/docs) also ran one at a time; no agents remain active.

## Landed (final tree, uncommitted until the round commit)

| # | Change | Files | Evidence |
|---|--------|-------|----------|
| 1 | **Qwen4 batch QSA fast path** (from batch4's saved WIP patch, applied + verified root) | `crates/inferdna2-engine/src/qwen4_gpu.rs` (+371/−8) | clean A/B 2058 ctx8192: 45,176.8/45,039.9 → **41,632.5/41,535.0 ms (−7.8 %)**; 4096 default-on **86,900.8 ms** vs 96,945.8 r132 (**−10.3 %**); 32 ids `[11751,13]` same; text `The capital`/`is Paris`; snapshot/default serve PASS; 8/8? no — Qwen4 checks: 32 ids, 2058, 4096, snapshots |
| 2 | **femto upload overlap** (femto4) | `femto_gpu.rs` (+321/−60) | Hello16 ctx64 clean A/B **144.8/144.5 → 120.9/121.0 ms/tok (−16.3 %)**; exact ids; prompt1 148.0 ms/tok exact; ctx4096 Hello4 141.2 exact; 7/7 ignored GPU tests serialized |
| 3 | **femto GPU default for run/chat/serve** | `femto_cpu.rs` (`open_default_gpu`, `gpu_enabled`), `session.rs`, `cli/main.rs` (`--femto-cpu`; `--femto-gpu` kept) | CLI no env → GPU exact `[11,149904,150087,153221]`; `--femto-cpu` → CPU ref exact `[11,149904]`; serve default log `inkling2_loop GPU forward`, cached 0, deterministic |
| 4 | **femto serve replay fix** | `session.rs` | `inkling2*` without snapshots → `reuse=0`; `cached_tokens=0` every request; before fix cached-33 stale looped state changed greedy output (`The user asks "And France` → `The user asks: "What`); after fix repeats identical |
| 5 | **Muse packed Q4_K DFlash draft** | `muse_dflash.rs` (+194/−39), `muse_cpu.rs` (+145) | draft 778.6→604.7 ms (−22 %), 16-gen 2168→1990 ms (−8.2 %); root base 2177.4 → new 1789.2/1765.8 ms; ids identical `[589,…,290]`, 14/14; RAM 2.5 GiB vs ~11 |
| 6 | **Serving: n>1 streaming, `tool_choice` enforcement, `echo`, Qwen4 tool-call token history** | `server.rs` (+2087), `session.rs` | Live Qwen3 **ALL PASS** (`r133_serve_live_run4.log`); live Qwen4 **ALL PASS** (`r133_serve_qwen4_live_run2.log`); serve tests 98 |
| 7 | **JSON Schema `pattern`, `format`, `multipleOf`, `uniqueItems`, `anyOf`/`oneOf`/`allOf`/`not` subsets + 32-byte leading-whitespace cap** | `json_grammar.rs` only (+3537/−372 net source; diff noisy) | `json_grammar` tests **46** (32+14), serve **98**; live Qwen3 **53/53 checks** (`r133_schema_live_run.log`) |
| 8 | **Qwen35-MoE MTP rollback-position fix** | `qwen35moe.rs` (`self.pos = vs.base` before replay) | MTP k4 ids == `--spec off` ids on P1/P2/P3, 32/32 each (`r133_q35_*`); batched verify itself reverted (see below) |

`cargo test --release --workspace`: **184 passed / 25 ignored / 0 failed**
(engine 62+25i, gguf 10, model 3, serve 98, tokenizer 11); release build
green. Logs `r133_final_tests4.log`, `r133_final_build3.log`.

## Reverted / negative / closed with evidence

- **Qwen4 (batch4):**
  - mHC multi-row down kernel: not implemented — r131 shows batched mHC only
    recovers ~0.44 s, still behind; needs batched mHC read/combine + dedicated
    `[8192→260]` down.
  - grouped/async MoE: not implemented — single-token `record_moe_gpu` costs
    ~8 dispatches + 4 barriers per row-layer ≈ 660k dispatches at 2058; needs
    multi-row router/selection, union cache plan/copy, grouped GEMMs.
  - cache slots >90: hard-blocked by `CACHE_MAX_U32_BYTES = 4 GiB−1 MiB`
    (90 slots × 4060 MiB is max; 91 > 4095 MiB); needs u64/segmented offsets
    across `MatRef`/`WBuf`/kernels.
  - Qwen4 MTP/DFlash2 (`blk.40` 464 MiB 41st layer + batched verify + no
    local oracle; llama.cpp MTP gave wrong tokens on this conversion):
    research backlog, not attempted.
  - 4096/default-batch/snapshot restore re-verified this round (see #1).
  - `INF_QWEN4_BATCH` default ON ≥24 tokens stays (r132).
- **Muse (muse3):**
  - Packed Q4_K draft landed (#5). GEMM variants aligned/n32/m8 were
    bit-exact (`neq=0`) but slower e2e (n32 ffn +10–18 %, gen 2260 vs 2292)
    → reverted; r132 LDS/SoA variant parity-clean but noise → r131 kernel
    kept. No new shaders.
  - Verify stays **opt-in** (`INF_MUSE_GPU_VERIFY=1`): exact failing
    short-DFlash case CPU `[13796,26,589,7963,323,11698,373,13796]` vs GPU
    `[13796,26,589,7963,323,26049,373,30827]`, GPU == base greedy; token-5
    near-tie 0.0018 vs 0.0765.
  - Draft-on-GPU not attempted: 1.75 GB draft doesn't fit free ~1.2 GB VRAM;
    CPU 21 layers ~560 ms ≈ GPU 31 layers ~648 ms; chunk attention ~30 ms.
  - Chunk-attention profile / balanced split done; no code change.
- **Qwen35 (qwen35-mtp):**
  - Batched MTP verify implemented, parity-exact text/ids on 3 prompts,
    15–27 % faster per block, but catch-up + high k (P2 28.9 %, P3 62.2 %
    acceptance; bench doesn't reset `spec_k_cur`) → net flat/worse vs
    sequential → **reverted**. Patch preserved at
    `tools/ref/scan_work/r133_q35mtp/qwen35moe_batched_verify.patch`; do not
    land without k adaptation + opt-in flag.
  - Rollback-position bug in HEAD fixed (#8). Rollback/snapshot: MTP disables
    prefix snapshots, so no snapshot interaction.
  - Default MTP behavior unchanged.
- **Qwen3 (qwen3-close):** no code change; default 6144 confirmed on 128-gen
  (IQ3 misses −18.2 %, upload −17.4 %, 31.3 ms/step, 128/128 ids identical;
  Q4 41 slots 41.1 ms, misses −12.8 %, upload −11.3 %, 128/128 identical).
  Q4 64-gen at 41 slots flips at 61–63 (5/5 deterministic); IQ3 p2 67/68-slot
  flips at 124/36; layout-deterministic/coherent. `--expert-cache-mib 5632`
  matches old 5632 long-greedy output. `INF_MOE_CACHE_FIT` stays opt-in
  (6144 reaches same slots with fewer failed allocs).
- **Serving/schema limits:**
  - Prompt-position logprobs not available (GenResult only generated-token
    logprob); `echo+logprobs`/`echo+top_logprobs` → 400, not faked;
    `echo+logprobs:0` allowed.
  - Think-turn token history excluded (Qwen3 strips/relocates think scaffold;
    Qwen4 high-effort reasoning not returned); Qwen4 tool-call turns landed
    and live-verified (answers/calls identical ON/OFF; canonical cached
    ON==OFF 245/308, delta 0).
  - General JSON Schema unchanged: object/array unions, non-literal `not`,
    lookaround/backrefs/Unicode properties, schema-valued
    `additionalProperties`, tuple items → 400. Leading-whitespace cap 32
    bytes added to both `json_object` and `json_schema`.
  - Multi-track snapshot donor sharing not attempted.
- **Docs/defaults:** femto GPU now default (was opt-in); `--femto-cpu` /
  `INF_FEMTO_GPU=0` selects CPU. Qwen4 batch default ON ≥24. Qwen3 6144
  default. Muse verify opt-in. All documented in README/OPERATIONS/ARCH/
  MODELS/STATUS/PLAN/PRIOR_ART/ROUNDS.

## Reports / artifacts

- Reports (tracked): `qwen4_batch_r133.md`, `femto_gpu_r133.md`,
  `muse_gpu_r133.md`, `qwen35_mtp_r133.md`, `qwen3_cache_r133.md`,
  `json_schema_r133.md`, `serve_r133.md`, `round133_verify.md`.
- Key logs/scripts under `tools/ref/scan_work/`: `r133_final_tests4.log`,
  `r133_final_build3.log`, `r133_schema_live_run.log`,
  `r133_serve_live_run4.log`, `r133_serve_qwen4_live_run2.log`,
  `r133_femto_verify_run.log`, `r133_femto_ignored_serial.log`,
  `r133_femto_serve_run3.log`, `r133_femto_serve_default.log`,
  `r133_muse_verify_run.log`, `r133_qsa_ab_run.log`, `r133_qsa_4096.log`,
  `r133_snapshot_live_run2.log`, `r133_q35_*`.
- Saved WIP patches: `r133_qsa_fast_wip_utf8.patch` (landed),
  `r133_muse_changes.patch`, `r133_q35mtp/qwen35moe_batched_verify.patch`
  (not landed).
- Binary snapshots: `r133_base.exe` (r132), `r133_base2.exe` (clean r133
  before QSA fast patch), current `target/release/inferdna2.exe` (final tree).

## Final state

- Worktrees: only main (`r133_femto_src` removed); no `gpu.lock`; no
  `inferdna2`/agent jobs running.
- Verification build/tests: green as above; docs links checked by
  `tools/ref/check_links.py --all`.

## Residual / not done (explicit decisions)

See `docs/STATUS.md` "Residual / not done": (1) Qwen4 MTP/DFlash2 research
backlog (blk.40 + batched verify + no local oracle); (2) Qwen4
grouped/async MoE, multi-row mHC-down, u64 cache slots >90; (3) Muse verify
default-on (short-DFlash near-tie), draft-on-GPU (VRAM), GEMM variants
negative; (4) Qwen35 batched MTP negative (revisit opt-in with k adaptation);
(5) prompt logprobs unavailable, think history unsafe, object/array schema
unions, donor snapshot sharing.
