# Engine flow: features → capabilities → reusable modules

This page explains how a model family maps onto the engine and how new work
is structured. It replaces the old long-form flow/examples doc (archived at
[HISTORY/ENGINE_FLOW_OLD.md](HISTORY/ENGINE_FLOW_OLD.md)). Current per-model
facts: [MODELS/](MODELS/); architecture: [ARCHITECTURE.md](ARCHITECTURE.md).

## 1. The idea

A **feature** is something a model architecture needs (e.g. "MoE top-8
routing", "sliding-window attention with relative bias", "state rollback for
prefix reuse"). A **capability** is an engine-level component that provides it
reusably (`MoeEngine`, KV/attention layer, snapshot hooks, runner/session
protocol). A **recipe** is the small per-architecture module that composes
capabilities from GGUF config and tensor roles. New models should extend the
capability set, not fork the engine.

```
GGUF ──▶ inf-gguf (metadata/tensors/quant) ──▶ inferdna2-model (config, arch)
                                                   │
                        ┌──────────────────────────┼──────────────────────────┐
                        ▼                          ▼                          ▼
             Vulkan kernels/engine        CPU references/backends        server/CLI
             (Qwen3/35, Muon/Qwen4,       (Qwen35 ref, Muse CPU,         (runner + session:
              Muse offload)                femto-mini reference)          run/chat/bench/serve)
```

## 2. Layers

- **`inf-gguf`** — GGUF parsing (split sets), tensor inventory, quant block
  layouts + dequant (Q4_K/Q5_K/Q6_K/Q8_0/Q4_0/IQ*/Q3_K/PTQ1_0…), metadata.
- **`inferdna2-tokenizer`** — BPE/SentencePiece, pre-tokenizers (`qwen35`,
  `qwen4`, `inkling2`), chat templates (GGUF Jinja + fallbacks), think tags.
- **`inferdna2-model`** — per-architecture configs (`qwen3`, `qwen3moe`,
  `ernie4_5-moe`, `qwen35`, `qwen35moe`, `muse-glimmer`, `qwen4exp`,
  `inkling2_loop`) and tensor-role mapping; rejects unsupported configs
  early (`gguf`/`q4`/`flow` explain gaps).
- **`inferdna2-vulkan`** — device, queues, buffers, pipelines, shader
  compilation (build.rs), descriptor/push-constant helpers.
- **`inferdna2-kernels`** — Rust launch wrappers for `shaders/*.comp`.
- **`inferdna2-engine`** — execution: dense layer, MoE engine + expert cache,
  attention/KV backends, per-model GPU/CPU engines (`qwen35`, `qwen4_gpu`,
  `muse_cpu/gpu`, `femto_cpu`), `Runner` trait, snapshots.
- **`inferdna2-serve`** — `Session` (model load, tokenizer, prefix reuse/
  snapshots, sampling, generation), HTTP server, OpenAI-compatible API.
- **`inferdna2-cli`** — `info/gguf/q4/flow/tok/run/chat/bench/calibrate/serve`.

## 3. Status vocabulary (used in `flow` and model pages)

| Status | Meaning |
|---|---|
| **done / mature** | Implemented, validated against a reference, covered by tests; documented current limits. |
| **supported** | Runs and has been validated on test prompts, but with fewer checks or a narrower path than "mature". |
| **partial / phase 1** | A reference or subset works; the production/GPU path is missing (e.g. femto-mini CPU reference). |
| **planned** | Designed/assessed but not implemented (e.g. Qwen4 MTP, femto Vulkan). |
| **not supported** | Explicitly rejected/out of scope (unsupported arch/quant). |

`inferdna2 flow <model.gguf>` prints the capability table from the registry
in `crates/inferdna2-engine/src/capabilities.rs` (round 114: Qwen4,
Qwen35-MoE, Muse and femto-mini are all modelled; femto shows the looped/
shortconv/prism/rel-bias features, the wired CPU reference as `generic`, and
phase-2 gaps `moe.grouped`, `moe.cache`, `state.snapshot` partial,
`engine.gpu`). `generic`/`partial`/`missing` rows are listed under `gaps`, so
it is a wiring diagnostic, not a speed report; [STATUS.md](STATUS.md) and
the model pages remain the source of truth.

## 4. Current recipes (short)

| Model | Key capabilities composed | Engine path |
|---|---|---|
| Qwen3 dense | GQA+RoPE, SwiGLU, Q4_K/Q6_K/IQ GEMV/GEMM, q8/f16/q4 KV, YaRN | Vulkan dense (`Runner::Vulkan`-style engine) |
| Qwen3-MoE / ERNIE | + 128-expert top-8 streaming, LRU expert cache, calibration, grouped prefill, CPU-share | Vulkan `MoeEngine` |
| Qwen35 dense | Gated DeltaNet (conv/state) + full attention every 4th layer, hybrid masking, MTP block | Vulkan `Qwen35Engine`; CPU `Qwen35Ref` fallback (`INF_QWEN35_CPU=1`) |
| Qwen35-MoE | Qwen35 + routed/shared experts, host arena, grouped routed prefill (`GrpBatch`), MTP (sequential verify) | Vulkan hybrid MoE + `MoeEngine` |
| Muse-Glimmer | CPU Q8_K/int8 AVX2 decode, Vulkan layer offload (`--ngl`), SWA/NoPE+RoPE, logit scaling, DFlash2/prompt-lookup, vision tower, snapshots | `MuseCpu` + offload path |
| Qwen4 | split GGUF 2-shard, mHC, GDN recurrent state, QSA (sparse attention) + PLE + GPU-decided MoE, deferred submit ring, `Q4SN` snapshots, q8/f16 QSA K/V; real GGUF chat template (round 114) | `Qwen4Gpu` (`Qwen4Cpu` reference, host fallbacks); `flow` gaps: grouped/batched prefill, MTP |
| femto-mini | PTQ1_0 experts, prism Hadamard folding, inkling2 loop with 3 passes/48 slots, rel-bias/sink attention, shortconv, depth mix, control MLPs, SiTU MoE | `FemtoCpu` reference only |

## 5. Adding a new architecture — checklist

1. **Inspect**: `inferdna2 gguf <model>` and compare metadata/tensor names
   with `tools/ref/femto_oracle.md`-style references; identify quant types,
   norm/activation, attention variant, MoE/state/loop features, tokenizer pre
   and chat template.
2. **Loader/config**: add `ModelConfig` fields + arch parser in
   `inferdna2-model`; add any missing quant block layout/dequant in `inf-gguf`
   (with unit tests) and tokenizer pre/template support.
3. **Reference first**: build a small CPU reference and validate greedy ids
   (and logits where possible) against llama.cpp/oracle on ≥2 prompts with wide
   margins; capture an oracle artifact under `tools/ref/` (see
   `round112_femto.md` / `femto_oracle.md` for the pattern).
4. **Capabilities**: reuse KV/snapshot/MoE/rope helpers; only add a kernel when
   an existing one cannot express the math (document the decision in
   `DECISIONS.md`).
5. **Wire**: `Runner` variant + `Session::open_*` branch + CLI help; decide
   ctx defaults, KV format, fallbacks, and `--spec` eligibility.
6. **Validate**: greedy ids exact on the reference prompts, logits drift
   recorded, bench numbers with the measurement window, tests (`cargo test
   --release --workspace`), then update `STATUS.md`, the model page,
   `HISTORY/ROUNDS.md` and a `tools/ref/roundNN_handoff.md`.
7. **Record limits**: be explicit about what is not implemented (serve,
   vision, tool parser, long context, MTP) and what is CPU-only.

## 6. Rules for work (optimisation rounds)

- One question per round; measure in the same window (or interleaved A/B);
  report median + spread and note desktop load/VRAM state.
- Correctness before speed: state the reference (host/CPU/oracle), the ids and
  logits comparison, and whether the change is exact or drifts.
- Negative results are results: record them (e.g. GQA-shared attention slower
  on RX 6600M, round 110) and keep the slower path opt-in only.
- Keep tests green; update active docs + archive + handoff in the same round.
- Do not let a capability regress another model: run cross-model smoke tests
  when touching shared kernels/session/CLI code.

## 7. Sequence

M0–M5 milestones: [HISTORY/milestones/](HISTORY/milestones/);
optimization rounds 1–112: [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md); next steps:
[IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md).
