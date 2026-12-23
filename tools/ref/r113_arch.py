# Round 113: refresh ARCHITECTURE header/layout and stale references.
p = 'docs/ARCHITECTURE.md'
s = open(p, encoding='utf-8').read()
old = '''# Architecture proposal

Engine name: `inferdna2` (working name). Target: RX 6600 XT / `gfx1032` only.
'''
new = '''# Architecture

Engine name: `inferdna2`. Target: RX 6600 XT / `gfx1032` only.

> **Current design reference.** This page keeps the stable engine design
> (crates, Vulkan layer, cache/scheduler, KV/attention, kernels, server,
> performance model). Round-by-round engineering detail and measurements are
> in [HISTORY/ROUNDS.md](HISTORY/ROUNDS.md) / [HISTORY/M6_ROUNDS.md](HISTORY/M6_ROUNDS.md);
> decisions are compacted in [DECISIONS.md](DECISIONS.md) (full text:
> [HISTORY/ADR_LOG.md](HISTORY/ADR_LOG.md)); current numbers:
> [STATUS.md](STATUS.md) and [MODELS/](MODELS/). Some narrative passages
> below still cite round numbers for context.
'''
assert old in s
s = s.replace(old, new, 1)

old = '''  crates/
    inferdna2-gguf/     GGUF v3 reader: mmap, handlers, shards, tensor table, quant block sizes
    inferdna2-tokenizer/ BPE from GGUF metadata, special tokens, chat template (minijinja)
    inferdna2-model/    qwen3_moe config, tensor-role mapping, quant descriptors, dims
    inferdna2-vulkan/   ash context, device/queue selection, allocator, command ring,
                  pipelines, timeline semaphores, readback, shader modules
    inferdna2-kernels/  GLSL sources + build.rs (glslc) + Rust launch wrappers
    inferdna2-engine/   weight store, expert cache + scheduler, KV cache, forward pass
                  (grouped/chunked MoE prefill, decode), sampler, calibration/profiles
    inferdna2-serve/    OpenAI-compatible HTTP server (std::net threads + single-flight
                  engine worker; SSE streaming), shared Session/generation layer
    inferdna2-cli/      `inferdna2` binary: info | run | chat | serve | bench | calibrate | profile
  shaders/        *.comp / *.glsl sources; build.rs compiles to SPIR-V, embeds bytes
  docs/
  tests/          parity harness, quant reference vectors, tokenizer vectors
```'''
new = '''  crates/
    inf-gguf/           GGUF v3 reader: mmap, handlers, shards, tensor table, quant block sizes,
                        dequant (incl. IQ/PTQ1_0)
    inferdna2-tokenizer/ BPE/SentencePiece, pre-tokenizers (qwen35/qwen4/inkling2), special
                        tokens, chat templates (minijinja + fallbacks)
    inferdna2-model/    per-arch configs (qwen3, qwen3moe, ernie4_5-moe, qwen35, qwen35moe,
                        muse-glimmer, qwen4exp, inkling2_loop), tensor-role mapping, prism
    inferdna2-vulkan/   ash context, device/queue selection, allocator, command ring,
                        pipelines, timeline semaphores, readback, shader modules
    inferdna2-kernels/  Rust launch wrappers for shaders/*.comp
    inferdna2-engine/   weight store, expert cache + scheduler, KV/QSA state, per-model
                        GPU/CPU engines (qwen35, qwen4_gpu, muse, femto_cpu), Runner,
                        snapshots, sampler, calibration/profiles
    inferdna2-serve/    OpenAI-compatible HTTP server (std::net threads + single-flight
                        engine worker; SSE streaming), shared Session/generation layer
    inferdna2-cli/      `inferdna2` binary: info | m0 | gguf | q4 | flow | tok | run | chat |
                        bench | calibrate | serve
  shaders/          *.comp sources; build.rs compiles to SPIR-V with tools/glslang, embeds bytes
  docs/             active docs + MODELS/ + HISTORY/ archive (see docs/INDEX.md)
  tools/ref/        round handoffs, research reports, oracle artefacts (local-only subdirs)
  models/           local small test GGUFs (untracked); larger models live under S:\\qwen4 (untracked)
```'''
assert old in s
s = s.replace(old, new, 1)

s = s.replace('KV cache for `--ctx` and `--kv` format (table in REQUIREMENTS §7).',
              'KV cache for `--ctx` and `--kv` format (see [STATUS.md](STATUS.md#memory--capacity-notes) / [MODELS/](MODELS/)).')
s = s.replace('M6_RESULTS 2.28, m6_validation', 'M6_ROUNDS 2.28, M6_VALIDATION')
s = s.replace('see M6_RESULTS 2.30', 'see M6_ROUNDS 2.30')
s = s.replace('M6_RESULTS §5', 'M6_ROUNDS §5')
s = s.replace('M6_RESULTS', 'M6_ROUNDS')
s = s.replace('m6_validation', 'M6_VALIDATION')
open(p, 'w', encoding='utf-8', newline='').write(s)
print('architecture refreshed')
