> **ARCHIVED milestone report (M0-M5, historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# M1 results — GGUF, tokenizer, dense Qwen3 bring-up

**Status: complete (dense path; the 30B MoE engine is M3).** Validated on 2026-12-17 on
the dev machine (RX 6600M, `gfx1032`, Windows / Adrenalin 26.11.2) with
`Qwen3-0.6B-Q4_K_M.gguf` (Unsloth, 378 MB). Raw evidence:
[m1_validation.txt](m1_validation.txt) (also `tools/ref/`, gitignored scratch).

## What was built

| crate | contents |
|---|---|
| `inf-gguf` | GGUF v2/v3 mmap reader: metadata values (all 13 types + arrays), tensor table, data slices, ggml type enum (full ID table), block layouts for F32/F16/BF16/I8..I64/Q4_0/Q4_1/Q5_0/Q5_1/Q8_0/Q8_1/Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/Q8_K, reference f32 dequantization for those quants, unit tests. Multi-shard / writing deferred. |
| `inf-model` | `ModelConfig::from_gguf` for `qwen3` / `qwen3moe*` (layers, hidden, ffn, heads, kv-heads, head_dim, rope θ, RMS ε, expert fields, context, vocab, tied embeddings); dense per-layer tensor-role validation (`validate_dense`). MoE role helpers land with M3. |
| `inf-tokenizer` | Byte-level GPT-2 BPE built from GGUF `tokenizer.ggml.*`: Qwen2/Qwen3 pre-tokenizer regex (`fancy-regex`), 151 387 merge ranks, special tokens (GGUF token_type 3 control + 4 user-defined = 26 in Qwen3) matched in raw text before BPE, decode, ChatML helper (`format_chat_qwen3`, thinking on/off). GGUF `chat_template` Jinja rendering deferred to M5 (`minijinja`). |
| `inf-vulkan` | M0 foundation unchanged; `build.rs` now compiles 17 shaders (glslang 16.7.0). |
| shaders | New: `rmsnorm`, `rope` (NeoX rotate-half, in place), `store_vec`, `add_inplace`, `silu_mul`, `attn_decode` (GQA decode, fp32 KV, online softmax, `1/√head_dim`), `gemv_q4_k`, `gemv_q6_k`, `dequant_row_q4k`, `dequant_row_q6k` (embedding row). |
| `inf-kernels` | `FwdKernels`: pipeline handles + binding counts for the M1 kernel set. |
| `inf-engine` | `Engine`: uploads the GGUF tensor data section to one VRAM buffer (M1: weights < 4 GiB), per-layer tensor refs, persistent descriptor sets, f32 activations, fp32 KV cache `[layer][pos][kv_head][head_dim]`, token-by-token forward (embed → RMSNorm → QKV GEMV → QK-norm → RoPE → KV store → decode attention → O-proj + residual → FFN norm → gate/up → SiLU-mul → down + residual → final norm → lm_head tied/untied → logits copy to HOST_CACHED readback buffer), greedy `argmax`, `prefill` / `decode_token`. |
| `inf-cli` | `inf info`, `inf m0`, `inf gguf <model>` (metadata, tokenizer stats, tensor/type table), `inf tok <model> <text>` (round-trip, pieces, `--chat`/`--think`), `inf run <model>` (`--prompt`, `--prompt-ids`, `--max-new`, `--raw`, `--think`, `--ctx`, `--dump-logits`, `--token-ids`). Debug env: `INF_TIMING`, `INF_SKIP_LM`, `INF_GGUF_TENSORS`. |

Qwen3-0.6B Q4_K_M tensor mix: **168 Q4_K + 29 Q6_K + 113 F32** (F32 = norms only).
Tied embeddings → `token_embd.weight` is both embedding table and lm_head.

## Validation

Independent oracle: `scripts/qwen3_ref.py` parses the same GGUF with the `gguf` Python
package, dequantizes with its reference Q4_K/Q6_K code, and runs a numpy Qwen3 forward
(RMSNorm, per-head QK-norm, NeoX RoPE θ=1e6, causal GQA attention with `1/√d`, SwiGLU,
tied lm_head). `scripts/tok_parity.py` compares the Rust tokenizer to the HF
`tokenizer.json` via `tokenizers`.

**Dense forward parity — exact.** Same prompt ids, same GGUF, same greedy step:

| prompt | ours top-5 logits | reference top-5 logits | greedy ids |
|---|---|---|---|
| `[9707]` ("Hello") | 13.489120 / 12.544930 / 12.488946 / 12.482379 / 12.019624 | 13.489120 / 12.544941 / 12.488955 / 12.482384 / 12.019627 | `[397, 522, 1983, 397, 15527, 397, 262, 366]` (identical) |
| `[9707,11,1879,0,576,3974,13876,38835,13]` ("Hello, world! The quick brown fox.") | 15.249184 / 14.921088 / 14.782701 / 14.419029 / 14.349098 | 15.249179 / 14.921086 / 14.782695 / 14.419034 / 14.349091 | `[21927, 11, 1879, 0, 576, 3974]` (identical) |

The 9-token prompt exercises RoPE positions, QK-norm, causal GQA attention, KV cache
and residual paths; single token mostly exercises GEMM/GEMV + norms. Agreement is ~1e-5
(fp32 accumulation order), well inside the parity target. Note the bare "Hello" top-5
(`>Ċ`, `ëħķ`, …) is *correct* — that is what base Qwen3-0.6B predicts for raw text
continuation; it is not garbage and matches the oracle.

**Tokenizer parity — 17/17 exact** vs HF `tokenizers` (`models/ref/tokenizer.json`):
ASCII sentences, contractions (`I'm`, `we'll`, `can't`), multiple spaces, tabs and
newlines, punctuation soup, digits/decimals, CamelCase/snake_case, CJK (Chinese),
Japanese, emoji, and ChatML text containing `<|im_start|>`/`<|im_end|>` special tokens.
Decode round-trips exactly.

**ChatML (thinking off) on the GPU engine** (stops at `<|im_end|>`):

- `What is 2+2?` → `2 + 2 = 4.`
- `Name the capital of France.` → `The capital of France is **Paris**.`
- `Write a haiku about autumn.` → `A world turned to amber.` (24 tokens, coherent)

**Unit tests:** `cargo test -p inf-gguf --release` — 2 passed (f16 round-trip, Q4_K
zero-block dequant).

## Measured performance (Qwen3-0.6B Q4_K_M, 28 layers, hidden 1024, naive M1 kernels)

| metric | value |
|---|---|
| weights upload | 372.7 MiB, single transfer-queue copy |
| prefill (token-by-token) | **~12.5 ms/token (~80 tok/s)**; 19-token ChatML prompt ≈ 237 ms |
| decode step | **~17.3 ms/token (~57 tok/s)** warm (55–71 tok/s across runs) |
| — of which lm_head GEMV (151 936 rows) | ~5 ms |
| — of which logits readback | **0.2 ms** (608 KB) |
| effective density | ~596M params → ~1.2 GFLOP/token → ~95 GFLOPS effective |

These are **bring-up numbers, not the target**: fp32 activations, one token per command
buffer, ~500 pipeline barriers/token, GEMV with only 4 active lanes per wave32 for
`in_dim=1024`, no int8 dot4, no batched prefill. 0.6B is only the kernel-validation
vehicle; the 30B MoE targets (REQUIREMENTS §8) are measured in M3/M4.

## Bugs found and fixed during bring-up

1. **Q6_K scales in the second half** — `scales[]` advance by 8 for each 128-element half
   of a superblock; `gemv_q6_k.comp` and `dequant_row_q6k.comp` missed the `n*8` offset.
   Symptom: garbage logits; both fixed and re-verified.
2. **Missing attention scaling** — decode attention omitted `1/sqrt(head_dim)` (Qwen3
   uses `head_dim**-0.5`). Invisible for a 1-token prompt, critical for multi-token;
   fixed in `attn_decode.comp` and confirmed by the 9-token parity.
3. **Logits readback 35 ms/token** — the readback buffer was `HOST_VISIBLE|HOST_COHERENT`,
   which resolves to memory type[1] (host heap, write-combined): CPU reads of 608 KB
   ran at ~18 MB/s. Type[3] adds `HOST_CACHED`; readback dropped to **0.2 ms**. The
   buffer is also mapped once and kept mapped (no per-token `vkMapMemory`).
4. **~1 s stalls in earlier measurements were a harness artifact** — piping `inf`
   stdout/stderr through PowerShell's `| Select-String` back-pressured the child; with
   file redirection an 80-step prefill probe shows median 14.2 ms, max 16.7 ms, no
   stalls. (Worth remembering for `inf bench` later: always redirect to files.)

## Notes / decisions carried into M2+

- **Readback:** keep host-facing readback buffers `HOST_CACHED|HOST_COHERENT|HOST_VISIBLE`
  and persistently mapped. Plain `HOST_VISIBLE|HOST_COHERENT` is fine for CPU→GPU
  staging (write-combined), not for CPU reads. The M0 device-coherent poll buffer was
  chosen for 4-byte polling; bulk logits/top-k readback should use HOST_CACHED.
- **M1 attention is a placeholder:** fp32 KV, one wave32 workgroup per query head (16 WGs
  for 0.6B), no split-K, no prefill batching. M2 replaces it (quantized/paged KV,
  flash-style prefill, split-K decode, fused RoPE+quant+append) — keep this kernel as
  the reference for small cases.
- **Forward is one command buffer per token with a barrier after every dispatch**
  (~500 barriers/token for 0.6B, i.e., the 12–17 ms includes barrier/launch overhead).
  M2/M3 should batch independent GEMVs (Q/K/V, gate/up) and drop redundant barriers.
- **lm_head / large-output GEMV** needs a better mapping (multi-row per workgroup or
  64-lane; int8 dot4 in M4); 151 936 rows with 4 active lanes costs ~5 ms. A GPU-side
  argmax/top-k kernel is optional now that 608 KB readback is 0.2 ms; for sampling
  (top-k/top-p) either a GPU sampler or a small HOST_CACHED readback is fine.
- **Per-tensor quant dispatch:** the engine supports Q4_K/Q6_K matrices only. Real
  Qwen3-30B-A3B Q4_K_M GGUFs mix Q4_K/Q6_K with some Q5_K/Q8_0/F16 tensors (and MoE
  expert stacks are 3-D `[hidden, ffn, n_experts]`): add Q5_K/Q8_0/Q4_0/Q5_0 and
  F16/F32 matrix GEMV paths when fetching the 30B model in M3. `inf-gguf` already sizes
  and dequantizes Q5_K/Q4_0/Q8_0 etc. on CPU.
- **Weight upload is M1-only:** whole data section in one <4 GiB buffer; M3 introduces
  the resident pool + expert arena/streaming (the 30B model is ~18.5 GB).
- **Chat template:** hardcoded Qwen3 ChatML now; real rendering from GGUF
  `tokenizer.chat_template` with `minijinja` in M5 (template supports tools / thinking).
- 30B model not downloaded yet (fetch e.g. `unsloth/Qwen3-30B-A3B-GGUF` Q4_K_M at M3
  start). `scripts/qwen3_ref.py` needs `pip install gguf numpy tokenizers` (already
  installed on this dev box) and is only for short parity runs (numpy recompute ≈ s/step).

## Next: M2 (attention + KV cache)

Per [IMPLEMENTATION_PLAN.md](../PLAN_OLD.md) M2, with these updates from M1:
1. Paged 64-token KV blocks; `f16` first then `q8` (default) / `q4`; fused RoPE +
   quantize + append kernels; HOST_CACHED mapped readback/metadata buffers.
2. `flash_attn_prefill` (causal, tiled, GQA; 32 KB LDS = 32 KB budget) and split-K
   `flash_attn_decode` + reduce; quantized KV dequant in registers.
3. Batched prefill: chunked token GEMMs (fp32 tiled first; int8 dot4 path in M4) and
   fewer barriers; `inf run` uses the prefill path for prompt processing.
4. Longer-context validation on Qwen3-0.6B: parity vs `qwen3_ref.py` for multi-position
   prompts (e.g., 64–512 tokens, causal attention + KV) and coherence checks; then
   4K/16K attention latency on 0.6B.
5. YaRN scaling >40K (factor 4, original 32768, Qwen3 mscale) — can land M2 or M4.
