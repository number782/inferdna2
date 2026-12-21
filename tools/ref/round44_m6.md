### 2.48 Round 44: help refresh + final validation matrix

**Help refresh (`print_help`).** The CLI help now matches the current feature
set: `gguf` covers split GGUF sets; `run`/`chat`/`bench` list all supported
architectures (`qwen3`/`qwen3moe`/`ernie4_5-moe`/`qwen35`/`qwen35moe`); `--spec`
documents prompt-lookup greedy-only fallback and draft-mode rejection sampling
for non-greedy; `--spec-k` documents the adaptive schedule; `--expert-cache-mib`
notes qwen35moe's `INF_Q35MOE_CACHE_MB` default 4096 / 4 GiB offset max / 256 MiB
step reduction; bench-specific help notes spec rows/`[spec]` summary; an
`environment` section lists the main knobs (`INF_Q35MOE_CACHE_MB`,
`INF_QWEN35_CPU`, `INF_SNAP_DEBUG`, `INF_SPEC_DEBUG`, `INF_CPU_SHARE_DEBUG`,
`INF_MOE_PROF`, ...). No inference behavior changed in this round.

**Fresh validation matrix (current release binary).**
- Qwen3.5-4B dense, raw `"The capital of France is"`, 8-gen, ctx 256:
  ids `[11751,13,198,32,13,2912,198,33]` (`" Paris.\nA. True\nB"`), matching the
  round-31 llama/CPU parity; prompt 158.0 ms (31.6 tok/s), gen 239.5 ms
  (33.4 tok/s, 29.9 ms/tok).
- qwen35moe 35B-A3B (cache 4096 MiB / 87 slots/layer):
  - 16-gen raw: ids `[11751,13,198,760,6511,314,9338,369]` repeated twice (exact
    vs llama b13413); prompt 848.2 ms (5.9 tok/s), gen 1345.0 ms (11.9 tok/s,
    84.1 ms/tok).
  - p2 55-token prompt 8-gen: ids `[561,3841,13477,37550,33075,888,279,15217]`;
    prompt 4432.8 ms (12.2 tok/s), gen 457.3 ms (17.5 tok/s, 57.2 ms/tok). Same
    config ranged 426–457 ms / 17.5–18.8 tok/s across runs (thermal/desktop
    variance); ids stable.
- Qwen3-30B-A3B-IQ3_XXS baseline vs `--spec draft` (Qwen3-0.6B-IQ3_XXS draft,
  `--spec-k 2`, adaptive, greedy), 8-gen, `--expert-cache-mib 3500`:
  - baseline: `" Paris. Which of the following is the"`, ids
    `[12095,13,15920,315,279,2701,374,279]`, prompt 258.2 ms (19.4 tok/s),
    gen 313.0 ms (25.6 tok/s, 39.1 ms/tok).
  - spec draft: identical ids (greedy-exact), prompt 267.4 ms, gen 970.7 ms
    (8.2 tok/s, 121.3 ms/tok); `[spec] drafted 8 tokens, accepted 3 (37.5%)`.
    Spec remains slower than baseline with the small-m verifier (opt-in).
- `inferdna2 bench` with `--spec prompt --spec-k 4` on Qwen3-0.6B, 54-token p2
  prompt, 16-gen: rows report ptok/gtok and the summary prints
  `[spec] drafted 6 tokens, accepted 4 (66.7%) over 16 generated` (bench spec
  exposure confirmed end-to-end).
- `cargo test --workspace` passes (14 test binaries; unit tests: engine 5,
  gguf 4, serve 2, tokenizer 1; others 0). `cargo build --release` clean.

**Remaining (honest).** MTP heads/draft (`qwen35moe blk.40`, dense `blk.32`) and
qwen4exp inference (split-GGUF loader/tokenizer only; needs mHC, PLE, QSA
indexer, BF16 GEMM, IQ1_M/IQ2_XXS/IQ2_XS expert kernels) are not implemented;
qwen35moe transfer/compute overlap and grouped prefill are not implemented.
All mandatory roadmap items (Stage-0 spikes, speculative decoding v1 incl.
rejection sampling + adaptive draft length + bench/CLI exposure, CPU-share,
rename, docs/tests) are complete.

'''
