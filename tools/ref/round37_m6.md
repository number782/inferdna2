### 2.41 Round 37: speculative rejection sampling + adaptive draft length

**What landed (optional spec-decode items; grep-exact greedy path unchanged).**
- `sampling.rs`: factored the exact filtered/normalized sampler distribution into
  `build_dist(logits, history, params) -> (ids, probs)` and added
  `prob_of`, `residual_dist` (normalized `max(0, q - p)`), `Sampler::sample_dist`
  and `Sampler::next_uniform`. `Sampler::sample` now draws from `build_dist`;
  greedy still consumes no RNG. Penalties / temperature / top-k / top-p / min-p
  semantics are unchanged. New unit test `distribution_and_residual` checks
  softmax normalization, top-p renormalization, full-rejection residual and
  partial-overlap residual.
- `Session::generate`: `spec_active` is now `Prompt => greedy only`,
  `Draft => any sampling when a draft model is loaded`. Non-greedy draft path:
  1. draft model samples each of the k drafts from its filtered distribution p_i
     (separate `Sampler` seeded `seed ^ 0x9E3779B97F4A7C15`), storing p_i;
  2. target `verify_drafts` returns logits after each draft; target distribution
     q_i is built from the logits *before* draft i (the current logits for i=0,
     `lds[i-1]` otherwise) with `history + drafts[..i]`;
  3. accept draft i with probability `min(1, q_i(x)/p_i(x))` using a uniform
     draw from the target sampler;
  4. on the first rejection at i, sample the replacement token from
     `residual_dist(q_i, p_i)`, set accepted count = i; if all k accepted, sample
     the bonus token from the target distribution after the draft block;
  5. the shared emit / KV rollback / target+draft feed tail is the same as the
     greedy path (accepted drafts are fed by verify; the replacement/bonus token
     is decoded into both caches after rollback).
- Adaptive draft length: new `Session.spec_k_cur` starts at `--spec-k` and, after
  each step, grows by 1 (up to `SPEC_MAX_DRAFTS=8`) when the whole block was
  accepted (`r == k`) or shrinks to `max(1, r)` on a rejection; used for prompt
  lookup, greedy draft and rejection sampling, and printed as `k_next` in
  `INF_SPEC_DEBUG=1`. `--spec prompt` remains greedy-only (non-greedy prompt
  mode falls through to the baseline sampling loop, bit-identical to `--spec
  off`).

**Validation.**
- Unit: `cargo test -p inferdna2-engine --lib` → 5 passed (incl.
  `distribution_and_residual`); whole workspace tests pass.
- 0.6B self-draft, greedy, `--spec-k 2`, 12-gen raw `"The capital of France
  is"`: baseline ids `[7407,304,279,1852,3082,438,279,1852,3082,438,279,1852]`
  == `--spec draft` ids (exact). `INF_SPEC_DEBUG`: r=2 k_next=3, r=3 k_next=4,
  r=4 k_next=5 (length grows on full acceptance).
- 0.6B self-draft, non-greedy `--temp 0.8 --top-p 0.9 --top-k 40 --seed 7`,
  12-gen: baseline ids `[7407,304,279,1112,937,23754,785,4226,374,279,6722,315]`;
  rejection-draft ids `[304,279,3082,315,279,32671,62,624,785,32671,62,374]`
  (different RNG stream, valid sample); debug shows r=3,4,3 accepted and
  k_next=4,5,6.
- `--spec prompt --temp 0.8 ...` non-greedy: ids identical to baseline
  `--spec off` (verified equal; prompt lookup inactive for non-greedy).
- Qwen3-30B-A3B-IQ3_XXS target + Qwen3-0.6B-IQ3_XXS draft, greedy 8-gen:
  baseline `[12095,13,15920,315,279,2701,374,279]` == `--spec draft --spec-k 2`
  ids. Real draft acceptance is low (r alternates 0/1), debug shows adaptive
  k 2→1→2→1→2→1.
- Same 30B+0.6B pair, non-greedy `--temp 0.8 --top-p 0.9 --top-k 40 --seed 7`,
  8-gen: output `" Paris. The capital of the United Kingdom"`, ids
  `[12095,13,576,6722,315,279,3639,15072]`; debug shows rejections (r=0 at
  steps 1/3/5) with residual/bonus replacements and k adaptation — the residual
  path is exercised end-to-end without errors.
- Spec remains slower than no-spec on this engine (small-m verifier; §2.28), so
  `--spec` stays opt-in/off by default. Greedy output remains exact vs `--spec
  off` for both prompt and draft modes.

**Flags:** `--spec off|prompt|draft|auto`, `--draft`, `--spec-k` (initial draft
length 1..8; now adaptive up to 8), `--spec-ngram`; `--spec prompt` greedy-only;
non-greedy drafting uses rejection sampling. `INF_SPEC_DEBUG=1` prints r/next/
k_next. MTP/DFlash-style drafters and faster verification remain future work.

'''
