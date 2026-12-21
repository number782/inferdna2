# Round 37 handoff (spec rejection sampling + adaptive draft length)
## Done (round 37)
- sampling.rs: build_dist(logits, history, params) -> (ids, probs) exact
  filtered/normalized distribution; greedy returns single argmax prob 1 and
  consumes no RNG; prob_of; residual_dist (normalized max(0,q-p), fallback q);
  Sampler::sample_dist, Sampler::next_uniform; sample() uses build_dist.
  New unit test distribution_and_residual.
- Session::generate: spec_active: Prompt => greedy only, Draft => any sampling
  when draft present. Non-greedy Draft path: draft sampler seeded
  seed^0x9E3779B97F4A7C15; store p_i per drafted pos; target q_i from logits
  before draft i (logits / lds[i-1]) with history+drafts[..i]; accept
  min(1,q/p) with target sampler uniform; rejection -> residual max(0,q-p);
  all accepted -> bonus from target q_k; shared emit/rollback/feed tail.
- Adaptive draft length: Session.spec_k_cur starts --spec-k (1..8); after step
  r==k -> min(k+1,8), else max(1,r); used for prompt/greedy/rejection; debug
  k_next. --spec prompt non-greedy falls back to baseline loop exactly.
- Validation:
  * cargo test -p inferdna2-engine --lib: 5 passed; workspace tests pass.
  * 0.6B self-draft greedy --spec-k 2 12-gen: ids == baseline
    [7407,304,279,1852,3082,438,279,1852,3082,438,279,1852]; debug k 2->3->4->5.
  * 0.6B self-draft non-greedy temp .8 top-p .9 top-k 40 seed 7 12-gen:
    baseline [7407,304,279,1112,937,23754,785,4226,374,279,6722,315];
    rejection [304,279,3082,315,279,32671,62,624,785,32671,62,374]; k 3->4->5->6.
  * --spec prompt non-greedy == baseline ids.
  * 30B IQ + 0.6B draft greedy 8-gen: baseline == draft ids
    [12095,13,15920,315,279,2701,374,279]; r 0/1 alternate, k 2->1->2->1->2->1.
  * 30B IQ + 0.6B draft non-greedy temp .8 seed 7 8-gen:
    " Paris. The capital of the United Kingdom" ids [12095,13,576,6722,315,
    279,3639,15072]; debug r=0 rejections + k adaptation -> residual exercised.
- Docs: M6 2.41 (flags 2.42), validation round37, README spec paragraph + status,
  ARCH, REQ, PLAN.
## Next
- MTP blk.40 (qwen35moe) / blk.32 (qwen35): Q3_K expert kernels + nextn
  weights; needs batched verify for speedup (token-by-token verify gives none).
- qwen4exp + split-GGUF: still the large multi-round item (mHC/PLE/QSA indexer/
  IQ1_M/IQ2_XXS/BF16; 2 shards; qwen4exp.cpp 1653 lines). Start with multi-shard
  Gguf loader + BF16 kernels.
- Optional: qwen35moe copy/compute overlap or grouped prefill; snapshot for
  identical-prompt reuse; benchmark docs/tests refresh.
## Notes
- Non-greedy draft outputs differ from --spec off (different RNG stream) but
  both are valid samples; greedy must stay exact.
- spec_k_cur persists across generate() calls in a Session (starts at --spec-k).
- Spec remains slower than baseline; default off.
