# Round 44 handoff (help refresh + final validation matrix)
## Done (round 44)
- main.rs print_help updated: gguf split sets; run/chat/bench arch list; --spec
  prompt greedy-only + draft rejection sampling; --spec-k adaptive; qwen35moe
  INF_Q35MOE_CACHE_MB note; bench spec stats; --max-new; environment section.
- Fresh validation matrix:
  * dense qwen35 8-gen raw: ids [11751,13,198,32,13,2912,198,33], prompt 158.0 ms
    (31.6 t/s), gen 239.5 ms (33.4 t/s, 29.9 ms/tok).
  * qwen35moe 16-gen raw: ids [11751,13,198,760,6511,314,9338,369] x2, prompt
    848.2 ms, gen 1345.0 ms (11.9 t/s, 84.1 ms/tok).
  * qwen35moe p2 8-gen: ids [561,3841,13477,37550,33075,888,279,15217], prompt
    4432.8 ms (12.2 t/s), gen 457.3 ms (17.5 t/s, 57.2 ms/tok) [range 426-457
    ms / 17.5-18.8 t/s across runs].
  * 30B IQ 8-gen greed: baseline ids [12095,13,15920,315,279,2701,374,279],
    prompt 258.2 ms, gen 313.0 ms (25.6 t/s, 39.1 ms/tok); draft spec (0.6B,
    spec-k 2 adaptive) ids identical, prompt 267.4 ms, gen 970.7 ms (8.2 t/s),
    drafted 8 accepted 3 (37.5%).
  * bench 0.6B p2 54-tok 16-gen --spec prompt --spec-k 4: drafted 6, accepted 4
    (66.7%).
- cargo test --workspace passes; cargo build --release clean.
- Docs: M6 2.48 (flags 2.49), validation round44, README, ARCH, REQ, PLAN.
## Goal status
- Mandatory objective items complete: Stage-0 spikes; spec v1 + rejection
  sampling + adaptive draft length + CLI/bench; CPU-share; rename; docs/tests.
- Architecture as time allows: qwen35 dense, qwen35moe Vulkan + LRU cache +
  one-submit pipeline, hybrid snapshots (dual + chat headers + retention + fast
  buffering), real chat template, split-GGUF loader, cache cap resilience.
- Not implemented: MTP blk.40/blk.32; qwen4exp inference (split loader/tokenizer
  only); qwen35moe overlap/grouped prefill. These are the honest remaining gap.
## Next
- Consider closing the goal (objective achieved for mandatory + delivered
  architecture; remaining stretch items beyond reasonable scope/time), or use
  remaining rounds for incremental stretch work if desired.
