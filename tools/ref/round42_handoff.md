# Round 42 handoff (qwen35moe cache cap resilience)
## Done (round 42)
- qwen35moe.rs: cache request reduction (4 GiB u32 offset cap loop) and alloc
  failure retry now subtract 256 MiB per step (down to 8-slot min), not /=2.
- Logs requested→effective when capped; cache line reports effective value.
- Validation (p2 55-token, greedy 8-gen):
  * before: 4608 -> 2304 MiB (49 slots) 515.6 ms / 15.5 t/s; 5120 -> 2560 MiB
    (54 slots) 493.5 ms / 16.2 t/s.
  * after: 4352/4608/5120 -> 4096 MiB (87 slots, 4078.1 MiB); gen 427.8-429.5 ms
    (18.6-18.7 t/s, 53.5-53.7 ms/tok), prompt 4464-4564 ms (12.1-12.3 t/s); ids
    [561,3841,13477,37550,33075,888,279,15217].
- 4096 is effective max due 4 GiB 32-bit table offsets; >4096 would need 64-bit
  offset layout (could allow ~4.5 GiB if VRAM allowed; 8GB card with 2036 MiB
  resident may allow slightly more, but offset cap blocks it).
- Docs: M6 2.46 (flags 2.47), validation round42, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Next
- Final validation / benchmark refresh for goal closure: rerun key reference
  comparisons (qwen35 8-gen ids, qwen35moe p2/16-gen ids, 30B Q4_K_M/Q6_K etc.),
  check docs consistency, `--help`, ports/processes clean.
- Optional if time: MTP (dense blk.32 reference mapped; needs MTP KV context),
  qwen4exp inference (split loader + tokenizer done; engine huge), qwen35moe
  overlap/grouped prefill.
## Notes
- Windows desktop/other GPU use can reduce free VRAM; allocation retry keeps
  model load robust.
- Test servers stopped; no inferdna2 left running.
