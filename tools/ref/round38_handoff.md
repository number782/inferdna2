# Round 38 handoff (dual-snapshot hybrid prompt reuse)
## Done (round 38)
- Session StateSnapshot { pos, data, logits }; fields prefill_snapshot,
  end_snapshot (replaced state_snapshot). prefill_snapshot saved after prefill
  when runner.pos()==prompt.len(); end_snapshot saved at generate end
  (runner.pos(), runner.logits()).
- Generate reuse: lcp = common_prefix_len(kv_tokens,prompt); if hybrid and lcp>0
  and runner.supports_state_snapshot(): try end_snapshot then prefill_snapshot;
  restore when pos==lcp or pos==legacy reuse; set reuse=pos; if reuse==prompt.len()
  skip prefill and use stored logits; else prefill suffix. Hybrid mismatch ->
  reuse=0 reset. Both snapshots cleared on reset/error.
- Serve validation (greedy, ctx 128):
  * dense qwen35 port 8097: req1 5tok 0 cached/5 new 158 ms; req2 identical
    5 cached/0 new 0 ms prompt, same output; req3 13tok 12 cached/1 new 34 ms,
    ". False\nAnswer"; req4 identical 13 cached/0 new 0 ms, same output.
  * qwen35moe port 8096: req1 5tok 829 ms, 651 ms gen (12.3 t/s); req2
    identical 5 cached/0 new 0 ms, 255 ms gen (31.4 t/s); req3 13tok 12 cached/
    1 new 69 ms, 490 ms gen (16.3 t/s); req4 identical 13 cached/0 new 0 ms,
    255 ms gen (31.4 t/s); outputs identical.
- Docs: M6 2.42 (flags 2.43), validation round38, README, ARCH, REQ, PLAN.
- Build clean; tests pass (gguf 3, engine 5, serve 2, tokenizer 1).
## Next
- MTP blk.40/32 (needs Q3_K kernels for moe, MTP chain + batched verify);
  qwen4exp + split-GGUF (large multi-round; multi-shard loader + BF16 + mHC/PLE/
  QSA indexer/IQ1_M/IQ2_XXS).
- Optional: qwen35moe copy/compute overlap or grouped prefill; snapshot memory
  cap / disk persistence / arbitrary-position rollback; docs/tests refresh.
## Notes
- Restore time is before prefill timer (so prefill_ms can be 0 ms while request
  latency includes restore/snapshot); full-reuse path still re-saves prefill
  snapshot after using it.
- Snapshot candidate match uses lcp, which can equal prompt.len() for identical
  or prefix prompts; stored logits are valid only when reuse==prompt.len().
- Test servers killed after validation (ports 8096/8097).
