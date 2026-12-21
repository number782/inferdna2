# Round 39 handoff (multi-turn chat reuse via assistant-header boundary snapshots)
## Done (round 39)
- assistant_header_ends(tok,prompt) scans for tok.encode("<|im_start|>assistant\n")
  = [248045,74455,198]; returns positions after headers.
- Runner::prefill_with_snapshots(ids, snap_after): Qwen35Engine/Qwen35MoeEngine
  save snapshot_state() after selected processed counts (<n); returns
  [(abs pos, bytes)]; other backends ignore snapshots.
- Session.boundary_snapshots (<=4, no logits) from suffix prefill; candidate
  order end -> prefill -> boundary; snapshot at prompt.len() must carry logits
  (prefill/end); all cleared on reset/error/replaced.
- Serve validation (greedy /v1/chat/completions, ctx 512):
  * dense qwen35 port 8094 3-turn chat hi / 2+2 / 3+3:
    t1 13 prompt 0 cached/13 new 735 ms prompt 240 ms gen (33.3 t/s) "Hello! How
    can I help you today"; t2 38 prompt 9 cached/29 new 1239 ms, "2 + 2 = **4**";
    t3 62 prompt 34 cached/28 new 1228 ms, "3 + 3 = **6**" (earlier 0-cached
    1928 ms).
  * qwen35moe port 8093 same chat (real 192-token template):
    t1 192 prompt 0 cached 11730 ms prompt 386 ms gen (18.2 t/s) "Hi. What do
    you need?"; t2 220 prompt 199 cached/21 new 1503 ms prompt 110 ms gen "4.";
    t3 242 prompt 222 cached/20 new 1352 ms prompt 88 ms gen "6.".
- Docs: M6 2.43 (flags 2.44), validation round39, README, ARCH, REQ, PLAN.
- Build clean; tests pass (gguf 3, engine 5, serve 2, tokenizer 1).
## Next
- MTP blk.40/32; qwen4exp + split-GGUF; qwen35moe overlap/grouped prefill.
- Optional: batch snapshot save/restore to cut per-request overhead (currently
  one submit per region: ~18 for dense; boundary capture ~100-250 ms);
  cap boundary snapshots by bytes; preserve boundary snapshots across a
  full-reuse identical request (currently cleared when prefill is skipped).
## Notes
- Boundary snapshots only at assistant-header ends; lcp must equal one of those
  positions (or end/prefill snapshot positions) to restore.
- Snapshot capture during suffix prefill counts in prompt_ms; restore and
  prefill/end snapshot saves are outside the timer.
- Test servers stopped (ports 8093/8094).
