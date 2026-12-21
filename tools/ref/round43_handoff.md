# Round 43 handoff (boundary snapshot retention across full reuse / prefix restores)
## Done (round 43)
- Bug: identical-prompt request restored prefill snapshot and cleared all
  boundary snapshots; next chat extension found no snapshot at header LCP and
  reset to 0. Mid-prompt restores also dropped prefix boundaries.
- Fix in Session::generate: select candidate by index; keep boundary snapshots
  (logits empty) with pos <= reuse; if full prompt reuse, keep all inside prompt;
  merge preserved with newly captured suffix boundaries, sort by pos, dedup,
  keep last 4.
- Validation (greedy /v1/chat/completions, ctx 512, 3-turn hi/2+2/3+3 + identical
  turn3 + turn4 4+4):
  * dense: cached 0/9/34; identical turn3 62/0, 0 ms prompt, 241 ms gen; turn4
    58/28, 904 ms prompt, reply "4 + 4 = **8**" (was reset 0/86 ~2.6s).
  * qwen35moe: cached 0/199/222; identical turn3 242/0, 0 ms prompt, 76 ms gen
    (26.5 t/s); turn4 244/20, 912 ms prompt, 88 ms gen, reply "8.".
  * turns 1-3 replies unchanged; all ids/text as before.
- Docs: M6 2.47 (flags 2.48), validation round43, README, ARCH, REQ, PLAN.
- Build clean; tests pass (gguf 4, engine 5, serve 2, tokenizer 1).
## Next
- Final validation/benchmark refresh for goal closure (reference parity checks,
  docs consistency, flag help, processes/ports clean).
- Optional if time: MTP blk.40/32, qwen4exp inference, qwen35moe overlap/grouped
  prefill, snapshot COW/ring, qwen35 dense batched prefill.
## Notes
- Boundary snapshots have empty logits; prefill/end snapshots carry logits.
  Selection order end -> prefill -> boundary; snapshot at prompt.len() requires
  non-empty logits.
- Preserved boundary snapshots are only those <= reuse; beyond-prefix ones are
  dropped (new prompt suffix may differ).
- Test servers stopped (ports 8086/8087).
