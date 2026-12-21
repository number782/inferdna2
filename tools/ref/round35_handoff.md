# Round 35 handoff (hybrid prompt-prefix reuse via full state snapshots)
## Done (round 35)
- Runner: supports_state_snapshot/snapshot_state/restore_state. Qwen35Engine and
  Qwen35MoeEngine: snap_buf (host-visible coherent staging, size max(conv,
  delta, full KV slot)); snapshot_state/restore_state.
- lib.rs snapshot helpers: snapshot_state_impl/restore_state_impl + snap_*
  (magic 0x53333551 "Q35S"; header [magic,pos,n_slots,kv_n,conv_elems,
  delta_elems]; per full-attn slot: used K then V region (pos*kv_n f32 at
  slot*max_ctx*kv_n); then conv_state, delta_state). COMPUTE->TRANSFER barrier
  before save copies; TRANSFER->COMPUTE after restore; restore validates layout,
  size, pos<=max_ctx.
- Session: field state_snapshot: Option<(u32, Vec<u8>)>; saved after each
  generate at runner.pos(); cleared on reset/error; reuse: if snapshot pos ==
  reuse and runner supports -> restore_state; hybrid arch without restore forces
  reuse=0 (reset); CPU Qwen35Cpu has no snapshot. Snapshot stored in host RAM
  (qwen35moe at pos 12 ~70 MiB: delta 63 + conv 2.9 + KV ~4).
- Serve validation (greedy, /v1/completions, ctx 128):
  * Qwen3.5-4B dense: req1 5 tok 8 gen " Paris.\nA. True\nB", 158 ms prompt;
    req2 13 tok (prev fed 12 + B) 4 gen ". False\nAnswer", 12 cached/1 new,
    34 ms prompt (vs 158 ms for 5), 102 ms gen; cached_tokens=12.
  * qwen35moe: req1 5 tok 8 gen " Paris.\nThe capital of France is", 808 ms
    prompt, 636 ms gen; req2 13 tok (prev fed 12 + " is") 8 gen " Paris.\nThe
    capital of France is", 12 cached/1 new, 68 ms prompt, 483 ms gen (16.6 t/s);
    outputs match un-cached greedy continuation.
- Docs: M6 2.39 (flags 2.40), validation round35, README, ARCH, REQ, PLAN.
- Build clean; tests pass.
## Next
1. Last architecture: qwen4exp + split-GGUF. Still multi-round; start with
   multi-shard Gguf loader + BF16 deq/gemv + tensor scoping; reference
   S:\tandem.cpp\src\models\qwen4exp.cpp (1653 lines); WSL llama-completion in
   /mnt/s/tandem.cpp/build/bin may support qwen4exp for oracle runs.
2. MTP blk.40 (qwen35moe) / blk.32 (qwen35): Q3_K expert kernels + batched
   verify path needed for speedup.
3. Optional: qwen35moe copy/compute overlap or grouped prefill; snapshot for
   identical-prompt reuse or multiple snapshots/disk; spec rejection/draft
   calibration; ERNIE/IQ CPU-share AVX2.
## Notes
- Exact-position snapshot only; identical prompt (reuse=len-1) won't match.
- CPU fallback still rebuilds from 0 even if snapshot absent.
- Test servers killed after validation (ports 8098/8099).
