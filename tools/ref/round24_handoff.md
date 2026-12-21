# Round 24 handoff (spec v1 done; spikes measured; next = CPU-share / archs)

## Done this round (code current, release build clean, workspace tests pass)
- Engine: SPEC_MAX_DRAFTS=8; capture buffers [8][vocab] f32 + set_head_cap; dense
  Engine::verify_drafts and MoeEngine::verify_drafts (Qwen3 grouped + ERNIE grouped,
  sequential grouped path, rmsnorm count=m + dispatch_gemm head, host copy);
  Runner::verify_drafts. Existing head paths unchanged (`capture_logits` flag).
- Session: SpecMode{Off,Prompt,Draft,Auto}; prompt_lookup_draft; dense draft model
  loaded before target (target auto-fit reacts), tokenizer probes, draft KV synced
  on prefill reuse/decode/rollback; greedy verify loop with per-token stop handling,
  kv_tokens tracks exact KV; baseline path unchanged (draft synced if loaded).
  GenResult.spec_drafted/spec_accepted.
- CLI: --spec/--draft/--spec-k/--spec-ngram (aliases), help, logs, bench JSON.
  INF_SPEC_DEBUG=1 per-step diagnostics.
- Tests: inf-serve spec_tests 2/2 (prompt_lookup_draft).
- Docs: M6_RESULTS §2.28 + §3.5, m6_validation round 24, ARCHITECTURE §6.5 +
  performance revisions, README, REQUIREMENTS, IMPLEMENTATION_PLAN.

## Measured results (same GPU window; ctx4096 kv f16 unless noted)
- 30B IQ p2 64-gen draft k=4: baseline 30.7 t/s (2085 ms, 32.6 ms/tok, 54 slots,
  hit 86.2%) vs draft 13.8 t/s (4632 ms, 72.4 ms/tok, 45 slots, hit 82.3%,
  accepted 50/55=90.9%). ids identical. Per 5-token step: draft 25-29 ms,
  verify 249-270 ms, rest 35-38 ms. verify chunk m=4 profile: attn+router 42.7 ms,
  FFN+copies 264.6 ms, uploaded 590 MB (DMA ~88 ms).
- 30B IQ p2 16-gen prompt: 28.7 -> 17.3 t/s.
- dense 0.6B numeric 32-gen prompt: 146.2 -> 92.0 t/s (drafted 41, accepted 22).
  dense 0.6B repeated-sentence 64-gen: 145.3 -> 114.5 t/s (34/11). verify m=4 24.2 ms.
- ERNIE numeric 24-gen prompt (no profile): 25.4 -> 11.7 t/s (28 drafted, 16
  accepted, 57.1%); ids identical.
- Bench matrix 3 runs ctx4096 f16:
  30B IQ p2 warm median prefill 750.3 ms (73.3 t/s), gen 30.27 t/s (33.1 ms);
  p8 1323.9 ms (163.9 t/s), gen 30.37 t/s (32.9 ms).
  ERNIE (no profile, 34 slots) p2 warm 1076.5 ms (52.0 t/s), gen 17.98 t/s
  (55.6 ms), hit 66%; p8 1624.2 ms (134.2 t/s), 16.80 t/s (59.5 ms), hit 66.2%.
  ERNIE overall hit 61.7%, 79.2 MB per processed token (25.6 ms/tok gpu);
  table MB/tok 216-286 (includes prefill bytes).
- Bench hygiene: reset() does not clear expert cache -> run 0 cold; MB/tok column
  includes prompt bytes. Q4_K_M bench failed this window in slot auto-fit (40->39
  then 11 KiB host alloc); earlier baseline 16.9 t/s p2.
- CPU Q4_K AVX2 spike (tools/ref/cpu_spike_avx2.rs; 6.9 GB/s upload):
  1T 0.593/1.449 ms (30B/ERNIE expert) vs 0.385/0.962 upload (1.5x slower).
  Batched 16/8 experts: 2T 0.31/0.81 (0.81/0.84x), 4T 0.17/0.42 (0.44x),
  8T 0.14/0.35 (0.36-0.37x upload). Scalar Q4_K 7.4x slower.

## Decision / next
- Spec v1: correct, opt-in, default off. Do NOT sink more time into small-m
  prefill verify for MoE; needs decode-shaped/fused verifier or MTP/DFlash.
- CPU-share spike is positive only with persistent multi-thread pool + batching:
  candidate design (next):
  * Agent CpU supports Q4_K + Q6_K first (covers Qwen3-30B Q4_K_M experts:
    gate/up Q4_K, down Q6_K); ERNIE experts are mixed IQ3_S/IQ3_XXS/IQ4_XS/Q4_K
    -> add CPU IQ kernels or only share layers whose 3 expert tensors are
    supported (check per-layer types from MoeLayer).
  * Per layer decode: router already read back to host; also copy hidden x
    (h*4 = 8-10 KB) to pinned host with the same readback; after routing, submit
    GPU FFN compute for hits (+ uploaded unsupported/overflow misses) async; CPU
    pool computes assigned missed experts from host arena/mmap (gate/up/down,
    Q4_K/Q6_K AVX2 kernels) into h-vector; upload CPU partial (8-10 KB) and add
    on GPU before next layer; next layer can start after add. Need per-layer
    hidden copy + add kernel + sync; overlap CPU batch with GPU.
  * Start with all misses of a layer on CPU when layer types supported and
    miss count >= ~3; fallback upload otherwise; env/flag to set CPU fraction and
    threads; measure ERNIE (upload-bound) and Q4_K_M.
- Architecture work after CPU-share: qwen35moe (hybrid SSM/attention, 256
  experts, MTP) and qwen4exp/split-GGUF. Local models in S:\qwen4 (check names).
- Docs links: M6_RESULTS §2.28/§3.5, m6_validation round 24, ARCH §6.5.

## Artifacts
- tools/ref/round24_m6.md, round24_matrix.md, round24_handoff.md
- tools/ref/cpu_spike.rs, cpu_spike_avx2.rs (+ exes/err)
- tools/ref/bench_q30iq.*, bench_ernie.*, bench_q30q4*.{out,err}
- tools/ref/sp_* (spec debug/bench), v_* (validation), dense*.{out,err}
