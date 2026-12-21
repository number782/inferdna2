# Round 25 handoff (CPU-share Q4_K/Q6_K done; IQ/ERNIE deferred; archs next)

## Done (round 25)
- `--cpu-share <threads>` (0=off default): CPU-share missed MoE experts on
  Q4_K/Q6_K layers. `cpu_share.rs`: AVX2+FMA/scalar Q4_K/Q6_K dot kernels,
  persistent per-worker-channel pool, row-split GateUp/Down tasks.
- MoeEngine: CPU-readable arena pointers (imported+fallback), xn host copy in
  append_pre_attn, `resolve_and_stage_ex` (CPU misses = no slot/upload, counted
  as miss; default INF_CPU_SHARE_MIN=2, MAX=1; env overrides), stats
  cpu_experts/cpu_ms, `set_add_cpu` + cpu_dx host/dev buffers.
- Qwen3 `decode_token_qwen_cpu_share`: async GPU FFN -> CPU pool -> fence ->
  fold/upload h-float partial -> x += partial -> next pre_attn/head. If no
  Q4_K/Q6_K layer: auto-disable + normal decode path.
- Measured Qwen3-30B-A3B-Q4_K_M p2 ctx4096 q8 cache3500 64-gen:
  baseline 5864.5 ms (91.6 ms/tok, 24507 MB upload, hit 62.5%) ->
  `--cpu-share 4` 4009.6-4053.6 ms (62.7-63.3 ms/tok, **1.45-1.46x**, 18991 MB
  upload, hit 62.4%), greedy ids identical (64/64); CPU 2045 experts,
  1454-1478 ms wall overlapped.
- Policy: all-miss CPU is slower (16-gen 80.7 ms/tok); cap1/min2 best
  (56.4-57.3 ms/tok vs 63.8 baseline at 16-gen). CPU expert ~0.67 ms wall vs
  0.42 ms upload; only capped share hides under GPU.
- Kernel tests q4k/q6k AVX2 vs scalar pass; workspace tests pass.

## Deferred / caveats
- IQ CPU kernels (IQ3_XXS/IQ3_S/IQ4_XS scalar) + `decode_token_ernie_cpu_share`
  are in the tree but **unreachable**: supported() = Q4_K/Q6_K only. First
  ERNIE attempt gave wrong greedy ids and ~12 ms/expert wall (4.7 vs 17.3 t/s);
  need per-expert reference validation (likely IQ dot formula or ERNIE loop
  ordering) + AVX2 IQ kernels, then re-enable.
- Q4_K_M needs `--expert-cache-mib 3500` (24 slots, 2 buffers) in this window;
  default 5632 auto-fit fails (40->39 slots then 11 KiB host alloc) as in r24.
  ERNIE default 34 slots also hit it on retry; cache4000 (27 slots) works.
- CPU-share path disables decode transfer-overlap for all layers (sequential
  per-layer pipeline). Could optimize dispatch overhead later.
- Q4_K_M FP: CPU vs GPU summation order differs; ids matched on p2 64-gen but
  not claimed bitwise for arbitrary near-ties.

## Next
1. Validate/vectorize IQ CPU kernels + ERNIE CPU-share (ERNIE is most
   upload-bound: 5.21 MiB experts, no profile at S:\qwen4; ~216-255 MB per
   generated token incl prompt).
2. Architecture work: qwen35moe/MTP (`S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf`
   12.67 GB likely qwen35moe; check arch/tensors with `inf gguf --verbose`),
   and qwen4exp/split-GGUF (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`).
   Also Qwen3.5-4B files, Muse-Glimmer separate.
3. Update docs: M6_RESULTS §2.29, m6_validation round 25, ARCHITECTURE §6.6,
   README, REQUIREMENTS, IMPLEMENTATION_PLAN.

## Artifacts
tools/ref/round25_m6.md, cs64_*.{out,err}, cs6_*/cs7_*., csern_*., cs_final64.*,
cs_q4m_spot.*, cpu_share.rs, tools/ref/r25_build*.err
