# Qwen4 QSA: host-vs-GPU "bug" investigation — final: no bug (f32 == f16; q8 lossy)

Follow-up to the Q6_K_XL standard work (2026-12-28). The 5-token prompt
`"The capital of Germany is"` produced `" ____________."` on the host/CPU f32
QSA path and `" Berlin."` on the default GPU QSA path, which initially looked
like a host-QSA bug. Logits comparison shows it is the **default q8_0 QSA K/V
quantization flipping a razor near-tie**, not a bug.

## Evidence (Q6_K_XL, ctx 4096, greedy, first-token logits)

| path | top logits | first token |
|---|---|---|
| GPU q8_0 (default) | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | Berlin (matches llama q4_0) |
| GPU f16 (`INF_QWEN4_QSA_KV=f16`) | `Ġ__` 16.2399, `ĠBerlin` 16.2217 | `"__"` |
| host/CPU f32 | `Ġ__` 16.2404, `ĠBerlin` 16.2220 | `"__"` |
| host f32 + Q8_0 K/V round-trip emulation | `ĠBerlin` 16.2997, `Ġ__` 16.2195 | Berlin |

- `host − gpu_f16`: **max|Δ| = 0.00185**, RMS = 2.5e-4 (50k-char logits dump).
- `gpu_q8 − gpu_f16`: **max|Δ| = 0.971**, RMS = 0.162.
- `host_emu_q8 − gpu_q8`: **max|Δ| = 0.00007**, RMS < 1e-5 → the q8_0 GPU K/V
  kernel matches the host Q8_0 round-trip (per-32 block `amax/127`, round,
  clamp, dequant); no q8 kernel bug.
- Per-cell Q8_0 round-trip error at pos 3/4: K rel RMS 0.0051–0.0065, V rel RMS
  0.0049–0.0077 (max abs ≤ 0.029).
- On the 8-token prompt `"What is 2+2? Answer:"` host/f16/q8 top-5 agree
  (`Ġ` 19.98, `Ġnot` 18.16, `Ġfour` 17.44, `Ġalways` 16.76, `...` 16.66);
  differences appear on low-margin branches (France: f32 `"…Spain…"`, q8/llama
  `"…France is not London…"`; 2+2: f32 `" 2.\n\n2…"`, q8 `" 2 = 4…"`).

## Conclusion

- Host/CPU f32 QSA is the reference and is correct; GPU **f16** is near-lossless.
- Default **q8_0** QSA K/V is a genuinely lossy approximation (~0.5–0.8 % K/V
  rel RMS per cell, amplified to RMS 0.16 logits through 40 layers). It matches
  llama's q4_0 K/V at the Germany/France near-ties; f32/f16 pick the other
  near-tie branch.
- No host-QSA fix is needed; no q8 kernel fix is needed. `INF_QWEN4_QSA_KV=f16`
  is the documented near-lossless quality option (+50 MiB QSA state at
  ctx4096; use 36 slots rather than 37).
- Host-mode / CPU-share / replication numbers remain numerically valid (f32
  reference); only the interpretation "host is broken, GPU matches llama as
  oracle" was wrong. The original replication caveat (no token-for-token parity
  at low-margin branches) stands.

## Worktree / diagnostics

- `tools/ref/scan_work/q4_qsahost_wt` (branch `q4-qsahost`) has **diagnostic
  only** changes in `qwen4exp.rs` (`INF_QWEN4_QSA_EMU_Q8[ _STATS]` host Q8_0
  round-trip emulation) — not merged; no production change.
- Logs: `q4_qsa_{A_gpuqsa,B_hostqsa,C_hostmoe,D_cpu,L_gpu_q8,L_gpu_f16,L_host,
  Lb_*,fr_*,two_*,germany_emu}.*`, `q4_qsa_cmp_logits.py`,
  `q4_qsa_gguf.py`.
- Run: `tools/ref/scan_work/q4_qsahost_wt/target/release/inferdna2.exe run
  <Q6_K_XL> --prompt "The capital of Germany is" --raw --max-new 1 --ctx 4096
  --dump-logits` with `INF_QWEN4_HOST_MOE=1 INF_QWEN4_QSA_EMU_Q8=1
  INF_QWEN4_QSA_EMU_Q8_STATS=1 INF_LOGITS_OUT=<bin>`.
