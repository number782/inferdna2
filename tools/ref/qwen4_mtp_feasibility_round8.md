# Qwen4-35B-A3B native MTP (`--spec mtp`) — round-8 feasibility measurement

Goal item (2): use the grouped multi-row verifier for Qwen4 MTP `--spec mtp`
(GPU draft + batched verify + rollback). This note records the decisive cost
measurement and why a production `--spec mtp` is **not** wired here.

## Existing MTP foundation

- `blk.40` is in shard 1: 30 tensors / 464.24 MiB Q8_0 (`qwen4_mtp.rs` loads
  all dense weights to f32; the three 256-expert 285 MiB matrices stay mmap'd).
- `inferdna2 mtpcheck <target> --mtp <mtp.gguf>` runs the target greedy
  trajectory, then `evaluate_mtp` over the saved final residuals. Validated
  greedy acceptance 65–93% (France 69.2%, Germany 92.9%, Python 65.2% at
  draft-k=3). `capabilities.rs` lists MTP as unsupported for `qwen4exp`;
  `session.rs:864` rejects `--spec` for qwen4exp; `runner.rs:266,308-337`
  rejects `verify_drafts`/`mtp_*` for `Runner::Qwen4`.

## Decisive cost measurement (round 8, GPU chat target 41 slots)

Command: `inferdna2 mtpcheck c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
--mtp c:\llm\mtp-Qwen4-35B-A3B-Q8_0.gguf --prompt "The capital of Germany is"
--max-new 32 --draft-k 3`

| Metric | Value |
|---|---:|
| Target decode step | 59.7 ms/tok |
| `draft_k=3` (4 drafted tokens/round incl. anchor) | 8 rounds, 32 drafted, 25 accepted (78.1%), 33 emitted, 4.12 tok/round |
| Host `Qwen4Mtp` draft latency | **116.5 ms/draft, 466.1 ms/round** (3729 ms total) |
| Baseline target time for the same emitted tokens | 246.3 ms/round |
| **Batched verify budget** (baseline − draft) | **−219.8 ms/round (−54.9 ms per verified row)** |

The host MTP engine is ~2× slower than the GPU target per token and 1.9×
slower than the entire round's baseline. Even if batched target verify were
free (0 ms/round), this host draft alone is **−92% of the baseline budget**.
Compare with the external Universal DFlash2 finding: +12.4% acceptance was
net-negative on a CPU-offload box because `ms/step = 11.74 + 2.54 × offered`.

## What a production `--spec mtp` would require

1. **GPU MTP draft engine** for `blk.40`: load the 30 Q8_0 tensors (~464 MiB,
   which pushed 38→41-slot fit), implement fused `nextn` eh_proj, QSA with
   its own KV/pool, MoE top-8 + shared, and the head in Vulkan with 2 MiB
   extra VRAM budget. `Qwen4Gpu` currently has no MTP buffers or sets.
2. **Batched target verify** using the grouped multi-row CPU/GPU MoE primitive
   plus batched GDN/QSA/PLE/head over up to `k+1` tokens with rollback of
   GDN conv/state, QSA KV/pool, PLE history, and the mHC residual. `Qwen4Cpu`
   has no batched verify or partial-snapshot rollback (`set_pos` only accepts
   0 or the current position).
3. **Session/CLI wiring**: `--mtp <path>` for qwen4exp, `Runner::Qwen4`
   `verify_drafts`/`mtp_*`, relaxation of the `--spec mtp` arch check and
   snapshot disable.

## Verdict

The verifier prerequisite (1) is built but this pack's native MTP cannot be a
speed win without a full GPU draft engine and batched verify with rollback; on
this 8 GB RX 6600M there is no VRAM headroom for a 464 MiB second MTP block
alongside 36–41 cache slots. Wiring the current host draft into `--spec mtp`
would regress decode by roughly 2×. Deferred; revisit only with GPU MTP
kernels and a batched verifier that fits the VRAM budget.
