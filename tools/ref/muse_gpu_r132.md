# Round 132 — Muse GPU round 2: LDS/SoA GEMM experiment (reverted), auto prefill gate, parity re-check

**Task-22** (muse2). Scope respected: `crates/inferdna2-engine/src/muse_cpu.rs`
(+14/−2, final), `muse_gpu.rs`/`muse_dflash.rs` untouched, `shaders/muse_*`
final = r131 (`muse_gemm_iq3_soa.comp` reverted; LDS variant saved under
`scan_work/r132_muse_gemm_iq3_soa_lds.comp`). No CLI/runner/serve/docs/commit.
Default/off behaviour unchanged; CPU paths unchanged.

## TL;DR

- **Auto prefill gate (landed, final):** `INF_MUSE_GPU_PREFILL=1` now runs the
  GPU chunk path only for chunks `m <= 16` (new `INF_MUSE_GPU_PREFILL_MAX`,
  default 16, clamped 1..=64; `64` restores r131 all-chunks). Short prompts
  (m=6) still use GPU (`-17.4 %` in this window, identical id); p2's 55-token
  prompt now takes the CPU chunk path (`gpu_layers=0` in stage prof), so the
  r131 p2 prefill regression no longer applies by default. Verify path is
  unaffected (only `all_logits` chunks use `INF_MUSE_GPU_VERIFY`).
- **IQ3_XXS SoA GEMM optimization (LDS table staging + dword-aligned row reads)
  was parity-clean but NOT a reliable win at m=15 → REVERTED per lead criterion.**
  `muse_gemm_iq3_soa_matches_generic`: **neq=0 / max_diff=0e0** on all 4 shapes
  (m=7: rows 128/in 6656, 64/19968, 96/4096, 64/1024) — bit-identical.
  Measured in one loaded window: verify **1350.9 ms** (r131 1368), 16-gen
  **2163.4 ms** (r131 2196), ffn stage **449.3 ms** (r131 457.6) — only
  −1.3/−1.5/−1.8 % (within noise); stage chunk **1350.1 vs 1332.6 (+1.3 %)**,
  `wo` **50.5 vs 41.9 (+20 %)**, short-prompt GPU layers **496.4 vs 398.2
  (+25 % worse)**. Only p2 m=55 looked better (chunk 3711.9 vs 4743; ffn
  1496.3 vs 2222.7) but the CPU baseline also moved (4137.5 vs 4539.4) and
  r131's own short (303 ms) vs verify (457.6 ms) ffn for the same amount of
  work shows huge clock/window variance; not clean evidence. Final tree keeps
  r131's shader (bit-identical results; no reason to carry a non-demonstrated
  change).
- **Parity re-check on the r131 p2 prompt** (`tools/ref/bench_p2_trim.txt`,
  55 tokens, 2 sentences): p2 DFlash k14 n16 OFF vs ON **ids identical and
  equal to r131** `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,
  9943,9240,29756,11324,290]`, accepted **14/14 both**; p2 prompt-lookup k8
  n16 ON/OFF ids identical (`[589,...,290]`); short prefill `[13796]` and p2
  prefill `[589]` identical OFF/ON/on64.
- **Default recommendation: keep both flags opt-in.** Verify: p2/prompt-lookup
  are exact and 20–30 % faster verify stage, but short-prompt DFlash near-tie
  (r131; margin 0.0018, GPU matches base greedy) was not re-tested in a quiet
  window, and n24/n32/chat parity was not re-run this round → keep opt-in.
  Prefill: opt-in with the m≤16 gate; `INF_MUSE_GPU_PREFILL_MAX=64` is the
  explicit override for p2-size chunks (re-test in a quiet window; our loaded
  window saw GPU m=55 faster than CPU, opposite to r131's +2–5 %).

## Final change (gate) — `muse_cpu.rs`

- `MuseCpu.gpu_prefill_max: usize`; parsed at open from
  `INF_MUSE_GPU_PREFILL_MAX` (default 16, clamp 1..=`BATCH_M`=64).
- `forward_chunk_opts` gating:
  `if all_logits { self.gpu_verify } else { self.gpu_prefill && m <= self.gpu_prefill_max }`.
- Stage prof confirms: `INF_MUSE_GPU_PREFILL=1` p2 55-token chunk prints
  `gpu_layers: qkv=0.0 attn=0.0 wo=0.0 ffn=0.0` (CPU path); `=1` with
  `INF_MUSE_GPU_PREFILL_MAX=64` prints GPU stages; short m=6 prints GPU stages.
  Verify runs (m=8/15 with `INF_MUSE_GPU_VERIFY=1`) unchanged.

## Measurements (single back-to-back batch under `gpu_lock.py`, 15:02–15:05)

Machine: 6 agents active (CPU contention from cargo builds; `find.exe`/browser
load); prompt loads varied (first p2 OFF run 12.4 s vs ON 4.7 s — Muse model
was cold after Qwen4 runs; `gen`/`verify` numbers are the comparable ones).
Same command for all: `inferdna2 run <muse> --ctx 2048 --token-ids --raw
--prompt <p2 55-tok> ...`; `INF_MUSE_GPU_CHUNK_PROF=1`; `[spec-debug]`
`draft_ms`/`verify_ms` from the last round (ON/OFF). Raw: `r132_muse_bench2.log`,
`r132_muse_bench.json`.

### p2 DFlash k14, 16 gen (`--spec draft --draft dflash --spec-k 14`)

| | OFF | ON (`GPU_VERIFY=1`) | r131 (reported) |
|---|---|---|---|
| prompt ms | 12365.4 (cold) | 4719.8 | ~4612 |
| **16-gen ms** | **2729.0** | **2163.4** | 2651 → 2196 (final smoke 2034.7) |
| **verify_ms** | **1916.0** | **1350.9** | 1868–1898 → 1368 |
| draft_ms | 755.9 | 752.6 | 735 |
| accepted | 14/14 | 14/14 | 14/14 |
| ids | exact r131 | exact r131 | `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]` |
| m=15 GPU layers | – | qkv 78.6, attn 31.5, wo 50.5, ffn 449.3, head 42.3 | qkv 76.5, attn 30.1, wo 41.9, ffn 457.6, head 42.4 (LDS build) |
| chunk total | 1915.3 | 1350.1 | 1332.6 |

ON vs OFF: 16-gen **−20.7 %**, verify **−29.5 %**, ids identical. r131's
reported ON gains were −17 % gen / −27 % verify.

### p2 prompt-lookup k8, 16 gen (`--spec prompt --spec-k 8`)

| | OFF | ON (`GPU_VERIFY=1`) | r131 |
|---|---|---|---|
| gen ms | 2927.1 | 2391.1 (**−18.3 %**) | 2784 → 2153 (−23 %) |
| verify_ms | 1302.5 | 1048.3 (**−19.5 %**) | – |
| ids | `[589,...,290]` | identical | identical (15/15 accepted r131) |
| stage m=8 / m=7 | CPU | ffn 395.2 / 387.4; chunk 1048.2 / 1036.8 | – |

r131's window was faster overall (gen 2784 vs our 2927 OFF); the ON/OFF ratio
is similar and ids exact.

### Short prompt prefill (m=6, `"The capital of France is"`, `--max-new 1`)

| | OFF | ON (`GPU_PREFILL=1`) | r131 |
|---|---|---|---|
| prompt ms | 1401.7 | **1157.1 (−17.4 %)** | 1313.6/1319.6 → 1022.5/1038.3 (−22 %) |
| chunk total | 1401.5 | 1157.0 | 1028–1029 |
| GPU layers | – | qkv 66.4, attn 4.0, wo 41.4, ffn 384.6 = 496.4 | qkv 61.7, attn 3.8, wo 29.7, ffn 303.0 = 398.2 |
| id | `[13796]` | `[13796]` | `[13796]` |

### p2 55-token prefill (`--max-new 1`)

| | OFF | ON (gate: m=55→CPU) | ON + `PREFILL_MAX=64` (GPU) | r131 |
|---|---|---|---|---|
| prompt ms | 4142.7 | 4772.4 | **3716.6** | CPU 4539.4, GPU 4743.0 (+2–5 % slower) |
| chunk total | 4137.5 | 4767.0 | 3711.9 | 4539.4 / 4743.0 |
| GPU layers | 0 (CPU) | **0 (CPU; gate works)** | qkv 242.3, attn 58.9, wo 140.3, ffn 1496.3 = 1937.8 | 2708.3 |
| id | `[589]` | `[589]` | `[589]` | `[589]` |

The gated ON CPU run is the same code path as OFF (both `gpu_layers=0`), yet
measured 4767 vs 4137 ms (+15 %) — pure CPU-contention noise under 6 agents.
Conversely the GPU m=55 chunk (3711.9) beat both CPU runs in this window and
its ffn stage was 1496.3 vs r131's 2222.7 (−33 %). Because r131 measured the
opposite ordering (GPU m=55 +2–5 % slower) and CPU baseline/short-prompt GPU
layers also disagree by 10–25 %, this is treated as **not clean**; gate stays
at 16 (conservative) and `INF_MUSE_GPU_PREFILL_MAX=64` is the override.

## LDS/SoA shader experiment — what was tried, why reverted

Change (saved at `scan_work/r132_muse_gemm_iq3_soa_lds.comp`):
1. Stage the IQ lookup tables (`sks[32]`, `sgrid[256]` = 1.1 KB) once per WG
   in LDS instead of reading `w[tab+...]` per weight group (24 global table
   loads/sub/thread removed).
2. Read SoA rows with aligned 32-bit loads (`w[base>>2]` instead of `w32e`),
   valid because Muse ensures even `nb` (26/78/16 blocks) and 256-byte matrix
   alignment (`load_layer` aligns every slice to 256 B).
Accumulation order unchanged; parity bit-identical.

Why no reliable win:
- m=15: GPU layers 652.2 vs r131 648.5 (+0.6 %), chunk 1350.1 vs 1332.6
  (+1.3 %), `wo` 50.5 vs 41.9 (+20 %); ffn −1.8 %, qkv +2.7 %, head flat.
  End-to-end verify/gen −1.3/−1.5 % — within the ±5–10 % window noise.
- m=6 short prompt: GPU layers 496.4 vs 398.2 (+25 % worse; ffn 384.6 vs
  303.0, wo 41.4 vs 29.7).
- m=55 p2: GPU layers 1937.8 vs 2708.3 (−28 %, ffn −33 %) — the only strong
  positive, but CPU baseline moved and r131's m=6 vs m=15 ffn for identical
  work (303 vs 457.6) shows the window/clock noise is large; not enough to
  justify carrying a shader change that is neutral-to-worse at the verify m=15
  target.
- Likely mechanism for the mixed result: `xs[4096]` is exactly 16 KB; adding
  1.1 KB of LDS tables pushes per-WG shared to 17.1 KB. If the CU's LDS is
  64 KB, occupancy drops from 4 to 3 WGs/CU (−25 %), which fits the m=6/wo
  slowdowns; at m=55 the extra table-L1 traffic of more WGs (4 token tiles)
  may offset that. Untested follow-ups: (a) aligned loads only (no LDS, keeps
  16 KB / 4 WGs); (b) 8-token tile so `xs` = 8 KB + tables = 9.1 KB (more
  WGs/CU); (c) n=32-output variant for small-out matrices (`wq` 4096, `wgate`
  4096, `wo` 6656, `ffn_down` 6656 → 2× WGs, better occupancy; `ffn_gate/up`
  19968 stay n=64); (d) profile with fixed high GPU clocks before trusting
  ≤2 % differences.

## Parity sweep (this round, r131 prompt)

| case | OFF ids | ON ids | verdict |
|---|---|---|---|
| p2 DFlash k14 n16 | `[589,7202,...,290]` (r131 exact), 14/14 | identical, 14/14 | exact |
| p2 prompt-lookup k8 n16 | `[589,7202,...,290]` | identical | exact |
| short prefill `--max-new 1` | `[13796]` | `[13796]` | exact |
| p2 prefill `--max-new 1` | `[589]` | `[589]` (on + on64) | exact |

Not re-run in this window (dropped for lock/time after the wrong-prompt bench
was discarded): p2 DFlash n24/n32, short-prompt DFlash (near-tie caveat from
r131: CPU verify top1 `11698` margin 0.0018 vs GPU `26049`, GPU matches base
greedy), chat-template runs. r131 covered n24/n32 exact and prompt-lookup
k8 15/15. No new near-tie evidence either way → keep `INF_MUSE_GPU_VERIFY`
opt-in.

## Blockers / notes

- **GPU lock contention**: 6 agents; my first bench waited ~20 min and then
  used a truncated 18-token p2 prompt (acc 0/14, 15 s gens) — those numbers
  were discarded; correct p2 = `tools/ref/bench_p2_trim.txt` (55 tokens gave
  14/14 and r131-exact ids). Second (re-scoped) batch got one 90 s window
  after batch3's 2058 A/B.
- **Machine load / clocks**: prompt times swung 4.6–12.4 s; short-vs-verify
  same-work ffn differed 303 vs 457.6 ms in r131; ≤2 % end-to-end differences
  are not trustworthy without a quiet window and repeat runs.
- **CPU 21 layers (~684 ms) vs GPU 31 layers (~648 ms)** are balanced; cannot
  offload more layers on 8 GiB (31 layers + 0.92 GB head + staging ≈ 6.7 GB).
  Chunk attention is only ~30 ms/chunk (2 %) → GPU chunk attention/KV is not
  the lever. DFlash draft on GPU is blocked by VRAM (1.75 GB Q4_K, f32 draft
  ≈11 GB host) and would need `--ngl` reduction, losing verify gains.
- Tests: final tree = r131 shader + gate. `cargo test --release --workspace`
  green: engine **62 passed + 25 ignored**, gguf 10, model 3, serve 74,
  tokenizer 11 → **160 passed / 25 ignored**, 0 failed
  (`r132_muse_tests_final.log`; note serve 74 includes other agents' r132
  tests). Release binary: bench ran on the LDS build; after the shader revert
  the next `cargo build --release --bin inferdna2` recompiles the r131 shader
  (no source change beyond `muse_cpu.rs`), so verify/prefill behaviour of the
  final tree equals r131 (plus the prefill gate).
- Files: `muse_cpu.rs` (+14/−2, gate); `scan_work/r132_muse_gemm_iq3_soa_lds.comp`
  (saved experiment); `r132_muse_bench.py`, `r132_muse_bench2.log`,
  `r132_muse_bench.json`, `r132_muse_tests_final.log`, this report.

## Default recommendation

1. `INF_MUSE_GPU_VERIFY=1`: **keep opt-in (default off)**. Clear p2/prompt-lookup
   win (−20 to −30 % verify stage, ids exact), but short-prompt DFlash near-tie
   is a real numerics change (GPU matches base greedy) and the broader quiet
   sweep wasn't possible this round.
2. `INF_MUSE_GPU_PREFILL=1`: **keep opt-in**, now **gated to `m<=16`** by
   default (`INF_MUSE_GPU_PREFILL_MAX` override; 64 = r131 all-chunks).
   Short prompts −17–22 % with exact ids; p2 55-token prompt stays on CPU
   (no r131 regression). Re-test m=55 GPU vs CPU in a quiet window before
   raising the default.
3. Shader: r131 kernel retained; LDS variant rejected (neutral-to-worse at
   m=15/m=6, unproven at m=55). Revisit aligned-loads-only or n=32 variant with
   a quiet-window A/B.
