# Round 133 — Qwen4 remaining items (batch4): status + measured evidence

HALT respected: all batch4 GPU jobs stopped at ~20:24; own waiter/job killed; no
batch4-owned lock left held (`gpu.lock` at 20:24:41 = pid 6508, q35mtp agent).
No commit, no docs edits, no other crates touched. `qwen4_gpu.rs` is back to
HEAD `6eb92ae`; the QSA fast-path WIP patch is saved at
`tools/ref/scan_work/r133_qsa_fast_wip.patch` (46,476 B).

**IMPORTANT for root:** `target/release/inferdna2.exe` is NOT clean HEAD right
now (`10,484,736 B`, last write 20:20:32; WIP/mixed build). The clean r132
binary is saved at `tools/ref/scan_work/r133_base.exe` (`10,183,680 B`,
15:19:30). Rebuild clean before final verification. Other modified files in
`git status` (femto_gpu.rs, muse_cpu.rs, muse_dflash.rs, qwen35moe.rs,
json_grammar.rs, server.rs, session.rs) are other agents' WIP, not batch4's.

Baseline: HEAD `6eb92ae` (r132 default ON >=24 tokens; 2058 quiet-ish 46,284.9
ms in r132 window; r130 quiet 2058 46,631.7 / off 50,600.1; 4096 quiet
96,628.3 / off 103,975.5; snapshot not previously re-verified under default-on).

---

## Item 1 — 4096 ctx8192 default-on A/B + snapshot restore under default-on batch: **DONE (caveated)**

### 1a. 4096 ctx8192 default-on (`r133_cases_4096.json`, `r133_p4096_run.log`, `r133_p4096_{off,def}.{out,err}`, `r133_cases_4096_res.json`)

| case | env | ctx | prompt processed | tok/s | wall | load | text |
|---|---|---:|---:|---:|---:|---:|---|
| p4096_off | `INF_QWEN4_BATCH=0` | 8192 | **188,395.8 ms** | 21.7 | 281.96 s | 87.8 s (cold) | `" is Paris"` |
| p4096_def | default (unset; debug) | 8192 | **96,945.8 ms** | **42.3** | 113.19 s | 11.4 s | `" is Paris"` |

- Policy logs for default: `mode=default on=true ids=4096 default_min=24`,
  `eligible check: qsa_on=true batch_ready=true`, `layer-major batch prefill
  enabled`. Off case had no batch lines.
- Output identical `" is Paris"`; decode 29.7 vs 29.2 ms.
- **Caveat:** the off case ran in a cold/loaded window (load 87.8 s, prompt
  188.4 s = 1.8× r130 quiet 104.0 s), so the raw ratio is not a valid A/B.
  Default-on 96,945.8 ms matches r130 quiet batch 96,628.3 ms (within 0.3 %)
  and is **−6.8 % vs r130 quiet token 103,975.5 ms** (r130 expected −7.1 %),
  i.e. default-on preserves the known 4096 gain. A clean same-window off/on
  pair was not obtained before HALT.

### 1b. Snapshot/default-on multi-turn (`r133_snapshot_live.py`, `r133_snapshot_live.log`, `r133_snapshot_live_res.json`): **RESULT: PASS**

Binary used: clean r132 `target/release/inferdna2.exe` (10,183,680 B, 15:19) at 20:09, before any QSA WIP build. Server ready 10.1 s / 8.3 s; QSA ctx 4128, 3925 MiB cache (87 slots — VRAM auto-capped under load).

| request | prompt | cached | new | prompt ms | content | policy |
|---|---:|---:|---:|---:|---|---|
| short `"Hi"` | 24 | 0 | 24 | 1056 | `Hey!` | `on=true ids=24` → batch enabled |
| `long1` (39-tok prompt) | 62 | 16 | 46 | 1598 | `Paris, Berlin, Rome,` | `on=true ids=46` → batch |
| `long2_reuse` (identical) | 62 | **62** | **0** | **0** | same | full snapshot reuse |
| `followup` (assistant + new user) | 88 | **67** | 21 | 725 | `Madrid, Rome, Berlin,` | suffix `ids=21 <24` → token path |

- Checks in script: long1 vs long2 content equal; identical-prompt cached ==
  prompt (62); follow-up cached > short cached and <= prompt (67); `policy
  lines: default off=2 default on=2 batch_enabled=1`; `RESULT: PASS`.
- Note: `short` prompt is 24 tokens after chat template -> >=24 so default
  batch is ON for it (as designed at threshold 24); long1's 16 cached tokens
  are prefix reuse before the differing prompt, not a same-prompt hit.
- **Caveat:** validated serve/multi-turn snapshot path (not CLI snapshot
  restore, not `snapshot_state`/`restore_state` directly). Not re-run with QSA
  WIP (reverted).

---

## Item 2 — QSA wq+wo batching "the right way" (device-local): **REVERTED (unverified / no clean win), patch saved**

Implemented WIP in `qwen4_gpu.rs` (+~330 lines; saved as `r133_qsa_fast_wip.patch`):

- New `qsa_in` device-local buffer (`BATCH_M × 5 × O_SLOT` f32 = 3.93 MB) +
  per-row `prep_row_sets`, `out_attend/gqa/merge/rows_merge_row_sets` built in
  `prepare_qsa`, so prep reads row `r`'s device-local block and attention
  writes rows directly into `batch_xn` (`[m, 4096]`, no `qsa_attn` copies).
- Per-row BF16 `idx_q/idx_k/wk/wv` GEMV sets: X = `batch_x` row (mixed),
  O = `qsa_in` row slots 0/1/3/4 (no copies, no `o_buf`/host-visible path).
- Batched `wq` (`[m,2048]→[m,8192]`, IQ4_XS/Q4_K/Q5_K via existing batch GEMM,
  device-local `batch_o`) + single transfer burst copying rows into `qsa_in`
  slot 2 (32 KB×m D2D, one pre/post barrier pair); batched `wo` reading
  `batch_xn` (`record_batch_proj_xn`) → `batch_o`; per-row combine(wo) sets
  bind `batch_o` row directly (no `wo_out` copy).
- Fallback to the r132 per-row loop for `fmt != 0`, unsupported shapes/types;
  `INF_QWEN4_BATCH_DEBUG` logs `QSA fast path: device-local qsa_in rows,
  batched wq/wo, per-row BF16 + attention output sets`.

Measured (all outputs greedy-identical):

| case | base (r132 exe) | new (WIP exe) | notes |
|---|---:|---:|---|
| 32 ids ctx4128 (`r133_cases_qsa32.json`; r132 baseline s32_on 1133.6 / off 1144.3 ms) | — | **1033.7 / 983.2 ms**, text `" Paris."` | fast-path log confirmed; different windows, ±10 % load noise |
| 2058 ctx8192 group1 (`r133_cases_2058qsa.json`) | base1 **51,719.0**, base2 **50,412.6** ms | new1 **52,231.6**, new2 **44,211.5** ms | text `" The capital"` all; loads 8.4–8.7 s; fast-path log on new |

- Group1 has huge co-tenant variance (base 50.4–51.7 ms vs r132 quiet 46.3;
  new 44.2–52.2). new2 44.21 s is below r132 quiet 46.28 (−4.5 %), but no
  clean same-window pair; new1 was +0.5 s vs base1. A second interleaved group
  (`r133_cases_2058qsa2.json`, base3/new3/base4/new4) failed on a BOM in the
  JSON first attempt and was killed by HALT before it ran.
- **Not verified on WIP:** 4096, snapshots, f16/fallback path, head_last if
  final layer were QSA, ignored GPU parity tests, workspace tests. No commit.
- **Decision:** per HALT, reverted to clean r132 `qwen4_gpu.rs` (partial/
  unmeasured WIP not left in tree). Patch saved; next step is one clean quiet
  interleaved A/B (base/new ×2–3) + the unverified checks above.

---

## Item 3 — dedicated multi-row mHC-down / row-strided copies: **REVERTED-NEGATIVE / BLOCKED (r131 measured; not re-attempted)**

No new code this round (time + HALT). Existing evidence (r131 report
`tools/ref/qwen4_batch_r131.md`):

- A true batched mHC path (4 new shaders: `mhc_norm_batch`, `mhc_lo_batch`,
  `mhc_mixed_batch`, `mhc_combine_batch`; flat residual `batch_res_flat`;
  batched Q8_0 down [8192→260] + up [256→8192] via `gemm_q8k0_n64`; per-row
  beta/conv/delta/router/MoE) produced identical greedy output and recovered
  only **~0.44 s** over QSA-only at 2058 (50,018→49,583 ms), remaining
  **+2.23 s behind r130 batch** (46,632/47,351 ms).
- Why: down [8192→260] generic batch GEMM has grid x=ceil(260/32)=**9 WGs**
  (low occupancy); per-row transfers remain (mixed 8 KB→`mhc_mix_dev`, qkv
  48 KB→`gdn_qkvz`, gn 16 KB→`batch_x`, `moe_out` 8 KB→`batch_moe`), plus
  flat-residual/combine dispatch; mHC weights (~4.5 MB/read, 80 reads/token)
  are partly cache-served in the per-row path.
- A dedicated multi-row mHC-down kernel can only pay off paired with a batched
  mHC read/combine pipeline that removes those per-row copies; r131 showed
  copies/barriers dominate. In r133's QSA WIP, QSA copies were removed but mHC
  stayed per-row (same as the r130/r132 GDN batch path), so the mHC lever
  remains open but is blocked on the batched mHC stage + dedicated down kernel.

---

## Item 4 — Qwen4 cache slots 90→100/110: **BLOCKED by hard u32 offset cap (code + arithmetic; GPU run not done before HALT)**

- `qwen4_gpu.rs` `CACHE_MAX_U32_BYTES = 4*1024*1024*1024 - 1 MiB` = 4095 MiB.
- `INF_QWEN4_CACHE_SLOTS` env path (`open`, ~L1463–1475): clamps requested
  `s` down (`while s > 1 && cache_data_for(s) > CACHE_MAX_U32_BYTES { s -= 1 }`)
  and logs `[qwen4-gpu] INF_QWEN4_CACHE_SLOTS clamped to {s} (u32 cache offset
  limit)`. Auto path (~L1483–1489) applies the same cap alongside VRAM fit.
- At the observed Qwen4 cache 4060 MiB / 90 slots = 45.11 MiB per slot-layer
  (40 layers × 90 slots), 91 slots ≈ 4105 MiB > 4095 MiB; **90 is the hard
  maximum**. Requesting 100 or 110 clamps to 90 (same 4060 MiB cache, same
  decode); raising slots requires u64/segmented weight offsets (`MatRef.off`,
  `WBuf` offsets, kernel `w_byte_off`, expert table/cache offsets) across the
  MoE GEMV kernels, not just VRAM headroom. No `qwen4_gpu.rs` change made.
- `r133_cases_cache.json` (90/100/110, ctx 4096, 32-gen decode) was prepared
  but not run before HALT; evidence above is from code + sizing arithmetic.

---

## Item 5 — grouped/async MoE over rows: **BLOCKED (not attempted; concrete kernel/measurement blocker)**

- `record_moe_gpu` per row per layer is single-token: `moe_select` writes one
  `GPU_MOE_META_WORDS=64` word block of top-8 expert/cache metadata; then
  `moe_cache_copy` (`[gx,1,24]`), `gemv_iq_gateup_dev` (`[ff/8,1,8]`),
  `gemv_q8_gateup` (`[ff,1,1]` shared), `gemv_iq_down8_dev` (`[gx,1,8]`),
  shared down GEMV, `moe_reduce_mix_dev` (`[hidden/256,1,1]`) with barriers
  between groups (~8 dispatches + 4 barriers per row-layer; ~660k MoE
  dispatches for 2058 (16 rows × 40 layers × 129 chunks), plus barriers).
- Existing `moe_group_*` kernels are **single-token** grouped vector kernels
  (top-8 for one row, `meta_off` one row), not multi-row grouped GEMM.
- Multi-row grouping needs new kernels: multi-row router/select building
  per-row top-8 + union expert list, multi-row cache plan/copy for the union,
  gather/scatter of token rows, and grouped gate/up/down/reduce with variable
  row counts; no device/CPU route aggregation exists for 16 rows.
- Expected upside bounded: 16 rows × 8 experts = 128 expert reads/layer; for a
  256-expert layer the expected union is ~101 experts (~21 % fewer expert
  weight reads) plus dispatch/barrier reduction; r131 measured per-row
  copy/barrier overhead as the dominant cost (+2.2–3.4 s at 2058). Not
  tractable in the remaining window; no measurement attempted.

---

## Artifacts (all under `tools/ref/scan_work/` unless noted)

- Scripts: `r133_gpu_lock_fast.py` (0.15 s poll wrapper; not running), `r133_ab.py` (base/new/QSA/off cases), `r133_snapshot_live.py`, `r133_prep.py`, `r133_cases_{4096,qsa32,2058qsa,2058qsa2,cache}.json`.
- Item 1: `r133_p4096_run.log`, `r133_p4096_off.{out,err}`, `r133_p4096_def.{out,err}`, `r133_cases_4096_res.json`; `r133_snapshot_live.log`, `r133_snapshot_serve.{out,err}`, `r133_snapshot_live_res.json`.
- Item 2: `r133_qsa32_run.log`/`r133_qsa32b_run.log`, `r133_q32_new.{out,err}`, `r133_cases_qsa32_res.json`, `r133_2058qsa_run.log`, `r133_b2058_{base1,new1,base2,new2}.{out,err}`, `r133_cases_2058qsa_res.json`, `r133_qsa_fast_wip.patch`, `r133_build_qsa0.log`, `r133_build_qsa1.log`, `r133_check_qsa.log`, clean r132 binary `r133_base.exe`.
- Item 4: `r133_cases_cache.json` (not run).
- Head baseline binary: r132 exe `10,183,680 B` at 15:19:30 (`r133_base.exe`).

## Final state / unverified list

- Code: `qwen4_gpu.rs`, `qwen4_cpu.rs` clean at `6eb92ae`; no new shaders; no commits/docs.
- HALT: killed own `pwsh` job + qsa2 waiter; no batch4 process left; `gpu.lock` 20:24:41 = pid 6508 (q35mtp); our `r133_gpu_lock_fast.py` not running.
- Unverified after WIP: 4096/2058 clean paired A/B for QSA fast path; 4096 snapshot/CLI restore; f16 fallback; QSA-last-layer head path; cache 100/110 run; grouped MoE; mHC multi-row.
- `target/release/inferdna2.exe` is WIP/mixed (not clean HEAD) — rebuild before verification; `r133_base.exe` is clean r132.
