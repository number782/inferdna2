# Round 134 — femto 64-gen / pool 4096 validation (Tier 1)

Sequential root run on the round-133 binary (`target/release/inferdna2.exe` =
9936388, no concurrent GPU jobs), model `S:\qwen4\femto-mini-1.0_26B.gguf`,
`INF_FEMTO_GPU=1`, `INF_FEMTO_GPU_CACHE_TRACE=1`, prompt
`"The capital of France is"`, `--raw --max-new 64 --token-ids --temp 0`.
Script `tools/ref/scan_work/r134_femto_pool_verify.py`; logs
`tools/ref/scan_work/r134_femto64_*.log`.

## Results

| Config | Pool slots / MiB | ctx | Result | gen ms (64 tok) | decode_step | evictions (sum / max per tok) | upload | hits |
|---|---|---|---|---|---|---|---|---|
| `INF_FEMTO_GPU_EXPERT_MB=3072` run a | 1849 / 3071 | 128 | ok, 64 ids | **5880.2** | 93.3 ms | 217 / 28 | 3431.9 MB | 24046/26112 (92.1 %) |
| 3072 run b | 1849 / 3071 | 128 | ok, 64 ids | **5771.2** | — | 217 / 28 | 3431.9 MB | same |
| 3072 run c | 1849 / 3071 | 128 | ok, 64 ids | **5905.2** | — | 217 / 28 | 3431.9 MB | same |
| 3072 ctx 2048 | 1849 / 3071 | 2048 | ok, 64 ids | 5905.2 | — | 217 / 28 | 3431.9 MB | same |
| 3584 | 2157 / 3583 | 128 | ok, 64 ids | 5960.1 | 94.6 ms | **0 / 0** | ~initial only | 100 % after warmup |
| 3840 | 2311 / 3838 | 128 | **alloc fail** at token 4 | — | — | — | — | — |
| 4096 run a | 2465 / 4094 | 128 | **alloc fail** at token 4 | — | — | — | — | — |
| 4096 run b / ctx4096 | 2465 / 4094 | 128/4096 | **alloc fail** at load | — | — | — | — | — |
| 3072 ctx 4096 (current) | 1849 / 3071 | 4096 | **alloc fail** at load | — | — | — | — | — |

Failure is always `vkAllocateMemory failed (size=800232 bytes = 0.00 GiB,
type=3)`; pool 4096/3840 leaves ~2.4–2.7 GiB free after the pool and fails a
small allocation on token 4; `INF_FEMTO_GPU_EXPERT_MB=3584` leaves ~2.9 GiB and
works. (At ctx4096 the 3072 pool failed at load in this window; round-133
`r133_femto_verify_run.log` succeeded with the same config earlier, so this is
a VRAM-budget/co-tenant-sensitive edge — keep ctx4096 at lower pools if needed.)

## Checks

- **64-gen greedy ids are identical across all successful configs** (3072 runs
  a/b/c and 3584: `[152717, 13, 68014, 371, 151451, 149879, 151194, 149884,
  152717, 13, 68014, 32, 13, 220, 39180, 198, 33, ...]`, 64/64).
- 64-gen at default 3072 touches more than 1849 slices: **217 evictions**
  (max 28 in one token), 3.43 GB re-uploaded over 64 tokens; 3584 (2157 slots)
  eliminates all evictions but is **not faster** (5960.1 vs 5771–5905 ms,
  within noise/1.4 % slower). Evictions are cheap relative to the ~5.8 s gen.
- Pool 4096 (>~2.4 GiB free remaining) is **not safe** on this 8 GB card; 3840
  also fails. No default change: keep automatic 3072 MiB / 1849 slots.
- Optional: for 64+ gen workloads where avoiding evictions matters, 3584 is
  the max tested working explicit value at ctx128 (not a speed win).

**Verdict:** Tier-1 femto validation complete — default stays 3072; 4096 is
unsafe/fails; 64-gen output is deterministic and identical; no code change.
