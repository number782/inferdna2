# Round 131 — femto GPU cache/pool + Runner/CLI wiring (`femto2`)

**Outcome: femto GPU forward is now usable via `INF_FEMTO_GPU=1` or
`--femto-gpu`; expert cache cuts expert upload ~80% and roughly halves token
time vs r130 prototype; `Hello` 16/16 and `prompt1` 8/8 oracle ids match on
GPU; default remains CPU; snapshots are CPU-only (GPU replays).** Not
committed (working tree only). Files: `femto_gpu.rs` (+440/−?),
`femto_cpu.rs` (+114), `cli/src/main.rs` (+12); no new shaders; no
qwen4/moe/muse/serve/tokenizer/docs edits.

## 1. Expert-slice VRAM cache (LRU, per `(phys layer, expert)`)

- Replaces r130's 8-slot staging + per-visit 8-expert upload. One pool buffer
  holds `slots` × 1,741,824 B: each slot = `gate_up` slice (1,161,216 B) +
  `down` slice (580,608 B, at `dn_off=1,161,216`). `ptq_gu`/`ptq_down`
  descriptor sets bind the pool; PTQ1_0 GEMV selects the slot via its word
  offset (`slot*stride/4`, `+dn_off/4`).
- `ExpertCache`: key `(phys, expert)`; hits touch LRU; misses take an empty
  slot else the LRU slot not claimed by the current visit; each visit plans all
  8 experts first, then uploads only misses. Evicted slots are overwritten;
  duplicate keys in one visit reuse a slot. `reset()` keeps the cache
  (weights independent of sequence state). Stats: hits/misses/evictions/
  upload slices/bytes/visits; `INF_FEMTO_GPU_CACHE_TRACE=1` prints per-token
  hit/upload/eviction deltas; per-layer trace adds `(slice hit H/8)`.
- **Sizing (budget-aware):** after dense+arena allocation, default target =
  `min(free_after_arena - 384 MiB, 2048 MiB)`; measured on this machine with
  ctx64: free before pool 6525 MiB → **1232 slots = 2046 MiB**; with default
  ctx4096: free before pool 5013 MiB → same 2046 MiB. `INF_FEMTO_GPU_EXPERT_MB`
  overrides 0..4096 (0 ⇒ minimum 8 slots = old behavior); allocation failure
  halves slots and retries down to 8; failure at 8 returns Err (FemtoCpu then
  falls back to CPU). 3072 MiB was tested (`1849 slots`, no evictions in Hello
  16) and time was ~same (2,287 vs 2,320 ms); default stays 2048 for VRAM
  headroom. Free after a 2048 pool at ctx64 ≈ 4.4 GiB; at ctx4096 ≈ 2.9 GiB.
- **K/V budget clamp:** `ctx` is clamped (halved down to 64) before K/V
  allocation if `K/V + 768 MiB cache floor + 128 MiB arena + 256 MiB margin`
  exceeds free VRAM. With default `--ctx 4096` on this machine no clamp was
  needed (free 5013 MiB before pool; K/V 1.5 GiB at 48 slots × 4096 × 1024 ×
  2 × 4 B). `ctx=64` ⇒ K/V 25 MiB. Effective cap exposed via `ctx_cap()` and
  used as `FemtoCpu.ctx`.
- **Non-ignored unit test** `femto_gpu::tests::expert_cache_lru_policy`:
  cold visit 8 misses/8 distinct slots, repeat all hits, LRU eviction after
  touching A0..A3, duplicate key in one visit, full new visit, 16-slot no-
  eviction case.

## 2. Wiring: `INF_FEMTO_GPU=1` / `--femto-gpu` (default off)

- `FemtoCpu::open` checks `INF_FEMTO_GPU` (`1/on/true/yes`; chained
  `0/off/false/no`/empty = off). If on, it opens a second mmap + `FemtoGpuForward`
  and stores it in `FemtoCpu.gpu`; any GPU open/alloc error logs
  `[femto] GPU backend unavailable (...); falling back to CPU reference` and
  builds the normal CPU reference. CPU path untouched when off.
- `prefill`/`decode_token`/`logits`/`pos`/`max_ctx`/`reset`/`set_pos` dispatch
  to the GPU when present; `nthreads()` reports 0 in GPU mode; CLI `run`/`chat`
  accept `--femto-gpu` (sets the env before `Session::open`; help line added).
  `Session::open_femto` is unchanged, so `serve` also gets GPU when the env is
  set (not live-tested here). The session open log still says "CPU reference";
  root should update it/docs.
- **Snapshots:** GPU mode reports `supports_state_snapshot() == false`;
  `snapshot_state`/`restore_state` return a clear error; `prefill_with_snapshots`
  runs the GPU prefill and returns no snapshots; `set_pos` resets when the
  requested pos differs; session falls back to replay. Log prints "snapshots
  disabled (replay)".
- `Runner`/serve/tokenizer/lib.rs not edited (env dispatch keeps scope small).

## 3. Oracle / CLI results (RX 6600M, `gpu_lock.py`, ctx 64 unless noted)

| run | expected oracle ids | GPU ids | result | time |
|---|---|---|---|---|
| `run --raw --prompt "Hello" --max-new 16 --token-ids --ctx 64` | `[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]` | **exact same** | **16/16** | 2,320.4 ms / 16 = **145.0 ms/tok** (c2048); 2,287.3 ms = 143.0 ms/tok (c3072) |
| `run --raw --prompt "The capital of France is" --max-new 8 --token-ids --ctx 64` | `[152717,13,68014,371,151451,149879,151194,149884]` | **exact same** | **8/8** | 1,452.8 ms / 8 = **181.6 ms/tok**; decode_step 207.5 ms |
| default `--ctx` (4096), `Hello` max-new 4 | `[11,149904,150087,153221]` | same | 4/4 | 531.5 ms / 4 = 132.9 ms/tok; prompt 292.5 ms; ctx kept 4096; pool 2046 MiB |
| `--femto-gpu` flag (env unset), prompt1 max-new 4 | `[152717,13,68014,371]` | same | 4/4 | 481.1 ms / 4 = 120.3 ms/tok |
| CPU default (env unset), `Hello` max-new 2 | `[11,149904]` | same | 2/2 | 8,072.2 ms / 2 = **4.04 s/tok** (16 threads, CPU reference unchanged) |
| `chat --femto-gpu --max-new 2 --ctx 64` (one turn) | — | — | GPU backend, generated 2 tok | prompt 16 tok 5,342 ms (cold cache), gen 194 ms |

Cache stats (per-token logs `r131_gpu_hello_c2048.log`, `r131_gpu_hello_c3072.log`,
`r131_gpu_prompt1.log`):
- **Hello 16:** hits 37.0 % (token0) → 84.1 % (t5) → 91.7 % (t15); overall
  **4896/6144 slices = 79.7 %**; misses 1,248 slices = 78.0/tok; upload
  **2,073.1 MB / 16 = 129.6 MB/tok** vs r130 no-cache 48 visits × 8 × 1.74 MB =
  **667 MB/tok (−80.6 %)**; evictions 16 (c2048), 0 (c3072); second run same
  hits/upload. 3,072 MiB pool: 1,849 slots.
- **prompt1 8 (+5 prompt):** hits 38.0 → 94.5 %; overall 3558/4608 = 77.2 %;
  misses 1,050 = 87.5/tok; upload 1,744.2 MB / 12 = 145.3 MB/tok; evictions 10.
- **Trace after cache** (`INF_FEMTO_GPU_TRACE=1`, token ~5): visit totals
  1.7 ms (8/8 hit: rec1 0.0, sub1 0.5, meta 0.5, upload 0.0, phase2 0.6),
  3.5 ms (6/8: upload 1.8), 5.5 ms (4/8: upload 3.5), 6.9 ms (2/8: upload 5.2).
  Upload is now only ~19 ms/tok at 129.6 MB/tok / ~6.9 GB/s; the remaining
  **~1.7 ms per visit × 48 ≈ 82 ms/token** is fixed per-visit overhead (two
  submits + 16-word router readback + phase1/phase2 compute), plus embedding/
  head; hence ~143–182 ms/tok rather than the 40–60 ms projection.

Speed summary: r130 prototype 287 ms/tok (bench mean 294–344) → **143–145 ms/tok**
(Hello, 2048/3072 pool) = **~2.0×**; forward test same-run CPU 1,442 ms/tok
(r130) → GPU ~10× in-run CPU; CLI CPU default 4.04 s/tok → GPU ~28×. Ignored
tests after cache: `gpu_femto_forward_matches_cpu` worst logits max_abs
**4.864e-5**, r=1.00000000, greedy `[152717,13,68014]`; `fwd summary` gpu
248.8 ms/tok average over 8 tokens including cold prompt; `forward_bench` mean
239.8 ms/token (5 prompt tokens, early 72–77 % hits).

## 4. Tests / build

- `cargo test --release -p inferdna2-engine --lib`: **62 passed / 25 ignored**
  (`expert_cache_lru_policy` new non-ignored; ignored count includes other
  agents' WIP tests; 25 ignored in shared tree).
- `cargo test --release --workspace`: exit 0 — engine 62 passed + 25 ignored,
  gguf 10, model 3, serve 65, tokenizer 11 (+1 ignored); 151 passed.
  (`r131_workspace_tests.log`; shared tree includes other round-131 agents.)
- All 7 ignored `femto_gpu::tests` pass (`--ignored --nocapture`, 65.64 s,
  `r131_femto_all.log`): ptq1_0 synthetic, real weights, ops, bench, FWHT,
  forward bench, forward matches.
- Release build green (`r131_build.log`; transient exe-in-use when another
  agent's server was running, retries succeeded).

## 5. Remaining / next

1. **Per-visit overhead is now the bottleneck** (~1.7 ms × 48 ≈ 82 ms floor):
   `sub1` 0.5 + `meta` 0.5 + `phase2` 0.6. To reach 40–60 ms/token: merge
   phase2 of visit i with phase1 of visit i+1 in one submit (halves submits,
   overlaps), reduce/overlap the router `meta` readback (0.5 ms/visit), or
   batch visits (hard: phase2 depends on router readback). No change made this
   round.
2. **Pool > 2 GiB / multi-chunk:** 3072 MiB single allocation worked (1849
   slots, 0 evictions); env allows up to 4096 (untested; single alloc may hit
   max allocation size, then retry-halves). Multi-buffer pool would cover all
   1536 loop-core experts even at larger ctx; default 2048 chosen for headroom.
3. **Snapshots** remain CPU-only (GPU replays; `supports_state_snapshot=false`);
   serve/chat multi-turn with GPU should be tested (one-turn GPU chat passed).
4. **Session log/docs** still call it "CPU reference"; root should update
   `open_femto` log/docs (`INF_FEMTO_GPU=1`/`--femto-gpu`,
   `INF_FEMTO_GPU_EXPERT_MB`, `INF_FEMTO_GPU_CACHE_TRACE`, snapshots disabled).
5. Fallback-on-GPU-init-failure path is implemented but was not forced live
   (no safe way to fail allocation without starving the shared GPU).
6. No `Runner::FemtoGpu` variant (env inside `FemtoCpu`); serve gets it via
   env; `--femto-gpu` added to CLI `run`/`chat`.
