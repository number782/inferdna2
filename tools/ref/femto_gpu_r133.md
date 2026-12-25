# Round 133 femto report (`femto4`, task-27) — HALTED at lead order 20:25

**State at halt:** working tree has our edit in `crates/inferdna2-engine/src/femto_gpu.rs` only
(+261/−60 uncommitted; `femto_cpu.rs`, shaders, CLI, runner, serve, docs untouched). No lock held
by us (`gpu.lock` absent on last check; no `r133_femto*` processes). Clean-tree binary built OK:
`tools/ref/scan_work/r133_femto_target/release/inferdna2.exe` (worktree
`tools/ref/scan_work/r133_femto_src` = detached `6eb92ae` + our `femto_gpu.rs`; build log
`r133_femto_clean_build3.log` exit 0, 20:24). `scan_work/r133_base.exe` is the r132 release binary
used as the A/B baseline. **Not run before HALT:** pool-4096 test, long-gen (32/64) runs, 7 ignored
GPU tests, workspace tests, prompt1/ctx4096 re-check with the new binary (root: verify sequentially).
The main-tree exe was also built earlier (`r133_femto_build1.log`, pre-threads-default, contains other
agents' WIP) — use the clean worktree binary for anything pending.

## What changed (only `femto_gpu.rs`)

1. **Pipelined expert upload (`upload_regions`):** two persistently-mapped `HOST_CACHED` staging
   buffers + two transfer command buffers/fences; regions split into 2–6 byte chunks (target 4 MiB,
   split only when >3 MiB); each chunk is submitted asynchronously (`submit_async`, per-slot fence)
   and chunk k+1 is copied on the host while chunk k is in flight on the transfer queue
   (`wait_fence` only when reusing a slot / at end). Persistent `vkMapMemory` (no map/unmap per
   visit), no per-call staging alloc. 16 MiB minimum per slot; grows if a chunk needs more.
2. **Parallel host copy:** within a chunk, bytes are split into N balanced tasks copied by
   `std::thread::scope` threads. **Default N=4** (measured best; 8 no better). Thread count, chunk
   size, split threshold, pipelining and tracing are env-overridable:
   `INF_FEMTO_GPU_UPLOAD_THREADS` (default 4), `INF_FEMTO_GPU_UPLOAD_CHUNK_KB` (4096),
   `INF_FEMTO_GPU_UPLOAD_SPLIT_MIN_KB` (3072), `INF_FEMTO_GPU_UPLOAD_PIPE=0` (single chunk),
   `INF_FEMTO_GPU_UPLOAD_TRACE=1` (per-call `bytes/n_chunks/copy/submit/wait/total`).
   No numerical change: copies go to disjoint slice offsets; Hello16 ids identical in every run.
3. No change to pool default (still 3072 MiB / 1849 slots), router/meta path, head/readback, or
   compute graph.

## 1. Token-stage split — DONE (measured; box loaded, warm vs cold)

`INF_FEMTO_GPU_TRACE=1` gives per-forward `emb= layers= out+head= read= total=`; per-visit lines
give `rec1/sub1/meta/upload/rec2/host_total`. Important accounting: for `--max-new N` the first
token is generated during `prompt processed` (pos 0) and `generated N tokens in X ms` covers the
remaining forwards; the r132 convention quoted `gen/N` (e.g. 121.2 ms/tok), whereas true
`(prompt+gen)/N` is ~18 ms higher for N=16 (pos0 ≈ 290 ms). Both are given below.

**Old r132 binary, warm second run** (`r133_hello16_trace_warm.log`, same lock, loaded box):
- `prompt=291.7`, `gen=2019.5`, `wall=3.77 s`; 16 forward-time sum **2303 ms = 144.0 ms/forward**
  (trace-instrumented; plain warm gen 1949–2014 ms + prompt 277–292 → **139–143 ms/forward**;
  in-run trace overhead on the gen phase ≈ 0–3 %, per-layer trace lines mostly in pos0/pollution).
- Sum over 16 forwards (trace): `emb=3.9 ms` (0.24/fwd), `layers=2199.8` (137.5/fwd), `head=83.8`
  (5.24/fwd), `read=15.8` (0.99/fwd). Inside layers: `sub1=872.7` (**54.5/fwd**; includes merged
  phase2(i−1)+phase1(i) GPU time), `upload=1162.6` (**72.7/fwd**; plan+mmap read+H2D),
  `rec1=8.8`, `rec2=6.0`, meta=0.0 (direct map), rest ~9 ms/fwd (plan/region/Instant overhead).
- Per-forward evolution: t0 `291.5` (upload 216.4; 142/384 hits), t3 `133.3`, t13 `116.2`, t14
  `103.8` (upload 26.3; 360/384 = 93.8 % hits), t15 `100.9`; hits 4896/6144 = 79.7 %, expert bytes
  ≈ 136 MB/token. **High-hit steady state: ~100–104 ms/forward with trace (~90–95 plain), i.e.
  54 ms compute+submits + 6.2 ms head/read + 0.2 emb + ~26–31 ms upload.**
- **Cold first run** (`r133_hello16_trace_cold.log`, page cache not holding expert file):
  `wall=18.13 s`, `prompt=2579.1`, `gen=9561.2`, **total 12 132 ms = 758 ms/forward**; trace sums:
  `sub1=970.7` (60.7/fwd), **`upload=10850.0` (678/fwd = 89 % of total)**, head 85.5, read 16.9,
  emb 4.2. 2175 MB of misses / 10.85 s ⇒ **≈200 MB/s S: disk** (matches the 180–250 MB/s spec).
  Cold is disk-read-bound, not compute/PCIe-bound.

**Conclusion:** warm floor = ~54 ms compute+submits + ~6 ms head/read + ~0.2 emb ≈ 60 ms/forward,
plus upload (26–31 ms high-hit, 73 ms 16-token avg warm, 678 ms cold). The 8/8-hit visit floor
(r132: 1.31 ms/visit; our warm trace `sub1` 54.5 ms/tok ≈ 1.14 ms/visit) is unchanged; upload is
the lever. Trace instrumentation itself is usable (plain vs trace within noise when the box is not
thrashing); the earlier 2303 ms trace total is trace-instrumented sum, not plain.

## 2. Upload overlap — DONE (real win; `femto_gpu.rs` above)

Same-window interleaved A/B, Hello16 ctx64 greedy, all ids identical
`[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`:

| run (window) | prompt ms | gen ms | gen/16 ms | (prompt+gen)/16 ms | ids |
|---|---:|---:|---:|---:|---|
| base r132 a (ab2) | 298.2 | 1995.1 | 124.7 | 143.3 | exact |
| base r132 b (ab2) | 296.6 | 2032.3 | 127.0 | 145.6 | exact |
| base r132 a (g2) | 296.8 | 2063.5 | 129.0 | 147.5 | exact |
| base r132 b (g2) | 294.8 | 2046.1 | 127.9 | 146.3 | exact |
| **new t4 a (ab2)** | 172.9 | **1697.5** | **106.1** | **116.9** | exact |
| **new t4 b (ab2)** | 176.6 | **1720.4** | **107.5** | **118.6** | exact |
| **new t4 a (g2)** | 176.2 | **1768.6** | **110.5** | **121.6** | exact |
| **new t4 a2 (g2)** | 206.6 | **1803.4** | **112.7** | **125.6** | exact |
| **new t4 b (g2)** | 184.3 | **1773.4** | **110.8** | **122.4** | exact |
| new t2 a/b | 195.4 / 209.5 | 1725.2 / 1776.8 | 107.8 / 111.1 | 120.1 / 124.1 | exact |
| new t1 a (b polluted 5847.3) | 237.9 | 1870.9 | 116.9 | 131.8 | exact |
| new t8 a | 209.2 | 1771.6 | 110.7 | 123.8 | exact |
| new t4 chunk 2 MiB / split 1 MiB | 212.8 | 1860.4 | 116.3 | 129.6 | exact |
| new pipe=0 (earlier window) | 276.5 / 302.7 | 2134.8 / 2181.8 | 133.4 / 136.4 | 150.7 / 155.3 | exact |

- **gen/16: base mean 127.1 → t4 mean 109.5 ms (−13.8 %)** (ranges −13.3 % in g2 to −15.1 % in
  ab2); **true (prompt+gen)/16: 140.7 → 121.1 ms (−13.9 %)**; prompt phase **296.6 → 183.3 ms
  (−38 %)** because pos0's 384-slice upload is copied in parallel. Warm wall 3.7–3.8 s → 3.1–3.3 s.
- Upload-trace decomposition (expert calls only; opener = 53–54 calls, 826–840 MB dense uploads,
  275–311 ms at open):
  - t1 (`new_hello16_uptrace`): 515 calls / 135.0 MB/tok; **copy 45.7**, submit 0.76, **wait 15.7**,
    total **62.3 ms/tok** (pipelining already hides transfer behind copy).
  - t2 (`new_t2_uptrace`): 516 calls / 135.8 MB/tok; **copy 38.9**, submit 1.35, **wait 15.0**,
    total **55.4 ms/tok** (2 threads cut copy 1.17×). t4 not traced but A/B implies total ≈ 50–52
    ms/tok (copy ~34–36 + wait ~15) — parallel copy is the main win; pipelining/async submit hides
    ~0.45 ms per upload call vs the old map→copy→unmap→submit_wait path.
  - Chunk mix (t2): 1-chunk 208 calls (1.74 MB), 2-chunk 126 (3.48), 78 (5.23), 50 (6.97),
    3-chunk 21 (8.71), 6 (10.45), 3 (12.19), 4-chunk 24 (13.93); 32.2 expert calls/tok.
  - `pipe=0`/chunk-2MiB/1-thread/8-thread all worse or equal (table); default t4 + 4 MiB target is
    the kept config.
- **Why this is copy/transfer overlap, not next-visit prefetch:** the next visit's expert ids come
  from its router, which depends on phase2(i) output (via residual); and token t+1's routers depend
  on token t's final output + next embedding. So the next visit's misses are unknowable until the
  current visit's GPU work finishes. What is independent is the host memcpy vs PCIe transfer of the
  current visit's slices, plus splitting the copy across threads — both implemented and measured.
- Remaining upload cost: ~135 MB/tok memcpy from mmap at ~3.5–4 GB/s (2–4 threads; 4 threads only
  ~1.2× over 2 → likely memory-bandwidth/CPU contention on this loaded box), + ~15 ms/tok last-chunk
  waits. Further ideas (not done): persistent copy worker pool, eliminating copy via pinned/imported
  host memory (not exposed by our Vulkan layer), or reducing the 78 cold misses/tok (policy/capacity;
  see pool item).

## 3. Pool 4096 at default ctx4096 — BLOCKED at HALT (not run); analysis + default unchanged

- Default remains `min(free_after_arena−384 MiB, 3072 MiB)` = **3072 MiB / 1849 slots** (ctx64/4096);
  no code change. At ctx4096 free-before-pool = 5013 MiB; 4096 would leave ~917 MiB (+384 rule not
  applied to the cap itself), i.e. risky under co-tenant VRAM pressure (other agents already
  caused 1849→924-slot fallback in r132) and no fit/safety test was run.
- Expected gain is zero for this workload: Hello16 touches 1248 distinct expert slices
  (6144 visits − 4896 hits) < 1849 slots; r131/r132 showed 0 evictions at c3072 (16/10 at c2048).
  Bigger pool only matters for longer runs (>~1850 distinct slices, e.g. 64-gen/multi-prompt) or
  if evictions appear; then `INF_FEMTO_GPU_EXPERT_MB=4096` can be tested.
- Root follow-up if wanted: `INF_FEMTO_GPU_EXPERT_MB=4096` ctx4096 Hello4 (check pool line slots,
  ids `[11,149904,150087,153221]`, free VRAM) and 64-gen ctx128 3072 vs 4096 with
  `INF_FEMTO_GPU_CACHE_TRACE=1` (evictions/upload/ms).

## 4. GPU-side router→gather / multi-row Q3_K head — NEGATIVE bottleneck evidence (not implemented)

- Router/meta readback is already **0.0 ms** (direct-mapped `read_f32_host`; trace `meta=0.0`);
  removing it cannot help. The cost attributed to experts is **upload of slices into VRAM** (73 ms/tok
  warm, 678 ms/tok cold), which still has to happen on a cache miss even with a GPU-side router;
  keeping indices on device only removes the 16-float readback (already ~0).
- Head/readback: `out+head` = **5.24 ms/fwd** (mix+norm+FWHT+200k-row Q3_K GEMV+softcap) + read
  **0.99 ms/fwd** = 6.23 ms ≈ 4–5 % warm / 0.8 % cold. Multi-row head only helps >1 token rows; this
  is single-token decode. Not the lever. (Persistent logits readback staging could save ~0.2–0.5 ms
  and a persistent head-row batching does not apply; not done.)

## 5. Batched visits — BLOCKED on data dependency (not implemented)

Layer visits are strictly sequential: phase1(i) needs residual/block output of phase2(i−1);
loop passes 1/2 need previous pass output. r132 already merged phase2(i)+phase1(i+1) into a single
submission (1 `submit_wait` per visit; `sub1` = 54.5 ms/tok including merged GPU time). The 8 routed
experts within one visit are already recorded in one command buffer/submit. Batching multiple
slots' phase1 would require independent forward passes (only possible across sequences, not one
token), so no safe win here; the only independent work (slice copies) is pipelined in item 2.

## 6. Auto-enable for long generations — partial data collected; recommendation

Measured (Hello16 = 16 forward steps; `wall` = process wall incl model load + GPU init):
- **Cold** (old binary, page cache not holding expert file): `wall 18.13 s`, load ≈6 s, prompt
  2.58 s, gen 9.56 s → **758 ms/forward**, disk-bound (~200 MB/s).
- **Warm** (expert file in page cache): old r132 wall 3.5–3.8 s, 139–143 ms/forward; new t4 wall
  3.1–3.3 s, **117–121 ms/forward** (gen/16 106–113 ms). Prompt phase 0.17–0.21 s.
- Old r132 recorded references (for comparison): CPU CLI **4.04 s/tok** warm, in-run **1.44 s/tok**;
  prompt1 5 tokens **14.5 s warm / ~125 s cold**; GPU r132 Hello16 121–123 ms/tok (gen/16
  convention; true/forward ~140), prompt1 97–100 ms/tok (gen/8; gen 779–800 ms + prompt 964 ms),
  default-ctx Hello4 119.1 ms/tok (gen/4; prompt+gen ~?).
- A fresh prompt/process has an empty VRAM cache: `prompt1` warm run after Hello16 in the same
  driver still spent `prompt=3000.5 ms`, `gen=1971.2 ms/8` (246 ms/tok gen; 13 forwards) because its
  expert set was cold in VRAM/page cache (first-touch disk reads), whereas r132's 97–100 ms/tok
  was with those experts warm. For long generations the miss rate falls (t14 93.8 % hits → ~104 ms
  forward with trace) and experts amortize.
- **Recommendation:** enable GPU **by default for `run`/`chat` when the GPU path opens** (keep
  `INF_FEMTO_GPU=0`/`--femto-gpu`-off escape hatch and the existing CPU fallback on open/alloc
  failure), and for serve via the same default/env after serve-mega's force-replay fix for
  `inkling2` (`supports_state_snapshot()==false`; GPU snapshots unsupported → session must replay).
  Rationale: warm GPU is ~12–35× faster per forward than CPU (4.04 s/tok CLI, 1.44 s/tok in-run);
  even cold GPU 16-token wall (18 s incl 6 s load) beats CPU warm 5-token 14.5 s / 16-token
  ~65 s+; cold 758 ms/forward still beats CPU in-run 1.44 s/tok. **Before flipping default, root
  must:** (a) verify prompt1 8/8 and ctx4096 Hello4 exact with the new binary; (b) run 7 ignored
  GPU tests + workspace tests; (c) re-check alloc fallback; (d) test 32/64-gen warm timing (not
  run due HALT) and VRAM fit with pool 3072 under co-tenant load; (e) check serve replay/stale-state
  path (lead note: serve-mega fixing). For `--prompt-ids`/oracle comparisons keep explicit CPU.

## Files / artifacts

- Source: `crates/inferdna2-engine/src/femto_gpu.rs` (+261/−60). Clean worktree:
  `tools/ref/scan_work/r133_femto_src/` (git worktree detached `6eb92ae`; can be removed with
  `git worktree remove --force tools/ref/scan_work/r133_femto_src` after validation/cleaning
  `.git/worktrees`). Clean binary: `tools/ref/scan_work/r133_femto_target/release/inferdna2.exe`.
  Baseline: `tools/ref/scan_work/r133_base.exe` (r132 release binary).
- Logs (scan_work, ignored): `r133_hello16_trace_cold.log`, `r133_hello16_trace_warm.log`,
  `r133_hello16_plain_warm.log`, `r133_hello16_plain_warm2.log`, `r133_prompt1_plain_warm.log`,
  `r133_default_hello4_warm.log`, `r133_new_hello16_uptrace.log`, `r133_new_t2_uptrace.log`,
  `r133_new_hello16_a/b.log`, `r133_new_t1/t2/t4_a/b.log`, `r133_base_a/b.log`,
  `r133_new_hello16_pipe0_a/b.log`, `r133_g2_*`, `r133_ab2_run.log`, `r133_new1_run.log`,
  `r133_g2_run.log`, `r133_base_run.log`, `r133_femto_clean_build*.log`.
- Scripts: `r133_driver.py` (sequential cases + env/exe), `r133_femto_trace.py` (trace parser /
  per-token sums), specs `r133_spec_*.json`; first hand-run trace `r133_femto_trace_hello16.log`
  (UTF-16 from PowerShell, polluted/loaded).

## Root verification checklist (not run — HALT)

1. `cargo test --release -p inferdna2-engine femto_gpu::tests -- --ignored` (7 tests ~60 s, under
   `gpu_lock.py 900`) — note this compiles the engine test binary (~1 min) and must not run
   concurrently with other GPU jobs.
2. New-binary exactness: Hello16 (already exact in all A/B runs), prompt1 8
   `[152717,13,68014,371,151451,149879,151194,149884]`, ctx4096 Hello4 `[11,149904,150087,153221]`,
   alloc-fallback (e.g. `INF_FEMTO_GPU_EXPERT_MB=4096` at ctx4096 or tight free VRAM), CPU/default
   unchanged (`INF_FEMTO_GPU` unset).
3. `cargo test --release --workspace` + `cargo build --release`.
4. Optional: pool-4096 + 64-gen test; 32/64-gen auto-enable data; report numbers if enabling
   default.

**Bottom line:** upload overlap (pipelined double-buffer + 4-thread copy) is a verified ~14 % gen /
~18 % total win on warm Hello16 (127→110 ms gen/16; 141→121 ms/forward; prompt −38 %), ids exact;
the cold path is disk-bound (758 ms/forward) and the warm high-hit floor is ~90–100 ms/forward
(54 ms compute+submits, 6 ms head/read, ~26–35 ms upload), so **<100 ms/tok steady state is close
but not reached at 16 tokens**; pool 4096/router-gather/head/batched-visits are closed by analysis
(no expected gain or blocked by dependency), with pool fit/long-gen and full tests left for root
after the halt.
