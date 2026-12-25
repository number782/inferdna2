# Round 132 — femto GPU engine: per-visit floor cut (host meta readback + phase2/phase1 merge) + default pool 3072 MiB

Owner: `femto3` (task-21). Scope: `crates/inferdna2-engine/src/femto_gpu.rs` only
(no new shaders needed; no cli/runner/session/server/docs edits). Build:
`r132_build2.log` (release, exit 0), `r132_build3.log` (token-trace build, exit 0).

## 1. What changed

1. **Host-visible router meta readback (`read_f32_host` + `femto_mk_f32_host`).**
   r131 read the 16-word router meta with `read_f32(&a.meta, 16)` every visit:
   allocate a staging buffer, reset/record a transfer copy + barrier,
   `submit_wait`, map, destroy — **0.56 ms/visit** in the r132 A/B trace
   (0.5 ms in r131 quiet trace; ×48 = **~27 ms/tok**). `a.meta` is now allocated
   with `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`; after the phase-1
   `submit_wait` the layer calls `read_f32_host(&a.meta, 16)`, a direct
   map+copy+unmap (no staging alloc, no transfer command, no second
   submission). Other readbacks (final logits) still use `read_f32`.
2. **Phase2(i) + phase1(i+1) merged into one submit (`pending_phase2`).**
   `layer()` no longer submits its phase-2 FFN/MoE command buffer. It leaves
   the compute command buffer open (`pending_phase2 = true`); the next
   `layer()` appends its phase-1 recording to that same buffer (a barrier
   already exists after the final `rec_add` of phase 2) and the phase-1
   `submit_wait` now waits for **both** phase2(i) and phase1(i+1). `forward()`
   flushes the pending buffer (`flush_phase2`) before prelude-copy, each pass's
   bank copy, postlude, and the output head; `layer()` still records phase 2 in
   a fresh command buffer after reading meta/upload (needed because the next
   router readback is host-side). Per visit this removes one `submit_wait` +
   one begin/record boundary; trace labels: `sub1` now includes the previous
   phase-2 GPU time, `rec2` is only the begin+record of phase 2 (GPU time of
   phase 2 lands in the next visit's `sub1` or the flush), `host_total` is the
   host time through recording (excludes the pending phase-2 GPU time).
3. **Default expert-pool cap 2048 → 3072 MiB** (still `min(free_after_arena −
   384 MiB, 3072 MiB)`; `INF_FEMTO_GPU_EXPERT_MB` override, 0..4096; alloc
   failure halves+retries). Default ctx4096: free before pool 5013 MiB →
   **3072 MiB / 1849 slots**, ~1.9 GiB left; ctx64: free 6525 → 3072 (capped).
   c3072 had **0 evictions** on Hello16/prompt1 vs 16/10 at c2048. 4096 was
   not made default: it would leave <1 GiB at ctx4096 and c3072 already removes
   all evictions for these runs (cold-expert misses remain).
4. **Token-level trace** (only with `INF_FEMTO_GPU_TRACE=1`): one line/token
   `emb= layers= out+head= read= total=` (gated; zero cost when off).

## 2. Correctness

- **Hello 16/16 exact** (new binary, pool 3072):
  `[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`.
- **prompt1 8/8 exact**: `[152717,13,68014,371,151451,149879,151194,149884]`.
- **Default ctx4096 Hello 4 exact**: `[11,149904,150087,153221]` (pool 3072 /
  1849 slots; free before 5013 MiB); r131 recorded default-ctx Hello4 531.5 ms
  (4/4) with the same ids.
- `expert_cache_lru_policy` non-ignored unit test passes.
- Forward parity (`gpu_femto_forward_matches_cpu`, ignored) / remaining ignored
  femto tests: **7/7 pass** (`r132_femto_ignored.log`, 62.34 s): `gpu_ptq1_0_gemv_synthetic`, `gpu_fwht_matches_cpu`, `gpu_femto_real_weights`, `gpu_femto_ops_matches_cpu`, `gpu_femto_bench`, `gpu_femto_forward_matches_cpu` (logits/argmax/greedy vs CPU; >60 s under contention), `gpu_femto_forward_bench`. **Alloc-fallback exercised live:** inside `gpu_femto_ops_matches_cpu` the default 3072 MiB / 1849-slot pool alloc failed under co-tenant VRAM pressure (`vkAllocateMemory ... 3.00 GiB`), the code retried **924 slots**, and the parity tests still passed — the default-3072 safety path is verified under real pressure, not just in code.
- CPU default path untouched (`INF_FEMTO_GPU` unset); `FemtoCpu.gpu` fallback
  path unchanged; no CLI/runner/session edits.

## 3. Measurements

All runs: `INF_FEMTO_GPU=1`, `run --raw --prompt ... --token-ids --ctx 64`
unless noted. New = `scan_work/r132_femto_new.exe` (r132 patch, frozen 14:48;
`target/release` rebuilt 14:51 with token trace, same femto code). Base =
`scan_work/r132_target/release/inferdna2.exe`, a **mixed-tree** build (NOT
r131) used only for the same-window structural trace in 3.2; r131 numbers are
the recorded r131 runs (`tools/ref/femto_gpu_r131.md`). Logs
`r132_ab_*.log`, `r132_ab2_*.log`, `r132_tokentrace8.log`.

### 3.1 New vs r131 recorded references (baseline note)

**Baseline caveat:** `scan_work/r132_target` is **not** a pure r131 binary (it
was built from the shared worktree while r132 WIP was in the tree), and the
`r132_target` Hello16/prompt1 runs in the A/B groups were also hit by co-tenant
pollution (9,609 ms/16 and 2,335 ms/8). Those numbers are **discarded** and are
not used as a baseline. `r132_target` Hello4 trace/default runs (clean window)
are used only as a same-window structural comparison (3.2), not as r131
reference. The r131 baseline below is the recorded r131 run (same machine,
ctx64, pool c2048): Hello16 2,320.4 ms / 16 = 145.0 ms/tok, prompt1 1,452.8 ms
/ 8 = 181.6 ms/tok, default-ctx Hello4 531.5 ms / 4 = 132.9 ms/tok.

| Case | r131 recorded | r132 new (clean runs) | delta |
|---|---|---|---|
| Hello 16 gen (`--ctx 64`) | 2,320.4 ms / 16 = **145.0 ms/tok** (prompt 292.5 ms) | **1,938.5 ms / 16 = 121.2 ms/tok** (`r132_ab2_new_hello16.log`; prompt 274.6 ms; decode avg 129.2) and **1,976.6 ms / 16 = 123.5 ms/tok** (`r132_ab_new_hello16.log`; prompt 276.6 ms; decode avg 131.8) | **−15.2 to −16.4 %** |
| prompt1 8 gen (`--ctx 64`) | 1,452.8 ms / 8 = **181.6 ms/tok** (prompt 1,088.9 ms; 10 evictions at c2048) | **778.8 ms / 8 = 97.4 ms/tok** (`r132_ab2_new_prompt1.log`; prompt 963.6 ms; decode avg 111.3) and **800.2 ms / 8 = 100.0 ms/tok** (`r132_ab_new_prompt1.log`; prompt 977.4 ms; decode avg 114.3) | **−44.9 to −46.4 %** |
| default ctx4096 Hello 4 | 531.5 ms / 4 = **132.9 ms/tok** (pool 2046/1232 slots) | **476.6 ms / 4 = 119.1 ms/tok** (prompt 289.1 ms; pool 3072/1849 slots; exact ids) | **−10.4 %** |
| same-window Hello 4 + trace | n/a (see 3.2 caveat) | 473.9 ms / 4 = 118.5 ms/tok | — |

Exact ids in every run (Hello 16/16, prompt1 8/8, default Hello4 4/4). Prompt
processing also drops: Hello 292.5 → 274.6–276.6 ms; prompt1 1,088.9 → 963.6–
977.4 ms.

Drivers: (a) host-visible router meta removes a staging alloc + transfer
`submit_wait` every visit (0.56 ms/visit measured in the r132 trace; ×48 ≈
27 ms/tok); (b) phase2(i)+phase1(i+1) merged into one submit (~0.1 ms/visit,
plus one fewer host/GPU handoff); (c) default pool 3072 → 1849 slots, 0
evictions vs 16 (Hello16) / 10 (prompt1) at c2048, fewer expert uploads; r131
c2048→c3072 A/B was 145.0→143.0 ms/tok. The prompt1 gain is larger than the
Hello16 gain because prompt1's 8 generated tokens are dominated by c2048
eviction re-uploads (87.5 misses/tok, 145.3 MB/tok) which c3072 eliminates.

### 3.2 Per-visit trace (same-window structural diagnostic; base = mixed-tree `r132_target`, NOT r131)

Both runs were back-to-back in the clean 14:52 window; the base binary is the
mixed-tree build, so use this for the *relative* effect of meta+merge, not as
an r131 baseline. r131's own quiet trace was 1.7 ms/visit (rec1 0.0 + sub1 0.5
+ meta 0.5 + upload 0.0 + phase2 0.6; report `femto_gpu_r131.md`). Logs
`r132_ab_{base,new}_hello4_trace.log`.

Each token = 48 layer visits. Averages over 192 visits per binary:

| Visit class | mixed-tree base (`r132_target`) | r132 new | change |
|---|---|---|---|
| 8/8-hit visits, no upload (n=25) | **1.97 ms**: rec1 0.03 + sub1 0.75 + meta 0.58 + phase2 0.60 | **1.31 ms**: sub1 1.21 (prev phase2 + phase1) + rec2 0.00; rec1 ~0, meta gone | **−0.66 ms/visit (−33 %)** → ×48 ≈ **−32 ms/tok** fixed-floor reduction |
| visits with upload (n=167) | **4.68 ms**: sub1 0.67 + meta 0.55 + upload 2.82 + phase2 0.60 + rec 0.01 | **4.02 ms**: sub1 1.11 + upload 2.83 + rec2 0.00 | **−0.66 ms/visit**; upload unchanged |
| upload>0 slice hit rate | 4.8/8 | 4.8/8 | same |

The floor reduction is exactly the meta readback (−0.56 ms) plus one merged
submit (~−0.10 ms). r131 quiet trace was 1.7 ms/visit (sub1 0.5 + meta 0.5 + phase2 0.6 +
rec 0.0); removing the measured meta (0.56 ms) + merge (~0.1 ms) predicts a
r132 quiet floor of **~1.0–1.1 ms/visit (~48–53 ms/tok)**; the new binary
measured **1.31 ms/visit** in this loaded window (same-window mixed base
1.97). The remaining per-token budget is: 48 × visit floor + upload +
embedding + output head + logits readback (see 3.3).

### 3.3 Token-stage trace / cache stats

Token-stage instrumentation (`emb= layers= out+head= read= total=`) was added
to `forward` under `INF_FEMTO_GPU_TRACE=1` (`r132_build3.log`). The queued
trace run (`r132_tokentrace8.log`) **timed out behind gpu.lock** (900 s wait;
lock held by batch3/muse2), so the per-stage split and the c3072 per-token
hit/upload counters were **not captured** this round — only per-visit trace
(3.2) and total decode/upload figures from r131/r132 are available. Cache
facts: at c2048 r131 Hello16 was 79.7 % hits, 78.0 misses/tok, 129.6 MB/tok,
16 evictions; prompt1 77.2 %, 87.5 misses/tok, 145.3 MB/tok, 10 evictions; at
c3072 r131 recorded 0 evictions (Hello16) and 143.0 vs 145.0 ms/tok; r132
default pool logs `1849 slots x 1741824 B = 3071 MiB` at ctx64 and ctx4096.
The remaining unmeasured per-token cost (after ~50–63 ms floor and ~15–20 ms
upload) is embedding + Q3_K 200k-row output head + 800 KB logits readback;
next round should run the token trace in a quiet window and attack whichever
dominates (multi-row Q3_K head kernel if head-bound; keep upload overlapped /
pool 4096 for long runs).

### 3.4 Pool decision

- Keep default **min(free−384 MiB, 3072 MiB)**: at default ctx4096 free before
  pool 5013 MiB → 3072 MiB/1849 slots and ~1.9 GiB free after (tested: default
  ctx Hello4 exact, 119.1 ms/tok; base 2046 pool 154.8 ms/tok). At ctx64 free
  6525 → 3072.
- c3072 vs c2048 in r131: 0 vs 16 evictions (Hello16), 0 vs 10 (prompt1);
  c3072 was 143.0 vs 145.0 ms/tok in the r131 c2048/c3072 A/B.
- Not raising to 4096 by default: at ctx4096 that leaves <1 GiB and c3072
  already has 0 evictions for Hello16/prompt1 (gains beyond c3072 would only
  appear on longer generations with larger unique-expert working sets).
  `INF_FEMTO_GPU_EXPERT_MB=4096` remains available; alloc-failure halving still
  applies.

## 4. Tests / build

- `cargo test --release -p inferdna2-engine femto_gpu::tests::expert_cache_lru_policy`: 1 passed.
- Ignored femto GPU tests: **7/7 pass** (`r132_femto_ignored.log`, 62.34 s; see section 2).
- `cargo test --release --workspace`: **160 passed / 25 ignored / 0 failed** (`r132_femto_tests.log`, exit 0): engine 62 + 25 ignored, gguf 10, model 3, serve 74 (other agents' WIP tests in the shared tree), tokenizer 11. `cargo build --release`: exit 0 (`r132_build3.log`; 14:51:56 exe includes token trace).
- `cargo build --release`: exit 0 (twice; `r132_build2.log`, `r132_build3.log`).
- No locks left held; no unrelated PIDs killed.

## 5. Limits / next

- Target <100 ms/tok: **prompt1 generation is at 97.4–100.0 ms/tok average**
  and Hello16 at **121.2–123.5 ms/tok average** including cold expert fill
  (r131 145.0 / 181.6); warm-cache steady-state tokens are the lower bound
  here. Remaining cost is ~50–53 ms visit floor + cold/upload expert fill +
  output head/readback (token-stage trace not captured this round).
- `sub1` still waits for phase2(prev)+phase1; phase1 itself needs the router
  meta before phase 2 can be recorded. Next levers: overlap expert upload with
  phase-1/head work (transfer/compute queue sync), batch multiple visits
  (limited by the sequential residual across layers), a multi-row Q3_K head
  kernel (if token trace shows head dominates), and GPU-side router-driven
  expert gather to avoid the host meta round-trip entirely.
- GPU snapshots remain unsupported (replay); serve-env path untouched; GPU
  init-failure fallback untouched.
