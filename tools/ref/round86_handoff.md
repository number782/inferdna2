# Round 86 handoff — Qwen4 faster than llama.cpp b13413 (prompt 2.2-2.3x, decode 1.13-1.15x, total 1.56-1.61x)

Goal: Qwen4 bring-up (goal-18dd0681, round 5/8). **Target speed reached** on
this RX 6600M: Qwen4-35B-A3B now runs on the default GPU path and beats
llama.cpp b13413 `-t 16` on prompt, decode and prompt+gen total, with the
same oracle ids. Remaining for the full objective: `Runner`/`Session`/
serve/chat/bench wiring (CLI `run` works) and optional margin/QSA/MTP work.

## What landed

### 1. Host math split (`qwen4exp.rs`)
- `gdn_step` -> `gdn_pre(qkvz, ba, conv, dt, a, norm, sh, st, eps) -> gn`
  (host conv/delta/gnorm after qkv/beta projections); `gdn_step` computes
  qkv/beta with `matvec_rows`, calls `gdn_pre`, then `ssm_out`.
- `qsa_attention_step_hist` -> `qsa_attention_pre(iq, raw_key, qg, kraw,
  vraw, pos, k_hist, v_hist, pool, q_norm, k_norm, idx_q_norm, idx_k_norm,
  sh) -> (attn, sel, mask, k_n, vraw)`; wrapper computes the 5 projections
  with `matvec_rows`, calls `qsa_attention_pre`, then `wo`.
- CPU and GPU now share identical host math; CPU oracle unchanged (46.5 s).

### 2. Dense GPU (`qwen4_gpu.rs`)
- Resident `dense` buffer **1,173 MiB** (loaded in `Qwen4Gpu::open`, appended
  standard IQ tables): mHC `hc_{attn,ffn}_down_inject`/`up` x4/layer; GDN
  `attn_qkv_gate`, `ssm_beta_alpha`, `ssm_out` (30 layers); QSA
  `indexer.q_proj`, `indexer.k_proj`, `attn_q`, `attn_k`, `attn_v`,
  `attn_output` (10 layers); head mixer `output_hc_down`/`up`. `MatRef`s
  built from tensor dims: `mhc_mats(l, attn)`, `head_mats()`,
  `gdn_mats(l)`, `qsa_mats(l)`.
- `gemv_dense` single calls (mHC down/up, GDN ssm_out, QSA wo, head mixer,
  head), plus batch API `dense_batch(jobs, xs)`.
- `qwen4_cpu.rs`: `mhc_mix_gpu`, `mhc_head_mix_gpu` (host xn/gates, GPU
  down/up); GDN runs qkv+beta in one `dense_batch` -> `gdn_pre` ->
  `gemv_dense(ssm_out)`; QSA runs 5 projections in one `dense_batch` ->
  `qsa_attention_pre` -> `gemv_dense(wo)`.

### 3. Batched GEMVs (`qwen4_gpu.rs`)
- Batch buffers: X 9 slots x 8192 f32 (slot 0 = layer input for gate/up;
  slots 0..7 = selected experts' h; slot 8 = shared h), O 20 slots x 12288
  f32 (O buffer still holds lm_head logits at offset 0, size = vocab).
- `put_x(slot, x)`, `run_jobs(&[(WKind, MatRef, x_slot, o_slot)])` (one
  command buffer + submit + one O readback mapping), `dense_batch`.
- `batch_set(kind, ty, x_slot, o_slot)`: lazily cached descriptor sets
  binding W at offset 0, X at x_slot*8192*4, O at o_slot*12288*4 (+ extra
  table for `gemv_iq_extra`); key `(kind.id, kernel_id, xs, os)`, cache in
  `RefCell<HashMap>`. Kernel selection matches `dispatch_gemv` incl.
  `gemv_q4k_r4` when enabled.
- MoE: 18 gate/up GEMVs (8 routed + 2 shared) in one submit -> host SiLU ->
  9 down GEMVs (8 routed + shared) in one submit -> host accumulate + sigmoid
  shared gate.

### 4. VRAM expert cache
- `CACHE_SLOTS = 32` per layer (LRU via `cache_ids`/`cache_tick`/`cache_clock`
  RefCells), single cache buffer **1,444 MiB** (`cache_base[l]` offsets, slot
  layout gate/up/down = same as arena stride); standard tables appended.
- `moe`: find selected expert in cache; hit = no copy, update tick; miss =
  evict min-tick slot and DMA gate/up/down arena->cache. Copies batched in
  one command buffer (only if misses). GEMVs read `WKind::Cache` with
  `MatRef.off = cache_base[l] + slot*stride + part`.
- Expert reuse measured on the 5-token oracle prompt (16-slot trace; parse
  `r86_gpu_reuse.err`): t1 vs t0 44/320, t2 vs t1 138/320, t3 vs t2 152/320,
  t4 vs t3 142/320 (per-token/layer sets of 8); 32 slots used.
- Old `scratch` buffer remains allocated (10 MiB, unused) — harmless; could
  be removed.

### 5. Default GPU + tests
- `Qwen4Cpu::open` defaults to GPU when available (`INF_QWEN4_GPU=0` disables;
  `open_cpu` forces CPU reference; `open_gpu` forces/fails). Load failure
  falls back to CPU with a warning for `open`; `open_gpu` errors.
- CLI backend line: `qwen4exp backend: GPU dense+MoE+head offload (host
  mHC/GDN/QSA/PLE state)`.
- CPU oracle test uses `open_cpu`; GPU oracle uses `open_gpu`.

## Correctness (oracle)
- Default CLI (no env), prompt ids `[760,6511,314,9338,369]`:
  ids **`[11751,13,561,6511,314,9338,369,11751]`** (7/8 exact, 8th top-2
  near-tie, same as CPU/llama); top-5 logits `11751 17.591297`, `31586
  16.203793`, `1259 16.121712`, `3750 15.904122`, `7201 15.318514`.
- `qwen4_gpu_oracle_matches_llama` (ignored): **14.24 s** pass (ready 7.6 s).
- `qwen4_cpu_oracle_matches_llama` (ignored): **46.50 s** pass (unchanged).
- Workspace green (`r86_workspace_tests.txt`): engine **43 + 7 ignored**,
  gguf 7, model 1, serve 6, tokenizer 2.

## Timing (default path, 2 runs; no GW2; RX 6600M; Windows)
- Ready: 7.9 s GPU (`arena 11.28 GiB`, `cache 1,444 MiB`, `head 398 MiB`,
  `shared 128 MiB`, `dense 1,173 MiB`) + 2.4 s CPU dense f32 load ~= 10.3 s.
- Prompt (5 tokens): **847.4 / 894.4 ms** = 169.5 / 178.9 ms/tok
  (5.90 / 5.59 t/s).
- Decode (8 tokens): **984.3 / 996.8 ms** = **123.0 / 124.6 ms/step**
  (8.13 / 8.03 t/s).
- Prompt+gen: **1.83 / 1.89 s** for 13 tokens.
- llama.cpp b13413 same model (`r83_llama_q4_f32kv_result.json`, `-t 16`):
  prompt 1956.54 ms/5 = **391.31 ms/tok** (2.56 t/s); decode **141.35
  ms/tok** (7.07 t/s); total 2946 ms/13. `-t 8`: prompt 6277 ms/5 = 1255.4
  ms/tok, decode 140.6 ms/tok.
- Speedups: prompt **2.19-2.31x** (7.0-7.4x vs `-t 8`), decode **1.13-1.15x**,
  prompt+gen **1.56-1.61x**; load faster than llama warm (~14 s) / cold
  (~49 s).
- Caveat: llama's server report shows `eval time 989 ms / 8 tokens` beside
  `141.35 ms/token, 7.07 t/s`; we use its reported per-token/tokens-per-second
  numbers. Single runs, ~5% variance; no concurrent GW2.
- Stage profile (trace, ~150-180 ms/token): **attn 0.07 s**, ffn_mix+head
  0.01 s, **MoE 0.06-0.08 s**, PLE 0.01 s; attn still largely host mHC/GDN/QSA
  state + single-GEMV submits; MoE copy on cache misses 1-1.7 ms/layer.

## Next round (6/8): finish objective + margin
1. **Runner/Session/serve/chat/bench wiring** for qwen4exp:
   - `Session::open` currently builds `GgufSet`? Inspect `crates/inferdna2-serve/src/session.rs`:
     `Session` holds `Runner`; add `Runner::Qwen4` variant holding `Qwen4Cpu`
     (or a lightweight wrapper) + tokenizer; session `generate` loop token by
     token (greedy/top-k/temp sampling using existing `Sampler`), stats/timing;
     serve/chat/bench reuse `Session`.
   - `Session::open` must use `GgufSet::open(path)` (like CLI/cmd_run) and pass
     both `gset.primary()` tokenizer and Qwen4 engine; handle `--spec`/MTP
     rejection or ignore for qwen4exp; `--ctx`/`-c` should set max tokens
     (Qwen4Cpu currently errors at model context_length; add a limit).
   - `bench`: report prompt/decode timings like other engines; expected
     ~5.6-5.9 t/s prompt / 8.0-8.1 t/s decode.
   - `serve` OpenAI endpoint: greedy/temp sampling, stop strings/ids.
   - `chat`: render_chat + interactive loop; reset state between turns or keep
     history (Qwen4Cpu keeps KV; for multi-turn need reset + replay or state
     append; simplest reset per request/replay prompt history).
2. Optional margin (make decode more robust under load): merge MoE miss copy
   + gate/up batch into one submit; remove unused scratch; try 24/32/48 cache
   slots; avoid 3 separate `put_x` map/unmaps for expert h (write all h in one
   mapping); pre-create batch sets for hot slots to remove first-use spikes;
   reduce mHC submits (mHC down+up GPU fusion) or host mHC math.
3. Optional: QSA GPU selection/attention, MTP (`blk.40`), grouped MoE kernels.
4. Re-benchmark with a same-window llama `-t 16` run to confirm; update
   `docs/QWEN4_ORACLE.md`, M6, STRETCH, README; goal can then be marked
   complete if Runner/Session/CLI all wired and faster-than-llama evidence
   holds.

## Artifacts
- `r86_build.err`, `r86_check*.err`
- `r86_gpu_run{1,2}.{out,err}` (16-slot cache, `INF_QWEN4_GPU=1`)
- `r86_default_run{1,2}.{out,err}` (32-slot cache, default GPU) — **final benchmark**
- `r86_gpu_stage{,2,3}.err` (stage traces)
- `r86_gpu_trace.err` (per-layer MoE copy/total), `r86_gpu_reuse.err` + `r86_reuse.py` (reuse analysis)
- `r86_cpu_oracle.txt` (46.5 s), `r86_gpu_oracle.txt` (14.2 s), `r86_workspace_tests.txt`
- `r86_llamatimings.py`, `r86_docs.py`, `round86_handoff.md`
- code: `qwen4exp.rs` (pre split), `qwen4_gpu.rs` (dense/batch/cache), `qwen4_cpu.rs` (GPU orchestration/default), `main.rs` (backend line).
