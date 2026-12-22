# Round 85 handoff — Qwen4 GPU offload for MoE + head (0.93 s/step; host attn dominates)

Goal: Qwen4 bring-up (goal-18dd0681, round 4/8). **Qwen4 now runs with GPU
MoE+head offload**, oracle ids unchanged, 3.2x faster than parallel CPU
(0.93 s/step vs 2.97), but still ~6.6x slower than llama `-t 16` (141 ms/tok)
because host mHC/GDN/QSA math dominates (0.72 s/token). Next: dense
projections to GPU, then batch/fuse GEMVs + MoE, Runner/Session/serve.

## What landed
- **`crates/inferdna2-engine/src/qwen4_gpu.rs`** (`Qwen4Gpu`; ~570 lines):
  - Vulkan/FwdKernels + mapped host-visible X (8192 f32) / O (vocab f32)
    buffers; per-buffer descriptor sets (`KSets`) for `gemv_iq`,
    `gemv_q4k`/`_r4`, `gemv_q5k`, `gemv_q6k`, `gemv_q8k0`, `gemv_bf16`,
    `gemv_iq_extra` (4 bindings incl. extra-IQ table buffer).
  - Resident: Q6_K `output.weight` (397.9 MiB), 40 shared experts
    (gate/up/down Q8_0, 127.5 MiB). Both appended with standard IQ tables
    (`tab_word`); helper `build_weight_buffer`.
  - Expert arena: all 120 `ffn_{gate,up,down}_exps` tensors copied from the
    mmap into VirtualAlloc'd RAM and imported via
    `VK_EXT_external_memory_host` (11.28 GiB, 120 tensors, ready 5.8 s);
    `Qwen4Gpu` frees arena on Drop. 10.3 MiB device scratch (max slot stride
    from per-layer tensor byte sizes).
  - `moe(l, ids, ws, x, ...)`: copies selected 8 experts from arena to
    scratch slots **k=0..7** via `cmd_copy_buffer` + transfer→compute
    barrier; per expert gate GEMV, up GEMV, host SiLU, down GEMV, host
    weighted accumulate; shared expert 3 GEMVs + host `sigmoid(dot(x,
    gate_inp))`; per-call submit/wait (one command buffer reused).
  - `head(h)` = Q6_K GEMV to O buffer; returns logits.
  - **Bug fixed**: initial scratch `dst`/`base` used expert id `ex` instead
    of slot `k`, writing up to 255*stride past the 10.3 MiB scratch; caused
    the first run to stall >10 min (GPU OOB). Now `dst = base = k*stride`.
  - Debug env `INF_QWEN4_GPU_TRACE=1` prints gemv/moe timings.
- **`qwen4_cpu.rs`**: `gpu: Option<Qwen4Gpu>`; `open` honors
  `INF_QWEN4_GPU=1` (default off; on init failure warns + falls back);
  `open_gpu(path)` forces/fails; `gpu_enabled()`; `moe_layer` routes to
  `gpu.moe`; `step` routes lm_head to `gpu.head`. Added ignored test
  `qwen4_gpu_oracle_matches_llama` (uses `open_gpu`).
- **CLI**: prints GPU vs CPU backend line. `INF_QWEN4_GPU=1 inferdna2 run ...`
  works; default remains CPU until dense offload lands.
- `lib.rs`: `mod qwen4_gpu;` (module-private; struct is `pub` for engine).
- `qwen4_gpu.rs` imports `dispatch_gemv`, `dispatch_gemv_extra`,
  `extra_iq_table_bytes`, `iq_extra_ty_code`, `gemv_r4_on`, `mk_set`,
  `upload_bytes`, `alloc_f32`, `alloc_bytes`, `MatRef` from crate root.

## Correctness (oracle)
- `INF_QWEN4_GPU=1` CLI, prompt ids `[760,6511,314,9338,369]`:
  ids `[11751,13,561,6511,314,9338,369,11751]` (7/8 exact; 8th top-2
  near-tie, same as CPU/llama).
- Top-5 logits: `11751 17.591293`, `31586 16.203793`, `1259 16.121710`,
  `3750 15.904124`, `7201 15.318508` (CPU: `...288/.773/.675/.111/.502`;
  GPU GEMV accumulation order differs by <=5e-6).
- Ignored test `qwen4_gpu_oracle_matches_llama` passes in **24.1 s**;
  CPU ignored oracle still passes unchanged (GPU off by default).

## Timing (oracle prompt + 8 gen)
- Load: 2.5 s CPU dense f32 + 5.8 s GPU arena/head/shared.
- Prompt: **5.66 s / 5 tok** (1.13 s/tok; CPU parallel 16.45 s; llama `-t 16`
  391 ms/tok).
- Gen: **7.48 s / 8** = **0.93 s/step** (CPU parallel 2.97 s/step; llama
  `-t 16` 141 ms/step).
- Stage profile (16 CPU threads, no GPU trace): pos0 1.39 s (attn 1.02,
  ffn_mix/head 0.18, moe 0.17); pos1-4 ~1.04 s (attn 0.72-0.76, ffn_mix/head
  0.14-0.15, moe 0.15-0.17); ple 0.01-0.02.
- So GPU MoE = 0.15 s/token (was 2.41 CPU), ffn_mix+head = 0.15 (was 0.45),
  **attn (host mHC+GDN+QSA) = 0.72 s = 70% of step**.
- GPU calls are ~0.14 ms each currently? Per-call submit/wait overhead is
  still the main cost inside GPU parts; 1,080 expert GEMV calls/token + 120
  shared + 1 head.

## Tests
- Workspace exit 0 (`r85_workspace_tests.txt`): engine **43 passed + 7
  ignored** (new ignored GPU oracle), gguf 7, model 1, serve 6, tokenizer 2.
- GPU oracle: `cargo test --release -p inferdna2-engine
  qwen4_gpu_oracle_matches_llama -- --ignored --nocapture` -> 24.1 s pass
  (`r85_qwen4_gpu_oracle.txt`).
- CLI GPU: `INF_QWEN4_GPU=1 inferdna2 run <shard1> --prompt-ids
  760,6511,314,9338,369 --raw --max-new 8 --temp 0 --token-ids
  --dump-logits` -> `r85_gpu_run.{out,err}`; stage profile
  `r85_gpu_stage.err`.
- No leftover processes.

## Next (round 5): move dense projections to GPU
1. Add `WKind::Dense` buffer (~1.8 GiB resident) with:
   - mHC: per layer `hc_attn_down_inject` [260,8192] Q8_0,
     `hc_attn_up` [8192,256] Q8_0, `hc_ffn_down_inject`, `hc_ffn_up`;
     head `output_hc_down` [256,8192] BF16, `output_hc_up` [8192,256] BF16.
   - GDN: `attn_qkv_gate` [2048,12288], `ssm_beta_alpha` [2048,64] BF16,
     `ssm_out` [4096,2048].
   - QSA: `attn_q` [2048,8192], `attn_k`/`attn_v` [2048,512] BF16,
     `attn_output` [4096,2048], `indexer.q_proj` [2048,512] BF16,
     `indexer.k_proj` [2048,128] BF16.
   - All types covered by gemv sets already: Q8_0, BF16, Q4_K/Q5_K/Q6_K,
     IQ4_XS (Q4_K r4 support included).
2. Refactor host orchestration in `qwen4_cpu.rs`:
   - `mhc_mix_par` -> `mhc_mix_gpu`: xn (host), GEMV down, host scale/SiLU/
     inject split, GEMV up, host gated mean. `mhc_head_mix_par` same with
     head mats.
   - `gdn_step`: split projection (qkv/beta/ssm_out GEMVs) from host conv/
     delta/gnorm math; current `gdn_step` in qwen4exp.rs is the reference to
     copy; host state stays.
   - `qsa_attention_step_hist`: GEMV idx_q/idx_k/wq/wk/wv/wo; copy host
     norm/RoPE/selection/attention into `qwen4_cpu.rs` (short-context cheap;
     longer context later GPU). `qsa_query_rows`/pool helpers stay host.
   - Head already GPU; PLE stays host (0.01-0.02 s).
3. Expected: attn 0.72 -> ~0.1-0.2 s + extra 310 GEMV calls; then batch
   GEMVs (e.g. layer-level command buffer: mHC down+up needs dependency;
   QSA 5 projection GEMVs share x -> one submit; GDN qkv+beta share x;
   gate/up per expert share x; down share h; use multiple O buffers /
   offsets or W-offset push) and fuse MoE gate/up+silu / grouped MoE
   (`moe_gate_up_silu_iq` supports IQ2_S/IQ3_XXS/IQ3_S; `moe_down_accum_iq`
   supports IQ3_XXS/IQ3_S/IQ4_XS) + expert cache to reach <141 ms/step.
4. Then `Runner::Qwen4` + `Session`/serve/chat/bench wiring (Session must
   open `GgufSet` for qwen4exp; CLI `run` already works greedy).
5. Target: llama `-t 16` prompt 391 ms/tok, decode 141 ms/tok; also test
   prompt 1.92-2.0 s / gen baseline of llama on this model (`-t 16` or
   default benchmark mode once wired).

## Artifacts
`r85_build.err`, `r85_check.err`, `r85_gpu_run.{out,err}`,
`r85_gpu_stage.err`, `r85_gpu_trace{2,3,4}.err`, `r85_gpu_trace.err`,
`r85_qwen4_gpu_oracle.txt`, `r85_workspace_tests.txt`, `r85_docs*.py`,
`round85_handoff.md`.
