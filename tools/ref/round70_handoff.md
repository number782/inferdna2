# Round 70 handoff — Muse-Glimmer-1.5-30B text-decoder CPU backend

> Follow-up: round 71 (`tools/ref/round71_handoff.md`) added the shared-decode
> many-token prefill kernel (p2 prompt 9.09 → 7.1–7.8 s) and KV snapshots /
> prefix reuse. Round-70 numbers below are historical baselines.

## What landed
- **Model/config** (`crates/inferdna2-model/src/lib.rs`): `muse-glimmer` /
  `muse_glimmer` arch; `MuseConfig` parsed from GGUF (`attention.sliding_window`
  2048, `attention.sliding_window_pattern` len 52, `post_norm_eps` 1e-8,
  `logit_scale` 0.196116138, `final_logit_softcapping` 20).
- **Tokenizer** (`crates/inferdna2-tokenizer/src/lib.rs`): accepts
  `tokenizer.ggml.pre = llama4` (LLAMA4 pre-tokenizer regex); GPT-2
  `add_bos_token` prepends BOS 200000; `eot_token_id` 200008 preferred over
  `<|im_end|>`; chat template strips `generation`/`endgeneration` tags,
  rewrites single-arg `.get('key')` to `['key']`, provides `raise_exception`.
  Tokenizer probes match `llama-tokenize.exe` exactly (BOS, whitespace,
  contractions, numbers, code, café, special tokens). `tok --chat Hello`
  renders 142 tokens (default reasoning effort xhigh).
- **CPU engine** (`crates/inferdna2-engine/src/muse_cpu.rs`, new):
  `MuseCpu` with mmap weights, `MusePool` workers, f32 KV cache
  `[52][2][max_ctx][128]`, per-token scratch.
  - Q8_K quantizer matching ggml `quantize_row_q8_K_ref` (`-127/max`, bsums).
  - IQ3_XXS × Q8_K AVX2 (`maddubs`/`madd`, grid/sign tables, 0.25 scale) +
    scalar; **4-token M4 kernel** sharing grid/sign/scale decode per 64-weight
    block (`iq3xxs_dot_q8k_m4_avx2`), used by batched prefill.
  - Q4_K × f32 AVX2 + scalar; Q5_K × Q8_K AVX2 + scalar; IQ3_S row dequant.
  - Weightless input RMSNorm; per-head qk-norm; **NORM RoPE** (consecutive
    pairs, theta 500000) on SWA layers only; causal GQA softmax with SWA 2048;
    sigmoid output gate `sigmoid(wgate @ normed) * attn`; SwiGLU; post-attn
    and post-FFN RMSNorm eps 1e-8; final RMSNorm + Q5_K head + logit_scale +
    tanh softcap.
  - Prompt prefill: layer-major batched chunks (default 16, `INF_MUSE_BATCH`;
    0/1 = token-by-token), per-token attention over chunk KV, head only on last
    token. Decode: `forward_one` token-by-token (`INF_MUSE_PROF=1` timings).
  - Windows 11 EcoQoS disabled in `MuseCpu::new` via
    `SetProcessInformation(ProcessPowerThrottling, {v1, EXECUTION_SPEED,
    StateMask=0})` (same as tandem llama-moe-cache); `INF_MUSE_ECOQOS=1`
    leaves Windows' default for diagnosis.
- **Wiring**:
  - `crates/inferdna2-engine/src/runner.rs`: `Runner::MuseCpu` arms
    (config, kv_format F16 reporting, max_ctx, chunk_size 16, prefill, decode,
    logits, pos/set_pos, reset; verify_drafts returns Err; snapshots default
    unsupported; stats None).
  - `crates/inferdna2-serve/src/session.rs`: `is_muse`; rejects non-Off
    `--spec`; backend selection `Runner::MuseCpu(MuseCpu::new(g, ctx)?)`;
    Muse kv forced F16; `emit_candidate` stops on eos 200001 / eot 200008
    (Muse `<|eom|>` 200007 continues).
  - `crates/inferdna2-cli/src/main.rs`: help + backend line; `run/chat/bench/
    serve` already route through Session; `flow` via capabilities.
  - `crates/inferdna2-engine/src/capabilities.rs`: Muse cards for
    embedding/residual/attn.full/head.lm/state.kv/schedule.prompt/
    engine.forward (Fast), state.snapshot (Generic, full re-prefill);
    `multimodal.vision` and `schedule.spec` DFlash2 Missing; flow shows 12
    steps with text decoder fast and vision/DFlash2 gaps.
  - `crates/inferdna2-cli/src/main.rs` env/help lines updated.
- **Tests**: 4 Muse unit tests in `muse_cpu.rs`: `q8k_roundtrip_is_close`,
  `iq3xxs_avx2_matches_scalar` (now also checks M4 vs four single dots),
  `q5k_avx2_matches_reference`, `q4k_avx2_matches_scalar`. Workspace:
  engine 28 (was 24), gguf 7, model 1, serve 4, tokenizer 1 — all pass.
- **Docs**: README top status + Muse paragraph; `docs/M6_RESULTS.md` §2.74 +
  round log bullet + status; `docs/STRETCH_STATUS.md` §7;
  `docs/REQUIREMENTS.md`; `docs/IMPLEMENTATION_PLAN.md`;
  `docs/ARCHITECTURE.md` ADR-12; `docs/ENGINE_FLOW.md` §4b;
  `docs/m6_validation.txt` round 70; this handoff.

## Key findings / pitfalls
1. **RoPE type**: Muse-Glimmer uses `LLAMA_ROPE_TYPE_NORM` in llama.cpp
   (`llama_model_rope_type`: `LLM_ARCH_MUSE_GLIMMER` -> NORM), i.e. consecutive
   pairs `(2i, 2i+1)` with `theta^-2i/hd`, NOT NEOX half-split. NEOX matched at
   pos 0 (angle 0) but diverged with length (top1 gap ~0.8 nats at pos8;
   "France" vs "Italy"). Full-attention layers are NoPE (no RoPE call); SWA
   layers rotate all 128 dims at theta=500000.
2. **Windows 11 EcoQoS**: a windowless Rust process that wakes worker threads
   from blocking `mpsc::recv()` gets throttled after ~3 s: CPU delta drops
   from ~6.2 to ~1.1 CPU-s per 0.6 s while all 16 workers are runnable and
   finish equal job counts (417/call). CPU debug findings: `% Processor
   Performance` stayed ~131-133% (not thermal); static no-sync microbench ran
   4.45 s steady; a 4 s idle delay *before* starting threads made it slow from
   iteration 0; barrier/threads-sync tests slowed at ~2.7-3 s; thread priority
   High and spin loops did NOT help. Disabling `EXECUTION_SPEED` power
   throttling fixed it (`444 ms` steady). Do not diagnose as cache/DRAM/thermal
   without checking `Get-Process CPU` delta + thread states (`Ready` vs
   `Wait`).
3. **M4 kernel**: each 256-weight Q8K block has `i*QK_K` offset; M4 must add
   it to q8 base (bug produced repeated tokens). Unit test `iq3xxs_avx2_matches_scalar`
   now asserts M4 against four single dots.
4. **`decode_step avg` semantics**: CLI prints `decode_ms / generated.len()`;
   for N generated tokens there are N-1 decode forwards (first token from
   prefill logits). Actual per-forward = decode_ms/(N-1): short 3113/7=445 ms
   vs llama eval 2741/7=391.5; p2 7266/15=484 vs llama 5968.9/15=397.9.
5. **Prompt compute gap**: llama's prompt eval uses a tiled GEMM (roughly
   1 TFLOPS effective); our M4 IQ3 kernel ~386 GFLOPS. M4 reduced p2 prompt
   23.8 s -> 9.09 s (2.6x) but still 3.16x slower than llama CPU (2.87 s).
   Decode is memory-bound and within 1.14-1.22x of llama CPU.
6. **Tokenizer/chat**: `tokenizer.ggml.pre=llama4`; GPT-2 add_bos; template
   output expects `<|start|>assistant` followed by generated
   `to=self<|message|>...<|eom|>` reasoning (coherent); stop on eos 200001 /
   eot 200008, not eom 200007. `--chat` renders 142-token system+user prompt
   with default xhigh (reasoning strength 512).
7. **KV**: Muse KV is f32 in RAM (208 MiB per K/V, ~416 MiB total at 4096) but reported as F16 via
   `Runner::kv_format`/Session; `--kv` ignored (same convention as qwen35 CPU).
8. **Snapshot**: Runner `prefill_with_snapshots` falls into `_` arm (prefill,
   return empty); `supports_state_snapshot=false`; serve prefix cache disabled;
   flow marks `state.snapshot` generic.
9. **Round 69 grouped MoE** remains opt-in/unverified
   (`INF_Q35MOE_GROUP=1`; `tools/ref/round69_wip_handoff.md`); this round did
   not change qwen35moe defaults. Do not enable it without verification.

## Same-window measurements (greedy, EcoQoS off, 16 threads default; llama b13413 CPU `-ngl 0 -t 8`)
| Run | Ours | llama |
|---|---|---|
| short 6-tok prompt | **1696.4 ms** (3.5 t/s) | 1837.9 ms (306.3 ms/tok, 3.26 t/s) |
| short 8-gen | 3113.4 ms (7 forwards ~445 ms; CLI avg 389.2) | eval 2740.6 ms/7 = 391.5 ms (2.55 t/s) |
| p2 55-tok prompt (trimmed) | **9088.8 ms** (165 ms/tok) | 2871.7 ms (52.21 ms/tok, 19.15 t/s) |
| p2 16-gen | 7266.0 ms (15 forwards ~484 ms; CLI avg 454.1) | eval 5968.9 ms/15 = 397.9 ms (2.51 t/s) |
| chat "Hello" 142-tok prompt | 22705.7 ms (6.3 t/s), 24 gen 10623.5 ms | not run same window (~7.4 s @52 ms/tok) |
| serve `/v1/completions` short 8 | HTTP 200 " Paris. The capital of Italy is Rome", finish=length, 6/8 tok | - |
| bench short | prefill 1707.0 ms (3.5 t/s), gen 2.57 t/s (389.1 ms/tok) | - |

Thread sweep (`INF_MUSE_THREADS`, short, EcoQoS off): 8=563.7, 12=444.8,
16=391.9, 20=451.4 ms reported avg. Default changed from `avail/2` (8) to
`avail.clamp(1,16)` = 16 here. Batch sweep not fully done; default 16 chunk.

Correctness: short ids `[13796,26,589,7963,323,26049,373,30827]` exact; p2 ids
`[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`
exact; teacher-forced top logprobs close (pos5 13796 -0.512 vs -0.506; pos6 26
-0.571 vs -0.577; pos8 7963 -0.433 vs -0.414; pos9 323 -0.013 vs -0.013).
llama short/p2 logs in `tools/ref/r74_final_llama_*.txt`.

## Useful commands
- Build: `cargo build --release 2> tools\ref\r74_build.err`
- Tests: `cargo test --release --workspace *> tools\ref\r74_workspace_tests.txt`;
  Muse-only: `cargo test --release -p inferdna2-engine muse_cpu`
- Muse short: `.\target\release\inferdna2.exe run 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' --prompt 'The capital of France is' --raw --max-new 8 --token-ids --temp 0`
- Muse p2: `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw); .\target\release\inferdna2.exe run <model> --prompt $p2 --raw --max-new 16 --token-ids --temp 0`
- Chat: `.\target\release\inferdna2.exe run <model> --prompt 'Hello' --max-new 24 --temp 0`
- Bench: `.\target\release\inferdna2.exe bench <model> --prompt 'The capital of France is' --raw --max-new 8 --runs 1`
- Flow: `.\target\release\inferdna2.exe flow <model>`
- llama CPU: `.\tools\llama.cpp\b13413\llama-completion.exe -m <model> -f tools\ref\muse_prompt.txt -n 8 -c 256 -ngl 0 --temp 0 --no-display-prompt --no-conversation -t 8`
- llama p2: `-f tools\ref\bench_p2_trim.txt -n 16 -c 512 ...`
- Debug: `INF_MUSE_PROF=1` (per-token stage timings), `INF_MUSE_ECOQOS=1`
  (leave Windows EcoQoS on for diagnosis), `INF_MUSE_THREADS`, `INF_MUSE_BATCH`.
- Serve smoke: `inferdna2 serve <model> --host 127.0.0.1 --port 8095 --max-tokens 8`, POST `/v1/completions` `{prompt, max_tokens:8, temperature:0}`; kill process.

## Open / next
1. **Prompt compute (~3.2x behind llama CPU)**: extend the M4 IQ3_XXS kernel to
   8/16 tokens sharing decode (careful with YMM register pressure), or add a
   tiled GEMM (like ggml `tiled`/`moe.rs`) to reach ~1 TFLOPS; target prompt
   <= ~3-4 s for 55 tokens (llama 2.87 s). Alternatively use GPU hybrid if a
   Muse Vulkan path is ever built (does not fit 8 GB fully; CPU prompt works).
2. **Vision**: wire `mmproj-muse-glimmer-1.5-30b-f16.gguf` (vision tower,
   image embeddings, media placeholder rewriting) — flow `multimodal.vision`.
3. **DFlash2**: draft head + batched verify; `--spec` currently rejected on
   Muse; flow `schedule.spec` (DFlash2).
4. **Snapshots**: prefix snapshot/rollback for Muse if serve prefix cache
   matters (currently full re-prefill).
5. Optional: M8/M16 prefill; Q4_K batch for K/V is already done; thread/batch
   tuning; `muse_cpu` profiling of attention (small at short ctx).
6. Round 69 grouped MoE: left untouched, opt-in only (`INF_Q35MOE_GROUP=1`).
   Verify/finish only as a separate round after confirming GPU health.

## Ref files (tools/ref/)
- Final evidence: `r74_final_llama_short.txt`, `r74_final_llama_p2.txt`,
  `r74_final_muse_short.txt`, `r74_final_muse_p2.txt`, `r74_muse_bench.txt`,
  `r74_muse_chat_hello.txt`, `r74_muse_serve.{out,err}`, `r74_muse_flow3.txt`,
  `r74_workspace_tests.txt`, `r74_test_muse.txt`, `r74_build.err`.
- Tokenizer/probes: `r74_muse_prefix_*.txt`, `r74_muse_top_*.txt`,
  `r74_llama_prefix_probs.txt`, `r74_llama_srv.*`, `r74_muse_tok_chat.txt`.
- EcoQoS diagnosis: `r74_muse_eco_t{8,12,16,20}.txt`,
  `r74_muse_prof_hi*.txt`, `r74_microbatch*.txt`, `r74_microstatic*.txt`,
  `r74_microspinbarrier*.txt` (diagnostic microbench tests were removed from
  the tree after the fix).
- Template/specials: `tools/ref/muse_chat_template.j2`, `muse_special.txt`.
