> **ARCHIVED note (historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# Qwen4-35B-A3B (`qwen4exp`) bring-up plan (after round 81 scout)

Status: **no forward engine yet** — `inferdna2` can load/plan/tokenize the
2-shard `S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{1,2}-of-00002.gguf`
(35,560 MiB, 912 tensors, 40 main layers + blk.40 MTP) but cannot generate.
**Round 94 progress (MTP/prompt-batching assessment; probes rejected):**
`docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` documents blk.40 (29 tensors: Q4_K
attn/MoE/mHC + BF16 indexer + nextn eh_proj/enorm/hnorm/hc_head_*), draft cost
~3.2-3.7 ms/token, sequential-verify blocker, batched k=3-4 verify + GDN/QSA
snapshot/rollback + 41st-layer engine (3-5 rounds, expected 1.2-1.35x greedy;
tandem acceptance 2.78-2.81; llama MTP wrong on this IQ3_XXS model), and
prompt batching needing the same batched forward. Not implemented; no decode
code changes vs round 93. Rejected probes: BF16 PLE key/value (no gain,
reverted), Q4_K r4 (`INF_GEMV_R4=0` 41.2 vs 41.1 ms -> not a limiter).
Baseline unchanged: warm prompt 228-231 ms, decode 40.6-41.0 ms/step; cold
380-457 ms / 50.5-55.0 ms/step; serve 0.847/0.561 s. Phase-2 summary in
`round94_handoff.md`.
**Round 93 progress (GEMV small-in_dim lane utilization):** Q8_0 mHC up
(in_dim=256) 4 rows/wave (was 8/32 lanes); IQ/IQ-extra MoE down (in_dim=512)
2 rows/wave (was 16/32 lanes). Gain ~1 ms: warm prompt 227.9-229.8 ms
(45.6-46.0 ms/tok, 21.8-21.9 t/s), decode 40.6-41.0 ms/step (24.4-24.6 t/s),
total ~0.558-0.566 s; cold prompt 380-457 ms (76-92 ms/tok), decode 50.5-55.0
ms/step, total 0.80-0.87 s; serve 0.847/0.561 s. Profile gdn_ffn 25.2 / qsa
3.5 / ffn 2.0 / moe 11.8 / head 2.24 / ple 1.0 ms. f16 mHC experiment
regressed (246 ms/43.5 ms, logits drifted) -> reverted. Quant GEMV remains
dequant-limited (BF16 head ~200 GB/s vs quant ~30-40 GB/s). Vs llama GPU:
4.7-5.8x cold prompt, 1.40-1.43x warm prompt, 3.42-3.45x decode, 3.7-4.1x cold
total, 2.24-2.28x warm total. Vs CPU-only: cold prompt 1.11-1.38x slower; cold
decode 1.87-2.14x / total 1.27-1.41x faster; warm 1.44-1.50x / 2.51-2.67x /
1.95-2.03x faster. Remaining: MTP/prefill batching, deeper quant-kernel work,
cold misses.
**Round 92 progress (all-device blocks/MoE + fused GDN attn/FFN):** blocks and
MoE output on device; combine sets read them; ffn mixed device for router/MoE;
`silu_mul_multi` + `moe_reduce_mix` (shared gates on GPU); expert gate|up one
`[2*ff]` GEMV; `gdn_mix_pipe(..., ffn_mats)` fuses GDN attn+combine+FFN+router
(30 fewer submits); PLE combines; `finish_head()` from `moe_out_dev`. Warm
prompt 234.6-235.8 ms (46.9-47.2 ms/tok, 21.2-21.3 t/s), decode 41.7-42.0
ms/step (23.8-24.0 t/s), total ~0.577 s; cold prompt 384-464 ms (77-93 ms/tok),
decode 51.0-51.5 ms/step (one 61.9 outlier), total 0.79-0.88 s; serve
0.849/0.576 s. Profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 /
ple 1.0 ms. Vs llama GPU: 4.7-5.8x cold prompt, 1.37-1.40x warm prompt,
3.34-3.36x decode, 3.6-4.1x cold total, 2.19-2.21x warm total. Vs CPU-only: cold
prompt 1.12-1.40x slower; cold decode 2.0-2.1x / total 1.25-1.43x faster; warm
1.40-1.46x / 2.45-2.60x / 1.90-1.97x faster. Next: kernel efficiency (Q8_0/Q4_K/
IQ GEMV dequant-bound), MTP/prefill batching, cold misses.
**Round 91 progress (device residual + GPU combine/norm cache + fused wo/head):**
`mhc_res` device-local (+staging); all HC/head norms cached on GPU;
`mhc_combine` fused into next attn/ffn submit; QSA `wo` fused into combine+ffn
(`wo_in` 4096 -> device `wo_out`); `finish_head` = combine + head mHC + lm_head
one submit; `INF_QWEN4_PROF=1` per-token stage line. Profile (traced 52.1 ms):
attn 26.7, moe 12.8, ffn 9.0, head 2.25, ple 1.1. Cold prompt 421-498 ms,
decode 55.3-55.6 ms/step; bench run0 prompt 409.7; warm prompt 259.9-260.3 ms
(52.0-52.1 ms/tok, 19.2 t/s), decode 46.1-46.2 ms/step (21.7 t/s), total ~0.629
s; serve 0.917/0.648 s. Vs llama GPU: 4.3-5.4x cold prompt, 1.24-1.27x warm
prompt, 2.5-3.0x decode, 3.4-3.7x cold total, ~2.0x warm total. Vs CPU-only:
cold prompt 1.22-1.50x slower; cold decode 1.85-1.96x / total 1.15-1.30x
faster; warm 1.27-1.32x / 2.23-2.35x / 1.75-1.80x faster. Remaining: QSA host
attention/indexer, MTP/prefill batching, cold misses, PLE-in-submit, MoE
reduction on GPU.
**Round 90 progress (user 1/2/3): GPU-vs-GPU baselines + fused MoE/attn +
lazy dequant.** llama b13413 GPU `-ngl 99 -t 16` and user-style `-ngl 42 -lm
auto -ot "blk.11..40 exps=CPU"` are equivalent: cold req0 wall 3.19-3.25 s
(prompt 433-444 ms/tok, decode 140.3 ms/step), warm req1 wall 1.27 s (prompt
64.4-65.8, decode 140.1-140.3), ids ending 524 (Vulkan near-tie), text `... is
not`. Qwen4: MoE one submit (merged copies + gate/up + silu_mul + down); attn
mHC+GDN/QSA one submit; lazy host dequant (host dense 0 MiB vs 4,948 MiB; load
~9.1 s); cache 80 no gain. Cold prompt 419-512 ms (median ~495; 83.9-102.4
ms/tok), decode 57.3-57.8 ms/step, total 0.88-0.98 s; warm prompt 270.6-273.7
ms (54.1-54.7 ms/tok), decode 47.9-48.5 ms/step (20.6-20.9 t/s), total 0.66-0.70
s; serve 0.936/0.675 s. **Faster than llama GPU on every metric** (cold prompt
4.2-5.3x, warm prompt 1.18-1.22x, decode 2.4-2.9x, cold total 3.3-3.7x, warm
total 1.8-1.9x). vs best llama CPU-only: cold prompt 1.22-1.49x slower; cold
decode 1.78-1.89x / total 1.13-1.28x faster; warm 1.21-1.27x / 2.14-2.26x /
1.6-1.7x faster. Next: residual-on-GPU/combine, QSA wo chaining, host QSA
attention, MoE reduction on GPU, MTP/prefill batching, cold misses. Qwen3.8:
`docs/QWEN3.8_FLASH_NEXT.md`. Muse: CPU AVX2 smoke 1196.5/359.6 ms.
**Round 89 progress (GPU router + GPU PLE + pre-warm — objective met):**
Router F32 `gemv_f32` appended to the ffn mHC submit; full PLE GPU pipeline
one submit (f32 key/value; conv encoded as BF16 pairs — fixed a logit-shift
bug; hist on device); load pre-warm `prefill([0])` + reset. Ids 8/8 match
llama CPU-only; logits `17.591293/16.203794/16.121710/15.904132/15.318511`.
Cold single query: prompt 94.6-95.1 ms/tok, decode 66.2-66.6 ms/step, total
1.00-1.01 s; warm: 62.5-62.6 ms/tok, 55.4-55.5 ms/step (18.0 t/s), total
0.755-0.757 s. Same-window llama CPU-only: prompt 66.3-68.5 ms/tok, decode
102.9-108.3 ms/step, wall 1.10-1.13 s -> cold prompt 1.38-1.43x slower
(cache misses), cold decode 1.55-1.64x / total 1.09-1.13x faster; warm
prompt 1.06-1.10x / decode 1.86-1.95x / total 1.46-1.50x faster. Goal
complete (cold-prompt caveat documented; optional ideas: 80-slot cache,
merge miss copies, generic multi-token warmup, direct-from-arena GEMV).
**Round 88 progress (GDN/mHC GPU pipelines + baseline correction):** GDN
layer one submit with VRAM conv/delta state; mHC read one submit; PLE
key/value parallel; expert cache 64 slots (2,887 MiB; 96 fails alloc). Ids
8/8 match llama CPU-only (`-ngl 0`); llama Vulkan (`-ngl 99`) differs at the
step-8 near-tie. Timing: prompt 97-99 ms/tok, decode 98.8-100.1 ms/step,
total 1.28-1.30 s. Best llama here is CPU-only: prompt 66-70 ms/tok, decode
104-109 ms/step, wall 1.13 s (`--spec-type draft-mtp` wrong on this model).
So decode is 1.04-1.07x faster, prompt 1.4x slower, prompt+gen ~1.13x
slower; overall target still open. Next: PLE on GPU, merge MoE miss copy
into gate/up submit, pre-warm, 80-slot cache, QSA/grouped MoE.
**Round 87 progress (Runner/Session/CLI wired):** `Runner::Qwen4`
(`Qwen4Cpu::prefill/decode_token/logits/pos/set_pos/max_ctx`) +
`Session::open_qwen4`; CLI `run` now goes through Session; `bench`, `serve`,
`chat` work. Spec off only, full prompt replay (stateful GDN/QSA), Qwen4 chat
uses built-in ChatML fallback until its Jinja template methods are supported.
Same-window vs llama `-t 16`: prompt 2.65-3.2x, decode 1.30-1.33x, total
1.85-2.08x; ids unchanged; workspace green; CPU oracle 46.6 s / GPU oracle
14.1 s. Optional next: prefix reuse/snapshots, MTP, full chat template,
server logprobs, more decode margin.
**Round 86 progress (faster than llama reached):** dense GPU (1,173 MiB) +
batched GEMVs (MoE 18+9, GDN/QSA batches) + 32-slot VRAM expert cache
(1,444 MiB); GPU default. Prompt 169-179 ms/tok vs llama `-t 16` 391.3
(2.2-2.3x), decode 123-125 ms/step vs 141.35 (1.13-1.15x), prompt+gen
1.83-1.89 s vs 2.95 s (1.56-1.61x); oracle ids unchanged. Remaining:
Runner/Session/serve/chat/bench wiring; optional QSA GPU/MTP; scoreboard
`docs/QWEN4_ORACLE.md` / M6 §2.90.
**Round 85 progress (GPU MoE + head offload):** new `qwen4_gpu.rs`
(`INF_QWEN4_GPU=1`): imported 11.28 GiB expert arena, 10.3 MiB VRAM scratch,
resident Q6_K head + shared experts; routed/shared MoE + lm_head via
`gemv_*`/`gemv_iq_extra`; host keeps mHC/GDN/QSA/PLE. Oracle ids/logits
unchanged; prompt 5.66 s, gen 0.93 s/step. Profile: attn (host) 0.72 s,
ffn+head 0.15 s, MoE 0.15 s. Next: dense GDN/QSA/mHC projections to GPU,
then batch/fuse GEMVs + grouped MoE to beat llama `-t 16` (391/141 ms/tok).
**Round 84 progress (CPU parallel):** `INF_QWEN4_THREADS` row-parallel
matvecs, parallel mHC/head, 8-thread routed experts; bit-identical; CLI
oracle prompt 16.45 s, gen 2.97 s/step (MoE 2.41 s dequant bound). Still
~8x/21x slower than llama `-t 16`; Vulkan `Qwen4Engine` is the next step.
**Round 83 progress (CPU forward works):** new `qwen4_cpu.rs` implements a
token-by-token CPU reference forward (dense f32 weights 4,948 MiB; selected
experts dequantized on demand from mmap; full layer graph incl. PLE, mHC,
GDN/QSA state, MoE, head mixer, Q6_K lm_head). CLI `run` handles qwen4exp via
this greedy backend; oracle steps 1-7 exact and step 8 is a top-2 near-tie
(`11751` vs `524`); 4.87 s/decode step (vs llama 141 ms). Next: Vulkan
`Qwen4Engine` for speed + Runner/Session wiring. **Round 82 progress:** `Qwen4Config` now parses `rope.dimension_count` (64),
`rope.dimension_sections` ([11,11,10,0]) and derives `kpool` (4) from
`compress_ratios`; `mhc_head_mix` CPU reference added/tested (equals
`mhc_mix` with zero inject rows; `output_hc_norm/down/up` 8192/256/8192);
extra-IQ helpers (`iq_extra_ty_code`, `extra_iq_table_bytes`,
`dispatch_gemv_extra`) added for IQ2_XXS/IQ2_XS/IQ1_M; llama server oracle
captured in `docs/QWEN4_ORACLE.md` (ids `[11751,13,561,6511,314,9338,369,
524]`, load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok, blk.40 ignored).
Still no engine/forward; next is `Qwen4Engine` weight loading + per-token
forward.
`flow` marks stages 1–3 fast; residual/PLE/indexer/mixers/MoE/head/state
partial or missing; `indexer.select`, `moe.cache`, `schedule.read`,
`schedule.spec`, `engine.wiring` missing. Source references:
`crates/inferdna2-engine/src/qwen4exp.rs`, `qwen35moe.rs`, `moe.rs`, `runner.rs`,
`crates/inferdna2-serve/src/session.rs`, `crates/inferdna2-model/src/lib.rs`,
`S:\tandem.cpp\src\models\qwen4exp.cpp` (semantics), `tools\ref\ref_llama-*.cpp`.

## Reference / llama.cpp situation
- `tools\llama.cpp\b13413`, `tools\ref\r72_vision_llama\b13565`, and
  `S:\qwen4\llama` (b13171) all contain `qwen4exp` symbols. Local runs:
  - `r69_llama_q4.err` (llama-completion, `-n 2`, ctx 512, `-ngl 99 -t 8`):
    load 48.7 s, prompt 4635 ms/5 (1.08 t/s), decode 2246 ms/token
    (0.45 t/s), output ` Paris.`; blk.40 ignored.
  - Round 82 server (b13413 llama-server, `-c 512 -t 8 -ngl 99 --no-warmup`):
    load 49.3 s, prompt 6277 ms/5 (1255 ms/tok, 0.80 t/s), decode 984 ms/8
    (140.6 ms/tok, 7.11 t/s), output ` Paris. The capital of France is not`,
    ids/logprobs captured in `docs/QWEN4_ORACLE.md` and
    `tools/ref/r82_llama_q4_result.json`. Use this as the baseline.
  Both are CPU-bound on 8 GB VRAM / 35.5 GB model; neither is a ceiling.
- tandem is the semantics reference but has no runnable Windows binary here.
- Golden ids/logprobs for one short prompt now exist (`docs/QWEN4_ORACLE.md`).

## What already exists
- CPU math refs (f32 matrices): `mhc_mix`/`mhc_combine`, `ple_rows`/
  `ple_rows_for_tokens`/`ple_layer`, `qsa_indexer_scores`/`qsa_select_cells`/
  `qsa_query_rows`/`QsaKeyPool`/`qsa_attention_step`, `gdn_step`/`GdnState`,
  `moe_step`; GGUF-aware `ple_embedding` (Q8_0 table gather) and
  `qwen4exp_plan`.
- Isolated GPU kernel tests: BF16 GEMV, extra-IQ GEMV (`gemv_iq_extra` for
  IQ1_M/IQ2_XXS/IQ2_XS), mHC pipeline, PLE pipeline, QSA score, GDN
  (q35_conv + q35_delta + q4_gnorm), plus generic `dispatch_gemv`/`dispatch_gemm`.
- Working qwen35moe building blocks to reuse: host-imported expert arena +
  per-layer LRU slot cache + layer strides, router readback/top-k, fused
  `moe_gate_up_silu_iq` (IQ2_S/IQ3_XXS/IQ3_S), `moe_down_accum_iq`
  (IQ3_XXS/IQ3_S/IQ4_XS), grouped `moe_group_gate_up_iq` (IQ2_S only),
  `moe_group_down_iq` (IQ3_XXS/IQ4_XS), shared-expert GEMVs + `q35_shexp_add`,
  GDN dispatch/barriers, split-GGUF `GgufSet` loader.

## Gaps to close (ordered)
1. **Config/plumbing**: parse `rope.dimension_count` (64) and
   `rope.dimension_sections`; derive kpool=4 from `attention.compress_ratios`;
   top_k=2048; theta=1e7; eos=248044. Extend `dispatch_gemv` with an extra-IQ
   branch + 22 KB extra table (`extra_table_words`, 5666 u32) for
   IQ1_M/IQ2_XXS/IQ2_XS (currently only test-only `gemv_iq_extra`).
2. **`Qwen4Engine`** modeled on `qwen35moe.rs`, accepting `GgufSet`:
   resident upload (~2.8 GiB: token_embd BF16 0.97, lm_head Q6_K 0.42, mixers
   0.82, mHC 0.36, shared 0.21, indexer 0.03, PLE 0.04); main-layer experts
   (~11.55 GiB) host-imported arena + per-layer LRU cache; keep the 20.75 GiB
   PLE table mmap/host-only; variable per-layer expert formats (gate/up:
   IQ3_S 18, IQ2_S 9, IQ2_XXS 5, IQ2_XS 4, IQ3_XXS 3, IQ1_M 1; down: IQ3_S 30,
   IQ2_S 4, IQ3_XXS 4, IQ2_XXS 1, IQ2_XS 1; blk.40 MTP skipped).
3. **Per-token forward** in tandem order: embed BF16 -> (layer 1) PLE on 4
   streams -> `mhc_mix` -> GDN or QSA -> `mhc_combine` -> `mhc_mix` -> MoE ->
   `mhc_combine` -> output head mixer -> Q6_K lm_head. Mixers/FFN return raw
   outputs; residual added only by `mhc_combine`. QSA hybrid: GPU GEMVs for
   q/k/v/indexer, host norm/RoPE/pool/select/attention (existing refs), upload
   output for `wo`; top_k 2048 -> ~17M MAC/layer/token, acceptable for bring-up.
   MoE: router GPU + host top-k; shared expert via GEMVs + SiLU + gated add;
   routed start with generic per-expert GEMV + weighted accumulation, then
   switch covered layers to fused IQ kernels; extend fused/grouped kernels for
   extra IQ later. Head mixer: `output_hc_down` 256 rows (not 260), no inject;
   build `mhc_mix_head` CPU ref + GPU pipeline.
4. **Wiring**: `Runner::Qwen4`; Session/CLI open `GgufSet` for qwen4exp and
   tokenize from `gs.primary()`; reject `--spec`/MTP initially; add `--logits`
   or ids dump for parity.
5. **Correctness gate**: greedy "The capital of France is" -> ` Paris.` with
   ids/logits from b13413 (capture `--logits`/ids via llama.cpp or a
   `llama-perplexity` run), then short/p2 parity and layer-level checks.
6. **Then speed**: batched prefill + grouped MoE for extra IQ, GPU QSA top-k/
   sparse GQA/KV/indexer pool, MTP blk.40 (Q4_K 0.49 GB, reference 1.1-1.3×),
   layer-major chunks. Only after this can "Qwen4 faster than llama" be judged.

## Effort / risk (estimates)
- 4–7 rounds for a correct greedy token-by-token forward + ~1 round Session/CLI;
  3–6 more for prefill/QSA/MoE speed; MTP optional.
- Risks: mHC/PLE/GDN/QSA refs validated only on hand/reduced cases; GDN fused
  layout at rank=32 needs binding-offset alignment checks; no golden logits;
  QSA selection/tail semantics; 8 GB VRAM budget tight (~2.8 GiB resident +
  3.5–4 GiB cache; qwen35moe 86-slot precedent); PLE table must never be
  dequantized/uploaded.
- Model facts from r/LocalLLaMA (round 81): IQ3_XXS 99.6% of BF16, 15.54 GB
  GGUF = 14.03 GB GPU + 1.02 GB embedding RAM + 21.76 GB Q8_0 n-gram table;
  llama.cpp support upstream #33626; MTP 1.1-1.3× short test; IQ3_XXS is the
  right primary quant.
