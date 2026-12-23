# femto-mini-1.0_26B (`inkling2_loop`) — Inkling-2 looped MoE: CPU reference

Current-state reference for the `inkling2_loop` backend (phase 1: loader, tokenizer, folded-weight math, validated CPU reference). Exact semantics, oracle captures and build notes: [tools/ref/femto_oracle.md](../../tools/ref/femto_oracle.md) and [tools/ref/round112_femto.md](../../tools/ref/round112_femto.md).

## At a glance

| | |
|---|---|
| Architecture | `inkling2_loop` (Thinking Machines Inkling-2 looped MoE, "femto-mini-1.0_26B"): 24 physical layers, hidden 2304; loop core layers 6..17 ×3 passes = **48 cache slots**; 24 q / 8 kv heads × 128; 128 experts top-8, FFN 1152; vocab 201024 padded / 200058 usable; SWA window 1024 (full layers 5,11,17,23); **no RoPE** — relative bias (length 16, extent 1024) + per-query sink; shortconv k=4; depth residual mix `attn_res` block 6; SiTU; route_scale 8; softcap 30 |
| Params / size | 26.07 B total (~1.8 B active; `general.size_label` `128x1.8B`). Single GGUF 6,189,035,712 B = **5.76 GiB** (gguf prints 5902.3 MiB), 704 tensors, 69 metadata keys |
| Local model | `S:\qwen4\femto-mini-1.0_26B.gguf` (a `mmproj-femto-mini-1.0_26B-Q8_0.gguf` exists; vision is out of scope) |
| Backend | **CPU reference only**: `FemtoCpu` f32 token-by-token forward with threaded matvecs (`Runner::FemtoCpu`); no Vulkan PTQ1_0/MoE kernels, no expert cache |
| Context | Default `--ctx 4096`; native 1,048,576; SWA 1024 (full layers attend all prior positions); snapshots capped at 256 positions (longer prompts replay) |
| Quant / KV | PTQ1_0 ternary experts (48 tensors, 5.35 GB, 1.75 bpw), Q3_K (146 tensors, 674.8 MB), F32 (478, 147.5 MB), BF16 (32, 3.8 MB); Hadamard-folded weights. Reference state is f32, including per-slot K/V; `--kv` is unused by this path (log prints the session default `f16`) |
| Status | Phase-1 reference, validated against a locally patched llama.cpp oracle: greedy ids exact prompt1 **8/8**, "Hello" **16/16**, chat start exact; first-step logits r=0.99997. No serve/bench/calibrate, no vision, no Inkling parser |

## Architecture

- **Loop schedule.** 24 physical layers whose core (layers 6..17) runs **3 passes** with shared weights and per-slot state. Every token visits all **48 slots** (24 physical + 2×12 loop-pass slots): prelude 0..5, pass 0 slots 6..17, postlude 18..23, pass 1 slots 24..35, pass 2 slots 36..47; `layer_phys(slot) = slot` for `slot < 24`, else `6 + (slot - 24) % 12`. Every slot has its own K/V history and shortconv taps.
- **Loop passes and control MLPs.** Embedding: latent `token_embd` row lookup (inverse-only) → `D(H z)` → `token_embd_norm`. Prelude 0..5 → save `prelude_out` / `prelude_blocks = [emb]`. Core 6..17 ×3: every pass restarts from `prelude_out` with `blocks = [emb]`. Pass ≥1 builds `bank = blocks[2:]` = `[out11_{p-1}]`, `bank_out = out17_{p-1}`, and per physical core layer `msg = mix(bank, bank_out, loop_msg_query[phys])` (4 queries → Q, K, V, FFN). The control MLP applies each message to a layer input **before** its norm: `out = x − forget·x + gain·msg`, with separate unweighted RMSNorms on `x` and `msg` (`[a;b]` 4608 → `ctrl_down [4608,64]` → `ctrl_gain`/`ctrl_forget` [64,2304], tanh gates). Postlude 18..23, then `mix(blocks, cur, output_res_query)[0]` → `output_norm` → folded `output.weight` → `30·tanh(x/30)` → slice 200058.
- **Depth mix.** `mix(blocks, cur, queries)` = attention over the residual bank: states `[rms_norm(blocks[-1]), …, rms_norm(blocks[0]), rms_norm(cur)]` (unweighted, eps 1e-6), scores `q·state/√2304`, softmax, output `Σ p·state`. `attn_res_query` = 1 row on SWA layers, 3 rows (Q,K,V) on full layers; `ffn_res_query` 1, `output_res_query` 1, `loop_msg_query` 4. Block-start layers (`ip % 6 == 0`: 0, 6, 12, 18) push `inpSA` to `blocks` and do **not** add `attn_out` (`cur = attn_out`); all others do (`cur = inpSA + attn_out`). FFN residual is `ffn_inp + postconv(MoE)`.
- **Attention (no RoPE).** Per head: Q, K, V, R projections from folded weights; Q/K/R L2-clipped per head (`clip(x,s,t) = t·z/max(‖z‖₂,t)`, `z = x·s`; qk clip 22.6274, rel clip 8.0 with learned per-channel scales); K/V convolved before clip/norm; V per-head RMSNorm. `R` (24 heads × 16) gives the relative bias `Σ_r attn_rel_bias[r,dist]·R[r,h]`; `dist ≥ 1024` uses the zero row (table padded to row 1024 = 0). Per-query sink: `sinks[h] = Σ_i attn_sink_proj[i,h]·in0[i]` (BF16, not folded). Logit = `q·k/√128 + bias(dist) − sink[h]`; softmax over allowed keys (causal; SWA keeps `dist ≤ 1023`, full layers all prior) plus an extra logit `0` for the sink, i.e. with raw `s_j = q·k/√128 + bias(dist)`, `p_j = exp(s_j)/(exp(sink)+Σ exp(s_j))`. GQA 3:1 (`kh = h/3`). Full layers apply `τ = 1 + 0.1·ln(max(1,(pos+1)/8192))` to Q and R (τ = 1 below 8192). Output head-major, gated by `sigmoid(attn_gate·in0)`.
- **Shortconv (k=4).** Per slot and channel, state holds `[x_{t-3}, x_{t-2}, x_{t-1}]`; tap 0 is the oldest. `out = (cur + conv) / √((dyn?2:1)·4+1)` (`/√5` static, `/3` dynamic); residual is the **un-convolved** current input. Dynamic taps exist only on full-layer K and V: `dyn[lag,h]` from `attn_k_conv_proj`/`attn_v_conv_proj` applied to the normalized layer inputs (not K/V), `lag 0` = current. Channel offsets: K 0..1023, V 1024..2047, `attn_post_conv` 2048..4351, `ffn_post_conv` 4352..6655 (6656 channels); post-convs are static.
- **MoE.** 128 experts, top-8, FFN 1152; PTQ1_0 `ffn_gate_up_exps [2304,2304,128]` (first 1152 gate, next 1152 up) and `ffn_down_exps [1152,2304,128]`. Router F32 `ffn_gate_inp [2304,128]` (not folded): `probs = sigmoid(logits)`; `sel = probs + exp_probs_b` (bias on **probs**, selection only); top-8 descending (tie → lower id); weights = unbiased `probs/(Σ + 1e-20) * 8` (`route_scale` 8). Activation SiTU `β·tanh(g/β)·sigmoid(g) · lb·tanh(u/lb)` (β=4, lb=25).
- **PTQ1_0.** ggml type 143; block = 128 weights in 28 bytes: `qs[24]` (5 trits/byte over 16 streams for els 0..79, 8 streams for 80..119), `qh[2]` (4 trits/byte over 2 streams for 120..127), `d` f16 = amax. Dequant: `q = (u8)(byte * 3^n)`, `xi = (q*3)>>8`, `value = (xi−1)*d`. Used for both expert tensors in all 24 layers.
- **Prism Hadamard fold.** Folded weights store `W_f = W·D·H` (signs `D`, normalized Sylvester–Walsh–Hadamard `H`); forward transforms the input `x' = H(D x)` (signs then FWHT), and table lookups get the inverse `D(H z)`. Per-weight input blocks: `ffn_down` 32, `attn_output` 1024, everything else 256 (incl. `attn_rel`, `output.weight`); sign widths `[1152, 2304, 3072]`; **193 folded weights** + inverse-only `token_embd`. Router, `attn_sink_proj`, loop control MLPs, norms and biases are not folded; the exact folded set is asserted at open.
- **Tokenizer / chat.** `pre = "inkling2"` (GPT4O/llama4 regex) with `ignore_merges` (a pre-tokenized word exactly matching a vocab token is emitted directly, else GPT-2 BPE), no BOS, `clean_spaces = false`; 60 control tokens (`<|message_user|>` 200000, `<|message_model|>` 200001, `<|content_thinking|>` 200008, `<|end_message|>` 200010, …); EOS/EOT 200006. Chat template emits the `Thinking effort level: 0.9` block from its default (`reasoning_effort` fixed 0.9; `tojson(sort_keys/separators)` kwargs stripped for minijinja).

## Running

```powershell
$m = 'S:\qwen4\femto-mini-1.0_26B.gguf'
.\target\release\inferdna2.exe gguf $m        # 704 tensors, 69 keys, arch inkling2_loop
.\target\release\inferdna2.exe tok  $m "The capital of France is"    # [371,151451,149879,151194,149884]
.\target\release\inferdna2.exe tok  $m "Hello, world!"               # [32269,11,150770,0]
.\target\release\inferdna2.exe tok  $m "What is the capital of France?" --chat   # 22 ids, effort 0.9 block
.\target\release\inferdna2.exe run  $m --raw --prompt "The capital of France is" --max-new 8 --token-ids
.\target\release\inferdna2.exe run  $m --raw --prompt "Hello" --max-new 16 --token-ids
.\target\release\inferdna2.exe run  $m --prompt "What is the capital of France?" --max-new 2 --token-ids  # chat-template path
.\target\release\inferdna2.exe run  $m --raw --prompt "The capital of France is" --dump-logits --max-new 0
```

Expected greedy ids: prompt1 `[152717,13,68014,371,151451,149879,151194,149884]` (`" Paris.\n\nThe capital of France is"`), 8/8 = oracle; "Hello" `[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`, 16/16 = oracle; chat-template `--max-new 2` → `[200001,200008]` (`<|message_model|><|content_thinking|>`), matching the oracle chat start.

- **Threads / trace.** `INF_FEMTO_THREADS=<n>` (default available logical CPUs, clamped to 16; timings use 16); `INF_FEMTO_TRACE=1` prints per-slot / per-node `[femto]` timings.
- **Logits dump.** `INF_LOGITS_OUT=<path>` with `--dump-logits` writes the full post-softcap f32 LE vector (200058 values) for oracle comparison; the CLI also prints top-5. Like every backend, `--dump-logits` runs an extra untimed prefill before generation.
- **Context / snapshots.** `--ctx <n>` default 4096 (native 1,048,576); snapshots are refused above position 256 (session replays from 0). `chat`/`run` use the chat template; `run --raw` is the raw continuation path.
- **Unsupported / bounded.** `--spec off` only (`auto` becomes off; prompt/draft/MTP rejected); no `bench`, `serve`, `calibrate`, `--kv` selection, `--profile`, image/vision flags, or CPU-share. `flow` is femto-aware since round 114: it prints the looped/MoE/rel-bias/prism features, marks wired CPU-reference pieces `generic`, and lists the phase-2 gaps (`moe.grouped`, `moe.cache`, `state.snapshot` partial, `engine.gpu`). The `chat` REPL goes through the same chat template (multi-turn reuse not exercised end-to-end).
- **Tests.** `cargo test --release --workspace` (round 114: engine **60 passed + 13 ignored**, gguf 10, model 3, serve 6, tokenizer 4). New femto tests: 6 `femto_cpu` (clip, depth mix, SiTU, MoE select, plain+dynamic shortconv, RMSNorm), 7 `femto_prism` (FWHT vs explicit Sylvester 2..256, self-inverse 2..1024, symmetry/orthogonality, block layout/sign widths, fold round-trip `(W D H)(H D x) == W x` for 32/256/1024, inverse embedding, weight validation); gguf adds 4 PTQ1_0 tests; model adds the `inkling2_loop` metadata/prism/slot-mapping test.

## Performance

RX 6600M 8 GB (gfx1032), 16 threads, Windows, **loaded desktop**, warm page cache. This is a reference path, not a performance target.

| | Ours (f32 CPU) | Oracle (patched llama.cpp, 16 threads) |
|---|---|---|
| prompt1 (5 tokens) | **~14.5 s** warm (validation log 15.8 s) | — |
| decode | **~4.25 s/token** warm (validation log 4.48 s/step; ~1.4–4.5 s under load) | **~0.56 s/token** (563 ms) |
| prompt1 + 8 gen | ~45–48 s | — |
| first prompt, cold cache | **~125 s** (124.5 s logged; 5.76 GiB page-in) | — |

So the reference is ~7–8× slower than the oracle per decode token, intended to validate semantics for a future Vulkan engine. Cost is dominated by token-by-token f32 dequant+dot over dense and selected-expert weights (8 of 128 experts/layer) across all 48 slot visits per token.

## Memory & scaling

- **Disk / mmap.** 5.76 GiB file read via mmap; no host-side weight copy/arena (unlike Qwen4). Tensor bytes: PTQ1_0 5,350,883,328 B (**5.35 GB / 4.98 GiB**) in 48 expert tensors; Q3_K 674,784,000 B (146); F32 147,523,584 B (478); BF16 3,833,856 B (32). Cold first prefill must page in the whole file → ~125 s.
- **Slots.** 48 cache slots (24 physical + 24 loop-pass); weights shared across slots; per-slot state = K/V history + 3-tap shortconv taps.
- **K/V state (f32 reference).** Per slot, K and V each `n_kv(8) × 128 = 1024` f32 per position → `2 × 1024 × 4 B = 8 KiB` per position per slot → **384 KiB per position across 48 slots**. Vectors grow on demand; at `--ctx 4096` ≈ **1.5 GiB** (1,610,612,736 B). The oracle's K/V default is f16 (half these bytes); the reference keeps f32 for fidelity. Snapshots at the 256-position cap hold **~96 MiB** K/V + **~3.7 MiB** conv (48 × 3 × 6656 f32 = 3,833,856 B, zeroed at open/reset).
- **Snapshots** (`FEMTSN01`): full per-slot K/V history + conv taps + position, wired into `Session`'s generic prefix-reuse path (prefill/end/boundary), cap 256 positions. Multi-turn reuse not exercised end-to-end.
- **RAM.** Weights mmap + ~1.5 GiB K/V at 4k ctx + ~800 KiB logits + snapshot copies; no expert cache to size.

## Correctness & oracle

**Oracle.** Upstream llama.cpp master `70138320` (and b8d32 / b13413) does **not** support this model: it lacks `prism.hadamard.weight_block_sizes`, does not fold `attn_rel`, does not whitelist `inkling2`/`inkling2_loop` for prism, and rejects sign width `1152 % 256 != 0`. A 4-edit local patch ([`oracle_patch.diff`](../../tools/ref/femto_upstream/oracle_patch.diff)) adds per-weight block sizes, `attn_rel` folding, the arch whitelist and the per-weight sign-width handling; built CPU-only and run as `llama-completion -no-cnv` / `oracle_dump.exe`. Captures (local, gitignored) are under `tools/ref/femto_upstream/`: prompt1 / Hello / chat / longctx (1441-token) logits + greedy ids, a 378-tensor layer probe, tokenizer ids, golden PTQ1_0/prism vectors. The oracle's PTQ1_0 kernel uses **q8_0-quantized activations** (weights exact), so compare vectors/top-k, not tight-margin ids.

- **Greedy ids.** Prompt1 our 8/8 `[152717,13,68014,371,151451,149879,151194,149884]` = oracle exactly. "Hello" our 16/16 = oracle exactly, including tight-margin gen2 (`150087`, margin 0.062) and gen14 (`150212`, 0.068) — these can flip with a different numeric reference. Chat start `[200001,200008]` = oracle chat greedy start; the 22-token chat prompt ids match the oracle.
- **Tokenizer.** Prompt1 `[371,151451,149879,151194,149884]`; `"Hello, world!"` `[32269,11,150770,0]`; chat prompt 22 ids; ASCII/number/whitespace/special probes all match. One unicode probe line is mojibake in the oracle dump (almost certainly different input bytes, not a rule difference); re-run with a hex/file input if unicode parity matters.
- **Logits** (prompt1 first step, 200058 f32 post-softcap vs oracle): pearson **r = 0.99997007**, mean |diff| **0.027637**, rms 0.034689, max |diff| **0.169436**; top-1/5/10/20 overlap **1/1, 5/5, 10/10, 20/20**; argmax match `152717` (ours 27.058308 vs oracle 27.064117); only rank 16/17 swaps (`220` vs `151304`, margin ~0.002). Residual = expected f32-vs-q8_0 activation difference in the oracle's PTQ1_0 expert matmuls; graph, prism folding, loop schedule, attention, conv, MoE and head agree. Not bit-exact.
- **Fold / loader.** `open` refuses `inkling2_loop` without prism metadata, a prism weight set other than the expected 193 + inverse `token_embd`, or wrong tensor types/dims; fold round-trip exact for blocks 32/256/1024; PTQ1_0 ternary round-trip over every stream.
- **Long context / SWA.** Reference stores all positions per slot and applies the SWA mask (`dist ≥ 1024` dropped), the zero bias row for `dist ≥ 1024`, and `τ` from pos 8192. The oracle's 1441-token capture shows the first mismatch at pos 1024 (rel-bias zero row + SWA drop); this path was **not** run end-to-end in `inferdna2`.

## Phase-2 pre-study (round 117, verified against repos)

Full evidence: [scan_femto_prior.md](../../tools/ref/scan_femto_prior.md); summary in [PRIOR_ART.md](../PRIOR_ART.md) §6.

- **PrismML fork has Vulkan PTQ1_0 shaders; it still cannot load femto.** `PrismML-Eng/llama.cpp` (`prism`, MIT, pin `d9963a7`, pushed 12-23) implements `PTQ1_0` (type 143, same 28-B block/element map as our oracle) on CPU, CUDA, HIP (generic), **Vulkan**, SYCL and Metal. Vulkan has `mul_mat_vec_ptq1_0.comp` (f32/f16 exact dequant) and `mul_mat_vecq_ptq1_0.comp` (q8_1 integer dot, gated on `VK_KHR_shader_integer_dot_product`; on AMD `k<2048` stays f32 → `ffn_gate_up` 2304 eligible, `ffn_down` 1152 f32; `CG=3` "measured best on RDNA2" claim, no RDNA2 numbers). It has **no Inkling arch**, no `weight_block_sizes`/`attn_rel`, and its Vulkan FWHT starts at width 64 — so no width-32 FWHT, and `1152 % block_size` still blocks femto. Upstream `70138320`/master `8fc6620` has PTQ1_0 CPU+SYCL only.
- **Port plan (our own shaders, validate on gfx1032):** (1) Vulkan PTQ1_0 GEMV pair — PTQ1_0 is 86.6 % of tensor bytes (5.35 GB) and a token reads ~669 MB at 48 visits; integer-dot support/perf on gfx1032 is unmeasured; (2) **32-wide FWHT** (or generic shared-memory FWHT for 32/256/1024) — `ffn_down_exps` has block 32 and no existing backend covers width 32; (3) golden blocks vs `femto_cpu` + fold round-trip; then MoE cache/state.
- **Arcan / Maya confirm semantics, not formats:** Arcan (RDNA 3 HIP Inkling-2-Mini) matches our oracle constants/schedule (48 visits, 4 loop streams rank 64, 40 sliding + 8 global visits) but only dense Q8_0/BF16 + experts {Q8_0,Q5_K,IQ4_NL,NVFP4}, no PTQ1_0/prism → un-folded GGUFs only; transferable design = 2-stage Q2→Q8 LM head (bit-exact, 0.633→0.207 ms) and per-visit fusion. Project Maya `maya-ik2` (CUDA/HIP, no Vulkan) likewise has no PTQ1_0/prism and independently agrees on the loop gate/semantics. BitNet TL1/TL2 are CPU LUTs for 2-bit I2_S, not PTQ1_0 (low relevance). Estimate ~1.8 GB/token uncached traffic (loop re-reads core 3×) → fusion/bandwidth matter more than FLOPs.

## Limitations / not done

- **CPU reference only**: no Vulkan PTQ1_0/MoE kernels, no expert cache, no `serve`/`bench`/`calibrate`; `--spec` rejected. ~4.25 s/token warm and ~125 s cold prompt are not usable for long interactive work. `flow` (round 114) shows these as phase-2 gaps. Phase-2 pre-study above gives the starting point (PrismML Vulkan PTQ1_0 shader pair + 32-wide FWHT; Arcan 2-stage LM head/40+8 KV; Maya/Arcan semantics cross-check).
- **Snapshots**: capped at 256 positions (longer prompts replay from 0); multi-turn chat reuse wired but not exercised end-to-end (single-turn chat-template run validated; `set_pos` is exact only at 0).
- **EOS**: 200006 (`<|content_model_end_sampling|>`) is wired as EOS/EOT with `stop_on_eos` on; `--stop-id 200006` works. No validation run was specifically terminated by EOS (runs stopped on `--max-new`); upstream llama does not treat 200006 as EOG.
- **Chat / tools**: plain text only; **no Inkling response/tool parser** — structural tokens (`<|message_model|>`, `<|content_thinking|>`, `<|content_model_end_sampling|>`, …) print literally, so `--raw` (or a parser) is needed for clean text. `reasoning_effort` fixed at the template default 0.9 (no CLI knob; `--think` ignored by the Inkling template). Tool `tojson(sort_keys/separators)` kwargs stripped for minijinja; nested tool-JSON key order not guaranteed identical to Python `sort_keys=true`.
- **SWA / >1024 / >256 positions**: implemented in the reference but not validated end-to-end; the 1441-token oracle is the only reference evidence.
- **Vision**: `inkling2v` / mmproj out of scope for phase 1.
- **Numeric margins**: oracle itself is a f32-vs-q8 comparison; low-margin tokens can in principle flip on other prompts. Tokenizer unicode probe caveat as above.

## Source map

- **Loader**: `crates/inf-gguf/src/lib.rs` — PTQ1_0 (`ggml type 143`), block `(128, 28)` = `qs[24] + qh[2] + d f16`, ternary dequant with `u8` product wrap and `(q*3)>>8`; 4 tests.
- **Config**: `crates/inferdna2-model/src/lib.rs` — `Inkling2Config`, `PrismConfig`, `inkling2`/`inkling2_loop` parse, `layer_phys`, `n_slots`, `n_sconv_channels`.
- **Tokenizer**: `crates/inferdna2-tokenizer/src/lib.rs` — `pre="inkling2"`, `ignore_merges`, no BOS, chat template context (`reasoning_effort=0.9`), `tojson` kwarg strip.
- **Prism**: `crates/inferdna2-engine/src/femto_prism.rs` — Sylvester/Walsh–Hadamard + FWHT, `HadamardFold` (`transform` = `H(D x)`, `inverse` = `D(H z)`), per-weight block/sign lookup, `validate_prism_weights`; 7 tests.
- **Forward**: `crates/inferdna2-engine/src/femto_cpu.rs` — `FemtoCpu` (embedding, loop core, control MLPs, depth mix, attention, shortconv, MoE, head; per-slot state; `FEMTSN01` snapshots; threaded matvecs; `INF_FEMTO_THREADS`/`TRACE`); validates every tensor/dim/type and the exact prism set; 6 tests.
- **Flow / capabilities**: `crates/inferdna2-engine/src/capabilities.rs` — inkling2 feature probe (loop 12x3=48 slots, shortconv, rel bias, prism, fused `ffn_gate_up_exps` PTQ1_0) + `flow` cards (round 114; tests cover the femto recipe).
- **Runner / session / CLI**: `crates/inferdna2-engine/src/runner.rs` (`Runner::FemtoCpu` + snapshot arms; `verify_drafts` unsupported), `crates/inferdna2-serve/src/session.rs` (`open_femto`, default ctx 4096, snapshot reuse path), `crates/inferdna2-cli/src/main.rs` (`INF_LOGITS_OUT`, `run`/`chat`).
- **History / evidence**: [M6_ROUNDS.md §2.116](../HISTORY/M6_ROUNDS.md); [round112_handoff.md](../../tools/ref/round112_handoff.md) (result + limits); [round112_femto.md](../../tools/ref/round112_femto.md) (commands, validation, file table); [femto_oracle.md](../../tools/ref/femto_oracle.md) (exact semantics, oracle, caveats); [PRIOR_ART.md](../PRIOR_ART.md) §6 + [engine_list_scan.md](../../tools/ref/engine_list_scan.md) (round-116 prior-art pointers for phase 2); [scan_femto_prior.md](../../tools/ref/scan_femto_prior.md) (round-117 verified: PrismML fork/Vulkan PTQ1_0, Arcan, Maya, bitnet); `tools/ref/femto_upstream/` (local oracle outputs, patch, golden vectors; gitignored); `tools/ref/femto_work/` (local run logs).
