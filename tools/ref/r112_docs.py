# Docs sweep for round 112 (femto-mini-1.0_26B / inkling2_loop phase 1).

def rep(s, old, new, name=''):
    assert old in s, f'{name}: anchor not found: {old[:80]!r}'
    return s.replace(old, new, 1)

def rw(p, fn):
    s = open(p, encoding='utf-8').read()
    out = fn(s)
    assert out != s, f'no change in {p}'
    open(p, 'w', encoding='utf-8', newline='').write(out)

FEMTO_SUMMARY = '''Round 112 adds femto-mini-1.0_26B (`inkling2_loop`, Inkling-2 looped MoE,
26B, 5.76 GiB) as a CPU-only reference path: PTQ1_0 (ggml type 143) dequant,
ModelConfig/Inkling2Config + prism.hadamard (per-weight block sizes 32/256/1024,
sign vectors, inverse token_embd), tokenizer `pre=inkling2` + `ignore_merges`,
Hadamard fold utilities (forward H(D x), inverse D(H z)), and a full f32
token-by-token reference (24 layers, core 6..17 x3 passes, 48 cache slots,
relative-bias/sink/clip/gate attention, shortconv, depth mix, loop control
MLPs, sigmoid MoE + route_scale 8 + SiTU, folded output head + tanh softcap 30,
vocab 200058). Validated against a locally patched llama.cpp master 70138320
oracle: prompt1 greedy 8/8 ids exact, "Hello" 16/16 exact, chat start exact,
first-step logits r=0.99997 (mean|diff| 0.028; residual = oracle q8_0 expert
activation quantisation). CPU only: ~4.3 s/token warm (16 threads); no
Vulkan/serve/bench/vision/tool parser yet.'''

def muse(s):
    s = rep(s, 'QSA K/V f16/q8 history + sparse >2051 validation + Qwen4 prefix reuse (rounds 108-111)**.',
            'QSA K/V f16/q8 history + sparse >2051 validation + Qwen4 prefix reuse (rounds 108-111), femto-mini inkling2_loop CPU reference (round 112)**.',
            'MUSE')
    s = rep(s, '6. **Qwen4 / other engines**: **round 111:',
            '6. **Qwen4 / other engines**: **round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference.** '
            'PTQ1_0 (type 143) loader/dequant, ModelConfig + prism.hadamard per-weight folding, tokenizer `pre=inkling2` + `ignore_merges`, Hadamard fold utilities, full f32 reference (24 layers, loop core x3, 48 slots, relative-bias/sink/clip/gate attention, shortconv, depth mix, loop control MLPs, sigmoid MoE route_scale 8 + SiTU, softcap 30/unpad 200058); validated vs locally patched llama.cpp master 70138320 oracle: prompt1 8/8 ids exact, Hello 16/16 exact, chat start exact, logits r=0.99997; CPU-only ~4.3 s/token; no Vulkan/serve/vision/tool parser yet. Round 111: QSA K/V f16 -> q8 history',
            'MUSE')
    add = '''## Round 112: femto-mini-1.0_26B (inkling2_loop) phase 1 — CPU reference

**Why.** The model is Thinking Machines' Inkling-2 looped MoE: 24 physical
layers (prelude 0..5, core 6..17 x3 passes = 48 cache slots, postlude 18..23),
hidden 2304, 24 q / 8 kv heads x 128 (no RoPE; relative bias + sinks + qk L2
clip + sigmoid output gate), 128 experts top-8 (sigmoid routing + exp_probs_b
bias + route_scale 8 + SiTU), shortconv k=4 on K/V/post/FFN, depth-attention
residual mix, loop cross-pass control MLPs, final softcap 30, vocab 201024
padded / 200058 usable. Weights are Hadamard-folded (`prism.hadamard`): 193
folded weights + inverse-only `token_embd`; experts are PTQ1_0 (ggml type 143,
ternary {-1,0,+1} per 128, 1.75 bpw, 5.35 GiB).

**What landed.**
- `inf-gguf`: PTQ1_0 block layout `(128, 28)` (qs[24]|qh[2]|d f16) and
  dequant (5 trits/byte over 16 streams els 0..79, 8 streams els 80..119,
  4 trits/byte over els 120..127; `u8` product wrap then `(q*3)>>8` ->
  `(xi-1)*d`, d = f16 amax). `gguf` now lists the 704 tensors.
- `inferdna2-model`: `Inkling2Config` + `PrismConfig`; `inkling2`/
  `inkling2_loop` arch parse; per-layer heads, SWA pattern (full at 5/11/17/23),
  rel length 16/extent 1024, qk/rel clips, tau floor 8192/alpha 0.1, loop
  6..18 x3 rank 64, attn_res block 6, SiTU beta 4/lb 25, route_scale 8,
  softcap 30; prism sign widths/values, per-weight block sizes, names,
  inverse names, validation.
- `inferdna2-tokenizer`: `pre="inkling2"` -> GPT4O/llama4 regex +
  `ignore_merges` (exact vocab-token word emitted directly, else BPE), no BOS;
  chat template context `reasoning_effort=0.9`, `tojson(sort_keys/separators)`
  kwargs stripped for minijinja.
- `femto_prism.rs`: normalized Sylvester-Walsh Hadamard / FWHT; `HadamardFold`
  (forward `H(D x)`, inverse `D(H z)`), per-weight block sizes; weight-set
  validation.
- `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto`: full f32 CPU
  reference (PTQ1_0/F32/BF16/Q3_K matvecs, threaded; per-slot KV+conv state,
  snapshots <=256 positions), CLI `gguf/tok/run/chat`; `INF_FEMTO_TRACE=1`,
  `INF_FEMTO_THREADS`; `INF_LOGITS_OUT` for full-logit dumps.
- Fixture/oracle: `tools/ref/femto_oracle.md` (spec + oracle), upstream source
  dumps and oracle outputs under `tools/ref/femto_upstream/` (not tracked per
  repo policy; `femto_upstream/` is ignored, only `*.md` at tools/ref root are
  tracked), `tools/ref/round112_femto.md`.

**Validation (patched llama.cpp master 70138320 oracle).**
Upstream master lacks `prism.hadamard.weight_block_sizes`, folds `attn_rel`,
and whitelists `inkling2*`; a 4-edit local patch (`oracle_patch.diff`) builds
and runs the model CPU-only. Oracle greedy: `"The capital of France is"` ->
`[152717,13,68014,371,151451,149879,151194,149884]`; `"Hello"` -> 16 ids;
chat prompt starts `[200001,200008]`. Ours: prompt1 **8/8 exact**, Hello
**16/16 exact**, chat start exact; first-step logits vs oracle r=0.999970,
mean|diff| 0.0276, rms 0.0347, max|diff| 0.169, top-1/5/10/20 overlap
1/1,5/5,10/10,20/20, argmax 152717 (27.058308 vs 27.064117; rank 16/17 swap
with ~0.002 margin). Residual is expected: the oracle's PTQ1_0 CPU matvec
quantises activations to q8_0; our reference is f32. Tokenizer ids match the
oracle on ASCII/number/space/special probes and the chat prompt (22 ids).
`cargo test --release --workspace` green: engine 58 + 13 ignored, gguf 10,
model 3, serve 6, tokenizer 2. Warm CPU speed ~4.3 s/token (16 threads); cold
first prefill read 5.76 GiB (~125 s).

**Limits / next (phase 2).**
CPU reference only: no Vulkan PTQ1_0 GEMV/dequant, no `serve`/`bench`/
`calibrate`, `--spec` rejected; `flow` capability table not femto-aware;
snapshots capped at 256 positions (longer prompts replay); SWA/dist>=1024
implemented but not run end-to-end in inferdna2 (oracle longctx reference
exists); EOS 200006 wired but stop-on-EOS not exercised; chat/tools: plain
text only (no Inkling response/tool parser; reasoning_effort fixed 0.9);
vision/mmproj out of scope; no MTP.

'''
    s = rep(s, '## What is not done / next steps', add + '## What is not done / next steps', 'MUSE')
    return s

rw('docs/MUSE_LAYER_OFFLOAD.md', muse)

def m6(s):
    old = 'Status: **round 111 done:'
    new = '''Status: **round 112 done: femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1.** PTQ1_0 (ggml type 143: 128-weight/28-byte blocks, ternary, 1.75 bpw) block layout + dequant; `Inkling2Config`/`PrismConfig` (24 layers, core 6..17 x3 = 48 cache slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at 5/11/17/23, rel bias/sink/clip/gate, shortconv k=4, depth mix, loop control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30, vocab 200058; prism Hadamard per-weight block sizes 32/256/1024, signs 1152/2304/3072, 193 folded weights incl. attn_rel + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no BOS, `reasoning_effort=0.9`; `femto_prism.rs` (Sylvester/FWHT, forward `H(D x)`, inverse `D(H z)`), `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` full f32 token-by-token reference. Validated against a locally patched llama.cpp master 70138320 oracle (upstream lacks per-weight blocks/attn_rel/inkling2 whitelist): prompt1 greedy 8/8 ids exact `[152717,13,68014,371,151451,149879,151194,149884]`, "Hello" 16/16 exact, chat start `[200001,200008]` exact; first-step logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 overlap 20/20, argmax 152717 (27.058308 vs 27.064117; residual = oracle q8_0 expert-activation quantisation vs our f32). Tokenizer ids match oracle on ASCII/number/space/special/chat probes. CPU only (~4.3 s/token warm 16 threads; cold first prefill read 5.76 GiB ~125 s); no Vulkan/serve/bench/vision/tool parser yet; `flow` not femto-aware; snapshots <=256 positions. Tests: engine 58 + 13 ignored (new 13 femto unit tests), gguf 10 (4 PTQ1_0), model 3, serve 6, tokenizer 2. Status: **round 111 done:'''
    s = rep(s, old, new, 'M6')
    oldb = '- Round 111: Qwen4 prompt-prefix reuse via full-state snapshots.'
    bullet = '''- Round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference (phase 1).
  - `inf-gguf`: PTQ1_0 `(128,28)` block layout + `dequant_ptq1_0` (qs 24B: 5 trits/byte over 16 streams 0..79 + 8 streams 80..119; qh 2B: 4 trits/byte over 2 streams 120..127; `u8` product wrap, `(q*3)>>8`, `(xi-1)*d`, d=f16 amax); 4 tests. `gguf` lists 704 tensors.
  - `inferdna2-model`: `PrismConfig` + `Inkling2Config` + `inkling2`/`inkling2_loop` parse; per-layer heads, SWA pattern, rel/tau/clip, loop, SiTU, route scale, unpadded vocab, prism per-weight block sizes/signs/inverse; fake-meta test over real femto metadata.
  - `inferdna2-tokenizer`: `pre="inkling2"` GPT4O regex + `ignore_merges`, no BOS; chat ctx `reasoning_effort=0.9`, `tojson` kwargs stripped for minijinja.
  - `femto_prism.rs`: Sylvester-Walsh Hadamard / FWHT; `HadamardFold` forward `H(D x)`, inverse `D(H z)`, per-weight blocks 32 (ffn_down)/256 (q,k,v,gate,rel,gate_up,output)/1024 (attn_output); validation of 193 folded + inverse token_embd.
  - `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` + CLI: full f32 reference: embedding inverse + norm; 24 physical layers / 48 slots; loop core 6..17 x3 passes with pass messages `[norm(out11),norm(out17)]` and `mix(bank,bank_out,msg_query)`; depth mix; relative-bias+sink+denominator-1 attention (GQA h/3, tau full layers, clips, V RMSNorm, sigmoid gate); shortconv k=4 (oldest first, un-convolved residual, sqrt(9)/sqrt(5), dynamic full-layer taps); block-start residual banking; sigmoid MoE bias/norm/route_scale 8 + SiTU; folded output head + tanh softcap 30 + unpad 200058; per-slot KV/conv state, snapshots <=256.
  - Oracle: `tools/ref/femto_oracle.md` + `femto_upstream/` (patched llama.cpp master 70138320; 4-edit `oracle_patch.diff` for weight_block_sizes/attn_rel/inkling2 whitelist/sign-width check). Ours vs oracle: prompt1 8/8 ids exact; Hello 16/16 exact; chat start `[200001,200008]` exact; logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 20/20, argmax 152717. Tokenizer probes match. Tests: engine 58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. CPU-only (~4.3 s/token warm; cold prefill ~125 s read). Limits: no Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware; EOS stop not exercised; SWA/>1024 not e2e.
- Round 111: Qwen4 prompt-prefix reuse via full-state snapshots.'''
    s = rep(s, oldb, bullet, 'M6')
    oldsec = '\n## 3. Results (same measurement window; GW2 sharing the GPU)'
    sec = '''
### 2.116 Round 112: femto-mini-1.0_26B (inkling2_loop) CPU reference phase 1
A new model family: Thinking Machines' Inkling-2 looped MoE (24 physical
layers, core 6..17 x3 passes = 48 cache slots, hidden 2304, 24 q/8 kv x 128,
128 experts top-8, 128-wide rel bias + sink + qk/rel L2 clip + sigmoid output
gate, shortconv k=4, depth residual mix, loop control MLPs, SiTU + sigmoid
routing with route_scale 8, softcap 30, vocab 201024 padded/200058 usable;
Hadamard-folded weights with 193-folded set incl. attn_rel and inverse-only
token embedding; PTQ1_0 ternary experts at 1.75 bpw). Added PTQ1_0 loader/
dequant, `Inkling2Config`/`PrismConfig`, tokenizer `inkling2` +
`ignore_merges`, `femto_prism` fold utilities and a full f32 CPU reference
(`Runner::FemtoCpu`). Validated against a locally patched llama.cpp master
70138320 oracle (upstream does not yet support the model's per-weight prism
block sizes / attn_rel folding): prompt1 greedy 8/8 ids, "Hello" 16/16 ids,
chat start exact; first-step logits r=0.999970 with mean|diff| 0.028 (oracle
uses q8_0-quantised expert activations; ours is f32). CPU only (~4.3 s/token
warm); loader/config/tokenizer/prism unit tests added (58 engine + 13 ignored,
gguf 10, model 3). Next phase: Vulkan PTQ1_0 kernels/MoE cache, serve/bench,
long-context SWA validation, Inkling chat/tool parser.

## 3. Results (same measurement window; GW2 sharing the GPU)'''
    s = rep(s, oldsec, sec, 'M6')
    return s

rw('docs/M6_RESULTS.md', m6)

def readme(s):
    s = rep(s, 'rounds 1–68 done + rounds 70-111 Muse-Glimmer',
            'rounds 1–68 done + rounds 70-111 Muse-Glimmer', 'README')
    # Extend the status headline with the new model family.
    s = rep(s, 'rounds 70-111 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + DFlash2/prompt-lookup speculation + vision (round 68 added',
            'rounds 70-111 Muse-Glimmer text decoder + tiled prompt GEMM (llama parity) + DFlash2/prompt-lookup speculation + vision + round 112 femto-mini inkling2_loop CPU reference (round 68 added', 'README')
    old = 'Round 111 (Qwen4 prompt-prefix reuse via full-state snapshots; `cached_tokens`'
    new = '''Round 112 (femto-mini-1.0_26B / `inkling2_loop` CPU reference; prompt1 8/8 +
"Hello" 16/16 greedy ids exact vs patched llama.cpp oracle; logits r=0.99997):
new `inf-gguf` PTQ1_0 (type 143: 128-weight/28-byte ternary blocks, 5/4 trits
per byte, f16 amax) dequant; `Inkling2Config`/`PrismConfig` (24 layers, loop
core 6..17 x3 = 48 slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at
5/11/17/23, rel bias/sinks/qk+rel clips, shortconv k=4, depth mix, loop control
MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30, vocab 200058; prism
Hadamard per-weight blocks 32/256/1024, signs 1152/2304/3072, 193 folded incl.
attn_rel + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no
BOS, reasoning_effort 0.9; `femto_prism.rs` (Sylvester/FWHT, forward `H(D x)`,
inverse `D(H z)`); `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto`
full f32 token-by-token reference (per-slot KV/conv, snapshots <=256). Oracle:
locally patched llama.cpp master 70138320 (upstream lacks these prism fields) —
prompt1 ids `[152717,13,68014,371,151451,149879,151194,149884]`, Hello 16/16,
chat start `[200001,200008]`; first-step logits mean|diff| 0.028, top-20 20/20
(residual = oracle q8_0 expert activation quantisation). Tokenizer probes
match. CPU only (~4.3 s/token warm 16 threads; cold first prefill ~125 s); no
Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware. Tests: engine
58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. M6 §2.116,
`round112_handoff.md` (details `tools/ref/femto_oracle.md`,
`round112_femto.md`).

Round 111 (Qwen4 prompt-prefix reuse via full-state snapshots; `cached_tokens`'''
    s = rep(s, old, new, 'README')
    old = '- **Qwen4 prefix reuse + QSA K/V f16/q8 + sparse/GQA validation (rounds 108-111)**:'
    new = '''- **femto-mini-1.0_26B (`inkling2_loop`) CPU reference (round 112)**: PTQ1_0
  type-143 loader/dequant, Inkling2 config + prism Hadamard folding,
  tokenizer `inkling2`/`ignore_merges`, full f32 reference (loop x3, 48 slots,
  rel-bias/sink/clip attention, shortconv, depth mix, loop control, sigmoid
  MoE + SiTU, softcap/unpad). Validated vs locally patched llama.cpp master
  70138320 oracle: prompt1 8/8 and "Hello" 16/16 greedy ids exact, logits
  r=0.99997. CPU only (~4.3 s/token); no Vulkan/serve/vision yet.
  `docs/MUSE_LAYER_OFFLOAD.md` (round 112), M6 §2.116 / `round112_handoff.md`.

- **Qwen4 prefix reuse + QSA K/V f16/q8 + sparse/GQA validation (rounds 108-111)**:'''
    s = rep(s, old, new, 'README')
    old = '- **Dense Qwen3 + MoE Qwen3-30B-A3B** GGUF inference (`inferdna2 run`), greedy by default,'
    new = '''- **femto-mini-1.0_26B (`inkling2_loop`) CPU reference (round 112)**: `gguf`,
  `tok`, `run`/`chat --raw` work; PTQ1_0 experts, Hadamard-folded weights,
  looped core + depth mix + relative-bias attention + shortconv + SiTU MoE;
  greedy ids match a patched llama.cpp master oracle (prompt1 8/8, Hello
  16/16), first-step logits r=0.99997. CPU-only reference (~4.3 s/token,
  16 threads); no serve/bench/Vulkan/vision yet.

- **Dense Qwen3 + MoE Qwen3-30B-A3B** GGUF inference (`inferdna2 run`), greedy by default,'''
    s = rep(s, old, new, 'README')
    s = s.replace('M6 sections 2.74-2.115', 'M6 sections 2.74-2.116')
    return s

rw('README.md', readme)

def stretch(s):
    s = rep(s, '# Stretch objective status (rounds 1-111)', '# Stretch objective status (rounds 1-112)', 'S')
    s = rep(s, 'M6_RESULTS 2.29-2.115', 'M6_RESULTS 2.29-2.116', 'S')
    s = rep(s, 'README rounds 1-68 + 70-111', 'README rounds 1-68 + 70-112', 'S')
    add = '''

## 9. femto-mini-1.0_26B (`inkling2_loop`) phase 1 (round 112)

| Item | Status | Evidence |
|---|---|---|
| Loader PTQ1_0 (type 143) | **Done** | `inf-gguf`: `(128,28)` block, ternary dequant (5/4 trits per byte, f16 amax), 4 tests; `gguf` lists 704 tensors |
| Config + prism.hadamard | **Done** | `Inkling2Config`/`PrismConfig`, per-weight blocks 32/256/1024, signs 1152/2304/3072, 193 folded + inverse token_embd; fake-meta test over real metadata |
| Tokenizer | **Done** | `pre=inkling2` GPT4O regex + `ignore_merges`, no BOS; ids match oracle on ASCII/number/space/special/chat probes |
| Prism folding | **Done** | `femto_prism.rs`: Sylvester/FWHT, forward `H(D x)`, inverse `D(H z)`, fold round-trip tests for 32/256/1024 |
| CPU reference forward | **Done (f32, CPU only)** | `femto_cpu.rs`: 24 layers, loop core 6..17 x3 / 48 slots, depth mix, rel-bias/sink/clip/tau attention, shortconv k=4, control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30/unpad 200058, per-slot state, snapshots <=256 |
| Parity vs oracle | **Ids exact; logits r=0.99997** | Locally patched llama.cpp master 70138320 (`oracle_patch.diff`): prompt1 8/8 ids `[152717,13,68014,371,151451,149879,151194,149884]`, Hello 16/16, chat start `[200001,200008]`; logits mean|diff| 0.028 / max 0.169 / top-20 20/20 (residual = oracle q8 activation quantisation) |
| Integration | **Partial** | `Runner::FemtoCpu` + `Session::open_femto`; `gguf`/`tok`/`run`/`chat --raw`; `flow` table not femto-aware; no serve/bench/calibrate; `--spec` rejected; EOS stop not exercised; SWA/dist>=1024 not e2e |
| Performance | **Reference only** | ~4.3 s/token warm (16 threads); cold first prefill reads 5.76 GiB (~125 s) |
| Next (phase 2) | **Open** | Vulkan PTQ1_0 GEMV/MoE cache, serve/bench, long-context SWA validation, Inkling chat/tool parser, vision (`inkling2v`), quantization/prism-aware kernels |

'''
    s = s.rstrip() + add
    return s

rw('docs/STRETCH_STATUS.md', stretch)

def arch(s):
    return s.rstrip() + '''

- **ADR-48 — femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1 (round
  112).** A new model family: 24 physical layers (prelude 0..5, core 6..17 x3
  passes = 48 cache slots, postlude 18..23), hidden 2304, 24 q / 8 kv heads x
  128 (no RoPE; relative bias `attn_rel` + `attn_rel_bias` + per-query sinks +
  qk/rel L2 clip + sigmoid output gate; full layers log-scaled tau), 128
  experts top-8 with sigmoid routing + `exp_probs_b` bias + route_scale 8 +
  SiTU, shortconv k=4, depth-attention residual mix, loop cross-pass control
  MLPs, softcap 30, vocab 201024 padded / 200058 usable. PTQ1_0 (ggml type
  143): 128-weight/28-byte blocks, ternary {-1,0,+1}, 1.75 bpw. Hadamard
  folding: 193 folded weights (per-weight block sizes 32 ffn_down / 1024
  attn_output / 256 otherwise; signs 1152/2304/3072) + inverse-after-lookup
  `token_embd`; forward `H(D x)`, inverse `D(H z)`, output.weight folded.
  Added `inf-gguf` PTQ1_0 dequant, `Inkling2Config`/`PrismConfig`, tokenizer
  `pre=inkling2` + `ignore_merges`, `femto_prism.rs`, `femto_cpu.rs` +
  `Runner::FemtoCpu` + `Session::open_femto`. Validated against a locally
  patched llama.cpp master `70138320` oracle (upstream lacks per-weight prism
  blocks/attn_rel/inkling2 whitelist): prompt1 greedy 8/8 ids exact, "Hello"
  16/16 exact, chat start exact; first-step logits r=0.999970, mean|diff|
  0.028, top-20 20/20 (residual = oracle q8_0 expert activation quantisation
  vs our f32). CPU-only (~4.3 s/token warm, 16 threads; cold first prefill
  ~125 s for 5.76 GiB); no Vulkan/serve/bench/vision/tool parser yet; `flow`
  not femto-aware; snapshots <=256 positions.
'''
rw('docs/ARCHITECTURE.md', arch)

def ef(s):
    s = rep(s, '## 4b. Example: muse-glimmer (rounds 70-111,', '## 4b. Example: muse-glimmer (rounds 70-112,', 'EF')
    old = '  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.112-2.115 / `round108..111_handoff.md`.'
    add = old + '''

- Round 112: femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1.
  New GGUF quant type PTQ1_0 (143), Inkling2 config + prism Hadamard folding
  (193 folded weights, per-weight blocks 32/256/1024, inverse token_embd),
  tokenizer `inkling2` + `ignore_merges`, full f32 reference (24 layers, loop
  core x3 = 48 slots, rel-bias/sink/clip/tau attention, shortconv, depth mix,
  control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30/unpad 200058).
  Validated vs locally patched llama.cpp master 70138320 oracle: prompt1 8/8
  and "Hello" 16/16 greedy ids exact; first-step logits r=0.99997, top-20
  20/20. CPU only (~4.3 s/token); no Vulkan/serve/bench/vision yet.
  `docs/MUSE_LAYER_OFFLOAD.md`; M6 2.116 / `round112_handoff.md`
  (`round112_femto.md`, `femto_oracle.md`).'''
    s = rep(s, old, add, 'EF')
    return s

rw('docs/ENGINE_FLOW.md', ef)

for path, txt in [
    ('docs/REQUIREMENTS.md', '''

**Round 112 (femto-mini-1.0_26B / `inkling2_loop` CPU reference; M6 2.116).** New model family (Inkling-2 looped MoE, 26B, 5.76 GiB): PTQ1_0 (ggml type 143) block layout + dequant in `inf-gguf`; `Inkling2Config` + `PrismConfig` (24 layers, core 6..17 x3 = 48 slots, 24 q/8 kv x 128, 128 experts top-8, SWA 1024 full at 5/11/17/23, rel bias/sink/clip, shortconv k=4, depth mix, loop control MLPs, sigmoid MoE route_scale 8 + SiTU, softcap 30, vocab 200058; prism per-weight blocks 32/256/1024, signs 1152/2304/3072, 193 folded + inverse token_embd); tokenizer `pre=inkling2` + `ignore_merges`, no BOS, reasoning_effort 0.9; `femto_prism.rs` + `femto_cpu.rs` + `Runner::FemtoCpu` + `Session::open_femto` full f32 CPU reference with per-slot KV/conv state. Oracle: locally patched llama.cpp master 70138320 (`oracle_patch.diff`) — prompt1 greedy 8/8 ids exact `[152717,13,68014,371,151451,149879,151194,149884]`, "Hello" 16/16 exact, chat start `[200001,200008]` exact; first-step logits r=0.999970, mean|diff| 0.0276, max 0.169, top-20 20/20, argmax 152717 (27.058308 vs 27.064117; residual = oracle q8_0 expert activation quantisation). Tokenizer probes match. Tests: engine 58 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2. CPU only (~4.3 s/token warm 16 threads; cold first prefill ~125 s); no Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware; snapshots <=256 positions; EOS stop not exercised; SWA/>1024 not e2e. `round112_handoff.md`, `round112_femto.md`, `femto_oracle.md`.
'''),
    ('docs/IMPLEMENTATION_PLAN.md', '''

**Round 112 (femto-mini phase 1; M6 2.116).** `crates/inf-gguf` PTQ1_0 dequant; `crates/inferdna2-model` Inkling2Config/PrismConfig; `crates/inferdna2-tokenizer` `inkling2`/`ignore_merges`; new `crates/inferdna2-engine/src/{femto_prism.rs,femto_cpu.rs}`; `Runner::FemtoCpu`; `Session::open_femto`; CLI help + `INF_LOGITS_OUT`. Validated against a locally patched llama.cpp 70138320 oracle (`tools/ref/femto_upstream/`): prompt1 8/8, Hello 16/16 greedy ids exact; logits r=0.99997. Next: Vulkan PTQ1_0 kernels/MoE cache, serve/bench, long-context SWA validation, Inkling chat/tool parser, vision.
'''),
    ('docs/m6_validation.txt', '''

Round 112 (femto-mini-1.0_26B / inkling2_loop CPU reference phase 1; M6 2.116)
- Loader: `inferdna2 gguf S:\qwen4\femto-mini-1.0_26B.gguf` -> exit 0 (704 tensors, 69 keys, 6.76 GiB file, inkling2_loop). PTQ1_0 (ggml type 143): (128,28) blocks; qs[0..16] 5-trit 16-stream els 0..79, qs[16..24] 8-stream els 80..119, qh[2] 4-trit 2-stream els 120..127; u8 product wrap, (q*3)>>8, (xi-1)*d, d=f16 amax. Tests: gguf 10 passed (4 new PTQ1_0).
- Config/prism: ModelConfig inkling2_loop/inkling2 + Inkling2Config + PrismConfig (per-weight block sizes, signs, inverse table); model tests 3 passed (fake-meta over real femto metadata, 193 fold map, slot map, version-2/tied-output rejection).
- Tokenizer: pre=inkling2 GPT4O regex + ignore_merges, no BOS; ids match oracle on "The capital of France is"=[371,151451,149879,151194,149884], "Hello, world!"=[32269,11,150770,0], chat prompt 22 ids; tokenizer 2 passed.
- Prism: `femto_prism.rs` Sylvester/Walsh-Hadamard + FWHT; forward H(D x), inverse D(H z); per-weight blocks 32/256/1024; 7 tests (FWHT vs explicit, H^2=I 2..1024, symmetry, fold roundtrip, inverse, validation).
- CPU reference: `femto_cpu.rs` (24 layers, loop core 6..17 x3 = 48 slots, depth mix, rel-bias/sink/clip/tau attention, shortconv k=4, loop control MLPs, sigmoid MoE bias/norm/route_scale 8 + SiTU, softcap 30, unpad 200058); 6 unit tests. Runner/Session/CLI wiring; `gguf`/`tok`/`run`/`chat --raw`/`flow` paths.
- Oracle: llama.cpp master 70138320 + 4-edit local patch (`oracle_patch.diff`: prism.weight_block_sizes, attn_rel foldable, inkling2* whitelist, sign-width check); CPU-only build in tools/ref/femto_oracle_work/llama_build; runs femto-mini (greedy " Paris.\\n\\nThe capital of France is" etc).
- Parity: prompt1 `run --raw --max-new 8 --token-ids` = [152717,13,68014,371,151451,149879,151194,149884] = oracle 8/8 exact; "Hello" 16 ids = oracle 16/16 exact; chat start [200001,200008] exact; first-step logits vs oracle 200058 f32: r=0.99997007, mean|diff|=0.027637, rms=0.034689, max|diff|=0.169436, top-1/5/10/20 overlap 1/1,5/5,10/10,20/20, argmax 152717 (27.058308 vs 27.064117); residual = oracle q8_0 expert activation quantisation vs f32 reference.
- Perf: CPU-only, 16 threads: prompt1 5 tokens ~14.5 s warm (cold first prefill read 5.76 GiB ~125 s); decode ~4.25 s/token. No Vulkan kernels.
- Tests: cargo test --release --workspace green: engine 58 passed + 13 ignored, gguf 10, model 3, serve 6, tokenizer 2, others 0.
- Limits: CPU only; no serve/bench/calibrate/Vulkan/vision/--spec; flow table not femto-aware; snapshots <=256 positions; EOS 200006 stop not exercised; SWA/dist>=1024 implemented but not e2e; plain chat only (no Inkling response/tool parser; reasoning_effort fixed 0.9).
'''),
]:
    with open(path, 'a', encoding='utf-8', newline='') as f:
        f.write(txt)

p = r'S:\work\inf\crates\inferdna2-engine\src\capabilities.rs'
s = open(p, encoding='utf-8').read()
old = 'cached_tokens 17/17, 13/40, 64/90; ~40 ms save/~15 ms restore); see docs/MUSE_LAYER_OFFLOAD.md" },'
new = ('cached_tokens 17/17, 13/40, 64/90; ~40 ms save/~15 ms restore); round 112: femto-mini-1.0_26B (inkling2_loop) CPU reference phase 1 (PTQ1_0 type 143, prism Hadamard folding, pre=inkling2 tokenizer, full f32 reference; prompt1 8/8 + Hello 16/16 greedy ids exact vs patched llama.cpp oracle, logits r=0.99997; CPU-only ~4.3 s/token, no Vulkan/serve/vision yet); see docs/MUSE_LAYER_OFFLOAD.md" },')
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r112 docs updated')
