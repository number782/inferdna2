# Round 112 handoff — femto-mini-1.0_26B (`inkling2_loop`) phase 1 (option 5)

Final item of the approved 1→5 sequence (rounds 108-112). Follow-up to round
111 (`round111_handoff.md`, `552492c`). Detailed build notes:
`round112_femto.md`; exact reference/oracle spec: `femto_oracle.md`;
oracle outputs and upstream source dumps: `tools/ref/femto_upstream/`
(ignored by git per repo policy; local only).

## Result
`S:\qwen4\femto-mini-1.0_26B.gguf` (5.76 GiB, 26.07 B, arch `inkling2_loop`)
now loads and runs through a **validated CPU reference** path:
`gguf`, `tok`, `run`, `chat --raw` work; greedy ids match a locally patched
llama.cpp oracle; first-step logits r=0.99997. It is a reference path (no
Vulkan kernels, no serve/bench, no vision/tool parser yet).

## What landed
- **inf-gguf — PTQ1_0 (ggml type 143):** block `(128, 28)` = qs[24] + qh[2] +
  d f16; ternary `{-1,0,+1} * d` with d = f16 amax; 5 trits/byte over 16
  streams for elements 0..79 (`qs[0..16]`), 8 streams for 80..119
  (`qs[16..24]`), 4 trits/byte over 2 streams for 120..127 (`qh`); dequant
  `u8` product wrap, `xi = (q*3)>>8`, `val = (xi-1)*d`. 4 tests.
  `gguf` lists all 704 tensors / 69 keys.
- **inferdna2-model:** `Inkling2Config` + `PrismConfig`; `inkling2` /
  `inkling2_loop` arch parse: 24 layers, hidden 2304, 24 q / 8 kv x 128,
  128 experts top-8, FFN 1152, SWA 1024 (full at 5/11/17/23), shortconv 4,
  rel length 16/extent 1024, qk clip 22.6274, rel clip 8, tau floor 8192/alpha
  0.1, loop 6..18 x3 rank 64, attn_res block 6, SiTU beta 4/lb 25,
  route_scale 8, softcap 30, vocab 201024 padded/200058 usable; prism
  per-weight blocks (32 ffn_down, 1024 attn_output, 256 else), signs
  1152/2304/3072, 193 folded weights + inverse `token_embd`.
- **tokenizer:** `pre="inkling2"` (GPT4O/llama4 regex) + `ignore_merges`
  (exact vocab-token word emitted directly, else BPE), no BOS; chat template
  context `reasoning_effort=0.9`; `tojson(sort_keys/separators)` kwargs
  stripped for minijinja.
- **femto_prism.rs:** normalized Sylvester-Walsh Hadamard + FWHT;
  `HadamardFold`: forward `x' = H(D x)`, inverse embedding `x = D(H z)`,
  per-weight block sizes, 193-weight validation.
- **femto_cpu.rs** + `Runner::FemtoCpu` + `Session::open_femto` + CLI: full f32
  token-by-token reference: inverse embedding + norm; 24 physical layers / 48
  slots; loop core 6..17 x3 passes with pass messages
  `[norm(out11_{p-1}), norm(out17_{p-1})]`, `bank = blocks[2:]`,
  `mix(bank, bank_out, loop_msg_query)`; depth-attention `mix` for
  attn_res/ffn_res/output_res; per-input norms; Q/K/V/R/gate/O projections
  (folded, `H(D x)` inputs); shortconv k=4 (oldest tap first, un-convolved
  residual, divisor sqrt(9)/sqrt(5), dynamic per-head taps on full-layer K/V);
  QK/rel L2 clip with learned scales; V RMSNorm; full-layer tau; per-query
  sinks + rel-bias table (dist>=1024 -> zero row; softmax denominator +1 for
  the sink); GQA 3:1; sigmoid output gate; sigmoid MoE routing with
  `exp_probs_b` bias (added to probs), unbiased-prob normalisation eps 1e-20,
  route_scale 8, SiTU; folded output head + tanh softcap 30 + unpad 200058;
  per-slot KV/conv state; snapshots <=256 positions; threaded matvecs
  (`INF_FEMTO_THREADS`, default 16), `INF_FEMTO_TRACE=1`, `INF_LOGITS_OUT`.
- **Oracle (local only):** latest llama.cpp master `70138320` does **not**
  support this model's prism metadata (no `weight_block_sizes`, `attn_rel` not
  foldable, inkling2 not whitelisted, sign-width 1152%256 check); a 4-edit
  patch (`oracle_patch.diff`) built CPU-only generates the model. Upstream
  source dumps + oracle outputs under `tools/ref/femto_upstream/`.

## Validation
- `inferdna2 gguf` → exit 0, 704 tensors, 69 keys, `inkling2_loop`.
- `tok "The capital of France is"` → `[371,151451,149879,151194,149884]`
  (= oracle); `"Hello, world!"` → `[32269,11,150770,0]` (= oracle);
  chat prompt 22 ids = oracle; ASCII/number/space/special probes match.
- `run --raw --prompt "The capital of France is" --max-new 8 --token-ids`:
  `[152717,13,68014,371,151451,149879,151194,149884]` = **oracle 8/8 exact**
  (" Paris.\n\nThe capital of France is").
- `run --raw --prompt "Hello" --max-new 16`: `[11,149904,150087,153221,
  149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]` =
  **oracle 16/16 exact** (incl. tight-margin gen2/gen14).
- Chat path `"What is the capital of France?" --max-new 2`:
  `[200001,200008]` = oracle chat start.
- First-step logits vs oracle prompt1 (200058 f32): pearson r=0.99997007,
  mean|diff| 0.027637, rms 0.034689, max|diff| 0.169436; top-1/5/10/20
  overlap 1/1,5/5,10/10,20/20; argmax 152717 (27.058308 vs 27.064117);
  rank16/17 swap (~0.002 margin). Residual = oracle's q8_0 expert-activation
  quantisation vs our f32; weights/prism/loop/attention/conv/MoE/head agree.
- `cargo test --release --workspace` green: engine **58 passed + 13 ignored**
  (new 13 femto unit tests: prism/FWHT/fold, clip, depth mix, SiTU, MoE select,
  shortconv, RMSNorm), gguf **10**, model **3**, serve 6, tokenizer 2.
- Lead smoke: warm `run --raw --prompt "The capital of France is" --max-new 2`
  → `Paris.`, ids `[152717,13]`; prompt 14.5 s, decode 4.25 s/token (16 threads).

## Limits / phase 2
- CPU reference only: no Vulkan PTQ1_0 kernels, no MoE expert cache, no
  serve/bench/calibrate, `--spec` rejected; `flow` capability table not
  femto-aware.
- ~4.3 s/token warm; cold first prefill reads the 5.76 GiB file (~125 s).
- Snapshots capped at 256 positions (longer prompts replay); EOS 200006 wired
  but stop-on-EOS not exercised; SWA/dist>=1024 implemented, not e2e in
  inferdna2 (oracle longctx reference captured).
- Chat/tools: plain text only; Inkling response/tool parser not implemented
  (structural tokens print literally; `--raw` recommended); `reasoning_effort`
  fixed at 0.9; vision (`inkling2v` mmproj) out of scope.

## Sequence status (rounds 108-112)
1. QSA K/V f16 history — round 108 (`76ddb62`).
2. QSA K/V q8_0 history + f16 env mode — round 109 (`4390b0b`).
3. GQA-shared long-context kernel (validated, slower -> opt-in) + sparse
   >2051 end-to-end validation — round 110 (`088601f`).
4. Qwen4 prompt-prefix reuse via full-state snapshots — round 111 (`552492c`).
5. femto-mini-1.0_26B phase 1 CPU reference — round 112 (this commit).
