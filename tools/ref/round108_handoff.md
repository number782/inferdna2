# Round 108 handoff — QSA K/V history f16 at write time (option 1)

Follow-up to round 107 (`round107_handoff.md`, `81bac7d`). First item of the
approved 1→5 sequence.

## What changed
- `shaders/qsa_prep.comp`: K/V history bindings are now `uint` word arrays
  holding packed half2 values; V row and K (norm + partial NeoX RoPE) are
  written as 2 values/word. Indexer pool (pooled + raw ring), `qrows`, `q_n`,
  `gate` stay f32. K packing moved out of the shared `s_ropek` array into
  `s_k[512]` (raw normalized K) + a 256-word packed write; Q RoPE unchanged.
- `shaders/qsa_attend.comp`: unpacks half2 for the q·K dot (128 words) and
  for the V weighted sum; same 16-WG GQA layout, sentinel handling and scale.
- `qwen4_gpu.rs`: K/V history bytes halved (`qsa_n*ctx*Nkv*(HD/2)*4`); cache
  auto-reserve uses the f16 QSA-state formula (K/V term now `... * 4` across
  both tensors, pool still f32). `qsa_gpu_bench` validates over f16-rounded
  histories (IEEE f32→f16 helpers in the test).
- State: ctx 16384 → **340 MiB** K/V+pool (was 660 MiB); cache auto 90 → **83
  slots** (was 76); ctx 32768 → **680 MiB** K/V+pool and **75 cache slots**
  (was 59); ctx 4096 → 170 MiB and 88 slots. `INF_QWEN4_HOST_QSA=1` /
  ctx>32768 / alloc failure
  still falls back to the r106 host QSA path.

## Validation
- `qsa_gpu_bench`: dense 8 tokens maxdiff **1.20e-4** (f16 storage rounding);
  sparse 2100-cell history maxdiff **2.38e-7** (side-by-side over f16-rounded
  history); selected cell sets equal (same near-tie pool rank swap as r107);
  host-visible timing ~2.63 ms at n_sel 2041 (was 3.1 ms f32).
- End-to-end greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen same as before; **48-gen ids identical to host-QSA**; 30-token prompt
  16-gen identical.
- Logits: `17.591164 / 16.203777 / 16.121567` (was f32 GPU `17.591297 /
  16.203794 / 16.121712`; r106 host `17.591293 / 16.203793 / 16.121712`);
  f16 K/V rounding gives ~1.3e-4 drift, still greedy-id exact on tested
  prompts. `INF_QWEN4_HOST_MOE=1` bit-exact path unchanged.
- Perf (loaded desktop, same window, 48-gen): f16 cache83 **32.8/32.9 ms**,
  f16 cache76 32.8/32.9, host-QSA cache90 34.3/34.3; prompt 289-290 vs
  293-295 ms. Cache 83 vs 76 is neutral on the repetitive prompt; the gain is
  memory headroom (320 MiB freed at 16k) and fewer misses on diverse prompts.
- `cargo test --release --workspace`: engine 45 passed + 13 ignored, gguf 7,
  model 1, serve 6, tokenizer 2.

## Next
- Round 109: QSA K/V history `q8_0` at write time (block 32: f16 scale + int8;
  340 → ~170-190 MiB at 16k; cache toward ~88-90 slots at 16k / ~80 at 32k;
  attention reads halve again). Keep indexer pool f32.
