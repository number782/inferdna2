# Round 109 handoff — QSA K/V history q8_0 at write time (option 2; f16 selectable)

Follow-up to round 108 (`round108_handoff.md`, `76ddb62`). Second item of the
approved 1→5 sequence.

## What changed
- `shaders/qsa_prep.comp` + `shaders/qsa_attend.comp` (default, q8_0):
  - K/V row = 8 blocks of 32 values; each block = 9 u32 words: word0 = f32
    block scale (`amax/127`), words1..8 = 32 signed int8 (LE bytes). K/V head
    row = 72 words, cell (2 KV heads, K and V in separate buffers) = 144
    words = 576 B per buffer.
  - Prep quantizes V from raw `vraw` and K from the post-RMSNorm/post-RoPE
    values (`s_kfin` shared), one thread per 16 blocks; indexer pool stays
    f32. Attend decodes q8 blocks in the q·K dot and V weighted sum.
- Round-108 packed-half2 shaders kept as `shaders/qsa_prep_f16.comp` /
  `qsa_attend_f16.comp` (`qsa_prep_f16` / `qsa_attend_f16` kernels);
  `INF_QWEN4_QSA_KV=f16` (or `INF_QWEN4_QSA_F16=1`) selects the f16 layout
  and buffer sizes; default is q8_0. `prepare_qsa` logs the format.
- `qwen4_gpu.rs`: `QSA_HDW=72`, `QSA_KVW=144`; q8 K/V bytes/cell 576 B; f16
  1024 B; cache auto-reserve accounts for the selected format (`2 * layers *
  ctx * kvw * 4` + f32 pool).
- `qsa_gpu_bench` now validates the q8 path (dequantized history injected for
  the sparse reference; new cell GPU-q8 vs CPU-f32).

## Memory / cache (default q8_0)
- ctx 16384: K/V+pool state **200 MiB** (was 340 f16 / 660 f32), cache **87
  slots** (was 83 / 76).
- ctx 32768: state **400 MiB** (was 680 / 1320), cache **82 slots** (was 75 /
  59).
- f16 mode (`INF_QWEN4_QSA_KV=f16`): 340 MiB/83 slots @16k, 680 MiB/75 @32k.

## Validation
- `qsa_gpu_bench` (q8): dense 8 tokens maxdiff **9.68e-4** vs CPU f32;
  sparse 2100-cell history **6.41e-7** (same q8-rounded history); selected
  cell sets equal; host-visible timing at n_sel 2041 **2.36 ms** (f16 2.63,
  f32 3.10).
- End-to-end greedy ids exact: 8-gen `[11751,13,561,6511,314,9338,369,11751]`;
  24-gen; **48-gen identical to host-QSA**; 30-token prompt 16-gen identical.
- Logits: q8 `17.572979 / 16.172733 / 16.088610` vs f32 GPU `17.591297 /
  16.203794 / 16.121712` → **-0.018 / -0.031 / -0.033** (0.2-0.3% of logit
  magnitude; q8 K/V rounding). f16 mode gives `17.591164 / 16.203777 /
  16.121567` (~1.3e-4). Both modes keep greedy ids exact on tested prompts;
  host fallback (`INF_QWEN4_HOST_QSA=1` / `INF_QWEN4_HOST_MOE=1`) remains
  bit-exact. q8 default is the memory/cache choice; f16 is the near-lossless
  GPU choice via env.
- Perf (48-gen, same window): q8 cache87 **33.0-33.2 ms**, prompt 291-293 ms
  vs host-QSA cache90 34.2-34.5 ms, prompt 295-297 ms. f16 cache83 was
  32.8-32.9 in the previous window (within noise; q8 is ~equal at short ctx
  and reads half the KV at long ctx).
- `cargo test --release --workspace`: engine 45 + 13 ignored, gguf 7, model 1,
  serve 6, tokenizer 2.

## Notes
- q8 validation with the >2051-token sparse path is still the unit bench; an
  end-to-end long prompt exercises dense only. Round 110 (GQA-shared
  attention) will add the long-context timing/validation.
- If a workload shows q8 quality loss, run `INF_QWEN4_QSA_KV=f16` (or host
  fallback) — no code change needed.
