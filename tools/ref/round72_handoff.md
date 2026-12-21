# Round 72 handoff — prompt-kernel experiment + vision/DFlash2 feasibility probes

> Follow-up (round 75): vision is implemented for CLI run/chat (`muse_vision.rs`)
> and validated against b13565; **see `r75_vision_ref_facts.md` for corrected
> facts** that supersede this round's assumptions: llama.cpp uses border-clamp
> (not zero-pad) pos-embed bilinear and base layout `h*32+w`; patch conv layout
> `[oc,ic,kh,kw]` with w0+w1; smart_resize ties pick larger token count (32²→56,
> 128²→140); weightless RMSNorm eps 1e-5 is not in `projected`. DFlash2 asset is
> now downloaded (`S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`,
> `r75_dflash_asset.md`); runtime still open. See `round75_handoff.md`.

Round 72 was a research/experiment round between round 71 (snapshots, many prefill
kernel) and round 73 (Muse prompt-lookup speculation). No default behavior changed
in this round; the experimental kernel was removed after measuring.

## Prompt kernel experiment (rejected)
- Added an ignored microbench (kept):
  `cargo test --release -p inferdna2-engine microbench_iq3_batch -- --ignored --nocapture`
  with env `INF_MUSE_MICRO_M` (default 16), `INF_MUSE_MICRO_ROWS` (19968),
  `INF_MUSE_MICRO_ITERS` (100), `INF_MUSE_THREADS` (16). It times
  `gemm_iq3xxs_batch` on random IQ3_XXS rows (6656x19968) x m Q8_K vectors and
  prints ms/iter, ms/token and GFLOPS. Under GW2 CPU load:
  - many kernel: 0.687-0.762 ms/token (349-387 GFLOPS) at m=16
  - M4 (`INF_MUSE_M4=1`): 0.970-1.237 ms/token
  - tiled-lite prototype: 0.963-1.211 ms/token
- Tiled-lite design: per row/block decode each 256-weight IQ3_XXS block once into
  signed-byte weights (`sign_epi8(grid, signs)`) + per-32 scale vectors; pre-bias
  q8 activations (`q8^0x80` = q8+128); 8 named int accumulators per 8-token group;
  one `corr_i = 128*sum_s(ls_s*sum_w)` vector subtracted per block; explicit
  8-token `maddubs`/`madd`/`add`; `black_box` to stop over-unrolling.
  It passed single-vs-tiled unit checks but was slower (LLVM spills / decode +
  correction overhead) and full-model logits drifted 0.05-0.1 on p2 16-token
  chunks (ranks 3/4 swapped) from the different accumulation order. Rejected and
  removed from `muse_cpu.rs`; many remains the only default (`INF_MUSE_M4=1` for
  A/B). A stale WIP build briefly defaulted to tiled and produced 200007 repeats;
  that binary is not current.
- Next real prompt lever: a proper tiled int8 GEMM/microkernel (reuse unpacked
  weight/activation tiles across 16x16; or AVX-VNNI unavailable on Zen3) rather
  than row-side tiling; or reduce non-kernel overhead (linear/attention/head).

## Vision probe (`tools/ref/round72_vision_probe.md`, logs `tools/ref/r72_vision_*`)
- b13413 (in `tools/llama.cpp/b13413/`) cannot load the Muse 1.5 mmproj:
  `load_hparams: unknown projector type: muse-glimmer-1.5`; `--override-kv` does
  not reach `mtmd_init_from_file`, and forcing type `muse-glimmer` would be the
  1.0 graph, not 1.5.
- Official CPU build b13565 was downloaded to `tools/ref/r72_vision_llama/b13565/`.
  With `-dev none -ngl 0 --no-mmproj-offload` it works: an 896x896 red/blue/white
  test image encodes in 47-63 s and the model describes the colours/layout
  correctly (full 2nd run killed mid-slow-decode but visual reasoning text was
  complete).
- mmproj = 3.67 GiB, 810 tensors: `mm.0 [6144,4096]`, `mm.1 [4096,4096]`,
  `mm.2 [4096,6656]`; patch w0/w1 `[14,14,3,1536]` (fold into one conv);
  pos-emb `[1536,1024]` (32x32, bilinear on patch grid, no W/H swap in 1.5);
  pre/post LN eps 1e-5; 50 blocks attn q/k/v/out + ffn up/down + ln1/ln2
  (hidden 1536, 16 heads x 96, FFN 8960); 2D interleaved RoPE pairs dims 0-47
  use x+1, 48-95 use y+1, theta 10000; non-causal attention; 37 window layers
  (32x32 patch windows) / 13 global (`il==49` or `(il+1)%4==0`); LayerNorm,
  GELU-erf; pixel-shuffle 2x2 -> 6144 in `out[4*c+s]` order; adapter mm0->gelu->
  mm1->gelu->mm2 -> 6656; then weightless RMSNorm eps 1e-5 (same as text token
  embeddings). 896x896 -> 4096 ViT tokens -> 1024 image embeddings (wide 896x448
  -> 512).
- Preprocess: RGB; `smart_resize(H,W, patch_hw=28, max_tokens=1024)`; stretch
  resize with PIL LANCZOS antialias; rescale 1/255; normalize mean/std 0.5;
  patchify 14x14, temporal=2 duplicated.
- Text splicing: template emits one `<|patch|>` (200092) per image; expand to
  `<|image_start|>` (200080) + N x `<|patch|>` + `<|image_end|>` (200081);
  image vectors occupy consecutive text positions (llama uses `batch.embd`;
  apply the weightless RMSNorm to them). `<|image|>` (200090) unused.
- Not yet run: `llama-mtmd-debug -p encode -n 896 --image ...` tensor dumps
  (`after_posemb`/`encoder_out`/`projected`) for layer-by-layer validation.
- Implementation plan in report §5: image decode (PNG/JPEG; no crate in
  workspace currently), preprocessing, `muse_vision.rs` CPU ViT, embedding
  override path in `muse_cpu.rs`, CLI `--mmproj`/`--image`, serve image_url.

## DFlash2 / speculation probe (`tools/ref/round72_spec_probe.md`, logs `r72_spec_*`)
- No local Muse-compatible draft. Local `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0`
  (5 layers hidden 2560, target_layers [6,12,18,24,36]) and
  `Qwen3.5-4B-DFlash-Q8_0` (6 layers hidden 2560, target_layers [2..30]) are
  DFlash1 drafts for other targets/tokenizers, no selector/conv tensors.
- Muse target GGUF has no `target_layers`/`dflash.*` keys; taps come from the
  draft. A Muse DFlash2 drafter is published online:
  `meta-models/Muse-Glimmer-1.5-30B-assistant` (5 layers, hidden 6656, block 16,
  mask 201818, target_layer_ids [1,13,25,37,49], conv 2/16, selector rank 256 /
  top-k 16); GGUF conversions on `unsloth/Muse-Glimmer-1.5-30B-GGUF`
  (`dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` 2.96 GB, Q4_K_M 1.88 GB) and
  `AtomicChat/...`. Not downloaded.
- Blocked on runtime: dflash GGUF loader, encoder/conv/selector, non-causal
  draft block, target Q5_K head over 16 block rows, KV injection/rollback,
  Muse target hidden capture at layers [1,13,25,37,49] (MuseCpu currently keeps
  only last residual); then blocks draft -> `verify_drafts`.
- Prompt-lookup simulation on p2: 14/14 accepted at k0=4, 15/15 at k0=8; turned
  into the round-73 implementation (see `round73_handoff.md`).

## Files
- Reports: `round72_vision_probe.md`, `round72_spec_probe.md`
- Logs: `r72_vision*`, `r72_spec*`, `r72_build.err`, `r72_test_iq3.txt`,
  `r72_asm_build*.txt`, `r72_asm_build2.txt` (assembly of the old tiled kernel)
- Source changes retained for round 73: ignored microbench only; no tiled code.
