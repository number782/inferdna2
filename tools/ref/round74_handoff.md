# Round 74 handoff — batched Q5_K LM head for Muse verify

Follow-up to `round73_handoff.md` (prompt-lookup speculation). Current docs:
README, M6_RESULTS §2.74-§2.78 + status, STRETCH_STATUS §7, REQUIREMENTS,
IMPLEMENTATION_PLAN, ARCHITECTURE ADR-12, ENGINE_FLOW §4b, m6_validation
rounds 72-74, tool reports `round72_{vision,spec}_probe.md`.

## What landed
- `crates/inferdna2-engine/src/muse_cpu.rs`
  - `q5k_dot_q8k_many_avx2(row, xs, out)` (m multiple of 4, 4..=16): per 176-byte
    Q5_K block decode `d/dmin/scales/qh/qs` once; scales go to per-32 vectors via
    `SHUF_K4`; Q5 high-bit planes split into `q5_0`/`q5_1`; min/bsums term is
    per token (Q8_K bsums differ); tokens in groups of 4 use four named int
    accumulators (`maddubs`+`madd`+`add`), one `hsumi` per token per block scaled
    by `xs[t].d[i]*d_row`, plus `summs` (from `-xs[t].d[i]*dmin_row * sum(min*bsum)`).
  - `q5k_dot_many(row, xs, out)`: uses the AVX2 many kernel when m%4==0 and m>=4,
    else per-token `q5k_dot_q8k`.
  - `gemm_q5k_batch(pool, m, base, xs, out, out_stride, m_pad)`: rows split
    across MusePool; per row pads refs with last token to `m_pad` (ignored),
    writes `out[t*out_stride + r]`.
  - `forward_chunk_opts(all_logits=true)`: m==1 keeps `head_from_x`; m>=2 does
    `rmsnorm` + `quantize_q8k` for each position, one `gemm_q5k_batch` call
    (pad `m.div_ceil(4)*4`), applies `logit_scale` + tanh `logit_softcap` to each
    row, pushes row clones to `verify_logits`. Prompt/prefill (`want_logits`
    last-only) unchanged.
  - Unit test `q5k_many_matches_single` (in tests): random 2-block Q5_K row,
    4 and 8 Q8_K tokens vs per-token `q5k_dot_q8k`, tolerance 2e-3 relative.
- No Session/Runner/CLI changes; no flow/capability change (head is internal to
  `verify_drafts`/`forward_chunk_opts(all_logits)`).

## Measured (GW2 loaded window; baseline p2 16-gen 9.99-10.02 s)
| run | gen 16 s | vs base | accepted |
|---|---|---|---|
| baseline | 9.99 / 10.02 | 1.0x | - |
| `--spec prompt -k4` | 4.84 / 4.92 | 2.05x | 14/14 |
| `--spec prompt -k8` | 3.73 / 3.80 | **2.65-2.69x** | 15/15 |

- Verify(k8) first step 1.72 -> **1.54 s** (`INF_SPEC_DEBUG=1`, 8 drafts ~215 ->
  ~190 ms/pos incl. head); k8 16-gen ~4.01-4.18 -> 3.73-3.80 s.
- Serve (`--spec prompt --spec-k 8`, INF_SNAP_DEBUG=1): p2 completion first wall
  14.48 s (prompt 10.82 s + gen 3.58 s, 55 prompt tok); repeated request restores
  pos55 0.8 ms, 55 cached/0 new, wall 3.71 s (gen 3.65 s), same text.
- Parity: p2 16-gen ids exact for k4/k8; p2 8-gen exact for `--spec-k 1`, `2`,
  `3` (single head, pad-to-4 head); drafted/accepted 6/6, 5/5, 7/7. Earlier
  max-new 1..24 and stop-id cases unchanged by head-only change.
- Tests: workspace pass; engine **29 passed + 1 ignored** (`microbench_iq3_batch`;
  new `q5k_many_matches_single`), gguf 7, model 1, serve 4, tokenizer 1.
- Flow unchanged: 11 fast steps + vision/dflash2 gaps.

## Remaining work / next priorities
1. **Vision** (`tools/ref/round72_vision_probe.md` §5): b13565 CPU reference
   works (47-63 s ViT for 896x896 -> 1024 embeddings of 6656; architecture,
   preprocessing, `llama-mtmd-debug` validation plan in report). Implementation:
   image decode (PNG/JPEG; none in workspace), smart_resize/LANCZOS/normalize,
   `muse_vision.rs` CPU ViT (fold patch w0+w1; 50 blocks, 37 window/13 global;
   2D RoPE pairs; LayerNorm/GELU-erf; pixel-shuffle 2x2 -> 6144; mm0/1/2 ->
   6656; weightless RMSNorm 1e-5), `<|patch|>` expansion to
   `<|image_start|>`+N`<|patch|>`+`<|image_end|>`, embedding override in
   `muse_cpu.rs` (image vectors at consecutive text positions, skip token_embd
   lookup), CLI `--mmproj`/`--image`, serve `image_url`. First collect
   `llama-mtmd-debug -p encode -n 896 --image ...` dumps for layer checks.
2. **DFlash2** (`round72_spec_probe.md`): download a Muse DFlash2 draft
   (`unsloth/Muse-Glimmer-1.5-30B-GGUF` `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`
   ~2.96 GB or Q4_K_M 1.88 GB; confirm URL/license) and implement a dedicated
   `muse_dflash2` draft runtime + Runner/Session `--spec draft` block path on top
   of `verify_drafts` (target taps layers 1,13,25,37,49; block 16; mask 201818;
   selector rank 256/top-k 16; conv 2/16; Q8_0/Q4_K_M loader; draft KV).
3. **Prompt compute**: real tiled int8 IQ3_XXS x Q8_K GEMM (llama-style 16x16
   tile, unpack weights to unsigned bytes + biased q8 once per tile, 8-token
   register groups) aiming at ~1 TFLOPS vs current 349-387 GFLOPS (prompt
   2.5-2.7x behind llama). No tiled code currently in source.
4. Optional: further Q5_K head tuning (currently groups of 4; decode repeated
   per group for m=8; m=8 single-pass maybe ~10-20 ms faster), adaptive spec-k
   tuning, snapshot/CLI tests.
5. Round-69 qwen35moe grouped MoE stays opt-in/unverified.

## Useful commands
- Build: `cargo build --release 2> tools\ref\r74_build.err`
- Tests: `cargo test --release --workspace *> tools\ref\r74_workspace_tests.txt`
- p2 spec parity/speed: `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw)`;
  `.\target\release\inferdna2.exe run 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' --prompt $p2 --raw --max-new 16 --temp 0 --token-ids --spec prompt --spec-k 8`
  (`--spec-k 4`; `INF_SPEC_DEBUG=1`; baseline without `--spec`).
- Serve spec/snapshots: `INF_SNAP_DEBUG=1 .\target\release\inferdna2.exe serve <model> --host 127.0.0.1 --port 8099 --max-tokens 16 --spec prompt --spec-k 8`;
  JSON body from `[IO.File]::ReadAllText` (PS5 `Set-Content -Encoding UTF8` BOM
  breaks JSON; `Get-Content -Raw` adds note properties -> use ReadAllText).
- q5k unit: `cargo test --release -p inferdna2-engine q5k -- --nocapture`.
- Kill test servers: `Get-Process inferdna2 -ErrorAction SilentlyContinue | Stop-Process -Force`.

## Logs (tools/ref/)
- `r74_build.err`, `r74_test_q5k.txt`, `r74_workspace_tests.txt`,
  `r74_muse_flow.txt`
- `r74_ab_r{1,2}_{base,k4,k8}.txt`, `r74_spec_debug_k8.txt`,
  `r74_k{1,2,3}.txt`, `r74_serve_spec.{out,err}`
- Prior: `r73_*`, `r72_*`, `round72_{vision,spec}_probe.md`,
  `round73_handoff.md`, `round74_handoff.md`.
