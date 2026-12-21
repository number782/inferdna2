# Round 76 handoff — Muse vision complete (serve `image_url`, non-square parity, date line)

Follow-up to `round75_handoff.md`. Docs updated: README, M6 §2.80 + status/log,
STRETCH_STATUS §7, REQUIREMENTS, IMPLEMENTATION_PLAN, ARCHITECTURE ADR-13,
ENGINE_FLOW §4b, m6_validation, `r75_vision_ref_facts.md` (correction note).
**Flow now: 12 fast + dflash2 missing — DFlash2 runtime is the only `flow` gap.**

## What landed
- **Tokenizer `strftime_now`** (`crates/inferdna2-tokenizer/src/lib.rs`):
  minimal strftime (`%Y %m %d %H %M %S %y %%`, unknown passed through); Windows
  `GetLocalTime` local civil time, Unix UTC fallback. Muse template emits
  `Current date: 2026-12-21.`; `tok --chat Hello` 142 -> 153 tokens; test
  `strftime_now_formats_local_date`. 896x448 prompt is now 681 tokens =
  169 base + 512 image, matching reference base.
- **Engine shared helpers** (`muse_vision.rs`, re-exported from lib):
  `decode_image_bytes(bytes)` (PNG/JPEG -> RGB8+WxH) and
  `expand_image_placeholders(tokens, &[VisionEmbeddings])` (moved from CLI;
  returns ids + absolute `(start_row, rows)` ranges); constants
  `IMAGE_START_TOKEN` 200080, `IMAGE_END_TOKEN` 200081, `IMAGE_PATCH_TOKEN`
  200092. New fast engine tests: `expand_image_placeholders_positions_and_errors`,
  extra `smart_resize` llama-table cases (1024x768→1008x756, 300x200→308x196,
  640x480→644x476, 200x100→224x112, 1500x500→1512x504, 1000x1000→896x896).
- **Serve vision** (`crates/inferdna2-serve/src/server.rs`, `base64 = "0.22"`):
  - `ServerOpts { mmproj: Option<String>, image_max_tokens: usize }`; CLI
    `serve --mmproj <gguf> --image-max-tokens <n>`; startup opens one shared
    `Arc<MuseVision>` (Muse arch only) and logs `[serve] vision mmproj ...`.
  - `Job` carries `image_ranges`; worker calls `set_image_embeddings` before
    `generate` (empty for text jobs).
  - `/v1/chat/completions` content parts: `text`/`input_text` concatenated;
    `image_url`/`input_image`/`image` reads `image_url.url` / `image_url` /
    `url` / `image`; image parts only in `user` messages. Image URL forms:
    `data:image/...;base64,...`, `file://`, plain local path; HTTP(S) → 400
    `image_url must be a data: base64 URL, file:// URL, or local path (HTTP
    fetch not supported)`.
  - Per-server URL-hash cache (`Arc<Mutex<HashMap<(len,hash), Arc<VisionEmbeddings>>>>`,
    8 entries; clears on overflow). Multi-turn histories resend full messages;
    images decoded in message order, template renders each message's images
    before its text (same as CLI/chat).
  - Errors: no `--mmproj` → 400 `image input requires serve --mmproj ...`;
    malformed/bad base64/missing file → 400 with message index; placeholder
    mismatch → 400. SSE/non-SSE and `/v1/completions` paths unchanged.
  - Tests: `image_url_bytes_data_and_paths`, `image_url_missing_file_errors`
    (serve tests now 6).
- **CLI help** documents serve `--mmproj`/`--image-max-tokens`; `files`/`run`/
  `chat` flags unchanged from round 75.
- **Capabilities**: `multimodal.vision` Partial -> **Fast** (run/chat + serve;
  notes list limits); `engine.forward` note updated; `flow` shows 12 fast +
  dflash2 missing (`r76_muse_flow.txt`).

## Evidence / measurements
- **896x448 non-square** (`tools/ref/r72_vision_test_wide.png`, prompt "What
  are the main colors in this image? Reply in one short sentence."):
  - b13565: `tools/ref/r75_vision_ref_r76_wide_llama.*`; encode **21,890 ms**,
    wall 72.7 s; output `\n to=self<|message|>We need to answer:\n\n`.
  - ours (`r76_wide_ours.txt`): vision **22.9 s** (896x448 -> 32x64 patch grid
    -> 512 emb); prompt 681 tok; prefill 145.8 s (4.7 t/s GW2-loaded); gen 8
    **5.06 s**; ids `[328,19669,200023,2991,1657,328,3168,38]`; output
    ` to=self<|message|>We need to answer:` — **exact** 8-gen parity; wall
    175.9 s (text prefill slower than llama; vision encode equal).
- **Reference correction**: non-square `n_out = (W/28)*(H/28)` = merged cells:
  896x448 -> **512** (not 128; r75 table `nout` column divided the merged grid
  twice; 64x64 -> 9, 896² -> 1024). Added correction note to
  `r75_vision_ref_facts.md`; 512 confirmed by 681-token prompt and exact output.
- **Serve 64x64** (`r76_serve_vision.py`, `r76_serve_vision_out.txt`,
  `r76_serve.err`; port 8097):
  | request | wall | prompt | cached | gen | output |
  |---|---|---|---|---|---|
  | first (image+text) | 41.0 s (vision 4.0 s) | 170 | 0 | 8 | ` to=self<|message|>Describe this image in one` |
  | identical repeat | **4.8 s** | 170 | 170 | 8 | same (image cache hit + KV snapshot) |
  | follow-up (assistant + question) | 11.4 s | 197 | 170 | 8 | ` to=self<|message|>We need to parse conversation` |
  | `http://` image URL | 0.0 s | - | - | - | 400 HTTP-fetch error |
  | plain text | 6.1 s | 155 | 128 | 2 | ` to=self` |
  `serve` without `--mmproj`, image request → 400 with clear message.
- **Tests**: workspace pass — engine **33** + 2 ignored (`microbench_iq3_batch`,
  `vision_encode_synthetic_reference`), gguf 7, model 1, serve **6**,
  tokenizer **2** (`r76_workspace_tests.txt`); flow `r76_muse_flow.txt`.

## Limits / notes
- Vision is complete for llama-parity scope; known deltas: HF zero-pad vs
  llama border-clamp position embedding (llama chosen), Lanczos vs Pillow
  exactness on arbitrary non-896 sizes unverified (896²/896x448 byte/caption
  validated; 64² smoke), image parts render before message text within a
  message, HTTP image fetch intentionally unsupported (data:/file:/path only),
  no crop/pad, 1024 text positions per 896² image (512 for 896x448) + ~37-48 s
  vision encode (22.9 s wide).
- Text prefill for image prompts is the slow part: 896² prompt 1193 tok ~322 s
  under GW2 (1182 before date) vs llama much faster; wide 681 tok 145.8 s.
  Vision encode ~equal to llama; prompt GEMM remains 2.5-2.7× gap.
- `r76_build.err` contains warnings only (build exit 0).

## Next (Round 77+): DFlash2 runtime
Asset is local: `S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (1.755 GiB,
sha256 verified); report `r75_dflash_asset.md`; upstream reference sources
`r75_dflash_llama_{dflash,dflash2,speculative}.cpp`, `r75_vision_ref_facts.md`.
**New useful route discovered**: the downloaded b13565 `llama-server.exe`
supports `--spec-type draft-dflash2` and `--spec-draft-model, -md <draft.gguf>`
(also `--spec-draft-n-max` etc.) — run a reference `llama-server` with Muse
text model + `-md dflash-Muse...Q4_K_M.gguf --spec-type draft-dflash2` on a
short/p2 prompt to get reference accepted-token counts, speedup, and exact
greedy ids before/while implementing. (Text-only `/v1/completions`; no mmproj.)
Implementation sketch:
1. `muse_dflash.rs` / loader: arch `dflash` GGUF (81 tensors; Q4_K weights
   for 5 blocks, fc, selector_hidden; BF16 selector predecessor/successor
   [256,202048] + conv proj [6656,1664], F32 norms/conv base); pair with target
   Muse model (token_embd IQ3_S, output Q5_K).
2. Target tap capture in `MuseCpu::forward`: residuals at top of target layers
   2,14,26,38,50 (inputs to 0-based layers; equivalent outputs of layers
   1,13,25,37,49) — layer-major prefill/decode and `verify_drafts` must expose
   them.
3. Draft encoder: concat 5 taps (5×6656=33280) -> fc -> RMSNorm
   (`enc.output_norm`) -> per draft layer K/V = wk/wv @ enc + conv; NeoX RoPE
   at target pos; draft KV (all SWA 2048; ring).
4. Draft block: input `[anchor token embd (raw target token_embd row), MASK
   (201818) × n_draft]` (n_draft <= 15; block 16); per layer LN -> q/k/v +
   biases -> q/k norm -> NeoX RoPE pos (block positions + abs offset) ->
   non-causal SWA attention -> conv around attention (`out[t] = Σ_tap
   weight[t,tap]·x[t-tap]`, weight=base+proj(h), 2 taps, groups of 16, side
   0/1) -> FFN gate/up/down + GELU? (check dflash2.cpp) + conv -> residual;
   final output_norm -> shared target Q5_K head raw logits (no logit_scale/
   softcap!).
5. Selector: predecessor/successor 256-dim maps, hidden projection, lattice
   row `[16 cand ids | 16×16 scores | pad]`; U_t raw target logits; walk from
   anchor; greedy candidate; pick draft tokens through the block.
6. Session: `--spec draft` for Muse (currently rejected), `--draft` arch
   `dflash`, block -1 ~ 15 drafts/target step (grow `SPEC_MAX_DRAFTS` from 8 or
   clamp to 8 initially), verify with target `verify_drafts` (greedy exact),
   rollback/KV semantics; measure accept rate + tokens/s vs baseline and vs
   `--spec prompt`.
7. Also still open: real tiled int8 IQ3_XXS×Q8_K prompt GEMM (~1 TFLOPS
   target), snapshot/robustness tests, Vulkan Muse path.

## Useful commands
- Build: `cargo build --release 2> tools\ref\r76_build.err`
- Tests: `cargo test --release --workspace *> tools\ref\r76_workspace_tests.txt`
- Flow: `.\target\release\inferdna2.exe flow S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`
- Serve vision: `serve <model> --mmproj S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf --port 8097 --max-tokens 8 --quiet`
  then `python tools\ref\r76_serve_vision.py` (port 8097; edit URL for other port).
- Wide CLI: `run <model> --prompt "..." --image tools\ref\r72_vision_test_wide.png --mmproj ... --max-new 8 --temp 0 --token-ids --ctx 2048`
- Date check: `.\target\release\inferdna2.exe tok <model> --chat Hello`
- Reference wide: wrapper `r75_vision_run.py r76_wide_llama 400 -- tools\ref\r72_vision_llama\b13565\llama-mtmd-cli.exe ... --image tools\ref\r72_vision_test_wide.png ... -n 8 ...`
- b13565 DFlash2 reference (next): `tools\ref\r72_vision_llama\b13565\llama-server.exe -m <Muse model> -md S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf --spec-type draft-dflash2 --spec-draft-n-max 15 -t 16 -dev none -ngl 0 --port 8099 ...` then `/v1/completions`; check GPU flags/`--no-mmap`/`--jinja` as needed.
- Kill own processes: `Get-Process inferdna2,llama-server -ErrorAction SilentlyContinue | Stop-Process -Force` (verify first).

## Logs / artifacts (new this round)
`r76_build.err`, `r76_workspace_tests.txt`, `r76_muse_flow.txt`,
`r76_serve.out/.err`, `r76_serve_vision.py`, `r76_serve_vision_out.txt`,
`r76_wide_ours.txt`, `r76_wide_llama_wrap.txt`,
`r75_vision_ref_r76_wide_llama.{out,err,status}.txt`, `round76_handoff.md`;
plus prior `r75_*` / `round75_handoff.md`, `r75_dflash_asset.md`.
