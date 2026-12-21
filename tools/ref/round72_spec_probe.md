# Round 72 spec probe — Muse-Glimmer speculative decoding (DFlash2 / prompt-lookup)

Read-only probe (no crate source/docs/handoff edits). Wrote only `tools/ref/r72_spec*`
and this file. Workspace was being edited concurrently while probing — see
"Workspace churn" at the end; line numbers are from the 22:16:35 source snapshot.

## TL;DR

1. **DFlash2 asset verdict: NOT available locally, but NOT missing from the ecosystem.**
   - Local `S:\qwen4` has **no** Muse-compatible DFlash2 draft. The only two local
     DFlash GGUFs are DFlash1 drafts for *other* targets and are structurally
     incompatible with Muse (hidden 2560 vs Muse 6656, `fc` input 12800/20480 vs
     what Muse needs, target_layers [6..36]/[2..30], different tokenizers/vocabs;
     no selector/conv tensors, so not even DFlash2).
   - A Muse-Glimmer-1.5 DFlash2 drafter **is published**:
     `meta-models/Muse-Glimmer-1.5-30B-assistant` (`DFlash2DraftModel`, BF16
     safetensors, 2,772,159,744 params, 5.54 GB) plus pre-converted GGUF sidecars
     on `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`
     2.96 GB; `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` 1.88 GB; BF16 5.56 GB;
     NVFP4 1.88 GB) and `AtomicChat/Muse-Glimmer-1.5-30B-GGUF`
     (`dflash-...-Q8_0.gguf` 2.96 GB; `dflash-...-Q4_0.gguf` 1.57 GB). The local
     target is a quant of Muse-Glimmer-1.5-30B, so the base model matches.
   - **DFlash2 is therefore blocked on inferdna2 implementation + a one-time
     download (~1.9–3.0 GB), not on the absence of an asset.** `--spec draft`
     currently loads a *dense* `Runner::Dense` draft (`Engine::new`); a `dflash`
     arch cannot be loaded that way, and inferdna2 has no DFlash encoder /
     conv / selector / block-diffusion / KV-injection runtime, nor Muse target
     layer-input capture (MuseCpu only keeps the last residual `x`).
2. **Prompt-lookup speculation is feasible now with a small, contained change**
   (MuseCpu batch verify + Runner arm + Session allow `--spec prompt`).
   On the p2 prompt (two identical sentences, 55 tokens) the target's greedy
   continuation repeats sentence 2 verbatim; exact simulation of the Session
   algorithm with the r75 baseline ids gives **14/14 drafts accepted at
   `--spec-k 4`** (3 verifies: k=4,5,5 + 2 single-token feeds) and **15/15 at
   `--spec-k 8`** (2 verifies: k=8,7 + 1 single-token feed), greedy ids identical
   to baseline. Expected decode speedup on p2 16-gen: **~2.0–2.5x with per-token
   heads; ~2.5–3x if the Q5_K head is batched** (estimate; measure after landing).
   No-ngram-match prompts take the existing single-token branch (~0 verify
   overhead). Greedy only; non-greedy automatically falls back to baseline.

## 1. DFlash2 asset + pairing

### 1.1 Muse target GGUF keys (evidence: `r72_spec_keys.txt`, `r72_spec_gguf_keys.py`)

`S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf`: 731 tensors, 42
metadata keys, arch `muse-glimmer`, 52 blocks, hidden 6656, heads 32/2 × 128,
FFN 19968, vocab 202048, SWA window 2048, pattern `[1,1,1,0]` × 13 (39 SWA +
13 full), `logit_scale=0.19611613`, `final_logit_softcapping=20`,
`embedding_length=6656`, `context_length=1048576`, `tokenizer.ggml.eot_token_id=200008`.
Tensors include `output.weight` [6656,202048] Q5_K and `token_embd.weight`
[6656,202048] IQ3_S.

**No `target_layers`, no `dflash.*`/`selector_*`/`conv_*`/`mask_token_id` keys or
tensors** (42 keys all generic tokenizer/model + muse-glimmer attn/rope/logit).
The Muse target itself has no DFlash hints; for DFlash the layer taps live in the
**draft** GGUF (`dflash.target_layers`), and the target graph only needs to expose
those layer inputs.

### 1.2 DFlash2 metadata / tensors / pairing (tandem.cpp refs)

- Keys: `dflash.block_size`, `dflash.conv_kernel_size`, `dflash.conv_group_size`,
  `dflash.selector_rank`, `dflash.selector_top_k`,
  `dflash.selector_softcap_after_correction`, `dflash.target_layers`,
  `dflash.attention.causal`, `dflash.attention.sliding_window[_pattern]`,
  `dflash.embedding_scale`, `dflash.logit_scale` / `dflash.final_logit_softcapping`
  (via `LLM_KV_*`), `tokenizer.ggml.mask_token_id`
  (`src/llama-arch.cpp:452,457-462`; `src/models/dflash.cpp:33-37,50,56`).
- DFlash2 requires conv+selector metadata and tensors
  `selector_predecessor` [rank,vocab], `selector_successor` [rank,vocab],
  `selector_hidden` [n_embd,rank], plus per-layer
  `attn_conv_base/proj`, `ffn_conv_base/proj` (`src/models/dflash2.cpp:5-51`).
  `dflash.target_layers` is **mandatory** (`dflash.cpp:56-58`); the encoder `fc`
  is [target_layers × n_target_hidden, n_draft_hidden]
  (`dflash.cpp:60,118`, `common/speculative.cpp:1049-1055`).
- Pairing: draft reads the **inputs to** target layers in `target_layers`
  (conversion maps HF `target_layer_ids` (+1), `conversion/qwen.py:986-992`,
  `conversion/muse_glimmer.py:172-174`), fuses them via `fc`+`enc.output_norm`,
  injects K/V into its own cache (`dflash.cpp:242-254,349-385`), and the DFlash2
  graph runs `[id_last, MASK*(n)]` non-causally (`common/speculative.cpp:1289-1368`),
  then walks the selector lattice over top-k candidates
  (`dflash2.cpp:120-213`; `common/speculative.cpp:1633-1793`). It shares the
  target's `tok_embd`/`output` when the draft has none (`dflash.cpp:97,127,257-278`).
  Target side in tandem: `res->t_layer_inp[il] = inpL` (`src/models/muse-glimmer.cpp:80-81`);
  tap order = layer inputs (e.g. HF `target_layer_ids=[1,13,25,37,49]` →
  `dflash.target_layers=[2,14,26,38,50]`). Muse target's own output transforms are
  `logit_scale` + tanh softcap (`muse-glimmer.cpp:171-180`); DFlash2 applies the
  draft metadata's scale/softcap only when `selector_hidden` exists
  (`dflash.cpp:568-579`).

### 1.3 Local DFlash GGUFs: incompatible with Muse (evidence: `r72_spec_keys.txt`)

| file | arch / variant | hidden | layers / block | target_layers | `fc` | tokens | verdict |
|---|---|---|---|---|---|---|---|
| `dflash-NVIDIA-Nemotron-3.5-Bolt-E4B-Q8_0.gguf` (380 MB, 58 tensors) | dflash, **DFlash1** (no selector/conv/markov) | 2560 | 5 / 8 | `[6,12,18,24,36]` | [12800,2560] = 5×2560 | gemma4, 262144 | incompatible: other target, other vocab/tokenizer, hidden/fc/tap mismatch |
| `Qwen3.5-4B-DFlash-Q8_0.gguf` (653 MB, 69 tensors) | dflash, **DFlash1** (no selector/conv/markov) | 2560 | 6 / 16 | `[2,6,10,14,18,22,26,30]` | [20480,2560] = 8×2560 | gpt2/qwen35, 248320 | incompatible: other target/tokenizer; not DFlash2 |

Muse needs hidden 6656 and 5 taps → `fc` would be [33280,6656] and draft width
6656; neither local file can be paired with Muse. (Also no `tok_embd`/`output` in
either — they are tied to their own targets.)

### 1.4 Published Muse DFlash2 drafter (web evidence)

`https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant`
(`config.json`, `README.md`): `architectures=["DFlash2DraftModel"]`, 5 layers,
hidden 6656, FFN 19968, 32/8 heads × 128, rope 500000, sliding_window 2048, all
5 layers sliding, `is_causal=false`, vocab 202048, `dflash_config`:
`block_size=16`, `mask_token_id=201818`, `target_layer_ids=[1,13,25,37,49]`
(→ `dflash.target_layers=[2,14,26,38,50]`), `conv_kernel_size=2`,
`conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`.
README: "DFlash-2 drafter (BF16)", "approximately 2.8B parameters, 5 layers";
base model `meta-models/Muse-Glimmer-1.5-30B`. No `tok_embd`/`output` in the
checkpoint (shares Muse's), hence the 2.77B param count.
Byte-heads: `dflash/target_layers` / conv / selector keys are written by
`conversion/qwen.py:940-1007`; Muse assistant is registered at
`conversion/muse_glimmer.py:136-183` (`--target-model-dir` required; adds
block_size, target_layers(+1), mask token, SWA).
GGUF sidecars: `unsloth/Muse-Glimmer-1.5-30B-GGUF` tree (`dflash/…Q8_0.gguf`
2,959,526,912 B; `dflash/dflash-…-BF16.gguf` 5,558,099,616 B; root
`dflash-…-Q4_K_M.gguf` 1,883,987,232 B; NVFP4 1,883,991,360 B);
`AtomicChat/Muse-Glimmer-1.5-30B-GGUF` (`dflash-…-Q8_0.gguf` 2.96 GB;
`dflash-…-Q4_0.gguf` 1.57 GB). Also `magnitudedev/Muse-Glimmer-1.5-30B-GGUF`
tags `dflash`. These are 1.5-30B drafts (local target is a 1.5-30B quant).

### 1.5 What DFlash2 on Muse would need (separate, larger round)

- **Asset**: download one sidecar (Q8_0 ~2.96 GB, Q4_K_M ~1.88 GB) or convert
  `meta-models/Muse-Glimmer-1.5-30B-assistant` with
  `convert_hf_to_gguf.py --target-model-dir <Muse-Glimmer-1.5-30B HF dir>`
  (needs target config/tokenizer, not just the GGUF).
- **Target capture**: MuseCpu must retain `x` at the start of layers
  `[2,14,26,38,50]` (prefill + every target forward incl. verify) and expose them;
  plus share `tok_embd` (IQ3_S) and `output` (Q5_K) with the draft, and an API to
  embed tokens / run the head on draft hidden rows. Capture is a small copy per
  tap; target compute otherwise unchanged.
- **Draft runtime**: new Muse CPU DFlash engine: Q8_0 (or QK) kernels for 5
  layers; `fc` 33280×6656; non-causal block-diffusion attention with SWA 2048;
  DFlash2 dynamic conv (kernel 2, group 16) around attn/FFN in & out; mask token
  201818; batched target-head logits for block positions; selector tensors
  `[256,202048]`×2 + `[6656,256]`, lattice packing/walk; draft KV injection per
  target position and rollback/keep-in-sync on accept; `id_last`/noise-block
  state in Session. Target `--spec draft` loop is autoregressive and would need a
  new DFlash path (draft block → verify → rollback draft KV).
- **Accuracy questions to verify once asset exists**: (a) selector logit
  transforms — assistant config has no `output_multiplier`/`final_logit_softcapping`
  so `conversion/qwen.py` writes no draft logit_scale/softcap, while Muse's head
  applies 0.196116 + softcap 20; confirm whether the selector was trained on raw
  or transformed logits (llama.cpp's DFlash2 build would use raw if keys absent);
  (b) token-embedding convention — `dflash.cpp` uses raw target `tok_embd` rows
  (no `token_embd_norm` in config), whereas Muse layer-0 input is RMSNorm'd
  embeddings; confirm the draft expects raw rows; (c) acceptance with IQ3_XXS
  target hidden states vs BF16; (d) draft `context_length` 131072 vs Muse
  1048576 (clamp/handle); (e) CPU draft cost: ~2.8B params / 2.96 GB Q8_0 per
  block + 16-row Q5_K head (≈43 GFLOP) → order 0.3–0.8 s/block unloaded; still
  likely useful vs ~7.4 s for 16 decode tokens, but much bigger than prompt-lookup.

## 2. Prompt-lookup for Muse

### 2.1 Session contract (current source)

`crates/inferdna2-serve/src/session.rs`:
- `prompt_lookup_draft(history, ngram, k)` (350-381): finds latest earlier
  occurrence of last `ngram` tokens in `history` (prompt + emitted tokens) and
  copies up to `k` following tokens. O(history×ngram), microseconds.
- `spec_active` (751-760): `Prompt => greedy_sampling` only (`SamplingParams::is_greedy`:
  temp<=0, top_k=0, top_p>=1, min_p<=0, penalties neutral).
- Draft selection (1042-1050): `drafts = prompt_lookup_draft(&history, ngram, k_eff)`.
  If empty → normal single-token step (1089-1123), no overhead.
- Verify (1125-1135): `lds = runner.verify_drafts(&drafts)`; `base = kv_tokens.len()`
  (= runner.pos; equals history len while continuing). Contract
  (`runner.rs:136-152`): append all drafts in one target pass, return target
  logits **after each draft** (`lds.len()==k`, `lds[i]` predicts token i+1).
  Caller rolls back via `set_pos`.
- Greedy accept (1139-1150): for i: `pred = argmax(if i==0 {&logits} else {&lds[i-1]})`;
  mismatch at i → `r=i`, `next=pred`; all match → `r=k`, `next=argmax(&lds[k-1])`.
  Then emit `drafts[..r]` + `next` (1216-1257), adapt `spec_k_cur` (grow to 8 on
  full accept, shrink to max(1,r) on reject; 1181-1194), statistics
  `spec_drafted/spec_accepted` (1214-1215).
- Rollback (1258-1269): `keep_drafts = emitted.min(r)`; `new_pos = base+keep`;
  `runner.set_pos(new_pos)`; `kv_tokens.truncate(base)` + extend `drafts[..keep]`.
  Continuing: `runner.decode_token(next)` (1279-1282), push `next` to `kv_tokens`.
- Non-greedy Prompt: `spec_active=false` → baseline loop (966-997); no verify.
- Muse currently rejected at 436-441 (`is_muse && spec_mode != Off`) and again at
  606-608 (message wrongly says qwen35 CPU backend). `--spec auto` with no
  `--draft` maps to `Prompt` (547-553); with `--draft` it maps to `Draft`.

### 2.2 What `MuseCpu::verify_drafts` must do

`MuseCpu::forward_chunk` (`muse_cpu.rs:2007-2189`) already processes an arbitrary
contiguous chunk `m` with one weight pass and computes only the last position's
head (`head_from_x`, 1982-2003). Minimal extension:

```
fn forward_chunk(&mut self, tokens, want_logits: bool, all_logits: bool,
                 out: &mut Vec<Vec<f32>>) -> Result<(), String>
```
- after the 52-layer loop, if `all_logits`: for `t in 0..m` copy `x[t*h..(t+1)*h]`
  into `self.x`, call `head_from_x`, push `self.last_logits.clone()`; else existing
  last-row behavior. `out` unused for prefill (pass `&mut Vec::new()`); update the
  single call site `prefill_segment` (1850).
- `pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String>`:
  empty → `Ok(vec![])`; `> SPEC_MAX_DRAFTS` (8, `lib.rs:52`) → error; reject token
  ids ≥ vocab or `pos+len > max_ctx` (or session clamps); call
  `forward_chunk(drafts, false, true, &mut lds)`; return `lds` (pos advances by
  `drafts.len()`; caller rolls back). `forward_chunk` already validates ctx/vocab
  and increments `self.pos`.
- **Rollback is already safe with `set_pos`** (`muse_cpu.rs:1805-1809`): Muse has
  no recurrent/conv state; KV is append-only f32 `[layer][kv][ctx][128]`;
  `attention` reads only `[start..=pos]`. Rejected draft KV beyond `new_pos` is
  never read (attention max index = current pos) and is overwritten by the next
  forward. No snapshot restore is needed in verify. Snapshots (`snapshot_state`,
  1892-1920) copy only `[0..pos]`, so stale tail is excluded automatically.
- Head cost: r74 profile `head=30–68 ms` (r74_muse_high.err), probe 35–40 ms vs
  decode 595–782 ms on the loaded machine; ~8% of a decode step. Unbatched verify
  pays `k×` head (~280 ms for k=8). Optional phase-2: `q5k_dot_q8k_many` +
  `head_from_rows` (reuse the Q5_K 0.924 GB weight across rows) → expected
  ~60–90 ms for k=8.

### 2.3 SWA / causality correctness for batched verify

`forward_chunk` writes KV for all `m` positions first, then for each token
`t` calls `attention(..., pos=start+t, swa, window=2048)` (`muse_cpu.rs:1533-1575`;
chunk loops ~2070-2115). `attention`: `start = (pos+1).saturating_sub(window)` for
SWA (0 for full), `n = pos+1-start`; it only reads K/V `[start..=pos]`, so
positions after `t` in the same chunk are never attended → **causal verify is
correct without masking changes**; SWA window slides per token in the chunk
(`start+t`), and KV written earlier in the chunk for positions ≤ `start+t` is
valid. SWA layers apply NORM RoPE at absolute `start+t`; full layers are NoPE
(`layer.swa` gate, ~2090-2105). 3:1 pattern `[1,1,1,0]×13` is honoured. Note:
DFlash block-diffusion is **non-causal** (`dflash.attention.causal=false`), so
this path can only be reused for target verify, not for the DFlash draft graph.

### 2.4 p2 simulation (exact acceptance; `r72_spec_sim.py` / `r72_spec_sim.txt`)

Prompt tokens (55, from `inferdna2 tok`): `[200000,954,7202,…,65741,26]` ×2
sentences; baseline 16 greedy ids = the first 16 tokens of sentence 2
(`[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`,
r75 + `INF_MUSE_MANY=1` probe). Simulating `prompt_lookup_draft` + adaptive k:

| flags | verifies | accepted | single feed | result |
|---|---|---|---|---|
| ngram 3, k0=4 | k=4,5,5 | 14/14 (100%) | 2 | ids == baseline |
| ngram 4/5, k0=4 | k=4,5,5 | 14/14 | 2 | ids == baseline |
| ngram 3, k0=8 | k=8,7 | 15/15 (100%) | 1 | ids == baseline |

Drafts: step1 `[589,7202,27756,92637]`; step2 `[1278,290,37463,10877,2467]`;
step3 `[9943,9240,29756,11324,290]` (step 1 of k0=8: 8 tokens; step 2: 7).
No-repeat control (6-token history): lookup returns `[]` for ngram 3/2.

### 2.5 Expected speedup vs overhead (r75 numbers; estimate)

r75: p2 prompt 7269.7 ms / 55 tok; short 6-tok prompt 1383.5 ms; baseline 16-gen
7362.8 ms (460.2 ms/token reported; 15 decode forwards ≈ 491 ms each).
A chunk's per-token cost (after warmup) ≈ 120–150 ms (p2 prefill 132 ms/tok at
most; short prompt inflated by ~0.9 s first-touch/warmup). With unbatched heads
(35–45 ms), verify(k) ≈ k×(155–195 ms).

- k0=4 (3 verifies + 2 feeds): ≈ 2.7–3.2 s vs 7.36 s → **2.3–2.8x**.
- k0=8 (2 verifies + 1 feed): ≈ 2.8–3.4 s → **2.2–2.6x**.
- Batched Q5_K head (head/k ≈ 8–11 ms): ≈ 2.3–2.9 s → **2.5–3.2x**.
- Conservative (if verify body is 200 ms/token): still ~1.7–1.9x at k=8.
- No-match prompt: drafts empty → same as baseline. False match (r=0 at k=4):
  verify4+feed ≈ 1.1–1.3 s for 1 token vs 2 baseline steps ≈ 0.95 s → ~15–35%
  slower for that step; adaptive k drops to 1. Opt-in default off; for repeated
  text use `--spec-k 8` (k0=4 is the safer default for unknown prompts).
- Greedy exactness risk: with the default many kernel, batched (m=8) vs sequential
  `forward_one` top-5 logits were **identical to 6 decimals**
  (`r72_spec_logit_parity.txt`, `INF_MUSE_MANY=1`). The experimental tiled kernel
  (`INF_MUSE_TILED=1`) differed by 0.05–0.1 and swapped ranks 3/4 (top-1 same)
  (`r72_spec_logit_parity2.txt`) → keep verify on the many kernel (current default
  after the concurrent edit) and add an argmax parity test.
- Probe-window timings are contaminated (machine load 71%, GW2 + Chrome; other
  agent rebuilding; p2 prompt 11.7–19.0 s vs r75 7.27 s); use r75 for ratios and
  re-measure after landing.

## 3. Minimal implementation plan

### Phase 1 — prompt-lookup on Muse (recommended now; ~150 LOC + tests)

1. `crates/inferdna2-engine/src/muse_cpu.rs`
   - Extend `forward_chunk` as in §2.2 (or add `forward_chunk_logits`); update
     `prefill_segment` call site; keep `forward_one` unchanged.
   - Add `pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String>`
     (validations, `forward_chunk(drafts, false, true, &mut lds)`).
   - Ensure verify uses the round-71 many kernel path (default `mode=1`); do not
     use `INF_MUSE_TILED` for verify until parity is proven.
   - Unit tests: (a) pure `head_from_rows` vs per-row `head_from_x` parity on a
     synthetic Q5_K row / small buffer if extractable; (b) optionally a
     `#[ignore]` real-model oracle test (needs the 11 GB GGUF) or keep the oracle
     as a CLI script. Existing kernel tests run via
     `cargo test --release -p inferdna2-engine muse_cpu`.
2. `crates/inferdna2-engine/src/runner.rs`
   - `verify_drafts`: `Runner::MuseCpu(e) => e.verify_drafts(drafts)` (139-152);
     update the stale "not supported" text. `set_pos` (227-236) and snapshot arms
     already exist. No `supports_state_snapshot` change.
3. `crates/inferdna2-serve/src/session.rs`
   - Open validation (436-441): for `is_muse` allow `Off`, `Prompt`, and
     `Auto` with `draft_model.is_none()`; reject `Draft`, `Auto`+`--draft`, `Mtp`
     with: `muse-glimmer: only --spec prompt (prompt-lookup, greedy) is supported; DFlash2 draft speculation is not implemented`.
   - 606-608: restrict the CPU-backend rejection to `Runner::Qwen35Cpu` only
     (Muse Prompt is now legal); keep a defensive check for Muse non-Prompt.
   - Spec loop: clamp `k_eff` to `self.ctx.saturating_sub(kv_tokens.len() as u32)`
     so verify never requests tokens past `max_ctx` (when 0, fall to the
     single-token path and let `decode_token` error like baseline). Optional
     `debug_assert_eq!(self.runner.pos() as usize, kv_tokens.len())` before
     `verify_drafts`.
   - **End-snapshot logits edge case** (1309-1331): in the spec path, when the
     loop breaks after rollback without `decode_token(next)` and
     `keep_drafts < k`, `runner.logits()` is the last verify row (after a
     rejected/unemitted draft), not logits at `runner.pos()`. Track
     `logits_valid: bool` (true after prefill/baseline; false right after
     `verify_drafts`; set true if `keep==k` after rollback; true after
     `decode_token(next)`), and store `logits: if logits_valid { runner.logits() } else { Vec::new() }`.
     Empty logits are already handled (session 807-809 skips an exact-length
     restore). For p2 max_new=16, keep==k so this does not fire; it matters for
     stop-token-in-drafts or rejection aligned with max_new.
   - Greedy-only/non-greedy fallback already works; no change to the baseline
     loop. `[spec]` stats and `INF_SPEC_DEBUG=1` already print drafted/accepted
     and per-step base/drafts/lds_argmax/r/next/draft_ms/verify_ms.
4. `crates/inferdna2-engine/src/capabilities.rs` + docs/help
   - Muse cards 127/129: `engine.forward` note "prompt-lookup (`--spec prompt`,
     greedy) supported; DFlash2 draft head + vision still missing"; add a Muse
     `schedule.spec` Fast card for prompt-lookup, keep `dflash2` missing for
     flow (496, 517). Update `--help` `--spec` text (main.rs ~100) and
     README/M6/ENGINE_FLOW/ARCHITECTURE later with measured numbers.
5. Verification / oracle (commands; expected)
   - Build: `cargo build --release 2> tools\ref\r72_spec_build.err` (or r75-style).
   - Baseline p2 ids:
     `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw); .\target\release\inferdna2.exe run 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' --prompt $p2 --raw --max-new 16 --temp 0 --token-ids`
     → `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,29756,11324,290]`.
   - Spec: same + `--spec prompt --spec-ngram 3 --spec-k 4` (and `--spec-k 8`)
     → **identical ids**; expect `[spec] drafted 14 tokens, accepted 14 (100.0%)`
     (k=4) or `15/15` (k=8); `INF_SPEC_DEBUG=1` shows k=4,5,5 (or 8,7).
   - Short 6-token prompt `The capital of France is` (8-gen ids
     `[13796,26,589,7963,323,26049,373,30827]`): `--spec prompt` → spec_drafted=0,
     ids identical (no-match path).
   - Non-greedy: `--temp 0.7 --seed 1` with/without `--spec prompt` → identical
     ids (fallback); `--spec draft` / `--spec auto --draft x` / `--spec mtp` →
     clear error for Muse; `--spec auto` → Prompt.
   - Edge cases to exercise: p2 `--max-new 1,2,3,4,5,6,7,11,16,24`; stop token in
     a draft via `--stop-id` (e.g. stop on a token present in the repeated text,
     or p2 with `--max-new` near ctx); `--ctx 64` with a 55-token prompt so verify
     clamps (and errors like baseline at ctx); turn on `INF_SNAP_DEBUG=1` and
     repeat the same request to confirm end/prefill snapshot reuse after spec
     still restores with correct logits and `cached/new` counts; compare
     `INF_MUSE_TILED` unset vs `1` to ensure verify uses exact many path.
   - Speed: interleaved 3× baseline vs `--spec prompt --spec-k 4` and `--spec-k 8`
     on p2 `--max-new 16`; report decode_ms/t/s and spec acceptance; also `bench
     --spec prompt` on p2. Expect ~2.0–2.7x decode (p2 16-gen), no meaningful
     prompt-phase change.
6. Risks/edge cases checklist
   - Concurrent tiled kernel: `INF_MUSE_TILED=1` is opt-in in 22:16 source;
     verify(8) would exercise it if enabled — keep verify on many/default and
     re-run the argmax parity test on the final binary.
   - Batched-verify argmax vs baseline: oracle covers p2/short; if a rare tie flip
     appears, either force verify to the exact many kernel (already the default)
     or document; do not silently change `next`.
   - `verify_drafts` returning fewer than `drafts.len()` rows must be impossible;
     empty drafts handled before call.
   - SWA window `2048` + `ctx` boundary: `start=(pos+1)-2048`; `ctx` clamp above.
   - `set_pos` silently ignores `pos > max_ctx`; keep `new_pos <= max_ctx`.
   - Snapshot tail: rejected KV beyond `pos` never restored/copied; end snapshot
     logits validity as above.
   - `history` includes emitted tokens; `kv_tokens` includes fed tokens; they match
     while continuing; stop tokens are not pushed to either; do not draft from
     `kv_tokens` (use `history`).
   - Non-greedy serve requests (default temp 0.7) silently use baseline; that is
     intended and should be documented.
   - Prompt-lookup is opt-in default off; false matches can cost ~15–35% on a
     step; `--spec-k 4` default and ngram 3, worst-case k=1 verify+feed vs 2
     baseline steps is the overhead bound. `--spec-k 8` good for repeated text.

### Phase 2 (optional, if Phase 1 lands and head cost matters)

- Add `q5k_dot_q8k_many` + `head_from_rows` in `muse_cpu.rs` (reuse each Q5_K
  block across all rows; same pattern as `iq3xxs_dot_q8k_many`), use in
  `verify_drafts` when `k>=2`; parity test top-5 vs per-row `head_from_x`;
  expected verify(8) head 0.28 s → ~0.07 s, ~10–15% end-to-end on p2.

### Phase 3 — DFlash2 on Muse (separate round; blocked on asset + runtime)

- Download `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (or Q4_K_M); or
  convert `meta-models/Muse-Glimmer-1.5-30B-assistant` with `--target-model-dir`
  (needs HF target config/tokenizer).
- `MuseCpu`: capture layer inputs `[2,14,26,38,50]` (start of layer loop; buffer
  `[tap][m][6656]`), expose token embeddings / head for draft; no change for
  prompt-lookup.
- New `muse_dflash2` module/engine: draft GGUF loader (arch `dflash`); Q8_0 (and
  target IQ3_S/Q5_K) kernels; `fc` + encoder; 5-layer non-causal SWA attention;
  conv(base/proj) around attn/FFN; target head over 16 block rows; selector
  top-k/lattice walk; draft KV injection and sync/rollback; mask token 201818.
- `Runner`: new `Dflash2` variant / `draft_block` API; `Session`: `--spec draft`
  for Muse only when draft arch==dflash and taps/hidden/vocab match target; new
  block draft→verify loop (reuse Phase-1 `verify_drafts`); greedy first;
  optional rejection sampling later. Add capability/flow/docs and an
  ids-equal-baseline + acceptance/speed benchmark on p2 and a non-repetitive
  prompt. Open questions in §1.5 (logit transforms, embedding norm, acceptance
  under IQ3_XXS, draft ctx 131072).

## Evidence / commands / log files

- `r72_spec_keys.txt` (`r72_spec_gguf_keys.py`): selected metadata + key tensors +
  DFlash markers for Muse target and both local DFlash GGUFs.
- `r72_spec_dflash_bolt_gguf.{txt,err}`, `r72_spec_qwen35dflash_gguf.{txt,err}`:
  `inferdna2 gguf <file>` dumps (UTF-16; use `Encoding.Unicode`).
- `r72_spec_tok.txt`: p2 tokenization (`inferdna2 tok`) = 57 tokens incl. BOS and
  CLI "--raw"; actual prompt 55 = `[200000,954,…,65741,26]`.
- `r72_spec_sim.py`, `r72_spec_sim.txt`: Session loop simulation for p2.
- `r72_spec_bench_prefill.txt`, `r72_spec_bench_prefill2.txt`,
  `r72_spec_bench_clean.txt`, `r72_spec_bench_many.txt`,
  `r72_spec_bench_runs.txt`: probe-window timings (machine heavily loaded;
  includes a broken WIP-tiled run: default 22:08 exe generated 200007×16 on p2,
  while `INF_MUSE_MANY=1` gave baseline ids; fixed/opted-in by 22:16 source).
- `r72_spec_logit_parity.txt`: 8-token chunk `INF_MUSE_MANY=1` vs sequential
  `INF_MUSE_BATCH=1` — top-5 identical.
- `r72_spec_logit_parity2.txt`: 22:15 exe default tiled (m=8) vs sequential —
  top-1 same, logits differ 0.05–0.1; `INF_MUSE_TILED` now opt-in.
- `r72_spec_inferdna2_snapshot.exe` (sha256 `8128A493…B130`, 22:08:09): frozen
  binary for the clean-many benchmark; current exe is newer.
- Web evidence (fetched 2026-12-21): HF API model/tree endpoints and
  `/raw/main/config.json` + `README.md` for
  `meta-models/Muse-Glimmer-1.5-30B-assistant`; tree for
  `unsloth/Muse-Glimmer-1.5-30B-GGUF`, `AtomicChat/Muse-Glimmer-1.5-30B-GGUF`.

## Workspace churn warning

`muse_cpu.rs` was edited by another agent during this probe (85031 B at start →
95392 B 22:06 → 96580 B 22:16; additions: `iq3xxs_row_tiled`/`INF_MUSE_TILED`,
`INF_MUSE_MANY`, microbench; default kernel switched from WIP-tiled back to
many at 22:16). `target/release/inferdna2.exe` was rebuilt 22:08 and 22:15.
Line numbers above are from the 22:16:35 source; re-check before editing.
`runner.rs`/`session.rs` were unchanged at that time (19:10/19:13).
