# Round 112 — femto-mini-1.0_26B (inkling2_loop) phase-1 bring-up

Status: **complete for phase 1** (loader + config + tokenizer + prism + validated
CPU reference + CLI wiring). No commit made (lead reviews/commits).
Owner: femto-builder. Spec/oracle: femto-oracle (`tools/ref/femto_oracle.md`,
`tools/ref/femto_upstream/*`).

## Result in one line

`S:\qwen4\femto-mini-1.0_26B.gguf` loads in inferdna2 (`gguf`, `tok`, `flow`),
the tokenizer matches the oracle ids, and the new `FemtoCpu` reference forward
reproduces the patched-llama.cpp oracle: **greedy ids exact on both prompts**
(prompt1 8/8, "Hello" 16/16 incl. tight-margin tokens), **full first-step
logits r = 0.999970, mean |diff| 0.0276, max |diff| 0.169, top-20 overlap 20/20,
argmax match** (f32 vs oracle q8_0-quantized expert activations).

## Commands and results

Model: `S:\qwen4\femto-mini-1.0_26B.gguf` (6,189,035,712 B). Binary:
`target\release\inferdna2.exe`. Oracle: `tools/ref/femto_upstream/oracle_*`
(patched llama.cpp master 70138320).

### 1. Loader

```
inferdna2 gguf S:\qwen4\femto-mini-1.0_26B.gguf
```
exit 0; 704 tensors, 69 metadata keys, architecture `inkling2_loop`, type
histogram `BF16:32 F32:478 PTQ1_0:48 Q3_K:146` (after `--verbose`/tensor
section; the header/metadata sections render without error). PTQ1_0 block
layout `(128, 28)` + `dequant_ptq1_0` in `inf-gguf`.

### 2. Tokenizer

```
inferdna2 tok <model> "The capital of France is"
tokens (5): [371, 151451, 149879, 151194, 149884]
inferdna2 tok <model> "Hello, world!"
tokens (4): [32269, 11, 150770, 0]
inferdna2 tok <model> "<|message_user|><|content_text|>Hello<|end_message|>"
tokens (4): [200000, 200004, 32269, 200010]
inferdna2 tok <model> "The quick brown fox jumps over the lazy dog."
tokens (12): [371, 157021, 161319, 220, 32329, 160581, 82, 150053, 149876, 161703, 153350, 13]
inferdna2 tok <model> "200058 1234567890 3.14159"
tokens (12): [68058, 101750, 220, 70904, 81554, 91927, 15, 220, 18, 13, 73388, 69022]
```
All match `oracle_tokenizer.txt` exactly (plus "The capital of France is
Paris.", control tokens, "<|message_model|>Hello<|end_message|>", spaces,
newlines). `add_bos=false`, no BOS; `ignore_merges` active.

Chat template (`tok <model> "What is the capital of France?" --chat`):
```
tokens (22): [200002, 200004, 34182, 279, 154554, 150628, 25, 220, 15, 13, 24, 200010,
              200000, 200004, 1775, 149884, 149876, 151451, 149879, 151194, 30, 200010]
```
matches `oracle_chat.txt` PROMPT_IDS exactly; decode round-trips; effort 0.9
block emitted before the first non-system message.

### 3. Greedy generation (CPU reference)

```
inferdna2 run <model> --raw --prompt "The capital of France is" --max-new 8 --token-ids
```
Output text: ` Paris.\n\nThe capital of France is` (displayed as
`The capital of France is Paris.` then blank line then `The capital of France is`).
Generated ids:
```
[152717, 13, 68014, 371, 151451, 149879, 151194, 149884]
```
Oracle `GEN_IDS` = `[152717,13,68014,371,151451,149879,151194,149884]` — **8/8 exact**.
(5 prompt tokens + 8 generated; ~48 s warm on 16 threads, ~4 s/token while
other jobs ran; a cold first prefill read the 5.76 GiB file and took ~125 s.)

```
inferdna2 run <model> --raw --prompt "Hello" --max-new 16 --token-ids
```
Output: `, I am trying to create a 3D model of a 3D`
Generated ids:
```
[11, 149904, 150087, 153221, 149882, 150643, 149878, 220, 18, 35, 150212, 149879,
 149878, 220, 18, 35]
```
Oracle greedy 16 = same **16/16 exact** (including the tight-margin gen2
150087 and gen14 150212; oracle itself notes ~0.06 margins can flip with a
different numeric reference, so this is good but not a guarantee for all
prompts). ~88 s total.

```
inferdna2 run <model> --prompt "What is the capital of France?" --max-new 2 --token-ids
```
(chat-template path; no `--raw`): generated ids `[200001, 200008]`, i.e.
`<|message_model|><|content_thinking|>`; matches the oracle chat greedy start
`[200001, 200008, ...]`. ~94 s (22 prompt tokens + 2 generated).

### 4. Logit comparison vs oracle (prompt1 last prompt position)

```
$env:INF_LOGITS_OUT='tools\ref\femto_work\ours_prompt1_step0.f32'
inferdna2 run <model> --raw --prompt "The capital of France is" --dump-logits --max-new 0
python tools\ref\femto_oracle_work\compare_logits.py tools\ref\femto_work\ours_prompt1_step0.f32
```
Our top-5 (`--dump-logits`):
```
152717 27.058308 "ĠParis"
167815 25.949121 "Ġ________"
151015 25.633402 "Ġcalled"
149881 25.588535 "Ġin"
151107 25.451496 "Ġ____"
```
Compare (`oracle_logits_prompt1_step0.f32`, post-softcap 200058 f32 LE):
```
n=200058  max|diff|=0.169436  mean|diff|=0.027637  rms_diff=0.034689
oracle mean=3.0027 cand mean=2.9969   pearson r=0.99997007
top-1/5/10/20 overlap = 1/1, 5/5, 10/10, 20/20 ; argmax match (152717)
```
Only rank 16/17 swaps (`220` vs `151304`, margin ~0.002). The residual is the
expected f32-vs-q8_0 activation difference in the oracle's PTQ1_0 expert matmuls
(weights exact); the graph, prism folding, loop schedule, attention, conv, MoE
and head all agree.

### 5. Tests

- `cargo test --release -p inferdna2-gguf`: 10 passed / 0 failed (incl. 4 new
  PTQ1_0 tests: layout, all-zero trits, ternary round-trip over every stream,
  multi-block + error cases).
- `cargo test --release -p inferdna2-model`: 3 passed / 0 failed (new
  `parses_inkling2_loop_metadata_and_prism` over the full 24-layer fake
  metadata + 193-weight prism map + slot mapping; version-2/tied-output
  rejection; existing qwen4 test still green).
- `cargo test --release -p inferdna2-tokenizer`: 2 passed / 0 failed.
- `cargo test --release -p inferdna2-engine`: **58 passed, 0 failed, 13 ignored**
  (13 pre-existing ignored GPU/oracle/microbench tests). New: 6 femto_cpu tests
  (clip, depth mix, SiTU, MoE select, plain+dynamic shortconv, RMSNorm) and 7
  femto_prism tests (FWHT == explicit Sylvester matrix 2..256; H self-inverse
  2..1024; H symmetric/orthogonal; block layout/sign widths; fold round-trip
  `(W D H)(H D x) == W x` for 32/256/1024; inverse embedding `D(H z)`; weight
  validation errors).
- `cargo test --release --workspace`: **all green, 0 failed** — engine 58
  passed / 13 ignored (pre-existing GPU/oracle/microbench `#[ignore]`s), gguf
  10 passed, model 3 passed, tokenizer 2 passed, serve 6 passed, cli/bin/
  kernels/vulkan/doctests 0 tests; full log in
  `tools/ref/femto_work/test_workspace.log`. (The PowerShell wrapper's exit
  code is 1 because cargo warnings are written to stderr and PowerShell treats
  stderr as a native-command error; no `FAILED`/`error:` line appears in the
  log.)

## What changed (files)

| file | change |
|---|---|
| `crates/inf-gguf/src/lib.rs` | PTQ1_0 `(128,28)` block layout, `dequant_ptq1_0`, dispatch, 4 tests |
| `crates/inferdna2-model/src/lib.rs` | `PrismConfig` + `prism.hadamard.*` parser/validation; `Inkling2Config`; `inkling2`/`inkling2_loop` parse branch; `ModelConfig.{inkling2, prism}`; 2 tests |
| `crates/inferdna2-tokenizer/src/lib.rs` | `pre="inkling2"` (GPT4O regex), `ignore_merges` (direct vocab-token emit), no BOS; chat ctx `reasoning_effort=0.9`; `tojson(sort_keys/separators)` kwarg strip |
| `crates/inferdna2-engine/src/femto_prism.rs` | **new**: Sylvester/Walsh-Hadamard matrix + FWHT, `HadamardFold` (`transform` = `H(D x)`, `inverse` = `D(H z)`), per-weight block/sign lookup, `validate_prism_weights`, 7 tests |
| `crates/inferdna2-engine/src/femto_cpu.rs` | **new**: `FemtoCpu` CPU reference (full inkling2_loop graph, per-slot KV/conv state, snapshots ≤256 tokens, threaded matvecs), validation of every tensor/dim/type + exact prism weight set, 6 tests |
| `crates/inferdna2-engine/src/lib.rs` | `mod femto_prism; mod femto_cpu;` + exports `FemtoCpu`, `HadamardFold`, `fwht_in_place`, `hadamard_matrix` |
| `crates/inferdna2-engine/src/runner.rs` | `Runner::FemtoCpu` variant + all match arms (incl. snapshot/prefill-with-snapshots; verify_drafts unsupported) |
| `crates/inferdna2-serve/src/session.rs` | `open_femto` branch in `Session::open` before Vulkan init (default ctx 4096, `--spec off`, snapshot reuse path) |
| `crates/inferdna2-cli/src/main.rs` | help text mentions `inkling2_loop`; `INF_LOGITS_OUT=<path>` writes the full post-softcap logits (f32 LE) from `--dump-logits` for oracle comparison |

Not touched: `README.md`, `docs/*`, Qwen4/Qwen3/Muse engine files (only the
additive `Runner`/`Session` branches). `tools/ref/femto_oracle.md` and
`tools/ref/femto_upstream/*` are oracle-owned (read only); `tools/ref/femto_work/`
is git-ignored scratch (logs + the dumped logits + `dump_meta.py`; large
tarball/source copies removed). Only `tools/ref/round112_femto.md` is new in
tracked paths besides the code.

## Implementation notes (validated semantics)

- **PTQ1_0**: qs[0..16] 5 trits/16 streams (els 0..79), qs[16..24] (els
  80..119), qh[2] 4 trits/2 streams (els 120..127); `u8` product wrap then
  `(q*3)>>8`, value `(xi-1)*d`, d=f16 amax.
- **Prism**: forward `x' = H(D x)` (signs then normalized Sylvester H, per
  weight block: ffn_down 32, attn_output 1024, everything else 256 incl.
  attn_rel + output.weight); embedding `x = D(H z)`; token_embd not folded;
  output folded. `FemtoCpu::open` requires the exact 193-weight folded set +
  inverse token_embd and refuses `inkling2_loop` without prism metadata.
- **Loop**: prelude 0..5; core 6..17 x3 passes, each pass restarts from the
  prelude output with `blocks=[emb]`; bank for pass p = previous pass blocks
  after the first core block (only `out11_{p-1}`) + bank_out = `out17_{p-1}`;
  messages = `mix(bank, bank_out, loop_msg_query[phys])` (4 queries) per core
  layer; slots 24..29 / 30..35 for passes 1/2; postlude 18..23; each slot has
  its own K/V and conv state (shared weights).
- **Attention**: rel-bias `sum_r attn_rel_bias[r,dist]*R[r,h]` with
  `dist>=1024 -> row 1024 = 0`; `bias -= sink`; softmax over allowed keys
  (causal; SWA dist<=1023, full all) plus extra logit 0 (sink) in the
  denominator; `scale=1/sqrt(128)`; GQA h/3; Q/R L2 clip with learned per-channel
  scales, K L2 clip, V RMSNorm; full-layer `tau = 1+0.1*ln(max(1,(pos+1)/8192))`
  on Q and R; sigmoid attn output gate.
- **Shortconv**: weight `[4,C]` flat `ch*4+tap` (tap 0 oldest); state per slot
  `c*3+0..2 = [t-2,t-1,t]`; dynamic taps on full K/V use `dyn[lag + 4*head]`
  from the *normalized layer inputs* (not from K/V), `lag=0` current, and add
  `x_{t-lag}`; `out = (cur + conv) / sqrt((dyn?2:1)*4+1)`; offsets K 0, V 1024,
  attn_post 2048, ffn_post 4352 (channels 1024/1024/2304/2304).
- **Blocks/residual**: `ip%6==0` (0,6,12,18) pushes `inpSA` to `blocks` and
  `cur` stays `attn_out` (no add); other layers `cur = inpSA + attn_out`; FFN
  `cur = ffn_inp + postconv(moe(...))`.
- **MoE**: sigmoid router (F32 `ffn_gate_inp`, not folded), `sel = probs +
  exp_probs_b`, top-8 descending (tie -> lower id), weights = unbiased probs /
  (sum + 1e-20) * 8, PTQ1_0 gate_up (first 1152 gate, next 1152 up), SiTU
  `beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)`, down, weighted sum.
- **Head**: `mix(blocks, cur, output_res_query)`, output_norm, folded
  output.weight (201024 rows, first 200058 used), `30*tanh(x/30)`, slice 200058.
- **EOS**: 200006 (`eos_id`/`eot_id`) stops generation via the generic
  `emit_candidate` (`stop_on_eos=true`); `--stop-id 200006` also works.
  A stop-token-terminated run was not specifically exercised (max-new runs
  stopped on length).

## Limitations / gaps / unverified

- **CPU reference only**: no Vulkan kernels; token-by-token f32; ~1.4-4.5 s/token
  warm at 16 threads (row dequant+dot, scoped threads); cold first prefill
  dominates (5.76 GiB page-in). Not a performant path; intended to validate
  semantics for the later GPU work. No `--bench`/`--calibrate`/`--serve` support
  for femto (speculation rejected; `serve` untested).
- **Logits vs oracle** are close but not bit-exact (f32 reference vs oracle
  q8_0 expert activations): r=0.99997, mean|diff| 0.028, max 0.169 on prompt1.
  Greedy ids matched 8/8 and 16/16 on the two prompts; low-margin tokens can
  in principle flip.
- **Long context / SWA** beyond 1024 tokens was not run end-to-end in
  inferdna2 (oracle `oracle_longctx.*` exists: 1441 tokens). The CPU code
  stores all positions per slot and applies the SWA mask/dist>=1024 zero bias
  row at attention time; the idx-1024 and SWA-window paths are unverified here.
- **Snapshots**: full K/V+conv state for all 48 slots, capped at 256 positions
  (longer prompts replay; snapshot failure is non-fatal). Prefill snapshots +
  end snapshots are wired; multi-turn chat reuse was not exercised end-to-end
  (single-turn chat-template run validated; `set_pos` is exact only at 0).
- **Tokenizer unicode probe**: the oracle's `oracle_tokenizer.txt` unicode line
  is mojibake on disk; passing `"café naïve 日本 語 🚀"` gives 10 tokens in
  inferdna2 (`[85593,149946,5169,290,220,90626,220,22912,220,108185]`) vs the
  oracle's 9 recorded ids — almost certainly a different input byte string
  (the oracle dump itself shows 'cafï¿½'), not a tokenizer rule difference;
  ASCII/number/whitespace/special probes all match exactly. Re-run the oracle
  probe with a file/hex input if unicode parity matters.
- **Chat/template**: plain user/system/assistant text messages render and match
  the oracle prompt ids. Tool branches strip `tojson(sort_keys/separators)` kwargs
  (minijinja limitation); key order of nested tool JSON is minijinja map order
  and not guaranteed identical to Python `sort_keys=true`. `reasoning_effort`
  is fixed at the template default 0.9 (no CLI knob; `--think` is ignored by
  the Inkling template). No Inkling response/tool parser: `run`/`chat` print
  structural tokens literally (`<|message_model|>`, `<|content_thinking|>`,
  `<|content_model_end_sampling|>`); `--raw` or a parser is needed for clean
  chat text. `--chat` ids verified; `serve` not implemented/validated.
- **`flow`**: runs (parses config/features, no error) but the feature/capability
  table is generic and not femto-aware (`mixers: full=24 ... moe=0`; it
  probes `ffn_gate_exps` naming). `capabilities.rs` was not modified (out of
  scope); a femto-aware flow card is a follow-up.
- Vision (`mmproj` / `inkling2v`) is out of scope for phase 1.
