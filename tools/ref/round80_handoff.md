# Round 80 handoff — quiet-window parity, Q4_K×Q8_K opt-in probe, serve `--spec`/image + long-ring smoke

Follow-up to `round79_handoff.md`. Docs updated: README (70-80), M6 §2.84 +
status/log, STRETCH §7, REQUIREMENTS, IMPLEMENTATION_PLAN, ARCHITECTURE
ADR-17, ENGINE_FLOW §4b, m6_validation, this file. `flow`: 13 fast, gaps none.

## Quiet-window prompt parity (morning, GW2 off, CPU samples 0-5%)
- **Cold first run** after 7.5 h idle: p2 55-token prompt **24,617.5 ms**
  (ffn 18.3 s, qkv 2.9 s, wo 1.29 s, other 2.11 s) — 10.7 GiB model evicted
  from page cache, first pass pays disk/read + soft faults. Warm 4.18-4.24 s.
  (llama server was started after our warm-up, so not a cold-vs-cold compare.)
- **Warm steady state**: ours 6 runs `4044.7, 4109.6, 4035.2, 4185.2, 4108.2,
  4281.1` -> **median 4108.9 ms**; same-window b13565 `llama-server` (16
  threads) 4 runs `4090.6, 4076.7, 4085.7, 4087.0` -> **median 4087.0 ms**;
  ratio **1.005x**. Confirms round-79 parity in a quiet window.
- **Fine profile (`INF_MUSE_PROF2`)**: qkv `qnorm 4-5, qquant 11-14, qproj
  555-667, qpost 19-22`; wo `wquant 8-10, wgemm 309-350, wpost 4-5`; ffn
  `fnorm 4-5, fquant 10-12, fgu 2003-2431, fsilu 23-31, fqact 32-38, fdown
  923-1187, fpost 5-6 ms`. Sustained GEMM calls ~19-20 ms (fgu) vs 16.3 ms
  burst microbench — all-core boost/thermal; llama measured under same
  sustained condition.

## Q4_K×Q8_K K/V kernel — implemented, opt-in only
- `q4k_dot_q8k_avx2` (32-byte nibble unpack + `maddubs(nib,q8)` + `madd(scale)`,
  min term via Q8_K bsums), `q4k_dot_q8k_scalar`, `q4k_dot_q8k`,
  `gemm_q4k_q8k_batch` (token-major), fast test
  `q4k_q8k_dot_avx2_matches_scalar` (<=2e-5 vs scalar; <=2% vs f32 kernel).
- Saves ~50-80 ms in `qproj` (K/V is ~0.18-0.25 s of qkv) but Q8_K K/V
  activations flip `primes` token 9: default f32 gives llama-matching
  `[...,589,3321,7186]`; q8k gives old-many `[...,1102,954,1660]`. Default
  stays f32 `gemm_q4k_batch`; `INF_MUSE_Q4K_Q8K=1` enables q8k for A/B.
  `INF_MUSE_TILED=0` still restores round-77 many kernel + old numerics.

## Serve robustness (no new serve plumbing needed)
- Model flags (`--spec`, `--draft`, `--spec-k`) are accepted by `serve` via
  `try_model_flag`; help now documents this and that DFlash disables prefix
  reuse while prompt-lookup reuses.
- **DFlash2 serve** (`--spec draft --draft ... --spec-k 14`): p2 16-gen first
  **6.43 s**, repeat **6.08 s** (`cached_tokens: 0`; reuse disabled while
  drafting), text ` The quick brown fox jumps over the lazy dog while the sun
  sets slowly behind the`; short 8-gen **5.39 s** ` Paris. The capital of Italy
  is Rome`.
- **Prompt-lookup serve** (`--spec prompt --spec-k 8`): p2 first **6.73 s**,
  repeat **2.40 s** (`cached_tokens: 55`), identical text.
- **Image multi-turn** (`--mmproj`, 64x64): first **26.72 s** (prompt 170),
  repeat **3.08 s** (`cached_tokens: 170`), follow-up **5.16 s** (prompt 197 /
  170 cached); outputs ` to=self<|message|>Describe this image in one` and
  ` to=self<|message|>We need to parse conversation` identical to round 76;
  plain text with mmproj **2.56 s** (155/128 cached).

## Long-context SWA ring smoke
- Ignored `dflash_long_ring_smoke` in `muse_dflash.rs`: base=2049 (>2048 ring
  wrap), synthetic zero taps; draft load 2.28 s, encode+inject 2049 positions
  **6.36 s**, draft block n=4 **0.86 s**, deterministic
  `[2599,19925,3224,195043]`, all ids valid. Bounds/determinism only — not a
  semantic long-context oracle (a full >2048-token text parity run was not
  executed).

## Parity / tests / artifacts
- Default parity (r80): short Italy/Rome (known b13565 anomaly), math/story/fox
  exact, primes exact with default f32 K/V (`[220,33,24,220,35,24,220,825,26,
  589,3321,7186]`) = 4/5 vs b13565.
- Engine **41 passed + 5 ignored** (added `q4k_q8k_dot_avx2_matches_scalar`,
  `dflash_long_ring_smoke`; ignored: microbench, vision synthetic, dflash
  smoke, snapshot smoke, long ring), gguf 7, model 1, serve 6, tokenizer 2;
  workspace exit 0; `flow` 13 fast / gaps none; no leftover processes.
- Logs: `r80_build.err`, `r80_check.err`, `r80_workspace_tests.txt`,
  `r80_muse_flow.txt`, `r80_serve_spec.{py,json,log}`,
  `r80_serve_image.{py,json,log}`, `r80_dflash_long_ring.txt`,
  `r80_q8k_parity.json`, `r80_parity.py`, `r80_llama_query*.py`,
  `r80_llama_server*.log`, `round80_handoff.md`.

## Residual optional
- Prompt: fusion polish (wq+wgate, ffn gate+up, SiLU epilogue) ~<0.1 s each;
  Q4_K q8k accuracy/parity; cold-start pre-warm option (first run after idle
  pays ~20 s disk); semantic >2048-token parity run.
- DFlash: prefix reuse while drafting, adaptive k, compressed draft weights
  (currently ~11 GiB f32, 2.3-2.7 s load), f32 selector head; serve auto-spec
  selection for p2-like prompts (currently explicit flags).
- Robustness: pool panic as Session `Err`; image+snapshot long multi-turn.
- Vision: HF zero-pad vs llama border-clamp pos, Lanczos/Pillow non-square
  exactness, image parts before text, HTTP fetch disabled.
- Vulkan Muse path.

## Quick commands
- Quiet prompt: `$m='S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'; $p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw); .\target\release\inferdna2.exe run $m --prompt $p2 --raw --max-new 1 --temp 0 --token-ids --ctx 2048`.
- Q8K A/B: add `INF_MUSE_Q4K_Q8K=1`; old kernel `INF_MUSE_TILED=0`.
- Serve spec: `python tools\ref\r80_serve_spec.py` (starts/stops own server 8099); image: `python tools\ref\r80_serve_image.py`.
- Long ring: `cargo test --release -p inferdna2-engine dflash_long_ring_smoke -- --ignored --nocapture`.
- Tests: `cargo test --release --workspace *> tools\ref\r80_workspace_tests.txt`.
