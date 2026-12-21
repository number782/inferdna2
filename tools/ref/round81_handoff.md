# Round 81 handoff — Muse beats llama on prompt; qwen35moe grouped MoE fixed; Qwen4 assessed; Reddit; GitHub

Follow-up to `round80_handoff.md`; repo now at `https://github.com/number782/inferdna2`
(first push `f70ebe6`, 588 files / 4.2 MB, SHA-256 object format). Docs updated:
M6 §2.85 + status/log, README (70-81), STRETCH §7-8, ARCHITECTURE ADR-18,
ENGINE_FLOW §4b, REQUIREMENTS, IMPLEMENTATION_PLAN, m6_validation,
`docs/QWEN4_BRINGUP_PLAN.md`, this file.

## 1. Muse: prompt 1.19× faster than llama (bit-identical)
- **Change** (`muse_cpu.rs` tiled kernel): pre-biased Q8_K matrix `q1b` was
  token-major `[t][kdim]`; for one K-block the 55 token slices were 6.6 KiB
  apart. Now block-major `[b][t][256]` (contiguous 14 KiB per block; `sd`
  likewise `[b*nt+t]`). Per-token arithmetic order unchanged →
  bit-identical; `iq3xxs_tiled_matches_scalar` (m=1..19) passes.
- `INF_MUSE_TILE_R` (default 16; 1..64) added; pre-layout sweep R=8/12/16/
  20/24/32 gave 4152/4144/4206/4162/4254/4197 ms (noise; R=12 best by ~1.5%).
- **Results** (same window; CPU quiet, GW2 off):
  - p2 55-token prompt: R=12 `3437/3401/3381/3411`; R=16 `3421/3414/3428/
    3370` → **3.38-3.43 s** vs b13565 llama-server (16 threads, `-c 4096 -t
    16 -dev none -ngl 0 --no-warmup`) `4090.4/4093.4/4090.5` → **1.19× faster**
    (round 80: 4108.9 vs 4087.0 = 1.005× slower).
  - short prompt "The capital of France is": **1.18 s** vs llama 1.69-1.70 s
    (**1.44×**).
  - p2 base 16-gen: prompt 3425 ms, gen 6877 ms (429.8 ms/step), ids exact.
  - p2 DFlash k14: prompt 3679 ms, gen **2032 ms** (14/14), ids exact.
  - p2 prompt-lookup k8: prompt 3541 ms, gen **2349 ms** (15/15), ids exact.
  - short ids exact `[13796,26,589,7963,323,26049,373,30827]`; p2 ids exact
    `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,290,9943,9240,
    29756,11324,290]`.
  - Greedy parity vs b13565 unchanged 4/5 (`math/primes/story/fox` exact;
    short known anomaly with Italy/Rome); `r80_parity.py` rerun.
- Remaining: baseline greedy decode ~430 ms/step vs llama ~300-340 ms/step
  (speculation covers p2; short/base still slower overall than llama);
  fusion polish still optional (<0.1 s).

## 2. qwen35moe grouped routed MoE: bug fixed, default on, prompt faster
- **Bug** (`shaders/moe_group_down_iq.comp`): `ty==2` decoded **IQ3_XXS with
  the IQ3_S layout** (qh@66+s, scales@106, signs@74, table+288), producing
  wrong output from token 0. Correct IQ3_XXS: d(2) + qs[64] + 4-byte
  aux/subblock (28-bit 7-bit sign index + 4-bit scale, `db=d*(0.5+aux>>28)*
  0.5`), signs table at `tab`, grid at `tab+32`; per l: `g1=w[tab+32+
  w8(qs+2l)]`, `g2=w[tab+32+w8(qs+2l+1)]`.
- Grouped prefill now default (`INF_Q35MOE_GROUP=0` restores per-token;
  round 69 opt-in path was unverified).
- **Verification** (all exact): short ids `[11751,13,198,760,6511,314,
  9338,369]`; p2 16-gen `[561,3841,13477,37550,33075,888,279,15217,5388,
  1345,279,6797,7062,13569,4661,279]`; p2 MTP k4 n16 exact (14/14).
- **Speed** (same window):
  - ours grouped p2 prompt **1968 ms** (27.4 t/s) vs ungrouped 2199 ms;
    profile chunks `681/466/447/224` (ffn `389/175/153/60`) vs `843/541/
    544/254` (ffn `547/253/253/90`).
  - llama b13413 `-ngl 99 -t 8 -c 4096 --no-warmup -no-cnv`: prompt
    `2071.3/2067.5` (26.1 t/s), gen `2633/2661` ms/15 (175-177 ms/step).
  - **prompt 1.05× faster**, **gen 4.0× faster** (41.1 vs 175.5 ms/step),
    prompt+gen total ~2.63 vs 4.71 s = **1.79×**.
- Qwen3-30B-A3B IQ3_XXS (Vulkan): p2 prompt 734-738 ms vs llama 4102-4106
  = **5.6×**; 8-gen 227-232 ms (28-29 ms/step) vs 1045-1073 (149-153 ms/step)
  = **5.2×**. ERNIE earlier rounds also faster (not re-measured).
- `flow qwen35moe` still lists grouped/MTP gaps (capability resolver
  conservative); Muse flow remains 13 fast / gaps none.

## 3. Qwen4-35B-A3B: not working yet (cannot claim speed)
- No forward engine: `qwen4exp.rs` CPU math refs + `#[cfg(test)]` GPU
  primitives only; no real-weight GGUF loading (except PLE table), no QSA
  selection/sparse attention, no expert cache/arena, no head-mixer CPU ref,
  no Runner/Session/CLI variant. `flow` gaps: indexer.select, moe.cache,
  schedule.read, schedule.spec, engine.wiring.
- llama.cpp b13413/b13565 and `S:\qwen4\llama` support qwen4exp; only local
  run (`r69_llama_q4.err`): load 48.7 s, prompt 4635 ms/5 tok (1.08 t/s),
  decode 2246 ms/tok (0.45 t/s), output ` Paris.`, MTP ignored; CPU-bound,
  no ids/logits saved.
- Full scout + shortest path in **`docs/QWEN4_BRINGUP_PLAN.md`**. Estimate
  4-7 rounds for correct greedy token-by-token forward (+1 Session/CLI),
  3-6 more for QSA/prefill/MoE speed; MTP optional. Key decisions: Vulkan
  for projections/GDN/mHC/PLE, host for PLE n-gram/QSA selection/router
  during bring-up; skip MTP; PLE 20.75 GiB stays mmap/host; reuse
  qwen35moe arena/cache; first need config n_rot/kpool + extra-IQ table in
  `dispatch_gemv`. "Qwen4 faster than llama" remains unmet.

## 4. r/LocalLLaMA read (Internet Archive; direct Reddit blocked 403)
- Three Wayback snapshots (Dec 1/5/7 2026) + five threads; full report:
  `tools/ref/r81_reddit_scout.md` (raw `r81_reddit_*.html`).
- Applicable: Qwen4-35B-A3B GSQ-RCO release (IQ2_S 13.39, Q2_K_XL 14.46,
  IQ3_XXS 15.54, IQ3_S 16.61 GB; IQ3_XXS 99.6% / IQ3_S 99.1% quality;
  14.03 GB GPU + 1.02 GB BF16 embedding RAM + 21.76 GB Q8_0 n-gram RAM;
  matches our 35,560 MiB / PLE 20,752 MiB); llama.cpp #33626; MTP
  1.1-1.3× short test; llama.cpp long-context decode weaker; AMD R9700
  Vulkan data; Qwen 4/5 stay open source; 3B-active eval noise (~150/900
  BSFL flips). Not applicable: no Muse-Glimmer mentions, no RX 6600M or
  Qwen3-MoE/ERNIE numbers, no CPU-thread tuning or MoE-offload scheme.

## 5. GitHub publish
- `https://github.com/number782/inferdna2` was empty; remote advertises
  **SHA-256** object format (SHA-1 push fails "receiving end does not
  support this repository's hash algorithm"), so `git init --object-format=
  sha256 -b main`.
- `.gitignore`: `/target/`, `/models/`, `/tmp/`, `/tools/*` except
  `tools/ref/*.md` and `*.py`. 588 files / 4.2 MB.
- Local git identity `number782 <number782@users.noreply.github.com>` (does
  not use global personal name/email); `git grep` on the staged tree found
  no usernames/emails/tokens/private keys/`C:\Users`; local drive paths remain
  in docs. Credential helper stored; push succeeded.
- Round 81 changes committed/pushed after this handoff.

## 6. Commands / artifacts
- Muse: `.\target\release\inferdna2.exe run <Muse> --prompt $p2 --max-new 1 --temp 0 --ctx 2048`; DFlash add `--spec draft --draft <dflash> --spec-k 14`; `INF_MUSE_TILE_R`.
- Muse parity: `python tools\ref\r80_parity.py`; short llama: `r81_llama_short.py`.
- qwen35moe: `run 'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf' --prompt $p2 --max-new 16 --temp 0 --token-ids`; `INF_Q35MOE_GROUP=0` A/B; `QWEN35MOE_PROF=1`.
- Tests: `cargo test --release --workspace` -> `r81_workspace_tests.txt` (engine 41 + 5 ignored); `flow`: `r81_flow_muse.txt`, `r81_flow_q35moe.txt`.
- Logs: `r81_build.err`, `r81_llama_server*.log`, `r81_llama_query.py`, `r81_llama_short.py`, `r81_reddit_scout.md`, `r81_reddit_*.html`, `r81_parity` (r80_q8k_parity.json).
- Git: `git -C S:\work\inf log --oneline`; `git push` (credential helper; no token in URL).

## 7. Next
1. Qwen4 bring-up per `docs/QWEN4_BRINGUP_PLAN.md` (start config + extra-IQ
   `dispatch_gemv`, then Qwen4Engine per-token forward, then parity vs
   b13413 ids/logits, then speed). This is the only unmet user request.
2. Optional: Muse base-decode fusion/polish; qwen35moe capability/flow
   update; semantic long-context; serve `--spec` auto.
