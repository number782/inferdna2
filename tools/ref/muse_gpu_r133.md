# Round 133 — Muse remaining items (muse3, task-28)

**Status: HALTED mid-sweep on lead's user order ("stop all GPU/build runs NOW")**.
No processes/locks held by me at halt (last A/B finished and released lock;
no background jobs running). Worktree `scan_work/r133_wt` + target removed;
frozen binaries kept at `scan_work/r133_base.exe`, `scan_work/r133_new.exe`.
No commit, no docs, no CLI/serve edits. Scope respected: only
`crates/inferdna2-engine/src/{muse_cpu.rs,muse_dflash.rs}` modified; `muse_gpu.rs`
is back to HEAD; no new files under `shaders/` (experimental variants saved in
`scan_work/r133_muse_variants/`).

**Tree state:** HEAD `6eb92ae` + uncommitted:
- `muse_dflash.rs`: DFlash draft keeps Q4_K weights packed + BF16 selector tables
  raw (+~194/−39) — measured win (item 4).
- `muse_cpu.rs`: `dflash_q4k_gemm` (RG=8 block-tiled dequant + AVX2 dot) +
  `dot_256_avx2` helper (+145) — measured win (item 4).
- Reverted cleanly: n32 host selection + aligned/n32/m8 shaders + variants test
  (saved at `scan_work/r133_muse_variants/`); AVX2 nibble dequant helper was
  written but not A/B-measured before halt → removed from the tree (only the
  measured scalar-dequant RG8 version is kept).
- Patch: `scan_work/r133_muse_changes.patch`.

## Item 4 (draft): DONE — packed Q4_K draft, measured win

`r133_base.exe` = worktree build of HEAD `6eb92ae` (f32-dequantized draft +
`sgemm`); `r133_new.exe` = same tree + packed draft (RG8 tiled Q4_K, scalar
dequant) — measured build (`r133_wt_new_build3.log` exit 0). Same-window A/B,
`p2` 55-token prompt, DFlash k14, 16-gen, `INF_MUSE_GPU_VERIFY=1`,
`INF_DFLASH_PROGRESS=1`, `INF_SPEC_DEBUG=1`, under gpu lock
(`r133_muse_ab2_run.log`, per-run `r133_ab_p2_n16_*.log`):

| run | draft total | attn | ffn | 16-gen | ids / accepted |
|---|---|---|---|---|---|
| base #1 | 778.3 ms | 95.1 | 586.5 | 2089.4 ms (7.7 tok/s) | r131-exact, 14/14 |
| base #2 | 778.9 ms | 98.8 | 572.4 | 2247.0 ms (7.1 tok/s) | exact, 14/14 |
| base #3 | 903.7 ms* | 122.6 | 635.4 | 2986.7 ms* | exact, 14/14 |
| **new #1** | **586.5 ms** | 103.1 | **385.4** | **2058.0 ms** (7.8) | exact, 14/14 |
| **new #2** | **577.9 ms** | 105.7 | **382.2** | **1900.6 ms** (8.4) | exact, 14/14 |
| **new #3** | **649.7 ms** | 119.0 | **423.9** | **2010.2 ms** (8.0) | exact, 14/14 |

\* base #3 hit a co-tenant/clock window (draft attn/ffn +20 %, verify 1406 ms);
excluded from means. Quiet-window means: draft **778.6 → 604.7 ms (−22 %)**;
ffn **579.5 → 397.2 ms (−31 %)**; attn unchanged (~95–106 ms); 16-gen means
**2168 → 1990 ms (−8.2 %; best new run 1900.6 ms)**; base quiet verify
1249–1412 ms, new 1269–1412 ms (noise; unchanged code). **All 6 runs generated
identical target ids** `[589,7202,27756,92637,67072,1278,290,37463,10877,2467,
290,9943,9240,29756,11324,290]`, identical draft token list, r=14/14 every run.
Also one earlier profile run: `r133_muse_profile.log` (HEAD binary): draft 760.4
= emb 0.7 + attn 102.1 + ffn 566.8 + head/selector/other 90.8; so packed draft
attacks the ffn+attn part (~669 ms) and leaves the ~90 ms CPU Q5_K raw head +
selector unchanged.

Why it works: DFlash Q4_K tensors (1.44 GB: fc, wq/wk/wv/wo, ffn gate/up/down)
are kept as raw GGUF rows instead of dequantized to ~10.3 GB f32; per row, each
256-value block is dequantized once into a 1 KiB scratch and dotted against all
`tokens<=16` x rows (AVX2 FMA, 4 accumulators) in an 8-row group so the 15-token
x block stays in L1. Raw BF16 selector tables (207 MB ×2) are converted per
candidate row during the lattice walk; conv_proj/sel_hidden stay f32; draft RAM
drops from ~11 GB to ~2.5 GB. First attempt (per-row `q4k_dot` per token) was
**not** faster (ffn 560–604 ms) because it unpacked weights once per token; the
RG8 tiled version is the measured win. Draft proposals are unchanged, so target
output is unaffected.

**Draft on GPU:** not attempted (halt; also VRAM evidence: packed Q4_K draft is
1.75 GB; target uses 31 layers + 0.92 GB head ≈ 6.7 GB of 7.98 GB, free ~1.2 GB;
freeing enough requires head→CPU (+67 ms/verify) and ≥2 layers→CPU (+53 ms) —
must be netted against a new Q4_K draft GEMM kernel, unavailable in the time
left). CPU packed draft already cuts the draft by ~180–200 ms.

## Item 1 (GEMM variants): REVERTED / NEGATIVE (microbench win for n32 not reproduced end-to-end)

Shaders written, parity-checked, microbenched, then removed from `shaders/`
(saved `scan_work/r133_muse_variants/muse_gemm_iq3_soa_{aligned,n32,m8}.comp`
+ `muse_gpu_with_variants.rs`; host selection + ignored test reverted):
- **Parity:** each variant bit-identical to the r131 kernel (`neq=0`, all shapes:
  bit-exact) — accumulation order preserved.
- **Isolated microbench** (`muse_gemm_iq3_soa_variants`, ignored, rotated order
  4 rounds × burst 8; `r133_gemm_variants2.log`; ms per call / GF/s):
  - ffn gate/up `19968×6656, m=15`: base 5.03 / 792; aligned 6.03 / 661;
    **n32 4.14 / 964**; m8 8.70 / 458.
  - same `m=6`: base 2.62; aligned 3.12; n32 3.57; m8 3.34.
  - ffn down `6656×19968, m=15`: base 9.99; aligned 10.92; **n32 9.08**; m8 13.66.
  - wq `4096×6656`: base 0.72; aligned 0.79; **n32 0.87**; m8 1.74.
  - wo `6656×4096`: base 0.62; aligned 0.72; **n32 0.78**; m8 1.22.
  - wk `1024×6656`: base 0.20; aligned 0.21; **n32 0.26**; m8 0.22.
  - aligned-only was consistently slower than base (LDS-free direct loads did
    not help; `w32e` base is not the bottleneck). m8 (8-token tile) slower
    everywhere. n32 only won on the large-out FFN shapes.
- **E2E n32** (host rule `m>=9 && in_dim>=6656 && out_dim>=6656` = FFN only,
  `INF_MUSE_GEMM_N32=0` off; `r133_muse_ab_run.log`): ffn stage **on 546.1 /
  505.4 ms vs off 460.1 / 458.6 ms (base 464.0 / 470.9)** — +10–18 % slower;
  16-gen on 2260.3 / 2588.1 vs off 2292.5 / 2260.2 — no gain; ids identical.
  Microbench win did not reproduce end-to-end → **all three variants reverted**;
  default GEMM path unchanged (r131 kernel).

## Item 2 (chunk attention/KV or CPU bottleneck; verify <1000 ms): PROFILE DONE; TARGET BLOCKED by measured breakdown

`r133_muse_profile.log` (HEAD binary, p2 verify m=15 under lock):
- Verify chunk total **1237.3 ms** = GPU 31 layers+head **670.7 ms** (qkv 82.9,
  attn 36.8, wo 44.8, ffn 465.8, head 40.4) + CPU 21 layers **561.5 ms**
  (qnorm 1.1, qquant 2.0, qproj 83.1, qpost 2.2; wquant 1.7, wgemm 31.5,
  wpost 1.3; fnorm 1.1, fquant 1.8, **fgu 284.7**, fsilu 3.3, fqact 4.4,
  **fdown 142.0**, fpost 1.3) + embedding/other ~5 ms.
- CPU 21 layers run at ~590 GFLOPS (fgu+fdown 167.5+83.7 GFLOP / 0.427 s),
  already ~66 % of 16-thread AVX2 peak; GPU ffn ~800 GFLOPS; chunk attention is
  only **30–38 ms** (~3 %), so GPU chunk attention/KV cannot yield >10 %.
- VRAM is full at 31 layers + 0.92 GB head ≈ 6.7 GB of 7.98 GB; moving the head
  to CPU costs +67 ms/verify and frees 0.92 GB (~4–5 layers = ~29 ms saved) →
  net loss; streaming the 21 CPU layers' weights (3.9 GB/chunk ≈ 300 ms PCIe)
  plus GPU compute is no better than the 427 ms CPU FFN. **verify <1000 ms not
  reached**: best measured same-window 1237–1297 ms (base/new quiet; r132
  reported 1351 under load). No code change for this item; evidence + blocker
  recorded. (m55 prefill chunk CPU = 3683.6 ms, 52 CPU layers: fgu 1779,
  fdown 875, qproj 615, wgemm 223 — same balance.)

## Item 3 (near-tie sweep + default-on decision): BLOCKED (halt before sweep) → keep `INF_MUSE_GPU_VERIFY` OPT-IN

Script `scan_work/r133_muse_sweep.py` is ready (18 cases × ON/OFF + base greedy)
but was **not run** (halt). Decision: **keep opt-in, default off** — broad sweep
not completed and an exact failing case exists from r131:
- Short DFlash `"The capital of France is"`, `--max-new 8`, k14:
  - CPU verify: `[13796,26,589,7963,323,11698,373,13796]` (r=1/6, 3/3 accepted)
  - GPU verify (`INF_MUSE_GPU_VERIFY=1`): `[13796,26,589,7963,323,26049,373,30827]`
    (r=1/6, 1/3)
  - base greedy (no spec): `[13796,26,589,7963,323,26049,373,30827]` → GPU verify
    matches base greedy; CPU verify flips at `verify2` row1: CPU top-1 `11698`
    logit 16.557304 margin **0.001802** vs GPU top-1 `26049` 16.557804 margin
    0.076536 (max scaled-logit diff 0.62; GPU head not the source; ngl=1
    1.5056 already).
- p2 parity: r131 ON==OFF exact on p2 DFlash n16/n24/n32 (14/14, 20/20, 28/28)
  and prompt-lookup k8 n16 (15/15); r132 exact on p2 n16 + prompt-lookup; r133
  packed draft A/B: all 6 p2 n16 runs exact/14-14 and same drafts.
- Default-on gate idea (enable for `m >= 8` so short chunks stay CPU) was
  considered but **not implemented**: sweep needed to prove all eligible chunks
  exact; no default behavior changed. `INF_MUSE_GPU_VERIFY=1`/`=0` semantics
  unchanged; `INF_MUSE_GPU_PREFILL=1` m≤16 gate unchanged from r132.

## Tests / build at halt

- No final workspace tests or release build after the halt order (none run on
  final tree). Evidence from before halt:
  - `cargo check --release -p inferdna2-engine` exit 0 after initial packed
    draft edits; worktree `cargo build --release -p inferdna2-cli` exit 0 for
    baseline, packed-row, packed-RG8 (`r133_wt_new_build3.log`, 15.96 s) and
    AVX2-dequant builds.
  - `cargo test --release -p inferdna2-engine muse_gemm_iq3_soa_variants --
    --ignored` passed (parity neq=0 + bench, `r133_gemm_variants2.log`) before
    variants were reverted.
  - Final tree was returned to the measured RG8 scalar-dequant code (AVX2
    nibble dequant removed; it was compiled in `r133_new_build4` but never
    A/B-run). A rebuild/test should be run by lead if these edits are kept.
- Other agents' uncommitted files (femto/qwen35/qwen4/serve/json_grammar) were
  present in the shared tree and untouched by me.

## Artifacts

`scan_work/r133_muse_ab.py`, `r133_muse_ab2_run.log`, `r133_ab_p2_n16_{base,new}*.log`,
`r133_ab_res.json`, `r133_muse_profile.log`, `r133_muse_sweep.py`,
`r133_gemm_variants{,2,3}.log`, `r133_muse_variants/` (saved aligned/n32/m8
shaders + `muse_gpu_with_variants.rs`), `r133_muse_changes.patch`,
`r133_base.exe`, `r133_new.exe`.

## Per-item status

1. GEMM variants quiet A/B — **DONE / REVERTED-NEGATIVE** (parity bit-exact;
   microbench n32 −18 % on ffn gate/up; E2E n32 +10–18 % slower ffn; aligned/m8
   slower; all reverted; r131 kernel kept).
2. Chunk attention/KV or other >10 % verify win — **PROFILE DONE / TARGET
   BLOCKED** (verify 1237 ms = 671 GPU + 562 CPU 21 layers; CPU at ~590 GF;
   attention only 30–38 ms; VRAM full; no code change).
3. Near-tie sweep + default-on — **BLOCKED (halt)** → keep opt-in; exact failing
   short-DFlash case documented (GPU==base greedy, CPU flips 0.0018 margin).
4. Draft on GPU / profiler evidence — **DONE as packed CPU draft win + profiler**
   (draft 779→605 ms, ffn 580→397 ms, gen 2168→1990 ms, best 1900.6, −8.2 %;
   ids identical 14/14; GPU draft not attempted, VRAM analysis recorded).
