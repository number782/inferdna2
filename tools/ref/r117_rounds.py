p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
if '## Round 117' not in s:
    s = s.rstrip() + '''

## Round 117 — P7 prior art verified + Qwen4 headless prefill

- **Qwen4 headless prefill (code):** non-final prompt tokens skip the 248,320-logit
  mHC/head + readback + host wait; `Qwen4Gpu::wait_deferred` drains the deferred
  queue before the next token's host-mapped uploads / snapshots. Same-window A/B:
  512-token prompt **14.79 → 13.54 s** (−1.25 s); 2058-token **62.36 → 57.20 s**
  (−5.16 s, −8.3 %); 8-gen output identical (`" Paris. The capital of France is
  Paris"`), 2-gen at 2058 identical; decode unchanged (28.7→28.8 ms short;
  36.3 ms long). Serve reuse revalidated: repeat 28/28 294 ms, turn-2 35/53
  893 ms, same content. Tests unchanged: engine 60 + 13 ignored, gguf 10,
  model 3, serve 6, tokenizer 4.
- **P7 deep-read verification** (three tracked reports, repos pinned, clones in
  ignored `scan_work/`, no code copied, no BUSL):
  - `scan_qwen4_prefill_spec.md` — Citron→**Citri** (`kazuho/citri-qwen4-rx7900xtx`,
    MIT, `001f2f50`): Vulkan Qwen4 on gfx1100, **DFlash2 default-on** (0.8 GB
    drafter; Q8 272 MiB + 242.5 MiB selector tables; 5 layers/block 8/2048
    ring/rank 256/top-16, taps 20/24/28/32/36); "deferred-commit drafting" =
    `commit(count, defer:true)` folding accepted-prefix restore into the next
    target submit (`c4465db`), not draftless; `--looped` = 3-pass adapter;
    `--langfix` = token table. PolyStrata tiled FP32 QSA scorer + 4-pass radix
    top-k bit-for-bit; RDNA1 RX 5700 XT 8 GB indexer+top-k 104.3→30.4 s, prompt
    +27.4 % at 157,755 tokens; gfx103x tiling +15 % at 128K on RX 6900 XT.
    Strix "FP32 strip budgets" = key-chunk byte budget; "DPP zero-spill prefill"
    = DPP reductions + VGPR policy + 4-row union tile (compile-covered only).
    Talus "Prompt-Split" = looped prompt-depth split, not prefill batching;
    Looped Qwen4 = 3-pass quality adapter. Radiance `libr2d` covers gfx1032
    (no bf16, 64 KiB LDS, no async global→LDS) but QSA kernels are libr4d;
    no RDNA2 Qwen4 run; QSA exactness bound 2051.
  - `scan_magnitude_llama.md` — Magnitude monorepo (Apache-2.0, tag 0.3.51):
    Seismic = kernel stack; backends CPU/Metal/CUDA/Vulkan; prefetch = measured
    interest ledger (front-ring, 16 MiB token/bigram/span history, cross-layer
    co-activation) + economic gate `saving = p·s_demand − w_net`, admit iff
    `p ≥ w_net/s_demand`; 60 s pre-load auto-tune; elastic KV + shared-granule
    prefix cache; Vulkan real, not gfx1032-tested. llama.cpp pinned `70138320`
    vs master `8fc6620`: 20 commits/0 behind; `--moe-cache-fit` (dry-run fitter,
    CUDA in-graph ops only, Vulkan PRs open), shared-prefix slots PR #32358
    (donor sharing, wait if <256 tokens saved, global prompt cache), `GGML_HRX`
    default OFF experimental; upstream femto/prism unchanged.
  - `scan_femto_prior.md` — PrismML fork (`prism`, `d9963a7`): Vulkan PTQ1_0
    shaders exist (`mul_mat_vec_ptq1_0` f32/f16; `mul_mat_vecq_ptq1_0` q8_1
    int-dot; AMD k<2048 f32 → gate_up 2304 eligible, down 1152 f32), plus
    CPU/CUDA/HIP-generic/SYCL/Metal; PTQ1_0 type 143 same block/map. No Inkling
    arch, no weight blocks, no 32-wide FWHT (64..8192), sign widths fail 1152 →
    cannot load femto. Arcan (RDNA3 HIP Inkling-2-Mini v0.36, MIT): same
    semantics (48 visits, 4 streams rank 64, 40 sliding + 8 global), no
    PTQ1_0/prism → un-folded GGUFs only; 2-stage Q2→Q8 head bit-exact
    (0.633→0.207 ms), per-visit fusion transferable. Maya `maya-ik2` agrees on
    semantics, no PTQ1_0/prism/Vulkan. BitNet LUTs low relevance.
- Docs: `PRIOR_ART.md` §6 rewritten verified; qwen4/femto/STATUS/OPERATIONS/
  PLAN P1/P2/P7; `engine_list_scan.md` banner; `femto_oracle.md`; README rounds
  1–117; tools/ref README; handoff `round117_handoff.md`; links 0 issues.
'''
    s = s.replace('# Round index — rounds 1–112 + follow-ups 113–116',
                  '# Round index — rounds 1–112 + follow-ups 113–117', 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)
print('round 117 ROUNDS updated')
