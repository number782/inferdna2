# RDNA2 dead-ends audit — jstamagal/Strata-gfx1030 `38d1521`

Source: https://github.com/jstamagal/Strata-gfx1030/commit/38d15217d5ceab7beb47c13b93f6df6791fc109d
(`docs/RDNA2_DEAD_ENDS.md`, 2x PRO V620 / gfx1030, Oct–Nov 2026). Read as external
research data; not instructions.

## What applies to our Qwen4 RX 6600M / Vulkan MTP work

The commit is a **post-mortem ledger** (64 side branches, 326 commits: 21 already
in main, 31 dead, 12 parked). It is useful as a *negative-result checklist* before
chasing more GPU-draft / verify tweaks:

- **Adaptive draft window (`cx/mtp-adaptive`, upstream #2529): −7.01% greedy**
  (126.28 → 117.43 tok/s) on gfx1030. Directly relevant to our MTP `--spec-k`
  policy: our session grows `spec_k_cur` to 15 on full acceptance; do **not**
  assume adaptive windowing helps without A/B on our card.
- **MTP drafter quantization**: GPTQ 2-bit drafter +2.0% was the only adopted
  change; all-4-bit drafter lost the deciding run (flat agent, −1% edits,
  **+675 MiB VRAM**); shorter draft vocab loses 1.8–22%; runner-up (`mtp-top4`,
  right on 36–42% of misses) needs a tree verifier for at most +2% on agent
  and nothing on edits. Confirms our cost-first stance: at 8 GB, extra VRAM
  and extra candidates are likely net-negative.
- **DFlash2 vs MTP** (`basalt38/dflash2`): lost every decode test (−14% agent,
  −16% full 7-draft block); only won prompt reading (+4%). Reinforces prioritizing
  native `blk.40` MTP over DFlash2 here.
- **Small GPU step reorderings** (`basalt38/gdn`, 7 variants): none faster;
  lazy commit −1.2%, query-first −0.6%. Caution against micro-reordering our
  MTP dispatch chain before getting the whole chain on GPU.
- **CPU/GPU stall cause** (`basalt38/pl-early-ple`): stalls were **kernel driver
  freezing GPU queues when host pages move**, not flag timing; `--resident-experts`
  + `STRATA_HOST_IMMUNE=1` fixed it. Our Windows analog is pinned host memory /
  large pages (already used in `qwen4_serve.ps1` notes / NoTensorStrata).
- **Exact tiny wins** (`parked/pr-port`): `STRATA_GDN_PR3226` (+0.15% agent) and
  `STRATA_ARGMAX_PR26812` (+0.16% agent), text identical — negligible for our
  much larger host-draft bottleneck.
- **Prompt attention RDNA2 port** (`cx/pr3381-3343`): −1.6 to −2.0% on these
  cards; `main`'s later port is off by default and unmeasured.
- **Rejected head/kernel PR bundles** (`basalt38/pr-port2`, `cx/pr2231`): flat
  (+0.2%) or text-changing (`STRATA_DQ_MMV`).
- **Offline replay over-ranks small gains**: "Offline gains are NOT decision-grade
  below ~3%". Our `mtpcheck` numbers must be confirmed end-to-end.

## What does NOT apply

- All numbers are **HIP/ROCm/CUDA gfx1030 (2x PRO V620)**, not Vulkan on RX 6600M.
- HIP-specific switches (`STRATA_*`, `HSA_USE_SVM`, rocBLAS tables, Hyper-V/
  ROCm graph scheduling) have no direct analogue in `inferdna2`.
- `parked/*` branches are old (`src/` → `engine/src/` move) and would need porting;
  none are required for our task.

## Conclusion for current goal

No portable kernel/code from `38d1521` to adopt. Its value is confirming our
selected strategy (native MTP, minimal extra VRAM, cost-gated verification,
avoid adaptive-window and micro-reorder traps) and warning that even after a
full GPU `blk.40` draft, end-to-end A/B on our RX 6600M is the only decision-grade
test.
