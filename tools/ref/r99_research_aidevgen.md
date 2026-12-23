# r99 research — aidevgen-engine and aidevgen's Qwen4 quants

Research date: 2026-12-23 (Australia/Sydney). Read-only: no inferdna2 source was modified, no third-party binary was executed.
Method: GitHub REST API + raw files + full `main` source zip (41.2 MB) grepped locally; Hugging Face API + model cards; GGUF headers of the published models read via HTTP Range requests and parsed locally (first 20 MB of each file); the v1.2.2 Windows release zip was downloaded to temp, its SHA-256 checked, and its contents/strings inspected. Temp downloads were removed after this report.

Evidence labels used below:

- **[C]** confirmed from a primary source I read (API, source code, GGUF header, local file/manifest).
- **[V]** vendor claim (README, release notes, model card, issue reply) — not independently reproduced here.
- **[I]** inference / my assessment.

---

## 0. Bottom line

1. **What it is.** `aiddevgen-dev/aidevgen-engine` is a very new (repo created 2026-12-15), single-developer fork of **llama.cpp b12969** tuned for **Qwen4-35B-A3B**, published by the "aidevgen" company/org (maintainer GitHub account `haziqajam`). It ships a 780 MB unsigned Windows bundle (CPU + CUDA + Vulkan) and a 810 MB Linux bundle, plus a one-click `aidevgen.exe` launcher. It is not a new engine: it is llama.cpp + a large set of opt-in `AIDEV_*` changes (mostly **CPU AVX2 and CUDA**, plus graph/scheduling/CLI changes), published GGUF model recipes, and Qwen4-specific additions: **DLD** (`--dld-profile` / `--moe-experts-per-layer`, fewer experts/layer + optional layer skips), **`--mtp-override`** (swap in a companion drafter head) and **`--spec-draft-vocab`** (FR-Spec 65k draft vocabulary). Upstream llama.cpp already has `--spec-type draft-mtp` and the MoE expert cache (`--moe-cache-mib`); our local llama b13171 has both. **[C]**
2. **RDNA2 / RX 6600M.** The shipped Vulkan backend is **stock upstream llama.cpp Vulkan** (no `AIDEV_*` code in `ggml/src/ggml-vulkan`; the only commit touching it is the upstream Qwen4 PR #33626), which does detect and run **AMD RDNA2 (`AMD_RDNA2`)** and includes Qwen4 GDN / lightning-indexer shaders. But aidevgen publishes **no AMD/RDNA2 numbers**; every speed figure is one Windows machine (Ryzen 9 5900X + RTX 3060 12 GB). On that 3060, Cherry via **Vulkan is ~40 tok/s vs 59–68 via CUDA**. **It should run on the 6600M via Vulkan, but there is no evidence it beats inferdna2**, which already runs the same Qwen4 model at **40.6–41.0 ms/step (24.4–24.6 tok/s) warm** on the 6600M vs **llama.cpp b13413 Vulkan at 140.3 ms/step** in the same window. **[C]/[I]**
3. **The Qwen4 quant.** aidevgen does **not** publish a stock (censored, standard) Qwen4 GSQ-RCO IQ3_XXS. **Our existing local model is exactly `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` IQ3_XXS + `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf`** — confirmed from `S:\qwen4\qwen4-35b-iq3\.colibri-download.json` and matching file sizes. aidevgen's only GSQ-RCO-derived model is **Durian**, built from **Abiray's uncensored/abliterated** GSQ-RCO IQ3_XXS, with dense tensors re-quantized (experts unchanged). aidevgen's other models are a different family: Mango/Cherry/Kiwi from Unsloth `UD-Q4_K_M`/`UD-IQ1_S`, Ternberry from ternary Pack-of-Pups (`PTQ1_S`, custom type). All are standard GGUF and load in recent llama.cpp **except Ternberry**, which needs aidevgen-engine v1.2.2+ (custom `PTQ1_S` type 146). **[C]**
4. **Worth stealing (ranked, details in §6):**
   - **DLD expert reduction with top-8 normalization preserved**: select top-8, normalize by the top-8 sum, then compute only top-5/6 experts (`--moe-experts-per-layer`, `qwen4exp.expert_weights_norm_topk=8`). No new kernels needed; our routed MoE is 11.8 ms of a ~41 ms step, so 6→5 experts is roughly −7% to −11% decode plus fewer cache misses/uploads. Vendor KL on Durian: 0.235 (6 experts) / 0.269 (5 experts) vs base. **Needs our own quality check on GSQ-RCO IQ3_XXS.**
   - **FR-Spec 65k MTP draft vocabulary** (`draft_vocab_65536.txt`, `--spec-draft-vocab`): restricts the draft head to 65,536 of 248,070 tokens (97.82% held-out coverage). Our round-94 MTP assessment has `lm_head` at ~2.0–2.24 ms of a ~3.2–3.7 ms draft step; 65k rows would cut that to ~0.6 ms. Pairs with the batched-verify MTP plan; target verification is unchanged.
   - **Expert-cache tuning (mostly already available to us)**: `--moe-cache-mib` / `--moe-cache-cpu-share` are **already in our local llama b13171** (the 140 ms/step baseline did not use them) — test that first, zero download. Aidevgen's `docs/moe-cache.md` + `scripts/moe-cache-tune.py` (6 runs: 2 sizes × shares 0/0.5/0.95, fit upload/CPU speeds, recommend lowest share within 5% of fastest) are the tuning method. Our engine has a cache + Q4_K/Q6_K CPU-share; extending CPU-share to the IQ expert types and auto-tuning cache size/share is cheap to test.
   - **Qwen4 graph fusions/hoists**: `AIDEV_QSAHOIST` (build indexer constants once per ubatch), `AIDEV_MASK_SKIP` (skip fully masked attention spans), `AIDEV_FUSED_GATE` (sigmoid gate fusion), `AIDEV_GDN_STATE_DIRECT` (state write direct to cache cell), `AIDEV_SMALLFOLDS`, `AIDEV_IDXCACHE_MERGED` (merged hybrid index-cache K/V layout).
   - **Quant recipes**: Durian-style dense re-quant (BF16 dense → Q5_K/Q4_K) cuts dense read/VRAM; lower priority because our GSQ-RCO IQ3_XXS already scores 100.2% of base and dense BF16 was kept deliberately. Also test **BF16 ngram table** (40.96 GB, the precision ISTA benchmarked) vs our Q8_0 (21.76 GB) — 96 GB RAM can hold it.
   - **`AIDEV_RANGEKERN`** (per-range K-quant matmul, rows-outer/columns-inner, bit-identical; Q4_K/Q5_K/Q6_K/IQ4_XS) for CPU multi-token decode/verify and batched CPU prefill.
5. **Red flags:** 8-day-old one-maintainer project (199 commits, 36 stars, 1 issue, 0 PRs); custom **AIDevGen Community License** (not OSI; attribution + registration above $100k revenue; covers "quantization recipes" and model weights); **unsigned** Windows binary (SmartScreen); public source **lagged the release builds** — v1.2.1 failed to build on Linux (GCC) and v1.2.2's git tag still lacks Ternberry/auto-defaults; "findings repository now private", DLD tables / draft vocab / quant recipes were built by **private scripts** (`runs/v4/...`) not in the repo; several `AIDEV_*` modes are known broken/lossy; **no AMD/RDNA2 or Linux speed measurements**; **no Vulkan-specific optimization**; auto-on flags fire for **any** `qwen4exp` GGUF, including our GSQ-RCO model; and our own round-94 note says llama.cpp b13413 `--spec-type draft-mtp` emitted **wrong tokens on this IQ3_XXS model**, so any aidevgen MTP test on our model must verify greedy ids first. **[C]/[V]**

---

## 1. Repository and release facts

Repo: <https://github.com/aiddevgen-dev/aidevgen-engine> — description: *"llama.cpp fork tuned to run Qwen4-35B-A3B fast on consumer CPUs and GPUs, every change verified. By aidevgen."* Homepage: <https://aidevgen.org>. Default branch `main`. Language C++. Topics include `vulkan`, `cuda`, `speculative-decoding`, `mixture-of-experts`, `quantization`, `qwen`.

API facts at 2026-12-23 ([repo API](https://api.github.com/repos/aiddevgen-dev/aidevgen-engine), [contributors API](https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/contributors), [commits API](https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/commits?per_page=100)):

| Fact | Value |
|---|---|
| Created / last push | 2026-12-15T12:01:23Z / 2026-12-22T08:57:15Z |
| Stars / forks / watchers / subscribers | 36 / 2 / 36 / 1 |
| Open issues / PRs | 1 / 0 |
| Commits on `main` | 199 (contributors API: haziqajam 198, ngxson 1; the 100 most recent commits are all haziqajam) |
| License | `Other` / SPDX `NOASSERTION` → AIDevGen Community License 1.0 (`LICENSE`, `NOTICE`) |
| Base | llama.cpp **b12969** (release notes) |
| Releases | 6 in 8 days: v1.0.0 (12-15), v1.1.0 (12-16), v1.1.1 (12-16), v1.2.0 (12-17), v1.2.1 (12-21), v1.2.2 (12-22) |

Latest release: **v1.2.2 "Ternberry (ternary), a crash fix, and the drafter head on by default"** — <https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.2>, published 2026-12-22T05:53:29Z, tag `v1.2.2` → `c273d024` ([release API](https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/releases/latest)).

| Asset | Size | SHA-256 | Downloads at fetch |
|---|---|---|---|
| `aidevgen-windows-x64.zip` | 817,955,789 B (780.1 MiB) | `c581cd881dd0f38050c3dec103e1faf1d2bde5ed6604675e9218652709aacf36` | 26 |
| `aidevgen-linux-x64.tar.gz` | 849,518,894 B (810.2 MiB) | `534186325dd026f48bb1eb2f75d5fcc5d12e6b325584a06091e2ad03d33528e2` | 18 |
| `SHA256SUMS.txt` | 183 B | — | 7 |

I downloaded the Windows zip and verified its SHA-256 matches `SHA256SUMS.txt` **[C]**. The zip contains 57 entries: `aidevgen.exe` launcher, `llama-server.exe`/`llama-cli.exe`/`llama-bench.exe`/`llama-perplexity.exe` + impl DLLs, `ggml-vulkan.dll` (43.7 MB), `ggml-cuda.dll` (246 MB), `cublas64_12.dll`/`cublasLt64_12.dll` (NVIDIA redistribution), 14 `ggml-cpu-*.dll` variants, `draft_vocab_65536.txt` (382,723 B), `README-FIRST.txt`, `LICENSE`/`NOTICE`/`licenses/`. `vulkan-1.dll` is **not** shipped (comes from the GPU driver). No `ggml-hip/rocm` DLL, no OpenCL DLL. **[C]**

**Source/tag discrepancy (important).** The release notes say explicitly: *"Use the `main` branch, not the `v1.2.2` tag or GitHub's automatic 'Source code' downloads."* I verified: at tag `v1.2.2` (and `v1.2.1`), `ggml/include/ggml.h` has **no `PTQ1_S`**, and `common/aidev-defaults.cpp` is **404**; `main` at `20a02017` (2026-12-22, *"v1.2.2 source: bring the public source up to the released version"*) has both. **[C]** The `v1.2.2` tag points to a docs commit (`c273d024`), i.e. it predates the source sync.

**Source-drift incident.** Issue [#1](https://github.com/aiddevgen-dev/aidevgen-engine/issues/1) (open, 3 comments): a Linux tester found v1.2.1 fails to build with GCC 15.2 (`llama_hparams` has no member `expert_weights_norm_topk`; referenced in `llama-model.cpp` and `common/dld-profiles.cpp`, missing from the public headers). Maintainer first blamed MSVC, then corrected: *"our release builds came from our internal source, and this public copy had fallen behind it, so it failed on every compiler. `main` (`20a0201`) now has the full v1.2.2 source, and we build the public copy before every push."* **[C]** Earlier commits also show *"docs: drop links to the findings repository (now private)"* and *"docs: de-identify provenance comments for a ported sibling project"*. **[C]**

---

## 2. What is in the engine, and which parts touch which backend

The repo is a complete llama.cpp tree (`app`, `common`, `ggml`, `src`, `tools`, `conversion`, `ui`, tests, etc.) plus aidevgen-specific files. `AIDEV_*` references by directory (grep of `main` zip): **`ggml/src/ggml-cpu` 9 files; `ggml/src/ggml-cuda` 2 files; `ggml/src/ggml-opencl` 1; `src` 25; `common` 14; `tools/server` 4; `ggml/src/ggml-vulkan` 0; `ggml/src/ggml-hip` 0.** **[C]**

The only commit touching `ggml/src/ggml-vulkan` is `a34c2e07` (2026-12-03) *"model: qwen4 (#33626)"* — the upstream llama.cpp Qwen4 model PR (<https://github.com/ggml-org/llama.cpp/pull/33626>). The Vulkan backend does contain Qwen4-relevant shaders (`gated_delta_net*.comp`, lightning indexer, flash attention with coopmat1/coopmat2 paths, etc.). **[C]**

aidevgen-specific files include: `common/aidev-defaults.*`, `common/aidev-topology.*`, `common/aidev-rotation.*`, `common/dld-profiles.*`, `common/mtp-override.*`, `src/aidev-gpu-cc-check.*`, `src/aidev-isa-check.*`, `src/aidev-ramtier*`, `src/llama-mtp-override.cpp`, `src/llama-moe-cache.*`, `src/models/qwen4exp.cpp` (DLD hooks), `tools/aidevgen-launcher/` (launcher), `scripts/moe-cache-tune.py`, tests `tests/test-aidev-*`, `tests/test-dld-profiles.cpp`, `tests/test-mtp-override.cpp`. **[C]**

### Backends / GPUs

| Backend | In release? | Notes |
|---|---|---|
| CPU x86-64 | Yes, 14 variants (`ggml-cpu-x64` … `zen4`, `sapphirerapids`) | AVX2/FMA/AVX-512 paths; `AIDEV_ISA_CHECK` fail-closed CPU guard; most AIDEV kernels live here. |
| NVIDIA CUDA | Yes (`ggml-cuda.dll`, CUDA 12.9 build; sm_61…sm_120) | `AIDEV_GPU_CC_CHECK` is **CUDA-only** (looks up backend reg name `"CUDA"`); 2 files with AIDEV code. |
| Vulkan (AMD/Intel/NVIDIA) | Yes (`ggml-vulkan.dll`, 43.7 MB) | **No AIDEV code**; RDNA2 detected as `AMD_RDNA2`; RDNA3/RDNA4-specific tuning branches only; `vulkan-1.dll` from driver. |
| ROCm/HIP | **No prebuilt** | Upstream `ggml-hip` tree exists; no `AIDEV_*` there; only upstream docs build instructions (e.g. `GPU_TARGETS=gfx1030`). |
| OpenCL / SYCL / Metal / etc. | No prebuilt | Upstream tree only. |

`AIDEV_GPU_CC_CHECK` returns early when no CUDA backend is loaded, so it does **not** block a Vulkan/AMD run. `AIDEV_ISA_CHECK` is x86 CPU-only. **[C]**

### Features (and which are aidevgen additions vs upstream llama.cpp)

1. **MTP speculative decoding for Qwen4** — `--spec-type draft-mtp[,ngram-mod]`, `--spec-draft-n-min/-n-max/-p-min/-n-ubatch` (these are upstream llama.cpp; our local b13171 already has `--spec-type draft-mtp`), plus aidevgen additions: `--spec-draft-vocab FILE`, `--mtp-override FILE`, `--override-kv qwen4exp.expert_used_count=int:7`. Qwen4-35B-A3B has a built-in 1-layer MTP block (`blk.40`) and a **Dec 7, 2026 updated MTP head**; aidevgen's models include it and also publish separate `mtphead-*.gguf` companion files (Unsloth's updated head, Q4_K or Q5_K) for `--mtp-override`. **[C]**
2. **DLD speed/quality profiles** — `--dld-profile {exact,high,balanced,fast,faster,turbo,turbo_plus,extra_fast}`, implemented by setting `--moe-experts-per-layer "0-39:N,40:M"` + `--override-kv qwen4exp.expert_weights_norm_topk=int:8` (+ optional `AIDEV_DLD_SKIP_LAYERS` / `AIDEV_DLD_HEAD_SHORTLIST`). (I did not find an expansion of the acronym "DLD" in the repo; it is the project's name for these profiles.) **The key trick:** with `expert_weights_norm_topk=8` and `n_expert_used=5`, the router still selects top-8 and normalizes by the **top-8** probability sum, then keeps the first 5 experts with their original weights (dropped experts' contributions simply vanish; kept weights are **not** rescaled to sum to 1). Source: `src/llama-graph.cpp` around the `expert_weights_norm_topk` comment and `common/dld-profiles.cpp`. **[C]**
3. **FR-Spec draft vocabulary** — `--spec-draft-vocab draft_vocab_65536.txt` restricts the **MTP draft head** to 65,536 of 248,070 token ids (the shipped list: 289 mandatory control/added + 256 byte tokens, then by frequency, then by id; 100% in-sample / 97.8247% held-out coverage; built from calibration text + imatrix). `llama_model_set_draft_vocab()` gathers only those output rows for the draft. The usage guide says upstream llama.cpp has no draft-vocab support. `AIDEV_DLD_HEAD_SHORTLIST` applies the same shortlist to the **main** head for `faster`+ profiles (lossy; research-only). **[C]**
4. **MoE expert cache (upstream llama.cpp, not aidevgen-unique)** — `-cmoe`/`--cpu-moe`, `--moe-cache-mib N`, `--moe-cache-cpu-share F`, `--lazy-mode on|off`, `-lm none`, `--cache-ram`. `src/llama-moe-cache.cpp` is **backend-agnostic**: it keeps host-resident experts in a per-device cache, uses host slot maps copied to the device, and a copy callback uploads missing experts; `cpu_share` lets the CPU compute a share of misses. The launcher sizes it as `min(7488, floor(0.6 × free VRAM MiB))`. **Our local `S:\qwen4\llama` build 13171 already exposes `--moe-cache-mib` and `--moe-cache-cpu-share`**, and `docs/moe-cache.md` reads like upstream llama.cpp documentation. **[C]**
5. **CPU kernels / scheduling** — `AIDEV_RANGEKERN` (per-range K-quant matmul for decode batches; Q4_K/Q5_K/Q6_K/IQ4_XS; rows-outer, columns-inner, weight decode reused across columns, **bit-identical** to the scalar/vec_dot path; idea from ik_llama.cpp), `AIDEV_HC_FAST`, `AIDEV_FUSED_MOE`, `AIDEV_MERGE_UP_GATE`, `AIDEV_REPACK_IQ`/`_UNSAFE` (experimental; known garbage output), `AIDEV_EXPERT_CHUNK`, `AIDEV_ROWSPLIT`, `AIDEV_AUTO_TOPOLOGY`, `AIDEV_DELTANET_F16`, `AIDEV_RAM_TIER`, `AIDEV_EXPERT_PREFETCH`, `AIDEV_HEAD_NOREPACK`, `AIDEV_IDXCACHE_MERGED`, `AIDEV_SPEC_GATE`/`AIDEV_ADAPTIVE_PMIN`/`AIDEV_SPEC_PMIN_NEXT`, etc. **[C]**
6. **Qwen4 graph-level fusions/hoists** — `AIDEV_FUSED_GATE` (sigmoid-then-multiply output gate for GDN/QSA), `AIDEV_FUSED_GDN`, `AIDEV_GDN_STATE_DIRECT` (write GDN recurrent state straight into its cache cell), `AIDEV_SMALLFOLDS` (GDN RMS_NORM+SCALE), `AIDEV_QSAHOIST` (build QSA indexer weight-scale/keep-mask once per ubatch, reuse across layers), `AIDEV_MASK_SKIP` (skip dot-product work for fully masked attention spans), `AIDEV_SKIP_EMPTY` (skip zero-element ops from MTP replay), `AIDEV_HC_FAST` (hoist hyper-connection combine index math). **[C]**
7. **Undocumented experimental flags** — `AIDEV_PREFILL_EXPERTS=K` / `AIDEV_PREFILL_MIN_TOKENS=M` (default M=8) in `src/models/qwen4exp.cpp`: for graphs with more than M tokens (i.e. prompt processing), use K routed experts in trunk layers while MTP keeps its own count. Not in README/usage/cards; only in source. **[C]**
8. **Ops / UX** — `aidevgen.exe` launcher (hardware detect, model choice, `--force cpu-kiwi|cpu-mango|cpu-lowram|cuda-cherry|vulkan-cherry`, `--benchmark` → `aidevgen-benchmark.txt`, `--threads`), `-hf` model download into the shared HF cache, `--jinja`, `--reasoning-effort`, `--version`, `--cache-ram`, `--lazy-mode`, `-nr`, `-fa on`, `-ub 1024`. **[C]**

**v1.2.2 auto-defaults:** for any GGUF whose `general.architecture == "qwen4exp"`, `common/aidev-defaults.cpp` auto-sets 13 flags: `AIDEV_RANGEKERN`, `AIDEV_HC_FAST`, `AIDEV_FUSED_GATE`, `AIDEV_GDN_STATE_DIRECT`, `AIDEV_SKIP_EMPTY`, `AIDEV_SMALLFOLDS`, `AIDEV_QSAHOIST`, `AIDEV_MASK_SKIP`, `AIDEV_AUTO_TOPOLOGY`, `AIDEV_SPEC_GATE`, `AIDEV_EXPERT_CHUNK`, `AIDEV_FUSED_GDN`, `AIDEV_ROWSPLIT` — unless the user already set them. This applies to **our GSQ-RCO IQ3_XXS too**, since it is `qwen4exp`; the usage guide notes this also sets `AIDEV_SPEC_GATE=1` on GPU runs (open question; try `AIDEV_SPEC_GATE=0`). **[C]**

---

## 3. Published performance claims, and independent evidence

### Vendor numbers (all on one Windows machine: Ryzen 9 5900X, 64 GB RAM, RTX 3060 12 GB; **[V]**)

| Model | CPU | GPU | Notes |
|---|---|---|---|
| **Mango** (CPU finalist) | 19.5–20.3 tok/s (ik+MTP); ~22 tok/s production; launcher default 24.43 → 28.57 (+16.9%, v1.2.2) | 58.7 plain / 76.9 with `balanced`+override | 34 GB; from Unsloth UD-Q4_K_M; dense Q4_K (+hc Q5_K), experts untouched |
| **Cherry** (GPU finalist) | 13.65 tok/s (no gain) | 59–68 CUDA; 64.8–68.1 max-speed; 73.1 → 77.8 (+6.5%); **~40 tok/s via Vulkan** on the same 3060 | 31 GB; experts lowered one k-quant level vs UD-Q4_K_M; dense untouched |
| **Kiwi** (1-bit) | 21.50 production / 16.85 plain | 70.5 plain / 89.8 with profile+override | 21 GB; from Unsloth UD-IQ1_S; IQ1_S/IQ2_XXS/IQ1_M/IQ2_XS experts |
| **Durian** (uncensored) | 20.54 plain (card Results); the DLD table's own "plain" baseline gives 23.7 exact (+8.4%), 25.4 balanced (+15.1%), 28.5–32.9 faster/turbo/turbo_plus (up to +48%) | 58.6 plain; 64.7 balanced; 72.6 turbo; +9.1% from `--mtp-override` alone, +19.3% stacked with balanced | 27 GB; from Abiray GSQ-RCO IQ3_XXS; dense re-quantized Q5_K/Q4_K, head Q3_K, MTP Q4_K; experts unchanged; ~10.7 GB peak VRAM; ~16.7 GB RAM with `--lazy-mode on` |
| **Ternberry** (ternary) | 24.6–24.8 all experts; 26.7–28.7 balanced | 56.3–56.9 (RTX 3060, CUDA; Vulkan untested) | 17.3 GB; PTQ1_S (2.25 bpw experts) + Q2_0 ngram; KL 0.586 vs base; peak RAM 13.4–13.6 GB CPU; 12.7 GB RAM / 10.5–10.7 GB VRAM GPU |

Other vendor facts: MTP `--mtp-override` on Durian: **+9.4% CPU, +9.1% GPU** (same acceptance ~75%, more tokens per round); CPU Mango speed journey 10.66 plain → 13.66 (+MTP) → 15.25 (ik+MTP) → 18.55 (Lemon) → 19.5–20.3 (Mango). `--dld-profile` on Durian CPU: exact 23.7 (+8.4% vs plain), high 25.1 (+14.3%), balanced 25.4 (+15.1%), fast 26.5 (+20.3%), faster/turbo/turbo_plus 28.5/31.4/32.9 (up to +48%), `extra_fast` 51–59 but **loops** (known broken). GPU: exact 57.6 (−1.7%, noise), high 61.4 (+4.7%), balanced 64.7 (+10.5%), fast 65.8 (+12.2%), turbo 72.6 (+23.9%). KL vs base (exact/balanced): Mango 0.099/0.195; Cherry 0.092/0.186; Kiwi 0.302/0.343; Durian 0.201/0.269; Ternberry 0.586/0.651. **[V]**

**Hardware caveat in the release notes itself:** *"Every speed and accuracy number this project publishes … was measured on the Windows build, on exactly one machine: a Ryzen 9 5900X … + RTX 3060 (12 GB, sm_86). … its speed and output quality on any other hardware are unmeasured."* *"The Linux build has no speed measurements at all."* **[V]**

### Independent third-party data (issue #1; tester `willowmerestudios`, Dual Xeon E5-2680 v4, 62 GB, Tesla P100 16 GB; **[C]**)

Model: `Qwen4-35B-A3B-UD-IQ3_XXS` (Unsloth dynamic quant, 26.75 GiB). CPU-only `llama-bench -ngl 0 -p 128 -n 64 -r 2`, 28 threads:
- baseline: pp128 40.87 ± 4.89, tg64 7.73 ± 0.01
- `AIDEV_AUTO_TOPOLOGY=1` only: 43.83 ± 1.26 / 8.53 ± 0.02 (**+10.3%**)
- 9-flag prod stack: 44.72 ± 0.11 / 9.34 ± 0.04 (**+20.8%**)
- 9-flag + `AIDEV_FUSED_MOE` + `AIDEV_MERGE_UP_GATE`: 42.96 ± 5.04 / 8.05 ± 0.10 (**−13.8% vs 9-flag**)
- 14 threads baseline 24.03 / 6.28; 9-flag+fuse/merge 28.55 / 6.41 (+2.1%)

Hybrid GPU (`--n-gpu-layers 99 --n-cpu-moe 38 --spec-type draft-mtp --spec-draft-n-max 2`): aidevgen v1.2.0 + 9-flag stack was **6.2%–18.9% slower on decode than a newer upstream llama.cpp (ggml 1.3.0)**; only `AIDEV_QSAHOIST` and `AIDEV_RANGEKERN` fired on CPU, the other ops moved to CUDA. On upstream, `--numa distribute` beat default: AVG tg 22.94 → 27.14 (+18.3%), AVG pp 30.67 → 48.29 (+57.5%). Also the v1.2.1 Linux build break above. **[C]**

This is consistent with the code: the AIDEV speed work is CPU/CUDA; a hybrid GPU run mostly exercises upstream llama.cpp.

### Our own baseline (for comparison; local docs)

- inferdna2 Qwen4-35B-A3B GSQ-RCO IQ3_XXS on RX 6600M: **40.6–41.0 ms/step (24.4–24.6 tok/s) warm**, cold 50.5–55.0 ms/step (18.4 tok/s); warm 5-token prompt 227.9–229.8 ms; profile: `gdn_ffn 25.2`, `qsa_proj 2.83`, `qsa_host 0.7`, `ffn 2.0`, `moe 11.8`, `head 2.24`, `ple 1.0` ms (`docs/M6_RESULTS.md` §2.97, `tools/ref/round93_handoff.md`).
- Same-window llama.cpp b13413 GPU (`-ngl 99` or user `-ngl 42 -ot "blk.11..40 ffn exps=CPU"`; **no expert cache**): cold prompt 433–444 ms/tok, decode **140.3 ms/step**; warm prompt 64.4–65.8 ms/tok, decode 140.1–140.3 ms/step. inferdna2 is **3.42–3.45× faster on decode**, 4.7–5.8× on cold prompt. (The binary currently in `S:\qwen4\llama` reports build **13171**, commit `88405c1af`; round-93 docs cite b13413. Both have `--moe-cache-mib` / `--moe-cache-cpu-share` / `--spec-type draft-mtp`; b13171 does **not** have `--dld-profile`, `--moe-experts-per-layer`, `--mtp-override`, `--spec-draft-vocab` or `expert_weights_norm_topk`.)
- So aidevgen's Vulkan build (older b12969 + features) starts from the same llama.cpp family that is currently ~3.4× slower than inferdna2 on this model/GPU. Its `-cmoe --moe-cache-mib`, DLD and MTP could narrow that gap; whether it beats inferdna2 is unmeasured. **First test the cache on our existing local llama b13171 (zero download), then aidevgen for DLD/FR-Spec/mtp-override.** **[I]**

---

## 4. Hugging Face: the aidevgen org and the Qwen4 quants

### 4.1 aidevgen org

`https://huggingface.co/api/models?author=aidevgen&limit=100&full=true` returns **10 models**, all Qwen4-35B-A3B GGUF, created 2026-12-15/21, last modified 2026-12-22. Full-text search `https://huggingface.co/api/search/full-text?q=aidevgen&type=model&limit=50` returns **11 hits**: those 10 plus an unrelated `AIdegenx/Retro-Anime-Style-V1`. **No Qwen3 / Qwen3.5 models, no datasets/spaces found under `aidevgen`** (datasets/spaces API returned 401; the full-text model index shows nothing else). **[C]**

| Repo | Files (bytes) | Total | Quant census (from GGUF header; **[C]**) | Base / notes |
|---|---|---|---|---|
| [`aidevgen/Mango-Qwen4-35B-A3B-GGUF`](https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF) | shard1 22,577,152,064; shard2 11,520,258,240; `mtphead-…-Q5_K.gguf` 1,685,523,936 | 34.10 GB | Q4_K 299, Q5_K 228, IQ4_XS 16, Q6_K 8, BF16 24, F32 335, F16 1; experts: IQ4_XS 16 / Q4_K 48 / Q5_K 51 / Q6_K 8; shard2 `per_layer_token_embd` **IQ4_NL** | Unsloth UD-Q4_K_M; dense re-quantized Q4_K (hc Q5_K), experts untouched. CPU finalist. |
| [`aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF`](https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF) | shard1 19,621,019,712; shard2 11,520,258,240; `mtphead-…-Q5_K.gguf` 1,685,523,936 | 31.14 GB | Q3_K 48, Q4_K 48, IQ3_S 16, Q5_K 26, Q8_0 413, BF16 24, F32 335, F16 1; experts: IQ3_S 16 / Q3_K 48 / Q4_K 48 / Q5_K 11; shard2 IQ4_NL | Unsloth UD-Q4_K_M; experts one k-quant lower, dense untouched. GPU finalist. |
| [`aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF`](https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF) | shard1 9,634,832,448; shard2 11,520,258,240; `mtphead-…-Q4_K.gguf` 1,578,429,920 | 21.16 GB | IQ1_S 48, IQ2_XXS 48, IQ1_M 16, Q4_K 348, IQ2_XS 8, IQ4_NL 1, Q5_K 82, BF16 24, F32 335, F16 1; experts: IQ1_S 48 / IQ1_M 16 / IQ2_XXS 48 / IQ2_XS 8 / Q4_K 3; shard2 IQ4_NL | Unsloth UD-IQ1_S; dense Q4_K (+hc Q5_K), never-raise; experts byte-identical. Low-RAM. |
| [`aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF`](https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF) | shard1 15,872,835,904; shard2 11,520,258,240; `mtphead-…-Q4_K.gguf` 1,578,429,920 | 27.39 GB | IQ3_S 45, IQ4_XS 56, IQ2_S 20, IQ2_XXS 11, IQ2_XS 9, IQ3_XXS 7, Q5_K 352, Q4_K 47, IQ1_M 2, BF16 24, Q3_K 1, F32 335, Q8_0 2; experts: IQ3_S 45 / IQ4_XS 26 / IQ2_S 20 / IQ2_XXS 11 / IQ2_XS 9 / IQ3_XXS 7 / IQ1_M 2 / Q4_K 3; shard2 IQ4_NL | **Abiray GSQ-RCO IQ3_XXS (uncensored/abliterated)**; dense re-quantized Q5_K/Q4_K; head Q3_K; MTP Q4_K; experts unchanged; `general.quantized_by=Abiray`. |
| [`aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF`](https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF) | shard1 11,529,304,768; shard2 5,760,129,216 | 17.29 GB | **PTQ1_S 120** (32.2 B elements, 89.74%), Q5_K 352, Q4_K 47, IQ4_XS 30, Q8_0 23, Q3_K 1, F32 336, BF16 2; shard2 `per_layer_token_embd` **Q2_0**; `general.file_type=129` | LoyalAI Pack-of-Pups → DogukanUrker PTQ1_S repack; custom type 146; **not stock-compatible**; no Vulkan test; KL 0.586. |
| [`Lemon`](https://huggingface.co/aidevgen/Lemon-Qwen4-35B-A3B-GGUF), [`Lime`](https://huggingface.co/aidevgen/Lime-Qwen4-35B-A3B-GGUF), [`Yuzu`](https://huggingface.co/aidevgen/Yuzu-Qwen4-35B-A3B-GGUF), [`Pomelo`](https://huggingface.co/aidevgen/Pomelo-Qwen4-35B-A3B-GGUF), [`Citron`](https://huggingface.co/aidevgen/Citron-Qwen4-35B-A3B-GGUF) | 34.34 / 27.79 / 34.05 / 34.31 / 28.01 GB | — | research variants; tags `superseded`, `failed-quality-gate`, `not-chosen`; no mtphead; not recommended for production | same Qwen4 base; kept for transparency |

Downloads at fetch: Mango 3453, Kiwi 3580, Lemon 2565, Lime 2484, Yuzu 2412, Pomelo 2364, **Durian 6723**, Cherry 3362, Citron 2638, Ternberry 812 (~30.4k total; likes 0–3). **[C]**

### 4.2 GSQ-RCO and what our local Qwen4 model actually is

- **GSQ** = Gumbel-Softmax Quantization; **RCO** = Riemannian Constrained Optimization (<https://arxiv.org/abs/2604.18556>, <https://arxiv.org/abs/2605.00649>). GSQ learns per-coordinate grid assignments + per-group scales for low-bit scalar quantization; RCO assigns a quantization type to each tensor under a size budget. The result is **standard GGUF** with a non-uniform per-tensor type mix. IQ builds: IQ2_S 2.75 bpw, Q2_K_XL 3.00, **IQ3_XXS 3.25**, IQ3_S 3.50; K builds: Q3_K_XXS 3.00, Q3_K 3.50, Q3_K_XL 4.00, Q4_K_S 4.50. Repo: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF>. **[C]**
- **ISTA-DASLab IQ3_XXS** (`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`, 15,537,914,144 B): 911 tensors; experts are **not** mostly IQ3_XXS — IQ3_S 66 tensors, IQ2_S 22, IQ2_XXS 11, IQ3_XXS 10, IQ2_XS 9, IQ1_M 2, Q4_K 3; dense: Q5_K 37, Q4_K 28, Q8_0 280, BF16 78 (573 M elems), Q6_K 10, IQ4_XS 20, F32 335; `token_embd` BF16, `output` Q6_K, `blk.40` Q4_K + BF16 indexer + F32. Shard 2 is the **20.5 B-parameter n-gram table** (`per_layer_token_embd.weight` [128, 160,003,584]): `ngram/…-Q8_0.gguf` 21,760,487,616 B or `ngram/…-BF16.gguf` 40,960,917,696 B; one table serves every build. `mmproj-…-BF16.gguf` 902,822,048 B. **[C]**
- **Our local model is exactly that**: `S:\qwen4\qwen4-35b-iq3\.colibri-download.json` says `repo: ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, files `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` (15,537,914,144 B), `ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf` (21,760,487,616 B), `mmproj` (902,822,048 B), completed 2026-12-22; local shard2 is the Q8_0 table renamed `…-00002-of-00002.gguf`. Sizes match current ISTA files; the current ISTA file includes the **Dec 7 MTP head** (`blk.40` Q4_K + BF16 indexer). **[C]**
- **Abiray's uncensored splice** (`Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF`): IQ3_XXS shard1 16,343,220,576 B; ngram in `ngram/` (Q8_0 21,760,487,616 B / IQ4_NL 11,520,258,240 B); 78/911 tensors modified in layers 8–33; experts IQ3_S 45 / IQ4_XS 26 / IQ2_S 20 / IQ2_XXS 11 / IQ2_XS 9 / IQ3_XXS 7 / IQ1_M 2 / Q4_K 3; dense Q5_K/Q4_K/Q6_K/Q8_0/BF16/F32; **standard GGUF**; card says it loads in upstream llama.cpp, KoboldCpp, LM Studio, PolyStrata, Ollama (pair shard1 + a renamed `ngram` file). **[C]**
- **Durian** is aidevgen's re-quantization of Abiray's IQ3_XXS: dense tensors (the 78 modified + other always-read ones) re-quantized to mostly Q5_K (352 tensors), Q4_K 47, IQ4_XS 56, output Q3_K, MTP Q4_K, 2×Q8_0; experts kept from Abiray (45 IQ3_S, 26 IQ4_XS, 20 IQ2_S, 11 IQ2_XXS, 9 IQ2_XS, 7 IQ3_XXS, 2 IQ1_M, 3 Q4_K). Shard1 14.78 GB vs Abiray 16.34 GB; shard2 in Durian's repo is the IQ4_NL table (11.52 GB). **[C]**
- **Unsloth `UD-IQ3_XXS`** (what the issue-#1 tester used; 26.75 GiB): shard1 17,214,963,808 + shard2 11,520,258,240; experts IQ3_XXS 48 / IQ3_S 40 / IQ4_XS 24 / Q4_K 11; dense Q6_K 31, Q8_0 382, Q4_K 14, BF16 24, F32 335, F16 1; token_embd IQ4_NL; shard2 IQ4_NL. Not what is local in `S:\qwen4\qwen4-35b-iq3`. **[C]**

### 4.3 Compatibility with other runtimes

- **Mango / Cherry / Kiwi / Durian**: standard GGUF, `general.architecture = qwen4exp`, standard ggml types; cards say they load wherever Unsloth's originals load; metadata still records `quantized_by = Unsloth` or `Abiray`. Need a recent llama.cpp with Qwen4 support (upstream PR #33626). Our inferdna2 already handles the type mix of GSQ-RCO IQ3_XXS (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL/IQ3_XXS/IQ3_S/IQ2_S/IQ2_XXS/IQ2_XS/IQ1_M/BF16/F32; rounds 22/49/51/52). Durian's expert types are a subset, but it adds a **Q3_K output head** (`output.weight`) and Cherry uses **Q3_K experts** — verify the qwen4exp head/expert dispatch covers Q3_K before assuming those load; Mango/Kiwi use only types already covered (Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ1_S/IQ2_XXS/IQ1_M/IQ2_XS). **[C]/[I]**
- **Ternberry**: **custom** `PTQ1_S` (ggml type 146) + `general.file_type=129`; stock llama.cpp/ik_llama.cpp do not know the type; requires aidevgen-engine v1.2.2+ (or a PTQ1_S-capable fork such as PrismML/DogukanUrker). Not usable by inferdna2 without implementing PTQ1_S + Hadamard transforms. No Vulkan test; no GPU numbers except CUDA. **[C]**
- **`mtphead-*.gguf`**: **not standalone models** — they contain only `blk.40.*` tensors plus Q8_0 `output.weight`/`token_embd.weight`; used only by aidevgen's `--mtp-override` (which copies `blk.40.*` into the model at load; the companion's output/token_embd are ignored). Type must match the model's `blk.40` tensors. Mango/Cherry use Q5_K heads; Kiwi/Durian use Q4_K. **Our GSQ-RCO `blk.40` is Q4_K (+BF16/F32), so a Q5_K head would type-mismatch; the Q4_K head would match but is the same Dec 7 head we already have** (ISTA README: current files include the Dec 7 MTP weights; old files can be patched with `mtp-patch/patch_mtp.py`). **[C]**
- **`--dld-profile`, `--mtp-override`, `--spec-draft-vocab`, `-cmoe --moe-cache-mib`**: the first three are aidevgen-fork features; upstream llama.cpp will not recognize them (usage guide says "other engines ignore them entirely (they won't even recognize the flags)" — in practice an unknown flag is an error). `--moe-cache-mib` is in this fork; our local llama b13413 may or may not have it. **[C]**
- **Download commands** (from cards / ISTA card):
  ```bash
  # our current model (already local at S:\qwen4\qwen4-35b-iq3)
  hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
    --include "*IQ3_XXS*.gguf" "ngram/*Q8_0*" --local-dir .
  # then link ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf as ...-00002-of-00002.gguf

  # aidevgen models
  hf download aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF --local-dir .
  hf download aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF --local-dir .
  # official engine
  # https://github.com/aiddevgen-dev/aidevgen-engine/releases/download/v1.2.2/aidevgen-windows-x64.zip
  ```
  **[C]**

---

## 5. RDNA2 / RX 6600M feasibility

**Vulkan support is real but stock and untuned for RDNA2.** `ggml/src/ggml-vulkan/ggml-vulkan.cpp` detects AMD architecture from `VK_EXT_subgroup_size_control` / `VK_AMD_shader_core_properties` / integer-dot / float8 extensions: RDNA2 is the fallback for `maxSubgroupSize==64 && minSubgroupSize==32` when not RDNA1/RDNA3/RDNA4 (`AMD_RDNA2`). RDNA3/RDNA4 get extra branches (e.g. `rdna` tile/FA paths, `AMD_RDNA4` compact KV); RDNA2 falls into generic / "old AMD Windows" paths (`AMD_GCN || AMD_RDNA1 || AMD_RDNA2`). Cooperative-matrix paths are only enabled when the driver exposes `VK_KHR_cooperative_matrix`; RDNA2 has no matrix cores, so expect the scalar/non-coopmat path. **[C]** (RDNA2 hardware limitation is general knowledge; the code shows the architecture gating.)

**Launcher thresholds** (source `tools/aidevgen-launcher/launcher-core.cpp`): `CHERRY_MIN_VRAM = 7680 MiB` compared against **total** VRAM, `CHERRY_MIN_RAM = 23.5 GiB`; cache = `min(7488, floor(0.6 × free VRAM))`. An RX 6600M (8 GB, ~8192 MiB total, 96 GB RAM) **nominally qualifies** for Cherry-on-Vulkan if Vulkan reports the discrete GPU and ≥ 7.5 GiB total; integrated GPUs are excluded; otherwise the launcher falls back to CPU (Mango if ≥ 39 GiB RAM). Note the release notes say the auto-pick ignores cards with "< 7.5 GiB of **free** VRAM", while the code compares **total** VRAM — a doc/code discrepancy. Manual `-dev Vulkan0` avoids the auto-pick entirely. **[C]**

**Model fit on 8 GB VRAM + 96 GB RAM:** Cherry/Mango/Durian use `-cmoe` (routed experts in host RAM) + `--moe-cache-mib N` (hot experts in VRAM); `-ot per_layer_token_embd.weight=CPU` keeps the 20.5 B n-gram table in RAM; `-lm none --lazy-mode off` loads weights into anonymous RAM (not mmap). For our GSQ-RCO IQ3_XXS: 15.54 GB shard1 + 21.76 GB Q8_0 ngram + ~1.15 GB BF16 dense + head; with 96 GB RAM this fits easily (plus 8 GB default prompt cache; use `--cache-ram 0` if tight). For Cherry: 31 GB total, experts in RAM; ~20 GB RAM + ~8 GB VRAM. **So: yes, it can run.** **[C]/[I]**

**Performance expectation on the 6600M: unmeasured, and likely not a win over inferdna2.** Evidence:
- aidevgen has **no AMD/RDNA2 benchmark**; Vulkan is only reported as "Cherry on Vulkan PASS" (loaded and answered a real chat) and **~40 tok/s on the RTX 3060** vs 59–68 CUDA.
- RTX 3060 has ~360 GB/s vs RX 6600M ~224 GB/s, and RDNA2 lacks WMMA/coopmat; a 6600M Vulkan figure would likely be well below 40 tok/s for Cherry, and prefill/GEMM would be hurt most.
- Our own llama b13413 Vulkan on this exact model/GPU was **140 ms/step (~7 tok/s)** with `-ngl 99`/`-ngl 42 -ot` (**no expert cache**), vs inferdna2 **40.6–41 ms/step (~24.4 tok/s)**. Aidevgen's `-cmoe --moe-cache-mib` + DLD + MTP + expert cache are the only things that could close that; the cache alone could be a large effect because llama's 140 ms/step was with expert spill. **The cache is already in our local llama b13171**, so test that first (zero download) before downloading aidevgen (§6.2). This is exactly the experiment worth running.
- AIDEV CPU kernels do not apply on Vulkan; `AIDEV_*` graph-level flags may or may not help, and aidevgen explicitly says GPU gains are CUDA-measured. **[C]/[I]**

**Kernel source / RDNA2 kernels:** full engine source is public on `main` (and the AIDEV kernels are readable), but there are **no RDNA2/Vulkan kernels**; `AIDEV_RANGEKERN`, `HC_FAST`, etc. are CPU; PTQ1_S CUDA mmvq/dequant/get_rows are CUDA. The Vulkan Qwen4 shaders are upstream. So there is nothing RDNA2-specific to steal from aidevgen's kernel code; the stealable parts are model/recipe/scheduling/speculation ideas. **[C]**

---

## 6. What is worth trying for inferdna2

### 6.1 Ranked ideas

**A. DLD-style expert reduction with top-8 normalization preserved (best value/effort).**
- Mechanism (source-confirmed): `--moe-experts-per-layer "0-39:N,40:M"` sets per-layer `n_expert_used`; `qwen4exp.expert_weights_norm_topk=8` makes `build_moe_ffn` select top-8, normalize by the top-8 probability sum, then keep the first N experts with those weights (`src/llama-graph.cpp`, `src/models/qwen4exp.cpp`). This avoids the distortion of renormalizing top-5 to sum to 1.
- Profiles: `exact` 8 trunk / 4 MTP; `high` 6/4; `balanced` 5/4; `fast` 4/4; `faster` 3/4 + head shortlist; `turbo` 2/4 + skip layers 9,12 + shortlist; `turbo_plus` 2/4 + skip 7,9,12,34; `extra_fast` 2/2 + many skips (broken). All set `norm_topk=8`.
- Expected on our 6600M: `moe` is 11.8 ms of ~41 ms; 6 experts ≈ −25% routed work (~−3 ms, ~7%); 5 experts ≈ −37.5% (~−4.4 ms, ~10%), plus fewer expert-cache misses/uploads. Prefill also benefits. MTP layer (if/when MTP) can use 4 experts.
- Risk: quality. Vendor KL vs base on Durian (abliterated): high 0.235, balanced 0.269; on Mango/Cherry: 0.195/0.186 balanced. Our GSQ-RCO IQ3_XXS is already 3.25 bpw / 100.2% base recovery, so dropping 2–3 experts may cost more. Start with **6 experts (high)** and measure KL/PPL vs current; keep opt-in; `exact` is a no-op for trunk (except MTP layer 4 experts).
- Also `AIDEV_PREFILL_EXPERTS=K` / `AIDEV_PREFILL_MIN_TOKENS=M`: fewer experts for prompt tokens (>M), e.g. 4–6 for prefill; same quality tradeoff on prefill positions; not documented by aidevgen — measure.

**B. FR-Spec 65k draft vocabulary for the MTP plan.**
- Our round-94 plan already expects ~1.2–1.35× greedy decode from MTP once batched verify exists; draft step ~3.2–3.7 ms, of which `lm_head` ~2.0–2.24 ms (shared `output.weight`, Q6_K, 248,320 rows).
- `draft_vocab_65536.txt` (in the v1.2.2 zip, 382,723 B) lists 65,536 of 248,070 tokens; 97.8247% held-out coverage. Restricting the draft head to those rows cuts the draft head to ~26.4% (~0.6 ms), saving ~1.4–1.6 ms per draft step (~40% of draft cost); with k=3 drafts ~4.5 ms/round. Target verify is full-vocab, so final output is unchanged; only acceptance for out-of-vocab tokens (2.2%) drops to zero.
- Implementation: add an optional draft-vocab row list + draft-only gather/head (like `output_dft`/`AIDEV_DLD_HEAD_SHORTLIST`); build the list from our calibration text or reuse aidevgen's list (it is part of AIDevGen materials — attribute/check license; rebuilding from Qwen tokenizer + frequency is easy). Also consider `draft-mtp,ngram-mod` (MTP + n-gram) since our engine already has prompt-lookup.
- Caution: our round-94 note says llama.cpp b13413 `--spec-type draft-mtp` emitted **wrong tokens** on this GSQ-RCO IQ3_XXS (both `-ngl 0` and `-ngl 42`), so any aidevgen MTP test on our model must compare greedy ids against no-spec first. Aidevgen's own MTP claims are on their models (Mango/Cherry/Kiwi/Durian), where verification is claimed exact.

**C. Expert-cache tuning / CPU-share (mostly already available to us).**
- `--moe-cache-mib N` and `--moe-cache-cpu-share F` are **already in local llama b13171** (help confirmed; `llama-common.dll` strings) — the 140 ms/step baseline did not use them. `scripts/moe-cache-tune.py` (from aidevgen's `docs/moe-cache.md`, which reads like upstream llama.cpp doc) starts the server 6 times (2 cache sizes × shares 0/0.5/0.95), fits upload/CPU speeds, predicts t/s, recommends the lowest share within 5% of fastest. `-cmoe --moe-cache-mib N` cache is backend-agnostic (Vulkan included).
- Our engine: per-layer LRU + hot-protect + CPU-share for Q4_K/Q6_K; Qwen4 cache 2887 MiB (64 slots), 96 slots failed a 4.23 GiB allocation (round 88). Extending CPU-share to the IQ expert types and auto-tuning cache size/share is a cheap experiment if upload/PCIe is a meaningful part of the 11.8 ms `moe`. Also check whether a larger cache now fits after other memory changes (e.g. 4 GiB, or `--moe-cache-cpu-share` for misses).

**D. Qwen4 graph fusions/hoists (low risk, likely small–medium).**
- `AIDEV_QSAHOIST`: build QSA indexer weight-scale/keep-mask constant tensor once per ubatch, reuse across layers (was per-layer) — likely most useful for prefill / long context.
- `AIDEV_MASK_SKIP`: skip dot-product work for attention spans a prescan shows fully masked — useful for QSA sparse attention / causal spans.
- `AIDEV_FUSED_GATE`: fuse sigmoid-then-multiply output gate (GDN + QSA output) into one node; `AIDEV_GDN_STATE_DIRECT`: write GDN state directly into cache cell; `AIDEV_SMALLFOLDS`: fuse GDN RMS_NORM+SCALE; `AIDEV_IDXCACHE_MERGED`: merge hybrid index-cache K/V layout for this model.
- These are graph-level (not backend-specific), so they are conceptually portable to our shader pipeline; aidevgen measured them mostly on CPU/CUDA, so treat gains as hints.

**E. Quant/ngram options.**
- **BF16 ngram table** (40,960,917,696 B) vs our Q8_0 (21,760,487,616 B): ISTA recommends BF16 and measured all its benchmark results with it; Q8_0 was not benchmarked by ISTA. With 96 GB RAM, 15.54 GB shard1 + 40.96 GB ngram ≈ 56.5 GB fits (plus OS/cache). Our `ple_embedding` currently gathers Q8_0 rows (136 B/row); BF16 rows are 256 B/row and the gather is tiny (16 rows/token). Test PPL/KL on our model; keep Q8_0 if no gain.
- **Dense re-quant (Durian recipe)**: our GSQ-RCO IQ3_XXS has 78 BF16 dense tensors (~1.15 GB) + 1.02 GB BF16 token_embd; Durian re-quantizes dense to mostly Q5_K/Q4_K and shrinks shard1 16.34→14.78 GB. This could cut dense read/VRAM, but our model's 78 BF16 tensors were kept for quality (100.2% base); only test if dense bandwidth is shown to matter (`gdn_ffn`/`qsa_proj` share). Lower priority.
- **Quant recipe as a product**: Mango's dense Q4_K(+hc Q5_K) / Cherry's expert-lowering are tuned for their base; not obviously better than our GSQ-RCO IQ3_XXS. Cherry/Mango/Durian are useful as **test inputs** (MTP head, DLD, qwen4exp edge cases), not as a replacement.

**F. CPU kernels (only if CPU path matters).**
- `AIDEV_RANGEKERN` (rows-outer/columns-inner, weight decode reused across activation columns, bit-identical; Q4_K/Q5_K/Q6_K/IQ4_XS) is directly applicable to multi-token CPU decode/verify and batched CPU prefill. Our Muse CPU already has tiled IQ3_XXS×Q8_K GEMM; Qwen4 CPU backend is not the primary path, so low priority.
- `AIDEV_FUSED_MOE` / `AIDEV_MERGE_UP_GATE`: issue #1 saw −13.8% on dual Xeon vs the 9-flag stack; don't adopt blindly.
- `AIDEV_REPACK_IQ`/`_UNSAFE`: known garbage; avoid.

### 6.2 Concrete low-cost experiment on the 6600M (using our existing model)

**Step 0 (zero download):** the local `S:\qwen4\llama` build 13171 already has `--moe-cache-mib`, `--moe-cache-cpu-share` and `--spec-type draft-mtp`; the 140 ms/step baseline used none of them. Try `llama-server.exe` (or `llama-completion.exe`) with `-ngl 99`/`-ngl 42 -ot` **plus** `-cmoe --moe-cache-mib 4300 --moe-cache-cpu-share 0` (and a cache-size/share sweep). If that alone closes most of the 140 → 41 ms gap, aidevgen's unique delta is just DLD/FR-Spec/mtp-override/AIDEV kernels/models.

**Step 1 (aidevgen for the unique bits):** download the 780 MB v1.2.2 Windows zip to a temp dir, verify SHA-256 `c581cd88…`, extract, and run its `llama-server.exe` against the **existing** `S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` + Q8_0 ngram (no new 30 GB download). Suggested first command (adapt cache to free VRAM):

```bat
llama-server.exe -m S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf ^
  -dev Vulkan0 -ngl 99 -ot "per_layer_token_embd.weight=CPU" -lm none --lazy-mode off -nr --jinja -np 1 ^
  -c 8192 -t 8 -fa on -ub 1024 ^
  -cmoe --moe-cache-mib 4300 --moe-cache-cpu-share 0
```

Compare against inferdna2's 40.6–41.0 ms/step warm (24.4–24.6 tok/s) and llama b13413 GPU 140.3 ms/step. Then, in order:
1. `--moe-cache-mib` sweep (0 / ~3000 / ~4300 / 60% free VRAM) and `--moe-cache-cpu-share` 0 / 0.5 / 0.95.
2. `--dld-profile high` and `balanced` (and/or `--moe-experts-per-layer "0-39:6,40:4" --override-kv qwen4exp.expert_weights_norm_topk=int:8`); compare decode and greedy ids; run a PPL/KL check vs baseline before trusting quality.
3. `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-vocab draft_vocab_65536.txt` (and `draft-mtp,ngram-mod`); **first compare greedy ids with no spec** — our round-94 says llama b13413 MTP was wrong on this model; if aidevgen's MTP is also wrong, stop and report; if exact, measure acceptance/decode.
4. Note the v1.2.2 auto-on: loading a `qwen4exp` model auto-sets 13 AIDEV flags (including `AIDEV_SPEC_GATE=1` on GPU). For clean attribution, run one pass with auto-on and one with `AIDEV_SPEC_GATE=0` (and optionally all explicit 0); the usage guide itself suggests `AIDEV_SPEC_GATE=0` if GPU speed/quality regresses.

Caveats: unsigned binary (SmartScreen; run only from a temp dir, verify checksum); `-lm none` + `--lazy-mode off` loads ~57 GB into RAM (96 GB fine; close other big processes); `-ot per_layer_token_embd.weight=CPU` keeps the ngram table in RAM; shard2 is auto-discovered by the `-00001-of-00002` naming; `-t 8` = physical cores of the 5700X; `-fa on` on RDNA2 Vulkan may or may not beat `-fa off` — test both.

### 6.3 What not to bother with

- **Replacing inferdna2's Qwen4 engine with aidevgen's**: Vulkan is stock older llama.cpp b12969; our own llama b13413 baseline is 3.4× slower on decode; no RDNA2 tuning/numbers. Only MTP/DLD/cache could narrow it; benchmark only if curious.
- **Ternberry**: custom PTQ1_S (type 146), needs aidevgen engine; 17.3 GB but KL 0.586 (worse than our IQ3_XXS); no Vulkan test; would require a new quant type + Hadamard transforms in inferdna2.
- **Cherry/Mango/Kiwi/Durian as a Qwen4 upgrade**: bigger (21–34 GB), tuned for CPU/CUDA; our GSQ-RCO IQ3_XXS is 3.25 bpw / 100.2% recovery. Durian is uncensored and dense-requantized; Mango/Cherry are from a different base (Unsloth UD-Q4_K_M). Useful as test inputs only.
- **ROCm/HIP**: no prebuilt; upstream build only; our stack is Vulkan.
- **Qwen3/Qwen3.5 quants from aidevgen**: none exist.

---

## 7. Red flags / risks (consolidated)

1. **Maturity/adoption**: 8 days old, essentially 1 author (haziqajam 198 of 199 commits), 36 stars, 2 forks, 1 open issue, 0 PRs; ~180 binary-asset downloads across all releases (~210 including checksum files). "Every change verified" is self-reported.
2. **Source provenance/reproducibility**: release binaries built from an internal tree (`D:/newmodeltesting/engine/aidevgenengine` visible in binary strings); public source had drifted (v1.2.1 build break; v1.2.2 tag missing Ternberry/auto-defaults); findings repo is private; DLD tables copied from private `runs/v4/.../dld_profiles.json`; `draft_vocab_65536.txt` built by private `runs/v4/qwen4/w8/make_draft_vocab.py`; quant recipes are described in cards but the scripts are not public.
3. **License**: AIDevGen Community License 1.0 (not OSI; `Other/NOASSERTION`). Free including commercial, no payment, but: attribution "Powered by AIDevGen" + license copy + notices when distributing/offering a product using the materials; free registration if commercial and annual revenue > USD 100k; "AIDevGen Materials" explicitly includes **software, model weights, quantization recipes, configuration, docs, modifications**; "Derivative Work" includes **re-quantized weights and software incorporating the materials**; upstream llama.cpp MIT / Qwen, Unsloth, ISTA, Abiray, LoyalAI, DogukanUrker Apache-2.0 components keep their own terms. Internal evaluation/benchmarking is low-risk; copying code/kernels/recipes or redistributing models triggers obligations. Ternberry adds DogukanUrker + LoyalAI (Apache-2.0) and PrismML-derived ngram packing (NOTICE).
4. **Unsigned binary**: `aidevgen.exe` and DLLs are unsigned; SmartScreen warning expected; Smart App Control may block. 780 MB zip bundles CUDA/cuBLAS DLLs. Verify SHA-256 (we did; matches).
5. **AIDEV modes that are broken/lossy by the vendor's own admission**: `AIDEV_REPACK_IQ` (garbage output; `_UNSAFE` to force), `AIDEV_DELTANET_F16` (lossy, per-token state precision), `AIDEV_SPEC_GATE` (not recommended on GPU; a variant changed output on 7/10 prompts), `--dld-profile extra_fast` (loops), `fast`/`faster`/`turbo`/`turbo_plus` research-only/unchecked, `--mtp-override` requires `-lm none` or the server crashes silently on load (mmap read-only pages), `--dld-profile`/`--moe-experts-per-layer` change output unless exact. No soak test; single-machine measurements; Linux no speed measurements; no AMD/RDNA2 measurements.
6. **Vulkan gap / smaller unique delta than it looks**: no AIDEV Vulkan kernels; only upstream Qwen4 commit; Vulkan measured only on RTX 3060 (~40 tok/s vs 59–68 CUDA). Base b12969 is older than the llama.cpp b13171/b13413 we already have; upstream improvements are not in aidevgen. Our local b13171 **already has** the MoE cache (`--moe-cache-mib`, `--moe-cache-cpu-share`) and `--spec-type draft-mtp`; aidevgen's unique deltas vs local llama are DLD (`--moe-experts-per-layer` + `expert_weights_norm_topk`), `--mtp-override`, `--spec-draft-vocab`, the AIDEV CPU/CUDA kernels + graph fusions, the launcher/safety checks, and the model recipes.
7. **MTP on our model**: our round-94 says llama b13413 `--spec-type draft-mtp` produced wrong tokens on the GSQ-RCO IQ3_XXS file. Aidevgen's MTP is a llama.cpp fork; test exactness before believing any MTP gain. (Aidevgen's own models claim exact speculative output; `AIDEV_SPEC_GATE`'s GPU output changes suggest batch/rounding sensitivity, so always compare greedy ids.)
8. **Auto-on flags for our model**: any `qwen4exp` GGUF triggers the 13 auto-defaults, including `AIDEV_SPEC_GATE=1` on GPU (known open question). Some flags are CPU-only, some graph-level; for attribution, set explicit env values.
9. **Quality of DLD on our quant**: DLD KL/speed numbers are on Durian/Mango/Cherry/Kiwi/Ternberry, not on stock GSQ-RCO IQ3_XXS; our model is already near the quality floor at 3.25 bpw — re-measure before use.
10. **Model size/disk**: aidevgen models are 21–34 GB; our existing model is 37.3 GB (15.54 + 21.76). Cherry 31 GB / Mango 34 GB would be extra downloads; test with our existing model first.

---

## 8. Access notes / what could not be verified

- GitHub REST API and raw files were accessible; `codeload` main zip (41.2 MB) downloaded and grepped. No auth needed. (Unauthenticated code-search API was not used.)
- Hugging Face API was accessible; `https://huggingface.co/search/full-text?q=aidevgen` is JS/truncated, so I used the API `https://huggingface.co/api/search/full-text?q=aidevgen&type=model&limit=50` (11 hits). HF `datasets`/`spaces` queries with `author=aidevgen` returned 401 Unauthorized — not verified; full-text model index shows only models.
- The private "findings" repo (`runs/v4/...`), quant-recipe scripts, DLD data, and draft-vocab builder are not public; only the described recipes/cards and the engine source are available. I did not attempt to access private resources.
- I did **not** execute the aidevgen binaries or run any model on the 6600M; no AMD/RDNA2 measurements exist and the feasibility assessment in §5 is from source/headers + our existing llama baseline, not a new benchmark. The experiment in §6.2 is the recommended way to settle it. (I only ran our own local `S:\qwen4\llama\llama-server.exe --version/--help` and scanned its DLL strings.)
- All aidevgen performance/KL numbers are vendor-reported on one machine (5900X + RTX 3060 12 GB, Windows), except the third-party issue-#1 numbers and our own inferdna2/llama numbers.
- GGUF type census comes from parsing the first 20 MB of each shard (metadata + tensor infos); complete for these files (header parsed fully). `blk.40` tensor count differs slightly between our parse (30 including output/token_embd in the mtphead companion) and our round-94 note (29); I did not chase the one-tensor difference.
- RDNA2 Vulkan behavior is inferred from the shipped source (`AMD_RDNA2` detection, generic/old-AMD paths, no coopmat on RDNA2) and from upstream llama.cpp support; not measured on the 6600M.
- Local llama check: `S:\qwen4\llama\llama-server.exe --version` reports `1.1.1-dev (build 13171, commit 88405c1af)`; `--help` exposes `--moe-cache-mib`, `--moe-cache-cpu-share`, `-cmoe`, `--lazy-mode`, `--spec-type draft-mtp,ngram-mod`, but **not** `--dld-profile`, `--moe-experts-per-layer`, `--mtp-override` or `--spec-draft-vocab`; `llama.dll` strings contain `qwen4exp` + `graph_mtp` but no `expert_weights_norm_topk` or `AIDEV_*`. The round-93 docs cite llama b13413; the binary currently on disk is b13171 (I did not locate a b13413 binary).

---

## 9. Source URLs

**GitHub**
- Repo: <https://github.com/aiddevgen-dev/aidevgen-engine>
- API: <https://api.github.com/repos/aiddevgen-dev/aidevgen-engine> · releases: <https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/releases?per_page=30> · commits: <https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/commits?per_page=100> · contributors: <https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/contributors> · issues: <https://api.github.com/repos/aiddevgen-dev/aidevgen-engine/issues?state=all>
- Latest release: <https://github.com/aiddevgen-dev/aidevgen-engine/releases/tag/v1.2.2> · assets: `…/releases/download/v1.2.2/aidevgen-windows-x64.zip`, `…/aidevgen-linux-x64.tar.gz`, `…/SHA256SUMS.txt`
- Issue #1: <https://github.com/aiddevgen-dev/aidevgen-engine/issues/1>
- README: <https://raw.githubusercontent.com/aiddevgen-dev/aidevgen-engine/main/README.md>
- Docs: <https://github.com/aiddevgen-dev/aidevgen-engine/blob/main/docs/usage.md>, `docs/build-portable.md`, `docs/moe-cache.md`, `docs/speculative.md`, `docs/models.md`
- Source: `common/aidev-defaults.cpp`, `common/dld-profiles.cpp`, `common/dld-profiles.h`, `common/arg.cpp`, `common/speculative.cpp`, `common/mtp-override.cpp`, `src/llama-mtp-override.cpp`, `src/llama-moe-cache.cpp`, `src/llama-moe-cache.h`, `src/llama-graph.cpp`, `src/models/qwen4exp.cpp`, `src/aidev-gpu-cc-check.cpp`, `ggml/src/ggml-cpu/arch/x86/quants.c`, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `tools/aidevgen-launcher/launcher-core.cpp`, `tools/aidevgen-launcher/launcher-core.h`, `scripts/moe-cache-tune.py` (all under `https://github.com/aiddevgen-dev/aidevgen-engine/blob/main/…`)
- License/NOTICE: <https://github.com/aiddevgen-dev/aidevgen-engine/blob/main/LICENSE>, `NOTICE`
- Upstream Qwen4 PR: <https://github.com/ggml-org/llama.cpp/pull/33626>

**Hugging Face**
- Org models: <https://huggingface.co/aidevgen> · API: <https://huggingface.co/api/models?author=aidevgen&limit=100&full=true> · full-text: <https://huggingface.co/api/search/full-text?q=aidevgen&type=model&limit=50>
- Mango: <https://huggingface.co/aidevgen/Mango-Qwen4-35B-A3B-GGUF>
- Cherry: <https://huggingface.co/aidevgen/Cherry-Qwen4-35B-A3B-GPU-GGUF>
- Kiwi: <https://huggingface.co/aidevgen/Kiwi-Qwen4-35B-A3B-1bit-GGUF>
- Durian: <https://huggingface.co/aidevgen/Durian-Qwen4-35B-A3B-Uncensored-GGUF>
- Ternberry: <https://huggingface.co/aidevgen/Ternberry-Qwen4-35B-A3B-Ternary-GGUF>
- Lemon/Lime/Yuzu/Pomelo/Citron: `aidevgen/{Lemon,Lime,Yuzu,Pomelo,Citron}-Qwen4-35B-A3B-GGUF`
- ISTA-DASLab GSQ-RCO: <https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF> (papers: <https://arxiv.org/abs/2604.18556>, <https://arxiv.org/abs/2605.00649>)
- Abiray uncensored GSQ-RCO: <https://huggingface.co/Abiray/Qwen4-35B-A3B-GSQ-RCO-Uncensored-abliterated-GGUF>
- Unsloth: <https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF>
- Qwen base: <https://huggingface.co/Qwen/Qwen4-35B-A3B> · card: <https://huggingface.co/Qwen/Qwen4-35B-A3B/raw/main/README.md>
- LoyalAI Pack-of-Pups: <https://huggingface.co/LoyalAI/Pack-of-Pups> · DogukanUrker PTQ1_S: <https://huggingface.co/DogukanUrker/Pack-of-Pups-PTQ1_S-GGUF>

**Local evidence**
- `S:\qwen4\qwen4-35b-iq3\.colibri-download.json`, `gguf.json`, `config.json`, file sizes (our model = ISTA GSQ-RCO IQ3_XXS + Q8_0 ngram).
- `S:\qwen4\llama\llama-server.exe --version/--help`, `llama.dll`/`llama-common.dll` strings (build 13171; cache/MTP flags present; DLD/FR-Spec/mtp-override absent).
- `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md`, `docs/M6_RESULTS.md` §2.97, `tools/ref/round93_handoff.md`, `tools/ref/round94_handoff.md` (our Qwen4 numbers and the llama MTP wrong-token finding).
- `tools/ref/r99_gguf_info.py` (existing local GGUF header helper; my parser for this report was a temp script and is not kept).
