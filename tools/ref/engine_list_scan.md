# Engine-list scan — new knowledge for inferdna2

Scanned: attachment `list_of_llm_inference_engines.md` (26 KB, "NON-EXHAUSTIVE, AI
GENERATED", veracity audit 2026-12-23; local copy `tools/ref/engine_list_source.md`).

> **Round-117 update:** the top three clusters were deep-read against the real
> repos and several list claims were reframed/verified — see
> `scan_qwen4_prefill_spec.md`, `scan_magnitude_llama.md`, `scan_femto_prior.md`
> and `docs/PRIOR_ART.md` §6. Treat this file as the round-116 list-level map,
> and those reports as the verified source.

## Scope and method

- **Inventory:** 104 items across the list's 8 sections — S1 12, S2 19, S3 6, S4 22,
  S5 7, S6 12, S7 18, S8 8. Parenthetical entries count as one item each
  (Dynamo+Triton, AQLM+QuIP#, Talus + `aiordanescu` fork).
- **Compared against:** active docs (`README`, `STATUS`, `PRIOR_ART`, `ARCHITECTURE`,
  `DECISIONS`, `ENGINE_FLOW`, `IMPLEMENTATION_PLAN`, `REQUIREMENTS`, `OPERATIONS`,
  `MODELS/*`), `HISTORY/`, and `tools/ref/` research notes (`investigate_*`,
  `r99_research_*`, `r81_reddit_scout`, `femto_oracle`, `r75_*`). Name hits were read
  in context; "not mentioned" = no hit outside the source list. (`Citron` in
  `r99_research_aidevgen.md` is an aidevgen *model variant*, not kazuho/citron;
  `colibri` there is a `.colibri-download.json` marker, not the engine; `DSpark` is
  known from the DeepSeek-V4/ds4 notes, not PrismML's `dspark`.)
- **Not re-verified:** I did not fetch the repositories. Every `[list]` statement is
  the list's claim (with its `[VERIFIED]`/`[UNVERIFIED]` tag as given); nothing is
  asserted to run on RDNA2, Vulkan, or Windows unless the list says so.
- **Coverage caveat:** the list is non-exhaustive and **omits** our closest cousins
  from r99 research — RustingStrata, ocak, Keyhole, the AfroPK RustingStrata RDNA2
  patch, llm.asm. It complements, not replaces, `r99_research_prior_art.md` /
  `r99_research_llm_asm.md`.
- **Result:** C (covered) 8 · P (partial/stale) 15 · N (new) 81. Most new items are
  irrelevant (NVIDIA/datacenter, Apple/Intel/NPU, wrappers, archived); ~25 new items
  are worth reading. `C` = already in active docs/research notes, no material new
  claim; `P` = known but list adds relevant detail or exposes stale docs; `N` = not
  mentioned in the repo.

## Coverage table

| # | Item | St | Known / why new |
|---|---|---|---|
| 1 | vLLM | P | `PRIOR_ART` literature line (paged KV/serving); `r81_reddit_scout` benchmarks. List adds PagedAttention/continuous batching/ROCm. |
| 2 | SGLang | N | RadixAttention prefix caching, low-overhead CPU scheduling, JSON/grammar-constrained decoding — finding 10. |
| 3 | TensorRT-LLM | N | NVIDIA FP8/FP4/INT4, multi-GPU. Ignore. |
| 4 | NVIDIA Dynamo (+ Triton) | N | Disaggregated NVIDIA serving. Ignore. |
| 5 | LMDeploy | N | TurboMind persistent batching, W4A16/KV8. Ignore. |
| 6 | LightLLM | N | TokenAttention token-wise KV, async scheduling. Ignore. |
| 7 | Sonar | N | Continuation of archived Aphrodite. Ignore. |
| 8 | TokenSpeed | N | Agentic long-context; C++ FSM scheduler, pluggable kernel registry **including MLA**, Rust `SMG` entrypoint, ROCm/Instinct. Only "pluggable MLA kernels" is a distant unsupported-arch lead. |
| 9 | MAX | N | Modular serving framework. Ignore. |
| 10 | Mooncake | N | Disaggregated KV pool. Ignore. |
| 11 | LMCache | N | KV persistence across GPU/CPU RAM/NVMe/Redis. Idea only: our snapshots live in host RAM, never disk — finding 9. |
| 12 | NIXL | N | KV block transfer library. Ignore. |
| 13 | ggml-org/llama.cpp | P | `PRIOR_ART §2.1` knows format/Vulkan shaders/`-cmoe`/`--moe-cache-mib`/`--moe-cache-cpu-share`/`-ncmoe`. List adds **`--moe-cache-fit`, shared-prefix slots, static `ggml-hrx`/Loom linking** — findings 7, 11. |
| 14 | llamafile | N | Cosmopolitan packaging. Ignore. |
| 15 | Ollama | N | Wrapper/daemon; passing model-card mention only. Ignore. |
| 16 | KoboldCpp | N | Wrapper; "context-shifting memory management" only. Low/ignore. |
| 17 | Jan | N | Desktop wrapper. Ignore. |
| 18 | LM Studio | N | Closed-source wrapper (`[CLEAN-ROOM ONLY]`). Ignore. |
| 19 | GPT4All | N | Desktop wrapper. Ignore. |
| 20 | LocalAI | N | API wrapper. Ignore. |
| 21 | am17an/llama.cpp | N | Dev fork "early preview of upstream-bound CUDA MoE caching and hybrid offload PRs". Watch upstream; FYI. |
| 22 | llama-swap | N | Model-switch proxy. Ignore. |
| 23 | NobodyWho | N | Rust GGUF engine with Kotlin/Python/Swift/RN/Flutter/Godot bindings; no Vulkan/RDNA2 claim. FYI. |
| 24 | ik_llama.cpp | P | `PRIOR_ART §2.2` (IQK/trellis). List adds `IQ1_KT`–`IQ4_KT`, **Gyro Trellis**, `NVFP4_KS`, `--moe-cache-cpu-share`. FYI vs our IQ3_XXS/PTQ1_0. |
| 25 | spiritbuun/buun-llama-cpp | N | **VBR KV** (`-ct vbr`, `--vbr-vram`, `--vbr-floor`), auto CUDA MoE VRAM reserves, low-RAM mmap prefetch suppression. CUDA; VBR KV idea — finding 9. |
| 26 | JakeATX/llamAmpere | N | Ampere 8–24 GB fork: `--moe-cache`, `--moe-ram-mib`, direct SSD streaming, 4-bit `SJ-KVaRN` KV, **Dynamic Tiered KV** (`--kv-tier`, `--kv-gpu-tokens`). CUDA; tiered KV idea — finding 9. |
| 27 | TheTom/llama-cpp-turboquant | P | TurboQuant known as literature (`PRIOR_ART §2.9`) and RustingStrata KV types (`turbo4…`). Fork adds `turbo2`–`turbo6` + weight `TQ3_4S`/`TQ4_1S`; lags qwen4. FYI. |
| 28 | atomic-llama-cpp-turboquant | N | SSD expert streaming, `--engine-budget-mib`; quiet; Qwen4 work moved to #49. Low. |
| 29 | halo-box/strix-llama.cpp | N | gfx1151 fork: Vulkan RADV mat-vec batch chunking, ROCm/HIP, MTP, Loom. Low (gfx1151 + RADV). |
| 30 | Nathanw1014/strix-halo-llamacpp | N | gfx1151 Vulkan RADV tuning: **wave32 retile, LDS pad tuning, quantized KV depth scaling** — finding 8. |
| 31 | PrismML-Eng/llama.cpp (`prism`) | P | PrismML appears only in `r99_research_aidevgen` (PTQ1_S-capable fork); active docs never name it. List: fork for 1-bit/ternary Bonsai models (`PQ2_0`, `PTQ1_0`, `dspark`) — findings 5, 12; key doc gap. |
| 32 | ExLlamaV3 | P | `PRIOR_ART` says "CUDA-only"; list `[VERIFIED]` v1.7.5: CUDA `sm_75+` **and ROCm 10 RDNA (`gfx10+`)**, EXL3 trellis, 2–8 bit KV. Stale; still no Vulkan. |
| 33 | vcruz305/exllamav3-amd | N | Earlier gfx1151 port (WMMA GEMV, grouped MoE, LDS fix, int8 mixers, MTP); superseded by upstream ROCm 10. FYI. |
| 34 | TabbyAPI | N | OpenAI wrapper for ExLlamaV3; EXL2 deprecated. Ignore. |
| 35 | GPTQModel | N | Post-training quant tool. Ignore. |
| 36 | Marlin | N | FP16×INT4 CUDA GEMM suite. Ignore (mixed-precision concept only). |
| 37 | AQLM / QuIP# | N | 2-bit vector-quant/lattice-codebook research. Ignore (not GGUF). |
| 38 | KTransformers | N | Hybrid CPU+GPU MoE/LoRA-SFT; AVX2/AVX-512 (Intel & AMD), CUDA, ROCm, Arc, Ascend. Context for extending CPU-share; our 5700X is AVX2-only. Low/FYI. |
| 39 | PowerInfer | C | `PRIOR_ART` literature list (hot/cold neuron caching). List adds PowerInfer-2 is smartphone flash-streaming research, not standalone runtime. |
| 40 | Basalt | P | `PRIOR_ART §2.7` + `r99`. List: Blackwell `sm_120`, `.basalt` v2/v3 packs; `PRIOR_ART` says "Ampere/Hopper/Blackwell" — likely stale vs list/r99 ("Blackwell only"); verify. |
| 41 | Hadrian Aether | N | Basalt fork: `.aether` packs **`qwen4exp`, `deepseek41`, `inkling2`**, calibrated `--expert-profile`, `--vision dynamic`, DFlash2, OpenAI/Anthropic APIs. Names our models — findings 6, 8, 12. CUDA Blackwell; MIT. |
| 42 | Basalt-Ada | N | Ada `sm_89` fork: native FP4/INT8/W4A16, `hc_fused` `cp.async`, **`--ple-io direct`**, `k8v4` paged KV, mixed expert quants. `k8v4` known via seppia; PLE I/O new — finding 8. |
| 43 | basalt_ada (fork_4090) | N | Ada fork synced `0.10.0+75` with custom `sm_89` **Qwen4 persistent decode kernels**; `main` frozen at 0.3.0, track `fork_4090`. FYI. |
| 44 | BrackWhale | N | Blackwell NVFP4/FP8 + **Lite DFlash 2**, `bailing_hybrid` (Ling-3.0-tiny) + **Rank-256 selector**. Speculation pointer — finding 6. |
| 45 | adamant | N | Earlier Ada/Ampere Basalt fork, integer MMQ paths; quiet. Ignore. |
| 46 | Strata (Niko1221) | P | `PRIOR_ART` table says "C++/CUDA"; list: C++/HIP/CUDA/SYCL; `r99` already says AMD=HIP. Update stack column. |
| 47 | PolyStrata | P | `PRIOR_ART §2.4` + `r99`. List adds multi-backend CUDA/HIP/Metal/SYCL, `strata-poly`, **BasinKV, Looped Qwen4, QSA prefill optimizations** — findings 2, 3. MIT. |
| 48 | UnbiasedStrata | P | `PRIOR_ART` table: derivative. List: pure-source C++ frontend (llama.cpp server) over PolyStrata, no installers. Minor update. |
| 49 | atomic-engine | N | `strata-poly`-based, **8–12 GB GPUs + 16 GB RAM**, BasinKV, CUDA VMM adaptive VRAM borrowing, `--spec-auto` ("Auto 3"). Same VRAM class — findings 3, 6. CUDA/MIT. |
| 50 | Strata-HotRod | P | `PRIOR_ART` table: derivative. List: 12 GB VRAM + 30 GB RAM SSD streaming. Minor update. |
| 51 | Magnitude | N | **Cross-platform GGUF engine, Seismic backend incl. Vulkan**, VRAM/RAM/direct-I/O NVMe, **predictive per-token expert prefetching, per-chip kernel auto-tuning, flexing KV memory** (Apache-2.0, v0.3.44; installer caveat). Top new find — finding 1. |
| 52 | colibri | N | Pure-C 3-tier MoE (GPU→RAM→NVMe), **strict zero-approximation parity**, `coli mcp` (Apache-2.0, v2.4.0) — findings 9, 10. |
| 53 | Edge0 | N | Runtime + latent-MoE model family with predictive prerouters; locked to Edge0 packs. Ignore/far-future. |
| 54 | AirLLM | C | `PRIOR_ART` literature list (layer-wise swapping). Ignore. |
| 55 | FlexGen | C | `PRIOR_ART` literature list (offline LP offload). Ignore. |
| 56 | DwarfStar (antirez/ds4) | C | Covered in depth by `r99_research_ds4.md` (more than list's `[UNVERIFIED]` entry); not in `PRIOR_ART` — consider a pointer. |
| 57 | Rabbit | N | **Rust-native** disk-streaming MoE for Kimi K3 / GLM-5.2, Colibri `int4` format, PyTorch reference validation; **no LICENSE** → clean-room only. Watch design; no code. |
| 58 | Hypura | N | Apple-Silicon tensor placement scheduler; no license; quiet. Ignore. |
| 59 | Flash-MoE | P | `PRIOR_ART` literature list only. List adds caution: 2-bit headline ~5.74 tok/s had broken JSON tool-call formatting; 4-bit ~4.36; no license — finding 11. |
| 60 | mistral.rs | C | `r99_research_prior_art` (Rust on candle, CUDA/Metal/CPU, no Vulkan; ISQ/UQFF/paged attention). Not in `PRIOR_ART` table. |
| 61 | Candle | C | `r99_research_prior_art` (Rust ML framework; no first-class Vulkan). |
| 62 | Burn | C | `r99_research_prior_art` (CubeCL has Vulkan/WebGPU; framework, not engine). |
| 63 | Kinetic | P | `r99_research_prior_art` (GGUF, CPU/CUDA/Vulkan, command-buffer replay). List adds `.ktc`, `llama-server` drop-in, Apple GPU, **"verify exactness per backend; Vulkan/sm_89 parity edge cases"** — finding 11. |
| 64 | Kalosm | N | Rust app framework on Candle. Ignore. |
| 65 | ratchet | N | HF Rust runtime for WebGPU/native edge; quiet. Ignore. |
| 66 | InsanelyBiasedRusty_Strata | N | CUDA + Rust hybrid GPU/CPU Qwen4 & Ling-3.0-tiny on 16 GB Windows GPUs; sibling C++ fork quiet since Dec 2026. FYI. |
| 67 | UnbiasedHalo | N | Pure-source Linux ROCm/HIP for Strix Halo & RDNA 3/4; llama.cpp-compatible **`/slots`, `/metrics`**, hardened tool-call parsing — finding 10. |
| 68 | Radiance | N | C++20/HIP AMD server, `libhalo` WMMA, `.rad` containers, **QSA/GDN/DFlash2 kernels**, OpenAI/Anthropic APIs — findings 3, 6. |
| 69 | Strix (hyukudan) | N | C++ HIP/CUDA, gfx1151 (+USB4 pair) and RTX PRO 6000: **Wave32 DPP zero-spill prefill attention, QSA FP32 strip budgets**, RotLUT/EXL3 — findings 3, 8. |
| 70 | Gufo | C | `PRIOR_ART §2.10` (grouped prefill, checkpoint cache, spec, SSD, benchmark methodology). List matches. |
| 71 | Talus | N | Rust+HIP Strix Halo (Strata lineage), Qwen4 + DFlash2 + vision; `aiordanescu:strix` fork has 51 gfx1151 depth-attention and **Prompt-Split** commits — findings 3, 6. |
| 72 | Libosmos | N | Deterministic C/HIP unified-memory engine, Strix Halo 128 GB; 1.7B–768B, 256K–1M ctx, unified paged KV, wave-0 softmax WMMA, **0-spill DeltaNet** — finding 8. |
| 73 | Arcan | N | From-scratch **RDNA3 `gfx1100` HIP** engine for **Inkling-2-Mini** (no llama.cpp/ggml/rocBLAS): Wave32 WMMA, fused tails, 2-stage LM head, **DFlash2+UBTree** speculation — finding 4. |
| 74 | Citron | N | Ruby + C/C++ + **Vulkan** for **Qwen4-35B-A3B on RDNA 3 (`gfx1100`, macOS branch)**: **deferred-commit drafting, `--looped`, `--langfix`**. Only Vulkan Qwen4 in list — finding 2. |
| 75 | Project Maya | N | Native CUDA/HIP/SYCL: **`maya-ik2`, `maya-qwen4moe`** for GLM-5.3, DeepSeek-V4.1, **NemoChonk**, Qwen4; MIT root but **`LicenseRef-Maya-Attribution-1.0` on `src/qwen4moe/`** — findings 4, 12. |
| 76 | Seppia | P | `PRIOR_ART §2.8` + `r99`; list adds model list (Qwen4-35B-A3B, Qwen3.6-35B-A3B, **NemoChonk-Nano-95B-A7B**, Inkling-2-Mini) and says C++20/**CUDA** `sm_86/89/120/121`. Our "CUDA/HIP-only" wording needs refining (gap 2). |
| 77 | Halogen Flash Server | N | Proprietary EULA, Strix Halo, Qwen3.8-Flash-Next + NPU models. Closed; ignore (ceiling reference only). |
| 78 | DGPP | N | DGX Spark GB10 clusters (RDMA TP), native FP8/NVFP4/MXFP4/8/int4/int8/GPTQ/AutoRound/EXL3 + 12-bit BF16, **deterministic greedy**, MTP/DSpark/DFlash2, NVMe cold-tier prefix cache, 2M KV. Mostly out of scope; deterministic-greedy/cold-tier cache FYI. |
| 79 | MLX / mlx-lm | N | Apple unified memory/Metal. Ignore (only unrelated passing mention in `r99`). |
| 80 | oMLX | N | Apple server. Ignore. |
| 81 | AMD Loom (`hrx-system`, `hrx-loom-library`) | P | `PRIOR_ART` mentions Gufo's "NPU/Loom experiments" only. List: AMD **microsecond-JIT compiler/runtime (HRX) + kernel corpus**, Loom v0.3.0, for **Strix Halo / Radeon AI PRO R9700**; static `ggml-hrx`/Loom in llama.cpp — findings 7, 12. |
| 82 | ROCmFPX | N | Community AMD 2/3/4/6/8-bit GGUF quant forks (`ROCmFP2/4`, opt-in gfx1151 `ROCmI4 W4A4`); not official. Ignore/low. |
| 83 | OpenVINO GenAI | N | Intel CPU/Arc/NPU. Ignore. |
| 84 | ONNX Runtime GenAI | N | DirectML/CUDA/ROCm, no Vulkan. Ignore. |
| 85 | Windows AI / DirectML | N | MS abstracted GPU/NPU stack. Alternative to Vulkan, not chosen; ignore/FYI. |
| 86 | Qualcomm QNN / Genie | N | Snapdragon NPU. Ignore. |
| 87 | MLC-LLM | N | TVM compiler, Vulkan/Metal/CUDA/ROCm. Ignore (generic compiler). |
| 88 | WebLLM | N | Browser WebGPU/WASM. Ignore. |
| 89 | Transformers.js | N | JS ONNX. Ignore. |
| 90 | ExecuTorch | N | Meta on-device. Ignore. |
| 91 | LiteRT-LM | N | Google on-device (`.litertlm`). Ignore. |
| 92 | Cactus | N | Sub-50 MB mobile edge runtime. Ignore. |
| 93 | bitnet.cpp | N | MS CPU **1.58-bit ternary LUT kernels (TL1/TL2)**. Only ternary-kernel precedent for femto PTQ1_0 GEMV (1.58-bit vs 1.75 bpw type 143) — finding 5. |
| 94 | TinyGrad | N | Minimal autograd/JIT. Ignore. |
| 95 | Aether Compiler & Runtime | N | `iamkaleemsajjad-hue/Aether`, `.aeg` compiler — **distinct from Hadrian Aether**. Ignore. |
| 96 | IREE | N | MLIR compiler/runtime. Ignore. |
| 97 | TGI | N | Maintenance since Dec 11 2025; HF recommends vLLM/SGLang/llama.cpp/MLX. Ignore. |
| 98 | ExLlamaV2 | N | Archived; superseded by V3. Ignore. |
| 99 | AutoAWQ | N | Archived May 2025 → llm-compressor/mlx-lm. Ignore. |
| 100 | AutoGPTQ | N | Stopped late 2024 → GPTQModel. Ignore. |
| 101 | Cortex.cpp | N | Archived Jul 2025; Jan uses llama.cpp/MLX. Ignore. |
| 102 | IPEX-LLM | N | Archived Jan 28 2026 with unpatched-security advisory. Ignore. |
| 103 | Aphrodite Engine | N | Archived Mar 2026 → Sonar (#7). Ignore. |
| 104 | DeepSpeed-MII / FastGen | N | Stagnant since mid-2025. Ignore. |

## Top new knowledge (list facts; repo checks and follow-ups are mine)

1. **Magnitude (#51, S4) — Vulkan-capable MoE engine with per-token prefetch, auto-tune, flexing KV.** `[list]` Seismic backend on CPU/Metal/CUDA/Vulkan; VRAM/RAM/direct-I/O NVMe; "predictive per-token expert prefetching, per-chip kernel auto-tuning, and flexing KV memory" (Apache-2.0, v0.3.44; ships installers → build from source). `[repo]` all three are deferred/incomplete here: `ARCHITECTURE §6.2` "prefetch is off by default"; §11 "Prefetch/online adaptation remain deferred"; `calibrate` profiles expert hotness only; KV is fixed at `--ctx` (§7). `[follow-up]` Read `magnitude-engine`'s prefetch predictor/telemetry and auto-tune selection; prototype confidence-gated next-layer prefetch (design already written) + a kernel-config sweep. **Read now 0.5–1 d; experiment 1–2 wk.**
2. **Citron (#74, S6) — a real Vulkan Qwen4-35B-A3B engine (RDNA 3 `gfx1100`, macOS branch).** `[list]` Ruby + C/C++ + Vulkan; **deferred-commit drafting**, `--looped`, `--langfix`. `[repo]` our Qwen4 spec is off (`--spec` rejected), `blk.40` MTP is deferred, prefill is token-by-token. `[inference]` closest existing Vulkan/Qwen4 code to compare shader layout/scheduling with; deferred-commit drafting is a distinct speculation option to evaluate for Qwen4 (mechanism not in list — verify). **Read now 0.5 d; prototype 3–5 d if no new draft weights are needed.**
3. **Qwen4 prefill is a known problem others optimize.** `[list]` PolyStrata: **QSA prefill optimizations**; Strix: **QSA FP32 strip budgets**; Talus' fork: **Prompt-Split**; Citron: `--looped`; PolyStrata: "Looped Qwen4". `[repo]` 2058-token Qwen4 prefill = 60.5 s GPU vs 35.5 ms/step decode; token-by-token; batched prefill is the listed gap and the MTP blocker. `[follow-up]` Read `strata-poly` QSA prefill, Strix strip budgeting, Talus Prompt-Split; feed the planned Qwen4 batching work. **Read now 0.5–1 d; implement 1–2 wk.**
4. **Arcan (#73, S6) — from-scratch RDNA 3 HIP engine for Inkling-2-Mini.** `[list]` no `llama.cpp`/`ggml`/`rocBLAS`; Wave32 WMMA, fused tails, 2-stage LM head, DFlash2+UBTree; `[QUIET]`, MIT. `[repo]` femto (`inkling2_loop`) is CPU-only phase 1; phase 2 needs PTQ1_0 GEMV + MoE cache + loop/shortconv attention. `[inference]` only from-scratch Inkling-family kernel engine in the list; read before phase 2. Verify whether Inkling-2-Mini shares `inkling2_loop`/prism semantics (not stated). Also `maya-ik2` (#75), Aether `inkling2` (#41), Seppia Inkling-2-Mini (#76). **Read now 0.5–1 d.**
5. **PrismML-Eng/llama.cpp (`prism`, #31) + bitnet.cpp (#93) — PTQ1_0/PQ2_0/dspark and ternary kernels.** `[list]` maintained `llama.cpp` fork for PrismML 1-bit/ternary Bonsai models with `PQ2_0`, `PTQ1_0`, `dspark`; MIT. `[repo]` `femto_oracle.md:37,122` says "PTQ1_0 has no GPU/Vulkan/CUDA kernel upstream (CPU + SYCL only)"; `r99_research_aidevgen` names PrismML only as a PTQ1_S fork. `[inference]` the upstream qualifier still matters, but this fork is in the same quant/prism lineage and may carry PTQ1_0 kernels/prism folding useful for femto phase 2 and unsupported `Ternary-Bonsai*`. Backends are not stated — do **not** assume Vulkan. `[follow-up]` inspect the fork's `ggml` types/backends; compare with `oracle_patch.diff`/golden vectors. bitnet TL1/TL2 are a LUT/ternary precedent only (format differs). **Check now 0.5 d.**
6. **Qwen4 speculation: the field is not waiting on MTP.** `[list]` Hadrian Aether: `qwen4exp` + **DFlash2 drafting**; Talus: **Qwen4 + DFlash2**; Radiance: **QSA/GDN/DFlash2 kernels**; BrackWhale: **Lite DFlash 2** + Rank-256 selector; Arcan: DFlash2+UBTree; atomic-engine: `--spec-auto` ("Auto 3"); Citron: deferred-commit drafting. `[repo]` Qwen4 MTP is deferred, DFlash is Muse-only with CPU verify. `[inference]` DFlash2-for-Qwen4 and deferred-commit are alternatives to evaluate before/alongside `blk.40` MTP; Rank-256 selector matches our Muse DFlash2 selector rank (r75), but mechanics are not in the list. `[follow-up]` find the `qwen4exp` draft GGUF used by Aether/Talus; estimate batched GPU verify. **Read now 0.5–1 d; experiment 1–2 wk.**
7. **llama.cpp moved on: `--moe-cache-fit`, shared-prefix slots, `ggml-hrx`/Loom; `am17an` previews upstream MoE-cache/hybrid-offload PRs (#13, #21).** `[repo]` `PRIOR_ART §2.1` knows only `-cmoe`/`--moe-cache-mib`/`--moe-cache-cpu-share`/`-ncmoe`; multi-slot prefix cache is an explicit limit (`ARCHITECTURE §6.4`: "no multi-slot prefix cache yet"). `[follow-up]` compare `--moe-cache-fit` with our `VK_EXT_memory_budget` auto-fit; inspect "shared-prefix slots" as multi-track prefix design. **Read now 0.5 d; multi-slot prefix experiment 3–5 d.**
8. **Wave32/LDS/attention-spill tuning signals.** `[list]` Nathanw1014: **wave32 retile, LDS pad tuning, quantized KV depth scaling** (Vulkan RADV); Strix: **Wave32 DPP zero-spill prefill attention**; Arcan: fused tails; Libosmos: 0-spill DeltaNet, wave-0 softmax WMMA; Basalt-Ada: `hc_fused` `cp.async`, `--ple-io direct`. `[repo]` r99 `llm.asm`: RDNA2 is bandwidth/occupancy-limited; VGPR pressure already hurt 4-row IQ3_XXS; Qwen4 PLE streams 20.3 GiB; GDN is 30/40 layers. `[caveat]` gfx1151/RADV/Linux tuning does not automatically transfer to `gfx1032`/Windows Adrenalin. `[follow-up]` read LDS pad/retile; A/B on IQ3_XXS GEMV/prefill attention; read `--ple-io direct`, 0-spill DeltaNet. **Read 0.5–1 d; tests 1–3 d each.**
9. **KV budget/tiering: VBR KV, dynamic tiered KV, KV persistence.** `[list]` buun: default-on **VBR KV** (`-ct vbr`, `--vbr-vram`, `--vbr-floor`); llamAmpere: 4-bit `SJ-KVaRN` + **Dynamic Tiered KV** (`--kv-tier`, `--kv-gpu-tokens`) on 8–24 GB; LMCache: KV persistence across GPU/CPU/NVMe/Redis; seppia (known): multi-tier prefix. `[repo]` KV is static-format q8/f16/q4 at `--ctx`; Qwen4 uses QSA history; snapshots are RAM-only. `[inference]` VBR/tiered KV targets the same 8 GB squeeze; verify these are llama.cpp-generic (and Vulkan) before investing. **Read/FYI 0.5 d.**
10. **Serving/product: `/slots`+`/metrics`, grammar/JSON, MCP.** `[list]` UnbiasedHalo: llama.cpp-compatible `/slots`, `/metrics`, hardened tool-call parsing; SGLang: structured JSON/grammar decoding; colibri: `coli mcp`; LMCache: persistent KV. `[repo]` serve is single-flight with `/health`, `/v1/models`, chat/completions; no `/metrics`, no tools/JSON/logprobs, one prefix track, `--spec` greedy only. `[follow-up]` cheapest: `/metrics` + cache/slot introspection; then grammar/JSON constrained decoding; MCP is a product question. **`/metrics`/slots ~1 d; grammar 1–2 wk; MCP FYI.**
11. **Benchmark/parity hygiene.** `[list]` Flash-MoE 2-bit headline ~5.74 tok/s had broken JSON tool-call formatting; 4-bit ~4.36 (no license; cautionary). Kinetic: "verify exactness per backend; Vulkan/`sm_89` parity edge cases". colibri: "strict zero-approximation parity". DGPP: "deterministic greedy execution". `[repo]` We already report ids/logits evidence per path; reinforce: quote Flash-MoE only as a 4-bit cautionary run; never generalise Vulkan parity across drivers (our Adrenalin-only evidence stands). **Doc tweak only.**
12. **Unsupported/phase-2 landscape + hybrid CPU+GPU context.** `[list]` `nemochonk`: Seppia (NemoChonk-Nano-95B-A7B) + Project Maya; `Ternary-Bonsai*`/PTQ1_0: PrismML fork; Inkling: Aether/Arcan/Maya/Seppia; DeepSeek family (MLA context for unsupported `deepseek2`): Aether (`deepseek41`), Maya (`DeepSeek-V4.1`), DwarfStar (V4/V4.1), TokenSpeed "pluggable kernel registry (including MLA)"; Qwen4: Citron, Seppia, PolyStrata, Talus, Project Maya, Aether (`qwen4exp`), `basalt_ada`, atomic-engine; QSA/GDN/DFlash2 kernels: Radiance, Strix. KTransformers: AVX2/AVX-512 (Intel & AMD) + CUDA/ROCm hybrid MoE; `--cpu-share` here is Q4_K/Q6_K-only and auto-disables on IQ models (`r99_research_aidevgen` flags IQ CPU kernels as a cheap experiment). **No list help for `gemma4`, `lfm3`, `minicpm5_moe`, `laguna`, `llama/Devstral`, or Qwen3.5-DFlash.** FYI.

## Existing docs / knowledge gaps the list reveals

1. **ExLlamaV3 is no longer CUDA-only** — `PRIOR_ART` table line 15 and §2.3 line 67 say "CUDA-only"; list v1.7.5 claims CUDA `sm_75+` **and ROCm 10 RDNA (`gfx10+`)**. Still no Vulkan, so "concepts only" stands; fix wording + add "2–8 bit KV".
2. **"SealKV/`seal2` is CUDA/HIP-only upstream"** (`STATUS.md:87`, `qwen3.md:82`) — list: seppia is C++20/**CUDA** (`sm_86/89/120/121`); `r99_research_prior_art` says HIP only via the separate community `NemoNobody/seppia-hip` RDNA 3 fork. Refine to "CUDA-only upstream (seppia); experimental RDNA 3 HIP fork; no Vulkan". No Vulkan/SealKV claim changes.
3. **Strata/PolyStrata stacks are stale** (`PRIOR_ART` table lines 16–17: "C++/CUDA", "C++/Python + CUDA") — list adds HIP/SYCL (Strata) and HIP/Metal/SYCL (PolyStrata); `r99` already said HIP/Metal. Add `strata-poly`/BasinKV/Looped Qwen4/QSA prefill to §2.4.
4. **Basalt support matrix** — `PRIOR_ART §2.7`: "Ampere/Hopper/Blackwell"; list: Blackwell `sm_120`; `r99`: "Blackwell only (`sm_120`/`sm_121`)"; Ada/Ampere now only in forks (Basalt-Ada, basalt_ada, adamant). Likely stale; verify/narrow.
5. **PTQ1_0 wording is too broad** — `femto_oracle.md:37,122` ("no GPU/Vulkan/CUDA PTQ1_0 kernel upstream") is about upstream llama.cpp; list names maintained `PrismML-Eng/llama.cpp` fork for `PTQ1_0`/`PQ2_0`/`dspark`, backends unstated. Narrow to "upstream (CPU + SYCL only); PrismML fork exists — backend coverage unverified". Not proven false; incomplete.
6. **`PRIOR_ART` lacks post-Dec-17 research and the list's Qwen4/Rust-Vulkan cohort** — no pointer to `r99_research_prior_art.md` (RustingStrata, ocak, Keyhole, AfroPK RDNA2 patch) or `r99_research_ds4.md`, and no Qwen4 section despite Qwen4 support in several listed engines. Add a "Rust/Vulkan/Qwen4/Inkling prior art" subsection. The "no Rust+Vulkan+RDNA2-8 GB engine" claim still holds: list adds no counterexample (Kinetic is Rust+Vulkan general; Burn is a framework; Arcan is C++/HIP; Citron is Ruby+C++/Vulkan).
7. **Flash-MoE is cited bare** (`PRIOR_ART:28`); add the caveat (2-bit headline had broken tool-call formatting; 4-bit ~4.36; no licence).
8. **Claims checked vs the list:**

| Claim | Verdict |
|---|---|
| Qwen4 MTP deferred (`DECISIONS` 31, `qwen4.md` 90) | Not contradicted; list shows Qwen4 DFlash2/deferred-commit/`--spec-auto` alternatives → widen P2 option set (finding 6). |
| DFlash verify CPU-only (`STATUS` 136) | Describes **our Muse implementation**, not DFlash2 generally; Radiance DFlash2 kernels + Aether/Talus/DGPP drafting + BrackWhale Lite DFlash 2 support P4 GPU verify. |
| GQA-shared slower (`DECISIONS` 46, `STATUS` 129) | List has **no RDNA2 GQA measurement**. Strix "zero-spill" and Nathanw1014 "retile/LDS pad" are adjacent VGPR/cache levers. Keep claim; r99's own RDNA2 patch reports `G=4` GQA + 8-banked `qsa_select` at 4.2–5.1× on `gfx1031` with `g_max` capped for VGPR spills — a stronger lead than anything in the list (repo research, not attachment). |
| SealKV CUDA/HIP-only; no Vulkan PTQ1_0 | Gap 2 / gap 5. |

9. **Attribution additions:** if Hadrian Aether (`AETHERMF v2`), Project Maya (`src/qwen4moe/`, `LicenseRef-Maya-Attribution-1.0`), Seppia (BUSL-1.1), PrismML fork, colibri or Magnitude concepts are used, add them to the `PRIOR_ART` borrow map (currently only pre-Dec-17 projects).

## Recommended actions

**Doc edits (lead to integrate)**
- `PRIOR_ART` table/§2: fix ExLlamaV3 (ROCm 10 RDNA, 2–8 bit KV), Strata/PolyStrata stacks, Basalt matrix; add rows/paragraphs for Magnitude, Citron, PrismML fork, Arcan, Project Maya, Talus/Strix/Radiance, colibri, AMD Loom; point to `r99_research_prior_art.md`, `r99_research_llm_asm.md`, this scan.
- `PRIOR_ART §2.1`: add `--moe-cache-fit`, shared-prefix slots, `ggml-hrx`/Loom; §2.4/§2.7/§2.8: Qwen4/multi-backend/Basalt/seppia models; add a Qwen4/Inkling subsection.
- `STATUS.md:87` + `MODELS/qwen3.md:82`: SealKV wording. `femto_oracle.md:37,122` + `MODELS/femto.md` + `IMPLEMENTATION_PLAN` P1: PrismML fork/`Ternary-Bonsai*` as references; verify backends before repeating "no GPU PTQ1_0 kernel".
- `PRIOR_ART:28`: Flash-MoE caveat. `IMPLEMENTATION_PLAN` P2/P4: DFlash2-for-Qwen4/deferred-commit alternatives; QSA-prefill prior art. Borrow map: Maya/Aether/colibri/Magnitude/PrismML terms.

**Experiments/benchmarks (ranked)**
1. **Qwen4 batch/QSA prefill** (60.5 s / 2058 tokens; also unlocks MTP verify): read PolyStrata QSA prefill, Strix FP32 strip budgets, Talus Prompt-Split, Citron's Vulkan Qwen4; then batch QSA prefill. 1–2 wk.
2. **Qwen4 speculation alternative:** inspect Aether/Talus DFlash2-for-`qwen4exp` draft assets + Citron deferred-commit; compare with r94 MTP estimate (1.2–1.35×, 3–5 rounds). 0.5–1 d read; 1–2 wk experiment.
3. **Prefetch policy:** read Magnitude's per-token predictor; implement confidence-gated next-layer prefetch already designed in `ARCHITECTURE §6.2`; measure precision/wasted PCIe on Qwen3-30B/Qwen4. 1–2 wk.
4. **Multi-slot/radix prefix cache:** compare llama.cpp shared-prefix slots, SGLang RadixAttention, our single-track LCP + Q4SN snapshots; multiple prefix tracks for coding-agent use. 3–5 d; optional LMCache-style disk persistence.
5. **Per-chip tuning:** read Magnitude auto-tune + `calibrate`; kernel-config sweep (LDS pad/retile, chunk/cache auto-fit) on RX 6600M. 2–5 d.
6. **femto phase-2 pre-study:** PrismML fork (`PTQ1_0`/prism), Arcan (2-stage LM head, fused tails, wave32 WMMA), Project Maya `maya-ik2`, bitnet TL1/TL2. 1–2 d read, feed P1.
7. **Serving small win:** `/metrics` + cache/prefix introspection; then evaluate grammar/JSON-constrained decoding vs the OpenAI API gap.

**Ignore (no action):** #3–12 (except LMCache/SGLang ideas), #14–20, #22, #34–37, #45, #53, #58, #64–65, #77, #79–80, #82–92, #94–104. Read-only/clean-room: #57 (no licence), #59 (no licence), #77 (EULA), #75 `src/qwen4moe/` (attribution licence), #76 (BUSL-1.1). #29–30, #33, #42–44, #49, #66, #69, #78 target CUDA/RDNA 3.5/4 or Blackwell: read concepts, do not assume applicability to `gfx1032`/Vulkan/Windows.
