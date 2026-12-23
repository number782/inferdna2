# Round 116: integrate the Dec-2026 engine-list scan into active docs.
# Source: tools/ref/engine_list_scan.md (104-item coverage, findings) and
# tools/ref/engine_list_source.md (local copy of the attachment).
# All list-derived items are marked as list claims, not re-verified.

def rw(p, pairs):
    s = open(p, encoding='utf-8').read()
    for old, new in pairs:
        assert old in s, f'{p}: anchor not found: {old[:90]!r}'
        s = s.replace(old, new, 1)
    open(p, 'w', encoding='utf-8', newline='').write(s)


# ------------------------------------------------------------------ PRIOR_ART
rw('docs/PRIOR_ART.md', [
    ('Scope: open-source LLM inference engines relevant to a single-GPU, 8 GiB, Vulkan,\nRDNA2 (`gfx1032`) target running MoE GGUFs. CUDA-specific implementation details are\nignored; where an engine is CUDA-only we extract concepts and say so. All licence\nstatements below come from the repositories\' own READMEs / API metadata as fetched on\n2026-12-17.',
     'Scope: open-source LLM inference engines relevant to a single-GPU, 8 GiB, Vulkan,\nRDNA2 (`gfx1032`) target running MoE GGUFs. CUDA-specific implementation details are\nignored; where an engine is CUDA-only we extract concepts and say so. The core survey\nwas fetched 2026-12-17; **round 116 (2026-12-24)** adds a scan of the 104-item\n`list_of_llm_inference_engines.md` attachment — full coverage/open questions in\n[engine_list_scan.md](../tools/ref/engine_list_scan.md), local copy of the source in\n[engine_list_source.md](../tools/ref/engine_list_source.md). Items marked *(list)*\ncome from that list only and were not re-verified against repos.'),
    ('| **llama.cpp / ggml** | C/C++, CPU+CUDA+Vulkan+Metal | MIT | GGUF v3 format, K-quant layouts, tokenizer/chat-template metadata, Vulkan shader inventory (`flash_attn_prefill`, `flash_attn_decode_phase_1/2`, `flash_attn_mmq_funcs`, `flash_attn_dequant`, split-K reduce), modern MoE cache flags. Primary format + numerics reference. |',
     '| **llama.cpp / ggml** | C/C++, CPU+CUDA+Vulkan+Metal | MIT | GGUF v3 format, K-quant layouts, tokenizer/chat-template metadata, Vulkan shader inventory (`flash_attn_prefill`, `flash_attn_decode_phase_1/2`, `flash_attn_mmq_funcs`, `flash_attn_dequant`, split-K reduce), modern MoE cache flags. Primary format + numerics reference. *(list adds `--moe-cache-fit`, shared-prefix slots, static `ggml-hrx`/Loom linking.)* |'),
    ('| **ik_llama.cpp** | C/C++ fork of llama.cpp | MIT | SOTA low-bit GGUF quants (IQK family, trellis-style), improved CPU/GPU MoE and prompt-processing ideas. Reference for extra quant formats later. |',
     '| **ik_llama.cpp** | C/C++ fork of llama.cpp | MIT | SOTA low-bit GGUF quants (IQK family, trellis-style), improved CPU/GPU MoE and prompt-processing ideas. Reference for extra quant formats later. *(list: `IQ1_KT`–`IQ4_KT`, Gyro Trellis, `NVFP4_KS`, `--moe-cache-cpu-share`.)* |'),
    ('| **ExLlamaV3** | Python + CUDA | MIT | EXL3 trellis quantization (2–4 bpw), paged KV, graph-captured decode. Concepts only (CUDA). |',
     '| **ExLlamaV3** | Python + CUDA (`sm_75+`) + ROCm 10 RDNA (`gfx10+`), no Vulkan | MIT | EXL3 trellis quantization (2–4 bpw), paged KV, **2–8-bit KV caches**, graph-captured decode. Concepts only for us (no Vulkan). |'),
    ('| **Strata** (Niko1221) | C++/CUDA | MIT (per Basalt credits) | Original MoE-on-consumer-GPU engine; expert placement, host-RAM streaming. PolyStrata and Basalt both build on it. |',
     '| **Strata** (Niko1221) | C++/CUDA/HIP/SYCL | MIT (per Basalt credits) | Original MoE-on-consumer-GPU engine; expert placement, host-RAM streaming. PolyStrata and Basalt both build on it. |'),
    ('| **PolyStrata** | C++/Python + CUDA (+ second engine) | MIT | Three-tier expert handling (VRAM hot set, RAM cache, SSD), RAM-expert budget, expert placement, prompt cache, benchmark methodology. The 13 models run on the "PolyStrata engine"; Qwen3.8-Flash-Next runs on Strata\'s engine. |',
     '| **PolyStrata** | C++/Python + CUDA/HIP/Metal/SYCL (`strata-poly` + second engine) | MIT | Three-tier expert handling (VRAM hot set, RAM cache, SSD), RAM-expert budget, expert placement, prompt cache, benchmark methodology. The 13 models run on the "PolyStrata engine"; Qwen3.8-Flash-Next runs on Strata\'s engine. *(list adds BasinKV, **Looped Qwen4**, **QSA prefill optimizations**; `atomic-engine` reuses `strata-poly` on 8–12 GB GPUs.)* |'),
    ('| **Basalt** (jesdga95, aesoteric fork) | C++/CUDA | MIT | MoE engine with "permanent VRAM homes" for some experts, RAM-streamed rest, unified KV pool, STQ-Trellis mixed-bitrate quants, multi-tenant KV. Concepts; CUDA code irrelevant. |',
     '| **Basalt** (jesdga95, aesoteric fork) | C++/CUDA (Blackwell `sm_120`; Ada/Ampere via forks) | MIT | MoE engine with "permanent VRAM homes" for some experts, RAM-streamed rest, unified KV pool, STQ-Trellis mixed-bitrate quants, multi-tenant KV. Concepts; CUDA code irrelevant. Forks add `.aether` packs (`qwen4exp`, `inkling2`, `deepseek41`), `--ple-io direct`, `k8v4` paged KV, Qwen4 persistent decode kernels. |'),
    ('| **seppia** | C++20 + CUDA | BUSL-1.1 (→ Apache-2.0 after 4 years) | **SealKV/`seal2` KV formats** (`k8v4`, `tq3/4`, `seal3/4/2`), per-expert GPU LRU slot cache on 12–16 GB cards, zero-VRAM host-mapped embedding tables. Concepts only (CUDA, BUSL). |',
     '| **seppia** | C++20 + CUDA (`sm_86/89/120/121`; experimental RDNA 3 HIP fork separately) | BUSL-1.1 (→ Apache-2.0 after 4 years) | **SealKV/`seal2` KV formats** (`k8v4`, `tq3/4`, `seal3/4/2`), per-expert GPU LRU slot cache on 12–16 GB cards, zero-VRAM host-mapped embedding tables; targets Qwen4-35B-A3B, Qwen3.6-35B-A3B, NemoChonk-Nano-95B-A7B, Inkling-2-Mini. Concepts only (CUDA, BUSL; no Vulkan). |'),
    ('| **Gufo** ([gufo-org/gufo](https://github.com/gufo-org/gufo)) | C++/HIP + Rust components, AMD Strix Halo (`gfx1151`, ROCm/HIP, 128 GiB unified) | MIT | Closest *peer engine* (fast-moving, Dec 2026): one model per use case with per-model kernels; **host-planned grouped MoE prefill** (routed GEMM tiles from per-layer expert counts); **prompt-prefix checkpoint cache** in RAM/disk for coding agents; **DFlash2 / built-in MTP speculative decoding** and n-gram prompt lookup; SSD expert streaming; quality-first rule ("an optimization that changes the output isn\'t one") and prefill/depth benchmark methodology. Concepts only: different GPU class, ROCm/HIP, unified memory; no code copied. |',
     '| **Gufo** ([gufo-org/gufo](https://github.com/gufo-org/gufo)) | C++/HIP + Rust components, AMD Strix Halo (`gfx1151`, ROCm/HIP, 128 GiB unified) | MIT | Closest *peer engine* (fast-moving, Dec 2026): one model per use case with per-model kernels; **host-planned grouped MoE prefill** (routed GEMM tiles from per-layer expert counts); **prompt-prefix checkpoint cache** in RAM/disk for coding agents; **DFlash2 / built-in MTP speculative decoding** and n-gram prompt lookup; SSD expert streaming; quality-first rule ("an optimization that changes the output isn\'t one") and prefill/depth benchmark methodology. Concepts only: different GPU class, ROCm/HIP, unified memory; no code copied. |\n| **Magnitude** ([magnitudedev/magnitude](https://github.com/magnitudedev/magnitude)) *(list)* | cross-platform GGUF engine, Seismic backend CPU/Metal/CUDA/**Vulkan** | Apache-2.0 | **Vulkan-capable MoE engine** with predictive per-token expert prefetching, per-chip kernel auto-tuning, and flexing KV memory; VRAM/RAM/direct-I/O NVMe tiers. Closest new peer for our deferred prefetch/auto-tune/KV-flex ideas. Installer caveat: build from source. |\n| **Citron** (`kazuho/citron`) *(list)* | Ruby + C/C++ + **Vulkan**, RDNA 3 `gfx1100` (+ macOS branch) | MIT | **Qwen4-35B-A3B on Vulkan** with deferred-commit drafting, `--looped`, `--langfix`. The only Vulkan Qwen4 in the list — compare Qwen4 shader/scheduling choices and speculation alternatives. |\n| **Arcan** (`Azcar15/Arcan`) *(list)* | C++/HIP, RDNA 3 `gfx1100` | MIT, quiet | From-scratch **Inkling-2-Mini** engine (no llama.cpp/ggml/rocBLAS): Wave32 WMMA, fused tails, 2-stage LM head, DFlash2+UBTree speculation. Read before femto-mini phase 2; confirm whether its Inkling-2-Mini semantics match `inkling2_loop`. |\n| **Strix / Radiance / Talus** *(list)* | Strix: C++ HIP/CUDA (gfx1151 / RTX PRO 6000); Radiance: C++20/HIP AMD; Talus: Rust+HIP (gfx1151, Strata lineage) | Apache-2.0 / Apache-2.0 / MIT | New **QSA/GDN/DFlash2 kernel** work and prompt-prefill tuning: Strix has "Wave32 DPP zero-spill prefill attention" and **QSA FP32 strip budgets**; Radiance ships QSA/GDN/DFlash2 kernels; Talus supports Qwen4+DFlash2 and its `strix` fork has **Prompt-Split** commits. Read for Qwen4 prefill (60.5 s / 2058 tokens) and GPU DFlash verify. |\n| **Project Maya** (`mw00/project-maya`) *(list)* | native CUDA/HIP/SYCL | MIT root; **`LicenseRef-Maya-Attribution-1.0` on `src/qwen4moe/`** | `maya-ik2`, `maya-qwen4moe` for GLM-5.3, DeepSeek-V4.1, NemoChonk, Qwen4. Clean-room/reference only for `src/qwen4moe/`; attribution required if concepts/text used. |\n| **PrismML-Eng/llama.cpp** (`prism`) *(list)* | C/C++ `llama.cpp` fork; backend coverage unstated | MIT | Maintained fork for 1-bit/ternary Bonsai models: `PQ2_0`, **`PTQ1_0`**, `dspark`. Relevant to femto-mini phase 2 and unsupported `Ternary-Bonsai*`; do **not** assume Vulkan/GPU coverage without checking. |\n| **colibri** (`JustVugg/colibri`) *(list)* | pure C, 3-tier MoE (GPU→RAM→NVMe) | Apache-2.0 | Strict zero-approximation parity, built-in MCP tooling (`coli mcp`). Concept reference for parity discipline and 3-tier placement. |\n| **atomic-engine** (`AtomicBot-ai/atomic-engine`) *(list)* | `strata-poly`-based, CUDA/MIT | MIT | Targets **8–12 GB GPUs + 16 GB RAM**: BasinKV, CUDA VMM adaptive VRAM borrowing, `--spec-auto` ("Auto 3"). Same memory class; CUDA only. |'),
    ('  `-cmoe` / `--moe-cache-mib N` / `--moe-cache-cpu-share`, and `-ncmoe`/`--n-cpu-moe`\n  for expert offload to CPU. Verified through RustingStrata\'s benchmark docs, not by\n  reading llama.cpp source in this survey.',
     '  `-cmoe` / `--moe-cache-mib N` / `--moe-cache-cpu-share`, and `-ncmoe`/`--n-cpu-moe`\n  for expert offload to CPU. Verified through RustingStrata\'s benchmark docs, not by\n  reading llama.cpp source in this survey.\n- **Dec-2026 list additions (list claims, not re-verified):** `--moe-cache-fit`,\n  shared-prefix slots, static `ggml-hrx` / AMD Loom linking; `am17an/llama.cpp`\n  previews upstream-bound CUDA MoE-caching and hybrid-offload PRs. Shared-prefix\n  slots and `--moe-cache-fit` are relevant to our multi-track prefix / cache auto-fit\n  limits.'),
    ('Fork of llama.cpp by ikawrakow focused on additional SOTA quantizations and\nperformance. Relevant: more aggressive low-bit GGUF types (IQK/IQ-family, trellis\nquants), deeper MoE tuning on consumer GPUs, faster prompt processing. No Vulkan\nadvantage for our target. Borrow: quant format definitions and dequant reference for\nIQ types when we add them (MIT, attribute).',
     'Fork of llama.cpp by ikawrakow focused on additional SOTA quantizations and\nperformance. Relevant: more aggressive low-bit GGUF types (IQK/IQ-family, trellis\nquants), deeper MoE tuning on consumer GPUs, faster prompt processing. No Vulkan\nadvantage for our target. Borrow: quant format definitions and dequant reference for\nIQ types when we add them (MIT, attribute). *(list adds `IQ1_KT`–`IQ4_KT`, Gyro\nTrellis, `NVFP4_KS`, `--moe-cache-cpu-share`.)*'),
    ('CUDA-only (Python + custom CUDA kernels). Relevant ideas: EXL3 trellis quantization\n(2–4 bpw, learned/codebook-style), paged KV, CUDA-graph-captured decode. CUDA code is\nout of scope; the trellis-quantization concept overlaps with SealKV and STQ. No code\nborrowed.',
     'No longer CUDA-only: **(list, `[VERIFIED]` v1.7.5) CUDA `sm_75+` and ROCm 10 RDNA\n(`gfx10+`)**, still no Vulkan; EXL3 trellis quantization (2–4 bpw, learned/\ncodebook-style), paged KV, **2–8-bit KV caches**, graph-captured decode. CUDA/ROCm\ncode is out of scope; the trellis-quantization concept overlaps with SealKV and STQ.\nAn earlier community `vcruz305/exllamav3-amd` gfx1151 port (WMMA GEMV, grouped MoE,\nint8 mixers, MTP) is superseded by upstream ROCm 10 support. No code borrowed.'),
    ('- **Borrow:** hierarchical placement policy, "hot set + RAM shadow + file", adaptive\n  placement thread, calibrate-once-per-model idea, benchmark reporting format.',
     '- **Borrow:** hierarchical placement policy, "hot set + RAM shadow + file", adaptive\n  placement thread, calibrate-once-per-model idea, benchmark reporting format.\n- **Dec-2026 list additions:** Strata stack is C++/CUDA/HIP/SYCL; PolyStrata adds\n  CUDA/HIP/Metal/SYCL (`strata-poly`), **BasinKV**, **Looped Qwen4**, and **QSA\n  prefill optimizations**; `atomic-engine` reuses `strata-poly` for 8–12 GB GPUs +\n  16 GB RAM (BasinKV, CUDA VMM adaptive VRAM borrowing, `--spec-auto`).'),
    ('- MoE engine for NVIDIA Ampere/Hopper/Blackwell: "unified KV pooling and RAM-streamed\n  experts". Fork adds **permanent VRAM homes** for 100 % on-device experts, skips\n  unused fetch scratch, and supports mixed-bitrate per-expert trellis packs\n  (STQ-Trellis 1.5–4.0 bpw), multi-tenant KV isolation and TTL, read-only packs, and\n  load-time full-rank overrides.',
     '- MoE engine for NVIDIA Blackwell (`sm_120`; list and `r99` both say Blackwell,\n  so earlier "Ampere/Hopper/Blackwell" was too broad; Ada/Ampere now live in forks:\n  `Basalt-Ada`, `basalt_ada`/`fork_4090`, `adamant`): "unified KV pooling and\n  RAM-streamed experts". Fork adds **permanent VRAM homes** for 100 % on-device\n  experts, skips unused fetch scratch, and supports mixed-bitrate per-expert trellis\n  packs (STQ-Trellis 1.5–4.0 bpw), multi-tenant KV isolation and TTL, read-only packs,\n  and load-time full-rank overrides.\n- **Dec-2026 forks (list):** Hadrian Aether — `.aether` (`AETHERMF v2`) packs for\n  `qwen4exp`, `deepseek41`, `inkling2`, calibrated `--expert-profile`, `--vision\n  dynamic`, DFlash2; Basalt-Ada — `hc_fused` cp.async, **`--ple-io direct`**, `k8v4`\n  paged KV, mixed expert quants; BrackWhale — **Lite DFlash 2** + Rank-256 selector;\n  `basalt_ada` fork — custom Qwen4 persistent decode kernels (`fork_4090` is the\n  active branch; `main` frozen at 0.3.0).'),
    ('- C++20/CUDA engine; relevant because it **names and measures the KV formats we care\n  about** and demonstrates a low-VRAM expert cache in a CUDA graph.',
     '- C++20/CUDA engine (`sm_86/89/120/121`; list model set: Qwen4-35B-A3B,\n  Qwen3.6-35B-A3B, NemoChonk-Nano-95B-A7B, Inkling-2-Mini); relevant because it\n  **names and measures the KV formats we care about** and demonstrates a low-VRAM\n  expert cache in a CUDA graph. An experimental community HIP fork (`seppia-hip`,\n  RDNA 3) exists separately — no Vulkan path; clean-room only (BUSL-1.1).'),
    ('- **FlashAttention-2 / FlashDecoding**: online-softmax tiling and split-K decode.',
     '- **FlashAttention-2 / FlashDecoding**: online-softmax tiling and split-K decode.\n- **Flash-MoE caveat (list):** the 2-bit ~5.74 tok/s SSD-streaming headline was\n  measured with broken JSON tool-call formatting; 4-bit ran ~4.36 tok/s; no licence\n  file — cautionary reference only.\n- **KV tiering (list):** buun-llama-cpp default-on **VBR KV** (`-ct vbr`,\n  `--vbr-vram`, `--vbr-floor`); llamAmpere 4-bit `SJ-KVaRN` + **Dynamic Tiered KV**\n  (`--kv-tier`, `--kv-gpu-tokens`) on 8–24 GB cards; LMCache KV persistence across\n  GPU/CPU/NVMe; colibri `strict zero-approximation parity`; `bitnet.cpp` TL1/TL2\n  ternary LUT kernels (CPU; precedent for ternary PTQ1_0 GEMV, different format).'),
    ('## 5. Survey gaps',
     '''## 5. Survey gaps'''),
])

# Append §6 after §5 in PRIOR_ART (before EOF) and extend §5 gap note.
p = 'docs/PRIOR_ART.md'
s = open(p, encoding='utf-8').read()
old = '''- Gufo was surveyed via its README, docs (`cache.md`, `benchmarks.md`,
  `reference-projects.md`, per-model pages) and repository layout/design records
  (`docs/internal/design/expert-stream/RFC.md`, `cache.md`, `hrx-migration/
  EXPERIMENTS.md`), not a line-by-line kernel read; its code is HIP-first and not
  runnable on our target. Its measured numbers are from Strix Halo and are quoted
  as published, not reproduced here.
'''
assert old in s
new = old + '''- **Round 116 engine-list scan (list claims):** the attached
  `list_of_llm_inference_engines.md` (104 items, AI-generated, veracity audit
  2026-12-23) was compared item-by-item against active docs and `tools/ref` research
  notes — see [engine_list_scan.md](../tools/ref/engine_list_scan.md) and the local
  copy [engine_list_source.md](../tools/ref/engine_list_source.md). **No repos were
  fetched for that scan**; `[VERIFIED]` tags there are the list's, and anything not
  previously covered in this file or the `r99_research_*` notes is a list claim to
  re-verify before use. The list is non-exhaustive and omits our closest r99 cousins
  (RustingStrata, ocak, Keyhole, AfroPK RDNA2 patch, llm.asm), so it complements
  rather than replaces [r99_research_prior_art.md](../tools/ref/r99_research_prior_art.md),
  [r99_research_llm_asm.md](../tools/ref/r99_research_llm_asm.md) and
  [r99_research_ds4.md](../tools/ref/r99_research_ds4.md).
'''
s = s.replace(old, new, 1)
s = s.rstrip() + '''

## 6. Dec-2026 engine-list scan — new adjacent work and follow-ups (round 116)

Full 104-item coverage table (C 8 / P 15 / N 81) and per-item evidence live in
[engine_list_scan.md](../tools/ref/engine_list_scan.md). Most of the 81 "new"
entries are out of scope (NVIDIA datacenter/Blackwell, Apple, Intel/NPU, desktop
wrappers, archived projects). The ~25 adjacent items that matter to this target,
and the resulting follow-ups (ranked; no experiments run yet):

1. **Magnitude (Apache-2.0, list) — Vulkan-capable GGUF MoE engine with the three
   things we defer.** Seismic backend runs on CPU/Metal/CUDA/**Vulkan**, tiers
   VRAM/RAM/direct-I/O NVMe, and claims **predictive per-token expert prefetching,
   per-chip kernel auto-tuning, and flexing KV memory**. Our `ARCHITECTURE §6.2`
   already designs confidence-gated next-layer prefetch but leaves it off; §11 says
   prefetch/online adaptation are deferred; `calibrate` profiles expert hotness only;
   KV is fixed at `--ctx`. *Follow-up:* read the predictor/auto-tune source (0.5–1 d),
   prototyped confidence-gated prefetch + kernel-config sweep (1–2 wk), verify the
   installer caveat and build from source.
2. **Citron (MIT, list) — the only Vulkan Qwen4-35B-A3B engine in the list** (Ruby +
   C/C++ + Vulkan, RDNA 3 `gfx1100`, macOS branch): **deferred-commit drafting**,
   `--looped`, `--langfix`. Our Qwen4 speculation is off and `blk.40` MTP deferred;
   deferred-commit is a distinct alternative to MTP/DFlash2. *Follow-up:* compare
   shader layout/scheduling with `Qwen4Gpu`; verify deferred-commit mechanics
   (0.5 d read; 3–5 d prototype if no new draft weights are needed).
3. **Qwen4 QSA prefill is a known community problem.** PolyStrata "QSA prefill
   optimizations", Strix "QSA FP32 strip budgets", Talus fork "Prompt-Split",
   PolyStrata "Looped Qwen4". Our 2058-token Qwen4 prefill is 60.5 s GPU vs 35.5
   ms/step decode (token-by-token), and batched prefill is both the listed gap and
   the MTP-verify blocker. *Follow-up:* read those three (0.5–1 d), feed the Qwen4
   batching/MTP work (1–2 wk).
4. **Qwen4 speculation alternatives are moving outside MTP.** Hadrian Aether
   (`qwen4exp` + DFlash2), Talus (Qwen4 + DFlash2), Radiance (QSA/GDN/DFlash2
   kernels), BrackWhale (Lite DFlash 2 + Rank-256 selector), atomic-engine
   `--spec-auto` ("Auto 3"), Citron deferred-commit. *Follow-up:* locate the
   `qwen4exp` DFlash2 draft asset (if any) and estimate batched GPU verify; compare
   against the r94 MTP estimate (1.2–1.35×, 3–5 rounds).
5. **llama.cpp moved on; multi-track prefix and cache auto-fit are prior art.**
   List adds `--moe-cache-fit`, **shared-prefix slots**, static `ggml-hrx`/Loom
   linking; `am17an/llama.cpp` previews upstream MoE-caching/hybrid-offload PRs.
   Our serve has a single LCP track and a fixed cache-reserve formula.
   *Follow-up:* read shared-prefix-slots design, multi-track prefix experiment
   (3–5 d), compare `--moe-cache-fit` with our `VK_EXT_memory_budget` auto-fit.
6. **Wave32/LDS/attention tuning signals (adjacent, not RDNA2-proven).** Strix
   "Wave32 DPP zero-spill prefill attention"; Nathanw1014 (gfx1151 Vulkan RADV)
   "wave32 retile, LDS pad tuning, quantized KV depth scaling"; Arcan "fused
   tails", "2-stage LM head"; Libosmos "0-spill DeltaNet", wave-0 softmax WMMA;
   Basalt-Ada `hc_fused` cp.async, `--ple-io direct`. Caveat: gfx1151/Linux/RADV
   and `gfx1100` do not automatically transfer to `gfx1032`/Windows/Adrenalin.
   *Follow-up:* read LDS-pad/retile and `--ple-io direct`; A/B on IQ3_XXS
   GEMV/prefill attention and Qwen4 PLE (1–3 d each).
7. **femto-mini phase-2 pre-study.** `PrismML-Eng/llama.cpp` fork for
   `PTQ1_0`/`PQ2_0`/`dspark` Bonsai models (backends unstated); **Arcan**
   (RDNA 3 HIP Inkling-2-Mini: wave32 WMMA, fused tails, 2-stage LM head,
   DFlash2+UBTree); Project Maya `maya-ik2`; `bitnet.cpp` TL1/TL2 ternary LUT;
   superposed with Aether/Seppia Inkling-2-Mini entries. *Follow-up:* inspect
   the PrismML fork's quant/backends and Arcan's kernels before writing our
   Vulkan PTQ1_0/MoE path (1–2 d read).
8. **Serving small wins.** UnbiasedHalo (llama.cpp-compatible `/slots`, `/metrics`),
   SGLang (grammar/JSON-constrained decoding, RadixAttention), colibri (`coli mcp`),
   LMCache (KV persistence across RAM/NVMe), vLLM/SGLang paged/radix prefix caches.
   Our server has `/health`, `/v1/models`, chat/completions and one prefix track;
   `/metrics` + cache/prefix introspection is ~1 d; grammar/JSON ~1–2 wk.
9. **KV tiering / budget-flex options.** buun VBR KV, llamAmpere dynamic tiered KV
   (`--kv-tier`, `--kv-gpu-tokens`) on 8–24 GB, LMCache persistence, ExLlamaV3 2–8
   bit KV, TurboQuant fork `turbo2`–`turbo6`. Mostly CUDA; read for whether any
   generic format/eviction idea fits Qwen4 QSA history or Muse host KV before
   investing; our `q4` remains simple per-32 f16-scale (KIVI-style research only).
10. **Benchmark/parity hygiene.** Flash-MoE 2-bit headline had broken JSON
    tool-call formatting (4-bit ~4.36 tok/s; no licence); Kinetic warns to verify
    exactness per backend (Vulkan/`sm_89` edge cases); colibri claims strict
    zero-approximation parity; DGPP deterministic greedy. Our per-path ids/logits
    evidence stays the standard; do not generalise Vulkan parity across drivers.
11. **Unsupported/phase-2 landscape.** List names `nemochonk` (Seppia, Project
    Maya), `Inkling-2-Mini` (Aether, Arcan, Maya, Seppia), `GLM-5.2/5.3`,
    `DeepSeek-V4/V4.1`, `Kimi K3` (Rabbit, clean-room/no licence), `Qwen3.6-35B-A3B`
    (Seppia), `Qwen3.8-Flash-Next` (Gufo, PolyStrata). No help for `gemma4`,
    `lfm3`, `minicpm5_moe`, `laguna`, `llama`/Devstral, or Qwen3.5-DFlash.
    `KTransformers` (AVX2/AVX-512 + CUDA/ROCm hybrid MoE) is context for extending
    our Q4_K/Q6_K-only CPU-share; r99's IQ CPU-kernel/`G=4` GQA/`qsa_select`
    leads remain stronger than anything in this list.

**Claims re-checked against the list (no flips):** Qwen4 `blk.40` MTP deferred is
not contradicted; Muse DFlash CPU-verify is our implementation limit, not a general
one; GQA-shared slower has no RDNA2 counter-measurement in the list; PTQ1_0 has no
*upstream* GPU/Vulkan kernel (the PrismML fork exists, backend coverage unverified);
no Rust+Vulkan+RDNA2-8 GB engine appears in the list (Kinetic is a general Rust
Vulkan runtime; Citron is Ruby/C++/Vulkan; Arcan is C++/HIP), so the design thesis
in §3.4 stands.

**Attribution if any of these concepts are adopted:** add Magnitude (Apache-2.0),
Citron (MIT), Arcan (MIT), Strix (Apache-2.0), Radiance (Apache-2.0), Talus (MIT),
colibri (Apache-2.0), PrismML fork (MIT), AMD Loom (Apache-2.0/MIT), Hadrian Aether
(MIT) to the §4 borrow map; **do not copy** from Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), Seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura (no
licence), or Halogen/LM Studio (proprietary). Concepts only; no code fetched.
'''
open(p, 'w', encoding='utf-8', newline='').write(s)

# Borrow map additions in §4.
old = '| Gufo (gufo-org/gufo) | MIT | Concepts only: grouped MoE prefill from host counts, prompt-prefix checkpoint cache, speculative/benchmark methodology; **no code** | Attribution in `NOTICE`/`THIRD_PARTY_LICENSES` (done) |'
new = old + '''
| Magnitude / Citron / Arcan / Strix / Radiance / Talus / colibri / PrismML fork / AMD Loom / Hadrian Aether (list-only, round 116) | Apache-2.0 / MIT | Concepts only; **no code fetched or copied** | Attribution in `NOTICE`/`THIRD_PARTY_LICENSES` if any concept/text or later code is used |
| Project Maya (`src/qwen4moe/`) | MIT root + `LicenseRef-Maya-Attribution-1.0` on `src/qwen4moe/` | Concepts only, clean-room; no code from that subtree | Attribution terms if referenced; avoid code |
| Seppia / Rabbit / Flash-MoE / Hypura / Halogen / LM Studio | BUSL-1.1 / none / none / none / proprietary / proprietary | Concepts only; no code, no mirrors | Clean-room / benchmark reference only |'''
assert old in s
s = open(p, encoding='utf-8').read()
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('PRIOR_ART updated')
