# Round 116 handoff — engine-list prior-art scan integrated

Follow-up to round 115 (`82536fc`, `ff56a99`, `c616608`). No code or model
changes; prior-art research + docs.

## Input

User-supplied attachment `list_of_llm_inference_engines.md` (26 KB, 104 items,
"AI generated / may contain errors", last veracity audit 2026-12-23). A subagent
(`engine-scout`) inventoried all 104 items and compared them against active docs,
`docs/HISTORY/`, and `tools/ref` research notes. **No repositories were fetched**
— every list claim is marked as such; `[VERIFIED]` tags are the list's.

Deliverables from the scan:
- [engine_list_scan.md](S:/work/inf/tools/ref/engine_list_scan.md) — 193 lines;
  coverage table (104/104: **C 8 · P 15 · N 81**), top new knowledge with
  citations/follow-ups, doc-gap fixes, ranked actions.
- [engine_list_source.md](S:/work/inf/tools/ref/engine_list_source.md) — local
  copy of the attachment (read-only original untouched).

## New knowledge (highlights; list claims, not re-verified)

Most of the 81 new items are irrelevant (NVIDIA datacenter/Blackwell, Apple,
Intel/NPU, wrappers, archived). ~25 adjacent items matter:
1. **Magnitude** (Apache-2.0) — cross-platform GGUF MoE engine with a **Vulkan**
   (Seismic) backend: predictive per-token expert prefetch, per-chip kernel
   auto-tuning, flexing KV memory; VRAM/RAM/direct-I/O NVMe tiers. Maps directly
   to our deferred prefetch / auto-tune / KV-flex items.
2. **Citron** (`kazuho/citron`, MIT) — Ruby+C/C+++**Vulkan** Qwen4-35B-A3B on
   RDNA 3 `gfx1100` (+macOS), **deferred-commit drafting**, `--looped`,
   `--langfix`. Only Vulkan Qwen4 in the list; closest shader/scheduling
   comparison and a non-MTP speculation alternative.
3. **Qwen4 QSA prefill cluster** — PolyStrata "QSA prefill optimizations",
   Strix "QSA FP32 strip budgets", Talus "Prompt-Split" + Qwen4/DFlash2; targets
   our 60.5 s / 2058-token prefill and the MTP-verify blocker.
4. **Qwen4 speculation alternatives** — Hadrian Aether (`qwen4exp` + DFlash2),
   Talus (Qwen4 + DFlash2), Radiance (QSA/GDN/DFlash2 kernels), BrackWhale
   (Lite DFlash 2 + Rank-256 selector), atomic-engine `--spec-auto`; MTP
   `blk.40` is not the only path others take.
5. **femto phase-2 pre-study** — `PrismML-Eng/llama.cpp` fork for
   `PTQ1_0`/`PQ2_0`/`dspark` Bonsai (backends unstated), **Arcan** (RDNA 3 HIP
   Inkling-2-Mini: wave32 WMMA, fused tails, 2-stage LM head, DFlash2+UBTree),
   Project Maya `maya-ik2`, `bitnet.cpp` TL1/TL2 ternary LUTs.
6. **llama.cpp moved on** — `--moe-cache-fit`, **shared-prefix slots**, static
   `ggml-hrx`/Loom linking; `am17an` previews upstream MoE-cache/hybrid-offload.
7. **Wave32/LDS/attention tuning** — Strix "Wave32 DPP zero-spill prefill
   attention", Nathanw1014 (gfx1151 RADV) wave32 retile/LDS pad/quantized KV
   depth, Libosmos 0-spill DeltaNet, Basalt-Ada `--ple-io direct`/`hc_fused`.
   gfx1151/Linux/RADV tuning does not automatically transfer to gfx1032/Windows.
8. **KV tiering** — buun VBR KV, llamAmpere dynamic tiered KV, LMCache
   persistence, ExLlamaV3 2–8-bit KV, TurboQuant fork `turbo2`–`turbo6`.
9. **Serving** — SGLang grammar/JSON decoding + RadixAttention, UnbiasedHalo
   `/slots`+`/metrics`, colibri `coli mcp`; `/metrics` + prefix introspection is
   a ~1 d win; grammar/JSON 1–2 wk.
10. **Benchmark/parity hygiene** — Flash-MoE 2-bit headline had broken tool-call
    JSON (4-bit ~4.36 tok/s; no licence); Kinetic warns per-backend exactness;
    colibri strict zero-approximation parity; DGPP deterministic greedy.

## Doc inaccuracies fixed

- `PRIOR_ART`: ExLlamaV3 "CUDA-only" → CUDA `sm_75+` + ROCm 10 RDNA `gfx10+`
  (no Vulkan), 2–8-bit KV; Strata C++/CUDA/HIP/SYCL; PolyStrata CUDA/HIP/Metal/
  SYCL + BasinKV/Looped Qwen4/QSA prefill; Basalt narrowed to Blackwell `sm_120`
  (+Ada/Ampere forks), forks described; seppia CUDA-only + HIP fork + model set;
  Flash-MoE caveat; added pointers to `r99_research_*`; new §6 with 10 findings
  and §4 borrow-map additions.
- `STATUS.md` / `MODELS/qwen3.md`: SealKV wording → upstream seppia C++20/CUDA,
  experimental RDNA 3 HIP fork, no Vulkan.
- `tools/ref/femto_oracle.md`: PTQ1_0 claim narrowed to "no GPU/Vulkan/CUDA
  kernel in upstream llama.cpp"; notes PrismML fork (backends unverified).
- `MODELS/femto.md`, `MODELS/qwen4.md`: prior-art pointers for phase-2 / Qwen4
  gaps (Arcan/PrismML/Maya/bitnet; Citron/QSA prefill/DFlash2 alternatives).
- `IMPLEMENTATION_PLAN`: new **P7 — Prior-art follow-ups** (ranked, with
  effort estimates; read-only, nothing started); `STATUS` next step 6;
  `README` status rounds 1–116; `tools/ref/README` scan entry.

Claims re-checked with no flip: Qwen4 MTP deferred; Muse DFlash CPU-verify is
our limit; GQA-shared slower has no RDNA2 counter-measurement in the list;
no Rust+Vulkan+RDNA2-8 GB engine in the list (`r99` cousins still closest);
"no GPU PTQ1_0 kernel" holds for upstream only (PrismML fork unverified).
The list **omits** r99 cousins (RustingStrata, ocak, Keyhole, AfroPK RDNA2
patch, llm.asm) — `engine_list_scan.md` complements, not replaces, `r99_*`.

## Verification

- No Rust code changed; `cargo test --release --workspace` not re-run needed
  (prior green at round 115: engine 60 + 13 ignored, gguf 10, model 3, serve 6,
  tokenizer 4).
- `python tools/ref/check_links.py --all` → 36 files, 0 problems (after
  anchor fix).
- `engine_list_scan.md` internal report links and sources not fetched.

## Files changed

- new: `tools/ref/engine_list_scan.md`, `tools/ref/engine_list_source.md`,
  `tools/ref/round116_handoff.md`, `tools/ref/r116_docs.py`,
  `tools/ref/r116_docs2.py`
- docs: `docs/PRIOR_ART.md` (major), `docs/STATUS.md`, `docs/IMPLEMENTATION_PLAN.md`,
  `README.md`, `docs/MODELS/qwen3.md`, `docs/MODELS/qwen4.md`,
  `docs/MODELS/femto.md`, `tools/ref/femto_oracle.md`,
  `docs/HISTORY/ROUNDS.md`, `tools/ref/README.md`

## Next (from P7; none started)

Read Qwen4 QSA prefill work (PolyStrata/Strix/Talus/Citron) → feed batched
prefill; evaluate Qwen4 DFlash2/deferred-commit alternatives to MTP; read
Magnitude prefetch/auto-tune; multi-track prefix experiment; femto pre-study
(PrismML fork/Arcan/Maya/bitnet); `/metrics`; grammar/JSON decoding. Verify
any list claim against the actual repo before relying on it.
