# Round 117: integrate the three verified deep-read scans (P7) into PRIOR_ART,
# fix list-only claims that the deep reads reframed, add pointers to the reports.

p = 'docs/PRIOR_ART.md'
s = open(p, encoding='utf-8').read()

start = s.index('1. **Magnitude (Apache-2.0, list) — Vulkan-capable GGUF MoE engine with the three')
end = s.index('8. **Serving small wins.**')
new = '''1. **Magnitude — Vulkan-capable GGUF MoE engine with the three things we defer
   (verified round 117).** One Rust/TS monorepo `magnitudedev/magnitude`
   (Apache-2.0; latest tag 0.3.51, not 0.3.44); **Seismic** is the kernel
   language/compiler/runtime, backends are CPU/Metal/CUDA/**Vulkan**; tiers
   VRAM → host RAM → file (`O_DIRECT`/`F_NOCACHE`). Prefetch is a measured
   **interest ledger**, not a single confidence gate: front-ring ahead/verify
   rows, token/bigram/span routing history (16 MiB host tables), and cross-layer
   co-activation `P(e_{L+1}|e_L)` (top-16, `seen≥2`), issued while a step waits
   on storage with idle PCIe. Gate is **economic**: `saving = p·s_demand − w_net`,
   admit iff `p ≥ w_net/s_demand` (`None` rejects even p=1.0; a measured
   drive-bound test admits p≈0.511, resident-bound p=0.15). Waste is tracked
   (issued/fell/cancelled/used/unused by source/depth); carryover charges
   `(1−p_eff)`; kernel gate-ahead hints are legacy/unwired. Auto-tune: on-device
   per-kernel-entry search in a separate process before load (60 s budget, no
   search on load), workload-matched (prefill/decode at 4k/64k), keyed by
   device+driver+toolchain+shapes. KV flex: KV slabs + expert bank share one
   granule pool; retained prefixes yield to claims; context fallback = largest
   fitting pow2 (floor 32K). Prefix cache: multi-entry path-keyed tree with
   shared physical rows, 2048-token checkpoints, worth
   `saved_tokens·(hits+1)/(lookups+2)`, least-worth eviction. Vulkan is real
   (1.3, 32 KiB LDS, `VK_EXT_memory_budget`, integer dot, RDNA1+ native 32-wide)
   but **not tested on gfx1032**; installer caveat stands (build from source).
   *Follow-up:* offline replay on Qwen3-30B/Qwen4 route traces → precision/
   recall + economic gate (2–4 d), then wire next-layer prefetch (1–2 wk); read
   the auto-fit formula; no RX 6600M execution yet.
2. **Citron → Citri — the only Vulkan Qwen4-35B-A3B engine in the list (verified
   round 117).** Now `kazuho/citri-qwen4-rx7900xtx` (MIT, release 0.1.4,
   2026-12-23; Citron became the Citri runtime with per-hardware engines):
   Ruby + C/C++ + Vulkan, RDNA 3 `gfx1100`, 256K, GSQ-RCO-IQ3_XXS; the macOS
   branch is a separate Metal/hybrid/`--mtp` engine. Speculation is **DFlash2
   default-on with an 0.8 GB drafter** (gufo-org/RadixArk; 5 layers, block 8,
   2048 ring, selector rank 256/top-16, taps at blocks 20/24/28/32/36, width 8
   default 2/4/8, verify 1..8 rows incl. anchor). "Deferred-commit drafting" is
   **not a draftless scheme**: `commit(count, defer:true)` stores the
   accepted-prefix restore and folds it into the *next* target submission (one
   `vkQueueSubmit`/host wait per round; `qwen4_verifier.rb`, commit `c4465db`);
   no draftless scheme exists in full history. `--looped` = three-pass quality
   adapter; `--langfix` = token table. QSA uses power-of-two chunk/tails and a
   radix top-k cutoff; dense/indexer/attention WMMA paths are non-transferable,
   but the non-matrix `attention_tile`/`qwen4_sparse_tiles` geometry and Q8 head
   layout (68 words vs our 72) are relevant. *Follow-up:* deferred-restore
   scheduling is a small verifier trick (1–3 d); DFlash2-for-Qwen4 is real but
   needs a resident ~272 MiB Q8 drafter + 242.5 MiB selector tables → 8 GB fit
   is the deciding risk (see 4); compare Vulkan shader/scheduling layout with
   `Qwen4Gpu`.
3. **Qwen4 QSA prefill / attention — verified, and headless prefill is done.**
   PolyStrata (MIT): tiled FP32 QSA scorer (32 rows × 64 pools) + 4-pass radix
   top-k is bit-for-bit; on RDNA1 RX 5700 XT 8 GB (HIP) indexer+top-k
   104.3→30.4 s and prompt 462.6→589.5 tok/s (+27.4 %) at 157,755 tokens;
   gfx103x FP32 tiling 32/128/16/8 measured +15 % at 128K on RX 6900 XT
   (RDNA2 Qwen4 hardware run pending). Our `qsa_select` is O(n_pool²) at
   4k–32k; replace with tiled FP32 scorer + radix top-k (2–3 d). Strix "QSA
   FP32 strip budgets" = key-chunk byte budget (16 query rows × 64-key strips;
   BF16 pool runs `clamp(strips/64,1,4)`, FP32 pool half the strips; 35 KiB
   LDS/241 VGPR on RDNA3.5, so concept only for 32 KiB LDS). "Looped Qwen4" is
   a three-pass quality adapter (~1.8× prefill compute), not a prefill win;
   Talus "Prompt-Split" is a Loop4-HC looped prompt/generation depth split
   (prompt still runs every pass; slower than stock), not prefill batching;
   Strix "Wave32 DPP zero-spill prefill attention" is DPP reductions +
   zero-spill VGPR/occupancy policy + four-row union-tiled QSA attend
   (compile-covered only, not device-run). **Done round 117:** non-final
   prompt tokens skip the 248,320-logit head + readback + wait (deferred queue
   drained before next host upload): 512-token A/B 14.79→13.54 s; 2058-token
   62.36→57.20 s (−8.3 %, 5.2 s), greedy ids identical; decode unchanged.
   *Next:* batched Qwen4 prefill B=8..32 on the existing 16-token GEMMs (only
   BF16 GEMM is missing) + grouped token-expert loads (2058-token estimate
   ~12–20 s); row-oriented QSA attention (8 query heads/KV head, 16 cells ×
   16 channel residues, ~8 KiB LDS, split-K partials + merge) to attack
   decode-at-2k (35.5 ms) and verify rows; tiled/radix `qsa_select` for ≥4k.
4. **Qwen4 speculation alternatives are moving outside `blk.40` MTP.** DFlash2
   for Qwen4 is real: RadixArk `Qwen4-35B-A3B-Dflash2` 0.8 GB (Apache-2.0, pin
   `162f0a55…`, config/LICENSE verified), gufo-org GGUF conversion
   (BF16/Q4_K_M); Talus runs DFlash2 default (104.3/129.5/172.3 vs MTP
   102.4/110.9/153.7 tok/s on gfx1151); Radiance finds MTP depth 2 best on
   R9700 (138→215 tok/s). **8 GB is the deciding risk, not acceptance:** Q8
   drafter ~272 MiB device weights + 242.5 MiB host-visible selector tables
   (Talus +542 MiB Q8 / +414 MiB Q4_0); streaming 272 MiB/round at 6.5 GB/s
   ≈42 ms is not viable, so it must be resident and competes with dense weights
   + 90 expert slots + QSA state. Our `blk.40` MTP lives in the host expert
   arena and streams only ~15 MB/draft (VRAM≈0); r94 estimate 1.2–1.35× once
   verify is batched. DFlash2 external yields are stronger (Citron 2.9–3.8
   emitted tokens/round; Talus 2.0–2.5) but `blk.40` acceptance on our
   GSQ-RCO file is unmeasured (llama.cpp MTP produced wrong tokens on this
   conversion, r94). *Decision:* build batched verify first; MTP first unless
   ≥0.3 GiB VRAM is free at ctx 4096; DFlash2 second; deferred-commit restore
   scheduling is a 1–3 d verifier add-on either way.
5. **llama.cpp: the list's additions are already in our pinned tree.** Pinned
   `70138320` vs master `8fc6620` (2026-12-23): delta only 20 commits, 0
   behind; no femto/prism/HRX/prefix/MoE-cache changes after the pin.
   `--moe-cache-fit`: dry-run model-level fitter (64 MiB guard band, ubatch/
   batch ladder; in-graph ops CUDA-only; Vulkan lookup/fill/book PRs #34984 and
   CPU-share #34968 open → Vulkan host fallback). Shared-prefix slots: PR
   #32358 merged 2026-12-17 — busy-donor prefix sharing (`copy_prefix_to`,
   shared KV cells, checkpoint reuse, wait only if ≥256 tokens saved) + global
   `server_prompt_cache` (`--cache-ram` 8192 MiB, `--cache-disk`,
   `--cache-idle-slots`, `find_better` by LCP/f_keep/f_sim); cell freeing can
   change another slot's logits. HRX/Loom: `GGML_HRX` default **OFF**,
   experimental TinyStories/F32–BF16 scope (#32700/#34843 merged, #35134 open).
   `am17an/llama.cpp` branches are stale; live previews are PRs #34984/#34968/
   #33327. Upstream femto/prism unchanged: no `weight_block_sizes`/`attn_rel`/
   inkling whitelist; `PTQ1_0` CPU+SYCL only; has `QWEN4EXP`, `INKLING2`,
   `INKLING2_LOOP`, `DFLASH`/`DFLASH2`, `DSPARK`, `PTQ1_0` type 143.
   *Follow-up:* multi-track prefix using donor-slot sharing + worth eviction
   (3–5 d), compare `--moe-cache-fit` with our `VK_EXT_memory_budget` auto-fit.
6. **Wave32/LDS/attention tuning signals (adjacent, mostly not RDNA2).** Arcan
   (RDNA 3 HIP) contributes fused tails and a 2-stage LM head; Radiance
   `libr2d` covers **gfx1032** (wave32 VALU, no matrix cores, no bf16 at all,
   64 KiB LDS, no async global→LDS copy) but its QSA kernels are
   libr4d/libhalo, and there is no RDNA2 Qwen4 run. Radiance `docs/QSA.md` is
   the best independent QSA spec: exactness bound 2051; 8-row union tiling
   (neighbours share 53–73 % of pages; R9700 2.81→1.59 ms at 10K) but only
   exact-to-rounding and "no faster within 0.5 %" served; selector chunks find
   local top-k then merge, exact. Strix/Talus/Nathanw1014/Libosmos are
   gfx1151/RDNA3.5/Linux-RADV or compile-only and do not automatically transfer
   to gfx1032/Windows/Adrenalin.
7. **femto-mini phase-2 pre-study — verified round 117.** `PrismML-Eng/llama.cpp`
   (`prism`, MIT, pin `d9963a7`): **real Vulkan PTQ1_0 shaders**
   (`mul_mat_vec_ptq1_0.comp` f32/f16 dequant; `mul_mat_vecq_ptq1_0.comp`
   q8_1 integer-dot gated on `VK_KHR_shader_integer_dot_product`; on AMD
   k<2048 stays f32 → `ffn_gate_up` 2304 eligible, `ffn_down` 1152 f32; `CG=3`
   "measured best on RDNA2" claim, no RDNA2 numbers); backends CPU/CUDA/HIP
   (generic)/Vulkan/SYCL/Metal; PTQ1_0 = type 143, same 28-B block/element map
   as our oracle; `PQ2_0`=142. It has **no Inkling arch**, no
   `weight_block_sizes`, no 32-wide FWHT (64..8192 only), sign widths fail
   `1152 % block_size` → **cannot load femto**; upstream PTQ1_0 remains
   CPU+SYCL only. Arcan (MIT, RDNA3 HIP Inkling-2-Mini, v0.36): same
   architecture/semantics (clip 22.6274/8, tau 8192/0.1, conv4, 48 visits,
   4 loop streams rank 64, 40 sliding + 8 global visits) but dense Q8_0/BF16
   and experts {Q8_0,Q5_K,IQ4_NL,NVFP4}, no PTQ1_0/prism → un-folded GGUFs
   only; 2-stage Q2→Q8 LM head is bit-exact (0.633→0.207 ms) and per-visit
   fusion transfers. Project Maya `maya-ik2` (MIT, CUDA+HIP, no Vulkan;
   no PTQ1_0/Q3_K/prism) independently agrees on Inkling-2-Mini semantics.
   BitNet TL1/TL2 are CPU LUTs for 2-bit I2_S, not PTQ1_0 (low relevance).
   *Next (phase 2):* port our own Vulkan PTQ1_0 GEMV pair (f32/f16 exact +
   q8_1 integer dot) first — PTQ1_0 is 86.6 % of tensor bytes and a token reads
   ~669 MB at 48 visits; add **32-wide FWHT** (`ffn_down` block 32; fork's
   Vulkan FWHT starts at 64); verify golden blocks vs `femto_cpu`; Arcan
   2-stage head + 40/8 KV layout + per-visit fusion; estimate ~1.8 GB/token
   uncached traffic (loop re-reads core 3×). No GPU execution yet.
'''
s = s[:start] + new + s[end:]

old_claims = '''**Claims re-checked against the list (no flips):** Qwen4 `blk.40` MTP deferred is
not contradicted; Muse DFlash CPU-verify is our implementation limit, not a general
one; GQA-shared slower has no RDNA2 counter-measurement in the list; PTQ1_0 has no
*upstream* GPU/Vulkan kernel (the PrismML fork exists, backend coverage unverified);
no Rust+Vulkan+RDNA2-8 GB engine appears in the list (Kinetic is a general Rust
Vulkan runtime; Citron is Ruby/C++/Vulkan; Arcan is C++/HIP), so the design thesis
in §3.4 stands.
'''
new_claims = '''**Round-117 verification (deep reads; three reports):**
[scan_qwen4_prefill_spec.md](../tools/ref/scan_qwen4_prefill_spec.md),
[scan_magnitude_llama.md](../tools/ref/scan_magnitude_llama.md),
[scan_femto_prior.md](../tools/ref/scan_femto_prior.md). Fetched repos are pinned
by commit in those reports; clones live under `tools/ref/scan_work/` (ignored);
no source copied (short quotes/concepts only, MIT/Apache; no BUSL project used).
They reframe four list claims: Citron "deferred-commit drafting" (→ DFlash2
default-on + deferred prefix-restore in the verifier), Talus "Prompt-Split"
(→ Loop4-HC looped depth split, not prefill batching), PolyStrata "Looped Qwen4"
(→ three-pass quality adapter), Strix "wave32 DPP zero-spill prefill attention"
(→ DPP reductions + VGPR policy + 4-row union tile, compile-covered only), and
resolve PrismML backends (Vulkan existing; **no Inkling support**). Qwen4
`blk.40` MTP deferred is not contradicted; DFlash2-for-Qwen4 is real but costs
~272+242.5 MiB resident on 8 GB; GQA-shared slower has no RDNA2 counter-
measurement (Radiance's 8-row union test was R9700, exact-to-rounding, not
served-faster); "no upstream GPU PTQ1_0 kernel" holds for upstream llama.cpp
(the PrismML fork has Vulkan/CUDA/Metal/SYCL/HIP-generic/CPU, still no Inkling);
no Rust+Vulkan+RDNA2-8 GB engine appears in the list, so §3.4 stands.
'''
assert old_claims in s
s = s.replace(old_claims, new_claims, 1)

old_attr = '''**Attribution if any of these concepts are adopted:** add Magnitude (Apache-2.0),
Citron (MIT), Arcan (MIT), Strix (Apache-2.0), Radiance (Apache-2.0), Talus (MIT),
colibri (Apache-2.0), PrismML fork (MIT), AMD Loom (Apache-2.0/MIT), Hadrian Aether
(MIT) to the §4 borrow map; **do not copy** from Project Maya `src/qwen4moe/`
(`LicenseRef-Maya-Attribution-1.0`), Seppia (BUSL-1.1), Rabbit/Flash-MoE/Hypura (no
licence), or Halogen/LM Studio (proprietary). Concepts only; no code fetched.'''
new_attr = old_attr + '''

**Round-117 implementation:** the headless-prefill change (skip final mHC/
lm_head + logits readback for non-final prompt tokens, drain deferred queue
before next host upload) is our own code in `qwen4_cpu.rs`/`qwen4_gpu.rs`; the
idea came from the scan's observation that `prefill` called `step` per token.
No external code was copied. Result: 512-token A/B 14.79→13.54 s, 2058-token
62.36→57.20 s, outputs identical.'''
assert old_attr in s
s = s.replace(old_attr, new_attr, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# engine_list_scan: point to the verified follow-ups.
p = 'tools/ref/engine_list_scan.md'
s = open(p, encoding='utf-8').read()
old = 'Scanned: attachment `list_of_llm_inference_engines.md` (26 KB, "NON-EXHAUSTIVE, AI\nGENERATED", veracity audit 2026-12-23; local copy `tools/ref/engine_list_source.md`).'
new = old + '''

> **Round-117 update:** the top three clusters were deep-read against the real
> repos and several list claims were reframed/verified — see
> `scan_qwen4_prefill_spec.md`, `scan_magnitude_llama.md`, `scan_femto_prior.md`
> and `docs/PRIOR_ART.md` §6. Treat this file as the round-116 list-level map,
> and those reports as the verified source.'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

# femto_oracle: PrismML verified details.
p = 'tools/ref/femto_oracle.md'
s = open(p, encoding='utf-8').read()
old = '''4. **PTQ1_0 has no GPU/Vulkan/CUDA kernel in upstream llama.cpp** (CPU + SYCL
   only; a round-116 engine-list scan notes a maintained `PrismML-Eng/llama.cpp`
   fork for `PTQ1_0`/`PQ2_0`/`dspark` Bonsai models — backend coverage unverified). The'''
new = '''4. **PTQ1_0 has no GPU/Vulkan/CUDA kernel in upstream llama.cpp** (CPU + SYCL
   only). A maintained `PrismML-Eng/llama.cpp` fork exists for `PTQ1_0`/`PQ2_0`/
   `dspark` Bonsai models and **does** have Vulkan PTQ1_0 GEMV shaders (f32/f16
   dequant + q8_1 integer dot; also CPU/CUDA/Metal/SYCL/HIP-generic), but **no
   Inkling arch, no prism per-weight blocks, no 32-wide FWHT** — it cannot load
   femto (round-117 scan `scan_femto_prior.md`). The'''
assert old in s
s = s.replace(old, new, 1)
old = '''blocks along input. No Vulkan/CUDA PTQ1_0 kernel in upstream llama.cpp (the
maintained PrismML fork exists; backends unverified — round 116 scan).'''
new = '''blocks along input. No Vulkan/CUDA PTQ1_0 kernel in upstream llama.cpp; the
PrismML fork's Vulkan PTQ1_0 shaders exist (no Inkling/32-wide FWHT) — see
`scan_femto_prior.md` (round 117).'''
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('r117 prior/source notes updated')
