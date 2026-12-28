# External Qwen4-35B-A3B engines — research notes (2026-12-28)

Context: user asked about `kyokotanaami/strata-relic` (CUDA build + disk/SATA/SSD patches),
the Universal DFlash2 drafter, `Caldera-Phoenix`, `vllm` + `paiton` plugin, and
`fgroo/NoTensorStrata`. These are **comparison/research notes only**; none of these
engines runs on our target (Radeon RX 6600M 8 GB, Windows, Vulkan). Source clones
of strata-relic and upstream Strata v0.2.37 are in `S:\work\strata-research\`.

## 1. [KyokoTanaami/strata-relic](https://github.com/KyokoTanaami/strata-relic)

MIT CUDA/Windows fork-of-a-patch for upstream [Strata v0.2.37](https://github.com/Niko1221/Strata).
Patch: `patches/custom-strata-vs-v0.2.37.patch`, 37 files, +2213/−295, applied to
`7c98495a367b22cd968bb46f0a474058dbaf377b` (engine 0.1.89). MSVC `/fp:precise`,
0 `--use_fast_math` flags vs 18 in stock. Self-reported on one RTX 3060 12 GB /
Ryzen 5 3600 / 24 GB DDR4 / SATA SSD:
**160.83 tok/s pooled** (+57.2% vs stock+RadixArk 102.34; +40.4% vs matched Dari 114.59),
512K context (78.4 tok/s, 6/6 passcodes), 100% SATA-SSD Engram at 96% speed.

### Disk / SATA / SSD work — actually Engram (PLE) tiering, not a storage kernel

- Qwen4's `per_layer_token_embd.weight` (PLE/Engram) is ~15–22 GB (Q5_1 120 B/row,
  Q8_0 170 B/row; 16 heads × 160 values per token). Strata's `--ple-io direct`
  opens it with `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS`,
  completion port + 4 I/O workers (`O_DIRECT pread` pool on Linux), so the page
  cache cannot silently consume RAM. Row reads are grouped by 4 KB page (16 rows/token,
  heavy amplification) and prefetched up to 64 row-sets (`kMaxPrefetch` 32→64).
- Patch `gather_batch` selects actually-used prefetches, **retires unused tickets**,
  and submits all misses before waiting. New `PleReader::retire()` detaches destination
  buffers under the completion lock without `CancelIoEx`; in-flight reads still
  validate and warm the cache. All-hit tickets return ready immediately. Verified
  with 24k–48k rows and sentinel overwrites, I/O thread on/off.
- `--ple-ram-heads auto|N` (`PleTable::preload_heads`): budget = `min(AvailPhys,
  AvailPageFile) − 3.5 GiB`, `VirtualAlloc` + `VirtualLock`, loaded via 8 MB
  `NO_BUFFERING` sequential reads; `attach_prefix` gives the direct reader an
  immutable, wrap-around resident range (trigram heads first). 0 GiB RAM heads =
  96.0% speed vs 7 heads (151.6 vs 158.0 tok/s) while freeing 5.37 GiB RAM.
- `src/core/ranked_host_memory.hpp` (Windows/RTX30, `STRATA_RANKED_RAM=1`):
  benchmarks ~2× 64 MB page-file sections by parallel read cost, maps the fastest
  with `VirtualAlloc2`/`MapViewOfFile3` placeholders and `cudaHostRegister`s them.
  Fragile, machine-specific; upstream Linux ignores it.
- `STRATA_RESIDENT_SHADOW_MB=1024` / `STRATA_PROMOTION_SHADOW=1`: pinned rolling
  D2H expert shadow pool (budget ≤ `(avail−4 GiB)/4`) so evicted experts returning
  to VRAM avoid PCIe/RAM re-reads. CPU misses overlap device-hit GPU writes.
- Caveats: self-reported on one box; disk gains entangled with DFlash2/QSA/Q6_K
  tensor-core/AVX2 changes; RAM-head/ranked/shadow/timer features Windows-only.

## 2. [Universal-Qwen4-35B-A3B-DFlash2](https://huggingface.co/KyokoTanaami/Universal-Qwen4-35B-A3B-DFlash2)

Apache-2.0 fine-tune of Dari AI's Qwen4 DFlash2 drafter. Trained in 43 min on
1×H100 ($2.89): 5,406 rows / 3.99M response tokens, TVP loss annealing to total
variation, D-PAL position weighting (0.30 floor), rank-256 top-16 selector under
strict miss policy, L2-SP + EMA 0.995 + fake Q4_0 last 15%; Stage 2 = 312 online
D-REAL updates on 1,450 rows. Gains vs Dari: **+10.4% T=1 / +12.4% greedy EAL_T8**
(64 rows); 512-row cached 3.19 vs 3.01 EAL_T8 (T=1).

**Key lesson for our `--spec mtp`:** acceptance alone is not speed. On their
RTX 3060 + Ryzen 3600 CPU-offload system Stage 2 accepted +12.4% more drafts/step
but offered +20.3% more candidates; `ms/step = 11.74 + 2.54 × offered` rose
17.60→19.03 ms, so net speed **fell** 126.51→125.00 tok/s. They only project
+7–12% on full-VRAM GPUs. Our native MTP (`blk.40`, 30 tensors / 464 MiB,
65–93% acceptance) is the cheaper first path; measure verify ms vs offered tokens.

## 3. [rosereaver92/Caldera-Phoenix](https://github.com/rosereaver92/Caldera-Phoenix)

Windows companion launcher for [Caldera](https://github.com/yassinsolim/caldera)
Qwen4 STQ 3.000 bpw on RX 9070 XT 16 GB (HIP 7.2.1, gfx1201). No engine patch.
1M context, NVFP4 KV, DFlash2, 0.5 GiB expert budget, 1 slot, direct n-gram reads.
Fresh 1.04M-token prompts: 1,164–1,267 s to first text, 897→824 PP tok/s,
68.9–79.3 gen tok/s; 15/20 and 20/20 on checks. Continuation reusing 1,046,080
tokens: 12.88 s / 106.9 tok/s.

**Borrowable ideas**: check `min(AvailPhys, AvailPageFile)` (Windows commit, via
`MEMORYSTATUSEX.ullAvailPageFile`) before launch; thresholds 15.5 GiB RAM / 20 GiB
commit for 131k–524k and 17/23 GiB for >524k; defer when GPU ≥70% busy or
≥4 GiB dedicated VRAM in use; sample commit every 0.5 s and gracefully stop under
1450/980 MiB; never silently shrink context. Set `--conversation-cache-min-tokens`
above max context to stop a 3.65 GiB idle conversation parking copy.

## 4. [Eliovp-BV/paiton-vllm-plugin](https://github.com/Eliovp-BV/paiton-vllm-plugin) + vLLM

Regular vLLM 0.29 / ROCm 10 + plugin supplying proprietary-compiled HIP kernels;
Linux Docker, Radeon AI PRO R9700 32 GB only. Qwen4 3-bit: **369 tok/s** weighted
decode (1 request), **14,007 tok/s** prefill at 5.9k (default **lossy fast prefill**:
8,192-token chunks, E4M3 8-bit activations; `--exact-prefill` 10,895 tok/s),
843 tok/s total at 8 concurrent; 499,712-token window, 1M with `--kv-host`.
`--low-ram` keeps the 19.7 GiB n-gram table on disk (host RAM ~25→5 GiB) at
**5–8% decode slowdown** — independent confirmation that SSD PLE tiering works.
Pins/checksums all weights, runtime bundles, and config locks; graph compile
5–6 min on new settings. Not adoptable on RX 6600M/Windows/Vulkan.

## 5. [fgroo/NoTensorStrata](https://github.com/fgroo/NoTensorStrata)

MIT full fork of Strata targeting **consumer AMD RDNA2/RDNA1** (RX 6800 16 GB,
Ryzen 7 5800X3D, 64 GB DDR4; Linux + Windows), with hermetic TheRock 10.4.0
runtime (no `/opt/rocm`) and V2 content-addressed rocBLAS tuning tables.
Qwen4 (`GSQ3XXS`, DFlash2, `nvfp4` KV): **~2,296 PP / 114–122 dec tok/s** at
14.16 GiB VRAM, 20/20 needle ladder to 200K, 4/4 tool calls; Windows 7-arch
prebuilt ~1,930 PP / 84–146 dec. Key ideas:
- **NVFP4 KV default** (`--kv nvfp4`): fastest decode across fp16/int8/q4_0/nvfp4
  on their 4-KV comparison; 144 B/row (5,760 B/token), ~1.4 GiB host KV at 256K.
- **RAM KV streaming** (`--kv-resident 32768` on >32K context): keeps only a
  resident KV window in VRAM, older blocks in host RAM.
- **RDNA2 kernels**: EXPDEC expert kernels, IQ1/IQ2 expert family, Wave32 DFlash2
  Q4 GEMM, `fdot2` QSA, `sdot4_i32` Q8_G32 trunk shadow, padded SWA prefill,
  per-quant GGUF MoE decode kernels (22–40 VGPR, 0 spills).
- **Hugepages (Linux host memory guide)**: pinning a ~13.2 GiB Qwen4 expert arena
  on THP causes compaction that triggers AMD KFD GPU evictions → bimodal decode.
  Reserving `vm.nr_hugepages ≈ 7000` of 2 MiB pages at boot moved load eviction
  time from 33–72 s to 21 ms and real agent workloads from 26–39 to 42–46 tok/s.
  Windows counterpart is their `-EnableLargePages` (2 MiB large pages).
- `STRATA_VERIFY_DEVICE_HITS=1` + `--pcie-frac 0` gave +6.4–9.3% decode, bit-exact.

## Applicable conclusions for inferdna2 (RX 6600M 8 GB / Windows / Vulkan)

1. **Memory guards**: add `MEMORYSTATUSEX` commit-headroom + competing-GPU checks
   to `qwen4_serve.ps1`, plus large-page awareness on Windows.
2. **PLE tiering**: our `per_layer_token_embd.weight` (21.76 GB Q8_0, 170 B/row)
   is read via GGUF mmap/page cache in `qwen4exp.rs::ple_embedding`. Strata-style
   direct unbuffered reads + RAM-head prefetch is the template if cold PLE reads
   show up; with 96 GB RAM, page cache likely already wins — benchmark first.
   Paiton's `--low-ram` (5–8% cost for 19.7 GB on disk) is the useful upper bound.
3. **MTP/spec**: acceptance ≠ speed; include offered-token verify cost in every
   benchmark before adding a drafter.
4. **Quality reports**: Paiton's exact/lossy KV/prefill framing pairs well with
   our `q4-qsahost` finding (q8_0 K/V near-tie amplification; `INF_QWEN4_QSA_KV=f16`).
5. **Not portable**: CUDA/HIP kernels, ROCm/TheRock bundles, Paiton's compiler —
   all require toolchains/GPUs we do not have.

## 6. Live local Strata run on the same RX 6600M (user log, 2026-12-28 22:43)

The user ran the community `strata.exe` build on **this same RDNA2 RX 6600M**
with `trunk40-Qwen4-35B-A3B-UD-Q4_K_XL.gguf` + separate MTP `blk.40` pack
(`--mtp C:\strata\model\mtp-rt-blk40 --spec 3 --spec-min-p 0.5`, `--ple-io direct`,
`--kv q4_0`, `--max-context 262144`, `--kv-resident 20480`, `--vram-reserve-mib 1024`):
**37.9 tok/s** on a 154-token answer (36.5% expert cache hit), 262,144 ctx,
ready in ~1–2 min. Key log facts worth chewing on:
- **PCIe probe measured 6.8 GB/s host→device** and set `pcie_frac 0.19`
  (vs default 0.55); `STRATA_VERIFY_DEVICE_HITS=1` then forces `pcie_frac 0.00`
  (on-device VRAM hit planning). Our own GPU batch DMA was 8.07 s for p257;
  the PCIe-bound expert cache fill is the shared bottleneck and both engines
  solve it by avoiding host→device transfers for misses.
- **Native pack + mapped host memory**: 19.92 GiB experts loaded at 1.65 GiB/s
  in 21 s; only 538 experts (1.04 GiB) in the VRAM cache; 492 native projection
  matrices (1770.66 MiB) loaded in 1.2 s; token embedding IQ4_NL (273 MiB)
  stays in mapped host memory; `per_layer_token_embd.weight` is **not** in the
  trunk GGUF (served from a separate Engram file via `--ple-io direct`).
- **RDNA2-specific defaults**: `gfx103 (RDNA2): 42 exact speed switches`
  (`MTP_FUSE_HEAD_GR`, `GDN_*`, `EXPERT_V2`, `PF_*`, `SPEC_COST`,
  `MULTI_BLOCK_ARGMAX`, ...), plus `HIP_FAST_DEC`, `HC_UPMIX`, `simt2 QSA
  selector`, `DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0` for RX 6000. Their MTP
  path fuses the head/GDN and uses cost-based `--spec-min-p 0.5` gating —
  exactly the GPU-draft + batched-verify + cost-model work our round-8/11
  measurements showed is required before MTP can beat non-spec here.
- **Memory guard**: `limit 95.9 GiB (meminfo), current 71.5 GiB, available
  24.5 GiB, floor 4096 MiB` — same `MemAvailable`/commit discipline as
  Caldera-Phoenix.
- **Context/KV tiering**: `--kv q4_0` + `--kv-resident 20480` (20,480 KV cells
  on GPU, rest streamed/host) gives 262K context on an 8 GB card. Our GPU QSA
  caps at 131072 (800 MiB at 65k, 1600 MiB at 131k) and needs 850 MiB at
  40k with f16; adding a resident-window KV tier is the analogous lever.
