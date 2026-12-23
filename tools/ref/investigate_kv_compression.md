# KV-cache compression in inferdna2: state, "SEAL2", feasibility on RX 6600M / Ryzen 5700X, and recommendations

Status: low-priority read-only investigation, 2026-12-23. No builds, no GPU runs, no
engine edits (only this file was created). Hardware: RX 6600M (gfx1032, RDNA2, 8 GiB),
Ryzen 7 5700X (Zen3, 8C/16T, AVX2/FMA/F16C), 96 GB host RAM, Windows. Round 107
(QSA on GPU) was in the working tree while this was written; line numbers for
`qwen4_gpu.rs` / `qwen4_cpu.rs` may shift by a few lines until it is committed.

Confidence labels: **[M]** measured on this machine (cited log/doc), **[C]** code/derived
from source, **[W]** web source, **[I]** inference/estimate (not measured).

---

## TL;DR

1. **"SEAL2" is not a separate method.** There is no arXiv/GitHub/HF KV-cache method
   named SEAL2. The name is the **`seal2` format of SealKV** (Seppia's names:
   `seal4`, `seal42`, `seal3`, `seal2`), i.e. the 2-bit K / 2-bit V member of the
   family. The paper is **SealKV** (arXiv:2612.02036, 1 Dec 2026; ICLR'27 submission;
   Dao-AILab code). It is real and it is *exactly* the "quantize after a block completes,
   keep the newest tokens in BF16, read codes directly in attention" idea: a 128-token
   sink + 256-token BF16 window stay full precision, older 16-token blocks are sealed
   once and CPTC-trellis-coded to 2–4 bits, and fused dequant-attention reconstructs in
   registers with no write-back. Seppia's `170hx-qwen4` engine implements `seal2/3/42/4`
   for **Qwen4-35B-A3B's 10 QSA layers (D=256)**; its default is `seal4`, `seal2` is the
   1M-context option (3.01 KiB/token vs 20 KiB/token BF16, 6.6x smaller). It is a
   CUDA/HIP kernel + codec co-design, not a free background job; at batch 1 the reported
   speed is only 0.93–1.07x BF16 (the 2.8–3.4x is from fitting more concurrent requests).
   A llama.cpp Vulkan patch exists but **does not support sparse attention / Qwen4 QSA**;
   the AMD kernel is gfx1201 (RDNA4), not RDNA2. There is no RDNA2/Vulkan `seal2`.
2. **The literal idea — "spend idle cycles to compress the KV in place, no separate
   Q8/Q4 mode" — is mostly a false economy, with one real kernel of truth.**
   - Real: deferred/block sealing and a hot window (SealKV) is a valid, better way to
     compress a growing cache; Downshift (arXiv:2612.18060) does literal in-place
     bit-dropping (nested INT8, drop low-order bits within one decode step) when VRAM
     pressure hits.
   - False/impractical: memory savings require the KV to *be* in the compressed format
     and the attention kernel to *read* that format — you always need a compressed
     layout + dequant read path (a "mode"). Encoding itself is cheap (Qwen4: only 10,240
     values/token; the whole 660 MiB @16k is ~10 ms of GPU traffic one-off), so
     backgrounding it buys little. Literal in-place shrinking of one contiguous VRAM
     allocation needs compaction/indirection or a block allocator; CPU-side compression
     of VRAM KV wastes the already-saturated ~7 GB/s PCIe. The user's intuition is right
     about *tiering* (newest full precision, old sealed once), not about *free* compute.
3. **For inferdna2 the best first move is write-time quantized QSA K/V, not background
   in-place: `q8_0` (or `f16` as a low-risk stepping stone), pool kept f32.**
   - Qwen4 QSA history is f32, `40 KiB/token`, 10 layers: **660 MiB @16k, 1320 MiB
     @32k**. It is capacity, not bandwidth, that hurts: QSA reads only the top-2048
     selected cells (~80 MiB/token unique at long ctx, independent of ctx after 2k), so
     direct attention savings from compression are small (~0.3–0.8 ms/token). Capacity
     is the lever: at 16k the 660 MiB drops the expert cache from 90 to **76 slots**;
     at 32k to **59 slots** (measured r160/r161 logs). `q8` (≈190 MiB @16k, ≈380 @32k)
     restores ≈87–90 slots @16k and ≈83 @32k, or allows 2x context in the current
     budget. `f16`: 340/680 MiB. `q4`: 110/220 MiB. `seal2`-class: ≈60–75/≈130–145 MiB.
   - Expected end-to-end gain: ~0.5–1.5 ms/token @16k and ~1.5–3 ms/token @32k from
     fewer expert misses, plus ~0.3–0.8 ms attention; i.e. a few % at short context,
     ~5–10% at 32k, and the real win is running 32k comfortably. **If Qwen4 32k/long
     context is not a goal, this is low priority versus PCIe/cache and weight levers.**
   - f16 is nearly lossless and trivial; q8_0 (per-32 absmax, f16 scale) is likely
     near-lossless and 3.76x smaller; q4 at 7.1x is where quality risk starts
     (per-channel K + per-token V, KIVI-style, and/or hot window needed).
4. **Muse/Qwen35**: Muse KV is f32 in *both* host RAM and VRAM (host is canonical);
   at ctx 4096 it is 260 MiB host + ~156 MiB VRAM (31 GPU layers); at 16k it is 572 +
   348 MiB; at 32k 988 + 604 MiB. For the ~31 GPU layers, q8 cuts the VRAM copy
   124/156/348/604 → 33/41.5/92.5/161 MiB at 2k/4k/16k/32k, i.e. frees ~114 MiB @4096
   (not a full 186 MB layer), ~255 MiB @16k (one layer), ~443 MiB @32k (up to two
   layers), and halves-to-quarters full-attention reads; but at default 2048–4096 the direct
   gain is <1 ms/token. Treat as a long-context play, not a default. Qwen35
   full-attention KV is f32 VRAM-only (full layers only); f16 there is a simple 2x if
   long Qwen35 context matters.
5. **Hardware**: RX 6600M has int8 dot4 at **21.5–24.4 TOPS** (≈5x fp32) and fp32 FMA
   4.40 TFLOPS, but **fp16x2 FMA is only 2.6–3.0 TFLOPS** on this driver (slower than
   fp32) — use f16 for *storage/conversion* (`packHalf2x16`/`unpackHalf2x16`, already
   used by the q8/q4 KV kernels), not for math. Production shaders use no int8 dot and
   no fp16 arithmetic; `shaderIntegerDotProduct`/`shaderFloat16`/`shaderInt8` are
   enabled and only exercised by `alu_dp4.comp` / `alu_half2.comp`. For q8 K dots,
   quantized-Q int8 dot4 is possible but attention is not ALU-bound; f32 dequant+FMA is
   fine. Zen3 has AVX2/FMA/F16C but **no AVX-512 and no VNNI**; the CPU already uses
   `vpmaddubsw`/`vpmaddwd` for Q8_K weight dots; F16C is available but unused and is
   the right tool for CPU-side f16<->f32. RDNA2 ISA has 4-bit dot (`v_dot8_i32_i4`)
   but Vulkan's `GL_EXT_integer_dot_product` only exposes 4x8-bit / 2x16-bit dot, so
   q4 must be nibble-unpacked to int8/f32 in GLSL.

---

## 1. Current KV / context state in inferdna2

### 1.1 What exists today

| Backend | KV storage | Format | Location | Notes |
|---|---|---|---|---|
| `Qwen3` dense (`Engine`) | paged, 64-token blocks, `[layer][block][kv_head][64][row]` | `--kv f16\|q8\|q4`; default q8 | device-local VRAM | q8_0 / q4_0 per-32 absmax, f16 scales; `row_bytes = (hd/32)*2 + hd` (q8) or `+ hd/2` (q4) |
| `Qwen3` MoE (`MoeEngine`) | same paged layout | `--kv`, default q8 | VRAM | same shaders (`kv_store_both_*`, `attn_prefill*`, `attn_decode_split_*`) |
| `Qwen4` (`Qwen4Cpu` + `Qwen4Gpu`) | QSA history: `[layer slot][pos][n_kv=2][hd=256]`, K and V separate; plus indexer pool | **f32 only** | VRAM when GPU QSA on; host `Vec<f32>` on CPU/host-QSA fallback | `qwen4_gpu.rs:53-66`, `qsa_prep/select/attend.comp`; round 107 |
| `Muse-Glimmer` (`MuseCpu`/`MuseGpu`) | `[layer][n_kv=2][cache_len][hd=128]`, f32; SWA ring `cache_len=min(2048,ctx)`, full layers `ctx` | **f32 only** | host allocation always (canonical for snapshots/CPU layers) **and** VRAM copy for offloaded layers | `muse_cpu.rs:2361-2423`, `2561-2575`; `muse_gpu.rs:418-440`; `muse_qkprep.comp:88-94` |
| `Qwen35` / `Qwen35Moe` | full-attention layers only (`(l+1)%full_interval==0`), `[n_slots][ctx][n_kv][hd]` f32; GDN conv/delta state fixed f32 | **f32 only** | VRAM | `qwen35.rs:860-870`, `qwen35moe.rs:1347-1354`; `--kv` forced/ignored (`F16` reported, `runner.rs:72-80`, `qwen35.rs:1117-1118`) |

`KvFormat` and row sizing: `crates/inferdna2-engine/src/lib.rs:65-98`. For `hd=256`
q8 row = 272 B, q4 row = 144 B (`lib.rs:89-96`); `q8/q4` require `hd % 64 == 0`
(`lib.rs:1339-1343`). Dense KV allocation/row math: `lib.rs:1478-1494`; store
dispatch `lib.rs:1143-1239`. KV store kernels are write-time quantizers
(`shaders/kv_store_q8.comp`, `kv_store_both_q8.comp`, `_q4`, `_f16`), decode kernels
dequantize on the fly (`attn_decode_split_q8.comp:22-31,51-66`;
`attn_decode_split_q4.comp:33-46`). So **the "separate Q8/Q4 mode" already exists for
Qwen3 dense/MoE only**; it is not wired into Qwen4, Muse, or Qwen35.

Qwen35 GDN state and Qwen4 GDN state are fixed-size recurrent state (`conv_hist`,
`delta`), **not** a per-token KV cache; they are out of scope for this question. Note
Qwen35 also allocates 16 per-token GDN checkpoints for verify rollback (~840 MiB for
dense qwen35, `qwen35.rs:1368-1375`) — that is scratch, not KV.

### 1.2 Qwen4 QSA: the main case

Geometry (`qwen4_gpu.rs:53-61`, validated against `prepare_qsa`): 16 query heads, 2 KV
heads (GQA 8), `hd=256`, 4 indexer heads × 128 dims, 4 cells per indexer pool
(`KPOOL=4`), `TOPK=2048`, `NROT=64`, 10 QSA layers (30 GDN + 10 QSA), `QSA_MAX_CTX=32768`.
GPU history layout (`qsa_prep.comp:55-67,150-159,175-210`): K stored **after per-head
RMSNorm + partial NeoX RoPE**; V stored **raw**; both f32, `kvbase = slot*ctx*512 +
pos*512`. Indexer pool: raw 4-cell ring + pooled mean→RMSNorm→RoPE (f32, 128 dims per
4 cells). `qsa_select` scores all pools and picks top-512 pools (≡2048 cells) + 3 tail
cells (`qsa_select.comp:35-45`); `qsa_attend` is one workgroup per query head (grid 16),
each head reading K/V for its KV head over the selected cells (`qsa_attend.comp:33-48,77-86`).

Size: per token per layer K+V = `2 KV heads × 256 × 4 B × 2` = **4096 B = 4 KiB**;
×10 layers = **40 KiB/token**. Pool = 128 f32 per 4 tokens per layer = 128 B/token/layer
= **1.25 KiB/token** for 10 layers. This matches the round-107 logs exactly:
`ctx=16384, 660 MiB K/V+pool state`; `ctx=32768, 1320 MiB` (`tools/ref/r160_16384.err`,
`r160_32768.err`; `M6_RESULTS.md:13`).

Current location: **VRAM, device-local** (`qwen4_gpu.rs:3589-3595` allocate `khist`,
`vhist`, `pool` via `alloc_bytes` → `DEVICE_LOCAL`; `prepare_qsa` at ~3557). When GPU
QSA is on, the host `QsaState { k_hist, v_hist, pool }` (`qwen4_cpu.rs:317-321`) is
**not updated** — only the host-QSA fallback path updates it (`qwen4_cpu.rs:1097-1136`
vs `1173-1194`). `prepare_qsa` reallocates from scratch when `max_ctx` grows (no copy of
old history; ~3557-3660), and `set_max_ctx` calls it (`qwen4_cpu.rs:737-741`). This
matters for any snapshot/rollback or dynamic-format work (see §5 pitfalls). Qwen4 has
no state snapshots today (`runner.rs:329-355` only qwen35/muse; `session.rs` says
"stateful GDN/QSA: no prompt-prefix reuse yet").

Current VRAM / cache-slot tradeoff [M] (`M6_RESULTS.md:13`; r160 logs; r161):

| ctx | QSA K/V+pool f32 | Expert cache slots | cache data | 48-gen decode | Notes |
|---:|---:|---:|---:|---:|---|
| 2048 | 83 MiB | 90 | ~3.9 GiB | — | cache cap |
| 4096 | 165 MiB | 88 | 3970 MiB | — | 8-gen 37.7 ms in r160; 48-gen not logged here |
| 16384 | 660 MiB | **76** | 3428 MiB | **32.3–32.4 ms** (GPU QSA; M6 r107) | r161: 33.6 ms @48-gen in a noisier run |
| 32768 | 1320 MiB | **59** | 2661 MiB | — (short prompt r160 8-gen 37.4 ms; long ctx not measured) | |

Cache-slot cost: round 102 sweep `INF_QWEN4_CACHE_SLOTS`: 90 → 44.9 ms, 24 → 52.4 ms,
8 → 71.0 ms, 1 → 93.6 ms (16-gen, pre-QSA-GPU; `M6_RESULTS.md` round 102 entry;
`tools/ref/round102_handoff.md`). At 76 vs 90 slots and 59 vs 90 the penalty is smaller
but real; 90/45.1 MiB per slot ≈ 4.05 GiB, i.e. the 4 GiB u32 cache cap is the binding
constraint (`qwen4_gpu.rs:46-66` and ~1277-1299 planner; `round106_handoff.md` §4.2).
The planner (`qwen4_gpu.rs:1277-1298`) sets `cap = 90 - ceil(max(0, qsa_bytes + 64 MiB
- 160 MiB) / per_slot)`, min 8, using `QSA_BASE_FREE_MIB=160`, `QSA_FREE_MARGIN_MIB=64`.
With ~45 MiB/slot this predicts **≈87–90 slots @16k** and **≈83 @32k** for q8
(estimates [I]; the measured 76/59 bracket the formula within a slot or two).

Attention traffic [I, from code geometry]: `QSA` sparse attention reads only selected
cells. At long ctx (`n_cells ≥ 2051`), unique K+V read per layer = `2051 × 2 × 256 ×
4 × 2` ≈ 8.0 MiB, ×10 = **~80 MiB/token**; plus `qsa_select` pool reads: `n_pool =
ctx/4`, 128 f32 each → 2 MiB/layer @16k, 4 MiB/layer @32k → **20 / 40 MiB/token**.
Head amplification: 16 q heads / 2 kv heads = 8x → ~640 MiB of K/V load requests at
long ctx, which should mostly hit L2/Infinity Cache because all 16 heads read the same
selected cells in the same order (unique per layer 8 MiB; RX 6600M has 32 MiB Infinity
Cache per M0 notes). So QSA attention at 16k/32k is likely **~1–3 ms/token**, not a
bandwidth wall; the 660–1320 MiB is a *capacity* cost, not a per-step read cost. Direct
attention saving from 4x KV compression is therefore ~0.3–0.8 ms/token; the capacity
(extra cache slots / 2x ctx) is the real prize. (Estimate; the new ignored
`qsa_gpu_bench` in `qwen4_gpu.rs` already has dense-8 and sparse-2100 cases and can be
extended to time f32 vs f16/q8.)

### 1.3 Muse-Glimmer

Geometry (`muse_cpu.rs:4`; `ARCHITECTURE.md:1230-1232`): 52 layers, 32 q heads / 2 KV
heads × 128, 3:1 SWA-2048 / full layers (39 SWA + 13 full; `swa_window=2048`,
`full_interval` pattern; `muse_cpu.rs:2442-2452`), dense ~10.4 GiB body, 185.8 MB/layer
offloaded (`MUSE_LAYER_OFFLOAD.md:53-58`). KV is **f32** both host `Vec<f32>` and VRAM
(`muse_cpu.rs:2373-2375,2561-2575`; `muse_gpu.rs:418-440`). SWA layers use a ring
(`pos % cache_len`), full layers slot = `pos` (`muse_qkprep.comp:88-94`); GPU attention
reads `start..=pos` in a loop per head (`muse_attn.comp:44-66`). Host KV is kept
canonical every token for snapshots/rollback and CPU layers (`muse_gpu.rs:603-688`,
`qkv_attn_wo` returns `kout`/`vout`); `upload_kv_all` syncs host→VRAM on threshold /
after verify rollback / restore (`muse_gpu.rs:752-...`; `MUSE_LAYER_OFFLOAD.md:207-284`,
`408-460`). `gpu_attn_min` = 64: host attention below, GPU attention above
(`muse_cpu.rs:2418-2422,2442-2452`).

Size (per layer per token = 2 KV × 128 × 4 B × 2 = **2 KiB**; all 52 layers = 104 KiB/
token if no SWA): active slots at ctx C≥2048 = `39×2048 + 13×C`; bytes = slots × 2 KiB:

| ctx | all-52 host (canonical) | ~31 GPU layers in VRAM [M/I] | q8 all-52 / 31 GPU | f16 all-52 / 31 GPU |
|---:|---:|---:|---:|---:|
| 2048 | 208 MiB | 124 MiB | 55 / 33 MiB | 104 / 62 MiB |
| 4096 | **260 MiB** | **~156 MiB** (23 SWA×4 + 8 full×8 MiB/layer) | 69 / 41.5 MiB | 130 / 78 MiB |
| 16384 | **572 MiB** | ~348 MiB | 152 / 92.5 MiB | 286 / 174 MiB |
| 32768 | **988 MiB** | ~604 MiB | 263 / 161 MiB | 494 / 302 MiB |

The docs' "KV adds ~0.19 GiB" @ctx 4096 (`MUSE_LAYER_OFFLOAD.md:388`) is consistent
with ~156 MiB VRAM KV for 31 layers plus staging/rounding. The host+VRAM KV is
**small vs 10.4 GiB weights** at default ctx: q8 would free ~114 MiB VRAM at 4096
(not enough for one 186 MB layer), ~255 MiB at 16k (one layer + its KV), ~443 MiB at
32k (two layers) — i.e. a long-context layer-fit / attention-bandwidth play only. Attention reads: each full
layer reads its full ctx per token; unique read per token at 16k = 348 MiB for 31 GPU
layers (and 224 MiB for 21 host layers); 16x head amplification is mostly cache-served.
Muse hybrid decode is ~220–250 ms/step (CPU 410–440; 31–38 GPU layers of 52;
`MUSE_LAYER_OFFLOAD.md:133-190,237-284`; round 107 unchanged ~33.6 ms is Qwen4, not
Muse).

### 1.4 Qwen35 / Qwen35MoE

`qwen35.rs:860-868`: KV allocated `alloc_f32` (VRAM) for `n_slots = n_layer /
full_interval` full-attention layers only, `[n_slots][ctx][n_kv][hd]`; GDN layers have
no KV. `q35_kprep.comp` writes normed+RoPE K and raw V directly as f32. `qwen35moe`
same (`qwen35moe.rs:1347-1354`; 40 layers = 30 GDN + 10 full for the 35B-A3B shape,
`ARCHITECTURE.md:814-824`). GDN conv/delta state is fixed per layer
(`qwen35.rs:865-870`; Qwen35MoE 10 full layers → 4x? no: `n_slots = 40/4 = 10` full
layers). `--kv` is forced F16 and ignored (`runner.rs:76-79`; `qwen35.rs:1117-1118`) —
there is no q8/q4 path. f16 KV here is a straightforward 2x but is not the current
focus; quantify from `n_full_layers × n_kv × 256 × 4 × 2` bytes/token.

---

## 2. What "SEAL2" / similar work actually is

### 2.1 Naming and sources

- arXiv API `all:SEAL2` → 0 results; `all:"SEAL" AND all:"quantization"` → no KV-cache
  paper named SEAL; `all:"KV cache" AND all:SEAL` → only **SealKV**. GitHub repo search
  and HF model search for `seal2` → unrelated projects. So "SEAL2" as a standalone
  method does not exist.
- **SealKV**: arXiv:2612.02036 "SealKV: Accurate Low-Bit KV Compression for Faster LLM
  Inference", Lijie Yang, Tri Dao, Ravi Netravali, Rajarshi Saha, Muhammed Fatih Balın,
  1 Dec 2026 (29 pp.; ICLR'27 submission). Code: `Dao-AILab/sealkv-kv-quant-inference`
  (CUDA H100 + ROCm gfx1201 R9700; vLLM 0.16 plugin). Project README:
  <https://github.com/Dao-AILab/sealkv-kv-quant-inference>.
- **`seal2` is Seppia's format name**, documented in
  `leinasi2014/170hx-qwen4` → `docs/sealkv.md`
  (<https://github.com/leinasi2014/170hx-qwen4/blob/main/docs/sealkv.md>):
  formats `seal4`, `seal42`, `seal3`, `seal2` = 4/4, 4/2, 3/3, 2/2 bits K/V, with
  `seal2` = 2.40625 bits/value = **3.01 KiB/token for Qwen4-35B-A3B's 10 QSA layers**
  (vs 20.0 KiB/token BF16), 1.50 GiB @512K, 3.01 GiB @1M. `seal4` default for Qwen4
  (5.51 KiB/token, 5.51 GiB @1M); `seal42`/`seal3` 4.26 KiB/token, 4.26 GiB @1M.
  Their Qwen4 path also uses **FP8 4:1 sparse indexer pool** (320 MiB @1M) + 7.5 MiB
  fixed rotated BF16 sink/ring; `seal42`'s KV pool is 4.26 GiB @1M (the complete
  "KV + FP8 pool + 62.8 MiB GDN state + sink/ring" budget is ~4.65 GiB).
- **llama.cpp patch**: `yashneil75/SealKV_llama_cpp_patch` (based on the paper; CPU,
  Vulkan, CUDA, Metal, etc.; `LLAMA_SEAL_KV=4:4|4:2|2:2`); its README explicitly lists
  sparse attention (incl. "Qwen4EXP beyond its QSA budget") as **not supported**, one
  sequence, microbatch ≤256, heads 64–256. Vulkan support is for dense/MoE heads only.
  This is the closest open-source Vulkan implementation, but not for QSA.

### 2.2 How SealKV works (paper + Seppia docs)

- **Three regions per KV head** (paper §3.1; Seppia §3): first 128 tokens "sink" and
  most recent 256 tokens stay **BF16**; the middle is a sequence of **16-token sealed
  blocks**, each compressed **once**, after all 16 tokens have arrived. In the paper,
  sealing fires every B steps, with `B < Δ ≤ W`; blocks are sealed in bulk across
  layers; the newest token is never on the critical path for encoding.
- **Sealing transform** (§3.2): random Hadamard rotation (RHT) / FWHT, then
  **block-mean subtraction** (BMS): a per-channel mean per 16-token block (subtractable
  because the block is complete), then per-token scale, then **CPTC trellis coding**
  with window `L=10` (Viterbi search; 1024-entry codebook, 127 distinct levels, std
  ≈2.0008, range ±6.75; 2 KiB on-chip; L=10 is 64x cheaper than L=16 at 0.14
  effective-bit loss: 3.79 vs 3.93 on Gaussian). Block mean is also what makes the
  scheme work across channels/tokens: rotation alone redistributes the shared offset
  but cannot remove it.
- **Fused read** (§3.3): attention reads 2–4-bit codes directly, reconstructs values
  in registers, adds the block mean as one term per block, and never writes a
  decompressed cache back to memory. (H100 uses LUT lookups; speedup flattens below
  4 bits because LUT count doesn't shrink.)
- **Results** [W]: K4V4 = 4.41 bits/element incl. scales/means (3.6x memory), K4V2/K3V3
  = 3.41 (4.7x), K2V2 = 2.41 (6.6x). On Qwen3-4B/8B/14B, K3V3/K4V2/K4V4 are within
  0.7 points of BF16 on a six-task mean; K2V2 loses 3.81 / 2.35 / 0.37 points and is
  the best 2-bit baseline. H100 64K decode throughput vs BF16: 2.81x (K4V4), 3.08x
  (K4V2), 3.44x (K2V2); R9700: 2.93x (K2V2) — **mostly from fitting more requests**;
  at batch 1, 0.93–0.94x @16K and 1.01–1.07x @64K. On Seppia's Qwen4-35B-A3B they
  report `seal42` "100% 4K top-1 fidelity" and `math_seal4: 0 non-argmax, max_gap
  0.0000` for greedy; their `seal4` is the Qwen4 default, `seal2` the 1M option.
  Quality numbers from Seppia's `docs/sealkv.md` (Inkling-2-Mini, D=128, not Qwen4):
  `seal4` 4K mean KL 0.00106 / top-1 100%; `seal2` 4K mean KL 0.00465 / top-1 97.06%,
  32K needle "ok".
- **What is *not* claimed**: no idle-cycle background encoding; no "compress f32 in
  place later"; the codec is a different layout + kernel from the start. Sealing is
  synchronous within the step (batched across layers), not free.

### 2.3 The literal "in-place" cousin: Downshift

Downshift (arXiv:2612.18060, 11 Dec 2026, v2 20 Dec; vLLM 0.26; RTX PRO 6000/H100/H200)
treats the KV dtype as a runtime primitive: a **nested INT8 format** frees blocks **in
place** by dropping low-order bits down to INT4/2-bit within one decode step, with a
mixed-precision attention kernel under the same CUDA graph; as pressure subsides new
pages are written at higher precision; optional deferred verification uses spare compute
to check provisional tokens against the INT8 base. This is the closest thing to "in
place, same time" in the literature — but it is *memory-pressure-driven bit dropping*
(nested encoding), not "use idle cycles to compress f32"; and it is CUDA-only. It is
relevant only if inferdna2 later needs dynamic precision under a fixed VRAM budget
(e.g. multiple sessions), not for the current single-session Qwen4.

### 2.4 Other KV quantizers worth knowing

| Method | Core idea | Takeaway for QSA / Muse |
|---|---|---|
| **KIVI** (arXiv:2402.02750, ICML'24) | K quantized **per-channel** (along tokens), V **per-token**; tuning-free 2-bit; 2.6x peak mem, 4x batch, 2.35–3.47x throughput | The K/V asymmetry is the key design lesson; q4-class K should be per-channel (or rotated) + V per-token |
| **KVQuant** (arXiv:2401.18079, NeurIPS'24) | per-channel K, pre-RoPE K, non-uniform, dense-and-sparse outliers; 3-bit <0.1 PPL; 1M ctx on A100-80GB; 1.7x speedup | Outlier handling matters at ≤4 bits; pre-RoPE key quantization is a lever if K error is too high |
| **QJL** (arXiv:2406.03482) | 1-bit JL transform, unbiased inner-product estimator; 3-bit, >5x memory | Residual/inner-product correction; not needed at q8, interesting for 2-bit |
| **PolarQuant** (arXiv:2502.00527; also 2502.02617) | polar transform of 2-D pairs/angles, radius+angle quantization; >4.2x | RoPE-friendly outlier handling; an alternative to per-channel K at 4-bit |
| **TurboQuant** (arXiv:2504.19874) | random rotation → near-Gaussian coordinates → optimal scalar quantizer + QJL residual; 3.5 bits near-neutral, 2.5 marginal | Rotation+scalar is simpler than CPTC; good 3–4 bit baseline; no calibration |
| **SealKV / CPTC** | block sealing + RHT + BMS + trellis; 2.41–4.41 bits/elem | Best quality per bit in the 2–4 bit range; heavy kernel/codec work |

For a first step on Qwen4, `q8_0` is well above the regime where these tricks matter
(likely near-lossless). They become relevant only if going to q4/q2 (`seal2` is
2-bit; Seppia defaults Qwen4 to `seal4`, not `seal2`).

---

## 3. Hardware: what the RX 6600M and Ryzen 5700X can actually do

### 3.1 Measured ceilings [M]

From `docs/M0_RESULTS.md:11-23,33-57`, round 98–100, and `M0_RESULTS.md`:

| Resource | Measured | Notes |
|---|---:|---|
| Device-local copy (RDNA2 VRAM) | **124–132 GB/s** aggregate R+W; copy ceiling **125.77 GB/s**; sustained effective read ~**100–112 GB/s**; IQ3_XXS read reached 126 GB/s | "100 GB/s" is a safe usable read/write figure; DRAM+Infinity Cache; device copy engine not free for compute (separate queue, M0 overlap 97%) |
| PCIe upload/download | **6.93 / 7.15 GB/s** (Gen4 x16 report, real ~7 GB/s both ways) | Already saturated by expert-cache misses (`moe_cache_copy` 7.09 GB/s, `round106_handoff.md:36-38`) |
| fp32 FMA | **4.40 TFLOPS** | 4.4 TFLOPS ALU |
| fp16x2 FMA (`f16vec2`) | **2.6–3.0 TFLOPS** — slower than fp32 | M0: 8 independent accumulators, driver/compiler did not map to 2x-packed; **do not use f16 math for speed** |
| int8 `dotPacked4x8AccSatEXT` | **21.5–24.4 TOPS** (~5x fp32) | `shaders/alu_dp4.comp`, `GL_EXT_integer_dot_product`; accelerated on gfx1032 |
| subgroup | wave32 controllable (`requiredSubgroupSize=32`), `subgroupAdd` works | used by QSA/Muse/attn shaders |
| LDS | 32 KiB verified; larger needs checking | Seppia packs CPTC LUT to 64 KiB on 4090; RDNA2 max LDS per WG is 64 KiB (not verified here) |

Feature enablement: `inferdna2-vulkan/src/lib.rs:299-306` enables
`subgroupSizeControl`, `computeFullSubgroups`, `shaderIntegerDotProduct` (Vulkan 1.3),
`shaderFloat16`, `shaderInt8`; probe reports them at `lib.rs:220-224,430-434`.

Production shader reality [C]:
- `shaderFloat16` / `float16_t`/`f16vec2` is used **only** by `alu_half2.comp`
  (a microbenchmark). The KV/attention kernels use 32-bit float math and
  `packHalf2x16`/`unpackHalf2x16` **storage** conversions (q8/q4 scales;
  `attn_decode_split_q8.comp:24-31`; `kv_store_both_q8.comp:60-63`).
- `shaderInt8` / int8 arithmetic is used **nowhere** in production; `alu_dp4.comp` is
  the only `dotPacked4x8AccSatEXT` user. Attention dots are plain f32 FMA
  (`qsa_attend.comp:42-44`, `muse_attn.comp:47-50`, `attn_decode_split_q8.comp:51-56`).
- RDNA2 ISA does have 4-bit/8-bit dot (`v_dot4_i32_i8`, `v_dot8_i32_i4`,
  `v_dot2_i32_i16`, `v_dot2_f32_f16`, etc.; `tools/ref/r99_research_llm_asm.md:140-154`,
  citing LLVM GCNFeatures), but **Vulkan's `GL_EXT_integer_dot_product` exposes
  packed 4×8-bit and 2×16-bit dot only**; there is no portable 4-bit dot in GLSL.
  `v_dot8_i32_i4` is ISA-only (inline asm / vendor path), which this engine does not
  use. So q4 K must be nibble-unpacked to int8 or f32; q8 K can use dot4 if Q is also
  quantized to int8 (extra error + per-token Q quantize).

### 3.2 Ryzen 5700X (Zen3) [C]

- ISA: AVX2, FMA3, F16C, BMI1/2, AES; **no AVX-512, no AVX-VNNI, no VNNI**. (Zen4
  adds AVX-512/VNNI; 5700X is Zen3.)
- Existing CPU kernels: `muse_cpu.rs` has `#[target_feature(enable="avx2,fma")]` kernels
  using `_mm256_maddubs_epi16` (`vpmaddubsw`) + `_mm256_madd_epi16` (`vpmaddwd`) for
  Q8_K × IQ/Q4_K/Q5_K dot products (e.g. `muse_cpu.rs:520-620`, `600-610`, `958-995`,
  `1252-1259`). `attention_avx2_heads` (`muse_cpu.rs:2155+`) is f32 8-wide FMA only.
- `F16C` (`_mm256_cvtph_ps` / `_mm256_cvtps_ph`) is **not used** anywhere in the
  workspace (grep for `f16c|cvtph|cvtps_ph` → none). It is the right instruction for
  CPU-side f16 storage<->f32 and for q8 scale conversion, 8 values/instruction.
- Useful opcodes for quantize/dequantize on Zen3:
  - f16: `vcvtps2ph` / `vcvtph2ps` (F16C); pack/unpack in 8-wide.
  - q8 scan: `vmaxps`/`vandps` for absmax; `vfmadd`/`vmulps`; `vcvtps2dq` (round);
    `vpackssdw`/`vpacksswb` or `vpmovdb` (AVX-512 only — not on Zen3; use pack);
    `vpshufb` to interleave bytes; `vpmaddubsw` + `vpmaddwd` for int8 dot.
  - q4: `vpsrlw`/`vpshufb`/`vpand` nibble unpack; `vpmaddubsw` with `0x0F` masks or
    convert to i16 then `vpmaddwd`; pack two nibbles per byte with `vpsllw`/`vpor`.
  - q4/q8 dot with f32 Q: dequant to f32 (cvt + mul) + `vfmadd`; or quantize Q to
    int8 and use `vpmaddubsw`/`vpmaddwd` pair (as the existing Q8_K path does).
  - No `vpdpbusd` (VNNI); don't plan on it. AVX2 `vpmaddubsw` saturates i16, so keep
    groups ≤32 and watch scale ranges (existing kernels already do the `2*ls+1`
    correction for Q8_K).
- Memory: dual-channel DDR4 ~25–35 GB/s practical; 16 threads can saturate. Host-side
  background compression of a 260 MiB Muse host KV is ~10–20 ms total; of 660 MiB QSA
  host KV ~30–60 ms + PCIe if it lives in VRAM.

### 3.3 What to use for what

| Task | GPU (RDNA2/Vulkan) | CPU (Zen3/AVX2) |
|---|---|---|
| f16 K/V store/read | `packHalf2x16` / `unpackHalf2x16` (or `uint` loads + unpack); **no f16 math** | F16C `vcvtps2ph`/`vcvtph2ps` |
| q8_0 store | absmax per 32; `packHalf2x16` scales; pack int8 into `uint` (as `kv_store_q8.comp`) | `vmaxps`+`vandps`; `vcvtps2dq`; `vpacksswb`; `vpshufb` |
| q8 K dot | f32 dequant + FMA (simple, memory-bound) or int8 dot4 if Q quantized; `unpackHalf2x16` scale | dequant+FMA or `vpmaddubsw/vpmaddwd` with int8 Q |
| q4 store/read | nibble pack; unpack byte→2 nibbles→sign-extend→float; **no dot8_i4 in GLSL** | `vpshufb`/`vpsrlw`/`vpand`; `vpmaddubsw` |
| q4 K with better quality | KIVI per-channel K or Hadamard rotation; V per-token | same, cheap at block size 64–128 |
| CPTC `seal2`/`seal4` | LUT-based Viterbi + LUT lookups in attention; RDNA2 32–64 KiB LDS and no matrix cores; substantial new GLSL | LUT/Viterbi possible but slow; not a background job |

The practical upshot: **f16/q8 are well-supported by existing RDNA2 instructions and
by patterns already in the codebase; q4 is cheap to store/dequant but its quality is
the open question; SealKV/CPTC is a different league of effort and not supported by the
current Vulkan/RDNA2 codebase.**

---

## 4. Feasibility of "in-place / same-time" compression in inferdna2

Break the user's idea into four distinct designs; only two are worth building.

### 4.1 Four designs, and what each costs

| Design | What happens | Memory saved | Effort | Verdict |
|---|---|---|---|---|
| **A. Write-time quantized KV** | `qsa_prep` writes q8/q4/f16 directly; `qsa_attend` dequantizes; no f32 history at all | full (target format from token 0) | low–medium (2 shaders + sizes + planner) | **Recommended**; equivalent steady state to "compress in place", simpler |
| **B. Hot ring + sealed cold blocks** (SealKV-style) | newest W tokens stay f32/f16 in a ring; older complete blocks sealed once as q8/q4; mixed-format read | full minus W×row (W=256 → 10 MiB for QSA) | medium–high (block layout, thresholds, mixed read, rollback) | **Only if q4/q2 accuracy needs a hot window**; for q8 the 10 MiB hot ring is optional |
| **C. Literal in-place compaction** | live f32 buffer shrinks as blocks are converted; block table / compaction | full | high (allocator/indirection; mixed formats; sync) | **Not worth it**; fixed contiguous `[pos]` layout is what makes QSA fast/simple |
| **D. Background CPU/GPU compressor on idle cycles** | decode keeps f32; a background pass converts old rows | full, delayed | medium (scheduling, sync, dual-format) | **Not worth it for VRAM KV**: encoding is tiny; CPU path wastes PCIe; GPU path competes with DRAM/PCIe; no savings until conversion finishes |

The user's "excess headroom" intuition is real: on Qwen4 ~70% of 33 ms is DRAM/PCIe
traffic, ALU is mostly idle and the CPU is almost idle during GPU decode (one wait per
token after round 107). On Muse the GPU is idle most of the 220–250 ms while CPU layers
run. **But the KV encoding work is so small that hiding it is not the bottleneck.**
Qwen4: 10,240 values/token (K+V) at 4 B = 40 KiB read, 10.6 KiB write (q8) → at
100 GB/s, **<0.01 ms/token**; the entire 660 MiB @16k → q8 is ~1 GB of traffic ≈ **10
ms GPU one-off** (≈0.3 token times), or on CPU ~30–60 ms compute + ~150 ms PCIe
(≈5 token times, and it steals PCIe from expert fills). Muse 260 MiB @4096:
~3–5 ms GPU one-off. So if you want the memory, **quantize at write time or seal
blocks on the GPU**; don't build a scheduler to hide a 10 ms job.

### 4.2 What the savings are actually worth (Qwen4)

Two effects: (a) less attention read traffic; (b) more VRAM for expert cache / larger
ctx. For QSA (a) is small because sparse attention reads only selected cells (~80 MiB
unique/token at long ctx); (b) is the real one.

| QSA K/V format | K+V bytes/token (10L) | K/V @16k | K/V @32k | +pool f32 @16k / @32k | Planner slots @16k / @32k [I] | Attention unique read long ctx | Gate |
|---|---:|---:|---:|---:|---:|---:|---|
| f32 (current) | 40 KiB | 640 MiB | 1280 MiB | 660 / 1320 MiB | 76 / 59 [M] | ~84 MiB/token | — |
| f16 | 20 KiB | 320 MiB | 640 MiB | 340 / 680 MiB | ~84 / ~77 | ~42 MiB | trivial; near-lossless |
| **q8_0** | 10.625 KiB | 170 MiB | 340 MiB | 190 / 380 MiB | **~87–90 / ~83** | **~22 MiB** | **best first step** |
| q4_0 | 5.625 KiB | 90 MiB | 180 MiB | 110 / 220 MiB | ~89 / ~87 | ~12 MiB | accuracy risk; test |
| SealKV `seal4` [W] | 5.51 KiB (+7.5 MiB fixed) | 88 MiB | 176 MiB | ~116 / ~224 MiB | ~89 / ~87 | ~? (codes) | CUDA/HIP only; big effort |
| SealKV `seal2` [W] | 3.01 KiB (+7.5 MiB fixed) | 48 MiB | 96 MiB | ~76 / ~144 MiB | ~90 / ~88 | ~? | quality risk (2-bit); big effort |

(Planner slots are estimates from `qwen4_gpu.rs:1277-1299` with ~45 MiB/slot; measured
current 76/59. Pool kept f32 = 20/40 MiB; Seppia uses FP8 pool 5/10 MiB → subtract
15/30 MiB from the SealKV rows.)

Expected Qwen4 **decode** effect [I]: at 16k, slots 76→~88 (+12) reduces expert misses;
with ~45–60 misses/token at 76 slots and ~0.19 ms/miss (1.35 MB @7 GB/s), saving 10
misses/token ≈ **1.9 ms/token**; plus QSA attention ~0.3–0.8 ms → **~2–3 ms of 32.4 ms
(~6–9%)**. At 32k, 59→83 slots cuts misses more; **~2–4 ms/token** on a ~35 ms base
(~6–11%), and it makes 32k usable without gutting the cache. These are estimates; the
r160 8-gen runs at 4k/16k/32k were 37.7/37.5/37.4 ms — small at short ctx because prompt
is 5 tokens and cache misses are dominated by cold start; a 48-gen A/B at each ctx is
needed to isolate the slot effect. If the gain is only ~1 ms at 16k, it is still worth
it if 32k/long context is wanted; if not, it is a low-priority lever vs PCIe/cache
(7–10 ms/token) and weight bandwidth.

### 4.3 What the savings are worth (Muse)

Muse reads **every** active KV token per step (not sparse). At 16k, GPU layers' unique
read ~348 MiB/token; q8 → 92 MiB, saving ~256 MiB/token ≈ 2.5 ms/token at 100 GB/s
(before cache amplification); at 32k 604→161 MiB, ~4.4 ms/token. Host layers similarly
224→60 MiB @16k. Direct attention saving maybe **3–8 ms/token at 16–32k** (out of
~300+ ms), plus VRAM freed for the ~31 GPU layers: ~114 MiB @4096 (not a layer),
~255 MiB @16k (one 186 MB layer + its KV), ~443 MiB @32k (up to two layers). At 4096 the
direct read saving is ~1–2 ms and nothing new fits; **not worth the sync/snapshot
complexity** unless Muse long context (≥16k) is a goal. Note Muse host KV is canonical and snapshots/rollback/
`upload_kv_all` all assume f32; quantizing only VRAM splits the format, and quantizing
both changes snapshot/restore/upload code and host attention (needs dequant on read or
a format-aware kernel).

### 4.4 Accuracy: what is safe at which width

- **f16**: essentially lossless for K (normed+RoPE, unit-ish) and V raw (check max
  abs in a real trace; f16 max 65504, far above normal activations). No scale metadata.
  Good stepping stone, but only 2x.
- **q8_0** (per-32 absmax symmetric, f16 scale; existing layout): q8 is ~2–4 effective
  bits above the q4 regime; KVQuant/KIVI report near-lossless at 8-bit; likely safe.
  Error is dominated by per-32 block range; K outliers are better handled per-channel
  but at 8-bit the block range is generous. Expect greedy ids unchanged on most prompts,
  small logit drift; test on near-ties (Qwen4 already has a near-tie at token 8 vs llama,
  and round-107 GPU vs host logits differ by a few e-6 — don't require bit-exact).
- **q4_0** (per-32 absmax, 4-bit symmetric, no zero-point): K error starts to matter;
  KIVI's key finding is **K per-channel, V per-token**; KVQuant adds pre-RoPE K /
  non-uniform / outlier isolation. For QSA K (after k_norm + RoPE), per-channel across
  a token block (e.g. 64/128 tokens) is the natural upgrade; alternatively rotate K
  (Hadamard) and rotate Q on the fly (q·k preserved) or use a `seal`-style block mean.
  V is raw and well-suited to per-token/per-block absmax (as current q4_0).
- **q2 (`seal2`)**: 2 bits/val; Seppia's own Qwen4 default is `seal4` not `seal2`;
  paper says K2V2 loses 3.81/2.35/0.37 points on Qwen3-4B/8B/14B. If `seal2` is only
  for 1M-context capacity, expect measurable quality loss; for a 16k–32k 6600M session
  q8/q4 is the better trade.
- **V vs K**: quantizing V is more forgiving at moderate bits; K error changes softmax
  weights nonlinearly and matters more (KIVI, KVQuant, PolarQuant all target K
  outliers). If forced to choose, spend bits on K (K4V2, even K8V4) before V.
- **Indexer pool**: keep f32 (or at most FP8, as Seppia does for QSA indexer at 1M).
  `qsa_select` is a discrete top-512-pool choice; pool quant error can flip pools and
  change the attended set discontinuously, much worse than smooth K/V error. Pool is
  only 20/40 MiB at 16k/32k; not worth quantizing first. Raw 4-cell ring is 2 KiB/layer.
- **RoPE/norm**: K is stored post-norm/post-RoPE, so quantize the values actually
  dotted (no RoPE amplification of quantization error). If per-channel K is used,
  RoPE mixing across pairs makes per-channel statistics position-dependent; group
  tokens into blocks and compute per-channel scales per block (or rotate after RoPE).
- **QSA sparsity**: since only selected cells are read, errors on unselected cells are
  free; a quantizer that preserves the *selected* cells' K/V is enough. This slightly
  favors per-block mean/per-channel schemes (sealed blocks) and makes `seal2` less
  costly than it would be for dense attention — but top-k selection itself must not be
  disturbed (keep pool accurate).

### 4.5 Headroom, realistically

| | Qwen4 (32.4 ms/token, 16k allocated) | Muse (~220–250 ms/token) |
|---|---|---|
| Dominant cost | weight reads (~2.1 GB/token: dense 1.17 GiB + shared 0.13 + routed 0.43 + head 0.40) → ~18–23 ms at 100–126 GB/s; expert cache fills ~7–10 ms at 7 GB/s PCIe; sync/ALU remainder | CPU layers (~200 ms; 21 of 52 at default split) + GPU layers (~30–50 ms) |
| GPU busy | mostly memory/PCIe bound; ALU idle; DRAM idle during PCIe fills; ~70–80% "busy" in wall-clock but not ALU | GPU idle most of the time while CPU layers run; GPU 31–38 layers |
| CPU busy | mostly idle (orchestration; 1 host wait/token after r107) | busy during CPU layers, idle during GPU layers |
| Free headroom | ~10 ms/token DRAM gaps + ~30 ms CPU; but encoding needs <0.1 ms/token | lots of GPU idle; CPU ~40–50 ms gaps; encoding ~3–5 ms one-off |
| Implication | don't build a background encoder; write compressed or seal on GPU; savings are capacity | GPU-side encoding/sealing is cheap; but host/VRAM canonical split + snapshots make it invasive; long-ctx only |

### 4.6 Could a "hot window + q4 cold" beat q8 on memory/quality for QSA?

- Memory: q8 all-cold = 170 MiB @16k; q4 cold + 256-token f32 hot = 90 + 10 + 7.5?
  ≈ 100 MiB, plus block-mean/scales overhead; not much more saving than q4 all-cold
  (90 MiB) — the hot ring is only 10 MiB. So the hot ring is a **quality** feature,
  not a memory feature. If q4 accuracy without a hot ring is marginal, a 256-token f32
  ring + q4 blocks is the right compromise (~10 MiB cost). It is not needed for q8.
- For `seal2`, the 128-sink + 256-window (BF16) is 7.5 MiB fixed for 10 QSA layers;
  same idea.
- Sealing block size: 16 tokens (SealKV) or 64/128 tokens. Larger blocks amortize
  block-mean/scale overhead and are friendlier to per-channel K; smaller blocks seal
  sooner (less hot-window pressure) and allow earlier memory reclaim. For QSA sparse
  access, 64 or 128 tokens is a reasonable starting point; `KPOOL=4` is unrelated (it is
  indexer pooling, not quantization blocks).
- Where does the hot/cold boundary live? QSA is append-only; `c >= n_cells - W` is hot,
  earlier cells cold. `sel` entries are cell indices; `qsa_attend` can branch on
  `c >= cold_end` per cell. A cheap alternative: store hot tokens in the existing f32
  buffer (for W=256, 10 MiB) and cold blocks in a separate compact q4 buffer with
  block index `c / B`; block table is trivial (contiguous) while ctx is append-only.
  Rollback/truncation (verify) would pop hot cells and unseal the last block; Qwen4 has
  no snapshot/rollback today, so this is a future constraint, not a present one.

---

## 5. Concrete recommendations for inferdna2

### 5.1 What I would do (priority order)

**P0 — Do not build "background in-place compressor using idle headroom" as such.**
It cannot save memory without a compressed layout + dequant read path; the encode is
tiny; literal in-place shrink needs compaction/indirection; CPU-side compression of
VRAM KV burns the saturated PCIe. The real idea to borrow is *write-time compression*
or *hot-window + sealed cold blocks*, and only if the memory is actually needed.

**P1 — Qwen4 QSA: quantize K/V at write time; start with q8_0 (or f16 as a stepping
stone); keep the indexer pool f32.**
- `q8_0` layout per token: K = `[2 heads][8 blocks × (f16 scale, 32 int8)]` = 544 B;
  V same; token stride 1088 B; `khist`/`vhist` = `qsa_n × ctx × 1088` B (170 MiB @16k,
  340 MiB @32k). `q4_0` analogue: 288 B/token each (110/220 MiB with pool). `f16`:
  1024 B/token each (340/680 MiB with pool).
- `qsa_prep`: quantize K (post-norm+RoPE) and V (raw) per 32-value block, f16 scale;
  same math as `kv_store_both_q8.comp` / `kv_store_q4.comp`. 256 threads / 2 heads;
  blocks = 16 per token per K or V → one lane per block or 8 lanes per block; small.
- `qsa_attend`: dequantize on load. For q8, per lane: load 2 `uint` (8 int8) + scale,
  sign-extend, convert, multiply, FMA; or use `dotPacked4x8AccSatEXT` only if you also
  quantize q per token/block (not recommended initially; attention is not ALU-bound and
  extra Q error is avoidable). For V, dequant + weighted accumulate as f32. For q4,
  nibble unpack; see `attn_decode_split_q4.comp:33-46` for the existing pattern.
- Update `prepare_qsa` `kbytes` and the planner `qsa_bytes` at `qwen4_gpu.rs:1277-1298`;
  the planner will then restore slots automatically. Add an env switch
  `INF_QWEN4_QSA_KV=f16|q8|q4` (default f32 until validated) and keep `f32` fallback.
- Keep pool f32; optionally later FP8 pool (saves 15/30 MiB @16k/32k; Seppia uses FP8
  4:1 indexer pool at 1M and reports 100% 4K top-1, but their selection is
  MFlashKV-specific — test separately).
- Expected: freed 470 MiB @16k → cache 76→~88–90; freed 940 MiB @32k → 59→~83; or ctx
  32k at ~380 MiB using less than the current 16k budget. Direct attention saving
  ~0.3–0.8 ms; cache-miss saving ~1–2 ms @16k, ~2–4 ms @32k [I]. If only short-ctx
  decode matters, this is a few %; if 32k is a goal, it's the enabler.

**P2 — Experiment sequence (cheap → risky), all A/B with greedy ids + logits:**
1. **Baseline trace** (no rebuild): 48-gen at `--ctx 4096/16384/32768` with
   `INF_QWEN4_CACHE_SLOTS` fixed (e.g. 76) to separate "ctx allocation" from "cache
   slots"; `INF_QWEN4_MOE_STATS=1` for misses/token; record `qwen4-gpu` ready line
   (slots, MiB) and `decode_step avg`. Existing r160/r161 give 32.3–33.6 ms @16k; need
   the 48-gen 4k/16k/32k series and misses.
2. **Extend `qsa_gpu_bench`** (ignored test in `qwen4_gpu.rs`): time `qsa_attend` at
   n_cells=2051/16k and 32k with synthetic K/V in f32 vs f16 vs q8; print ms and verify
   max-diff. This measures the direct attention delta and dequant overhead before
   touching end-to-end. Also a tiny `kv_quant` microbench: f32→q8/q4 throughput (expect
   ~100 GB/s read + ~50 GB/s write; ~10 ms for 660 MiB).
3. **f16**: first implementation; expect ids identical, logits ~1e-6; measure VRAM and
   slots (340/680 MiB; ~84/77 slots) and decode. If f16 gives no measurable win, q8's
   extra capacity may still.
4. **q8**: expect ids equal on 8/8 short prompts, logits drift small; check near-ties
   and long-context quality. Compare 16k/32k decode and slots. Pass criterion: no
   greedy divergence on the standard prompt set (allow documented near-tie), and ≥1
   ms/token gain at the target ctx or 32k fit without cache collapse.
5. **q4** (only if needed): start with per-32 absmax q4_0; then KIVI-style per-channel K
   (blocks of 64/128 tokens) + per-token V, optionally a 256-token f32 hot ring and/or
   Hadamard rotation on K (with matching rotation on Q). Evaluate with a logit/KL and
   greedy-id suite on several prompts before enabling by default. `seal2`-level
   (2-bit) is not recommended as a first target; Seppia itself defaults Qwen4 to
   `seal4`, and the paper's K2V2 loses points on smaller Qwen3 models.
6. **Long-context prompt**: Qwen4 prefill is token-by-token/no prefix reuse; a 16k/32k
   textual prompt is expensive (~5-token prompt 284 ms; 16k would be many seconds).
   For attention-only timing use `qsa_gpu_bench` / synthetic history; for end-to-end
   correctness use a shorter prompt plus generated tokens until near-2k (sparse mode
   starts at 2051 cells, i.e. ~2k tokens) and, if budget allows, a `--prompt-ids`
   repeated-token 4k/8k prompt for perf only. Do not spend an hour of GPU time on a
   32k prompt just for this.

**P3 — Muse/Qwen35 (long-context only).**
- Muse: if 16k–32k Muse is a goal, `f16` first (host + VRAM + upload + snapshot all
  f16, or host f16 + dequant-on-read; simplest is a single f16 format for both copies
  and a f16-aware `attention_avx2_heads` using F16C, or a small dequant row buffer).
  `q8` next. Expected: frees ~114/255/443 MiB VRAM at 4k/16k/32k for the ~31 GPU
  layers (one more layer fits at 16k, two at 32k); halves-to-quarters full-attn read
  traffic. At default 2048–4096, skip.
- Qwen35: f16 full-layer KV is a simple 2x; only worth it at ≥16k ctx or if KV pressure
  is real. GDN state/checkpoints are separate and fixed; don't touch for this.
- Prerequisite for both: make the KV format explicit in snapshot/restore and
  `upload_kv_all`/`gpu_kv_pos` sync paths; otherwise you get format-mismatched restore
  or stale VRAM. Muse host KV is canonical for snapshots/rollback — a format change
  must include the host copy, not just VRAM.

**P4 — SealKV `seal2`/`seal4` proper: research project, not next round.**
- It is the right design if you want 2–4 bit with the best quality/bit (CPTC + BMS +
  RHT), and for Qwen4 it is proven to work in Seppia's CUDA engine (`seal4` default,
  `seal2` for 1M) and in the paper's vLLM plugin (H100/R9700). But:
  - the reference kernels are CUDA/HIP (R9700 = gfx1201/RDNA4), not RDNA2 Vulkan;
  - the llama.cpp Vulkan patch exists but **excludes sparse QSA**;
  - CPTC needs a 2 KiB codebook + LUT lookups + Viterbi encoder; RDNA2 has 32 KiB LDS
    verified (64 KiB max), no tensor cores, and the paper itself notes H100 speedup
    flattens below 4 bits due to LUT count; a 6600M is not an H100;
  - for QSA, a sparse sealed layout needs a per-block map / selected-union logic (Seppia
    uses a 1-bit union bitmap for spec verify) and mixed hot/cold read; plus rollback
    for the hot ring.
- A cheaper "SealKV-lite" is the sensible middle: hot f32/f16 ring + 64/128-token
  blocks with **BMS + per-channel K + per-token V**, simple q4 (no trellis), fused
  dequant in `qsa_attend`. That gets most of the quality benefit with a fraction of the
  code. Do it only after q8/q4 numbers show the capacity/quality trade is worth it.

### 5.2 Pitfalls / guardrails

- **Do not quantize the indexer pool first.** `qsa_select` chooses 512 pools by score;
  pool error can flip the selected set and produce discontinuous output changes. Pool
  is only 20/40 MiB @16k/32k; keep f32 (or FP8 only with a dedicated eval).
- **Host/GPU state split.** With GPU QSA on, host `qsa` (`k_hist`,`v_hist`,`pool`) is
  stale; fallback to host QSA (alloc failure, ctx>32768, `INF_QWEN4_HOST_QSA=1`) or
  snapshot/restore would need a rebuild. `prepare_qsa` reallocation on ctx growth
  discards old GPU history with no copy. Any format change or dynamic sealing must
  define: where is the canonical state, how is it rebuilt, how are rollback/truncate
  and snapshot handled. Qwen4 currently has no snapshots (`runner.rs:329-355`), so this
  is a "don't make it worse" requirement.
- **Row alignment / layout.** q8 row = 272 B, q4 row = 144 B for hd=256; both 4-byte
  aligned; per-token K/V stride 544/288 B per K or V is 4-aligned. Keep the existing
  `packHalf2x16` f16-scale convention to avoid a new metadata format; scales are
  `nblocks × 2 B` at the row start (same as `kv_store_*`). If you use per-channel K
  scales, alignment and dequant layout change; design it once.
- **Quantize after K norm+RoPE** (as stored) — that is what attention dots. For
  per-channel K, group tokens into blocks and compute scales per block (RoPE makes
  channel statistics position-dependent); or rotate both Q and K after RoPE.
- **V outliers / f16 range**: check max |V| in a trace; f16 is fine for normal ranges
  but verify. q8 per-32 blocks handles dynamic range; q4 per-32 can clip if a block has
  one huge outlier — per-token/per-block scale still leaves within-block range; outlier
  isolation (KVQuant dense+sparse) is the heavy fix.
- **Near-ties**: Qwen4 already differs from llama at token 8 and logits drift e-6 from
  GPU exp; q8/q4 will move logits more. The acceptance criterion should be "no
  degradation on a quality set / no new flips on non-tie tokens", not bit-exactness
  with the f32 KV. Keep a `q8` vs `f32` logit diff printout in `qsa_gpu_bench`.
- **Don't mix "compress at write" with an expect-identical-f32 fallback**: if
  `INF_QWEN4_HOST_QSA` falls back to host attention, it will read f32 host state, which
  is not populated in GPU mode; define fallback before enabling q8, or make the env
  flag gate both.
- **Muse ring / rollback / upload**: if you ever apply f16/q8 to Muse, the SWA ring
  slot (`pos % cache_len`), `upload_kv_all` wrapped ranges, `gpu_kv_pos` delta sync,
  snapshots, and the host canonical cache must all agree on the format; format
  conversion during `sync_gpu_kv` would add a pass; verify rollback (spec verify)
  restores the right format. Also `MuseGpu` allocates K/V via `alloc_f32` and
  `upload_kv_all` copies f32 floats; a format change is not a local edit.
- **`--kv` flag**: `runner.rs:72-80` reports F16 for Qwen4/Muse/Qwen35 and `session.rs`
  forces F16 for qwen35/muse; adding QSA/Muse KV formats should go through a
  per-backend option/env, not silently through `--kv` (which is currently a Qwen3
  dense/MoE setting). Keep `--kv` semantics for existing models.
- **4 GiB u32 cache cap**: freed QSA VRAM beyond restoring 90 slots is only usable if
  the expert cache can exceed 90 slots (u64 offsets/meta; `round106_handoff.md` §4.2)
  or if ctx is raised. At 16k, q8 only restores the 90-slot cap; q4/SealKV would free
  more than the current cap can spend unless cache >90 or ctx grows. At 32k, q8's
  +24 slots are directly usable because 59 < 90. Plan the capacity consumer before
  over-optimizing the format.

---

## 6. Bottom line for the user's question

- **"Can we use the excess headroom to compress the KV in place / same time instead
  of a separate Q8/Q4 mode?"**
  - You can get the *effect* (newest tokens full precision, old tokens compressed once)
    with a hot-window + sealed-block design, and SealKV/`seal2`/`seal4` is exactly that
    (and Downshift is the in-place bit-dropping version). So the user's intuition is
    validated by current research.
  - You cannot get *something for nothing*: any memory saving requires storing the
    compressed layout and dequantizing in the attention read path; encoding is real
    work (though small here). The literal "in-place background compressor on idle
    cycles" adds scheduling/compaction complexity for no memory benefit over
    writing the target format from the start or sealing blocks on the GPU.
  - In inferdna2 today, the KV is **not** the decode bottleneck at short context;
    Qwen4 is weight/PCIe-bound, Muse is CPU-layer-bound. Qwen4 QSA's 660 MiB @16k is
    a **capacity** cost that squeezes the expert cache (90→76 slots; 90→59 @32k), not
    a per-step bandwidth wall. So the payoff from KV compression is mostly "more
    expert cache / more context", not "faster short decode".
- **"Maybe seal2 and all that is this?"** Yes in spirit: `seal2` is Seppia's 2-bit
  SealKV format (2-bit K + 2-bit V, 3.01 KiB/token for Qwen4's 10 QSA layers), part of
  the `seal4`/`seal42`/`seal3`/`seal2` family; it is a real, published, implemented
  technique (SealKV, arXiv:2612.02036) for exactly Qwen4-35B-A3B QSA in a CUDA engine.
  It is not a free background job and has no RDNA2/Vulkan implementation; `seal4` (not
  `seal2`) is the production default for Qwen4 due to quality.
- **Top recommended option(s) for inferdna2:**
  1. **Qwen4 QSA K/V as `q8_0` at write time; pool f32.** Expected: 660→190 MiB @16k,
     1320→380 MiB @32k; cache 76→~88–90 @16k, 59→~83 @32k; ~1–3 ms/token at 16k,
     ~2–4 ms at 32k [I], plus 32k comfort. `f16` first if you want a zero-quality-risk
     2x step (340/680 MiB; ~84/77 slots). Use a `qsa_gpu_bench` f32-vs-f16-vs-q8
     measurement and a greedy-id/logit gate before switching defaults.
  2. **If q4 is desired: hot f32/f16 ring (256 tokens, ~10 MiB) + 64/128-token q4
     blocks with KIVI-style per-channel K + per-token V (and optional K rotation).**
     Don't attempt `seal2`/CPTC on RDNA2 Vulkan as a first move; if you ever do, port
     the "SealKV-lite" first and keep the hot window.
  3. **Muse/Qwen35: only for long context.** f16/q8 host+VRAM for Muse at ≥16k (could
     fit one more GPU layer, halves full-attention traffic); f16 full-layer KV for
     Qwen35. Skip at default 2048–4096.

---

## 7. Source index

### Code (working tree; round 107 uncommitted)

- `crates/inferdna2-engine/src/lib.rs:65-98` (KvFormat/row_bytes), `1143-1239`
  (dispatch KV store/attn), `1478-1494` (dense KV allocation, 32-bit indexing limit),
  `1339-1343` (q8/q4 hd%64 gate).
- `crates/inferdna2-engine/src/qwen4_gpu.rs:~49-66` (QSA constants/planner constants),
  `84-92` (`QsaGpu`), `~990-1042` (GDN state), `1277-1298` (expert-cache auto-size vs
  QSA bytes), `3557-3660` (`prepare_qsa`, alloc, descriptor sets; note no history copy
  on realloc), `3728-3790` (`record_qsa_attn`), `qsa_layer_gpu`; `qsa_gpu_bench` at
  end of file (dense-8 / sparse-2100 microbench).
- `crates/inferdna2-engine/src/qwen4_cpu.rs:317-321` (`QsaState`), `631-650` (init),
  `737-741` (`set_max_ctx` → `prepare_qsa`), `1097-1136` (GPU QSA path: host state not
  updated), `1173-1194` (host QSA fallback updates host state).
- `crates/inferdna2-engine/src/qwen4exp.rs:886-974` (`QsaKeyPool`), `1124-1266`
  (`qsa_attention_pre`: selection, norm/RoPE, attention), `qsa_query_rows`,
  `qsa_select_cells`.
- `crates/inferdna2-engine/src/muse_cpu.rs:4` (geometry), `2361-2423` (`MuseCpu`),
  `2561-2575` (host KV alloc), `2155+` (`attention_avx2_heads`), `2442-2452`
  (`gpu_attn_min`).
- `crates/inferdna2-engine/src/muse_gpu.rs:418-440` (VRAM KV alloc f32), `603-688`
  (`qkv_attn_wo`, host canonical `kout/vout`), `752-...` (`upload_kv_all`).
- `crates/inferdna2-engine/src/qwen35.rs:860-870` (full-layer KV f32 + GDN state),
  `1117-1118` (kv_format F16), `1368-1375` (GDN checkpoints, not KV); `qwen35moe.rs:
  1347-1354`.
- `crates/inferdna2-vulkan/src/lib.rs:167-224` (feature probe), `299-306` (enable
  `shaderIntegerDotProduct`, `ShaderFloat16Int8Features`).
- `crates/inferdna2-kernels/src/lib.rs:~250-340` (kernel creation; q8/q4/f16 KV,
  qsa_prep/select/attend).
- `shaders/qsa_prep.comp`, `qsa_select.comp`, `qsa_attend.comp`; `shaders/kv_store_{q8,q4,f16}.comp`,
  `kv_store_both_{q8,q4,f16}.comp`; `shaders/attn_decode_split_{q8,q4,f16}.comp`,
  `attn_prefill_{q8,q4,f16}.comp`, `attn_prefill_gqa_q8.comp`; `shaders/muse_qkprep.comp`,
  `muse_attn.comp`; `shaders/q35_kprep.comp`, `q35_attn.comp`; `shaders/alu_dp4.comp`,
  `alu_half2.comp`.
- `crates/inferdna2-engine/src/runner.rs:72-80` (kv_format), `329-355` (snapshots only
  qwen35/muse); `crates/inferdna2-serve/src/session.rs:454-458,777` (Qwen4 ctx;
  qwen35/muse force F16).

### Docs / logs (measured)

- `docs/M0_RESULTS.md:11-23,33-42,44-57` — bandwidths, fp16x2 vs int8 dot, PCIe.
- `docs/M6_RESULTS.md:13` — round 107 summary: QSA GPU, 48-gen 32.3/32.4 ms (cache76)
  vs host 34.0/34.2 (cache90), prompt 284 vs 288; ctx sizes 660/1320 MiB; slots
  76/59/88/90 at 16k/32k/4k/2k; ids/logits.
- `tools/ref/r160_4096.err`, `r160_16384.err`, `r160_32768.err`, `r161.err` — ready
  lines (slots, MiB) and decode ms; `tools/ref/round106_handoff.md` — MoE/cache
  breakdown, misses, copy 7 GB/s, remaining levers (u64 cache offsets); `round102_handoff`
  slot sweep.
- `docs/MUSE_LAYER_OFFLOAD.md:53-58,133-190,207-284,381-460,561-567` — Muse layer/KV
  measurements, KV sync, host/VRAM sizes, ring wrap; `docs/ARCHITECTURE.md:1230-1232,
  1810-1830` — Muse geometry/attention; `docs/QWEN4_MTP_PREFILL_ASSESSMENT.md` — Qwen4
  state/batching; `docs/REQUIREMENTS.md:94`, `docs/PRIOR_ART.md:113` — M0 hardware
  numbers; `tools/ref/r99_research_llm_asm.md:140-154` — RDNA2 dot instructions.

### Web

- SealKV paper: <https://arxiv.org/abs/2612.02036> (HTML: <https://arxiv.org/html/2612.02036v1>).
- SealKV code/README: <https://github.com/Dao-AILab/sealkv-kv-quant-inference>
  (AMD R9700 ROCm is gfx1201/RDNA4; H100 CUDA; vLLM 0.16).
- Seppia Qwen4 SealKV formats + sizes (seal2/3/42/4, FP8 indexer pool, D=256):
  <https://github.com/leinasi2014/170hx-qwen4/blob/main/docs/sealkv.md> and README:
  <https://github.com/leinasi2014/170hx-qwen4>.
- llama.cpp SealKV patch (Vulkan/CPU/CUDA; excludes sparse/Qwen4EXP QSA):
  <https://github.com/yashneil75/SealKV_llama_cpp_patch>.
- Downshift (in-place nested INT8, dynamic KV precision): <https://arxiv.org/abs/2612.18060>.
- KIVI: <https://arxiv.org/abs/2402.02750>; KVQuant: <https://arxiv.org/abs/2401.18079>;
  QJL: <https://arxiv.org/abs/2406.03482>; PolarQuant: <https://arxiv.org/abs/2502.00527>
  and <https://arxiv.org/abs/2502.02617>; TurboQuant: <https://arxiv.org/abs/2504.19874>.
- CPTC reference (SealKV): <https://arxiv.org/abs/2611.22019> (cited in SealKV README).

---

## 8. Experiment checklist (for whoever picks this up)

- [ ] 48-gen at `--ctx 4096/16384/32768`, same binary, same window; record slots,
      `decode_step avg`, misses (`INF_QWEN4_MOE_STATS=1`); optionally fix
      `INF_QWEN4_CACHE_SLOTS=76` to separate ctx allocation from slot count.
- [ ] `qsa_gpu_bench`: add f32/f16/q8 (and q4) K/V variants at n_cells=2051; print
      `qsa_attend` ms, max-diff vs f32, and (if exposed) L2 behavior; verify `sel` is
      unchanged (pool f32).
- [ ] Quantizer microbench: f32→q8_0/q4_0 on 660 MiB (GPU) — expect ~10–15 ms one-off;
      confirm this is negligible vs 32 ms/token.
- [ ] Implement `INF_QWEN4_QSA_KV=f16`; A/B ids/logits + slots. Then `q8`. Then `q4`.
- [ ] Accuracy gate: standard short prompts + a long-context prompt if feasible
      (`--prompt-ids` repeated tokens for perf only; real text for quality); compare
      first-8/24 greedy ids, top-1 agreement, mean/max logit KL vs f32; no near-tie
      flips beyond the known llama-vs-ours one.
- [ ] If q4: add per-channel K (64/128-token group) and/or 256-token f32 hot ring;
      re-run accuracy; only then consider `seal2`/CPTC.
- [ ] Muse/Qwen35: only if a long-context target exists; f16 host+VRAM + F16C
      dequant-on-read (or single f16 format), then q8; verify `upload_kv_all`,
      snapshots/restore, verify rollback, SWA ring wrap.
