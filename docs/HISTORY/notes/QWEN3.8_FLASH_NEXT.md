> **ARCHIVED note (historical).** Active current state: [STATUS.md](../../STATUS.md), [INDEX.md](../../INDEX.md).

# Qwen3.8-Flash-Next assessment (Qwen Flash Next 3.8)

Status: **not supported/loaded yet; no GGUF on this machine.** This note records
what it is, how it differs from Qwen4-35B-A3B (`qwen4exp`), what is needed to run
it, and whether it fits the 8 GB-VRAM / 96 GB-RAM target.

## What it is
`Qwen/Qwen3.8-Flash-Next` — same `Qwen4ExpForConditionalGeneration` model family
(`model_type: qwen4_exp`) as Qwen4-35B-A3B; Qwen4 is the smaller "mini
flash-next" sibling (round 81 scout). Official HF config
(`https://huggingface.co/Qwen/Qwen3.8-Flash-Next/raw/main/config.json`,
fetched 2026-12-22) gives:

| | Qwen4-35B-A3B (supported) | Qwen3.8-Flash-Next |
|---|---|---|
| blocks | 41 (40 main + 1 MTP) | 49 (48 main + 1 MTP) |
| hidden | 2048 | 2560 |
| heads / KV | 16 / 2 x 256 | 24 / 2 x 256 |
| experts / active | 256 / 8 | 512 / 10 |
| moe_ff / shared_ff | 512 / 512 | 640 / 640 |
| hc_count / hc_lowrank | 4 / 256 | 4 / 320 |
| GDN | groups 16, rank 32, state 128, conv 4 | 16 key heads / 48 value heads x 128, conv 4 |
| full-attn layers | 10 (every 4th, layers 3,7,..) | 12 (every 4th, layers 3,7,..,47) |
| indexer | 4 heads x 128, top_k 2048, compress 4 | 4 heads x 128, budget 2048, compress 4 |
| PLE | layer 1, emb 2048, ngram 3 x 8 heads | layer 2, emb 2560, ngram 3 x 8 heads |
| M-RoPE | partial 0.25, sections [11,11,10] | partial 0.25, sections [11,11,10], theta 1e7 |
| vocab / context | 248320 / 1,048,576 | 248320 / 262,144 |
| MTP | blk.40 (not wired) | 1 layer, separate `MTP/` GGUF ~4.1 GB Q8_0 |
| vision | n/a in this GGUF | 27-layer ViT, `mmproj` ~0.9 GB |

Total routed-expert parameters: 48 x 512 x 3 x 2560 x 640 = **120.8 B** (Qwen4:
40 x 256 x 3 x 2048 x 512 = 32.2 B). Active per token ~10 experts/layer + shared
+ dense: roughly 10 B class (A10B), vs Qwen4's 3 B active.

Notably the per-element mHC gate (`ggml_dsv4_hc_pre_gated`, gate shape
`[n_embd, hc]`, `out = (1/hc) * sum_h x_h * sigmoid(gate_h)`) is **already the
math our `mhc_mixed` shader implements** for Qwen4; Qwen3.8's larger low-rank
320 is also within the existing `mhc_lo` kernel's rank handling.

## GGUF sizes (unsloth/Qwen3.8-Flash-Next-GGUF, fetched 2026-12-22)
All quants share the PLE shard (~28.8 GB, `-00004-of-00004` on 4-shard quants):

| quant | files | total |
|---|---|---|
| UD-IQ1_S | 37.57 GB experts + 28.80 GB PLE + 11 MB | **~66.4 GB** |
| UD-IQ2_XS | 47.02 GB experts + 28.80 GB PLE + 11 MB | **~75.8 GB** |
| UD-Q2_K_XL | 49.73 + 1.04 + 28.80 + 0.01 GB | **~79.6 GB** |
| UD-IQ3_XXS | 49.95 + 4.87 + 28.80 GB | **~83.6 GB** |
| UD-Q4_K_XL / Q5 / Q6 / FP8 | not fetched; larger | >~100 GB (Gufo's "Q4 4 shards") |

Gufo's docs/model page (`tools/ref/gufo/docs_models_qwen3.8-flash-next.md`)
targets Strix Halo 128 GB unified memory, Q4_K_XL 4 shards + DFlash2 draft
(62 MiB/session) or MTP (~2.6 GB); reports 1,801 tok/s prefill / up to 117 tok/s
single-user decode with MTP on that machine.

## Machine fit (RX 6600M 8 GB VRAM, Ryzen 7 5700X, 96 GB RAM)
- Disk: S: has 351 GB free — download fits. RAM: 96 GB total (~83.5 GB free at
  check) — UD-IQ2_XS (75.8 GB) leaves ~8 GB for OS + arena/page cache; UD-IQ1_S
  (66.4 GB) leaves ~17 GB; tight but theoretically loadable. The PLE table
  (28.8 GB) is host-mapped and random-accessed per token, so it competes with
  expert data for page cache.
- VRAM: experts alone are ~40-47 GB (IQ2/IQ3); on 8 GB the dense/head/shared
  weights (~2-3 GB for 48 layers + 0.9 GB head + PLE/vision excluded) leave
  only ~1-2 GB for expert cache: ~10-20 of 512 experts per layer vs 10 active,
  so hit rate is low and most experts must stream from host RAM every token
  (480 experts x ~1.5-1.8 MB per token = ~0.7-0.9 GB/token over PCIe if misses,
  versus Qwen4's ~0.1 GB/token). Expect **much slower** than Qwen4 on this
  card, likely single-digit tok/s at best; not an 8 GB-VRAM target.
- No model file exists locally (`S:\qwen4` has Qwen4, Muse, Qwen3.5, GLM etc.,
  no Qwen3.8-Flash-Next); nothing was downloaded in round 90.

## Code gaps to run it in inferdna2
Our Qwen4 engine has many dimensions derived from config (hidden, layers, expert
count, moe_ff, hc low-rank, GDN groups/rank/state, PLE layer list, QSA shape),
so the architecture is closer than for a new family; remaining work:
1. **Config/metadata**: verify the Qwen3.8 GGUF metadata keys map into
   `Qwen4Config`/`ModelConfig` (`qwen4exp.*` / `qwen3.8.*` names unknown without
   a file); `qwen4exp_plan` role list is hard-coded for the Qwen4 tensor set
   (e.g. PLE layer 2, 48 layers, 512 experts, `n_ff_shexp=640`, GDN
   `linear_num_value_heads=48`, indexer budget/compress names).
2. **GPU picks up most geometry already**: `q35_delta`/`q4_gnorm` use state 128
   × 48 value heads (grid = rank; `conv_ch` = 2*16*128 + 48*128 = 10240);
   `mhc_lo` low-rank 320; PLE key/value with emb 2560; QSA 24/2 heads; MoE
   top-10 with 512 experts and 512-slot cache would need re-budgeting (cache 64
   slots is tiny; arena size ~40-47 GB > RAM headroom).
3. **QSA host path**: indexer budget/compress geometry and pool sizes must be
   checked against the config (`indexer_budget=2048`, `compress_ratio=4` vs
   Qwen4's `kpool=4`/top_k=2048 wording differs).
4. **PLE table**: Qwen3.8's 28.8 GB table indexing (`ngram_vocab_size_base`
   20M, `split_ngram_parts` 128, `heads_per_ngram` 8, emb 2560) must be checked
   against our `ple_rows_for_tokens`/`ple_embedding` (currently Qwen4's
   `[128, 160003584]` Q8_0 table, emb 2048).
5. **Vision**: 27-layer `mmproj` (0.9 GB) not wired for Qwen4 family; text-only
   could run without it, images would need a new projector path.
6. **MTP**: Qwen4's `blk.40` is still unwired; Qwen3.8 has a separate MTP GGUF.

**Recommendation**: do not start with the 8 GB card; Qwen4 already exercises
the same family and is the right target here. If you want a Qwen3.8-Flash-Next
run, the best candidates are (a) download UD-IQ2_XS (~76 GB) to S:, expect
disk/page-cache-bound token rates and use it mainly as a config/generalisation
test, or (b) run it on a 128 GB unified/24 GB+ VRAM machine where it is actually
enjoyable. Estimate: 1-2 rounds for config/role generalisation + loading; a
download plus first load is the main risk (RAM pressure, 76 GB net).
