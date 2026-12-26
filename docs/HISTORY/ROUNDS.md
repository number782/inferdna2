# Round index — rounds 1–112 + follow-ups 113–134

> **Historical index.** Current state lives in [STATUS.md](../STATUS.md) and
> [MODELS/](../MODELS/); the map of all docs is [INDEX.md](../INDEX.md). This
> file is the scannable master timeline of the 112 engineering/optimization
> rounds; the full archive file table is [HISTORY/README.md](README.md).
> M0–M5 milestone reports are separate ([milestones/](milestones/)) and precede
> round 1.

## How to read this history

- **A "round" is one chronological engineering/optimization round**, not a
  milestone. Rounds 1–23 were the M6 optimization pass on Qwen3-30B-A3B
  Q4_K_M plus the IQ3_XXS family and ERNIE-4.5-MoE; rounds 24–112 were mostly
  architecture bring-ups and their GPU tuning (qwen35, qwen35moe, Muse, Qwen4,
  femto-mini) plus cross-cutting work (speculation, snapshots, engine flow).
- **One row per round, grouped by era.** The outcome column is only the
  headline; flags, kernel names, exact measurements and negative results are
  in the linked detail section/log/handoff. Rounds can contain negative
  experiments — those are recorded in the detail, not always in this row.
- **Detail legend:**
  - `M6 §x` → [M6_ROUNDS.md](M6_ROUNDS.md) section (the detailed narrative +
    measurements; formerly `docs/M6_RESULTS.md`).
  - `MUSE` → [MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) (combined round detail for
    rounds 95–112, including the shared Qwen4 GPU rounds 102–111).
  - `Q4` → [QWEN4_ORACLE.md](QWEN4_ORACLE.md) (Qwen4 oracle, parity gate and
    per-round Qwen4 results, rounds 82–111).
  - `handoff` → `tools/ref/roundNN_handoff.md` (per-round engineering record;
    linked directly in the table). Round 69 uses
    `tools/ref/round69_wip_handoff.md`.
  - [M6_VALIDATION.txt](M6_VALIDATION.txt) is the raw validation append log;
    [README_OLD.md](README_OLD.md) is the old monolithic overview;
    [STRETCH_STATUS.md](STRETCH_STATUS.md) is the old stretch tracker.
- **Section lookup in M6_ROUNDS:** round 1 = §2.1–2.2, round 2 = §2.3,
  round 3 = §2.4–2.5, round 4 = §2.6, round 5 = §2.7–2.8, rounds 6–21 =
  §2.9–2.24 (round N = §2.N+3), round 22 = §2.26, round 23 = §2.27; for rounds
  24–112, round N = §2.N+4 (round 24 = §2.28 … round 68 = §2.72, round 70 =
  §2.74 … round 112 = §2.116). Round 69 has no M6 section; §2.73 is a
  defaults/flags summary, Â§2.25 is skipped.
- **Correctness wording:** "ids exact" = greedy token ids equal the stated
  reference (llama.cpp / oracle) on the stated prompts; "logits drift X" = max
  absolute difference from the reference on those prompts. Host fallbacks are
  the bit-exact/reference modes; "more exact" than the GPU fast path.
- **Numbers are historical, not current.** They were measured in the window
  noted by the source, on the dev machine (RX 6600M 8 GiB, loaded desktop,
  Windows/Adrenalin); treat ±5–10 % as noise. Rounds 1–9 ran while a game
  shared the GPU (~16 % 3D + copy engine) and their "vs llama" figures used
  llama.cpp's default mmap mode; round 10 corrected this (`-lm none` eager
  load is the fair steady-state baseline) — see M6 §3.1. For today's numbers
  read [STATUS.md](../STATUS.md) and the model pages.
- **Coverage:** all 112 rounds are indexed here. Rounds 1–23 have no handoff
  files (M6_ROUNDS + M6_VALIDATION only). Rounds 24–68 and 70–112 have
  `roundNN_handoff.md`; round 69 is a WIP handoff only (work left opt-in and
  unverified until fixed in round 81). Full index of `tools/ref`:
  [tools/ref/README.md](../../tools/ref/README.md).

## Rounds 1–23 — M6 optimization pass: Qwen3-30B-A3B streaming, IQ3_XXS, ERNIE

Rounds 1–21 closed the Q4_K/Q6_K kernel/prefill pass on Qwen3-30B-A3B
Q4_K_M; round 22 added the IQ3_XXS quant family on separate models, round 23
the IQ prefill/profile pass and ERNIE-4.5-MoE. Raw evidence:
[M6_VALIDATION.txt](M6_VALIDATION.txt).

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 1 | Grouped/chunked MoE prefill + calibrated hot-expert preload | Token-by-token prefill replaced for prompts ≥24 tokens (chunk 256) + profile preload; p2/p4/p8 prompt 29.9/40.5/52.8–53.4 t/s vs 9.6 token path; preload p4 3640→2689 ms, hit 78.9 % vs 76.1 %, upload −12.6 %; ids identical. | [M6 §2.1–2.2](M6_ROUNDS.md) |
| 2 | Prompt-prefix KV cache (`cached_tokens`) | `Session` resumes from longest common prefix; 30B chat turn 2 (14 cached/39 new) 2453→1613 ms; server 30B repeat 47/48 cached 139 ms; dense 44/45 cached 22 ms; ids same. | [M6 §2.3](M6_ROUNDS.md) |
| 3 | Dense/attention-projection GEMM rewrite + stage profiler | Transposed X LDS tile + 2 tokens/thread; attention+router p8 1654→400 ms; p2/p4/p8 41–43/61/78–84 t/s; grouped-GEMM LDS experiment only ~1–2 % (not adopted). | [M6 §2.4–2.5](M6_ROUNDS.md) |
| 4 | Grouped FFN 2-token broadcast GEMM | 8 tokens × 32 outputs, W in global/L1, transposed X tile; FFN compute p8 1099→720 ms; p2/p4/p8 46–48/70/98–99 t/s. | [M6 §2.6](M6_ROUNDS.md) |
| 5 | Transfer-queue DMA/compute overlap + cached-first + decode profiler | Ping-pong slot halves + timeline semaphores; p8 2213→1835 ms; p16 (chunk 512) 3308→2793 ms; decode stage breakdown added. | [M6 §2.7–2.8](M6_ROUNDS.md) |
| 6 | 2×2 dense/attention GEMM + decode overlap + cache/chunk defaults | 16×32 tile; p8 1835→1759 ms (123 t/s), p16 2793→2699 ms (160.5 t/s); expert cache default 4608 MiB with the 4 GiB total-offset cap removed (31–32 slots/layer vs 29); prefill chunk default 512. | [M6 §2.9](M6_ROUNDS.md) |
| 7 | Decode weight-streaming kernels (q4_k/q6_k word + vec4 loads) | Word-load qs + vec4 x/h in q4_k GEMV/add + MoE gate/up; prompt B 32-gen 73.3→57.1 ms/tok (+29–31 %); p8 8-gen 79.0→64.3 ms (+23 %); dense 8-gen 74.4→42.9 ms; ids unchanged. | [M6 §2.10](M6_ROUNDS.md) |
| 8 | q6_k word-load reuse (lm_head, v, down) | 5-word `pack4` windows (15 word loads vs 48 byte loads/block); prompt B 57.1→53.2 ms/tok (+7.4 %); p8 64.3→62.4 (+3.2 %); dense 8-gen 35.7 ms; ids unchanged. | [M6 §2.11](M6_ROUNDS.md) |
| 9 | Value-based final resident set in overlap prefill | Planner keeps wanted hot/hit experts instead of long-tail misses; p8 8-gen decode 62.4→44.0 ms (+42 %), p2 64.9→50.4, p4 72.7→44.0, p16 68.0→45.6; cold/warm bytes drop; ids same. | [M6 §2.12](M6_ROUNDS.md) |
| 10 | Device-coherent router polling + measurement correction | `write_value` marker + host spin replaces fence wake per layer; ~1–2 % (p8 43.4→42.8 ms, prompt B 52.2→51.2 ms); `INF_MOE_POLL=0` fallback; llama `-lm none` baseline correction in §3.1. | [M6 §2.13](M6_ROUNDS.md), [§3.1](M6_ROUNDS.md) |
| 11 | 16-token grouped FFN tiles | 16 tokens × 32 outputs, 4 tokens/thread, 16 KB X LDS; p16 prefill 2653→2507 ms, p8 1736→1690 ms; bitwise-safe same FMA order. | [M6 §2.14](M6_ROUNDS.md) |
| 12 | GQA-shared q8 prefill attention | One WG per (token, kv-head, 4 q-heads), K/V loaded/unpacked once; p16 attention 242→~97 ms; p16 2507→2337–2343 ms; `INF_MOE_ATTN_GQA=0` disables. | [M6 §2.15](M6_ROUNDS.md) |
| 13 | 16×64 Q4_K projection GEMM tile | 4 tokens × 2 rows/thread, 0.125 W byte/FMA; bitwise identical; p16 2337→2229–2231 ms; p8 1593–1595 ms. | [M6 §2.16](M6_ROUNDS.md) |
| 14 | 16×64 Q4_K grouped FFN tile | 0.5 X-LDS/FMA vs 1.0; bitwise identical; p16 2229→2178 ms; p8 1577 ms; gate/up for big groups. | [M6 §2.17](M6_ROUNDS.md) |
| 15 | Expert-cache default 5632 MiB + Q6 16×64 negative | 36–37 slots/layer auto-fit; p8 prefill 1514 ms / 38.1 ms decode (hit 52.8 %, 6569 MB vs 48.1 %/7335 MB at 4608); p16 2133 ms / 40.3 ms; Q6 16×64 tile slower (opt-in). | [M6 §2.18](M6_ROUNDS.md) |
| 16 | Cold length matrix, decode headroom, IQ3_XXS scoping | 108/216/432/864-tok cold: 93.0/141.0/201.9/256.3 t/s prefill, 8-gen 24.7–27.3 t/s; eager llama 54.6–168.1 t/s; overlap/poll headroom ≤0.7 ms/tok; local IQ3_XXS models deferred to their own family. | [M6 §2.19](M6_ROUNDS.md) |
| 17 | Decode hot-protect cap + 2-row Q6_K down | Protect only top max(2, slots/8)=4 hot experts, rest dynamic LRU pool (fixes miss storm); p2 64-gen 17.8→21.5 t/s, p8 19.7→22.4 t/s; upload −16–24 %. | [M6 §2.20](M6_ROUNDS.md) |
| 18 | Cache preload/tick experiments (negative) + decode breakdown | Tick-order and fewer-preloaded negatives reverted; decode 37.2 ms split: FFN GEMVs ~4.5, qkv ~8.8, head ~3.0, host ~0.3 ms; rest DMA/misses. No engine change. | [M6 Â§2.21](M6_ROUNDS.md) |
| 19 | 4-row/WG Q4_K GEMV | Shared x loads across 4 rows, 4× fewer waves; bitwise identical; p8 64-gen 44.1→43.7 ms, prompt B 32-gen 42.7→42.0 ms, p16 4-gen 39.2→38.8 ms (~1 %); `INF_GEMV_R4=0`. | [M6 §2.22](M6_ROUNDS.md) |
| 20 | Word-load qs + 3-word scales in Q4_K/Q6_K prefill + gate/up | Bitwise identical; 8–16× fewer weight-load instructions; p16 2125→1841 ms (235 t/s), p8 1510→1375 ms (158 t/s), p8 8-gen 37.0→35.9 ms; dense 0.6B ~1050 t/s prefill / ~228 t/s decode. | [M6 §2.23](M6_ROUNDS.md) |
| 21 | 8-token grouped fallback word loads (final kernel round) | Groups <12 use the word-load scheme; ids identical; p2 831/718 ms, p4 994/996 ms, p8 1364 ms, p16 1832 ms; Q4_K/Q6_K optimization pass closed. | [M6 Â§2.24](M6_ROUNDS.md) |
| 22 | IQ3_XXS family support (feature round) | IQ3_XXS/IQ3_S/IQ2_S + Q5_K/Q8_0 kernels across dense/MoE; Qwen3-0.6B IQ3_XXS 21.8 ms prefill (229 t/s) / 5.7 ms decode (175 t/s) vs llama 121.8 ms / 150 t/s; 30B-A3B ids exact, prefill 44.1–126.5 t/s, 8-gen 32.6–36.0 t/s, 64-gen 30.3–32.2 t/s. | [M6 §2.26](M6_ROUNDS.md) |
| 23 | IQ prefill/profile pass + ERNIE-4.5-MoE | 16×64 word-load IQ GEMMs + calibrated profile: 30B IQ p2/p8/p16 785/1367/2106 ms (70.1/158.7/205.6 t/s), 64-gen 26.7/28.0 t/s; ERNIE-4.5-21B-A3B support (IQ4_XS/IQ4_NL, NORM RoPE, SPM), chat 38-tok prompt 895 ms (42.4 t/s) + 128-gen 18.7 t/s vs llama 7.21/7.67 t/s; ids exact. | [M6 §2.27](M6_ROUNDS.md) |

## Rounds 24–31 — speculative v1, CPU-share, qwen35 bring-up, rename

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 24 | Speculative decoding v1 (prompt-lookup + dense draft) + Stage-0 spikes | Greedy-exact but slower than baseline (30B IQ draft k=4 13.8 vs 30.7 t/s; dense 0.6B prompt lookup 92.0 vs 146.2 t/s; ERNIE 11.7 vs 25.4 t/s) → opt-in default off; CPU-share spike needs a persistent pool; bench matrix added. | [M6 §2.28](M6_ROUNDS.md), [handoff](../../tools/ref/round24_handoff.md) |
| 25 | CPU-share of missed MoE experts | `--cpu-share <threads>` AVX2 Q4_K/Q6_K + persistent pool; Qwen3-30B Q4_K_M p2 ctx4096 q8 24 slots 64-gen 91.6→62.7 ms/tok (1.46×), upload −22.5 %, ids identical; default off; IQ/ERNIE auto-disabled. | [M6 §2.29](M6_ROUNDS.md), [handoff](../../tools/ref/round25_handoff.md) |
| 26 | Prep: qwen35/qwen4 tokenizers, IQ CPU diagnosis, architecture scoping | qwen35/qwen4 pre-tokenizer ids match llama-tokenize; IQ2_XXS/IQ2_XS/IQ1_S/IQ1_M sizes; ERNIE IQ CPU kernels validated per type; IQ4_XS CPU/GPU mismatch found; qwen35/qwen4 scope mapped. | [M6 Â§2.30](M6_ROUNDS.md), [handoff](../../tools/ref/round26_handoff.md) |
| 27 | IQ4_XS `scales_l` fix | Fixed `scales_l` indexing in both GPU IQ4_XS kernels (decode down + grouped prefill) and CPU; ERNIE p2 16-gen now matches llama exactly; numeric/code prompts match; token/grouped agree. | [M6 Â§2.31](M6_ROUNDS.md), [handoff](../../tools/ref/round27_handoff.md) |
| 28 | qwen35 CPU reference + Q6_K dequant fix | `inferdna2-qwen35-ref` CPU reference for Qwen3.5-4B matches llama exact 8-gen ids + top logprobs (hybrid GDN/full-attn); fixed Q6_K dequant second-half scales bug with unit test. | [M6 Â§2.32](M6_ROUNDS.md), [handoff](../../tools/ref/round28_handoff.md) |
| 29 | Project rename: `inf` → `inferdna2` | CLI binary `inferdna2`, crates `inferdna2-*`, qwen35 ref tool; legacy `INF_*` env + `crates/inf-gguf` dir kept; smoke tests pass; no perf change. | [M6 §2.33](M6_ROUNDS.md), [handoff](../../tools/ref/round29_handoff.md) |
| 30 | qwen35 dense CPU backend wired | `Qwen35Cpu` + `Runner::Qwen35Cpu` + Session arch selection; run/chat/bench/serve on Qwen3.5-4B at ~2.4 s/token; exact llama ids; `--spec` rejected; MTP skipped. | [M6 Â§2.34](M6_ROUNDS.md), [handoff](../../tools/ref/round30_handoff.md) |
| 31 | qwen35 Vulkan hybrid engine | `Qwen35Engine`: Gated DeltaNet + full attention every 4th layer, token-by-token, default (`INF_QWEN35_CPU=1` fallback); Qwen3.5-4B ~30.1 ms/token gen, 31.8 t/s prompt; exact 8-gen ids (CPU == Vulkan 12-gen). | [M6 Â§2.35](M6_ROUNDS.md), [handoff](../../tools/ref/round31_handoff.md) |

## Rounds 32–49 — qwen35moe engine, snapshots/prefix reuse, speculation/MTP

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 32 | qwen35moe Vulkan engine | `Qwen35MoeEngine`: 40 main layers (GDN/full-attn), 256 experts top-8 IQ2_S gate/up + IQ3_XXS/IQ4_XS down, gated shared Q6_K/Q8_0; token-by-token 110–135 ms/token; 16-gen and p2 ids exact vs llama; MTP pending. | [M6 §2.36](M6_ROUNDS.md), [handoff](../../tools/ref/round32_handoff.md) |
| 33 | Per-layer LRU expert cache | `INF_Q35MOE_CACHE_MB` default 3072 (65 slots/layer); misses-only upload; 16-gen 2159.7→1371.1 ms (7.4→11.7 tok/s, 1.57×); ids exact. | [M6 §2.37](M6_ROUNDS.md), [handoff](../../tools/ref/round33_handoff.md) |
| 34 | One-submit layer pipeline + table-only cache init | 41 vs 81 submits/token; 16-gen 1328.0 ms/12.0 t/s (1.63× no-cache); p2 prompt 4500.6 ms (1.67×), 8-gen 463.9 ms/17.2 t/s (1.89×); whole 16-gen run 5.43 s; ids exact. | [M6 §2.38](M6_ROUNDS.md), [handoff](../../tools/ref/round34_handoff.md) |
| 35 | Hybrid prompt-prefix reuse via full state snapshots | `Runner::snapshot_state/restore_state` (KV + conv + delta, Q35S); Session restores on exact position match; serve 12 cached: dense prompt 34 vs 158 ms, moe 68 vs 808 ms; identical outputs; no disk persistence. | [M6 Â§2.39](M6_ROUNDS.md), [handoff](../../tools/ref/round35_handoff.md) |
| 36 | Expert cache 4096 MiB + real chat template | Default 4096 MiB (87 slots/layer, alloc-halving fallback): p2 8-gen 426.2 ms/18.8 t/s; 16-gen 1324.9 ms/12.1 t/s; generic `startswith`/`endswith` template rewrite; qwen35moe renders its 192-token template (`Hi. What do you need?`). | [M6 Â§2.40](M6_ROUNDS.md), [handoff](../../tools/ref/round36_handoff.md) |
| 37 | Speculative rejection sampling + adaptive draft length | Non-greedy `--spec draft`: accept min(1,q/p), residual max(0,q−p), target bonus; adaptive k (grow to 8, shrink on rejection); greedy exact; prompt non-greedy baseline-exact; 30B+0.6B exercised residual path. | [M6 §2.41](M6_ROUNDS.md), [handoff](../../tools/ref/round37_handoff.md) |
| 38 | Dual snapshots: identical prompts + prefixes | Post-prefill snapshot (logits) + end snapshot; identical prompts 0 ms; dense 5 cached/0 new/0 ms, extended 12 cached/1 new/34 ms; moe 5 cached/0 new/0 ms (was 829 ms), extended 12 cached/1 new/69 ms; outputs identical. | [M6 Â§2.42](M6_ROUNDS.md), [handoff](../../tools/ref/round38_handoff.md) |
| 39 | Assistant-header boundary snapshots | Multi-turn chat: scan assistant-header markers (`im_start` assistant) during prefill, save snapshots after each; 3-turn serve cached dense 0/9/34, moe 0/199/222; dense turn 3 1928→1228 ms; moe turn 2 1503 ms (21 new), turn 3 1352 ms (20 new). | [M6 §2.43](M6_ROUNDS.md), [handoff](../../tools/ref/round39_handoff.md) |
| 40 | Fast hybrid state snapshots | HOST_CACHED coherent staging + batched region copies (4 submits vs 18/22); save 434→24 ms (70 MiB), restore 15 ms; 3-turn dense 444/946/900 ms, moe 11335/1096/938 ms; outputs unchanged; `INF_SNAP_DEBUG=1`. | [M6 §2.44](M6_ROUNDS.md), [handoff](../../tools/ref/round40_handoff.md) |
| 41 | Split-GGUF loader (`GgufSet`) + merged gguf inspection | Opens `<base>-0000i-of-0000N.gguf` from any shard, verifies split metadata, merges tensor indexing; `inferdna2 gguf` prints merged model with `sN` shard tags; 2-shard qwen4exp = 912 tensors / 35570.5 MiB; shard-1 tokenizer works; inference pending. | [M6 Â§2.45](M6_ROUNDS.md), [handoff](../../tools/ref/round41_handoff.md) |
| 42 | qwen35moe cache cap resilience | `INF_Q35MOE_CACHE_MB` >4096 or alloc fail steps down in 256 MiB (not halving) to the 4096 max; 4352/4608/5120 settle at 4096 (87 slots) with warning; p2 8-gen 18.6–18.7 tok/s vs 15.5–16.2 at 2304/2560. | [M6 §2.46](M6_ROUNDS.md), [handoff](../../tools/ref/round42_handoff.md) |
| 43 | Boundary snapshot retention across reuse/restores | Keep/merge assistant-header snapshots at/before restored prefix (cap 4); 3-turn chat then identical turn 3 + turn 4: dense cached 0/9/34→62/0 (0 ms)→58/28 (904 ms); moe 0/199/222→242/0 (0 ms, 76 ms gen)→244/20 (912 ms); replies unchanged. | [M6 §2.47](M6_ROUNDS.md), [handoff](../../tools/ref/round43_handoff.md) |
| 44 | Help refresh + final validation matrix | Help updated (all archs, split GGUF, rejection sampling + adaptive k, cache env, bench spec stats); qwen35 8-gen exact 33.4 t/s; qwen35moe 16-gen exact 11.9 t/s, p2 8-gen 17.5 t/s; 30B IQ baseline 25.6 vs draft 8.2 t/s; workspace tests pass. | [M6 Â§2.48](M6_ROUNDS.md), [handoff](../../tools/ref/round44_handoff.md) |
| 45 | Periodic prefix snapshots + best ≤ LCP reuse | `INF_SNAP_STRIDE` default 16, `INF_SNAP_KEEP` default 8, headers prioritized; restore greatest snapshot ≤ prompt LCP; dense A 1862 ms → C 48 cached/6 new 193 ms → B 32 cached/14 new 438 ms; moe 4916 → 275/524 ms; chat unchanged. | [M6 §2.49](M6_ROUNDS.md), [handoff](../../tools/ref/round45_handoff.md) |
| 46 | Batched dense qwen35 prefill | `forward_batch` up to 16 tokens + count-parameterized GDN/attention shaders; dense p2 prompt 1119.8 ms/48.2 t/s vs 1828.7 ms/29.5 (1.64×); ids identical; serve A 1137 ms, C 48 cached/6 new 170 ms, B 32 cached/14 new 249 ms. | [M6 §2.50](M6_ROUNDS.md), [handoff](../../tools/ref/round46_handoff.md) |
| 47 | Dense qwen35 native MTP + batched verify | `--spec mtp` `blk.32` MTP block with own KV/catch-up; batched all-logits head + `verify_drafts` + backup/replay rollback; p2 16-gen 388.8 ms/41.2 t/s vs 525.4/30.5 (1.35×), 16/16 accepted, ids exact; 32-gen slower (1406.9 vs 1085.1); `--spec prompt` works (ngram3 14/14, 635.9 ms). | [M6 §2.51](M6_ROUNDS.md), [handoff](../../tools/ref/round47_handoff.md) |
| 48 | Checkpointed verify rollback | `q35_conv_ck`/`q35_delta_ck`/`q35_delta_restore` + lazy ~804 MiB; restore accepted slot + pending without replay; p2 16-gen MTP k15 373.1 ms/42.9 t/s vs 525.4/30.5 (1.41×); 32-gen 970.7/33.0 vs 1085.1/29.5 (1.12× gen, 1.11× e2e); r=10 rejection step 356.5 vs 625.6 ms; ids exact. | [M6 §2.52](M6_ROUNDS.md), [handoff](../../tools/ref/round48_handoff.md) |
| 49 | qwen35moe native MTP (`blk.40`) | Q3_K MoE kernels + staged top-8 experts (~10.8 MiB), Q8_0 attn/shared, F32 router, f32 MTP KV, exact sequential verify; baseline 1754.0 ms/9.1 t/s vs MTP k4 1815.7 ms/8.8 t/s (parity), 16 drafted/13 accepted (81.2 %), ids exact; default 16K ctx fits via staging. | [M6 Â§2.53](M6_ROUNDS.md), [handoff](../../tools/ref/round49_handoff.md) |

## Rounds 50–69 — qwen4exp foundations; qwen35moe prefill/arena; engine flow

Rounds 50–64 built qwen4exp from the inside out (config/plan, IQ/BF16
primitives, mHC, PLE, QSA, GDN, MoE CPU references and GPU kernels) before any
end-to-end forward existed; the Qwen4 forward engine arrives in round 83.
Rounds 60/63/66/68 advanced qwen35moe; round 67 added the flow/capability
registry; round 69 was an aborted WIP.

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 50 | qwen4exp foundation: config/plan + BF16 + mHC reference | `Qwen4Config` + `inferdna2 q4` plan validates 912/912 tensor roles on the real 2-shard model; BF16 row-dequant + GEMV; mHC mix/combine reference math; no forward yet; dense 8-gen/MTP regressions exact. | [M6 Â§2.54](M6_ROUNDS.md), [handoff](../../tools/ref/round50_handoff.md) |
| 51 | qwen4exp IQ dequant primitives | Grid tables + CPU `dequantize_row` for IQ2_XXS (66 B), IQ2_XS (74 B), IQ1_M (56 B); bit-exact vs ggml golden (all 256 values, diff 0.0). | [M6 Â§2.55](M6_ROUNDS.md), [handoff](../../tools/ref/round51_handoff.md) |
| 52 | qwen4exp extra IQ GPU GEMV | `extra_table_words()` + `gemv_iq_extra` for IQ2_XXS/IQ2_XS/IQ1_M, one wave32 per row; GPU test 3 rows × 3 types vs CPU dequant within 1e-4. | [M6 §2.56](M6_ROUNDS.md), [handoff](../../tools/ref/round52_handoff.md) |
| 53 | qwen4exp mHC GPU pipeline | `mhc_norm`/`mhc_lo`/`mhc_mixed`/`mhc_combine` + Q8_0 `gemv_q8k0`; real-geometry test: mixed diff 3.87e-7, residual 2.38e-7. | [M6 Â§2.57](M6_ROUNDS.md), [handoff](../../tools/ref/round53_handoff.md) |
| 54 | qwen4exp PLE CPU reference | n-gram row hashing (u64 wrap/XOR, per-head vocab+offset), EOS-cut rules, full PLE layer (key/value, grouped RMSNorm, signed-sqrt gate, conv k=4/dilation 3 history, SiLU, residual); hand-computed tests. | [M6 Â§2.58](M6_ROUNDS.md), [handoff](../../tools/ref/round54_handoff.md) |
| 55 | qwen4exp PLE GPU + real Q8_0 table gather | `ple_gate`/`ple_norm_gated`/`ple_conv_add` + BF16 `gemv_bf16` + `mhc_norm`; matches CPU ref (hidden ≤2.74e-6, history 6.23e-6); real 20.75 GiB table gather 16 rows/token; qwen35moe baseline prompt 4193.3 ms/12.9 t/s, gen 1718.2 ms/9.3 t/s. | [M6 §2.59](M6_ROUNDS.md), [handoff](../../tools/ref/round55_handoff.md) |
| 56 | qwen4exp QSA indexer/selection CPU reference | `qsa_indexer_scores` (ReLU-sum, mask −inf) + `qsa_select_cells` (top-k pools, live cells, kpool−1 tail, dense mask); qwen35moe baseline re-measured 4140.6 ms/13.0 t/s prompt, 954.5 ms/16.8 t/s gen. | [M6 §2.60](M6_ROUNDS.md), [handoff](../../tools/ref/round56_handoff.md) |
| 57 | qwen4exp QSA score GPU kernel | `qsa_score`: one wave32 per key, per-head subgroup dot, ReLU, mask; real-geometry test 1.49e-7 vs CPU; masked keys −inf. | [M6 §2.61](M6_ROUNDS.md), [handoff](../../tools/ref/round57_handoff.md) |
| 58 | qwen4exp GDN CPU reference | `gdn_step`: fused qkv_gate + ssm_beta_alpha, causal conv k=4 history + SiLU, per-head L2 norm, delta state [32][128][128], sigmoid-gated RMSNorm output; hand-computed [1/√2, 1/√2] case. | [M6 §2.62](M6_ROUNDS.md), [handoff](../../tools/ref/round58_handoff.md) |
| 59 | qwen4exp QSA key-pool state + RoPE CPU reference | `rope_partial` (first 64 of 128), `qsa_query_rows`, `QsaKeyPool` (kpool=4 mean → RMSNorm → RoPE at first member position), `pool_cells`/`tail_cells`. | [M6 §2.63](M6_ROUNDS.md), [handoff](../../tools/ref/round59_handoff.md) |
| 60 | qwen35moe per-layer expert-slot strides | `layer_stride[l]`/`layer_base[l]` absolute byte offsets; default 4096 MiB holds 98 vs 87 slots/layer (4055.5 MiB; 99 would exceed the 4 GiB u32 offset cap); p2 prompt 4076.3 vs 4140.6 ms, gen 945.7 vs 954.5 ms; ids exact. | [M6 Â§2.64](M6_ROUNDS.md), [handoff](../../tools/ref/round60_handoff.md) |
| 61 | qwen4exp MoE CPU reference | `moe_step`: router logits, top-k softmax, routed SiLU(gate)Â·up down, shared expert gated by sigmoid(dot(x, shexp)); hand tests n_used=1/2; engine tests 20. | [M6 Â§2.65](M6_ROUNDS.md), [handoff](../../tools/ref/round61_handoff.md) |
| 62 | qwen4exp QSA attention CPU reference | `qsa_attention_step`: indexer query + key-pool push + pool/tail selection, gated GQA over selected live cells, output projection; pos 0/1 tests; all qwen4exp layer types now have CPU refs; engine tests 21. | [M6 Â§2.66](M6_ROUNDS.md), [handoff](../../tools/ref/round62_handoff.md) |
| 63 | qwen35moe verify snapshot trimming | `snapshot_verify_state`/`restore_verify_state` copy only recurrent conv+delta (no KV copy); 85.9→62.8 MiB at pos 54 (−27 %; ~130→62.8 at pos 1024); MTP k4 exact on 5-tok 8-gen (10 drafted/7 accepted) and p2 16-gen (14/14). | [M6 §2.67](M6_ROUNDS.md), [handoff](../../tools/ref/round63_handoff.md) |
| 64 | qwen4exp GDN GPU pipeline | `q4_gnorm` (sigmoid output gate) + reused `q35_conv`/`q35_delta`/`gemv_f32`; GPU test vs CPU `gdn_step`: out 1.05e-9, conv 0, delta 3.49e-10; engine tests 22. | [M6 Â§2.68](M6_ROUNDS.md), [handoff](../../tools/ref/round64_handoff.md) |
| 65 | Final objective verification + status snapshot | Build/tests/benches re-verified; `STRETCH_STATUS.md` recorded; dense p2 16-gen baseline 516.1 ms/31.0 t/s vs MTP k15 382.3 ms/41.9 t/s (1.35×, 16/16); qwen35moe prompt 4132.8 ms/13.1 t/s, gen 918.4 ms/17.4 t/s (57.4 ms/step), 98 slots/4055.5 MiB; ids exact; q4 plan 912/912. | [M6 §2.69](M6_ROUNDS.md), [handoff](../../tools/ref/round65_handoff.md) |
| 66 | qwen35moe chunked layer-major batched prefill | `MoeBatch` (up to 16 rows) + batched attention/GDN/router/shared expert; routed MoE per token via per-row descriptor sets, double-buffered async staging, parallel host staging; p2 54-token prompt 2857.7–2925.7 ms (18.5–18.9 t/s) vs token 3994.6–3995.3 ms (13.5 t/s) = 1.38×; decode unchanged (~59 ms/step); read gap vs llama −66 %→−49 %; long 162-tok 6891 vs 9481 ms; ids exact; snapshots pos 16/32/48 verified. | [M6 §2.70](M6_ROUNDS.md), [handoff](../../tools/ref/round66_handoff.md) |
| 67 | Engine flow/capability registry | `capabilities.rs` feature probe + ~40 `ModuleCard`s + `resolve()` (per-format best card, weakest status, uncovered formats → gaps) + `build_flow`; `inferdna2 flow`/`plan` + help; qwen35moe exposes grouped partial + `moe.rs` reuse; qwen4exp lists partial/missing primitives; tests +2. | [M6 §2.71](M6_ROUNDS.md), [handoff](../../tools/ref/round67_handoff.md) |
| 68 | qwen35moe host-imported expert arena + direct DMA | 120 tensors / 10.35 GiB arena via `VirtualAlloc` + `vk.import_host_buffer` (~5.2 s); direct arena→VRAM gate/up/down DMA, LRU-only `stage_experts`, headroom cache cap (`INF_Q35MOE_HEADROOM_MB` default 1024); A/B 86 slots: prompt 2923.7→2173.9 ms (1.34×), gen 968.0→652.7 ms (1.48×); p2 2214 ms/24.4 t/s, decode 41.5 ms/24.1 t/s; read gap −49 %→−30 %; ids exact incl. MTP 14/14. | [M6 §2.72](M6_ROUNDS.md), [handoff](../../tools/ref/round68_handoff.md) |
| 69 | Grouped routed MoE for qwen35moe (WIP, unverified) | Grouped `moe_group_gate_up_iq`/`moe_group_down_iq`/`moe_group_reduce` written but opt-in; GPU wedged by an invalid debug copy (zombie process), binary locked; unverified, default off; last verified state stays r68; fixed/enabled in r81. | [WIP handoff](../../tools/ref/round69_wip_handoff.md) |

## Rounds 70–81 — Muse-Glimmer-1.5-30B: decoder, vision, DFlash2, prompt parity

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 70 | Muse-Glimmer-1.5-30B text decoder (CPU backend) | New `muse-glimmer` arch/config/tokenizer + `MuseCpu` (AVX2 Q8_K/IQ3_XXS/Q4_K/Q5_K, qk-norm, NORM RoPE on SWA layers, GQA/SWA, sigmoid gate, softcap); Windows EcoQoS disabled; run/chat/bench/serve; short prompt 1696 vs llama 1838 ms (1.08× faster), 8-gen ids exact (~445 vs 391.5 ms/forward); p2 55-tok 9089 vs 2872 ms (3.2× slower), 16-gen ids exact; vision/DFlash2 open. | [M6 §2.74](M6_ROUNDS.md), [handoff](../../tools/ref/round70_handoff.md) |
| 71 | Muse shared-decode prefill + KV snapshots/reuse | `iq3xxs_dot_q8k_many_avx2` shares block decode across tokens: p2 prompt 9.09→7.1–7.8 s (M4 10.0 vs many 7.82 = 1.28×, −22 %); full-state snapshots (f32 KV, 106,496 B/token; 15.1 MiB@142, ~416 MiB@4096) + chat header detection; serve identical 6 cached/0 ms, extended 9 cached/4 new 873 ms; chat turns 20.5→3.7→3.6 s. | [M6 §2.75](M6_ROUNDS.md), [handoff](../../tools/ref/round71_handoff.md) |
| 72 | Prompt-kernel experiment + feasibility probes | Tiled-lite IQ3_XXS prompt kernel slower and logit-drifting → rejected/removed; vision reference works on llama b13565 (47–63 s encode 896×896); Muse DFlash2 draft published online but runtime missing; no engine change. | [M6 §2.76](M6_ROUNDS.md), [handoff](../../tools/ref/round72_handoff.md) |
| 73 | Muse prompt-lookup speculation | `verify_drafts` batched all-position logits + `--spec prompt`; p2 16-gen decode 9.18–9.69→k4 5.02–5.27 s (1.8–1.9×) / k8 4.01–4.18 s (2.3–2.6×), 14/14 & 15/15 accepted; 24-gen 13.55→7.06/5.93 s; greedy ids exact; serve repeated p2 13.9→4.0 s. | [M6 §2.77](M6_ROUNDS.md), [handoff](../../tools/ref/round73_handoff.md) |
| 74 | Batched Q5_K LM head for Muse verify | `q5k_dot_q8k_many_avx2` + `gemm_q5k_batch`: 924 MB head read once per k; verify(k8) 1.72→1.54 s; k8 16-gen 4.01–4.18→3.73–3.80 s; serve repeated p2 3.71 s; ids exact incl. `--spec-k 1/2/3`. | [M6 §2.78](M6_ROUNDS.md), [handoff](../../tools/ref/round74_handoff.md) |
| 75 | Muse vision CPU tower + DFlash2 asset | `muse_vision.rs` (PNG/JPEG → smart_resize/Lanczos → patch conv → 50-layer ViT window/full → pixel shuffle → adapter → 1024×6656); 896×896 encode 37–48 s vs b13565 45.5–45.6 s; 16-gen text exactly matches b13565 reference; DFlash2 Q4_K_M 1.755 GiB downloaded (sha256 verified), runtime open. | [M6 §2.79](M6_ROUNDS.md), [handoff](../../tools/ref/round75_handoff.md) |
| 76 | Muse vision serve + non-square/date | `image_url` (data/file/path, no HTTP fetch) + image cache + multi-turn; `strftime_now` date line; 896×448 512 emb 22.9 s vs b13565 21.9 s + 8-gen ids exact; serve 64×64 41.0/4.8/11.4 s first/repeat/follow-up; outputs match; flow 12 fast + dflash2 gap. | [M6 §2.80](M6_ROUNDS.md), [handoff](../../tools/ref/round76_handoff.md) |
| 77 | Muse DFlash2 draft runtime + `--spec draft` | `muse_dflash.rs` loader/forward/selector + target taps + `verify_anchor_drafts`; greedy loop with anchor verify/rollback; p2 16-gen exact 14/14 accepted gen 9.51→3.34 s (2.85×); n20 12.12→5.85 s; short exact but slower; flow 13 fast/0 gaps; no snapshot reuse while drafting. | [M6 §2.81](M6_ROUNDS.md), [handoff](../../tools/ref/round77_handoff.md) |
| 78 | Muse tiled IQ3_XXS×Q8_K prompt GEMM + parallel elementwise | Row tile 16 × 8-token YMM accumulators, prebias/correction; microbench 800–856 GFLOPS vs 516–525; p2 prompt 4.73–5.18 s loaded vs llama 4.06–4.20 (1.20×); DFlash k14 gen 2.41 s; prompt-lookup k8 gen 2.43 s; post-hoc snapshots; fixed worker-panic deadlock; ids parity 4/5. | [M6 §2.82](M6_ROUNDS.md), [handoff](../../tools/ref/round78_handoff.md) |
| 79 | Muse prompt prefill reaches llama parity | Parallel Q8_K row quantization + hadd-tree tiled epilogue (898–920 GFLOPS); p2 prompt 3.91–4.12 s vs same-window llama 4.06–4.07 s (~1.00×); DFlash wall 10.8 s (gen 2.49, 14/14); prompt-lookup k8 gen 2.40 s (15/15); serve completion repeat 2.95 s (cached 6), chat repeat 3.09 s (cached 153), follow-up 5.07 s. | [M6 §2.83](M6_ROUNDS.md), [handoff](../../tools/ref/round79_handoff.md) |
| 80 | Quiet-window parity + `--spec`/image/long-ring | 6-run quiet median 4108.9 ms vs same-window b13565 llama 4087.0 ms = 1.005× (first run after idle cold 24.6 s); DFlash p2 first 6.43/repeat 6.08 s; prompt-lookup p2 first 6.73/repeat 2.40 s (cached 55); serve image 64×64 26.72/3.08/5.16 s; Q4_K×Q8_K K/V opt-in only (flips `primes`); ring smoke base 2049 passes; flow 13 fast. | [M6 §2.84](M6_ROUNDS.md), [handoff](../../tools/ref/round80_handoff.md) |
| 81 | Muse ahead of llama; qwen35moe grouped MoE fixed; Qwen4 plan; publish | Muse block-major Q8_K layout (`q1b`): p2 prompt 3.38–3.43 s vs llama 4.09 s (1.19×), short 1.18 vs 1.69 (1.44×); DFlash k14 gen 2.03 s, prompt-lookup 2.35 s. qwen35moe grouped routed MoE fixed (IQ3_S layout in `moe_group_down_iq`) and default on: p2 prompt 1.92–1.97 vs 2.07 s (1.05×), gen 0.66 vs 2.63 s (4.0×), total 1.79×; short/p2/MTP k4 ids exact. Qwen3-30B 5.6× prompt/5.2× decode vs llama; Qwen4-35B has no forward engine (4–7 round plan); repo published. | [M6 §2.85](M6_ROUNDS.md), [handoff](../../tools/ref/round81_handoff.md) |

## Rounds 82–94 — Qwen4-35B-A3B bring-up to faster-than-llama GPU

Qwen4 correctness/logits/parity details and the same-window llama baselines
are collected in [QWEN4_ORACLE.md](QWEN4_ORACLE.md). The step-8 oracle token is
a near-tie (`524` vs `11751`); "ids exact" below means 8/8 against llama
CPU-only unless stated.

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 82 | Qwen4 bring-up foundations + llama oracle | `Qwen4Config` (rope dim 64, sections [11,11,10,0] → kpool 4), mHC head-mixer ref, extra-IQ dispatch helpers; llama b13413 oracle captured: ids `[11751,13,561,6511,314,9338,369,524]` for `The capital of France is`; load 49.3 s, prompt 1255 ms/tok, decode 140.6 ms/tok; no forward yet. | [M6 §2.86](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round82_handoff.md) |
| 83 | Qwen4 CPU forward end-to-end | `Qwen4Cpu` full layer graph (embed → PLE → mHC-attn → GDN/QSA → mHC-ffn → MoE → head → Q6_K lm_head); f32 dense dequant 4,948 MiB/2.4 s; first 7/8 oracle ids exact, 8th near-tie (524 vs 11751); 5-tok prompt 28.0 s + 8 gen 39.0 s (4.87 s/step), wall 70.3 s; CLI `run` greedy. | [M6 §2.87](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round83_handoff.md) |
| 84 | Qwen4 CPU parallelized | `INF_QWEN4_THREADS` row-parallel f32 matvecs + 8 MoE workers; bit-identical logits/ids; prompt 28.0→16.45 s (3.29 s/tok), 8 gen 39.0→23.76 s (2.97 s/step), wall 70.3→43.5 s; MoE 2.41 s dequant-bound; still ~8× prompt / ~21× decode behind llama. | [M6 §2.88](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round84_handoff.md) |
| 85 | Qwen4 GPU offload: MoE + head | `qwen4_gpu.rs` (opt-in `INF_QWEN4_GPU=1`): 11.28 GiB arena; 8 selected experts → 10.3 MiB VRAM scratch via existing `gemv_*`/`gemv_iq_extra`; Q6_K head 397.9 MiB + 40 shared 127.5 MiB resident; oracle ids unchanged; prompt 5.66 s (5 tok), gen 7.48 s (8 tok, 0.93 s/step) vs CPU 16.45 s/2.97 s/step; still ~6.6× slower/step; attn 0.72–1.02 s dominates. | [M6 §2.89](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round85_handoff.md) |
| 86 | Qwen4 dense GPU + batched GEMV + 32-slot cache | Dense projections on Vulkan from 1,173 MiB resident buffer (`dense_batch`), routed+shared MoE batched, 32-slot/layer LRU cache (1,444 MiB); GPU default (`INF_QWEN4_GPU=0` CPU); prompt 847/894 ms for 5 tok = 169–179 ms/tok vs llama -t16 391 ms/tok (2.2–2.3× faster); decode 984/997 ms for 8 = 123–125 ms/step vs 141 ms/tok (1.13–1.15× faster); total 1.83–1.89 vs 2.95 s (1.56–1.61×); ids unchanged. | [M6 §2.90](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round86_handoff.md) |
| 87 | Qwen4 Runner/Session/CLI wiring | `Runner::Qwen4`, `Session::open_qwen4`; run/bench/serve/chat; full prompt replay each call (no state snapshots); same-window vs llama b13413 -t16 (prompt 2291.8 ms/5, decode 1123.9 ms/8, wall 3.47 s): bench prompt 717–863 ms/5 → 2.65–3.2× faster, decode 121–125 ms/tok vs 160.6 → 1.30–1.33× faster, serve 5+8 wall 1.9 s → 1.85–2.08× total; run prompt 643.6 ms + gen 1000.2 ms/8; ids unchanged. | [M6 §2.91](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round87_handoff.md) |
| 88 | Qwen4 GPU GDN/mHC pipelines + 64-slot cache; baseline correction | mHC in one submit; full GDN layer in one submit (conv/delta state in VRAM); PLE parallel; 64-slot cache (2,887 MiB; 96 failed); ids 8/8 match llama CPU-only; decode 98.8–100.1 ms/step vs llama CPU-only 103.8–107.3 (faster), prompt 97–99 vs 66–70 ms/tok (slower), total 1.28–1.30 vs 1.13 s (slower). Correction: best llama is CPU-only; earlier "faster" compared to `-ngl 99` spill. | [M6 §2.92](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round88_handoff.md) |
| 89 | Qwen4 GPU router + GPU PLE + load pre-warm | Router in FFN mHC submit, PLE GPU pipeline (BF16 conv weights), load pre-warm; ids 8/8 match llama CPU-only; cold prompt 94.6–95.1 ms/tok, decode 66.2–66.6 ms/step, total 1.00–1.01 s; warm prompt 62.5–62.6, decode 55.4–55.5 ms/step (18.0 t/s), total 0.755–0.757 s; vs llama CPU-only: cold decode 1.55–1.64× / total 1.09–1.13× faster, warm prompt 1.06–1.10× / decode 1.86–1.95× / total 1.46–1.50× faster; cold prompt 1.38–1.43× slower; goal complete. | [M6 §2.93](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round89_handoff.md) |
| 90 | Qwen4 GPU-vs-GPU baseline + single-submit MoE/attn + lazy dequant | llama GPU `-ngl 99` / `-ngl 42 -ot`: cold wall 3.19–3.25 s (prompt 433–444 ms/tok, decode 140.3 ms), warm wall 1.27 s (64.4–65.8 / 140.1–140.3). Ours cold prompt 419–512 ms, decode 57.3–57.8 ms/step, total 0.88–0.98 s; warm prompt 270.6–273.7 ms, decode 47.9–48.5 ms/step, total 0.66–0.70 s; faster than llama GPU on all metrics; load ~9.1 s. | [M6 §2.94](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round90_handoff.md) |
| 91 | Qwen4 device residual + GPU combine/norm cache + fused wo/head | Device-local residual + host staging; cached norms; fused `mhc_combine`; fused QSA `wo` and head; warm prompt 259.9–260.3 ms (52.0–52.1 ms/tok, 19.2 t/s), decode 46.1–46.2 ms/step (21.7 t/s), total ~0.629 s; cold prompt 421–498 ms, decode 55.3–55.6 ms; serve 0.917/0.648 s; profile attn 26.7 / moe 12.8 / ffn 9.0 / head 2.25 / ple 1.1 ms; ids 8/8. | [M6 §2.95](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round91_handoff.md) |
| 92 | Qwen4 all-device blocks + GPU MoE reduce + fused GDN attn/FFN | Attention/MoE output blocks stay on device; `moe_reduce_mix` with shared gate; combined expert gate/up GEMV; `gdn_mix_pipe` fuses GDN attn → combine → FFN mHC → router; warm prompt 234.6–235.8 ms (46.9–47.2 ms/tok, 21.2–21.3 t/s), decode 41.7–42.0 ms/step (23.8–24.0 t/s), total ~0.577 s; cold prompt 384–464 ms, decode 51.0–51.5 ms; serve 0.849/0.576 s; profile gdn_ffn 25.8 / qsa 3.7 / ffn 2.1 / moe 12.0 / head 2.2 / ple 1.0 ms; ids 8/8. | [M6 §2.96](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round92_handoff.md) |
| 93 | Qwen4 GEMV small-in_dim lane utilization; f16 mHC reverted | Q8_0 mHC up 4 rows/wave; IQ/extra-IQ MoE down 2 rows/wave; ~1 ms (gdn_ffn 25.8→25.2, moe 12.0→11.8); f16 mHC experiment regressed/drifted → reverted; warm prompt 227.9–229.8 ms (45.6–46.0 ms/tok, 21.8–21.9 t/s), decode 40.6–41.0 ms/step (24.4–24.6 t/s), total 0.558–0.566 s; cold prompt 380.5–457.3 ms, decode 50.5–55.0 ms; serve 0.847/0.561 s; ids 8/8; vs llama GPU: cold prompt 4.7–5.8×, warm prompt 1.40–1.43×, decode 3.42–3.45× faster. | [M6 §2.97](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round93_handoff.md) |
| 94 | MTP (`blk.40`) / GPU prompt-batching assessment | Documented in [QWEN4_MTP_PREFILL_ASSESSMENT.md](notes/QWEN4_MTP_PREFILL_ASSESSMENT.md); not implemented; `blk.40` is a full extra QSA+MoE layer (29 tensors), draft ~3.2–3.7 ms but sequential target verify still 40.8 ms/token → needs batched k=3–4 verify + state snapshot/rollback + 41st-layer engine (3–5 rounds, expected 1.2–1.35×). PLE-BF16 and Q4_K-r4 probes rejected; decode unchanged from r93; baseline warm prompt 228–231.5 ms / decode 40.6–41.0 ms, cold 380–457 ms / 50.5–55.0 ms. | [M6 §2.98](M6_ROUNDS.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round94_handoff.md) |

## Rounds 95–107 — Muse layer offload + Qwen4 GPU optimization

Two threads share this span: Muse-Glimmer Vulkan layer offload/attention/KV
(r95–101) and the shared IQ/Q4_K kernel work that also drives Qwen4 GPU
optimizations (r100–107). [MUSE_OFFLOAD.md](MUSE_OFFLOAD.md) is the combined
detailed record for r95–112; Qwen4-specific results are also in
[QWEN4_ORACLE.md](QWEN4_ORACLE.md).

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 95 | Muse-Glimmer layer offload (`--ngl`) | First 31/52 layers' projections/FFN + optional 924 MiB Q5_K head on Vulkan, rest AVX2; IQ3_XXS tables in LDS (~107 GB/s); decode 450–460→247–259 ms/step (VRAM free), bench 278–281 vs CPU 535–547; ~2.3 GiB desktop VRAM → auto 27 layers + CPU head (326–334 ms/tok); prompt unchanged; ids exact (short/24-gen/p2 DFlash), prompt-lookup 15/15; Qwen4 re-verified (llama `-ngl 31` 200–216 ms/step). | [M6 §2.99](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round95_handoff.md) |
| 96 | Muse hybrid tuning | 2-row IQ3_XXS LDS GEMV (FFN 0.72→0.48 ms, ~106 GB/s); greedy VRAM fit (31+GPU head; `--ngl 40` 36+CPU head); AVX2/FMA attention (ctx ~220: CPU attention 57→37 ms, CPU decode 490→440; hybrid 300→238 ms); Q8_K-aligned GPU inputs; bench ~7.3 GiB free: CPU 414–424 vs default 234–237 ms/tok (1.78×), `--ngl 40` 230–239 (1.80×); under ~4 GiB free default picks 19 layers + CPU head (362–405 vs 489–519, 1.32×); default 31 ids exact short/p2/24-gen; `--ngl 40` flips near-ties. | [M6 §2.100](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round96_handoff.md) |
| 97 | Muse GPU attention + VRAM KV | `muse_qkprep`/`muse_attn`: qk-norm/RoPE/KV write + causal GQA/SWA online softmax + sigmoid gate + `wo` in one submit per layer; per-layer VRAM KV (SWA ring/full), host KV canonical; dual path (host attention <64 tokens, GPU ≥64); long ctx ~970 tokens hybrid 237.3 vs CPU 328.4 ms/step (1.38×); bench 233–250 vs 417–458 ms/tok; DFlash 14/14 2403 ms; prompt-lookup 14/14 3183 ms; head-first fit keeps 31+GPU head (~6.8 GiB); `--ngl 40` = 36+CPU head at ctx 4096. | [M6 §2.101](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round97_handoff.md) |
| 98 | Batched KV sync + parallel host attention/SiLU + metric fix | `upload_kv_all` one HOST_CACHED staging buffer + one transfer submit (1k sync ~20–24 ms vs ~130; first step 280 vs 256 steady; 220-tok ~12–19 ms); `attention_par` bit-identical (1k attn 31–35→19–20 ms); parallel CPU-layer SiLU; `decode_steps` metric fix; quiet short16 238.5 vs CPU 409.1 ms/step (1.71×), 24-gen 241.0, p2 238.8; DFlash 2009 vs CPU-only 2017 ms; 970-tok prompt 55.02 vs 55.33 s, steps 256–280 vs CPU 423–428 (1.60×); GPU ceiling ~105–112 GB/s; unpack/gather/pair negatives removed; research reports added. | [M6 §2.102](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round98_handoff.md) |
| 99 | SWA ring wrap live + incremental KV sync | 2160-token p2 ×40 at ctx 4096: hybrid prompt 136.4 vs CPU 155.1 s; steps 332.8/277.7/283.1 ms (first includes full ring sync ~53 ms) vs CPU 464.2/457.5/461.9 = 1.62× steady; ids `[200007,200022,140680,328]`; `upload_kv_all(from,pos)` delta sync + ring lookup (first 327.9 ms full, then 271.8–289.5 ms; 5 drafted/1 accepted, greedy exact); 2k+ costs +12 ms GPU attention, +15 ms CPU-layer host attention; swap readiness (XT auto-selected); ds4 report. | [M6 §2.103](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round99_handoff.md) |
| 100 | IQ3_XXS SoA repack + 256-thread WG | Muse IQ3_XXS rows repacked in place to `[d][qs][gas]` (same 98 B/256-block), `gemv_iq3_soa` 256-thread WG, bit-identical (0 diff); generic `gemv_iq` also 256-WG; bench gate/up 0.467→0.407 ms (109.0→124.9 GB/s), down 0.509→0.404 (100.0→126.0 = copy ceiling 125.77); short16 225.7 ms/step (CPU 410.6, 1.82×), 24-gen 222.8, p2 231.2; 220-tok prompt 12.04 s; lookup 14/14 2957 ms; DFlash 14/14 2050 ms; Qwen4 exact 57.1 ms/step. | [M6 §2.104](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round100_handoff.md) |
| 101 | Q4_K 256-WG + Qwen4 GDN transpose + adaptive cache | Q4_K r4 256-thread WG (8 waves × 4 rows, bit-identical; 0.678→0.619 ms, 110.3→121.1 GB/s); Q5_K 2/4-row negative (reverted); Qwen4 GDN state transposed coalesced (25→~13 ms): decode 57.1→45.6 ms, prompt 225→169 ms, 48-gen 42.5 ms; ids/logits exact; adaptive expert cache (VK budget minus 512 MiB, <4 GiB u32 cap) = 90 slots on 8 GB, neutral vs 64 (42.5 vs 42.6 ms); MoE ~20 ms = ~570 small GEMV launches/token, not DMA → batched next; Muse short16 221.3 (CPU 410.3, 1.85×), 24-gen 221.0, p2 226.9; lookup 14/14 2934 ms; DFlash 14/14 2034 ms. | [M6 §2.105](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round101_handoff.md) |
| 102 | Batched Qwen4 MoE expert GEMV + DMA findings | `gemv_iq_batch`/`gemv_iq_extra_batch` (grid z=expert, per-expert W/X/O offsets; bit-identical); 8 routed gate/up + 8 routed down per layer (19→7 GEMV launches/layer); `INF_QWEN4_NO_MOE_BATCH=1`; 48-gen 42.2/42.0 vs 42.4/42.6 ms (~1 %); ids/logits exact; 24-gen identical; slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms → expert DMA ~6.5 GB/s PCIe, steady ~1.25 misses/layer = ~7.6 ms/token at 90 slots; expert-shape bench. | [M6 §2.106](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round102_handoff.md) |
| 103 | Qwen4 GPU submit polling + opt-in DLD | `PollSync` (device-coherent marker + WRITE_VALUE; fallback `INF_GPU_POLL=0`) on 11 Qwen4 submits: 48-gen 42.0/41.6/42.4/43.2 fence → 38.6/39.0/38.9/39.6 ms poll (~3.5 ms/token, 8 %); prompt 157.5 ms; ids/logits exact; Muse poll neutral/reverted; `INF_QWEN4_DLD=k` lossy: 6→37.2 ms but diverges at token 5 (default off); NODMA diagnostic ~6 ms/token DMA; Muse burst bench (true kernel times: Q8_0 12288×2048 0.133 ms/201 GB/s; IQ3_XXS 0.385/132; Q4_K 0.495/151; expert gate/up 0.008–0.013, down 0.008–0.009; Q8_0 shared 0.009–0.010). | [M6 §2.107](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round103_handoff.md) |
| 104 | Fused GDN delta+gnorm + fused gate/up+SwiGLU | `q4_delta_gnorm` (both GDN pipes, 30 layers; `INF_QWEN4_GDN_OLD=1`); `gemv_iq_gateup` + shared Q8_0 `gemv_q8_gateup` for 30/40 IQ layers (extra-IQ 10 keep old); exact logits/ids; A/B combined 38.2/38.5/38.2 vs 38.5/38.4/38.3 ms 48-gen (~0.1–0.3 ms/token); LFU/decay-write negatives; NODMA says DMA ~6.0 ms/token; non-DMA MoE is small-kernel row work (~50–70 GB/s) + barriers/poll, not launch count; GDN near DRAM floor; Qwen4-shape burst bench added. | [M6 §2.108](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round104_handoff.md) |
| 105 | 8-row routed-down batch + shared-Q8 fix + deferred MoE submit | `gemv_iq_down8` (2 halves × 4 rows sharing x; 0.052–0.055→0.035–0.036 ms/layer, ~0.8–1.0 ms/token; `INF_QWEN4_NO_DOWN8=1`); low-register `gemv_q8_gateup` rewrite (0.036→0.018 ms/layer); deferred MoE submit (`moe_cmd`/`moe_fence`/`moe_pending`; `INF_QWEN4_MOE_DEFER=0` sync fallback): 48-gen defer 35.1/36.5/37.3 vs sync 37.7/37.8/38.7 ms (~1.3–1.6 ms/token), prompt 144.7 vs 157.5 ms; exact logits/ids, 24-gen exact; mHC fusion tried/reverted; microbench `qwen4_moe_kernels_bench`. | [M6 §2.109](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round105_handoff.md) |
| 106 | GPU-decided MoE + deferred GDN/QSA-ffn | `moe_select` (top-8, softmax, exact host-LRU-equivalent cache state, 64-word meta/layer), `moe_cache_copy` (arena→cache; 7.0–7.25 GB/s), `gemv_iq_*_dev` (meta offsets), `moe_reduce_mix_dev`; router/meta/cache state on device; 8-slot async ring; `record_moe_gpu`, `gdn_layer_gpu`, `qsa_ffn_moe_gpu`; syncs/token ~51→~13; 48-gen 33.7/34.3 vs host r105 35.5/35.9 ms (~1.8–2.5 ms/token); greedy ids exact; 24-gen identical; logits drift 2–3e-6 (GPU exp vs CPU expf; ws ≤1.49e-8); `INF_QWEN4_HOST_MOE=1` bit-exact r105 path; prompt neutral 289–292 ms (copy-bound: 320 cold misses = 432 MB; steady 20–65/token on 90 slots); ignored `qwen4_select_copy_bench`. | [M6 §2.110](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round106_handoff.md) |
| 107 | QSA attention on GPU + one host wait/token | `qsa_prep`/`qsa_select`/`qsa_attend` (QSA layer deferred; residual+PLE deferred; only `finish_head` waits); QSA f32 K/V 660 MiB at ctx 16384 → auto cache 90→76 slots (ctx 4096: 88, 2048: 90, 32768: 59); `INF_QWEN4_HOST_QSA=1`/ctx>32768 → host; 48-gen 32.3/32.4 vs host-r106 34.0/34.2 ms (host cache76 33.6); prompt 284 vs 288 ms; greedy ids exact (8/24/48-gen), 30-token prompt 16-gen identical; logits 17.591297/16.203794/16.121712 vs 17.591293/16.203793/16.121712 (+4e-6/+1e-6/0); trace 280 lines/7 tokens; `qsa_gpu_bench` dense 6e-8, sparse 2100-cell 2.8e-7; tests engine 45 + 13 ignored. | [M6 §2.111](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round107_handoff.md) |

## Rounds 108–112 — QSA K/V f16/q8, sparse/GQA validation, Qwen4 prefix reuse, femto-mini

| Round | Area / title | Key outcome / result | Details |
|---:|---|---|---|
| 108 | QSA K/V history f16 at write time | K/V history packed half2 (`qsa_prep`/`qsa_attend`), indexer pool stays f32; state 660→340 MiB @16k (cache 76→83 slots), @32k 680 MiB/75 slots; greedy ids exact (8/24/48-gen, 30-token prompt); logits drift ~1.3e-4; `qsa_gpu_bench` dense 1.20e-4, sparse 2.38e-7; 48-gen 32.8–32.9 vs host 34.3 ms; prompt 289–290 vs 293–295 ms; `INF_QWEN4_HOST_QSA=1` fallback. | [M6 §2.112](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round108_handoff.md) |
| 109 | QSA K/V history q8_0 at write time (default; f16 selectable) | K/V row = 8 blocks × (f32 scale + 32 int8) = 72 words; state 200 MiB @16k / 400 MiB @32k; cache 87/82 slots (f16 mode kept: `INF_QWEN4_QSA_KV=f16`, 340 MiB/83 @16k); greedy ids exact; logits 17.573/16.173/16.089 vs f32 17.591/16.204/16.122 (−0.018/−0.031/−0.033); bench dense 9.68e-4, sparse 6.41e-7; 48-gen 33.0–33.2 vs host 34.2–34.5 ms. | [M6 §2.113](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round109_handoff.md) |
| 110 | GQA-shared attention experiment + sparse >2051 end-to-end | `qsa_attend_gqa` (2 WGs, 8 wave32 subgroups, shared-decoded K/V, q8 only) correct (≤3.7e-7 dense / 8.4e-7 sparse) but slower on RX 6600M (n_sel 2041: 2.82 vs 2.33 ms; 2058-tok decode 39.8 vs 35.5 ms) → env opt-in only (`INF_QWEN4_QSA_GQA=1`/auto), default 16-WG; 2058-token prompt (ctx 4096): host f32 QSA 127.3 s/96.5 ms, GPU q8 60.5 s/35.5 ms, f16 62.6 s/37.4 ms, GQA 64.9 s/39.8 ms; identical greedy ids `[561,6511,314,9338,369,11751,13,561]`; logits 0.1–0.5 apart. | [M6 §2.114](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round110_handoff.md) |
| 111 | Qwen4 prompt-prefix reuse via full-state snapshots | `Q4SN` v1: header + tokens + GDN conv/delta (30 layers, 60 MiB delta + 2.9 MiB conv) + PLE conv hist + QSA K/V cells 0..pos + pooled blocks + 4-cell raw ring; 16 MiB host-cached staging; save ~40 ms / restore ~15 ms; snapshot 66.4–67.4 MiB at pos 17/64/93 (~270 MiB at 16k q8); Session prefix reuse (removed Qwen4 `reuse=0`); serve ctx 4096 q8: identical `cached_tokens=17/17`, prompt 0 ms, total 315 vs 1199 ms; turn 2 13/40, 1264 vs 2057 ms, same `Berlin`; long-prefix 64/90, 1060 vs 3400 ms, same `Rome.`; logits/ids unchanged; limits: assistant re-tokenization stops LCP at header; GDN state dominates snapshot size/time. | [M6 §2.115](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [Q4](QWEN4_ORACLE.md), [handoff](../../tools/ref/round111_handoff.md) |
| 112 | femto-mini-1.0_26B (`inkling2_loop`) CPU reference phase 1 | New arch: PTQ1_0 (ggml type 143; 128-weight/28-byte ternary blocks, 1.75 bpw) loader/dequant; `Inkling2Config`/`PrismConfig` (24 layers, loop core 6..17 ×3 = 48 slots, 24 q/8 kv ×128, 128 experts top-8, SWA 1024 full at 5/11/17/23, rel bias/sink/clip/gate, shortconv k=4, depth mix, loop-control MLPs, sigmoid MoE + route_scale 8 + SiTU, softcap 30, vocab 200058; prism Hadamard blocks 32/256/1024, 193 folded weights incl. `attn_rel` + inverse `token_embd`); tokenizer `pre=inkling2` + `ignore_merges`, no BOS, `reasoning_effort=0.9`; `femto_prism.rs` (Sylvester/FWHT) + `femto_cpu.rs` + `Runner::FemtoCpu`/`Session::open_femto` full f32 token-by-token reference; validated vs locally patched llama.cpp master 70138320 oracle: prompt1 8/8 exact `[152717,13,68014,371,151451,149879,151194,149884]`, `Hello` 16/16 exact, chat start `[200001,200008]`; first-step logits r=0.99997, mean abs diff 0.0276, top-20 20/20; CPU only ~4.3 s/token warm (16 threads), cold first prefill 5.76 GiB ~125 s; no Vulkan/serve/bench/vision/tool parser; `flow` not femto-aware; snapshots ≤256 positions; tests engine 58 + 13 ignored. | [M6 §2.116](M6_ROUNDS.md), [MUSE](MUSE_OFFLOAD.md), [handoff](../../tools/ref/round112_handoff.md), [femto notes](../../tools/ref/round112_femto.md) |

## Where to go next

- **Current state and today's numbers:** [STATUS.md](../STATUS.md) and
  [MODELS/](../MODELS/).
- **Full archive table and old→new path mapping:** [HISTORY/README.md](README.md).
- **Why/how the engine is built:** [ARCHITECTURE.md](../ARCHITECTURE.md),
  [DECISIONS.md](../DECISIONS.md), [ADR_LOG.md](ADR_LOG.md),
  [ENGINE_FLOW.md](../ENGINE_FLOW.md) (old long form:
  [ENGINE_FLOW_OLD.md](ENGINE_FLOW_OLD.md)).
- **Old requirements/plan:** [REQUIREMENTS_OLD.md](REQUIREMENTS_OLD.md),
  [PLAN_OLD.md](PLAN_OLD.md); current versions: [REQUIREMENTS.md](../REQUIREMENTS.md),
  [IMPLEMENTATION_PLAN.md](../IMPLEMENTATION_PLAN.md).
- **Per-round engineering notes and research:** [tools/ref/README.md](../../tools/ref/README.md)
  (`roundNN_handoff.md`, `investigate_*.md`, `femto_oracle.md`, `r99_research_*.md`, …).

## Round 113 (goal 6) — documentation restructure

Not an engineering round: the docs were compacted/reorganised after 112
rounds of append-only logs. Active docs are now README (landing page),
[INDEX](../INDEX.md), [STATUS](../STATUS.md), [OPERATIONS](../OPERATIONS.md),
five [MODELS/](../MODELS/) pages, [ARCHITECTURE](../ARCHITECTURE.md),
[DECISIONS](../DECISIONS.md), [ENGINE_FLOW](../ENGINE_FLOW.md),
[REQUIREMENTS](../REQUIREMENTS.md), [IMPLEMENTATION_PLAN](../IMPLEMENTATION_PLAN.md)
and [PRIOR_ART](../PRIOR_ART.md); the former long-form docs (M6/Muse/Qwen4
logs, old README/requirements/plan/flow, ADR log, milestones, README round
summaries) are archived under [HISTORY/](README.md) and indexed here and in
[ROUNDS.md](ROUNDS.md). Also two small fixes found during the docs audit: `render_chat` now injects
`reasoning_effort => 0.9` only for `pre == "inkling2"` (the round-112
injection into every template broke Muse chat/serve/vision with
`Unsupported reasoning_effort: 0.9`; verified `tok --chat`), and the Qwen4
startup log no longer says "no prompt-prefix reuse yet".

## Round 114 — flow registry refresh, Qwen4 real chat template, template tests

- **`flow` / capabilities (`crates/inferdna2-engine/src/capabilities.rs`):**
  rewrote the stale Qwen4/Qwen35-MoE cards and added femto (`inkling2_loop`)
  cards + feature probe (fused `ffn_gate_up_exps`, loop 12x3=48 slots,
  shortconv 4, rel bias, prism; `residual.depth`, `mixer.loop`,
  `mixer.shortconv`, `state.loop_slots`, `prism.hadamard`, `engine.gpu`).
  Current output: Qwen4 = engine/QSA/indexer/GDN/PLE/MoE/router/cache/
  snapshots `fast`; gaps `moe.grouped` (partial, not on token path),
  `schedule.read` (generic, token-by-token prefill), `schedule.spec`
  (missing, MTP). Qwen35 dense = all fast except `schedule.spec` generic
  (added Q8_0 to the GDN card). Qwen35-MoE = grouped routed MoE `fast`
  (GrpBatch, all IQ2_S/IQ3_XXS/IQ4_XS); generic rows for the wired per-token
  fallback (`moe.fallback`) and MTP (sequential, no speedup).
  femto = CPU reference pieces `generic`, phase-2 gaps (`moe.grouped`,
  `moe.cache`, `state.snapshot` partial, `engine.gpu`); feature line shows
  `loop: 12 core layers x3 passes = 48 slots; shortconv k=4; rel_bias=true;
  prism=true`. Muse unchanged (all fast). Capabilities tests: 2 -> 4 (qwen4
  wiring, femto recipe, muse complete).
- **Qwen4 real chat template (`crates/inferdna2-tokenizer/src/lib.rs`):**
  generic `rewrite_py_map_get`: `.get('key')` -> `['key']`,
  `.get('key', default)` -> `['key'] | default(default)`. Qwen4's template
  now renders instead of falling back to built-in ChatML:
  `<|im_start|>system\nReasoning effort is set to off.<|im_end|>…` (28 tokens
  for "The capital of France is"; `--think` sets effort `high`). Validated:
  `run --prompt` → `[760,6511,314,9338,369,2972,57590,159034]`
  (`"The capital of France is **Paris**."`); serve identical prompt 1548 ->
  297 ms with `cached_tokens=28/28`, snapshot save 43.9/40.5 ms, restore
  16.4 ms; multi-turn turn-2 (53-token prompt) restore pos=35,
  `cached_tokens=35/53`, 971 ms vs fresh 2430 ms, both `"The capital of
  Germany is **Berlin**."`. Round-111 long-prefix 64/90 was not re-run with
  the real template.
- **Tokenizer context helper + tests:** `chat_template_context` injects
  `reasoning_effort => 0.9` only for `pre == "inkling2"`; +2 tests (Muse-style
  strict enum sees `xhigh`, Inkling sees `0.9`; map-get rewrite cases).
  Tokenizer tests 2 -> 4.
- Tests: engine 60 + 13 ignored, gguf 10, model 3, serve 6, tokenizer 4.
- Handoff: `tools/ref/round114_handoff.md`.

## Round 115 — long-prefix real-template reuse, oracle test path, smoke script

- **Qwen4 long-prefix with the real template (serve, ctx 4096, q8, temp 0):**
  72-token user1 (six-fact Europe paragraph + system/header), turn-1
  assistant 6 tokens `"These are all correct! Here"`; turn 2 adds
  `"The capital of Italy is"` (95-token prompt): restore pos=77,
  **`cached_tokens=77/95`**, **989 ms** vs fresh full replay **3864 ms**,
  both `"The capital of Italy is **Rome"`; snapshot 67.1 MB; restore 15.2 ms;
  saves 40.0/38.9 ms. Exercises QSA cells 0..77 + ~19 pooled blocks + raw
  ring + GDN/PLE state. Round-111 fallback equivalent was 64/90, 1060 vs
  3400 ms.
- **Ignored Qwen4 oracle tests:** `qwen4_cpu.rs` helper resolves
  `INF_QWEN4_MODEL` → `S:\qwen4\qwen4-35b-iq3\Qwen4-...-00001-of-00002.gguf`
  → old `S:\qwen4\Qwen4-...`; both ignored tests use it (not re-run; load
  34.7 GiB).
- **Cross-model smoke script:** new `tools/ref/smoke_models.py` — default
  tokenizer ids/chat counts (Qwen3 17, Qwen35 17, Muse 157, Qwen4 28
  real-template, femto 20 + effort 0.9), `flow` assertions (Qwen4 3 gaps +
  fast engine/QSA/cache/snapshot; femto loop/prism/shortconv/rel + gaps;
  Qwen35-MoE grouped fast; Qwen3/Muse gaps none); `--gen` adds raw8 ids for
  Qwen3-0.6B/Qwen35-4B/Qwen4; `--heavy` adds Qwen3-30B/Muse/femto. `--gen`
  run: 32/32 PASS; `--heavy` also PASS (raw8 Qwen3-30B/Muse/femto exact).
- Docs: qwen4/STATUS/OPERATIONS/PLAN/README/tools-ref/ROUNDS updates;
  `round115_handoff.md`. Tests unchanged (engine 60 + 13 ignored, gguf 10,
  model 3, serve 6, tokenizer 4); links 0 issues.

## Round 116 — engine-list prior-art scan (no code changes)

- **Input:** attached `list_of_llm_inference_engines.md` (104 items, AI-generated,
  veracity audit 2026-12-23); local copy `tools/ref/engine_list_source.md`.
  Subagent scan (`engine-scout`) compared all 104 items against active docs,
  HISTORY and r99/research notes: **C 8 Â· P 15 Â· N 81**; full table +
  citations in `tools/ref/engine_list_scan.md` (193 lines). No repos fetched;
  list claims unverified.
- **New leads (~25 adjacent items):** Magnitude (Vulkan MoE engine; predictive
  per-token expert prefetch, per-chip auto-tune, flexing KV); Citron (only
  Vulkan Qwen4 in list: deferred-commit drafting, `--looped`, `--langfix`);
  Qwen4 QSA-prefill cluster (PolyStrata QSA prefill, Strix FP32 strip budgets,
  Talus Prompt-Split); Qwen4 DFlash2/deferred-commit speculation alternatives
  (Aether, Talus, Radiance, BrackWhale, atomic-engine `--spec-auto`); PrismML
  `PTQ1_0`/`PQ2_0`/`dspark` llama.cpp fork + Arcan Inkling-2-Mini + Project
  Maya `maya-ik2` + bitnet TL1/TL2 for femto phase 2; llama.cpp
  `--moe-cache-fit`/shared-prefix slots/`ggml-hrx`; wave32/LDS/`--ple-io direct`
  tuning signals; KV tiering; `/slots`/`/metrics`/grammar serving; Flash-MoE
  caution.
- **Docs integrated:** `PRIOR_ART.md` Â§2 fixes (ExLlamaV3 ROCm/RDNA, Strata/
  PolyStrata stacks, Basalt Blackwell, seppia CUDA + HIP fork, Flash-MoE
  caveat), new rows for new engines, new **Â§6 engine-list scan** (10 ranked
  findings + claims re-checked + attribution/clean-room), Â§4 borrow map, Â§5
  gap note; `STATUS.md` KV wording + milestone 116 + next step 6;
  `IMPLEMENTATION_PLAN.md` new **P7** prior-art follow-ups; `qwen3.md` SealKV
  wording; `femto_oracle.md` PTQ1_0 wording; `femto.md`/`qwen4.md` prior-art
  pointers; `tools/ref/README.md`; handoff `round116_handoff.md`.
- No code/tests changed; links 0 issues.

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
- Docs: `PRIOR_ART.md` Â§6 rewritten verified; qwen4/femto/STATUS/OPERATIONS/
  PLAN P1/P2/P7; `engine_list_scan.md` banner; `femto_oracle.md`; README rounds
  1–117; tools/ref README; handoff `round117_handoff.md`; links 0 issues.

## Round 118 — multi-track prefix cache (Session snapshots across tracks)

- **Code (`crates/inferdna2-serve/src/session.rs`):** `StateSnapshot` now stores
  `tokens` (prefix `0..pos`), `kind` (End/Prefill/Boundary) and an LRU stamp.
  Replaced the single-track `prefill_snapshot`/`end_snapshot`/`boundary_snapshots`
  fields with one self-keyed `snapshots` pool (+ `snap_clock`). On each request
  `snapshot_candidates` lists matching snapshots from any retained track
  (longest prefix; ties End > Prefill > Boundary, newer first; pos==prompt.len
  requires logits; draft-attached sessions only along the live KV); restore
  keeps the pool intact and touches LRU. New prefill/end/boundary snapshots are
  deduped by `(kind, tokens)` and LRU-pruned by `INF_SNAP_CACHE_MIB` (default
  2048) and `INF_SNAP_MAX` (default 48), keeping ≥1 entry. `reset()`/
  `reset_state()` still clear the cache. Unit tests for candidate ordering
  (prefix/match/kind/draft filter, boundary-no-logits at prompt length) and LRU
  prune (entry cap, byte cap, tiny-budget keep-one): serve tests 6→8.
- **Live Qwen4 serve** (ctx 1024, q8, real template, `INF_SNAP_DEBUG=1`):
  A `"The capital of France is"` cold 28/0 1477 ms, `"The capital of France is
  **Paris**."`; B `"The capital of Italy is"` 28 prompt **16 cached** 704 ms
  (restored A's periodic pos-16 checkpoint on the shared prefix; new content
  `"**Rome** (Roma).\n\n"`); A again **28/28 298 ms** (same Paris); A turn-2
  **35/53 873 ms** (`"The capital of Germany is **Berlin**."`); B again
  **28/28 298 ms** (same Rome); B turn-2 **35/52 715 ms**. Pool: 15 entries /
  ~954 MiB after 7 requests; nothing evicted under 2 GiB. Snapshot saves ~40 ms,
  restores ~15 ms (unchanged).
- **Docs:** qwen4 (multi-track behavior, env, live numbers, limits), STATUS
  (milestone 118, reuse row, performance, next steps), OPERATIONS (env + timings),
  PLAN P3/P7 #4 done, README rounds 1–118, tools/ref README, handoff
  `round118_handoff.md`. Tests: engine 60+13 ignored, gguf 10, model 3, serve 8,
  tokenizer 4; links 0.

## Round 119 — `/slots` + `/metrics` diagnostics

- **Code (`crates/inferdna2-serve/src/{session,server}.rs`):**
  `Session::snapshot_slots()` (pos/tokens/bytes/kind/last_used sorted by pos) +
  `Session::snapshot_pool_limits()`; server `Shared` gains
  `Arc<Mutex<ServerState>>` holding counters (requests/errors/prompt/cached/
  generated/queue depth, last prompt/cached/prefill/decode, last error) and the
  last `Session` snapshot view. Worker updates it after every job (including
  errors); `submit()` increments queue depth before enqueue and decrements on
  send failure; worker decrements on dequeue. New GET routes: **`/slots`** (JSON
  list + pool limits + cached_prefix_tokens + counters) and **`/metrics`**
  (Prometheus text, 17 metrics with HELP/TYPE; `send_text` helper); 404 hint
  lists them. Handlers never touch the generation queue (read last published
  state). New unit test `diagnostics_views_report_slots_and_metrics` parses
  every metric line; serve tests 8→9.
- **Live Qwen4 serve** (ctx 1024, A/B/A, `INF_SNAP_DEBUG=1`): `/slots` → 7
  entries / 465,725,128 B, budget 2048 MiB / 48, cached_prefix 35, requests 3,
  generated 24, queue 0, errors 0, slots at pos 16/26×2/28×2/35×2 (boundary/
  prefill/end); `/metrics` → 84 prompt tokens, 44 cached, 24 generated, last
  cached 28, last decode 190.752 ms, snapshot entries 7, budget 2,147,483,648.
  Content-type `application/json` / `text/plain; version=0.0.4`.
- **Docs:** OPERATIONS endpoint reference (`/slots`, `/metrics` fields + last-
  published-state semantics), README/ARCHITECTURE endpoint lists, qwen4 page
  (introspection + live values, source map), STATUS milestone 119 + row + next
  steps, PLAN P3/P7 #4/#6, PRIOR_ART Â§6 item 8 done note, tools/ref README,
  handoff `round119_handoff.md`. Tests: engine 60+13 ignored, gguf 10, model 3,
  serve 9, tokenizer 4; links 0.

## Round 120 — persisted snapshots (`INF_SNAP_DIR`)

- **Code (`crates/inferdna2-serve/src/session.rs`):** `StateSnapshot.file`;
  `INF_SNAP_DIR` env (created if missing); prefill/end snapshots written to
  `<dir>/snap-<fnv>.bin` on store, boundary checkpoints RAM-only. File format:
  `INFSNP01` magic, canonical model key, arch, ctx, kind, pos, tokens, f32
  logits, state bytes; `load_persisted_snapshots` at Session open validates
  model/arch/ctx (incompatible files skipped, not deleted; newest mtime wins
  duplicates), applies LRU caps and deletes files of evicted entries;
  `reset()`/`reset_state()` clear memory only; LRU eviction deletes files.
  Tests: file round-trip + wrong model/arch/ctx/magic/truncation rejection +
  content-keyed filenames → serve tests 9→10.
- **Live two-process Qwen4 test** (ctx 1024, q8, real template, `INF_SNAP_DEBUG=1`):
  run 1 A `"The capital of France is"` → 28/0 Paris; B `"The capital of Italy
  is"` → 16/28 Rome; persisted **4 files / 270,296,292 B** (A+B prefill+end).
  Fresh process loaded 4 snapshots (266,322,168 B); A repeat restored pos=28
  **28/28 cached**, same Paris; B repeat **28/28 cached**, same Rome; A turn-2
  **35/53 cached** (`"The capital of Germany is **Berlin**."`); `/slots` after:
  8 entries / 533,748,040 B; restores ~16 ms; prefill/end saves ~37–47 ms.
- **Docs:** qwen4 (persistence format/results/limits), STATUS milestone 120 +
  row/next steps, OPERATIONS env + reuse notes, PLAN P3/P7, PRIOR_ART Â§6,
  README rounds 1–120, tools/ref README, handoff `round120_handoff.md`. Tests:
  engine 60+13 ignored, gguf 10, model 3, serve 10, tokenizer 4; links 0.

## Round 121 — non-streaming `logprobs`/`top_logprobs`

- **Code (`session.rs`, `server.rs`, CLI GenParams literals):** `GenParams`
  gains `logprobs: bool` + `top_logprobs: usize`; `GenResult` gains
  `Vec<TokenLogprob>` (token, chosen logprob, top alternatives). Helper
  `log_softmax_topk` computes raw-logit log-softmax + top-N; baseline loop
  records one entry per emitted token (including stop-string-trimmed tokens,
  excluding EOS/stop tokens that don't enter `tokens`). Speculative decoding +
  logprobs rejected (`--spec off`); `stream: true` + logprobs → 400. Chat
  response `choices[].logprobs.content`; completions
  `tokens`/`token_logprobs`/`top_logprobs` maps. `build_params` parses chat
  bool/`top_logprobs` and completions numeric `logprobs`.
- **Live Qwen4 test** (ctx 1024, greedy): chat 4 tokens `The`/` capital`/` of`/
  ` France` with logprobs −0.07411/−6.4e-5/−2.1e-4/−1.2e-3 and 3 alternatives
  each (chosen = top-1); `logprobs: true` without `top_logprobs` → empty top
  list; completions 4 tokens ` Paris`/`.`/` The`/` capital`, logprobs
  −1.098/−0.496/−1.610/−0.236, 2 alternatives per token; `stream: true` +
  logprobs → 400; temp 0.7 seed 7 request returned logprobs as well.
- **Tests:** `log_softmax_topk_orders_and_normalizes` (ordering, logprob =
  logit − lse, probabilities sum 1, top_n=0/overflow). Serve tests 10→11.
- **Docs:** OPERATIONS (request/response semantics, raw-logit caveat,
  non-stream/spec limits), README, ARCHITECTURE, qwen4, STATUS milestone/row/
  next steps, PLAN P3, tools/ref README, handoff `round121_handoff.md`.
  Tests: engine 60+13 ignored, gguf 10, model 3, serve 11, tokenizer 4;
  links 0.

## Round 122 — split-K QSA attention (q8 default)

- **Code:** new shaders `qsa_attend_split.comp` (one WG per query head × split;
  partial `(bmax, sum, V[256])` records, q8 history) and `qsa_attend_merge.comp`
  (combine partials + output gate). Registered in `inferdna2-kernels`; Qwen4Gpu
  allocates a 16×8×258-float scratch buffer + descriptor sets in `prepare_qsa`;
  `record_qsa_attn` uses the split path when q8 && not GQA && `n_sel >= 64`
  (env `INF_QWEN4_QSA_SPLIT=0` disables; `INF_QWEN4_QSA_SPLITS=2..8`, default 4).
  f16 and GQA paths unchanged. `qsa_gpu_bench` extended to validate split vs
  16-WG at dense 50/200/1000/2040 and time split=2/4/8.
- **Bench (per QSA layer incl. prep+select+attend+readback):** pos 1000
  1226.8→505.4 µs (split=4), pos 2040 2402.8→889.5 µs (split=2 762.6/1373.4,
  split=8 537.2/880.9); maxdiff vs 16-WG 1.6–3.0e-7; bench passes.
- **Production A/B (same window):** 2058-token prefill **56.94→52.56 s**
  (−4.38 s, −7.7 %); decode at 2058 **36.7→32.7 ms/step** (−10.9 %); 512-token
  prefill 13.46→13.16 s (−2.3 %); outputs identical (512 8-gen `" Paris. The
  capital of France is Paris"`, 2058 2-gen `" The capital"`). Default on;
  threshold 64; q8 only (f16 path unaffected).
- **Docs:** qwen4 (perf table/split bullet/env/limits/source map), STATUS
  milestone/row/perf/next steps, OPERATIONS env, PLAN P2/P7, PRIOR_ART Â§6,
  README rounds 1–122, tools/ref README, handoff `round122_handoff.md`.
  Tests: engine 60+13 ignored, gguf 10, model 3, serve 11, tokenizer 4; links 0.

## Round 123 — constrained JSON-object decoding (`response_format: json_object`)

- **New module `crates/inferdna2-serve/src/json_grammar.rs`:** byte-level FSM
  for JSON **objects** (root `{}` only; nested objects/arrays, strings with
  `\" \\ \/ \b \f \n \r \t \uXXXX`, number grammar
  `-?(0|[1-9]\d*)(\.\d+)?([eE][+-]?\d+)?`, `true`/`false`/`null`,
  whitespace); every token must keep the text a valid prefix; `is_complete()`
  only after root `}`. `JsonConstraint` caches allowed token ids per distinct
  state, scans raw token bytes, skips specials, adds EOS/EOT only when
  complete. `Tokenizer::token_bytes(id)` added (inverse byte encoder; literal
  bytes for control/user-defined; BPE only, `is_spm()` rejects).
- **Session:** `GenParams.json_object`; `json_token_bytes` cached per Session;
  baseline loop masks non-allowed logits to `-inf` before `sampler.sample`,
  restricts EOS/EOT to complete root, validates emitted token via `push_token`;
  rejects spec + json, json + logprobs, json + stop strings/token ids /
  `stop_on_eos=false`; works with streaming (SSE deltas assemble valid JSON).
- **Server:** `parse_response_format` (absent/`text` = off; `json_object`; any
  other/`json_schema` → 400); `build_params` carries flag; chat + completions
  validate json+logprobs / json+stop → 400.
- **Live Qwen3-0.6B Q4** (0.13–0.35 s/request): person keys; capital; nested
  tags array; `count/ratio/ok/nothing` types; Japanese `ã“ã‚“ã«ã¡ã¯`; streaming
  `{"answer": "4", "confidence": 0.95}`; json_schema/yaml/json+logprobs/
  json+stop all 400; plain chat unchanged; completions JSON valid. Qwen4 GPU
  live run at test time hit `vkAllocateMemory` failures (host fallback
  0.7 tok/s); first CPU-fallback request still produced valid
  `{"capital": "Paris", "country": "France"}` (72 s) — 248k vocab covered by
  unit tests + Qwen3 live, not a healthy Qwen4 GPU run.
- **Tests:** 4 grammar unit tests (`accepts_valid_json_objects`,
  `rejects_invalid_and_incomplete`, `prefixes_are_extendable`,
  `string_escape_state_machine`); serve **11 → 15**; overall engine 60+13
  ignored, gguf 10, model 3, tokenizer 4.
- **Docs:** OPERATIONS (request/response semantics, rejects, limits, live
  evidence, not-implemented list), README, ARCHITECTURE, qwen4, STATUS
  milestone/row/next steps, PLAN P3, PRIOR_ART Â§6, tools/ref README, handoff
  `round123_handoff.md`; links 0.

## Round 124 — tiled scorer + radix top-k `qsa_select`

- **Problem:** old `qsa_select` ranked pools with an O(n_poolÂ²) shared-memory
  loop in one WG and scored all pools in that same WG; at 4k–32k contexts
  selection dominates sparse prompt/decode.
- **New shaders:** `qsa_select_score.comp` (grid over pools, one thread/pool,
  reuses the pool row across 4 indexer heads, writes order-preserving u32 f32
  keys) and `qsa_select_topk.comp` (4-pass 8-bit MSD radix select of top 512
  pools over keys; ties by lower pool index; emits cells then tail sentinels).
  Kernels registered as `qsa_select_score`/`qsa_select_topk`; `Qwen4Gpu`
  allocates an 8192-u32 keys buffer + score/topk descriptor sets; sparse
  selection uses them when `n_pool >= 512` (`INF_QWEN4_QSA_RADIX=0` disables);
  dense fill + fallback stay `qsa_select`. Selected pool order is now ascending
  index (same set; attention order-insensitive; tiny f32 sum-order difference
  expected).
- **Ignored bench `qsa_select_bench`:** compares both kernels against CPU
  ranking on random scores at `n_pool` 513/525/1024/2048/4096/8192 and the
  all-equal tie case (pools 0..511); all sets equal. Per-call µs old→new:
  350.7→232.6 / 418.8→232.4 / 643.1→333.4 / 1582.6→623.1 / 4894.1→787.0 /
  15281.7→3323.1 (bench pool/keys host-visible — conservative; production
  pool device-local). 1.5–1.9× at 2k–4k pools, 2.5× at 8k ctx, 6.2× at 16k
  ctx, 4.6× at 32k pools.
- **Validation caveat:** Qwen4 `vkAllocateMemory` failed for the whole round
  on the dev box (host CPU fallback 0.7 tok/s) for both `serve` (JSON retest)
  and `run` (2058 prompt); production end-to-end A/B at 4k+ was therefore not
  run. Kernel output is CPU-validated and `qsa_gpu_bench` remains green; the
  2058 prompt is unaffected except the last ~7 sparse tokens. Retry when VRAM
  is free.
- **Tests:** engine 60 passed + **14 ignored** (new `qsa_select_bench`), gguf
  10, model 3, serve 15, tokenizer 4. Docs: qwen4/STATUS/OPERATIONS/PLAN
  P2/P7/PRIOR_ART Â§6/README/ROUNDS/handoff; links 0.

## Round 125 — radix-select end-to-end validation + Qwen4 JSON retest

- **Context:** round 124 could not run Qwen4 end-to-end because
  `vkAllocateMemory` failed; round 123's Qwen4 JSON live test hit the same.
  GPU allocations recovered during this round (transient failures still
  occurred on individual attempts: `state alloc failed` → host QSA, or CPU
  fallback; those attempts were detected/aborted and discarded; final runs are
  full `GPU dense+MoE+head` + `QSA GPU attention`).
- **2058-token prompt, ctx 4096, greedy 2-gen:** radix off prefill 52,766.3 ms,
  decode 32.7 ms/step; radix on **52,558.1 ms** (−208 ms, −0.4 %), decode
  32.3 ms; both output `" The capital"`. Only the last ~7 sparse tokens take
  the new select path.
- **4096-token prompt, ctx 8192, greedy 2-gen:** radix off prefill 113,675.3 ms,
  decode 34.8 ms/step; radix on **110,364.3 ms** (−3.31 s, **−2.9 %**), decode
  **31.3 ms/step** (**−10.1 %**); both output `" is Paris"`. Full GPU QSA state
  (`ctx=8192, 100 MiB`) in both final runs.
- **Qwen4 JSON retest (full GPU, 248k vocab, ctx 1024):** `capital` 2.19 s
  `{"capital": "Paris", "country": "France"}`; `unicode` 1.80 s
  `{"city": "æ±äº¬", "country": "æ—¥æœ¬", "greeting": "ã“ã‚“ã«ã¡ã¯"}`; `nested` 3.94 s
  `{"items": [{"name": "Widget", "price": 9.99}, ...]}`; all valid, finish stop.
  Closes the round-123 caveat in docs.
- **Tests:** unchanged/green — engine 60 passed + 14 ignored, gguf 10, model 3,
  serve 15, tokenizer 4. Docs: qwen4/STATUS/OPERATIONS/PLAN P2/P7/PRIOR_ART Â§6/
  README/ROUNDS/tools README/handoff + round-124 addendum; links 0.

## Round 126 — four-lane sprint (long context / Qwen4 / serving / P7)

- **L1 long-context radix:** 8000-token prompt (ctx 8192, repeated 8-id fixture,
  greedy, 2-gen) radix on, full GPU QSA: **prefill 299.2 s (26.7 tok/s), decode
  32.9 ms/step**, output `" The capital"`. 4096→8000 scaling 110→299 s implies
  ~15 min (16k) / ~45–50 min (32k) per run, so 16k/32k e2e were **not** run;
  32k selection remains ~3.3 ms/layer bench. 2058/4096 results from r125 stand.
- **L2 Qwen4 attention + assessment:** `qsa_attend_rows.comp` +
  `qsa_attend_rows_merge.comp`: grid [2 KV groups, splits], WG256 = 8 wave32
  subgroups (one per query head of the GQA group), stages split's q8 K/V rows in
  32-cell chunks (18 KB LDS), online softmax in registers, same partial layout;
  default **off** (`INF_QWEN4_QSA_ROWS=1`, splits auto 8/<1500 / 12/≥1500 or
  `INF_QWEN4_QSA_ROWS_SPLITS=2..32`, `n_sel>=256`, q8). Validated vs 16-WG/split4
  at pos 1000/2040/2100 (maxdiff ≤5.2e-7/≤1.8e-7). Attention-dispatch-only bench
  with device-local K/V (incl. ~62 Âµs submit/fence): pos 1000 16-WG 298.8 /
  split4 163.8 / rows s8 **146.6 Âµs**; pos 2040 525.8 / 253.1 / rows s12
  **198.1 µs** (1.28× split4, 2.65× 16-WG); pos 2100 sparse 531.9 / 262.4 /
  rows s14 **201.4 µs** (1.30×/2.64×); kernel-work est. ~136 vs ~191 µs at
  2040. 2058-prompt same-window e2e A/B (rows off→on, radix on): prefill
  **52,134.3→50,905.1 ms** (−1.23 s, −2.4 %), decode **30.1→29.4 ms**, both
  `" The capital"` (single pair; default stays off pending 4096 A/B).
  `qwen4_batch_mtp_assessment.md`: prefill still GEMV/token; all dense
  types have `gemm_*` except BF16 (~68 MiB); GDN kernels already accept count=m;
  main gap grouped IQ MoE for Qwen4's expert types; B=16 natural; target 2058
  **12–20 s** (20–30 s conservative), 2–3 weeks. MTP `blk.40` = **30 tensors /
  464.24 MiB** (Q4_K routed experts 432 MiB; `nextn_predict_layers=1`, loader
  excludes it); draft ~3.5–5 ms/k=3 11–15 ms → expected **1.05–1.35× (realistic
  1.1–1.3×)**; needs batched verify + 41st-layer engine/acceptance. DFlash2
  **fits memory** (~0.8–0.9 GiB with rollback vs ~1.37 GiB headroom) — MTP
  first, DFlash2 conditional (0.8 GB external, 5-layer Q8 drafter; acceptance
  unmeasured). Recommendation: batched B=16 → verify/rollback → MTP → DFlash2.
- **L3 serving:** OpenAI `tools` / `tool_choice` pass-through + tool message
  history rendering + non-streaming tool-call parsing: Qwen3 JSON
  `<tool_call>{"name":…,"arguments":{…}}</tool_call>` and Qwen4/Qwen3.5 XML
  `<tool_call><function=…><parameter=…>…</parameter></function></tool_call>`
  both parsed to `message.tool_calls` + `content:null` + `finish_reason:
  "tool_calls"`; malformed/extra text falls back to plain content.
  Live Qwen3-0.6B Q4: weather → `get_weather` Paris tool_call; tool-result
  follow-up → `"The weather in Paris is cloudy with a temperature of 15°C."`;
  `tool_choice:none` plain; no-tools unchanged; stream+tools and
  json_object+tools 400; invalid tool defs/choices 400; logprobs+tools 200.
  Limits: no streaming tool deltas, `required`/named choice not enforced,
  emitted names not validated, no `json_schema`. JSON grammar fuzz: 9 new
  tests, exhaustive length ≤5 structural (2.61M), value fragments (1.43M),
  131k unicode escapes, random 40k, 300 generated objects prefix/chunking,
  3.6k mutations, 5k random streams — **no FSM bug**; three documented
  value-layer gaps (raw non-UTF-8 strings, unpaired `\uXXXX`, f64 overflow).
- **L4 P7:** Magnitude prefetch offline replay: `INF_MOE_ROUTE_TRACE=<path>`
  JSONL (experts/hit/resident per token×layer; default off, trace-off vs on
  byte-identical ids/text/hits); Qwen3-30B trace 52 tokens ×48 layers (29
  prefill+23 decode), 19,968 decisions, 86.5% hit, 42.35 misses/tok decode,
  75.9 MiB/tok; replay with resident filtering + LOO quantile calibration:
  cross-layer top-8 useful precision 41.0% (5.6% of misses, 2.39 correct +
  3.43 wrong/tok), temporal 66.7% but 0.39 pred/tok (all at first decode token),
  hot 15.5%; default gate (p*≥0.5) realized **−0.15 ms/tok** (oracle all-miss
  upper bound 11.18 ms/tok); half/zero-contention sensitivity +0.20/+0.65
  ms/tok → **TUNE / do not wire yet**; need longer traces + better
  non-resident predictors/cache tuning. Femto phase-2 slice: `ptq1_0_gemv.comp`
  (type-143 block 28 B, map/scale, `w_word_off` expert slices), `fwht32.comp`,
  `fwht_block.comp`, `femto_gpu.rs`; real femto weights: GPU fold+GEMV max_abs
  3.099e-6/rel 1.534e-6 vs CPU, FWHT bit-exact; bench ptq1_0 batched gate_up
  0.0262–0.0266 ms (44–45 GB/s), down 0.0246 ms, chained fold→GEMV 0.0335/
  0.0264 ms/expert, FWHT 0.24–0.28 µs batched; engine wiring/cache/other ops
  remain.
- **Tests:** `cargo test --release --workspace` green: engine **61 passed + 19
  ignored**, gguf 10, kernels 0, model 3, **serve 30**, **tokenizer 7**, total
  **111 passed / 19 ignored**; release rebuilt. Docs: qwen4/femto/qwen3/
  OPERATIONS/ARCHITECTURE/PLAN/PRIOR_ART/STATUS/README/ROUNDS/tools README/
  handoff + reports `qwen4_batch_mtp_assessment.md`, `prefetch_replay.{py,md}`;
  links 0.

## Round 127 — serving polish (streaming tool deltas + logit_bias); Qwen4 validation blocked

- **Streaming tools (`stream:true` + active `tools`)**: no longer 400. Because
  `<tool_call>` markup is parseable only at completion, tool-active streams
  buffer the generation, then emit SSE: role chunk `delta:{"role":"assistant",
  "content":null}`, one `delta.tool_calls` chunk per call (`index`, `id`, `type`,
  `function:{name,arguments}`), finish chunk `finish_reason:"tool_calls"` + usage,
  `[DONE]`; plain content is emitted as one content delta + original finish
  reason; errors while buffering use the SSE error event + `[DONE]`; raw
  markup never reaches the wire. `tool_choice:"none"` takes the normal
  per-token streaming path; `json_object`+tools still 400; no-tools stream
  unchanged. Live Qwen3-0.6B Q4: weather stream gave `get_weather`
  `{"city":"Paris"}` + finish `tool_calls` (19 gen tok); plain-with-tools
  content equals non-stream; no-tools stream 30 real token deltas.
- **`logit_bias`**: chat/completions accept object mapping token-id strings to
  biases `-100..100`; entries added to raw logits before logprobs / JSON-mask /
  sampling (`apply_logit_bias`); unknown ids ignored; invalid key/type/range
  400; works with streaming, `json_object`, `tools`, non-stream `logprobs`;
  rejected with speculative decoding (500, `--spec off`). Live Qwen3-0.6B Q4:
  baseline `"The capital of France is **Paris**"`; ban `"Paris"` (59604) and
  `" Paris"` (12095) -> `"The capital of France is **Borde"`; boost 59604 +100
  -> `"ParisParisParisParisParisParisParisParis"`; completions baseline
  `" Paris. The capital of France is also"`, ban -> `"...? A) Rome B) Rome"`;
  stream+ban and logprobs+ban consistent (`logprobs` count 8); 5 bad shapes 400.
- **Tests:** `cargo test --release --workspace` green: engine **61 passed + 19
  ignored**, gguf 10, model 3, **serve 37** (30+5 streaming +2 logit_bias),
  tokenizer 7; **118 passed / 19 ignored**; release rebuilt. Logs
  `tools/ref/r127_tests.txt`, `r127_build.txt`.
- **Prefetch longer-trace salvage:** the held-out script rewrite stayed
  unverified and was reverted (patch under `scan_work/`); the 64-slot cache
  failed alloc under VRAM pressure and auto-shrank to 52/51 slots/layer. Three
  **160-decode-token** traces (sky/Python/train prompts) were replayed with
  the verified r126 script: xlayer_all/N8 gate at full contention admits
  2.25–2.56 / 1.73–1.94 / 3.08–3.34 per tok at 61.9–63.0 / 61.6–62.0 /
  55.6–56.0% precision → **+0.146–0.179 / +0.109–0.129 / +0.094–0.118 ms/tok**
  (0.23–0.38% of step; half-contention +0.23–0.40; zero +0.76–1.29); raw
  xlayer_all/N8 useful precision 42.1/36.0/35.5%. Sign flip vs r126 −0.15
  ms/tok, but correct/tok 1.1–1.9 (<2) and realized <+0.5 ms/tok, reduced
  cache + LOO only → **TUNE still, do not wire** (`prefetch_replay.md` §11).
- **Blocked / not done:** Qwen4 rows 4096/8k A/B and 16k/32k e2e could not run:
  Qwen4 GPU init failed `vkAllocateMemory` even at `--ctx 512` (desktop/game
  held VRAM); row kernel stays default off, 16k/32k pending. No
  prefetch/rows production code changes this round (prefetch script reverted).
- **Files:** `crates/inferdna2-serve/src/server.rs` (buffered tool SSE +
  `logit_bias` parse/build; +5 tests from streaming tools, +1 test),\n  `crates/inferdna2-serve/src/session.rs` (`GenParams.logit_bias`,
  `apply_logit_bias`, spec rejection, +1 test); docs README/STATUS/OPERATIONS/
  ARCHITECTURE/PLAN/qwen3/qwen4/ROUNDS/tools README + `round127_handoff.md`.

## Round 128 — row-oriented QSA default on + quiet 4k/8k/16k/32k e2e

- **Quiet-window A/B (rows off → on; radix on; full GPU QSA; identical outputs):**
  - 2058 (r126): prefill 52,134.3 → 50,905.1 ms (−2.4 %), decode 30.1 → 29.4 ms
    (−2.3 %), `" The capital"`.
  - 4096 (ctx 8192): prefill **109,150.0 → 104,811.6 ms** (−4,338 ms, −4.0 %),
    decode **31.4 → 30.2 ms**, `" is Paris"`.
  - 8000 (ctx 8192): off **224,055.5 / 223,951.6 / 224,306.0 ms** (decode
    33.2/34.0/33.0; 0.16 % spread) → on **213,265.6 ms** (37.5 tok/s), decode
    **32.2 ms**, `" The capital"`; −10.84 s prefill (−4.8 %). A first on sample
    (251,941.8 ms) was under external host load; rerun quiet gave 213.3 s (r126
    quiet mismatch: 299.2 s was under external load).
- **Default change:** `qsa_rows_on()` default true (`qwen4_gpu.rs` comment
  updated); `INF_QWEN4_QSA_ROWS=0` disables; `=1` still enables;
  `INF_QWEN4_QSA_ROWS_SPLITS=2..32` unchanged. Rows still q8 only,
  `n_sel>=256`; GQA/f16 paths unchanged.
- **Long prompts (rows default on + radix on):**
  - 16000 tokens, ctx 16384 (`QSA GPU attention: ctx=16384, 200 MiB state`):
    prefill **451,849.3 ms** (35.4 tok/s; 2.12× the 8k 213.3 s), decode
    **34.5 ms/step**, output `" The capital"`.
  - 32000 tokens, ctx 32768 (`ctx=32768, 400 MiB state`, full GPU): prefill
    **1,026,489.2 ms = 1026.5 s** (31.9 tok/s), decode **41.2 ms/step**, wall
    1038.2 s; output `" is Paris"` (8k/16k output `" The capital"`; the longer
    repeated-fixture context changes the 2-token greedy result).
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 19 ignored**, gguf 10, model 3, serve 37, tokenizer 7 (**118 passed
  / 19 ignored**); release rebuilt. Logs `tools/ref/r128_tests.txt`,
  `r128_build.txt`, runs `tools/ref/scan_work/r128_*`.
- **Docs/files:** `crates/inferdna2-engine/src/qwen4_gpu.rs` (rows default on +
  comments only); README/STATUS/OPERATIONS/PRIOR_ART/PLAN/qwen4/ROUNDS/tools
  README + `round128_handoff.md`. No prefetch/code changes beyond rows default.

## Round 129 — batch primitive, json_schema subset, Qwen4 live tools, prefetch held-out

- **Batched Qwen4 prefill — primitive only, e2e not wired:** `qwen4_gpu.rs`
  gained `batch_gemm` + shape-aware `batch_project` (`BatchGemm` for Q4_K/IQ/
  mHC-up/shared; Q5_K forced n32; `PackedGemv` for mHC-down `[8192→260]`/BF16/
  F32) with 16-row host-visible scratch (1.31 MiB); ignored
  `batch_gemm_bench`. Real-weight correctness vs per-row GEMV: max_abs ≤1.31e-5,
  rel ≤3.75e-6. Fair m=16 dense cases (16 packed GEMVs in 2 submits vs hybrid
  in one): **9.40 → 6.92 ms (1.36×; pure batch GEMM 10.15 ms 0.93×)**; qkv
  2.19×, wq 2.10×, wo 1.50× (n32), mHC-up 1.50×, ssm_out ~1.0×. **No
  `INF_QWEN4_BATCH` path**: layer-major wiring blocked by per-token
  `record_moe_gpu` fixed buffers/host syncs (~480/chunk), per-row QSA
  (~160 syncs/chunk), unbatched mHC/PLE; dense-only ~2.3 ms/tok (~9 %) would be
  eaten by syncs. Report `tools/ref/qwen4_batch_prefill_r129.md`.
- **`json_schema` subset constrained decoding (`json-schema`):** order-preserving
  schema compiler + NFA in `json_grammar.rs` (object `properties` in declaration
  order, `required`, boolean `additionalProperties`; nested objects/arrays with
  single `items` + `minItems`/`maxItems`; string/number/integer/boolean/null;
  scalar `enum`; `required` absent = all required; canonical keys/enums; no
  trailing whitespace in schema mode). 400 unsupported keywords/wrappers and
  tools/logprobs/stop combos; greedy `--spec` 500 `--spec off`; non-greedy spec
  works. Tests: `json_grammar` 26 (8 new), serve 54; live Qwen3-0.6B:
  `{"capital": "Paris", "country": "France", "population": 67000000}`, nested
  array+enum+optional object, enum number, optional skip, completions + stream
  finish stop, 20 bad-schema 400s, `json_object`/text regressions.
- **Qwen4 tools live + prose around `<tool_call>`:** parser keeps non-whitespace
  prose around tool blocks as `content` (pure markup null; malformed falls back;
  buffered stream emits prose content delta then tool deltas). Live Qwen4-35B:
  content `"I'll check the weather in Paris for you right away."` + tool_calls
  `get_weather` `{"city":"Paris"}` finish `tool_calls` (192 prompt/37 gen);
  tool-result follow-up `"The weather in Paris is currently 15°C with cloudy
  conditions."` (192/53 cached); stream 4 events; no-tools `"The capital of
  France is **Paris**."`. +3 server tests; Qwen3 tool regressions pass.
- **Prefetch held-out replay (`prefetch-r129`):** production 64-slot alloc still
  failed (65/64/63; WDDM 5.4–6.0 GiB), so five 160-decode traces at 52/51
  slots/layer (r127 p1–p3 + new p4b civics, p5b palindrome). Script rewritten
  with within-trace train/test + LOPO (self-test passes). Held-out: xlayer_all/
  N8 within-trace admits 5.43/tok at 41.7% precision (2.27 correct/tok) →
  **−0.245 ms/tok** (p1 +0.11, p2 −0.94, p3 −0.21, p4b −0.07, p5b −0.12); LOPO
  admits 0 (cross-prompt useful precision 16.3%). Token/bigram are the only
  positive lead (pooled +0.19/+0.14 ms/tok; p4b bigram +0.50) but LOPO 0 and
  eviction turns them negative (token −0.18, bigram −0.21). **TUNE / do not
  wire**; r127 +0.09–0.18 was LOO-calibration optimism. Report
  `prefetch_replay.md` §12.
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 20 ignored**, gguf 10, model 3, **serve 54**, tokenizer 7 (**135
  passed / 20 ignored**); release rebuilt. Logs `tools/ref/r129_tests.txt`,
  `r129_build.txt`; live logs under `scan_work/r129_*`.
- **Docs/files:** qwen4_gpu.rs/qwen4_cpu.rs (batch primitive), json_grammar.rs/
  server.rs/session.rs (schema + prose), prefetch_replay.{py,md}; README,
  STATUS, OPERATIONS, ARCHITECTURE, qwen3, qwen4, PLAN, PRIOR_ART, ROUNDS,
  tools README, `tools/ref/qwen4_batch_prefill_r129.md`,
  `round129_handoff.md`.

## Round 130 — Qwen4 batched prefill e2e, cache tuning, `n` choices, femto GPU forward

- **Qwen4 batched prefill e2e (`INF_QWEN4_BATCH=1`, default off):** layer-major
  B=16 path in `qwen4_cpu/gpu`; GDN `attn_qkv_gate` + `ssm_out` batched over
  rows (`record_batch_proj`), per-row mHC/beta/conv/delta/router/routed-MoE/
  combine inside one ring command buffer per layer; QSA layers + PLE per row;
  snapshots clamp chunks to boundaries; final row mirrors token path. Greedy
  A/B (identical outputs): 32 ids 1,127.7→1,062.7 ms (−5.8 %); **2058
  50,600.1→46,631.7 ms (−7.8 %; wall 62.15→58.02 s)**; **4096 ctx8192
  103,975.5→96,628.3 ms (−7.1 %; wall 116.03→108.03 s)**; decode unchanged.
  Batched mHC correct but +15.7 % (32 KB row copies/barriers, 5-WG down GEMM)
  → reverted. Remaining: mHC, QSA 5+wo, router, shared expert, `beta_alpha`
  per row; routed MoE/QSA attention per row; PLE host syncs. Report
  `tools/ref/qwen4_batch_e2e_r130.md`.
- **Qwen3-30B cache tuning:** `--expert-cache-mib 6144` (69–70 slots/layer vs
  65) → 24-gen 36.20→34.75 ms/step (40.87→36.00 misses/tok), 128-gen
  31.30→30.4 ms/step (18.90→14.64), identical greedy ids on all recommended
  runs; upload 5245→4112 MB. Protect/preload/prefill-scoring changes no gain;
  `INF_MOE_CACHE_FIT=1` opt-in auto-fit (default off; load cost/VRAM pressure);
  6144 load ~+0.4–0.9 s so one-shot wall can be slower while sustained decode
  wins; 5/43 non-recommended 128-gen runs flipped a near-tie id. Code only
  `moe.rs` (+29/−4); report `tools/ref/qwen3_cache_tune_r130.md`.
- **OpenAI `n` choices (`server.rs`):** chat/completions non-streaming `n`
  1..=8; choices 0..n-1 with own message/text/logprobs/finish; sequential from
  same prompt; temp>0 seeds `seed+i`; prompt counted once, completion summed;
  `stream:true`+`n>1` 400; invalid n 400; n=1 unchanged. Live Qwen3-0.6B
  (chat n=2, logprobs, completions n=2, errors); serve 55 tests.
- **femto GPU forward prototype (`FemtoGpuForward`):** full token forward on
  gfx1032 (embedding+inverse FWHT → prelude → loop core ×3 incl. attention/
  shortconv/depth mix/router → MoE 8 experts PTQ1_0+SiTU+FWHT → head Q3_K+
  softcap); 48 slot visits on GPU, K/V+shortconv state device-resident, only
  16-word router readback, expert slices streamed from mmap. Matches CPU
  logits worst max_abs 4.86e-5 / r=1.0, argmax equal every step, greedy
  `[152717,13,68014]`, reset bit-exact; **CPU 1442 vs GPU 287 ms/tok (5.0×)**;
  expert-slice upload 4.5–6.5 ms/layer dominant. 12 new shaders; 7 ignored
  femto tests pass; **not wired** to Runner/serve/snapshots; K/V fixed at open
  (25 MB@ctx64), full-attn pos+1≤4096; no "Hello" 16/16 run yet.
- **Tests/build:** `cargo test --release --workspace` green — engine **61
  passed + 23 ignored**, gguf 10, model 3, **serve 55**, tokenizer 7 (**136
  passed / 23 ignored**); release rebuilt. Logs `scan_work/r130_tests.log`,
  `r130_build.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3, qwen4, femto,
  STATUS, PLAN, PRIOR_ART, ROUNDS, tools README, `round130_handoff.md`,
  `qwen4_batch_e2e_r130.md`, `qwen3_cache_tune_r130.md`.

## Round 131 — incremental tool streaming, token history, femto GPU engine, Muse GPU verify, Qwen4 batch experiments

- **Incremental tool-call streaming (`serve-tools`, `server.rs` only):**
  replaced buffered `handle_chat_tool_stream`/`chat_buffered_stream_chunks`
  with `ToolStreamParser` (Start/Think/ThinkAfter/Prose/Block/RawFallback) +
  incremental JSON scanners/fragment splitter; prose outside `<tool_call>`
  streams as `delta.content` as generated; Qwen3 JSON start chunk when `"name"`
  parses, canonical argument fragments (sorted keys/compact, concat ==
  non-stream `arguments_string()`) at argument/top-level close; Qwen4 XML each
  call at `</tool_call>` close; lazy role chunk, finish `tool_calls` iff any
  call, usage + `[DONE]`; malformed raw fallback (malformed-after-name keeps
  start + raw span); `n>1` stream 400; no-tools/`tool_choice:none` unchanged.
  Live: Qwen3 name +179 ms/args +244/finish +258 (name 79 ms, args 14 ms
  before finish; old first delta == finish); Qwen4 first content 1.25 s before
  finish, call 70 ms before (run2); streamed content+args == non-stream both;
  2-call prompts both calls in order. 13 new `tool_stream_*` tests replace 7
  buffered; serve 65 tests. Report `tools_stream_r131.md`.
- **Assistant token-id history (`serve-history` + lead wiring):**
  `Tokenizer::encode_with_overrides` (left-to-right sentinel scan; longer/earlier
  tie-break; GPT-2 single-BOS + text-derived double-BOS dedupe; SPM
  `prepend_space` state across segments; empty ids delete; 4 new tests,
  tokenizer 11) + new `history.rs` (`TokenHistory` LRU cap `INF_TOKEN_HISTORY`
  default 64/0 off; `for_arch` qwen3*/qwen35*/qwen4exp/ernie4_5-moe only;
  `sanitize_messages` PUA sentinel `U+E000 DSHTOK{nonce}_{k} U+E001` for plain
  assistant history before last user, collision-checked against all fields;
  `derive_content_ids` exact/EOS-tail rules; 6 tests) wired into `handle_chat`
  (sanitize→render→`encode_with_overrides`; record plain chat only when
  `!tools && !think && n==1 && no images && no stop strings`;
  `INF_TOKEN_HISTORY_DEBUG=1`). Live 2-turn Qwen4/Qwen3: debug confirms
  `record ids == re-encode` and `sanitize overrides=1`, but `cached_tokens`
  delta **0** (Qwen4 43→43, Qwen3 21→21): canonical generations already
  matched the previous KV; 6/6 sampled outputs canonical. Unit test with
  differing ids shows exact recorded ids spliced contiguously; only helps
  non-canonical tokenizations; Qwen3 non-think scaffold not in history
  rendering. Report `token_history_r131.md`.
- **femto GPU engine (`femto2`):** LRU expert-slice cache in `femto_gpu.rs`
  (per-slot gate_up 1,161,216 B + down 580,608 B = 1.74 MB; default pool
  min(free−384 MiB, 2048 MiB) = **1232 slots/2046 MiB**; `INF_FEMTO_GPU_EXPERT_MB`
  0..4096, 3072 tested = 1849 slots; alloc failure halves+retries; keys
  `(phys,expert)`; `reset()` keeps cache; `INF_FEMTO_GPU_TRACE/CACHE_TRACE`).
  `FemtoCpu.gpu` dispatch + `INF_FEMTO_GPU=1` with CPU fallback on open/alloc
  failure; CLI `--femto-gpu` on run/chat; serve via env only (not live-tested);
  GPU snapshots unsupported → session replays. **Hello 16/16 exact**
  (`[11,149904,150087,153221,149882,150643,149878,220,18,35,150212,149879,149878,220,18,35]`),
  **prompt1 8/8 exact**, default ctx4096 Hello 4 exact. Cache: 79.7 % hits
  (37→91.7 %), upload 129.6 MB/tok vs 667 (−80.6 %). Speed **143–145 ms/tok**
  vs 287 ms r130 (2.0×), ~10× in-run CPU / 28× CLI CPU; trace: 8/8-hit visit
  1.7 ms, 2/8 6.9 ms; per-visit ~82 ms/tok floor + ~19 ms upload. 7 ignored
  GPU tests pass + new non-ignored `expert_cache_lru_policy`. Report
  `femto_gpu_r131.md`.
- **Muse GPU verify/prefill (`muse-gpu`, opt-in):** `INF_MUSE_GPU_VERIFY=1`
  runs offloaded layers' 8 matmuls + head for verify chunks m≤16 (DFlash
  `[anchor]+drafts`, prompt-lookup) via new `shaders/muse_gemm_iq3_soa.comp`
  (16-tok×64-out IQ3_XXS SoA batched GEMM, bit-identical to generic on 4
  shapes) + existing `gemm_q4k_n64`/`gemm_q5k_n64`; `INF_MUSE_GPU_PREFILL=1`
  for prompt chunks m≤64; CPU keeps norms/qk/RoPE/attention/gate/SwiGLU/KV;
  `INF_MUSE_GPU_CHUNK_PROF=1` timers; no extra buffers when off. p2 DFlash
  k14 ctx2048: **verify 1883→1368 ms (−27 %), 16-gen 2651→2196 ms (−17 %;
  6.0→7.3 tok/s)**; n24 5093→4367, n32 5506→4692; prompt-lookup k8 n16 gen
  2784→2153 ms (−23 %); short 6-tok prefill 1313.6/1319.6→1022.5/1038.3 ms
  (−22 %); p2 55-tok prefill +2–5 % (neutral/slower). Ids identical p2
  n16/n24/n32 (14/14, 20/20, 28/28 accepted) + prompt-lookup n16 (15/15).
  **Parity caveat:** short-prompt DFlash near-tie flip vs CPU verify (row1 CPU
  `11698` @16.557304 margin 0.001802 vs GPU `26049` @16.557804 margin 0.076536;
  GPU matches base greedy; max scaled-logit diff 1.62/0.62, ngl=1 1.506) →
  opt-in until broader near-tie sweep. Default/off unchanged; 2 new ignored
  GPU tests. Report `muse_gpu_r131.md`.
- **Qwen4 batch next slice (`batch2`): NEGATIVE — r130 path retained.**
  QSA-projection batching only: 2058 off 51,057.0→on 50,018.0 ms (−2.0 %),
  **+2.67 s worse than r130 batch**; QSA + true batched mHC (4 new
  `mhc_*_batch.comp` shaders, flat residual, batched down/up/combine): 50,767.4
  →49,582.8 ms (−2.3 %), **+2.23 s worse**; both exact `" The capital"`; 4096
  ran in an asymmetric loaded window (ignored). r130 GDN-only repeat
  51,023.0→47,351.0 ms (−7.2 %), `" The capital"` equal. Why: QSA
  `idx_q/idx_k/wk/wv` are BF16 → cannot batch-GEMM (only wq+wo), staging +
  5×16 copies/barriers exceed savings; batched mHC recovers only ~0.4 s
  (down 9 WGs/low occupancy + per-row copies). Short default-on prototype:
  8 ids +13.3 % slower, 16 ids −2.4 %, 5 ids ineligible → threshold ≥16–24.
  `qwen4_gpu/cpu` byte-identical to a7ab820; mHC shaders moved out of
  `shaders/`. Report `qwen4_batch_r131.md`.
- **Tests/build:** `cargo test --release --workspace` green — engine **62
  passed + 25 ignored**, gguf 10, model 3, **serve 65**, tokenizer **11** →
  **151 passed / 25 ignored**; release rebuilt. Logs `r131_tests.log`,
  `r131_build_revert.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen4, femto, muse,
  STATUS, PLAN, PRIOR_ART, ROUNDS (mojibake repair + title 113–131), tools
  README, `round131_handoff.md`, `femto_gpu_r131.md`, `tools_stream_r131.md`,
  `token_history_r131.md`, `muse_gpu_r131.md`, `qwen4_batch_r131.md`.

## Round 132 — Qwen4 batch default-on, femto speed, Muse prefill gate, cache default 6144, JSON Schema extras, streaming logprobs, history demo

- **Qwen4 batched prefill default-on + device-local scratch (`batch3`):**
  `INF_QWEN4_BATCH` unset/empty → ON for prompt chunks **≥24 tokens**; `=0`/
  `off`/`false`/`no` → off; `=1`/other → forced on; debug
  `INF_QWEN4_BATCH_DEBUG=1` (`policy: mode=default|off|forced on=… ids=…
  default_min=24`). Threshold from clean r130 short sweep: 5 +5.2 %, 8 +2.0 %,
  12 +1.0 %, 16 −4.2 %, 24 −2.4 %, 32 −0.9 % (noisy; earlier 32 −5.8 %);
  short default d08/d16 token path, d24/d32 batch (texts equal explicit-off;
  d24 895.4 vs 946.7 ms, d32 1068.8 vs 1144.3, different windows). Device-local
  `batch_x`/`batch_o`; host-visible `batch_x_host`/`batch_o_host` (+1.31 MiB)
  only for public `batch_gemm`/`batch_project` API (upload→copy→GEMM→copy→
  download + barriers); e2e row staging no longer touches PCIe. Same-window
  2058 ctx8192 (14:57–15:01, greedy, identical `" The capital"`): off (`=0`,
  70.9 s cold load) **56,021.2 ms** → default (11.9 s load) **46,284.9 ms**
  (44.5 tok/s, wall 64.05 s) → forced `=1` **46,284.4 ms**; loaded off inflates
  ratio (−17.4 %), expected quiet −7–8 %; batch absolute ≈ r130 46.6–47.4 s →
  device-local scratch neutral-to-small. r131 QSA/mHC attempts (negative,
  +2.2–2.7 s) not repeated; 4096, default-on snapshot restore, cache-slot
  tuning not re-run. Report `qwen4_batch_r132.md`.
- **femto GPU speed round (`femto3`):** (1) router meta direct-mapped
  `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED` (no per-visit staging alloc/transfer
  submit; was 0.58 ms/visit); (2) `phase2(i)+phase1(i+1)` merged into one
  command buffer/submit (`pending_phase2`, flush before prelude/pass copies/
  postlude/head); (3) default pool 2048→**3072 MiB/1849 slots** (`min(free−
  384,3072)`; ctx64 free 6525, ctx4096 free 5013; 0 evictions vs 16/10 at
  2048; 4096 not default); (4) token-stage trace under `INF_FEMTO_GPU_TRACE=1`.
  **Hello16 121.2–123.5 ms/tok** (1,938.5/16, 1,976.6/16; vs r131 145.0:
  −15.2–16.4 %), **prompt1 97.4–100.0 ms/tok** (778.8/8, 800.2/8; vs 181.6:
  −44.9–46.4 %), **default-ctx Hello4 119.1** (476.6/4 vs 132.9: −10.4 %);
  trace 8/8-hit visit 1.97→1.31 ms (mixed-tree `r132_target` base, structural
  only; r131 quiet 1.7 → predicted ~1.0–1.1 quiet), upload>0 4.68→4.02.
  Hello 16/16, prompt1 8/8, ctx4096 Hello4 exact; `expert_cache_lru_policy` +
  **7/7 ignored GPU tests** pass; alloc-fallback live (1849-slot alloc failed
  under co-tenant VRAM → 924 slots). r132_target base numbers discarded
  (mixed-tree/polluted); r131 recorded refs used. Token-stage split/c3072
  counters/true-r131 A/B not measured. Report `femto_gpu_r132.md`.
- **Muse prefill gate + re-validation (`muse2`):** `muse_cpu.rs` only
  (+14/−2): `INF_MUSE_GPU_PREFILL=1` applies only to chunks **m≤16** by default
  (`INF_MUSE_GPU_PREFILL_MAX` 1..64; 64 = r131 all-chunks); p2 55-tok prompt
  takes CPU path (`gpu_layers=0`), so r131's p2 regression no longer applies;
  short m=6 1401.7→1157.1 ms (−17.4 %, id `[13796]`). Back-to-back r132 on the
  r131 55-tok prompt (`bench_p2_trim.txt`): DFlash k14 OFF→ON verify
  **1916.0→1350.9 ms (−29.5 %)**, 16-gen **2729.0→2163.4 ms (−20.7 %)**, draft
  755.9→752.6, accepted 14/14 both, ids identical/equal r131; prompt-lookup
  k8 n16 gen 2927.1→2391.1 ms, verify 1302.5→1048.3, ids identical; p2 prefill
  gate = CPU path (4142.7 off vs 4772.4 gated, window noise; MAX=64 GPU
  3711.9, opposite to r131 +2–5 %, not clean). **LDS/SoA IQ3_XXS GEMM variant**
  (LDS tables 17.1 KB/WG, dword-aligned rows) parity bit-identical
  (`muse_gemm_iq3_soa_matches_generic`: neq=0/max_diff=0e0 on 4 shapes) but
  **not a reliable win**: verify 1350.9 vs r131 1368, gen 2163.4 vs 2196, ffn
  449.3 vs 457.6 (−1.3/−1.5/−1.8 %, noise), chunk 1350.1 vs 1332.6 (+1.3 %),
  wo 50.5 vs 41.9 (+20 %), short GPU layers 496.4 vs 398.2 (+25 %) → **reverted
  to r131 shader** (saved at `scan_work/r132_muse_gemm_iq3_soa_lds.comp`).
  Both flags opt-in; n24/n32/short-DFlash near-tie/chat parity not re-run.
  Report `muse_gpu_r132.md`.
- **Qwen3-30B cache default 6144 (`cache-fit`):** CLI default/help
  (`cli/src/main.rs`) and serve default (`session.rs` `expert_cache_mib:
  6144`) flipped; `moe.rs` comments only; `INF_MOE_CACHE_FIT` opt-in kept.
  IQ3_XXS: 68–69 slots (2–3 failed allocs at 71/70/69), 36.0–37.4 misses/tok,
  upload 2333–2425 MB vs 2671.5, ids identical. **Q4_K_M** (2.92 MiB/slot,
  16.35 GiB pageable arena): 40 slots at 5632 → auto-caps 43 requested→**41
  slots** (2 fails), misses 50.04→46.7/tok (−6.7 %), upload 6753.6→6452.2 MB
  (−4.5 %), hit 74.2→75.0 %, ids identical; Q4 decode IO-confounded (142–146
  ms/step fast vs 646–813 paged; expected ~142–150 at 41 vs ~145–152 at 40),
  Q4 wall dominated by 39–145 s arena preload. `INF_MOE_CACHE_FIT=1` lands same
  slots with more failed allocs (69/41) → opt-in confirmed. Near-tie caveat for
  long runs. Report `qwen3_cache_r132.md`.
- **JSON Schema extras (`serve-schema`, json_grammar.rs only):** scalar `const`
  (canonical JSON bytes; type check; `const`+`enum` intersection numeric
  equality; escape-equivalents rejected); `minLength`/`maxLength` in Unicode
  code points (raw UTF-8, simple escapes, `\uXXXX` and surrogate pair each 1;
  strict UTF-8 / no lone surrogates); exact-decimal `minimum`/`maximum`/
  `exclusiveMinimum`/`exclusiveMaximum` for number/integer (draft-07 numeric +
  draft-04 boolean; tightest wins; integer bounds normalized; no f64; 2^53+1/
  u64-max exact); `minProperties`/`maxProperties` (emitted count; required/
  order); exact prefix-reachability pruning in token mask. Still 400:
  oneOf/anyOf/allOf/not/$ref/$defs/pattern/format/multipleOf/uniqueItems/
  nullable/...; const object/array or const+constraints; enum+constraints;
  unsatisfiable bounds/counts. Behavior change: integer enum/const `1.0` now
  400. Tests: serve **74** (json_grammar 32 = 26+6). Live Qwen3-0.6B: 79
  checks, 77 ok (9/10 generation requests stop with constraints verified incl.
  streaming: const+int, unicode const, int/number bounds, props, const+enum,
  exclusive, exact-2-props, SSE 18 chunks; 16/16 malformed/unsupported 400s);
  2 fails from one prompt emitting 130 spaces until `max_tokens` (not a
  violation; leading whitespace allowed by grammar, can eat budget). Report
  `json_schema_r132.md`.
- **Streaming logprobs (`serve-logprobs`, server.rs+session.rs):** new
  `Session::generate_with_logprobs` (2-arg `generate` delegates, CLI untouched;
  baseline loop builds `TokenLogprob` before emit, values bit-identical;
  spec paths pass None; spec+logprobs still rejected); `Event::Token` carries
  `Option<TokenLogprob>`; shared `chat_logprob_entry`/`chat_logprobs_with`/
  `completion_logprobs_with` builders for non-stream + stream; `StreamText`
  buffers entries across held-back U+FFFD/merged/stop-trimmed deltas → one
  entry per generated token; trailing empty-delta (chat)/empty-text
  (completions) chunk flushes pending entries before finish; role/finish
  `logprobs:null` when requested; non-logprobs shapes unchanged (chat no key,
  completions null). 400: tools+stream+logprobs, constrained json+logprobs
  (stream+non-stream), n>1+stream, spec+logprobs existing Session error.
  3 new synthetic tests. Live Qwen3-0.6B **22 requests all pass**: chat 8
  (greedy top3, temp0.8 top2, top0, top20, top25→20, stop `\n` 24 entries
  incl trimmed stop token, emoji, numeric logprobs=2), completions 6 (top
  1/2/3/20-clamp/stop/emoji: 12 entries/11 content chunks, 2 map collisions
  from U+FFFD decode; assembled arrays == non-stream), non-stream vs stream
  content exact, entry count == completion_tokens everywhere, max|Δlogprob| =
  0.00e+00; plain streams unchanged; 400s checked. Report
  `streamlogprobs_r132.md`.
- **Token-history positive demo (root):** Qwen4 turn1 `logit_bias {"284":25}`
  (token `"is"`) temp 0.6 seed 1 max 24 → `"is"×24`, `record ids=24
  reencode=12 equal=false`; turn2 with that assistant content: ON prompt 81 /
  cached **59** / new 22 vs OFF prompt 69 / cached **36** / new 33 — **+23
  cached**, identical turn-1 and turn-2 content (`The capital of Italy is
  Rome.`), `sanitize overrides=1`. Qwen3 non-think still 21/21 (scaffold not
  in history rendering; overrides=1). Canonical delta 0 unchanged. Report
  `token_history_r132.md`; no code change.
- **Tests/build:** `cargo test --release --workspace` green — engine **62
  passed + 25 ignored**, gguf 10, model 3, **serve 74**, tokenizer 11 →
  **160 passed / 25 ignored / 0 failed**; release build green. Logs
  `r132_logprobs_workspace_tests2.log`, `r132_tests_final.log`,
  `r132_final_build.txt`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3, qwen4, femto, muse,
  STATUS, PLAN, PRIOR_ART, ROUNDS, tools README, `round132_handoff.md`,
  `qwen4_batch_r132.md`, `femto_gpu_r132.md`, `muse_gpu_r132.md`,
  `qwen3_cache_r132.md`, `json_schema_r132.md`, `streamlogprobs_r132.md`,
  `token_history_r132.md`; `session.rs` serve default 6144.

## Round 133 — Qwen4 QSA fast path, femto upload overlap + default GPU, Muse packed draft, serving n>1/tool_choice/echo, JSON Schema pattern/format/etc, Qwen3 128-gen, Qwen35 MTP rollback fix

- **Process:** user ordered no parallel `inferdna2`/GPU runs (one GPU, bad
  cross-contamination); all subagent GPU jobs cancelled ~20:24 and every
  inference/GPU check below run sequentially by root (`round133_verify.md`).
- **Qwen4 QSA fast path (landed after clean sequential A/B):** `qwen4_gpu.rs`
  only (+371/−8 from saved WIP patch): device-local per-row `qsa_in` rows (5
  O slots), per-row prep/attention-output descriptor sets → attention writes
  `batch_x` rows, batched `wo`, per-row BF16 `idx_q/idx_k/wk/wv`, batched
  `wq`→`batch_o`→`qsa_in` copy burst, per-row combine reads `batch_o`; old
  loop fallback; log `QSA fast path`. 2058 ctx8192: base 45,176.8/45,039.9 →
  new **41,632.5/41,535.0 ms (−7.8 %)**, identical `The capital`; 4096
  default-on **86,900.8 ms** vs r132 96,945.8 (**−10.3 %**), `is Paris`; 32
  ids `[11751,13]` same; snapshot/default serve PASS (long1 cached 16/46,
  long2 62/62 0 ms, follow-up 67/21 token path). 4096/default batch/snapshot
  verified. Closed: cache slots >90 hard u32 4 GiB cap; grouped/async MoE;
  mHC-down; MTP/DFlash2 (research backlog).
- **femto GPU default + upload overlap + replay fix:** `FemtoCpu::
  open_default_gpu` (CLI/serve default GPU; `--femto-cpu`/`INF_FEMTO_GPU=0`
  CPU ref; `--femto-gpu` force; fallback); `upload_regions` double-buffered
  HOST_CACHED staging (4 MiB chunks, split >3 MiB), async transfer ∥ host
  memcpy, parallel 4 threads (`INF_FEMTO_GPU_UPLOAD_{THREADS,CHUNK_KB,
  SPLIT_MIN_KB}`, `_PIPE=0`, `_TRACE=1`). Clean sequential A/B Hello16 ctx64:
  **144.8/144.5 → 120.9/121.0 ms/tok (−16.3 %)**, exact ids; prompt1 148.0
  ms/tok exact 8/8; ctx4096 Hello4 141.2 exact. Serve replay fix
  (`session.rs`): `inkling2*` without state snapshots forces full replay
  (`cached_tokens=0`); before fix cached-33 stale state changed greedy output
  (`The user asks "And France` → `The user asks: "What`); now deterministic.
  7/7 ignored GPU tests pass serialized (`--test-threads=1`); alloc fallback
  live 1849→924. Trace warm: emb 0.24, layers 137.5 (sub1 54.5, upload 72.7),
  out+head 5.24, read 0.99 ms/fwd; cold 758 ms/fwd (upload 678, disk-bound).
  Pool 4096 not default.
- **Muse packed Q4_K DFlash draft:** `muse_dflash.rs` + `muse_cpu.rs`: Q4_K
  weights stay packed (1.44 GiB) + RG8 tiled dequant + AVX2 dot; BF16
  selector tables raw; RAM **2.5 GiB vs ~11 GiB**; draft 778.6→604.7 ms
  (−22 %), 16-gen 2168→1990 ms (−8.2 %); root base 2177.4 → new 1789.2/
  1765.8 ms, ids identical `[589,…,290]`, 14/14. GEMM variants aligned/n32/m8
  bit-exact but slower e2e (n32 ffn +10–18 %) → reverted; r132 LDS variant
  noise → r131 kernel. Verify stays opt-in: short-DFlash near-tie (CPU 11698
  margin 0.0018 vs GPU 26049 0.0765; GPU == base greedy); draft-on-GPU
  blocked VRAM; chunk attention ~30 ms; CPU 21 layers ~560 ms.
- **Serving (`server.rs` + `session.rs`):** n>1 streaming chat/completions
  (sequential choices, per-choice indexed chunks/finish, final `choices:[]`
  usage + `[DONE]`; n=1 unchanged); `tool_choice` enforcement required/named
  (3 attempts, directive + validate Qwen3/Qwen4, stream buffered per attempt
  then incremental; failure 500 / SSE error + `[DONE]`; auto/none unchanged);
  `echo` completions (non-stream + first stream chunk per choice; n>1/stop;
  echo+logprobs/top_logprobs 400, not faked); Qwen4 tool-call token history
  (tool sanitize overrides 1/2/1, answers/calls identical ON/OFF, cached
  ON==OFF 245/308 canonical; think excluded unsafe). Live Qwen3 + Qwen4 all
  assertions passed (`r133_serve_live_run4.log`, `r133_serve_qwen4_live_run2.log`).
- **JSON Schema (`json_grammar.rs` only; 7,766→10,931 lines):** `pattern`
  (code-point NFA over decoded content; regex subset; lookaround/backrefs/
  flags/`\p`/lazy/`[]` 400), `format` (date-time/date/time/email/uuid/ipv4/
  ipv6/hostname), `multipleOf` exact decimal, `uniqueItems` scalar arrays,
  `anyOf`/`oneOf`/`allOf`/`not` scalar-literal subsets, **leading-whitespace
  cap 32 bytes** in json_object+json_schema. Still 400: object/array unions,
  non-literal not, etc. Tests json_grammar **46** (32+14), serve **98**; live
  Qwen3 **53/53** (`r133_schema_live_run.log`; r132 77/79). Report
  `json_schema_r133.md`.
- **Qwen3 128-gen closeout (33 runs, no code change):** IQ3 5632/65 32.2
  ms, 18.90 misses/tok, 5245.5 MB → 6144/69 **31.3 ms, 15.46 (−18.2 %),
  4332.1 MB (−17.4 %)**, 128/128 ids identical to r130; Q4 40→42 43.3→
  **41.1 ms**, misses 43.24→37.72 (−12.8 %), upload 18.8→16.7 GB (−11.3 %),
  128/128 identical; clean Q4 decode 42–46 ms/step. Near-tie: 24-gen 11/11
  identical; Q4 64-gen 41-slot flips at 61–63 (5/5); IQ3 p2 67/68-slot flips
  at 124/36 — layout-deterministic/coherent. `--expert-cache-mib 5632` if
  exact old long-greedy output needed; auto-fit stays opt-in. Report
  `qwen3_cache_r133.md`.
- **Qwen35-MoE MTP:** batched verify implemented, parity-exact on 3 prompts
  (32/32 ids), 15–27 % faster per block, but MTP catch-up + high k → net
  flat/worse vs sequential → **reverted**; **rollback-position fix landed**
  (`set_pos`: `self.pos = vs.base` before replay; latent HEAD bug). After
  fix, MTP k4 ids == off ids on P1/P2/P3 (32/32 each); MTP runs on this card
  sometimes need `INF_Q35MOE_CACHE_MB=3072` under co-tenant VRAM. Report
  `qwen35_mtp_r133.md`; patch saved.
- **Tests/build:** engine **62 passed + 25 ignored**, gguf 10, model 3,
  **serve 98**, tokenizer 11 → **184 passed / 25 ignored / 0 failed**; build
  green. Logs `r133_final_tests4.log`, `r133_final_build3.log`.
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, qwen3/qwen4/qwen35/femto/
  muse, STATUS (milestone 133 + residual decisions), PLAN, PRIOR_ART, ROUNDS,
  tools README, `round133_handoff.md`, `round133_verify.md`, reports
  `{qwen4_batch,femto_gpu,muse_gpu,qwen35_mtp,qwen3_cache,json_schema,serve}_r133.md`.

## Round 134 — Tier 1 completion: Muse verify default-on, prompt logprobs, Qwen3 think history, schema unions/Unicode, Qwen35 MTP negative, femto pool

- **Scope:** round-133 "what's left / Tier 1" list completed before any new
  recommendations; one GPU / one `inferdna2` at a time, root ran final checks
  sequentially after GPU agents released the lock.
- **Muse verify default-on** (`muse_cpu.rs` +588/−60, `muse_gpu.rs` +33/−4):
  unset env → on; `0/off/false/no/empty` → CPU baseline (allocation-free);
  auto gate `start >= 32`; explicit `=1` forces all chunks; near-tie fallback
  margin 0.5 (`INF_MUSE_GPU_VERIFY_MARGIN`) with rollback-journal replay on
  CPU-baseline path. 19/19 sweep exact incl. r131 short-DFlash case; p2 DFlash
  n16 off 1960.4/1413 → default 1748.5/1206 ms (−10.8 % gen, −14.7 % verify),
  ids identical; short prompts CPU baseline; forced `=1` exact (14 fallbacks/
  35 chunks, 40 %, short prompts); ignored parity test on main passed 38.4 s
  (verify2 CPU==GPU maxdiff 0.0, top1 11698 margin 0.001802). Report
  `muse_verify_r134.md`.
- **Serving** (`session.rs`, `server.rs`, `history.rs`): completions
  `echo:true`+`logprobs`/`top_logprobs` now 200 — prompt-position logprobs
  (first prompt token null; prompt j≥1 exact log-softmax from token-by-token
  replay; forced `reuse=0`; streaming echo chunk carries prompt entries; n>1
  per-choice echo chunks; echo+logprobs:0 off; echo:false unchanged);
  generated logprobs self-consistent, greedy/top-1 equal normal prefill
  (first Δ 0.003858 / max 0.036059 Qwen3; Qwen4 short 0 / long 0.001982);
  replay deterministic; cost 44-tok 28→278 ms. Qwen3/Qwen3-MoE think-turn raw
  full-turn history (full raw ids incl. hidden reasoning; runtime-gated
  `think_template_compatible`; ON turn2 cached **168** vs OFF 22; edited
  content → canonical fallback; `think=false` follow-up fallback; Qwen4
  effort-high/Qwen3.5 excluded by template evidence). Donor snapshot sharing
  measured: 9 restores median 14.8 ms/63.9 MiB (~4.5 GB/s), saves ~53 ms,
  restore 4.4 % full-reuse wall / 0.6–1.3 % cold/turn-2 → not worth it, no
  code. Live: `r134_serve_live.py` A1–A9 + think PASS; updated
  `r133_serve_live.py` matrix PASS; `r134_serve_donor.py` PASS. Report
  `serve_r134.md`.
- **JSON Schema** (`json_grammar.rs` +2568/−126, `regex-syntax 0.8` cached):
  object/array `anyOf`/`oneOf`/`allOf` (union machine; oneOf only when
  branches provably disjoint; object/array merge; distribution under allOf);
  `\p{...}`/`\P{...}` (general categories/scripts/binary props, Unicode 16);
  `\b`/`\B`; fixed latent `utf8_pending_range` bug; `not` on object/array
  and sibling allOf+anyOf/oneOf now clear 400. Lookaround/backrefs stay 400
  with documented blockers. json_grammar **58** tests (46+12), serve **116**;
  live `r133_schema_live.py` **54/54** + new `r134_schema_live2.py` **16/16**
  (object anyOf/oneOf/allOf, array anyOf/allOf, `^\p{L}+$`, `^\bcat\b$`,
  400 matrix). Report `json_schema_r134.md`.
- **Qwen35-MoE batched MTP retry — negative, not landed** (worktree
  `r134_q35_wt`; patch `r134_q35mtp/r134_qwen35_mtp_batch.patch`, 44 KB,
  qwen35moe.rs + session.rs): opt-in `INF_Q35MOE_MTP_BATCH=1`; k adaptation
  (grow on full accept, shrink to max(1,accepted)), per-prompt k reset, cheap
  catch-up (keep−1), resident MTP experts (330 MiB). ABBA 3 prompts 32-gen
  @3072: off 34.0/32.6/37.8 ms/tok; seq 47.5/68.3/57.3; batch 49.2/83.8/53.2
  → batch vs seq **+3.7 % P1, +22.7 % P2, −7.1 % P3; aggregate +7.6 %
  slower**; batched verify only wins at m≥6; rollback replay flat 99–128 ms
  vs 35–40 ms/token; P2 has 8 rollbacks keep 1–4; at 86 slots resident+
  backups don't fit → silently degraded. k adaptation worked (P2 drafted 32
  vs 76, acceptance 68.8 % vs 28.9 %; P3 30 vs 45, 90.0 % vs 62.2 %); MTP
  still slower than `--spec off` on all 3. Parity exact (14 runs + r133 off
  ids; rollback keep 1–5 + full accepts); ignored test passed 97.7 s
  (max|dlogit| ≤1e-5). Default sequential MTP; no main-tree change. Report
  `qwen35_mtp_r134.md`.
- **femto 64-gen/pool validation (no code):** 64-gen ctx128 @3072 gen
  5771–5905 ms, 217 evictions, 3.43 GB upload, ids identical 3× + ctx2048;
  @3584 (2157 slots) 0 evictions, 5960 ms, same ids (no speed gain); 3840/
  4096 alloc-fail (`vkAllocateMemory size=800232 type=3`); ctx4096+3072 failed
  at load in this window; keep 3072, 4096 unsafe. Report `femto_gpu_r134.md`.
- **Tests/build (merged main):** engine **63 passed + 25 ignored**, gguf 10,
  model 3, serve **116**, tokenizer 11 → **203 passed / 25 ignored / 0
  failed**; release build green (`r134_main_tests1.log`, `r134_main_build1.log`).
- **Docs/files:** README, OPERATIONS, ARCHITECTURE, muse/qwen35/femto model
  pages, STATUS (milestone 134 + residual), PLAN, PRIOR_ART, ROUNDS, tools
  README, `round134_handoff.md`, `round134_verify.md`, reports
  `muse_verify_r134.md`, `serve_r134.md`, `json_schema_r134.md`,
  `qwen35_mtp_r134.md`, `femto_gpu_r134.md`.

### Round 136 — Qwen35 int8 GEMV/GEMM + fused add-norm; femto 18 t/s

- **Goal:** user asked to make Qwen35-4B faster than llama.cpp and femto
  ≥15 t/s on GPU. Round 135 was measurement-only: llama b13413 Vulkan
  reference for Qwen35-4B (`r135_qwen35_dense_llama.md`) and femto GPU t/s.
- **femto — ≥15 t/s MET at ctx64/128 (task-38, `femto-fast`):** fused
  8-expert MoE (`femto_ptq_gemv8`/`femto_situ8`/`femto_sum8`; 5 dispatches/
  visit vs 40+40 barriers; bit-identical trit decode/sum order), two-buffer
  resident expert pool (split 2048 slices, each <4 GiB; >4 GiB root cause is
  `maxStorageBufferRange=2^32−1`, not VRAM), **full preload of all 3072
  slices** (5103 MiB; auto at ctx≤128, free ≥6144 MiB, ~1.2 s warm), pread
  upload, host-visible logits + persistent readback staging (fixes 800232
  `type=3` host alloc; read 1.0→0.1 ms). Clean A/B: Hello16 ctx64
  1647.5→**824.8 ms** (18.1 CLI / 19.4 total t/s; 55–56 ms/step), prompt1
  8-gen 755.1→**387.1 ms** (20.7 total), 64-gen ctx128 5630.2→**3508.6 ms**
  (17.9 CLI / 18.2 total); prompt 175→55 / 769→275 ms; preload 1.17–1.30 s;
  all ids exact; walls: Hello16 3.12→3.32 s, 64-gen 7.84→6.13 s. Fallbacks:
  ctx4096 auto (free 5013) no-preload 1583 ms (10.1) / 4869 ms (13.1);
  `PRELOAD=loop` 1202 (13.3) / 4136 (15.5); `EXPERT_MB=5120` tested; partial
  ctx4096 preload tried/reverted. 7/7 ignored GPU tests pass serialized.
- **Qwen35 dense — large gains, still not faster than llama on most rows
  (task-37 `qwen35-fast`, task-39 `qwen35-gemm`, task-40 `qwen35-int8`):**
  decode 24.5→**18.2–18.5 ms/step (54.0–55.2 t/s; −25 %)** via int8-dot GEMV
  for Q5_K/Q6_K/Q4_K/Q8_0 (`gemv_i8_*`, per-16 x quant in LDS + exact f32
  sums, packed weights on the fly, `dotPacked4x8AccSatEXT`, 16 rows/WG),
  **fused residual-add+RMSNorm** (`q35_rmsnorm_add.comp`; removes 2 adds+2
  barriers/layer; bitwise identical), `q35_delta` pass-1 store removal, FP32
  `gemv_q5k_r4`/`gemv_q6k_r2` fallback (`INF_Q35_INT8=0` → 23.4 ms). Bugs
  fixed: Q5_K/Q4_K high-group min nibble masked away; LDS sum offset
  `slices*10` overflow at 9216; Q8_0 block count; per-32→per-16 quant.
  Int8 prefill (`gemm_i8_{q5k,q6k,q4k,q8_0}`, q8 per-32 X + exact sums,
  `BATCH_MAX` 16→64, `INF_Q35_GEMM_FAST=0` fallback): pp5 115→**43.3 ms**,
  pp16 130→**50.5 ms (beats llama 81.8)**, pp64 595→**276 ms**, pp512
  4832→**1763 ms** (290 t/s; 2.74×). **llama b13413 Vulkan same window:**
  tg8 54.2–54.7 / tg16 55.7–56.1 / tg64 56.9 / tg128 57.1 t/s; pp
  27.5/81.8/109.8/600 ms → **tg8 we beat/tie llama; tg16/64/128 0.25–1.0 ms
  behind; pp16 beats llama; pp5/pp64/pp512 still trail 1.6×/2.5×/2.9×**.
  Exactness default: P1 8-gen `[11751,13,198,32,13,2912,198,33]` and P2
  16-gen exact; P1 16/64/128 flip at lone near-tie token 11 from int8 prefill
  (`INF_Q35_GEMM_FAST=0` → exact P1 64/128 at 18.3 ms/step; prefill slow);
  P2 64 flips at token 37 (int8 GEMV); `INF_Q35_INT8=0` exact baseline.
  Rejected: Q6 r4 (+2.4 ms), Q5 hoist (+4.5 ms), conv retune (no-op). No MTP
  tensors in GGUF. Reports `r136_qwen35_report.md`,
  `r136_qwen35_gemm_report.md`, `r136_qwen35_int8_report.md`; patches
  `r136_q35/`, `r136_q35g/`, `r136_q35i/`.
- **Tests/state:** main build green; workspace **203 passed / 26 ignored /
  0 failed**; 7/7 ignored femto GPU tests serialized (45.49 s); no
  lock/processes. Reports `round136_report.md`, `round136_handoff.md`.
