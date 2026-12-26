# Qwen35 family — `qwen35` (dense) and `qwen35moe` (hybrid Gated DeltaNet / full attention)

Current-state reference for the Qwen3.5 hybrid backends (Qwen3.5-4B dense and Cyber-Tiel-Coder-35B-A3B MoE, incl. their native MTP heads). Architecture history: [M6_ROUNDS.md §2.30–2.70, §2.85](../HISTORY/M6_ROUNDS.md), [STRETCH_STATUS.md §1–3](../HISTORY/STRETCH_STATUS.md), and handoffs [round31](../../tools/ref/round31_handoff.md), [round32](../../tools/ref/round32_handoff.md), [round47](../../tools/ref/round47_handoff.md), [round49](../../tools/ref/round49_handoff.md), [round68](../../tools/ref/round68_handoff.md), [round81](../../tools/ref/round81_handoff.md). Status: [STATUS.md](../STATUS.md); flags/env: [OPERATIONS.md](../OPERATIONS.md).

## At a glance

| Arch | Model / params | Local GGUF | Backend | Context | Quant / KV | Status |
|---|---|---|---|---|---|---|
| `qwen35` | **Qwen3.5-4B** dense: 32 main layers (+ optional MTP `blk.32`), hidden 2560, FFN 9216, 16 q / 4 kv ×256, partial RoPE 64 dims (4 sections, θ 1e7); Gated DeltaNet 24 layers + full attention 8 layers (3,7,…,31); tied head | `S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf` (3.08 GiB; 441 tensors, 3141 MiB data); `S:\qwen4\Ornith-1.5-9B-uncensored.Q4_K_M.gguf` same arch | Vulkan hybrid `Qwen35Engine` (default); CPU fallback `Qwen35Cpu` via `INF_QWEN35_CPU=1` (~2.4 s/token) | default `--ctx 4096`; native 262144; tested 256–4096 | Q5_K/Q6_K (+F32 norms); **f32 KV** for the 8 full layers (GDN state per layer) | Mature; greedy ids exact; snapshots/prefix reuse; MTP when block present |
| `qwen35moe` | **Cyber-Tiel-Coder-35B-A3B-MTP**: 40 main layers (+ MTP `blk.40`), hidden 2048, 16 q / 2 kv ×256; GDN 30 layers + full attention 10 layers (3,7,…,39); 256 experts top-8, expert FFN 512 (IQ2_S gate/up, IQ3_XXS down, IQ4_XS down on layers 34/38/39) + always-on shared expert 512; separate Q6_K `output.weight` head (vocab 248320) | `S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf` (12.67 GiB / 13.6 GB) | Vulkan hybrid MoE + host-imported expert arena + per-layer LRU cache | default `--ctx 16384`; native 262144; tested 4096 | experts IQ2_S/IQ3_XXS/IQ4_XS; shared Q6_K/Q8_0; MTP Q8_0 + Q3_K experts; **f32 KV** for 10 full layers | Mature; grouped prefill, snapshots, MTP wired (exact, sequential = no speedup yet) |

## Architecture

**Shared hybrid block.** Every layer has a token-mixing block followed by the Qwen3.5 FFN; full attention is used every 4th layer and **Gated DeltaNet** (GDN) on the others.
- *Full attention* (8 dense / 10 MoE layers): joint Q+gate projection split per head (`attn_gate`), q/k RMSNorm, **partial NeoX RoPE on 64 dims** (4 sections, θ 1e7), GQA (16/4 or 16/2, head_dim 256), **f32 KV**, two-pass decode attention, sigmoid output gate.
- *Gated DeltaNet*: conv1d k=4 + SiLU with per-channel state, L2-normalized q/k, sigmoid beta, `softplus(alpha+dt)·ssm_a` decay, delta rule over a `32×128×128` state, gated RMSNorm and `ssm_out`; projections `wqkv`, `wz`, `walpha`, `wbeta` (dt_rank 32). State is kept per layer in VRAM/host and checkpointed in snapshots. The CPU reference `inferdna2-qwen35-ref` validated the hybrid math against llama (exact 8-gen on Qwen3.5-4B, round 28).

**Dense `qwen35` (`qwen35.rs`).** Uploads the whole data section (3141.3 MiB, 441 tensors) once; f32 KV only for the 8 full layers; conv/delta state for 32 layers (~67 MB); batched prefill up to 64 tokens (`INF_Q35_BATCH`, default 64 since r136; `0` = token-by-token; int8-dot GEMM default ON) and token-by-token decode (Q5_K/Q6_K r4/r2 GEMV since r136). Prefix snapshots hold full state (position, f32 KV, GDN conv/delta, pending MTP state). CPU fallback keeps the validated `Qwen35Cpu` path (spec rejected there).

**MoE `qwen35moe` (`qwen35moe.rs`).** Resident non-expert weights (2036 MiB); the 10.35 GiB of expert tensors (120 buffers) are copied once into VirtualAlloc'd RAM and imported via `VK_EXT_external_memory_host` (~5.2 s load), so misses become direct arena→VRAM DMA copies. Per-layer LRU expert slots use per-layer strides (`layer_stride[l]`); cache default **4096 MiB** (`INF_Q35MOE_CACHE_MB`; max 4096 due the 4 GiB u32 offset cap; oversized requests reduce in 256 MiB steps), auto-capped to the VRAM budget with a 1 GiB headroom (`INF_Q35MOE_HEADROOM_MB`, default 1024) — measured 98 slots/layer in 4055.5 MiB, or 86 slots in 3558.9 MiB on a busy desktop. `INF_Q35MOE_ARENA=0` restores the mmap→staging→VRAM path. Prefill is chunked layer-major batched (16 tokens; `INF_Q35MOE_BATCH=0` = token-by-token); **grouped routed MoE** is default on since round 81 (`INF_Q35MOE_GROUP=0` disables; the round-69/81 `moe_group_down_iq` IQ3_XXS layout bug was fixed). MTP `blk.40` is `MtpMoe`: Q8_0 attention/eh/shared expert, F32 router, Q3_K experts staged per draft (res pack ~34 MiB); it has its own KV/state and runs only for `--spec mtp`.

**Native MTP (`--spec mtp`).** `--spec-k` 1..=15 (default 4); draft length grows to 15 on full acceptance and keeps the block length on rejection; greedy only; snapshots/prefix reuse are disabled while MTP is active; drafts come after the target's next token.

| Head | Details | Measured (RX 6600M) |
|---|---|---|
| `qwen35` `blk.32` | Separate `nextn.eh_proj` (Q8_0) plus attention/FFN weights (Q4_K/Q5_K/Q6_K/Q8_0 accepted), own f32 KV `[max_ctx][1024]`, `pending`/`hidden` chain; verify batched ≤16; rollback replays the accepted prefix (checkpointed GDN state is not per-draft, so a rejection at `r` costs a replay). | Round 47 (ctx 256, p2 54-token, 16-gen): baseline gen 525.4 ms / 30.5 t/s; **MTP k15 373.1 ms / 42.9 t/s (1.41×), 16/16 accepted**, ids exact. Round 65 re-check: baseline 516.1 ms / 31.0 t/s; MTP k15 **382.3 ms / 41.9 t/s (1.35×)**, 16/16 accepted. p2 32-gen: 1085.1 ms / 29.5 t/s → 970.7 ms / 33.0 t/s (**1.12×**), 35 drafted / 29 accepted. Short 8-gen is slower with MTP (996 ms vs 242 ms). |
| `qwen35moe` `blk.40` | `MtpMoe` with Q8_0 attention/shared expert, F32 router, Q3_K experts; verification is **sequential** (exact at parity, no speedup yet); verify snapshot is recurrent-only, no KV copy (62.8 MiB vs 85.9 MiB at pos 54, round 63). | Round 49: 16-gen baseline gen 1754.0 ms / 9.1 t/s vs MTP k4 1815.7 ms / 8.8 t/s, 13/16 accepted. Round 65: k4 8-gen ids exact, 10 drafted / 7 accepted, gen 1155.4 ms. Ids exact incl. rollback path. |

**Round-133 MTP findings/fix.** `qwen35moe` batched MTP verify was implemented and is
greedy-exact on 3 prompts (32/32/32 ids/text == `--spec off`, 19 steps, 10 rollbacks), and
batched target verify alone is 15–27 % faster per block than sequential per-draft
`forward_token`; but MTP catch-up (`m × mtp_forward` 5–9 ms) + high k from bench momentum
(P2 28.9 % / P3 62.2 % acceptance; P1 16.9 tok/s flat vs actual sequential 16.9) made it
**net flat/worse vs sequential** → **reverted, not landed** (full patch
`tools/ref/scan_work/r133_q35mtp/qwen35moe_batched_verify.patch`; baseline `--spec off`
P1 1941.8 ms/15.96 tok/s, P2 2249.6/13.78, P3 1114.3/27.82; batched k4 P1 1893.2/16.9,
P2 3938.6/8.12, P3 2506.3/12.77). **Latent rollback-position bug fixed in HEAD:** `set_pos`
replayed accepted drafts while `self.pos` was still at `base + m` instead of `base`; now
`self.pos = vs.base` before replay. Greedy parity after fix: `--spec off` vs `--spec mtp
--spec-k 4` (ctx16384, 32 gen) ids identical on P1 `[11751,13,198,760,6511,314,9338,369,
…]` ×4, P2 `[1017,11815,264,3777,855,6725,8105,13,…]`, P3 `[271,71093,12305,198,727,884,
2784,11,…]` (32/32 each); MTP runs on this card sometimes need `INF_Q35MOE_CACHE_MB=3072`
(74 slots) to load under co-tenant VRAM. Report
[qwen35_mtp_r133.md](../../tools/ref/qwen35_mtp_r133.md).

**Round-134 batched-MTP retry (negative; not landed).** In a worktree based on
9936388, r133's batched target verify was retried with `INF_Q35MOE_MTP_BATCH=1`
(opt-in), k adaptation (`adapt_spec_k`: grow +1 on full acceptance, shrink to
`max(1, accepted)` on rejection), per-prompt `spec_k_cur` reset, cheap catch-up
(skip redundant j=0 MTP forward → keep−1 forwards, 0 at keep=1), and resident
MTP Q3_K experts (330 MiB). Same-window ABBA (3 prompts, 32-gen,
`INF_Q35MOE_CACHE_MB=3072`/74 slots): off 34.0/32.6/37.8 ms/tok; sequential MTP
47.5/68.3/57.3; batched 49.2/83.8/53.2 → **batch vs seq +3.7 % P1, +22.7 % P2,
−7.1 % P3; aggregate 5960 vs 5538 ms = +7.6 % slower**. Batched verify wins
only at block m≥6; batched rollback replay is flat 99–128 ms (keep 1–5) vs
token replay 35–40 ms/token, and P2 has 8 rollbacks keep 1–4. k adaptation
worked (P2 drafted 32 vs r133 76, acceptance 68.8 % vs 28.9 %; P3 30 vs 45,
90.0 % vs 62.2 %); resident experts help sequential MTP too (−7–11 %), but MTP
(both modes) remains slower than `--spec off` on all 3 prompts. Default-cache
caveat: at 86 slots the 330 MiB resident slab + 84 MiB rollback backups don't
fit → batched runs silently degraded to sequential. Parity exact across all
14 runs + r133 off ids (rollback keep 1–5 + full accepts); ignored rollback
test passed (97.7 s, max|dlogit| ≤1e-5). **Default stays sequential MTP; no
main-tree change**; patch `tools/ref/scan_work/r134_q35mtp/r134_qwen35_mtp_batch.patch`
(44 KB, qwen35moe.rs + session.rs) and report `qwen35_mtp_r134.md`.

**Prompt-lookup and draft models.** `--spec prompt --spec-k 4|8` (adaptive, 1..8) uses n-gram prompt lookup on `qwen35` dense and preserves greedy ids; p2 16-gen ngram3/k4 took 635.9 ms (14/14 accepted) vs ~525 ms baseline and ngram1 1009.9 ms (12/16) — exact but not a win (small-m verify). `qwen35moe` rejects prompt/draft/auto; it accepts only `--spec off|mtp`. **Draft-model speculation is rejected for the whole qwen35 family** (`--draft` / `--spec draft|auto + --draft`); the local `Qwen3.5-4B-DFlash-Q8_0.gguf` is not wired for qwen35. `--spec auto` without `--draft` resolves to prompt on dense `qwen35` and is rejected on `qwen35moe`.

## Running

```powershell
$exe = '.\target\release\inferdna2.exe'
$dense = 'S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf'
$moe   = 'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf'
& $exe run $dense --prompt "The capital of France is" --raw --max-new 8 --token-ids
& $exe run $moe   --prompt "The capital of France is" --raw --max-new 8 --ctx 4096 --token-ids
& $exe run $dense --prompt "The capital of France is" --raw --max-new 16 --ctx 256 --spec mtp --spec-k 15
& $exe run $moe   --prompt "Once upon a time, in a small village by the sea," --raw --max-new 16 --ctx 4096 --spec mtp --spec-k 4
& $exe chat $moe --ctx 4096 --max-new 256             # 3-turn chat showed real template + prefix reuse
& $exe bench $dense --runs 2 --max-new 16
& $exe serve $moe --ctx 4096 --port 8080 --think     # --think toggles the template's thinking mode
```

**Flags and defaults.**

- `--ctx`: default **4096** for dense `qwen35`, **16384** for `qwen35moe` (MoE default); benchmarked at 256/512/4096. The hybrid engines always use f32 KV for full-attention layers and GDN state; `--kv` is not consumed by `qwen35.rs`/`qwen35moe.rs`.
- **`--yarn*` is not wired on this path.** Session computes/prints a YaRN label for the shared flags, but both hybrid engines use plain partial RoPE (only `theta` is passed to `q35_qprep`/`q35_kprep`) and there is no YaRN scaling in `qwen35.rs`/`qwen35moe.rs`. `--ctx` is therefore a raw position bound; long-context scaling beyond 4096 is untested/unsupported here (STATUS lists YaRN under dense/Qwen3/Qwen35; code as of round 112 has none for Qwen35).
- `--spec off|prompt|mtp` on dense (`--spec auto` = prompt; draft rejected); `--spec off|mtp` only on `qwen35moe`. `--spec-k` 1..=8 for prompt, 1..=15 for mtp, default 4; MTP grows to 15 on full acceptance / keeps block on rejection; prompt mode grows to 8 / shrinks to `max(1, accepted)`. `--spec-ngram` default 3. Greedy only (non-greedy falls back to baseline); MTP disables snapshots.
- Snapshots/prefix reuse: `INF_SNAP_STRIDE` (16; `0` off), `INF_SNAP_KEEP` (8; 1..=16), `INF_SNAP_DEBUG=1`; `INF_SPEC_DEBUG=1` per-step spec logs. Session restores the best snapshot at position ≤ LCP (exact position match); periodic snapshots and chat-boundary snapshots keep multi-turn prefixes; `run`/`bench`/`calibrate` start cold.
- Engine/env: `INF_Q35_BATCH` (dense prefill batch, default **64** since r136; `0` = token-by-token); `INF_Q35_INT8` (int8-dot decode GEMV, default ON; `=0` f32 fallback), `INF_Q35_ADDNORM` (fused add+RMSNorm, default ON; `=0` old add+rmsnorm, bitwise identical), `INF_Q35_INT8_MASK` (bitmask 1 Q5_K/2 Q4_K/4 Q6_K/8 Q8_0; default 15), `INF_Q35_GEMM_FAST` (int8 prefill, default ON; `0` old f32), `INF_Q35_GEMM_ONLY` (debug q5k,q6k,q4k,q8); `INF_Q35_GEMM_FAST` (int8-dot prefill, default on; `0` = old 16×64 f32 tile kernels); `INF_Q35_GEMM_ONLY` (debug subset q5k/q6k/q4k/q8); `INF_Q35_GEMV_R4` (decode GEMV: `0` off, `1` Q5_K r4 only, `2` default both, `3` Q6_K r2 only); `INF_Q35_PROF=1` Vulkan timestamp stage profile (~1.4 ms/token overhead only when on); `INF_Q35_ABLATE=head,ffn,attn,...` stage-skip timing; `INF_QWEN35_CPU=1` or `INF_QWEN35_GPU=0` → CPU fallback (spec rejected); `INF_Q35MOE_BATCH=0` (token prefill); `INF_Q35MOE_CACHE_MB` (default 4096; max 4096; 256 MiB reduction steps); `INF_Q35MOE_HEADROOM_MB` (1024); `INF_Q35MOE_ARENA=0`; `INF_Q35MOE_GROUP=0`. `--expert-cache-mib` is the Qwen3-family flag and is ignored for `qwen35moe` (use `INF_Q35MOE_CACHE_MB`).
- Chat/serve defaults: template rendered from GGUF (`Qwen3.5`); chat/serve sampling defaults temp 0.7 / top-p 0.8 / top-k 20; `--think` enables the template's thinking mode (default off; `/think` toggles in chat).
- `--ngl`, `--mmproj`, `--image`, `--cpu-share`, `--profile` do not apply to the qwen35 family.

**Serving.** Same endpoints/limits as the other models (`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/completions`, SSE; single-flight, one model/process, `cached_tokens`, no tools/JSON/logprobs/auth; see [OPERATIONS.md](../OPERATIONS.md)). Prefix reuse works across chat turns and serve requests: round 43/44 `qwen35moe` 3-turn chat (`Hi. What do you need?` / `4.` / `6.`) cached 0/192, 199/21, 222/20 tokens and an immediate repeat of turn 3 reused 242/0 (0 ms prompt); dense `qwen35` chat turns reuse prefixes and give `3 + 3 = **6**`. Serve with `--spec mtp` works (round 47: two requests 54 prompt + 16 gen, prompt 1016/1014 ms, gen 395/386 ms = 40.5/41.5 t/s, identical text; no snapshot reuse while MTP drafting).

## Performance

RX 6600M 8 GiB / Ryzen 7 5700X, desktop-loaded; ±5–10 % run-to-run noise; greedy. Latest numbers are from [STATUS.md](../STATUS.md); earlier same-window measurements show history and are labelled by round.

- **Dense Qwen3.5-4B (latest, round 136; same-window vs llama b13413 Vulkan):** decode **18.2–18.5 ms/step (54.0–55.2 tok/s)** (r134 24.5–24.8 / 40.4–40.9; **−25 %**): int8-dot GEMV for all 4 quant types (`gemv_i8_{q5k,q4k,q6k,q8_0}`; per-16 x quant in LDS + exact f32 sums; packed weights on the fly; `dotPacked4x8AccSatEXT`), fused residual-add-into-RMSNorm (`q35_rmsnorm_add.comp`; bitwise identical, `INF_Q35_ADDNORM=0` off), `q35_delta` pass-1 store removal; fallback `INF_Q35_INT8=0` → 23.4 ms/step (f32 r4/r2/delta path); `INF_Q35_INT8_MASK` per-type ablation. **Int8-dot prefill** (`gemm_i8_*`, q8 per-32 X + exact sums, `BATCH_MAX` 64, `INF_Q35_GEMM_FAST=0` off): pp5 **43.3 ms**, pp16 **50.5 ms** (beats llama 81.8), pp64 **276 ms**, pp512 **1763 ms** (290 t/s; 2.74× r134). **llama b13413 Vulkan same window:** tg8/16/64/128 **54.2–54.7 / 55.7–56.1 / 56.9 / 57.1 t/s** (17.5–18.4 ms/step), pp5/16/64/512 **27.5 / 81.8 / 109.8 / 600 ms**. Verdict: **tg8 we beat/tie llama; tg16/64/128 we trail by 0.25–1.0 ms (54–55 vs 56–57 t/s); pp16 beats llama; pp5/pp64/pp512 trail (1.6×/2.5×/2.9×)**. **Exactness (default):** P1 8-gen `[11751,13,198,32,13,2912,198,33]` and P2 16-gen exact; P1 16/64/128 flip at lone near-tie token 11 from int8 prefill (base `…198,15666,25…` vs `…271,248068…`); `INF_Q35_GEMM_FAST=0` restores exact P1 64/128 at 18.3 ms/step (prefill slow 4.8 s); P2 64 flips at token 37 (int8 GEMV); `INF_Q35_INT8=0` exact baseline. No MTP/nextn tensors in this GGUF. Earlier windows: short prompt 157.3–158.0 ms, 8-gen 239.5–240.4 ms (33.3–33.4 t/s, ~30 ms/tok; rounds 31/44); p2 54-token prompt 1084 ms, 16-gen 525.4 ms (30.5 t/s; round 47) / 516.1 ms (31.0 t/s; round 65). MTP k15: 373–382 ms for p2 16-gen (41.9–42.9 t/s, 16/16 accepted, 1.35–1.41× baseline); p2 32-gen 970.7 ms (33.0 t/s, 1.12×). MTP short 8-gen is slower.
- **Qwen35-MoE 35B-A3B (latest):** decode **~39.0 ms/step (25.7 tok/s)**; short prompt **~304 ms**. Round 68 (arena, 86 slots, p2 54-token): prompt 2173.9 ms (24.8 t/s), gen 652.7 ms (40.8 ms/step, 24.5 t/s), repeat 2213.8 / 663.4; vs llama b13413 same window (prompt 1557.6 ms / 34.7 t/s, write 203.65 ms/tok / 4.91 t/s): read gap **−30 %**, write **+391 % (5.0×)**. Round 81 (grouped MoE fixed, default on): p2 prompt **1.92–1.97 s** vs llama **2.07 s** (1.05× faster), gen **0.66 s** vs 2.63 s (4.0×), total **2.63 s vs 4.71 s (1.79× faster)**; ids exact on short/p2/MTP k4. Round 66 chunked layer-major prefill: p2 2858–2926 ms vs 3995 ms token path (1.38×).

## Correctness / parity

- **Dense `qwen35`:** raw `"The capital of France is"` 8-gen greedy ids `[11751,13,198,32,13,2912,198,33]` (`" Paris.\nA. True\nB"`) exact vs llama b13413 and the CPU reference; prompt top-5 logits Vulkan vs CPU ref agree to 3 decimals (`18.1975/16.0261/15.6863/15.4734/15.3773`); 12-gen CPU == Vulkan; p2 16-gen ids exact (`[561,3841,13477,37550,33075,888,279,15217,5388,1345,279,6797,7062,13569,4661,279]`); MTP k15/k8 ids exact (k15 16/16 accepted). **Caveat:** 24-gen diverges from llama at token 11 (llama takes a `\nThinking...` branch; CPU and Vulkan agree on `Answer`) — exact parity is claimed for the 8-gen and p2 checks, not long branches. Chat 8-gen: `"The capital of France is **Paris**."`. **r136 fast defaults:** P1 8-gen and P2 16-gen exact; long P1 (16/64/128) flips at near-tie token 11 due to int8 prefill (llama also diverges from base there; f32 prefill `INF_Q35_GEMM_FAST=0` keeps base exact) and P2 64 flips at token 37 due to int8 GEMV x-quant; `INF_Q35_INT8=0`+`INF_Q35_GEMM_FAST=0` reproduces base exactly.
- **`qwen35moe`:** raw 16-gen ids `[11751,13,198,760,6511,314,9338,369,11751,13,198,760,6511,314,9338,369]` exact vs llama b13413; p2 55-token ids `[561,3841,13477,37550,33075,888,279,15217]` exact; short 8-gen `[11751,13,198,760,6511,314,9338,369]` exact; MTP k4 ids exact; after the round-81 grouped-MoE fix, short/p2/MTP k4 remain exact.
- **Snapshots/prefix reuse:** full-state snapshot/restore (KV, conv/delta, pending) is exact; chat/server reuse restores a prefix at an exact position and re-prefills the suffix; the 3-turn chat checks above produce identical texts. MTP disables snapshots; rejection rollback for dense `qwen35` replays the accepted prefix (exact by construction; r=10 replay ~255 ms in round 47).
- **CPU fallback:** `Qwen35Cpu` was validated exact 8-gen vs llama on Qwen3.5-4B (round 28, via `inferdna2-qwen35-ref`) and wired as the `INF_QWEN35_CPU=1` fallback; it is ~2.4 s/token and rejects `--spec`.

## Memory & scaling

- **Dense `qwen35`:** 3.08 GiB file; whole data section in VRAM (3141.3 MiB, 441 tensors); f32 KV for the 8 full layers is 64 KiB/token (~256 MiB at ctx 4096, 16 MiB at 256); GDN conv/delta state ≈67 MB (32 layers); MTP adds its own f32 KV `[max_ctx][1024]` + small pack. Prefix snapshots hold full state (conv/delta ~67 MB + KV prefix) — ~70 MiB at short contexts; snapshot save was optimized to ~23.5–26.6 ms for dense and ~35 ms for qwen35moe, restore ~15 / ~20 ms (round 40).
- **`qwen35moe`:** resident non-expert 2036 MiB VRAM; expert cache 4096 MiB default (98 slots/layer in 4055.5 MiB; budget cap with 1 GiB headroom gave 86 slots in 3558.9 MiB under desktop load); 10.35 GiB host arena (120 buffers; ~5.2 s load); tune with `INF_Q35MOE_CACHE_MB` / `INF_Q35MOE_HEADROOM_MB`; u32 offsets cap the cache at 4 GiB. f32 KV for 10 full layers is 40 KiB/token (≈160 MiB @4k / ≈640 MiB @16k); GDN recurrent state ≈63–65 MB (delta 30×32×128×128 f32 ≈63 MB + conv); verify snapshot recurrent-only 62.8 MiB at pos 54 (no KV copy; round 63); prefix snapshots ~95 MiB at short contexts plus KV (host RAM). MTP res pack ~34 MiB.
- **Scaling levers:** qwen35moe prompt/read was initially dominated by expert staging (round 66 batched prefill, round 68 arena direct DMA, round 81 grouped routed MoE); remaining read cost is attention + per-token routed MoE work; batched MoE verify / MTP-active prefill and 64-bit cache offsets remain open ([STRETCH_STATUS.md §3](../HISTORY/STRETCH_STATUS.md)).

## Limitations / not done

1. **No YaRN / KV-format support on the hybrid engines:** f32 KV and plain partial RoPE only; `--kv`/`--yarn*` are shared CLI flags that do not change `qwen35`/`qwen35moe` behavior (see note above). Long-context scaling >4096 is untested; tested contexts are 256–4096.
2. **MTP is only a win on p2 dense:** dense `qwen35` MTP gives 1.35–1.41× at p2 16-gen and 1.12× at 32-gen, but is slower on short prompts; rejection replay costs ~255 ms at r=10. `qwen35moe` MTP verify is sequential — exact at parity but **no speedup yet** until batched MoE verify exists. MTP-active prefill is still token-by-token; snapshots/prefix reuse disabled while MTP is active.
3. **Speculation coverage:** dense `qwen35` supports prompt-lookup and MTP (prompt-lookup exact but slower); `qwen35moe` supports only `--spec mtp`; draft-model speculation is rejected for the family; the local `Qwen3.5-4B-DFlash-Q8_0.gguf` is not wired for qwen35.
4. **Flow reporting (updated round 114):** `flow qwen35` is fast apart from `schedule.spec` generic (MTP only wins on p2, so it stays a non-fast path); `flow qwen35moe` lists grouped routed MoE as fast (`GrpBatch`, IQ2_S/IQ3_XXS/IQ4_XS) and only generic rows for the wired per-token fallback (`moe.fallback`) and MTP (sequential, exact, no speedup yet). No missing/partial capability remains. See [ENGINE_FLOW.md](../ENGINE_FLOW.md).
5. **Branch sensitivity:** dense 24-gen differs from llama at a near-tie (`\nThinking...` vs `Answer`); exact claims are the 8-gen/p2/MTP checks. `qwen35` geometry assumes head_dim 256 / GDN state 128 / 16 q heads; `Ornith-1.5-9B` shares the arch but validation is on Qwen3.5-4B.
6. **Model files** live under `S:\qwen4` (not part of the repo); `qwen35moe` at default ctx 16384 has not been benchmarked (tests at 4096).

## Source map

- **Engine:** `crates/inferdna2-engine/src/qwen35.rs` (Vulkan hybrid dense + batched prefill + `blk.32` MTP), `qwen35moe.rs` (hybrid MoE, expert cache, host arena, grouped prefill, `blk.40` MTP), `qwen35_cpu.rs` (CPU fallback), `runner.rs` (Runner dispatch), `lib.rs` (shared snapshots/kernels), `moe.rs` (shared grouped IQ MoE kernels); CLI `inferdna2-qwen35-ref` reference binary.
- **Model/tokenizer:** `crates/inferdna2-model/src/lib.rs` (`qwen35`/`qwen35moe` config, `nextn`/`MTP` block accounting); `crates/inferdna2-tokenizer/` (`qwen35` pre-tokenizer).
- **Shaders:** `q35_qprep.comp`, `q35_kprep.comp`, `q35_vstore.comp`, `q35_attn.comp`, `q35_conv.comp`, `q35_conv_ck.comp`, `q35_delta.comp`, `q35_delta_ck.comp`, `q35_delta_restore.comp`, `q35_gnorm.comp`, `q35_shexp_add.comp`; `moe_gate_up_silu_iq.comp`, `moe_down_accum_iq.comp`, `moe_down_accum_q3k.comp`, `moe_gate_up_silu_q3k.comp`, `moe_group_*`, `gemm_q4_k*`/`gemm_q5k*`/`gemm_q6_k`/`gemm_iq*_n64`, `rmsnorm`, `silu_mul`.
- **Docs/history:** [M6_ROUNDS.md §2.30–2.70](../HISTORY/M6_ROUNDS.md), [STRETCH_STATUS.md §1–3](../HISTORY/STRETCH_STATUS.md), [README_OLD.md](../HISTORY/README_OLD.md); handoffs `round28`–`round32` (CPU ref / Vulkan dense / qwen35moe bring-up), `round47`–`round49` (MTP), `round60`, `round63`, `round65`–`round68` (cache/prefill/arena), `round81` (grouped MoE fix); `M6_VALIDATION.txt` for raw logs. Architecture: [ARCHITECTURE.md](../ARCHITECTURE.md), [ENGINE_FLOW.md](../ENGINE_FLOW.md), [DECISIONS.md](../DECISIONS.md).
