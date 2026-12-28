# Qwen4-35B-A3B UD-Q6_K_XL on `inferdna2` — replication check (2026-12-27)

> **Follow-up (2026-12-28):** a first read of the Germany prompt (`"The capital
> of Germany is"`: host/CPU f32 gives `" ____________."`, GPU QSA gives
> `" Berlin."`) looked like a host-QSA bug, but logits comparison disproved
> that: **host f32 QSA matches GPU f16 QSA to max|Δlogit| = 0.00185**; the
> default **q8_0 QSA K/V** differs by RMS 0.162 / max 0.97 and is what flips
> the near-tie (`Ġ__` 16.2404 vs `ĠBerlin` 16.2220 in f32/f16; q8 adds ~+0.08
> to Berlin, matching llama's q4_0 KV). A host-side Q8_0 K/V round-trip
> emulation reproduces GPU q8 logits to max|Δ| 0.00007, so the q8 kernel is
> faithful and the gap is quantization loss. The near-tie caveat below stands:
> f32 is the reference, q8_0 is lossy-yet-llama-matching. No host-QSA bug and
> no q8 kernel bug; see `tools/ref/q4_qsahost_report.md` and
> `qwen4_q6xl_standard_report.md` (new standard path with Q6_K GPU MoE).

Question: can we replicate the user's llama.cpp setup (`Qwen4-35B-A3B-UD-Q6_K_XL` + `mtp-Qwen4-35B-A3B-Q8_0.gguf`, `-ngl 99 --cpu-moe -ot per_layer_token_embd=CPU -c 131072 --cache-type-k/v q4_0 --spec-type draft-mtp --spec-draft-n-max 3`, RX 6600M 8 GB, 96 GB RAM) with `inferdna2`, and what speed do we get?

**Short answer.** It runs **only through the host-decided MoE fallback** (`INF_QWEN4_HOST_MOE=1`) with a reduced expert cache (`INF_QWEN4_CACHE_SLOTS=32`) and `--ctx` explicit. The default GPU-decided Qwen4 path rejects this pack (`record_moe_gpu: layer 0 routed gate type Q6_K unsupported`) because the fast GPU-MoE kernels support the IQ3_XXS recipe's expert types, not Q6_K. With the fallback, measured decode is **~18–19 tok/s at ctx 4096** and **~14.7 tok/s at ctx 131072**, versus **~20.5 tok/s (short, warm) / 26 tok/s (warm repeated long prompt)** from the user's llama MTP server on this box, and **~16.2 tok/s** from llama without MTP. No Qwen4 MTP in `inferdna2`; host-MoE has no snapshots/prefix reuse and token-by-token prefill. A prefix-reuse bug in `Session` for stateful backends without snapshots (repeat/multi-turn requests) was found and fixed during this check.

Model: `c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-0000{1,2}-of-00002.gguf` — 2 shards, 49,782.3 MiB, 912 tensors, 41 blocks (40 main + 1 MTP). Quant histogram: **BF16 24, F16 1, F32 335, Q6_K 120, Q8_0 432**; PLE table Q8_0 20,752 MiB; routed experts are **Q6_K 120** (40 layers × gate/up/down, 256 experts each), shared expert Q8_0. Expert arena 24.61 GiB host, 32-slot cache 3150 MiB, dense 1672 MiB, head 515 MiB, shared 127 MiB.

## 1. Default path fails; required flags

```
target\release\inferdna2.exe run c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf --prompt "The capital of France is" --raw --max-new 8 --ctx 131072
```
Default (GPU-decided MoE) load succeeds (15.3 s) but generation fails at layer 0:
`error: record_moe_gpu: layer 0 routed gate type Q6_K unsupported`.
The GPU-decided path's fused/batched MoE kernels (`gemv_iq_gateup*`, `gemv_iq_down8*`, `gemv_q8_gateup`) are IQ-family + Q8_0-only; Q6_K routed experts are only handled by the host-decided path (`Qwen4Gpu::moe`, per-expert `gemv_q6k` from the cache). Note `INF_QWEN4_HOST_MOE=1` also disables GPU QSA (host attention) and snapshots; batch prefill is not active in this mode.

Working recipe:

```powershell
$m = 'c:\llm\Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf'
$env:INF_QWEN4_HOST_MOE = '1'
$env:INF_QWEN4_CACHE_SLOTS = '32'     # 24 also safe; 36 failed with desktop VRAM in use; auto chose 41 and is borderline
target\release\inferdna2.exe run $m --prompt "The capital of France is" --raw --max-new 32 --token-ids --ctx 131072
target\release\inferdna2.exe serve $m --ctx 131072 --port 8080   # OpenAI-compatible
```

- Auto-fit picked **41 slots** (`cache 4036 MiB`) when the desktop was quiet and gave 20.7 tok/s once; it then failed GPU init (`vkAllocateMemory failed … size=11408`) on later runs with the same desktop load, and `INF_QWEN4_CACHE_SLOTS=36` failed too. On init failure `inferdna2` silently falls back to the CPU reference (0.3 tok/s) — watch stderr for `init failed … keeping CPU path`. **32 slots** was repeatable with dwm/Steam/Chrome running; closing desktop apps may allow 36–41.
- `--ctx 131072` does run in host-MoE mode (load 20.2 s, QSA state on host); `--ctx 4096` loads in 16.1 s. (GPU QSA is capped at 32768; this mode uses host QSA at any ctx.)
- MTP is rejected: `qwen4exp supports --spec off only (prompt/draft/MTP speculation not yet wired)`; `blk.40` is unwired and the separate `mtp-Qwen4-35B-A3B-Q8_0.gguf` is not consumed.
- `INF_DORY_*` etc. are unrelated; no Dory code path is involved.

## 2. Measured speed (same box, sequential GPU runs)

`inferdna2` (host-MOE, 32 slots unless noted, greedy, 5-token prompt `"The capital of France is"` unless noted):

| config | prompt | decode | note |
|---|---|---|---|
| ctx 4096, 32 slots | 5 tok: 476 ms (10.5 tok/s) | 32 gen: 1715 ms → **18.1 tok/s** (decode_step 55.3 ms) | `qwen4_q6xl_slots32.log` |
| ctx 4096, 24 slots | 5 tok: 499 ms (10.0) | 8 gen: 491 ms → 14.2 tok/s (70.2 ms) | `qwen4_q6xl_run4.log` |
| ctx 4096, 41 slots (auto, one successful load) | 5 tok: 471 ms (10.6) | 32 gen: 1501 ms → **20.7 tok/s** (48.4 ms) | `qwen4_q6xl_run_auto32.log`; unstable init |
| ctx 131072, 32 slots | 5 tok: 558 ms (9.0) | 32 gen: 2109 ms → **14.7 tok/s** (68.0 ms); 16 gen 14.3 | `qwen4_q6xl_ctx131k*.log` |
| serve ctx 4096, 32 slots | 5 tok: 499 ms; repeat 387 ms (full replay) | 32 gen: 1689–1729 ms → **18.6–19.2 tok/s** | `qwen4_q6xl_serve_probe2.log` |
| serve chat | 24 tok prompt 1498 ms; turn 2 51 tok 3223 ms (full replay) | 8 gen 429–490 ms → 16.3–18.6 tok/s | `serve2` log; after replay fix |
| serve 61-token prompt | 61 tok: 3439 ms (17.7 tok/s prefill) | 16 gen: 898 ms → 17.8 tok/s | `serve2` |

llama.cpp baseline (`s:\qwen4\llama\llama-server.exe`, build 13729, exact user flags incl. MTP n=3, q4_0 KV, ctx 131072, host CPU-MoE + GPU layers; greedy unless noted):

| request | prefill | decode |
|---|---|---|
| short 5-token prompt, first request | 5 tok: 3181 ms (cold) / 1292 ms | 32 gen: 2077 ms → 14.9 tok/s (first), 1511–1663 ms → **18.6–20.5 tok/s** (warm) |
| same command, no MTP | 5 tok: 156 ms warm (1379 ms first) | 32 gen: 1917 ms → **16.2 tok/s** |
| 61-token prompt, first | 61 tok: 3040 ms (20.1 tok/s) | 16 gen: 2416 ms → 6.2 tok/s (first long) |
| 61-token prompt, repeat (prompt cache hit) | 4 tok: 178 ms | 16 gen: 576 ms → **26.0 tok/s** |
| MTP logprobs | 5 tok: 1292 ms | 8 gen: 659 ms → 10.6 tok/s |

So: `inferdna2` **~18–19 tok/s at ctx 4096 / 15 tok/s at ctx 131072** versus the user's ~25 tok/s; i.e. **roughly 60–75% of the user's MTP llama-server**, roughly matching llama's **no-MTP** decode (16.2 tok/s) and beating our measured llama first-request 5-token decode (14.9). The MTP draft gives llama ~+25–30% on warm short decode (16.2 → 20.5) and ~26 tok/s on cached long prompts. `inferdna2` also re-prefills every request in host-MoE mode (no snapshots), so repeated/multi-turn prompts cost full prefill (3.4 s for 61 tok) where llama reuses cache (0.18 s prompt + 0.58 s gen). First-token prefill is comparable for a 61-token prompt (3.44 s vs 3.04 s).

## 3. Correctness observations

- `inferdna2` GPU host-MoE and `inferdna2` CPU reference (`INF_QWEN4_GPU=0`) produce **identical first-8 greedy ids** on `"The capital of France is"`: `[11751, 13, 561, 6511, 314, 17163, 369, 23327]` → `" Paris. The capital of Spain is Madrid"`; CPU 0.3 tok/s. (CPU reference on the IQ3_XXS pack still matches the documented oracle `[11751,13,561,6511,314,9338,369,11751]` — `qwen4_iq3_cpu_sanity.log`.)
- llama.cpp (CPU-only, GPU MTP and GPU no-MTP) starts the same way but continues `" Paris. The capital of France is not London…"`. The divergence is at the country after `"The capital of"`: after the 10-token prefix `"The capital of France is Paris. The capital of"`, inf f32 top-5 logits are `Spain 17.365, Germany 17.261, Italy 16.902, France 16.617, the 16.539`; llama's CPU-only top-4 logprobs were `France −1.698, Germany −1.962, Spain −2.111, Italy −2.179` in one run and `Germany −1.655, Spain −1.790, Italy −2.102, France −2.174` in another; llama's GPU run flipped again (`France −1.491, Spain −1.911, Germany −1.996` incremental, `Germany −1.746, France −1.815, Spain −1.851` after direct prefix prefill). The top 3–4 countries are separated by only ~0.1–0.5 logit in llama (and it itself reorders across CPU/GPU/batch/q4-KV paths), so a f32-vs-quantised-activation trajectory difference is enough to pick a different country. On a high-margin continuation both agree: the prompt ending `"The capital of Germany is"` starts `" Berlin"` in both.
- **No token-for-token parity with llama is claimed for this UD-Q6_K_XL pack.** What is established: inf GPU host path == inf CPU f32 reference; high-margin tokens agree; agreement at near-tied factual branches is not guaranteed. The exact-parity-validated Qwen4 pack remains the IQ3_XXS GSQ-RCO model (documented oracle).

## 4. Bug found and fixed during this check

With host-MoE (and any Qwen4 mode without snapshots), `Session` still computed a partial-prefix reuse (`lcp`, cached tokens) and called `runner.set_pos(reuse)`, but `Qwen4Cpu::set_pos` is ignored for stateful GDN/QSA engines. The suffix was appended to stale state: a repeated `"The capital of France is"` request returned `" the capital of the Netherlands…"` (different from the first request at temp 0), and multi-turn chat/multi-request prompts could be corrupted. `Session` now treats `qwen4exp` (plus `inkling2*`, `dory2`) as requiring full prompt replay whenever `supports_state_snapshot()` is false (`engine_requires_full_prefix_replay` in `crates/inferdna2-serve/src/session.rs`, unit test `full_prefix_replay_gating_for_stateful_backends`). With the fix: repeat requests return identical text (cached 0), chat turn 1/2 are correct (`"Hey there! What's on your mind"` then `"2 + 2 = 4."`), and the 61-token prompt replays in 3.44 s with correct output. Full workspace tests: **211 passed / 0 failed / 37 ignored**.

## 5. What is needed for a fuller replica / faster Q6_K Qwen4

1. **Q6_K routed-expert support in the GPU-decided MoE path** (`record_moe_gpu`/device meta): then Q6_K packs could use GPU QSA, snapshots, and batched prefill like the IQ3 recipe; today only the host-decided fallback supports Q6_K (host top-k + per-expert Q6_K GEMVs, no snaps, host QSA).
2. **Qwen4 MTP (`--spec mtp` / draft)**: wire `blk.40` or the separate MTP GGUF; would recover llama's ~25–30% MTP gain (and note `vendor` llama is 20.5 tok/s warm short / 26 tok/s cached long on this box; user reports ~25).
3. **Snapshots in host-MoE mode** (currently `supports_snapshot()` requires `gpu_moe_on() && qsa_on`; host-MOE sets `gpu_moe_on=false`): needed for server prompt-cache/repeated/multi-turn parity.
4. **VRAM/cache tuning**: 32 slots safe; auto-41 borderline; 36 failed under desktop load → CPU fallback; user can close desktop GPU apps or set `INF_QWEN4_CACHE_SLOTS` explicitly. Q6_K experts are ~2.3× larger per expert than IQ3 (~2.58 MB vs ~1.13 MB per expert/layer), so 90 slots (IQ3) is impossible under the 4 GiB u32 offset cap; 32–41 is the practical range.
5. Context: ctx 131072 works via host QSA at ~15 tok/s; above 32768 there is no GPU QSA; long-context attention will be slower than llama's GPU FA + q4_0 KV. `inferdna2` QSA KV is f16/q8 (not q4_0).

## 6. Evidence

Logs/artifacts in `tools/ref/scan_work/`: `qwen4_q6xl_plan.log`, `qwen4_q6xl_run1.log` (default Q6_K failure), `qwen4_q6xl_run_hostmoe.log`, `qwen4_q6xl_run_auto32.log` (41 slots, 20.7 tok/s), `qwen4_q6xl_slots32.log` (18.1), `qwen4_q6xl_run4.log` (24 slots), `qwen4_q6xl_ctx131k*.log`, `qwen4_q6xl_serve*.log/.err`, `qwen4_q6xl_cpu.log`, `qwen4_iq3_cpu_sanity.log`, `qwen4_q6xl_pos5*.log/.bin`, `llama_q6xl_*.log/.json` (MTP/CPU/no-MTP/prefix comparisons), `qwen4_q6xl_tests2.log`.
