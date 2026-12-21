### 2.69 Round 65: final objective verification and status snapshot

**Goal.** Verify the current build against every stretch objective item and
record an evidence-based status with open work (see `docs/STRETCH_STATUS.md`).

**Re-verified on the current build (rounds 1–65).**
- `cargo build --release` clean; `cargo test --workspace` passes: **engine 22**
  (qwen4exp 17 = 6 GPU + 11 CPU), **gguf 7**, model 1, serve 4, tokenizer 1.
- **Dense MTP (p2 54-token, 16-gen, ctx 256)**: baseline `--spec off` prompt
  1078.3 ms (50.1 t/s), gen **516.1 ms (31.0 t/s, 32.3 ms/step)**; MTP k15
  prompt 1013.7 ms (53.3 t/s), gen **382.3 ms (41.9 t/s, 23.9 ms/step)** =
  **1.35×** gen speedup, **16/16 accepted**, ids exact
  `[561,3841,13477,37550,33075,888,279,15217,5388,1345,279,6797,7062,13569,
  4661,279]`.
- **qwen35moe (Cyber-Tiel 35B-A3B MTP, default ctx)**: p2 54-token 16-gen
  prompt **4132.8 ms (13.1 t/s)**, gen **918.4 ms (17.4 t/s, 57.4 ms/step)**,
  expert cache **98 slots/layer × 40 = 4055.5 MiB** (per-slot total 41.38 MiB),
  ids exact; MTP k4 8-gen (5-token prompt) ids exact, **10 drafted / 7 accepted
  (70.0%)**, gen 1155.4 ms.
- **qwen4exp**: `inferdna2 q4 <shard1>` exit 0 — **912/912 required roles,
  0 missing**; 912 tensors, 35,560.0 MiB, 2 shards; quant histogram BF16:78
  F32:335 IQ1_M:2 IQ2_S:22 IQ2_XS:9 IQ2_XXS:11 IQ3_S:66 IQ3_XXS:10 IQ4_XS:20
  Q4_K:31 Q5_K:37 Q6_K:10 Q8_0:281; PLE table [128,160003584] Q8_0 20,752.4 MiB;
  `--ple-sample` tokens [11751,13,198,32,13] (eos 248044, 16 heads) → 16 rows
  gathered → 2048 f32 (min -0.9883 max 1.0862 mean 0.0037 l2 14.123).
- No `inferdna2` processes left running; tree clean (no git; docs/validation/
  handoffs updated each round).

**Status summary** (full table in `docs/STRETCH_STATUS.md`):
- MTP dense qwen35: **done with measured speedup** (1.35–1.41× at 16-gen);
  qwen35moe MTP: **done and exact at parity** (sequential verify; batched
  verify/grouped prefill open).
- qwen4exp beyond loader: config/plan + BF16 + IQ1_M/IQ2_XXS/IQ2_XS CPU
  bit-exact + GPU GEMV + mHC GPU pipeline + PLE CPU/GPU/table gather + QSA
  scoring/pool/selection/attention CPU + `qsa_score` GPU + GDN CPU/GPU step +
  MoE CPU — **forward engine open** (QSA GPU attention/selection, GDN
  real-weight wiring, grouped MoE GPU, MTP `blk.40` + hc_head, wiring).
- qwen35moe cache/snapshot: **improved** (98 vs 87 experts/layer; verify
  snapshot −27% at pos 54, −52% at pos 1024); batched verify/grouped prefill
  or 64-bit cache offsets open.

'''
