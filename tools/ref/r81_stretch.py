p=r'docs/STRETCH_STATUS.md'
lines=open(p,encoding='utf-8').read().splitlines()
lines[0]='# Stretch objective status (rounds 1-81)'
lines[44]='- Docs: README rounds 1-68 + 70-81, M6_RESULTS 2.29-2.85 (+3 tables), ENGINE_FLOW.md, m6_validation.txt, ARCHITECTURE, REQUIREMENTS, IMPLEMENTATION_PLAN, `docs/QWEN4_BRINGUP_PLAN.md`, per-round handoffs `tools/ref/round*_handoff.md` (81 Muse 1.19x faster/qwen35moe grouped MoE/Qwen4 scout/Reddit/GitHub; 80 quiet parity/Q4K opt-in/serve spec+image/long-ring; 79 prompt parity/serve regression; 78 tiled prompt GEMM/snapshots; 77 DFlash2 runtime; 76 vision serve/date/non-square; 75 vision + DFlash asset; `r81_reddit_scout.md`, `round81_handoff.md`).'
lines[66]='## 7. Muse-Glimmer-1.5-30B text decoder + vision + DFlash2 + tiled prompt GEMM + prompt-lookup speculation (rounds 70-81; CPU backend)'
lines[72]=lines[72]+' **Round 81 — Muse ahead of llama (1.19x)**: pre-biased Q8_K `q1b` changed from token-major `[t][kdim]` (6.6 KiB stride per K-block) to block-major `[b][t][256]` (contiguous 14 KiB per block; bit-identical math; `INF_MUSE_TILE_R` default 16) -> p2 55-token prompt **3.38-3.43 s** (4 runs) vs same-window b13565 llama 4.09 s = **1.19x faster** (round 80 1.005x slower); short prompt 1.18 s vs llama 1.69-1.70 = 1.44x; p2 base 16-gen gen 6.88 s, DFlash k14 prompt 3.68 + gen **2.03 s** (14/14), prompt-lookup gen 2.35 s (15/15), ids exact; parity 4/5 (short anomaly; primes/math/story/fox exact). Baseline greedy decode remains ~430 ms/step vs llama ~300-340; speculation covers it.'
lines[76]=lines[76]+' Round 81: Muse ids exact (p2/short, DFlash/lookup); qwen35moe grouped path exact after IQ3_XXS down-kernel fix (short/p2/MTP k4); Qwen3-30B-A3B ids exact. Tests engine 41 + 5 ignored.'
lines[77]='| Snapshots / prefix reuse (round 71, 73, 78; serve regressions 79-80) | **Done; serve verified** | Full-state snapshot = pos + used f32 K+V prefix; post-hoc `snapshot_state_at`; ignored `muse_snapshot_and_batch_smoke` passes. Round 79 text serve: completion 4.13 -> 2.95 s (cached 6); chat 153-tok 13.47 -> 3.09 s (cached 153) -> follow-up 5.07 s. Round 80: prompt-lookup serve p2 first 6.73 -> **2.40 s** (cached 55); DFlash serve 6.43 -> 6.08 s (cached 0); image serve 64x64 first 26.72 -> 3.08 s (cached 170) -> 5.16 s (197/170), outputs match round 76; plain text 2.56 s. Round 81 prompt reduction also lowers first-turn cached paths; no snapshot-format change. |'
lines[78]='| Capabilities / flow | **Complete Muse (13 fast, 0 gaps); qwen35moe flow still lists grouped/MTP gaps** | `r81_flow_muse.txt`: gaps none. qwen35moe grouped routed prefill is now default and exact; capability resolver still reports `moe.grouped` partial (conservative) and MTP parity gap; Qwen4 flow lists missing engine/indexer/moe.cache; see `docs/QWEN4_BRINGUP_PLAN.md`. |'
lines[79]='| Vision / DFlash2 / prompt GEMM / Vulkan | **Vision + DFlash2 + prompt GEMM ahead of llama prompt; Vulkan/polish optional** | Vision: CLIP tower + injection + serve image_url; 64x64 serve 26.72 -> 3.08 -> 5.16 s matching r76. DFlash2: 5-layer block/selector/taps; round 81 p2 k14 gen **2.03 s** (14/14, prompt 3.68), base gen 6.88, prompt-lookup gen 2.35; long-ring smoke base=2049 deterministic; f32 draft ~11 GiB/2.7 s, fixed k, reuse disabled while drafting, no draft-prefix reuse. Prompt GEMM: tiled 898-920 GFLOPS microbench; block-major q1b; p2 3.42 s vs llama 4.09 = 1.19x faster. Residual optional: fusion polish, DFlash reuse/adaptive k/compressed weights, semantic long-context, Vulkan Muse. |'
lines += [
 '',
 '## 8. Round 81 cross-model speed vs llama (same-window measurements)',
 '',
 '| Model | inferdna2 | llama.cpp same window | Verdict |',
 '|---|---|---|---|',
 '| Muse-Glimmer-1.5-30B (IQ3_XXS, CPU 16t) p2 55-token prompt | **3.38-3.43 s** (3.42 s) | b13565 4.090/4.093/4.090 s | **1.19x faster** |',
 '| Muse short prompt "The capital of France is" | **1.18 s** | b13565 1.69-1.70 s | **1.44x faster** |',
 '| Muse p2 16-gen total (DFlash k14) | prompt 3.68 + gen **2.03 s** = 5.71 s | prompt 4.09 + gen ~5.1 s = ~9.2 s | faster (speculative) |',
 '| Muse p2 16-gen base greedy | prompt 3.43 + gen 6.88 s = 10.31 s | prompt 4.09 + gen ~5.1 s = ~9.2 s | slower decode (~430 vs ~340 ms/step), prompt 1.19x faster |',
 '| Qwen3.5-MoE 35B-A3B (Cyber-Tiel IQ3, Vulkan) p2 prompt | **1.92-1.97 s** | b13413 2.067-2.071 s | **1.05x faster** |',
 '| Qwen3.5-MoE p2 16-gen | prompt 1.97 + gen 0.66 s = 2.63 s | prompt 2.07 + gen 2.63 s = 4.71 s | **1.79x faster total; 4.0x gen** |',
 '| Qwen3-30B-A3B MoE (IQ3_XXS, Vulkan) p2 prompt | **0.734-0.738 s** | b13413 4.102-4.106 s | **5.6x faster** |',
 '| Qwen3-30B-A3B MoE p2 8-gen | 227-232 ms (28-29 ms/step) | b13413 1045-1073 ms (149-153 ms/step) | **5.2x faster** |',
 '| Qwen4-35B-A3B GSQ-RCO (IQ3_XXS, 2 shards) | **no forward engine** (flow stages missing) | b13413 supports qwen4exp; local r69: 0.45 tok/s, prompt 1.08 t/s, ` Paris.` | **not working yet; not comparable** |',
 '',
 'Notes: Muse block-major q1b is bit-identical; `INF_MUSE_TILED=0` old many path unchanged. qwen35moe grouped fix: `moe_group_down_iq.comp` IQ3_XXS layout; `INF_Q35MOE_GROUP=0` restores per-token. Qwen3-30B-A3B measured with b13413 `-ngl 99 -t 8`; qwen35moe with b13413 `-ngl 99 -t 8 -c 4096 --no-warmup -no-cnv`. Qwen4 reference run is CPU-bound on 8 GB VRAM and has no saved ids/logits; see `docs/QWEN4_BRINGUP_PLAN.md`. r/LocalLLaMA read via Wayback (`tools/ref/r81_reddit_scout.md`); GitHub repo `number782/inferdna2` (SHA-256).',
]
open(p,'w',encoding='utf-8',newline='').write('\n'.join(lines)+'\n')
print('stretch updated')
