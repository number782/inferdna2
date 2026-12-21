# Round 68 handoff — qwen35moe host-imported expert arena + direct DMA

## What landed (inference speedup)
- `crates/inferdna2-engine/src/qwen35moe.rs`:
  - At load (after expert-cache allocation, before IQ table init): copy all
    expert tensors (`blk.*.ffn_{gate,up,down}_exps.weight`, 40×3=120, 10.35 GiB)
    into VirtualAlloc'd RAM and import via `vk.import_host_buffer`
    (`VK_EXT_external_memory_host`); 120/120 imported, ~5.2 s load. Prints
    `[qwen35moe] expert arena ...`.
  - `INF_Q35MOE_ARENA=0` forces the old mmap->HOST_CACHED staging path.
    If VirtualAlloc/import fails, engine automatically falls back to staging
    (clears/drops arena buffers, frees host pages, `use_arena=false`).
  - Staging buffers are preallocated **before** the expert cache (so a tight
    VRAM budget can't strand them); `stage_experts` only resolves LRU slots
    and returns `(i, abs_slot, expert_id)`; `append_ffn` copies misses directly
    from arena to VRAM slot with 3 `cmd_copy_buffer` calls per token
    (gate/up/down). `INF_Q35MOE_ARENA=0` branch copies from staging as before.
  - Cache headroom cap: before `expert_buf` allocation, cap slots against
    `vk.device_memory_budget()` free (`budget - usage - headroom`), headroom
    `INF_Q35MOE_HEADROOM_MB` (default 1024). Logs `[qwen35moe] cache cap N -> M
    slots (budget free X GiB, leave Y MiB headroom)`. Reason: at 98 slots
    (4055 MiB) + resident 2036 MiB + KV/state + desktop VRAM (~0.8 GiB) a
    later 11 KiB IQ-table upload staging allocation failed
    (`vkAllocateMemory ... type=1`); 86 slots (3559 MiB) leaves ~1 GiB and is
    reliable. On an idle GPU `INF_Q35MOE_HEADROOM_MB=0` allows 92–98 slots.
  - `MoeBatch`/MTP unchanged; MTP has its own staging.
- `capabilities.rs` `moe.expert_staging` card updated; flow rerun.
- Docs: M6 §2.72 Round 68 + flags §2.73 + round log; README rounds 1–68;
  ARCHITECTURE ADR-11; REQUIREMENTS/IMPLEMENTATION_PLAN; STRETCH_STATUS §6;
  m6_validation; this handoff.

## Measurements (same window, GPU idle, desktop ~0.8 GiB VRAM; 86 slots both)
Commands:
```
$p2=(Get-Content tools\ref\bench_p2.txt -Raw).Trim()
$env:QWEN35MOE_PROF='1'; .\target\release\inferdna2.exe run `
  'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf' `
  --prompt $p2 --raw --max-new 16 --token-ids
```
- staging (`INF_Q35MOE_ARENA=0`): prompt **2923.7 ms** (18.5 t/s), gen
  **968.0 ms** (16.5 t/s, 60.5 ms/step); profile chunks 1020.1/755.1/730.2/316.6
  (attn 287/288/289/164; stage 610/317/281/87; ffn 658/443/418/141).
- arena default: prompt **2173.9 ms** (24.8 t/s), gen **652.7 ms** (24.5 t/s,
  40.8 ms/step); repeat **2213.8 ms / 663.4 ms** (41.5 ms/step).
  Profile: 749.1/543.9/536.5/252.1 (attn 288/288/288/163; stage ~0.5;
  ffn 457/253/245/88).
- arena vs staging: **-25.6% prompt (1.34×), -32.6% decode (1.48×)**.
- vs round 66 (2887 ms prompt / 59.1 ms step, 98 slots staging):
  **-23.3% prompt (1.30×), -29.8% decode (1.42×)** despite 86 vs 98 slots.
- llama.cpp b13413 same window (`tools\ref\r72_llama_q35moe.out`):
  load 8468 ms, prompt eval 1557.6 ms/54 (34.67 t/s), eval 3054.7 ms/15 =
  203.65 ms/tok (4.91 t/s), total 4621 ms. Ours vs llama: read **1.40×
  slower → gap -30%** (round 66 -49%), write **4.9–5.0× faster (+391%)**.
  Note llama write varied across windows (203.65 ms/tok now vs 169.8
  earlier); always report same-window ratios.
- Remaining read cost: attention ~1.03 s (10 full layers × 4 chunks) +
  per-token routed FFN ~1.04 s. Grouped MoE is the next lever.

## Correctness
- p2 16-gen ids exact `[561, 3841, 13477, 37550, 33075, 888, 279, 15217, 5388,
  1345, 279, 6797, 7062, 13569, 4661, 279]`.
- short prompt 8-gen ids exact `[11751, 13, 198, 760, 6511, 314, 9338, 369]`.
- `--spec mtp --spec-k 4` p2 16-gen ids exact, drafted 14 / accepted 14
  (prompt token-fallback 2629.5 ms, gen 908.0 ms; MTP staging separate).
- Forced cache 3840 + headroom 0 → 92 slots, arena loaded, prompt 2201.5 ms
  (ids prefix exact).
- Workspace tests: build clean; engine 24, gguf 7, model 1, serve 4,
  tokenizer 1. Dense qwen35 path untouched.
- Logs: `r72_ab_arena{0,1}.txt`, `r72_p2_cap3.txt`, `r72_final.txt`,
  `r72_mtp.txt`, `r72_short.txt`, `r72_probe_mb*.txt`, `r72_probe_c*.txt`,
  `r72_fallback.txt`, `r72_flow_q35moe.txt`, `r72_llama_q35moe.out`,
  `r72_build.err`, `r72_test.err`.

## Environment caveats
- Desktop VRAM use fluctuates a lot (Afallon/Chrome: dedicated 0.8–4.0 GiB).
  Some earlier probes failed/timed out or gave slow attn (790 ms/chunk) while
  the desktop was using VRAM; all reported numbers above are the quiet-window
  A/B. `VK_EXT_memory_budget` returns budget 7.21 GiB; usage is process usage
  (system VRAM not included), hence the 1 GiB headroom rule of thumb.
- Host arena adds ~5.2 s to process load and 10.35 GiB host RAM (fits 96 GB).
- `INF_Q35MOE_ARENA=0`: staging fallback (tested). Import-failure fallback is
  coded but not exercised (would need forced import failure); it frees/drops
  arena buffers before VirtualFree and continues with staging.

## Next steps
1. **Grouped-by-expert routed MoE for qwen35moe** (main remaining read lever):
   - Reuse `moe.rs` grouped pattern (`gather_rows` + grouped IQ GEMM +
     `moe_group_accum`); `gemm_iq2s_n64` already handles IQ2_S (`ty=1`),
     `gemm_iq3x_n64`/`gemm_iq4xs_n64` handle down.
   - Now that staging CPU copy is gone, either:
     (a) build token→expert group lists per layer/chunk (16 tokens × top-8 =
         128 pairs; ≤16 members/group), enlarge staging/arena direct copies
         per unique expert, and run grouped pieces into pair buffers +
         `moe_group_accum`; or
     (b) write multi-token grouped kernels per expert-tile (grid `[out, group]`)
         to avoid `gemm_iq*_n64`'s 8-WG small-group under-occupancy.
   - Simpler first step: current per-token path is now 457/253/245 ms ffn per
     chunk; grouped can cut weight/dequant work (~2.7× chunk0, ~4.8× whole
     prompt) → target ffn ~0.45–0.65 s.
2. Batched attention (~1.03 s): BF16 batched GEMM / fused projections or
   larger GEMM tiles; qwen35moe attention is 10 full layers Q6_K.
3. MTP-active prefill batch path (currently token fallback; prompt 2629 ms
   under `--spec mtp` vs 2214 ms batch).
4. Then runtime extraction + qwen4exp recipe (unchanged direction).
