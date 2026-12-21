# Round 69 WIP handoff — grouped routed MoE for qwen35moe (UNVERIFIED; GPU wedged)

## Status at stop
- Round 68 (host arena/direct DMA) remains the last **verified** state:
  qwen35moe p2 54-token prompt 2214 ms (24.4 t/s), gen 41.5 ms/step (24.1 t/s),
  llama same-window read gap -30%, write +391%; ids exact; tests 24/7/1/4/1.
- The grouped routed-MoE implementation below is **opt-in and unverified**:
  `group_enabled` defaults **false** (`INF_Q35MOE_GROUP=1` enables). Default
  inference is the verified round-68 path.
- **The RX 6600M is wedged** and `target\release\inferdna2.exe` is locked by
  the stuck exited process, so even `cargo build --release` cannot replace the
  binary. `cargo check --release -p inferdna2-engine -p inferdna2-cli` passes.

## What went wrong (environment blocker)
- During a debug run (`INF_Q35MOE_PAIR_DBG=1`) the debug code copied FROM
  device buffers (`moe_h`, `moe_part`, `grp_act`, `grp_down`) that were created
  with usage `STORAGE_BUFFER|TRANSFER_DST` only — using them as copy sources
  is invalid Vulkan usage. The GPU hung; the process exited but stays as a
  driver zombie holding 6.43 GiB and the exe image.
- Hung/zombie PIDs (at stop): 10492 (main, 6.43 GiB), 6656 and 6412 (later
  `inferdna2 info` probes). `HasExited=True`, `Threads=1`; `taskkill /F` and
  `Stop-Process -Force` report access denied/no instance. Device restart
  (`pnputil /restart-device`) and installing a scheduled task need elevation;
  `sudo` is disabled. `Add-Type` ChangeDisplaySettings reset did not help.
- Two UAC consent prompts may be on the desktop: one from a `whoami` RunAs
  test (PID 17620 `consent.exe`) and one background job
  `pwsh-68e31a2caf4f497b` requesting:
  `pnputil /restart-device "PCI\VEN_1002&DEV_73FF&SUBSYS_0E361002&REV_C3\6&818BBAD&0&00000019"`.
  **Cancel both** (or approve the pnputil one), then reboot if needed.
- `target\release\inferdna2.exe` is locked until the zombies clear/reboot.
- Do NOT run further debug copies from storage buffers lacking TRANSFER_SRC.
  `alloc_f32` now adds TRANSFER_SRC (engine `lib.rs`), so future buffers are
  valid; the metadata buffers were deliberately changed to plain
  `HOST_VISIBLE|HOST_COHERENT` (see below).

## Grouped MoE implemented (unverified)
- New shaders:
  - `shaders/moe_group_gate_up_iq.comp`: grid `(out_dim=512, tiles)`, local 32.
    IQ2_S gate+up+SiLU; each workgroup handles one output row and ONE TILE of
    up to 4 routed (token,expert) pairs, dequantising the gate/up weight rows
    once per tile. Tile meta `[gate_off, up_off, pair_start, count]`;
    `pair_tok[pair]`; output `act_pair[pair][ff]`. Push: `[in_dim, out_dim,
    tab, tile_base]`.
  - `shaders/moe_group_down_iq.comp`: grid `(out_dim=2048, tiles)`, local 32;
    IQ3_XXS (`ty=2`) and IQ4_XS (`ty=4`); weights dequantised once per tile;
    output `down_pair[pair][hidden] = routing_weight * dot(act_pair, down_row)`.
    Tile meta `[down_off, pair_start, count, 0]`; `pw[pair]`. Push: `[in_dim,
    out_dim, tab, ty, tile_base]`.
  - `shaders/moe_group_reduce.comp`: grid `(hidden/64, m)`, local 64;
    `bx[t][i] += sum_{j=0..7} down_pair[tok_pair[t*8+j]][i]`.
- `inferdna2-kernels`: new fields + creation:
  `moe_group_gate_up_iq` (32, 5 bindings, push 16), `moe_group_down_iq`
  (32, 5, 20), `moe_group_reduce` (None, 3, 8).
- `qwen35moe.rs`:
  - Buffers/fields: `grp_act` `[128*512]`, `grp_down` `[128*2048]` (device),
    metadata host-visible plain coherent: `grp_tm`, `grp_tm_down` (128*4 u32
    each), `grp_pt` (128 u32), `grp_pw` (128 f32), `grp_tp` (128 u32) with
    persistent mapped pointers; sets `set_ggu`, `set_gdn`, `set_gred`.
  - `resolve_experts_batch(l, experts)`: LRU resolve for a unique-expert
    batch; returns slot bases + misses (i, abs_slot, expert id).
  - `plan_grouped_moe(l, sel_ids, sel_ws)`: groups `(t,j)->expert`, BTreeMap by
    expert; partitions groups into batches of <= `cache_cap` unique experts;
    splits each group into tiles of at most `INF_Q35MOE_GRP_TILE` (default 4,
    clamp 1..4); builds group-major `pair_tok/pair_w` and `tok_pair[t*8+j]`,
    `gate_meta`/`down_meta` with absolute cache-slot gate/up/down offsets.
    Returns None if >128 pairs/tiles.
  - `upload_group_plan`: CPU copies metadata/pairs into the mapped host
    buffers before the layer command.
  - `record_grouped_moe`: per batch: compute→transfer barrier (batch>0),
    DMA misses from arena (`3 cmd_copy_buffer`) + transfer→compute barrier
    (SKIPPED if misses empty — correct, slots already resident), gate_up
    dispatch, barrier, down dispatch, barrier; then reduce dispatch. All in
    ONE submit per layer/chunk.
  - `forward_batch_chunk`: if `group_enabled && use_arena && m>1`, plan then
    reset/begin, upload, record, submit_wait; else existing per-token path
    (arena or staging). `group_enabled` default false: set
    `INF_Q35MOE_GROUP=1` to enable.
  - Timing: planning counts as `t_stage`; reset+upload+record+wait as `t_ffn`.
  - **Metadata visibility fix (unverified)**: first trials created metadata
    with `alloc_f32(..., true)` = `HOST_VISIBLE|HOST_COHERENT|HOST_CACHED`.
    Grouped run completed fast but output was wrong from token 0 (layer0 bx
    checksum far from per-token: t0 sum 0.0019 vs 1.6225), consistent with
    shaders seeing stale/zero metadata (writes stuck in CPU cache). `moe.rs`
    deliberately uses plain `HOST_VISIBLE|HOST_COHERENT` (write-combined,
    uncached) for host-written group metadata. Constructor now creates the 5
    metadata buffers that way (no HOST_CACHED). Needs GPU verification.

## First (invalid-output) timing, not a result
Before the metadata fix, with HOST_CACHED metadata and grouping default on:
prompt 1927.5 ms (28.0 t/s), ffn 775 ms/chunk-sum vs 1044 ms arena per-token
(chunk0 389 vs 457; chunk1 175 vs 253; chunk2 149 vs 245; chunk3 61 vs 88),
gen 637.5 ms (25.1 t/s). Output ids were WRONG after 9 tokens (layer0 hidden
already wrong). Do not cite these as speedup; they only bound the potential.

## Verification plan once GPU is back
1. Reboot / approve `pnputil` restart; cancel UAC prompts; confirm no
   `inferdna2` zombies and `Get-Counter '\GPU Adapter Memory(*)\Dedicated Usage'`
   no longer has stale inferdna2 entries. `cargo build --release` must
   succeed (binary lock released).
2. Correctness first (opt-in):
   - `INF_Q35MOE_GROUP=1 inferdna2 run <qwen35moe> --prompt 'The capital of
     France is' --raw --max-new 8 --token-ids` -> ids must be
     `[11751,13,198,760,6511,314,9338,369]`.
   - p2 54-token 16-gen -> ids
     `[561,3841,13477,37550,33075,888,279,15217,5388,1345,279,6797,7062,13569,4661,279]`.
   - If still wrong: isolate gate/up vs down/reduce with a SAFE pair test
     (copy sources must have TRANSFER_SRC; `alloc_f32` now includes it) or
     compare CPU reference; also double-check metadata visibility by binding
     device-local copies uploaded through transfer commands.
   - If ids correct: check MTP k4 p2 (target prefill token fallback uses
     per-token, so unchanged), short prompt, dense unaffected.
3. Benchmark (`INF_Q35MOE_GROUP=1` vs `0`) with `QWEN35MOE_PROF=1`, same
   window; expect prompt 2214 -> roughly 1.7-1.9 s (ffn ~1.04 s -> ~0.5-0.7 s)
   and decode unchanged (~41.5 ms/step). Also vs llama same window.
4. If verified, make grouping default on, update capabilities card
   (`moe.expert_staging` / schedule notes), M6 §2.73 Round 69 + flags §2.74,
   README rounds 1-69, ARCHITECTURE, REQ/PLAN, STRETCH_STATUS, validation,
   handoff; run workspace tests (expect engine 24 etc).

## Files touched this WIP
- `shaders/moe_group_gate_up_iq.comp`, `moe_group_down_iq.comp`,
  `moe_group_reduce.comp` (new)
- `crates/inferdna2-kernels/src/lib.rs` (3 fields/create)
- `crates/inferdna2-engine/src/lib.rs` (`alloc_f32` adds TRANSFER_SRC)
- `crates/inferdna2-engine/src/qwen35moe.rs` (buffers/sets, plan/resolve/
  upload/record, batch integration, opt-in env, metadata plain coherent)
- Cleaned all temporary debug blocks (PAIR_DBG, GRP_DBG, DUMP).
- Docs not yet updated for round 69 (unverified).
