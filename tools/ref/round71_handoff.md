# Round 71 handoff — Muse prefill shared-decode kernel + KV snapshots/prefix reuse

Follow-up to `tools/ref/round70_handoff.md` (round 70 = reference text decoder
backend). Round 71 keeps all round-70 behavior and adds two things.

## What landed
- **Prompt kernel** (`crates/inferdna2-engine/src/muse_cpu.rs`):
  - `iq3xxs_dot_q8k_many_avx2(row, xs: &[&Q8K], out)` for 1..=16 tokens:
    decodes each 256-weight block's four 64-weight groups once into stack
    vectors (grid LUT, sign LUT, scales), then loops tokens: load q8, sign,
    `maddubs`+`madd`, add into an int32 sum vector, convert to f32 and FMA into
    a per-token `__m256` accumulator with `d_iq3*d_q8`; one `hsum` per row/token
    at the end.
  - `gemm_iq3xxs_batch` uses it for 16-token groups (remainder single token).
    `INF_MUSE_M4=1` selects the round-70 4-token kernel for A/B. Decode path is
    unchanged (`forward_one` single-token memory-bound GEMV).
  - Unit test `iq3xxs_avx2_matches_scalar` additionally checks the many kernel
    against 7 independent single dots (all pass).
  - Rejected variant (documented so nobody repeats it): pre-applying signs to
    weights, XOR-shifting q8 to unsigned and folding `128*sum(weights)` into a
    correction was 9.4–9.6 s on p2 vs 7.1–7.8 s — slower due to extra decode/
    stack/correction work; reverted.
- **Snapshots / prefix reuse**:
  - `MuseCpu::snapshot_state()` → `MUSE` + pos u32 + max_ctx u32 + for each
    layer/KV-head the K then V prefix `[0..pos][128]` as raw f32. Size =
    106,496 B/token (~104 KiB; 15.1 MiB at 142 tok, ~416 MiB at 4096 K+V).
  - `MuseCpu::restore_state(data)` validates magic/ctx/size, copies prefixes
    back, sets `pos`; `prefill` refactored into `check_prefill` +
    `prefill_segment`; `prefill_with_snapshots(ids, snap_after)` splits the
    suffix at offsets, prefills each segment with the normal batched chunks,
    returns `(absolute pos, snapshot)` for requested points.
  - `runner.rs`: `supports_state_snapshot` true for `Runner::MuseCpu`;
    `snapshot_state`/`restore_state`/`prefill_with_snapshots` arms; error text
    updated.
  - `session.rs`: snapshot path enabled when the runner supports state
    snapshots (`let hybrid = qwen35|qwen35moe || runner.supports_state_snapshot()`);
    `assistant_header_ends` takes `arch` and uses `<|start|>assistant` for
    Muse (strips GPT-2 BOS from the encoded marker), ChatML
    `<|im_start|>assistant\n` unchanged for qwen.
  - `capabilities.rs`: Muse `state.snapshot` → Fast; `state.kv` note corrected
    to ~208 MiB per K/V (~416 MiB K+V) at 4096; `flow` now only has vision +
    DFlash2 gaps.
- **Docs**: README rounds 70–71 + updated Muse paragraph; M6 §2.75 + status +
  round log; STRETCH §7; REQUIREMENTS/IMPLEMENTATION_PLAN round 71; ARCHITECTURE
  ADR-12; ENGINE_FLOW §4b; m6_validation round 71; this handoff.
  `round70_handoff.md` KV size line corrected to 208 MiB/K,V (416 MiB total).

## Measurements (same window, 16 threads default, greedy)
- **A/B prefill kernel**, p2 55-token prompt, `--max-new 1`, interleaved:
  - many: 7822.1 / 7082.5 / 7313.4 ms (median **7822.1 ms**, 7.0–7.8 t/s)
  - M4: 10000.4 / 9458.9 / 9422.6 ms (median **10000.4 ms**, 5.5–5.8 t/s)
  - → **1.28x / -21.8%**. Final p2 16-gen run prompt **7269.7 ms** (7.6 t/s),
    gen 7362.8 ms for 16 (~490 ms/forward; CLI avg 460.2).
  - short 6-token prompt **1383.5 ms** (4.3 t/s), 8-gen gen 3446.3 ms
    (~492 ms/forward; CLI avg 430.8), ids exact.
  - round-70 baselines for reference: p2 prompt 9089 ms, short prompt 1696 ms,
    p2/short ids identical.
- **Snapshot / prefix reuse** (serve, `INF_SNAP_DEBUG=1`):
  - identical prompt "The capital of France is" (6 tok): first prompt 1584 ms,
    save pos6 0.1 ms (638,988 B); second restore 0.1 ms, **6 cached / 0 new /
    0 ms prompt**, same text, wall 1612 vs 3189 ms.
  - extended prompt (13 tok sharing first 9): restore pos9, **9 cached / 4 new
    / 873 ms prompt**, same continuation.
  - chat 3 turns (`Hello` / `How are you?` / `What is 2+2?`, max_tokens=4):
    turn1 142 new → 20.5 s prompt (wall 22.1 s); turn2 **142 cached / 21 new**
    → 3.68 s prompt (wall 5.34 s); turn3 **163 cached / 24 new** → 3.57 s prompt
    (wall 5.24 s). Saves 2.6–3.8 ms, restores 1.4–1.6 ms per snapshot.
  - multi-turn text stays the model's reasoning stream
    (`to=self<|message|>...`); longer 24-token round-70 run was coherent.
- **Flow**: 10 text-decoder steps fast; gaps only `vision` and `dflash2`.
- **Tests**: `cargo test --release --workspace` pass: engine 28 (same 4 Muse
  unit tests), gguf 7, model 1, serve 4, tokenizer 1.

## Remaining gaps / next
1. **Prompt compute still 2.5–2.7x behind llama CPU tiled GEMM** (7.1–7.8 s vs
   2.87 s for 55 tok). Our many kernel ~0.5–0.6 TFLOPS vs llama tiled ~1.1
   TFLOPS. Next: port a tiled int8 microkernel (16 rows x 16 tokens x K tile,
   pre-unpacked weight/activation tiles, register accumulators) or a wider
   M8/M16 register tile. Decode already ~memory bound (~490 vs 398 ms/forward).
2. **Vision**: `S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf` is a CLIP vision
   encoder (arch `clip`, 810 tensors, 3.67 GiB, 1.9B params): image 896,
   patch 14, hidden 1536, FF 8960, 50 blocks, 16 heads, spatial merge 2,
   projector `muse-glimmer-1.5` -> 6656. Not wired in inferdna2 (no image
   preprocessing/mtmd in repo); llama-mtmd-cli exists in tools for reference.
3. **DFlash2**: no Muse DFlash2 draft GGUF locally. `S:\qwen4\dflash-*` and
   `Qwen3.5-4B-DFlash-*` are other models. `tandem src/models/dflash2.cpp`
   expects a separate draft model with conv/selector metadata
   (`dflash_selector_rank`, `dflash_block_size`, `dflash_selector_top_k`,
   `dflash_conv_kernel_size/group_size`); target `muse-glimmer.cpp` exposes
   per-layer residuals via `LLM_KV_TARGET_LAYERS` for drafts. `--spec` stays
   rejected for Muse; `flow` reports `schedule.spec missing`.
4. Snapshots are in-process raw f32 only (no persistence/compression); at
   ctx 4096 each ~416 MiB and Session keeps up to `INF_SNAP_KEEP` (8) plus
   prefill/end snapshots; on low-RAM machines reduce `INF_SNAP_KEEP` or
   `INF_SNAP_STRIDE=0`. Raw layout assumes same arch/endianness/ctx on restore.
5. Round 69 qwen35moe grouped MoE untouched (`INF_Q35MOE_GROUP=1` opt-in,
   unverified; `tools/ref/round69_wip_handoff.md`).
6. Optional: snapshot tests as an integration test (serve smoke is manual);
   `muse_cpu.rs` has 4 unit tests (q8k, iq3/many/m4, q5k, q4k).

## Useful commands
- Build/tests: `cargo build --release 2> tools\ref\r75_build.err`;
  `cargo test --release --workspace *> tools\ref\r75_workspace_tests.txt`;
  Muse only: `cargo test --release -p inferdna2-engine muse_cpu`.
- p2 prompt: `$p2=(Get-Content tools\ref\bench_p2_trim.txt -Raw); .\target\release\inferdna2.exe run 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf' --prompt $p2 --raw --max-new 1 --temp 0`
- A/B kernel: same with `INF_MUSE_M4=1` (old) vs unset (many).
- Snapshots: `INF_SNAP_DEBUG=1`; serve on port 8096/8097/8098; inspect
  `[snap] save/restore ...` + `[serve] completion/chat ... cached/new`.
- Flow: `.\target\release\inferdna2.exe flow 'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'`.
- Kill serve: `Get-Process inferdna2 -ErrorAction SilentlyContinue | Stop-Process -Force` (only your own test process).

## Ref files (tools/ref/)
- `r75_workspace_tests.txt`, `r75_test_muse.txt`, `r75_build.err`,
  `r75_final_short.txt`, `r75_final_p2.txt`, `r75_ab_many_0..2.txt`,
  `r75_ab_m4_1..5.txt`, `r75_prompt_vacc*.txt`, `r75_prompt_signed*.txt`,
  `r75_serve_snap.{out,err}`, `r75_serve_chat2.{out,err}`,
  `r75_muse_flow.txt`, `r75_muse_gguf.txt`, `r75_mmproj_gguf.txt`.
- Round 70 evidence remains in `round70_handoff.md` and `r74_*` logs.
