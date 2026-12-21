### 2.67 Round 63: qwen35moe verify snapshot trimming (recurrent-only, no KV copy)

**Goal.** Snapshot/memory behavior for qwen35moe MTP verify: `verify_drafts`
copied the full hybrid state (used KV of all 10 full-attention layers + conv
and delta state of all 40 layers) before every verify step, even though only
the 30 recurrent layers need rollback and the KV cache is append-only.

**What landed** (`qwen35moe.rs` + `pub(crate)` snapshot helpers in `lib.rs`):
- **`snapshot_verify_state` / `restore_verify_state`**: header (20 B: magic
  `0x51525646`, pos, n_rec, conv_stride, delta_stride) + conv+delta regions of
  the 30 non-full layers only. KV cells are not copied: positions past the new
  `pos` are never read and the accepted prefix is replayed (deterministically
  rewriting the same K/V values), so rollback only needs recurrent state.
- `verify_drafts` uses the trimmed snapshot; `set_pos` rollback uses
  `restore_verify_state` and then replays the accepted prefix as before.
  Public `snapshot_state`/`restore_state` (session prompt cache) are unchanged.
- **Size at pos 54**: old 90,030,104 B (≈85.9 MiB: 2.2 MiB used KV + 3.9 MiB
  conv + 80.0 MiB delta for 40 layers) → new 65,863,700 B (≈62.8 MiB:
  30 × (96 KiB conv + 2 MiB delta)); **−27%** per verify step. At pos 1024
  old ≈130 MiB (KV 42 MiB) vs 62.8 MiB → −52%. Host allocation + GPU→host copy
  per verify drop accordingly; speed impact at p2 is small because verify is
  compute-bound.

**Validation.**
- `cargo build --release` clean; `cargo test --workspace` passes: engine 21,
  gguf 7, model 1, serve 4, tokenizer 1.
- MTP k4, 5-token prompt, 8-gen: ids exact `[11751,13,198,760,6511,314,9338,
  369]`, drafted 10 / accepted 7 (70.0%) — exercises rollback + replay with
  the trimmed snapshot; gen 1223.1 ms.
- MTP k4, p2 54-token prompt, 16-gen: ids exact `[561,3841,13477,37550,33075,
  888,279,15217,5388,1345,279,6797,7062,13569,4661,279]`, drafted 14 /
  accepted 14; prompt 4198.5 ms, gen 1308.1 ms.
- Dense `--spec off` 8-gen ids unchanged; `inferdna2 q4 <shard1>` exit 0
  (912/912 roles, 0 missing).

**Honest status / next.** MTP on qwen35moe is still at parity (sequential
target verify); this round reduces snapshot copy/memory only. Bigger wins need
batched MoE verify / grouped prefill or 64-bit cache offsets. qwen4exp
unchanged this round: all layer CPU refs done; remaining QSA GPU attention/
selection, GDN GPU, grouped MoE GPU, MTP, wiring.

'''
