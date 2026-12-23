# Round 111 handoff — Qwen4 prompt-prefix reuse via full-state snapshots (option 4)

Fourth item of the approved 1→5 sequence; follow-up to round 110
(`round110_handoff.md`, `088601f`). Qwen4 previously forced `reuse = 0` in
`Session` (full prompt replay every call; `cached_tokens=0`).

## What changed
- `qwen4_gpu.rs`:
  - `snap_buf: Option<Buffer>` reusable host-visible staging buffer (host-cached,
    fallback coherent; `ensure_snap` sizes it to `max(16 MiB, largest region)` so
    the 30 GDN delta layers batch several per submit).
  - `supports_snapshot()`: GPU MoE path + GPU QSA state (host-fallback modes
    `INF_QWEN4_HOST_MOE`, `INF_QWEN4_HOST_QSA`, `INF_QWEN4_GPU_TRACE`, `INF_QWEN4_GPU=0`
    keep full replay).
  - `snapshot_state(tokens)` / `restore_state(data)`: Q4SN v1 format —
    16-word header (magic/version/pos/n_tokens/n_layer/qsa_n/ctx/kvw/fmt/
    maxpools/n_gdn/conv_bytes/delta_bytes/ple_bytes), token ids, then device
    regions: GDN conv + delta per recurrent layer (only the 30 GDN layers; 40
    layer slots exist), PLE conv history, QSA K/V history cells `0..pos`,
    completed pooled blocks (`0..pos/4`) + the full 4-cell raw ring for every
    QSA layer. Layout/ctx/format/bytes are validated on restore; restore writes
    via staging + transfer→compute barrier.
- `qwen4_cpu.rs`: `supports_state_snapshot`, `snapshot_state` (captures
  `tokens`), `restore_state` (restores `tokens`, clears `last_logits`),
  `prefill_with_snapshots` (steps suffix tokens and snapshots at the requested
  suffix counts). Host `gdn`/`qsa`/`ple_hist` are unused in the GPU path; GPU
  GDN/PLE/QSA state is what gets snapshotted.
- `runner.rs`: Qwen4 arms for `supports_state_snapshot`, `snapshot_state`,
  `restore_state`, `prefill_with_snapshots`.
- `session.rs`: removed the `Qwen4 => reuse = 0` special case. Generic snapshot
  reuse now applies (boundary headers/periodic points, prefill snapshot at
  `prompt.len()` with logits for full reuse, end snapshot after generation).

## Snapshot cost / size
- GDN delta state = 30 layers x 2 MiB = **60 MiB** + conv 2.9 MiB; PLE hist
  ~0.1 MiB. QSA K/V adds `2 * qsa_n * pos * kvw * 4` (q8: 11.5 KiB/token; f16:
  20 KiB/token) + pooled ~5 KiB/token; ctx 16384 full prefix ≈ 188 MiB q8.
- At pos 17/64/93: snapshot **66.4-67.4 MiB**; save **~40 ms** (was 56 ms with
  2 MiB staging), restore **~15 ms** (`INF_SNAP_DEBUG=1` logs save/restore).
- `end snapshot` is taken after `decode_ms` is measured, and `prefill snapshot`
  after `prefill_ms` → benchmark timing fields unchanged; one-shot `run` wall
  grows ~80-120 ms.
- Session keeps prefill + end + up to 8 boundary snapshots: short chat a few
  hundred MiB host RAM; a 16k-context full snapshot ~270 MiB.

## Validation (serve, Qwen4 q8, ctx 4096, temp 0, INF_SNAP_DEBUG=1)
- Turn1 prompt 17 tokens → 8 gen, `"The capital of France is **Paris**."`,
  1199 ms total. **Repeat identical prompt**: restore prefill snapshot pos=17
  (15.9 ms) → `cached_tokens=17`, prompt 0 ms, total **315 ms**, same content.
- Turn2 (same user, assistant answer, new user "The capital of Germany is"):
  restore **pos=13** boundary snapshot (assistant-header boundary; generated
  content re-encodes to different token ids so LCP stops at 13) → 27 new
  tokens, prompt 921 ms, total 1256 ms, `cached_tokens=13`, content
  `"The capital of Germany is **Berlin**."` — identical to a fresh server's
  single full-replay request (40 tokens, prompt 1716 ms, total 2057 ms).
- Long-prefix turn (user1 ~63 tokens, 68-token prompt): turn2 restore **pos=64**
  (exercises QSA K/V cells 0..64 + 16 pooled blocks + raw ring + GDN/PLE):
  `cached_tokens=64/90`, 26 new tokens, total **1060 ms** vs fresh full replay
  **3400 ms**, content `"Rome."` identical (`reuse == fresh: True`).
- Short-context logits/ids unchanged by snapshot support: 17.572979 /
  16.172733 / 16.088610, ids `[11751,13,561,6511,314,9338,369,11751]`;
  48-gen 32.5 ms/step, prompt 284.4 ms.
- `cargo test --release --workspace`: engine 45 + 13 ignored, gguf 7, model 1,
  serve 6, tokenizer 2.

## Limits / next
- `cached_tokens` for multi-turn chat stops at the assistant-header boundary
  when the re-tokenized assistant text differs from the generated token ids
  (13/40 in the short test; 64/90 in the long test); identical prompts get full
  reuse. Matching generated ids in the serve history would need the server to
  keep token ids alongside messages (possible follow-up).
- GDN snapshots dominate size/time (63 MiB, ~40 ms) even at tiny prefix; if
  chat latency matters, a GDN-only device-side pin or compressed delta copy
  could shrink it.
- Restores at non-multiple-of-4 positions are covered (pos 13/17/64); sparse
  (>2051) prefix restore uses the same cells/pool path (not separately timed;
  full prefix replay at 2058 was validated in round 110).
- Femto-mini phase 1 (option 5) is now the only remaining item in the sequence.
