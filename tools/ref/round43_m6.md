### 2.47 Round 43: preserve header-boundary snapshots across full reuse and prefix restores

**Bug.** After an identical-prompt request (which restores the prefill snapshot
and skips prefill entirely), `Session` cleared all boundary snapshots because no
new ones were captured. A following chat extension then found no snapshot at
the assistant-header LCP and reset to position 0, re-prefilling the whole
conversation. Similarly, restoring a snapshot at a mid-prompt header (multi-turn
chat) dropped boundary snapshots from the shared prefix.

**What landed (`Session::generate`).**
- Boundary snapshot selection now keeps old header-boundary snapshots whose
  position is `<= reuse` (the restored prefix) and only drops those beyond the
  restored point. When the full prompt is restored (`reuse == prompt.len()`),
  all boundary snapshots inside the prompt are preserved; the prefill snapshot
  itself still supplies the stored logits.
- After suffix prefill, preserved prefix boundaries are merged with newly
  captured suffix boundaries, sorted by position, deduplicated and capped at
  the last 4.
- Validation and debug behavior otherwise unchanged.

**Validation.** 3-turn chat `hi` → `What is 2+2?` → `And 3+3?`, then an
**identical repeat of turn 3**, then a 4th turn `And 4+4?` (greedy,
`/v1/chat/completions`, ctx 512):
- Qwen3.5-4B dense:
  - turn1: 0 cached / 13 new, 432 ms prompt; reply `Hello! How can I help you today`.
  - turn2: 9 cached / 29 new, 925 ms; reply `2 + 2 = **4**`.
  - turn3: 34 cached / 28 new, 899 ms; reply `3 + 3 = **6**`.
  - identical turn3: **62 cached / 0 new, 0 ms prompt**, 241 ms gen, same reply.
  - turn4 extension: **58 cached / 28 new, 904 ms prompt**; reply
    `4 + 4 = **8**` (without this fix the identical repeat would have cleared
    the boundary snapshots and turn4 would have reset: 0 cached / 86 new,
    ~2.6 s prompt).
- qwen35moe 35B-A3B:
  - turn1: 0 cached / 192 new, 11324 ms prompt; reply `Hi. What do you need?`.
  - turn2: 199 cached / 21 new, 1095 ms; reply `4.`.
  - turn3: 222 cached / 20 new, 940 ms; reply `6.`.
  - identical turn3: **242 cached / 0 new, 0 ms prompt**, 76 ms gen
    (26.5 tok/s), reply `6.`.
  - turn4 extension: **244 cached / 20 new, 912 ms prompt**, 88 ms gen; reply
    `8.` (would otherwise have reset to 0 cached).
- `cargo build --release` clean; tests pass (gguf 4, engine 5, serve 2,
  tokenizer 1).

**Notes.** Boundary snapshots still occupy host RAM (~70–95 MiB each at short
contexts; max 4 kept); preserving prefix boundaries can hold snapshots from
earlier turns, but the cap bounds memory. Snapshot selection still requires an
exact position match (end/prefill/boundary).

'''
