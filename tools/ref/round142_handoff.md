# Handoff — goal round 5/16: Dory 2.0 optional follow-ups complete (batched prefill, snapshots/prefix reuse, Session extras)

State: **Dory deliverable complete + all optional follow-ups landed** (this round's commit on top of `6dd46bf`). No blocker. Round 4 (`6dd46bf`) completed the deliverable; this round adds:

- **Batched long-prompt prefill** (`dory2_gpu.rs` + 3 GDP batch shaders + broadcast elem ops): layer-major GEMMs, batched RMSNorm/FiLM/adapter/gate/state/MLP/attention-projection ops, batch GDP conv/delta/gnorm kernels, per-token attention append/attend only. Long prompts (>16 tokens) auto-select int8-dot GEMMs (Q8_K activations); short prompts keep the oracle-validated f32/token path. Synthetic pp512 L4: token **24.85 s** → batch f32 **8.66 s** (2.87×) → batch int8 **3.93 s** (6.32×; ~4.3× vs prior oracle pp512 estimate ~17 s, not re-run).
- **Full-state snapshots + prompt-prefix reuse** for Dory GPU (used KV rows per slot + GDP delta state + conv history + pos; `INF_DORY_SNAPSHOT=0` disables). Engine self-test: resume/decode restore exactly (max 0.000000 logits). Chat turn 2 reuses 27 tokens (restore 12.5 ms); serve 617-token prompt: first 5.79 s, **identical repeat 0.22 s**, **634-token prefix extension 1.02 s**.
- **Session extras** (`--loops`/`--dory-gpu`/`--dory-cpu` for chat/serve/bench/calibrate; bench/calibrate smoke; tools + `json_object`/`json_schema` e2e on Dory serve; sampling determinism probes + parity limits doc).

Reports: `round142_report.md` (this round detail), `round141_report.md`/`round141_handoff.md` (phase 3 deliverable), `round140_report.md`, `round139_report.md`; extras evidence `tools/ref/scan_work/dory_gpu/extras_report.md`, `extras_summary.json`, `sampling_notes.md`; logs under `tools/ref/scan_work/dory_gpu/`.

## Key numbers

| item | result |
|---|---|
| short oracle validation (`dory2_gpu_validate`, final build) | ids/oracle: P1_L1 3/16 (fragile step 3), P1_L2 16/16, P1_L4 7/16 (fragile step 7), P2_L1 1/16 (fragile step 1; CPU 16/16), P2_L2 16/16, P2_L4 16/16; prefill 0.10–0.11 / 0.15 / 0.23–0.25 s (P1, token path) and 0.11–0.12 / 0.16–0.17 / 0.26–0.28 s (P2, f32 batch); decode ~22–23 / 32 / 50 ms/tok |
| `last_loop` | P1_L2, P1_L4, P2_L2, P2_L4 all **16/16 exact** (token path; batch disabled for `last_loop`) |
| pp512 synthetic L4 | token 24.85 s; batch f32 8.66 s (2.87×, max 0.003/rms 0.0006 vs token, ids equal); batch int8 3.93 s (6.32×, rms 0.124 vs token, first 4 ids equal) |
| snapshots | save ~33 ms @53 MB / ~60 ms @90 MB; restore 12.5–20 ms; L1 pos16 snapshot 20.6 MB; L4 pos20 52.8 MB; L4 pos617 89.5 MB; restore/resume logits max 0.000000; `prefill_with_snapshots` segmented resume max 0.0009 |
| chat L4 (`Hello` → `How are you?`) | turn1 prompt 20 tok 373 ms (306 ms snapshots off); turn2 45 tok: **27 cached, 18 new, 508 ms** on (restore 12.5 ms) vs 0 cached/45 new 354 ms off (fast int8 full replay); outputs identical; INF_DORY_SNAPSHOT=0 verified |
| serve L4 | `verify_extras.py` 20/20 booleans true; JSON schema 2.16 s; tools 3.35 s; 617-token prompt 5.79 s → identical 0.22 s → 634-token prefix 1.02 s |
| tests | `cargo test --release --workspace`: **210 passed / 0 failed / 37 ignored**; new ignored: `dory2_gpu_gemm_debug`, `dory2_gpu_batch_debug`, `dory2_gpu_layer_debug`, `dory2_gpu_longprompt`, `dory2_gpu_snapshot` |

## Knobs (new/changed)

- `INF_DORY_BATCH` (default on; `0` = token-by-token), `INF_DORY_BATCH_M` (16), `INF_DORY_BATCH_MIN` (8; batches only chunks ≥ this), `INF_DORY_BATCH_INT8` (`0` force f32, `1` force int8, unset = auto int8 for prompts >16 tokens, f32 for short).
- `INF_DORY_SNAPSHOT=0` disables Dory GPU snapshots/prefix reuse (full replay; default on). Session knobs: `INF_SNAP_DEBUG=1`, `INF_SNAP_STRIDE` (16), `INF_SNAP_MAX` (48), `INF_SNAP_CACHE_MIB` (2048), `INF_SNAP_DIR`.
- Existing: `INF_DORY_LOOPS`, `INF_DORY_KV_MODE=per_loop|last_loop`, `INF_DORY_GPU`, `INF_DORY_CTX`, `INF_DORY_Q8K`, `INF_DORY_GEMV_R4`, `INF_DORY_R4_MIN`.

## Commands

```powershell
$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe'; cargo build --release -p inferdna2-cli -j 4
cargo test --release --workspace -j 4
python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture
$env:INF_DORY_KV_MODE='last_loop'; $env:INF_DORY_CASES='P1_L2,P1_L4,P2_L2,P2_L4'; python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture
python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_snapshot -- --ignored --nocapture
$env:INF_DORY_LONG_N='512'; $env:INF_DORY_LONG_GEN='4'; python tools\ref\scan_work\gpu_lock.py 600 -- cargo test --release -p inferdna2-engine --lib dory2_gpu_longprompt -- --ignored --nocapture
# chat/serve reuse
$env:INF_SNAP_DEBUG='1'; "Hello`nHow are you?`n/exit`n" | target\release\inferdna2.exe chat <dory.gguf> --loops 4 --max-new 8 --temp 0
target\release\inferdna2.exe serve <dory.gguf> --loops 4 --port 8099   # then python tools\ref\scan_work\dory_gpu\verify_extras.py
```

Model: `tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf`; oracle `tools\ref\scan_work\dory_oracle/`, CPU ref `dory_ref/`, extras scratch `tools\ref\scan_work\dory_gpu/`.

## Caveats for the next owner

1. **Auto-int8 long prompts**: >16-token prompts use Q8_K activation rounding; logits differ from the f32 trajectory at ~0.12 rms, still in the oracle/CPU band and greedy-stable on synthetic pp512, but not bitwise f32. Short prompts stay f32/validated. Forcing `INF_DORY_BATCH_INT8=1` on P2_L1 changes its CPU match (16/16 → 10/16; oracle prefix 1/16 unchanged); avoid forcing for oracle-fidelity short runs. `INF_DORY_BATCH_INT8=0` gives full f32 batch (2.87× pp512).
2. **Snapshot memory/time**: GDP state is f32 (exact) and dominates short-context snapshots (~52 MB L4); snapshots cost ~33–60 ms to save and ~12–20 ms to restore. Short chats can be slightly slower with snapshots on than fast int8 full replay; long contexts/repeated prompts win big. Cache is bounded by `INF_SNAP_CACHE_MIB`; disable with `INF_DORY_SNAPSHOT=0`.
3. **Debug harnesses** remain as ignored tests in `dory2_gpu.rs` (`debug_stage`, `debug_stop_layer`, `debug_row` fields are test-only; default 0). No production path sets them.
4. `last_loop` never batches (shared KV slots make layer-major order inequivalent); snapshots work there via token-segment prefill.
5. No speculative decoding/draft for Dory; `calibrate` stays MoE-only; only the niruai Q4_K_M pack is accepted.
6. Never commit untracked user/prior files `stock-dory-basalt-ada-handoff-eOnoes.md`, `tools/ref/pyroclast_research.md`; scratch `tools/ref/scan_work/` is gitignored.
