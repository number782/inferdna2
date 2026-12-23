# Round 114: bring the capabilities/flow registry up to date for Qwen4, Qwen35-MoE
# and femto-mini (inkling2_loop), and extend probe_features/build_flow/render.
import re

P = 'crates/inferdna2-engine/src/capabilities.rs'
s = open(P, encoding='utf-8').read()


def rep(old, new, name=''):
    global s
    assert old in s, f'{name}: anchor not found: {old[:90]!r}'
    s = s.replace(old, new, 1)


# ---------------------------------------------------------------------------
# 1. Replace the non-Muse module cards (general + Qwen4 + Qwen35-MoE + femto).
# ---------------------------------------------------------------------------
start = s.index('pub fn module_cards() -> &\'static [ModuleCard] {')
muse_marker = '        // ---- muse-glimmer (text decoder CPU backend) ----'
end = s.index(muse_marker, start)
new_cards = '''pub fn module_cards() -> &'static [ModuleCard] {
    &[
        // ---- loader / tokenizer / embedding / head ----
        ModuleCard { capability: "loader.gguf", module: "GgufSet (split-GGUF mmap + tensor roles)", location: "inf-gguf / inferdna2-model", status: Status::Fast, formats: &[], arches: &[], notes: "auto-detects shards; validates tensor roles/config" },
        ModuleCard { capability: "tokenizer.gguf", module: "inferdna2-tokenizer (qwen3/qwen35/qwen4/inkling2/llama4/SPM pre + chat templates)", location: "crates/inferdna2-tokenizer", status: Status::Fast, formats: &[], arches: &[], notes: "GGUF Jinja (minijinja rewrites) + fallbacks; inkling2 template effort 0.9" },
        ModuleCard { capability: "embedding.token", module: "deq_row (Q4_K/Q5_K/Q6_K/Q8_0/IQ/...) + gemv", location: "qwen35moe.rs / moe.rs / qwen35.rs", status: Status::Fast, formats: &["BF16", "F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS", "IQ4_NL"], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "tied embeddings reuse this row dequant as lm_head" },
        ModuleCard { capability: "embedding.token", module: "BF16 token_embd row lookup into 4 mHC streams (GPU) + CPU ref", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &["BF16"], arches: &["qwen4exp"], notes: "emb/hid host-visible; GPU PLE/head mix; CPU ref agrees" },
        ModuleCard { capability: "embedding.token", module: "Q3_K row dequant + inverse Hadamard D(H z) + token_embd_norm (f32 CPU)", location: "femto_cpu.rs / femto_prism.rs", status: Status::Generic, formats: &["Q3_K"], arches: &["inkling2_loop"], notes: "inverse-only token_embd (193 folded + 1 inverse); CPU reference" },
        ModuleCard { capability: "head.lm", module: "out_norm + gemv (Q4_K/Q5_K/Q6_K/Q8_0)", location: "shared dispatch_gemv", status: Status::Fast, formats: &["Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16"], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "greedy/sampling helpers reusable" },
        ModuleCard { capability: "head.lm", module: "output_hc mix (mhc_head_mix + final norm) + Q6_K GPU GEMV + tanh softcap 30 + unpad 200058", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &["Q6_K"], arches: &["qwen4exp"], notes: "GPU head; CPU ref agrees" },
        ModuleCard { capability: "head.lm", module: "folded Q3_K output head + tanh softcap 30 + slice 200058 (f32 CPU)", location: "femto_cpu.rs", status: Status::Generic, formats: &["Q3_K"], arches: &["inkling2_loop"], notes: "folded output.weight; CPU reference" },
        // ---- residual / hyper-connections / depth mix ----
        ModuleCard { capability: "residual.plain", module: "residual add (dispatch_add / fused moe_reduce_residual)", location: "shared + moe.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "residual.hyper", module: "mHC mix/combine: mhc_norm -> down/lo/up/mixed + sigmoid-gated combine (GPU pipelines + CPU ref)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "4 streams, low-rank 256, 1/hc scale; GPU-resident norms; head mHC mix" },
        ModuleCard { capability: "residual.depth", module: "depth-attention residual mix: norm(blocks) bank + block-start push (no attn add) + cross-pass control", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "attn_res block 6; 3 mix queries; CPU reference" },
        // ---- PLE ----
        ModuleCard { capability: "embedding.ple", module: "PLE layer 1: Q8_0 n-gram table rows + key/value projections + gate/norm/conv + 4-stream inject (GPU + CPU ref)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &["Q8_0", "BF16", "F32"], arches: &["qwen4exp"], notes: "16 heads x 128, ngram 3, eos 248044; 288 KiB conv history; 20.3 GiB table" },
        // ---- attention / mixers ----
        ModuleCard { capability: "attn.full", module: "gemm_q4/q5/q6/iq + q35_qprep/kprep/vstore/attn", location: "qwen35.rs Batch / qwen35moe.rs MoeBatch", status: Status::Fast, formats: &["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL", "BF16", "F32"], arches: &["qwen35", "qwen35moe", "qwen3", "qwen3moe", "ernie4_5-moe"], notes: "GQA, f32 KV, partial RoPE 64 dims; IQ3_S fallback for attn_output in moe.rs" },
        ModuleCard { capability: "attn.full", module: "QSA full attention (10 layers): qsa_prep/select/attend + shortconv + RoPE-64 + sigmoid gate + wo (GPU + CPU ref)", location: "qwen4exp.rs / qwen4_gpu.rs / shaders/qsa_prep.comp,qsa_attend.comp", status: Status::Fast, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "q8_0 default / f16 opt-in K/V history; 16-WG default, GQA-shared 2-WG opt-in (slower on RX 6600M); sparse >2051 validated" },
        ModuleCard { capability: "attn.full", module: "f32 CPU attention: relative bias (dist>=1024 zero row) + per-query sink + qk/rel L2 clip + full-layer tau (8192/alpha 0.1) + sigmoid gate; shortconv K/V; GQA 3:1", location: "femto_cpu.rs", status: Status::Generic, formats: &["Q3_K", "F32", "BF16"], arches: &["inkling2_loop"], notes: "SWA 1024, full at 5/11/17/23; folded projections; CPU reference" },
        ModuleCard { capability: "attn.indexer.score", module: "qsa_score GPU (4 heads x 128 lightning indexer) + CPU qsa_indexer_scores", location: "qwen4exp.rs / qwen4_gpu.rs / shaders/qsa_score.comp", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "validated 1.49e-7 vs CPU; wired into GPU QSA layer" },
        ModuleCard { capability: "attn.sparse_indexer", module: "qsa_select GPU (dense <=2051 cells; sparse top-512 pools + tail) + qsa_attend 16-WG (q8/f16) + qsa_attend_gqa opt-in", location: "qwen4exp.rs / qwen4_gpu.rs / shaders/qsa_select.comp,qsa_attend.comp,qsa_attend_gqa.comp", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "dense/sparse parity vs CPU; 2058-token sparse e2e ids exact; GQA 2-WG kernel validated but slower -> env opt-in" },
        // ---- recurrent (GDN) / loop / shortconv ----
        ModuleCard { capability: "mixer.gdn", module: "q35_conv/q35_delta/q35_gnorm batched count=m (+q4_gnorm sigmoid gate for qwen4)", location: "qwen35moe.rs / qwen35.rs", status: Status::Fast, formats: &["Q6_K", "Q5_K", "Q4_K", "BF16", "F32"], arches: &["qwen35", "qwen35moe"], notes: "batched count=m; delta state 2MB/layer" },
        ModuleCard { capability: "mixer.gdn", module: "GDN (30 layers): fused delta+gnorm + q4_gnorm gate + conv (GPU + CPU ref; deferred ring)", location: "qwen4exp.rs / qwen4_gpu.rs / shaders/q35_conv.comp,q35_delta.comp,q4_gnorm.comp", status: Status::Fast, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "conv 30x8192x3 (2.9 MiB) + delta 30x32x128x128 (60 MiB) VRAM; transposed state for coalescing" },
        ModuleCard { capability: "mixer.loop", module: "loop core 6..17 x3 passes: per-slot state, pass message [norm(out11), norm(out17)] + mix(bank, bank_out, msg_query) control MLPs", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "48 slots total; GPU loop kernels missing (phase 2)" },
        ModuleCard { capability: "mixer.shortconv", module: "shortconv k=4 (oldest first) + un-convolved residual; dynamic per-head K/V taps on full layers; /sqrt(9) or /sqrt(5)", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "6656 channels; f32 weights; CPU reference" },
        // ---- MoE ----
        ModuleCard { capability: "moe.router", module: "gemm_f32 (m tokens) / gemv_f32 + topk_softmax", location: "qwen35moe.rs MoeBatch / moe.rs", status: Status::Fast, formats: &["F32"], arches: &["qwen3moe", "ernie4_5-moe", "qwen35moe"], notes: "router host readback per layer/chunk" },
        ModuleCard { capability: "moe.router", module: "GPU-decided MoE: F32 router on device + sigmoid/top-8/norm/route_scale 8 (no logit readback)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &["F32"], arches: &["qwen4exp"], notes: "deferred ring; router top-8 + cache decisions on GPU" },
        ModuleCard { capability: "moe.router", module: "sigmoid top-8 on CPU: exp_probs_b bias on probs, unbiased-prob norm eps 1e-20, route_scale 8; f32 router", location: "femto_cpu.rs", status: Status::Generic, formats: &["F32"], arches: &["inkling2_loop"], notes: "128 experts, top-8; GPU router missing (phase 2)" },
        ModuleCard { capability: "moe.grouped", module: "gather_rows + grouped GEMM + moe_group_accum (encode_expert_group)", location: "moe.rs", status: Status::Fast, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "real grouped-by-expert prefill: token lists, weight reuse, arena + transfer overlap" },
        ModuleCard { capability: "moe.grouped", module: "Grouped routed MoE (GrpBatch: token lists per expert tile) + per-token chunk-16 fallback", location: "qwen35moe.rs", status: Status::Fast, formats: &["IQ2_S", "IQ3_XXS", "IQ4_XS"], arches: &["qwen35moe"], notes: "default grouped routed prefill (round 81); IQ2_S gate/up + IQ3_XXS/IQ4_XS down; host arena" },
        ModuleCard { capability: "moe.grouped", module: "none on Qwen4 token path (GPU per-token MoE; no grouped-by-expert prefill yet)", location: "-", status: Status::Partial, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "future: grouped/batched prompt prefill" },
        ModuleCard { capability: "moe.grouped", module: "none (CPU reference is token-by-token; no grouped prefill)", location: "-", status: Status::Missing, formats: &["PTQ1_0"], arches: &["inkling2_loop"], notes: "phase 2 with GPU MoE" },
        ModuleCard { capability: "moe.per_token", module: "moe_gate_up_iq + moe_down_iq (IQ2_S/IQ3_XXS/IQ4_XS) + shared expert", location: "qwen35moe.rs", status: Status::Generic, formats: &["IQ2_S", "IQ3_XXS", "IQ4_XS"], arches: &["qwen35moe"], notes: "wired token path + chunk-16 MoeBatch; ~0.66 ms/layer/token" },
        ModuleCard { capability: "moe.per_token", module: "moe_gate_up_iq/moe_down_iq + gemv fallback (moe.rs token path)", location: "moe.rs append_ffn/append_ffn_gemv", status: Status::Generic, formats: &["Q4_K", "Q6_K", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "wired short-prompt/decode fallback; low reuse per token" },
        ModuleCard { capability: "moe.per_token", module: "GPU-decided top-8 + batched expert GEMVs + shared-expert fusion + routed-down 8-row batch (DQ8) + deferred MoE submit", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "device LRU cache fill; sigmoid/norm/route_scale 8; CPU ref parity" },
        ModuleCard { capability: "moe.per_token", module: "PTQ1_0 ternary dequant + f32 dot for top-8 experts + SiTU (beta 4/lb 25); per-token CPU", location: "femto_cpu.rs / inf-gguf", status: Status::Generic, formats: &["PTQ1_0"], arches: &["inkling2_loop"], notes: "5.35 GB experts at 1.75 bpw; no Vulkan PTQ1_0 kernel yet" },
        ModuleCard { capability: "moe.shared", module: "q35_shexp_add (sigmoid gate) + batched shexp GEMMs", location: "qwen35moe.rs MoeBatch", status: Status::Fast, formats: &["Q6_K"], arches: &["qwen35moe"], notes: "moved out of per-token loop into attention/router submit" },
        ModuleCard { capability: "moe.shared", module: "GPU shared expert Q8_0 fused gate+up/swiglu + down + sigmoid-route gating (Q4_K on MTP block)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &["Q8_0"], arches: &["qwen4exp"], notes: "shared Q8 fusion fixed (round 105); batched with routed down" },
        ModuleCard { capability: "moe.expert_staging", module: "per-layer LRU slot cache + imported host-arena direct DMA (staging fallback, submit_async overlap)", location: "qwen35moe.rs / moe.rs", status: Status::Fast, formats: &["IQ2_S", "IQ3_XXS", "IQ4_XS"], arches: &["qwen35moe"], notes: "10.35 GiB imported host arena (120 buffers); round 68 direct DMA" },
        ModuleCard { capability: "moe.expert_staging", module: "host-imported expert arena + calibrated hot-expert preload + slot buffers + transfer-queue overlap", location: "moe.rs", status: Status::Fast, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "Qwen3-30B: 10.55 GiB host arena" },
        ModuleCard { capability: "moe.expert_staging", module: "host-imported 11.28 GiB expert arena + per-layer LRU cache slots (auto-fit) + device cache fill/deferred MoE", location: "qwen4exp.rs / qwen4_gpu.rs / moe.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "cache auto-reserve tracks QSA format/ctx: q8 87 / f16 83 slots @16k, 82/75 @32k; cache-miss copy ~6-8 ms/tok" },
        ModuleCard { capability: "moe.expert_staging", module: "no expert cache/streamer (mmap + CPU reference)", location: "-", status: Status::Missing, formats: &[], arches: &["inkling2_loop"], notes: "phase 2: PTQ1_0 MoE cache/streamer" },
        // ---- scheduling ----
        ModuleCard { capability: "schedule.prompt", module: "chunked layer-major batched prefill (m=16) + double-buffer staging overlap", location: "qwen35moe.rs forward_batch_chunk", status: Status::Fast, formats: &[], arches: &["qwen35moe"], notes: "round 66/81; 1.38x prompt read; grouped routed MoE" },
        ModuleCard { capability: "schedule.prompt", module: "MoeBatch/Batch chunked prefill + grouped MoE prefill", location: "qwen35.rs / moe.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "schedule.prompt", module: "GPU token-by-token prefill (one host wait/token) + CPU ref; no batched prompt prefill", location: "qwen4exp.rs / qwen4_cpu.rs", status: Status::Generic, formats: &[], arches: &["qwen4exp"], notes: "2058-token prefill 60.5 s (q8) vs host 127.3 s; batched prompt prefill open" },
        ModuleCard { capability: "schedule.prompt", module: "CPU token-by-token f32 prefill (16 threads, row-parallel matvecs); no batched/GPU prefill", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "cold first prefill ~125 s (5.76 GiB read); warm prompt1 5 tok ~14.5 s" },
        ModuleCard { capability: "schedule.spec", module: "MTP dense batched verify (ckpt rollback), qwen35moe MTP sequential verify, draft-model spec, prompt ngram", location: "qwen35.rs / qwen35moe.rs / moe.rs / serve", status: Status::Generic, formats: &[], arches: &["qwen35", "qwen35moe", "qwen3", "qwen3moe", "ernie4_5-moe"], notes: "dense MTP 1.35-1.41x; qwen35moe sequential exact (no speedup yet); draft/prompt reusable" },
        ModuleCard { capability: "schedule.spec", module: "MTP blk.40 (nextn.eh_proj/enorm/hnorm/hc_head + Q4_K MoE) not wired", location: "qwen4exp.rs (plan only)", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "assessed ~2-4 weeks (needs batched verify + GDN/QSA rollback); DLD opt-in only" },
        // ---- state / memory ----
        ModuleCard { capability: "state.kv", module: "f32 KV cache (full layers) + q35 prefill attention", location: "qwen35.rs / qwen35moe.rs", status: Status::Fast, formats: &[], arches: &["qwen35", "qwen35moe"], notes: "f32 KV, plain partial RoPE; --kv/--yarn* not wired" },
        ModuleCard { capability: "state.kv", module: "f32 KV cache + dense/moe attention (GQA); q8/f16/q4 KV + YaRN", location: "qwen35.rs / moe.rs / lib.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "ernie4_5-moe"], notes: "q8 default / f16 / q4; YaRN auto when ctx > native" },
        ModuleCard { capability: "state.kv", module: "QSA K/V history q8_0 default / f16 opt-in + pooled indexer keys/row ring + f32 indexer pool; VRAM + CPU ref", location: "qwen4exp.rs / qwen4_gpu.rs / shaders/qsa_prep.comp,qsa_attend.comp", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "state 200 MiB q8 / 340 f16 @16k, 400/680 @32k; cache 87/83 @16k; >32k -> host QSA" },
        ModuleCard { capability: "state.kv", module: "f32 K/V history per slot (48 slots; SWA 1024; full at 5/11/17/23) + 3-tap shortconv state (6656 ch)", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "host RAM; full-attn history kept for every position (~384 KiB f32 KV/pos)" },
        ModuleCard { capability: "state.recurrent", module: "per-layer conv + delta state (f32, 2MB delta/layer); snapshot/checkpoint", location: "qwen35.rs / qwen35moe.rs", status: Status::Fast, formats: &[], arches: &["qwen35", "qwen35moe"], notes: "dense ckpt rollback; qwen35moe verify snapshot trim" },
        ModuleCard { capability: "state.recurrent", module: "GDN conv (30x8192x3 f32, 2.9 MiB) + delta (30x32x128x128 f32, 60 MiB) in VRAM + q4_gnorm gate", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "transposed [layer][hv][i][j]; in Q4SN snapshots" },
        ModuleCard { capability: "state.indexer_pool", module: "QSA raw/pooled key pools: pooled blocks 0..pos/4 + 4-cell raw ring + indexer pool rows (VRAM)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "snapshot stores cells 0..pos + completed pools + ring" },
        ModuleCard { capability: "state.ple_history", module: "PLE n-gram window/EOS cut + conv history (288 KiB VRAM)", location: "qwen4exp.rs / qwen4_gpu.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "in Q4SN snapshots" },
        ModuleCard { capability: "state.loop_slots", module: "48 slots: 24 physical + loop core 6..17 x2 extra; per-slot KV + conv state", location: "femto_cpu.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "snapshot serializes all slots <=256 positions; longer prompts replay" },
        ModuleCard { capability: "state.snapshot", module: "session prefix snapshots + verify rollback + state snapshot helpers", location: "inferdna2-serve/session.rs + engine", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "reused snapshot helpers in lib.rs" },
        ModuleCard { capability: "state.snapshot", module: "Q4SN v1 full-state snapshots: header+tokens, GDN conv/delta (30 layers), PLE hist, QSA K/V 0..pos + pools + ring; 16 MiB staged copies", location: "qwen4_gpu.rs / qwen4_cpu.rs / runner.rs / session.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "save ~40 ms / restore ~15 ms; ~67 MiB short prefix, ~270 MiB @16k; Session reuse (cached_tokens 17/17, 13/40, 64/90)" },
        ModuleCard { capability: "state.snapshot", module: "serialize all 48 slots (f32 KV + conv state) up to 256 positions; longer prompts replay", location: "femto_cpu.rs", status: Status::Partial, formats: &[], arches: &["inkling2_loop"], notes: "serve reuse not validated; host RAM; cap 256 positions" },
        // ---- engine wiring ----
        ModuleCard { capability: "engine.forward", module: "wired Vulkan engine + runner + CLI run/chat/bench/serve", location: "qwen35moe.rs etc + runner.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "engine.forward", module: "Qwen4Gpu (dense/MoE/QSA/GDN/PLE/head, one host wait/token) + Qwen4Cpu ref + runner/CLI run/bench/serve/chat + snapshots", location: "qwen4exp.rs / qwen4_gpu.rs / qwen4_cpu.rs / runner.rs / session.rs", status: Status::Fast, formats: &[], arches: &["qwen4exp"], notes: "host fallbacks: INF_QWEN4_HOST_QSA=1 / HOST_MOE=1 / GPU=0; snapshots disabled on fallbacks" },
        ModuleCard { capability: "engine.forward", module: "FemtoCpu runner + Session::open_femto + CLI gguf/tok/run/chat --raw/flow; serve/bench/calibrate not validated", location: "femto_cpu.rs / runner.rs / session.rs / main.rs", status: Status::Generic, formats: &[], arches: &["inkling2_loop"], notes: "CPU reference ~4.25 s/token warm; EOS stop wired (not exercised); 5.76 GiB file" },
        ModuleCard { capability: "engine.gpu", module: "Vulkan PTQ1_0 GEMV + MoE expert cache + GPU attention/shortconv + prism-aware kernels", location: "- (phase 2)", status: Status::Missing, formats: &[], arches: &["inkling2_loop"], notes: "CPU reference only today; oracle-checked CPU target + 378-tensor probe exist" },
        ModuleCard { capability: "prism.hadamard", module: "Hadamard fold: forward H(D x), inverse token_embd D(H z); per-weight blocks 32/256/1024; 193 folded + signs 1152/2304/3072", location: "femto_prism.rs / inferdna2-model", status: Status::Fast, formats: &[], arches: &["inkling2_loop"], notes: "Sylvester/FWHT; fold round-trip tests; attn_rel folded; token_embd inverse-only" },
        // ---- qwen35moe MTP note is covered by schedule.spec above ----
'''
s = s[:start] + new_cards + s[end:]

# ---------------------------------------------------------------------------
# 2. ModelFeatures fields.
# ---------------------------------------------------------------------------
rep('''    pub quant_hist: BTreeMap<String, usize>,
}''', '''    pub quant_hist: BTreeMap<String, usize>,
    /// Inkling-2 loop core (0 for non-looped models).
    pub loop_layers: u32,
    pub loop_passes: u32,
    pub loop_slots: u32,
    pub shortconv: u32,
    pub rel_bias: bool,
    pub prism: bool,
}''', 'features')

# ---------------------------------------------------------------------------
# 3. probe_features: residual + prism/loop/shortconv + fused gate_up experts.
# ---------------------------------------------------------------------------
rep('''    let q4 = cfg.qwen4.as_ref();
    f.residual = if q4.is_some() {
        "mHC".into()
    } else {
        "plain".into()
    };
''', '''    let q4 = cfg.qwen4.as_ref();
    let ink = cfg.inkling2.as_ref();
    f.residual = if q4.is_some() {
        "mHC".into()
    } else if ink.is_some() {
        "depth-mix".into()
    } else {
        "plain".into()
    };
    f.prism = cfg.prism.is_some();
    if let Some(il) = ink {
        f.loop_layers = il.loop_end.saturating_sub(il.loop_start);
        f.loop_passes = il.loop_count;
        f.loop_slots = il.n_slots;
        f.shortconv = il.n_shortconv;
        f.rel_bias = il.n_relative > 0;
    }
''', 'probe-ink')

rep('''        // MoE expert formats (all experts share one tensor type per direction).
        if let Some(t) = ty_of(&format!("{pre}ffn_gate_exps.weight")) {
            f.moe_layers += 1;
            gate_formats.insert(t.clone());
            if let Some(u) = ty_of(&format!("{pre}ffn_up_exps.weight")) {
                if u != t {
                    gate_formats.insert(u);
                }
            }
        }
''', '''        // MoE expert formats (all experts share one tensor type per direction).
        // Inkling-2 fuses gate/up into `ffn_gate_up_exps.weight`.
        if let Some(t) = ty_of(&format!("{pre}ffn_gate_exps.weight")) {
            f.moe_layers += 1;
            gate_formats.insert(t.clone());
            if let Some(u) = ty_of(&format!("{pre}ffn_up_exps.weight")) {
                if u != t {
                    gate_formats.insert(u);
                }
            }
        } else if let Some(t) = ty_of(&format!("{pre}ffn_gate_up_exps.weight")) {
            f.moe_layers += 1;
            gate_formats.insert(t);
        }
''', 'probe-moe')

# ---------------------------------------------------------------------------
# 4. build_flow: prism / depth residual / loop / shortconv / slots / engine.gpu.
# ---------------------------------------------------------------------------
rep('''    step(&mut steps, arch, "embedding.token", "embedding", format!("token_embd ({})", f.token_embd_ty), &[f.token_embd_ty.clone()], "");
    if f.residual == "mHC" {
        let fmts = Vec::new();
        step(&mut steps, arch, "residual.hyper", "residual", format!("mHC {} streams, low_rank {}", f.mhc_count, f.mhc_rank), &fmts, "");
    } else {
        step(&mut steps, arch, "residual.plain", "residual", "plain residual add", &[], "");
    }
''', '''    step(&mut steps, arch, "embedding.token", "embedding", format!("token_embd ({})", f.token_embd_ty), &[f.token_embd_ty.clone()], "");
    if f.prism {
        step(&mut steps, arch, "prism.hadamard", "weights", format!("Hadamard-folded weights (attn_rel incl.; inverse token_embd; per-weight blocks)"), &[], "");
    }
    if f.residual == "mHC" {
        let fmts = Vec::new();
        step(&mut steps, arch, "residual.hyper", "residual", format!("mHC {} streams, low_rank {}", f.mhc_count, f.mhc_rank), &fmts, "");
    } else if f.residual == "depth-mix" {
        step(&mut steps, arch, "residual.depth", "residual", "depth-attention residual mix + block-start bank + loop control", &[], "");
    } else {
        step(&mut steps, arch, "residual.plain", "residual", "plain residual add", &[], "");
    }
''', 'flow-residual')

rep('''    if f.gdn_layers > 0 {
        let fmts = f.gdn_formats.clone();
        step(&mut steps, arch, "mixer.gdn", "mixer.gdn", format!("{} GDN layer(s): conv4 + delta rule + gated norm", f.gdn_layers), &fmts, "");
    }
    if f.moe_layers > 0 {
''', '''    if f.gdn_layers > 0 {
        let fmts = f.gdn_formats.clone();
        step(&mut steps, arch, "mixer.gdn", "mixer.gdn", format!("{} GDN layer(s): conv4 + delta rule + gated norm", f.gdn_layers), &fmts, "");
    }
    if f.loop_passes > 1 {
        step(&mut steps, arch, "mixer.loop", "mixer.loop", format!("loop core {} layer(s) x{} passes ({} slots), pass messages + control MLPs", f.loop_layers, f.loop_passes, f.loop_slots), &[], "");
    }
    if f.shortconv > 0 {
        step(&mut steps, arch, "mixer.shortconv", "mixer.shortconv", format!("shortconv k={} (oldest-first), dynamic taps on full-layer K/V", f.shortconv), &[], "");
    }
    if f.moe_layers > 0 {
''', 'flow-loop')

rep('''    if f.ple {
        step(&mut steps, arch, "state.ple_history", "state.ple", "PLE ngram window/EOS cut + conv history", &[], "");
    }
    step(&mut steps, arch, "state.snapshot", "state.snapshot", "prefix snapshots / rollback", &[], "");
''', '''    if f.ple {
        step(&mut steps, arch, "state.ple_history", "state.ple", "PLE ngram window/EOS cut + conv history", &[], "");
    }
    if f.loop_slots > 0 {
        step(&mut steps, arch, "state.loop_slots", "state.slots", format!("{} per-slot KV+conv state slots", f.loop_slots), &[], "");
    }
    step(&mut steps, arch, "state.snapshot", "state.snapshot", "prefix snapshots / rollback", &[], "");
''', 'flow-slots')

rep('''    step(&mut steps, arch, "engine.forward", "engine.wiring", "runner + CLI + sampler + chat/serve integration", &[], "");
    if matches!(arch, "muse-glimmer" | "muse_glimmer") {
''', '''    step(&mut steps, arch, "engine.forward", "engine.wiring", "runner + CLI + sampler + chat/serve integration", &[], "");
    if arch == "inkling2_loop" {
        step(&mut steps, arch, "engine.gpu", "gpu.kernels", "Vulkan PTQ1_0 GEMV + MoE expert cache + GPU attention/shortconv", &[], "");
    }
    if matches!(arch, "muse-glimmer" | "muse_glimmer") {
''', 'flow-engine-gpu')

# ---------------------------------------------------------------------------
# 5. render_lines: extra feature summary line for looped/prism models.
# ---------------------------------------------------------------------------
rep('''        out.push(format!(
            "  quant histogram: {}",
            f.quant_hist.iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(" ")
        ));
''', '''        if f.loop_passes > 1 || f.prism || f.shortconv > 0 {
            out.push(format!(
                "  loop: {} core layers x{} passes = {} slots; shortconv k={}; rel_bias={}; prism={}",
                f.loop_layers, f.loop_passes, f.loop_slots, f.shortconv, f.rel_bias, f.prism
            ));
        }
        out.push(format!(
            "  quant histogram: {}",
            f.quant_hist.iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(" ")
        ));
''', 'flow-render')

# ---------------------------------------------------------------------------
# 6. Replace tests module with current expectations.
# ---------------------------------------------------------------------------
tests_start = s.index('#[cfg(test)]\nmod tests {')
new_tests = '''#[cfg(test)]
mod tests {
    use super::*;

    fn fmts(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn grouped_moe_resolution_matches_current_wiring() {
        // Qwen3-MoE / ERNIE: grouped path wired (moe.rs).
        let r = resolve("moe.grouped", &fmts(&["Q4_K", "Q6_K"]), "qwen3moe");
        assert_eq!(r.status, Status::Fast);
        assert!(r.module.contains("encode_expert_group"));
        // Qwen35-MoE: grouped routed MoE is default (GrpBatch), all three formats fast.
        let r = resolve("moe.grouped", &fmts(&["IQ2_S", "IQ3_XXS", "IQ4_XS"]), "qwen35moe");
        assert_eq!(r.status, Status::Fast);
        assert!(r.missing_formats.is_empty(), "{:?}", r.missing_formats);
        assert!(r.module.contains("GrpBatch"));
        // Qwen4: no grouped prefill on the token path (partial, no missing formats).
        let r = resolve(
            "moe.grouped",
            &fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "Q4_K"]),
            "qwen4exp",
        );
        assert_eq!(r.status, Status::Partial);
        assert!(r.missing_formats.is_empty(), "{:?}", r.missing_formats);
        assert!(r.note.contains("grouped"), "{}", r.note);
        // Qwen4 per-token MoE is the wired GPU path.
        let r = resolve(
            "moe.per_token",
            &fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS", "Q4_K"]),
            "qwen4exp",
        );
        assert_eq!(r.status, Status::Fast);
        assert!(r.note.contains("GPU"), "{}", r.note);
        // femto: PTQ1_0 CPU reference only; grouped and cache are phase-2 gaps.
        let r = resolve("moe.per_token", &fmts(&["PTQ1_0"]), "inkling2_loop");
        assert_eq!(r.status, Status::Generic);
        assert!(r.module.contains("PTQ1_0"));
        let r = resolve("moe.grouped", &fmts(&["PTQ1_0"]), "inkling2_loop");
        assert_eq!(r.status, Status::Missing);
        let r = resolve("moe.expert_staging", &[], "inkling2_loop");
        assert_eq!(r.status, Status::Missing);
    }

    fn qwen4_features() -> ModelFeatures {
        ModelFeatures {
            arch: "qwen4exp".into(),
            layers: 40,
            mtp_layers: 1,
            hidden: 2048,
            n_heads: 16,
            n_kv: 2,
            head_dim: 256,
            vocab: 248320,
            shards: 2,
            tensors: 912,
            total_mib: 35560.0,
            residual: "mHC".into(),
            mhc_count: 4,
            mhc_rank: 256,
            full_layers: 10,
            gdn_layers: 30,
            qsa_layers: 10,
            indexer_heads: 4,
            indexer_dim: 128,
            indexer_top_k: 2048,
            moe_layers: 40,
            n_experts: 256,
            n_used: 8,
            expert_formats: fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS"]),
            shared_expert: true,
            shared_formats: fmts(&["Q8_0"]),
            ple: true,
            mtp: true,
            token_embd_ty: "BF16".into(),
            output_ty: "Q6_K".into(),
            attn_formats: fmts(&["BF16", "Q4_K", "Q5_K", "Q6_K"]),
            gdn_formats: fmts(&["Q4_K", "Q6_K", "BF16"]),
            ..Default::default()
        }
    }

    #[test]
    fn qwen4_flow_reports_current_wiring_and_real_gaps() {
        let steps = build_flow(&qwen4_features());
        let get = |cap: &str| steps.iter().find(|s| s.capability == cap).unwrap_or_else(|| panic!("no step {cap}"));
        assert_eq!(get("engine.forward").status, Status::Fast);
        assert_eq!(get("engine.forward").module, "Qwen4Gpu");
        assert_eq!(get("attn.sparse_indexer").status, Status::Fast);
        assert_eq!(get("attn.indexer.score").status, Status::Fast);
        assert_eq!(get("attn.full").status, Status::Fast);
        assert_eq!(get("mixer.gdn").status, Status::Fast);
        assert_eq!(get("residual.hyper").status, Status::Fast);
        assert_eq!(get("embedding.ple").status, Status::Fast);
        assert_eq!(get("moe.expert_staging").status, Status::Fast);
        assert_eq!(get("moe.per_token").status, Status::Fast);
        assert_eq!(get("moe.shared").status, Status::Fast);
        assert_eq!(get("state.kv").status, Status::Fast);
        assert_eq!(get("state.recurrent").status, Status::Fast);
        assert_eq!(get("state.indexer_pool").status, Status::Fast);
        assert_eq!(get("state.snapshot").status, Status::Fast);
        assert_eq!(get("head.lm").status, Status::Fast);
        // Real remaining gaps: no batched prompt prefill, no grouped prefill, no MTP.
        assert_eq!(get("schedule.prompt").status, Status::Generic);
        assert_eq!(get("moe.grouped").status, Status::Partial);
        assert_eq!(get("schedule.spec").status, Status::Missing);
        let gaps = steps.iter().filter(|s| s.status != Status::Fast).count();
        assert_eq!(gaps, 3, "{:?}", steps.iter().filter(|s| s.status != Status::Fast).map(|s| &s.capability).collect::<Vec<_>>());
        assert!(steps.iter().all(|s| !s.module.is_empty()));
    }

    fn femto_features() -> ModelFeatures {
        ModelFeatures {
            arch: "inkling2_loop".into(),
            layers: 24,
            hidden: 2304,
            n_heads: 24,
            n_kv: 8,
            head_dim: 128,
            vocab: 201024,
            shards: 1,
            tensors: 704,
            total_mib: 5740.0,
            residual: "depth-mix".into(),
            full_layers: 24,
            moe_layers: 24,
            n_experts: 128,
            n_used: 8,
            expert_formats: fmts(&["PTQ1_0"]),
            token_embd_ty: "Q3_K".into(),
            output_ty: "Q3_K".into(),
            attn_formats: fmts(&["Q3_K", "F32", "BF16"]),
            loop_layers: 12,
            loop_passes: 3,
            loop_slots: 48,
            shortconv: 4,
            rel_bias: true,
            prism: true,
            ..Default::default()
        }
    }

    #[test]
    fn femto_flow_reports_cpu_reference_and_phase2_gaps() {
        let steps = build_flow(&femto_features());
        let get = |cap: &str| steps.iter().find(|s| s.capability == cap).unwrap_or_else(|| panic!("no step {cap}"));
        // Wired now (CPU reference path).
        assert_eq!(get("loader.gguf").status, Status::Fast);
        assert_eq!(get("tokenizer.gguf").status, Status::Fast);
        assert_eq!(get("prism.hadamard").status, Status::Fast);
        assert_eq!(get("embedding.token").status, Status::Generic);
        assert_eq!(get("residual.depth").status, Status::Generic);
        assert_eq!(get("mixer.loop").status, Status::Generic);
        assert_eq!(get("mixer.shortconv").status, Status::Generic);
        assert_eq!(get("attn.full").status, Status::Generic);
        assert_eq!(get("moe.router").status, Status::Generic);
        assert_eq!(get("moe.per_token").status, Status::Generic);
        assert_eq!(get("head.lm").status, Status::Generic);
        assert_eq!(get("state.kv").status, Status::Generic);
        assert_eq!(get("state.loop_slots").status, Status::Generic);
        assert_eq!(get("schedule.prompt").status, Status::Generic);
        assert_eq!(get("engine.forward").status, Status::Generic);
        assert!(get("attn.full").module.contains("relative"));
        assert!(get("engine.forward").module.contains("FemtoCpu"));
        // Phase-2 gaps.
        assert_eq!(get("moe.grouped").status, Status::Missing);
        assert_eq!(get("moe.expert_staging").status, Status::Missing);
        assert_eq!(get("state.snapshot").status, Status::Partial);
        assert_eq!(get("engine.gpu").status, Status::Missing);
        // No standard-architecture steps leak into the femto recipe.
        assert!(steps.iter().all(|s| s.stage != "mixer.gdn" && s.stage != "indexer" && s.stage != "schedule.spec"));
        // Every need resolves to a registered module (no "no registered module").
        assert!(steps.iter().all(|s| !s.module.contains("missing")), "{:?}", steps.iter().filter(|s| s.module.contains("missing")).map(|s| &s.capability).collect::<Vec<_>>());
    }

    #[test]
    fn muse_flow_stays_complete() {
        let steps = build_flow(&ModelFeatures {
            arch: "muse-glimmer".into(),
            layers: 52,
            hidden: 6656,
            n_heads: 32,
            n_kv: 2,
            head_dim: 128,
            vocab: 202048,
            shards: 1,
            tensors: 731,
            total_mib: 10670.0,
            residual: "plain".into(),
            full_layers: 52,
            token_embd_ty: "IQ3_S".into(),
            output_ty: "Q5_K".into(),
            attn_formats: fmts(&["IQ3_XXS", "Q4_K"]),
            ..Default::default()
        });
        assert!(steps.iter().all(|s| s.status == Status::Fast), "{:?}", steps.iter().filter(|s| s.status != Status::Fast).map(|s| (&s.capability, s.status)).collect::<Vec<_>>());
    }
}
'''
s = s[:tests_start] + new_tests
open(P, 'w', encoding='utf-8', newline='').write(s)
print('capabilities updated')
