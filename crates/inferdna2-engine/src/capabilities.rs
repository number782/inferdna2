//! Feature probe + capability registry + flow planner.
//!
//! Architecture files (`qwen35moe.rs`, `qwen4exp.rs`, ...) are vertical
//! implementations; the parts that repeat are quant formats, block ops,
//! memory/state services and scheduling. This module makes the reusable
//! pieces explicit: probe a model into features, resolve each recipe step
//! against registered module cards, and print the resulting flow
//! (chosen modules, reuse source, status, gaps).

use std::collections::{BTreeMap, BTreeSet};

use inferdna2_gguf::GgufSet;
use inferdna2_model::ModelConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Status {
    /// Wired fast path for this architecture.
    Fast,
    /// Wired fallback / slower path.
    Generic,
    /// Primitives exist (CPU ref or validated kernel), wiring open.
    Partial,
    /// No implementation yet.
    Missing,
}

impl Status {
    pub fn label(self) -> &'static str {
        match self {
            Status::Fast => "fast",
            Status::Generic => "generic",
            Status::Partial => "partial",
            Status::Missing => "missing",
        }
    }
    fn rank(self) -> u8 {
        match self {
            Status::Fast => 3,
            Status::Generic => 2,
            Status::Partial => 1,
            Status::Missing => 0,
        }
    }
}

/// One registered implementation of a capability. `formats` is the set of
/// GGML quant types it covers (empty = format-independent); `arches` limits
/// which architectures have it wired (empty = any).
#[derive(Clone, Copy, Debug)]
pub struct ModuleCard {
    pub capability: &'static str,
    pub module: &'static str,
    pub location: &'static str,
    pub status: Status,
    pub formats: &'static [&'static str],
    pub arches: &'static [&'static str],
    pub notes: &'static str,
}

/// Single-token GEMV primitives available to the qwen4exp path (shared
/// dispatch_gemv + extra IQ tables); batched/grouped variants are separate.
const QWEN4_GEMV: &[&str] = &[
    "BF16", "F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S",
    "IQ3_S", "IQ3_XXS", "IQ4_XS", "IQ4_NL",
];
pub fn module_cards() -> &'static [ModuleCard] {
    &[
        // ---- loader / tokenizer / embedding / head ----
        ModuleCard { capability: "loader.gguf", module: "GgufSet (split-GGUF mmap + role plan)", location: "inferdna2-gguf/inferdna2-model", status: Status::Fast, formats: &[], arches: &[], notes: "auto-detects shards" },
        ModuleCard { capability: "tokenizer.gguf", module: "inf-tokenizer (qwen35/qwen3/SPM + chat)", location: "crates/inferdna2-tokenizer", status: Status::Fast, formats: &[], arches: &[], notes: "" },
        ModuleCard { capability: "embedding.token", module: "deq_row (Q4_K/Q5_K/Q6_K/Q8_0/extra IQ) + gemv", location: "qwen35moe.rs / moe.rs / qwen35.rs", status: Status::Fast, formats: &["BF16", "F32", "Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS", "IQ4_NL"], arches: &[], notes: "tied embeddings reuse this row dequant as lm_head" },
        ModuleCard { capability: "head.lm", module: "out_norm + gemv (Q4_K/Q5_K/Q6_K/Q8_0)", location: "shared dispatch_gemv", status: Status::Fast, formats: &["Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16"], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "greedy/sampling helpers reusable" },
        ModuleCard { capability: "head.lm", module: "output_hc mix + Q6_K gemv (CPU refs; GPU partial)", location: "qwen4exp.rs", status: Status::Partial, formats: &["Q6_K"], arches: &["qwen4exp"], notes: "output_hc_norm/down/up + output.weight; no forward wiring" },
        // ---- residual / hyper-connections ----
        ModuleCard { capability: "residual.plain", module: "residual add (dispatch_add / fused moe_reduce_residual)", location: "shared + moe.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "residual.hyper", module: "mHC mix/combine (CPU ref + GPU mhc_norm/lo/mixed/combine)", location: "qwen4exp.rs", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "validated at hc=4/hidden=2048/rank=256; folded 1/hc + head mixer wiring open" },
        // ---- PLE ----
        ModuleCard { capability: "embedding.ple", module: "ple_rows/ple_embedding (Q8_0 table gather) + ple_layer + ple_gate/norm/conv GPU", location: "qwen4exp.rs", status: Status::Partial, formats: &["Q8_0", "BF16", "F32"], arches: &["qwen4exp"], notes: "CPU/GPU validated; ngram history + layer-1 wiring open" },
        // ---- attention ----
        ModuleCard { capability: "attn.full", module: "gemm_q4/q5/q6/iq + q35_qprep/kprep/vstore/attn", location: "qwen35.rs Batch / qwen35moe.rs MoeBatch", status: Status::Fast, formats: &["Q4_K", "Q5_K", "Q6_K", "Q8_0", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS", "IQ4_NL"], arches: &["qwen35", "qwen35moe", "qwen3", "qwen3moe", "ernie4_5-moe"], notes: "GQA f32 KV; batched count=m; IQ3_S fallback for attn_output in moe.rs" },
        ModuleCard { capability: "attn.full", module: "gemv_bf16/gemv_q4..q6 per-token + q35_attn kernels", location: "shared dispatch_gemv + qwen4exp refs", status: Status::Partial, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "per-token GEMV primitives; BF16 batched GEMM missing; q35_attn/QSA wiring open" },
        ModuleCard { capability: "attn.indexer.score", module: "qsa_score GPU (4 heads x 128) + CPU qsa_indexer_scores", location: "qwen4exp.rs / shaders/qsa_score.comp", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "validated 1.49e-7 vs CPU; no engine wiring" },
        ModuleCard { capability: "attn.sparse_indexer", module: "QsaKeyPool + qsa_select_cells + qsa_attention_step CPU ref", location: "qwen4exp.rs", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "GPU top-k selection + sparse GQA attention over selected cells not implemented" },
        // ---- recurrent (GDN) ----
        ModuleCard { capability: "mixer.gdn", module: "q35_conv/q35_delta/q35_gnorm (+q4_gnorm sigmoid gate for qwen4)", location: "qwen35moe.rs / qwen4exp.rs", status: Status::Fast, formats: &["Q6_K", "Q5_K", "Q4_K", "BF16", "F32"], arches: &["qwen35", "qwen35moe"], notes: "batched count=m; delta state 2MB/layer" },
        ModuleCard { capability: "mixer.gdn", module: "q35_conv/delta/gnorm + q4_gnorm GPU step + gdn_step CPU ref", location: "qwen4exp.rs / shaders/q4_gnorm.comp", status: Status::Partial, formats: QWEN4_GEMV, arches: &["qwen4exp"], notes: "GPU step validated 1.05e-9 vs CPU (f32 test); real IQ4_XS/BF16/Q6_K weights wiring open" },
        // ---- MoE ----
        ModuleCard { capability: "moe.router", module: "gemm_f32 (m tokens) / gemv_f32 + topk_softmax", location: "qwen35moe.rs MoeBatch / moe.rs", status: Status::Fast, formats: &["F32"], arches: &[], notes: "router host readback per layer/chunk" },
        ModuleCard { capability: "moe.grouped", module: "gather_rows + grouped GEMM + moe_group_accum (encode_expert_group)", location: "moe.rs", status: Status::Fast, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "real grouped-by-expert prefill: token lists, weight reuse, arena + transfer overlap" },
        ModuleCard { capability: "moe.grouped", module: "moe.rs grouped IQ/Q4_K path (portable) + gemm_iq2s_n64", location: "moe.rs / shaders/gemm_iq2s_n64.comp", status: Status::Partial, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen35moe"], notes: "moe.rs already groups these; add IQ2_S (gemm_iq2s_n64 ty=1) and port grouped prefill into qwen35moe" },
        ModuleCard { capability: "moe.grouped", module: "moe.rs grouped Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS (partial); CPU moe_step", location: "moe.rs / qwen4exp.rs", status: Status::Partial, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen4exp"], notes: "IQ1_M/IQ2_XXS/IQ2_XS/IQ2_S grouped kernels missing; qwen4 MoE CPU ref only" },
        ModuleCard { capability: "moe.per_token", module: "moe_gate_up_iq + moe_down_iq (IQ2_S/IQ3_XXS/IQ4_XS) + shared expert", location: "qwen35moe.rs", status: Status::Generic, formats: &["IQ2_S", "IQ3_XXS", "IQ4_XS"], arches: &["qwen35moe"], notes: "wired token path + chunk-16 MoeBatch; ~0.66 ms/layer/token" },
        ModuleCard { capability: "moe.per_token", module: "moe_gate_up_iq/moe_down_iq + gemv fallback (moe.rs token path)", location: "moe.rs append_ffn/append_ffn_gemv", status: Status::Generic, formats: &["Q4_K", "Q6_K", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "wired short-prompt/decode fallback; low reuse per token" },
        ModuleCard { capability: "moe.per_token", module: "gemv_iq_extra (IQ1_M/IQ2_XXS/IQ2_XS) + gemv_iq/gemv_q4..q6 + gemv_q8_0", location: "shared dispatch_gemv + qwen4exp.rs", status: Status::Partial, formats: &["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS", "Q4_K", "Q5_K", "Q6_K", "Q8_0"], arches: &["qwen4exp"], notes: "single-token GEMV primitives for every qwen4 expert format; engine wiring open" },
        ModuleCard { capability: "moe.shared", module: "q35_shexp_add (sigmoid gate) + batched shexp GEMMs", location: "qwen35moe.rs MoeBatch", status: Status::Fast, formats: &["Q6_K"], arches: &["qwen35moe"], notes: "moved out of per-token loop into attention/router submit" },
        ModuleCard { capability: "moe.shared", module: "moe_step CPU ref (Q8_0 shared expert + sigmoid gate)", location: "qwen4exp.rs", status: Status::Partial, formats: &["Q8_0", "Q4_K"], arches: &["qwen4exp"], notes: "GPU shared-expert path for qwen4 not wired; Q4_K on MTP block" },
        ModuleCard { capability: "moe.expert_staging", module: "per-layer LRU slot cache + imported host-arena direct DMA (staging fallback, submit_async overlap)", location: "qwen35moe.rs / moe.rs", status: Status::Fast, formats: &["IQ2_S", "IQ3_XXS", "IQ4_XS"], arches: &["qwen35moe"], notes: "round 68: 10.35 GiB imported host arena (120 buffers, ~5.2 s load); misses DMA direct arena->VRAM slot; INF_Q35MOE_ARENA=0 restores staging; budget-headroom cache cap (86 slots on busy desktop); p2 prompt 2214 ms, decode 41.5 ms/step" },
        ModuleCard { capability: "moe.expert_staging", module: "host-imported expert arena + calibrated hot-expert preload + slot buffers + transfer-queue overlap", location: "moe.rs", status: Status::Fast, formats: &["Q4_K", "Q6_K", "IQ3_XXS", "IQ3_S", "IQ4_XS"], arches: &["qwen3moe", "ernie4_5-moe"], notes: "Qwen3-30B: 10.55 GiB host arena, 65 slots/layer" },
        ModuleCard { capability: "moe.expert_staging", module: "no expert cache/streamer yet (mmap + CPU ref)", location: "-", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "needs 7-format expert cache/arena like qwen35moe/moe.rs" },
        // ---- scheduling ----
        ModuleCard { capability: "schedule.prompt", module: "chunked layer-major batched prefill (m=16) + double-buffer staging overlap", location: "qwen35moe.rs forward_batch_chunk", status: Status::Fast, formats: &[], arches: &["qwen35moe"], notes: "1.38x read; routed MoE still per-token; layer-major macro-chunk + grouped experts next" },
        ModuleCard { capability: "schedule.prompt", module: "MoeBatch/Batch chunked prefill + grouped MoE prefill", location: "qwen35.rs / moe.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "schedule.prompt", module: "token-by-token only (CPU refs); no qwen4 schedule", location: "qwen4exp.rs", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "" },
        ModuleCard { capability: "schedule.spec", module: "MTP dense batched verify (ckpt rollback), qwen35moe MTP sequential verify, draft-model spec, prompt ngram", location: "qwen35.rs / qwen35moe.rs / moe.rs / serve", status: Status::Generic, formats: &[], arches: &["qwen35", "qwen35moe", "qwen3", "qwen3moe", "ernie4_5-moe"], notes: "dense MTP 1.35-1.41x; qwen35moe parity; draft/prompt reusable" },
        ModuleCard { capability: "schedule.spec", module: "MTP blk.40 (nextn.eh_proj/enorm/hnorm/hc_head + Q4_K MoE) not wired", location: "qwen4exp.rs (plan only)", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "defer for plain forward (llama ignores blk.40 too)" },
        // ---- state / memory ----
        ModuleCard { capability: "state.kv", module: "f32 KV cache (full layers) + q35 prefill attention", location: "qwen35.rs / qwen35moe.rs", status: Status::Fast, formats: &[], arches: &["qwen35", "qwen35moe"], notes: "" },
        ModuleCard { capability: "state.kv", module: "f32 KV cache + dense/moe attention (GQA)", location: "qwen35.rs / moe.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "state.kv", module: "QSA KV + indexer pool CPU refs only", location: "qwen4exp.rs", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "QsaKeyPool/qsa_attention_step CPU; GPU KV + indexer pool cache open" },
        ModuleCard { capability: "state.recurrent", module: "per-layer conv + delta state (f32, 2MB delta/layer); snapshot/checkpoint", location: "qwen35.rs / qwen35moe.rs", status: Status::Fast, formats: &[], arches: &["qwen35", "qwen35moe"], notes: "dense ckpt rollback; qwen35moe verify snapshot trim" },
        ModuleCard { capability: "state.recurrent", module: "GdnState + GdnState::new per layer (CPU refs) / q35 state kernels", location: "qwen4exp.rs", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "" },
        ModuleCard { capability: "state.indexer_pool", module: "QsaKeyPool (raw/pooled indexer keys, pool/tail cells) CPU ref", location: "qwen4exp.rs", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "needs GPU/host persistent per-layer pool + pooled-key scatter" },
        ModuleCard { capability: "state.ple_history", module: "PLE ngram history + conv history CPU ref / ple_conv_add GPU", location: "qwen4exp.rs", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "EOS-cut history wiring into engine open" },
        ModuleCard { capability: "state.snapshot", module: "session prefix snapshots + verify rollback + state snapshot helpers", location: "inferdna2-serve/session.rs + engine", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "reused snapshot helpers in lib.rs" },
        ModuleCard { capability: "state.snapshot", module: "runtime state not wired; Snapshot policy is engine-agnostic in serve", location: "-", status: Status::Partial, formats: &[], arches: &["qwen4exp"], notes: "serve snapshot layer ready once qwen4 engine implements snapshot/restore" },
        // ---- engine wiring ----
        ModuleCard { capability: "engine.forward", module: "wired Vulkan engine + runner + CLI run/chat/bench/serve", location: "qwen35moe.rs etc + runner.rs", status: Status::Fast, formats: &[], arches: &["qwen3", "qwen3moe", "qwen35", "qwen35moe", "ernie4_5-moe"], notes: "" },
        ModuleCard { capability: "engine.forward", module: "no forward engine yet (loader + plan + CPU refs + GPU primitives)", location: "qwen4exp.rs", status: Status::Missing, formats: &[], arches: &["qwen4exp"], notes: "make qwen4exp the first recipe on the shared runtime" },
        // ---- muse-glimmer (text decoder CPU backend) ----
        ModuleCard { capability: "embedding.token", module: "dequantize_row (IQ3_S row) + weightless RMSNorm", location: "muse_cpu.rs", status: Status::Fast, formats: &["IQ3_S"], arches: &["muse-glimmer", "muse_glimmer"], notes: "mmap row read per token; CPU backend" },
        ModuleCard { capability: "residual.plain", module: "residual add + post attn/ffn RMSNorm (eps 1e-8)", location: "muse_cpu.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "CPU backend" },
        ModuleCard { capability: "attn.full", module: "Q8_K AVX2 GEMV (IQ3_XXS/Q4_K) + qk_norm + NORM RoPE (SWA layers) + causal GQA softmax + sigmoid output gate", location: "muse_cpu.rs", status: Status::Fast, formats: &["IQ3_XXS", "Q4_K"], arches: &["muse-glimmer", "muse_glimmer"], notes: "3:1 SWA window 2048; full layers NoPE; f32 KV cache; CPU backend" },
        ModuleCard { capability: "head.lm", module: "final RMSNorm + Q5_K GEMV + logit_scale 0.196116 + tanh softcap 20", location: "muse_cpu.rs", status: Status::Fast, formats: &["Q5_K"], arches: &["muse-glimmer", "muse_glimmer"], notes: "CPU backend" },
        ModuleCard { capability: "state.kv", module: "f32 KV cache [layer][kv][ctx][128] K+V; SWA window 2048 (reported as F16)", location: "muse_cpu.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "~208 MiB per K/V (~416 MiB K+V) at ctx 4096; CPU backend" },
        ModuleCard { capability: "state.snapshot", module: "full-state snapshot (pos + used f32 K+V prefix) + snapshot-aware batched prefill", location: "muse_cpu.rs / runner.rs / session.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "prefix reuse for chat/serve; snapshot ~15.1 MiB at 142 tok, ~416 MiB at 4096; 106 KiB/token" },
        ModuleCard { capability: "schedule.prompt", module: "batched layer-major prefill (chunk 16) + shared-decode many-token IQ3_XXS kernel (grid/sign decode once per block for up to 16 tokens) + f32 Q4_K batch", location: "muse_cpu.rs forward_chunk / iq3xxs_dot_q8k_many_avx2", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "INF_MUSE_BATCH=0/1 reverts to token-by-token; INF_MUSE_M4=1 uses the older 4-token kernel; decode stays token-by-token" },
        ModuleCard { capability: "offload.layer", module: "Vulkan projection/FFN/LM-head offload for the first n decoder layers; GPU attention + VRAM KV (muse_qkprep/muse_attn) for ctx >= 64, host attention below; batched VRAM KV upload (upload_kv_all: one staging + one submit, SWA ring ranges); parallel host attention heads (attention_par) and CPU-layer SiLU; host AVX2 norms/snapshots; 2-row IQ3_XXS GEMV; greedy VRAM fit (head-first for <=32 layers)", location: "muse_gpu.rs / muse_cpu.rs / session.rs / main.rs / gemv_iq.comp / muse_qkprep.comp / muse_attn.comp", status: Status::Fast, formats: &["IQ3_XXS", "Q4_K", "Q5_K"], arches: &["muse-glimmer", "muse_glimmer"], notes: "--ngl n (default 31 + GPU head; 0 = CPU-only; --ngl 40 max layers ~36 + CPU head at ctx 4096 with VRAM KV; near-ties may flip); INF_MUSE_GPU_ATTN_MIN (default 64), INF_MUSE_GPU_ATTN=0, INF_MUSE_ATTN_PAR=0, INF_MUSE_SILU_PAR=0; fixed per-step metric = decode_ms/(N-1) non-spec; quiet window ctx 2048: short 16-gen 238.5 ms/step (CPU 409.1, 1.71x), bench 239-242 vs CPU 411.5, ~220 tokens 227-250 vs CPU 412-414 (1.72x), ~970 tokens prompt 55.0 vs 55.3 s, steps 256-280 vs CPU 423-428 (1.60x), ids match; DFlash 14/14 2009 ms ~= CPU-only 2017; first 1k-step KV sync ~20-24 ms (was ~130); GPU read ceiling ~105-112 GB/s this 6600M; ring wrap live-verified at ~2160 tokens (ctx 4096; hybrid 278-333 vs CPU 458-464 ms/step, prompt 136.4 vs 155.1 s); delta KV sync uploads only accepted draft rows after spec verify; swap-ready for RX 6600 XT (auto device pick, dynamic VRAM fit, no 6600M constants); round 100 research-derived IQ3_XXS SoA repack + 256-thread WG (bit-identical; gate/up 109->124.9, down 100->126.0 GB/s at the 125.8 GB/s copy ceiling; short 225.7 ms/step, 1.82x CPU); round 101 Q4_K r4 256-WG (bit-identical; 110.3->121.1 GB/s), Q5_K 2/4-row regressed (reverted), Qwen4 GDN state transposed coalesced (25->13 ms; decode 57.1->45.6 ms) + adaptive 90-slot cache; round 102 batched expert GEMV grid z=expert (bit-identical; 19->7 launches/layer; 48-gen 42.6->42.2 ms) + DMA findings (slot sweep 90/24/8/1 = 44.9/52.4/71.0/93.6 ms; expert DMA ~6.5 GB/s PCIe ~7.6 ms/token at 90 slots); round 103 PollSync coherent-marker submit polling (48-gen 42 -> 39 ms, exact) + opt-in lossy DLD (37 ms, diverges; default off); round 104 exact fusions q4_delta_gnorm + gemv_iq_gateup/gemv_q8_gateup (30/40 layers, 5 kernels/2 barriers vs 7/3; ~0.1-0.3 ms; DMA ~6 ms/token; LFU/decay-write negatives); round 105 gemv_iq_down8 (8 rows/wave; down 0.054->0.036 ms/layer), fixed shared Q8 fusion, deferred MoE submit (48-gen 37.7->35.1-37.3 ms; exact); mHC fusion negative; round 106 GPU-decided MoE (top-8 + LRU + device cache fill) + deferred GDN/QSA-ffn (48-gen 33.7-34.3 ms; ids exact, logits 2-3e-6 from GPU exp; exact host fallback); round 107 QSA attention on GPU (prep/select/attend) + deferred residual/PLE -> one host wait per token (48-gen 32.3-32.4 ms; ids exact, logits ~4e-6; 660 MiB QSA state at ctx 16384, cache 90->76 slots; INF_QWEN4_HOST_QSA fallback); rounds 108-111: QSA K/V history f16 then q8_0 (660->340->200 MiB @16k, cache 76->83->87 slots; INF_QWEN4_QSA_KV=f16 near-lossless; q8 logits drift ~0.03 short / ~0.4 at 2k prefill with exact ids), GQA-shared 2-WG kernel validated <=3.7e-7 but slower (env opt-in), 2058-token sparse end-to-end identical ids (GPU q8 35.5 vs host 96.5 ms/step), Qwen4 Q4SN full-state snapshots + Session prefix reuse (cached_tokens 17/17, 13/40, 64/90; ~40 ms save/~15 ms restore); round 112: femto-mini-1.0_26B (inkling2_loop) CPU reference phase 1 (PTQ1_0 type 143, prism Hadamard folding, pre=inkling2 tokenizer, full f32 reference; prompt1 8/8 + Hello 16/16 greedy ids exact vs patched llama.cpp oracle, logits r=0.99997; CPU-only ~4.3 s/token, no Vulkan/serve/vision yet); see docs/MUSE_LAYER_OFFLOAD.md" },
        ModuleCard { capability: "engine.forward", module: "MuseCpu runner + CLI run/chat/serve/bench", location: "muse_cpu.rs / muse_gpu.rs / runner.rs / session.rs / main.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "text decoder: AVX2 CPU + optional Vulkan layer offload (--ngl); prompt-lookup speculation (--spec prompt, greedy); Muse DFlash2 draft (--spec draft --draft dflash.gguf, greedy); vision in CLI run/chat (--mmproj/--image) and serve (image_url data:/file:/path, image cache)" },
        ModuleCard { capability: "schedule.spec_prompt", module: "prompt-lookup speculation: ngram drafts + batched greedy verify_drafts + KV rollback", location: "muse_cpu.rs verify_drafts / runner.rs / session.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "greedy only (non-greedy silently uses baseline); --spec prompt --spec-k 4|8; verify uses shared-decode many kernel; DFlash2 covered by schedule.spec; MTP not available" },
        ModuleCard { capability: "multimodal.vision", module: "CPU CLIP vision tower (muse-glimmer-1.5) + image preprocess + embedding injection + serve image_url", location: "muse_vision.rs / muse_cpu.rs / main.rs / server.rs", status: Status::Fast, formats: &[], arches: &["muse-glimmer", "muse_glimmer"], notes: "run/chat --mmproj/--image + serve image_url (data: base64/file:/path, no HTTP fetch; per-server image cache, multi-turn via full history); 896x896 -> 1024 emb in 37-48 s and 896x448 -> 512 emb in 22.9 s (llama 21.9 s); b13565 corners/sums: projected <=0.012 (0.1%), sum 0.017%; 16-gen 896x896 text exact vs b13565; 896x448 8-gen ids exact; date line now rendered; limits: HF zero-pad vs llama border-clamp pos, Lanczos/Pillow non-square exactness unverified, image parts render before text" },
        ModuleCard { capability: "schedule.spec", module: "Muse DFlash2 draft runtime (5-layer block, selector lattice) + verify-anchor", location: "muse_dflash.rs / muse_cpu.rs / runner.rs / session.rs", status: Status::Fast, formats: &["Q4_K", "BF16", "F32"], arches: &["muse-glimmer", "muse_glimmer"], notes: "greedy `--spec draft --draft dflash-Muse...Q4_K_M.gguf --spec-k 1..15` (or --spec auto --draft; non-greedy falls back baseline): target taps layers 2,14,26,38,50 -> fc/enc RMSNorm -> per-layer K/V (K norm+NeoX RoPE) -> raw target token_embd/MASK block -> 5 layers dynamic conv + Q/K norm + NeoX RoPE (base 500k) + non-causal SWA 2048 + SwiGLU -> output_norm -> raw Q5_K head -> top-16 selector lattice; p2 16-gen ids exact 14/14 accepted gen 9.51->3.34 s (2.85x), n20 12.12->5.85 s (2.07x), n8 2.30 s; short 8-gen exact but slower (2/9 accepted; ref also slower); snapshots disabled under DFlash; draft weights f32 ~11 GiB (2.6 s load), ring 84 MiB; raw U_t uses Q8_K hidden vs ref f32 (acceptance may differ)" },
    ]
}

#[derive(Clone, Debug)]
pub struct Resolved {
    pub module: String,
    pub location: String,
    pub status: Status,
    pub note: String,
    pub missing_formats: Vec<String>,
}

/// Resolve one capability requirement for an architecture. Picks the best
/// registered implementation per format; the weakest covered status wins and
/// uncovered formats are reported (status becomes Partial at best).
pub fn resolve(capability: &str, formats: &[String], arch: &str) -> Resolved {
    let cards: Vec<&ModuleCard> = module_cards()
        .iter()
        .filter(|c| {
            c.capability == capability && (c.arches.is_empty() || c.arches.contains(&arch))
        })
        .collect();
    let covers = |c: &ModuleCard, f: &str| c.formats.is_empty() || c.formats.contains(&f);
    let mut chosen: Vec<&ModuleCard> = Vec::new();
    let mut missing = Vec::new();
    if formats.is_empty() {
        if let Some(best) = cards.iter().copied().max_by_key(|c| c.status.rank()) {
            chosen.push(best);
        }
    } else {
        for f in formats {
            match cards
                .iter()
                .copied()
                .filter(|c| covers(c, f))
                .max_by_key(|c| c.status.rank())
            {
                Some(c) => {
                    if !chosen.iter().any(|x| std::ptr::eq(*x, c)) {
                        chosen.push(c);
                    }
                }
                None => missing.push(f.clone()),
            }
        }
    }
    if chosen.is_empty() {
        return Resolved {
            module: "(missing)".into(),
            location: "-".into(),
            status: Status::Missing,
            note: format!("no registered module for {capability}"),
            missing_formats: missing,
        };
    }
    let status = chosen.iter().map(|c| c.status).min().unwrap();
    let status = if !missing.is_empty() && status.rank() > Status::Partial.rank() {
        Status::Partial
    } else {
        status
    };
    let mut modules: Vec<&str> = Vec::new();
    let mut locs: Vec<&str> = Vec::new();
    let mut notes: Vec<&str> = Vec::new();
    for c in &chosen {
        for v in c.module.split(" + ") {
            if !modules.contains(&v) {
                modules.push(v);
            }
        }
        for v in c.location.split(" / ") {
            if !locs.contains(&v) {
                locs.push(v);
            }
        }
        if !c.notes.is_empty() && !notes.contains(&c.notes) {
            notes.push(c.notes);
        }
    }
    if !missing.is_empty() {
        notes.push("uncovered formats: see missing_formats");
    }
    Resolved {
        module: modules.join(" + "),
        location: locs.join(" / "),
        status,
        note: notes.join("; "),
        missing_formats: missing,
    }
}

#[derive(Clone, Debug, Default)]
pub struct ModelFeatures {
    pub arch: String,
    pub layers: u32,
    pub mtp_layers: u32,
    pub hidden: u32,
    pub n_heads: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub shards: usize,
    pub tensors: usize,
    pub total_mib: f64,
    pub residual: String,
    pub mhc_count: u32,
    pub mhc_rank: u32,
    pub full_layers: u32,
    pub gdn_layers: u32,
    pub qsa_layers: u32,
    pub indexer_heads: u32,
    pub indexer_dim: u32,
    pub indexer_top_k: u32,
    pub moe_layers: u32,
    pub n_experts: u32,
    pub n_used: u32,
    pub expert_formats: Vec<String>,
    pub shared_expert: bool,
    pub shared_formats: Vec<String>,
    pub ple: bool,
    pub mtp: bool,
    pub token_embd_ty: String,
    pub output_ty: String,
    pub attn_formats: Vec<String>,
    pub gdn_formats: Vec<String>,
    pub quant_hist: BTreeMap<String, usize>,
}

fn push_unique(v: &mut Vec<String>, s: &str) {
    if !v.iter().any(|x| x == s) {
        v.push(s.to_string());
    }
}

pub fn probe_features(g: &GgufSet) -> Result<ModelFeatures, String> {
    let cfg = ModelConfig::from_gguf_set(g)?;
    let mut f = ModelFeatures {
        arch: cfg.arch.clone(),
        layers: cfg.n_layers,
        mtp_layers: cfg.qwen4.as_ref().map(|q| q.nextn_layers).unwrap_or(0),
        hidden: cfg.hidden,
        n_heads: cfg.n_heads,
        n_kv: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        vocab: cfg.vocab,
        shards: g.shards.len(),
        n_experts: cfg.n_experts,
        n_used: cfg.n_experts_used,
        ..Default::default()
    };
    for (t, _) in g.tensors() {
        f.tensors += 1;
        f.total_mib += t.byte_size as f64 / 1048576.0;
        *f.quant_hist.entry(t.ty.name().to_string()).or_default() += 1;
    }
    let ty_of = |name: &str| -> Option<String> { g.tensor(name).map(|t| t.ty.name().to_string()) };
    f.token_embd_ty = ty_of("token_embd.weight").unwrap_or_else(|| "?".into());
    f.output_ty = ty_of("output.weight")
        .or_else(|| ty_of("token_embd.weight"))
        .unwrap_or_else(|| "?".into());
    let q4 = cfg.qwen4.as_ref();
    f.residual = if q4.is_some() {
        "mHC".into()
    } else {
        "plain".into()
    };
    if let Some(q4) = q4 {
        f.mhc_count = q4.hc_count;
        f.mhc_rank = q4.hc_low_rank;
        f.indexer_heads = q4.indexer_heads;
        f.indexer_dim = q4.indexer_key_len;
        f.indexer_top_k = q4.indexer_top_k;
        f.ple = !q4.ple_layers.is_empty();
        if q4.nextn_layers > 0 {
            f.mtp = true;
        }
    }
    if f.mtp_layers == 0 {
        let nextn = format!("blk.{}.nextn.eh_proj.weight", cfg.n_layers);
        let eh = format!("blk.{}.eh_proj.weight", cfg.n_layers);
        if g.tensor(&nextn).is_some() || g.tensor(&eh).is_some() {
            f.mtp = true;
            f.mtp_layers = 1;
        }
    }
    let mut gate_formats = BTreeSet::new();
    let mut down_formats = BTreeSet::new();
    let mut shared_formats = BTreeSet::new();
    for l in 0..cfg.n_layers {
        let pre = format!("blk.{l}.");
        // Mixer kind.
        let recurrent = if let Some(q4) = q4 {
            q4.recurrent_layers.get(l as usize).copied().unwrap_or(false)
        } else if matches!(cfg.arch.as_str(), "qwen35" | "qwen35moe") {
            g.tensor(&format!("{pre}attn_qkv.weight")).is_some()
                || g.tensor(&format!("{pre}attn_qkv_gate.weight")).is_some()
        } else {
            false
        };
        if recurrent {
            f.gdn_layers += 1;
            for n in ["attn_qkv.weight", "attn_qkv_gate.weight", "ssm_out.weight", "ssm_beta_alpha.weight"] {
                if let Some(t) = ty_of(&format!("{pre}{n}")) {
                    push_unique(&mut f.gdn_formats, &t);
                }
            }
        } else {
            f.full_layers += 1;
            for n in ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight"] {
                if let Some(t) = ty_of(&format!("{pre}{n}")) {
                    push_unique(&mut f.attn_formats, &t);
                }
            }
            if let Some(q4) = q4 {
                if q4.compress_ratios.get(l as usize).copied().unwrap_or(0) > 0
                    && g.tensor(&format!("{pre}indexer.q_proj.weight")).is_some()
                {
                    f.qsa_layers += 1;
                }
            }
        }
        // MoE expert formats (all experts share one tensor type per direction).
        if let Some(t) = ty_of(&format!("{pre}ffn_gate_exps.weight")) {
            f.moe_layers += 1;
            gate_formats.insert(t.clone());
            if let Some(u) = ty_of(&format!("{pre}ffn_up_exps.weight")) {
                if u != t {
                    gate_formats.insert(u);
                }
            }
        }
        if let Some(t) = ty_of(&format!("{pre}ffn_down_exps.weight")) {
            down_formats.insert(t);
        }
        for n in ["ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"] {
            if let Some(t) = ty_of(&format!("{pre}{n}")) {
                f.shared_expert = true;
                shared_formats.insert(t);
            }
        }
        if g.tensor(&format!("{pre}ffn_gate_inp_shexp.weight")).is_some() {
            f.shared_expert = true;
        }
    }
    if gate_formats.is_empty() && f.moe_layers == 0 {
        // Some archs may name experts differently; probe a single fallback layer.
        if let Some(t) = ty_of("blk.1.ffn_gate_exps.weight") {
            gate_formats.insert(t);
            f.moe_layers = 1;
        }
    }
    f.expert_formats = gate_formats.union(&down_formats).cloned().collect();
    f.shared_formats = shared_formats.into_iter().collect();
    Ok(f)
}

#[derive(Clone, Debug)]
pub struct FlowStep {
    pub stage: String,
    pub need: String,
    pub module: String,
    pub location: String,
    pub status: Status,
    pub note: String,
    pub missing_formats: Vec<String>,
    pub capability: String,
}

#[derive(Clone, Debug)]
pub struct FlowReport {
    pub model: String,
    pub features: ModelFeatures,
    pub steps: Vec<FlowStep>,
    pub gaps: Vec<String>,
    pub next: Vec<String>,
}

fn step(
    steps: &mut Vec<FlowStep>,
    arch: &str,
    cap: &str,
    stage: &str,
    need: impl Into<String>,
    formats: &[String],
    extra: &str,
) {
    let r = resolve(cap, formats, arch);
    let mut note = r.note;
    if !extra.is_empty() {
        if !note.is_empty() {
            note.push_str("; ");
        }
        note.push_str(extra);
    }
    steps.push(FlowStep {
        stage: stage.to_string(),
        need: need.into(),
        module: r.module,
        location: r.location,
        status: r.status,
        note,
        missing_formats: r.missing_formats,
        capability: cap.to_string(),
    });
}

pub fn build_flow(f: &ModelFeatures) -> Vec<FlowStep> {
    let arch = f.arch.as_str();
    let mut steps = Vec::new();
    step(&mut steps, arch, "loader.gguf", "loader", format!("split GGUF: {} shards, {} tensors, {:.0} MiB", f.shards, f.tensors, f.total_mib), &[], "");
    step(&mut steps, arch, "tokenizer.gguf", "tokenizer", "GGUF tokenizer + pre-tokenizer", &[], "");
    step(&mut steps, arch, "embedding.token", "embedding", format!("token_embd ({})", f.token_embd_ty), &[f.token_embd_ty.clone()], "");
    if f.residual == "mHC" {
        let fmts = Vec::new();
        step(&mut steps, arch, "residual.hyper", "residual", format!("mHC {} streams, low_rank {}", f.mhc_count, f.mhc_rank), &fmts, "");
    } else {
        step(&mut steps, arch, "residual.plain", "residual", "plain residual add", &[], "");
    }
    if f.ple {
        let fmts = Vec::new();
        step(&mut steps, arch, "embedding.ple", "ple", "PLE ngram hash + Q8_0 table gather + conv/norm/gate (layer 1)", &fmts, "");
    }
    if f.full_layers > 0 {
        let fmts = f.attn_formats.clone();
        if f.qsa_layers > 0 {
            let empty = Vec::new();
            step(&mut steps, arch, "attn.indexer.score", "indexer", format!("QSA lightning indexer {} heads x {} dims, top_k {}", f.indexer_heads, f.indexer_dim, f.indexer_top_k), &empty, "");
            step(&mut steps, arch, "attn.sparse_indexer", "indexer.select", "pooled-key top-k + tail mask + sparse GQA attention", &empty, "");
        }
        step(&mut steps, arch, "attn.full", "mixer.full", format!("{} full-attention layer(s), GQA {}/{} x{}", f.full_layers, f.n_heads, f.n_kv, f.head_dim), &fmts, "");
    }
    if f.gdn_layers > 0 {
        let fmts = f.gdn_formats.clone();
        step(&mut steps, arch, "mixer.gdn", "mixer.gdn", format!("{} GDN layer(s): conv4 + delta rule + gated norm", f.gdn_layers), &fmts, "");
    }
    if f.moe_layers > 0 {
        let fmts = f.expert_formats.clone();
        let empty = Vec::new();
        step(&mut steps, arch, "moe.router", "moe.router", format!("{} MoE layer(s), {} experts top-{} (F32 router)", f.moe_layers, f.n_experts, f.n_used), &empty, "");
        step(&mut steps, arch, "moe.grouped", "moe.grouped", format!("grouped-by-expert prefill over formats {:?}", fmts), &fmts, "");
        step(&mut steps, arch, "moe.per_token", "moe.fallback", format!("per-token routed MoE for formats {:?}", fmts), &fmts, "");
        if f.shared_expert {
            let sfmts = f.shared_formats.clone();
            step(&mut steps, arch, "moe.shared", "moe.shared", format!("always-on shared expert + sigmoid gate ({:?})", sfmts), &sfmts, "");
        }
        step(&mut steps, arch, "moe.expert_staging", "moe.cache", "expert cache/arena + staging + overlap", &[], "");
    }
    step(&mut steps, arch, "head.lm", "head", format!("{} + lm_head ({})", if f.residual == "mHC" { "output_hc mix" } else { "final norm" }, f.output_ty), &[f.output_ty.clone()], "");
    step(&mut steps, arch, "state.kv", "state.kv", "per-layer KV cache (full attention)", &[], "");
    if f.gdn_layers > 0 {
        step(&mut steps, arch, "state.recurrent", "state.gdn", "per-layer GDN conv + delta state", &[], "");
    }
    if f.qsa_layers > 0 {
        step(&mut steps, arch, "state.indexer_pool", "state.indexer", "per-layer QSA raw/pooled key pool + cell mapping", &[], "");
    }
    if f.ple {
        step(&mut steps, arch, "state.ple_history", "state.ple", "PLE ngram window/EOS cut + conv history", &[], "");
    }
    step(&mut steps, arch, "state.snapshot", "state.snapshot", "prefix snapshots / rollback", &[], "");
    step(&mut steps, arch, "schedule.prompt", "schedule.read", "batched prompt prefill + staging overlap", &[], "");
    if matches!(arch, "muse-glimmer" | "muse_glimmer") {
        step(&mut steps, arch, "schedule.spec_prompt", "spec_prompt", "prompt-lookup speculation (--spec prompt; batched greedy verify)", &[], "");
    }
    if f.mtp {
        step(&mut steps, arch, "schedule.spec", "schedule.spec", "native MTP speculative drafting", &[], "");
    }
    step(&mut steps, arch, "engine.forward", "engine.wiring", "runner + CLI + sampler + chat/serve integration", &[], "");
    if matches!(arch, "muse-glimmer" | "muse_glimmer") {
        step(&mut steps, arch, "multimodal.vision", "vision", "mmproj vision tower + image embeddings", &[], "");
        step(&mut steps, arch, "schedule.spec", "dflash2", "DFlash2 draft head / speculative decoding", &[], "");
    }
    steps
}

fn collect_next(steps: &[FlowStep]) -> Vec<String> {
    let mut next = Vec::new();
    for s in steps {
        if s.status == Status::Fast || s.status == Status::Generic {
            continue;
        }
        let msg = match (s.capability.as_str(), s.status) {
            ("engine.forward", _) => "Wire the architecture recipe into the shared runtime (token path first): weight store/streamer, state stores, blocks, sampler, CLI.".to_string(),
            ("moe.grouped", _) if !s.missing_formats.is_empty() => format!(
                "Reuse moe.rs encode_expert_group/gather_rows/group-accum; add grouped kernels/wiring for missing expert formats [{}] (gemm_iq2s_n64 already handles IQ2_S ty=1); port grouped prefill into qwen35moe for read speed.",
                s.missing_formats.join(", ")
            ),
            ("moe.grouped", _) => "Port the moe.rs grouped-by-expert prefill into this architecture (token lists, weight reuse, arena/cache overlap).".to_string(),
            ("attn.sparse_indexer", _) => "Implement the indexer block: reuse qsa_score + CPU QsaKeyPool/selection; add GPU top-k/pool selection + sparse GQA attention over selected cells, persistent indexer pool/KV.".to_string(),
            ("moe.expert_staging", _) => "Add expert cache/arena + staging + overlap for this architecture's formats (reuse qwen35moe slot cache or moe.rs host arena).".to_string(),
            ("schedule.prompt", _) => "Add batched/layer-major prompt schedule (reuse qwen35moe MoeBatch/forward_batch_chunk or dense Batch).".to_string(),
            ("schedule.spec", _) if s.note.contains("DFlash2") => "Implement a Muse DFlash2 draft runtime (draft GGUF + encoder/conv/selector + KV injection) on top of verify_drafts; prompt-lookup already works.".to_string(),
            ("schedule.spec", _) => "Wire native MTP (nextn eh_proj/enorm/hnorm/hc_head + MoE) or rely on generic draft/prompt speculation.".to_string(),
            ("multimodal.vision", _) => "Add serve image_url/data-URL multi-turn history + non-square/Lanczos validation; CLI run/chat vision (mmproj + embedding injection) is wired and numerically checked against b13565.".to_string(),
            ("attn.full", _) => "Wire batched attention for this architecture (BF16 GEMM / QSA indexer selection).".to_string(),
            ("residual.hyper", _) => "Wire mHC weights (`hc_scale_folded`, head mixer output_hc_*) into the runtime.".to_string(),
            ("embedding.ple", _) => "Wire PLE table gather + layer-1 ngram/conv state into the runtime.".to_string(),
            ("mixer.gdn", _) => "Wire GDN real weights (attn_qkv_gate/ssm_beta_alpha/ssm_out) + per-layer state; reuse q4_gnorm GPU step.".to_string(),
            ("head.lm", _) => "Wire output_hc mix + lm_head + sampler.".to_string(),
            ("state.kv", _) | ("state.recurrent", _) | ("state.indexer_pool", _) | ("state.ple_history", _) => "Promote the CPU/reference state to persistent runtime state (GPU/host buffers + snapshot support).".to_string(),
            ("moe.shared", _) => "Wire shared expert (Q8_0/Q4_K) + sigmoid gate into the runtime.".to_string(),
            ("moe.per_token", _) => "Wire the per-token GEMV fallback for these expert formats; then move to grouped.".to_string(),
            ("state.snapshot", _) => "Reuse serve snapshot policy once state kwargs are implemented.".to_string(),
            _ => format!("[{}] {}", s.stage, s.note),
        };
        if !next.contains(&msg) {
            next.push(msg);
        }
    }
    next
}

pub fn flow_report(g: &GgufSet) -> Result<FlowReport, String> {
    let features = probe_features(g)?;
    let steps = build_flow(&features);
    let gaps: Vec<String> = steps
        .iter()
        .filter(|s| s.status != Status::Fast)
        .map(|s| {
            let miss = if s.missing_formats.is_empty() {
                String::new()
            } else {
                format!(" [missing: {}]", s.missing_formats.join(", "))
            };
            format!("{} {} ({}){}{}", s.stage, s.need, s.status.label(), miss, if s.note.is_empty() { String::new() } else { format!(" — {}", s.note) })
        })
        .collect();
    let next = collect_next(&steps);
    Ok(FlowReport { model: String::new(), features, steps, gaps, next })
}

impl FlowReport {
    pub fn render_lines(&self) -> Vec<String> {
        let f = &self.features;
        let mut out = Vec::new();
        out.push(format!("model: {} ({} shard(s), {} tensors, {:.0} MiB)", self.model, f.shards, f.tensors, f.total_mib));
        out.push(format!(
            "features: arch={} blocks={}+{}mtp hidden={} heads={}/{}x{} vocab={}",
            f.arch, f.layers, f.mtp_layers, f.hidden, f.n_heads, f.n_kv, f.head_dim, f.vocab
        ));
        out.push(format!(
            "  residual={}{} mixers: full={} gdn={} qsa={} moe={} ({}/{} experts, formats {:?}) shared={}{} ple={} mtp={}",
            f.residual,
            if f.mhc_count > 0 { format!("(hc={},rank={})", f.mhc_count, f.mhc_rank) } else { String::new() },
            f.full_layers, f.gdn_layers, f.qsa_layers, f.moe_layers, f.n_used, f.n_experts, f.expert_formats, f.shared_expert,
            if f.shared_expert { format!(" {:?}", f.shared_formats) } else { String::new() },
            f.ple, f.mtp
        ));
        out.push(format!(
            "  quant histogram: {}",
            f.quant_hist.iter().map(|(k, v)| format!("{k}:{v}")).collect::<Vec<_>>().join(" ")
        ));
        out.push("".into());
        out.push(format!(
            "{:<4} {:<15} {:<8} {:<55} {:<46} {:<9} {}",
            "#", "stage", "status", "need", "ref/method", "reuse", "notes"
        ));
        for (i, s) in self.steps.iter().enumerate() {
            let mut note = s.note.clone();
            if !s.missing_formats.is_empty() {
                if !note.is_empty() {
                    note.push_str("; ");
                }
                note.push_str(&format!("missing formats: {}", s.missing_formats.join(", ")));
            }
            out.push(format!(
                "{:<4} {:<15} {:<8} {:<55} {:<46} {:<9} {}",
                i + 1,
                s.stage,
                s.status.label(),
                s.need,
                s.module,
                s.location,
                note
            ));
        }
        out.push("".into());
        if self.gaps.is_empty() {
            out.push("gaps: none".into());
        } else {
            out.push("gaps:".into());
            for g in &self.gaps {
                out.push(format!("  - {g}"));
            }
        }
        out.push("".into());
        out.push("next / reuse plan:".into());
        if self.next.is_empty() {
            out.push("  - none (fast path complete for this architecture)".into());
        } else {
            for n in &self.next {
                out.push(format!("  - {n}"));
            }
        }
        out
    }
}

pub fn flow_lines(g: &GgufSet, model: &str) -> Result<Vec<String>, String> {
    let mut report = flow_report(g)?;
    report.model = model.to_string();
    Ok(report.render_lines())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fmts(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn grouped_moe_resolution_reuses_moe_path_and_names_gaps() {
        // Qwen3/E​RNIE: grouped path already wired.
        let r = resolve("moe.grouped", &fmts(&["Q4_K", "Q6_K"]), "qwen3moe");
        assert_eq!(r.status, Status::Fast);
        assert!(r.module.contains("encode_expert_group"));
        // qwen35moe: IQ3_XXS/IQ4_XS covered by the moe.rs pattern, IQ2_S is the gap.
        let r = resolve("moe.grouped", &fmts(&["IQ2_S", "IQ3_XXS", "IQ4_XS"]), "qwen35moe");
        assert_eq!(r.status, Status::Partial);
        assert_eq!(r.missing_formats, vec!["IQ2_S".to_string()]);
        assert!(r.module.contains("moe.rs"));
        // qwen4: extra IQ1_M/IQ2_XXS/IQ2_XS are gaps too; per-token fallback covers all.
        let r = resolve("moe.grouped", &fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "Q4_K"]), "qwen4exp");
        assert_eq!(r.status, Status::Partial);
        let miss = r.missing_formats.join(",");
        for f in ["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S"] {
            assert!(miss.contains(f), "missing {f} in {miss}");
        }
        let r = resolve(
            "moe.per_token",
            &fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS", "Q4_K"]),
            "qwen4exp",
        );
        assert_eq!(r.status, Status::Partial); // primitives exist, engine wiring open
    }

    #[test]
    fn qwen4_flow_marks_engine_and_sparse_attention_missing() {
        let steps = build_flow(&ModelFeatures {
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
            expert_formats: fmts(&["IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_S", "IQ3_XXS", "Q4_K"]),
            shared_expert: true,
            shared_formats: fmts(&["Q8_0"]),
            ple: true,
            mtp: true,
            token_embd_ty: "BF16".into(),
            output_ty: "Q6_K".into(),
            attn_formats: fmts(&["BF16", "Q4_K", "Q5_K", "Q6_K"]),
            gdn_formats: fmts(&["Q4_K", "Q6_K", "BF16"]),
            quant_hist: BTreeMap::new(),
        });
        let get = |cap: &str| steps.iter().find(|s| s.capability == cap).unwrap_or_else(|| panic!("no step {cap}"));
        assert_eq!(get("engine.forward").status, Status::Missing);
        assert_eq!(get("attn.sparse_indexer").status, Status::Missing);
        assert_eq!(get("attn.indexer.score").status, Status::Partial);
        assert_eq!(get("mixer.gdn").status, Status::Partial);
        assert_eq!(get("residual.hyper").status, Status::Partial);
        assert_eq!(get("embedding.ple").status, Status::Partial);
        assert_eq!(get("moe.expert_staging").status, Status::Missing);
        assert_eq!(get("schedule.prompt").status, Status::Missing);
        assert_eq!(get("schedule.spec").status, Status::Missing);
    }
}
