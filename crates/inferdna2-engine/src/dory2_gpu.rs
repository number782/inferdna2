//! Dory 2.0 4B (`dory2`) Vulkan engine — phase 2 of the Dory-in-inf port.
//!
//! This is a correctness-first GPU implementation of the full looped schedule
//! (see `dory2_cpu.rs` for the authoritative CPU reference / fork math). It
//! reuses the generic Q4_K/Q6_K GEMV kernels and RMSNorm from `FwdKernels`,
//! adds one generic elementwise shader (`dory2_elem.comp`), and calls the GDP
//! (`dory2_gdp_gpu.rs`) and NoPE-GQA (`dory2_attn_gpu.rs`) kernel modules.
//!
//! Execution model (initial): one token at a time, like decode. For each token
//! one command buffer records: embed -> 14 input layers -> `L` loops of 24
//! recurrent layers + loop seam/state update -> 14 output layers -> final norm
//! + lm_head. KV slots are f16-packed per virtual attention layer (`per_loop`)
//! or shared per physical recurrent layer (`last_loop`); every virtual GDP
//! layer owns its own state + conv history. Weights stay quantized (Q4_K/Q6_K)
//! in VRAM; F32 vectors/biases live in a separate `vecs` buffer; activations
//! live in one `arena` buffer (see the `*_OFF` constants). Quantized matmuls
//! use f32 activations on the GPU (the fork's CPU oracle additionally emulates
//! Q8_K activation quantization; see the fragile-margin validation rule in
//! `tools/ref/round139_report.md`).
//!
//! Env: `INF_DORY_GPU_TRACE=1` prints per-token timings (prefill/decode).

#![allow(dead_code)]

use std::collections::HashMap;
use std::cell::Cell;
use std::time::Instant;

use ash::vk;
use inferdna2_gguf::{dequantize_row, GgmlType, Gguf};
use inferdna2_kernels::FwdKernels;
use inferdna2_model::{validate_dory2, Dory2Config, ModelConfig};
use inferdna2_vulkan::{push_u32s, shaders, Buffer, Kernel, Vulkan};

use crate::dory2_attn_gpu::DoryAttnKernels;
use crate::dory2_cpu::{Dory2Cpu, Dory2GenResult};
use crate::dory2_gdp_gpu::DoryGdpKernels;

// Fixed Dory 2.0 4B geometry (verified against ModelConfig in `load`).
const HIDDEN: usize = 3072;
const FFN: usize = 12288;
const N_INPUT: usize = 14;
const N_RECURRENT: usize = 24;
const N_OUTPUT: usize = 14;
const N_HEAD: usize = 24;
const N_KV_HEAD: usize = 8;
const HD: usize = 128;
const Q_DIM: usize = N_HEAD * HD; // 3072
const KV_DIM: usize = N_KV_HEAD * HD; // 1024
const HV: usize = 96;
const HK: usize = 8;
const SK: usize = 64;
const SV: usize = 32;
const M_HH: usize = 3;
const D_CONV: usize = 4;
const KD: usize = HK * SK; // 512
const VD: usize = HV * SV; // 3072
const CONV_DIM: usize = M_HH * VD + (M_HH + 1) * KD; // 11264
const COND_HIDDEN: usize = 256;
const MAX_LOOPS: usize = 4;
const GDP_S: usize = HV * SV * SK; // 196608
const GDP_HIST: usize = (D_CONV - 1) * CONV_DIM; // 33792
// Full-state snapshot format (KV used rows + GDP delta state + conv history).
const SNAP_MAGIC: u32 = 0x5332_4744; // "D2GS"
const SNAP_VERSION: u32 = 1;
const SNAP_STAGE_BYTES: u64 = 8 * 1024 * 1024;

// ---- activation arena layout (f32 element offsets) --------------------------
const H0: usize = 0;
const H1: usize = 3072;
const XN: usize = 6144;
const SUB: usize = 9216;
const SUB2: usize = 12288;
const TMP: usize = 15360;
const TMP2: usize = 18432;
const TMP3: usize = 21504;
const RANK: usize = 24576;
const INPUT_H: usize = 27648;
const LOOP_IN: usize = 30720;
const STATE: usize = 33792;
const NEW_STATE: usize = 36864;
const UPD: usize = 39936;
const BETA: usize = 43008;
const GATE: usize = 46080;
const ATTN_Q: usize = 49152;
const ATTN_K: usize = 52224;
const ATTN_V: usize = 53248;
const GDP_MIX: usize = 54272;
const GDP_CV: usize = 65536;
const GDP_Z: usize = 76800;
const GDP_Y: usize = 79872;
const GDP_A: usize = 82944;
const GDP_B: usize = 83040;
const FFN_UP: usize = 83328;
const EMBED: usize = 95616;
const OUT_NORM: usize = 98688;
const CONDS: usize = 101760;
/// Q8_K-rounded copy of a GEMV input activation (max in_dim = FFN 12288).
const QACT: usize = 102784;
// ---- batched prefill arena (layer-major prompt chunks, up to BATCH_MAX) ----
// Rows are contiguous `[token][dim]`, matching the generic GEMM output layout;
// single-token kernels are called with per-row offsets for stateful ops.
const BATCH_MAX: usize = 16;
const BS_HID: usize = BATCH_MAX * HIDDEN;
const BS_FFN: usize = BATCH_MAX * FFN;
const BS_RANK: usize = BATCH_MAX * 256;
const BS_KV: usize = BATCH_MAX * KV_DIM;
const BS_GV: usize = BATCH_MAX * (M_HH * VD); // GDP v: 9216/row
const BS_GK: usize = BATCH_MAX * (M_HH * KD); // GDP k: 1536/row
const BS_GQ: usize = BATCH_MAX * KD; // GDP q: 512/row
const BS_A: usize = BATCH_MAX * HV; // GDP alpha: 96/row
const BS_B: usize = BATCH_MAX * (M_HH * HV); // GDP beta: 288/row
const BS_CV: usize = BATCH_MAX * CONV_DIM; // conv output [v|k|q]: 11264/row
const BOFF: usize = 115072;
const BO_X0: usize = BOFF;
const BO_X1: usize = BO_X0 + BS_HID;
const BO_XN: usize = BO_X1 + BS_HID;
const BO_SUB: usize = BO_XN + BS_HID;
const BO_SUB2: usize = BO_SUB + BS_HID;
const BO_FFN: usize = BO_SUB2 + BS_HID;
const BO_RANK: usize = BO_FFN + BS_FFN;
const BO_Q: usize = BO_RANK + BS_RANK;
const BO_K: usize = BO_Q + BS_HID;
const BO_V: usize = BO_K + BS_KV;
const BO_GV: usize = BO_V + BS_KV;
const BO_GK: usize = BO_GV + BS_GV;
const BO_GQ: usize = BO_GK + BS_GK;
const BO_Z: usize = BO_GQ + BS_GQ;
const BO_A: usize = BO_Z + BS_HID;
const BO_B: usize = BO_A + BS_A;
const BO_INH: usize = BO_B + BS_B;
const BO_STATE: usize = BO_INH + BS_HID;
const BO_LOOP: usize = BO_STATE + BS_HID;
const BO_UPD: usize = BO_LOOP + BS_HID;
const BO_BETA: usize = BO_UPD + BS_HID;
const BO_NEWST: usize = BO_BETA + BS_HID;
const BO_GATE: usize = BO_NEWST + BS_HID;
/// Batched GDP Y (delta output) rows: [m][3072] (reuses the unused gate slot).
const BO_Y: usize = BO_GATE;
/// Batched GDP conv output rows: [m][11264] packed [v | k | q].
const BO_CV: usize = BO_GATE + BS_HID;
const ARENA_FLOATS: usize = BO_CV + BS_CV;

// Elementwise ops (must match shaders/dory2_elem.comp).
const OP_FILM_VEC: u32 = 0;
const OP_MAD_VEC: u32 = 1;
const OP_RELU2: u32 = 3;
const OP_BETA: u32 = 4;
const OP_LERP: u32 = 5;
const OP_ADD_CONST: u32 = 6;
const OP_ADD: u32 = 8;
const OP_ADD_VEC: u32 = 9;
const OP_COPY: u32 = 10;
const OP_MUL: u32 = 11;
const OP_MAD3: u32 = 12;
const OP_FILM_ARENA: u32 = 13;
// Batched broadcast ops (p1 = row length; vector indexed by i % row).
const OP_FILM_BCAST: u32 = 16;
const OP_MUL_BCAST: u32 = 17;
const OP_MAD3_BCAST: u32 = 18;
const OP_ADD_VEC_BCAST: u32 = 19;
const OP_BETA_BCAST: u32 = 20;
const OP_LERP_BCAST_B: u32 = 21;

#[derive(Clone, Copy, Debug)]
struct Mat {
    /// Byte offset into the device weights buffer.
    off: u32,
    ty: GgmlType,
    in_dim: u32,
    out_dim: u32,
}

#[derive(Clone, Copy, Debug)]
struct LayerCond {
    gamma: Mat,
    gamma_b: usize,
    beta: Mat,
    beta_b: usize,
    gate: Mat,
    gate_b: usize,
    adapter_gate: Mat,
    adapter_gate_b: usize,
    adapter_down: Mat,
    adapter_up: Mat,
}

#[derive(Clone, Copy, Debug)]
enum LayerKind {
    Mlp {
        up: Mat,
        down: Mat,
    },
    Attn {
        q: Mat,
        k: Mat,
        v: Mat,
        o: Mat,
    },
    Gdp {
        q: Mat,
        k: Mat,
        v: Mat,
        z: Mat,
        alpha: Mat,
        beta: Mat,
        out: Mat,
        conv: usize,
        dt: usize,
        ssa: usize,
        norm: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct LayerW {
    norm: usize,
    kind: LayerKind,
    cond: Option<LayerCond>,
}

#[derive(Clone, Copy, Debug)]
struct Globals {
    emb_row_bytes: usize,
    emb_ty: GgmlType,
    output: Mat,
    output_norm: usize,
    state_alpha: usize,
    state_update: Mat,
    state_update_b: usize,
    cond_up: Mat,
    cond_up_b: usize,
    cond_down: Mat,
    cond_down_b: usize,
    entry_norm: usize,
    entry_gamma: Mat,
    entry_gamma_b: usize,
    entry_beta: Mat,
    entry_beta_b: usize,
    exit_gate: Mat,
    exit_gate_b: usize,
    input_mix: Mat,
    input_mix_b: usize,
}

#[derive(Debug)]
struct Schedule {
    physical: Vec<usize>,
    cond_k: Vec<Option<usize>>,
    kv_slot: Vec<Option<usize>>,
    gdp_slot: Vec<Option<usize>>,
    n_kv: usize,
    n_gdp: usize,
    gdp_phys: Vec<usize>,
    kv_phys: Vec<usize>,
}

/// Dory 2.0 4B Vulkan engine.
pub struct Dory2Gpu {
    vk: Vulkan,
    g: Gguf,
    cfg: ModelConfig,
    d: Dory2Config,
    loops: u32,
    kv_mode: String,
    max_ctx: usize,
    pos: usize,
    /// Logits of the most recent token whose forward computed lm_head
    /// (Session/chat/serve `Runner::logits`).
    last_logits: Vec<f32>,
    eps: f32,
    globals: Globals,
    layers: Vec<LayerW>,
    sched: Schedule,
    weights: Buffer,
    vecs: Buffer,
    arena: Buffer,
    kv_k: Buffer,
    kv_v: Buffer,
    gdp_state: Buffer,
    gdp_hist: Buffer,
    /// Host-visible staging buffer used by snapshot save/restore region copies.
    snap: Buffer,
    /// `INF_DORY_SNAPSHOT=0` disables snapshot/prefix reuse (full replay).
    snapshots_on: bool,
    logits_host: Buffer,
    kernels: FwdKernels,
    elem: Kernel,
    actq: Kernel,
    /// Optional Q8_K activation round-trip before each quantized matmul (fork
    /// CPU `vec_dot_type=Q8_K` emulation). Default **off**: pure f32 activations
    /// are faster and keep every oracle mismatch at fragile steps (see
    /// round140_report.md). Enable with `INF_DORY_Q8K=1` (or
    /// `INF_DORY_GPU_PURE=0`) for the closer-to-CPU-ref trajectory.
    actq_on: bool,
    r4_on: bool,
    /// Minimum out_dim for the 4-rows/wave Q4_K GEMV (default 4096; lower
    /// `INF_DORY_R4_MIN` to use it for the 3072/1536/1024-wide projections too).
    r4_min: u32,
    /// lm_head GEMV kernel kind (0 Q4 plain, 1 Q4 r4, 2 Q6 plain, 3 Q6 r2).
    head_kind: u8,
    /// Cached `(source offset, n)` currently rounded into `arena[QACT]`; lets
    /// multiple GEMVs from the same activation share one Q8_K round-trip.
    /// Invalidated by any other arena write.
    actq_cache: Cell<Option<(usize, usize)>>,
    gdp: DoryGdpKernels,
    attn: DoryAttnKernels,
    rms_set: vk::DescriptorSet,
    elem_set: vk::DescriptorSet,
    head_set: vk::DescriptorSet,
    conv_sets: Vec<vk::DescriptorSet>,
    delta_sets: Vec<vk::DescriptorSet>,
    gnorm_sets: Vec<vk::DescriptorSet>,
    kv_append_sets: Vec<vk::DescriptorSet>,
    attend_sets: Vec<vk::DescriptorSet>,
    actq_sets: HashMap<u32, vk::DescriptorSet>,
    gemv_sets: HashMap<(u8, u32, u32), vk::DescriptorSet>,
    /// Batched-prefill GEMM sets keyed `(weights byte off, quant type, x off, o off)`.
    gemm_sets: HashMap<(u32, u8, u32, u32), vk::DescriptorSet>,
    /// Per-(KV slot, token) append set for batched prefill (K/V rows in BO_K/BO_V).
    batch_kv_sets: HashMap<u32, vk::DescriptorSet>,
    /// Per-(KV slot, token) attend set for batched prefill (Q row in BO_Q, O row
    /// at BO_SUB).
    batch_att_sets: HashMap<u32, vk::DescriptorSet>,
    batch_on: bool,
    batch_m: usize,
    /// Force the int8-dot GEMM path for every batched chunk.
    batch_int8: bool,
    /// Auto mode (`INF_DORY_BATCH_INT8` unset): use int8-dot GEMMs for prompts
    /// longer than one `BATCH_MAX` chunk (long-prompt prefill), f32 for short
    /// prompts so the oracle-validated short-prompt logits stay exact.
    batch_int8_long: bool,
    /// Effective int8 choice for the chunk currently running.
    batch_int8_now: bool,
    /// Test-only early-stop stage (0 normal, 1 after input stack, 2 after
    /// loops, 3 normal); lets debug tests compare token vs batch intermediates.
    debug_stage: u8,
    /// Test-only: stop the input stack after this physical layer (usize::MAX
    /// = full input stack).
    debug_stop_layer: usize,
    /// Test-only head row (usize::MAX = last row of the block).
    debug_row: usize,
    /// Batch GDP kernels (token-order loop inside each kernel).
    gdp_conv_batch: Kernel,
    gdp_delta_batch: Kernel,
    gdp_gnorm_batch: Kernel,
    /// Per GDP slot: (conv_batch, delta_batch, gnorm_batch) descriptor sets.
    gdp_batch_sets: Vec<(vk::DescriptorSet, vk::DescriptorSet, vk::DescriptorSet)>,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

fn align_up(v: u64, a: u64) -> u64 {
    (v + a - 1) / a * a
}

fn vec_to_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

fn upload_chunks(vk: &Vulkan, dst: &Buffer, mut off: u64, data: &[u8]) -> Result<(), String> {
    const CH: usize = 32 * 1024 * 1024;
    for c in data.chunks(CH) {
        crate::upload_bytes_at(vk, dst, off, c)?;
        off += c.len() as u64;
    }
    Ok(())
}

fn argmax_lowest(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as u32
}

/// Ping-pong destination for a batched layer whose input starts at `cur`
/// (batched token rows live in `BO_X0`/`BO_X1`; other sources like `BO_LOOP`
/// or `BO_STATE` write into `BO_X0` first).
fn batch_other(cur: usize) -> usize {
    if cur == BO_X0 {
        BO_X1
    } else if cur == BO_X1 {
        BO_X0
    } else {
        BO_X0
    }
}

impl Dory2Gpu {
    /// Load the Dory 2.0 4B GGUF and prepare all GPU buffers/kernels.
    /// `loops = 0` keeps the GGUF default; `kv_mode = None` keeps metadata
    /// (`per_loop` for the niruai pack). `max_ctx` sizes the per-slot KV cache.
    pub fn load(path: &str, loops: u32, kv_mode: Option<&str>, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let g = Gguf::open(path)?;
        let cfg = ModelConfig::from_gguf(&g)?;
        if cfg.arch != "dory2" {
            return Err(format!("Dory2Gpu: model arch is '{}', expected dory2", cfg.arch));
        }
        validate_dory2(&g, &cfg)?;
        let d = cfg
            .dory
            .clone()
            .ok_or("Dory2Gpu: ModelConfig has no dory2 section")?;
        let loops = if loops == 0 { d.n_loops } else { loops };
        if loops == 0 || loops > d.max_loops || loops > MAX_LOOPS as u32 {
            return Err(format!(
                "dory2 GPU: loops {loops} not in 1..={}",
                d.max_loops.min(MAX_LOOPS as u32)
            ));
        }
        let kv_mode = kv_mode.unwrap_or(&d.kv_cache_mode).to_string();
        if kv_mode != "per_loop" && kv_mode != "last_loop" {
            return Err(format!("dory2 GPU: kv mode '{kv_mode}' invalid"));
        }
        // Only the 4B geometry is implemented (all kernels have fixed dims).
        if cfg.n_layers != 52
            || cfg.hidden as usize != HIDDEN
            || cfg.ffn as usize != FFN
            || cfg.n_heads as usize != N_HEAD
            || cfg.n_kv_heads as usize != N_KV_HEAD
            || cfg.head_dim as usize != HD
            || cfg.vocab != 131072
            || d.n_input as usize != N_INPUT
            || d.n_recurrent as usize != N_RECURRENT
            || d.n_output as usize != N_OUTPUT
            || d.ssm_dt_rank as usize != HV
            || d.ssm_groups as usize != HK
            || d.ssm_state as usize != SK
            || d.ssm_householder as usize != M_HH
            || d.ssm_conv as usize != D_CONV
            || d.cond_hidden as usize != COND_HIDDEN
            || d.adapter_rank as usize != 256
            || d.ssm_inner as usize != VD
        {
            return Err(format!(
                "dory2 GPU: unsupported geometry (layers={} hidden={} ffn={} heads={}/{} hd={} vocab={} loops={} ssm={}/{}/{}/{} cond={} rank={})",
                cfg.n_layers, cfg.hidden, cfg.ffn, cfg.n_heads, cfg.n_kv_heads, cfg.head_dim,
                cfg.vocab, d.n_loops, d.ssm_inner, d.ssm_state, d.ssm_dt_rank, d.ssm_householder,
                d.cond_hidden, d.adapter_rank
            ));
        }
        let eps = cfg.rms_eps;
        let max_ctx = max_ctx.max(1);

        // ---- index all tensors: quantized matmuls vs F32 vectors -----------
        let mut qmap: HashMap<String, Mat> = HashMap::new();
        let mut vmap: HashMap<String, usize> = HashMap::new();
        let mut q_total = 0u64;
        let mut v_total = 0u64;
        // Q8_0 packs (Dory2.0-4B-Q8_0.gguf, 4.39 GB) exceed the 32-bit
        // `Mat.off` / GLSL byte-offset limit. Convert Q8_0 tensors to Q6_K on
        // load (4.39 -> ~3.4 GB) and use the mature Q6_K kernels.
        let convert_q8 = std::env::var("INF_DORY_Q8_TO_Q6K")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        // Only the tail of a >4 GiB Q8_0 pack needs conversion to bring the
        // weight arena under the 32-bit GLSL byte-offset limit. Mark Q8_0
        // tensors from the back until the converted total fits with margin,
        // avoiding a full 4.4 GB conversion (~30 s -> ~1 s).
        let mut raw_total = 0u64;
        for t in &g.tensors {
            if matches!(t.ty, GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0) {
                raw_total = align_up(raw_total, 256) + t.byte_size;
            }
        }
        let limit = (u32::MAX as u64) - 256 * 1024 * 1024;
        let mut do_conv = vec![false; g.tensors.len()];
        let convert_all = std::env::var("INF_DORY_Q8_CONVERT_ALL")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if convert_all {
            do_conv = g.tensors.iter().map(|t| t.ty == GgmlType::Q8_0).collect();
            eprintln!("[dory2-gpu] converting all Q8_0 tensors to Q6_K (INF_DORY_Q8_CONVERT_ALL)");
        } else if convert_q8 && raw_total > limit {
            let mut total = raw_total;
            for ti in (0..g.tensors.len()).rev() {
                if total <= limit { break; }
                let t = &g.tensors[ti];
                if t.ty == GgmlType::Q8_0 {
                    let in_dim = t.dims[0] as usize;
                    let q6 = ((t.n_elements as usize) / in_dim) * (in_dim / 256) * 210;
                    total = total.saturating_sub(t.byte_size as u64).saturating_add(q6 as u64);
                    do_conv[ti] = true;
                }
            }
            eprintln!("[dory2-gpu] converting {} Q8_0 tensors to Q6_K (32-bit offset limit)",
                do_conv.iter().filter(|&&b| b).count());
        }
        let q6k_bytes: Vec<Vec<u8>> = g.tensors.iter().enumerate().map(|(ti, t)| {
            if !do_conv[ti] || t.ty != GgmlType::Q8_0 {
                return Vec::new();
            }
            let raw = g.tensor_bytes(&t.name).unwrap_or(&[]);
            let in_dim = t.dims[0] as usize;
            let rows = (t.n_elements as usize) / in_dim;
            let rb = in_dim / 32 * 34;
            let mut out = Vec::with_capacity(rows * (in_dim / 256) * 210);
            let mut tmp = vec![0f32; in_dim];
            for r in 0..rows {
                dequantize_row(GgmlType::Q8_0, &raw[r * rb..(r + 1) * rb], &mut tmp)
                    .expect("dory2 Q8_0 dequant");
                crate::qwen4_gpu::quantize_q6_k_row(&tmp, &mut out);
            }
            out
        }).collect();
        for (ti, t) in g.tensors.iter().enumerate() {
            match t.ty {
                GgmlType::F32 => {
                    v_total = align_up(v_total, 256);
                    vmap.insert(t.name.clone(), (v_total / 4) as usize);
                    v_total += t.byte_size;
                }
                GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::Q8_0 => {
                    let bytes = if do_conv[ti] && t.ty == GgmlType::Q8_0 { q6k_bytes[ti].len() as u64 } else { t.byte_size };
                    q_total = align_up(q_total, 256);
                    if t.dims.len() < 2 {
                        return Err(format!("dory2 GPU: quantized tensor {} is not 2-D", t.name));
                    }
                    if q_total + bytes > u32::MAX as u64 {
                        return Err(format!("dory2 GPU: weight arena {} exceeds 32-bit offset limit", q_total + bytes));
                    }
                    qmap.insert(
                        t.name.clone(),
                        Mat {
                            off: q_total as u32,
                            ty: if do_conv[ti] && t.ty == GgmlType::Q8_0 { GgmlType::Q6_K } else { t.ty },
                            in_dim: t.dims[0] as u32,
                            out_dim: t.dims[1] as u32,
                        },
                    );
                    q_total += bytes;
                }
                other => {
                    return Err(format!(
                        "dory2 GPU: tensor '{}' has unsupported quant {} (supported: Q4_K/Q6_K/Q8_0/F32)",
                        t.name,
                        other.name()
                    ));
                }
            }
        }

        let vk = Vulkan::new()?;
        let weights = crate::alloc_bytes(&vk, q_total.max(4))?;
        let vecs = crate::alloc_bytes(&vk, v_total.max(4))?;
        for (ti, t) in g.tensors.iter().enumerate() {
            let bytes: &[u8] = if do_conv[ti] && t.ty == GgmlType::Q8_0 {
                &q6k_bytes[ti]
            } else {
                g.tensor_bytes(&t.name)
                    .ok_or_else(|| format!("dory2 GPU: cannot read tensor {}", t.name))?
            };
            match t.ty {
                GgmlType::F32 => {
                    let off = vmap[&t.name] as u64 * 4;
                    upload_chunks(&vk, &vecs, off, bytes)?;
                }
                _ => {
                    let off = qmap[&t.name].off as u64;
                    upload_chunks(&vk, &weights, off, bytes)?;
                }
            }
        }
        let mat = |name: &str| -> Result<Mat, String> {
            qmap.get(name)
                .copied()
                .ok_or_else(|| format!("dory2 GPU: missing quantized tensor '{name}'"))
        };
        let vc = |name: &str| -> Result<usize, String> {
            vmap.get(name)
                .copied()
                .ok_or_else(|| format!("dory2 GPU: missing F32 vector '{name}'"))
        };

        // ---- globals --------------------------------------------------------
        let emb_ty = g
            .tensor("token_embd.weight")
            .ok_or("dory2 GPU: missing token_embd.weight")?
            .ty;
        let emb_rows = cfg.vocab as u64;
        let emb_row_bytes = (g.tensor("token_embd.weight").unwrap().byte_size / emb_rows) as usize;
        let globals = Globals {
            emb_row_bytes,
            emb_ty,
            output: mat("output.weight")?,
            output_norm: vc("output_norm.weight")?,
            state_alpha: vc("state_alpha.weight")?,
            state_update: mat("state_update.weight")?,
            state_update_b: vc("state_update.bias")?,
            cond_up: mat("loop_cond_up.weight")?,
            cond_up_b: vc("loop_cond_up.bias")?,
            cond_down: mat("loop_cond_down.weight")?,
            cond_down_b: vc("loop_cond_down.bias")?,
            entry_norm: vc("loop_entry_norm.weight")?,
            entry_gamma: mat("loop_entry_gamma.weight")?,
            entry_gamma_b: vc("loop_entry_gamma.bias")?,
            entry_beta: mat("loop_entry_beta.weight")?,
            entry_beta_b: vc("loop_entry_beta.bias")?,
            exit_gate: mat("loop_exit_gate.weight")?,
            exit_gate_b: vc("loop_exit_gate.bias")?,
            input_mix: mat("loop_input_mix.weight")?,
            input_mix_b: vc("loop_input_mix.bias")?,
        };

        // ---- per physical layer weights ------------------------------------
        let pattern: Vec<u8> = d.layer_pattern.bytes().collect();
        let mut layers = Vec::with_capacity(cfg.n_layers as usize);
        for p in 0..cfg.n_layers as usize {
            let pre = format!("blk.{p}.");
            let norm = vc(&format!("{pre}attn_norm.weight"))?;
            let cond = if p >= N_INPUT {
                Some(LayerCond {
                    gamma: mat(&format!("{pre}loop_gamma.weight"))?,
                    gamma_b: vc(&format!("{pre}loop_gamma.bias"))?,
                    beta: mat(&format!("{pre}loop_beta.weight"))?,
                    beta_b: vc(&format!("{pre}loop_beta.bias"))?,
                    gate: mat(&format!("{pre}loop_gate.weight"))?,
                    gate_b: vc(&format!("{pre}loop_gate.bias"))?,
                    adapter_gate: mat(&format!("{pre}loop_adapter_gate.weight"))?,
                    adapter_gate_b: vc(&format!("{pre}loop_adapter_gate.bias"))?,
                    adapter_down: mat(&format!("{pre}loop_adapter_down.weight"))?,
                    adapter_up: mat(&format!("{pre}loop_adapter_up.weight"))?,
                })
            } else {
                None
            };
            let kind = match pattern[p] {
                b'-' => LayerKind::Mlp {
                    up: mat(&format!("{pre}ffn_up.weight"))?,
                    down: mat(&format!("{pre}ffn_down.weight"))?,
                },
                b'*' => LayerKind::Attn {
                    q: mat(&format!("{pre}attn_q.weight"))?,
                    k: mat(&format!("{pre}attn_k.weight"))?,
                    v: mat(&format!("{pre}attn_v.weight"))?,
                    o: mat(&format!("{pre}attn_output.weight"))?,
                },
                b'M' => LayerKind::Gdp {
                    q: mat(&format!("{pre}attn_q.weight"))?,
                    k: mat(&format!("{pre}attn_k.weight"))?,
                    v: mat(&format!("{pre}attn_v.weight"))?,
                    z: mat(&format!("{pre}attn_gate.weight"))?,
                    alpha: mat(&format!("{pre}ssm_alpha.weight"))?,
                    beta: mat(&format!("{pre}ssm_beta.weight"))?,
                    out: mat(&format!("{pre}ssm_out.weight"))?,
                    conv: vc(&format!("{pre}ssm_conv1d.weight"))?,
                    dt: vc(&format!("{pre}ssm_dt.bias"))?,
                    ssa: vc(&format!("{pre}ssm_a"))?,
                    norm: vc(&format!("{pre}ssm_norm.weight"))?,
                },
                other => {
                    return Err(format!(
                        "dory2 GPU: invalid pattern char '{}' at layer {p}",
                        other as char
                    ))
                }
            };
            layers.push(LayerW { norm, kind, cond });
        }

        // ---- virtual schedule (mirrors dory2_cpu) --------------------------
        let physical: Vec<usize> = d
            .physical_schedule(loops)
            .into_iter()
            .map(|p| p as usize)
            .collect();
        let n_virtual = physical.len();
        let mut cond_k = vec![None; n_virtual];
        let mut kv_slot = vec![None; n_virtual];
        let mut gdp_slot = vec![None; n_virtual];
        let mut n_kv = 0usize;
        let mut n_gdp = 0usize;
        let mut gdp_phys = Vec::new();
        let mut kv_phys = Vec::new();
        let mut lastloop_slot: HashMap<u32, usize> = HashMap::new();
        for (il, &p) in physical.iter().enumerate() {
            // Condition index depends on the VIRTUAL layer position: input
            // stack unconditioned; recurrent block k uses c_k; output stack
            // uses c_{L-1}. (Physical layer p repeats every loop, so it cannot
            // select the condition.)
            let n_rec_total = N_RECURRENT * loops as usize;
            if il >= N_INPUT && il < N_INPUT + n_rec_total {
                cond_k[il] = Some((il - N_INPUT) / N_RECURRENT);
            } else if il >= N_INPUT + n_rec_total {
                cond_k[il] = Some(loops as usize - 1);
            }
            let recurrent = p >= N_INPUT && p < N_INPUT + N_RECURRENT;
            match pattern[p] {
                b'*' => {
                    let slot = if recurrent && kv_mode == "last_loop" {
                        if let Some(&s) = lastloop_slot.get(&(p as u32)) {
                            s
                        } else {
                            let s = n_kv;
                            n_kv += 1;
                            lastloop_slot.insert(p as u32, s);
                            kv_phys.push(p);
                            s
                        }
                    } else {
                        let s = n_kv;
                        n_kv += 1;
                        kv_phys.push(p);
                        s
                    };
                    kv_slot[il] = Some(slot);
                }
                b'M' => {
                    gdp_slot[il] = Some(n_gdp);
                    gdp_phys.push(p);
                    n_gdp += 1;
                }
                _ => {}
            }
        }
        let sched = Schedule {
            physical,
            cond_k,
            kv_slot,
            gdp_slot,
            n_kv,
            n_gdp,
            gdp_phys,
            kv_phys,
        };

        // ---- conditions (exact CPU-reference f32 graph + Q8_K emulation) ---
        let cpu = Dory2Cpu::load_with(path, loops, Some(kv_mode.as_str()))?;
        if cpu.n_kv_slots() != sched.n_kv || cpu.n_gdp_states() != sched.n_gdp {
            return Err(format!(
                "dory2 GPU: schedule mismatch vs CPU ref (kv {} vs {}, gdp {} vs {})",
                sched.n_kv,
                cpu.n_kv_slots(),
                sched.n_gdp,
                cpu.n_gdp_states()
            ));
        }
        let conds = cpu.conditions().to_vec();
        if conds.len() != loops as usize {
            return Err(format!(
                "dory2 GPU: {} conditions for {} loops",
                conds.len(),
                loops
            ));
        }

        // ---- arena, KV, GDP state buffers ----------------------------------
        let arena = crate::alloc_f32(&vk, ARENA_FLOATS as u64, false)?;
        for (k, c) in conds.iter().enumerate() {
            if c.len() != COND_HIDDEN {
                return Err(format!("dory2 GPU: condition {k} len {}", c.len()));
            }
            let off = (CONDS + k * COND_HIDDEN) as u64 * 4;
            let bytes = vec_to_bytes(c);
            upload_chunks(&vk, &arena, off, bytes)?;
        }
        let slot_bytes = (max_ctx * N_KV_HEAD * HD * 2) as u64; // f16 = 2 bytes
        let kv_k = crate::alloc_bytes(&vk, slot_bytes * n_kv as u64)?;
        let kv_v = crate::alloc_bytes(&vk, slot_bytes * n_kv as u64)?;
        let gdp_state = crate::alloc_bytes(&vk, (GDP_S * n_gdp * 4) as u64)?;
        let gdp_hist = crate::alloc_bytes(&vk, (GDP_HIST * n_gdp * 4) as u64)?;
        let snap = vk.create_buffer(
            SNAP_STAGE_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            // HOST_CACHED: 50+ MB accesses of GDP state/conv history through an
            // uncached/write-combined mapping are ~10-20x slower.
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let snapshots_on = std::env::var("INF_DORY_SNAPSHOT")
            .map(|v| v != "0")
            .unwrap_or(true);
        let logits_host = crate::alloc_f32(&vk, cfg.vocab as u64, true)?;

        // ---- kernels + descriptor sets -------------------------------------
        let kernels = FwdKernels::new(&vk)?;
        let elem = vk.create_kernel(shaders::DORY2_ELEM, None, 5, 40)?;
        let actq = vk.create_kernel(shaders::DORY2_ACT_Q8K, None, 2, 4)?;
        let actq_on = std::env::var("INF_DORY_Q8K")
            .map(|v| v != "0")
            .unwrap_or(false)
            || std::env::var("INF_DORY_GPU_PURE")
                .map(|v| v == "0")
                .unwrap_or(false);
        let r4_on = std::env::var("INF_DORY_GEMV_R4")
            .map(|v| v != "0")
            .unwrap_or(true);
        let r4_min: u32 = std::env::var("INF_DORY_R4_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        let batch_on = std::env::var("INF_DORY_BATCH")
            .map(|v| v != "0")
            .unwrap_or(true);
        let batch_m: usize = std::env::var("INF_DORY_BATCH_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(BATCH_MAX)
            .clamp(1, BATCH_MAX);
        // `INF_DORY_BATCH_INT8=1` forces int8-dot GEMMs everywhere; `=0`
        // forces f32; unset auto-selects int8 only for long prompts
        // (> BATCH_MAX tokens), keeping short-prompt logits on the validated
        // f32 trajectory.
        let int8_env = std::env::var("INF_DORY_BATCH_INT8").ok();
        let batch_int8 = int8_env.as_deref() == Some("1");
        let batch_int8_long = int8_env.is_none();
        let gdp = DoryGdpKernels::new(&vk)?;
        let attn = DoryAttnKernels::new(&vk)?;
        let gdp_conv_batch = vk.create_kernel(shaders::DORY2_GDP_CONV_BATCH, None, 6, 4)?;
        let gdp_delta_batch = vk.create_kernel(shaders::DORY2_GDP_DELTA_BATCH, None, 7, 4)?;
        let gdp_gnorm_batch = vk.create_kernel(shaders::DORY2_GDP_GNORM_BATCH, None, 4, 4)?;

        let rms_set = crate::mk_set(
            &vk,
            &kernels.rmsnorm,
            &[(&arena, 0), (&vecs, 0), (&arena, 0)],
        );
        let elem_set = crate::mk_set(
            &vk,
            &elem,
            &[
                (&arena, 0),
                (&arena, 0),
                (&arena, 0),
                (&vecs, 0),
                (&arena, 0),
            ],
        );
        // lm_head set: X = arena[QACT] (Q8_K-rounded OUT_NORM; or OUT_NORM in
        // pure-f32 diagnostics), O = logits host.
        let head_x = if actq_on { QACT } else { OUT_NORM };
        let head_kind: u8 = match globals.output.ty {
            GgmlType::Q6_K if r4_on && globals.output.out_dim % 2 == 0 && globals.output.in_dim % 512 == 0 => 3,
            GgmlType::Q6_K => 2,
            GgmlType::Q4_K
                if r4_on
                    && globals.output.out_dim >= 4096
                    && globals.output.out_dim % 4 == 0
                    && globals.output.in_dim % 512 == 0 =>
            {
                1
            }
            GgmlType::Q4_K => 0,
            GgmlType::Q8_0 => 4,
            t => return Err(format!("dory2 GPU: unsupported output.weight type {}", t.name())),
        };
        let head_set = {
            let k = match head_kind {
                0 => &kernels.gemv_q4k,
                1 => &kernels.gemv_q4k_r4,
                2 => &kernels.gemv_q6k,
                3 => &kernels.gemv_q6k_r2,
                _ => &kernels.gemv_q8k0,
            };
            crate::mk_set(
                &vk,
                k,
                &[
                    (&weights, 0),
                    (&arena, head_x as u64 * 4),
                    (&logits_host, 0),
                ],
            )
        };

        // KV sets, one per KV slot.
        let mut kv_append_sets = Vec::with_capacity(n_kv);
        let mut attend_sets = Vec::with_capacity(n_kv);
        for s in 0..n_kv {
            let off = s as u64 * slot_bytes;
            kv_append_sets.push(crate::mk_set(
                &vk,
                &attn.kv_append,
                &[
                    (&kv_k, off),
                    (&kv_v, off),
                    (&arena, ATTN_K as u64 * 4),
                    (&arena, ATTN_V as u64 * 4),
                ],
            ));
            attend_sets.push(crate::mk_set(
                &vk,
                &attn.attend,
                &[
                    (&arena, ATTN_Q as u64 * 4),
                    (&kv_k, off),
                    (&kv_v, off),
                    (&arena, SUB as u64 * 4),
                ],
            ));
        }

        // GDP sets, one per GDP slot (bind that virtual layer's conv/norm/dt/a).
        let mut conv_sets = Vec::with_capacity(n_gdp);
        let mut delta_sets = Vec::with_capacity(n_gdp);
        let mut gnorm_sets = Vec::with_capacity(n_gdp);
        let mut gdp_batch_sets = Vec::with_capacity(n_gdp);
        for s in 0..n_gdp {
            let p = sched.gdp_phys[s];
            let lw = layers[p];
            let (conv_w, dt, ssa, norm_w) = match lw.kind {
                LayerKind::Gdp {
                    conv,
                    dt,
                    ssa,
                    norm,
                    ..
                } => (conv, dt, ssa, norm),
                _ => return Err("dory2 GPU: gdp slot points at non-GDP layer".into()),
            };
            let hist_off = s as u64 * (GDP_HIST as u64 * 4);
            let state_off = s as u64 * (GDP_S as u64 * 4);
            conv_sets.push(crate::mk_set(
                &vk,
                &gdp.conv,
                &[
                    (&arena, GDP_MIX as u64 * 4),
                    (&gdp_hist, hist_off),
                    (&vecs, conv_w as u64 * 4),
                    (&arena, GDP_CV as u64 * 4),
                ],
            ));
            delta_sets.push(crate::mk_set(
                &vk,
                &gdp.delta,
                &[
                    (&arena, GDP_CV as u64 * 4),
                    (&arena, GDP_A as u64 * 4),
                    (&vecs, dt as u64 * 4),
                    (&vecs, ssa as u64 * 4),
                    (&arena, GDP_B as u64 * 4),
                    (&gdp_state, state_off),
                    (&arena, GDP_Y as u64 * 4),
                ],
            ));
            gnorm_sets.push(crate::mk_set(
                &vk,
                &gdp.gnorm,
                &[
                    (&arena, GDP_Y as u64 * 4),
                    (&arena, GDP_Z as u64 * 4),
                    (&vecs, norm_w as u64 * 4),
                    (&arena, SUB as u64 * 4),
                ],
            ));
            gdp_batch_sets.push((
                crate::mk_set(
                    &vk,
                    &gdp_conv_batch,
                    &[
                        (&arena, BO_GV as u64 * 4),
                        (&arena, BO_GK as u64 * 4),
                        (&arena, BO_GQ as u64 * 4),
                        (&gdp_hist, hist_off),
                        (&vecs, conv_w as u64 * 4),
                        (&arena, BO_CV as u64 * 4),
                    ],
                ),
                crate::mk_set(
                    &vk,
                    &gdp_delta_batch,
                    &[
                        (&arena, BO_CV as u64 * 4),
                        (&arena, BO_A as u64 * 4),
                        (&vecs, dt as u64 * 4),
                        (&vecs, ssa as u64 * 4),
                        (&arena, BO_B as u64 * 4),
                        (&gdp_state, state_off),
                        (&arena, BO_Y as u64 * 4),
                    ],
                ),
                crate::mk_set(
                    &vk,
                    &gdp_gnorm_batch,
                    &[
                        (&arena, BO_Y as u64 * 4),
                        (&arena, BO_Z as u64 * 4),
                        (&vecs, norm_w as u64 * 4),
                        (&arena, BO_SUB as u64 * 4),
                    ],
                ),
            ));
        }

        // Command pool/fence for one-token command buffers.
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();

        let mut eng = Self {
            vk,
            g,
            cfg,
            d,
            loops,
            kv_mode,
            max_ctx,
            pos: 0,
            last_logits: Vec::new(),
            eps,
            globals,
            layers,
            sched,
            weights,
            vecs,
            arena,
            kv_k,
            kv_v,
            gdp_state,
            gdp_hist,
            snap,
            snapshots_on,
            logits_host,
            kernels,
            elem,
            actq,
            actq_on,
            r4_on,
            r4_min,
            head_kind,
            actq_cache: Cell::new(None),
            gdp,
            attn,
            rms_set,
            elem_set,
            head_set,
            conv_sets,
            delta_sets,
            gnorm_sets,
            kv_append_sets,
            attend_sets,
            actq_sets: HashMap::new(),
            gemv_sets: HashMap::new(),
            gemm_sets: HashMap::new(),
            batch_kv_sets: HashMap::new(),
            batch_att_sets: HashMap::new(),
            batch_on,
            batch_m,
            batch_int8,
            batch_int8_long,
            batch_int8_now: batch_int8,
            debug_stage: 0,
            debug_stop_layer: usize::MAX,
            debug_row: usize::MAX,
            gdp_conv_batch,
            gdp_delta_batch,
            gdp_gnorm_batch,
            gdp_batch_sets,
            cmd,
            fence,
        };
        eng.hard_reset()?;
        if std::env::var_os("INF_DORY_GPU_TRACE").is_some() {
            eprintln!(
                "[dory2-gpu] loaded: L={} kv={} n_kv={} n_gdp={} weights={:.2}GB vecs={:.1}MB max_ctx={} ({:.2}s)",
                loops,
                eng.kv_mode,
                n_kv,
                n_gdp,
                q_total as f64 / 1e9,
                v_total as f64 / 1e6,
                max_ctx,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(eng)
    }

    pub fn loop_count(&self) -> u32 {
        self.loops
    }
    pub fn kv_cache_mode(&self) -> &str {
        &self.kv_mode
    }
    pub fn n_kv_slots(&self) -> usize {
        self.sched.n_kv
    }
    pub fn n_gdp_states(&self) -> usize {
        self.sched.n_gdp
    }
    pub fn virtual_layers(&self) -> usize {
        self.sched.physical.len()
    }
    pub fn n_vocab(&self) -> usize {
        self.cfg.vocab as usize
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn pos(&self) -> u32 {
        self.pos as u32
    }
    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }
    /// No state rewind: a non-zero `set_pos` is ignored (Session forces full
    /// replay for stateful `dory2`); position 0 resets.
    pub fn set_pos(&mut self, pos: u32) {
        if pos == 0 {
            let _ = self.hard_reset();
        }
    }
    /// Session prefill: feed prompt tokens in layer-major chunks (or
    /// token-by-token when `INF_DORY_BATCH=0`); only the last token computes
    /// lm_head + logits.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        self.prefill_chunked(ids, self.batch_on)
    }

    fn prefill_chunked(&mut self, ids: &[u32], use_batch: bool) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        if self.pos + ids.len() > self.max_ctx {
            return Err(format!(
                "dory2 GPU: prompt ({} tokens at pos {}) exceeds max_ctx {}",
                ids.len(),
                self.pos,
                self.max_ctx
            ));
        }
        // Layer-major batching is only equivalent to token-by-token order for
        // `per_loop` KV (each virtual attention layer owns a slot). With
        // `last_loop`, recurrent attention layers share one slot per physical
        // layer across loops, and the slot content at positions of earlier
        // tokens in a chunk would lag behind token-major execution; keep the
        // token-by-token path there.
        let use_batch = use_batch && self.kv_mode != "last_loop";
        let m_max = self.batch_m.max(1);
        // Diagnostic knob: force the batched path even for single tokens
        // (`INF_DORY_BATCH_MIN=1 INF_DORY_BATCH_M=1`) to isolate per-layer
        // from cross-token errors.
        let batch_min: usize = std::env::var("INF_DORY_BATCH_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8);
        // Auto int8 only for long prompts (> one full BATCH_MAX chunk).
        let prev_int8 = self.batch_int8_now;
        self.batch_int8_now =
            self.batch_int8 || (self.batch_int8_long && ids.len() > BATCH_MAX);
        let mut i = 0usize;
        let mut got = false;
        while i < ids.len() {
            let remaining = ids.len() - i;
            // Token-only mode must advance one token at a time (the old code
            // advanced by the whole chunk after forwarding only its first
            // token, silently truncating the prompt).
            let take = if use_batch { remaining.min(m_max) } else { 1 };
            let last = i + take == ids.len();
            if use_batch && take >= batch_min.max(1) {
                if self.forward_batch_impl(&ids[i..i + take], last)?.is_some() {
                    got = true;
                }
            } else {
                for j in 0..take {
                    let is_last = i + j + 1 == ids.len();
                    if self.forward_token_impl(ids[i + j], is_last)?.is_some() {
                        got = true;
                    }
                }
            }
            i += take;
        }
        self.batch_int8_now = prev_int8;
        if !got {
            return Err("dory2 GPU: prefill produced no logits".into());
        }
        Ok(())
    }
    /// Session decode: one token forward + logits (prime for sampling/EOS).
    pub fn decode_token(&mut self, tok: u32) -> Result<(), String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "dory2 GPU: context overflow at max_ctx {}",
                self.max_ctx
            ));
        }
        if self.forward_token_impl(tok, true)?.is_none() {
            return Err("dory2 GPU: decode produced no logits".into());
        }
        Ok(())
    }
    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn fill_zero(&self, b: &Buffer) -> Result<(), String> {
        unsafe {
            self.vk.reset_cmd(self.cmd);
            self.vk.begin_cmd(self.cmd);
            self.vk.device.cmd_fill_buffer(self.cmd, b.buffer, 0, b.size, 0u32);
            self.vk.end_cmd(self.cmd);
            self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        }
        Ok(())
    }

    /// Zero all recurrent state (KV cache, GDP state/conv histories) and position.
    pub fn hard_reset(&mut self) -> Result<(), String> {
        self.fill_zero(&self.kv_k)?;
        self.fill_zero(&self.kv_v)?;
        self.fill_zero(&self.gdp_state)?;
        self.fill_zero(&self.gdp_hist)?;
        self.pos = 0;
        self.last_logits.clear();
        self.actq_cache.set(None);
        Ok(())
    }

    pub fn reset(&mut self) -> Result<(), String> {
        self.hard_reset()
    }

    /// Dory GPU supports full-state snapshots: used KV rows for every slot
    /// (f16 K/V), GDP delta state and conv history, plus position. Scratch
    /// arena contents and logits are not persistent and are not saved.
    pub fn supports_state_snapshot(&self) -> bool {
        self.snapshots_on
    }

    /// Snapshot layout (little-endian u32 header, then packed region copies):
    /// header [magic, version, pos, loops, n_kv_slots, max_ctx, n_gdp, 0];
    /// KV K used rows `[n_kv][pos][KV_DIM]` f16; KV V used rows; GDP state
    /// `[n_gdp][GDP_S]` f32; GDP conv history `[n_gdp][GDP_HIST]` f32.
    /// Only rows `0..pos` are saved; later rows are ignored on restore.
    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        if self.pos > self.max_ctx {
            return Err(format!(
                "dory2 GPU: snapshot pos {} > max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        let n_gdp = self.n_gdp_states();
        let mut out = Vec::new();
        for x in [
            SNAP_MAGIC,
            SNAP_VERSION,
            self.pos as u32,
            self.loops,
            self.n_kv_slots() as u32,
            self.max_ctx as u32,
            n_gdp as u32,
            0u32,
        ] {
            out.extend_from_slice(&x.to_le_bytes());
        }
        let kv_used = self.pos as u64 * KV_DIM as u64 * 2;
        let slot_bytes = self.kv_slot_bytes();
        let kregions: Vec<(u64, u64)> = (0..self.n_kv_slots() as u64)
            .map(|s| (s * slot_bytes, kv_used))
            .collect();
        if kv_used > 0 {
            crate::snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                &self.snap,
                &self.kv_k,
                &kregions,
                &mut out,
            )?;
            crate::snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                &self.snap,
                &self.kv_v,
                &kregions,
                &mut out,
            )?;
        }
        let sregions: Vec<(u64, u64)> = (0..n_gdp as u64)
            .map(|s| (s * GDP_S as u64 * 4, GDP_S as u64 * 4))
            .collect();
        crate::snap_read_regions(
            &self.vk,
            self.cmd,
            self.fence,
            &self.snap,
            &self.gdp_state,
            &sregions,
            &mut out,
        )?;
        let hregions: Vec<(u64, u64)> = (0..n_gdp as u64)
            .map(|s| (s * GDP_HIST as u64 * 4, GDP_HIST as u64 * 4))
            .collect();
        crate::snap_read_regions(
            &self.vk,
            self.cmd,
            self.fence,
            &self.snap,
            &self.gdp_hist,
            &hregions,
            &mut out,
        )?;
        Ok(out)
    }

    /// Restore a snapshot produced by [`Self::snapshot_state`], returning its
    /// position. Only used KV rows `0..pos` are written back; attention and
    /// GDP kernels only read positions below the current `pos`, so stale rows
    /// beyond it are never observed before being overwritten.
    pub fn restore_state(&mut self, data: &[u8]) -> Result<u32, String> {
        if data.len() < 32 {
            return Err("dory2 GPU: snapshot too short".into());
        }
        let rd = |i: usize| -> u32 {
            u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
        };
        if rd(0) != SNAP_MAGIC {
            return Err("dory2 GPU: snapshot magic mismatch".into());
        }
        if rd(1) != SNAP_VERSION {
            return Err(format!(
                "dory2 GPU: snapshot version {} unsupported (expected {SNAP_VERSION})",
                rd(1)
            ));
        }
        let pos = rd(2) as usize;
        let loops = rd(3);
        let n_kv = rd(4) as usize;
        let max_ctx = rd(5) as usize;
        let n_gdp = rd(6) as usize;
        let n_gdp_now = self.n_gdp_states();
        if loops != self.loops
            || n_kv != self.n_kv_slots()
            || max_ctx != self.max_ctx
            || n_gdp != n_gdp_now
        {
            return Err(format!(
                "dory2 GPU: snapshot layout mismatch (loops {loops}/{}, kv {n_kv}/{}, max_ctx {max_ctx}/{}, gdp {n_gdp}/{n_gdp_now})",
                self.loops,
                self.n_kv_slots(),
                self.max_ctx
            ));
        }
        if pos > self.max_ctx {
            return Err(format!(
                "dory2 GPU: snapshot pos {pos} > max_ctx {}",
                self.max_ctx
            ));
        }
        let kv_used = pos as u64 * KV_DIM as u64 * 2;
        let slot_bytes = self.kv_slot_bytes();
        let expected = 32
            + 2 * n_kv as u64 * kv_used
            + n_gdp as u64 * GDP_S as u64 * 4
            + n_gdp as u64 * GDP_HIST as u64 * 4;
        if data.len() as u64 != expected {
            return Err(format!(
                "dory2 GPU: snapshot size {} != expected {expected}",
                data.len()
            ));
        }
        let mut off = 32usize;
        let kregions: Vec<(u64, u64)> = (0..n_kv as u64)
            .map(|s| (s * slot_bytes, kv_used))
            .collect();
        if kv_used > 0 {
            crate::snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                &self.snap,
                &self.kv_k,
                &kregions,
                data,
                &mut off,
            )?;
            crate::snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                &self.snap,
                &self.kv_v,
                &kregions,
                data,
                &mut off,
            )?;
        }
        let sregions: Vec<(u64, u64)> = (0..n_gdp as u64)
            .map(|s| (s * GDP_S as u64 * 4, GDP_S as u64 * 4))
            .collect();
        crate::snap_write_regions(
            &self.vk,
            self.cmd,
            self.fence,
            &self.snap,
            &self.gdp_state,
            &sregions,
            data,
            &mut off,
        )?;
        let hregions: Vec<(u64, u64)> = (0..n_gdp as u64)
            .map(|s| (s * GDP_HIST as u64 * 4, GDP_HIST as u64 * 4))
            .collect();
        crate::snap_write_regions(
            &self.vk,
            self.cmd,
            self.fence,
            &self.snap,
            &self.gdp_hist,
            &hregions,
            data,
            &mut off,
        )?;
        crate::snap_fence_barrier(&self.vk, self.cmd, self.fence);
        self.pos = pos;
        self.last_logits.clear();
        self.actq_cache.set(None);
        Ok(pos as u32)
    }

    /// Prefill `ids` and capture full-state snapshots after the given token
    /// offsets (relative to `ids`, ascending; offsets at/beyond `ids.len()` are
    /// ignored). Prompt-prefix reuse uses these periodic/header checkpoints;
    /// end-of-request snapshots are taken by the Session directly.
    pub fn prefill_with_snapshots(
        &mut self,
        ids: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        if !self.snapshots_on {
            self.prefill(ids)?;
            return Ok(Vec::new());
        }
        let mut points: Vec<usize> = snap_after
            .iter()
            .copied()
            .filter(|&p| p > 0 && p < ids.len())
            .collect();
        points.sort_unstable();
        points.dedup();
        if points.is_empty() {
            self.prefill(ids)?;
            return Ok(Vec::new());
        }
        // Splitting the suffix into segments must not change the long-prompt
        // auto-int8 decision (which depends on the whole prefill length).
        let prev_force = self.batch_int8;
        let prev_long = self.batch_int8_long;
        let prev_now = self.batch_int8_now;
        if self.batch_int8_long && ids.len() > BATCH_MAX {
            self.batch_int8 = true;
            self.batch_int8_long = false;
        }
        let res = (|| -> Result<Vec<(u32, Vec<u8>)>, String> {
            let mut out = Vec::new();
            let mut cur = 0usize;
            for p in points {
                if p > cur {
                    self.prefill_chunked(&ids[cur..p], true)?;
                    cur = p;
                }
                let data = self.snapshot_state()?;
                out.push((self.pos() as u32, data));
            }
            if cur < ids.len() {
                self.prefill_chunked(&ids[cur..], true)?;
            }
            Ok(out)
        })();
        self.batch_int8 = prev_force;
        self.batch_int8_long = prev_long;
        self.batch_int8_now = prev_now;
        res
    }

    // ---- dispatch helpers ---------------------------------------------------

    fn barrier(&self) {
        crate::barrier(&self.vk, self.cmd);
    }

    #[allow(clippy::too_many_arguments)]
    fn elem(
        &self,
        op: u32,
        n: usize,
        a: usize,
        b: usize,
        c: usize,
        o: usize,
        v0: usize,
        v1: usize,
        p0: f32,
    ) {
        self.elem_full(op, n, a, b, c, o, v0, v1, p0, 0);
    }

    /// Elementwise dispatch with a vector row length (`p1_bits`) for the
    /// broadcast ops 16..=21; `v0`/`v1`/`p0` as in [`Self::elem`].
    #[allow(clippy::too_many_arguments)]
    fn elem_b(
        &self,
        op: u32,
        n: usize,
        row: u32,
        a: usize,
        b: usize,
        c: usize,
        o: usize,
        v0: usize,
        p0: f32,
    ) {
        self.elem_full(op, n, a, b, c, o, v0, 0, p0, row);
    }

    #[allow(clippy::too_many_arguments)]
    fn elem_full(
        &self,
        op: u32,
        n: usize,
        a: usize,
        b: usize,
        c: usize,
        o: usize,
        v0: usize,
        v1: usize,
        p0: f32,
        p1: u32,
    ) {
        let pc = [
            op,
            n as u32,
            a as u32,
            b as u32,
            c as u32,
            o as u32,
            v0 as u32,
            v1 as u32,
            p0.to_bits(),
            p1,
        ];
        self.elem.dispatch(
            &self.vk,
            self.cmd,
            self.elem_set,
            &push_u32s(&pc),
            [((n as u32).div_ceil(256)).max(1), 1, 1],
        );
        self.actq_cache.set(None);
        self.barrier();
    }

    /// Batched RMSNorm over `m` contiguous hidden rows (`count = m`): one
    /// workgroup per row, one dispatch.
    fn rmsnorm_batch(&self, x: usize, w: usize, o: usize, m: usize, eps: f32) {
        let pc = [
            HIDDEN as u32,
            m as u32,
            HIDDEN as u32,
            x as u32,
            w as u32,
            o as u32,
            eps.to_bits(),
        ];
        self.kernels.rmsnorm.dispatch(
            &self.vk,
            self.cmd,
            self.rms_set,
            &push_u32s(&pc),
            [m as u32, 1, 1],
        );
        self.actq_cache.set(None);
        self.barrier();
    }

    fn rmsnorm(&self, x: usize, w: usize, o: usize, eps: f32) {
        let pc = [
            HIDDEN as u32,
            1u32,
            HIDDEN as u32,
            x as u32,
            w as u32,
            o as u32,
            eps.to_bits(),
        ];
        self.kernels.rmsnorm.dispatch(
            &self.vk,
            self.cmd,
            self.rms_set,
            &push_u32s(&pc),
            [1, 1, 1],
        );
        self.actq_cache.set(None);
        self.barrier();
    }

    /// Round the activation row `arena[x .. x+n]` through Q8_K into `arena[QACT]`
    /// (fork CPU `vec_dot_type = Q8_K` emulation; see `shaders/dory2_act_q8k.comp`).
    fn actq_round(&mut self, x: usize, n: usize) {
        let key = x as u32;
        if !self.actq_sets.contains_key(&key) {
            let set = crate::mk_set(
                &self.vk,
                &self.actq,
                &[
                    (&self.arena, x as u64 * 4),
                    (&self.arena, QACT as u64 * 4),
                ],
            );
            self.actq_sets.insert(key, set);
        }
        let set = self.actq_sets[&key];
        self.actq.dispatch(
            &self.vk,
            self.cmd,
            set,
            &push_u32s(&[n as u32]),
            [(n as u32).div_ceil(256).max(1), 1, 1],
        );
        self.actq_cache.set(Some((x, n)));
        self.barrier();
    }

    /// Ensure `arena[QACT]` holds the Q8_K-rounded copy of `arena[x..x+n]`.
    fn ensure_actq(&mut self, x: usize, n: usize) {
        if self.actq_on && self.actq_cache.get() != Some((x, n)) {
            self.actq_round(x, n);
        }
    }

    /// Dispatch one quantized-weight GEMV on already-prepared `qx` (QACT in
    /// Q8_K mode) without a trailing barrier. Callers group independent GEMVs
    /// and add one `barrier()`.
    fn gemv_core(&mut self, m: &Mat, qx: usize, o: usize) -> Result<(), String> {
        if qx + m.in_dim as usize > ARENA_FLOATS || o + m.out_dim as usize > ARENA_FLOATS {
            return Err(format!(
                "dory2 GPU: gemv region out of arena (x={qx} in={} o={o} out={} arena={ARENA_FLOATS})",
                m.in_dim, m.out_dim
            ));
        }
        if m.in_dim % 256 != 0 {
            return Err(format!(
                "dory2 GPU: matmul in_dim {} is not a multiple of 256 (Q8_K emulation)",
                m.in_dim
            ));
        }
        // Kernel selection: reuse the Qwen35 4-rows/wave Q4_K and 2-rows/wave
        // Q6_K GEMV kernels for medium/large projections (same per-row math,
        // more rows per workgroup -> better weight bandwidth).
        // `INF_DORY_GEMV_R4=0` forces the one-row/wave kernels;
        // `INF_DORY_R4_MIN` (default 1024) sets the minimum out_dim.
        let r4_on = self.r4_on;
        let kind: u8 = match m.ty {
            GgmlType::Q4_K
                if r4_on
                    && m.out_dim >= self.r4_min
                    && m.out_dim % 32 == 0
                    && m.in_dim % 512 == 0 =>
            {
                1
            }
            GgmlType::Q4_K => 0,
            GgmlType::Q6_K if r4_on && m.out_dim % 2 == 0 && m.in_dim % 512 == 0 => 3,
            GgmlType::Q6_K => 2,
            GgmlType::Q8_0 => 4,
            t => return Err(format!("dory2 GPU: unsupported matmul quant {}", t.name())),
        };
        let key = (kind, qx as u32, o as u32);
        if !self.gemv_sets.contains_key(&key) {
            let k = match kind {
                0 => &self.kernels.gemv_q4k,
                1 => &self.kernels.gemv_q4k_r4,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q6k_r2,
                _ => &self.kernels.gemv_q8k0,
            };
            let set = crate::mk_set(
                &self.vk,
                k,
                &[
                    (&self.weights, 0),
                    (&self.arena, qx as u64 * 4),
                    (&self.arena, o as u64 * 4),
                ],
            );
            self.gemv_sets.insert(key, set);
        }
        let set = self.gemv_sets[&key];
        let out_dim = m.out_dim;
        let total = match kind {
            0 | 2 => out_dim,
            1 => out_dim.div_ceil(32).max(1),
            4 => out_dim,
            _ => out_dim.div_ceil(2).max(1),
        };
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        let pc = push_u32s(&[m.off, m.in_dim, out_dim]);
        match kind {
            0 => self.kernels.gemv_q4k.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
            1 => self.kernels.gemv_q4k_r4.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
            2 => self.kernels.gemv_q6k.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
            4 => {
                self.kernels
                    .gemv_q8k0
                    .dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]);
            }
            _ => self.kernels.gemv_q6k_r2.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
        }
        // A GEMV output may overwrite the cached quantized source region.
        if let Some((cx, cn)) = self.actq_cache.get() {
            let o0 = o;
            let o1 = o + m.out_dim as usize;
            if o0 < cx + cn && cx < o1 {
                self.actq_cache.set(None);
            }
        }
        Ok(())
    }

    fn gemv(&mut self, m: &Mat, x: usize, o: usize) -> Result<(), String> {
        let in_dim = m.in_dim as usize;
        self.ensure_actq(x, in_dim);
        let qx = if self.actq_on { QACT } else { x };
        self.gemv_core(m, qx, o)?;
        self.barrier();
        Ok(())
    }

    /// Group independent GEMVs that all read the same activation row `x`: one
    /// Q8_K round-trip, dispatches back-to-back with no barrier between them,
    /// then one barrier. Outputs must be distinct and must not overlap `x`.
    fn gemv_group(&mut self, items: &[(Mat, usize)], x: usize) -> Result<(), String> {
        if items.is_empty() {
            return Ok(());
        }
        let in_dim = items[0].0.in_dim as usize;
        self.ensure_actq(x, in_dim);
        let qx = if self.actq_on { QACT } else { x };
        for (m, o) in items {
            if m.in_dim as usize != in_dim {
                return Err("dory2 GPU: gemv_group mixed in_dim".into());
            }
            self.gemv_core(m, qx, *o)?;
        }
        self.barrier();
        Ok(())
    }

    // ---- batched prefill helpers (layer-major prompt chunks) ---------------

    fn kv_slot_bytes(&self) -> u64 {
        (self.max_ctx * N_KV_HEAD * HD * 2) as u64
    }

    /// Batched quantized matmul: `O[ntok][out_dim] = X[ntok][in_dim] @ W^T`.
    /// `batch_int8_now` selects the int8-dot dispatcher (Q8_K activations);
    /// otherwise the f32-activation GEMM kernels run (closest to the token-by-
    /// token f32 math). Short prompts use f32; long prompts auto-select int8.
    fn gemm_batch(
        &mut self,
        m: &Mat,
        x: usize,
        o: usize,
        ntok: usize,
    ) -> Result<(), String> {
        if ntok == 0 || ntok > BATCH_MAX {
            return Err(format!("dory2 GPU: gemm_batch ntok {ntok} out of range"));
        }
        if m.in_dim % 256 != 0 {
            return Err(format!(
                "dory2 GPU: batched matmul in_dim {} is not a multiple of 256",
                m.in_dim
            ));
        }
        let need_x = x + ntok * m.in_dim as usize;
        let need_o = o + ntok * m.out_dim as usize;
        if need_x > ARENA_FLOATS || need_o > ARENA_FLOATS {
            return Err(format!(
                "dory2 GPU: gemm_batch region out of arena (x={x}+{} in, o={o}+{} out, ntok={ntok}, arena={ARENA_FLOATS})",
                ntok * m.in_dim as usize,
                ntok * m.out_dim as usize
            ));
        }
        let key = (m.off, m.ty as u8, x as u32, o as u32);
        if !self.gemm_sets.contains_key(&key) {
            // 3-binding layout (W, X, O), same as the GEMV/GEMM pipelines
            // (Qwen35 creates its GEMM sets with the gemv_q6k layout too).
            let set = crate::mk_set(
                &self.vk,
                &self.kernels.gemv_q6k,
                &[
                    (&self.weights, 0),
                    (&self.arena, x as u64 * 4),
                    (&self.arena, o as u64 * 4),
                ],
            );
            self.gemm_sets.insert(key, set);
        }
        let set = self.gemm_sets[&key];
        let ntok_u = ntok as u32;
        if self.batch_int8_now {
            let mr = crate::MatRef {
                off: m.off,
                ty: m.ty,
                in_dim: m.in_dim,
                out_dim: m.out_dim,
            };
            crate::dispatch_gemm(&self.vk, &self.kernels, self.cmd, set, &mr, ntok_u, 0)?;
        } else {
            let pc = push_u32s(&[m.off, m.in_dim, m.out_dim, ntok_u]);
            let gy = ntok_u.div_ceil(16).max(1);
            match m.ty {
                GgmlType::Q4_K => {
                    let gx = m.out_dim.div_ceil(64).max(1);
                    self.kernels
                        .gemm_q4k_n64
                        .dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]);
                }
                GgmlType::Q6_K => {
                    let gx = m.out_dim.div_ceil(32).max(1);
                    self.kernels
                        .gemm_q6k
                        .dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]);
                }
                GgmlType::Q8_0 => {
                    let gx = m.out_dim.div_ceil(64).max(1);
                    self.kernels
                        .gemm_q8_0_n64
                        .dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]);
                }
                t => {
                    return Err(format!(
                        "dory2 GPU: unsupported batched matmul quant {}",
                        t.name()
                    ))
                }
            }
        }
        self.actq_cache.set(None);
        self.barrier();
        Ok(())
    }

    /// Descriptor set for appending the K/V rows of token `t` in the current
    /// chunk into KV `slot` (rows live at `BO_K + t*KV_DIM`, `BO_V + t*KV_DIM`).
    fn batch_kv_set(&mut self, slot: usize, t: usize) -> vk::DescriptorSet {
        let key = (slot * BATCH_MAX + t) as u32;
        if !self.batch_kv_sets.contains_key(&key) {
            let sb = self.kv_slot_bytes();
            let set = crate::mk_set(
                &self.vk,
                &self.attn.kv_append,
                &[
                    (&self.kv_k, slot as u64 * sb),
                    (&self.kv_v, slot as u64 * sb),
                    (&self.arena, (BO_K + t * KV_DIM) as u64 * 4),
                    (&self.arena, (BO_V + t * KV_DIM) as u64 * 4),
                ],
            );
            self.batch_kv_sets.insert(key, set);
        }
        self.batch_kv_sets[&key]
    }

    /// Descriptor set for attending token `t` in the current chunk from
    /// Q row `BO_Q + t*Q_DIM` into raw attention output row
    /// `BO_SUB + t*HIDDEN` (later multiplied by `o`).
    fn batch_att_set(&mut self, slot: usize, t: usize) -> vk::DescriptorSet {
        let key = (slot * BATCH_MAX + t) as u32;
        if !self.batch_att_sets.contains_key(&key) {
            let sb = self.kv_slot_bytes();
            let set = crate::mk_set(
                &self.vk,
                &self.attn.attend,
                &[
                    (&self.arena, (BO_Q + t * Q_DIM) as u64 * 4),
                    (&self.kv_k, slot as u64 * sb),
                    (&self.kv_v, slot as u64 * sb),
                    (&self.arena, (BO_SUB + t * HIDDEN) as u64 * 4),
                ],
            );
            self.batch_att_sets.insert(key, set);
        }
        self.batch_att_sets[&key]
    }

    /// Embed `toks` rows into `arena[base .. base + toks.len()*HIDDEN]` with one
    /// upload (row dequant via the CPU dequantizer, like `embed_token`).
    fn embed_tokens_batch(&self, toks: &[u32], base: usize) -> Result<(), String> {
        let bytes = self
            .g
            .tensor_bytes("token_embd.weight")
            .ok_or("dory2 GPU: cannot read token_embd.weight")?;
        let rb = self.globals.emb_row_bytes;
        let mut row = vec![0f32; HIDDEN];
        let mut all: Vec<f32> = Vec::with_capacity(toks.len() * HIDDEN);
        for &tok in toks {
            if tok as u64 >= self.cfg.vocab as u64 {
                return Err(format!("dory2 GPU: token id {tok} out of range"));
            }
            let r = tok as usize;
            dequantize_row(
                self.globals.emb_ty,
                &bytes[r * rb..r * rb + rb],
                &mut row,
            )
            .map_err(|e| format!("dory2 GPU: embed dequant failed: {e}"))?;
            all.extend_from_slice(&row);
        }
        crate::upload_bytes_at(&self.vk, &self.arena, (base * 4) as u64, vec_to_bytes(&all))?;
        Ok(())
    }

    fn linear(&mut self, m: &Mat, bias: Option<usize>, x: usize, o: usize) -> Result<(), String> {
        self.gemv(m, x, o)?;
        if let Some(b) = bias {
            self.elem(OP_ADD_VEC, m.out_dim as usize, o, o, o, o, b, 0, 0.0);
        }
        Ok(())
    }

    fn run_layer(&mut self, il: usize, x: usize, out: usize) -> Result<(), String> {
        let lw = self.layers[self.sched.physical[il] as usize];
        let gate_buf;
        self.rmsnorm(x, lw.norm, XN, self.eps);
        if let Some(c) = lw.cond {
            let ck = self.sched.cond_k[il].unwrap();
            if ck >= self.loops as usize {
                return Err(format!("dory2 GPU: bad condition index {ck} at virtual layer {il}"));
            }
            let c_off = CONDS + ck * COND_HIDDEN;
            // FiLM gamma/beta + residual gate all read the same condition c.
            self.gemv_group(
                &[(c.gamma, TMP), (c.beta, TMP2), (c.gate, TMP3)],
                c_off,
            )?;
            self.elem(OP_ADD_VEC, HIDDEN, TMP, TMP, TMP, TMP, c.gamma_b, 0, 0.0);
            self.elem(OP_ADD_VEC, HIDDEN, TMP2, TMP2, TMP2, TMP2, c.beta_b, 0, 0.0);
            self.elem(OP_ADD_VEC, HIDDEN, TMP3, TMP3, TMP3, TMP3, c.gate_b, 0, 0.0);
            self.elem(OP_FILM_ARENA, HIDDEN, XN, TMP, TMP2, XN, 0, 0, 0.0);
            self.gemv(&c.adapter_down, XN, RANK)?;
            self.linear(&c.adapter_gate, Some(c.adapter_gate_b), c_off, TMP)?;
            self.elem(OP_MUL, 256, RANK, TMP, TMP, RANK, 0, 0, 0.0);
            self.gemv(&c.adapter_up, RANK, TMP2)?;
            self.elem(OP_ADD, HIDDEN, XN, TMP2, TMP2, XN, 0, 0, 0.0);
            gate_buf = TMP3;
        } else {
            gate_buf = usize::MAX;
        }

        let sub;
        match lw.kind {
            LayerKind::Mlp { up, down } => {
                self.gemv(&up, XN, FFN_UP)?;
                self.elem(OP_RELU2, FFN, FFN_UP, FFN_UP, FFN_UP, FFN_UP, 0, 0, 0.0);
                self.gemv(&down, FFN_UP, SUB)?;
                sub = SUB;
            }
            LayerKind::Attn { q, k, v, o } => {
                self.gemv_group(
                    &[(q, ATTN_Q), (k, ATTN_K), (v, ATTN_V)],
                    XN,
                )?;
                let slot = self
                    .sched
                    .kv_slot[il]
                    .ok_or_else(|| format!("dory2 GPU: virtual layer {il} has no KV slot"))?;
                let pos = self.pos as u32;
                self.attn.kv_append.dispatch(
                    &self.vk,
                    self.cmd,
                    self.kv_append_sets[slot],
                    &push_u32s(&[pos]),
                    [8, 1, 1],
                );
                self.barrier();
                self.attn.attend.dispatch(
                    &self.vk,
                    self.cmd,
                    self.attend_sets[slot],
                    &push_u32s(&[pos, self.max_ctx as u32]),
                    [24, 1, 1],
                );
                self.actq_cache.set(None);
                self.barrier();
                self.gemv(&o, SUB, SUB2)?;
                sub = SUB2;
            }
            LayerKind::Gdp {
                q,
                k,
                v,
                z,
                alpha,
                beta,
                out,
                ..
            } => {
                let slot = self
                    .sched
                    .gdp_slot[il]
                    .ok_or_else(|| format!("dory2 GPU: virtual layer {il} has no GDP slot"))?;
                // Assemble mixed [v(9216) | k(1536) | q(512)] directly in GDP_MIX.
                self.gemv_group(
                    &[
                        (v, GDP_MIX),
                        (k, GDP_MIX + M_HH * VD),
                        (q, GDP_MIX + M_HH * VD + M_HH * KD),
                        (z, GDP_Z),
                        (alpha, GDP_A),
                        (beta, GDP_B),
                    ],
                    XN,
                )?;
                // Conv (+silu, updates this slot's history).
                self.gdp.conv.dispatch(
                    &self.vk,
                    self.cmd,
                    self.conv_sets[slot],
                    &[],
                    [(CONV_DIM as u32).div_ceil(256), 1, 1],
                );
                self.barrier();
                // Householder delta recurrence (updates this slot's GDP state).
                self.gdp.delta.dispatch(
                    &self.vk,
                    self.cmd,
                    self.delta_sets[slot],
                    &[],
                    [HV as u32, 1, 1],
                );
                self.barrier();
                // z gate + grouped RMSNorm -> SUB.
                self.gdp.gnorm.dispatch(
                    &self.vk,
                    self.cmd,
                    self.gnorm_sets[slot],
                    &[],
                    [HK as u32, 1, 1],
                );
                self.actq_cache.set(None);
                self.barrier();
                self.gemv(&out, SUB, SUB2)?;
                sub = SUB2;
            }
        }

        if lw.cond.is_some() {
            // gate = linear(loop_gate, c) + (1 for every conditioned layer)
            self.elem(OP_ADD_CONST, HIDDEN, gate_buf, gate_buf, gate_buf, gate_buf, 0, 0, 1.0);
            // out = residual + sub * gate
            self.elem(OP_MAD3, HIDDEN, x, sub, gate_buf, out, 0, 0, 0.0);
        } else {
            self.elem(OP_ADD, HIDDEN, x, sub, sub, out, 0, 0, 0.0);
        }
        Ok(())
    }

    /// Layer-major batched variant of [`Self::run_layer`]: transforms `m`
    /// contiguous token rows `arena[x..x+m*HIDDEN]` -> `arena[out..out+m*HIDDEN]`
    /// (row stride `HIDDEN`). Projections are batched GEMMs (weights read once
    /// per chunk), RMSNorm/FiLM/adapter/gate/residual ops are single broadcast
    /// dispatches, GDP conv/delta/gnorm run as token-order batch kernels, and
    /// attention KV append/attend remains per token in order.
    fn run_layer_batch(
        &mut self,
        il: usize,
        x: usize,
        out: usize,
        m: usize,
    ) -> Result<(), String> {
        if m == 0 || m > BATCH_MAX {
            return Err(format!("dory2 GPU: run_layer_batch bad m={m}"));
        }
        if x + m * HIDDEN > ARENA_FLOATS || out + m * HIDDEN > ARENA_FLOATS {
            return Err(format!(
                "dory2 GPU: run_layer_batch out of arena (x={x} out={out} m={m} arena={ARENA_FLOATS})"
            ));
        }
        let lw = self.layers[self.sched.physical[il] as usize];
        let gate_buf;
        self.rmsnorm_batch(x, lw.norm, BO_XN, m, self.eps);
        if let Some(c) = lw.cond {
            let ck = self.sched.cond_k[il].unwrap();
            if ck >= self.loops as usize {
                return Err(format!("dory2 GPU: bad condition index {ck} at virtual layer {il}"));
            }
            let c_off = CONDS + ck * COND_HIDDEN;
            self.gemv_group(
                &[(c.gamma, TMP), (c.beta, TMP2), (c.gate, TMP3)],
                c_off,
            )?;
            self.elem(OP_ADD_VEC, HIDDEN, TMP, TMP, TMP, TMP, c.gamma_b, 0, 0.0);
            self.elem(OP_ADD_VEC, HIDDEN, TMP2, TMP2, TMP2, TMP2, c.beta_b, 0, 0.0);
            self.elem(OP_ADD_VEC, HIDDEN, TMP3, TMP3, TMP3, TMP3, c.gate_b, 0, 0.0);
            // FiLM: XN = XN*(gamma+1) + beta (gamma/beta broadcast per row).
            self.elem_b(
                OP_FILM_BCAST,
                m * HIDDEN,
                HIDDEN as u32,
                BO_XN,
                TMP,
                TMP2,
                BO_XN,
                0,
                0.0,
            );
            self.gemm_batch(&c.adapter_down, BO_XN, BO_RANK, m)?;
            self.linear(&c.adapter_gate, Some(c.adapter_gate_b), c_off, TMP)?;
            self.elem_b(
                OP_MUL_BCAST,
                m * 256,
                256,
                BO_RANK,
                TMP,
                TMP,
                BO_RANK,
                0,
                0.0,
            );
            self.gemm_batch(&c.adapter_up, BO_RANK, BO_SUB, m)?;
            self.elem(OP_ADD, m * HIDDEN, BO_XN, BO_SUB, BO_SUB, BO_XN, 0, 0, 0.0);
            // gate = linear(loop_gate, c) + 1 (broadcast to all tokens below).
            self.elem(OP_ADD_CONST, HIDDEN, TMP3, TMP3, TMP3, TMP3, 0, 0, 1.0);
            gate_buf = TMP3;
        } else {
            gate_buf = usize::MAX;
        }

        let sub;
        match lw.kind {
            LayerKind::Mlp { up, down } => {
                self.gemm_batch(&up, BO_XN, BO_FFN, m)?;
                self.elem(OP_RELU2, m * FFN, BO_FFN, BO_FFN, BO_FFN, BO_FFN, 0, 0, 0.0);
                self.gemm_batch(&down, BO_FFN, BO_SUB2, m)?;
                sub = BO_SUB2;
            }
            LayerKind::Attn { q, k, v, o } => {
                self.gemm_batch(&q, BO_XN, BO_Q, m)?;
                self.gemm_batch(&k, BO_XN, BO_K, m)?;
                self.gemm_batch(&v, BO_XN, BO_V, m)?;
                let slot = self
                    .sched
                    .kv_slot[il]
                    .ok_or_else(|| format!("dory2 GPU: virtual layer {il} has no KV slot"))?;
                let base = self.pos as u32;
                for t in 0..m {
                    let set = self.batch_kv_set(slot, t);
                    self.attn.kv_append.dispatch(
                        &self.vk,
                        self.cmd,
                        set,
                        &push_u32s(&[base + t as u32]),
                        [8, 1, 1],
                    );
                }
                self.barrier();
                for t in 0..m {
                    let set = self.batch_att_set(slot, t);
                    self.attn.attend.dispatch(
                        &self.vk,
                        self.cmd,
                        set,
                        &push_u32s(&[base + t as u32, self.max_ctx as u32]),
                        [24, 1, 1],
                    );
                }
                self.actq_cache.set(None);
                self.barrier();
                self.gemm_batch(&o, BO_SUB, BO_SUB2, m)?;
                sub = BO_SUB2;
            }
            LayerKind::Gdp {
                q,
                k,
                v,
                z,
                alpha,
                beta,
                out,
                ..
            } => {
                let slot = self
                    .sched
                    .gdp_slot[il]
                    .ok_or_else(|| format!("dory2 GPU: virtual layer {il} has no GDP slot"))?;
                self.gemm_batch(&v, BO_XN, BO_GV, m)?;
                self.gemm_batch(&k, BO_XN, BO_GK, m)?;
                self.gemm_batch(&q, BO_XN, BO_GQ, m)?;
                self.gemm_batch(&z, BO_XN, BO_Z, m)?;
                self.gemm_batch(&alpha, BO_XN, BO_A, m)?;
                self.gemm_batch(&beta, BO_XN, BO_B, m)?;
                // Batched GDP tail: conv -> delta -> gnorm, each kernel loops
                // the chunk's tokens in order (stateful state/history carry
                // inside the kernel); packed CV rows are [v|k|q].
                let (set_conv, set_delta, set_gnorm) = self.gdp_batch_sets[slot];
                let pc = push_u32s(&[m as u32]);
                self.gdp_conv_batch.dispatch(
                    &self.vk,
                    self.cmd,
                    set_conv,
                    &pc,
                    [(CONV_DIM as u32).div_ceil(256), 1, 1],
                );
                self.barrier();
                self.gdp_delta_batch.dispatch(
                    &self.vk,
                    self.cmd,
                    set_delta,
                    &pc,
                    [HV as u32, 1, 1],
                );
                self.barrier();
                self.gdp_gnorm_batch.dispatch(
                    &self.vk,
                    self.cmd,
                    set_gnorm,
                    &pc,
                    [HK as u32, 1, 1],
                );
                self.actq_cache.set(None);
                self.barrier();
                self.gemm_batch(&out, BO_SUB, BO_SUB2, m)?;
                sub = BO_SUB2;
            }
        }

        if lw.cond.is_some() {
            self.elem_b(
                OP_MAD3_BCAST,
                m * HIDDEN,
                HIDDEN as u32,
                x,
                sub,
                gate_buf,
                out,
                0,
                0.0,
            );
        } else {
            self.elem(OP_ADD, m * HIDDEN, x, sub, sub, out, 0, 0, 0.0);
        }
        Ok(())
    }

    /// Embed one token into arena[EMBED] using the CPU dequantizer (row of
    /// token_embd; Q4_K 3072 values = 12 KB, negligible).
    fn embed_token(&self, tok: u32) -> Result<(), String> {
        let t = self
            .g
            .tensor("token_embd.weight")
            .ok_or("dory2 GPU: token_embd.weight missing")?;
        if tok as u64 >= self.cfg.vocab as u64 {
            return Err(format!("dory2 GPU: token id {tok} out of range"));
        }
        let bytes = self
            .g
            .tensor_bytes("token_embd.weight")
            .ok_or("dory2 GPU: cannot read token_embd.weight")?;
        let row = tok as usize;
        let rb = self.globals.emb_row_bytes;
        let mut v = vec![0f32; HIDDEN];
        dequantize_row(
            self.globals.emb_ty,
            &bytes[row * rb..row * rb + rb],
            &mut v,
        )
        .map_err(|e| format!("dory2 GPU: embed dequant failed: {e}"))?;
        crate::upload_bytes_at(&self.vk, &self.arena, (EMBED * 4) as u64, vec_to_bytes(&v))?;
        Ok(())
    }

    /// lm_head GEMV from `arena[QACT]` (Q8_K mode) or `arena[OUT_NORM]` (pure)
    /// into `logits_host`. Caller handles the trailing barrier/readback.
    fn head_gemv(&self) {
        let outm = self.globals.output;
        let total = match self.head_kind {
            0 | 2 => outm.out_dim,
            1 => outm.out_dim.div_ceil(32).max(1),
            4 => outm.out_dim,
            _ => outm.out_dim.div_ceil(2).max(1),
        };
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        let pc = push_u32s(&[outm.off, outm.in_dim, outm.out_dim]);
        match self.head_kind {
            0 => self.kernels.gemv_q4k.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
            1 => self.kernels.gemv_q4k_r4.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
            2 => self.kernels.gemv_q6k.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
            4 => {
                self.kernels
                    .gemv_q8k0
                    .dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]);
            }
            _ => self.kernels.gemv_q6k_r2.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
        }
    }

    /// Debug/test helper: final norm + head on row `m-1` of `base` (block of
    /// `m` hidden rows) into `logits_host`.
    fn debug_head_at(&mut self, base: usize, m: usize) {
        let row = if self.debug_row < m {
            self.debug_row
        } else {
            m - 1
        };
        self.rmsnorm(
            base + row * HIDDEN,
            self.globals.output_norm,
            OUT_NORM,
            self.eps,
        );
        if self.actq_on {
            self.actq_round(OUT_NORM, HIDDEN);
        }
        self.head_gemv();
        self.barrier();
    }

    /// One token forward: appends KV/GDP state at `self.pos`. When
    /// `want_logits` is false the final RMSNorm + lm_head (330 MB Q6_K read on
    /// this model) is skipped — prefill only needs logits for its last token.
    fn forward_token_impl(
        &mut self,
        tok: u32,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "dory2 GPU: context overflow at pos {} (max_ctx {})",
                self.pos, self.max_ctx
            ));
        }
        self.embed_token(tok)?;
        self.actq_cache.set(None);
        unsafe {
            self.vk.reset_cmd(self.cmd);
            self.vk.begin_cmd(self.cmd);
        }
        // embed -> ping-pong H0
        let gl = self.globals;
        self.elem(OP_COPY, HIDDEN, EMBED, EMBED, EMBED, H0, 0, 0, 0.0);
        // input stack (unconditioned)
        let mut x = H0;
        let stop_layer = self.debug_stop_layer;
        for il in 0..N_INPUT {
            let o = if x == H0 { H1 } else { H0 };
            self.run_layer(il, x, o)?;
            x = o;
            if il == stop_layer {
                break;
            }
        }
        self.elem(OP_COPY, HIDDEN, x, x, x, INPUT_H, 0, 0, 0.0);
        self.elem(OP_COPY, HIDDEN, x, x, x, STATE, 0, 0, 0.0);
        // recurrent loops
        let stage = self.debug_stage;
        if stage == 1 || stop_layer < N_INPUT {
            if want_logits {
                self.debug_head_at(x, 1);
            }
        } else {
        for k in 0..self.loops as usize {
            self.elem(OP_ADD, HIDDEN, STATE, INPUT_H, INPUT_H, LOOP_IN, 0, 0, 0.0);
            let mut cur;
            if k > 0 {
                let c_off = CONDS + k * COND_HIDDEN;
                self.rmsnorm(LOOP_IN, gl.entry_norm, TMP, self.eps);
                self.linear(&gl.entry_gamma, Some(gl.entry_gamma_b), c_off, TMP2)?;
                self.linear(&gl.entry_beta, Some(gl.entry_beta_b), c_off, TMP3)?;
                self.elem(OP_FILM_ARENA, HIDDEN, TMP, TMP2, TMP3, TMP, 0, 0, 0.0);
                self.linear(&gl.input_mix, Some(gl.input_mix_b), c_off, TMP2)?;
                self.elem(OP_MAD3, HIDDEN, TMP, INPUT_H, TMP2, H0, 0, 0, 0.0);
                cur = H0;
            } else {
                cur = LOOP_IN;
            }
            for i in 0..N_RECURRENT {
                let il = N_INPUT + k * N_RECURRENT + i;
                let o = if cur == H0 {
                    H1
                } else if cur == H1 {
                    H0
                } else {
                    H0
                };
                self.run_layer(il, cur, o)?;
                cur = o;
            }
            // state update: beta = sigmoid(state_update(loop_in)) * softplus(alpha)
            let c_off = CONDS + k * COND_HIDDEN;
            self.linear(&gl.state_update, Some(gl.state_update_b), LOOP_IN, UPD)?;
            self.elem(OP_BETA, HIDDEN, UPD, UPD, UPD, BETA, gl.state_alpha, 0, 0.0);
            self.elem(OP_LERP, HIDDEN, STATE, BETA, cur, NEW_STATE, 0, 0, 0.0);
            self.linear(&gl.exit_gate, Some(gl.exit_gate_b), c_off, GATE)?;
            if k == 0 {
                self.elem(OP_ADD_CONST, HIDDEN, GATE, GATE, GATE, GATE, 0, 0, 1.0);
            }
            self.elem(OP_LERP, HIDDEN, STATE, GATE, NEW_STATE, STATE, 0, 0, 0.0);
        }
        // output stack (conditioned on c_{L-1})
        if stage == 2 {
            if want_logits {
                self.debug_head_at(STATE, 1);
            }
        } else {
            let mut x = STATE;
            for i in 0..N_OUTPUT {
                let il = N_INPUT + self.loops as usize * N_RECURRENT + i;
                let o = if x == H0 {
                    H1
                } else if x == H1 {
                    H0
                } else {
                    H0
                };
                self.run_layer(il, x, o)?;
                x = o;
            }
            if want_logits {
                self.debug_head_at(x, 1);
            }
        }
        }
        unsafe {
            self.vk.end_cmd(self.cmd);
            self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        }
        self.pos += 1;
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.cfg.vocab as usize];
        unsafe {
            let p = self.vk.map_raw(&self.logits_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, logits.as_mut_ptr(), logits.len());
            self.vk.unmap(&self.logits_host);
        }
        self.last_logits = logits.clone();
        Ok(Some(logits))
    }

    /// Batched prompt forward for `toks` (up to `BATCH_MAX`): layer-major over
    /// the whole virtual schedule. Every projection is a batched GEMM (weights
    /// streamed once per chunk), RMSNorm/FiLM/adapter/gate elementwise ops are
    /// single broadcast dispatches, and the stateful GDP conv/delta/gnorm run
    /// as batched kernels that loop tokens in order. Attention KV append/attend
    /// still runs per token in order (each token only reads positions <= its
    /// own). Mathematics matches the token-by-token path up to GEMM
    /// accumulation order (and Q8_K activation rounding in int8 mode). Advances
    /// `self.pos` by `toks.len()`; logits only for the last token when
    /// `want_logits` (stored in `last_logits`).
    fn forward_batch_impl(
        &mut self,
        toks: &[u32],
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>, String> {
        let m = toks.len();
        if m == 0 || m > BATCH_MAX {
            return Err(format!("dory2 GPU: bad batch size {m} (max {BATCH_MAX})"));
        }
        if self.pos + m > self.max_ctx {
            return Err(format!(
                "dory2 GPU: batch at pos {} (len {m}) exceeds max_ctx {}",
                self.pos, self.max_ctx
            ));
        }
        self.embed_tokens_batch(toks, BO_X0)?;
        self.actq_cache.set(None);
        unsafe {
            self.vk.reset_cmd(self.cmd);
            self.vk.begin_cmd(self.cmd);
        }
        let gl = self.globals;
        // input stack (unconditioned)
        let mut x = BO_X0;
        let stop_layer = self.debug_stop_layer;
        for il in 0..N_INPUT {
            let o = batch_other(x);
            self.run_layer_batch(il, x, o, m)?;
            x = o;
            if il == stop_layer {
                break;
            }
        }
        self.elem(OP_COPY, m * HIDDEN, x, x, x, BO_INH, 0, 0, 0.0);
        self.elem(OP_COPY, m * HIDDEN, x, x, x, BO_STATE, 0, 0, 0.0);
        let stage = self.debug_stage;
        if stage == 1 || stop_layer < N_INPUT {
            if want_logits {
                self.debug_head_at(x, m);
            }
        } else {
        // recurrent loops (per-token carried state rows in BO_STATE)
        for k in 0..self.loops as usize {
            self.elem(OP_ADD, m * HIDDEN, BO_STATE, BO_INH, BO_INH, BO_LOOP, 0, 0, 0.0);
            let mut cur;
            if k > 0 {
                let c_off = CONDS + k * COND_HIDDEN;
                self.rmsnorm_batch(BO_LOOP, gl.entry_norm, BO_XN, m, self.eps);
                self.linear(&gl.entry_gamma, Some(gl.entry_gamma_b), c_off, TMP)?;
                self.linear(&gl.entry_beta, Some(gl.entry_beta_b), c_off, TMP2)?;
                self.linear(&gl.input_mix, Some(gl.input_mix_b), c_off, TMP3)?;
                self.elem_b(
                    OP_FILM_BCAST,
                    m * HIDDEN,
                    HIDDEN as u32,
                    BO_XN,
                    TMP,
                    TMP2,
                    BO_XN,
                    0,
                    0.0,
                );
                self.elem_b(
                    OP_MAD3_BCAST,
                    m * HIDDEN,
                    HIDDEN as u32,
                    BO_XN,
                    BO_INH,
                    TMP3,
                    BO_X0,
                    0,
                    0.0,
                );
                cur = BO_X0;
            } else {
                cur = BO_LOOP;
            }
            for i in 0..N_RECURRENT {
                let il = N_INPUT + k * N_RECURRENT + i;
                let o = batch_other(cur);
                self.run_layer_batch(il, cur, o, m)?;
                cur = o;
            }
            // state update: beta = sigmoid(state_update(loop_in)+b) * softplus(alpha)
            // new = state + beta*(cur-state); gate = exit_gate(loop_in)+b (+1 at k=0);
            // state = state + gate*(new-state)
            self.gemm_batch(&gl.state_update, BO_LOOP, BO_UPD, m)?;
            self.elem_b(
                OP_ADD_VEC_BCAST,
                m * HIDDEN,
                HIDDEN as u32,
                BO_UPD,
                BO_UPD,
                BO_UPD,
                BO_UPD,
                gl.state_update_b,
                0.0,
            );
            self.elem_b(
                OP_BETA_BCAST,
                m * HIDDEN,
                HIDDEN as u32,
                BO_UPD,
                BO_UPD,
                BO_UPD,
                BO_BETA,
                gl.state_alpha,
                0.0,
            );
            self.elem(
                OP_LERP,
                m * HIDDEN,
                BO_STATE,
                BO_BETA,
                cur,
                BO_NEWST,
                0,
                0,
                0.0,
            );
            // exit gate is `linear(exit_gate, c)` (condition-only, not the
            // loop input): one GEMV, then broadcast per token in the lerp below.
            let c_off = CONDS + k * COND_HIDDEN;
            self.linear(&gl.exit_gate, Some(gl.exit_gate_b), c_off, TMP)?;
            if k == 0 {
                self.elem(OP_ADD_CONST, HIDDEN, TMP, TMP, TMP, TMP, 0, 0, 1.0);
            }
            self.elem_b(
                OP_LERP_BCAST_B,
                m * HIDDEN,
                HIDDEN as u32,
                BO_STATE,
                TMP,
                BO_NEWST,
                BO_STATE,
                0,
                0.0,
            );
        }
        // output stack (conditioned on the final loop's condition)
        if stage == 2 {
            if want_logits {
                self.debug_head_at(BO_STATE, m);
            }
        } else {
            let mut x = BO_STATE;
            for i in 0..N_OUTPUT {
                let il = N_INPUT + self.loops as usize * N_RECURRENT + i;
                let o = batch_other(x);
                self.run_layer_batch(il, x, o, m)?;
                x = o;
            }
            if want_logits {
                self.debug_head_at(x, m);
            }
        }
        }
        unsafe {
            self.vk.end_cmd(self.cmd);
            self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        }
        self.pos += m;
        if !want_logits {
            return Ok(None);
        }
        let mut logits = vec![0f32; self.cfg.vocab as usize];
        unsafe {
            let p = self.vk.map_raw(&self.logits_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, logits.as_mut_ptr(), logits.len());
            self.vk.unmap(&self.logits_host);
        }
        self.last_logits = logits.clone();
        Ok(Some(logits))
    }

    /// One token forward: appends KV/GDP state at `self.pos`, returns vocab logits.
    pub fn forward_token(&mut self, tok: u32) -> Result<Vec<f32>, String> {
        self.forward_token_impl(tok, true)?
            .ok_or_else(|| "dory2 GPU: internal error (missing logits)".to_string())
    }

    /// Greedy generation: process `prompt_ids` token by token, then generate
    /// `n_predict` tokens (lowest-id argmax on ties, like the fork oracle). The
    /// final generated token is not re-fed into the model.
    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        n_predict: usize,
        keep_logits: bool,
    ) -> Result<Dory2GenResult, String> {
        if prompt_ids.is_empty() {
            return Err("dory2 GPU: prompt_ids is empty".into());
        }
        if n_predict == 0 {
            return Err("dory2 GPU: n_predict must be > 0".into());
        }
        let need = prompt_ids.len() + n_predict;
        if need > self.max_ctx {
            return Err(format!(
                "dory2 GPU: prompt({}) + n_predict({}) = {} exceeds max_ctx {}",
                prompt_ids.len(),
                n_predict,
                need,
                self.max_ctx
            ));
        }
        self.reset()?;
        let n_vocab = self.cfg.vocab as usize;
        let mut all: Vec<f32> = Vec::new();
        if keep_logits {
            all.reserve(n_predict * n_vocab);
        }
        let t0 = Instant::now();
        self.prefill_chunked(prompt_ids, self.batch_on)?;
        let mut logits = self.last_logits.clone();
        if logits.is_empty() {
            return Err("dory2 GPU: prefill produced no logits".into());
        }
        let prefill_seconds = t0.elapsed().as_secs_f64();
        if keep_logits {
            all.extend_from_slice(&logits);
        }
        let mut generated = Vec::with_capacity(n_predict);
        let mut decode_seconds = 0.0f64;
        for step in 0..n_predict {
            let tok = argmax_lowest(&logits);
            generated.push(tok);
            if step + 1 < n_predict {
                let t1 = Instant::now();
                logits = self.forward_token(tok)?;
                decode_seconds += t1.elapsed().as_secs_f64();
                if keep_logits {
                    all.extend_from_slice(&logits);
                }
            }
        }
        Ok(Dory2GenResult {
            prompt_ids: prompt_ids.to_vec(),
            generated_ids: generated,
            logits: all,
            n_vocab,
            loops: self.loops,
            prefill_seconds,
            decode_seconds,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn env_or(k: &str, d: &str) -> String {
        std::env::var(k).unwrap_or_else(|_| d.to_string())
    }

    fn read_ids(p: &std::path::Path) -> Vec<u32> {
        std::fs::read_to_string(p)
            .unwrap_or_else(|e| panic!("read {}: {e}", p.display()))
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter(|x| !x.is_empty())
            .map(|x| x.parse::<u32>().unwrap_or_else(|e| panic!("id {x}: {e}")))
            .collect()
    }

    fn read_f32(p: &std::path::Path) -> Vec<f32> {
        let b = std::fs::read(p).unwrap_or_else(|e| panic!("read {}: {e}", p.display()));
        assert_eq!(b.len() % 4, 0);
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn diff(a: &[f32], b: &[f32]) -> (f32, f32, usize) {
        assert_eq!(a.len(), b.len());
        let mut mx = 0f32;
        let mut sq = 0f64;
        let mut nd = 0usize;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x - y;
            if d != 0.0 {
                nd += 1;
            }
            mx = mx.max(d.abs());
            sq += (d as f64) * (d as f64);
        }
        (mx, (sq / a.len().max(1) as f64).sqrt() as f32, nd)
    }

    /// End-to-end GPU validation against the fork oracle and the CPU f32
    /// reference (Q8_K/f16 emulation). Reads `gen/<case>/` from the oracle dir
    /// and `out/<case>/` from the CPU ref dir; writes GPU logits under
    /// `tools/ref/scan_work/dory_gpu/out/<case>/` and a JSON summary.
    ///
    /// Run: `$env:INF_GLSLANG='S:\work\inf\tools\glslang\bin\glslang.exe';
    ///       cargo test --release -p inferdna2-engine --lib --no-run`
    ///      `python tools\ref\scan_work\gpu_lock.py 300 -- cargo test --release
    ///       -p inferdna2-engine --lib dory2_gpu_validate -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dory2_gpu_validate() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let oracle = root.join(r"tools\ref\scan_work\dory_oracle\gen");
        let cpu = root.join(r"tools\ref\scan_work\dory_ref\out");
        let kv_env = env_or("INF_DORY_KV_MODE", "");
        let kv_mode = if kv_env.is_empty() {
            None
        } else {
            Some(kv_env.as_str())
        };
        let last_loop = kv_mode == Some("last_loop");
        let out = if last_loop {
            root.join(r"tools\ref\scan_work\dory_gpu\out_lastloop")
        } else {
            root.join(r"tools\ref\scan_work\dory_gpu\out")
        };
        std::fs::create_dir_all(&out).unwrap();
        let cases_s = env_or("INF_DORY_CASES", "P1_L1,P1_L2,P1_L4,P2_L1,P2_L2,P2_L4");
        let n_predict: usize = env_or("INF_DORY_GEN", "16").parse().unwrap_or(16);
        // One engine at a time: each holds ~2.5 GiB of weights + KV/GDP buffers,
        // so keep only the current loop count (dropping an engine destroys its
        // Vulkan device and frees the VRAM).
        let mut engine: Option<(u32, Dory2Gpu)> = None;
        let mut summary = String::from("{\n  \"cases\": [\n");
        let mut first = true;
        for case in cases_s.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()) {
            let (pname, loops_s) = case.split_once('_').expect("case like P1_L4");
            let loops: u32 = loops_s.trim_start_matches('L').parse().expect("loop count");
            // per_loop: oracle gen/<case>, CPU ref out/<case>.
            // last_loop: oracle gen/<P>_L<L>_lastloop, CPU ref out_lastloop/<case> (P1_L2 only).
            let o_dir = if last_loop {
                oracle.join(format!("{pname}_L{loops}_lastloop"))
            } else {
                oracle.join(case)
            };
            let c_dir = if last_loop {
                cpu.parent().unwrap().join("out_lastloop").join(case)
            } else {
                cpu.join(case)
            };
            let pids = read_ids(&o_dir.join("prompt_ids.txt"));
            let o_ids = read_ids(&o_dir.join("gen_ids.txt"));
            let o_log = read_f32(&o_dir.join("logits.bin"));
            let have_cpu = c_dir.join("gen_ids.txt").exists() && c_dir.join("logits.bin").exists();
            let c_ids = if have_cpu {
                read_ids(&c_dir.join("gen_ids.txt"))
            } else {
                Vec::new()
            };
            let c_log = if have_cpu {
                read_f32(&c_dir.join("logits.bin"))
            } else {
                Vec::new()
            };
            let nv = 131072usize;
            assert_eq!(o_log.len(), n_predict * nv);
            if have_cpu {
                assert_eq!(c_log.len(), n_predict * nv);
            }
            if engine.as_ref().map(|e| e.0) != Some(loops) {
                engine = None;
                let t0 = Instant::now();
                let eng = Dory2Gpu::load(&model, loops, kv_mode, 64)
                    .unwrap_or_else(|e| panic!("load dory2 GPU (L={loops}): {e}"));
                println!(
                    "[dory2-gpu] loaded L={loops}: virtual={} kv={} gdp={} max_ctx={} ({:.2}s)",
                    eng.virtual_layers(),
                    eng.n_kv_slots(),
                    eng.n_gdp_states(),
                    eng.max_ctx(),
                    t0.elapsed().as_secs_f64()
                );
                engine = Some((loops, eng));
            }
            let eng = &mut engine.as_mut().unwrap().1;
            let t0 = Instant::now();
            let res = eng
                .generate_greedy(&pids, n_predict, true)
                .unwrap_or_else(|e| panic!("generate {case}: {e}"));
            let wall = t0.elapsed().as_secs_f64();
            assert_eq!(res.logits.len(), n_predict * nv);
            // Save CPU-ref-style artifacts for later inspection.
            let cd = out.join(case);
            std::fs::create_dir_all(&cd).unwrap();
            let mut ids_txt = String::new();
            for id in &res.generated_ids {
                ids_txt.push_str(&format!("{id} "));
            }
            std::fs::write(cd.join("gen_ids.txt"), ids_txt.trim_end()).unwrap();
            let mut bytes = Vec::with_capacity(res.logits.len() * 4);
            for v in &res.logits {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(cd.join("logits.bin"), &bytes).unwrap();

            let o_match = res
                .generated_ids
                .iter()
                .zip(o_ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let o_all = res.generated_ids == o_ids;
            let (c_match, c_all) = if have_cpu {
                (
                    res.generated_ids
                        .iter()
                        .zip(c_ids.iter())
                        .take_while(|(a, b)| a == b)
                        .count(),
                    res.generated_ids == c_ids,
                )
            } else {
                (0, false)
            };
            // Row 0 = prefill, rows 1.. = decode.
            let (omx0, orms0, _) = diff(&res.logits[..nv], &o_log[..nv]);
            let (omx, orms, _) = diff(&res.logits, &o_log);
            let (cmx0, crms0, cmx, crms) = if have_cpu {
                let (a, b, _) = diff(&res.logits[..nv], &c_log[..nv]);
                let (c, d, _) = diff(&res.logits, &c_log);
                (a, b, c, d)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            let steps = n_predict.saturating_sub(1) as f64;
            println!(
                "[dory2-gpu] {case}: ids vs oracle {o_match}/{n_predict} (all={o_all}) | vs CPU {c_match}/{n_predict} (all={c_all})"
            );
            println!(
                "        vs oracle: prefill max={omx0:.5} rms={orms0:.5}; rows max={omx:.5} rms={orms:.5}"
            );
            println!(
                "        vs CPUref: prefill max={cmx0:.5} rms={crms0:.5}; rows max={cmx:.5} rms={crms:.5}"
            );
            println!(
                "        timing: prefill {:.2}s, decode {:.1} ms/tok, wall {:.2}s",
                res.prefill_seconds,
                1000.0 * res.decode_seconds / steps.max(1.0),
                wall
            );
            if !first {
                summary.push_str(",\n");
            }
            first = false;
            summary.push_str(&format!(
                "    {{\"case\":\"{case}\",\"prefill_s\":{:.4},\"decode_ms\":{:.2},\"ids_oracle_match\":{o_match},\"ids_oracle_all\":{o_all},\"ids_cpu_match\":{c_match},\"ids_cpu_all\":{c_all},\"oracle_prefill_max\":{omx0:.6},\"oracle_prefill_rms\":{orms0:.6},\"oracle_rows_max\":{omx:.6},\"oracle_rows_rms\":{orms:.6},\"cpu_prefill_max\":{cmx0:.6},\"cpu_prefill_rms\":{crms0:.6},\"cpu_rows_max\":{cmx:.6},\"cpu_rows_rms\":{crms:.6}}}",
                res.prefill_seconds,
                1000.0 * res.decode_seconds / steps.max(1.0),
            ));
        }
        summary.push_str("\n  ]\n}\n");
        let jname = if last_loop {
            "gpu_validate_lastloop.json"
        } else {
            "gpu_validate.json"
        };
        std::fs::write(out.join(jname), &summary).unwrap();
        println!("[dory2-gpu] wrote {}", out.join(jname).display());
    }

    /// Debug harness: compare batched GEMM outputs (`gemm_batch`) against the
    /// token-path GEMV on the same activation rows for real Q4_K/Q6_K layer
    /// matrices. Prints max/rms diff per matrix. `INF_DORY_BATCH_INT8=1` tests
    /// the int8 dispatcher instead of the f32 GEMM kernels.
    #[test]
    #[ignore]
    fn dory2_gpu_gemm_debug() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let mut eng = Dory2Gpu::load(&model, 1, None, 32).expect("load");
        let snap = eng
            .vk
            .create_buffer(
                4 * 1024 * 1024,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("snap stage");
        let read = |eng: &Dory2Gpu, snap: &Buffer, off: usize, n: usize| -> Vec<f32> {
            let mut out = Vec::new();
            crate::snap_read_regions(
                &eng.vk,
                eng.cmd,
                eng.fence,
                snap,
                &eng.arena,
                &[(off as u64 * 4, n as u64 * 4)],
                &mut out,
            )
            .expect("read arena");
            out.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        for p in 0..eng.layers.len() {
            if ![0usize, 1, 5, 14, 15, 19, 38, 42].contains(&p) {
                continue;
            }
            let lw = eng.layers[p];
            let mats: Vec<(&str, Mat)> = match lw.kind {
                LayerKind::Mlp { up, down } => vec![("up", up), ("down", down)],
                LayerKind::Attn { q, k, v, o } => vec![("q", q), ("k", k), ("v", v), ("o", o)],
                LayerKind::Gdp {
                    q, k, v, z, alpha, beta, out, ..
                } => vec![
                    ("gv", v),
                    ("gk", k),
                    ("gq", q),
                    ("z", z),
                    ("alpha", alpha),
                    ("beta", beta),
                    ("out", out),
                ],
            };
            for (tag, m) in mats {
                // One activation row of deterministic pseudo-random values.
                let ntok = 3usize;
                let mut x = vec![0f32; ntok * m.in_dim as usize];
                for (i, v) in x.iter_mut().enumerate() {
                    *v = (((i * 1103515245 + 12345) % 2001) as f32 - 1000.0) / 997.0;
                }
                crate::upload_bytes_at(&eng.vk, &eng.arena, BO_XN as u64 * 4, vec_to_bytes(&x))
                    .unwrap();
                // batched GEMM result (same arena dst as token path for each row)
                let ob = BO_FFN + 0; // enough room for up to 12288*3? use BO_FFN region
                let ob = if ntok * m.out_dim as usize <= BS_FFN {
                    BO_FFN
                } else {
                    BO_FFN
                };
                assert!(ob + ntok * m.out_dim as usize <= ARENA_FLOATS);
                eng.actq_cache.set(None);
                unsafe {
                    eng.vk.reset_cmd(eng.cmd);
                    eng.vk.begin_cmd(eng.cmd);
                }
                eng.gemm_batch(&m, BO_XN, ob, ntok).unwrap();
                unsafe {
                    eng.vk.end_cmd(eng.cmd);
                    eng.vk
                        .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
                }
                let got = read(&eng, &snap, ob, ntok * m.out_dim as usize);
                // token-path GEMV per row into arena FFN_UP
                let mut want = Vec::with_capacity(ntok * m.out_dim as usize);
                for t in 0..ntok {
                    unsafe {
                        eng.vk.reset_cmd(eng.cmd);
                        eng.vk.begin_cmd(eng.cmd);
                    }
                    eng.actq_cache.set(None);
                    eng.gemv(&m, BO_XN + t * m.in_dim as usize, FFN_UP)
                        .unwrap();
                    unsafe {
                        eng.vk.end_cmd(eng.cmd);
                        eng.vk
                            .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
                    }
                    want.extend(read(&eng, &snap, FFN_UP, m.out_dim as usize));
                }
                let (mx, rms, nd) = diff(&got, &want);
                println!(
                    "[gemm-debug] blk.{p}.{tag} {:?} in={} out={} ntok={} int8={} max={mx:.6} rms={rms:.6} ndiff={nd}",
                    m.ty, m.in_dim, m.out_dim, ntok, eng.batch_int8
                );
            }
        }
    }

    /// Debug harness: token-by-token vs batched forward on the same prompt,
    /// with early-stop stages after the input stack (1), after the loops (2),
    /// and normal (3). Uses a single token first (isolates per-layer math),
    /// then two tokens (cross-token ordering). Prints max/rms diff.
    #[test]
    #[ignore]
    fn dory2_gpu_batch_debug() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let mut eng = Dory2Gpu::load(&model, 1, None, 32).expect("load");
        let snap = eng
            .vk
            .create_buffer(
                4 * 1024 * 1024,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("snap stage");
        let read = |eng: &Dory2Gpu, snap: &Buffer, off: usize, n: usize| -> Vec<f32> {
            let mut out = Vec::new();
            crate::snap_read_regions(
                &eng.vk,
                eng.cmd,
                eng.fence,
                snap,
                &eng.arena,
                &[(off as u64 * 4, n as u64 * 4)],
                &mut out,
            )
            .unwrap();
            out.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        for stage in 1u8..=3u8 {
            eng.debug_stage = stage;
            eng.hard_reset().unwrap();
            let tok = eng.forward_token_impl(1784, true).unwrap().unwrap();
            eng.hard_reset().unwrap();
            let bat = eng.forward_batch_impl(&[1784], true).unwrap().unwrap();
            let (mx, rms, nd) = diff(&tok, &bat);
            println!(
                "[batch-debug] 1tok stage={stage}: max={mx:.6} rms={rms:.6} ndiff={nd} tok_top={} bat_top={}",
                argmax_lowest(&tok),
                argmax_lowest(&bat)
            );
        }
        // Multi-token prompt at each stage: token path vs one batched chunk.
        // (Stage 1/2 token runs are valid for the last token because each
        // token's input-stack/loop state is updated before the early stop.)
        for stage in 1u8..=3u8 {
            eng.debug_stage = stage;
            eng.debug_row = usize::MAX;
            eng.hard_reset().unwrap();
            let one = eng.forward_token_impl(1784, true).unwrap().unwrap();
            eng.hard_reset().unwrap();
            eng.debug_row = 0;
            let bat = eng.forward_batch_impl(&[1784, 1784], true).unwrap().unwrap();
            let (mx, rms, nd) = diff(&one, &bat);
            println!(
                "[batch-debug] m2-row0 stage={stage}: max={mx:.6} rms={rms:.6} ndiff={nd} one_top={} bat_top={}",
                argmax_lowest(&one),
                argmax_lowest(&bat)
            );
            eng.debug_row = usize::MAX;
        }
        for stop in 0..N_INPUT {
            eng.debug_stage = 1;
            eng.debug_stop_layer = stop;
            eng.hard_reset().unwrap();
            eng.prefill_chunked(&[1784, 1784], false).unwrap();
            let tok = eng.last_logits.clone();
            let tok_row = read(&eng, &snap, H1, HIDDEN);
            eng.hard_reset().unwrap();
            let bat = eng.forward_batch_impl(&[1784, 1784], true).unwrap().unwrap();
            let bat_row = read(&eng, &snap, BO_X1 + HIDDEN, HIDDEN);
            let (mx, rms, nd) = diff(&tok, &bat);
            let (hmx, hrms, _) = diff(&tok_row, &bat_row);
            if stop == 0 {
                let bat_row0 = read(&eng, &snap, BO_X1, HIDDEN);
                let tr = &tok_row[..4];
                let br = &bat_row[..4];
                let b0 = &bat_row0[..4];
                println!("[batch-debug] stop0 rows: tok={tr:?} bat={br:?} bat0={b0:?}");
                let (h0m, h0r, _) = diff(&tok_row, &bat_row0);
                println!("[batch-debug] stop0 tok vs batch-row0: max={h0m:.6} rms={h0r:.6}");
            }
            println!(
                "[batch-debug] input-stack stop={stop}: max={mx:.6} rms={rms:.6} ndiff={nd} tok_top={} bat_top={} hidden max={hmx:.6} rms={hrms:.6}",
                argmax_lowest(&tok),
                argmax_lowest(&bat)
            );
        }
        eng.debug_stop_layer = usize::MAX;
        for toks in [vec![1784u32, 1784], vec![1784, 8961, 1307]] {
            for stage in 1u8..=3u8 {
                eng.debug_stage = stage;
                eng.hard_reset().unwrap();
                eng.prefill_chunked(&toks, false).unwrap();
                let tok = eng.last_logits.clone();
                eng.hard_reset().unwrap();
                let bat = eng
                    .forward_batch_impl(&toks, true)
                    .unwrap()
                    .unwrap();
                let (mx, rms, nd) = diff(&tok, &bat);
                println!(
                    "[batch-debug] {}tok stage={stage}: max={mx:.6} rms={rms:.6} ndiff={nd} tok_top={} bat_top={}",
                    toks.len(),
                    argmax_lowest(&tok),
                    argmax_lowest(&bat)
                );
            }
        }
    }

    /// Debug harness: run a single virtual layer (p=0 GDP, p=1 MLP, p=5 Attn)
    /// for two controlled activation rows in batch vs token-major order, and
    /// compare both output rows. Isolates per-layer cross-token state handling.
    #[test]
    #[ignore]
    fn dory2_gpu_layer_debug() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let mut eng = Dory2Gpu::load(&model, 1, None, 32).expect("load");
        let snap = eng
            .vk
            .create_buffer(
                4 * 1024 * 1024,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
            .expect("snap stage");
        let read = |eng: &Dory2Gpu, snap: &Buffer, off: usize, n: usize| -> Vec<f32> {
            let mut out = Vec::new();
            crate::snap_read_regions(
                &eng.vk,
                eng.cmd,
                eng.fence,
                snap,
                &eng.arena,
                &[(off as u64 * 4, n as u64 * 4)],
                &mut out,
            )
            .unwrap();
            out.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };
        let mut a = vec![0f32; HIDDEN];
        let mut b = vec![0f32; HIDDEN];
        for i in 0..HIDDEN {
            a[i] = (((i * 2654435761usize) % 2001) as f32 - 1000.0) / 701.0;
            b[i] = (((i * 40503usize + 777) % 2001) as f32 - 1000.0) / 709.0;
        }
        // Embedding-row sanity: batch rows vs single-token embed.
        eng.hard_reset().unwrap();
        eng.embed_tokens_batch(&[1784, 1784], BO_X0).unwrap();
        let er0 = read(&eng, &snap, BO_X0, HIDDEN);
        let er1 = read(&eng, &snap, BO_X0 + HIDDEN, HIDDEN);
        eng.embed_token(1784).unwrap();
        let e0 = read(&eng, &snap, EMBED, HIDDEN);
        let (em0, er_0, _) = diff(&er0, &e0);
        let (em1, er_1, _) = diff(&er1, &e0);
        println!("[layer-debug] embed: row0 max={em0:.6} rms={er_0:.6} | row1 max={em1:.6} rms={er_1:.6}");
        for p in [0usize, 1, 5, 14, 19, 42] {
            eng.hard_reset().unwrap();
            let mut ab = Vec::with_capacity(2 * HIDDEN);
            ab.extend_from_slice(&a);
            ab.extend_from_slice(&b);
            crate::upload_bytes_at(&eng.vk, &eng.arena, BO_X0 as u64 * 4, vec_to_bytes(&ab))
                .unwrap();
            eng.actq_cache.set(None);
            unsafe {
                eng.vk.reset_cmd(eng.cmd);
                eng.vk.begin_cmd(eng.cmd);
            }
            eng.run_layer_batch(p, BO_X0, BO_X1, 2).unwrap();
            unsafe {
                eng.vk.end_cmd(eng.cmd);
                eng.vk
                    .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
            }
            let ba = read(&eng, &snap, BO_X1, HIDDEN);
            let bb = read(&eng, &snap, BO_X1 + HIDDEN, HIDDEN);
            // token-major reference (one layer per token, state carries)
            eng.hard_reset().unwrap();
            let mut ta = Vec::new();
            let mut tb = Vec::new();
            for (t, (inp, dst)) in [(&a, &mut ta), (&b, &mut tb)].into_iter().enumerate() {
                eng.pos = t;
                crate::upload_bytes_at(&eng.vk, &eng.arena, H0 as u64 * 4, vec_to_bytes(inp))
                    .unwrap();
                eng.actq_cache.set(None);
                unsafe {
                    eng.vk.reset_cmd(eng.cmd);
                    eng.vk.begin_cmd(eng.cmd);
                }
                eng.run_layer(p, H0, H1).unwrap();
                unsafe {
                    eng.vk.end_cmd(eng.cmd);
                    eng.vk
                        .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
                }
                *dst = read(&eng, &snap, H1, HIDDEN);
            }
            let (m0, r0, n0) = diff(&ba, &ta);
            let (m1, r1, n1) = diff(&bb, &tb);
            println!(
                "[layer-debug] layer p={p}: row0 max={m0:.6} rms={r0:.6} nd={n0} | row1 max={m1:.6} rms={r1:.6} nd={n1}"
            );
            if p == 0 {
                // Same as stop=0 forward: both token rows are the same embed.
                let mut ab2 = Vec::with_capacity(2 * HIDDEN);
                ab2.extend_from_slice(&e0);
                ab2.extend_from_slice(&e0);
                eng.hard_reset().unwrap();
                crate::upload_bytes_at(&eng.vk, &eng.arena, BO_X0 as u64 * 4, vec_to_bytes(&ab2))
                    .unwrap();
                eng.actq_cache.set(None);
                unsafe {
                    eng.vk.reset_cmd(eng.cmd);
                    eng.vk.begin_cmd(eng.cmd);
                }
                eng.run_layer_batch(0, BO_X0, BO_X1, 2).unwrap();
                unsafe {
                    eng.vk.end_cmd(eng.cmd);
                    eng.vk
                        .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
                }
                let ba2 = read(&eng, &snap, BO_X1 + HIDDEN, HIDDEN);
                eng.hard_reset().unwrap();
                let mut tb2 = Vec::new();
                for t in 0..2usize {
                    eng.pos = t;
                    crate::upload_bytes_at(&eng.vk, &eng.arena, H0 as u64 * 4, vec_to_bytes(&e0))
                        .unwrap();
                    eng.actq_cache.set(None);
                    unsafe {
                        eng.vk.reset_cmd(eng.cmd);
                        eng.vk.begin_cmd(eng.cmd);
                    }
                    eng.run_layer(0, H0, H1).unwrap();
                    unsafe {
                        eng.vk.end_cmd(eng.cmd);
                        eng.vk
                            .submit_wait(eng.vk.compute.handle, eng.cmd, eng.fence);
                    }
                    tb2 = read(&eng, &snap, H1, HIDDEN);
                }
                let (m2, r2, n2) = diff(&ba2, &tb2);
                println!(
                    "[layer-debug] layer p=0 identical-embed row1: max={m2:.6} rms={r2:.6} nd={n2}"
                );
            }
        }
    }

    /// Long-prompt benchmark/parity: a synthetic `INF_DORY_LONG_N`-token prompt
    /// (default 512) at L=4, comparing token-by-token f32 prefill, batched f32
    /// GEMM prefill, and batched int8-dot GEMM prefill (`INF_DORY_BATCH_INT8`
    /// auto rule). Prints prefill wall time, last-token logit diff, and the
    /// first `INF_DORY_LONG_GEN` greedy ids for each path.
    #[test]
    #[ignore]
    fn dory2_gpu_longprompt() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let n: usize = env_or("INF_DORY_LONG_N", "512").parse().unwrap_or(512);
        let ngen: usize = env_or("INF_DORY_LONG_GEN", "4").parse().unwrap_or(4);
        let base = [1784u32, 8961, 1307, 44591, 28237, 1073, 51329, 19045];
        let ids: Vec<u32> = (0..n).map(|i| base[i % base.len()]).collect();
        let mut eng = Dory2Gpu::load(&model, 4, None, 1024).expect("load");
        let gen_ids = |eng: &mut Dory2Gpu| -> Vec<u32> {
            let mut out = Vec::new();
            for i in 0..ngen {
                let tok = argmax_lowest(&eng.last_logits);
                out.push(tok);
                if i + 1 < ngen {
                    eng.forward_token(tok).unwrap();
                }
            }
            out
        };
        // token-by-token f32
        eng.hard_reset().unwrap();
        eng.batch_int8 = false;
        eng.batch_int8_long = false;
        let t0 = Instant::now();
        eng.prefill_chunked(&ids, false).unwrap();
        let t_tok = t0.elapsed().as_secs_f64();
        let log_tok = eng.last_logits.clone();
        let id_tok = gen_ids(&mut eng);
        // batched f32
        eng.hard_reset().unwrap();
        eng.batch_int8 = false;
        eng.batch_int8_long = false;
        let t0 = Instant::now();
        eng.prefill_chunked(&ids, true).unwrap();
        let t_f32 = t0.elapsed().as_secs_f64();
        let log_f32 = eng.last_logits.clone();
        let id_f32 = gen_ids(&mut eng);
        let (fmx, frms, _) = diff(&log_tok, &log_f32);
        // batched int8 (auto: long prompt)
        eng.hard_reset().unwrap();
        eng.batch_int8 = false;
        eng.batch_int8_long = true;
        let t0 = Instant::now();
        eng.prefill_chunked(&ids, true).unwrap();
        let t_i8 = t0.elapsed().as_secs_f64();
        let log_i8 = eng.last_logits.clone();
        let id_i8 = gen_ids(&mut eng);
        let (imx, irms, _) = diff(&log_tok, &log_i8);
        println!(
            "[longprompt] n={n} gen={ngen}: token={t_tok:.3}s batch-f32={t_f32:.3}s batch-int8={t_i8:.3}s | f32 vs tok max={fmx:.5} rms={frms:.5} ids_eq={} | int8 vs tok max={imx:.5} rms={irms:.5} ids_eq={}",
            id_f32 == id_tok,
            id_i8 == id_tok
        );
        println!("[longprompt] ids tok={id_tok:?} f32={id_f32:?} int8={id_i8:?}");
    }

    /// Snapshot/prefix-reuse self-test: save state at pos=16, dirty the
    /// KV/GDP state with another prompt, restore, continue with an 8-token
    /// suffix, and compare with an uninterrupted 24-token prefill (f32 and
    /// int8 modes). Also checks that decode after restore is identical to
    /// decode without a restore. No oracle needed.
    #[test]
    #[ignore]
    fn dory2_gpu_snapshot() {
        let root = PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"));
        let model = env_or(
            "INF_DORY_GGUF",
            &root
                .join(r"tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf")
                .display()
                .to_string(),
        );
        let base = [1784u32, 8961, 1307, 44591, 28237, 1073, 51329, 19045];
        let a: Vec<u32> = (0..16).map(|i| base[i % base.len()]).collect();
        let c: Vec<u32> = (0..8).map(|i| base[(i + 3) % base.len()]).collect();
        let dirty: Vec<u32> = (0..16).map(|i| base[(i + 5) % base.len()]).collect();
        let mut all = a.clone();
        all.extend_from_slice(&c);
        let mut eng = Dory2Gpu::load(&model, 1, None, 64).expect("load");
        for int8 in [false, true] {
            eng.batch_int8 = int8;
            eng.batch_int8_long = false;
            eng.hard_reset().unwrap();
            eng.prefill_chunked(&all, true).unwrap();
            let full = eng.last_logits.clone();
            eng.hard_reset().unwrap();
            eng.prefill_chunked(&a, true).unwrap();
            let snap = eng.snapshot_state().unwrap();
            let snap_pos = eng.pos();
            eng.prefill_chunked(&dirty, true).unwrap();
            let pos = eng.restore_state(&snap).unwrap();
            assert_eq!(pos, snap_pos);
            eng.prefill_chunked(&c, true).unwrap();
            let got = eng.last_logits.clone();
            let (mx, rms, _) = diff(&full, &got);
            println!(
                "[snapshot] int8={int8}: snap_pos={snap_pos} bytes={} bytes ({:.2} MB) restore_pos={pos} full-vs-resumed max={mx:.6} rms={rms:.6}",
                snap.len(),
                snap.len() as f64 / (1024.0 * 1024.0)
            );
        }
        // Decode after restore must reproduce the uninterrupted decode logits.
        eng.batch_int8 = false;
        eng.batch_int8_long = false;
        eng.hard_reset().unwrap();
        eng.prefill_chunked(&a, true).unwrap();
        let snap = eng.snapshot_state().unwrap();
        let tok = 1784u32;
        let l1 = eng.forward_token(tok).unwrap();
        let l2 = eng.forward_token(tok).unwrap();
        eng.restore_state(&snap).unwrap();
        let l1r = eng.forward_token(tok).unwrap();
        let l2r = eng.forward_token(tok).unwrap();
        let (m1, r1, _) = diff(&l1, &l1r);
        let (m2, r2, _) = diff(&l2, &l2r);
        println!(
            "[snapshot] decode restore: step1 max={m1:.6} rms={r1:.6} | step2 max={m2:.6} rms={r2:.6}"
        );
        // Per-checkpoint snapshot capture + prefix reuse at pos=8/16/23.
        eng.batch_int8 = false;
        eng.batch_int8_long = false;
        eng.hard_reset().unwrap();
        let snaps = eng.prefill_with_snapshots(&all, &[8, 16, 23]).unwrap();
        let full = eng.last_logits.clone();
        println!(
            "[snapshot] prefill_with_snapshots positions={:?} sizes={:?}",
            snaps.iter().map(|(p, _)| *p).collect::<Vec<_>>(),
            snaps.iter().map(|(_, d)| d.len()).collect::<Vec<_>>()
        );
        eng.hard_reset().unwrap();
        eng.restore_state(&snaps[1].1).unwrap();
        eng.prefill_chunked(&all[16..], true).unwrap();
        let (mx, rms, _) = diff(&full, &eng.last_logits);
        println!("[snapshot] resume@16 vs full max={mx:.6} rms={rms:.6}");
    }
}
