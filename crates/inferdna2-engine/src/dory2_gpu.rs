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
const ARENA_FLOATS: usize = 115072;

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
        for t in &g.tensors {
            match t.ty {
                GgmlType::F32 => {
                    v_total = align_up(v_total, 256);
                    vmap.insert(t.name.clone(), (v_total / 4) as usize);
                    v_total += t.byte_size;
                }
                GgmlType::Q4_K | GgmlType::Q6_K => {
                    q_total = align_up(q_total, 256);
                    if t.dims.len() < 2 {
                        return Err(format!("dory2 GPU: quantized tensor {} is not 2-D", t.name));
                    }
                    qmap.insert(
                        t.name.clone(),
                        Mat {
                            off: q_total as u32,
                            ty: t.ty,
                            in_dim: t.dims[0] as u32,
                            out_dim: t.dims[1] as u32,
                        },
                    );
                    q_total += t.byte_size;
                }
                other => {
                    return Err(format!(
                        "dory2 GPU: tensor '{}' has unsupported quant {} (supported: Q4_K/Q6_K/F32; use the niruai Q4_K_M pack)",
                        t.name,
                        other.name()
                    ));
                }
            }
        }

        let vk = Vulkan::new()?;
        let weights = crate::alloc_bytes(&vk, q_total.max(4))?;
        let vecs = crate::alloc_bytes(&vk, v_total.max(4))?;
        for t in &g.tensors {
            let bytes = g
                .tensor_bytes(&t.name)
                .ok_or_else(|| format!("dory2 GPU: cannot read tensor {}", t.name))?;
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
        let gdp = DoryGdpKernels::new(&vk)?;
        let attn = DoryAttnKernels::new(&vk)?;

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
            t => return Err(format!("dory2 GPU: unsupported output.weight type {}", t.name())),
        };
        let head_set = {
            let k = match head_kind {
                0 => &kernels.gemv_q4k,
                1 => &kernels.gemv_q4k_r4,
                2 => &kernels.gemv_q6k,
                _ => &kernels.gemv_q6k_r2,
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
    /// Session prefill: feed prompt tokens token-by-token; only the last token
    /// computes lm_head + logits (intermediate logits are never observed).
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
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
        let mut got = false;
        for (i, &t) in ids.iter().enumerate() {
            got = self.forward_token_impl(t, i + 1 == ids.len())?.is_some();
        }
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
            0u32,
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
            t => return Err(format!("dory2 GPU: unsupported matmul quant {}", t.name())),
        };
        let key = (kind, qx as u32, o as u32);
        if !self.gemv_sets.contains_key(&key) {
            let k = match kind {
                0 => &self.kernels.gemv_q4k,
                1 => &self.kernels.gemv_q4k_r4,
                2 => &self.kernels.gemv_q6k,
                _ => &self.kernels.gemv_q6k_r2,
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
            _ => out_dim.div_ceil(2).max(1),
        };
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        let pc = push_u32s(&[m.off, m.in_dim, out_dim]);
        match kind {
            0 => self.kernels.gemv_q4k.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
            1 => self.kernels.gemv_q4k_r4.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
            2 => self.kernels.gemv_q6k.dispatch(&self.vk, self.cmd, set, &pc, [gx, gy, 1]),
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
        for il in 0..N_INPUT {
            let o = if x == H0 { H1 } else { H0 };
            self.run_layer(il, x, o)?;
            x = o;
        }
        self.elem(OP_COPY, HIDDEN, x, x, x, INPUT_H, 0, 0, 0.0);
        self.elem(OP_COPY, HIDDEN, x, x, x, STATE, 0, 0, 0.0);
        // recurrent loops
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
            self.rmsnorm(x, gl.output_norm, OUT_NORM, self.eps);
            if self.actq_on {
                self.actq_round(OUT_NORM, HIDDEN);
            }
            // lm_head: X=arena[QACT] (or OUT_NORM pure), O=logits_host
            let outm = gl.output;
            let total = match self.head_kind {
                0 | 2 => outm.out_dim,
                1 => outm.out_dim.div_ceil(32).max(1),
                _ => outm.out_dim.div_ceil(2).max(1),
            };
            let gx = total.min(2048).max(1);
            let gy = total.div_ceil(gx);
            let pc = push_u32s(&[outm.off, outm.in_dim, outm.out_dim]);
            match self.head_kind {
                0 => self.kernels.gemv_q4k.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
                1 => self.kernels.gemv_q4k_r4.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
                2 => self.kernels.gemv_q6k.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
                _ => self.kernels.gemv_q6k_r2.dispatch(&self.vk, self.cmd, self.head_set, &pc, [gx, gy, 1]),
            }
            self.barrier();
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
        let mut logits = Vec::new();
        for (i, &t) in prompt_ids.iter().enumerate() {
            let last = i + 1 == prompt_ids.len();
            if let Some(l) = self.forward_token_impl(t, last)? {
                logits = l;
            }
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
}
