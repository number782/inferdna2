//! Vulkan engine for `qwen35moe` (Qwen3.5-MoE / Cyber-Tiel 35B-A3B).
//!
//! Architecture: 40 main layers (+ optional MTP blk.40 via `--spec mtp`), hidden 2048, 16 Q heads /
//! 2 KV heads x 256, full attention every 4th layer (3,7,...,39), Gated DeltaNet
//! on the rest; every layer is MoE: 256 routed experts top-8, expert FFN 512
//! (IQ2_S gate/up, IQ3_XXS down) + always-on shared expert 512 (Q6_K/Q8_0)
//! gated by sigmoid(ffn_gate_inp_shexp . xn).
//!
//! Bring-up design (correctness first): the full GGUF data section is kept in
//! host RAM; resident (non-expert) weights are uploaded once to VRAM; per layer
//! the 8 selected experts are copied into a host staging buffer and uploaded to
//! a small VRAM expert slot buffer (no cross-token expert cache yet). Prompt is
//! token-by-token; no grouped prefill, no overlap, no CPU-share. Native MTP
//! (`blk.40`: Q8_0 attention/shared expert, F32 router, Q3_K experts staged
//! per draft) is available via `--spec mtp`; verification is sequential and
//! exact (no speedup yet; symmetric with dense verification rollback).

use std::collections::HashMap;
use std::collections::BTreeMap;
use std::ffi::c_void;
use std::time::Instant;

use ash::vk;

use inferdna2_gguf::{GgmlType, Gguf};
use inferdna2_kernels::FwdKernels;
use inferdna2_model::ModelConfig;
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s};

use super::{
    MatRef, NormRef, alloc_bytes, alloc_f32, barrier, dispatch_add, dispatch_gemm,
    dispatch_gemv, dispatch_rmsnorm, dispatch_silu, mk_set, restore_state_impl, row_bytes,
    snap_fence_barrier, snap_read_regions, snap_write_regions, snapshot_state_impl,
    upload_bytes, KvFormat,
};

// Host arena: the whole expert source is copied once from the mmap'd split
// GGUF into VirtualAlloc'd RAM and imported via VK_EXT_external_memory_host, so
// expert misses are direct arena->VRAM DMA copies on the GPU (no per-miss CPU
// staging memcpy). Same mechanism as `moe.rs`'s imported host arena.
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(
        lp_address: *mut c_void,
        dw_size: usize,
        fl_allocation_type: u32,
        fl_protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(lp_address: *mut c_void, dw_size: usize, dw_free_type: u32) -> i32;
}
const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_READWRITE: u32 = 0x04;

#[derive(Clone, Copy)]
struct Params {
    n_layer: usize,
    hidden: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    theta: f32,
    full_interval: usize,
    ssm_conv: usize,
    ssm_state: usize,
    ssm_groups: usize,
    ssm_rank: usize,
    ssm_head: usize,
    key_dim: usize,
    value_dim: usize,
    conv_ch: usize,
    n_experts: usize,
    n_used: usize,
    moe_ff: usize,
    shexp_ff: usize,
}

#[derive(Clone, Copy)]
struct ExpertLoc {
    gate_off: u64,
    up_off: u64,
    down_off: u64,
    gate_bytes: u64,
    up_bytes: u64,
    down_bytes: u64,
    down_ty: GgmlType,
}

#[derive(Clone)]
struct Layer {
    full: bool,
    attn_norm: NormRef,
    post_norm: NormRef,
    // full attention
    wq: MatRef,
    wk: MatRef,
    wv: MatRef,
    wo: MatRef,
    q_norm: u32,
    k_norm: u32,
    // Gated DeltaNet
    wqkv: MatRef,
    wz: MatRef,
    walpha: MatRef,
    wbeta: MatRef,
    ssm_conv: u32,
    ssm_dt: u32,
    ssm_a: u32,
    ssm_norm: u32,
    ssm_out: MatRef,
    // MoE + shared expert
    router: u32,
    shexp_gate: MatRef,
    shexp_up: MatRef,
    shexp_down: MatRef,
    shexp_gate_vec: u32,
    exps: ExpertLoc,
}

/// Maximum tokens per batched qwen35moe prompt chunk (matches GEMM tile M).
const MOE_BATCH_MAX: usize = 16;
/// Grouped routed MoE: members per expert tile (weight row reused across them).
const GRP_TILE_MAX: usize = 4;
const GRP_MAX_PAIRS: usize = MOE_BATCH_MAX * 8;
const GRP_MAX_TILES: usize = GRP_MAX_PAIRS;

struct GrpBatch {
    tile_start: u32,
    tile_count: u32,
    /// `(batch_expert_index, abs_cache_slot, expert_id)` for cache misses.
    misses: Vec<(usize, usize, u32)>,
}

struct GroupPlan {
    m: usize,
    pair_tok: Vec<u32>,
    pair_w: Vec<f32>,
    tok_pair: Vec<u32>,
    gate_meta: Vec<u32>,
    down_meta: Vec<u32>,
    batches: Vec<GrpBatch>,
}

/// Per-row MoE descriptor sets (bindings into batch residual/post-norm rows).
struct MoeRowSets {
    gu: vk::DescriptorSet,
    sg: vk::DescriptorSet,
    su: vk::DescriptorSet,
    reduce: vk::DescriptorSet,
    shexp_add: vk::DescriptorSet,
}

/// Buffers + descriptor sets for layer-major chunked prefill: batched
/// attention/GDN/router across up to 16 tokens; MoE FFN stays per token.
struct MoeBatch {
    _keep: Vec<Buffer>,
    bx: Buffer,
    bxn: Buffer,
    brouter: Buffer,
    brouter_host: Buffer,
    brouter_ptr: *mut u8,
    rows: Vec<MoeRowSets>,
    set_deq: vk::DescriptorSet,
    set_rms_b: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_qg: vk::DescriptorSet,
    set_kraw: vk::DescriptorSet,
    set_vraw: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_qkv: vk::DescriptorSet,
    set_z: vk::DescriptorSet,
    set_alpha: vk::DescriptorSet,
    set_beta: vk::DescriptorSet,
    set_ssm_out: vk::DescriptorSet,
    set_router: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_conv: vk::DescriptorSet,
    set_delta: vk::DescriptorSet,
    set_gnorm: vk::DescriptorSet,
    set_sg_b: vk::DescriptorSet,
    set_su_b: vk::DescriptorSet,
    set_silu_b: vk::DescriptorSet,
    set_sd_b: vk::DescriptorSet,
}

impl MoeBatch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vk: &Vulkan,
        kernels: &FwdKernels,
        res: &Buffer,
        kcache: &Buffer,
        vcache: &Buffer,
        conv_state: &Buffer,
        delta_state: &Buffer,
        p: &Params,
        hidden: usize,
        conv_ch: usize,
        value_dim: usize,
        expert_buf: &Buffer,
        moe_h: &Buffer,
        moe_part: &Buffer,
        sgate: &Buffer,
        sup: &Buffer,
        sgu: &Buffer,
    ) -> Result<Self, String> {
        let m = MOE_BATCH_MAX;
        let f = |n: usize| -> Result<Buffer, String> { alloc_f32(vk, (m * n) as u64, false) };
        let bx = f(hidden)?;
        let bxn = f(hidden)?;
        let bproj = f(hidden)?;
        let bqg = f(p.n_head * p.hd * 2)?;
        let bkraw = f(p.n_kv * p.hd)?;
        let bvraw = f(p.n_kv * p.hd)?;
        let bqn = f(p.n_head * p.hd)?;
        let bgate = f(p.n_head * p.hd)?;
        let battn = f(p.n_head * p.hd)?;
        let bqkv = f(conv_ch)?;
        let bz = f(value_dim)?;
        let balpha = f(p.ssm_rank)?;
        let bbeta = f(p.ssm_rank)?;
        let bconv = f(conv_ch)?;
        let bdelta = f(value_dim)?;
        let bgn = f(value_dim)?;
        let bsg = f(p.shexp_ff)?;
        let bsup = f(p.shexp_ff)?;
        let bsgu = f(p.shexp_ff)?;
        let bsout = f(hidden)?;
        let brouter = f(p.n_experts)?;
        let brouter_host = alloc_f32(vk, (m * p.n_experts) as u64, true)?;
        let brouter_ptr = unsafe { vk.map_raw(&brouter_host) };
        let set_deq = mk_set(vk, &kernels.deq_q6k, &[(res, 0), (&bx, 0)]);
        let set_rms_b = mk_set(vk, &kernels.rmsnorm, &[(&bx, 0), (res, 0), (&bxn, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&bx, 0), (&bproj, 0)]);
        let g = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_q6k, &[(res, 0), (x, 0), (o, 0)]);
        let g32 = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemm_f32, &[(res, 0), (x, 0), (o, 0)]);
        let set_qg = g(&bxn, &bqg);
        let set_kraw = g(&bxn, &bkraw);
        let set_vraw = g(&bxn, &bvraw);
        let set_o = g(&battn, &bproj);
        let set_qkv = g(&bxn, &bqkv);
        let set_z = g(&bxn, &bz);
        let set_ssm_out = g(&bgn, &bproj);
        let set_alpha = g32(&bxn, &balpha);
        let set_beta = g32(&bxn, &bbeta);
        let set_router = g32(&bxn, &brouter);
        let set_qprep = mk_set(vk, &kernels.q35_qprep, &[(res, 0), (&bqg, 0), (&bqn, 0), (&bgate, 0)]);
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(res, 0), (&bkraw, 0), (kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&bvraw, 0), (vcache, 0)]);
        let set_attn = mk_set(
            vk,
            &kernels.q35_attn,
            &[(&bqn, 0), (&bgate, 0), (kcache, 0), (vcache, 0), (&battn, 0)],
        );
        let set_conv = mk_set(vk, &kernels.q35_conv, &[(res, 0), (&bqkv, 0), (conv_state, 0), (&bconv, 0)]);
        let set_delta = mk_set(
            vk,
            &kernels.q35_delta,
            &[(res, 0), (&bconv, 0), (&balpha, 0), (&bbeta, 0), (delta_state, 0), (&bdelta, 0)],
        );
        let set_gnorm = mk_set(
            vk,
            &kernels.q35_gnorm,
            &[(&bdelta, 0), (&bz, 0), (res, 0), (&bgn, 0)],
        );
        let set_sg_b = g(&bxn, &bsg);
        let set_su_b = g(&bxn, &bsup);
        let set_silu_b = mk_set(vk, &kernels.silu_mul, &[(&bsg, 0), (&bsup, 0), (&bsgu, 0)]);
        let set_sd_b = g(&bsgu, &bsout);
        let mut rows = Vec::with_capacity(m);
        for t in 0..m {
            let off = (t * hidden * 4) as u64;
            rows.push(MoeRowSets {
                gu: mk_set(
                    vk,
                    &kernels.moe_gate_up_iq,
                    &[(expert_buf, 0), (&bxn, off), (moe_h, 0)],
                ),
                sg: mk_set(vk, &kernels.gemv_q6k, &[(res, 0), (&bxn, off), (sgate, 0)]),
                su: mk_set(vk, &kernels.gemv_q6k, &[(res, 0), (&bxn, off), (sup, 0)]),
                reduce: mk_set(
                    vk,
                    &kernels.moe_reduce_residual,
                    &[(moe_part, 0), (&bx, off)],
                ),
                shexp_add: mk_set(
                    vk,
                    &kernels.q35_shexp_add,
                    &[(res, 0), (&bxn, off), (&bsout, off), (&bx, off)],
                ),
            });
        }
        let keep = vec![
            bproj, bqg, bkraw, bvraw, bqn, bgate, battn, bqkv, bz, balpha, bbeta, bconv,
            bdelta, bgn, brouter, bsg, bsup, bsgu, bsout,
        ];
        Ok(Self {
            _keep: keep,
            bx,
            bxn,
            brouter,
            brouter_host,
            brouter_ptr,
            rows,
            set_deq,
            set_rms_b,
            set_add_proj,
            set_qg,
            set_kraw,
            set_vraw,
            set_o,
            set_qkv,
            set_z,
            set_alpha,
            set_beta,
            set_ssm_out,
            set_router,
            set_qprep,
            set_kprep,
            set_vstore,
            set_attn,
            set_conv,
            set_delta,
            set_gnorm,
            set_sg_b,
            set_su_b,
            set_silu_b,
            set_sd_b,
        })
    }
}

fn topk_softmax(logits: &[f32], k: usize) -> Result<(Vec<u32>, Vec<f32>), String> {
    if k == 0 || k > logits.len() {
        return Err(format!("topk_softmax: bad k={k} for {} logits", logits.len()));
    }
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v > max {
            max = v;
        }
    }
    let mut probs: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as u32, (v - max).exp()))
        .collect();
    let sum: f32 = probs.iter().map(|p| p.1).sum();
    for p in &mut probs {
        p.1 /= sum;
    }
    probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let top = &probs[..k];
    let norm: f32 = top.iter().map(|p| p.1).sum();
    if norm <= 0.0 {
        return Err("topk_softmax: zero probability mass".into());
    }
    Ok((
        top.iter().map(|p| p.0).collect(),
        top.iter().map(|p| p.1 / norm).collect(),
    ))
}

fn f32_from(bytes: &[u8], i: usize) -> f32 {
    f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap())
}

/// Copy a small byte range into `dst` at `dst_off` (used for the IQ tables at
/// the end of the expert cache; avoids zero-filling the multi-GiB cache).
fn upload_at(vk: &Vulkan, dst: &Buffer, dst_off: u64, data: &[u8]) -> Result<(), String> {
    let staging = vk.create_buffer(
        data.len() as u64,
        vk::BufferUsageFlags::TRANSFER_SRC,
        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
    )?;
    unsafe {
        let p = vk.map_raw(&staging);
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        vk.unmap(&staging);
    }
    let pool = vk.create_command_pool(vk.transfer.family);
    let cmd = vk.allocate_command_buffers(pool, 1)[0];
    let fence = vk.create_fence();
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    unsafe {
        vk.device.cmd_copy_buffer(
            cmd,
            staging.buffer,
            dst.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: dst_off,
                size: data.len() as u64,
            }],
        );
    }
    vk.end_cmd(cmd);
    vk.submit_wait(vk.transfer.handle, cmd, fence);
    unsafe {
        let _ = vk.device.destroy_fence(fence, None);
        let _ = vk.device.destroy_command_pool(pool, None);
    }
    vk.destroy_buffer(staging);
    Ok(())
}

/// Device-to-device copy with compute<->transfer barriers for MTP MTP buffers.
fn moe_dev_copy(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    src: &Buffer,
    src_off: u64,
    dst: &Buffer,
    dst_off: u64,
    size: u64,
) {
    if size == 0 {
        return;
    }
    unsafe {
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[mb], &[], &[],
        );
        vk.device.cmd_copy_buffer(
            cmd,
            src.buffer,
            dst.buffer,
            &[vk::BufferCopy {
                src_offset: src_off,
                dst_offset: dst_off,
                size,
            }],
        );
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            ..Default::default()
        };
        vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[mb], &[], &[],
        );
    }
}

struct MtpMoeWeights {
    eh: MatRef,
    q: MatRef,
    k: MatRef,
    v: MatRef,
    o: MatRef,
    enorm: NormRef,
    hnorm: NormRef,
    attn_norm: NormRef,
    post_norm: NormRef,
    head_norm: NormRef,
    shexp_gate: MatRef,
    shexp_up: MatRef,
    shexp_down: MatRef,
    gate_inp_f32: u32,
    gate_inp_shexp_f32: u32,
    q_norm_f32: u32,
    k_norm_f32: u32,
    exp_stride: u32,
    exp_gate_bytes: u32,
    exp_down_offset: u32,
}

/// Native MTP block for qwen35moe (`blk.40`): Q8_0 attention + shared expert,
/// F32 router/norms, Q3_K routed experts (all resident in VRAM), its own f32
/// K/V cache, target-hidden pending row and chain hidden.
struct MtpMoe {
    w: MtpMoeWeights,
    res: Buffer,
    stage_host: Buffer,
    stage_dev: Buffer,
    stage_ptr: *mut u8,
    exp_gate_off: u64,
    exp_up_off: u64,
    exp_down_off: u64,
    gate_eb: u64,
    up_eb: u64,
    down_eb: u64,
    keep: Vec<Buffer>,
    e: Buffer,
    en: Buffer,
    hn: Buffer,
    cat: Buffer,
    x: Buffer,
    xn: Buffer,
    hidden: Buffer,
    pending: Buffer,
    pending_save: Buffer,
    router_logits: Buffer,
    router_host: Buffer,
    logits: Buffer,
    logits_host: Buffer,
    router_ptr: *mut u8,
    logits_ptr: *mut u8,
    tok_embd: MatRef,
    out_w: MatRef,
    out_norm_f32: u32,
    set_zero_pending: vk::DescriptorSet,
    set_pending_norm: vk::DescriptorSet,
    set_deq_e: vk::DescriptorSet,
    set_enorm: vk::DescriptorSet,
    set_hnorm_p: vk::DescriptorSet,
    set_hnorm_c: vk::DescriptorSet,
    set_eh: vk::DescriptorSet,
    set_q: vk::DescriptorSet,
    set_k: vk::DescriptorSet,
    set_v: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_attn_norm: vk::DescriptorSet,
    set_head_norm: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_router: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_mtp_gu: vk::DescriptorSet,
    set_mtp_down: vk::DescriptorSet,
    set_mtp_reduce: vk::DescriptorSet,
    set_shexp_gate: vk::DescriptorSet,
    set_shexp_up: vk::DescriptorSet,
    set_shexp_down: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_shexp_add: vk::DescriptorSet,
    set_head: vk::DescriptorSet,
}

impl MtpMoe {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vk: &Vulkan,
        kernels: &FwdKernels,
        p: &Params,
        vocab: usize,
        max_ctx: u32,
        g: &Gguf,
        engine_res: &Buffer,
        engine_x: &Buffer,
        tok_embd: &MatRef,
        out_w: &MatRef,
        out_norm: &NormRef,
    ) -> Result<Option<Self>, String> {
        let pre = format!("blk.{}.", p.n_layer);
        let names = [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "attn_norm.weight",
            "post_attention_norm.weight",
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "nextn.eh_proj.weight",
            "nextn.enorm.weight",
            "nextn.hnorm.weight",
            "nextn.shared_head_norm.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ];
        let mut res_offs: HashMap<String, u32> = HashMap::new();
        let mut res_bytes: u64 = 0;
        for nm in names {
            let full = format!("{pre}{nm}");
            let t = g
                .tensor(&full)
                .ok_or_else(|| format!("{full}: missing (model has no MTP block at blk.{})", p.n_layer))?;
            let off = (res_bytes + 31) & !31;
            if off > u32::MAX as u64 {
                return Err("qwen35moe MTP resident weights exceed 4 GiB".into());
            }
            res_offs.insert(full, off as u32);
            res_bytes = off + t.byte_size;
        }
        for nm in [
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            let full = format!("{pre}{nm}");
            let t = g
                .tensor(&full)
                .ok_or_else(|| format!("{full}: missing (model has no MTP block at blk.{})", p.n_layer))?;
            if t.ty != GgmlType::Q3_K || t.dims.len() != 3 || t.dims[2] as usize != p.n_experts {
                return Err(format!(
                    "{full}: expected 3-D Q3_K with {} experts, got {} {:?}",
                    p.n_experts,
                    t.ty.name(),
                    t.dims
                ));
            }
        }
        let hidden = p.hidden;
        let n_head = p.n_head;
        let n_kv = p.n_kv;
        let hd = p.hd;
        let moe_ff = p.moe_ff;
        let shexp_ff = p.shexp_ff;
        let n_experts = p.n_experts;
        let n_used = p.n_used;
        let gg = |nm: &str| -> Result<MatRef, String> {
            let full = format!("{pre}{nm}");
            let t = g.tensor(&full).ok_or_else(|| format!("{full}: missing"))?;
            let off = *res_offs.get(&full).ok_or_else(|| format!("{full}: not resident"))?;
            if t.dims.len() != 2 {
                return Err(format!("{full}: expected 2-D"));
            }
            Ok(MatRef {
                off,
                ty: t.ty,
                in_dim: t.dims[0] as u32,
                out_dim: t.dims[1] as u32,
            })
        };
        let norm_of = |nm: &str| -> Result<NormRef, String> {
            let full = format!("{pre}{nm}");
            let t = g.tensor(&full).ok_or_else(|| format!("{full}: missing"))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("{full}: expected F32"));
            }
            let off = *res_offs.get(&full).ok_or_else(|| format!("{full}: not resident"))?;
            Ok(NormRef { off_f32: off / 4 })
        };
        let f32w = |nm: &str| -> Result<u32, String> {
            let full = format!("{pre}{nm}");
            let t = g.tensor(&full).ok_or_else(|| format!("{full}: missing"))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("{full}: expected F32"));
            }
            let off = *res_offs.get(&full).ok_or_else(|| format!("{full}: not resident"))?;
            Ok(off / 4)
        };
        let gt = g.tensor(&format!("{pre}ffn_gate_exps.weight")).unwrap();
        let ut = g.tensor(&format!("{pre}ffn_up_exps.weight")).unwrap();
        let dt = g.tensor(&format!("{pre}ffn_down_exps.weight")).unwrap();
        if gt.dims[0] as usize != hidden
            || gt.dims[1] as usize != moe_ff
            || ut.dims[0] as usize != hidden
            || ut.dims[1] as usize != moe_ff
            || dt.dims[0] as usize != moe_ff
            || dt.dims[1] as usize != hidden
            || gt.byte_size != ut.byte_size
            || gt.byte_size % n_experts as u64 != 0
            || dt.byte_size % n_experts as u64 != 0
        {
            return Err(format!("{pre}: MTP expert shape mismatch"));
        }
        let gate_eb = gt.byte_size / n_experts as u64;
        let up_eb = ut.byte_size / n_experts as u64;
        let down_eb = dt.byte_size / n_experts as u64;
        let exp_stride = gate_eb + up_eb + down_eb;
        if exp_stride > u32::MAX as u64 {
            return Err("qwen35moe MTP expert stride exceeds 32-bit".into());
        }
        let w = MtpMoeWeights {
            eh: gg("nextn.eh_proj.weight")?,
            q: gg("attn_q.weight")?,
            k: gg("attn_k.weight")?,
            v: gg("attn_v.weight")?,
            o: gg("attn_output.weight")?,
            enorm: norm_of("nextn.enorm.weight")?,
            hnorm: norm_of("nextn.hnorm.weight")?,
            attn_norm: norm_of("attn_norm.weight")?,
            post_norm: norm_of("post_attention_norm.weight")?,
            head_norm: norm_of("nextn.shared_head_norm.weight")?,
            shexp_gate: gg("ffn_gate_shexp.weight")?,
            shexp_up: gg("ffn_up_shexp.weight")?,
            shexp_down: gg("ffn_down_shexp.weight")?,
            gate_inp_f32: f32w("ffn_gate_inp.weight")?,
            gate_inp_shexp_f32: f32w("ffn_gate_inp_shexp.weight")?,
            q_norm_f32: 0,
            k_norm_f32: 0,
            exp_stride: exp_stride as u32,
            exp_gate_bytes: gate_eb as u32,
            exp_down_offset: (gate_eb + up_eb) as u32,
        };
        let qnw = *res_offs.get(&format!("{pre}attn_q_norm.weight")).unwrap();
        let knw = *res_offs.get(&format!("{pre}attn_k_norm.weight")).unwrap();
        let mut w = w;
        w.q_norm_f32 = qnw / 4;
        w.k_norm_f32 = knw / 4;
        if w.q.out_dim as usize != n_head * hd * 2
            || w.k.out_dim as usize != n_kv * hd
            || w.v.out_dim as usize != n_kv * hd
            || w.o.in_dim as usize != n_head * hd
            || w.o.out_dim as usize != hidden
            || w.eh.in_dim as usize != 2 * hidden
            || w.eh.out_dim as usize != hidden
            || w.shexp_gate.out_dim as usize != shexp_ff
            || w.shexp_up.out_dim as usize != shexp_ff
            || w.shexp_down.in_dim as usize != shexp_ff
            || w.shexp_down.out_dim as usize != hidden
        {
            return Err(format!("{pre}: MTP weight shape mismatch"));
        }
        // Pack resident weights.
        let mut res_vec = vec![0u8; res_bytes as usize];
        for nm in names {
            let full = format!("{pre}{nm}");
            let off = res_offs[&full] as usize;
            let bytes = g.tensor_bytes(&full).ok_or_else(|| format!("{full}: no data"))?;
            res_vec[off..off + bytes.len()].copy_from_slice(bytes);
        }
        let res = alloc_bytes(vk, res_bytes)?;
        upload_bytes(vk, &res, &res_vec)?;
        drop(res_vec);
        // MTP Q3_K experts are staged per draft (top-8: ~10.8 MiB) from the
        // host-mapped GGUF instead of keeping all 256 experts (~346 MiB) in
        // VRAM, so default ctx keeps fitting on 8 GB cards.
        let stage_bytes = n_used as u64 * exp_stride;
        let stage_host = vk.create_buffer(
            stage_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let stage_ptr = unsafe { vk.map_raw(&stage_host) };
        let stage_dev = alloc_bytes(vk, stage_bytes)?;
        // Activations / state.
        let f = |n: usize| -> Result<Buffer, String> { alloc_f32(vk, n as u64, false) };
        let e = f(hidden)?;
        let en = f(hidden)?;
        let hn = f(hidden)?;
        let cat = f(2 * hidden)?;
        let x = f(hidden)?;
        let xn = f(hidden)?;
        let hidden_b = f(hidden)?;
        let pending = f(hidden)?;
        let pending_save = f(hidden)?;
        let qg = f(n_head * hd * 2)?;
        let kraw = f(n_kv * hd)?;
        let vraw = f(n_kv * hd)?;
        let qn = f(n_head * hd)?;
        let gate = f(n_head * hd)?;
        let attn = f(n_head * hd)?;
        let proj = f(hidden)?;
        let moe_h = f(p.n_used * moe_ff)?;
        let moe_part = f(p.n_used * hidden)?;
        let sgate = f(shexp_ff)?;
        let sup = f(shexp_ff)?;
        let sgu = f(shexp_ff)?;
        let shared_out = f(hidden)?;
        let router_logits = f(n_experts)?;
        let router_host = alloc_f32(vk, n_experts as u64, true)?;
        let router_ptr = unsafe { vk.map_raw(&router_host) };
        let logits = f(vocab)?;
        let logits_host = alloc_f32(vk, vocab as u64, true)?;
        let logits_ptr = unsafe { vk.map_raw(&logits_host) };
        let kv_elems = max_ctx.max(1) as usize * n_kv * hd;
        let kcache = f(kv_elems)?;
        let vcache = f(kv_elems)?;
        let gset = |src: &Buffer, dst: &Buffer| {
            mk_set(vk, &kernels.gemv_q6k, &[(&res, 0), (src, 0), (dst, 0)])
        };
        let f32set = |src: &Buffer, dst: &Buffer| {
            mk_set(vk, &kernels.gemv_f32, &[(&res, 0), (src, 0), (dst, 0)])
        };
        let set_zero_pending = mk_set(vk, &kernels.zero_f32, &[(&pending, 0)]);
        let set_pending_norm =
            mk_set(vk, &kernels.rmsnorm, &[(engine_x, 0), (engine_res, 0), (&pending, 0)]);
        let set_deq_e = mk_set(vk, &kernels.deq_q6k, &[(engine_res, 0), (&e, 0)]);
        let set_enorm = mk_set(vk, &kernels.rmsnorm, &[(&e, 0), (&res, 0), (&en, 0)]);
        let set_hnorm_p = mk_set(vk, &kernels.rmsnorm, &[(&pending, 0), (&res, 0), (&hn, 0)]);
        let set_hnorm_c = mk_set(vk, &kernels.rmsnorm, &[(&hidden_b, 0), (&res, 0), (&hn, 0)]);
        let set_eh = gset(&cat, &x);
        let set_q = gset(&xn, &qg);
        let set_k = gset(&xn, &kraw);
        let set_v = gset(&xn, &vraw);
        let set_o = gset(&attn, &proj);
        let set_attn_norm = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&res, 0), (&xn, 0)]);
        let set_head_norm = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&res, 0), (&hidden_b, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x, 0), (&proj, 0)]);
        let set_router = f32set(&xn, &router_logits);
        let set_qprep = mk_set(vk, &kernels.q35_qprep, &[(&res, 0), (&qg, 0), (&qn, 0), (&gate, 0)]);
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(&res, 0), (&kraw, 0), (&kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&vraw, 0), (&vcache, 0)]);
        let set_attn = mk_set(
            vk,
            &kernels.q35_attn,
            &[(&qn, 0), (&gate, 0), (&kcache, 0), (&vcache, 0), (&attn, 0)],
        );
        let set_mtp_gu = mk_set(
            vk,
            &kernels.moe_gate_up_q3k,
            &[(&stage_dev, 0), (&xn, 0), (&moe_h, 0)],
        );
        let set_mtp_down = mk_set(
            vk,
            &kernels.moe_down_q3k,
            &[(&stage_dev, 0), (&moe_h, 0), (&moe_part, 0)],
        );
        let set_mtp_reduce =
            mk_set(vk, &kernels.moe_reduce_residual, &[(&moe_part, 0), (&x, 0)]);
        let set_shexp_gate = gset(&xn, &sgate);
        let set_shexp_up = gset(&xn, &sup);
        let set_shexp_down = gset(&sgu, &shared_out);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&sgate, 0), (&sup, 0), (&sgu, 0)]);
        let set_shexp_add = mk_set(
            vk,
            &kernels.q35_shexp_add,
            &[(&res, 0), (&xn, 0), (&shared_out, 0), (&x, 0)],
        );
        let set_head = mk_set(vk, &kernels.gemv_q6k, &[(engine_res, 0), (&hidden_b, 0), (&logits, 0)]);
        let keep = vec![
            qg, kraw, vraw, qn, gate, attn, proj, moe_h, moe_part, sgate, sup, sgu, shared_out,
            kcache, vcache,
        ];
        Ok(Some(Self {
            w,
            res,
            stage_host,
            stage_dev,
            stage_ptr,
            exp_gate_off: gt.offset,
            exp_up_off: ut.offset,
            exp_down_off: dt.offset,
            gate_eb,
            up_eb,
            down_eb,
            keep,
            e,
            en,
            hn,
            cat,
            x,
            xn,
            hidden: hidden_b,
            pending,
            pending_save,
            router_logits,
            router_host,
            logits,
            logits_host,
            router_ptr,
            logits_ptr,
            tok_embd: *tok_embd,
            out_w: *out_w,
            out_norm_f32: out_norm.off_f32,
            set_zero_pending,
            set_pending_norm,
            set_deq_e,
            set_enorm,
            set_hnorm_p,
            set_hnorm_c,
            set_eh,
            set_q,
            set_k,
            set_v,
            set_o,
            set_attn_norm,
            set_head_norm,
            set_add_proj,
            set_router,
            set_qprep,
            set_kprep,
            set_vstore,
            set_attn,
            set_mtp_gu,
            set_mtp_down,
            set_mtp_reduce,
            set_shexp_gate,
            set_shexp_up,
            set_shexp_down,
            set_silu,
            set_shexp_add,
            set_head,
        }))
    }
}

struct MoeVerify {
    base: u32,
    drafts: Vec<u32>,
    snap: Vec<u8>,
}

pub struct Qwen35MoeEngine {
    vk: &'static Vulkan,
    cfg: ModelConfig,
    p: Params,
    kernels: FwdKernels,
    layers: Vec<Layer>,
    max_ctx: u32,
    pos: u32,
    g: Gguf,
    res: Buffer,
    tok_embd: MatRef,
    out_w: MatRef,
    out_norm: NormRef,
    // activations
    x: Buffer,
    xn: Buffer,
    qg: Buffer,
    kraw: Buffer,
    vraw: Buffer,
    qn: Buffer,
    gate: Buffer,
    attn_out: Buffer,
    proj: Buffer,
    qkv: Buffer,
    z: Buffer,
    alpha: Buffer,
    beta: Buffer,
    conv_y: Buffer,
    delta_out: Buffer,
    gn: Buffer,
    moe_h: Buffer,
    moe_part: Buffer,
    sgate: Buffer,
    sup: Buffer,
    sgu: Buffer,
    shared_out: Buffer,
    router_logits: Buffer,
    router_host: Buffer,
    router_ptr: *mut u8,
    dbg_host: Buffer,
    dbg_ptr: *mut u8,
    logits: Buffer,
    logits_host: Buffer,
    logits_ptr: *mut u8,
    batch: MoeBatch,
    // Grouped routed MoE (arena path): pair buffers + host-visible tile meta.
    grp_act: Buffer,
    grp_down: Buffer,
    grp_tm: Buffer,
    grp_tm_down: Buffer,
    grp_pt: Buffer,
    grp_pw: Buffer,
    grp_tp: Buffer,
    grp_tm_ptr: *mut u32,
    grp_tm_down_ptr: *mut u32,
    grp_pt_ptr: *mut u32,
    grp_pw_ptr: *mut f32,
    grp_tp_ptr: *mut u32,
    group_enabled: bool,
    set_ggu: vk::DescriptorSet,
    set_gdn: vk::DescriptorSet,
    set_gred: vk::DescriptorSet,
    // expert cache (per-layer LRU slots) + imported host arena (direct DMA source)
    expert_buf: Buffer,
    arena_bufs: Vec<Buffer>,
    arena_ptrs: Vec<*mut u8>,
    /// Per-layer [gate, up, down] arena buffer indices.
    arena_idx: Vec<[usize; 3]>,
    /// `INF_Q35MOE_ARENA=0` restores the mmap -> host staging -> VRAM copy path.
    use_arena: bool,
    staging: Option<Buffer>,
    staging2: Option<Buffer>,
    /// Per-layer expert slot stride (16-byte aligned gate+up+down span).
    layer_stride: Vec<u64>,
    /// Per-layer byte base of slot 0 within `expert_buf`.
    layer_base: Vec<u64>,
    cache_cap: usize,
    tab_word: u32,
    slot_expert: Vec<Vec<u32>>,
    slot_tick: Vec<Vec<u64>>,
    tick: u64,
    hits: u64,
    misses: u64,
    // state
    kcache: Buffer,
    vcache: Buffer,
    conv_state: Buffer,
    delta_state: Buffer,
    conv_state_stride: u32,
    delta_state_stride: u32,
    // descriptor sets
    set_rms: vk::DescriptorSet,
    set_deq: vk::DescriptorSet,
    set_qg: vk::DescriptorSet,
    set_kraw: vk::DescriptorSet,
    set_vraw: vk::DescriptorSet,
    set_qkv: vk::DescriptorSet,
    set_z: vk::DescriptorSet,
    set_alpha: vk::DescriptorSet,
    set_beta: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_ssm_out: vk::DescriptorSet,
    set_router: vk::DescriptorSet,
    set_shexp_gate: vk::DescriptorSet,
    set_shexp_up: vk::DescriptorSet,
    set_shexp_down: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_lm: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_moe_gu: vk::DescriptorSet,
    set_moe_down: vk::DescriptorSet,
    set_moe_reduce: vk::DescriptorSet,
    set_shexp_add: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_conv: vk::DescriptorSet,
    set_delta: vk::DescriptorSet,
    set_gnorm: vk::DescriptorSet,
    set_zero_conv: vk::DescriptorSet,
    set_zero_delta: vk::DescriptorSet,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap_buf: Buffer,
    mtp: Option<MtpMoe>,
    mtp_active: bool,
    verify: Option<MoeVerify>,
}

impl Qwen35MoeEngine {
    pub fn new(vk: &'static Vulkan, g: Gguf, max_ctx: u32) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(&g)?;
        if cfg.arch != "qwen35moe" {
            return Err(format!("Qwen35MoeEngine handles arch qwen35moe only (got {})", cfg.arch));
        }
        let ku = |k: &str| -> Result<usize, String> {
            g.get_u32(&format!("qwen35moe.{k}"))
                .map(|x| x as usize)
                .ok_or_else(|| format!("missing qwen35moe.{k}"))
        };
        let hidden = cfg.hidden as usize;
        let n_head = cfg.n_heads as usize;
        let n_kv = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let full_interval = ku("full_attention_interval")?;
        let ssm_conv = ku("ssm.conv_kernel")?;
        let ssm_state = ku("ssm.state_size")?;
        let ssm_groups = ku("ssm.group_count")?;
        let ssm_rank = ku("ssm.time_step_rank")?;
        let ssm_inner = ku("ssm.inner_size")?;
        let ssm_head = ssm_inner / ssm_rank;
        let key_dim = ssm_groups * ssm_state;
        let value_dim = ssm_rank * ssm_head;
        let conv_ch = key_dim * 2 + value_dim;
        let n_experts = cfg.n_experts as usize;
        let n_used = cfg.n_experts_used as usize;
        let moe_ff = cfg.moe_ffn as usize;
        let shexp_ff = cfg.n_ff_shexp as usize;
        let n_layer = cfg.n_layers as usize;
        if hd != 256 || ssm_state != 128 || ssm_head != 128 {
            return Err(format!(
                "qwen35moe: unsupported dims hd={hd} ssm_state={ssm_state} ssm_head={ssm_head} (need 256/128/128)"
            ));
        }
        if n_used == 0 || n_used > 8 {
            return Err(format!("qwen35moe: n_experts_used {n_used} outside 1..=8"));
        }
        if full_interval == 0 || n_layer == 0 {
            return Err("qwen35moe: bad layer count / full_attention_interval".into());
        }
        let p = Params {
            n_layer, hidden, n_head, n_kv, hd,
            eps: cfg.rms_eps, theta: cfg.rope_theta, full_interval,
            ssm_conv, ssm_state, ssm_groups, ssm_rank, ssm_head,
            key_dim, value_dim, conv_ch, n_experts, n_used, moe_ff, shexp_ff,
        };

        // Copy the whole data section into host RAM (expert source) and build a
        // resident (non-expert) buffer in VRAM.
        let t0 = Instant::now();
        let data_len = g.tensor_data_section().len();
        let mut res_offs: HashMap<String, u32> = HashMap::new();
        let mut res_bytes: u64 = 0;
        for t in &g.tensors {
            if t.name.ends_with("_exps.weight") {
                continue;
            }
            let off = (res_bytes + 31) & !31;
            if off > u32::MAX as u64 {
                return Err("qwen35moe resident weights exceed 4 GiB".into());
            }
            res_offs.insert(t.name.clone(), off as u32);
            res_bytes = off + t.byte_size;
        }
        let res_bytes = (res_bytes + 31) & !31;
        let mut res_vec = vec![0u8; res_bytes as usize];
        for t in &g.tensors {
            if let Some(&off) = res_offs.get(&t.name) {
                let bytes = g.tensor_bytes(&t.name).ok_or_else(|| format!("no data {}", t.name))?;
                res_vec[off as usize..off as usize + bytes.len()].copy_from_slice(bytes);
            }
        }
        let res = alloc_bytes(vk, res_bytes)?;
        upload_bytes(vk, &res, &res_vec)?;
        drop(res_vec);
        eprintln!(
            "[qwen35moe] resident {:.1} MiB in VRAM; mmap data {:.1} GiB in {:.1}s",
            res_bytes as f64 / 1048576.0,
            data_len as f64 / 1073741824.0,
            t0.elapsed().as_secs_f64()
        );

        let mat_res = |name: &str| -> Result<MatRef, String> {
            let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
            let off = *res_offs.get(name).ok_or_else(|| format!("'{name}' not resident"))?;
            if t.dims.len() != 2 {
                return Err(format!("tensor '{name}': expected 2-D"));
            }
            Ok(MatRef {
                off,
                ty: t.ty,
                in_dim: t.dims[0] as u32,
                out_dim: t.dims[1] as u32,
            })
        };
        let norm_res = |name: &str| -> Result<NormRef, String> {
            let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("tensor '{name}': expected F32"));
            }
            let off = *res_offs.get(name).ok_or_else(|| format!("'{name}' not resident"))?;
            Ok(NormRef { off_f32: off / 4 })
        };
        let f32_res = |name: &str| -> Result<u32, String> {
            let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("tensor '{name}': expected F32"));
            }
            let off = *res_offs.get(name).ok_or_else(|| format!("'{name}' not resident"))?;
            Ok(off / 4)
        };

        // Expert tensor locations (3-D [in, out, experts]; each expert slab is
        // contiguous).
        let exps_of = |layer: usize| -> Result<ExpertLoc, String> {
            let pre = format!("blk.{layer}.");
            let gt = g.tensor(&format!("{pre}ffn_gate_exps.weight")).ok_or_else(|| format!("{pre}ffn_gate_exps missing"))?;
            let ut = g.tensor(&format!("{pre}ffn_up_exps.weight")).ok_or_else(|| format!("{pre}ffn_up_exps missing"))?;
            let dt = g.tensor(&format!("{pre}ffn_down_exps.weight")).ok_or_else(|| format!("{pre}ffn_down_exps missing"))?;
            for (nm, t) in [("gate", gt), ("up", ut), ("down", dt)] {
                if t.dims.len() != 3 || t.dims[2] as usize != n_experts {
                    return Err(format!("{pre}{nm}_exps: expected 3-D with {n_experts} experts, got {:?}", t.dims));
                }
                if t.byte_size % n_experts as u64 != 0 {
                    return Err(format!("{pre}{nm}_exps: byte size not divisible by experts"));
                }
            }
            if gt.ty != GgmlType::IQ2_S
                || ut.ty != GgmlType::IQ2_S
                || !matches!(dt.ty, GgmlType::IQ3_XXS | GgmlType::IQ4_XS)
            {
                return Err(format!(
                    "{pre}: expert types gate/up/down {}/{}/{} unsupported (need IQ2_S/IQ2_S/IQ3_XXS)",
                    gt.ty.name(), ut.ty.name(), dt.ty.name()
                ));
            }
            if gt.byte_size != ut.byte_size || gt.dims[0] as usize != hidden || gt.dims[1] as usize != moe_ff {
                return Err(format!("{pre}: expert gate/up shape mismatch"));
            }
            if dt.dims[0] as usize != moe_ff || dt.dims[1] as usize != hidden {
                return Err(format!("{pre}: expert down shape mismatch"));
            }
            Ok(ExpertLoc {
                gate_off: gt.offset,
                up_off: ut.offset,
                down_off: dt.offset,
                gate_bytes: gt.byte_size / n_experts as u64,
                up_bytes: ut.byte_size / n_experts as u64,
                down_bytes: dt.byte_size / n_experts as u64,
                down_ty: dt.ty,
            })
        };
        // Per-expert slot size = gate + up + down, 16-aligned, **per layer**:
        // most layers use IQ3_XXS down (~1.02 MiB/slot) while IQ4_XS down
        // layers are ~1.17 MiB; a per-layer layout avoids wasting the largest
        // stride on every layer and fits ~14% more LRU slots in the same VRAM.
        let mut layer_stride: Vec<u64> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let e = exps_of(l)?;
            if (e.gate_bytes % 4 != 0) || (e.up_bytes % 4 != 0) || (e.down_bytes % 4 != 0) {
                return Err(format!("blk.{l}: expert byte size not 4-aligned"));
            }
            let s = e.gate_bytes + e.up_bytes + e.down_bytes;
            let st = (s + 15) & !15;
            if st == 0 || st > 0x3fff_ffff {
                return Err("expert slot too large".into());
            }
            layer_stride.push(st);
        }
        let per_slot_total: u64 = layer_stride.iter().sum();
        let layout_for = |cap: usize| -> (u64, Vec<u64>) {
            let mut base = Vec::with_capacity(n_layer);
            let mut off = 0u64;
            for &st in &layer_stride {
                base.push(off);
                off += st * cap as u64;
            }
            (off, base)
        };
        // Fallback / A-B staging path: mmap -> HOST_CACHED staging -> VRAM.
        let staging_bytes = n_used as u64 * layer_stride.iter().copied().max().unwrap_or(0);
        let make_staging = || -> Result<Buffer, String> {
            let cached = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED;
            vk.create_buffer(
                staging_bytes,
                vk::BufferUsageFlags::TRANSFER_SRC,
                cached,
            )
            .or_else(|_| {
                vk.create_buffer(
                    staging_bytes,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT,
                )
            })
        };
        let staging = Some(make_staging()?);
        let staging2 = Some(make_staging()?);
        // Per-layer LRU expert cache: cap experts/layer within the target MiB.
        // Default 4096 MiB (~87 experts/layer for this model); 0 still keeps the
    // minimum 8 slots/layer. If allocation fails the cache is reduced in
    // 256 MiB steps down to the minimum (so a busy GPU never fails model load,
    // and a slightly-too-large request lands near the largest fitting size
    // instead of dropping by half).
    let mut cache_mb: u64 = std::env::var("INF_Q35MOE_CACHE_MB")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(4096);
    let requested_mb = cache_mb;
        let cap_for = |mb: u64| -> usize {
            ((mb * 1048576) / per_slot_total).clamp(n_used as u64, 256) as usize
        };
        let mut cache_cap = cap_for(cache_mb);
        let (mut cache_bytes, mut layer_base) = layout_for(cache_cap);
        let tab_words = inferdna2_gguf::iq_tables::table_words();
        let table_bytes = (tab_words.len() * 4) as u64;
        while cache_bytes + table_bytes > u32::MAX as u64 && cache_cap > n_used {
            cache_mb = cache_mb.saturating_sub(256);
            cache_cap = cap_for(cache_mb);
            let (b, base) = layout_for(cache_cap);
            cache_bytes = b;
            layer_base = base;
        }
    if cache_bytes + table_bytes > u32::MAX as u64 {
        return Err("expert cache exceeds 4 GiB 32-bit offsets; lower INF_Q35MOE_CACHE_MB".into());
    }
    if cache_mb != requested_mb {
        eprintln!(
            "[qwen35moe] cache request {requested_mb} MiB exceeds the 4 GiB offset cap; reducing in 256 MiB steps to {cache_mb} MiB"
        );
    }
        let mut tab_word = (cache_bytes / 4) as u32;
        let mut expert_total = cache_bytes + table_bytes;

        // Build layer refs.
        let tok_embd = mat_res("token_embd.weight")?;
        let out_norm = norm_res("output_norm.weight")?;
        let out_w = mat_res("output.weight")?;
        if tok_embd.in_dim as usize != hidden
            || tok_embd.out_dim as usize != cfg.vocab as usize
            || out_w.in_dim as usize != hidden
            || out_w.out_dim as usize != cfg.vocab as usize
        {
            return Err("qwen35moe: token_embd/output shape mismatch".into());
        }
        let dummy = tok_embd;
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let full = (l + 1) % full_interval == 0;
            let pre = format!("blk.{l}.");
            let mut lw = Layer {
                full,
                attn_norm: norm_res(&format!("{pre}attn_norm.weight"))?,
                post_norm: norm_res(&format!("{pre}post_attention_norm.weight"))?,
                wq: dummy, wk: dummy, wv: dummy, wo: dummy,
                q_norm: 0, k_norm: 0,
                wqkv: dummy, wz: dummy, walpha: dummy, wbeta: dummy,
                ssm_conv: 0, ssm_dt: 0, ssm_a: 0, ssm_norm: 0, ssm_out: dummy,
                router: f32_res(&format!("{pre}ffn_gate_inp.weight"))?,
                shexp_gate: mat_res(&format!("{pre}ffn_gate_shexp.weight"))?,
                shexp_up: mat_res(&format!("{pre}ffn_up_shexp.weight"))?,
                shexp_down: mat_res(&format!("{pre}ffn_down_shexp.weight"))?,
                shexp_gate_vec: f32_res(&format!("{pre}ffn_gate_inp_shexp.weight"))?,
                exps: exps_of(l)?,
            };
            if lw.shexp_gate.in_dim as usize != hidden
                || lw.shexp_gate.out_dim as usize != shexp_ff
                || lw.shexp_up.in_dim as usize != hidden
                || lw.shexp_up.out_dim as usize != shexp_ff
                || lw.shexp_down.in_dim as usize != shexp_ff
                || lw.shexp_down.out_dim as usize != hidden
            {
                return Err(format!("blk.{l}: shared expert shape mismatch"));
            }
            if full {
                lw.wq = mat_res(&format!("{pre}attn_q.weight"))?;
                lw.wk = mat_res(&format!("{pre}attn_k.weight"))?;
                lw.wv = mat_res(&format!("{pre}attn_v.weight"))?;
                lw.wo = mat_res(&format!("{pre}attn_output.weight"))?;
                lw.q_norm = f32_res(&format!("{pre}attn_q_norm.weight"))?;
                lw.k_norm = f32_res(&format!("{pre}attn_k_norm.weight"))?;
                if lw.wq.out_dim as usize != n_head * hd * 2
                    || lw.wk.out_dim as usize != n_kv * hd
                    || lw.wv.out_dim as usize != n_kv * hd
                    || lw.wo.out_dim as usize != hidden
                {
                    return Err(format!("blk.{l}: full-attention shape mismatch"));
                }
            } else {
                lw.wqkv = mat_res(&format!("{pre}attn_qkv.weight"))?;
                lw.wz = mat_res(&format!("{pre}attn_gate.weight"))?;
                lw.walpha = mat_res(&format!("{pre}ssm_alpha.weight"))?;
                lw.wbeta = mat_res(&format!("{pre}ssm_beta.weight"))?;
                lw.ssm_conv = f32_res(&format!("{pre}ssm_conv1d.weight"))?;
                lw.ssm_dt = f32_res(&format!("{pre}ssm_dt.bias"))?;
                lw.ssm_a = f32_res(&format!("{pre}ssm_a"))?;
                lw.ssm_norm = f32_res(&format!("{pre}ssm_norm.weight"))?;
                lw.ssm_out = mat_res(&format!("{pre}ssm_out.weight"))?;
                if lw.wqkv.out_dim as usize != conv_ch
                    || lw.wz.out_dim as usize != value_dim
                    || lw.walpha.out_dim as usize != ssm_rank
                    || lw.wbeta.out_dim as usize != ssm_rank
                    || lw.ssm_out.out_dim as usize != hidden
                {
                    return Err(format!("blk.{l}: Gated DeltaNet shape mismatch"));
                }
            }
            layers.push(lw);
        }

        // Allocations.
        let n_slots = n_layer.div_ceil(full_interval) as u32;
        let kv_elems = n_slots as u64 * max_ctx.max(1) as u64 * n_kv as u64 * hd as u64;
        let kcache = alloc_f32(vk, kv_elems, false)?;
        let vcache = alloc_f32(vk, kv_elems, false)?;
        let conv_state_stride = (conv_ch * (ssm_conv - 1)) as u32;
        let delta_state_stride = (ssm_rank * ssm_state * ssm_state) as u32;
        let conv_state = alloc_f32(vk, n_layer as u64 * conv_state_stride as u64, false)?;
        let delta_state = alloc_f32(vk, n_layer as u64 * delta_state_stride as u64, false)?;

        let f = |n: usize| alloc_f32(vk, n as u64, false);
        let x = f(hidden)?;
        let xn = f(hidden)?;
        let qg = f(n_head * hd * 2)?;
        let kraw = f(n_kv * hd)?;
        let vraw = f(n_kv * hd)?;
        let qn = f(n_head * hd)?;
        let gate = f(n_head * hd)?;
        let attn_out = f(n_head * hd)?;
        let proj = f(hidden)?;
        let qkv = f(conv_ch)?;
        let z = f(value_dim)?;
        let alpha = f(ssm_rank)?;
        let beta = f(ssm_rank)?;
        let conv_y = f(conv_ch)?;
        let delta_out = f(value_dim)?;
        let gn = f(value_dim)?;
        let moe_h = f(n_used * moe_ff)?;
        let moe_part = f(n_used * hidden)?;
        let sgate = f(shexp_ff)?;
        let sup = f(shexp_ff)?;
        let sgu = f(shexp_ff)?;
        let shared_out = f(hidden)?;
        let router_logits = f(n_experts)?;
        let router_host = alloc_f32(vk, n_experts as u64, true)?;
        let router_ptr = unsafe { vk.map_raw(&router_host) };
        let dbg_host = alloc_f32(vk, 8192, true)?;
        let dbg_ptr = unsafe { vk.map_raw(&dbg_host) };
        let logits = f(cfg.vocab as usize)?;
        let logits_host = alloc_f32(vk, cfg.vocab as u64, true)?;
        let logits_ptr = unsafe { vk.map_raw(&logits_host) };
        let conv_elems = n_layer as u32 * conv_state_stride;
        let delta_elems = n_layer as u32 * delta_state_stride;
        let snap_cap = (conv_elems as u64 * 4)
            .max(delta_elems as u64 * 4)
            .max(max_ctx as u64 * n_kv as u64 * hd as u64 * 4)
            .max(64);
        // Snapshot staging buffer: prefer host-CACHED coherent memory so reading
        // the ~70 MiB state into a host Vec is fast (write-combined host-visible
        // memory makes the map+memcpy ~400 ms); fall back to plain coherent.
        let snap_usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let snap_buf = match vk.create_buffer(
            snap_cap,
            snap_usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Ok(b) => b,
            Err(_) => vk.create_buffer(
                snap_cap,
                snap_usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?,
        };
        // Size the expert cache against the device-local budget *now* (after
        // resident/KV/state/snapshot allocations): leave 1 GiB headroom for the
        // desktop and for small host-visible allocations made after the cache
        // (IQ table upload, MoeBatch, optional arena import). Without this a
        // 98-slot cache can consume the last few hundred MiB on a busy desktop
        // and a later 11 KiB table-upload staging buffer fails.
        if let Some((bud, usg)) = vk.device_memory_budget() {
            let reserve_mb: u64 = std::env::var("INF_Q35MOE_HEADROOM_MB")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024);
            let safe = bud.saturating_sub(usg).saturating_sub(reserve_mb * 1048576);
            let cap_budget = ((safe / per_slot_total) as usize).clamp(n_used as usize, 256);
            if cap_budget < cache_cap {
                eprintln!(
                    "[qwen35moe] cache cap {} -> {} slots (budget free {:.2} GiB, leave {} MiB headroom)",
                    cache_cap,
                    cap_budget,
                    bud.saturating_sub(usg) as f64 / 1073741824.0,
                    reserve_mb
                );
                cache_cap = cap_budget;
                cache_mb = (cache_cap as u64 * per_slot_total) / 1048576;
                let (b, base) = layout_for(cache_cap);
                cache_bytes = b;
                layer_base = base;
                tab_word = (cache_bytes / 4) as u32;
                expert_total = cache_bytes + table_bytes;
            }
        }
        let expert_buf = loop {
            match alloc_bytes(vk, expert_total) {
                Ok(b) => break b,
                Err(e) => {
                    if cache_cap <= n_used {
                        return Err(format!("expert cache allocation failed: {e}"));
                    }
                    cache_mb = cache_mb.saturating_sub(256);
                    if cache_mb == 0 {
                        cache_mb = 1;
                    }
                    cache_cap = cap_for(cache_mb);
                    let (b, base) = layout_for(cache_cap);
                    cache_bytes = b;
                    layer_base = base;
                    tab_word = (cache_bytes / 4) as u32;
                    expert_total = cache_bytes + table_bytes;
                    eprintln!(
                        "[qwen35moe] expert cache allocation failed ({e}); retrying with {} slots/layer ({:.1} MiB)",
                        cache_cap, cache_bytes as f64 / 1048576.0
                    );
                }
            }
        };
        // Load the expert tensors (gate/up/down for every layer) into
        // VirtualAlloc'd RAM imported as Vulkan host buffers, AFTER the VRAM
        // expert cache has been allocated (the import needs memory-budget
        // headroom; cache-first keeps the round-66 cache size and only enables
        // arena DMA when it fits). Misses become direct arena -> VRAM slot DMA
        // copies (no CPU staging memcpy). `INF_Q35MOE_ARENA=0` forces the
        // staging path; if host import is unavailable we fall back to staging.
        let mut use_arena = std::env::var("INF_Q35MOE_ARENA")
            .map(|v| v != "0")
            .unwrap_or(true);
        let t_arena = Instant::now();
        let mut arena_bufs: Vec<Buffer> = Vec::with_capacity(n_layer * 3);
        let mut arena_ptrs: Vec<*mut u8> = Vec::with_capacity(n_layer * 3);
        let mut arena_idx: Vec<[usize; 3]> = vec![[usize::MAX; 3]; n_layer];
        let mut arena_bytes: u64 = 0;
        let mut arena_imported = 0usize;
        if use_arena {
            'arena: for l in 0..n_layer {
                let pre = format!("blk.{l}.");
                for (role, suffix) in [
                    (0usize, "ffn_gate_exps.weight"),
                    (1usize, "ffn_up_exps.weight"),
                    (2usize, "ffn_down_exps.weight"),
                ] {
                    let name = format!("{pre}{suffix}");
                    let t = g.tensor(&name).ok_or_else(|| format!("missing tensor '{name}'"))?;
                    let sz = t.byte_size;
                    let data = g.tensor_bytes(&name).ok_or_else(|| format!("no data for '{name}'"))?;
                    let host = unsafe {
                        VirtualAlloc(
                            std::ptr::null_mut(),
                            sz as usize,
                            MEM_COMMIT | MEM_RESERVE,
                            PAGE_READWRITE,
                        )
                    } as *mut u8;
                    if host.is_null() {
                        eprintln!("[qwen35moe] VirtualAlloc failed for '{name}'; using staging path");
                        use_arena = false;
                        break 'arena;
                    }
                    unsafe {
                        std::ptr::copy_nonoverlapping(data.as_ptr(), host, sz as usize);
                    }
                    match vk.import_host_buffer(host as *mut c_void, sz, vk::BufferUsageFlags::TRANSFER_SRC) {
                        Ok(b) => {
                            arena_imported += 1;
                            arena_ptrs.push(host);
                            arena_idx[l][role] = arena_bufs.len();
                            arena_bufs.push(b);
                            arena_bytes += sz;
                        }
                        Err(e) => {
                            eprintln!(
                                "[qwen35moe] host import unavailable for '{name}' ({e}); using staging path"
                            );
                            unsafe {
                                VirtualFree(host as *mut c_void, 0, MEM_RELEASE);
                            }
                            use_arena = false;
                            break 'arena;
                        }
                    }
                }
            }
            if !use_arena {
                arena_bufs.clear();
                for p in arena_ptrs.drain(..) {
                    unsafe {
                        VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
                    }
                }
                arena_idx = vec![[usize::MAX; 3]; n_layer];
            } else {
                eprintln!(
                    "[qwen35moe] expert arena {:.2} GiB in imported host RAM in {:.1}s ({} buffers, {} imported)",
                    arena_bytes as f64 / 1073741824.0,
                    t_arena.elapsed().as_secs_f64(),
                    arena_bufs.len(),
                    arena_imported
                );
            }
        }
        // Only the IQ tables need initializing; cache slots are filled on misses.
        let mut tab_init = vec![0u8; table_bytes as usize];
        for (i, w) in tab_words.iter().enumerate() {
            tab_init[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        upload_at(vk, &expert_buf, cache_bytes, &tab_init)?;
        drop(tab_init);
        eprintln!(
            "[qwen35moe] expert cache: {} slots/layer x {} layers = {:.1} MiB (per-slot total {:.2} MiB; INF_Q35MOE_CACHE_MB={}, LRU)",
            cache_cap, n_layer, cache_bytes as f64 / 1048576.0,
            per_slot_total as f64 / 1048576.0, cache_mb
        );
        let max_gb = layers.iter().map(|l| l.exps.gate_bytes).max().unwrap_or(0);
        let max_ub = layers.iter().map(|l| l.exps.up_bytes).max().unwrap_or(0);
        let max_db = layers.iter().map(|l| l.exps.down_bytes).max().unwrap_or(0);
        eprintln!(
            "[qwen35moe] {} layers ({}+{} full/linear), hidden {}, {}/{} heads x{}, full every {}, experts {}/{} FFN {} (gate/up IQ2_S {:.2} MiB, down IQ3_XXS/IQ4_XS {:.2} MiB /8), shared {} + gated, slot {:.2} MiB",
            n_layer,
            n_layer - n_layer / full_interval,
            n_layer / full_interval,
            hidden, n_head, n_kv, hd, full_interval,
            n_used, n_experts, moe_ff,
            (max_gb * n_used as u64) as f64 / 1048576.0,
            (max_db * n_used as u64) as f64 / 1048576.0,
            shexp_ff,
            per_slot_total as f64 / 1048576.0
        );

        let kernels = FwdKernels::new(vk)?;
        let gemv_set = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_q6k, &[(&res, 0), (x, 0), (o, 0)]);
        let f32_set = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_f32, &[(&res, 0), (x, 0), (o, 0)]);
        let set_rms = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&res, 0), (&xn, 0)]);
        let set_deq = mk_set(vk, &kernels.deq_q6k, &[(&res, 0), (&x, 0)]);
        let set_qg = gemv_set(&xn, &qg);
        let set_kraw = gemv_set(&xn, &kraw);
        let set_vraw = gemv_set(&xn, &vraw);
        let set_qkv = gemv_set(&xn, &qkv);
        let set_z = gemv_set(&xn, &z);
        let set_alpha = f32_set(&xn, &alpha);
        let set_beta = f32_set(&xn, &beta);
        let set_o = gemv_set(&attn_out, &proj);
        let set_ssm_out = gemv_set(&gn, &proj);
        let set_router = f32_set(&xn, &router_logits);
        let set_shexp_gate = gemv_set(&xn, &sgate);
        let set_shexp_up = gemv_set(&xn, &sup);
        let set_shexp_down = gemv_set(&sgu, &shared_out);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&sgate, 0), (&sup, 0), (&sgu, 0)]);
        let set_lm = gemv_set(&xn, &logits);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x, 0), (&proj, 0)]);
        let set_moe_gu = mk_set(vk, &kernels.moe_gate_up_iq, &[(&expert_buf, 0), (&xn, 0), (&moe_h, 0)]);
        let set_moe_down = mk_set(vk, &kernels.moe_down_iq, &[(&expert_buf, 0), (&moe_h, 0), (&moe_part, 0)]);
        let set_moe_reduce = mk_set(vk, &kernels.moe_reduce_residual, &[(&moe_part, 0), (&x, 0)]);
        let set_shexp_add = mk_set(
            vk, &kernels.q35_shexp_add,
            &[(&res, 0), (&xn, 0), (&shared_out, 0), (&x, 0)],
        );
        let set_qprep = mk_set(vk, &kernels.q35_qprep, &[(&res, 0), (&qg, 0), (&qn, 0), (&gate, 0)]);
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(&res, 0), (&kraw, 0), (&kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&vraw, 0), (&vcache, 0)]);
        let set_attn = mk_set(
            vk, &kernels.q35_attn,
            &[(&qn, 0), (&gate, 0), (&kcache, 0), (&vcache, 0), (&attn_out, 0)],
        );
        let set_conv = mk_set(vk, &kernels.q35_conv, &[(&res, 0), (&qkv, 0), (&conv_state, 0), (&conv_y, 0)]);
        let set_delta = mk_set(
            vk, &kernels.q35_delta,
            &[(&res, 0), (&conv_y, 0), (&alpha, 0), (&beta, 0), (&delta_state, 0), (&delta_out, 0)],
        );
        let set_gnorm = mk_set(vk, &kernels.q35_gnorm, &[(&delta_out, 0), (&z, 0), (&res, 0), (&gn, 0)]);
        let set_zero_conv = mk_set(vk, &kernels.zero_f32, &[(&conv_state, 0)]);
        let set_zero_delta = mk_set(vk, &kernels.zero_f32, &[(&delta_state, 0)]);
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let batch = MoeBatch::new(
            vk,
            &kernels,
            &res,
            &kcache,
            &vcache,
            &conv_state,
            &delta_state,
            &p,
            hidden,
            conv_ch,
            value_dim,
            &expert_buf,
            &moe_h,
            &moe_part,
            &sgate,
            &sup,
            &sgu,
        )?;
        // Grouped routed MoE buffers: pair activations/down outputs on device;
        // tile metadata + pair maps in HOST_CACHED coherent memory so the host
        // writes them directly before each layer's FFN command (no uploads).
        let grp_act = alloc_f32(vk, (GRP_MAX_PAIRS * moe_ff) as u64, false)?;
        let grp_down = alloc_f32(vk, (GRP_MAX_PAIRS * hidden) as u64, false)?;
        // Host-written metadata must be plain HOST_COHERENT (write-combined):
        // HOST_CACHED coherent memory was observed to leave CPU writes in cache
        // invisible to the shaders on this driver, while moe.rs's plain
        // coherent group metadata works. CPU never reads these back.
        let meta_buf = |bytes: u64| -> Result<Buffer, String> {
            vk.create_buffer(
                bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )
        };
        let grp_tm = meta_buf((GRP_MAX_TILES * 4 * 4) as u64)?;
        let grp_tm_down = meta_buf((GRP_MAX_TILES * 4 * 4) as u64)?;
        let grp_pt = meta_buf((GRP_MAX_PAIRS * 4) as u64)?;
        let grp_pw = meta_buf((GRP_MAX_PAIRS * 4) as u64)?;
        let grp_tp = meta_buf((MOE_BATCH_MAX * 8 * 4) as u64)?;
        let grp_tm_ptr = unsafe { vk.map_raw(&grp_tm) } as *mut u32;
        let grp_tm_down_ptr = unsafe { vk.map_raw(&grp_tm_down) } as *mut u32;
        let grp_pt_ptr = unsafe { vk.map_raw(&grp_pt) } as *mut u32;
        let grp_pw_ptr = unsafe { vk.map_raw(&grp_pw) } as *mut f32;
        let grp_tp_ptr = unsafe { vk.map_raw(&grp_tp) } as *mut u32;
        let set_ggu = mk_set(
            vk,
            &kernels.moe_group_gate_up_iq,
            &[(&expert_buf, 0), (&batch.bxn, 0), (&grp_tm, 0), (&grp_pt, 0), (&grp_act, 0)],
        );
        let set_gdn = mk_set(
            vk,
            &kernels.moe_group_down_iq,
            &[(&expert_buf, 0), (&grp_act, 0), (&grp_tm_down, 0), (&grp_pw, 0), (&grp_down, 0)],
        );
        let set_gred = mk_set(
            vk,
            &kernels.moe_group_reduce,
            &[(&grp_down, 0), (&grp_tp, 0), (&batch.bx, 0)],
        );
        // Grouped routed MoE is opt-in until validated on GPU (the metadata
        // visibility fix below needs a clean verification run).
    // Grouped routed MoE for batched prefill (validated round 81: ids exact,
    // cuts p2 prompt ~13%); `INF_Q35MOE_GROUP=0` restores the per-token path.
    let group_enabled = std::env::var("INF_Q35MOE_GROUP")
        .map(|v| v != "0" && v != "false")
        .unwrap_or(true);
        Ok(Self {
            vk, cfg, p, kernels, layers, max_ctx: max_ctx.max(1), pos: 0, g, res,
            tok_embd, out_w, out_norm,
            x, xn, qg, kraw, vraw, qn, gate, attn_out, proj, qkv, z, alpha, beta, conv_y, delta_out, gn,
            moe_h, moe_part, sgate, sup, sgu, shared_out, router_logits, router_host, router_ptr,
            dbg_host, dbg_ptr,
            logits, logits_host, logits_ptr,
            batch,
            grp_act, grp_down, grp_tm, grp_tm_down, grp_pt, grp_pw, grp_tp,
            grp_tm_ptr, grp_tm_down_ptr, grp_pt_ptr, grp_pw_ptr, grp_tp_ptr,
            group_enabled, set_ggu, set_gdn, set_gred,
            expert_buf, arena_bufs, arena_ptrs, arena_idx, use_arena, staging, staging2,
            layer_stride, layer_base, cache_cap, tab_word,
            slot_expert: vec![vec![u32::MAX; cache_cap]; n_layer],
            slot_tick: vec![vec![0u64; cache_cap]; n_layer],
            tick: 0, hits: 0, misses: 0,
            kcache, vcache, conv_state, delta_state, conv_state_stride, delta_state_stride,
            set_rms, set_deq, set_qg, set_kraw, set_vraw, set_qkv, set_z, set_alpha, set_beta, set_o,
            set_ssm_out, set_router, set_shexp_gate, set_shexp_up, set_shexp_down, set_silu, set_lm,
            set_add_proj, set_moe_gu, set_moe_down, set_moe_reduce, set_shexp_add,
            set_qprep, set_kprep, set_vstore, set_attn, set_conv, set_delta, set_gnorm,
            set_zero_conv, set_zero_delta, cmd_pool, cmd, fence, snap_buf,
            mtp: None,
            mtp_active: false,
            verify: None,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }
    pub fn supports_state_snapshot(&self) -> bool {
        !self.mtp_active
    }
    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        let p = self.p;
        let n_slots = p.n_layer.div_ceil(p.full_interval) as u32;
        let kv_n = (p.n_kv * p.hd) as u32;
        let conv_elems = p.n_layer as u32 * self.conv_state_stride;
        let delta_elems = p.n_layer as u32 * self.delta_state_stride;
        snapshot_state_impl(
            self.vk, self.cmd, self.fence, &self.snap_buf, self.pos, self.max_ctx,
            n_slots, kv_n, &self.kcache, &self.vcache, &self.conv_state, &self.delta_state,
            conv_elems, delta_elems,
        )
    }
    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), String> {
        let p = self.p;
        let n_slots = p.n_layer.div_ceil(p.full_interval) as u32;
        let kv_n = (p.n_kv * p.hd) as u32;
        let conv_elems = p.n_layer as u32 * self.conv_state_stride;
        let delta_elems = p.n_layer as u32 * self.delta_state_stride;
        let pos = restore_state_impl(
            self.vk, self.cmd, self.fence, &self.snap_buf, data, self.max_ctx,
            n_slots, kv_n, &self.kcache, &self.vcache, &self.conv_state, &self.delta_state,
            conv_elems, delta_elems,
        )?;
        self.pos = pos;
        self.verify = None;
        Ok(())
    }

    /// Verify-only snapshot: recurrent layers' conv + delta state only. KV
    /// cells are append-only and positions beyond the new pos are never read,
    /// and the accepted prefix is replayed, so the full KV snapshot is not
    /// needed (saves the used-KV copy and full-attention layers' unused state).
    fn snapshot_verify_state(&mut self) -> Result<Vec<u8>, String> {
        let rec: Vec<usize> = (0..self.p.n_layer).filter(|&l| !self.layers[l].full).collect();
        let conv_s = self.conv_state_stride as u64;
        let delta_s = self.delta_state_stride as u64;
        let mut out = Vec::new();
        for x in [0x5152_5646u32, self.pos, rec.len() as u32, conv_s as u32, delta_s as u32] {
            out.extend_from_slice(&x.to_le_bytes());
        }
        let conv_regions: Vec<(u64, u64)> =
            rec.iter().map(|&l| (l as u64 * conv_s * 4, conv_s * 4)).collect();
        let delta_regions: Vec<(u64, u64)> =
            rec.iter().map(|&l| (l as u64 * delta_s * 4, delta_s * 4)).collect();
        snap_read_regions(
            self.vk, self.cmd, self.fence, &self.snap_buf, &self.conv_state, &conv_regions, &mut out,
        )?;
        snap_read_regions(
            self.vk, self.cmd, self.fence, &self.snap_buf, &self.delta_state, &delta_regions, &mut out,
        )?;
        Ok(out)
    }

    fn restore_verify_state(&mut self, data: &[u8]) -> Result<u32, String> {
        if data.len() < 20 {
            return Err("verify snapshot too short".into());
        }
        let rd = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
        if rd(0) != 0x5152_5646 {
            return Err("verify snapshot magic mismatch".into());
        }
        let pos = rd(1);
        let rec: Vec<usize> = (0..self.p.n_layer).filter(|&l| !self.layers[l].full).collect();
        if rd(2) as usize != rec.len()
            || rd(3) as u64 != self.conv_state_stride as u64
            || rd(4) as u64 != self.delta_state_stride as u64
        {
            return Err("verify snapshot layout mismatch".into());
        }
        let conv_s = self.conv_state_stride as u64;
        let delta_s = self.delta_state_stride as u64;
        let expected = 20 + rec.len() as u64 * (conv_s + delta_s) * 4;
        if data.len() as u64 != expected {
            return Err(format!("verify snapshot size {} != {expected}", data.len()));
        }
        let conv_regions: Vec<(u64, u64)> =
            rec.iter().map(|&l| (l as u64 * conv_s * 4, conv_s * 4)).collect();
        let delta_regions: Vec<(u64, u64)> =
            rec.iter().map(|&l| (l as u64 * delta_s * 4, delta_s * 4)).collect();
        let mut off = 20usize;
        snap_write_regions(
            self.vk, self.cmd, self.fence, &self.snap_buf, &self.conv_state, &conv_regions,
            data, &mut off,
        )?;
        snap_write_regions(
            self.vk, self.cmd, self.fence, &self.snap_buf, &self.delta_state, &delta_regions,
            data, &mut off,
        )?;
        snap_fence_barrier(self.vk, self.cmd, self.fence);
        Ok(pos)
    }
    pub fn kv_format(&self) -> KvFormat {
        KvFormat::F16
    }
    pub fn pos(&self) -> u32 {
        self.pos
    }
    pub fn logits(&self) -> Vec<f32> {
        let n = self.cfg.vocab as usize;
        let mut v = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(self.logits_ptr as *const f32, v.as_mut_ptr(), n);
        }
        v
    }
    pub fn reset(&mut self) {
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let nc = self.p.n_layer as u32 * self.conv_state_stride;
        let nd = self.p.n_layer as u32 * self.delta_state_stride;
        self.kernels.zero_f32.dispatch(self.vk, cmd, self.set_zero_conv, &push_u32s(&[nc]), [nc.div_ceil(64).max(1), 1, 1]);
        self.kernels.zero_f32.dispatch(self.vk, cmd, self.set_zero_delta, &push_u32s(&[nd]), [nd.div_ceil(64).max(1), 1, 1]);
        if let Some(m) = self.mtp.as_ref() {
            let h = self.p.hidden as u32;
            self.kernels.zero_f32.dispatch(
                self.vk,
                cmd,
                m.set_zero_pending,
                &push_u32s(&[h]),
                [h.div_ceil(64).max(1), 1, 1],
            );
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        self.pos = 0;
        self.verify = None;
    }
    pub fn mtp_available(&self) -> bool {
        self.mtp.is_some()
    }

    /// Activate native qwen35moe MTP drafting (`--spec mtp`). Builds the
    /// resident MTP block (Q8_0 attention/shared expert + F32 router/norms ->
    /// ~34 MiB); Q3_K experts are staged per draft (top-8, ~10.8 MiB) from the
    /// host-mapped GGUF.
    pub fn enable_mtp(&mut self) -> Result<(), String> {
        if self.mtp.is_none() {
            let p = self.p;
            let vocab = self.cfg.vocab as usize;
            let max_ctx = self.max_ctx;
            let m = MtpMoe::new(
                self.vk,
                &self.kernels,
                &p,
                vocab,
                max_ctx,
                &self.g,
                &self.res,
                &self.x,
                &self.tok_embd,
                &self.out_w,
                &self.out_norm,
            )?;
            let m = m.ok_or("model has no qwen35moe MTP block (blk.N.nextn.*)")?;
            self.mtp = Some(m);
        }
        self.mtp_active = true;
        self.verify = None;
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        if let Some(m) = self.mtp.as_ref() {
            let h = self.p.hidden as u32;
            self.kernels.zero_f32.dispatch(
                self.vk,
                cmd,
                m.set_zero_pending,
                &push_u32s(&[h]),
                [h.div_ceil(64).max(1), 1, 1],
            );
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        Ok(())
    }

    /// One MTP block forward at `pos` for `token`. Hidden input comes from
    /// `pending` (catch-up / first draft) or the previous chain hidden
    /// (`chain`). Runs attention + router readback + Q3_K MoE + shared expert;
    /// optionally the shared-head norm/head and returns logits.
    fn mtp_forward(
        &mut self,
        pos: u32,
        token: u32,
        chain: bool,
        want_logits: bool,
    ) -> Result<Vec<f32>, String> {
        let vk = self.vk;
        let cmd = self.cmd;
        let p = self.p;
        let h = p.hidden as u32;
        let n_head = p.n_head as u32;
        let n_kv = p.n_kv as u32;
        let hd = p.hd as u32;
        let eps = p.eps;
        let theta = p.theta;
        let scale = 1.0 / (p.hd as f32).sqrt();
        let n_experts = p.n_experts;
        let n_use = p.n_used;
        let moe_ff = p.moe_ff as u32;
        let shexp_ff = p.shexp_ff as u32;
        let vocab = self.cfg.vocab as usize;
        let tok_embd = self.tok_embd;
        let out_w = self.out_w;
        let gdata = self.g.tensor_data_section();
        let mtp = self.mtp.as_mut().ok_or("MTP block not available")?;
        if pos >= self.max_ctx {
            return Err(format!("MTP pos {pos} >= max_ctx {}", self.max_ctx));
        }
        // ---- Command A: embed + gated attention + router readback.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let rb = row_bytes(tok_embd.ty, tok_embd.in_dim)?;
        let w_off = tok_embd.off + token * rb;
        match tok_embd.ty {
            GgmlType::Q4_K => self.kernels.deq_q4k.dispatch(
                vk, cmd, mtp.set_deq_e, &push_u32s(&[w_off, 0, h]), [h / 256, 1, 1],
            ),
            GgmlType::Q5_K => self.kernels.deq_q5k.dispatch(
                vk, cmd, mtp.set_deq_e, &push_u32s(&[w_off, 0, h, 0]), [h / 256, 1, 1],
            ),
            GgmlType::Q6_K => self.kernels.deq_q6k.dispatch(
                vk, cmd, mtp.set_deq_e, &push_u32s(&[w_off, 0, h]), [h / 256, 1, 1],
            ),
            t => return Err(format!("MTP embed: unsupported type {}", t.name())),
        }
        barrier(vk, cmd);
        dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_enorm, h, 1, h, 0, mtp.w.enorm.off_f32, 0, eps);
        dispatch_rmsnorm(
            vk,
            &self.kernels.rmsnorm,
            cmd,
            if chain { mtp.set_hnorm_c } else { mtp.set_hnorm_p },
            h, 1, h, 0, mtp.w.hnorm.off_f32, 0, eps,
        );
        barrier(vk, cmd);
        moe_dev_copy(vk, cmd, &mtp.en, 0, &mtp.cat, 0, h as u64 * 4);
        moe_dev_copy(vk, cmd, &mtp.hn, 0, &mtp.cat, h as u64 * 4, h as u64 * 4);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_eh, &mtp.w.eh, 0)?;
        barrier(vk, cmd);
        dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_attn_norm, h, 1, h, 0, mtp.w.attn_norm.off_f32, 0, eps);
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_q, &mtp.w.q, 0)?;
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_k, &mtp.w.k, 0)?;
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_v, &mtp.w.v, 0)?;
        barrier(vk, cmd);
        let kv_n = n_kv * hd;
        let kbase = pos * kv_n;
        let pos_bits = (pos as f32).to_bits();
        self.kernels.q35_qprep.dispatch(
            vk, cmd, mtp.set_qprep,
            &push_u32s(&[mtp.w.q_norm_f32, pos_bits, theta.to_bits(), eps.to_bits(), n_head, 1]),
            [n_head, 1, 1],
        );
        self.kernels.q35_kprep.dispatch(
            vk, cmd, mtp.set_kprep,
            &push_u32s(&[mtp.w.k_norm_f32, kbase, pos_bits, theta.to_bits(), eps.to_bits(), n_kv, 1]),
            [n_kv, 1, 1],
        );
        self.kernels.q35_vstore.dispatch(
            vk, cmd, mtp.set_vstore, &push_u32s(&[kbase, kv_n, 1]), [kv_n.div_ceil(64), 1, 1],
        );
        barrier(vk, cmd);
        self.kernels.q35_attn.dispatch(
            vk, cmd, mtp.set_attn,
            &push_u32s(&[n_head, n_kv, hd, pos, 0, scale.to_bits(), 1]),
            [n_head, 1, 1],
        );
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_o, &mtp.w.o, 0)?;
        barrier(vk, cmd);
        dispatch_add(vk, &self.kernels.add, cmd, mtp.set_add_proj, h);
        barrier(vk, cmd);
        dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_attn_norm, h, 1, h, 0, mtp.w.post_norm.off_f32, 0, eps);
        barrier(vk, cmd);
        self.kernels.gemv_f32.dispatch(
            vk, cmd, mtp.set_router,
            &push_u32s(&[mtp.w.gate_inp_f32, h, n_experts as u32]),
            [n_experts as u32, 1, 1],
        );
        barrier(vk, cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            vk.device.cmd_copy_buffer(
                cmd,
                mtp.router_logits.buffer,
                mtp.router_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: n_experts as u64 * 4,
                }],
            );
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let router: Vec<f32> = unsafe {
            std::slice::from_raw_parts(mtp.router_ptr as *const f32, n_experts).to_vec()
        };
        let (ids, ws) = topk_softmax(&router, n_use)?;
        // Stage the selected Q3_K experts [gate|up|down] into the host staging
        // buffer and queue one device copy for command B.
        {
            let sp = mtp.stage_ptr;
            let ge = mtp.gate_eb as usize;
            let ue = mtp.up_eb as usize;
            let de = mtp.down_eb as usize;
            let stride = mtp.w.exp_stride as usize;
            for i in 0..n_use {
                let e = ids[i] as usize;
                let dst = i * stride;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        gdata.as_ptr().add(mtp.exp_gate_off as usize + e * ge),
                        sp.add(dst),
                        ge,
                    );
                    std::ptr::copy_nonoverlapping(
                        gdata.as_ptr().add(mtp.exp_up_off as usize + e * ue),
                        sp.add(dst + ge),
                        ue,
                    );
                    std::ptr::copy_nonoverlapping(
                        gdata.as_ptr().add(mtp.exp_down_off as usize + e * de),
                        sp.add(dst + ge + ue),
                        de,
                    );
                }
            }
        }
        // ---- Command B: Q3_K MoE + shared expert + optional head.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        unsafe {
            vk.device.cmd_copy_buffer(
                cmd,
                mtp.stage_host.buffer,
                mtp.stage_dev.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: n_use as u64 * mtp.w.exp_stride as u64,
                }],
            );
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
        }
        let mut goff = [0u32; 8];
        let mut uoff = [0u32; 8];
        let mut woff = [0u32; 8];
        let mut scales = [0u32; 8];
        for i in 0..n_use {
            let base = i as u32 * mtp.w.exp_stride;
            goff[i] = base;
            uoff[i] = base + mtp.w.exp_gate_bytes;
            woff[i] = base + mtp.w.exp_down_offset;
            scales[i] = ws[i].to_bits();
        }
        let mut pgu: Vec<u32> = Vec::with_capacity(18);
        pgu.extend_from_slice(&goff);
        pgu.extend_from_slice(&uoff);
        pgu.push(h);
        pgu.push(moe_ff);
        self.kernels.moe_gate_up_q3k.dispatch(vk, cmd, mtp.set_mtp_gu, &push_u32s(&pgu), [moe_ff, n_use as u32, 1]);
        barrier(vk, cmd);
        let mut pdn: Vec<u32> = Vec::with_capacity(18);
        pdn.extend_from_slice(&woff);
        pdn.extend_from_slice(&scales);
        pdn.push(moe_ff);
        pdn.push(h);
        self.kernels.moe_down_q3k.dispatch(vk, cmd, mtp.set_mtp_down, &push_u32s(&pdn), [h, n_use as u32, 1]);
        barrier(vk, cmd);
        self.kernels.moe_reduce_residual.dispatch(
            vk, cmd, mtp.set_mtp_reduce,
            &push_u32s(&[n_use as u32, h]),
            [h.div_ceil(64), 1, 1],
        );
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_shexp_gate, &mtp.w.shexp_gate, 0)?;
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_shexp_up, &mtp.w.shexp_up, 0)?;
        barrier(vk, cmd);
        dispatch_silu(vk, &self.kernels.silu_mul, cmd, mtp.set_silu, shexp_ff);
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_shexp_down, &mtp.w.shexp_down, 0)?;
        barrier(vk, cmd);
        self.kernels.q35_shexp_add.dispatch(
            vk, cmd, mtp.set_shexp_add,
            &push_u32s(&[mtp.w.gate_inp_shexp_f32, h]),
            [h.div_ceil(256), 1, 1],
        );
        barrier(vk, cmd);
        if want_logits {
            dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_head_norm, h, 1, h, 0, mtp.w.head_norm.off_f32, 0, eps);
            barrier(vk, cmd);
            dispatch_gemv(vk, &self.kernels, cmd, mtp.set_head, &out_w, 0)?;
            barrier(vk, cmd);
            unsafe {
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE,
                    dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                    ..Default::default()
                };
                vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[mb], &[], &[],
                );
                vk.device.cmd_copy_buffer(
                    cmd,
                    mtp.logits.buffer,
                    mtp.logits_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: vocab as u64 * 4,
                    }],
                );
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        if want_logits {
            let v = unsafe {
                std::slice::from_raw_parts(mtp.logits_ptr as *const f32, vocab).to_vec()
            };
            return Ok(v);
        }
        Ok(Vec::new())
    }

    pub fn mtp_draft_first(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if !self.mtp_active {
            return Err("MTP is not enabled".into());
        }
        let pos = self.pos;
        self.mtp_forward(pos, token, false, true)
    }

    pub fn mtp_draft_next(&mut self, pos: u32, token: u32) -> Result<Vec<f32>, String> {
        if !self.mtp_active {
            return Err("MTP is not enabled".into());
        }
        self.mtp_forward(pos, token, true, true)
    }

    /// Sequential exact verify for qwen35moe: snapshot the target state
    /// (KV + GDN), save the MTP pending hidden, run the target token-by-token
    /// for each draft and collect logits after every draft. Rollback in
    /// `set_pos` restores the snapshot and replays the accepted prefix.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > 16 {
            return Err(format!("verify_drafts: {} drafts exceeds batch limit 16", drafts.len()));
        }
        let base = self.pos;
        let snap = self.snapshot_verify_state()?;
        if self.mtp_active {
            if let Some(m) = self.mtp.as_ref() {
                let cmd = self.cmd;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                moe_dev_copy(self.vk, cmd, &m.pending, 0, &m.pending_save, 0, self.p.hidden as u64 * 4);
                self.vk.end_cmd(cmd);
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            }
        }
        let mut lds = Vec::with_capacity(drafts.len());
        for &d in drafts {
            self.forward_token(d, true)?;
            lds.push(self.logits());
        }
        self.verify = Some(MoeVerify {
            base,
            drafts: drafts.to_vec(),
            snap,
        });
        Ok(lds)
    }

    /// Move the sequence position. After `verify_drafts`, a backward move
    /// restores the pre-verify target snapshot + MTP pending hidden and replays
    /// the accepted prefix through the target (which also catches MTP up).
    pub fn set_pos(&mut self, pos: u32) {
        if let Some(vs) = self.verify.take() {
            if pos < self.pos {
                let keep = pos.saturating_sub(vs.base) as usize;
                if let Err(e) = self.restore_verify_state(&vs.snap) {
                    eprintln!("[qwen35moe] verify rollback restore failed: {e}");
                }
                // Replay the accepted prefix from the snapshot position:
                // `self.pos` still points at the end of the verified block
                // (base + m), so feeding the draft tokens without rewinding
                // would run them at the wrong positions (round-133 latent
                // rollback-position bug found by qwen35-mtp).
                self.pos = vs.base;
                if self.mtp_active {
                    if let Some(m) = self.mtp.as_ref() {
                        let cmd = self.cmd;
                        self.vk.reset_cmd(cmd);
                        self.vk.begin_cmd(cmd);
                        moe_dev_copy(self.vk, cmd, &m.pending_save, 0, &m.pending, 0, self.p.hidden as u64 * 4);
                        self.vk.end_cmd(cmd);
                        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                    }
                }
                for j in 0..keep.min(vs.drafts.len()) {
                    if let Err(e) = self.forward_token(vs.drafts[j], false) {
                        eprintln!("[qwen35moe] verify rollback replay failed: {e}");
                        break;
                    }
                }
            }
            self.pos = pos;
            return;
        }
    }

    fn dispatch_deq_row(&self, cmd: vk::CommandBuffer, w_off: u32, n: u32) -> Result<(), String> {
        match self.tok_embd.ty {
            GgmlType::Q4_K => self.kernels.deq_q4k.dispatch(self.vk, cmd, self.set_deq, &push_u32s(&[w_off, 0, n]), [n / 256, 1, 1]),
            GgmlType::Q5_K => self.kernels.deq_q5k.dispatch(self.vk, cmd, self.set_deq, &push_u32s(&[w_off, 0, n, 0]), [n / 256, 1, 1]),
            GgmlType::Q6_K => self.kernels.deq_q6k.dispatch(self.vk, cmd, self.set_deq, &push_u32s(&[w_off, 0, n]), [n / 256, 1, 1]),
            t => return Err(format!("token_embd deq: unsupported type {}", t.name())),
        };
        Ok(())
    }

    fn dbg_read(&mut self, buf: vk::Buffer, n: usize) -> Vec<f32> {
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd, buf, self.dbg_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (n * 4) as u64 }],
            );
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let mut v = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(self.dbg_ptr as *const f32, v.as_mut_ptr(), n);
        }
        v
    }

    /// Append layer `l` attention/GDN + post-attention norm + router GEMV +
    /// router-logits copy into an already-recording command buffer.
    fn append_attn_router(&mut self, cmd: vk::CommandBuffer, l: usize, pos: u32) -> Result<(), String> {
        let p = self.p;
        let h = p.hidden as u32;
        let lw = &self.layers[l];
        dispatch_rmsnorm(self.vk, &self.kernels.rmsnorm, cmd, self.set_rms, h, 1, h, 0, lw.attn_norm.off_f32, 0, p.eps);
        barrier(self.vk, cmd);
        if lw.full {
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_qg, &lw.wq, 0)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_kraw, &lw.wk, 0)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_vraw, &lw.wv, 0)?;
            barrier(self.vk, cmd);
            let slot = l as u32 / p.full_interval as u32;
            let slot_base = slot * self.max_ctx * p.n_kv as u32 * p.hd as u32;
            let kbase = slot_base + pos * p.n_kv as u32 * p.hd as u32;
            self.kernels.q35_qprep.dispatch(
                self.vk, cmd, self.set_qprep,
                &push_u32s(&[lw.q_norm, (pos as f32).to_bits(), p.theta.to_bits(), p.eps.to_bits(), p.n_head as u32, 1]),
                [p.n_head as u32, 1, 1],
            );
            self.kernels.q35_kprep.dispatch(
                self.vk, cmd, self.set_kprep,
                &push_u32s(&[lw.k_norm, kbase, (pos as f32).to_bits(), p.theta.to_bits(), p.eps.to_bits(), p.n_kv as u32, 1]),
                [p.n_kv as u32, 1, 1],
            );
            let kv_n = (p.n_kv * p.hd) as u32;
            self.kernels.q35_vstore.dispatch(self.vk, cmd, self.set_vstore, &push_u32s(&[kbase, kv_n, 1]), [kv_n.div_ceil(64), 1, 1]);
            barrier(self.vk, cmd);
            let scale = 1.0 / (p.hd as f32).sqrt();
            self.kernels.q35_attn.dispatch(
                self.vk, cmd, self.set_attn,
                &push_u32s(&[p.n_head as u32, p.n_kv as u32, p.hd as u32, pos, slot_base, scale.to_bits(), 1]),
                [p.n_head as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_o, &lw.wo, 0)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, h);
            barrier(self.vk, cmd);
        } else {
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_qkv, &lw.wqkv, 0)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_z, &lw.wz, 0)?;
            // gemv_f32 indexes W as float[]: alpha/beta MatRefs hold resident
            // byte offsets, so convert to f32-element offsets for this kernel.
            self.kernels.gemv_f32.dispatch(self.vk, cmd, self.set_alpha, &push_u32s(&[lw.walpha.off / 4, lw.walpha.in_dim, lw.walpha.out_dim]), [lw.walpha.out_dim, 1, 1]);
            self.kernels.gemv_f32.dispatch(self.vk, cmd, self.set_beta, &push_u32s(&[lw.wbeta.off / 4, lw.wbeta.in_dim, lw.wbeta.out_dim]), [lw.wbeta.out_dim, 1, 1]);
            barrier(self.vk, cmd);
            let conv_off = l as u32 * self.conv_state_stride;
            self.kernels.q35_conv.dispatch(
                self.vk, cmd, self.set_conv,
                &push_u32s(&[lw.ssm_conv, conv_off, p.conv_ch as u32, p.ssm_conv as u32, 1]),
                [(p.conv_ch as u32).div_ceil(256), 1, 1],
            );
            barrier(self.vk, cmd);
            let delta_off = l as u32 * self.delta_state_stride;
            self.kernels.q35_delta.dispatch(
                self.vk, cmd, self.set_delta,
                &push_u32s(&[delta_off, lw.ssm_dt, lw.ssm_a, p.eps.to_bits(), p.ssm_groups as u32, p.ssm_rank as u32, p.ssm_state as u32, 1]),
                [p.ssm_rank as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            self.kernels.q35_gnorm.dispatch(
                self.vk, cmd, self.set_gnorm,
                &push_u32s(&[lw.ssm_norm, p.eps.to_bits(), p.ssm_rank as u32, p.ssm_head as u32, 1]),
                [p.ssm_rank as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_ssm_out, &lw.ssm_out, 0)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, h);
            barrier(self.vk, cmd);
        }
        // post-attention norm -> xn, then router GEMV + copy to host.
        dispatch_rmsnorm(self.vk, &self.kernels.rmsnorm, cmd, self.set_rms, h, 1, h, 0, lw.post_norm.off_f32, 0, p.eps);
        barrier(self.vk, cmd);
        self.kernels.gemv_f32.dispatch(
            self.vk, cmd, self.set_router,
            &push_u32s(&[lw.router, h, p.n_experts as u32]),
            [p.n_experts as u32, 1, 1],
        );
        barrier(self.vk, cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd, self.router_logits.buffer, self.router_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: p.n_experts as u64 * 4 }],
            );
        }
        Ok(())
    }


    fn read_router(&self) -> Vec<f32> {
        let n = self.p.n_experts;
        let mut r = vec![0f32; n];
        unsafe {
            std::ptr::copy_nonoverlapping(self.router_ptr as *const f32, r.as_mut_ptr(), n);
        }
        r
    }

    /// Fallback staging fill (`INF_Q35MOE_ARENA=0`): mmap -> HOST_CACHED staging.
    fn fill_staging(
        &self,
        l: usize,
        misses: &[(usize, usize, u32)],
        lw: &Layer,
        staging: &Buffer,
    ) -> Result<(), String> {
        let p = self.p;
        let exps = lw.exps;
        let gb = exps.gate_bytes as usize;
        let ub = exps.up_bytes as usize;
        let db = exps.down_bytes as usize;
        let stride = self.layer_stride[l] as usize;
        let pbuf = unsafe { self.vk.map_raw(staging) };
        let host = self.g.tensor_data_section();
        for &(_, _, e) in misses {
            if e as usize >= p.n_experts {
                unsafe { self.vk.unmap(staging); }
                return Err(format!("expert id {e} >= {}", p.n_experts));
            }
        }
        let src_addr = host.as_ptr() as usize;
        let dst_addr = pbuf as usize;
        let copy_part = move |part: &[(usize, usize, u32)]| {
            unsafe {
                let src = src_addr as *const u8;
                let dst = dst_addr as *mut u8;
                for &(i, _, e) in part {
                    let e = e as usize;
                    let gs = exps.gate_off as usize + e * gb;
                    let us = exps.up_off as usize + e * ub;
                    let ds = exps.down_off as usize + e * db;
                    let gd = i * stride;
                    let ud = i * stride + gb;
                    let dd = i * stride + gb + ub;
                    std::ptr::copy_nonoverlapping(src.add(gs), dst.add(gd), gb);
                    std::ptr::copy_nonoverlapping(src.add(us), dst.add(ud), ub);
                    std::ptr::copy_nonoverlapping(src.add(ds), dst.add(dd), db);
                }
            }
        };
        if misses.len() >= 3 {
            let nthreads = 4usize.min(misses.len());
            let chunk = misses.len().div_ceil(nthreads);
            std::thread::scope(|scope| {
                for part in misses.chunks(chunk) {
                    scope.spawn(|| copy_part(part));
                }
            });
        } else {
            copy_part(misses);
        }
        unsafe { self.vk.unmap(staging); }
        Ok(())
    }

    /// Resolve a batch of unique experts into cache slots (LRU) and return
    /// `(slot_base_per_expert, misses)`; used by grouped routed MoE.
    fn resolve_experts_batch(
        &mut self,
        l: usize,
        experts: &[u32],
    ) -> (Vec<usize>, Vec<(usize, usize, u32)>) {
        let cap = self.cache_cap;
        let base = self.layer_base[l];
        let stride = self.layer_stride[l];
        self.tick += 1;
        let tick = self.tick;
        let mut bases = vec![0usize; experts.len()];
        let mut misses: Vec<(usize, usize, u32)> = Vec::new();
        for (i, &e) in experts.iter().enumerate() {
            let hit = self.slot_expert[l].iter().position(|&x| x == e);
            let local = if let Some(s) = hit {
                self.slot_tick[l][s] = tick;
                self.hits += 1;
                s
            } else {
                let s = match self.slot_expert[l].iter().position(|&x| x == u32::MAX) {
                    Some(s) => s,
                    None => {
                        let mut m = 0usize;
                        for j in 1..cap {
                            if self.slot_tick[l][j] < self.slot_tick[l][m] {
                                m = j;
                            }
                        }
                        m
                    }
                };
                self.slot_expert[l][s] = e;
                self.slot_tick[l][s] = tick;
                self.misses += 1;
                misses.push((i, (base + s as u64 * stride) as usize, e));
                s
            };
            bases[i] = (base + local as u64 * stride) as usize;
        }
        (bases, misses)
    }

    /// Plan grouped routed MoE for one layer/chunk: group top-k selections by
    /// expert, tile each group into `GRP_TILE_MAX` members (weight row reused
    /// across a tile), resolve cache slots in batches of at most `cache_cap`
    /// unique experts, and return buffers/meta for the GPU pass.
    fn plan_grouped_moe(
        &mut self,
        l: usize,
        sel_ids: &[Vec<u32>],
        sel_ws: &[Vec<f32>],
    ) -> Result<Option<GroupPlan>, String> {
        let m = sel_ids.len();
        let n_use = self.p.n_used;
        let mut groups: BTreeMap<u32, Vec<(usize, usize, f32)>> = BTreeMap::new();
        for t in 0..m {
            if sel_ids[t].len() < n_use || sel_ws[t].len() < n_use {
                return Err("grouped MoE: short selection".into());
            }
            for j in 0..n_use {
                groups
                    .entry(sel_ids[t][j])
                    .or_default()
                    .push((t, j, sel_ws[t][j]));
            }
        }
        let gvec: Vec<(u32, Vec<(usize, usize, f32)>)> = groups.into_iter().collect();
        // Partition groups into batches of at most cache_cap unique experts so
        // every expert in a batch can hold its own slot while it is computed.
        let cap = self.cache_cap.max(1);
        let mut group_batches: Vec<Vec<usize>> = Vec::new();
        let mut cur: Vec<usize> = Vec::new();
        for gi in 0..gvec.len() {
            if !cur.is_empty() && cur.len() >= cap {
                group_batches.push(std::mem::take(&mut cur));
            }
            cur.push(gi);
        }
        if !cur.is_empty() {
            group_batches.push(cur);
        }
        let exps = self.layers[l].exps;
        let gb = exps.gate_bytes as u32;
        let ub = exps.up_bytes as u32;
        let tile_max = std::env::var("INF_Q35MOE_GRP_TILE")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(GRP_TILE_MAX)
            .clamp(1, GRP_TILE_MAX);
        let mut plan = GroupPlan {
            m,
            pair_tok: Vec::with_capacity(m * n_use),
            pair_w: Vec::with_capacity(m * n_use),
            tok_pair: vec![0u32; m * n_use],
            gate_meta: Vec::with_capacity(GRP_MAX_TILES * 4),
            down_meta: Vec::with_capacity(GRP_MAX_TILES * 4),
            batches: Vec::with_capacity(group_batches.len()),
        };
        for bg in group_batches {
            let experts: Vec<u32> = bg.iter().map(|&gi| gvec[gi].0).collect();
            let (bases, misses) = self.resolve_experts_batch(l, &experts);
            let tile_start = (plan.gate_meta.len() / 4) as u32;
            let mut tile_count = 0u32;
            for &gi in &bg {
                let e = gvec[gi].0;
                let local = experts.iter().position(|&x| x == e).unwrap();
                let base = bases[local] as u32;
                for chunk in gvec[gi].1.chunks(tile_max) {
                    let pair_start = plan.pair_tok.len() as u32;
                    for &(t, j, w) in chunk {
                        let pidx = plan.pair_tok.len() as u32;
                        plan.pair_tok.push(t as u32);
                        plan.pair_w.push(w);
                        plan.tok_pair[t * n_use + j] = pidx;
                    }
                    let count = chunk.len() as u32;
                    plan.gate_meta.extend_from_slice(&[base, base + gb, pair_start, count]);
                    plan.down_meta
                        .extend_from_slice(&[base + gb + ub, pair_start, count, 0]);
                    tile_count += 1;
                }
            }
            plan.batches.push(GrpBatch {
                tile_start,
                tile_count,
                misses,
            });
        }
        if plan.pair_tok.len() > GRP_MAX_PAIRS || plan.gate_meta.len() / 4 > GRP_MAX_TILES {
            return Ok(None);
        }
        Ok(Some(plan))
    }

    /// Write host-visible grouped-MoE metadata (tile meta, pair maps) before
    /// submitting the layer's FFN command.
    fn upload_group_plan(&self, plan: &GroupPlan) {
        unsafe {
            let p = plan.pair_tok.len();
            std::ptr::copy_nonoverlapping(plan.pair_tok.as_ptr(), self.grp_pt_ptr, p);
            std::ptr::copy_nonoverlapping(plan.pair_w.as_ptr(), self.grp_pw_ptr, p);
            let tp = plan.m * self.p.n_used;
            std::ptr::copy_nonoverlapping(plan.tok_pair.as_ptr(), self.grp_tp_ptr, tp);
            let t = plan.gate_meta.len();
            std::ptr::copy_nonoverlapping(plan.gate_meta.as_ptr(), self.grp_tm_ptr, t);
            std::ptr::copy_nonoverlapping(plan.down_meta.as_ptr(), self.grp_tm_down_ptr, t);
        }
    }

    /// Record the grouped routed-MoE pass: per batch, DMA arena misses into the
    /// cache slots then gate+up+SiLU and down kernels over all tiles; finally
    /// reduce the 8 routing-weighted pair outputs into each token's residual.
    fn record_grouped_moe(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        plan: &GroupPlan,
    ) -> Result<(), String> {
        let p = self.p;
        let h = p.hidden as u32;
        let ff = p.moe_ff as u32;
        let tab = self.tab_word;
        let exps = self.layers[l].exps;
        let ty = if exps.down_ty == GgmlType::IQ4_XS { 4u32 } else { 2u32 };
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            ..Default::default()
        };
        let cb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_READ,
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            ..Default::default()
        };
        for (bi, batch) in plan.batches.iter().enumerate() {
            unsafe {
                if bi > 0 {
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[cb], &[], &[],
                    );
                }
                if !batch.misses.is_empty() {
                    let [ag, au, ad] = self.arena_idx[l];
                    let mut gc: Vec<vk::BufferCopy> = Vec::with_capacity(batch.misses.len());
                    let mut uc: Vec<vk::BufferCopy> = Vec::with_capacity(batch.misses.len());
                    let mut dc: Vec<vk::BufferCopy> = Vec::with_capacity(batch.misses.len());
                    for &(_i, abs_slot, e) in &batch.misses {
                        let e = e as u64;
                        let slot = abs_slot as u64;
                        gc.push(vk::BufferCopy {
                            src_offset: e * exps.gate_bytes,
                            dst_offset: slot,
                            size: exps.gate_bytes,
                        });
                        uc.push(vk::BufferCopy {
                            src_offset: e * exps.up_bytes,
                            dst_offset: slot + exps.gate_bytes,
                            size: exps.up_bytes,
                        });
                        dc.push(vk::BufferCopy {
                            src_offset: e * exps.down_bytes,
                            dst_offset: slot + exps.gate_bytes + exps.up_bytes,
                            size: exps.down_bytes,
                        });
                    }
                    self.vk.device.cmd_copy_buffer(
                        cmd, self.arena_bufs[ag].buffer, self.expert_buf.buffer, &gc);
                    self.vk.device.cmd_copy_buffer(
                        cmd, self.arena_bufs[au].buffer, self.expert_buf.buffer, &uc);
                    self.vk.device.cmd_copy_buffer(
                        cmd, self.arena_bufs[ad].buffer, self.expert_buf.buffer, &dc);
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                }
            }
            if batch.tile_count > 0 {
                self.kernels.moe_group_gate_up_iq.dispatch(
                    self.vk, cmd, self.set_ggu,
                    &push_u32s(&[h, ff, tab, batch.tile_start]),
                    [ff, batch.tile_count, 1],
                );
                barrier(self.vk, cmd);
                self.kernels.moe_group_down_iq.dispatch(
                    self.vk, cmd, self.set_gdn,
                    &push_u32s(&[ff, h, tab, ty, batch.tile_start]),
                    [h, batch.tile_count, 1],
                );
                barrier(self.vk, cmd);
            }
        }
        self.kernels.moe_group_reduce.dispatch(
            self.vk, cmd, self.set_gred,
            &push_u32s(&[plan.m as u32, h]),
            [h.div_ceil(64), plan.m as u32, 1],
        );
        Ok(())
    }

    /// Resolve the selected experts into per-layer LRU cache slots and return
    /// the misses as `(selected_index, absolute_cache_byte_offset, expert_id)`.
    /// With the imported host arena the GPU DMAs misses directly inside
    /// `append_ffn`; `INF_Q35MOE_ARENA=0` fills the staging buffers instead.
    fn stage_experts(
        &mut self,
        l: usize,
        ids: &[u32],
        second: bool,
    ) -> Result<(Vec<usize>, Vec<(usize, usize, u32)>), String> {
        let p = self.p;
        let n_use = p.n_used;
        let cap = self.cache_cap;
        let base = self.layer_base[l];
        let stride = self.layer_stride[l];
        self.tick += 1;
        let tick = self.tick;
        let mut chosen = vec![0usize; n_use];
        let mut misses: Vec<(usize, usize, u32)> = Vec::new();
        for i in 0..n_use {
            let e = ids[i];
            let hit = self.slot_expert[l].iter().position(|&x| x == e);
            let local = if let Some(s) = hit {
                self.slot_tick[l][s] = tick;
                self.hits += 1;
                s
            } else {
                let s = match self.slot_expert[l].iter().position(|&x| x == u32::MAX) {
                    Some(s) => s,
                    None => {
                        let mut m = 0usize;
                        for j in 1..cap {
                            if self.slot_tick[l][j] < self.slot_tick[l][m] {
                                m = j;
                            }
                        }
                        m
                    }
                };
                self.slot_expert[l][s] = e;
                self.slot_tick[l][s] = tick;
                self.misses += 1;
                misses.push((i, (base + s as u64 * stride) as usize, e));
                s
            };
            chosen[i] = (base + local as u64 * stride) as usize;
        }
        if !self.use_arena && !misses.is_empty() {
            let stg = if second {
                self.staging2.as_ref().ok_or("staging2 missing")?
            } else {
                self.staging.as_ref().ok_or("staging missing")?
            };
            let lw = self.layers[l].clone();
            self.fill_staging(l, &misses, &lw, stg)?;
        }
        Ok((chosen, misses))
    }

    /// Append expert copies (direct DMA from the imported host arena into the
    /// VRAM slot cache) + routed MoE FFN + shared expert + gated add into an
    /// already-recording command buffer.
    #[allow(clippy::too_many_arguments)]
    fn append_ffn(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        chosen: &[usize],
        ws: &[f32],
        misses: &[(usize, usize, u32)],
        staging_second: bool,
        row: Option<usize>,
    ) -> Result<(), String> {
        let p = self.p;
        let lw = &self.layers[l];
        let exps = lw.exps;
        let gb = exps.gate_bytes as u32;
        let ub = exps.up_bytes as u32;
        let n_use = p.n_used;
        let h = p.hidden as u32;
        let ff = p.moe_ff as u32;
        let (s_gu, s_sg, s_su, s_reduce, s_sa) = if let Some(t) = row {
            let r = &self.batch.rows[t];
            (r.gu, r.sg, r.su, r.reduce, r.shexp_add)
        } else {
            (
                self.set_moe_gu,
                self.set_shexp_gate,
                self.set_shexp_up,
                self.set_moe_reduce,
                self.set_shexp_add,
            )
        };
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            ..Default::default()
        };
        unsafe {
            if !misses.is_empty() {
                if !self.use_arena {
                    let stg = if staging_second {
                        self.staging2.as_ref().ok_or("staging2 missing")?
                    } else {
                        self.staging.as_ref().ok_or("staging missing")?
                    };
                    let stride = self.layer_stride[l];
                    let span = exps.gate_bytes + exps.up_bytes + exps.down_bytes;
                    let mut copies: Vec<vk::BufferCopy> = Vec::with_capacity(misses.len());
                    for &(i, abs_slot, _e) in misses {
                        copies.push(vk::BufferCopy {
                            src_offset: i as u64 * stride,
                            dst_offset: abs_slot as u64,
                            size: span,
                        });
                    }
                    self.vk.device.cmd_copy_buffer(
                        cmd,
                        stg.buffer,
                        self.expert_buf.buffer,
                        &copies,
                    );
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                    // Routed experts continue below.
                } else {
                let [ag, au, ad] = self.arena_idx[l];
                let mut gc: Vec<vk::BufferCopy> = Vec::with_capacity(misses.len());
                let mut uc: Vec<vk::BufferCopy> = Vec::with_capacity(misses.len());
                let mut dc: Vec<vk::BufferCopy> = Vec::with_capacity(misses.len());
                for &(_i, abs_slot, e) in misses {
                    let e = e as u64;
                    let slot = abs_slot as u64;
                    gc.push(vk::BufferCopy {
                        src_offset: e * exps.gate_bytes,
                        dst_offset: slot,
                        size: exps.gate_bytes,
                    });
                    uc.push(vk::BufferCopy {
                        src_offset: e * exps.up_bytes,
                        dst_offset: slot + exps.gate_bytes,
                        size: exps.up_bytes,
                    });
                    dc.push(vk::BufferCopy {
                        src_offset: e * exps.down_bytes,
                        dst_offset: slot + exps.gate_bytes + exps.up_bytes,
                        size: exps.down_bytes,
                    });
                }
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.arena_bufs[ag].buffer,
                    self.expert_buf.buffer,
                    &gc,
                );
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.arena_bufs[au].buffer,
                    self.expert_buf.buffer,
                    &uc,
                );
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.arena_bufs[ad].buffer,
                    self.expert_buf.buffer,
                    &dc,
                );
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb], &[], &[],
                );
                }
            }
        }
        // Routed experts: gate/up (IQ2_S ty=1) + SiLU -> moe_h; down (IQ3_XXS ty=2) -> moe_part.
        let mut goff = [0u32; 8];
        let mut uoff = [0u32; 8];
        let mut doff = [0u32; 8];
        let mut scales = [0u32; 8];
        for i in 0..n_use {
            let base = chosen[i] as u32;
            goff[i] = base;
            uoff[i] = base + gb;
            doff[i] = base + gb + ub;
            scales[i] = ws[i].to_bits();
        }
        let mut pgu: Vec<u32> = Vec::with_capacity(20);
        pgu.extend_from_slice(&goff);
        pgu.extend_from_slice(&uoff);
        pgu.push(h);
        pgu.push(ff);
        pgu.push(self.tab_word);
        pgu.push(1); // IQ2_S
        self.kernels.moe_gate_up_iq.dispatch(self.vk, cmd, s_gu, &push_u32s(&pgu), [ff, n_use as u32, 1]);
        barrier(self.vk, cmd);
        let mut pdn: Vec<u32> = Vec::with_capacity(20);
        pdn.extend_from_slice(&doff);
        pdn.extend_from_slice(&scales);
        pdn.push(ff);
        pdn.push(h);
        pdn.push(self.tab_word);
        pdn.push(if exps.down_ty == GgmlType::IQ4_XS { 4 } else { 2 });
        self.kernels.moe_down_iq.dispatch(self.vk, cmd, self.set_moe_down, &push_u32s(&pdn), [h, n_use as u32, 1]);
        barrier(self.vk, cmd);
        self.kernels.moe_reduce_residual.dispatch(
            self.vk, cmd, s_reduce,
            &push_u32s(&[n_use as u32, h]),
            [h.div_ceil(64), 1, 1],
        );
        barrier(self.vk, cmd);
        if row.is_some() {
            // Batch chunks already added the shared expert in the batched
            // attention/router command (gate/up/down GEMMs over all rows).
            return Ok(());
        }
        // Shared expert: gate/up/silu/down on xn -> shared_out, then gated add to x.
        dispatch_gemv(self.vk, &self.kernels, cmd, s_sg, &lw.shexp_gate, 0)?;
        dispatch_gemv(self.vk, &self.kernels, cmd, s_su, &lw.shexp_up, 0)?;
        barrier(self.vk, cmd);
        dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_silu, p.shexp_ff as u32);
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_shexp_down, &lw.shexp_down, 0)?;
        barrier(self.vk, cmd);
        self.kernels.q35_shexp_add.dispatch(
            self.vk, cmd, s_sa,
            &push_u32s(&[lw.shexp_gate_vec, h]),
            [h.div_ceil(256), 1, 1],
        );
        barrier(self.vk, cmd);
        Ok(())
    }


    fn append_head(&self, cmd: vk::CommandBuffer) -> Result<(), String> {
        let h = self.p.hidden as u32;
        dispatch_rmsnorm(self.vk, &self.kernels.rmsnorm, cmd, self.set_rms, h, 1, h, 0, self.out_norm.off_f32, 0, self.p.eps);
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_lm, &self.out_w, 0)?;
        barrier(self.vk, cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd, self.logits.buffer, self.logits_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.cfg.vocab as u64 * 4 }],
            );
        }
        Ok(())
    }


    /// Batched attention/GDN + router for `m` tokens at layer `l` (positions
    /// `base_pos..base_pos+m`): residual rows in `batch.bx`, post-attention
    /// norm rows in `batch.bxn`, routed logits copied to `batch.brouter_host`.
    fn append_attn_router_batch(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        base_pos: u32,
        m_u: u32,
    ) -> Result<(), String> {
        let p = self.p;
        let h = p.hidden as u32;
        let lw = &self.layers[l];
        let b = &self.batch;
        dispatch_rmsnorm(
            self.vk, &self.kernels.rmsnorm, cmd, b.set_rms_b,
            h, m_u, h, 0, lw.attn_norm.off_f32, 0, p.eps,
        );
        barrier(self.vk, cmd);
        if lw.full {
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_qg, &lw.wq, m_u, 0)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_kraw, &lw.wk, m_u, 0)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_vraw, &lw.wv, m_u, 0)?;
            barrier(self.vk, cmd);
            let slot = l as u32 / p.full_interval as u32;
            let slot_base = slot * self.max_ctx * p.n_kv as u32 * p.hd as u32;
            let kv_n = (p.n_kv * p.hd) as u32;
            let kbase = slot_base + base_pos * kv_n;
            let pos_bits = (base_pos as f32).to_bits();
            self.kernels.q35_qprep.dispatch(
                self.vk, cmd, b.set_qprep,
                &push_u32s(&[
                    lw.q_norm, pos_bits, p.theta.to_bits(), p.eps.to_bits(),
                    p.n_head as u32, m_u,
                ]),
                [p.n_head as u32, 1, 1],
            );
            self.kernels.q35_kprep.dispatch(
                self.vk, cmd, b.set_kprep,
                &push_u32s(&[
                    lw.k_norm, kbase, pos_bits, p.theta.to_bits(), p.eps.to_bits(),
                    p.n_kv as u32, m_u,
                ]),
                [p.n_kv as u32, 1, 1],
            );
            self.kernels.q35_vstore.dispatch(
                self.vk, cmd, b.set_vstore,
                &push_u32s(&[kbase, kv_n, m_u]),
                [kv_n.div_ceil(64), 1, 1],
            );
            barrier(self.vk, cmd);
            let scale = 1.0 / (p.hd as f32).sqrt();
            self.kernels.q35_attn.dispatch(
                self.vk, cmd, b.set_attn,
                &push_u32s(&[
                    p.n_head as u32, p.n_kv as u32, p.hd as u32, base_pos,
                    slot_base, scale.to_bits(), m_u,
                ]),
                [p.n_head as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_o, &lw.wo, m_u, 0)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, b.set_add_proj, m_u * h);
            barrier(self.vk, cmd);
        } else {
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_qkv, &lw.wqkv, m_u, 0)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_z, &lw.wz, m_u, 0)?;
            self.kernels.gemm_f32.dispatch(
                self.vk, cmd, b.set_alpha,
                &push_u32s(&[
                    lw.walpha.off / 4, lw.walpha.in_dim, lw.walpha.out_dim, m_u,
                ]),
                [lw.walpha.out_dim.div_ceil(16), m_u.div_ceil(16), 1],
            );
            self.kernels.gemm_f32.dispatch(
                self.vk, cmd, b.set_beta,
                &push_u32s(&[
                    lw.wbeta.off / 4, lw.wbeta.in_dim, lw.wbeta.out_dim, m_u,
                ]),
                [lw.wbeta.out_dim.div_ceil(16), m_u.div_ceil(16), 1],
            );
            barrier(self.vk, cmd);
            let conv_off = l as u32 * self.conv_state_stride;
            let delta_off = l as u32 * self.delta_state_stride;
            self.kernels.q35_conv.dispatch(
                self.vk, cmd, b.set_conv,
                &push_u32s(&[
                    lw.ssm_conv, conv_off, p.conv_ch as u32, p.ssm_conv as u32, m_u,
                ]),
                [(p.conv_ch as u32).div_ceil(256), 1, 1],
            );
            barrier(self.vk, cmd);
            self.kernels.q35_delta.dispatch(
                self.vk, cmd, b.set_delta,
                &push_u32s(&[
                    delta_off, lw.ssm_dt, lw.ssm_a, p.eps.to_bits(),
                    p.ssm_groups as u32, p.ssm_rank as u32, p.ssm_state as u32, m_u,
                ]),
                [p.ssm_rank as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            self.kernels.q35_gnorm.dispatch(
                self.vk, cmd, b.set_gnorm,
                &push_u32s(&[
                    lw.ssm_norm, p.eps.to_bits(), p.ssm_rank as u32, p.ssm_head as u32, m_u,
                ]),
                [p.ssm_rank as u32, 1, 1],
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, b.set_ssm_out, &lw.ssm_out, m_u, 0)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, b.set_add_proj, m_u * h);
            barrier(self.vk, cmd);
        }
        dispatch_rmsnorm(
            self.vk, &self.kernels.rmsnorm, cmd, b.set_rms_b,
            h, m_u, h, 0, lw.post_norm.off_f32, 0, p.eps,
        );
        barrier(self.vk, cmd);
        self.kernels.gemm_f32.dispatch(
            self.vk, cmd, b.set_router,
            &push_u32s(&[lw.router, h, p.n_experts as u32, m_u]),
            [(p.n_experts as u32).div_ceil(16), m_u.div_ceil(16), 1],
        );
        barrier(self.vk, cmd);
        // Batched shared expert: gate/up/down GEMMs over all rows, SiLU, then
        // per-row sigmoid-gated residual add. Removes 3 GEMVs + SiLU per
        // token from the per-token MoE loop.
        dispatch_gemm(self.vk, &self.kernels, cmd, b.set_sg_b, &lw.shexp_gate, m_u, 0)?;
        dispatch_gemm(self.vk, &self.kernels, cmd, b.set_su_b, &lw.shexp_up, m_u, 0)?;
        barrier(self.vk, cmd);
        dispatch_silu(
            self.vk,
            &self.kernels.silu_mul,
            cmd,
            b.set_silu_b,
            m_u * p.shexp_ff as u32,
        );
        barrier(self.vk, cmd);
        dispatch_gemm(self.vk, &self.kernels, cmd, b.set_sd_b, &lw.shexp_down, m_u, 0)?;
        barrier(self.vk, cmd);
        for t in 0..m_u as usize {
            self.kernels.q35_shexp_add.dispatch(
                self.vk,
                cmd,
                b.rows[t].shexp_add,
                &push_u32s(&[lw.shexp_gate_vec, h]),
                [h.div_ceil(256), 1, 1],
            );
        }
        barrier(self.vk, cmd);
        // Copy routed logits to host.
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                b.brouter.buffer,
                b.brouter_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: m_u as u64 * p.n_experts as u64 * 4,
                }],
            );
        }
        Ok(())
    }

    /// Layer-major chunked prefill for up to MOE_BATCH_MAX tokens: batched
    /// attention/GDN/router per layer, then per-token MoE FFN in the same
    /// per-layer expert order as token-by-token (so the per-layer LRU cache
    /// contents and miss counts match the token path).
    fn forward_batch_chunk(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), String> {
        let p = self.p;
        let m = tokens.len();
        assert!(m > 0 && m <= MOE_BATCH_MAX);
        let h = p.hidden as u32;
        let m_u = m as u32;
        let base_pos = self.pos;
        for &t in tokens {
            if t >= self.cfg.vocab {
                return Err(format!("token id {t} >= vocab {}", self.cfg.vocab));
            }
        }
        let cmd = self.cmd;
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        let t_chunk = Instant::now();
        let mut t_attn = 0f64;
        let mut t_stage = 0f64;
        let mut t_ffn = 0f64;
        for l in 0..p.n_layer {
            let ts = Instant::now();
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            if l == 0 {
                for (i, &t) in tokens.iter().enumerate() {
                    let w_off = self.tok_embd.off + t * rb;
                    let o_off = (i as u32) * h;
                    match self.tok_embd.ty {
                        GgmlType::Q4_K => self.kernels.deq_q4k.dispatch(
                            self.vk, cmd, self.batch.set_deq,
                            &push_u32s(&[w_off, o_off, h]), [h / 256, 1, 1],
                        ),
                        GgmlType::Q6_K => self.kernels.deq_q6k.dispatch(
                            self.vk, cmd, self.batch.set_deq,
                            &push_u32s(&[w_off, o_off, h]), [h / 256, 1, 1],
                        ),
                        GgmlType::Q5_K => self.kernels.deq_q5k.dispatch(
                            self.vk, cmd, self.batch.set_deq,
                            &push_u32s(&[w_off, o_off, h, 0]), [h / 256, 1, 1],
                        ),
                        ty => {
                            return Err(format!(
                                "qwen35moe batch token_embd: unsupported type {}",
                                ty.name()
                            ))
                        }
                    }
                }
                barrier(self.vk, cmd);
            }
            self.append_attn_router_batch(cmd, l, base_pos, m_u)?;
            self.vk.end_cmd(cmd);
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            t_attn += ts.elapsed().as_secs_f64() * 1000.0;
            let mut routers = vec![0f32; m * p.n_experts];
            unsafe {
                std::ptr::copy_nonoverlapping(
                    self.batch.brouter_ptr as *const f32,
                    routers.as_mut_ptr(),
                    m * p.n_experts,
                );
            }
            let mut sel_ids: Vec<Vec<u32>> = Vec::with_capacity(m);
            let mut sel_ws: Vec<Vec<f32>> = Vec::with_capacity(m);
            for t in 0..m {
                let row = &routers[t * p.n_experts..(t + 1) * p.n_experts];
                let (ids, ws) = topk_softmax(row, p.n_used)?;
                sel_ids.push(ids);
                sel_ws.push(ws);
            }
            // Grouped routed MoE (arena path): group tokens by expert, DMA each
            // unique miss once, reuse each weight row across up to 4 members,
            // one submit per layer/chunk. Falls back to the per-token path
            // when arena/grouping is disabled.
            let grouped = self.group_enabled && self.use_arena && m > 1;
            let mut did_group = false;
            if grouped {
                let ts = Instant::now();
                let plan = self.plan_grouped_moe(l, &sel_ids, &sel_ws)?;
                t_stage += ts.elapsed().as_secs_f64() * 1000.0;
                if let Some(plan) = plan {
                    let ts = Instant::now();
                    self.vk.reset_cmd(cmd);
                    self.vk.begin_cmd(cmd);
                    self.upload_group_plan(&plan);
                    self.record_grouped_moe(cmd, l, &plan)?;
                    self.vk.end_cmd(cmd);
                    self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                    t_ffn += ts.elapsed().as_secs_f64() * 1000.0;
                    did_group = true;
                }
            }
            if !did_group {
                let mut chosen_all: Vec<Vec<usize>> = Vec::with_capacity(m);
                let mut misses_all: Vec<Vec<(usize, usize, u32)>> = Vec::with_capacity(m);
                let ts = Instant::now();
                let (c0, m0) = self.stage_experts(l, &sel_ids[0], false)?;
                t_stage += ts.elapsed().as_secs_f64() * 1000.0;
                chosen_all.push(c0);
                misses_all.push(m0);
                let mut cur_second = false;
                for t in 0..m {
                    let ts = Instant::now();
                    self.vk.reset_cmd(cmd);
                    self.vk.begin_cmd(cmd);
                    self.append_ffn(
                        cmd, l, &chosen_all[t], &sel_ws[t], &misses_all[t], cur_second, Some(t),
                    )?;
                    self.vk.end_cmd(cmd);
                    self.vk.submit_async(self.vk.compute.handle, cmd, self.fence);
                    if t + 1 < m {
                        let ts2 = Instant::now();
                        let (c, ms) = self.stage_experts(l, &sel_ids[t + 1], !cur_second)?;
                        t_stage += ts2.elapsed().as_secs_f64() * 1000.0;
                        chosen_all.push(c);
                        misses_all.push(ms);
                    }
                    self.vk.wait_fence(self.fence);
                    t_ffn += ts.elapsed().as_secs_f64() * 1000.0;
                    cur_second = !cur_second;
                }
            }
        }
        if std::env::var("QWEN35MOE_PROF").is_ok() {
            eprintln!(
                "[qwen35moe] batch m={} pos={} total={:.1} attn={:.1} stage={:.1} ffn={:.1} ms",
                m,
                base_pos,
                t_chunk.elapsed().as_secs_f64() * 1000.0,
                t_attn,
                t_stage,
                t_ffn
            );
        }
        self.pos += m_u;
        if want_logits {
            let row_off = (m - 1) as u64 * h as u64 * 4;
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            moe_dev_copy(self.vk, cmd, &self.batch.bx, row_off, &self.x, 0, h as u64 * 4);
            self.append_head(cmd)?;
            self.vk.end_cmd(cmd);
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        }
        Ok(())
    }

    fn forward_token(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        let p = self.p;
        if self.pos >= self.max_ctx {
            return Err(format!("context limit {} reached; raise --ctx", self.max_ctx));
        }
        if token >= self.cfg.vocab {
            return Err(format!("token id {token} >= vocab {}", self.cfg.vocab));
        }
        let pos = self.pos;
        if self.mtp_active {
            self.mtp_forward(pos, token, false, false)?;
        }
        let t_tok = Instant::now();
        let h0 = self.hits;
        let m0 = self.misses;
        let cmd = self.cmd;
        // Command 1: embedding row + layer 0 attention + router 0 readback.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.dispatch_deq_row(cmd, self.tok_embd.off + token * rb, p.hidden as u32)?;
        barrier(self.vk, cmd);
        self.append_attn_router(cmd, 0, pos)?;
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let mut router = self.read_router();
        // One submit per layer: FFN(l) + attention(l+1) + router(l+1) (or head).
        for l in 0..p.n_layer {
            let (ids, ws) = topk_softmax(&router, p.n_used)?;
            let (chosen, misses) = self.stage_experts(l, &ids, false)?;
            let cmd = self.cmd;
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.append_ffn(cmd, l, &chosen, &ws, &misses, false, None)?;
            if l + 1 == p.n_layer {
                if self.mtp_active {
                    if let Some(m) = self.mtp.as_ref() {
                        let h = p.hidden as u32;
                        dispatch_rmsnorm(
                            self.vk,
                            &self.kernels.rmsnorm,
                            cmd,
                            m.set_pending_norm,
                            h,
                            1,
                            h,
                            0,
                            self.out_norm.off_f32,
                            0,
                            p.eps,
                        );
                        barrier(self.vk, cmd);
                    }
                }
                if want_logits {
                    self.append_head(cmd)?;
                }
            } else {
                self.append_attn_router(cmd, l + 1, pos)?;
            }
            self.vk.end_cmd(cmd);
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            if l + 1 < p.n_layer {
                router = self.read_router();
            }
        }
        self.pos += 1;
        if std::env::var("QWEN35MOE_CACHE_DEBUG").is_ok() {
            eprintln!(
                "[qwen35moe] pos={pos} {:.1} ms; experts hits={} misses={} ({:.0}% hit)",
                t_tok.elapsed().as_secs_f64() * 1000.0,
                self.hits - h0,
                self.misses - m0,
                if self.hits + self.misses > 0 {
                    100.0 * self.hits as f64 / (self.hits + self.misses) as f64
                } else {
                    0.0
                }
            );
        }
        Ok(())
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if self.pos as usize + prompt.len() > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens) + pos {} exceeds context limit {}; raise --ctx",
                prompt.len(), self.pos, self.max_ctx
            ));
        }
        let n = prompt.len();
        let batch_on = std::env::var("INF_Q35MOE_BATCH")
            .map(|v| v != "0")
            .unwrap_or(true);
        if batch_on && !self.mtp_active && n > 1 {
            let mut i = 0usize;
            while i < n {
                let end = (i + MOE_BATCH_MAX).min(n);
                self.forward_batch_chunk(&prompt[i..end], end == n)?;
                i = end;
            }
            return Ok(());
        }
        for (i, &t) in prompt.iter().enumerate() {
            self.forward_token(t, i + 1 == n)?;
        }
        Ok(())
    }

    /// Prefill while saving full state snapshots after the selected token
    /// counts (`snap_after`, 1-based counts within `prompt`); see
    /// `Qwen35Engine::prefill_with_snapshots`.
    pub fn prefill_with_snapshots(
        &mut self,
        prompt: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if self.pos as usize + prompt.len() > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens) + pos {} exceeds context limit {}; raise --ctx",
                prompt.len(), self.pos, self.max_ctx
            ));
        }
        let n = prompt.len();
        let batch_on = std::env::var("INF_Q35MOE_BATCH")
            .map(|v| v != "0")
            .unwrap_or(true);
        if batch_on && !self.mtp_active && n > 1 {
            let mut pts: Vec<usize> = snap_after
                .iter()
                .copied()
                .filter(|&s| s > 0 && s < n)
                .collect();
            pts.sort_unstable();
            pts.dedup();
            let mut out = Vec::new();
            let mut i = 0usize;
            for &s in &pts {
                while i < s {
                    let end = (i + MOE_BATCH_MAX).min(s);
                    self.forward_batch_chunk(&prompt[i..end], false)?;
                    i = end;
                }
                let ts = std::time::Instant::now();
                let data = self.snapshot_state()?;
                if std::env::var("INF_SNAP_DEBUG").is_ok() {
                    eprintln!(
                        "[snap] qwen35moe prefill snapshot pos={} {:.1} ms ({} bytes)",
                        self.pos,
                        ts.elapsed().as_secs_f64() * 1000.0,
                        data.len()
                    );
                }
                out.push((self.pos, data));
            }
            while i < n {
                let end = (i + MOE_BATCH_MAX).min(n);
                self.forward_batch_chunk(&prompt[i..end], end == n)?;
                i = end;
            }
            return Ok(out);
        }
        let mut out = Vec::new();
        for (i, &t) in prompt.iter().enumerate() {
            let processed = i + 1;
            self.forward_token(t, processed == n)?;
            if processed < n && snap_after.contains(&processed) {
                let ts = std::time::Instant::now();
                let data = self.snapshot_state()?;
                if std::env::var("INF_SNAP_DEBUG").is_ok() {
                    eprintln!(
                        "[snap] qwen35moe prefill snapshot pos={} {:.1} ms ({} bytes)",
                        self.pos,
                        ts.elapsed().as_secs_f64() * 1000.0,
                        data.len()
                    );
                }
                out.push((self.pos, data));
            }
        }
        Ok(out)
    }

    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        self.forward_token(token, true)
    }
}
