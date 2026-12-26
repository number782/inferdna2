//! Vulkan engine for the `qwen35` dense hybrid architecture (Qwen3.5).
//!
//! Token-by-token decode + batched prompt prefill (`forward_batch`, up to 16
//! tokens; `INF_Q35_BATCH=0` restores token-by-token) and optional native MTP
//! drafting (`--spec mtp`, `blk.N.nextn.*`). Reuses the existing generic
//! kernels for RMsNorm, GEMV, SiLU-mul, residual-add and embedding row dequant;
//! new shaders cover the hybrid parts:
//!   - full attention every `full_attention_interval` layers: joint Q+gate
//!     projection split per head, q/k RMSNorm, partial NEOX RoPE on 64 dims,
//!     GQA (16/4 x 256), f32 KV cache, two-pass decode attention, sigmoid gate;
//!   - Gated DeltaNet layers: conv1d (k=4) + SiLU with per-channel state, L2
//!     normalized q/k, sigmoid beta, softplus(alpha+dt)*ssm_a decay, delta rule
//!     over a 32x128x128 state, gated RMSNorm, ssm_out.
//! MTP block is executed for `--spec mtp` only; snapshots are disabled while
//! MTP is active.

use ash::vk;

use inferdna2_gguf::{GgmlType, Gguf};
use inferdna2_kernels::FwdKernels;
use inferdna2_model::ModelConfig;
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s};

use super::{
    MatRef, NormRef, alloc_bytes, alloc_f32, barrier, dispatch_add, dispatch_gemm,
    dispatch_gemv, dispatch_rmsnorm, dispatch_silu, mat, mk_set, norm, restore_state_impl,
    row_bytes, snapshot_state_impl, upload_bytes, KvFormat,
};

#[derive(Clone, Copy)]
struct Params {
    n_layer: usize,
    hidden: usize,
    ffn: usize,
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
}

#[derive(Clone)]
struct Layer {
    full: bool,
    attn_norm: NormRef,
    post_norm: NormRef,
    ffn_gate: MatRef,
    ffn_up: MatRef,
    ffn_down: MatRef,
    // full-attention layer
    wq: MatRef,
    wk: MatRef,
    wv: MatRef,
    wo: MatRef,
    q_norm_f32: u32,
    k_norm_f32: u32,
    // Gated DeltaNet layer
    wqkv: MatRef,
    wz: MatRef,
    walpha: MatRef,
    wbeta: MatRef,
    ssm_conv_f32: u32,
    ssm_dt_f32: u32,
    ssm_a_f32: u32,
    ssm_norm_f32: u32,
    ssm_out: MatRef,
}

fn f32_word(g: &Gguf, name: &str) -> Result<u32, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 {
        return Err(format!("tensor '{name}': expected F32, got {}", t.ty.name()));
    }
    if t.offset % 4 != 0 {
        return Err(format!("tensor '{name}': offset {} not 4-byte aligned", t.offset));
    }
    if t.offset / 4 > u32::MAX as u64 {
        return Err(format!("tensor '{name}': offset exceeds 32-bit f32 index"));
    }
    Ok((t.offset / 4) as u32)
}

/// F32 matrix ref: `MatRef.off` is an f32-element offset (gemv_f32 indexes
/// W as float[]), unlike quantized mats whose off is a byte offset.
fn mat_f32(g: &Gguf, name: &str) -> Result<MatRef, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 || t.dims.len() != 2 || t.offset % 4 != 0 {
        return Err(format!("tensor '{name}': expected 2-D F32 at 4-byte alignment"));
    }
    if t.offset / 4 > u32::MAX as u64 {
        return Err(format!("tensor '{name}': offset exceeds 32-bit f32 index"));
    }
    Ok(MatRef {
        off: (t.offset / 4) as u32,
        ty: t.ty,
        in_dim: t.dims[0] as u32,
        out_dim: t.dims[1] as u32,
    })
}

/// Maximum tokens per batched qwen35 dense forward. Round 136: raised 16 -> 64
/// so prefill reads layer weights once per 64 tokens (the int8-dot GEMM tiles
/// 16 tokens x 128 rows per WG and shares weights across token blocks through
/// L2); `INF_Q35_BATCH` can lower it (0 = token-by-token) and
/// `INF_Q35_GEMM_FAST=0` restores the old 16x64 f32 tile kernels.
const BATCH_MAX: usize = 64;

/// Buffers + descriptor sets for the batched dense forward (`forward_batch`).
/// All buffers are kept alive in `keep`; descriptor sets only hold Vulkan
/// handles.
struct Batch {
    keep: Vec<Buffer>,
    bx: Buffer,
    bxn: Buffer,
    bqkv: Buffer,
    bconv: Buffer,
    balpha: Buffer,
    bbeta: Buffer,
    bdelta: Buffer,
    blogits: Buffer,
    blogits_host: Buffer,
    set_deq: vk::DescriptorSet,
    set_rms_b: vk::DescriptorSet,
    set_rms_last: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_add_down: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_qg: vk::DescriptorSet,
    set_kraw: vk::DescriptorSet,
    set_vraw: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_qkv: vk::DescriptorSet,
    set_z: vk::DescriptorSet,
    set_alpha: vk::DescriptorSet,
    set_beta: vk::DescriptorSet,
    set_ssm_out: vk::DescriptorSet,
    set_ffn_gate: vk::DescriptorSet,
    set_ffn_up: vk::DescriptorSet,
    set_ffn_down: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_conv: vk::DescriptorSet,
    set_delta: vk::DescriptorSet,
    set_gnorm: vk::DescriptorSet,
    set_lm_b: vk::DescriptorSet,
}

impl Batch {
    #[allow(clippy::too_many_arguments)]
    fn new(
        vk: &Vulkan,
        kernels: &FwdKernels,
        weights: &Buffer,
        kcache: &Buffer,
        vcache: &Buffer,
        conv_state: &Buffer,
        delta_state: &Buffer,
        xn: &Buffer,
        p: &Params,
        hidden: usize,
        ffn: usize,
        conv_ch: usize,
        value_dim: usize,
        vocab: usize,
    ) -> Result<Self, String> {
        let m = BATCH_MAX;
        let n_head = p.n_head;
        let n_kv = p.n_kv;
        let hd = p.hd;
        let f = |n: usize| -> Result<Buffer, String> { alloc_f32(vk, (m * n) as u64, false) };
        let bx = f(hidden)?;
        let bxn = f(hidden)?;
        let bproj = f(hidden)?;
        let bdown = f(hidden)?;
        let bqg = f(n_head * hd * 2)?;
        let bkraw = f(n_kv * hd)?;
        let bvraw = f(n_kv * hd)?;
        let bqn = f(n_head * hd)?;
        let bgate = f(n_head * hd)?;
        let battn = f(n_head * hd)?;
        let bqkv = f(conv_ch)?;
        let bz = f(value_dim)?;
        let balpha = f(p.ssm_rank)?;
        let bbeta = f(p.ssm_rank)?;
        let bconv = f(conv_ch)?;
        let bdelta = f(value_dim)?;
        let bgn = f(value_dim)?;
        let bffn_gate = f(ffn)?;
        let bffn_up = f(ffn)?;
        let bgu = f(ffn)?;
        let set_deq = mk_set(vk, &kernels.deq_q6k, &[(weights, 0), (&bx, 0)]);
        let set_rms_b = mk_set(vk, &kernels.rmsnorm, &[(&bx, 0), (weights, 0), (&bxn, 0)]);
        let set_rms_last = mk_set(vk, &kernels.rmsnorm, &[(&bx, 0), (weights, 0), (xn, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&bx, 0), (&bproj, 0)]);
        let set_add_down = mk_set(vk, &kernels.add, &[(&bx, 0), (&bdown, 0)]);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&bffn_gate, 0), (&bffn_up, 0), (&bgu, 0)]);
        let g = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_q6k, &[(weights, 0), (x, 0), (o, 0)]);
        let set_qg = g(&bxn, &bqg);
        let set_kraw = g(&bxn, &bkraw);
        let set_vraw = g(&bxn, &bvraw);
        let set_o = g(&battn, &bproj);
        let set_qkv = g(&bxn, &bqkv);
        let set_z = g(&bxn, &bz);
        let set_alpha = mk_set(vk, &kernels.gemm_f32, &[(weights, 0), (&bxn, 0), (&balpha, 0)]);
        let set_beta = mk_set(vk, &kernels.gemm_f32, &[(weights, 0), (&bxn, 0), (&bbeta, 0)]);
        let set_ssm_out = g(&bgn, &bproj);
        let set_ffn_gate = g(&bxn, &bffn_gate);
        let set_ffn_up = g(&bxn, &bffn_up);
        let set_ffn_down = g(&bgu, &bdown);
        let set_qprep = mk_set(vk, &kernels.q35_qprep, &[(weights, 0), (&bqg, 0), (&bqn, 0), (&bgate, 0)]);
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(weights, 0), (&bkraw, 0), (kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&bvraw, 0), (vcache, 0)]);
        let set_attn = mk_set(
            vk,
            &kernels.q35_attn,
            &[(&bqn, 0), (&bgate, 0), (kcache, 0), (vcache, 0), (&battn, 0)],
        );
        let set_conv = mk_set(vk, &kernels.q35_conv, &[(weights, 0), (&bqkv, 0), (conv_state, 0), (&bconv, 0)]);
        let set_delta = mk_set(
            vk,
            &kernels.q35_delta,
            &[(weights, 0), (&bconv, 0), (&balpha, 0), (&bbeta, 0), (delta_state, 0), (&bdelta, 0)],
        );
        let set_gnorm = mk_set(
            vk,
            &kernels.q35_gnorm,
            &[(&bdelta, 0), (&bz, 0), (weights, 0), (&bgn, 0)],
        );
        let blogits = alloc_f32(vk, (BATCH_MAX * vocab) as u64, false)?;
        let blogits_host = alloc_f32(vk, (BATCH_MAX * vocab) as u64, true)?;
        let set_lm_b = mk_set(vk, &kernels.gemv_q6k, &[(weights, 0), (&bxn, 0), (&blogits, 0)]);
        let keep = vec![
            bproj, bdown, bqg, bkraw, bvraw, bqn, bgate, battn, bz, bgn, bffn_gate,
            bffn_up, bgu,
        ];
        Ok(Self {
            keep,
            bx,
            bxn,
            bqkv,
            bconv,
            balpha,
            bbeta,
            bdelta,
            blogits,
            blogits_host,
            set_deq,
            set_rms_b,
            set_rms_last,
            set_add_proj,
            set_add_down,
            set_silu,
            set_qg,
            set_kraw,
            set_vraw,
            set_o,
            set_qkv,
            set_z,
            set_alpha,
            set_beta,
            set_ssm_out,
            set_ffn_gate,
            set_ffn_up,
            set_ffn_down,
            set_qprep,
            set_kprep,
            set_vstore,
            set_attn,
            set_conv,
            set_delta,
            set_gnorm,
            set_lm_b,
        })
    }
}

struct VerifyState {
    base: u32,
    drafts: Vec<u32>,
}

struct MtpWeights {
    eh: MatRef,
    enorm: NormRef,
    hnorm: NormRef,
    head_norm: NormRef,
    attn_norm: NormRef,
    post_norm: NormRef,
    q: MatRef,
    k: MatRef,
    v: MatRef,
    o: MatRef,
    q_norm: u32,
    k_norm: u32,
    ffn_gate: MatRef,
    ffn_up: MatRef,
    ffn_down: MatRef,
}

/// Dense qwen35 MTP block (`blk.N.nextn.*` + `blk.N.*` decoder layer), its own
/// f32 K/V cache, target-hidden pending row, and chain hidden output.
struct Mtp {
    w: MtpWeights,
    keep: Vec<Buffer>,
    en: Buffer,
    hn: Buffer,
    cat: Buffer,
    logits: Buffer,
    pending: Buffer,
    pending_save: Buffer,
    hidden: Buffer,
    logits_host: Buffer,
    set_zero_pending: vk::DescriptorSet,
    set_deq: vk::DescriptorSet,
    set_enorm: vk::DescriptorSet,
    set_hnorm_p: vk::DescriptorSet,
    set_hnorm_c: vk::DescriptorSet,
    set_eh: vk::DescriptorSet,
    set_rms: vk::DescriptorSet,
    set_q: vk::DescriptorSet,
    set_k: vk::DescriptorSet,
    set_v: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_ffn_gate: vk::DescriptorSet,
    set_ffn_up: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_ffn_down: vk::DescriptorSet,
    set_add_down: vk::DescriptorSet,
    set_head_norm: vk::DescriptorSet,
    set_head: vk::DescriptorSet,
}

impl Mtp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        g: &Gguf,
        n_layer: usize,
        p: &Params,
        vocab: u32,
        max_ctx: u32,
        vk: &Vulkan,
        kernels: &FwdKernels,
        weights: &Buffer,
    ) -> Result<Option<Self>, String> {
        let pre = format!("blk.{n_layer}.");
        if g.tensor(&format!("{pre}nextn.eh_proj.weight")).is_none() {
            return Ok(None);
        }
        let need_mat = |name: &str| -> Result<MatRef, String> {
            let m = mat(g, &format!("{pre}{name}"))?;
            let ok = matches!(
                m.ty,
                GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K | GgmlType::Q8_0
            );
            if !ok {
                return Err(format!(
                    "{pre}{name}: quant type {} unsupported by MTP",
                    m.ty.name()
                ));
            }
            let _ = row_bytes(m.ty, m.in_dim)?;
            Ok(m)
        };
        let w = MtpWeights {
            eh: need_mat("nextn.eh_proj.weight")?,
            enorm: norm(g, &format!("{pre}nextn.enorm.weight"))?,
            hnorm: norm(g, &format!("{pre}nextn.hnorm.weight"))?,
            head_norm: norm(g, &format!("{pre}nextn.shared_head_norm.weight"))?,
            attn_norm: norm(g, &format!("{pre}attn_norm.weight"))?,
            post_norm: norm(g, &format!("{pre}post_attention_norm.weight"))?,
            q: need_mat("attn_q.weight")?,
            k: need_mat("attn_k.weight")?,
            v: need_mat("attn_v.weight")?,
            o: need_mat("attn_output.weight")?,
            q_norm: f32_word(g, &format!("{pre}attn_q_norm.weight"))?,
            k_norm: f32_word(g, &format!("{pre}attn_k_norm.weight"))?,
            ffn_gate: need_mat("ffn_gate.weight")?,
            ffn_up: need_mat("ffn_up.weight")?,
            ffn_down: need_mat("ffn_down.weight")?,
        };
        let hidden = p.hidden;
        let ffn = p.ffn;
        let n_head = p.n_head;
        let n_kv = p.n_kv;
        let hd = p.hd;
        if w.eh.in_dim as usize != 2 * hidden || w.eh.out_dim as usize != hidden {
            return Err(format!(
                "{pre}nextn.eh_proj.weight: shape {}x{} != {}x{}",
                w.eh.in_dim, w.eh.out_dim, 2 * hidden, hidden
            ));
        }
        if w.q.out_dim as usize != n_head * hd * 2
            || w.k.out_dim as usize != n_kv * hd
            || w.v.out_dim as usize != n_kv * hd
            || w.o.in_dim as usize != n_head * hd
            || w.o.out_dim as usize != hidden
        {
            return Err(format!("{pre}: MTP attention weight shape mismatch"));
        }
        if w.ffn_gate.out_dim as usize != ffn
            || w.ffn_up.out_dim as usize != ffn
            || w.ffn_down.in_dim as usize != ffn
            || w.ffn_down.out_dim as usize != hidden
        {
            return Err(format!("{pre}: MTP FFN weight shape mismatch"));
        }
        let f = |n: usize| -> Result<Buffer, String> { alloc_f32(vk, n as u64, false) };
        let e = f(hidden)?;
        let en = f(hidden)?;
        let hn = f(hidden)?;
        let cat = f(2 * hidden)?;
        let x = f(hidden)?;
        let xn = f(hidden)?;
        let qg = f(n_head * hd * 2)?;
        let kraw = f(n_kv * hd)?;
        let vraw = f(n_kv * hd)?;
        let qn = f(n_head * hd)?;
        let gate = f(n_head * hd)?;
        let attn = f(n_head * hd)?;
        let proj = f(hidden)?;
        let fg = f(ffn)?;
        let fu = f(ffn)?;
        let gu = f(ffn)?;
        let down = f(hidden)?;
        let hidden_out = f(hidden)?;
        let pending = f(hidden)?;
        let pending_save = f(hidden)?;
        let logits = f(vocab as usize)?;
        let logits_host = alloc_f32(vk, vocab as u64, true)?;
        let kv_elems = max_ctx.max(1) as usize * n_kv * hd;
        let kcache = f(kv_elems)?;
        let vcache = f(kv_elems)?;
        let gset = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_q6k, &[(weights, 0), (x, 0), (o, 0)]);
        let set_zero_pending = mk_set(vk, &kernels.zero_f32, &[(&pending, 0)]);
        let set_deq = mk_set(vk, &kernels.deq_q6k, &[(weights, 0), (&e, 0)]);
        let set_enorm = mk_set(vk, &kernels.rmsnorm, &[(&e, 0), (weights, 0), (&en, 0)]);
        let set_hnorm_p = mk_set(vk, &kernels.rmsnorm, &[(&pending, 0), (weights, 0), (&hn, 0)]);
        let set_hnorm_c = mk_set(vk, &kernels.rmsnorm, &[(&hidden_out, 0), (weights, 0), (&hn, 0)]);
        let set_eh = gset(&cat, &x);
        let set_rms = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (weights, 0), (&xn, 0)]);
        let set_q = gset(&xn, &qg);
        let set_k = gset(&xn, &kraw);
        let set_v = gset(&xn, &vraw);
        let set_o = gset(&attn, &proj);
        let set_qprep = mk_set(vk, &kernels.q35_qprep, &[(weights, 0), (&qg, 0), (&qn, 0), (&gate, 0)]);
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(weights, 0), (&kraw, 0), (&kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&vraw, 0), (&vcache, 0)]);
        let set_attn = mk_set(
            vk,
            &kernels.q35_attn,
            &[(&qn, 0), (&gate, 0), (&kcache, 0), (&vcache, 0), (&attn, 0)],
        );
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x, 0), (&proj, 0)]);
        let set_ffn_gate = gset(&xn, &fg);
        let set_ffn_up = gset(&xn, &fu);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&fg, 0), (&fu, 0), (&gu, 0)]);
        let set_ffn_down = gset(&gu, &down);
        let set_add_down = mk_set(vk, &kernels.add, &[(&x, 0), (&down, 0)]);
        let set_head_norm = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (weights, 0), (&hidden_out, 0)]);
        let set_head = gset(&hidden_out, &logits);
        let keep = vec![
            e, x, xn, qg, kraw, vraw, qn, gate, attn, proj, fg, fu, gu, down, kcache, vcache,
        ];
        Ok(Some(Self {
            w,
            keep,
            en,
            hn,
            cat,
            logits,
            pending,
            pending_save,
            hidden: hidden_out,
            logits_host,
            set_zero_pending,
            set_deq,
            set_enorm,
            set_hnorm_p,
            set_hnorm_c,
            set_eh,
            set_rms,
            set_q,
            set_k,
            set_v,
            set_o,
            set_qprep,
            set_kprep,
            set_vstore,
            set_attn,
            set_add_proj,
            set_ffn_gate,
            set_ffn_up,
            set_silu,
            set_ffn_down,
            set_add_down,
            set_head_norm,
            set_head,
        }))
    }
}

/// Device-to-device copy with compute<->transfer barriers (safe to intersperse
/// with dispatches in the same command buffer).
fn dev_copy(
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

/// Per-token GDN state checkpoints for verify rollback without replay:
/// 16 slots (slot t = state after t verified tokens) for GDN layers only.
struct Ckpt {
    conv: Buffer,
    delta: Buffer,
    set_conv: vk::DescriptorSet,
    set_delta: vk::DescriptorSet,
    set_restore: vk::DescriptorSet,
}

pub struct Qwen35Engine {
    vk: &'static Vulkan,
    cfg: ModelConfig,
    p: Params,
    kernels: FwdKernels,
    batch: Batch,
    mtp: Option<Mtp>,
    mtp_active: bool,
    /// Round 136: use the int8-dot GEMV kernels for the dense decode path
    /// (`INF_Q35_INT8=0` restores the f32 GEMV kernels).
    i8_gemv: bool,
    /// Round 136: fuse the residual adds into the following RMSNorm
    /// (`INF_Q35_ADDNORM=0` restores separate add_inplace + rmsnorm; results
    /// are bitwise identical).
    addnorm: bool,
    layers: Vec<Layer>,
    max_ctx: u32,
    pos: u32,
    tok_embd: MatRef,
    out_norm: NormRef,
    weights: Buffer,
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
    ffn_gate: Buffer,
    ffn_up: Buffer,
    gu: Buffer,
    down: Buffer,
    logits: Buffer,
    logits_host: Buffer,
    logits_host_ptr: *mut u8,
    // state
    kcache: Buffer,
    vcache: Buffer,
    conv_state: Buffer,
    delta_state: Buffer,
    conv_state_stride: u32,
    delta_state_stride: u32,
    // descriptor sets
    set_rms_xn: vk::DescriptorSet,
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
    set_ffn_gate: vk::DescriptorSet,
    set_ffn_up: vk::DescriptorSet,
    set_ffn_down: vk::DescriptorSet,
    set_lm: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_add_down: vk::DescriptorSet,
    set_addnorm_proj: vk::DescriptorSet,
    set_addnorm_down: vk::DescriptorSet,
    set_qprep: vk::DescriptorSet,
    set_kprep: vk::DescriptorSet,
    set_vstore: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    set_conv: vk::DescriptorSet,
    set_delta: vk::DescriptorSet,
    set_gnorm: vk::DescriptorSet,
    set_zero_conv: vk::DescriptorSet,
    set_zero_delta: vk::DescriptorSet,
    conv_bak: Buffer,
    delta_bak: Buffer,
    ckpt: Option<Ckpt>,
    gdn_layers: Vec<usize>,
    gdn_index: Vec<usize>,
    verify: Option<VerifyState>,
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap_buf: Buffer,
}

impl Qwen35Engine {
    pub fn new(vk: &'static Vulkan, g: &Gguf, max_ctx: u32) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(g)?;
        let gguf = g;
        if cfg.arch != "qwen35" {
            return Err(format!("Qwen35Engine handles arch qwen35 only (got {})", cfg.arch));
        }
        let ku = |k: &str| -> Result<usize, String> {
            g.get_u32(&format!("qwen35.{k}"))
                .map(|x| x as usize)
                .ok_or_else(|| format!("missing qwen35.{k}"))
        };
        let hidden = cfg.hidden as usize;
        let ffn = cfg.ffn as usize;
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
        // Kernel assumptions (checked early with clear errors):
        // - full attention shaders: head_dim 256, q+gate stride 512
        // - delta/gnorm shaders: state/head dim 128, 128 threads
        if hd != 256 {
            return Err(format!(
                "qwen35 Vulkan engine: head_dim {hd} unsupported (kernels assume 256)"
            ));
        }
        if ssm_state != 128 || ssm_head != 128 {
            return Err(format!(
                "qwen35 Vulkan engine: ssm state/head {ssm_state}/{ssm_head} unsupported (kernels assume 128)"
            ));
        }
        if cfg.n_layers as usize != cfg.n_layers as usize || full_interval == 0 {
            return Err("qwen35 Vulkan engine: bad layer count/interval".into());
        }
        let n_layer = cfg.n_layers as usize;
        let p = Params {
            n_layer,
            hidden,
            ffn,
            n_head,
            n_kv,
            hd,
            eps: cfg.rms_eps,
            theta: cfg.rope_theta,
            full_interval,
            ssm_conv,
            ssm_state,
            ssm_groups,
            ssm_rank,
            ssm_head,
            key_dim,
            value_dim,
            conv_ch,
        };
        // Resolve tensor refs.
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let full = (l + 1) % full_interval == 0;
            let pre = format!("blk.{l}.");
            let mut layer = Layer {
                full,
                attn_norm: norm(g, &format!("{pre}attn_norm.weight"))?,
                post_norm: norm(g, &format!("{pre}post_attention_norm.weight"))?,
                ffn_gate: mat(g, &format!("{pre}ffn_gate.weight"))?,
                ffn_up: mat(g, &format!("{pre}ffn_up.weight"))?,
                ffn_down: mat(g, &format!("{pre}ffn_down.weight"))?,
                wq: mat(g, "token_embd.weight")?,
                wk: mat(g, "token_embd.weight")?,
                wv: mat(g, "token_embd.weight")?,
                wo: mat(g, "token_embd.weight")?,
                q_norm_f32: 0,
                k_norm_f32: 0,
                wqkv: mat(g, "token_embd.weight")?,
                wz: mat(g, "token_embd.weight")?,
                walpha: mat(g, "token_embd.weight")?,
                wbeta: mat(g, "token_embd.weight")?,
                ssm_conv_f32: 0,
                ssm_dt_f32: 0,
                ssm_a_f32: 0,
                ssm_norm_f32: 0,
                ssm_out: mat(g, "token_embd.weight")?,
            };
            if full {
                layer.wq = mat(g, &format!("{pre}attn_q.weight"))?;
                layer.wk = mat(g, &format!("{pre}attn_k.weight"))?;
                layer.wv = mat(g, &format!("{pre}attn_v.weight"))?;
                layer.wo = mat(g, &format!("{pre}attn_output.weight"))?;
                layer.q_norm_f32 = f32_word(g, &format!("{pre}attn_q_norm.weight"))?;
                layer.k_norm_f32 = f32_word(g, &format!("{pre}attn_k_norm.weight"))?;
                if layer.wq.out_dim as usize != n_head * hd * 2
                    || layer.wk.out_dim as usize != n_kv * hd
                    || layer.wv.out_dim as usize != n_kv * hd
                    || layer.wo.out_dim as usize != hidden
                {
                    return Err(format!("blk.{l}: full-attention weight shape mismatch"));
                }
            } else {
                layer.wqkv = mat(g, &format!("{pre}attn_qkv.weight"))?;
                layer.wz = mat(g, &format!("{pre}attn_gate.weight"))?;
                layer.walpha = mat_f32(g, &format!("{pre}ssm_alpha.weight"))?;
                layer.wbeta = mat_f32(g, &format!("{pre}ssm_beta.weight"))?;
                layer.ssm_conv_f32 = f32_word(g, &format!("{pre}ssm_conv1d.weight"))?;
                layer.ssm_dt_f32 = f32_word(g, &format!("{pre}ssm_dt.bias"))?;
                layer.ssm_a_f32 = f32_word(g, &format!("{pre}ssm_a"))?;
                layer.ssm_norm_f32 = f32_word(g, &format!("{pre}ssm_norm.weight"))?;
                layer.ssm_out = mat(g, &format!("{pre}ssm_out.weight"))?;
                if layer.wqkv.out_dim as usize != conv_ch
                    || layer.wz.out_dim as usize != value_dim
                    || layer.walpha.out_dim as usize != ssm_rank
                    || layer.wbeta.out_dim as usize != ssm_rank
                    || layer.ssm_out.out_dim as usize != hidden
                {
                    return Err(format!("blk.{l}: Gated DeltaNet weight shape mismatch"));
                }
            }
            for (nm, m) in [
                ("ffn_gate", layer.ffn_gate),
                ("ffn_up", layer.ffn_up),
                ("ffn_down", layer.ffn_down),
            ] {
                if m.in_dim as usize != hidden && m.in_dim as usize != ffn {
                    return Err(format!("blk.{l}.{nm}: unexpected in_dim {}", m.in_dim));
                }
                if m.out_dim as usize != ffn && m.out_dim as usize != hidden {
                    return Err(format!("blk.{l}.{nm}: unexpected out_dim {}", m.out_dim));
                }
            }
            for (nm, m) in [
                ("attn_q", layer.wq),
                ("attn_k", layer.wk),
                ("attn_v", layer.wv),
                ("attn_output", layer.wo),
                ("attn_qkv", layer.wqkv),
                ("attn_gate", layer.wz),
                ("ssm_alpha", layer.walpha),
                ("ssm_beta", layer.wbeta),
                ("ssm_out", layer.ssm_out),
                ("ffn_gate", layer.ffn_gate),
                ("ffn_up", layer.ffn_up),
                ("ffn_down", layer.ffn_down),
            ] {
                if m.ty == GgmlType::F32 {
                    // ssm_alpha / ssm_beta are F32 matrices (gemv_f32).
                    continue;
                }
                if !matches!(
                    m.ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q8_0
                        | GgmlType::Q4_K
                ) {
                    return Err(format!(
                        "blk.{l}.{nm}: quant type {} unsupported by qwen35 Vulkan engine",
                        m.ty.name()
                    ));
                }
                row_bytes(m.ty, m.in_dim)?;
            }
            layers.push(layer);
        }
        let tok_embd = mat(g, "token_embd.weight")?;
        if !matches!(tok_embd.ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K) {
            return Err(format!(
                "token_embd.weight: quant type {} unsupported (need Q4_K/Q5_K/Q6_K for deq row)",
                tok_embd.ty.name()
            ));
        }
        if tok_embd.in_dim as usize != hidden || tok_embd.out_dim as usize != cfg.vocab as usize {
            return Err("token_embd.weight shape mismatch".into());
        }
        row_bytes(tok_embd.ty, tok_embd.in_dim)?;
        let out_norm = norm(g, "output_norm.weight")?;
        // Weights: whole GGUF data section (<= 4 GiB, 32-bit offsets).
        let data = g.tensor_data_section();
        if data.len() as u64 > u32::MAX as u64 {
            return Err(format!(
                "qwen35 Vulkan engine: data section {} bytes exceeds 32-bit offsets",
                data.len()
            ));
        }
        let weights = alloc_bytes(vk, data.len() as u64)?;
        upload_bytes(vk, &weights, data)?;
        eprintln!(
            "[inferdna2] qwen35 uploaded {:.1} MiB of weights ({} tensors)",
            data.len() as f64 / 1048576.0,
            g.tensors.len()
        );

        // K/V cache only for full-attention layers: slot = layer / full_interval.
        let n_slots = n_layer.div_ceil(full_interval) as u32;
        let kv_elems = n_slots as u64 * max_ctx.max(1) as u64 * n_kv as u64 * hd as u64;
        let kcache = alloc_f32(vk, kv_elems, false)?;
        let vcache = alloc_f32(vk, kv_elems, false)?;
        let conv_state_stride = (conv_ch * (ssm_conv - 1)) as u32;
        let delta_state_stride = (ssm_rank * ssm_state * ssm_state) as u32;
        let conv_state = alloc_f32(vk, n_layer as u64 * conv_state_stride as u64, false)?;
        let delta_state = alloc_f32(vk, n_layer as u64 * delta_state_stride as u64, false)?;
        let conv_bak = alloc_f32(vk, n_layer as u64 * conv_state_stride as u64, false)?;
        let delta_bak = alloc_f32(vk, n_layer as u64 * delta_state_stride as u64, false)?;
        let gdn_layers: Vec<usize> = layers
            .iter()
            .enumerate()
            .filter(|(_, lw)| !lw.full)
            .map(|(i, _)| i)
            .collect();
        let mut gdn_index = vec![usize::MAX; n_layer];
        for (gi, &l) in gdn_layers.iter().enumerate() {
            gdn_index[l] = gi;
        }

        // Activations.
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
        let ffn_gate = f(ffn)?;
        let ffn_up = f(ffn)?;
        let gu = f(ffn)?;
        let down = f(hidden)?;
        let logits = f(cfg.vocab as usize)?;
        let logits_host = alloc_f32(vk, cfg.vocab as u64, true)?;
        let logits_host_ptr = unsafe { vk.map_raw(&logits_host) };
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

        let kernels = FwdKernels::new(vk)?;
        // Descriptor sets. GEMV kernels all share the (W, X, O) layout.
        let g = |x: &Buffer, o: &Buffer| mk_set(vk, &kernels.gemv_q6k, &[(&weights, 0), (x, 0), (o, 0)]);
        let set_rms_xn = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&weights, 0), (&xn, 0)]);
        let set_deq = mk_set(vk, &kernels.deq_q6k, &[(&weights, 0), (&x, 0)]);
        let set_qg = g(&xn, &qg);
        let set_kraw = g(&xn, &kraw);
        let set_vraw = g(&xn, &vraw);
        let set_qkv = g(&xn, &qkv);
        let set_z = g(&xn, &z);
        let set_alpha = mk_set(vk, &kernels.gemv_f32, &[(&weights, 0), (&xn, 0), (&alpha, 0)]);
        let set_beta = mk_set(vk, &kernels.gemv_f32, &[(&weights, 0), (&xn, 0), (&beta, 0)]);
        let set_o = g(&attn_out, &proj);
        let set_ssm_out = g(&gn, &proj);
        let set_ffn_gate = g(&xn, &ffn_gate);
        let set_ffn_up = g(&xn, &ffn_up);
        let set_ffn_down = g(&gu, &down);
        let set_lm = g(&xn, &logits);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&ffn_gate, 0), (&ffn_up, 0), (&gu, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x, 0), (&proj, 0)]);
        let set_add_down = mk_set(vk, &kernels.add, &[(&x, 0), (&down, 0)]);
        // Round 136 fused residual add + RMSNorm: x += residual, xn = norm(x).
        let set_addnorm_proj = mk_set(
            vk,
            &kernels.q35_rmsnorm_add,
            &[(&x, 0), (&proj, 0), (&weights, 0), (&xn, 0)],
        );
        let set_addnorm_down = mk_set(
            vk,
            &kernels.q35_rmsnorm_add,
            &[(&x, 0), (&down, 0), (&weights, 0), (&xn, 0)],
        );
        let set_qprep = mk_set(
            vk,
            &kernels.q35_qprep,
            &[(&weights, 0), (&qg, 0), (&qn, 0), (&gate, 0)],
        );
        let set_kprep = mk_set(vk, &kernels.q35_kprep, &[(&weights, 0), (&kraw, 0), (&kcache, 0)]);
        let set_vstore = mk_set(vk, &kernels.q35_vstore, &[(&vraw, 0), (&vcache, 0)]);
        let set_attn = mk_set(
            vk,
            &kernels.q35_attn,
            &[(&qn, 0), (&gate, 0), (&kcache, 0), (&vcache, 0), (&attn_out, 0)],
        );
        let set_conv = mk_set(
            vk,
            &kernels.q35_conv,
            &[(&weights, 0), (&qkv, 0), (&conv_state, 0), (&conv_y, 0)],
        );
        let set_delta = mk_set(
            vk,
            &kernels.q35_delta,
            &[(&weights, 0), (&conv_y, 0), (&alpha, 0), (&beta, 0), (&delta_state, 0), (&delta_out, 0)],
        );
        let set_gnorm = mk_set(
            vk,
            &kernels.q35_gnorm,
            &[(&delta_out, 0), (&z, 0), (&weights, 0), (&gn, 0)],
        );
        let set_zero_conv = mk_set(vk, &kernels.zero_f32, &[(&conv_state, 0)]);
        let set_zero_delta = mk_set(vk, &kernels.zero_f32, &[(&delta_state, 0)]);
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let mtp = Mtp::new(gguf, n_layer, &p, cfg.vocab, max_ctx, vk, &kernels, &weights)?;
        let batch = Batch::new(
            vk, &kernels, &weights, &kcache, &vcache, &conv_state, &delta_state, &xn, &p,
            hidden, ffn, conv_ch, value_dim, cfg.vocab as usize,
        )?;
        Ok(Self {
            vk,
            cfg,
            p,
            kernels,
            batch,
            mtp,
            mtp_active: false,
            i8_gemv: std::env::var("INF_Q35_INT8").map(|v| v != "0").unwrap_or(true),
            addnorm: std::env::var("INF_Q35_ADDNORM").map(|v| v != "0").unwrap_or(true),
            layers,
            max_ctx: max_ctx.max(1),
            pos: 0,
            tok_embd,
            out_norm,
            weights,
            x,
            xn,
            qg,
            kraw,
            vraw,
            qn,
            gate,
            attn_out,
            proj,
            qkv,
            z,
            alpha,
            beta,
            conv_y,
            delta_out,
            gn,
            ffn_gate,
            ffn_up,
            gu,
            down,
            logits,
            logits_host,
            logits_host_ptr,
            kcache,
            vcache,
            conv_state,
            delta_state,
            conv_state_stride,
            delta_state_stride,
            set_rms_xn,
            set_deq,
            set_qg,
            set_kraw,
            set_vraw,
            set_qkv,
            set_z,
            set_alpha,
            set_beta,
            set_o,
            set_ssm_out,
            set_ffn_gate,
            set_ffn_up,
            set_ffn_down,
            set_lm,
            set_silu,
            set_add_proj,
            set_add_down,
            set_addnorm_proj,
            set_addnorm_down,
            set_qprep,
            set_kprep,
            set_vstore,
            set_attn,
            set_conv,
            set_delta,
            set_gnorm,
            set_zero_conv,
            set_zero_delta,
            conv_bak,
            delta_bak,
            ckpt: None,
            gdn_layers,
            gdn_index,
            verify: None,
            cmd_pool,
            cmd,
            fence,
            snap_buf,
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
        if self.mtp_active {
            return Err("state snapshots are disabled while MTP is active".into());
        }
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
        if self.mtp_active {
            return Err("state snapshots are disabled while MTP is active".into());
        }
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
    pub fn kv_format(&self) -> KvFormat {
        KvFormat::F16
    }
    pub fn pos(&self) -> u32 {
        self.pos
    }
    pub fn reset(&mut self) {
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let nc = self.p.n_layer as u32 * self.conv_state_stride;
        let nd = self.p.n_layer as u32 * self.delta_state_stride;
        self.kernels
            .zero_f32
            .dispatch(self.vk, cmd, self.set_zero_conv, &push_u32s(&[nc]), [nc.div_ceil(64).max(1), 1, 1]);
        self.kernels
            .zero_f32
            .dispatch(self.vk, cmd, self.set_zero_delta, &push_u32s(&[nd]), [nd.div_ceil(64).max(1), 1, 1]);
        if let Some(mtp) = self.mtp.as_ref() {
            let h = self.p.hidden as u32;
            self.kernels.zero_f32.dispatch(
                self.vk,
                cmd,
                mtp.set_zero_pending,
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

    /// Activate dense qwen35 MTP drafting (speculative `--spec mtp`).
    pub fn enable_mtp(&mut self) -> Result<(), String> {
        if self.mtp.is_none() {
            return Err("model has no MTP block (blk.N.nextn.*); --spec mtp unavailable".into());
        }
        self.mtp_active = true;
        self.verify = None;
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        if let Some(mtp) = self.mtp.as_ref() {
            let h = self.p.hidden as u32;
            self.kernels.zero_f32.dispatch(
                self.vk,
                cmd,
                mtp.set_zero_pending,
                &push_u32s(&[h]),
                [h.div_ceil(64).max(1), 1, 1],
            );
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        Ok(())
    }

    /// One MTP block forward at `pos` for `token` with hidden input taken from
    /// the pending target hidden (`chain=false`) or the previous MTP hidden
    /// output (`chain=true`, drafting chain). Writes the MTP K/V cache slot and
    /// optionally the shared-head logits into `mtp.logits_host`.
    fn mtp_forward(
        &mut self,
        cmd: vk::CommandBuffer,
        pos: u32,
        token: u32,
        chain: bool,
        want_logits: bool,
    ) -> Result<(), String> {
        let vk = self.vk;
        let h = self.p.hidden as u32;
        let ff = self.p.ffn as u32;
        let n_head = self.p.n_head as u32;
        let n_kv = self.p.n_kv as u32;
        let hd = self.p.hd as u32;
        let eps = self.p.eps;
        let theta = self.p.theta;
        let vocab = self.cfg.vocab;
        let tok_embd = self.tok_embd;
        let scale = 1.0 / (self.p.hd as f32).sqrt();
        if pos >= self.max_ctx {
            return Err(format!("MTP pos {pos} >= max_ctx {}", self.max_ctx));
        }
        let mtp = self
            .mtp
            .as_mut()
            .ok_or("MTP block not available")?;
        let rb = row_bytes(tok_embd.ty, tok_embd.in_dim)?;
        let w_off = tok_embd.off + token * rb;
        match tok_embd.ty {
            GgmlType::Q4_K => self.kernels.deq_q4k.dispatch(
                vk, cmd, mtp.set_deq, &push_u32s(&[w_off, 0, h]), [h / 256, 1, 1],
            ),
            GgmlType::Q6_K => self.kernels.deq_q6k.dispatch(
                vk, cmd, mtp.set_deq, &push_u32s(&[w_off, 0, h]), [h / 256, 1, 1],
            ),
            GgmlType::Q5_K => self.kernels.deq_q5k.dispatch(
                vk, cmd, mtp.set_deq, &push_u32s(&[w_off, 0, h, 0]), [h / 256, 1, 1],
            ),
            t => return Err(format!("MTP embedding: unsupported type {}", t.name())),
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
        // concat([e_norm, h_norm], dim 0) -> mtp.cat
        dev_copy(vk, cmd, &mtp.en, 0, &mtp.cat, 0, h as u64 * 4);
        dev_copy(vk, cmd, &mtp.hn, 0, &mtp.cat, h as u64 * 4, h as u64 * 4);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_eh, &mtp.w.eh, 0)?;
        barrier(vk, cmd);
        // attention
        dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_rms, h, 1, h, 0, mtp.w.attn_norm.off_f32, 0, eps);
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
            &push_u32s(&[mtp.w.q_norm, pos_bits, theta.to_bits(), eps.to_bits(), n_head, 1]),
            [n_head, 1, 1],
        );
        self.kernels.q35_kprep.dispatch(
            vk, cmd, mtp.set_kprep,
            &push_u32s(&[mtp.w.k_norm, kbase, pos_bits, theta.to_bits(), eps.to_bits(), n_kv, 1]),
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
        // post-attention norm + FFN + residual
        dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_rms, h, 1, h, 0, mtp.w.post_norm.off_f32, 0, eps);
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_ffn_gate, &mtp.w.ffn_gate, 0)?;
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_ffn_up, &mtp.w.ffn_up, 0)?;
        barrier(vk, cmd);
        dispatch_silu(vk, &self.kernels.silu_mul, cmd, mtp.set_silu, ff);
        barrier(vk, cmd);
        dispatch_gemv(vk, &self.kernels, cmd, mtp.set_ffn_down, &mtp.w.ffn_down, 0)?;
        barrier(vk, cmd);
        dispatch_add(vk, &self.kernels.add, cmd, mtp.set_add_down, h);
        barrier(vk, cmd);
        if want_logits {
            dispatch_rmsnorm(vk, &self.kernels.rmsnorm, cmd, mtp.set_head_norm, h, 1, h, 0, mtp.w.head_norm.off_f32, 0, eps);
            barrier(vk, cmd);
            let out_w = MatRef {
                off: tok_embd.off,
                ty: tok_embd.ty,
                in_dim: h,
                out_dim: vocab,
            };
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
        Ok(())
    }

    fn mtp_read_logits(&self) -> Vec<f32> {
        let n = self.cfg.vocab as usize;
        let mut v = vec![0f32; n];
        if let Some(mtp) = self.mtp.as_ref() {
            unsafe {
                let p = self.vk.map_raw(&mtp.logits_host);
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr() as *mut u8, n * 4);
                self.vk.unmap(&mtp.logits_host);
            }
        }
        v
    }

    /// First MTP draft forward: at the current target position, pair the
    /// pending target hidden state with `token` and return MTP logits for the
    /// following token.
    pub fn mtp_draft_first(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if !self.mtp_active {
            return Err("MTP is not enabled".into());
        }
        let pos = self.pos;
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.mtp_forward(cmd, pos, token, false, true)?;
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        Ok(self.mtp_read_logits())
    }

    /// Chained MTP draft forward at `pos` using the previous MTP hidden output.
    pub fn mtp_draft_next(&mut self, pos: u32, token: u32) -> Result<Vec<f32>, String> {
        if !self.mtp_active {
            return Err("MTP is not enabled".into());
        }
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.mtp_forward(cmd, pos, token, true, true)?;
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        Ok(self.mtp_read_logits())
    }

    /// Lazily allocate per-token GDN state checkpoints used by verify rollback
    /// (16 slots, GDN layers only; ~840 MiB device memory for dense qwen35).
    /// If allocation fails, rollback falls back to backup + batched replay.
    fn ensure_ckpt(&mut self) {
        if self.ckpt.is_some() || self.gdn_layers.is_empty() {
            return;
        }
        let n_gdn = self.gdn_layers.len();
        let conv_slot = n_gdn as u32 * self.conv_state_stride;
        let delta_slot = n_gdn as u32 * self.delta_state_stride;
        let conv = match alloc_f32(self.vk, 16u64 * conv_slot as u64, false) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen35] checkpoint buffers unavailable ({e}); verify rollback uses replay");
                return;
            }
        };
        let delta = match alloc_f32(self.vk, 16u64 * delta_slot as u64, false) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen35] checkpoint buffers unavailable ({e}); verify rollback uses replay");
                return;
            }
        };
        let set_conv = mk_set(
            self.vk,
            &self.kernels.q35_conv_ck,
            &[
                (&self.weights, 0),
                (&self.batch.bqkv, 0),
                (&self.conv_state, 0),
                (&self.batch.bconv, 0),
                (&conv, 0),
            ],
        );
        let set_delta = mk_set(
            self.vk,
            &self.kernels.q35_delta_ck,
            &[
                (&self.weights, 0),
                (&self.batch.bconv, 0),
                (&self.batch.balpha, 0),
                (&self.batch.bbeta, 0),
                (&self.delta_state, 0),
                (&self.batch.bdelta, 0),
                (&delta, 0),
            ],
        );
        let set_restore = mk_set(
            self.vk,
            &self.kernels.q35_delta_restore,
            &[(&delta, 0), (&self.delta_state, 0)],
        );
        self.ckpt = Some(Ckpt {
            conv,
            delta,
            set_conv,
            set_delta,
            set_restore,
        });
    }

    /// Verify a draft block in one batched target forward. Saves the GDN
    /// (conv + delta) state and, when available, records per-token GDN
    /// checkpoints inside the batched GDN shaders so `set_pos` can roll back
    /// without replaying accepted tokens. The caller must call `set_pos` after
    /// computing the accepted prefix.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > BATCH_MAX {
            return Err(format!(
                "verify_drafts: {} drafts exceeds batch limit {BATCH_MAX}",
                drafts.len()
            ));
        }
        self.ensure_ckpt();
        let base = self.pos;
        // Save GDN state (conv + delta) and MTP pending at the pre-verify position.
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        unsafe {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                ..Default::default()
            };
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb], &[], &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.conv_state.buffer,
                self.conv_bak.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.conv_state.size,
                }],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.delta_state.buffer,
                self.delta_bak.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: self.delta_state.size,
                }],
            );
            if let Some(mtp) = self.mtp.as_ref() {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    mtp.pending.buffer,
                    mtp.pending_save.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: mtp.pending.size,
                    }],
                );
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        let use_ckpt = self.ckpt.is_some();
        let logits = self.forward_batch_impl(drafts, 2, use_ckpt)?;
        self.verify = Some(VerifyState {
            base,
            drafts: drafts.to_vec(),
        });
        Ok(logits)
    }

    /// Move the sequence position. After `verify_drafts`, a backward move
    /// restores the GDN state at `pos` without replaying when per-token
    /// checkpoints are available (restoring from slot `keep` and the MTP
    /// pending target hidden from the verified normalized rows); otherwise it
    /// restores the pre-verify backup and replays the accepted prefix.
    pub fn set_pos(&mut self, pos: u32) {
        if let Some(vs) = self.verify.take() {
            if pos < self.pos {
                let keep = pos.saturating_sub(vs.base) as usize;
                let p = self.p;
                let cmd = self.cmd;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                let used_ckpt = self.ckpt.is_some();
                unsafe {
                    let mb = vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::SHADER_WRITE,
                        dst_access_mask: vk::AccessFlags::TRANSFER_READ,
                        ..Default::default()
                    };
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                    if let Some(ck) = self.ckpt.as_ref() {
                        if keep == 0 {
                            self.vk.device.cmd_copy_buffer(
                                cmd,
                                self.conv_bak.buffer,
                                self.conv_state.buffer,
                                &[vk::BufferCopy {
                                    src_offset: 0,
                                    dst_offset: 0,
                                    size: self.conv_state.size,
                                }],
                            );
                            self.vk.device.cmd_copy_buffer(
                                cmd,
                                self.delta_bak.buffer,
                                self.delta_state.buffer,
                                &[vk::BufferCopy {
                                    src_offset: 0,
                                    dst_offset: 0,
                                    size: self.delta_state.size,
                                }],
                            );
                        } else {
                            let conv_slot = self.gdn_layers.len() as u32 * self.conv_state_stride;
                            let delta_slot = self.gdn_layers.len() as u32 * self.delta_state_stride;
                            for (gi, &l) in self.gdn_layers.iter().enumerate() {
                                let gi64 = gi as u64;
                                let l64 = l as u64;
                                let cs = self.conv_state_stride as u64;
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    ck.conv.buffer,
                                    self.conv_state.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: (keep as u64 * conv_slot as u64 + gi64 * cs) * 4,
                                        dst_offset: l64 * cs * 4,
                                        size: cs * 4,
                                    }],
                                );
                                // Delta state is transposed per token in the
                                // checkpoint; restore it with the transpose
                                // kernel into [layer][hv][j][i] state rows.
                                self.kernels.q35_delta_restore.dispatch(
                                    self.vk,
                                    cmd,
                                    ck.set_restore,
                                    &push_u32s(&[
                                        l as u32 * self.delta_state_stride,
                                        keep as u32 * delta_slot
                                            + gi as u32 * self.delta_state_stride,
                                        p.ssm_rank as u32,
                                        p.ssm_state as u32,
                                    ]),
                                    [p.ssm_rank as u32, 1, 1],
                                );
                            }
                        }
                    } else {
                        // Fallback without checkpoints: restore pre-verify state.
                        self.vk.device.cmd_copy_buffer(
                            cmd,
                            self.conv_bak.buffer,
                            self.conv_state.buffer,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: 0,
                                size: self.conv_state.size,
                            }],
                        );
                        self.vk.device.cmd_copy_buffer(
                            cmd,
                            self.delta_bak.buffer,
                            self.delta_state.buffer,
                            &[vk::BufferCopy {
                                src_offset: 0,
                                dst_offset: 0,
                                size: self.delta_state.size,
                            }],
                        );
                    }
                    if self.mtp_active {
                        if let Some(mtp) = self.mtp.as_ref() {
                            if keep == 0 || !used_ckpt {
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    mtp.pending_save.buffer,
                                    mtp.pending.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: 0,
                                        dst_offset: 0,
                                        size: mtp.pending.size,
                                    }],
                                );
                            } else {
                                // Verified normalized target hidden row keep-1
                                // is the pending h for position base+keep-1.
                                let hbytes = self.p.hidden as u64 * 4;
                                self.vk.device.cmd_copy_buffer(
                                    cmd,
                                    self.batch.bxn.buffer,
                                    mtp.pending.buffer,
                                    &[vk::BufferCopy {
                                        src_offset: (keep - 1) as u64 * hbytes,
                                        dst_offset: 0,
                                        size: hbytes,
                                    }],
                                );
                            }
                        }
                    }
                    let mb = vk::MemoryBarrier {
                        src_access_mask: vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::SHADER_WRITE,
                        dst_access_mask: vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE,
                        ..Default::default()
                    };
                    self.vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::TRANSFER
                            | vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb], &[], &[],
                    );
                }
                self.vk.end_cmd(cmd);
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                if !used_ckpt {
                    self.pos = vs.base;
                    if keep > 0 {
                        let n = keep.min(vs.drafts.len());
                        if let Err(e) = self.forward_batch_impl(&vs.drafts[..n], 0, false) {
                            eprintln!("[qwen35] verify rollback replay failed: {e}");
                        }
                    }
                }
            }
            self.pos = pos;
            return;
        }
        self.pos = pos;
    }
    pub fn logits(&self) -> Vec<f32> {
        let n = self.cfg.vocab as usize;
        let mut v = vec![0f32; n];
        unsafe {
            let p = self.logits_host_ptr as *const f32;
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
        }
        v
    }

    /// Round 136: int8-dot GEMV for the dense decode path. Uses the same
    /// descriptor set as the f32 GEMV kernels (bindings W/X/O, push 12) so the
    /// existing sets are reused; the kernel quantizes x into LDS itself.
    /// `INF_Q35_INT8=0`, a non-fitting shape, or an unsupported type falls
    /// back to `dispatch_gemv` (f32 kernels).
    fn gemv(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet, m: &MatRef) -> Result<(), String> {
        if self.i8_gemv && m.in_dim % 512 == 0 && m.out_dim % 16 == 0 {
            // Debug/ablation: INF_Q35_INT8_MASK bitmask (1 Q5_K, 2 Q4_K, 4 Q6_K,
            // 8 Q8_0; default 15 = all).
            let mask: u32 = std::env::var("INF_Q35_INT8_MASK")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(15);
            let k = match m.ty {
                GgmlType::Q5_K if mask & 1 != 0 => Some(&self.kernels.gemv_i8_q5k),
                GgmlType::Q4_K if mask & 2 != 0 => Some(&self.kernels.gemv_i8_q4k),
                GgmlType::Q6_K if mask & 4 != 0 => Some(&self.kernels.gemv_i8_q6k),
                GgmlType::Q8_0 if mask & 8 != 0 => Some(&self.kernels.gemv_i8_q8k0),
                _ => None,
            };
            if let Some(k) = k {
                // 16 rows per 128-thread workgroup.
                let total = m.out_dim / 16;
                let gx = total.min(2048).max(1);
                let gy = total.div_ceil(gx);
                k.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[m.off, m.in_dim, m.out_dim]),
                    [gx, gy, 1],
                );
                return Ok(());
            }
        }
        dispatch_gemv(self.vk, &self.kernels, cmd, set, m, 0)
    }

    /// Round 136: fused residual add + RMSNorm: `x += residual` (in place) and
    /// `xn = rmsnorm(x) * w[w_off]`; bitwise identical to `add` + `rmsnorm`.
    fn rmsnorm_add(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32, w_off: u32, eps: f32) {
        self.kernels.q35_rmsnorm_add.dispatch(
            self.vk,
            cmd,
            set,
            &push_u32s(&[n, w_off, eps.to_bits(), 0]),
            [1, 1, 1],
        );
    }

    fn deq_row(&self, cmd: vk::CommandBuffer, ty: GgmlType, w_off: u32, out_off: u32, n: u32) -> Result<(), String> {
        self.deq_row_to(cmd, ty, w_off, out_off, n, self.set_deq)
    }

    fn deq_row_to(
        &self,
        cmd: vk::CommandBuffer,
        ty: GgmlType,
        w_off: u32,
        out_off: u32,
        n: u32,
        set: vk::DescriptorSet,
    ) -> Result<(), String> {
        match ty {
            GgmlType::Q4_K => {
                self.kernels.deq_q4k.dispatch(self.vk, cmd, set, &push_u32s(&[w_off, out_off, n]), [n / 256, 1, 1]);
            }
            GgmlType::Q6_K => {
                self.kernels.deq_q6k.dispatch(self.vk, cmd, set, &push_u32s(&[w_off, out_off, n]), [n / 256, 1, 1]);
            }
            GgmlType::Q5_K => {
                self.kernels.deq_q5k.dispatch(self.vk, cmd, set, &push_u32s(&[w_off, out_off, n, 0]), [n / 256, 1, 1]);
            }
            GgmlType::BF16 => {
                self.kernels.deq_bf16.dispatch(self.vk, cmd, set, &push_u32s(&[w_off, out_off, n]), [n.div_ceil(256), 1, 1]);
            }
            t => return Err(format!("deq row: unsupported type {}", t.name())),
        }
        Ok(())
    }

    fn head(&self, cmd: vk::CommandBuffer, out_w: &MatRef) -> Result<(), String> {
        if self.addnorm {
            // fused with the last layer's pending ffn_down residual add.
            self.rmsnorm_add(
                cmd, self.set_addnorm_down, self.p.hidden as u32, self.out_norm.off_f32, self.p.eps,
            );
        } else {
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                self.p.hidden as u32, 1, self.p.hidden as u32, 0, self.out_norm.off_f32, 0, self.p.eps,
            );
        }
        barrier(self.vk, cmd);
        self.gemv(cmd, self.set_lm, out_w)?;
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
                cmd,
                self.logits.buffer,
                self.logits_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.cfg.vocab as u64 * 4 }],
            );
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
        let cmd = self.cmd;
        // Ablation timing (INF_Q35_ABLATE=head,ffn,attn): skips stages to
        // measure their true cost end-to-end (outputs are garbage; timing only).
        let ablate = std::env::var("INF_Q35_ABLATE").unwrap_or_default();
        let ab = |k: &str| ablate.split(',').any(|s| s.trim() == k);
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        // Temporary profiling (INF_Q35_PROF=1): Vulkan timestamp marks per stage.
        let prof_on = std::env::var("INF_Q35_PROF").map(|v| v != "0").unwrap_or(false);
        let qpool = if prof_on {
            unsafe {
                self.vk
                    .device
                    .create_query_pool(
                        &vk::QueryPoolCreateInfo::default()
                            .query_type(vk::QueryType::TIMESTAMP)
                            .query_count(512),
                        None,
                    )
                    .map_err(|e| format!("prof query pool: {e}"))?
            }
        } else {
            vk::QueryPool::null()
        };
        let mut prof_labels: Vec<&'static str> = Vec::new();
        let mut prof_idx = 0u32;
        macro_rules! pmark {
            ($l:expr) => {
                if prof_on {
                    unsafe {
                        self.vk.device.cmd_write_timestamp(
                            cmd,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                            qpool,
                            prof_idx,
                        );
                    }
                    prof_labels.push($l);
                    prof_idx += 1;
                }
            };
        }
        if prof_on {
            unsafe {
                self.vk.device.cmd_reset_query_pool(cmd, qpool, 0, 512);
            }
        }
        pmark!("start");
        if self.mtp_active {
            self.mtp_forward(cmd, pos, token, false, false)?;
        }
        let h = p.hidden as u32;
        let ff = p.ffn as u32;
        // Embedding row -> x.
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.deq_row(cmd, self.tok_embd.ty, self.tok_embd.off + token * rb, 0, h)?;
        barrier(self.vk, cmd);
        pmark!("embed");
        let out_w = MatRef {
            off: self.tok_embd.off,
            ty: self.tok_embd.ty,
            in_dim: p.hidden as u32,
            out_dim: self.cfg.vocab,
        };
        let n_slots = p.n_layer.div_ceil(p.full_interval) as u32;
        let _ = n_slots;
        for l in 0..p.n_layer {
            let lw = &self.layers[l];
            // Layer input norm: for l > 0 the previous layer's ffn_down output
            // is still pending in `down`, so fuse its residual add here.
            if self.addnorm && l > 0 {
                self.rmsnorm_add(cmd, self.set_addnorm_down, h, lw.attn_norm.off_f32, p.eps);
            } else {
                dispatch_rmsnorm(
                    self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                    h, 1, h, 0, lw.attn_norm.off_f32, 0, p.eps,
                );
            }
            barrier(self.vk, cmd);
            pmark!("norm1");
            if ab("attn") {
                // ablation: skip attention / GDN block
            } else if lw.full {
                self.gemv(cmd, self.set_qg, &lw.wq)?;
                pmark!("fq");
                self.gemv(cmd, self.set_kraw, &lw.wk)?;
                pmark!("fk");
                self.gemv(cmd, self.set_vraw, &lw.wv)?;
                pmark!("fv");
                barrier(self.vk, cmd);
                let slot = l as u32 / p.full_interval as u32;
                let slot_base = slot * self.max_ctx * p.n_kv as u32 * p.hd as u32;
                let kbase = slot_base + pos * p.n_kv as u32 * p.hd as u32;
                self.kernels.q35_qprep.dispatch(
                    self.vk, cmd, self.set_qprep,
                    &push_u32s(&[lw.q_norm_f32, (pos as f32).to_bits(), p.theta.to_bits(), p.eps.to_bits(), p.n_head as u32, 1]),
                    [p.n_head as u32, 1, 1],
                );
                self.kernels.q35_kprep.dispatch(
                    self.vk, cmd, self.set_kprep,
                    &push_u32s(&[lw.k_norm_f32, kbase, (pos as f32).to_bits(), p.theta.to_bits(), p.eps.to_bits(), p.n_kv as u32, 1]),
                    [p.n_kv as u32, 1, 1],
                );
                let kv_n = (p.n_kv * p.hd) as u32;
                self.kernels.q35_vstore.dispatch(
                    self.vk, cmd, self.set_vstore,
                    &push_u32s(&[kbase, kv_n, 1]),
                    [kv_n.div_ceil(64), 1, 1],
                );
                barrier(self.vk, cmd);
                pmark!("attn");
                let scale = 1.0 / (p.hd as f32).sqrt();
                self.kernels.q35_attn.dispatch(
                    self.vk, cmd, self.set_attn,
                    &push_u32s(&[p.n_head as u32, p.n_kv as u32, p.hd as u32, pos, slot_base, scale.to_bits(), 1]),
                    [p.n_head as u32, 1, 1],
                );
                barrier(self.vk, cmd);
                pmark!("o");
                if !ab("o") {
                    self.gemv(cmd, self.set_o, &lw.wo)?;
                }
                pmark!("o_gemv");
                barrier(self.vk, cmd);
                pmark!("o_add");
                if !self.addnorm {
                    dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, h);
                    barrier(self.vk, cmd);
                }
            } else {
                if !ab("qkv") {
                    self.gemv(cmd, self.set_qkv, &lw.wqkv)?;
                }
                pmark!("gqkv");
                self.gemv(cmd, self.set_z, &lw.wz)?;
                pmark!("gz");
                self.kernels.gemv_f32.dispatch(
                    self.vk, cmd, self.set_alpha,
                    &push_u32s(&[lw.walpha.off, lw.walpha.in_dim, lw.walpha.out_dim]),
                    [lw.walpha.out_dim, 1, 1],
                );
                pmark!("ga");
                self.kernels.gemv_f32.dispatch(
                    self.vk, cmd, self.set_beta,
                    &push_u32s(&[lw.wbeta.off, lw.wbeta.in_dim, lw.wbeta.out_dim]),
                    [lw.wbeta.out_dim, 1, 1],
                );
                pmark!("gb");
                barrier(self.vk, cmd);
                pmark!("gab");
                let conv_off = l as u32 * self.conv_state_stride;
                if !ab("conv") {
                    self.kernels.q35_conv.dispatch(
                        self.vk, cmd, self.set_conv,
                        &push_u32s(&[lw.ssm_conv_f32, conv_off, p.conv_ch as u32, p.ssm_conv as u32, 1]),
                        [(p.conv_ch as u32).div_ceil(256), 1, 1],
                    );
                }
                barrier(self.vk, cmd);
                pmark!("conv");
                let delta_off = l as u32 * self.delta_state_stride;
                if !ab("delta") {
                    self.kernels.q35_delta.dispatch(
                        self.vk, cmd, self.set_delta,
                        &push_u32s(&[
                            delta_off, lw.ssm_dt_f32, lw.ssm_a_f32, p.eps.to_bits(),
                            p.ssm_groups as u32, p.ssm_rank as u32, p.ssm_state as u32, 1,
                        ]),
                        [p.ssm_rank as u32, 1, 1],
                    );
                }
                barrier(self.vk, cmd);
                pmark!("delta");
                if !ab("gnorm") {
                    self.kernels.q35_gnorm.dispatch(
                        self.vk, cmd, self.set_gnorm,
                        &push_u32s(&[lw.ssm_norm_f32, p.eps.to_bits(), p.ssm_rank as u32, p.ssm_head as u32, 1]),
                        [p.ssm_rank as u32, 1, 1],
                    );
                }
                barrier(self.vk, cmd);
                pmark!("gnorm");
                if !ab("ssm") {
                    self.gemv(cmd, self.set_ssm_out, &lw.ssm_out)?;
                }
                pmark!("ssm_out");
                barrier(self.vk, cmd);
                pmark!("ssm_add");
                if !self.addnorm {
                    dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, h);
                    barrier(self.vk, cmd);
                }
            }
            if ab("ffn") {
                continue;
            }
            // post-attention RMSNorm -> FFN -> residual
            if self.addnorm {
                // fused with the residual add skipped above (x += proj).
                self.rmsnorm_add(cmd, self.set_addnorm_proj, h, lw.post_norm.off_f32, p.eps);
            } else {
                dispatch_rmsnorm(
                    self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                    h, 1, h, 0, lw.post_norm.off_f32, 0, p.eps,
                );
            }
            barrier(self.vk, cmd);
            pmark!("norm2");
            if !ab("gateup") {
                self.gemv(cmd, self.set_ffn_gate, &lw.ffn_gate)?;
            }
            pmark!("fgate");
            if !ab("gateup") {
                self.gemv(cmd, self.set_ffn_up, &lw.ffn_up)?;
            }
            pmark!("fup");
            barrier(self.vk, cmd);
            dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_silu, ff);
            barrier(self.vk, cmd);
            pmark!("silu");
            if !ab("down") {
                self.gemv(cmd, self.set_ffn_down, &lw.ffn_down)?;
            }
            pmark!("ffn_down");
            barrier(self.vk, cmd);
            pmark!("add_down");
            if !self.addnorm {
                dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_down, h);
                barrier(self.vk, cmd);
            }
        }
        if want_logits && !ab("head") {
            self.head(cmd, &out_w)?;
            pmark!("head");
        }
        if self.mtp_active {
            // h_nextn fed to the MTP block is the post-output-norm hidden
            // (tandem qwen35 main graph: `cur = build_norm(cur, output_norm);
            // res->t_h_nextn = cur`). When head() already normalized x into
            // xn, reuse it; otherwise normalize now.
            if !want_logits {
                if self.addnorm {
                    // ffn_down output still pending in `down`.
                    self.rmsnorm_add(cmd, self.set_addnorm_down, h, self.out_norm.off_f32, p.eps);
                } else {
                    dispatch_rmsnorm(
                        self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                        h, 1, h, 0, self.out_norm.off_f32, 0, p.eps,
                    );
                }
                barrier(self.vk, cmd);
            }
            if let Some(mtp) = self.mtp.as_ref() {
                dev_copy(self.vk, cmd, &self.xn, 0, &mtp.pending, 0, p.hidden as u64 * 4);
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        if prof_on {
            let n = prof_idx;
            let mut data = vec![0u64; n as usize];
            unsafe {
                self.vk
                    .device
                    .get_query_pool_results(qpool, 0, &mut data, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
                    .map_err(|e| format!("prof read: {e}"))?;
                self.vk.device.destroy_query_pool(qpool, None);
            }
            let period = self.vk.props.limits.timestamp_period as f64; // ns per tick
            let mut agg: std::collections::BTreeMap<&'static str, f64> = Default::default();
            let mut total = 0.0f64;
            for i in 1..n as usize {
                let dt = (data[i].saturating_sub(data[i - 1])) as f64 * period / 1e6;
                *agg.entry(*prof_labels.get(i).unwrap_or(&"?")).or_insert(0.0) += dt;
                total += dt;
            }
            if std::env::var("INF_Q35_PROF").map(|v| v == "1").unwrap_or(false) {
                let mut s = format!("[q35prof] step pos={pos} total={total:.2}ms:");
                for (k, v) in &agg {
                    s.push_str(&format!(" {k}={v:.2}"));
                }
                eprintln!("{s}");
            }
        }
        self.pos += 1;
        Ok(())
    }

    /// Batched forward for `tokens` (1..=BATCH_MAX tokens) advancing `pos` by
    /// `tokens.len()`. All projections/FFN run as batched GEMMs; the sequential
    /// GDN (conv/delta/gnorm) and full-attention prep/attend kernels loop over
    /// the batch inside each workgroup (count = batch size). The KV cache and
    /// GDN states advance token by token, so logits/state match token-by-token
    /// processing. When `want_last_logits` is set, only the last token's logits
    /// are copied to `logits_host`.
    fn forward_batch_impl(
        &mut self,
        tokens: &[u32],
        logits_mode: u8,
        use_ckpt: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        let m = tokens.len();
        if m == 0 || m > BATCH_MAX {
            return Err(format!(
                "forward_batch: batch size {m} not in 1..={BATCH_MAX}"
            ));
        }
        if self.pos as usize + m > self.max_ctx as usize {
            return Err(format!(
                "batch ({} tokens) + pos {} exceeds context limit {}; raise --ctx",
                m, self.pos, self.max_ctx
            ));
        }
        for &t in tokens {
            if t >= self.cfg.vocab {
                return Err(format!("token id {t} >= vocab {}", self.cfg.vocab));
            }
        }
        let p = self.p;
        let h = p.hidden as u32;
        let ff = p.ffn as u32;
        let base_pos = self.pos;
        let m_u = m as u32;
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        // Token embeddings -> bx [m][hidden].
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        for (i, &t) in tokens.iter().enumerate() {
            self.deq_row_to(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + t * rb,
                (i as u32) * h,
                h,
                self.batch.set_deq,
            )?;
        }
        barrier(self.vk, cmd);
        let out_w = MatRef {
            off: self.tok_embd.off,
            ty: self.tok_embd.ty,
            in_dim: h,
            out_dim: self.cfg.vocab,
        };
        for l in 0..p.n_layer {
            let lw = &self.layers[l];
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_b,
                h, m_u, h, 0, lw.attn_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            if lw.full {
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_qg, &lw.wq, m_u, 0)?;
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_kraw, &lw.wk, m_u, 0)?;
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_vraw, &lw.wv, m_u, 0)?;
                barrier(self.vk, cmd);
                let slot = l as u32 / p.full_interval as u32;
                let slot_base = slot * self.max_ctx * p.n_kv as u32 * p.hd as u32;
                let kv_n = (p.n_kv * p.hd) as u32;
                let kbase = slot_base + base_pos * kv_n;
                let pos_bits = (base_pos as f32).to_bits();
                self.kernels.q35_qprep.dispatch(
                    self.vk, cmd, self.batch.set_qprep,
                    &push_u32s(&[
                        lw.q_norm_f32, pos_bits, p.theta.to_bits(), p.eps.to_bits(),
                        p.n_head as u32, m_u,
                    ]),
                    [p.n_head as u32, 1, 1],
                );
                self.kernels.q35_kprep.dispatch(
                    self.vk, cmd, self.batch.set_kprep,
                    &push_u32s(&[
                        lw.k_norm_f32, kbase, pos_bits, p.theta.to_bits(), p.eps.to_bits(),
                        p.n_kv as u32, m_u,
                    ]),
                    [p.n_kv as u32, 1, 1],
                );
                self.kernels.q35_vstore.dispatch(
                    self.vk, cmd, self.batch.set_vstore,
                    &push_u32s(&[kbase, kv_n, m_u]),
                    [kv_n.div_ceil(64), 1, 1],
                );
                barrier(self.vk, cmd);
                let scale = 1.0 / (p.hd as f32).sqrt();
                self.kernels.q35_attn.dispatch(
                    self.vk, cmd, self.batch.set_attn,
                    &push_u32s(&[
                        p.n_head as u32, p.n_kv as u32, p.hd as u32, base_pos,
                        slot_base, scale.to_bits(), m_u,
                    ]),
                    [p.n_head as u32, 1, 1],
                );
                barrier(self.vk, cmd);
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_o, &lw.wo, m_u, 0)?;
                barrier(self.vk, cmd);
                dispatch_add(self.vk, &self.kernels.add, cmd, self.batch.set_add_proj, m_u * h);
                barrier(self.vk, cmd);
            } else {
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_qkv, &lw.wqkv, m_u, 0)?;
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_z, &lw.wz, m_u, 0)?;
                self.kernels.gemm_f32.dispatch(
                    self.vk, cmd, self.batch.set_alpha,
                    &push_u32s(&[lw.walpha.off, lw.walpha.in_dim, lw.walpha.out_dim, m_u]),
                    [lw.walpha.out_dim.div_ceil(16), m_u.div_ceil(16), 1],
                );
                self.kernels.gemm_f32.dispatch(
                    self.vk, cmd, self.batch.set_beta,
                    &push_u32s(&[lw.wbeta.off, lw.wbeta.in_dim, lw.wbeta.out_dim, m_u]),
                    [lw.wbeta.out_dim.div_ceil(16), m_u.div_ceil(16), 1],
                );
                barrier(self.vk, cmd);
                let conv_off = l as u32 * self.conv_state_stride;
                let delta_off = l as u32 * self.delta_state_stride;
                if use_ckpt {
                    let ck = self
                        .ckpt
                        .as_ref()
                        .ok_or("verify: checkpoint buffers unavailable")?;
                    let gi = self.gdn_index[l] as u32;
                    let conv_slot = self.gdn_layers.len() as u32 * self.conv_state_stride;
                    let delta_slot = self.gdn_layers.len() as u32 * self.delta_state_stride;
                    self.kernels.q35_conv_ck.dispatch(
                        self.vk, cmd, ck.set_conv,
                        &push_u32s(&[
                            lw.ssm_conv_f32, conv_off, p.conv_ch as u32, p.ssm_conv as u32,
                            m_u, gi * self.conv_state_stride, conv_slot,
                        ]),
                        [(p.conv_ch as u32).div_ceil(256), 1, 1],
                    );
                    barrier(self.vk, cmd);
                    self.kernels.q35_delta_ck.dispatch(
                        self.vk, cmd, ck.set_delta,
                        &push_u32s(&[
                            delta_off, lw.ssm_dt_f32, lw.ssm_a_f32, p.eps.to_bits(),
                            p.ssm_groups as u32, p.ssm_rank as u32, p.ssm_state as u32, m_u,
                            gi * self.delta_state_stride, delta_slot,
                        ]),
                        [p.ssm_rank as u32, 1, 1],
                    );
                    barrier(self.vk, cmd);
                } else {
                    self.kernels.q35_conv.dispatch(
                        self.vk, cmd, self.batch.set_conv,
                        &push_u32s(&[
                            lw.ssm_conv_f32, conv_off, p.conv_ch as u32, p.ssm_conv as u32, m_u,
                        ]),
                        [(p.conv_ch as u32).div_ceil(256), 1, 1],
                    );
                    barrier(self.vk, cmd);
                    self.kernels.q35_delta.dispatch(
                        self.vk, cmd, self.batch.set_delta,
                        &push_u32s(&[
                            delta_off, lw.ssm_dt_f32, lw.ssm_a_f32, p.eps.to_bits(),
                            p.ssm_groups as u32, p.ssm_rank as u32, p.ssm_state as u32, m_u,
                        ]),
                        [p.ssm_rank as u32, 1, 1],
                    );
                    barrier(self.vk, cmd);
                }
                self.kernels.q35_gnorm.dispatch(
                    self.vk, cmd, self.batch.set_gnorm,
                    &push_u32s(&[
                        lw.ssm_norm_f32, p.eps.to_bits(), p.ssm_rank as u32, p.ssm_head as u32, m_u,
                    ]),
                    [p.ssm_rank as u32, 1, 1],
                );
                barrier(self.vk, cmd);
                dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_ssm_out, &lw.ssm_out, m_u, 0)?;
                barrier(self.vk, cmd);
                dispatch_add(self.vk, &self.kernels.add, cmd, self.batch.set_add_proj, m_u * h);
                barrier(self.vk, cmd);
            }
            // post-attention RMSNorm -> FFN -> residual
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_b,
                h, m_u, h, 0, lw.post_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_ffn_gate, &lw.ffn_gate, m_u, 0)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_ffn_up, &lw.ffn_up, m_u, 0)?;
            barrier(self.vk, cmd);
            dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.batch.set_silu, m_u * ff);
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_ffn_down, &lw.ffn_down, m_u, 0)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.batch.set_add_down, m_u * h);
            barrier(self.vk, cmd);
        }
        if self.mtp_active {
            // MTP catch-up: pair each batch token with the target hidden of the
            // preceding position. The MTP block consumes the post-output-norm
            // hidden (`h_nextn`): normalize all rows into `bxn` once, then t=0
            // uses the pending row from the previous forward and t>0 copies row
            // t-1 of `bxn`. After the loop `pending` holds the last row.
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_b,
                h, m_u, h, 0, self.out_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            let hbytes = h as u64 * 4;
            for t in 0..m {
                if t > 0 {
                    if let Some(mtp) = self.mtp.as_ref() {
                        dev_copy(
                            self.vk,
                            cmd,
                            &self.batch.bxn,
                            ((t - 1) as u64) * hbytes,
                            &mtp.pending,
                            0,
                            hbytes,
                        );
                    }
                }
                self.mtp_forward(cmd, base_pos + t as u32, tokens[t], false, false)?;
            }
            if let Some(mtp) = self.mtp.as_ref() {
                dev_copy(
                    self.vk,
                    cmd,
                    &self.batch.bxn,
                    ((m - 1) as u64) * hbytes,
                    &mtp.pending,
                    0,
                    hbytes,
                );
            }
        }
        if logits_mode == 1 {
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_last,
                h, 1, h, ((m - 1) as u32) * h, self.out_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_lm, &out_w, 0)?;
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
                    cmd,
                    self.logits.buffer,
                    self.logits_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: self.cfg.vocab as u64 * 4,
                    }],
                );
            }
        } else if logits_mode == 2 {
            // Batched head: RMSNorm all tokens, one GEMM over the vocab rows.
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.batch.set_rms_b,
                h, m_u, h, 0, self.out_norm.off_f32, 0, p.eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.batch.set_lm_b, &out_w, m_u, 0)?;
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
                    cmd,
                    self.batch.blogits.buffer,
                    self.batch.blogits_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: (m * self.cfg.vocab as usize * 4) as u64,
                    }],
                );
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        self.pos += m_u;
        if logits_mode == 2 {
            let vocab = self.cfg.vocab as usize;
            let mut out = Vec::with_capacity(m);
            unsafe {
                let p = self.vk.map_raw(&self.batch.blogits_host);
                for i in 0..m {
                    let mut v = vec![0f32; vocab];
                    std::ptr::copy_nonoverlapping(
                        p.add(i * vocab * 4),
                        v.as_mut_ptr() as *mut u8,
                        vocab * 4,
                    );
                    out.push(v);
                }
                self.vk.unmap(&self.batch.blogits_host);
            }
            return Ok(out);
        }
        Ok(Vec::new())
    }

    /// Forward a batch and return target logits for every token in the batch
    /// (used by speculative verification).
    pub fn forward_batch_logits(&mut self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        self.forward_batch_impl(tokens, 2, false)
    }

    pub fn forward_batch(&mut self, tokens: &[u32], want_last_logits: bool) -> Result<(), String> {
        self.forward_batch_impl(tokens, if want_last_logits { 1 } else { 0 }, false)
            .map(|_| ())
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {
        self.prefill_with_snapshots(prompt, &[]).map(|_| ())
    }

    /// Prefill while saving full state snapshots after the selected token
    /// counts (`snap_after`, 1-based counts within `prompt`; positions equal to
    /// `prompt.len()` are handled by the caller's prefill snapshot). Returns
    /// `(absolute_position, state_bytes)` for each snapshot, in order.
    /// Uses batched forward chunks (`INF_Q35_BATCH`, default 16 tokens, 0 =
    /// token-by-token), breaking chunks at requested snapshot positions.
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
        let batch_max = std::env::var("INF_Q35_BATCH")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(BATCH_MAX)
            .min(BATCH_MAX);
        let mut out = Vec::new();
        if batch_max == 0 {
            for (i, &t) in prompt.iter().enumerate() {
                let processed = i + 1;
                self.forward_token(t, processed == n)?;
                if processed < n && snap_after.contains(&processed) {
                    let data = self.snapshot_state()?;
                    out.push((self.pos, data));
                }
            }
            return Ok(out);
        }
        let mut done = 0usize;
        while done < n {
            let mut end = (done + batch_max).min(n);
            // Never step past a requested snapshot position.
            if let Some(&s) = snap_after.iter().filter(|&&s| s > done).min() {
                if s < end {
                    end = s;
                }
            }
            self.forward_batch(&prompt[done..end], end == n)?;
            done = end;
            if done < n && snap_after.contains(&done) {
                let ts = std::time::Instant::now();
                let data = self.snapshot_state()?;
                if std::env::var("INF_SNAP_DEBUG").is_ok() {
                    eprintln!(
                        "[snap] qwen35 prefill snapshot pos={} {:.1} ms ({} bytes)",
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

