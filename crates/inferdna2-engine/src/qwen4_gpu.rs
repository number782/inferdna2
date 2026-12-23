//! Qwen4 GPU offload layer for `Qwen4Cpu`: routes the heavy MoE expert and
//! lm_head GEMVs to Vulkan while the host keeps orchestration/state.
//!
//! Design (bring-up): the raw expert tensors (all layers) are copied once
//! from the mmap into VirtualAlloc'd RAM and imported via
//! `VK_EXT_external_memory_host` (same pattern as qwen35moe); per token the
//! 8 selected experts per layer are DMA-copied into a small VRAM scratch
//! buffer and run through the existing `gemv_*` kernels
//! (`dispatch_gemv`/`dispatch_gemv_extra`). The Q6_K output head and the
//! 40 shared experts are resident in VRAM. No expert cache yet; per-call
//! submit/wait as a first step. Host orchestration (mHC/GDN/QSA/PLE) stays
//! in `qwen4_cpu.rs` for now.

use std::ffi::c_void;
use std::time::Instant;

use ash::vk;

use inferdna2_gguf::{GgmlType, GgufSet, dequantize_row};
use inferdna2_kernels::FwdKernels;
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s};

use crate::qwen4exp::f32_to_bf16;

use super::{
    MatRef, alloc_bytes, alloc_f32, barrier, dispatch_gemv, dispatch_gemv_extra,
    dispatch_gemv_extra_batch, dispatch_gemv_iq_batch, extra_iq_table_bytes, gemv_r4_on,
    iq_extra_ty_code, iq_ty_code, mk_set, upload_bytes, upload_bytes_at,
};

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

const ALIGN: u64 = 256;
/// Batch slots: X slots hold input vectors (`X_SLOT` f32 each; slot 0 shared
/// by gate/up batches, slots 0..8 the selected experts' h for down, slot 8
/// the shared h); O slots hold outputs (`O_SLOT` f32 each).
const X_SLOT: usize = 8192;
const N_XSLOT: usize = 9;
const O_SLOT: usize = 12288;
const N_OSLOT: usize = 20;
/// Per-layer VRAM expert cache slots (selected experts are copied here from
/// the host arena on misses; LRU eviction). Round 102 sizes the slot count
/// from the free device-local budget at open (bounded by `CACHE_SLOTS_MAX`),
/// leaving `CACHE_RESERVE_BYTES` unused; `INF_QWEN4_CACHE_SLOTS` overrides it.
const CACHE_SLOTS_DEFAULT: usize = 64;
const CACHE_SLOTS_MAX: usize = 256;
const CACHE_RESERVE_BYTES: u64 = 512 * 1024 * 1024;
/// `MatRef.off` (and kernel `w_byte_off`) are u32: offsets into the single
/// expert-cache buffer must stay below 4 GiB, so cache data is capped just
/// under 4 GiB (90 slots on Qwen4-35B's ~45 MiB/slot; 4 GiB+ would wrap).
const CACHE_MAX_U32_BYTES: u64 = 4 * 1024 * 1024 * 1024 - 1024 * 1024;

fn align_up(v: u64, a: u64) -> u64 {
    v.div_ceil(a) * a
}

#[derive(Clone, Copy)]
struct ExpertInfo {
    gate_ty: GgmlType,
    up_ty: GgmlType,
    down_ty: GgmlType,
    gate_b: u64,
    up_b: u64,
    down_b: u64,
    ag: u64,
    au: u64,
    stride: u64,
}

struct KSets {
    q4k: vk::DescriptorSet,
    q5k: vk::DescriptorSet,
    q6k: vk::DescriptorSet,
    q8k0: vk::DescriptorSet,
    bf16: vk::DescriptorSet,
    iq: vk::DescriptorSet,
    extra: vk::DescriptorSet,
}

impl KSets {
    fn new(
        vk: &Vulkan,
        k: &FwdKernels,
        w: &Buffer,
        x: &Buffer,
        o: &Buffer,
        tab: &Buffer,
    ) -> Self {
        Self {
            q4k: mk_set(
                vk,
                if gemv_r4_on() { &k.gemv_q4k_r4 } else { &k.gemv_q4k },
                &[(w, 0), (x, 0), (o, 0)],
            ),
            q5k: mk_set(vk, &k.gemv_q5k, &[(w, 0), (x, 0), (o, 0)]),
            q6k: mk_set(vk, &k.gemv_q6k, &[(w, 0), (x, 0), (o, 0)]),
            q8k0: mk_set(vk, &k.gemv_q8k0, &[(w, 0), (x, 0), (o, 0)]),
            bf16: mk_set(vk, &k.gemv_bf16, &[(w, 0), (x, 0), (o, 0)]),
            iq: mk_set(vk, &k.gemv_iq, &[(w, 0), (x, 0), (o, 0)]),
            extra: mk_set(vk, &k.gemv_iq_extra, &[(w, 0), (x, 0), (o, 0), (tab, 0)]),
        }
    }

    fn for_ty(&self, ty: GgmlType) -> Option<vk::DescriptorSet> {
        match ty {
            GgmlType::Q4_K => Some(self.q4k),
            GgmlType::Q5_K => Some(self.q5k),
            GgmlType::Q6_K => Some(self.q6k),
            GgmlType::Q8_0 => Some(self.q8k0),
            GgmlType::BF16 => Some(self.bf16),
            GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL => Some(self.iq),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
enum WKind {
    Head,
    Shared,
    Scratch,
    Dense,
    Cache,
}

impl WKind {
    fn id(self) -> u8 {
        match self {
            WKind::Head => 0,
            WKind::Shared => 1,
            WKind::Scratch => 2,
            WKind::Dense => 3,
            WKind::Cache => 4,
        }
    }
}

struct WBuf {
    buf: Buffer,
    tab_word: u32,
    sets: KSets,
}

/// Per-GDN-layer descriptor sets: qkv projection (X=x) and ssm_out (X=gn).
struct GdnSets {
    qkv: vk::DescriptorSet,
    out: vk::DescriptorSet,
}

/// GPU PLE pipeline state (layer 1): f32 key/value/conv weights, gammas,
/// residual/emb inputs (host-visible), intermediates (device), conv history
/// (device, persistent), and the descriptor sets for the 7 dispatches.
struct PleGpu {
    key: Buffer,
    val: Buffer,
    wconv: Buffer,
    gkey: Buffer,
    gq: Buffer,
    gconv: Buffer,
    emb: Buffer,
    key_out: Buffer,
    val_out: Buffer,
    kn: Buffer,
    qn: Buffer,
    gate: Buffer,
    norm: Buffer,
    hist: Buffer,
    hidden: usize,
    hc: usize,
    emb_dim: usize,
    kern: usize,
    ngram: usize,
    eps: f32,
    set_key: vk::DescriptorSet,
    set_val: vk::DescriptorSet,
    set_norm_key: vk::DescriptorSet,
    set_norm_q: vk::DescriptorSet,
    set_gate: vk::DescriptorSet,
    set_ng: vk::DescriptorSet,
    set_conv: vk::DescriptorSet,
}

fn gemv_kernel<'a>(k: &'a FwdKernels, ty: GgmlType) -> Result<&'a Kernel, String> {
    match ty {
        GgmlType::Q4_K => Ok(if gemv_r4_on() {
            &k.gemv_q4k_r4
        } else {
            &k.gemv_q4k
        }),
        GgmlType::Q5_K => Ok(&k.gemv_q5k),
        GgmlType::Q6_K => Ok(&k.gemv_q6k),
        GgmlType::Q8_0 => Ok(&k.gemv_q8k0),
        GgmlType::BF16 => Ok(&k.gemv_bf16),
        GgmlType::IQ2_S
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::IQ4_XS
        | GgmlType::IQ4_NL => Ok(&k.gemv_iq),
        other => Err(format!("unsupported gemv weight type {}", other.name())),
    }
}

fn fill_zero(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, b: &Buffer) -> Result<(), String> {
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    unsafe {
        vk.device
            .cmd_fill_buffer(cmd, b.buffer, 0, b.size, 0u32);
    }
    vk.end_cmd(cmd);
    vk.submit_wait(vk.compute.handle, cmd, fence);
    Ok(())
}

fn load_tensor_f32(g: &GgufSet, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    let b = g.tensor_bytes(name).ok_or_else(|| format!("cannot read {name}"))?;
    let mut out = vec![0f32; t.n_elements as usize];
    dequantize_row(t.ty, b, &mut out).map_err(|e| format!("{name}: {e}"))?;
    Ok(out)
}

fn upload_f32_device(vk: &Vulkan, data: &[f32]) -> Result<Buffer, String> {
    let mut bytes = vec![0u8; data.len() * 4];
    for (i, v) in data.iter().enumerate() {
        bytes[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let b = alloc_bytes(vk, (data.len() * 4).max(4) as u64)?;
    upload_bytes(vk, &b, &bytes)?;
    Ok(b)
}

/// GPU offload context owned by `Qwen4Cpu` (`INF_QWEN4_GPU=1`).
pub struct Qwen4Gpu {
    vk: Vulkan,
    kernels: FwdKernels,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    /// Dedicated MoE command buffer/fence so the MoE submit can be deferred
    /// (submitted async, waited by the next pipe's submit) and overlap the
    /// next pipe's host recording.
    moe_cmd: vk::CommandBuffer,
    moe_fence: vk::Fence,
    moe_pending: std::cell::Cell<bool>,
    x_buf: Buffer,
    o_buf: Buffer,
    extra_tab: Buffer,
    x_cap: usize,
    o_cap: usize,
    batch_sets:
        std::cell::RefCell<std::collections::HashMap<(u8, u8, u16, u16), vk::DescriptorSet>>,
    /// Fixed `silu_mul` sets for the fused MoE submit: O slot 2k (gate) and
    /// O slot 2k+1 (up) -> X slot k (h); k=0..8 (8 experts + shared at k=8).
    silu_sets: Vec<vk::DescriptorSet>,
    /// Device-local mixed output for the fused attn-mHC + GDN/QSA submits,
    /// plus a cache of GEMV sets reading their X directly from it.
    mhc_mix_dev: Buffer,
    mhc_mixed_set_dev: vk::DescriptorSet,
    dev_sets: std::cell::RefCell<std::collections::HashMap<(u8, u16), vk::DescriptorSet>>,
    head: WBuf,
    head_mat: MatRef,
    shared: WBuf,
    shared_mats: Vec<[MatRef; 3]>,
    scratch: WBuf,
    dense: WBuf,
    cache: WBuf,
    cache_base: Vec<u64>,
    cache_slots: usize,
    poll: super::PollSync,
    cache_ids: std::cell::RefCell<Vec<Vec<u32>>>,
    cache_tick: std::cell::RefCell<Vec<Vec<u64>>>,
    cache_clock: std::cell::Cell<u64>,
    // mHC GPU pipeline scratch (residual/norm input host-visible; intermediate
    // buffers device-local; mixed/inject read back).
    mhc_res: Buffer,
    res_host: Buffer,
    mhc_xn: Buffer,
    mhc_proj: Buffer,
    mhc_lo: Buffer,
    mhc_gate: Buffer,
    mhc_mix: Buffer,
    mhc_inj: Buffer,
    mhc_hc: usize,
    mhc_lo_rank: usize,
    mhc_eps: f32,
    mhc_tab: u32,
    /// Per-(layer,mix) mHC norm sets: [attn, ffn]; bind the persistent
    /// host-visible residual `mhc_res`, the layer's norm gamma in `hc_norm_gpu`,
    /// and `mhc_xn`.
    mhc_norm_sets: Vec<[vk::DescriptorSet; 2]>,
    mhc_head_norm_set: vk::DescriptorSet,
    head_down_set: vk::DescriptorSet,
    head_up_set: vk::DescriptorSet,
    head_x_set: vk::DescriptorSet,
    hc_norm_gpu: Buffer,
    /// Device-local attention blocks / MoE output and their combine sources:
    /// GDN `ssm_out` writes `gdn_blk_dev`; QSA `wo` writes `wo_out`; MoE
    /// reduction writes `moe_out_dev`. No per-layer block D2H/U.
    gdn_blk_dev: Buffer,
    moe_out_dev: Buffer,
    mhc_combine_moe_set: vk::DescriptorSet,
    mhc_combine_gdn_set: vk::DescriptorSet,
    /// QSA wo fusion: attn (host) -> wo GEMV (dense @ wo_in -> wo_out dev)
    /// -> combine -> ffn mHC read + router, in one submit.
    wo_in: Buffer,
    wo_out: Buffer,
    wo_sets: std::cell::RefCell<std::collections::HashMap<u8, vk::DescriptorSet>>,
    mhc_combine_wo_set: vk::DescriptorSet,
    mhc_lo_set: vk::DescriptorSet,
    mhc_mixed_set: vk::DescriptorSet,
    mhc_down_set: vk::DescriptorSet,
    mhc_up_set: vk::DescriptorSet,
    // MoE router (F32 [n_experts, hidden] per layer) run inside the ffn mHC
    // submit: reads mhc_mix (mixed) directly, writes router_out.
    router_w: Buffer,
    router_off: Vec<u32>,
    router_out: Buffer,
    mhc_router_set: vk::DescriptorSet,
    mhc_router_dev_set: vk::DescriptorSet,
    router_n: usize,
    /// Shared-expert gate vectors for all layers (f32, device) and the MoE
    /// reduce dispatch set: O(down slots), X(mixed dev), GV, OUT(moe_out_dev).
    shexp_gate_gpu: Buffer,
    moe_reduce_set: vk::DescriptorSet,
    moe_silu_set: vk::DescriptorSet,
    /// Gate/up GEMV sets reading X from `mhc_mix_dev` (ffn mixed, device),
    /// keyed (WKind, kernel id, O slot).
    moe_gate_sets: std::cell::RefCell<std::collections::HashMap<(u8, u8, u16), vk::DescriptorSet>>,
    /// Batched routed-expert GEMV sets (grid z = expert): W = cache, X =
    /// mhc_mix_dev (gate/up) or x_buf (down), O = o_buf at 0, plus extra_tab.
    moe_gate_batch_iq: vk::DescriptorSet,
    moe_gate_batch_extra: vk::DescriptorSet,
    moe_down_batch_iq: vk::DescriptorSet,
    moe_down_batch_extra: vk::DescriptorSet,
    /// Small-in_dim (<=512) routed down: 8-row/wave IQ batch (W=cache,
    /// X=x_buf, O=o_buf).
    moe_down8_iq_set: vk::DescriptorSet,
    /// Fused gate+up+SwiGLU sets: routed IQ batch (W=cache, X=mhc_mix_dev,
    /// O=x_buf slot 0) and shared Q8_0 (W=shared, X=mhc_mix_dev, O=x_buf
    /// slot 8).
    moe_gateup_iq_set: vk::DescriptorSet,
    shexp_gateup_set: vk::DescriptorSet,
    // GDN GPU pipeline: f32 aux (conv/dt/a/norm), projections from dense,
    // recurrent state on device, one submit per GDN layer.
    gdn_aux: Buffer,
    gdn_aux_off: Vec<[u32; 4]>,
    gdn_x: Buffer,
    gdn_out: Buffer,
    gdn_qkvz: Buffer,
    gdn_ba: Buffer,
    gdn_y: Buffer,
    gdn_dout: Buffer,
    gdn_gn: Buffer,
    gdn_conv_state: Buffer,
    gdn_delta_state: Buffer,
    gdn_conv_stride: u32,
    gdn_delta_stride: u32,
    gdn_hidden: usize,
    gdn_conv_ch: usize,
    gdn_value_dim: usize,
    gdn_rank: usize,
    gdn_state: usize,
    gdn_groups: usize,
    gdn_convk: usize,
    gdn_sets: Vec<Option<GdnSets>>,
    gdn_ba_set: vk::DescriptorSet,
    /// Fused mHC+GDN variants: qkv and beta/alpha GEMVs read X from
    /// `mhc_mix_dev` and write the dedicated `gdn_qkvz`/`gdn_ba` buffers.
    gdn_qkv_dev: Vec<Option<vk::DescriptorSet>>,
    gdn_ba_dev_set: vk::DescriptorSet,
    gdn_conv_set: vk::DescriptorSet,
    gdn_delta_set: vk::DescriptorSet,
    gdn_gnorm_set: vk::DescriptorSet,
    gdn_delta_gnorm_set: vk::DescriptorSet,
    ple: Option<PleGpu>,
    mhc: Vec<[MatRef; 4]>,
    head_down: MatRef,
    head_up: MatRef,
    gdn: Vec<Option<[MatRef; 3]>>,
    qsa: Vec<Option<[MatRef; 6]>>,
    exp: Vec<ExpertInfo>,
    arena: Vec<Buffer>,
    arena_ptrs: Vec<*mut u8>,
    arena_idx: Vec<[usize; 3]>,
    pub calls: std::cell::Cell<u64>,
}

fn table_words() -> Vec<u32> {
    inferdna2_gguf::iq_tables::table_words()
}

/// Append one 2-D weight tensor to a dense-parts list; returns its part index.
fn push_dense(
    g: &GgufSet,
    parts: &mut Vec<Vec<u8>>,
    info: &mut Vec<(GgmlType, u32, u32)>,
    name: &str,
) -> Result<usize, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    if t.dims.len() < 2 {
        return Err(format!("{name}: expected a 2-D weight, dims {:?}", t.dims));
    }
    let b = g.tensor_bytes(name).ok_or_else(|| format!("cannot read {name}"))?;
    parts.push(b.to_vec());
    info.push((t.ty, t.dims[0] as u32, t.dims[1] as u32));
    Ok(parts.len() - 1)
}

/// Assemble a weights buffer: parts at 256-byte-aligned offsets, followed by
/// the standard IQ tables. Returns the buffer, part offsets, and table word.
fn build_weight_buffer(
    vk: &Vulkan,
    kernels: &FwdKernels,
    parts: &[&[u8]],
    x: &Buffer,
    o: &Buffer,
    extra_tab: &Buffer,
) -> Result<(WBuf, Vec<u64>), String> {
    let mut offs = Vec::with_capacity(parts.len());
    let mut total = 0u64;
    for p in parts {
        total = align_up(total, ALIGN);
        offs.push(total);
        total += p.len() as u64;
    }
    total = align_up(total, ALIGN);
    let tab_off = total;
    let tw = table_words();
    let tab_bytes = (tw.len() * 4) as u64;
    let mut bytes = vec![0u8; (tab_off + tab_bytes) as usize];
    for (p, &off) in parts.iter().zip(offs.iter()) {
        bytes[off as usize..off as usize + p.len()].copy_from_slice(p);
    }
    for (i, w) in tw.iter().enumerate() {
        let o = tab_off as usize + i * 4;
        bytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
    }
    let buf = alloc_bytes(vk, bytes.len() as u64)?;
    upload_bytes(vk, &buf, &bytes)?;
    let sets = KSets::new(vk, kernels, &buf, x, o, extra_tab);
    Ok((
        WBuf {
            buf,
            tab_word: (tab_off / 4) as u32,
            sets,
        },
        offs,
    ))
}

impl Qwen4Gpu {
    /// Initialize GPU offload: upload the Q6_K head + 40 shared experts, copy
    /// all expert tensors into an imported host arena and allocate scratch.
    pub fn open(
        g: &GgufSet,
        n_layer: usize,
        hidden: usize,
        ff: usize,
        n_experts: usize,
        vocab: usize,
        recurrent: &[bool],
        hc: usize,
        lo_rank: usize,
        eps: f32,
        ssm_groups: usize,
        ssm_rank: usize,
        ssm_state: usize,
        ssm_conv: usize,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let vk = Vulkan::new()?;
        let kernels = FwdKernels::new(&vk)?;
        let pool = vk.create_command_pool(vk.compute.family);
        let cmds = vk.allocate_command_buffers(pool, 2);
        let cmd = cmds[0];
        let moe_cmd = cmds[1];
        let fence = vk.create_fence();
        let moe_fence = vk.create_fence();
        // Host-visible mapped I/O vectors.
        let x_cap = X_SLOT;
        let o_cap = vocab.max(O_SLOT * N_OSLOT);
        let x_buf = alloc_f32(&vk, (X_SLOT * N_XSLOT) as u64, true)?;
        let o_buf = alloc_f32(&vk, o_cap as u64, true)?;
        let mut silu_sets = Vec::with_capacity(9);
        for k in 0..9usize {
            let g_off = (2 * k * O_SLOT * 4) as u64;
            let u_off = ((2 * k + 1) * O_SLOT * 4) as u64;
            let h_off = (k * X_SLOT * 4) as u64;
            silu_sets.push(mk_set(
                &vk,
                &kernels.silu_mul,
                &[(&o_buf, g_off), (&o_buf, u_off), (&x_buf, h_off)],
            ));
        }
        let tw = table_words();
        let table_bytes = (tw.len() * 4) as u64;
        // Extra-IQ table buffer.
        let ext = extra_iq_table_bytes();
        let extra_tab = vk
            .create_buffer(
                ext.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .map_err(|e| format!("extra table alloc: {e}"))?;
        upload_bytes(&vk, &extra_tab, &ext)?;

        // ---- head: output.weight Q6_K
        let head_name = "output.weight";
        let ht = g.tensor(head_name).ok_or("missing output.weight")?;
        let hb = g.tensor_bytes(head_name).ok_or("cannot read output.weight")?;
        let (head_wb, _ho) = build_weight_buffer(&vk, &kernels, &[hb], &x_buf, &o_buf, &extra_tab)?;
        let head_mat = MatRef {
            off: 0,
            ty: ht.ty,
            in_dim: hidden as u32,
            out_dim: vocab as u32,
        };

        // ---- shared experts: 40 layers x (gate, up, down) Q8_0 resident
        let mut shared_parts: Vec<Vec<u8>> = Vec::with_capacity(n_layer * 3);
        for l in 0..n_layer {
            for suffix in [
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ] {
                let name = format!("blk.{l}.{suffix}");
                let b = g.tensor_bytes(&name).ok_or_else(|| format!("missing {name}"))?;
                shared_parts.push(b.to_vec());
            }
        }
        let refs: Vec<&[u8]> = shared_parts.iter().map(|v| v.as_slice()).collect();
        let (shared_wb, soffs) = build_weight_buffer(&vk, &kernels, &refs, &x_buf, &o_buf, &extra_tab)?;
        let mut shared_mats = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let base = l * 3;
            let gate_ty = g
                .tensor(&format!("blk.{l}.ffn_gate_shexp.weight"))
                .map(|t| t.ty)
                .unwrap_or(GgmlType::Q8_0);
            let up_ty = g
                .tensor(&format!("blk.{l}.ffn_up_shexp.weight"))
                .map(|t| t.ty)
                .unwrap_or(GgmlType::Q8_0);
            let down_ty = g
                .tensor(&format!("blk.{l}.ffn_down_shexp.weight"))
                .map(|t| t.ty)
                .unwrap_or(GgmlType::Q8_0);
            shared_mats.push([
                MatRef {
                    off: soffs[base] as u32,
                    ty: gate_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                MatRef {
                    off: soffs[base + 1] as u32,
                    ty: up_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                MatRef {
                    off: soffs[base + 2] as u32,
                    ty: down_ty,
                    in_dim: ff as u32,
                    out_dim: hidden as u32,
                },
            ]);
        }
        drop(shared_parts);

        // ---- dense projections: mHC down/up, GDN qkv/beta/out, QSA
        //      indexer/qkv/out, head mixer down/up.
        let mut dparts: Vec<Vec<u8>> = Vec::new();
        let mut dinfo: Vec<(GgmlType, u32, u32)> = Vec::new();
        let mut mhc_i = vec![[0usize; 4]; n_layer];
        let mut gdn_i: Vec<Option<[usize; 3]>> = vec![None; n_layer];
        let mut qsa_i: Vec<Option<[usize; 6]>> = vec![None; n_layer];
        for l in 0..n_layer {
            let pre = format!("blk.{l}.");
            for (k, suf) in [
                "hc_attn_down_inject.weight",
                "hc_attn_up.weight",
                "hc_ffn_down_inject.weight",
                "hc_ffn_up.weight",
            ]
            .iter()
            .enumerate()
            {
                mhc_i[l][k] = push_dense(&g, &mut dparts, &mut dinfo, &format!("{pre}{suf}"))?;
            }
            if recurrent.get(l).copied().unwrap_or(false) {
                let mut a = [0usize; 3];
                for (k, suf) in [
                    "attn_qkv_gate.weight",
                    "ssm_beta_alpha.weight",
                    "ssm_out.weight",
                ]
                .iter()
                .enumerate()
                {
                    a[k] = push_dense(&g, &mut dparts, &mut dinfo, &format!("{pre}{suf}"))?;
                }
                gdn_i[l] = Some(a);
            } else {
                let mut a = [0usize; 6];
                for (k, suf) in [
                    "indexer.q_proj.weight",
                    "indexer.k_proj.weight",
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                ]
                .iter()
                .enumerate()
                {
                    a[k] = push_dense(&g, &mut dparts, &mut dinfo, &format!("{pre}{suf}"))?;
                }
                qsa_i[l] = Some(a);
            }
        }
        let hdi = push_dense(&g, &mut dparts, &mut dinfo, "output_hc_down.weight")?;
        let hui = push_dense(&g, &mut dparts, &mut dinfo, "output_hc_up.weight")?;
        let dense_mib: f64 = dparts.iter().map(|p| p.len() as f64).sum::<f64>() / 1048576.0;
        let drefs: Vec<&[u8]> = dparts.iter().map(|v| v.as_slice()).collect();
        let (dense_wb, doffs) =
            build_weight_buffer(&vk, &kernels, &drefs, &x_buf, &o_buf, &extra_tab)?;
        drop(dparts);
        let mkm = |idx: usize| -> MatRef {
            MatRef {
                off: doffs[idx] as u32,
                ty: dinfo[idx].0,
                in_dim: dinfo[idx].1,
                out_dim: dinfo[idx].2,
            }
        };
        let mhc_mats: Vec<[MatRef; 4]> = (0..n_layer)
            .map(|l| {
                [
                    mkm(mhc_i[l][0]),
                    mkm(mhc_i[l][1]),
                    mkm(mhc_i[l][2]),
                    mkm(mhc_i[l][3]),
                ]
            })
            .collect();
        let gdn_mats: Vec<Option<[MatRef; 3]>> = gdn_i
            .iter()
            .map(|o| o.map(|a| [mkm(a[0]), mkm(a[1]), mkm(a[2])]))
            .collect();
        let qsa_mats: Vec<Option<[MatRef; 6]>> = qsa_i
            .iter()
            .map(|o| o.map(|a| [mkm(a[0]), mkm(a[1]), mkm(a[2]), mkm(a[3]), mkm(a[4]), mkm(a[5])]))
            .collect();
        let head_down = mkm(hdi);
        let head_up = mkm(hui);
        if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
            for l in 0..n_layer {
                if let Some(q) = qsa_mats[l] {
                    eprintln!(
                        "[qwen4-qsa] l={l} idx_q={} idx_k={} wq={} wk={} wv={} wo={}",
                        q[0].ty.name(),
                        q[1].ty.name(),
                        q[2].ty.name(),
                        q[3].ty.name(),
                        q[4].ty.name(),
                        q[5].ty.name()
                    );
                }
            }
        }

        // ---- mHC GPU read pipeline scratch + descriptor sets
        let mhc_dim = hc * hidden;
        // Persistent host-visible residual: GPU PLE/combine/mHC read/write it
        // directly; host only initialises it per token and reads it for the
        // head mixer (no per-layer residual uploads).
        let mhc_res = alloc_f32(&vk, mhc_dim as u64, false)?;
        let res_host = alloc_f32(&vk, mhc_dim as u64, true)?;
        let mhc_xn = alloc_f32(&vk, mhc_dim as u64, false)?;
        let mhc_proj = alloc_f32(&vk, (lo_rank + hc) as u64, false)?;
        let mhc_lo = alloc_f32(&vk, lo_rank as u64, false)?;
        let mhc_gate = alloc_f32(&vk, mhc_dim as u64, false)?;
        let mhc_mix = alloc_f32(&vk, hidden as u64, true)?;
        let mhc_inj = alloc_f32(&vk, hc as u64, true)?;
        // HC norm gammas for all layers packed in one device buffer; one
        // mhc_norm set per (layer, attn/ffn) so no per-read norm upload.
        let mut norm_bytes: Vec<u8> = Vec::new();
        let mut norm_off: Vec<[u64; 2]> = vec![[0; 2]; n_layer];
        for l in 0..n_layer {
            for (k, nm) in [
                "hc_attn_norm.weight",
                "hc_ffn_norm.weight",
            ]
            .iter()
            .enumerate()
            {
                let vals = load_tensor_f32(&g, &format!("blk.{l}.{nm}"))?;
                if vals.len() != mhc_dim {
                    return Err(format!(
                        "blk.{l}.{nm}: len {} != mhc_dim {mhc_dim}",
                        vals.len()
                    ));
                }
                while norm_bytes.len() % 256 != 0 {
                    norm_bytes.push(0);
                }
                norm_off[l][k] = norm_bytes.len() as u64;
                for v in &vals {
                    norm_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let hv = load_tensor_f32(&g, "output_hc_norm.weight")?;
        if hv.len() != mhc_dim {
            return Err(format!(
                "output_hc_norm.weight: len {} != mhc_dim {mhc_dim}",
                hv.len()
            ));
        }
        while norm_bytes.len() % 256 != 0 {
            norm_bytes.push(0);
        }
        let head_norm_off = norm_bytes.len() as u64;
        for v in &hv {
            norm_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let hc_norm_gpu = alloc_bytes(&vk, norm_bytes.len().max(256) as u64)?;
        upload_bytes(&vk, &hc_norm_gpu, &norm_bytes)?;
        drop(norm_bytes);
        let mut mhc_norm_sets: Vec<[vk::DescriptorSet; 2]> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let a = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][0]), (&mhc_xn, 0)],
            );
            let f = mk_set(
                &vk,
                &kernels.mhc_norm,
                &[(&mhc_res, 0), (&hc_norm_gpu, norm_off[l][1]), (&mhc_xn, 0)],
            );
            mhc_norm_sets.push([a, f]);
        }
        let mhc_head_norm_set = mk_set(
            &vk,
            &kernels.mhc_norm,
            &[(&mhc_res, 0), (&hc_norm_gpu, head_norm_off), (&mhc_xn, 0)],
        );
        let head_down_set = mk_set(
            &vk,
            gemv_kernel(&kernels, head_down.ty)?,
            &[(&dense_wb.buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let head_up_set = mk_set(
            &vk,
            gemv_kernel(&kernels, head_up.ty)?,
            &[(&dense_wb.buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );
        let head_x_set = mk_set(
            &vk,
            gemv_kernel(&kernels, head_mat.ty)?,
            &[(&head_wb.buf, 0), (&mhc_mix, 0), (&o_buf, 0)],
        );
        let gdn_blk_dev = alloc_f32(&vk, hidden as u64, false)?;
        let moe_out_dev = alloc_f32(&vk, hidden as u64, false)?;
        let mhc_combine_moe_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&moe_out_dev, 0), (&mhc_inj, 0)],
        );
        let mhc_combine_gdn_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&gdn_blk_dev, 0), (&mhc_inj, 0)],
        );
        // QSA attention output is n_head*hd = 2*hidden on Qwen4 (4096).
        let wo_in = alloc_f32(&vk, (hidden * 2) as u64, true)?;
        let wo_out = alloc_f32(&vk, hidden as u64, false)?;
        let mhc_combine_wo_set = mk_set(
            &vk,
            &kernels.mhc_combine,
            &[(&mhc_res, 0), (&wo_out, 0), (&mhc_inj, 0)],
        );
        let moe_silu_set = mk_set(
            &vk,
            &kernels.silu_mul_multi,
            &[(&o_buf, 0), (&x_buf, 0)],
        );
        let mhc_lo_set = mk_set(
            &vk,
            &kernels.mhc_lo,
            &[(&mhc_proj, 0), (&mhc_lo, 0), (&mhc_inj, 0)],
        );
        let mhc_mixed_set = mk_set(
            &vk,
            &kernels.mhc_mixed,
            &[(&mhc_xn, 0), (&mhc_gate, 0), (&mhc_mix, 0)],
        );
        let mhc_mix_dev = alloc_f32(&vk, hidden as u64, false)?;
        let mhc_mixed_set_dev = mk_set(
            &vk,
            &kernels.mhc_mixed,
            &[(&mhc_xn, 0), (&mhc_gate, 0), (&mhc_mix_dev, 0)],
        );
        let mhc_down_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_xn, 0), (&mhc_proj, 0)],
        );
        let mhc_up_set = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&dense_wb.buf, 0), (&mhc_lo, 0), (&mhc_gate, 0)],
        );
        let mhc_tab = dense_wb.tab_word;

        // Routers: F32 [n_experts, hidden] per layer, appended to one buffer
        // (gemv_f32 word offsets). Run at the end of the ffn mHC read submit.
        let mut rbytes: Vec<u8> = Vec::new();
        let mut router_off = vec![0u32; n_layer];
        for l in 0..n_layer {
            let nm = format!("blk.{l}.ffn_gate_inp.weight");
            let t = g.tensor(&nm).ok_or_else(|| format!("missing {nm}"))?;
            if t.ty != GgmlType::F32 {
                return Err(format!("{nm}: expected F32 router, got {}", t.ty.name()));
            }
            let b = g.tensor_bytes(&nm).ok_or_else(|| format!("cannot read {nm}"))?;
            while rbytes.len() % 256 != 0 {
                rbytes.push(0);
            }
            router_off[l] = (rbytes.len() / 4) as u32;
            rbytes.extend_from_slice(b);
        }
        let router_w = alloc_bytes(&vk, rbytes.len().max(256) as u64)?;
        upload_bytes(&vk, &router_w, &rbytes)?;
        drop(rbytes);
        let router_out = alloc_f32(&vk, n_experts as u64, true)?;
        let mhc_router_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix, 0), (&router_out, 0)],
        );
        let mhc_router_dev_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix_dev, 0), (&router_out, 0)],
        );
        // Shared-expert gate vectors (f32, device) for the GPU MoE reduction.
        let mut sgbytes: Vec<u8> = Vec::with_capacity(n_layer * hidden * 4);
        for l in 0..n_layer {
            let gv = load_tensor_f32(&g, &format!("blk.{l}.ffn_gate_inp_shexp.weight"))?;
            if gv.len() != hidden {
                return Err(format!(
                    "blk.{l}.ffn_gate_inp_shexp.weight: len {} != hidden {hidden}",
                    gv.len()
                ));
            }
            for v in &gv {
                sgbytes.extend_from_slice(&v.to_le_bytes());
            }
        }
        let shexp_gate_gpu = alloc_bytes(&vk, sgbytes.len().max(256) as u64)?;
        upload_bytes(&vk, &shexp_gate_gpu, &sgbytes)?;
        drop(sgbytes);
        let moe_reduce_set = mk_set(
            &vk,
            &kernels.moe_reduce_mix,
            &[
                (&o_buf, 0),
                (&mhc_mix_dev, 0),
                (&shexp_gate_gpu, 0),
                (&moe_out_dev, 0),
            ],
        );

        // ---- GDN GPU pipeline setup (per-layer f32 aux + device state).
        let gdn_hidden = hidden;
        let gdn_value_dim = ssm_rank * ssm_state;
        let gdn_conv_ch = 2 * ssm_groups * ssm_state + gdn_value_dim;
        let gdn_convk = ssm_conv;
        let gdn_conv_stride = (gdn_conv_ch * (gdn_convk - 1)) as u32;
        let gdn_delta_stride = (ssm_rank * ssm_state * ssm_state) as u32;
        let mut gbytes: Vec<u8> = Vec::new();
        let mut gdn_aux_off = vec![[0u32; 4]; n_layer];
        for l in 0..n_layer {
            if !recurrent.get(l).copied().unwrap_or(false) {
                continue;
            }
            for (k, name) in [
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_a",
                "ssm_norm.weight",
            ]
            .iter()
            .enumerate()
            {
                let nm = format!("blk.{l}.{name}");
                let t = g.tensor(&nm).ok_or_else(|| format!("missing {nm}"))?;
                if t.ty != GgmlType::F32 {
                    return Err(format!("{nm}: expected F32, got {}", t.ty.name()));
                }
                let b = g.tensor_bytes(&nm).ok_or_else(|| format!("cannot read {nm}"))?;
                while gbytes.len() % 256 != 0 {
                    gbytes.push(0);
                }
                let off = gbytes.len() as u32;
                gbytes.extend_from_slice(b);
                gdn_aux_off[l][k] = off / 4;
            }
        }
        let gdn_aux = alloc_bytes(&vk, gbytes.len().max(256) as u64)?;
        if !gbytes.is_empty() {
            upload_bytes(&vk, &gdn_aux, &gbytes)?;
        }
        drop(gbytes);
        let gdn_x = alloc_f32(&vk, gdn_hidden as u64, true)?;
        let gdn_out = alloc_f32(&vk, gdn_hidden as u64, true)?;
        let gdn_qkvz = alloc_f32(&vk, (gdn_conv_ch + gdn_value_dim) as u64, false)?;
        let gdn_ba = alloc_f32(&vk, (2 * ssm_rank) as u64, false)?;
        let gdn_y = alloc_f32(&vk, gdn_conv_ch as u64, false)?;
        let gdn_dout = alloc_f32(&vk, gdn_value_dim as u64, false)?;
        let gdn_gn = alloc_f32(&vk, gdn_value_dim as u64, false)?;
        let gdn_conv_state =
            alloc_f32(&vk, (n_layer * gdn_conv_stride as usize + 64) as u64, false)?;
        let gdn_delta_state =
            alloc_f32(&vk, (n_layer * gdn_delta_stride as usize + 64) as u64, false)?;
        fill_zero(&vk, cmd, fence, &gdn_conv_state)?;
        fill_zero(&vk, cmd, fence, &gdn_delta_state)?;
        let gdn_ba_set = mk_set(
            &vk,
            &kernels.gemv_bf16,
            &[(&dense_wb.buf, 0), (&gdn_x, 0), (&gdn_ba, 0)],
        );
        let gdn_conv_set = mk_set(
            &vk,
            &kernels.q35_conv,
            &[(&gdn_aux, 0), (&gdn_qkvz, 0), (&gdn_conv_state, 0), (&gdn_y, 0)],
        );
        let gdn_delta_set = mk_set(
            &vk,
            &kernels.q35_delta,
            &[
                (&gdn_aux, 0),
                (&gdn_y, 0),
                (&gdn_ba, (ssm_rank * 4) as u64),
                (&gdn_ba, 0),
                (&gdn_delta_state, 0),
                (&gdn_dout, 0),
            ],
        );
        let gdn_gnorm_set = mk_set(
            &vk,
            &kernels.q4_gnorm,
            &[
                (&gdn_dout, 0),
                (&gdn_qkvz, (gdn_conv_ch * 4) as u64),
                (&gdn_aux, 0),
                (&gdn_gn, 0),
            ],
        );
        let gdn_delta_gnorm_set = mk_set(
            &vk,
            &kernels.q4_delta_gnorm,
            &[
                (&gdn_aux, 0),
                (&gdn_y, 0),
                (&gdn_ba, (ssm_rank * 4) as u64),
                (&gdn_ba, 0),
                (&gdn_delta_state, 0),
                (&gdn_gn, 0),
                (&gdn_qkvz, (gdn_conv_ch * 4) as u64),
            ],
        );
        let mut gdn_sets: Vec<Option<GdnSets>> = Vec::with_capacity(n_layer);
        let mut gdn_qkv_dev: Vec<Option<vk::DescriptorSet>> = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            if !recurrent.get(l).copied().unwrap_or(false) {
                gdn_sets.push(None);
                gdn_qkv_dev.push(None);
                continue;
            }
            let qkv_t = g
                .tensor(&format!("blk.{l}.attn_qkv_gate.weight"))
                .ok_or("missing attn_qkv_gate.weight")?
                .ty;
            let out_t = g
                .tensor(&format!("blk.{l}.ssm_out.weight"))
                .ok_or("missing ssm_out.weight")?
                .ty;
            let kq = gemv_kernel(&kernels, qkv_t)?;
            let ko = gemv_kernel(&kernels, out_t)?;
            let qkv = mk_set(&vk, kq, &[(&dense_wb.buf, 0), (&gdn_x, 0), (&gdn_qkvz, 0)]);
            if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
                eprintln!("[qwen4-gdn] l={l} qkv={} out={}", qkv_t.name(), out_t.name());
            }
            let out = mk_set(&vk, ko, &[(&dense_wb.buf, 0), (&gdn_gn, 0), (&gdn_blk_dev, 0)]);
            gdn_sets.push(Some(GdnSets { qkv, out }));
            let qkv_dev = mk_set(
                &vk,
                kq,
                &[(&dense_wb.buf, 0), (&mhc_mix_dev, 0), (&gdn_qkvz, 0)],
            );
            gdn_qkv_dev.push(Some(qkv_dev));
        }
        let gdn_ba_dev_set = mk_set(
            &vk,
            &kernels.gemv_bf16,
            &[(&dense_wb.buf, 0), (&mhc_mix_dev, 0), (&gdn_ba, 0)],
        );

        // ---- routed expert arena (host-imported) + scratch layout
        let mut exp = Vec::with_capacity(n_layer);
        let mut arena = Vec::with_capacity(n_layer * 3);
        let mut arena_ptrs: Vec<*mut u8> = Vec::with_capacity(n_layer * 3);
        let mut arena_idx = vec![[usize::MAX; 3]; n_layer];
        let mut arena_bytes = 0u64;
        let mut max_stride = 0u64;
        for l in 0..n_layer {
            let mut ty = [GgmlType::Q8_0; 3];
            let mut per = [0u64; 3];
            for (k, suffix) in [
                "ffn_gate_exps.weight",
                "ffn_up_exps.weight",
                "ffn_down_exps.weight",
            ]
            .iter()
            .enumerate()
            {
                let name = format!("blk.{l}.{suffix}");
                let t = g.tensor(&name).ok_or_else(|| format!("missing {name}"))?;
                let data = g.tensor_bytes(&name).ok_or_else(|| format!("cannot read {name}"))?;
                ty[k] = t.ty;
                if t.byte_size % n_experts as u64 != 0 {
                    return Err(format!("{name}: byte_size {} not divisible by {n_experts}", t.byte_size));
                }
                per[k] = t.byte_size / n_experts as u64;
                let host = unsafe {
                    VirtualAlloc(std::ptr::null_mut(), data.len(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                } as *mut u8;
                if host.is_null() {
                    return Err(format!("VirtualAlloc failed for {name} ({} bytes)", data.len()));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len());
                }
                match vk.import_host_buffer(host as *mut c_void, data.len() as u64, vk::BufferUsageFlags::TRANSFER_SRC) {
                    Ok(b) => {
                        arena_idx[l][k] = arena.len();
                        arena.push(b);
                        arena_ptrs.push(host);
                        arena_bytes += data.len() as u64;
                    }
                    Err(e) => {
                        unsafe {
                            VirtualFree(host as *mut c_void, 0, MEM_RELEASE);
                        }
                        return Err(format!("host import unavailable for {name}: {e}"));
                    }
                }
            }
            let ag = align_up(per[0], 16);
            let au = align_up(per[1], 16);
            let ad = align_up(per[2], 16);
            let stride = ag + au + ad;
            max_stride = max_stride.max(stride);
            exp.push(ExpertInfo {
                gate_ty: ty[0],
                up_ty: ty[1],
                down_ty: ty[2],
                gate_b: per[0],
                up_b: per[1],
                down_b: per[2],
                ag,
                au,
                stride,
            });
        }
        if std::env::var_os("INF_QWEN4_EXP_TYPES").is_some() {
            for l in 0..n_layer {
                eprintln!(
                    "[qwen4-exp] l={} gate={} up={} down={} gate_b={} ag={}",
                    l,
                    exp[l].gate_ty.name(),
                    exp[l].up_ty.name(),
                    exp[l].down_ty.name(),
                    exp[l].gate_b,
                    exp[l].ag
                );
            }
        }
        let scratch_cap = align_up(max_stride * 8, ALIGN);
        // Scratch buffer: data region + standard IQ tables at scratch_cap.
        let mut sbytes = vec![0u8; (scratch_cap + table_bytes) as usize];
        for (i, w) in tw.iter().enumerate() {
            let o = scratch_cap as usize + i * 4;
            sbytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
        let sbuf = alloc_bytes(&vk, sbytes.len() as u64)?;
        upload_bytes(&vk, &sbuf, &sbytes)?;
        let ssets = KSets::new(&vk, &kernels, &sbuf, &x_buf, &o_buf, &extra_tab);
        let scratch = WBuf {
            buf: sbuf,
            tab_word: (scratch_cap / 4) as u32,
            sets: ssets,
        };
        // ---- per-layer VRAM expert cache (LRU): round 102 sizes the slot
        //      count from the live free device-local budget so repeated
        //      experts are not re-copied from the host arena each token.
        let slots_env = std::env::var("INF_QWEN4_CACHE_SLOTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let cache_data_for = |slots: usize| -> u64 {
            let mut t = 0u64;
            for l in 0..n_layer {
                t += align_up(exp[l].stride * slots as u64, ALIGN);
            }
            align_up(t, ALIGN)
        };
        let per_slot_bytes = |slots: usize| -> u64 { cache_data_for(slots) + table_bytes };
        let mut slots = match slots_env {
            Some(s) => {
                let req = s.clamp(1, CACHE_SLOTS_MAX);
                let mut s = req;
                while s > 1 && cache_data_for(s) > CACHE_MAX_U32_BYTES {
                    s -= 1;
                }
                if s != req {
                    eprintln!(
                        "[qwen4-gpu] INF_QWEN4_CACHE_SLOTS clamped to {} (u32 cache offset limit)",
                        s
                    );
                }
                s
            }
            None => {
                if let Some((budget, usage)) = vk.device_memory_budget() {
                    let avail = budget
                        .saturating_sub(usage)
                        .saturating_sub(CACHE_RESERVE_BYTES);
                    let mut s = CACHE_SLOTS_MAX;
                    while s > 1
                        && (per_slot_bytes(s) > avail
                            || cache_data_for(s) > CACHE_MAX_U32_BYTES)
                    {
                        s -= 1;
                    }
                    s
                } else {
                    CACHE_SLOTS_DEFAULT
                }
            }
        };
        let (cbuf, cache_base, cache_data) = loop {
            let mut base = Vec::with_capacity(n_layer);
            let mut data = 0u64;
            for l in 0..n_layer {
                base.push(data);
                data += align_up(exp[l].stride * slots as u64, ALIGN);
            }
            let data = align_up(data, ALIGN);
            let size = data + table_bytes;
            match alloc_bytes(&vk, size) {
                Ok(buf) => break (buf, base, data),
                Err(e) => {
                    if slots_env.is_some() || slots <= 8 {
                        return Err(format!(
                            "qwen4-gpu: expert cache alloc failed ({} slots, {:.0} MiB): {e}",
                            slots,
                            size as f64 / 1048576.0
                        ));
                    }
                    let next = (slots / 2).max(8);
                    eprintln!(
                        "[qwen4-gpu] expert cache {} slots ({:.0} MiB) unavailable ({e}); retrying with {} slots",
                        slots,
                        size as f64 / 1048576.0,
                        next
                    );
                    slots = next;
                }
            }
        };
        // Only the IQ tables at the end need initialising; cache slots are
        // filled by copy_buffer before use (avoids a multi-GiB staging upload
        // and the ~4 GiB single-staging-buffer limit).
        let mut tbuf = vec![0u8; table_bytes as usize];
        for (i, w) in tw.iter().enumerate() {
            tbuf[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        upload_bytes_at(&vk, &cbuf, cache_data, &tbuf)?;
        let csets = KSets::new(&vk, &kernels, &cbuf, &x_buf, &o_buf, &extra_tab);
        let cache = WBuf {
            buf: cbuf,
            tab_word: (cache_data / 4) as u32,
            sets: csets,
        };
        let cache_ids = vec![vec![u32::MAX; slots]; n_layer];
        let cache_tick = vec![vec![0u64; slots]; n_layer];
        let moe_gate_batch_iq = mk_set(
            &vk,
            &kernels.gemv_iq_batch,
            &[(&cache.buf, 0), (&mhc_mix_dev, 0), (&o_buf, 0)],
        );
        let moe_gate_batch_extra = mk_set(
            &vk,
            &kernels.gemv_iq_extra_batch,
            &[
                (&cache.buf, 0),
                (&mhc_mix_dev, 0),
                (&o_buf, 0),
                (&extra_tab, 0),
            ],
        );
        let moe_down_batch_iq = mk_set(
            &vk,
            &kernels.gemv_iq_batch,
            &[(&cache.buf, 0), (&x_buf, 0), (&o_buf, 0)],
        );
        let moe_down_batch_extra = mk_set(
            &vk,
            &kernels.gemv_iq_extra_batch,
            &[
                (&cache.buf, 0),
                (&x_buf, 0),
                (&o_buf, 0),
                (&extra_tab, 0),
            ],
        );
        let moe_down8_iq_set = mk_set(
            &vk,
            &kernels.gemv_iq_down8,
            &[(&cache.buf, 0), (&x_buf, 0), (&o_buf, 0)],
        );
        let moe_gateup_iq_set = mk_set(
            &vk,
            &kernels.gemv_iq_gateup,
            &[(&cache.buf, 0), (&mhc_mix_dev, 0), (&x_buf, 0)],
        );
        let shexp_gateup_set = mk_set(
            &vk,
            &kernels.gemv_q8_gateup,
            &[
                (&shared_wb.buf, 0),
                (&mhc_mix_dev, 0),
                (&x_buf, (8 * X_SLOT * 4) as u64),
            ],
        );
        let poll = super::PollSync::new(&vk);
        eprintln!(
            "[qwen4-gpu] ready in {:.1}s: arena {:.2} GiB ({} tensors), scratch {:.1} MiB, cache {:.0} MiB ({} slots/layer), head {} MiB, shared {} MiB, dense {:.0} MiB",
            t0.elapsed().as_secs_f64(),
            arena_bytes as f64 / 1073741824.0,
            arena.len(),
            scratch_cap as f64 / 1048576.0,
            cache_data as f64 / 1048576.0,
            slots,
            head_wb.buf.size as f64 / 1048576.0,
            shared_wb.buf.size as f64 / 1048576.0,
            dense_mib
        );
        Ok(Self {
            vk,
            kernels,
            cmd,
            fence,
            moe_cmd,
            moe_fence,
            moe_pending: std::cell::Cell::new(false),
            x_buf,
            o_buf,
            extra_tab,
            x_cap,
            o_cap,
            batch_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            silu_sets,
            mhc_mix_dev,
            mhc_mixed_set_dev,
            dev_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            head: head_wb,
            head_mat,
            shared: shared_wb,
            shared_mats,
            scratch,
            dense: dense_wb,
            cache,
            cache_base,
            cache_slots: slots,
            poll,
            cache_ids: std::cell::RefCell::new(cache_ids),
            cache_tick: std::cell::RefCell::new(cache_tick),
            cache_clock: std::cell::Cell::new(0),
            mhc_res,
            res_host,
            mhc_xn,
            mhc_proj,
            mhc_lo,
            mhc_gate,
            mhc_mix,
            mhc_inj,
            mhc_hc: hc,
            mhc_lo_rank: lo_rank,
            mhc_eps: eps,
            mhc_tab,
            mhc_norm_sets,
            mhc_head_norm_set,
            head_down_set,
            head_up_set,
            head_x_set,
            hc_norm_gpu,
            gdn_blk_dev,
            moe_out_dev,
            mhc_combine_moe_set,
            mhc_combine_gdn_set,
            wo_in,
            wo_out,
            wo_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            mhc_combine_wo_set,
            mhc_lo_set,
            mhc_mixed_set,
            mhc_down_set,
            mhc_up_set,
            router_w,
            router_off,
            router_out,
            mhc_router_set,
            mhc_router_dev_set,
            router_n: n_experts,
            shexp_gate_gpu,
            moe_reduce_set,
            moe_silu_set,
            moe_gate_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            moe_gate_batch_iq,
            moe_gate_batch_extra,
            moe_down_batch_iq,
            moe_down_batch_extra,
            moe_down8_iq_set,
            moe_gateup_iq_set,
            shexp_gateup_set,
            gdn_aux,
            gdn_aux_off,
            gdn_x,
            gdn_out,
            gdn_qkvz,
            gdn_ba,
            gdn_y,
            gdn_dout,
            gdn_gn,
            gdn_conv_state,
            gdn_delta_state,
            gdn_conv_stride,
            gdn_delta_stride,
            gdn_hidden,
            gdn_conv_ch,
            gdn_value_dim,
            gdn_rank: ssm_rank,
            gdn_state: ssm_state,
            gdn_groups: ssm_groups,
            gdn_convk,
            gdn_sets,
            gdn_ba_set,
            gdn_qkv_dev,
            gdn_ba_dev_set,
            gdn_conv_set,
            gdn_delta_set,
            gdn_gnorm_set,
            gdn_delta_gnorm_set,
            ple: None,
            mhc: mhc_mats,
            head_down,
            head_up,
            gdn: gdn_mats,
            qsa: qsa_mats,
            exp,
            arena,
            arena_ptrs,
            arena_idx,
            calls: std::cell::Cell::new(0),
        })
    }

    /// One GEMV: y = W * x, W selected by `mat` inside the chosen buffer.
    fn gemv(&self, kind: WKind, mat: &MatRef, x: &[f32]) -> Result<Vec<f32>, String> {
        let t_start = Instant::now();
        let out_dim = mat.out_dim as usize;
        let in_dim = mat.in_dim as usize;
        if x.len() != in_dim {
            return Err(format!("gemv: x len {} != in_dim {in_dim}", x.len()));
        }
        if in_dim > self.x_cap || out_dim > self.o_cap {
            return Err(format!(
                "gemv: model dims in={in_dim} out={out_dim} exceed x_cap={} o_cap={}",
                self.x_cap, self.o_cap
            ));
        }
        unsafe {
            let p = self.vk.map_raw(&self.x_buf) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, in_dim);
            self.vk.unmap(&self.x_buf);
        }
        let t_x = t_start.elapsed().as_secs_f64() * 1000.0;
        let wb = match kind {
            WKind::Head => &self.head,
            WKind::Shared => &self.shared,
            WKind::Scratch => &self.scratch,
            WKind::Dense => &self.dense,
            WKind::Cache => &self.cache,
        };
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let trace = std::env::var("INF_QWEN4_GPU_TRACE").is_ok();
        if trace {
            eprintln!(
                "[qwen4-gpu] gemv #{} kind={} ty={} in={} out={} off={}",
                self.calls.get(),
                match kind {
                    WKind::Head => "head",
                    WKind::Shared => "shared",
                    WKind::Scratch => "scratch",
                    WKind::Dense => "dense",
                    WKind::Cache => "cache",
                },
                mat.ty.name(),
                in_dim,
                out_dim,
                mat.off
            );
        }
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(
                &self.vk,
                &self.kernels,
                self.cmd,
                wb.sets.extra,
                mat,
                code,
                0,
            )?;
        } else {
            let set = wb
                .sets
                .for_ty(mat.ty)
                .ok_or_else(|| format!("gemv: unsupported type {}", mat.ty.name()))?;
            dispatch_gemv(&self.vk, &self.kernels, self.cmd, set, mat, wb.tab_word)?;
        }
        let t_disp = t_start.elapsed().as_secs_f64() * 1000.0;
        self.poll.finish(&self.vk, self.cmd, self.fence);
        let t_wait = t_start.elapsed().as_secs_f64() * 1000.0;
        if trace {
            eprintln!("[qwen4-gpu] gemv #{} done", self.calls.get());
        }
        let mut out = vec![0f32; out_dim];
        unsafe {
            let p = self.vk.map_raw(&self.o_buf) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out_dim);
            self.vk.unmap(&self.o_buf);
        }
        if trace && (self.calls.get() < 8 || self.calls.get() >= 425) {
            eprintln!(
                "[qwen4-gpu] gemv #{} x={:.1}ms dispatch={:.1}ms wait={:.1}ms read={:.1}ms",
                self.calls.get(),
                t_x,
                t_disp - t_x,
                t_wait - t_disp,
                t_start.elapsed().as_secs_f64() * 1000.0 - t_wait
            );
        }
        self.calls.set(self.calls.get() + 1);
        Ok(out)
    }

    fn wbuf(&self, kind: WKind) -> &WBuf {
        match kind {
            WKind::Head => &self.head,
            WKind::Shared => &self.shared,
            WKind::Scratch => &self.scratch,
            WKind::Dense => &self.dense,
            WKind::Cache => &self.cache,
        }
    }

    /// Write a vector into batch X slot `slot` (`X_SLOT` f32 each).
    fn put_x(&self, slot: usize, x: &[f32]) -> Result<(), String> {
        if slot >= N_XSLOT || x.len() > X_SLOT {
            return Err(format!(
                "put_x: slot {slot} (max {N_XSLOT}) / len {} (max {X_SLOT})",
                x.len()
            ));
        }
        unsafe {
            let p = self.vk.map_raw(&self.x_buf) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p.add(slot * X_SLOT), x.len());
            self.vk.unmap(&self.x_buf);
        }
        Ok(())
    }

    /// Cached descriptor set binding `(W, X@xs, O@os)` for one W buffer and
    /// kernel type (created on first use).
    fn batch_set(
        &self,
        kind: WKind,
        ty: GgmlType,
        xs: usize,
        os: usize,
    ) -> Result<vk::DescriptorSet, String> {
        let wb = self.wbuf(kind);
        let (kid, is_extra): (u8, bool) = if iq_extra_ty_code(ty).is_some() {
            (7, true)
        } else {
            match ty {
                GgmlType::Q4_K => (0, false),
                GgmlType::Q5_K => (1, false),
                GgmlType::Q6_K => (2, false),
                GgmlType::Q8_0 => (3, false),
                GgmlType::BF16 => (4, false),
                GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::IQ4_NL => (5, false),
                other => {
                    return Err(format!("batch_set: unsupported type {}", other.name()));
                }
            }
        };
        let key = (kind.id(), kid, xs as u16, os as u16);
        if let Some(&s) = self.batch_sets.borrow().get(&key) {
            return Ok(s);
        }
        let xoff = (xs * X_SLOT * 4) as u64;
        let ooff = (os * O_SLOT * 4) as u64;
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&wb.buf, 0),
                    (&self.x_buf, xoff),
                    (&self.o_buf, ooff),
                    (&self.extra_tab, 0),
                ],
            )
        } else {
            let k = match kid {
                0 => {
                    if gemv_r4_on() {
                        &self.kernels.gemv_q4k_r4
                    } else {
                        &self.kernels.gemv_q4k
                    }
                }
                1 => &self.kernels.gemv_q5k,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q8k0,
                4 => &self.kernels.gemv_bf16,
                _ => &self.kernels.gemv_iq,
            };
            mk_set(
                &self.vk,
                k,
                &[(&wb.buf, 0), (&self.x_buf, xoff), (&self.o_buf, ooff)],
            )
        };
        self.batch_sets.borrow_mut().insert(key, set);
        Ok(set)
    }

    /// Run a batch of independent GEMVs in one command buffer/submit; inputs
    /// must already be in the X slots (`put_x`), outputs are read from the O
    /// slots and returned in job order.
    fn run_jobs(&self, jobs: &[(WKind, MatRef, usize, usize)]) -> Result<Vec<Vec<f32>>, String> {
        if jobs.is_empty() {
            return Ok(Vec::new());
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        for &(kind, mat, xs, os) in jobs {
            let wb = self.wbuf(kind);
            if iq_extra_ty_code(mat.ty).is_some() {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv_extra(
                    &self.vk,
                    &self.kernels,
                    self.cmd,
                    set,
                    &mat,
                    iq_extra_ty_code(mat.ty).unwrap(),
                    0,
                )?;
            } else {
                let set = self.batch_set(kind, mat.ty, xs, os)?;
                dispatch_gemv(&self.vk, &self.kernels, self.cmd, set, &mat, wb.tab_word)?;
            }
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        let mut outs = Vec::with_capacity(jobs.len());
        unsafe {
            let p = self.vk.map_raw(&self.o_buf) as *const f32;
            for &(_, mat, _, os) in jobs {
                let n = mat.out_dim as usize;
                let mut v = vec![0f32; n];
                std::ptr::copy_nonoverlapping(p.add(os * O_SLOT), v.as_mut_ptr(), n);
                outs.push(v);
            }
            self.vk.unmap(&self.o_buf);
        }
        self.calls.set(self.calls.get() + jobs.len() as u64);
        Ok(outs)
    }

    /// Batch of dense-buffer GEMVs sharing one submit: `jobs` are
    /// `(matrix, x_slot, o_slot)` and `xs` writes the input vectors to X slots
    /// first. Returns outputs in job order.
    pub fn dense_batch(
        &self,
        jobs: &[(MatRef, usize, usize)],
        xs: &[(usize, &[f32])],
    ) -> Result<Vec<Vec<f32>>, String> {
        for &(slot, x) in xs {
            self.put_x(slot, x)?;
        }
        let gjobs: Vec<(WKind, MatRef, usize, usize)> =
            jobs.iter().map(|&(m, xs, os)| (WKind::Dense, m, xs, os)).collect();
        self.run_jobs(&gjobs)
    }

    /// Zero the GDN recurrent conv/delta state on device.
    pub fn reset_gdn(&self) -> Result<(), String> {
        fill_zero(&self.vk, self.cmd, self.fence, &self.gdn_conv_state)?;
        fill_zero(&self.vk, self.cmd, self.fence, &self.gdn_delta_state)?;
        if let Some(p) = &self.ple {
            fill_zero(&self.vk, self.cmd, self.fence, &p.hist)?;
        }
        Ok(())
    }

    /// Set up the single PLE layer's GPU pipeline from the host f32 weights
    /// (key/value 83 MiB, conv 128 KiB, gammas 96 KiB) and scratch/state.
    #[allow(clippy::too_many_arguments)]
    pub fn init_ple(
        &mut self,
        key: &[f32],
        value: &[f32],
        conv: &[f32],
        norm_key: &[f32],
        norm_query: &[f32],
        norm_conv: &[f32],
        emb_dim: usize,
        hidden: usize,
        hc: usize,
        kern: usize,
        ngram: usize,
        eps: f32,
    ) -> Result<(), String> {
        let hc_dim = hc * hidden;
        if key.len() != hc_dim * emb_dim
            || value.len() != hidden * emb_dim
            || conv.len() != hc_dim * kern
            || norm_key.len() != hc_dim
            || norm_query.len() != hc_dim
            || norm_conv.len() != hc_dim
        {
            return Err("init_ple: weight length mismatch".into());
        }
        let hist_len = (kern - 1) * ngram;
        let key_b = upload_f32_device(&self.vk, key)?;
        let val_b = upload_f32_device(&self.vk, value)?;
        // `ple_conv_add` reads the conv weights as raw BF16 pairs.
        let mut conv_bytes = vec![0u8; conv.len() * 2];
        for (i, v) in conv.iter().enumerate() {
            conv_bytes[i * 2..i * 2 + 2].copy_from_slice(&f32_to_bf16(*v).to_le_bytes());
        }
        let wconv_b = alloc_bytes(&self.vk, conv_bytes.len().max(2) as u64)?;
        upload_bytes(&self.vk, &wconv_b, &conv_bytes)?;
        let gkey_b = upload_f32_device(&self.vk, norm_key)?;
        let gq_b = upload_f32_device(&self.vk, norm_query)?;
        let gconv_b = upload_f32_device(&self.vk, norm_conv)?;
        let emb_b = alloc_f32(&self.vk, emb_dim as u64, true)?;
        let key_out = alloc_f32(&self.vk, hc_dim as u64, false)?;
        let val_out = alloc_f32(&self.vk, hidden as u64, false)?;
        let kn_b = alloc_f32(&self.vk, hc_dim as u64, false)?;
        let qn_b = alloc_f32(&self.vk, hc_dim as u64, false)?;
        let gate_b = alloc_f32(&self.vk, hc as u64, false)?;
        let norm_b = alloc_f32(&self.vk, hc_dim as u64, false)?;
        let hist_b = alloc_f32(&self.vk, (hc_dim * hist_len) as u64, false)?;
        fill_zero(&self.vk, self.cmd, self.fence, &hist_b)?;
        let set_key = mk_set(
            &self.vk,
            &self.kernels.gemv_f32,
            &[(&key_b, 0), (&emb_b, 0), (&key_out, 0)],
        );
        let set_val = mk_set(
            &self.vk,
            &self.kernels.gemv_f32,
            &[(&val_b, 0), (&emb_b, 0), (&val_out, 0)],
        );
        let set_norm_key = mk_set(
            &self.vk,
            &self.kernels.mhc_norm,
            &[(&key_out, 0), (&gkey_b, 0), (&kn_b, 0)],
        );
        let set_norm_q = mk_set(
            &self.vk,
            &self.kernels.mhc_norm,
            &[(&self.mhc_res, 0), (&gq_b, 0), (&qn_b, 0)],
        );
        let set_gate = mk_set(
            &self.vk,
            &self.kernels.ple_gate,
            &[(&kn_b, 0), (&qn_b, 0), (&gate_b, 0)],
        );
        let set_ng = mk_set(
            &self.vk,
            &self.kernels.ple_norm_gated,
            &[(&val_out, 0), (&gate_b, 0), (&gconv_b, 0), (&norm_b, 0)],
        );
        let set_conv = mk_set(
            &self.vk,
            &self.kernels.ple_conv_add,
            &[
                (&norm_b, 0),
                (&hist_b, 0),
                (&wconv_b, 0),
                (&val_out, 0),
                (&gate_b, 0),
                (&self.mhc_res, 0),
            ],
        );
        self.ple = Some(PleGpu {
            key: key_b,
            val: val_b,
            wconv: wconv_b,
            gkey: gkey_b,
            gq: gq_b,
            gconv: gconv_b,
            emb: emb_b,
            key_out,
            val_out,
            kn: kn_b,
            qn: qn_b,
            gate: gate_b,
            norm: norm_b,
            hist: hist_b,
            hidden,
            hc,
            emb_dim,
            kern,
            ngram,
            eps,
            set_key,
            set_val,
            set_norm_key,
            set_norm_q,
            set_gate,
            set_ng,
            set_conv,
        });
        Ok(())
    }

    pub fn ple_ready(&self) -> bool {
        self.ple.is_some()
    }

    /// Full PLE layer on GPU in one submit: key/value GEMVs, grouped RMSNorm of
    /// key/query, gate, gated norm, dilated conv + SiLU + residual add.
    /// `x` (residual `[hc*hidden]`) is updated in place; conv history stays on
    /// device across calls.
    pub fn ple_pipe(&self, emb: &[f32], comb_moe: bool) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;
        let hc_dim = p.hc * p.hidden;
        if emb.len() != p.emb_dim {
            return Err(format!(
                "ple_pipe: emb {} vs {}",
                emb.len(),
                p.emb_dim
            ));
        }
        // Residual lives in `mhc_res` (device-visible via mhc_res sets); PLE
        // reads/writes it there directly.
        unsafe {
            let q = self.vk.map_raw(&p.emb) as *mut f32;
            std::ptr::copy_nonoverlapping(emb.as_ptr(), q, p.emb_dim);
            self.vk.unmap(&p.emb);
        }
        let eps_bits = p.eps.to_bits();
        let inv_sqrt = (1.0f32 / (p.hidden as f32).sqrt()).to_bits();
        let hist_len = (p.kern - 1) * p.ngram;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, self.cmd);
        }
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_key,
            &push_u32s(&[0, p.emb_dim as u32, hc_dim as u32]),
            [hc_dim as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            p.set_val,
            &push_u32s(&[0, p.emb_dim as u32, p.hidden as u32]),
            [p.hidden as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            self.cmd,
            p.set_norm_key,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            self.cmd,
            p.set_norm_q,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.ple_gate.dispatch(
            &self.vk,
            self.cmd,
            p.set_gate,
            &push_u32s(&[p.hidden as u32, p.hc as u32, inv_sqrt]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.ple_norm_gated.dispatch(
            &self.vk,
            self.cmd,
            p.set_ng,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.ple_conv_add.dispatch(
            &self.vk,
            self.cmd,
            p.set_conv,
            &push_u32s(&[
                p.hidden as u32,
                p.hc as u32,
                p.kern as u32,
                p.ngram as u32,
                hist_len as u32,
            ]),
            [(hc_dim as u32).div_ceil(256), 1, 1],
        );
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Full GDN layer on GPU in one submit: qkv/beta-alpha projections from
    /// the dense buffer, causal conv+SiLU, gated delta rule, sigmoid-gated
    /// RMSNorm and ssm_out. Recurrent state stays in VRAM across calls.
    /// Fused delta + gnorm (Qwen4) with `INF_QWEN4_GDN_OLD=1` fallback to the
    /// separate `q35_delta` + `q4_gnorm` pair.
    fn gdn_delta_gnorm(&self, l: usize, off: [u32; 4], eps: f32) -> Result<(), String> {
        if std::env::var_os("INF_QWEN4_GDN_OLD").is_none() {
            self.kernels.q4_delta_gnorm.dispatch(
                &self.vk,
                self.cmd,
                self.gdn_delta_gnorm_set,
                &push_u32s(&[
                    l as u32 * self.gdn_delta_stride,
                    off[1],
                    off[2],
                    eps.to_bits(),
                    self.gdn_groups as u32,
                    self.gdn_rank as u32,
                    self.gdn_state as u32,
                    1,
                    off[3],
                ]),
                [self.gdn_rank as u32, 1, 1],
            );
            return Ok(());
        }
        self.kernels.q35_delta.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_delta_set,
            &push_u32s(&[
                l as u32 * self.gdn_delta_stride,
                off[1],
                off[2],
                eps.to_bits(),
                self.gdn_groups as u32,
                self.gdn_rank as u32,
                self.gdn_state as u32,
                1,
            ]),
            [self.gdn_rank as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.q4_gnorm.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_gnorm_set,
            &push_u32s(&[
                off[3],
                eps.to_bits(),
                self.gdn_rank as u32,
                self.gdn_state as u32,
                1,
            ]),
            [self.gdn_rank as u32, 1, 1],
        );
        Ok(())
    }

    pub fn gdn_step_pipe(&self, l: usize, x: &[f32], eps: f32) -> Result<Vec<f32>, String> {
        let mats = self.gdn_mats(l).ok_or("GPU GDN layer missing")?;
        if x.len() != self.gdn_hidden {
            return Err(format!(
                "gdn_step_pipe: x len {} != hidden {}",
                x.len(),
                self.gdn_hidden
            ));
        }
        let gs = self
            .gdn_sets
            .get(l)
            .and_then(|o| o.as_ref())
            .ok_or("GPU GDN sets missing")?;
        let off = self.gdn_aux_off[l];
        unsafe {
            let p = self.vk.map_raw(&self.gdn_x) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, self.gdn_hidden);
            self.vk.unmap(&self.gdn_x);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            gs.qkv,
            &mats[0],
            self.dense.tab_word,
        )?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.gdn_ba_set,
            &mats[1],
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.q35_conv.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_conv_set,
            &push_u32s(&[
                off[0],
                l as u32 * self.gdn_conv_stride,
                self.gdn_conv_ch as u32,
                self.gdn_convk as u32,
                1,
            ]),
            [(self.gdn_conv_ch as u32).div_ceil(256), 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.gdn_delta_gnorm(l, off, eps)?;
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            gs.out,
            &mats[2],
            self.dense.tab_word,
        )?;
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        let mut out = vec![0f32; self.gdn_hidden];
        unsafe {
            let p = self.vk.map_raw(&self.gdn_out) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), self.gdn_hidden);
            self.vk.unmap(&self.gdn_out);
        }
        Ok(out)
    }

    /// lm_head: logits = output.weight * h.
    pub fn head(&self, h: &[f32]) -> Result<Vec<f32>, String> {
        self.gemv(WKind::Head, &self.head_mat, h)
    }

    /// Dense projection GEMV from the resident dense buffer.
    pub fn gemv_dense(&self, m: &MatRef, x: &[f32]) -> Result<Vec<f32>, String> {
        self.gemv(WKind::Dense, m, x)
    }

    fn gemv_kid(ty: GgmlType) -> Result<(u8, bool), String> {
        if iq_extra_ty_code(ty).is_some() {
            return Ok((7, true));
        }
        match ty {
            GgmlType::Q4_K => Ok((0, false)),
            GgmlType::Q5_K => Ok((1, false)),
            GgmlType::Q6_K => Ok((2, false)),
            GgmlType::Q8_0 => Ok((3, false)),
            GgmlType::BF16 => Ok((4, false)),
            GgmlType::IQ2_S
            | GgmlType::IQ3_XXS
            | GgmlType::IQ3_S
            | GgmlType::IQ4_XS
            | GgmlType::IQ4_NL => Ok((5, false)),
            other => Err(format!("unsupported GEMV type {}", other.name())),
        }
    }

    /// Gate/up GEMV set reading X from `mhc_mix_dev` (device ffn mixed) and
    /// writing O slot `os`.
    fn moe_gate_set(&self, kind: WKind, ty: GgmlType, os: usize) -> Result<vk::DescriptorSet, String> {
        let (kid, is_extra) = Self::gemv_kid(ty)?;
        let key = (kind.id(), kid, os as u16);
        if let Some(&set) = self.moe_gate_sets.borrow().get(&key) {
            return Ok(set);
        }
        let wb = self.wbuf(kind);
        let ooff = (os * O_SLOT * 4) as u64;
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&wb.buf, 0),
                    (&self.mhc_mix_dev, 0),
                    (&self.o_buf, ooff),
                    (&self.extra_tab, 0),
                ],
            )
        } else {
            let k = match kid {
                0 => {
                    if gemv_r4_on() {
                        &self.kernels.gemv_q4k_r4
                    } else {
                        &self.kernels.gemv_q4k
                    }
                }
                1 => &self.kernels.gemv_q5k,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q8k0,
                4 => &self.kernels.gemv_bf16,
                _ => &self.kernels.gemv_iq,
            };
            mk_set(
                &self.vk,
                k,
                &[(&wb.buf, 0), (&self.mhc_mix_dev, 0), (&self.o_buf, ooff)],
            )
        };
        self.moe_gate_sets.borrow_mut().insert(key, set);
        Ok(set)
    }

    fn moe_gate_dispatch(
        &self,
        cmd: vk::CommandBuffer,
        kind: WKind,
        mat: &MatRef,
        os: usize,
    ) -> Result<(), String> {
        let set = self.moe_gate_set(kind, mat.ty, os)?;
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, mat, code, 0)?;
        } else {
            let wb = self.wbuf(kind);
            dispatch_gemv(&self.vk, &self.kernels, cmd, set, mat, wb.tab_word)?;
        }
        Ok(())
    }

    fn dispatch_combine(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        self.kernels.mhc_combine.dispatch(
            &self.vk,
            cmd,
            set,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, hc as u32, 1],
        );
    }

    /// Initialise the device-local GPU residual for a token (host staging ->
    /// VRAM copy, one small submit).
    pub fn write_residual(&self, x: &[f32]) -> Result<(), String> {
        let dim = self.mhc_hc * self.gdn_hidden;
        if x.len() != dim {
            return Err(format!("write_residual: len {} != {dim}", x.len()));
        }
        unsafe {
            let p = self.vk.map_raw(&self.res_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, dim);
            self.vk.unmap(&self.res_host);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.res_host.buffer,
                self.mhc_res.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (dim * 4) as u64,
                }],
            );
            self.vk.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Download the final device-local residual (debug/tests only; the fused
    /// head reads it on device).
    pub fn read_residual(&self) -> Vec<f32> {
        let dim = self.mhc_hc * self.gdn_hidden;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.mhc_res.buffer,
                self.res_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (dim * 4) as u64,
                }],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        self.read_host(&self.res_host, dim)
    }

    /// Fused FFN mHC read: either QSA `wo` GEMV (attn -> wo_in -> device
    /// `wo_out`) -> combine, or GDN block combine (`gdn_blk_dev`), then mHC
    /// read onto device `mhc_mix_dev`, then router GEMV reading it directly.
    /// One submit; returns only `router_logits[n_experts]`. The ffn mixed
    /// vector stays on device for the MoE gate/up GEMVs and shared gate.
    pub fn mhc_ffn_pipe(
        &self,
        l: usize,
        wo: Option<(MatRef, &[f32])>,
        comb_gdn: bool,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let mats = self.mhc_mats(l, false);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("mhc_ffn_pipe: layer {l} out of range"))?;
        if let Some((mat, attn)) = wo {
            if attn.len() != mat.in_dim as usize || attn.len() > hidden * 2 {
                return Err(format!(
                    "mhc_ffn_pipe: wo attn len {} != in_dim {}",
                    attn.len(),
                    mat.in_dim
                ));
            }
            unsafe {
                let p = self.vk.map_raw(&self.wo_in) as *mut f32;
                std::ptr::copy_nonoverlapping(attn.as_ptr(), p, attn.len());
                self.vk.unmap(&self.wo_in);
            }
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if let Some((mat, _)) = wo {
            let set = self.wo_set(mat.ty)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    self.cmd,
                    set,
                    &mat,
                    self.dense.tab_word,
                )?;
            }
            barrier(&self.vk, self.cmd);
            self.dispatch_combine(self.cmd, self.mhc_combine_wo_set);
            barrier(&self.vk, self.cmd);
        } else if comb_gdn {
            self.dispatch_combine(self.cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mats, self.mhc_norm_sets[l][1], true)?;
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_router_dev_set,
            &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 3);
        Ok(self.read_host(&self.router_out, self.router_n))
    }

    /// Finish a token in one submit: combine the last MoE output
    /// (`moe_out_dev`, `mhc_inj`) into the device residual -> head mHC read
    /// (cached norm, head down -> `mhc_lo` -> head up -> `mhc_mixed`) ->
    /// lm_head GEMV into `o_buf`; returns `logits[vocab]`.
    pub fn finish_head(&self) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let lo_rank = self.mhc_lo_rank;
        let vocab = self.o_cap;
        let eps_bits = self.mhc_eps.to_bits();
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_head_norm_set,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_down_set,
            &self.head_down,
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_lo.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_lo_set,
            &push_u32s(&[lo_rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [lo_rank.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_up_set,
            &self.head_up,
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_mixed.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_mixed_set,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.head_x_set,
            &self.head_mat,
            self.head.tab_word,
        )?;
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 4);
        Ok(self.read_host(&self.o_buf, vocab))
    }

    fn read_host(&self, b: &Buffer, n: usize) -> Vec<f32> {
        let mut v = vec![0f32; n];
        unsafe {
            let p = self.vk.map_raw(b) as *const f32;
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
            self.vk.unmap(b);
        }
        v
    }

    /// Cached GEMV descriptor set reading X directly from `mhc_mix_dev` and
    /// writing O slot `os` (dense weights). Supports the same quant types as
    /// `dispatch_gemv` including extra-IQ tables.
    fn dev_set(&self, ty: GgmlType, os: usize) -> Result<vk::DescriptorSet, String> {
        let (kid, is_extra) = if iq_extra_ty_code(ty).is_some() {
            (7u8, true)
        } else {
            match ty {
                GgmlType::Q4_K => (0, false),
                GgmlType::Q5_K => (1, false),
                GgmlType::Q6_K => (2, false),
                GgmlType::Q8_0 => (3, false),
                GgmlType::BF16 => (4, false),
                GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::IQ4_NL => (5, false),
                other => {
                    return Err(format!("dev_set: unsupported type {}", other.name()));
                }
            }
        };
        let key = (kid, os as u16);
        if let Some(&s) = self.dev_sets.borrow().get(&key) {
            return Ok(s);
        }
        let ooff = (os * O_SLOT * 4) as u64;
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&self.dense.buf, 0),
                    (&self.mhc_mix_dev, 0),
                    (&self.o_buf, ooff),
                    (&self.extra_tab, 0),
                ],
            )
        } else {
            let k = match kid {
                0 => {
                    if gemv_r4_on() {
                        &self.kernels.gemv_q4k_r4
                    } else {
                        &self.kernels.gemv_q4k
                    }
                }
                1 => &self.kernels.gemv_q5k,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q8k0,
                4 => &self.kernels.gemv_bf16,
                5 => &self.kernels.gemv_iq,
                _ => return Err("dev_set: bad kernel id".into()),
            };
            mk_set(
                &self.vk,
                k,
                &[
                    (&self.dense.buf, 0),
                    (&self.mhc_mix_dev, 0),
                    (&self.o_buf, ooff),
                ],
            )
        };
        self.dev_sets.borrow_mut().insert(key, set);
        Ok(set)
    }

    fn dispatch_dev(&self, mat: &MatRef, os: usize) -> Result<(), String> {
        let set = self.dev_set(mat.ty, os)?;
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, mat, code, 0)
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                self.cmd,
                set,
                mat,
                self.dense.tab_word,
            )
        }
    }

    fn wo_set(&self, ty: GgmlType) -> Result<vk::DescriptorSet, String> {
        let (kid, is_extra) = if iq_extra_ty_code(ty).is_some() {
            (7u8, true)
        } else {
            match ty {
                GgmlType::Q4_K => (0, false),
                GgmlType::Q5_K => (1, false),
                GgmlType::Q6_K => (2, false),
                GgmlType::Q8_0 => (3, false),
                GgmlType::BF16 => (4, false),
                GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                | GgmlType::IQ4_XS
                | GgmlType::IQ4_NL => (5, false),
                other => return Err(format!("wo_set: unsupported type {}", other.name())),
            }
        };
        if let Some(&s) = self.wo_sets.borrow().get(&kid) {
            return Ok(s);
        }
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&self.dense.buf, 0),
                    (&self.wo_in, 0),
                    (&self.wo_out, 0),
                    (&self.extra_tab, 0),
                ],
            )
        } else {
            let k = match kid {
                0 => {
                    if gemv_r4_on() {
                        &self.kernels.gemv_q4k_r4
                    } else {
                        &self.kernels.gemv_q4k
                    }
                }
                1 => &self.kernels.gemv_q5k,
                2 => &self.kernels.gemv_q6k,
                3 => &self.kernels.gemv_q8k0,
                4 => &self.kernels.gemv_bf16,
                5 => &self.kernels.gemv_iq,
                _ => return Err("wo_set: bad kernel id".into()),
            };
            mk_set(
                &self.vk,
                k,
                &[(&self.dense.buf, 0), (&self.wo_in, 0), (&self.wo_out, 0)],
            )
        };
        self.wo_sets.borrow_mut().insert(kid, set);
        Ok(set)
    }

    /// Append the mHC read (norm -> down -> SiLU/inject -> up -> gated stream
    /// mean) to `cmd`. Residual is read from the persistent `mhc_res`; `norm_set`
    /// selects the cached per-layer gamma; output goes to `mhc_mix_dev` when
    /// `dev_out` else to host-visible `mhc_mix`.
    fn mhc_stage(
        &self,
        cmd: vk::CommandBuffer,
        mats: (MatRef, MatRef),
        norm_set: vk::DescriptorSet,
        dev_out: bool,
    ) -> Result<(), String> {
        let hc = self.mhc_hc;
        let hidden = self.gdn_hidden;
        let lo_rank = self.mhc_lo_rank;
        for (name, mat) in [("down", mats.0), ("up", mats.1)] {
            if mat.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "mhc_stage: {name} weight type {} is not Q8_0",
                    mat.ty.name()
                ));
            }
        }
        let eps_bits = self.mhc_eps.to_bits();
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            cmd,
            norm_set,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            self.mhc_down_set,
            &mats.0,
            self.mhc_tab,
        )?;
        barrier(&self.vk, cmd);
        self.kernels.mhc_lo.dispatch(
            &self.vk,
            cmd,
            self.mhc_lo_set,
            &push_u32s(&[lo_rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [lo_rank.div_ceil(256) as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            self.mhc_up_set,
            &mats.1,
            self.mhc_tab,
        )?;
        barrier(&self.vk, cmd);
        self.kernels.mhc_mixed.dispatch(
            &self.vk,
            cmd,
            if dev_out {
                self.mhc_mixed_set_dev
            } else {
                self.mhc_mixed_set
            },
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1],
        );
        Ok(())
    }

    /// Fused attention mHC read + GDN layer in ONE submit: optional leading
    /// `combine(previous MoE output, mhc_inj)` from `moe_out_dev` -> mHC read
    /// into `mhc_mix_dev` -> GDN (qkv/beta dev sets -> conv -> delta -> gnorm
    /// -> ssm_out into device `gdn_blk_dev`). One submit; no host read.
    /// When `ffn_mats` is `Some`, the same submit continues with
    /// combine(GDN block) -> FFN mHC read -> router GEMV and returns the router
    /// logits; otherwise it ends after the GDN block. GDN layers have no host
    /// work between attention and FFN, so the default path is one submit for
    /// both instead of two.
    pub fn gdn_mix_pipe(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        eps: f32,
        ffn_mats: Option<(MatRef, MatRef)>,
    ) -> Result<Option<Vec<f32>>, String> {
        let gm = self.gdn_mats(l).ok_or("gdn_mix_pipe: GDN layer missing")?;
        let gs = self
            .gdn_sets
            .get(l)
            .and_then(|o| o.as_ref())
            .ok_or("gdn_mix_pipe: GDN sets missing")?;
        let off = self.gdn_aux_off[l];
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, self.cmd);
        let qkv_dev = self
            .gdn_qkv_dev
            .get(l)
            .and_then(|o| *o)
            .ok_or("gdn_mix_pipe: GDN qkv dev set missing")?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            qkv_dev,
            &gm[0],
            self.dense.tab_word,
        )?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            self.gdn_ba_dev_set,
            &gm[1],
            self.dense.tab_word,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.q35_conv.dispatch(
            &self.vk,
            self.cmd,
            self.gdn_conv_set,
            &push_u32s(&[
                off[0],
                l as u32 * self.gdn_conv_stride,
                self.gdn_conv_ch as u32,
                self.gdn_convk as u32,
                1,
            ]),
            [(self.gdn_conv_ch as u32).div_ceil(256), 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.gdn_delta_gnorm(l, off, eps)?;
        barrier(&self.vk, self.cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            gs.out,
            &gm[2],
            self.dense.tab_word,
        )?;
        if let Some(ffn_mats) = ffn_mats {
            let roff = *self
                .router_off
                .get(l)
                .ok_or_else(|| format!("gdn_mix_pipe: layer {l} out of range"))?;
            barrier(&self.vk, self.cmd);
            self.dispatch_combine(self.cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, self.cmd);
            self.mhc_stage(self.cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, self.cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                self.cmd,
                self.mhc_router_dev_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        if ffn_mats.is_some() {
            self.calls.set(self.calls.get() + 7);
            Ok(Some(self.read_host(&self.router_out, self.router_n)))
        } else {
            self.calls.set(self.calls.get() + 4);
            Ok(None)
        }
    }

    /// Fused attention mHC read + QSA input projections in ONE submit:
    /// optional leading combine(previous MoE, `moe_out_dev`) -> mHC read into
    /// `mhc_mix_dev` -> five GEMVs (`idx_q, idx_k, wq, wk, wv`) into O slots
    /// 0..4. Returns the five vectors; the new inject stays in `mhc_inj`.
    pub fn qsa_mix_pipe(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
    ) -> Result<Vec<Vec<f32>>, String> {
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, self.cmd);
        for (i, mat) in qsa_mats.iter().take(5).enumerate() {
            self.dispatch_dev(mat, i)?;
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 6);
        let mut outs = Vec::with_capacity(5);
        unsafe {
            let p = self.vk.map_raw(&self.o_buf) as *const f32;
            for (i, mat) in qsa_mats.iter().take(5).enumerate() {
                let n = mat.out_dim as usize;
                let mut v = vec![0f32; n];
                std::ptr::copy_nonoverlapping(p.add(i * O_SLOT), v.as_mut_ptr(), n);
                outs.push(v);
            }
            self.vk.unmap(&self.o_buf);
        }
        Ok(outs)
    }

    /// mHC read projections for layer `l`: `(down, up)`; `attn` selects the
    /// attention or FFN mHC pair.
    pub fn mhc_mats(&self, l: usize, attn: bool) -> (MatRef, MatRef) {
        let a = &self.mhc[l];
        if attn {
            (a[0], a[1])
        } else {
            (a[2], a[3])
        }
    }

    /// Head mixer projections `(down, up)`.
    pub fn head_mats(&self) -> (MatRef, MatRef) {
        (self.head_down, self.head_up)
    }

    /// GDN projections for recurrent layer `l`: `[qkv_gate, beta_alpha, ssm_out]`.
    pub fn gdn_mats(&self, l: usize) -> Option<[MatRef; 3]> {
        self.gdn.get(l).copied().flatten()
    }

    /// QSA projections for attention layer `l`: `[idx_q, idx_k, wq, wk, wv, wo]`.
    pub fn qsa_mats(&self, l: usize) -> Option<[MatRef; 6]> {
        self.qsa.get(l).copied().flatten()
    }

    /// MoE FFN for one layer, all on device: merged expert-cache DMA copies ->
    /// 18 gate/up GEMVs reading X from `mhc_mix_dev` -> one 9-way
    /// `silu_mul_multi` -> 9 down GEMVs -> `moe_reduce_mix` (weighted sum +
    /// shared-expert sigmoid gate) into `moe_out_dev`. No host I/O; the shared
    /// gate vector lives in `shexp_gate_gpu`.
    pub fn moe(
        &self,
        l: usize,
        ids: &[usize],
        ws: &[f32],
        hidden: usize,
        ff: usize,
    ) -> Result<(), String> {
        let t_moe = Instant::now();
        // Deferred MoE submit: the MoE output is only consumed on the device
        // by the next pipe (combine -> mHC -> ...), so MoE can be submitted
        // async and waited for by that pipe's own marker/fence; this hides
        // the submit/wake gap and overlaps the next pipe's host recording.
        let trace_on = std::env::var_os("INF_QWEN4_GPU_TRACE").is_some();
        let defer = !trace_on && std::env::var_os("INF_QWEN4_MOE_DEFER").is_none();
        if defer && self.moe_pending.get() {
            self.vk.wait_fence(self.moe_fence);
            self.moe_pending.set(false);
        }
        let e = &self.exp[l];
        // ---- expert cache lookup (64 LRU slots/layer) + DMA misses from the
        //      imported host arena into cache slots.
        let mut slots: Vec<usize> = Vec::with_capacity(ids.len());
        let mut gc: Vec<vk::BufferCopy> = Vec::new();
        let mut uc: Vec<vk::BufferCopy> = Vec::new();
        let mut dc: Vec<vk::BufferCopy> = Vec::new();
        let clock = self.cache_clock.get() + 1;
        self.cache_clock.set(clock);
        {
            let mut cids = self.cache_ids.borrow_mut();
            let mut ctick = self.cache_tick.borrow_mut();
            for &ex in ids.iter() {
                let ce = ex as u32;
                let slot = match cids[l].iter().position(|&v| v == ce) {
                    Some(s) => {
                        ctick[l][s] = clock;
                        s
                    }
                    None => {
                        let s = (0..self.cache_slots)
                            .min_by_key(|&s| ctick[l][s])
                            .unwrap_or(0);
                        cids[l][s] = ce;
                        ctick[l][s] = clock;
                        let dst = self.cache_base[l] + s as u64 * e.stride;
                        gc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.gate_b,
                            dst_offset: dst,
                            size: e.gate_b,
                        });
                        uc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.up_b,
                            dst_offset: dst + e.ag,
                            size: e.up_b,
                        });
                        dc.push(vk::BufferCopy {
                            src_offset: ex as u64 * e.down_b,
                            dst_offset: dst + e.ag + e.au,
                            size: e.down_b,
                        });
                        s
                    }
                };
                slots.push(slot);
            }
        }
        let [sg, su, sd] = self.shared_mats[l];
        let batch_on = std::env::var_os("INF_QWEN4_NO_MOE_BATCH").is_none();
        // Fused gate+up+SwiGLU: routed IQ batches (gate row r + up row r
        // sharing x, writing X slots 0..7) + shared Q8_0 (writing X slot 8),
        // replacing routed+shared gate/up GEMVs and silu_mul_multi. Extra-IQ
        // gate/up layers and non-Q8_0 shared weights keep the old path.
        let fuse_gateup = batch_on
            && ids.len() <= 8
            && iq_ty_code(e.gate_ty).is_some()
            && sg.ty == GgmlType::Q8_0
            && su.ty == GgmlType::Q8_0
            && std::env::var_os("INF_QWEN4_NO_GATEUP_FUSE").is_none();
        // Timing-only diagnostic: skip expert-cache DMA (cache contents stay
        // stale -> wrong logits) to measure the non-DMA MoE share.
        let skip_dma = std::env::var_os("INF_QWEN4_MOE_NODMA").is_some();
        if skip_dma {
            gc.clear();
            uc.clear();
            dc.clear();
        }
        let t_copy = t_moe.elapsed().as_secs_f64() * 1000.0;
        let t_build = Instant::now();
        self.vk.reset_cmd(self.moe_cmd);
        self.vk.begin_cmd(self.moe_cmd);
        if !gc.is_empty() {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    self.moe_cmd,
                    self.arena[self.arena_idx[l][0]].buffer,
                    self.cache.buf.buffer,
                    &gc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.moe_cmd,
                    self.arena[self.arena_idx[l][1]].buffer,
                    self.cache.buf.buffer,
                    &uc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.moe_cmd,
                    self.arena[self.arena_idx[l][2]].buffer,
                    self.cache.buf.buffer,
                    &dc,
                );
                self.vk.device.cmd_pipeline_barrier(
                    self.moe_cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
        }
        // Gate/up for the routed experts: gate and up are the same quant type
        // and contiguous in the cache slot (gate_b == ag).
        if e.gate_ty != e.up_ty || e.ag != e.gate_b {
            return Err(format!(
                "moe layer {l}: expert gate/up not contiguous/same type ({} vs {}, {} vs {})",
                e.gate_ty.name(),
                e.up_ty.name(),
                e.gate_b,
                e.ag
            ));
        }
        let mut g_disp = 0u64;
        let gate_std = iq_ty_code(e.gate_ty);
        let gate_extra = iq_extra_ty_code(e.gate_ty);
        if fuse_gateup {
            let mut w_offs = [0u32; 8];
            for (k, &slot) in slots.iter().enumerate() {
                w_offs[k] = (self.cache_base[l] + slot as u64 * e.stride) as u32;
            }
            let n = ids.len() as u32;
            let code = gate_std.ok_or("fused gate/up: gate weight is not an IQ type")?;
            let mut pc = [0u32; 16];
            pc[..8].copy_from_slice(&w_offs);
            pc[8..].copy_from_slice(&[
                e.ag as u32,
                hidden as u32,
                ff as u32,
                code,
                self.cache.tab_word,
                0,
                X_SLOT as u32,
                n,
            ]);
            self.kernels.gemv_iq_gateup.dispatch(
                &self.vk,
                self.moe_cmd,
                self.moe_gateup_iq_set,
                &push_u32s(&pc),
                [(ff as u32).div_ceil(8).max(1), 1, n],
            );
            self.kernels.gemv_q8_gateup.dispatch(
                &self.vk,
                self.moe_cmd,
                self.shexp_gateup_set,
                &push_u32s(&[sg.off, su.off, hidden as u32, ff as u32]),
                [ff as u32, 1, 1],
            );
            g_disp = 2;
        } else {
            if batch_on && ids.len() <= 8 && (gate_std.is_some() || gate_extra.is_some()) {
                let mut w_offs = [0u32; 8];
                for (k, &slot) in slots.iter().enumerate() {
                    w_offs[k] = (self.cache_base[l] + slot as u64 * e.stride) as u32;
                }
                let n = ids.len() as u32;
                if let Some(code) = gate_std {
                    dispatch_gemv_iq_batch(
                        &self.vk,
                        &self.kernels,
                        self.moe_cmd,
                        self.moe_gate_batch_iq,
                        hidden as u32,
                        (2 * ff) as u32,
                        code,
                        self.cache.tab_word,
                        &w_offs,
                        n,
                        0,
                        0,
                        0,
                        O_SLOT as u32,
                    )?;
                } else {
                    dispatch_gemv_extra_batch(
                        &self.vk,
                        &self.kernels,
                        self.moe_cmd,
                        self.moe_gate_batch_extra,
                        hidden as u32,
                        (2 * ff) as u32,
                        gate_extra.unwrap(),
                        &w_offs,
                        n,
                        0,
                        0,
                        0,
                        O_SLOT as u32,
                    )?;
                }
                g_disp = 1;
            } else {
                for (k, &ex) in ids.iter().enumerate() {
                    let _ = ex;
                    let base = self.cache_base[l] + slots[k] as u64 * e.stride;
                    let mat = MatRef {
                        off: base as u32,
                        ty: e.gate_ty,
                        in_dim: hidden as u32,
                        out_dim: (2 * ff) as u32,
                    };
                    self.moe_gate_dispatch(self.moe_cmd, WKind::Cache, &mat, k)?;
                    g_disp += 1;
                }
            }
            // Shared expert gate/up stay separate (O slots 16/17).
            self.moe_gate_dispatch(self.moe_cmd, WKind::Shared, &sg, 16)?;
            self.moe_gate_dispatch(self.moe_cmd, WKind::Shared, &su, 17)?;
            g_disp += 2;
        }
        barrier(&self.vk, self.moe_cmd);
        if !fuse_gateup {
            // One dispatch for all 9 SiLU*mul (O slots -> X slots 0..8).
            self.kernels.silu_mul_multi.dispatch(
                &self.vk,
                self.moe_cmd,
                self.moe_silu_set,
                &push_u32s(&[ff as u32]),
                [(ff as u32).div_ceil(64), 9, 1],
            );
            barrier(&self.vk, self.moe_cmd);
        }
        // Down projections read X slot k and write O slot k (shared at 8).
        // Batched across routed experts when the type is in an IQ family:
        // X stride = one X slot (vec4 units), O stride = one O slot (floats).
        let mut d_disp = 0u64;
        let down_std = iq_ty_code(e.down_ty);
        let down_extra = iq_extra_ty_code(e.down_ty);
        if batch_on && ids.len() <= 8 && (down_std.is_some() || down_extra.is_some()) {
            let mut w_offs = [0u32; 8];
            for (k, &slot) in slots.iter().enumerate() {
                w_offs[k] =
                    (self.cache_base[l] + slot as u64 * e.stride + e.ag + e.au) as u32;
            }
            let n = ids.len() as u32;
            let x_stride = (X_SLOT / 4) as u32;
            if let Some(code) = down_std {
                if ff <= 512 && std::env::var_os("INF_QWEN4_NO_DOWN8").is_none() {
                    let mut pc = [0u32; 17];
                    pc[..8].copy_from_slice(&w_offs);
                    pc[8..].copy_from_slice(&[
                        ff as u32,
                        hidden as u32,
                        code,
                        self.cache.tab_word,
                        0,
                        x_stride,
                        0,
                        O_SLOT as u32,
                        n,
                    ]);
                    self.kernels.gemv_iq_down8.dispatch(
                        &self.vk,
                        self.moe_cmd,
                        self.moe_down8_iq_set,
                        &push_u32s(&pc),
                        [(hidden as u32).div_ceil(64).max(1), 1, n],
                    );
                } else {
                    dispatch_gemv_iq_batch(
                        &self.vk,
                        &self.kernels,
                        self.moe_cmd,
                        self.moe_down_batch_iq,
                        ff as u32,
                        hidden as u32,
                        code,
                        self.cache.tab_word,
                        &w_offs,
                        n,
                        0,
                        x_stride,
                        0,
                        O_SLOT as u32,
                    )?;
                }
            } else {
                dispatch_gemv_extra_batch(
                    &self.vk,
                    &self.kernels,
                    self.moe_cmd,
                    self.moe_down_batch_extra,
                    ff as u32,
                    hidden as u32,
                    down_extra.unwrap(),
                    &w_offs,
                    n,
                    0,
                    x_stride,
                    0,
                    O_SLOT as u32,
                )?;
            }
            d_disp = 1;
        } else {
            for (k, &ex) in ids.iter().enumerate() {
                let _ = ex;
                let base = self.cache_base[l] + slots[k] as u64 * e.stride + e.ag + e.au;
                let mat = MatRef {
                    off: base as u32,
                    ty: e.down_ty,
                    in_dim: ff as u32,
                    out_dim: hidden as u32,
                };
                let set = self.batch_set(WKind::Cache, mat.ty, k, k)?;
                if let Some(code) = iq_extra_ty_code(mat.ty) {
                    dispatch_gemv_extra(&self.vk, &self.kernels, self.moe_cmd, set, &mat, code, 0)?;
                } else {
                    dispatch_gemv(
                        &self.vk,
                        &self.kernels,
                        self.moe_cmd,
                        set,
                        &mat,
                        self.cache.tab_word,
                    )?;
                }
                d_disp += 1;
            }
        }
        {
            let mut mat = sd;
            mat.in_dim = ff as u32;
            mat.out_dim = hidden as u32;
            let set = self.batch_set(WKind::Shared, mat.ty, 8, 8)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, self.moe_cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    self.moe_cmd,
                    set,
                    &mat,
                    self.shared.tab_word,
                )?;
            }
        }
        barrier(&self.vk, self.moe_cmd);
        // Weighted sum + shared-expert sigmoid gate -> moe_out_dev.
        let mut pc: Vec<u32> = Vec::with_capacity(11);
        pc.push(hidden as u32);
        pc.push(ids.len() as u32);
        pc.push((l * hidden) as u32);
        for k in 0..8 {
            pc.push(ws.get(k).copied().unwrap_or(0.0).to_bits());
        }
        self.kernels.moe_reduce_mix.dispatch(
            &self.vk,
            self.moe_cmd,
            self.moe_reduce_set,
            &push_u32s(&pc),
            [(hidden as u32).div_ceil(256), 1, 1],
        );
        let t_pre_submit = t_build.elapsed().as_secs_f64() * 1000.0;
        let t_wait0 = Instant::now();
        if defer {
            self.vk.end_cmd(self.moe_cmd);
            self.vk
                .submit_async(self.vk.compute.handle, self.moe_cmd, self.moe_fence);
            self.moe_pending.set(true);
        } else {
            self.poll.finish(&self.vk, self.moe_cmd, self.moe_fence);
        }
        self.calls.set(
            self.calls.get() + g_disp + d_disp + if fuse_gateup { 2 } else { 3 },
        );
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {
            eprintln!(
                "[qwen4-gpu] moe l={} ids={:?} gate_disp={} down_disp={} miss={} copy={:.1}ms build={:.1}ms wait={:.1}ms total={:.1}ms",
                l,
                ids,
                g_disp,
                d_disp,
                gc.len(),
                t_copy,
                t_pre_submit,
                t_wait0.elapsed().as_secs_f64() * 1000.0,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }
}

impl Drop for Qwen4Gpu {
    fn drop(&mut self) {
        for p in self.arena_ptrs.drain(..) {
            unsafe {
                VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}
