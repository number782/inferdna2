//! M2 engine: dense Qwen3 forward with
//! - a paged 64-token KV cache in `f16` or `q8` (`[layer][phys_block][kv_head][tok][row]`),
//! - batched chunked prefill (16x16 tiled quantized GEMM + causal flash-style prefill
//!   attention over the paged KV),
//! - split-K decode attention + reduce,
//! - grouped dispatches with explicit barriers only where dependencies require them.
//!
//! The M1 token-by-token path and fp32 attention were replaced here; the M1 shaders
//! (`attn_decode.comp`, `store_vec.comp`) remain compiled as a small-case reference.

use ash::vk;
use inferdna2_gguf::{Gguf, GgmlType};
use inferdna2_kernels::FwdKernels;
use inferdna2_model::{DenseLayerNames, ModelConfig, validate_dense};
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s};

mod moe;
mod cpu_share;
mod capabilities;
mod qwen35_cpu;
/// Dory 2.0 4B (`dory2`) CPU f32 reference (round 138 Dory-in-inf port).
mod dory2_cpu;
mod dory2_gdp_gpu;
mod dory2_attn_gpu;
mod dory2_gpu;
mod muse_cpu;
mod muse_gpu;
mod muse_dflash;
mod muse_vision;
mod femto_vision;
mod qwen35;
mod qwen35moe;
mod qwen4exp;
mod qwen4_cpu;
mod qwen4_gpu;
mod qwen4_mtp;
mod femto_prism;
mod femto_cpu;
mod femto_gpu;
mod deepseek4_cpu;
mod runner;
mod sampling;
pub use moe::{MoeEngine, MoeOpts, MoeStats};
pub use capabilities::{
    flow_lines, flow_report, module_cards, probe_features, resolve, FlowReport, FlowStep,
    ModelFeatures, ModuleCard, Resolved, Status,
};
pub use qwen35_cpu::Qwen35Cpu;
pub use dory2_cpu::Dory2Cpu;
pub use dory2_gpu::Dory2Gpu;
pub use muse_cpu::MuseCpu;
pub use muse_vision::{
    decode_image_bytes, expand_image_placeholders, load_image_rgb, smart_resize, MuseVision,
    VisionEmbeddings, IMAGE_END_TOKEN, IMAGE_PATCH_TOKEN, IMAGE_START_TOKEN,
};
pub use femto_vision::{FemtoVision, FEMTO_IMAGE_END_TOKEN, FEMTO_IMAGE_PATCH_TOKEN, FEMTO_IMAGE_START_TOKEN, expand_femto_image_placeholders};
pub use muse_dflash::{MuseDraft, DFLASH_TAP_ROW};
pub use qwen35::Qwen35Engine;
pub use qwen35moe::Qwen35MoeEngine;
pub use qwen4exp::{
    gdn_step, mhc_combine, mhc_head_mix, mhc_mix, moe_step, ple_embedding, ple_layer, ple_rows,
    ple_rows_for_tokens, qsa_attention_step, qsa_indexer_scores, qsa_query_rows,
    qsa_select_cells, qwen4exp_plan, qwen4exp_ple_sample, GdnShape, GdnState, GdnWeights, HcMix,
    MoeShape, MoeWeights, PleShape, PleWeights, QsaAttnShape, QsaAttnWeights, QsaKeyPool,
};
pub use qwen4_cpu::Qwen4Cpu;
pub use qwen4_mtp::{evaluate_mtp, MtpEval, MtpForward, MtpRound, Qwen4Mtp};
pub use femto_cpu::FemtoCpu;
pub use femto_prism::{fwht_in_place, hadamard_matrix, HadamardFold};
pub use deepseek4_cpu::Deepseek4Cpu;
pub use runner::{Dory2Backend, MoeProfile, Runner};
pub use sampling::{Sampler, SamplingParams, build_dist, prob_of, residual_dist};

pub const BLOCK_TOKENS: u32 = 64;
pub const MAX_SPLITS: u32 = 64;
const GEMM_TILE_M: u32 = 16;
const GEMM_TILE_N: u32 = 32;
/// Maximum number of draft tokens accepted by `verify_drafts` (one target
/// forward pass captures one logits row per draft token). Also bounds the
/// LDS/tile workgroup count and the capture buffers.
pub const SPEC_MAX_DRAFTS: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvFormat {
    F16,
    Q8,
    Q4,
}

impl KvFormat {
    pub fn name(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "f16" | "fp16" => Ok(Self::F16),
            "q8" | "q8_0" => Ok(Self::Q8),
            "q4" | "q4_0" => Ok(Self::Q4),
            other => Err(format!("unknown KV format '{other}' (use f16, q8 or q4)")),
        }
    }
    /// Bytes per token row for one KV head.
    pub fn row_bytes(self, head_dim: u32) -> u32 {
        match self {
            Self::F16 => head_dim * 2,
            // [f16 scale per 32 elems: nblocks*2 bytes][int8 qs: head_dim bytes]
            Self::Q8 => (head_dim / 32) * 2 + head_dim,
            // [f16 scale per 32 elems: nblocks*2 bytes][packed 4-bit qs: head_dim/2 bytes]
            Self::Q4 => (head_dim / 32) * 2 + head_dim / 2,
        }
    }
}

/// YaRN RoPE scaling parameters in the form the shaders consume.
/// `factor <= 0` disables scaling (plain RoPE, attn_factor = 1).
#[derive(Clone, Copy, Debug)]
pub struct RopeScale {
    pub factor: f32,
    pub low: f32,
    pub high: f32,
    pub attn_factor: f32,
}

impl Default for RopeScale {
    fn default() -> Self {
        Self {
            factor: 0.0,
            low: 0.0,
            high: 1.0,
            attn_factor: 1.0,
        }
    }
}

impl RopeScale {
    pub fn is_on(&self) -> bool {
        self.factor > 0.0
    }
}

/// Compute YaRN parameters from the HF/Qwen3 formulation (factor, original max
/// position, beta_fast/beta_slow, mscale) for `head_dim` and `theta`.
#[allow(clippy::too_many_arguments)]
pub fn yarn_params(
    factor: f32,
    orig_max: u32,
    beta_fast: f32,
    beta_slow: f32,
    mscale: f32,
    theta: f32,
    head_dim: u32,
) -> RopeScale {
    if factor <= 1.0 {
        return RopeScale::default();
    }
    let dim = head_dim as f32;
    let find = |num_rot: f32| -> f32 {
        dim * (orig_max as f32 / (num_rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * theta.ln())
    };
    let low = find(beta_fast).floor().max(0.0);
    let high = find(beta_slow).ceil().min(dim - 1.0);
    let high = if high <= low { low + 0.001 } else { high };
    let attn_factor = 0.1 * mscale * factor.ln() + 1.0;
    RopeScale {
        factor,
        low,
        high,
        attn_factor,
    }
}

#[derive(Clone, Debug)]
pub struct EngineOpts {
    pub max_ctx: u32,
    pub kv: KvFormat,
    /// Max prompt tokens processed per prefill chunk (also the activation row capacity).
    pub chunk: u32,
    /// YaRN RoPE scaling (default: off = plain RoPE).
    pub yarn: RopeScale,
}

impl Default for EngineOpts {
    fn default() -> Self {
        Self {
            max_ctx: 4096,
            kv: KvFormat::Q8,
            chunk: 128,
            yarn: RopeScale::default(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MatRef {
    /// Byte offset of the tensor within the uploaded weights buffer.
    pub off: u32,
    pub ty: GgmlType,
    pub in_dim: u32,
    pub out_dim: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct NormRef {
    /// Element offset (f32 index) of the weight within the weights buffer.
    pub off_f32: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct LayerWeights {
    pub attn_norm: NormRef,
    pub attn_q: MatRef,
    pub attn_k: MatRef,
    pub attn_v: MatRef,
    pub attn_output: MatRef,
    pub q_norm: NormRef,
    pub k_norm: NormRef,
    pub ffn_norm: NormRef,
    pub ffn_gate: MatRef,
    pub ffn_up: MatRef,
    pub ffn_down: MatRef,
}

fn mat(g: &Gguf, name: &str) -> Result<MatRef, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.dims.len() != 2 {
        return Err(format!("tensor '{name}': expected 2 dims, got {:?}", t.dims));
    }
    if t.offset > u32::MAX as u64 {
        return Err(format!("tensor '{name}': offset {} exceeds 4 GiB M2 limit", t.offset));
    }
    Ok(MatRef {
        off: t.offset as u32,
        ty: t.ty,
        in_dim: t.dims[0] as u32,
        out_dim: t.dims[1] as u32,
    })
}

fn norm(g: &Gguf, name: &str) -> Result<NormRef, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.dims.len() != 1 {
        return Err(format!("tensor '{name}': expected 1 dim, got {:?}", t.dims));
    }
    if t.ty != GgmlType::F32 {
        return Err(format!(
            "tensor '{name}': expected F32 norm weight, got {}",
            t.ty.name()
        ));
    }
    if t.offset % 4 != 0 {
        return Err(format!("tensor '{name}': offset {} is not 4-byte aligned", t.offset));
    }
    Ok(NormRef {
        off_f32: (t.offset / 4) as u32,
    })
}

fn row_bytes(ty: GgmlType, in_dim: u32) -> Result<u32, String> {
    let (be, bb) = ty
        .block_layout()
        .ok_or_else(|| format!("unsupported quant type {}", ty.name()))?;
    if (in_dim as u64) % be != 0 {
        return Err(format!(
            "in_dim {in_dim} not divisible by block size {be} for {}",
            ty.name()
        ));
    }
    Ok(((in_dim as u64 / be) * bb) as u32)
}

fn alloc_f32(vk: &Vulkan, n: u64, host: bool) -> Result<Buffer, String> {
    // Host readback buffers must be HOST_CACHED: plain HOST_VISIBLE|HOST_COHERENT on
    // this driver is write-combined/uncached (M1: 35 ms/token vs 0.2 ms cached).
    let flags = if host {
        vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::HOST_CACHED
    } else {
        vk::MemoryPropertyFlags::DEVICE_LOCAL
    };
    vk.create_buffer(
        n * 4,
        vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_DST
            | vk::BufferUsageFlags::TRANSFER_SRC,
        flags,
    )
}

fn alloc_bytes(vk: &Vulkan, size: u64) -> Result<Buffer, String> {
    vk.create_buffer(
        size,
        vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    )
}

/// Upload bytes to a device-local buffer at `dst_off` via a temporary
/// write-combined staging buffer and one transfer-queue copy.
pub(crate) fn upload_bytes_at(
    vk: &Vulkan,
    dst: &Buffer,
    dst_off: u64,
    data: &[u8],
) -> Result<(), String> {
    if (dst_off + data.len() as u64) > dst.size {
        return Err(format!(
            "upload_bytes_at: {} + {} bytes > destination {} bytes",
            dst_off,
            data.len(),
            dst.size
        ));
    }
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
        vk.device.destroy_fence(fence, None);
        vk.device.destroy_command_pool(pool, None);
    }
    vk.destroy_buffer(staging);
    Ok(())
}

/// Upload bytes to a device-local buffer at `dst_off` by reusing an existing
/// host-visible buffer (`src_host`, size >= data.len()) as the transfer
/// source. Avoids allocating a fresh staging buffer, which matters when the
/// host-visible heap is nearly full (36/38 cache slots under external GPU
/// load).
pub(crate) fn upload_bytes_at_reuse_host(
    vk: &Vulkan,
    dst: &Buffer,
    dst_off: u64,
    src_host: &Buffer,
    data: &[u8],
) -> Result<(), String> {
    if dst_off + data.len() as u64 > dst.size {
        return Err(format!(
            "upload_bytes_at_reuse_host: {} + {} bytes > destination {} bytes",
            dst_off,
            data.len(),
            dst.size
        ));
    }
    if data.len() as u64 > src_host.size {
        return Err(format!(
            "upload_bytes_at_reuse_host: {} bytes > source {} bytes",
            data.len(),
            src_host.size
        ));
    }
    unsafe {
        let p = vk.map_raw(src_host);
        std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
        vk.unmap(src_host);
    }
    let pool = vk.create_command_pool(vk.transfer.family);
    let cmd = vk.allocate_command_buffers(pool, 1)[0];
    let fence = vk.create_fence();
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    unsafe {
        vk.device.cmd_copy_buffer(
            cmd,
            src_host.buffer,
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
        vk.device.destroy_fence(fence, None);
        vk.device.destroy_command_pool(pool, None);
    }
    Ok(())
}

/// Upload bytes to a device-local buffer via a temporary write-combined staging
/// buffer and one transfer-queue copy.
fn upload_bytes(vk: &Vulkan, dst: &Buffer, data: &[u8]) -> Result<(), String> {
    upload_bytes_at(vk, dst, 0, data)
}

// ---- hybrid state snapshots (qwen35 / qwen35moe prompt-prefix reuse) ----
const SNAP_MAGIC: u32 = 0x5333_3551; // "Q35S"

/// Read a list of `(src_off, len)` regions from one device buffer into `out`,
/// packed in list order, batching as many regions per submit as fit in `snap`.
pub(crate) fn snap_read_regions(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    src: &Buffer,
    regions: &[(u64, u64)],
    out: &mut Vec<u8>,
) -> Result<(), String> {
    let mut idx = 0usize;
    while idx < regions.len() {
        let start = idx;
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut packed = 0u64;
        while idx < regions.len() {
            let (so, len) = regions[idx];
            if len == 0 {
                idx += 1;
                continue;
            }
            if packed + len > snap.size {
                break;
            }
            copies.push(vk::BufferCopy {
                src_offset: so,
                dst_offset: packed,
                size: len,
            });
            packed += len;
            idx += 1;
        }
        if copies.is_empty() {
            if idx == start {
                return Err(format!(
                    "snapshot region {} bytes exceeds staging buffer {} bytes",
                    regions.get(idx).map(|r| r.1).unwrap_or(0),
                    snap.size
                ));
            }
            continue;
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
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
            vk.device.cmd_copy_buffer(cmd, src.buffer, snap.buffer, &copies);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let old = out.len();
        out.resize(old + packed as usize, 0);
        unsafe {
            let p = vk.map_raw(snap);
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr().add(old), packed as usize);
            vk.unmap(snap);
        }
    }
    Ok(())
}

/// Write a list of `(dst_off, len)` regions from `data[*data_off..]` back to one
/// device buffer; batches as many regions per submit as fit in `snap`.
pub(crate) fn snap_write_regions(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    dst: &Buffer,
    regions: &[(u64, u64)],
    data: &[u8],
    data_off: &mut usize,
) -> Result<(), String> {
    let mut idx = 0usize;
    while idx < regions.len() {
        let start = idx;
        let mut copies: Vec<vk::BufferCopy> = Vec::new();
        let mut packed = 0u64;
        while idx < regions.len() {
            let (doff, len) = regions[idx];
            if len == 0 {
                idx += 1;
                continue;
            }
            if packed + len > snap.size {
                break;
            }
            copies.push(vk::BufferCopy {
                src_offset: packed,
                dst_offset: doff,
                size: len,
            });
            packed += len;
            idx += 1;
        }
        if copies.is_empty() {
            if idx == start {
                return Err(format!(
                    "snapshot region {} bytes exceeds staging buffer {} bytes",
                    regions.get(idx).map(|r| r.1).unwrap_or(0),
                    snap.size
                ));
            }
            continue;
        }
        let seg = packed as usize;
        if *data_off + seg > data.len() {
            return Err("snapshot data truncated".into());
        }
        unsafe {
            let p = vk.map_raw(snap);
            std::ptr::copy_nonoverlapping(data.as_ptr().add(*data_off), p, seg);
            vk.unmap(snap);
        }
        *data_off += seg;
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe {
            vk.device.cmd_copy_buffer(cmd, snap.buffer, dst.buffer, &copies);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
    }
    Ok(())
}

pub(crate) fn snap_fence_barrier(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence) {
    vk.reset_cmd(cmd);
    vk.begin_cmd(cmd);
    let mb = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
        dst_access_mask: vk::AccessFlags::SHADER_READ,
        ..Default::default()
    };
    unsafe {
        vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[mb], &[], &[],
        );
    }
    vk.end_cmd(cmd);
    vk.submit_wait(vk.compute.handle, cmd, fence);
}

/// Save hybrid engine state (f32 KV of full-attention layers, conv + delta
/// state) into a host byte vector tagged with the current position.
/// Layout: header, K used regions for all slots, V used regions for all slots,
/// conv state, delta state. Regions are packed into batches that fit the
/// staging buffer (4 submits at typical short contexts instead of one per
/// region).
#[allow(clippy::too_many_arguments)]
fn snapshot_state_impl(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    pos: u32,
    max_ctx: u32,
    n_slots: u32,
    kv_n: u32,
    kcache: &Buffer,
    vcache: &Buffer,
    conv_state: &Buffer,
    delta_state: &Buffer,
    conv_elems: u32,
    delta_elems: u32,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    for x in [SNAP_MAGIC, pos, n_slots, kv_n, conv_elems, delta_elems] {
        out.extend_from_slice(&x.to_le_bytes());
    }
    let kv_used = pos as u64 * kv_n as u64 * 4;
    let slot_bytes = max_ctx as u64 * kv_n as u64 * 4;
    let regions: Vec<(u64, u64)> = (0..n_slots as u64)
        .map(|s| (s * slot_bytes, kv_used))
        .collect();
    if kv_used > 0 {
        snap_read_regions(vk, cmd, fence, snap, kcache, &regions, &mut out)?;
        snap_read_regions(vk, cmd, fence, snap, vcache, &regions, &mut out)?;
    }
    snap_read_regions(vk, cmd, fence, snap, conv_state, &[(0, conv_elems as u64 * 4)], &mut out)?;
    snap_read_regions(vk, cmd, fence, snap, delta_state, &[(0, delta_elems as u64 * 4)], &mut out)?;
    Ok(out)
}

/// Restore a snapshot produced by `snapshot_state_impl`; returns its position.
#[allow(clippy::too_many_arguments)]
fn restore_state_impl(
    vk: &Vulkan,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    snap: &Buffer,
    data: &[u8],
    max_ctx: u32,
    n_slots: u32,
    kv_n: u32,
    kcache: &Buffer,
    vcache: &Buffer,
    conv_state: &Buffer,
    delta_state: &Buffer,
    conv_elems: u32,
    delta_elems: u32,
) -> Result<u32, String> {
    if data.len() < 24 {
        return Err("snapshot too short".into());
    }
    let rd = |i: usize| u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap());
    if rd(0) != SNAP_MAGIC {
        return Err("snapshot magic mismatch".into());
    }
    let pos = rd(1);
    if rd(2) != n_slots || rd(3) != kv_n || rd(4) != conv_elems || rd(5) != delta_elems {
        return Err("snapshot layout mismatch with this engine".into());
    }
    if pos > max_ctx {
        return Err(format!("snapshot pos {pos} > max_ctx {max_ctx}"));
    }
    let kv_used = pos as u64 * kv_n as u64 * 4;
    let slot_bytes = max_ctx as u64 * kv_n as u64 * 4;
    let conv_bytes = conv_elems as u64 * 4;
    let delta_bytes = delta_elems as u64 * 4;
    let expected = 24 + n_slots as u64 * kv_used * 2 + conv_bytes + delta_bytes;
    if data.len() as u64 != expected {
        return Err(format!("snapshot size {} != expected {expected}", data.len()));
    }
    let mut off = 24usize;
    let regions: Vec<(u64, u64)> = (0..n_slots as u64)
        .map(|s| (s * slot_bytes, kv_used))
        .collect();
    if kv_used > 0 {
        snap_write_regions(vk, cmd, fence, snap, kcache, &regions, data, &mut off)?;
        snap_write_regions(vk, cmd, fence, snap, vcache, &regions, data, &mut off)?;
    }
    snap_write_regions(vk, cmd, fence, snap, conv_state, &[(0, conv_bytes)], data, &mut off)?;
    snap_write_regions(vk, cmd, fence, snap, delta_state, &[(0, delta_bytes)], data, &mut off)?;
    snap_fence_barrier(vk, cmd, fence);
    Ok(pos)
}

fn barrier(vk: &Vulkan, cmd: vk::CommandBuffer) {
    let mb = vk::MemoryBarrier {
        src_access_mask: vk::AccessFlags::SHADER_WRITE,
        dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
        ..Default::default()
    };
    unsafe {
        vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[mb],
            &[],
            &[],
        );
    }
}

fn mk_set(vk: &Vulkan, k: &Kernel, bufs: &[(&Buffer, vk::DeviceSize)]) -> vk::DescriptorSet {
    let v: Vec<(vk::Buffer, vk::DeviceSize, vk::DeviceSize)> = bufs
        .iter()
        .map(|(b, off)| (b.buffer, *off, b.size - *off))
        .collect();
    vk.allocate_set(k, &v)
}

/// Low-latency per-submit sync: after the queued work, append a memory
/// barrier and a 1-thread `WRITE_VALUE` marker kernel into a device-coherent
/// host-visible u32, submit, then poll the marker from the CPU (m0: ~26 us
/// poll vs ~54 us fence round-trip) and still `wait_fence` for API safety
/// (immediate once the marker is observed). Falls back to the plain fence
/// path when `VK_AMD_device_coherent_memory` is unavailable, `INF_GPU_POLL=0`,
/// or the marker allocation/kernel fails. If a marker wait times out once it
/// permanently falls back to fences for that object.
pub(crate) struct PollSync {
    on: std::cell::Cell<bool>,
    _marker: Option<Buffer>,
    marker_ptr: *mut u32,
    kernel: Option<Kernel>,
    set: vk::DescriptorSet,
    seq: std::cell::Cell<u32>,
}

impl PollSync {
    pub(crate) fn new(vk: &Vulkan) -> Self {
        let mut p = Self {
            on: std::cell::Cell::new(false),
            _marker: None,
            marker_ptr: std::ptr::null_mut(),
            kernel: None,
            set: vk::DescriptorSet::null(),
            seq: std::cell::Cell::new(0),
        };
        let requested = vk.features.device_coherent_memory
            && std::env::var("INF_GPU_POLL").map(|v| v != "0").unwrap_or(true);
        if !requested {
            return p;
        }
        let dcm = vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT
            | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD;
        let with_cached = dcm | vk::MemoryPropertyFlags::HOST_CACHED;
        let flags = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
        let marker = vk
            .create_buffer(16, flags, with_cached)
            .or_else(|_| vk.create_buffer(16, flags, dcm));
        let marker = match marker {
            Ok(m) => m,
            Err(e) => {
                eprintln!("[gpu-poll] disabled (marker buffer: {e})");
                return p;
            }
        };
        let kernel = match vk.create_kernel(
            inferdna2_vulkan::shaders::WRITE_VALUE,
            None,
            1,
            16,
        ) {
            Ok(k) => k,
            Err(e) => {
                eprintln!("[gpu-poll] disabled (write_value: {e})");
                return p;
            }
        };
        let ptr = unsafe { vk.map_raw(&marker) as *mut u32 };
        unsafe {
            std::ptr::write_volatile(ptr, 0u32);
        }
        let set = mk_set(vk, &kernel, &[(&marker, 0)]);
        p.on.set(true);
        p._marker = Some(marker);
        p.marker_ptr = ptr;
        p.kernel = Some(kernel);
        p.set = set;
        p
    }

    /// End `cmd`, append the marker write (when enabled), submit and wait.
    pub(crate) fn finish(&self, vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence) {
        if self.on.get() {
            if let Some(k) = &self.kernel {
                let seq = self.seq.get().wrapping_add(1);
                self.seq.set(seq);
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::HOST_READ,
                    ..Default::default()
                };
                unsafe {
                    vk.device.cmd_pipeline_barrier(
                        cmd,
                        vk::PipelineStageFlags::COMPUTE_SHADER
                            | vk::PipelineStageFlags::TRANSFER,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::DependencyFlags::empty(),
                        &[mb],
                        &[],
                        &[],
                    );
                }
                k.dispatch(vk, cmd, self.set, &push_u32s(&[seq]), [1, 1, 1]);
                vk.end_cmd(cmd);
                let seen = vk.submit_poll_wait(
                    vk.compute.handle,
                    cmd,
                    fence,
                    self.marker_ptr,
                    seq,
                );
                if !seen {
                    self.on.set(false);
                    eprintln!("[gpu-poll] marker timeout; falling back to fence waits");
                }
                return;
            }
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
    }
}

fn splits_for(seq_len: u32) -> u32 {
    // INF_MAX_SPLITS=1 disables split-K (validation: split-K logits must match the
    // single-split path to fp32 rounding).
    let cap = std::env::var("INF_MAX_SPLITS")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(MAX_SPLITS)
        .clamp(1, MAX_SPLITS);
    if cap <= 1 {
        1
    } else {
        // ~64 positions per split: enough workgroups to hide memory latency even at
        // short contexts (M2: 16 heads x splits), capped at MAX_SPLITS (64).
        seq_len.div_ceil(64).clamp(1, cap)
    }
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rmsnorm(
    vk: &Vulkan,
    k: &Kernel,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    n: u32,
    count: u32,
    w_len: u32,
    x_off: u32,
    w_off: u32,
    out_off: u32,
    eps: f32,
) {
    k.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[n, count, w_len, x_off, w_off, out_off, eps.to_bits()]),
        [count.max(1), 1, 1],
    );
}

#[allow(clippy::too_many_arguments)]
fn dispatch_rope(
    vk: &Vulkan,
    k: &Kernel,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    n_heads: u32,
    head_dim: u32,
    base_pos: u32,
    theta: f32,
    n_tokens: u32,
    yarn: RopeScale,
) {
    k.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[
            n_heads,
            head_dim,
            base_pos,
            theta.to_bits(),
            n_tokens,
            yarn.factor.to_bits(),
            yarn.low.to_bits(),
            yarn.high.to_bits(),
            yarn.attn_factor.to_bits(),
        ]),
        [n_heads * n_tokens, 1, 1],
    );
}

fn dispatch_add(vk: &Vulkan, k: &Kernel, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32) {
    k.dispatch(vk, cmd, set, &push_u32s(&[n]), [n.div_ceil(64).max(1), 1, 1]);
}

fn dispatch_silu(vk: &Vulkan, k: &Kernel, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32) {
    k.dispatch(vk, cmd, set, &push_u32s(&[n]), [n.div_ceil(64).max(1), 1, 1]);
}

/// Round 19: 4-output-rows-per-wave Q4_K GEMV (bitwise identical per row,
/// 4x fewer waves and shared x loads for q/k/v/o/dense). `INF_GEMV_R4=0`
/// restores the one-row kernel.
pub fn gemv_r4_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INF_GEMV_R4")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// IQ type code used by the generic IQ kernels (0 = not an IQ type).
pub(crate) fn iq_ty_code(t: GgmlType) -> Option<u32> {
    match t {
        GgmlType::IQ2_S => Some(1),
        GgmlType::IQ3_XXS => Some(2),
        GgmlType::IQ3_S => Some(3),
        GgmlType::IQ4_XS => Some(4),
        GgmlType::IQ4_NL => Some(5),
        _ => None,
    }
}

/// Extra IQ types handled by `gemv_iq_extra` (packed extra tables).
pub fn iq_extra_ty_code(t: GgmlType) -> Option<u32> {
    match t {
        GgmlType::IQ2_XXS => Some(0),
        GgmlType::IQ2_XS => Some(1),
        GgmlType::IQ1_M => Some(2),
        _ => None,
    }
}

/// Packed extra-table bytes for `gemv_iq_extra` (KSIGNS/KMASK/IQ2XXS/IQ2XS/
/// IQ1S; 5666 u32 words = 22,664 bytes).
pub fn extra_iq_table_bytes() -> Vec<u8> {
    let mut out = Vec::with_capacity(5666 * 4);
    for w in inferdna2_gguf::iq_tables::extra_table_words() {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out
}

/// Dispatch `gemv_iq_extra` for IQ2_XXS/IQ2_XS/IQ1_M. `set` must be a
/// descriptor set created with `kernels.gemv_iq_extra` (W, X, O, T); `code`
/// comes from [`iq_extra_ty_code`]. `tab_word` is unused by this kernel (the
/// table is a separate binding) and kept for call-site symmetry.
pub fn dispatch_gemv_extra(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    m: &MatRef,
    code: u32,
    _tab_word: u32,
) -> Result<(), String> {
    // Small in_dim (<= 512, e.g. MoE down): the extra-IQ kernel runs two rows
    // per wave (16 lanes each) so all 32 lanes are active.
    let (gx, gy) = if m.in_dim <= 512 {
        (m.out_dim.div_ceil(2).max(1), 1)
    } else {
        let gx = m.out_dim.min(2048).max(1);
        (gx, m.out_dim.div_ceil(gx))
    };
    kernels.gemv_iq_extra.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[m.off, m.in_dim, m.out_dim, code]),
        [gx, gy, 1],
    );
    Ok(())
}

/// Batched expert GEMV (`gemv_iq_batch`): `w_offs[k]` is the byte offset of
/// expert k's matrix in the bound W buffer; grid z = `n_exp` (<= 8). X offsets
/// are in vec4 units (`x_base + k*x_stride`), O offsets in float units
/// (`o_base + k*o_stride`). Grid x/y follow `dispatch_gemv`'s per-expert rules
/// so every row's lane mapping/arithmetic matches the single-expert kernels.
pub fn dispatch_gemv_iq_batch(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    in_dim: u32,
    out_dim: u32,
    code: u32,
    tab: u32,
    w_offs: &[u32; 8],
    n_exp: u32,
    x_base: u32,
    x_stride: u32,
    o_base: u32,
    o_stride: u32,
) -> Result<(), String> {
    let (gx, gy) = if in_dim <= 512 {
        (out_dim.div_ceil(16).max(1), 1)
    } else if code == 2 {
        let total = out_dim.div_ceil(16).max(1);
        let gx = total.min(2048).max(1);
        (gx, total.div_ceil(gx))
    } else {
        let total = out_dim.div_ceil(8).max(1);
        let gx = total.min(2048).max(1);
        (gx, total.div_ceil(gx))
    };
    let mut pc = [0u32; 17];
    pc[..8].copy_from_slice(w_offs);
    pc[8..].copy_from_slice(&[
        in_dim, out_dim, code, tab, x_base, x_stride, o_base, o_stride, n_exp,
    ]);
    kernels.gemv_iq_batch.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&pc),
        [gx, gy, n_exp.max(1)],
    );
    Ok(())
}

/// Batched expert GEMV for the extra IQ types (`gemv_iq_extra_batch`):
/// IQ2_XXS/IQ2_XS/IQ1_M with the extra tables in binding 3.
#[allow(clippy::too_many_arguments)]
pub fn dispatch_gemv_extra_batch(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    in_dim: u32,
    out_dim: u32,
    code: u32,
    w_offs: &[u32; 8],
    n_exp: u32,
    x_base: u32,
    x_stride: u32,
    o_base: u32,
    o_stride: u32,
) -> Result<(), String> {
    let (gx, gy) = if in_dim <= 512 {
        (out_dim.div_ceil(2).max(1), 1)
    } else {
        let gx = out_dim.min(2048).max(1);
        (gx, out_dim.div_ceil(gx))
    };
    let mut pc = [0u32; 16];
    pc[..8].copy_from_slice(w_offs);
    pc[8..].copy_from_slice(&[
        in_dim, out_dim, code, x_base, x_stride, o_base, o_stride, n_exp,
    ]);
    kernels.gemv_iq_extra_batch.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&pc),
        [gx, gy, n_exp.max(1)],
    );
    Ok(())
}

fn dispatch_gemv(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    m: &MatRef,
    tab_word: u32,
) -> Result<(), String> {
    let r4 = gemv_r4_on();
    if let Some(code) = iq_ty_code(m.ty) {
        // Small in_dim (<= 512, e.g. MoE down): the IQ kernel runs two rows
        // per wave (16 lanes each) so all 32 lanes are active.
        // IQ3_XXS large in_dim: the kernel runs two rows per wave with all
        // 32 lanes on both so the x slice is loaded once. The kernel is a
        // 256-thread workgroup of 8 wave32 subgroups: 16 rows/WG for the
        // two-row paths, 8 rows/WG for the single-row paths.
        let (gx, gy) = if m.in_dim <= 512 {
            (m.out_dim.div_ceil(16).max(1), 1)
        } else if m.ty == GgmlType::IQ3_XXS {
            let total = m.out_dim.div_ceil(16).max(1);
            let gx = total.min(2048).max(1);
            (gx, total.div_ceil(gx))
        } else {
            let total = m.out_dim.div_ceil(8).max(1);
            let gx = total.min(2048).max(1);
            (gx, total.div_ceil(gx))
        };
        kernels.gemv_iq.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim, code, tab_word]),
            [gx, gy, 1],
        );
        return Ok(());
    }
    // Round 136: 4-rows-per-wave Q5_K with flattened (row, block) slots
    // (requires even block count and out_dim % 4 == 0). The same scheme for
    // Q6_K regressed (head 2.7 -> 3.9ms, qkv +0.9ms) and was dropped.
    // INF_Q35_GEMV_R4=0 restores the one-row-per-wave Q5_K kernel; small
    // out_dim keeps the 1-row kernel (wave count drops 4x -> tail loss
    // outweighs the issue win).
    // INF_Q35_GEMV_R4: 0 off; 1 Q5_K r4 only; 2 Q5_K r4 + Q6_K r2 (default);
    // 3 Q6_K r2 only.
    let r4_mode = std::env::var("INF_Q35_GEMV_R4")
        .ok()
        .and_then(|v| v.trim().parse::<u8>().ok())
        .unwrap_or(2);
    let r4_base = r4_mode != 0
        && m.out_dim % 4 == 0
        && m.in_dim % 512 == 0
        && m.out_dim >= 4096;
    let r4_q5 = r4_base && r4_mode != 3;
    let r2_q6 = (r4_mode == 2 || r4_mode == 3)
        && m.out_dim % 2 == 0
        && m.in_dim % 512 == 0;
    let k = match m.ty {
        GgmlType::Q4_K if r4 => &kernels.gemv_q4k_r4,
        GgmlType::Q4_K => &kernels.gemv_q4k,
        GgmlType::Q5_K if r4_q5 => &kernels.gemv_q5k_r4,
        GgmlType::Q5_K => &kernels.gemv_q5k,
        GgmlType::Q6_K if r2_q6 => &kernels.gemv_q6k_r2,
        GgmlType::Q6_K => &kernels.gemv_q6k,
        GgmlType::Q8_0 => &kernels.gemv_q8k0,
        GgmlType::BF16 => &kernels.gemv_bf16,
        t => {
            return Err(format!(
                "gemv: unsupported quant type {} (supports Q4_K/Q5_K/Q6_K/Q8_0/BF16/IQ2_S/IQ3_XXS/IQ3_S)",
                t.name()
            ));
        }
    };
    if m.ty == GgmlType::Q8_0 && m.in_dim <= 256 {
        // Small Q8_0 (mHC up, in_dim=256): kernel runs 4 rows per wave with 8
        // lanes each; every lane owns one 32-value block.
        let gx = m.out_dim.div_ceil(4).max(1);
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim]),
            [gx, 1, 1],
        );
    } else if r4_q5 && m.ty == GgmlType::Q5_K {
        // 4 rows per wave32: one wave-group per 4 outputs.
        let total = (m.out_dim / 4).max(1);
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim]),
            [gx, gy, 1],
        );
    } else if r2_q6 && m.ty == GgmlType::Q6_K {
        // 2 rows per wave32: one wave-group per 2 outputs.
        let total = (m.out_dim / 2).max(1);
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim]),
            [gx, gy, 1],
        );
    } else if m.ty == GgmlType::Q4_K && r4 {
        // 8 waves x 4 rows per 256-thread workgroup -> 32 rows/WG.
        let total = m.out_dim.div_ceil(32).max(1);
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim]),
            [gx, gy, 1],
        );
    } else {
        let gx = m.out_dim.min(2048).max(1);
        let gy = m.out_dim.div_ceil(gx);
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim]),
            [gx, gy, 1],
        );
    }
    Ok(())
}

fn dispatch_gemm(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    m: &MatRef,
    m_tokens: u32,
    tab_word: u32,
) -> Result<(), String> {
    // Round 138 ablation: skip batched GEMMs (timing only).
    if m_tokens > 1 && std::env::var("INF_Q35_ABLATE_GEMM").is_ok() {
        return Ok(());
    }
    if let Some(code) = iq_ty_code(m.ty) {
        // Round 23: 16x64 tile + word-load IQ decode (INF_IQ_GEMM64=0 -> 16x32).
        let n64 = (code == 4 || code == 5)
            || std::env::var("INF_IQ_GEMM64").map(|v| v != "0").unwrap_or(true);
        let gx = m.out_dim.div_ceil(if n64 { 64 } else { 32 }).max(1);
        let gy = m_tokens.div_ceil(GEMM_TILE_M).max(1);
        let k = if n64 {
            match code {
                2 => &kernels.gemm_iq3x_n64,
                3 => &kernels.gemm_iq3s_n64,
                1 => &kernels.gemm_iq2s_n64,
                4 => &kernels.gemm_iq4xs_n64,
                5 => &kernels.gemm_iq4nl_n64,
                _ => &kernels.gemm_iq_n64,
            }
        } else {
            &kernels.gemm_iq
        };
        k.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim, m_tokens, code, tab_word]),
            [gx, gy, 1],
        );
        return Ok(());
    }
    // Round 136: int8-dot GEMM (16 tokens x 128 rows per 128-thread WG) for the
    // dense qwen35 prefill path: X is quantized to int8 per 32-value group in
    // LDS and packed weights are decoded on the fly to int8 words for
    // dotPacked4x8AccSatEXT. Numerics differ slightly from the f32 tile kernels
    // (int8 X quantization); INF_Q35_GEMM_FAST=0 restores the old f32 kernels.
    let i8_on = std::env::var("INF_Q35_GEMM_FAST").map(|v| v != "0").unwrap_or(true);
    // Debug/rollback selector: INF_Q35_GEMM_ONLY=q5k,q6k,q4k,q8 restricts the
    // int8 path to the listed quant types (default: all four).
    let only = std::env::var("INF_Q35_GEMM_ONLY").unwrap_or_default();
    let pick = |tag: &str| i8_on && (only.is_empty() || only.split(',').any(|x| x == tag));
    // Round 138: 2-rows-per-thread int8 GEMM (16 tokens x 256 rows per 128-thread
    // WG; thread computes rows r and r+128, sharing every xq4/xsx/xsum LDS load
    // across the two rows; per-row decode/dot/fma order is identical to the R=1
    // kernels, so results are bitwise identical). Default ON (round-138
    // benchmark: pp512 613.2 -> 549.0 ms, -10.5%; bitwise identical):
    // INF_Q35_GEMM2R=0 disables. R=2 needs
    // in_dim % 256 == 0 (any out_dim; out-of-range rows are clamped/skipped);
    // INF_Q35_GEMM2R_MIN_M (default 128) keeps the R=1 kernels for smaller m.
    let r2_on = i8_on
        && std::env::var("INF_Q35_GEMM2R").map(|v| v != "0").unwrap_or(true)
        && m_tokens
            >= std::env::var("INF_Q35_GEMM2R_MIN_M")
                .ok()
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(128);
    // Round 138 small-m int8 GEMMs for m_tokens < 16 (pp5/pp8): the R=1 16x128
    // tile with each token block guarded by (tokbase + t < m_tokens), so the
    // inactive token lanes are skipped (bitwise identical to R=1 on active
    // tokens). Default ON (pp5 42.2 -> 38.9 ms, -7.8%; bitwise identical):
    // INF_Q35_GEMM_SMALL=0 disables.
    let sm_on = i8_on
        && std::env::var("INF_Q35_GEMM_SMALL").map(|v| v != "0").unwrap_or(true)
        && m_tokens < 16;
    // Round 138 pp5 small-m variants (m_tokens < 16), selected by
    // INF_Q35_GEMM_SM_VARIANT (all produce bitwise-identical results to the
    // SM/R1 kernels; only the work decomposition changes):
    //   unset/"auto" (default): "v" token-split for m_tokens <= 8 (pp5 38.4 ->
    //          21.0 ms, pp8 40.7 -> 27.0 ms), "sm" for 9..15 (token-split
    //          duplicates the weight decode per token, so it loses above m=8;
    //          kept on the guarded R=1 tile there);
    //   "sm": guarded R=1 16-token x 128-row tile (round 138, pre-existing);
    //   "t":   token-split: 1 thread = (1 row, 1 token), 128-thread WG covers
    //          R = 128/m rows x m tokens (row_local = tid/m, tg = tid % m), so
    //          consecutive lanes hold the same row and broadcast its weight
    //          loads while total active threads = N*m (fills all CUs);
    //          grid gy = ceil(out_dim / (128/m));
    //   "r64"/"r32"/"r16": SM kernel with local_size_x = ROWS and
    //          row = gy*ROWS + tid (more, smaller WGs -> better CU spread);
    //          grid gy = ceil(out_dim / ROWS);
    //   "v":   token-split with 16B-aligned uvec4 loads for Q6_K/Q8_0 (the
    //          scalar-load quant types): Q8_0 grid like "t"; Q6_K maps rows by
    //          residue class (gx=4, row = gx + 4*slot) so the 2-byte row
    //          alignment is wave-uniform, gy = ceil(ceil(out/4)/(128/m)).
    //          Requires m.off % 16 == 0 (always true for GGUF 32B-aligned
    //          tensors); falls back to "t" kernels otherwise.
    let sm_var = std::env::var("INF_Q35_GEMM_SM_VARIANT").unwrap_or_default();
    // Default (auto): token-split "v" for m <= 8, guarded R=1 "sm" for 9..15.
    let variant: &str = match sm_var.as_str() {
        "" | "auto" => {
            if m_tokens <= 8 {
                "v"
            } else {
                "sm"
            }
        }
        x => x,
    };
    if m.in_dim % 256 == 0 && sm_on {
        let gx_tok = m_tokens.div_ceil(16).max(1);
        let (k, gx, gy): (Option<&Kernel>, u32, u32) = match variant {
            "t" => {
                let rows = (128u32 / m_tokens.max(1)).max(1);
                let k = match m.ty {
                    GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_sm_t_q5k),
                    GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_sm_t_q6k),
                    GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_sm_t_q4k),
                    GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_sm_t_q8k0),
                    _ => None,
                };
                (k, gx_tok, m.out_dim.div_ceil(rows).max(1))
            }
            "r64" => {
                let k = match m.ty {
                    GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_sm_r64_q5k),
                    GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_sm_r64_q6k),
                    GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_sm_r64_q4k),
                    GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_sm_r64_q8k0),
                    _ => None,
                };
                (k, gx_tok, m.out_dim.div_ceil(64).max(1))
            }
            "r32" => {
                let k = match m.ty {
                    GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_sm_r32_q5k),
                    GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_sm_r32_q6k),
                    GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_sm_r32_q4k),
                    GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_sm_r32_q8k0),
                    _ => None,
                };
                (k, gx_tok, m.out_dim.div_ceil(32).max(1))
            }
            "r16" => {
                let k = match m.ty {
                    GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_sm_r16_q5k),
                    GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_sm_r16_q6k),
                    GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_sm_r16_q4k),
                    GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_sm_r16_q8k0),
                    _ => None,
                };
                (k, gx_tok, m.out_dim.div_ceil(16).max(1))
            }
            "v" => {
                let rows = (128u32 / m_tokens.max(1)).max(1);
                let ok16 = m.off % 16 == 0;
                match m.ty {
                    GgmlType::Q6_K if pick("q6k") && ok16 => (
                        Some(&kernels.gemm_i8_sm_v_q6k),
                        4,
                        m.out_dim.div_ceil(4).div_ceil(rows).max(1),
                    ),
                    GgmlType::Q8_0 if pick("q8") && ok16 => (
                        Some(&kernels.gemm_i8_sm_v_q8k0),
                        gx_tok,
                        m.out_dim.div_ceil(rows).max(1),
                    ),
                    // Q5_K/Q4_K and non-16B-aligned tensors reuse the T-split
                    // kernels (same token-split decomposition, bitwise same).
                    GgmlType::Q5_K if pick("q5k") => (
                        Some(&kernels.gemm_i8_sm_t_q5k),
                        gx_tok,
                        m.out_dim.div_ceil(rows).max(1),
                    ),
                    GgmlType::Q6_K if pick("q6k") => (
                        Some(&kernels.gemm_i8_sm_t_q6k),
                        gx_tok,
                        m.out_dim.div_ceil(rows).max(1),
                    ),
                    GgmlType::Q4_K if pick("q4k") => (
                        Some(&kernels.gemm_i8_sm_t_q4k),
                        gx_tok,
                        m.out_dim.div_ceil(rows).max(1),
                    ),
                    GgmlType::Q8_0 if pick("q8") => (
                        Some(&kernels.gemm_i8_sm_t_q8k0),
                        gx_tok,
                        m.out_dim.div_ceil(rows).max(1),
                    ),
                    _ => (None, gx_tok, 1),
                }
            }
            _ => {
                let k = match m.ty {
                    GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_sm_q5k),
                    GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_sm_q6k),
                    GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_sm_q4k),
                    GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_sm_q8k0),
                    _ => None,
                };
                (k, gx_tok, m.out_dim.div_ceil(128).max(1))
            }
        };
        if let Some(k) = k {
            k.dispatch(
                vk,
                cmd,
                set,
                &push_u32s(&[m.off, m.in_dim, m.out_dim, m_tokens]),
                [gx, gy, 1],
            );
            return Ok(());
        }
    }
    if m.in_dim % 256 == 0 && r2_on {
        let k = match m.ty {
            GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_r2_q5k),
            GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_r2_q6k),
            GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_r2_q4k),
            GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_r2_q8k0),
            _ => None,
        };
        if let Some(k) = k {
            let gx = m_tokens.div_ceil(16).max(1);
            let gy = m.out_dim.div_ceil(256).max(1);
            k.dispatch(
                vk,
                cmd,
                set,
                &push_u32s(&[m.off, m.in_dim, m.out_dim, m_tokens]),
                [gx, gy, 1],
            );
            return Ok(());
        }
    }
    if m.in_dim % 256 == 0 && m.out_dim % 128 == 0 {
        let k = match m.ty {
            GgmlType::Q5_K if pick("q5k") => Some(&kernels.gemm_i8_q5k),
            GgmlType::Q6_K if pick("q6k") => Some(&kernels.gemm_i8_q6k),
            GgmlType::Q4_K if pick("q4k") => Some(&kernels.gemm_i8_q4k),
            GgmlType::Q8_0 if pick("q8") => Some(&kernels.gemm_i8_q8k0),
            _ => None,
        };
        if let Some(k) = k {
            let gx = m_tokens.div_ceil(16).max(1);
            let gy = m.out_dim.div_ceil(128).max(1);
            k.dispatch(
                vk,
                cmd,
                set,
                &push_u32s(&[m.off, m.in_dim, m.out_dim, m_tokens]),
                [gx, gy, 1],
            );
            return Ok(());
        }
    }
    // Round 13: 16x64 Q4_K tile (4 tokens x 2 rows/thread) halves W/dequant per
    // FMA; INF_GEMM64=0 falls back to the 16x32 kernel for A/B.
    let n64_on = std::env::var("INF_GEMM64").map(|v| v != "0").unwrap_or(true);
    let use_n64 = matches!(m.ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q8_0) && n64_on;
    let k = match m.ty {
        GgmlType::Q4_K if use_n64 => &kernels.gemm_q4k_n64,
        GgmlType::Q4_K => &kernels.gemm_q4k,
        GgmlType::Q5_K if use_n64 => &kernels.gemm_q5k_n64,
        GgmlType::Q5_K => &kernels.gemm_q5k,
        GgmlType::Q6_K => &kernels.gemm_q6k,
        GgmlType::Q8_0 if use_n64 => &kernels.gemm_q8k0_n64,
        GgmlType::Q8_0 => &kernels.gemm_q8k0,
        t => {
            return Err(format!(
                "gemm: unsupported quant type {} (supports Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S)",
                t.name()
            ));
        }
    };
    let tile_n = if use_n64 { 64 } else { GEMM_TILE_N };
    let gx = m.out_dim.div_ceil(tile_n).max(1);
    let gy = m_tokens.div_ceil(GEMM_TILE_M).max(1);
    k.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[m.off, m.in_dim, m.out_dim, m_tokens]),
        [gx, gy, 1],
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn dispatch_kv_store(
    vk: &Vulkan,
    kernels: &FwdKernels,
    kv: KvFormat,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    layer: u32,
    base_pos: u32,
    n_tokens: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_blocks: u32,
) {
    let k = match kv {
        KvFormat::F16 => &kernels.kv_store_f16,
        KvFormat::Q8 => &kernels.kv_store_q8,
        KvFormat::Q4 => &kernels.kv_store_q4,
    };
    k.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[layer, base_pos, n_tokens, n_kv_heads, head_dim, max_blocks]),
        [n_tokens * n_kv_heads, 1, 1],
    );
}

#[allow(clippy::too_many_arguments)]
fn dispatch_attn_prefill(
    vk: &Vulkan,
    kernels: &FwdKernels,
    kv: KvFormat,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    base_pos: u32,
    n_tokens: u32,
    layer: u32,
    max_blocks: u32,
) {
    let k = match kv {
        KvFormat::F16 => &kernels.attn_prefill_f16,
        KvFormat::Q8 => &kernels.attn_prefill_q8,
        KvFormat::Q4 => &kernels.attn_prefill_q4,
    };
    k.dispatch(
        vk,
        cmd,
        set,
        &push_u32s(&[n_heads, n_kv_heads, head_dim, base_pos, n_tokens, layer, max_blocks, 0]),
        [n_heads, n_tokens, 1],
    );
}

#[allow(clippy::too_many_arguments)]
fn dispatch_attn_decode(
    vk: &Vulkan,
    kernels: &FwdKernels,
    kv: KvFormat,
    cmd: vk::CommandBuffer,
    set_decode: vk::DescriptorSet,
    set_reduce: vk::DescriptorSet,
    n_heads: u32,
    n_kv_heads: u32,
    head_dim: u32,
    seq_len: u32,
    layer: u32,
    max_blocks: u32,
) {
    let n_splits = splits_for(seq_len);
    let k = match kv {
        KvFormat::F16 => &kernels.attn_decode_f16,
        KvFormat::Q8 => &kernels.attn_decode_q8,
        KvFormat::Q4 => &kernels.attn_decode_q4,
    };
    k.dispatch(
        vk,
        cmd,
        set_decode,
        &push_u32s(&[n_heads, n_kv_heads, head_dim, seq_len, n_splits, layer, max_blocks, 0]),
        [n_heads, n_splits, 1],
    );
    // When n_splits == 1 the split kernel normalizes and writes attn_out directly.
    if n_splits > 1 {
        // Same queue, compute->compute: the reduce reads the partials this dispatch wrote.
        barrier(vk, cmd);
        kernels.attn_reduce.dispatch(
            vk,
            cmd,
            set_reduce,
            &push_u32s(&[n_heads, head_dim, n_splits, 0]),
            [n_heads, 1, 1],
        );
    }
}

pub struct Engine<'a> {
    vk: &'a Vulkan,
    cfg: ModelConfig,
    kernels: FwdKernels,
    kv: KvFormat,
    yarn: RopeScale,
    max_ctx: u32,
    max_blocks: u32,
    chunk: u32,
    weights: Buffer,
    // activation / scratch buffers (capacity `chunk` rows)
    x: Buffer,
    xn: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    proj: Buffer,
    gate: Buffer,
    up: Buffer,
    gu: Buffer,
    down: Buffer,
    logits: Buffer,
    logits_host: Buffer,
    logits_host_ptr: *mut u8,
    /// Speculative verification: `[SPEC_MAX_DRAFTS][vocab]` f32 logits captured
    /// by `verify_drafts` (device + host mirror).
    logits_cap: Buffer,
    logits_cap_host: Buffer,
    logits_cap_host_ptr: *mut u8,
    partial: Buffer,
    kcache: Buffer,
    vcache: Buffer,
    block_table: Buffer,
    // descriptor sets
    set_rms_xn: vk::DescriptorSet,
    set_rms_q: vk::DescriptorSet,
    set_rms_k: vk::DescriptorSet,
    set_q: vk::DescriptorSet,
    set_k: vk::DescriptorSet,
    set_v: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    set_gate: vk::DescriptorSet,
    set_up: vk::DescriptorSet,
    set_down: vk::DescriptorSet,
    set_lm: vk::DescriptorSet,
    set_head_cap: vk::DescriptorSet,
    set_rope_q: vk::DescriptorSet,
    set_rope_k: vk::DescriptorSet,
    set_kv_k: vk::DescriptorSet,
    set_kv_v: vk::DescriptorSet,
    set_attn_prefill: vk::DescriptorSet,
    set_attn_decode: vk::DescriptorSet,
    set_attn_reduce: vk::DescriptorSet,
    set_deq: vk::DescriptorSet,
    set_silu: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_add_down: vk::DescriptorSet,
    // weights
    layers: Vec<LayerWeights>,
    tok_embd: MatRef,
    out_norm: NormRef,
    out_w: MatRef,
    /// Word offset of the IQ lookup tables appended after the GGUF tensor data
    /// in the weights buffer (see `inferdna2_gguf::iq_tables::table_words`).
    tab_word: u32,
    // state
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pub pos: u32,
}

impl<'a> Engine<'a> {
    pub fn new(vk: &'a Vulkan, g: &Gguf, opts: EngineOpts) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(g)?;
        if cfg.is_moe {
            return Err(format!(
                "model is MoE ({} experts, top-{}); MoE forward lands in M3 — use a dense qwen3 model for M1/M2",
                cfg.n_experts, cfg.n_experts_used
            ));
        }
        validate_dense(g, &cfg)?;
        let max_ctx = opts.max_ctx.max(1);
        let max_blocks = max_ctx.div_ceil(BLOCK_TOKENS);
        let chunk = opts.chunk.max(1);
        let kv = opts.kv;

        let h = cfg.hidden;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let ff = cfg.ffn;
        let hd = cfg.head_dim;
        if hd % 32 != 0 || hd > 256 {
            return Err(format!(
                "head_dim {hd} unsupported (attention kernels need multiple of 32, <= 256)"
            ));
        }
        if matches!(kv, KvFormat::Q8 | KvFormat::Q4) && hd % 64 != 0 {
            return Err(format!(
                "q8/q4 KV need head_dim multiple of 64 (row must be 4-byte aligned); got {hd} — use --kv f16"
            ));
        }
        let yarn = opts.yarn;
        if h % 256 != 0 || ff % 256 != 0 || qd % 256 != 0 || kvd % 256 != 0 {
            return Err(
                "M2 kernels require hidden, ffn, q_dim, kv_dim all divisible by 256".into(),
            );
        }
        if h > 2048 {
            return Err(format!("hidden {h} > 2048 not supported by rmsnorm kernel"));
        }

        // Resolve tensor refs and validate quant types.
        let mut layers = Vec::with_capacity(cfg.n_layers as usize);
        for layer in 0..cfg.n_layers {
            let n = DenseLayerNames::for_layer(layer);
            let lw = LayerWeights {
                attn_norm: norm(g, &n.attn_norm)?,
                attn_q: mat(g, &n.attn_q)?,
                attn_k: mat(g, &n.attn_k)?,
                attn_v: mat(g, &n.attn_v)?,
                attn_output: mat(g, &n.attn_output)?,
                q_norm: norm(g, &n.attn_q_norm)?,
                k_norm: norm(g, &n.attn_k_norm)?,
                ffn_norm: norm(g, &n.ffn_norm)?,
                ffn_gate: mat(g, &n.ffn_gate)?,
                ffn_up: mat(g, &n.ffn_up)?,
                ffn_down: mat(g, &n.ffn_down)?,
            };
            for (nm, m) in [
                ("attn_q", lw.attn_q),
                ("attn_k", lw.attn_k),
                ("attn_v", lw.attn_v),
                ("attn_output", lw.attn_output),
                ("ffn_gate", lw.ffn_gate),
                ("ffn_up", lw.ffn_up),
                ("ffn_down", lw.ffn_down),
            ] {
                if !matches!(
                    m.ty,
                    GgmlType::Q4_K
                        | GgmlType::Q5_K
                        | GgmlType::Q6_K
                        | GgmlType::Q8_0
                        | GgmlType::IQ2_S
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ4_NL
                ) {
                    return Err(format!(
                        "layer {layer} {nm}: quant type {} not supported yet (supports Q4_K/Q5_K/Q6_K/IQ2_S/IQ3_XXS/IQ3_S)",
                        m.ty.name()
                    ));
                }
                row_bytes(m.ty, m.in_dim)?;
            }
            layers.push(lw);
        }
        let tok_embd = mat(g, "token_embd.weight")?;
        if !matches!(
            tok_embd.ty,
            GgmlType::Q4_K
                | GgmlType::Q5_K
                | GgmlType::Q6_K
                | GgmlType::Q8_0
                | GgmlType::IQ2_S
                | GgmlType::IQ3_XXS
                | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ4_NL
        ) {
            return Err(format!(
                "token_embd.weight: quant type {} not supported yet",
                tok_embd.ty.name()
            ));
        }
        if tok_embd.in_dim != h || tok_embd.out_dim != cfg.vocab {
            return Err("token_embd.weight shape mismatch".into());
        }
        row_bytes(tok_embd.ty, tok_embd.in_dim)?;
        let out_norm = norm(g, "output_norm.weight")?;
        let out_w = if cfg.tie_embeddings {
            tok_embd
        } else {
            let m = mat(g, "output.weight")?;
            if !matches!(
                m.ty,
                GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q8_0
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
                        | GgmlType::IQ4_NL
            ) {
                return Err(format!(
                    "output.weight: quant type {} not supported yet",
                    m.ty.name()
                ));
            }
            m
        };

        // ---- weights upload (whole tensor data section; M2: < 4 GiB models) ----
        // Round 22: append the IQ2_S/IQ3_S/IQ3_XXS lookup tables after the tensor
        // data so the new GEMV/GEMM/dequant kernels can read them from the same
        // read-only buffer; `tab_word` is passed in push constants.
        let data = g.tensor_data_section();
        let pad = (4 - (data.len() & 3)) & 3;
        let tab_bytes = inferdna2_gguf::iq_tables::table_words();
        let tab_off = data.len() + pad;
        let combined_len = tab_off + tab_bytes.len() * 4;
        if combined_len as u64 > u32::MAX as u64 {
            return Err(format!(
                "weights data section is {} bytes; M2 kernels use 32-bit offsets (M3 segments weights)",
                data.len()
            ));
        }
        let tab_word = (tab_off / 4) as u32;
        let mut combined = Vec::with_capacity(combined_len);
        combined.extend_from_slice(data);
        combined.extend(std::iter::repeat(0u8).take(pad));
        for w in &tab_bytes {
            combined.extend_from_slice(&w.to_le_bytes());
        }
        let weights = alloc_bytes(vk, combined.len() as u64)?;
        upload_bytes(vk, &weights, &combined)?;
        eprintln!(
            "[inferdna2] uploaded {:.1} MiB of weights ({} tensors)",
            data.len() as f64 / 1048576.0,
            g.tensors.len()
        );

        // ---- KV cache ----
        let row_bytes = kv.row_bytes(hd);
        let rows_per_layer = max_blocks as u64 * cfg.n_kv_heads as u64 * BLOCK_TOKENS as u64;
        let total_rows = rows_per_layer * cfg.n_layers as u64;
        let kv_bytes = total_rows * row_bytes as u64;
        if total_rows > u32::MAX as u64 || kv_bytes > u32::MAX as u64 {
            return Err(format!(
                "KV cache too large for 32-bit kernel indexing: {:.1} MiB per K/V ({}); use --kv q8 or lower --ctx",
                kv_bytes as f64 / 1048576.0,
                kv.name()
            ));
        }
        let kcache = alloc_bytes(vk, kv_bytes)?;
        let vcache = alloc_bytes(vk, kv_bytes)?;
        let bt_data: Vec<u8> = (0..max_blocks).flat_map(|i| i.to_le_bytes()).collect();
        let block_table = alloc_bytes(vk, max_blocks as u64 * 4)?;
        upload_bytes(vk, &block_table, &bt_data)?;

        // ---- activation buffers ----
        let cap = chunk as u64;
        let c = cap as u64;
        let kernels = FwdKernels::new(vk)?;
        let x = alloc_f32(vk, c * h as u64, false)?;
        let xn = alloc_f32(vk, c * h as u64, false)?;
        let q_buf = alloc_f32(vk, c * qd as u64, false)?;
        let k_buf = alloc_f32(vk, c * kvd as u64, false)?;
        let v_buf = alloc_f32(vk, c * kvd as u64, false)?;
        let attn_out = alloc_f32(vk, c * qd as u64, false)?;
        let proj = alloc_f32(vk, c * h as u64, false)?;
        let gate = alloc_f32(vk, c * ff as u64, false)?;
        let up = alloc_f32(vk, c * ff as u64, false)?;
        let gu = alloc_f32(vk, c * ff as u64, false)?;
        let down = alloc_f32(vk, c * h as u64, false)?;
        let logits = alloc_f32(vk, cfg.vocab as u64, false)?;
        let logits_host = alloc_f32(vk, cfg.vocab as u64, true)?;
        let logits_host_ptr = unsafe { vk.map_raw(&logits_host) };
        let cap_elems = SPEC_MAX_DRAFTS as u64 * cfg.vocab as u64;
        let logits_cap = alloc_f32(vk, cap_elems, false)?;
        let logits_cap_host = alloc_f32(vk, cap_elems, true)?;
        let logits_cap_host_ptr = unsafe { vk.map_raw(&logits_cap_host) };
        let partial = alloc_f32(
            vk,
            MAX_SPLITS as u64 * cfg.n_heads as u64 * (hd as u64 + 2),
            false,
        )?;

        // ---- descriptor sets ----
        let set_rms_xn = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&weights, 0), (&xn, 0)]);
        let set_rms_q = mk_set(vk, &kernels.rmsnorm, &[(&q_buf, 0), (&weights, 0), (&q_buf, 0)]);
        let set_rms_k = mk_set(vk, &kernels.rmsnorm, &[(&k_buf, 0), (&weights, 0), (&k_buf, 0)]);
        // gemv and gemm share the same (weights, X, out) binding wiring.
        let set_q = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&q_buf, 0)]);
        let set_k = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&k_buf, 0)]);
        let set_v = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&v_buf, 0)]);
        let set_o = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&attn_out, 0), (&proj, 0)]);
        let set_gate = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&gate, 0)]);
        let set_up = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&up, 0)]);
        let set_down = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&gu, 0), (&down, 0)]);
        let set_lm = mk_set(vk, &kernels.gemv_q4k, &[(&weights, 0), (&xn, 0), (&logits, 0)]);
        // Batched head for speculative verification: X = xn[0..m][h], O = logits_cap[m][vocab].
        let set_head_cap = mk_set(
            vk,
            &kernels.gemm_q4k,
            &[(&weights, 0), (&xn, 0), (&logits_cap, 0)],
        );
        let set_rope_q = mk_set(vk, &kernels.rope, &[(&q_buf, 0)]);
        let set_rope_k = mk_set(vk, &kernels.rope, &[(&k_buf, 0)]);
        let set_kv_k = mk_set(
            vk,
            &kernels.kv_store_f16,
            &[(&k_buf, 0), (&kcache, 0), (&block_table, 0)],
        );
        let set_kv_v = mk_set(
            vk,
            &kernels.kv_store_f16,
            &[(&v_buf, 0), (&vcache, 0), (&block_table, 0)],
        );
        let set_attn_prefill = mk_set(
            vk,
            &kernels.attn_prefill_f16,
            &[(&q_buf, 0), (&kcache, 0), (&vcache, 0), (&block_table, 0), (&attn_out, 0)],
        );
        let set_attn_decode = mk_set(
            vk,
            &kernels.attn_decode_f16,
            &[
                (&q_buf, 0),
                (&kcache, 0),
                (&vcache, 0),
                (&block_table, 0),
                (&partial, 0),
                (&attn_out, 0),
            ],
        );
        let set_attn_reduce = mk_set(vk, &kernels.attn_reduce, &[(&partial, 0), (&attn_out, 0)]);
        let set_deq = mk_set(vk, &kernels.deq_q4k, &[(&weights, 0), (&x, 0)]);
        let set_silu = mk_set(vk, &kernels.silu_mul, &[(&gate, 0), (&up, 0), (&gu, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x, 0), (&proj, 0)]);
        let set_add_down = mk_set(vk, &kernels.add, &[(&x, 0), (&down, 0)]);

        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();

        Ok(Self {
            vk,
            cfg,
            kernels,
            kv,
            yarn,
            max_ctx,
            max_blocks,
            chunk,
            weights,
            x,
            xn,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            proj,
            gate,
            up,
            gu,
            down,
            logits,
            logits_host,
            logits_host_ptr,
            logits_cap,
            logits_cap_host,
            logits_cap_host_ptr,
            partial,
            kcache,
            vcache,
            block_table,
            set_rms_xn,
            set_rms_q,
            set_rms_k,
            set_q,
            set_k,
            set_v,
            set_o,
            set_gate,
            set_up,
            set_down,
            set_lm,
            set_head_cap,
            set_rope_q,
            set_rope_k,
            set_kv_k,
            set_kv_v,
            set_attn_prefill,
            set_attn_decode,
            set_attn_reduce,
            set_deq,
            set_silu,
            set_add_proj,
            set_add_down,
            layers,
            tok_embd,
            out_norm,
            out_w,
            tab_word,
            cmd_pool,
            cmd,
            fence,
            pos: 0,
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn kv_format(&self) -> KvFormat {
        self.kv
    }
    pub fn chunk_size(&self) -> u32 {
        self.chunk
    }
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }

    pub fn reset(&mut self) {
        self.pos = 0;
    }
    /// Current KV sequence position (tokens already in the KV cache).
    pub fn pos(&self) -> u32 {
        self.pos
    }
    /// Move the sequence position (for resuming prefill from a cached prefix; the
    /// KV contents up to `pos` must already be valid).
    pub fn set_pos(&mut self, pos: u32) {
        self.pos = pos;
    }

    /// Read the fp32 logits written by the last `want_logits` step (persistent
    /// HOST_CACHED mapping; fence wait makes device writes visible).
    pub fn logits(&self) -> Vec<f32> {
        let n = self.cfg.vocab as usize;
        let mut v = vec![0f32; n];
        unsafe {
            let p = self.logits_host_ptr as *const f32;
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
        }
        v
    }

    fn dispatch_deq_row(
        &self,
        cmd: vk::CommandBuffer,
        ty: GgmlType,
        w_off: u32,
        out_off: u32,
        n: u32,
    ) -> Result<(), String> {
        let push = match ty {
            GgmlType::Q4_K => {
                self.kernels.deq_q4k.dispatch(
                    self.vk,
                    cmd,
                    self.set_deq,
                    &push_u32s(&[w_off, out_off, n]),
                    [n / 256, 1, 1],
                );
                return Ok(());
            }
            GgmlType::Q6_K => {
                self.kernels.deq_q6k.dispatch(
                    self.vk,
                    cmd,
                    self.set_deq,
                    &push_u32s(&[w_off, out_off, n]),
                    [n / 256, 1, 1],
                );
                return Ok(());
            }
            GgmlType::Q5_K => push_u32s(&[w_off, out_off, n, self.tab_word]),
            t if iq_ty_code(t).is_some() => push_u32s(&[
                w_off,
                out_off,
                n,
                iq_ty_code(t).unwrap(),
                self.tab_word,
            ]),
            t => return Err(format!("dequant row: unsupported quant type {}", t.name())),
        };
        let k = match ty {
            GgmlType::Q5_K => &self.kernels.deq_q5k,
            _ => &self.kernels.deq_iq,
        };
        k.dispatch(self.vk, cmd, self.set_deq, &push, [n / 256, 1, 1]);
        Ok(())
    }

    fn embed_prefill(&self, cmd: vk::CommandBuffer, tokens: &[u32]) -> Result<(), String> {
        let h = self.cfg.hidden;
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        for (t, &token) in tokens.iter().enumerate() {
            if token >= self.cfg.vocab {
                return Err(format!("token id {token} >= vocab {}", self.cfg.vocab));
            }
            self.dispatch_deq_row(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + token * rb,
                t as u32 * h,
                h,
            )?;
        }
        barrier(self.vk, cmd);
        Ok(())
    }

    /// Final norm (last token of the chunk) + lm_head + logits copy to host buffer.
    fn head(&self, cmd: vk::CommandBuffer, last_tok: u32) -> Result<(), String> {
        let cfg = &self.cfg;
        dispatch_rmsnorm(
            self.vk,
            &self.kernels.rmsnorm,
            cmd,
            self.set_rms_xn,
            cfg.hidden,
            1,
            cfg.hidden,
            last_tok * cfg.hidden,
            self.out_norm.off_f32,
            0,
            cfg.rms_eps,
        );
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_lm, &self.out_w, self.tab_word)?;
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
                &[mb],
                &[],
                &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.logits.buffer,
                self.logits_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: cfg.vocab as u64 * 4,
                }],
            );
        }
        Ok(())
    }

    fn finish_and_wait(&mut self, cmd: vk::CommandBuffer) {
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
    }

    /// Batched prefill of `tokens` starting at `self.pos`; if `want_logits`, the last
    /// token's logits are available via `logits()` afterwards.
    fn prefill_chunk(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        capture_logits: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg.clone();
        let m = tokens.len() as u32;
        if m == 0 {
            return Err("empty prefill chunk".into());
        }
        if m > self.chunk {
            return Err(format!("chunk of {m} exceeds activation capacity {}", self.chunk));
        }
        let base_pos = self.pos;
        if base_pos + m > self.max_ctx {
            return Err(format!(
                "context limit {} exceeded (pos {} + {} tokens); raise --ctx",
                self.max_ctx, base_pos, m
            ));
        }
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let h = cfg.hidden;
        let ff = cfg.ffn;
        let hd = cfg.head_dim;
        let theta = cfg.rope_theta;
        let eps = cfg.rms_eps;
        let mb = self.max_blocks;

        self.embed_prefill(cmd, tokens)?;

        for layer in 0..cfg.n_layers {
            let lw = self.layers[layer as usize];
            // attention norm: x[m][h] -> xn
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                h, m, h, 0, lw.attn_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_q, &lw.attn_q, m, self.tab_word)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_k, &lw.attn_k, m, self.tab_word)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_v, &lw.attn_v, m, self.tab_word)?;
            barrier(self.vk, cmd);
            // per-head QK-norm: q [m][nh][hd], k [m][nkv][hd]
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_q,
                hd, m * cfg.n_heads, hd, 0, lw.q_norm.off_f32, 0, eps,
            );
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_k,
                hd, m * cfg.n_kv_heads, hd, 0, lw.k_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_rope(
                self.vk, &self.kernels.rope, cmd, self.set_rope_q,
                cfg.n_heads, hd, base_pos, theta, m, self.yarn,
            );
            dispatch_rope(
                self.vk, &self.kernels.rope, cmd, self.set_rope_k,
                cfg.n_kv_heads, hd, base_pos, theta, m, self.yarn,
            );
            barrier(self.vk, cmd);
            dispatch_kv_store(
                self.vk, &self.kernels, self.kv, cmd, self.set_kv_k,
                layer, base_pos, m, cfg.n_kv_heads, hd, mb,
            );
            dispatch_kv_store(
                self.vk, &self.kernels, self.kv, cmd, self.set_kv_v,
                layer, base_pos, m, cfg.n_kv_heads, hd, mb,
            );
            barrier(self.vk, cmd);
            dispatch_attn_prefill(
                self.vk, &self.kernels, self.kv, cmd, self.set_attn_prefill,
                cfg.n_heads, cfg.n_kv_heads, hd, base_pos, m, layer, mb,
            );
            barrier(self.vk, cmd);
            // o projection [m][q_dim] -> proj [m][h], residual
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_o, &lw.attn_output, m, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, m * h);
            barrier(self.vk, cmd);
            // FFN
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                h, m, h, 0, lw.ffn_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_gate, &lw.ffn_gate, m, self.tab_word)?;
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_up, &lw.ffn_up, m, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_silu, m * ff);
            barrier(self.vk, cmd);
            dispatch_gemm(self.vk, &self.kernels, cmd, self.set_down, &lw.ffn_down, m, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_down, m * h);
            barrier(self.vk, cmd);
        }
        if capture_logits {
            dispatch_rmsnorm(
                self.vk,
                &self.kernels.rmsnorm,
                cmd,
                self.set_rms_xn,
                h,
                m,
                h,
                0,
                self.out_norm.off_f32,
                0,
                eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(
                self.vk,
                &self.kernels,
                cmd,
                self.set_head_cap,
                &self.out_w,
                m,
                self.tab_word,
            )?;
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
                    &[mb],
                    &[],
                    &[],
                );
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.logits_cap.buffer,
                    self.logits_cap_host.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: m as u64 * cfg.vocab as u64 * 4,
                    }],
                );
            }
        } else if want_logits {
            self.head(cmd, m - 1)?;
        }
        self.finish_and_wait(cmd);
        self.pos += m;
        Ok(())
    }

    /// Single-token decode step using GEMV + split-K attention.
    fn decode_step(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        let cfg = self.cfg.clone();
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        if token >= cfg.vocab {
            return Err(format!("token id {token} >= vocab {}", cfg.vocab));
        }
        let pos = self.pos;
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        let h = cfg.hidden;
        let ff = cfg.ffn;
        let hd = cfg.head_dim;
        let theta = cfg.rope_theta;
        let eps = cfg.rms_eps;
        let mb = self.max_blocks;

        // embedding row -> x[0..h]
        {
            let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
            self.dispatch_deq_row(cmd, self.tok_embd.ty, self.tok_embd.off + token * rb, 0, h)?;
            barrier(self.vk, cmd);
        }

        for layer in 0..cfg.n_layers {
            let lw = self.layers[layer as usize];
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                h, 1, h, 0, lw.attn_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_q, &lw.attn_q, self.tab_word)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_k, &lw.attn_k, self.tab_word)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_v, &lw.attn_v, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_q,
                hd, cfg.n_heads, hd, 0, lw.q_norm.off_f32, 0, eps,
            );
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_k,
                hd, cfg.n_kv_heads, hd, 0, lw.k_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_rope(
                self.vk, &self.kernels.rope, cmd, self.set_rope_q,
                cfg.n_heads, hd, pos, theta, 1, self.yarn,
            );
            dispatch_rope(
                self.vk, &self.kernels.rope, cmd, self.set_rope_k,
                cfg.n_kv_heads, hd, pos, theta, 1, self.yarn,
            );
            barrier(self.vk, cmd);
            dispatch_kv_store(
                self.vk, &self.kernels, self.kv, cmd, self.set_kv_k,
                layer, pos, 1, cfg.n_kv_heads, hd, mb,
            );
            dispatch_kv_store(
                self.vk, &self.kernels, self.kv, cmd, self.set_kv_v,
                layer, pos, 1, cfg.n_kv_heads, hd, mb,
            );
            barrier(self.vk, cmd);
            dispatch_attn_decode(
                self.vk, &self.kernels, self.kv, cmd, self.set_attn_decode, self.set_attn_reduce,
                cfg.n_heads, cfg.n_kv_heads, hd, pos + 1, layer, mb,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_o, &lw.attn_output, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, h);
            barrier(self.vk, cmd);
            dispatch_rmsnorm(
                self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
                h, 1, h, 0, lw.ffn_norm.off_f32, 0, eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_gate, &lw.ffn_gate, self.tab_word)?;
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_up, &lw.ffn_up, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_silu, ff);
            barrier(self.vk, cmd);
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_down, &lw.ffn_down, self.tab_word)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_down, h);
            barrier(self.vk, cmd);
        }
        if want_logits {
            self.head(cmd, 0)?;
        }
        self.finish_and_wait(cmd);
        self.pos += 1;
        Ok(())
    }

    /// Process the prompt: chunked batched prefill; logits for the last token are
    /// available via `logits()` afterwards.
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if self.pos as usize + prompt.len() > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens) + pos {} exceeds context limit {}; raise --ctx",
                prompt.len(),
                self.pos,
                self.max_ctx
            ));
        }
        let chunk = self.chunk as usize;
        let mut off = 0usize;
        while off < prompt.len() {
            let end = (off + chunk).min(prompt.len());
            let last = end == prompt.len();
            self.prefill_chunk(&prompt[off..end], last, false)?;
            off = end;
        }
        Ok(())
    }

    /// Run one generated token through the decode path; logits available afterwards.
    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        self.decode_step(token, true)
    }

    /// Speculative verification: feed `drafts` as one batch and return the target
    /// logits after each drafted token (`[drafts.len()][vocab]`). The caller must
    /// roll back the KV position (`set_pos`) past any rejected suffix.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > SPEC_MAX_DRAFTS {
            return Err(format!(
                "verify_drafts: {} drafts exceeds SPEC_MAX_DRAFTS {}",
                drafts.len(),
                SPEC_MAX_DRAFTS
            ));
        }
        self.prefill_chunk(drafts, false, true)?;
        let n = self.cfg.vocab as usize;
        let mut out = Vec::with_capacity(drafts.len());
        unsafe {
            let p = self.logits_cap_host_ptr as *const f32;
            for i in 0..drafts.len() {
                let mut row = vec![0f32; n];
                std::ptr::copy_nonoverlapping(p.add(i * n), row.as_mut_ptr(), n);
                out.push(row);
            }
        }
        Ok(out)
    }
}

impl Drop for Engine<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            self.vk.unmap(&self.logits_host);
            self.vk.unmap(&self.logits_cap_host);
            let _ = self.vk.device.destroy_fence(self.fence, None);
            let _ = self.vk.device.destroy_command_pool(self.cmd_pool, None);
        }
        for b in [
            self.weights,
            self.x,
            self.xn,
            self.q_buf,
            self.k_buf,
            self.v_buf,
            self.attn_out,
            self.proj,
            self.gate,
            self.up,
            self.gu,
            self.down,
            self.logits,
            self.logits_host,
            self.logits_cap,
            self.logits_cap_host,
            self.partial,
            self.kcache,
            self.vcache,
            self.block_table,
        ] {
            self.vk.destroy_buffer(b);
        }
    }
}

/// Index of the maximum logit (greedy sampling).
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best = i;
        }
    }
    best as u32
}
