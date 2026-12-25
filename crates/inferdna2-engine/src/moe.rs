//! M3 MoE engine (Qwen3-30B-A3B class): resident attention/router/embed/lm_head in
//! VRAM, expert weights streamed on demand from the host mmap into a VRAM slot cache.
//!
//! Per token: embed Ã¢â€ â€™ for each layer: [RMSNorm, QKV GEMV, QK-norm, RoPE, paged KV
//! append, split-K decode attention, O-proj + residual, FFN norm, router F32 GEMV] Ã¢â€ â€™
//! host readback of 128 router logits Ã¢â€ â€™ top-8 softmax/normalize Ã¢â€ â€™ LRU slot resolve Ã¢â€ â€™
//! stage misses from mmap into host staging Ã¢â€ â€™ copy to slots + barrier Ã¢â€ â€™ 8Ãƒâ€” fused
//! gate+up+SiLU and fused down+weighted-accumulate Ã¢â€ â€™ residual add. Final layer adds
//! output norm + lm_head.
//!
//! Uploads and FFN run in the same command buffer on the compute queue (copies +
//! TRANSFERÃ¢â€ â€™COMPUTE barrier), so there is no cross-queue sync in the first cut; the
//! dedicated transfer queue + timeline overlap and prefetching come in M3.5/M4.

use ash::vk;
use inferdna2_gguf::{Gguf, GgmlType};
use inferdna2_model::ModelConfig;
use inferdna2_vulkan::{Buffer, Vulkan, push_u32s};
use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufWriter, Write as _};
use std::time::Instant;

// Host arena: VirtualAlloc'd, page-aligned RAM imported via VK_EXT_external_memory_host
// (M0: 6.93 GB/s DMA, no CPU copy per token). Creating 16.35 GiB of HOST_VISIBLE
// Vulkan buffers instead shrank the device-local budget from 7.21 to 4.68 GiB here.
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

use super::{
    BLOCK_TOKENS, KvFormat, MAX_SPLITS, MatRef, NormRef, alloc_bytes, alloc_f32, barrier,
    dispatch_add, dispatch_attn_decode, dispatch_gemm, dispatch_gemv, dispatch_rmsnorm,
    dispatch_silu, mk_set, row_bytes, upload_bytes,
};

/// Minimum prompt size that uses the grouped/chunked MoE prefill path; shorter
/// prompts use the token-by-token decode engine (grouped GEMM tiles would mostly
/// compute padding for a handful of tokens).
const MOE_GROUP_MIN: usize = 24;
/// Max command buffers per queue for the transfer-overlap pipeline (2 hit events +
/// up to one batch per expert; grouped prefill has at most n_experts groups).
const OV_MAX_CMDS: usize = 160;

#[derive(Clone, Debug)]
pub struct MoeOpts {
    pub max_ctx: u32,
    pub kv: KvFormat,
    /// VRAM budget for the expert slot cache (MiB). Effective slots = budget / slot_bytes.
    pub expert_cache_mib: u32,
    /// YaRN RoPE scaling (default: off = plain RoPE).
    pub yarn: super::RopeScale,
    /// Prefill chunk size in tokens for the grouped MoE prefill path (0 = token-by-token).
    pub chunk: u32,
    /// CPU-share worker threads for missed experts during decode (0 = off).
    pub cpu_share: u32,
}

impl Default for MoeOpts {
    fn default() -> Self {
        Self {
            max_ctx: 16384,
            kv: KvFormat::Q8,
            expert_cache_mib: 5632,
            yarn: super::RopeScale::default(),
            chunk: 128,
            cpu_share: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MoeStats {
    pub steps: u64,
    pub hits: u64,
    pub misses: u64,
    pub bytes_uploaded: u64,
    pub total_ms: f64,
    /// Time spent blocked in submit+fence waits (GPU execution).
    pub gpu_ms: f64,
    /// Remaining host-side time (routing, slot bookkeeping, submit overhead).
    pub host_ms: f64,
    /// Time spent in the host-side expert staging memcpy (unused since the imported arena).
    pub stage_ms: f64,
    /// Missed experts computed on CPU instead of uploaded (round 25).
    pub cpu_experts: u64,
    /// Wall time spent in CPU expert compute (overlaps GPU; not additive).
    pub cpu_ms: f64,
}

impl MoeStats {
    pub fn hit_rate(&self) -> f64 {
        let tot = self.hits + self.misses;
        if tot == 0 {
            0.0
        } else {
            self.hits as f64 / tot as f64
        }
    }
    pub fn summary(&self) -> String {
        let avg = if self.steps > 0 {
            self.total_ms / self.steps as f64
        } else {
            0.0
        };
        let sp = self.steps.max(1) as f64;
        let cpu = if self.cpu_experts > 0 {
            format!(
                ", cpu {} experts ({:.1} ms)",
                self.cpu_experts,
                self.cpu_ms
            )
        } else {
            String::new()
        };
        format!(
            "hit {:.1}% ({}/{}), uploaded {:.1} MB (avg {:.1} MB/tok), {:.1} ms/tok (gpu {:.1} + host {:.1}){} over {} tok",
            self.hit_rate() * 100.0,
            self.hits,
            self.hits + self.misses,
            self.bytes_uploaded as f64 / 1048576.0,
            self.bytes_uploaded as f64 / 1048576.0 / sp,
            avg,
            self.gpu_ms / sp,
            self.host_ms / sp,
            cpu,
            self.steps
        )
    }
}

#[derive(Clone, Copy)]
struct ExpertLoc {
    ty: GgmlType,
    in_dim: u32,
    out_dim: u32,
    /// Bytes per expert (out_dim * row_bytes).
    expert_bytes: u64,
    /// Index into the preloaded host arena buffers (direct DMA source).
    arena_idx: usize,
}

#[derive(Clone, Copy)]
struct RouterRef {
    /// f32 element offset of the router matrix within the resident buffer.
    w_off_f32: u32,
    in_dim: u32,
    out_dim: u32,
}

#[derive(Clone, Copy)]
struct SharedExpert {
    gate: MatRef,
    up: MatRef,
    down: MatRef,
    ff: u32,
}

#[derive(Clone, Copy)]
struct MoeLayer {
    attn_norm: NormRef,
    q: MatRef,
    k: MatRef,
    v: MatRef,
    o: MatRef,
    /// Qwen3 per-head q/k RMSNorm weights (absent in ERNIE-4.5).
    q_norm: Option<NormRef>,
    k_norm: Option<NormRef>,
    ffn_norm: NormRef,
    /// False for leading dense layers (ERNIE layer 0): dense FFN below.
    is_moe: bool,
    router: RouterRef,
    gate: ExpertLoc,
    up: ExpertLoc,
    down: ExpertLoc,
    dense_gate: Option<MatRef>,
    dense_up: Option<MatRef>,
    dense_down: Option<MatRef>,
    /// Always-on shared expert FFN (ERNIE-4.5 MoE layers).
    shexp: Option<SharedExpert>,
}

/// One direct DMA copy from a preloaded host arena buffer into a VRAM expert slot.
#[derive(Clone, Copy)]
struct StageCopy {
    arena: usize,
    dst_buf: usize,
    src_off: u64,
    dst_off: u64,
    size: u64,
}

fn align4(x: u64) -> u64 {
    (x + 3) & !3
}



fn mat_in(g: &Gguf, offs: &HashMap<String, u32>, name: &str) -> Result<MatRef, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.dims.len() != 2 {
        return Err(format!("tensor '{name}': expected 2 dims, got {:?}", t.dims));
    }
    let off = *offs.get(name).ok_or_else(|| format!("'{name}' not in resident set"))?;
    Ok(MatRef {
        off,
        ty: t.ty,
        in_dim: t.dims[0] as u32,
        out_dim: t.dims[1] as u32,
    })
}

fn norm_in(g: &Gguf, offs: &HashMap<String, u32>, name: &str) -> Result<NormRef, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 || t.dims.len() != 1 {
        return Err(format!("'{name}': expected 1-D F32 norm, got {:?} {}", t.dims, t.ty.name()));
    }
    let off = *offs.get(name).ok_or_else(|| format!("'{name}' not in resident set"))?;
    if off % 4 != 0 {
        return Err(format!("'{name}': resident offset {off} not 4-aligned"));
    }
    Ok(NormRef { off_f32: off / 4 })
}

fn expert_loc(g: &Gguf, name: &str, n_experts: u32) -> Result<ExpertLoc, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.dims.len() != 3 {
        return Err(format!("tensor '{name}': expected 3 dims, got {:?}", t.dims));
    }
    let in_dim = t.dims[0] as u32;
    let out_dim = t.dims[1] as u32;
    let ne = t.dims[2] as u32;
    if ne != n_experts {
        return Err(format!("'{name}': tensor has {ne} experts, config says {n_experts}"));
    }
    let rb = row_bytes(t.ty, in_dim)?;
    let expert_bytes = out_dim as u64 * rb as u64;
    if t.byte_size != expert_bytes * ne as u64 {
        return Err(format!(
            "'{name}': byte size {} != {} experts x {} bytes",
            t.byte_size, ne, expert_bytes
        ));
    }
    Ok(ExpertLoc {
        ty: t.ty,
        in_dim,
        out_dim,
        expert_bytes,
        arena_idx: 0,
    })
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


/// ERNIE-4.5 MoE routing: softmax over all experts, add `exp_probs_b.bias` to
/// the probabilities for top-k *selection* only, then normalize the unbiased
/// top-k probabilities (norm_topk_prob=true; llama.cpp router_bias_on_logits
/// false path in build_moe_ffn).
fn topk_softmax_bias(
    logits: &[f32],
    bias: &[f32],
    k: usize,
) -> Result<(Vec<u32>, Vec<f32>), String> {
    if k == 0 || k > logits.len() || bias.len() != logits.len() {
        return Err(format!(
            "topk_softmax_bias: bad k={k} / bias len {} for {} logits",
            bias.len(),
            logits.len()
        ));
    }
    let mut max = f32::NEG_INFINITY;
    for &v in logits {
        if v > max {
            max = v;
        }
    }
    let exps: Vec<f32> = logits.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = exps.iter().sum();
    if !(sum > 0.0) || !sum.is_finite() {
        return Err(format!("topk_softmax_bias: bad softmax sum (max={max} first={:?})", &logits[..4.min(logits.len())]));
    }
    let probs: Vec<f32> = exps.iter().map(|&e| e / sum).collect();
    let mut sel: Vec<(u32, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i as u32, p + bias[i]))
        .collect();
    sel.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    let top = &sel[..k];
    let mut ws: Vec<f32> = top.iter().map(|&(i, _)| probs[i as usize]).collect();
    let wsum: f32 = ws.iter().sum();
    if !(wsum > 0.0) || !wsum.is_finite() {
        return Err("topk_softmax_bias: zero top-k probability mass".into());
    }
    for w in &mut ws {
        *w /= wsum;
    }
    Ok((top.iter().map(|&(i, _)| i).collect(), ws))
}

fn copy_to_host(vk: &Vulkan, cmd: vk::CommandBuffer, src: &Buffer, dst: &Buffer, bytes: u64) {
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
            &[mb],
            &[],
            &[],
        );
        vk.device.cmd_copy_buffer(
            cmd,
            src.buffer,
            dst.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: bytes,
            }],
        );
    }
}

fn read_host_f32(ptr: *const u8, n: usize) -> Vec<f32> {
    let mut v = vec![0f32; n];
    unsafe {
        std::ptr::copy_nonoverlapping(ptr as *const f32, v.as_mut_ptr(), n);
    }
    v
}

pub struct MoeEngine<'a> {
    vk: &'a Vulkan,
    cfg: ModelConfig,
    kernels: super::FwdKernels,
    kv: KvFormat,
    yarn: super::RopeScale,
    max_ctx: u32,
    max_blocks: u32,
    chunk: u32,
    // slot geometry: partitioned per layer, spread across <=1.75 GiB buffers because
    // maxMemoryAllocationSize on this device is 2 GiB.
    slot_gate_off: u32,
    slot_up_off: u32,
    slot_down_off: u32,
    slot_bytes: u32,
    slots_per_layer: u32,
    layers_per_buf: u32,
    // preloaded host arena (expert tensors imported from VirtualAlloc RAM, direct DMA source)
    arena_bufs: Vec<Buffer>,
    arena_ptrs: Vec<*mut u8>,
    // buffers
    res: Buffer,
    slot_bufs: Vec<Buffer>,
    kcache: Buffer,
    vcache: Buffer,
    block_table: Buffer,
    x: Buffer,
    xn: Buffer,
    q_buf: Buffer,
    k_buf: Buffer,
    v_buf: Buffer,
    attn_out: Buffer,
    moe_h: Buffer,
    moe_part: Buffer,
    router_logits: Buffer,
    router_host: Buffer,
    router_host_ptr: *mut u8,
    // round 10: device-coherent router readback (marker written after the router
    // copy, polled by the host to avoid the per-layer fence wake latency).
    poll_on: bool,
    poll_seq: u32,
    poll_marker: Buffer,
    poll_marker_ptr: *mut u32,
    poll_router_host: Buffer,
    poll_router_host_ptr: *mut u8,
    poll_kernel: Option<inferdna2_vulkan::Kernel>,
    poll_set: vk::DescriptorSet,
    logits: Buffer,
    logits_host: Buffer,
    logits_host_ptr: *mut u8,
    /// Speculative verification: `[SPEC_MAX_DRAFTS][vocab]` captured logits.
    logits_cap: Buffer,
    logits_cap_host: Buffer,
    logits_cap_host_ptr: *mut u8,
    // ---- round 25: CPU-share of missed experts ----
    cpu_share: u32,
    cpu_pool: Option<crate::cpu_share::CpuPool>,
    /// Host copy of ffn-norm input `xn` (copied with router readback).
    cpu_xn_host: Buffer,
    cpu_xn_host_ptr: *mut u8,
    /// CPU partial sum (host-visible) -> device buffer added to `x`.
    cpu_dx_host: Buffer,
    cpu_dx_host_ptr: *mut u8,
    cpu_dx_dev: Buffer,
    set_add_cpu: vk::DescriptorSet,
    partial: Buffer,
    // descriptor sets
    set_rms_xn: vk::DescriptorSet,
    set_q: vk::DescriptorSet,
    set_k: vk::DescriptorSet,
    set_v: vk::DescriptorSet,
    set_o: vk::DescriptorSet,
    /// Round 22: IQ o projection output (res, attn_out, moe_h) + residual add
    /// set (x, moe_h) used when attn_output is IQ3_S instead of fused Q4_K add.
    set_o_iq: vk::DescriptorSet,
    set_add_o_iq: vk::DescriptorSet,
    set_lm: vk::DescriptorSet,
    set_head_cap: vk::DescriptorSet,
    set_router: vk::DescriptorSet,
    set_deq: vk::DescriptorSet,
    set_moe_gu: Vec<vk::DescriptorSet>,
    set_moe_down: Vec<vk::DescriptorSet>,
    set_moe_reduce: vk::DescriptorSet,
    set_kv_both: vk::DescriptorSet,
    set_attn_decode: vk::DescriptorSet,
    set_attn_reduce: vk::DescriptorSet,
    set_qk_norm_rope: vk::DescriptorSet,
    // grouped/chunked prefill scratch (chunk tokens at a time)
    x_batch: Buffer,
    xn_batch: Buffer,
    q_batch: Buffer,
    k_batch: Buffer,
    v_batch: Buffer,
    attn_out_batch: Buffer,
    proj_batch: Buffer,
    out_norm_batch: Buffer,
    router_logits_batch: Buffer,
    router_host_batch: Buffer,
    router_host_batch_ptr: *mut u8,
    gx_batch: Buffer,
    g_batch: Buffer,
    u_batch: Buffer,
    og_batch: Buffer,
    grp_idx_host: Buffer,
    grp_w_host: Buffer,
    grp_idx_ptr: *mut u8,
    grp_w_ptr: *mut u8,
    set_rms_xn_batch: vk::DescriptorSet,
    set_deq_batch: vk::DescriptorSet,
    set_gemm_q: vk::DescriptorSet,
    set_gemm_k: vk::DescriptorSet,
    set_gemm_v: vk::DescriptorSet,
    set_gemm_o: vk::DescriptorSet,
    set_add_proj: vk::DescriptorSet,
    set_qk_norm_rope_batch: vk::DescriptorSet,
    set_kv_both_batch: vk::DescriptorSet,
    set_attn_prefill_batch: vk::DescriptorSet,
    set_router_batch: vk::DescriptorSet,
    set_lm_batch: vk::DescriptorSet,
    set_rms_last: vk::DescriptorSet,
    set_silu_batch: vk::DescriptorSet,
    set_gather: vk::DescriptorSet,
    set_accum: vk::DescriptorSet,
    set_ffn_gate: Vec<vk::DescriptorSet>,
    set_ffn_up: Vec<vk::DescriptorSet>,
    set_ffn_down: Vec<vk::DescriptorSet>,
    // weights
    layers: Vec<MoeLayer>,
    /// Per-layer router selection bias (`blk.N.exp_probs_b.bias`, ERNIE-4.5;
    /// empty when absent). Added to softmax probabilities for top-k selection only.
    router_bias: Vec<Vec<f32>>,
    tok_embd: MatRef,
    out_norm: NormRef,
    out_w: MatRef,
    /// Word offset of the IQ lookup tables appended after the resident weights.
    res_tab_word: u32,
    /// Max FFN width for dense/shared-expert scratch (ERNIE: 12288).
    max_ff: u32,
    /// Decode dense/shared-expert gate+up scratch: [2 * max_ff] floats
    /// (gate at 0, up at max_ff).
    ffn_scratch: Buffer,
    /// Grouped-prefill dense/shared-expert gate/up batches: [chunk * max_ff].
    ffn_g_batch: Buffer,
    ffn_u_batch: Buffer,
    // NORM-style RoPE sets (ERNIE-4.5; q_buf/k_buf for decode, q/k_batch prefill).
    set_rope_q: vk::DescriptorSet,
    set_rope_k: vk::DescriptorSet,
    set_rope_qb: vk::DescriptorSet,
    set_rope_kb: vk::DescriptorSet,
    // dense / shared-expert FFN sets (decode): gate, up, down, silu, add-part.
    set_dffn_gate: vk::DescriptorSet,
    set_dffn_up: vk::DescriptorSet,
    set_dffn_down: vk::DescriptorSet,
    set_dffn_silu: vk::DescriptorSet,
    set_add_part: vk::DescriptorSet,
    // ... and grouped-prefill batch sets (output added via set_add_proj).
    set_dffn_gate_b: vk::DescriptorSet,
    set_dffn_up_b: vk::DescriptorSet,
    set_dffn_down_b: vk::DescriptorSet,
    set_dffn_silu_b: vk::DescriptorSet,
    // slot cache state: per-layer partition (avoids cross-layer LRU thrashing)
    layer_owner: Vec<Vec<u32>>, // [layer][slot_local] -> expert or u32::MAX
    layer_last: Vec<Vec<u64>>,  // [layer][slot_local] -> last-use tick
    tick: u64,
    /// Round 11: minimum group token count to use the 16-token grouped FFN tile
    /// (`INF_MOE_GROUP16_MIN`, default 16; set high e.g. 999 to force the 8-token
    /// kernel for A/B measurement).
    group16_min: u32,
    /// Whether the 16-token Q6_K grouped tile is used for large groups
    /// (`INF_MOE_GROUP16_Q6K=0` disables for A/B), and its own count threshold
    /// (`INF_MOE_GROUP16_Q6_MIN`, default 24; Q4_K uses `group16_min`).
    group16_q6: bool,
    group16_q6_min: u32,
    /// Round 12: GQA-shared q8 prefill attention (4 q-heads/WG, head_dim=128).
    attn_gqa: bool,
    /// Round 14: 16 tokens x 64 outputs Q4_K grouped FFN tile for big groups
    /// (`INF_MOE_GROUP_N64=0` falls back to the 16x32 tile for A/B).
    group16_n64: bool,
    /// Round 15: 16x64 Q6_K grouped tile (32 acc) for big Q6 groups;
    /// `INF_MOE_GROUP_Q6_N64=0` falls back to the 16x32 q6 tile for A/B.
    group_q6_n64: bool,
    /// Round 17: 2-rows/WG Q6_K decode down kernel (24/32 lanes active vs
    /// 12/32 at K=768); `INF_MOE_DOWN2R=0` restores the one-row kernel.
    down_2r: bool,
    /// Round 17: number of top-hot experts per layer protected from LRU
    /// eviction (`INF_MOE_PROTECT`; default = slots_per_layer, i.e. all hot
    /// slots protected). Lower values reserve slots as a dynamic pool.
    protect_override: Option<u32>,
    /// Calibrated hot-set ranks [layer][expert] (u32::MAX = not protected);
    /// empty until apply_profile is called.
    hot_rank: Vec<Vec<u32>>,
    /// Calibrated hot order [layer][rank] = expert id (for preloading hot slots).
    hot_order: Vec<Vec<u32>>,
    /// Optional routing histogram for `inferdna2 calibrate`: [layer * n_experts + expert].
    calib: Option<Vec<u64>>,
    /// Env-gated route trace (`INF_MOE_ROUTE_TRACE=<path>`): one JSONL line per
    /// (token, layer) with top-k expert ids and slot-cache hit flags at layer
    /// start. `None` unless the env var is set; routes/math are unchanged.
    trace: Option<BufWriter<File>>,
    /// True while `prefill` drives the token-by-token `decode_token_inner`
    /// path, so trace lines label the step kind `prefill` (not `decode`).
    in_prefill: bool,
    // command state
    cmd_pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    // transfer-queue overlap pipeline (grouped prefill): transfer cmd pool/buffers,
    // extra compute cmd buffers, and timeline semaphores (t: transfer done,
    // c: compute done).
    ov_pool: vk::CommandPool,
    ov_t_cmds: Vec<vk::CommandBuffer>,
    ov_c_cmds: Vec<vk::CommandBuffer>,
    tl_t: vk::Semaphore,
    tl_c: vk::Semaphore,
    tl_tv: u64,
    tl_cv: u64,
    pub pos: u32,
    pub stats: MoeStats,
    /// Env-gated attention stage profiling accumulators (INF_MOE_PROF_ATTN):
    /// grouped prefill: [norm+qkv, rope+kv, attn_prefill, o+add,
    /// ffn_norm+router+copy]; decode: [attn_norm, qkv, rope+kv, attn_decode,
    /// o+add, ffn_norm+router+copy] ns.
    prof_stage_ns: [u64; 6],
}

impl<'a> MoeEngine<'a> {
    pub fn new(vk: &'a Vulkan, g: Gguf, opts: MoeOpts) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(&g)?;
        if !cfg.is_moe {
            return Err("MoeEngine: model is not MoE".into());
        }
        if cfg.arch != "qwen3moe" && cfg.arch != "ernie4_5-moe" {
            return Err(format!("MoeEngine: unsupported MoE arch '{}'", cfg.arch));
        }
        let max_ctx = opts.max_ctx.max(1);
        let max_blocks = max_ctx.div_ceil(BLOCK_TOKENS);
        let kv = opts.kv;
        let h = cfg.hidden;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let ff = cfg.moe_ffn;
        let hd = cfg.head_dim;
        let n_use = cfg.n_experts_used;
        if cfg.n_experts == 0 || n_use == 0 || ff == 0 {
            return Err("MoeEngine: missing expert metadata".into());
        }
        if n_use > 8 {
            return Err(format!(
                "M3 fused MoE kernels support at most 8 experts per token (top-k), config has {n_use}"
            ));
        }
        if hd % 32 != 0 || hd > 256 || hd != 128 {
            return Err(format!("MoeEngine: head_dim {hd} unsupported (expected 128)"));
        }
        if matches!(kv, KvFormat::Q8 | KvFormat::Q4) && hd % 64 != 0 {
            return Err("q8/q4 KV need head_dim multiple of 64".into());
        }
        let yarn = opts.yarn;
        if h % 256 != 0 || qd % 256 != 0 || kvd % 256 != 0 || ff % 256 != 0 {
            return Err("MoeEngine: hidden/q_dim/kv_dim/moe_ffn must be multiples of 256".into());
        }
        if h > 4096 {
            return Err(format!("hidden {h} > 4096 not supported by rmsnorm kernel"));
        }

        // ---- resident tensors: everything except the expert stacks ----
        let mut res_offs: HashMap<String, u32> = HashMap::new();
        let mut res_bytes: u64 = 0;
        for t in &g.tensors {
            if t.name.ends_with("_exps.weight") {
                continue;
            }
            let off = (res_bytes + 31) & !31;
            if off > u32::MAX as u64 {
                return Err("resident weights exceed 4 GiB".into());
            }
            res_offs.insert(t.name.clone(), off as u32);
            res_bytes = off + t.byte_size;
        }
        let res_bytes = (res_bytes + 31) & !31;
        // Round 22: append IQ lookup tables after the resident weights (passed
        // to dense GEMV/GEMM/deq kernels as a word offset in push constants).
        let tab_words = inferdna2_gguf::iq_tables::table_words();
        let tab_off = ((res_bytes + 15) & !15) as u32;
        let res_tab_word = tab_off / 4;
        let res_bytes = tab_off as u64 + (tab_words.len() * 4) as u64;

        let supported_dense = |t: GgmlType| {
            matches!(
                t,
                GgmlType::Q4_K
                    | GgmlType::Q5_K
                    | GgmlType::Q6_K
                    | GgmlType::Q8_0
                    | GgmlType::IQ2_S
                    | GgmlType::IQ3_XXS
                    | GgmlType::IQ3_S
                    | GgmlType::IQ4_XS
                    | GgmlType::IQ4_NL
            )
        };
        let dummy_loc = ExpertLoc {
            ty: GgmlType::Q4_K,
            in_dim: 0,
            out_dim: 0,
            expert_bytes: 0,
            arena_idx: 0,
        };
        let mut layers = Vec::with_capacity(cfg.n_layers as usize);
        let mut router_bias: Vec<Vec<f32>> = Vec::with_capacity(cfg.n_layers as usize);
        for layer in 0..cfg.n_layers {
            let p = format!("blk.{layer}.");
            let is_moe = cfg.is_moe_layer(layer);
            let q_norm = if cfg.has_qk_norm {
                Some(norm_in(&g, &res_offs, &format!("{p}attn_q_norm.weight"))?)
            } else {
                None
            };
            let k_norm = if cfg.has_qk_norm {
                Some(norm_in(&g, &res_offs, &format!("{p}attn_k_norm.weight"))?)
            } else {
                None
            };
            let mut lw = MoeLayer {
                attn_norm: norm_in(&g, &res_offs, &format!("{p}attn_norm.weight"))?,
                q: mat_in(&g, &res_offs, &format!("{p}attn_q.weight"))?,
                k: mat_in(&g, &res_offs, &format!("{p}attn_k.weight"))?,
                v: mat_in(&g, &res_offs, &format!("{p}attn_v.weight"))?,
                o: mat_in(&g, &res_offs, &format!("{p}attn_output.weight"))?,
                q_norm,
                k_norm,
                ffn_norm: norm_in(&g, &res_offs, &format!("{p}ffn_norm.weight"))?,
                is_moe,
                router: RouterRef {
                    w_off_f32: 0,
                    in_dim: h,
                    out_dim: 0,
                },
                gate: dummy_loc,
                up: dummy_loc,
                down: dummy_loc,
                dense_gate: None,
                dense_up: None,
                dense_down: None,
                shexp: None,
            };
            for (nm, m) in [("attn_q", lw.q), ("attn_k", lw.k), ("attn_v", lw.v), ("attn_output", lw.o)] {
                if !supported_dense(m.ty) {
                    return Err(format!(
                        "layer {layer} {nm}: quant type {} unsupported (Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS)",
                        m.ty.name()
                    ));
                }
            }
            if lw.q.in_dim != h
                || lw.q.out_dim != qd
                || lw.k.in_dim != h
                || lw.k.out_dim != kvd
                || lw.v.in_dim != h
                || lw.v.out_dim != kvd
                || lw.o.in_dim != qd
                || lw.o.out_dim != h
            {
                return Err(format!("layer {layer}: attention matrix dims mismatch"));
            }
            let mut bias: Vec<f32> = Vec::new();
            if is_moe {
                let router_t = g
                    .tensor(&format!("{p}ffn_gate_inp.weight"))
                    .ok_or_else(|| format!("missing {p}ffn_gate_inp.weight"))?;
                if router_t.ty != GgmlType::F32 || router_t.dims.len() != 2 {
                    return Err(format!(
                        "{p}ffn_gate_inp.weight: expected F32 2-D, got {:?} {}",
                        router_t.dims,
                        router_t.ty.name()
                    ));
                }
                let router_off = *res_offs
                    .get(&format!("{p}ffn_gate_inp.weight"))
                    .ok_or("router not resident")?;
                lw.router = RouterRef {
                    w_off_f32: router_off / 4,
                    in_dim: router_t.dims[0] as u32,
                    out_dim: router_t.dims[1] as u32,
                };
                lw.gate = expert_loc(&g, &format!("{p}ffn_gate_exps.weight"), cfg.n_experts)?;
                lw.up = expert_loc(&g, &format!("{p}ffn_up_exps.weight"), cfg.n_experts)?;
                lw.down = expert_loc(&g, &format!("{p}ffn_down_exps.weight"), cfg.n_experts)?;
                if lw.gate.ty != lw.up.ty {
                    return Err(format!(
                        "layer {layer}: gate ({}) and up ({}) expert quant types differ; not supported",
                        lw.gate.ty.name(),
                        lw.up.ty.name()
                    ));
                }
                for (nm, loc) in [("gate", lw.gate), ("up", lw.up)] {
                    if !matches!(
                        loc.ty,
                        GgmlType::Q4_K | GgmlType::Q6_K | GgmlType::IQ3_XXS | GgmlType::IQ3_S
                    ) {
                        return Err(format!(
                            "layer {layer} {nm}_exps: quant type {} unsupported by MoE kernels (Q4_K/Q6_K/IQ3_XXS/IQ3_S)",
                            loc.ty.name()
                        ));
                    }
                }
                if !matches!(
                    lw.down.ty,
                    GgmlType::Q4_K
                        | GgmlType::Q6_K
                        | GgmlType::IQ3_XXS
                        | GgmlType::IQ3_S
                        | GgmlType::IQ4_XS
                ) {
                    return Err(format!(
                        "layer {layer} down_exps: quant type {} unsupported by MoE kernels (Q4_K/Q6_K/IQ3_XXS/IQ3_S/IQ4_XS)",
                        lw.down.ty.name()
                    ));
                }
                let gu_iq = matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S);
                let dn_iq = matches!(
                    lw.down.ty,
                    GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                );
                if gu_iq != dn_iq {
                    return Err(format!(
                        "layer {layer}: IQ experts must be gate/up IQ3_XXS/IQ3_S with down IQ3_XXS/IQ3_S/IQ4_XS (got {}/{}/{})",
                        lw.gate.ty.name(),
                        lw.up.ty.name(),
                        lw.down.ty.name()
                    ));
                }
                if lw.gate.in_dim != h || lw.up.in_dim != h || lw.gate.out_dim != ff || lw.up.out_dim != ff {
                    return Err(format!("layer {layer}: expert gate/up dims mismatch"));
                }
                if lw.down.in_dim != ff || lw.down.out_dim != h {
                    return Err(format!("layer {layer}: expert down dims mismatch"));
                }
                if cfg.n_ff_shexp > 0 {
                    let sf = cfg.n_ff_shexp;
                    let sg = mat_in(&g, &res_offs, &format!("{p}ffn_gate_shexp.weight"))?;
                    let su = mat_in(&g, &res_offs, &format!("{p}ffn_up_shexp.weight"))?;
                    let sd = mat_in(&g, &res_offs, &format!("{p}ffn_down_shexp.weight"))?;
                    for (nm, m) in [("gate_shexp", sg), ("up_shexp", su), ("down_shexp", sd)] {
                        if !supported_dense(m.ty) {
                            return Err(format!(
                                "layer {layer} {nm}: quant type {} unsupported",
                                m.ty.name()
                            ));
                        }
                    }
                    if sg.in_dim != h || su.in_dim != h || sg.out_dim != sf || su.out_dim != sf
                        || sd.in_dim != sf || sd.out_dim != h
                    {
                        return Err(format!("layer {layer}: shared expert dims mismatch"));
                    }
                    lw.shexp = Some(SharedExpert {
                        gate: sg,
                        up: su,
                        down: sd,
                        ff: sf,
                    });
                }
                if let Some(bt) = g.tensor(&format!("{p}exp_probs_b.bias")) {
                    if bt.ty != GgmlType::F32
                        || bt.dims.iter().product::<u64>() != cfg.n_experts as u64
                    {
                        return Err(format!(
                            "{p}exp_probs_b.bias: expected F32 with {} elements, got {:?} {}",
                            cfg.n_experts,
                            bt.dims,
                            bt.ty.name()
                        ));
                    }
                    let bytes = g
                        .tensor_bytes(&format!("{p}exp_probs_b.bias"))
                        .ok_or_else(|| format!("{p}exp_probs_b.bias: no data"))?;
                    if bytes.len() < cfg.n_experts as usize * 4 {
                        return Err(format!("{p}exp_probs_b.bias: short data"));
                    }
                    bias = (0..cfg.n_experts as usize)
                        .map(|i| f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap()))
                        .collect();
                }
            } else {
                let dg = mat_in(&g, &res_offs, &format!("{p}ffn_gate.weight"))?;
                let du = mat_in(&g, &res_offs, &format!("{p}ffn_up.weight"))?;
                let dd = mat_in(&g, &res_offs, &format!("{p}ffn_down.weight"))?;
                for (nm, m) in [("ffn_gate", dg), ("ffn_up", du), ("ffn_down", dd)] {
                    if !supported_dense(m.ty) {
                        return Err(format!(
                            "layer {layer} {nm}: quant type {} unsupported",
                            m.ty.name()
                        ));
                    }
                }
                if dg.in_dim != h || du.in_dim != h || dg.out_dim != cfg.ffn || du.out_dim != cfg.ffn
                    || dd.in_dim != cfg.ffn || dd.out_dim != h
                {
                    return Err(format!("layer {layer}: dense FFN dims mismatch"));
                }
                lw.dense_gate = Some(dg);
                lw.dense_up = Some(du);
                lw.dense_down = Some(dd);
            }
            layers.push(lw);
            router_bias.push(bias);
        }
        let tok_embd = mat_in(&g, &res_offs, "token_embd.weight")?;
        let out_w = if g.tensor("output.weight").is_some() {
            mat_in(&g, &res_offs, "output.weight")?
        } else {
            tok_embd
        };
        let out_norm = norm_in(&g, &res_offs, "output_norm.weight")?;
        if tok_embd.in_dim != h || tok_embd.out_dim != cfg.vocab || out_w.in_dim != h || out_w.out_dim != cfg.vocab {
            return Err("embedding / lm_head dims mismatch".into());
        }
        if !supported_dense(tok_embd.ty) {
            return Err(format!("token_embd quant type {} unsupported", tok_embd.ty.name()));
        }
        if !supported_dense(out_w.ty) {
            return Err(format!("output.weight quant type {} unsupported", out_w.ty.name()));
        }

        // ---- slot geometry ----
        let moe_layers: Vec<&MoeLayer> = layers.iter().filter(|l| l.is_moe).collect();
        if moe_layers.is_empty() {
            return Err("MoeEngine: no MoE layers found".into());
        }
        let max_gate = moe_layers.iter().map(|l| l.gate.expert_bytes).max().unwrap();
        let max_up = moe_layers.iter().map(|l| l.up.expert_bytes).max().unwrap();
        let max_down = moe_layers.iter().map(|l| l.down.expert_bytes).max().unwrap();
        let slot_gate_off = 0u64;
        let slot_up_off = align4(max_gate);
        let slot_down_off = align4(slot_up_off + max_up);
        let slot_bytes = align4(slot_down_off + max_down);
        if slot_bytes > u32::MAX as u64 {
            return Err("expert slot too large".into());
        }
        let req = opts.expert_cache_mib as u64 * 1048576;
        let n_layers_u = cfg.n_layers as u64;
        // Per-layer partition: each layer gets its own LRU slots, so a layer's hot
        // experts are not evicted by other layers' traffic (global LRU measured 0% hit
        // with 175 slots). Each layer needs at least top-k slots for one token's batch.
        let mut spl_req = (req / slot_bytes / n_layers_u) as u64;
        let min_spl = n_use as u64;
        if spl_req < min_spl {
            return Err(format!(
                "expert cache too small: need at least {} MiB for {min_spl} slots/layer x {} layers x {:.2} MiB/slot",
                (min_spl * n_layers_u * slot_bytes).div_ceil(1048576),
                cfg.n_layers,
                slot_bytes as f64 / 1048576.0
            ));
        }
        // Slot buffers are split across layer groups (each <= 1.75 GiB, see the
        // allocation loop below), so only per-buffer offsets must stay in u32
        // range; the total cache size is bounded by the VRAM budget and the
        // allocation fallback. (Earlier layouts capped the total at ~4095 MiB,
        // i.e. 29 slots/layer for the 30B model.)

        // ---- KV cache ----
        let rb = kv.row_bytes(hd);
        let rows_per_layer = max_blocks as u64 * cfg.n_kv_heads as u64 * BLOCK_TOKENS as u64;
        let total_rows = rows_per_layer * cfg.n_layers as u64;
        let kv_bytes = total_rows * rb as u64;
        if total_rows > u32::MAX as u64 || kv_bytes > u32::MAX as u64 {
            return Err(format!(
                "KV cache too large for 32-bit kernel indexing: {:.1} MiB per K/V ({}); lower --ctx or use --kv q8",
                kv_bytes as f64 / 1048576.0,
                kv.name()
            ));
        }

        // ---- allocate + upload ----
        let kernels = super::FwdKernels::new(vk)?;
        let res = alloc_bytes(vk, res_bytes)?;
        // Resident upload: pack resident tensors into a host staging buffer, one copy.
        let tmp = vk.create_buffer(
            res_bytes,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        unsafe {
            let p = vk.map_raw(&tmp);
            for t in &g.tensors {
                if let Some(&off) = res_offs.get(&t.name) {
                    let bytes = g.tensor_bytes(&t.name).unwrap();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.add(off as usize), bytes.len());
                }
            }
            for (i, w) in tab_words.iter().enumerate() {
                let b = w.to_le_bytes();
                std::ptr::copy_nonoverlapping(
                    b.as_ptr(),
                    p.add(tab_off as usize + i * 4),
                    4,
                );
            }
            vk.unmap(&tmp);
        }
        {
            let pool = vk.create_command_pool(vk.transfer.family);
            let cmd = vk.allocate_command_buffers(pool, 1)[0];
            let fence = vk.create_fence();
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe {
                vk.device.cmd_copy_buffer(
                    cmd,
                    tmp.buffer,
                    res.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: res_bytes,
                    }],
                );
            }
            vk.end_cmd(cmd);
            vk.submit_wait(vk.transfer.handle, cmd, fence);
            unsafe {
                vk.device.destroy_fence(fence, None);
                vk.device.destroy_command_pool(pool, None);
            }
        }
        vk.destroy_buffer(tmp);

        // Preload expert tensors into HOST_CACHED host-visible buffers: these are the
        // direct DMA source, eliminating the per-token host memcpy (staging measured
        // 207-349 ms/token). GPU reads them from host RAM over PCIe in the copy command.
        let t_arena = Instant::now();
        let mut arena_bufs: Vec<Buffer> = Vec::with_capacity(cfg.n_layers as usize * 3);
        let mut arena_ptrs: Vec<*mut u8> = Vec::with_capacity(cfg.n_layers as usize * 3);
        let mut fallback_count = 0usize;
        let mut arena_bytes = 0u64;
        for layer in 0..cfg.n_layers {
            if !layers[layer as usize].is_moe {
                continue;
            }
            for (role, suffix) in [
                ("gate", "ffn_gate_exps.weight"),
                ("up", "ffn_up_exps.weight"),
                ("down", "ffn_down_exps.weight"),
            ] {
                let name = format!("blk.{layer}.{suffix}");
                let t = g.tensor(&name).ok_or_else(|| format!("missing tensor '{name}'"))?;
                let sz = t.byte_size;
                let data = g.tensor_bytes(&name).unwrap();
                let host = unsafe {
                    VirtualAlloc(
                        std::ptr::null_mut(),
                        sz as usize,
                        MEM_COMMIT | MEM_RESERVE,
                        PAGE_READWRITE,
                    )
                } as *mut u8;
                if host.is_null() {
                    return Err(format!("VirtualAlloc failed for expert arena '{name}' ({sz} B)"));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), host, sz as usize);
                }
                let buf = match vk.import_host_buffer(
                    host as *mut c_void,
                    sz,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                ) {
                    Ok(b) => {
                        arena_ptrs.push(host);
                        b
                    }
                    Err(e) => {
                        eprintln!("[moe] host import unavailable for '{name}' ({e}); falling back to host-visible buffer");
                        fallback_count += 1;
                        let b = vk.create_buffer(
                            sz,
                            vk::BufferUsageFlags::TRANSFER_SRC,
                            vk::MemoryPropertyFlags::HOST_VISIBLE
                                | vk::MemoryPropertyFlags::HOST_COHERENT
                                | vk::MemoryPropertyFlags::HOST_CACHED,
                        )?;
                        unsafe {
                            let p = vk.map_raw(&b);
                            std::ptr::copy_nonoverlapping(data.as_ptr(), p, sz as usize);
                            vk.unmap(&b);
                        }
                        // Keep the host copy for CPU-share (read-only on the CPU side);
                        // it is released in Drop like an imported arena pointer.
                        arena_ptrs.push(host);
                        b
                    }
                };
                let idx = arena_bufs.len();
                arena_bufs.push(buf);
                arena_bytes += sz;
                let lw = &mut layers[layer as usize];
                match role {
                    "gate" => lw.gate.arena_idx = idx,
                    "up" => lw.up.arena_idx = idx,
                    _ => lw.down.arena_idx = idx,
                }
            }
        }
        eprintln!(
            "[moe] preloaded {:.2} GiB expert arena into imported host RAM in {:.1} s ({} imported, {} fallback buffers)",
            arena_bytes as f64 / 1073741824.0,
            t_arena.elapsed().as_secs_f64(),
            arena_ptrs.len(),
            fallback_count
        );
        let cpu_layers = layers
            .iter()
            .filter(|l| {
                l.is_moe
                    && crate::cpu_share::expert_supported(l.gate.ty, l.up.ty, l.down.ty)
            })
            .count();
        let cpu_share_eff = if opts.cpu_share > 0 {
            if cpu_layers == 0 {
                eprintln!(
                    "[moe] cpu-share: no Q4_K/Q6_K expert layers in this model; disabled"
                );
                0
            } else {
                opts.cpu_share
            }
        } else {
            0
        };
        if cpu_share_eff > 0 {
            eprintln!(
                "[moe] cpu-share: {} worker threads, {}/{} layers with CPU-capable experts (Q4_K/Q6_K); default max 1 miss/layer (INF_CPU_SHARE_MIN/MAX override)",
                cpu_share_eff, cpu_layers, cfg.n_layers
            );
        }
        let kcache = alloc_bytes(vk, kv_bytes)?;
        let vcache = alloc_bytes(vk, kv_bytes)?;
        let bt_data: Vec<u8> = (0..max_blocks).flat_map(|i| i.to_le_bytes()).collect();
        let block_table = alloc_bytes(vk, max_blocks as u64 * 4)?;
        upload_bytes(vk, &block_table, &bt_data)?;

        let x = alloc_f32(vk, h as u64, false)?;
        let xn = alloc_f32(vk, h as u64, false)?;
        let q_buf = alloc_f32(vk, qd as u64, false)?;
        let k_buf = alloc_f32(vk, kvd as u64, false)?;
        let v_buf = alloc_f32(vk, kvd as u64, false)?;
        let attn_out = alloc_f32(vk, qd as u64, false)?;
        let moe_h = alloc_f32(vk, (n_use * ff) as u64, false)?;
        let moe_part = alloc_f32(vk, (n_use * h) as u64, false)?;
        let router_logits = alloc_f32(vk, cfg.n_experts as u64, false)?;
        let router_host = alloc_f32(vk, cfg.n_experts as u64, true)?;
        let router_host_ptr = unsafe { vk.map_raw(&router_host) };
        // ---- round 10: device-coherent router polling ----
        // Marker + router-logits buffers in device-coherent host-visible memory.
        // Fall back to the classic fence path if unsupported/allocation fails.
        let poll_requested = vk.features.device_coherent_memory
            && std::env::var("INF_MOE_POLL").map(|v| v != "0").unwrap_or(true);
        let mut poll_on = false;
        let mut poll_marker = router_host;
        let mut poll_marker_ptr: *mut u32 = std::ptr::null_mut();
        let mut poll_router_host = router_host;
        let mut poll_router_host_ptr: *mut u8 = std::ptr::null_mut();
        let mut poll_kernel: Option<inferdna2_vulkan::Kernel> = None;
        let mut poll_set = vk::DescriptorSet::null();
        if poll_requested {
            let dcm = vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::DEVICE_COHERENT_AMD;
            let with_cached = dcm | vk::MemoryPropertyFlags::HOST_CACHED;
            let mk_flags = vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST;
            let marker_res = vk
                .create_buffer(16, mk_flags, with_cached)
                .or_else(|_| vk.create_buffer(16, mk_flags, dcm));
            match marker_res {
                Ok(m) => {
                    let router_res = vk
                        .create_buffer(cfg.n_experts as u64 * 4, mk_flags, with_cached)
                        .or_else(|_| vk.create_buffer(cfg.n_experts as u64 * 4, mk_flags, dcm));
                    match router_res {
                        Ok(rh) => match vk.create_kernel(inferdna2_vulkan::shaders::WRITE_VALUE, None, 1, 16) {
                            Ok(k) => {
                                let mp = unsafe { vk.map_raw(&m) as *mut u32 };
                                unsafe {
                                    std::ptr::write_volatile(mp, 0u32);
                                }
                                let rhp = unsafe { vk.map_raw(&rh) };
                                let set = mk_set(vk, &k, &[(&m, 0)]);
                                poll_on = true;
                                poll_marker = m;
                                poll_marker_ptr = mp;
                                poll_router_host = rh;
                                poll_router_host_ptr = rhp;
                                poll_kernel = Some(k);
                                poll_set = set;
                            }
                            Err(e) => eprintln!("[moe] coherent poll disabled (write_value: {e})"),
                        },
                        Err(e) => eprintln!("[moe] coherent poll disabled (router buffer: {e})"),
                    }
                }
                Err(e) => eprintln!("[moe] coherent poll disabled (marker buffer: {e})"),
            }
        }
        eprintln!(
            "[moe] router readback: {}",
            if poll_on { "device-coherent poll" } else { "fence" }
        );
        let logits = alloc_f32(vk, cfg.vocab as u64, false)?;
        let logits_host = alloc_f32(vk, cfg.vocab as u64, true)?;
        let logits_host_ptr = unsafe { vk.map_raw(&logits_host) };
        let cap_elems = crate::SPEC_MAX_DRAFTS as u64 * cfg.vocab as u64;
        let logits_cap = alloc_f32(vk, cap_elems, false)?;
        let logits_cap_host = alloc_f32(vk, cap_elems, true)?;
        let logits_cap_host_ptr = unsafe { vk.map_raw(&logits_cap_host) };
        // Round 25: CPU-share host/device scratch (h f32 each; tiny).
        let hf = h as u64 * 4;
        let cpu_xn_host = vk.create_buffer(
            hf,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let cpu_xn_host_ptr = unsafe { vk.map_raw(&cpu_xn_host) };
        let cpu_dx_host = vk.create_buffer(
            hf,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let cpu_dx_host_ptr = unsafe { vk.map_raw(&cpu_dx_host) };
        let cpu_dx_dev = alloc_f32(vk, h as u64, false)?;
        let cpu_pool = if cpu_share_eff > 0 {
            Some(crate::cpu_share::CpuPool::new(cpu_share_eff as usize)?)
        } else {
            None
        };
        let partial = alloc_f32(
            vk,
            MAX_SPLITS as u64 * cfg.n_heads as u64 * (hd as u64 + 2),
            false,
        )?;
        // Round 23: decode dense-layer / shared-expert FFN scratch (gate at 0,
        // up at max_ff; down output goes to moe_part).
        let max_ff = cfg.ffn.max(cfg.n_ff_shexp).max(1);
        let ffn_scratch = alloc_f32(vk, 2 * max_ff as u64, false)?;

        // ---- grouped prefill scratch (chunk tokens) ----
        let chunk = if opts.chunk == 0 {
            0
        } else {
            opts.chunk.min(max_ctx).max(1)
        };
        let m_cap = chunk.max(1) as u64;
        let ne = cfg.n_experts as u64;
        let ffn_g_batch = alloc_f32(vk, m_cap * max_ff as u64, false)?;
        let ffn_u_batch = alloc_f32(vk, m_cap * max_ff as u64, false)?;
        let x_batch = alloc_f32(vk, m_cap * h as u64, false)?;
        let xn_batch = alloc_f32(vk, m_cap * h as u64, false)?;
        let q_batch = alloc_f32(vk, m_cap * qd as u64, false)?;
        let k_batch = alloc_f32(vk, m_cap * kvd as u64, false)?;
        let v_batch = alloc_f32(vk, m_cap * kvd as u64, false)?;
        let attn_out_batch = alloc_f32(vk, m_cap * qd as u64, false)?;
        let proj_batch = alloc_f32(vk, m_cap * h as u64, false)?;
        let out_norm_batch =
            alloc_f32(vk, h as u64 * crate::SPEC_MAX_DRAFTS as u64, false)?;
        let router_logits_batch = alloc_f32(vk, m_cap * ne, false)?;
        let router_host_batch = alloc_f32(vk, m_cap * ne, true)?;
        let router_host_batch_ptr = unsafe { vk.map_raw(&router_host_batch) };
        let gx_batch = alloc_f32(vk, m_cap * h as u64, false)?;
        let g_batch = alloc_f32(vk, m_cap * ff as u64, false)?;
        let u_batch = alloc_f32(vk, m_cap * ff as u64, false)?;
        let og_batch = alloc_f32(vk, m_cap * h as u64, false)?;
        let grp_cap = m_cap * n_use as u64;
        // Written by the host before each layer's FFN command buffer and read by the
        // gather / accumulate shaders: plain coherent host-visible (write-combined)
        // memory, no host readback caching.
        let grp_idx_host = vk.create_buffer(
            grp_cap * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let grp_w_host = vk.create_buffer(
            grp_cap * 4,
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
        )?;
        let grp_idx_ptr = unsafe { vk.map_raw(&grp_idx_host) };
        let grp_w_ptr = unsafe { vk.map_raw(&grp_w_host) };

        // ---- expert slot buffers ----
        // Fit the slot cache under the remaining device-local budget: the WDDM
        // budget is dynamic (here it shrank from 7.21 to 5.3-6.1 GiB while
        // allocating), so a fixed request can fail. Fall back one slot/layer at a
        // time until the buffers fit (minimum = top-k slots/layer).
        // Each slot buffer must stay under maxMemoryAllocationSize (2 GiB here);
        // keep buffers <= 1.75 GiB with whole layers per buffer.
        let max_slots_per_buf = (0x7000_0000u64 / slot_bytes) as u32;
        // Round 130: opt-in auto-fit of the expert slot cache up to the available
        // device budget (capped at one slot per expert, i.e. the whole expert set).
        // `INF_MOE_CACHE_FIT=1` (default off; `0/off/false/no` disables) raises a
        // request that is below the current budget fit, so the cache can use idle
        // VRAM. Validated on Qwen3-30B IQ3_XXS (A/B, same prompt/ids): 65 ->
        // 69-70 slots/layer, decode 18.90 -> 14.64 misses/tok at 128-gen
        // (31.2 -> 30.3 ms/step) and 40.87 -> 36.0 at 24-gen (36.2 -> 34.8 ms).
        // Round 132: the CLI/serve default request is now 6144 MiB, which already
        // reaches the same slots (IQ3_XXS 69-70; Q4_K_M auto-caps 43 -> 41, 40 at
        // 5632) with fewer failed allocation attempts (1-2 vs 3-4 for auto-fit),
        // so auto-fit stays opt-in. Validated on both local Qwen3-30B models with
        // identical greedy ids; see scan_work/r132_cache_report.md. The dynamic
        // WDDM budget hint still overshoots the true fit by ~0.25-0.55 GiB, which
        // is why auto-fit asks 73 / 44 and walks down; 6144 avoids most of that
        // walk-down while leaving the same small free-VRAM margin (0.03-0.25 GiB).
        let cache_fit = std::env::var("INF_MOE_CACHE_FIT")
            .map(|v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "" | "0" | "off" | "false" | "no"
                )
            })
            .unwrap_or(false);
        // Pre-cap the request from the current budget hint so large KV modes (e.g.
        // 128K q4: 3.4 GiB) do not walk down from 29 slots/layer one failed
        // allocation at a time. With INF_MOE_CACHE_FIT=1 the hint is instead used
        // to raise the request to the budget fit (the allocation loop below still
        // walks down one slot/layer at a time if the dynamic budget shrank after
        // the hint).
        if let Some((b, u)) = vk.device_memory_budget() {
            let avail = b.saturating_sub(u).saturating_sub(128 * 1048576);
            let max_spl = (avail / slot_bytes / n_layers_u) as u64;
            if cache_fit && max_spl > spl_req {
                let fit = max_spl.min(cfg.n_experts as u64);
                if fit > spl_req {
                    eprintln!(
                        "[moe] cache auto-fit: raising request from {spl_req} to ~{fit} slots/layer (budget allows ~{max_spl}, cap = {}/layer)",
                        cfg.n_experts
                    );
                    spl_req = fit;
                }
            } else if max_spl < spl_req {
                let capped = max_spl.max(min_spl);
                eprintln!(
                    "[moe] VRAM budget allows ~{capped} slots/layer (requested {spl_req}); capping expert cache"
                );
                spl_req = capped;
            }
        }
        let tab_bytes_len = (tab_words.len() * 4) as u64;
        let mut spl_try = spl_req;
        let (slots_per_layer, layers_per_buf, n_bufs, n_slots, slot_bufs) = loop {
            let lpb = (max_slots_per_buf / spl_try as u32).max(1).min(cfg.n_layers);
            let nb = cfg.n_layers.div_ceil(lpb);
            let mut bufs: Vec<Buffer> = Vec::with_capacity(nb as usize);
            let mut ok = true;
            for b in 0..nb {
                let layers_in_buf = lpb.min(cfg.n_layers - b * lpb);
                let buf_slots = layers_in_buf as u64 * spl_try;
                match alloc_bytes(vk, buf_slots * slot_bytes + tab_bytes_len) {
                    Ok(buf) => bufs.push(buf),
                    Err(e) => {
                        eprintln!(
                            "[moe] slot allocation failed at {spl_try} slots/layer ({e}); reducing expert cache"
                        );
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                break (spl_try as u32, lpb, nb, (spl_try * n_layers_u) as u32, bufs);
            }
            for b in bufs {
                vk.destroy_buffer(b);
            }
            if spl_try <= min_spl {
                return Err(format!(
                    "cannot allocate the minimum expert cache ({min_spl} slots/layer = {} MiB); lower --ctx/--kv or free VRAM",
                    (min_spl * n_layers_u * slot_bytes).div_ceil(1048576)
                ));
            }
            spl_try -= 1;
        };
        let slots_bytes = n_slots as u64 * slot_bytes;
        debug_assert!(slots_bytes > 0);
        // Append the IQ lookup tables to every slot buffer (long-lived devicelocal:
        // the 30B IQ3_XXS model keeps them alongside expert weights so grouped
        // prefill and expert GEMV kernels can read them from the same W buffer).
        {
            let tab_stg = vk.create_buffer(
                tab_bytes_len,
                vk::BufferUsageFlags::TRANSFER_SRC,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;
            unsafe {
                let p = vk.map_raw(&tab_stg);
                for (i, w) in tab_words.iter().enumerate() {
                    let b = w.to_le_bytes();
                    std::ptr::copy_nonoverlapping(b.as_ptr(), p.add(i * 4), 4);
                }
                vk.unmap(&tab_stg);
            }
            let pool = vk.create_command_pool(vk.transfer.family);
            let cmd = vk.allocate_command_buffers(pool, 1)[0];
            let fence = vk.create_fence();
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            for (b, sb) in slot_bufs.iter().enumerate() {
                let layers_in_buf =
                    layers_per_buf.min(cfg.n_layers - (b as u32) * layers_per_buf);
                let dst_off =
                    layers_in_buf as u64 * slots_per_layer as u64 * slot_bytes as u64;
                unsafe {
                    vk.device.cmd_copy_buffer(
                        cmd,
                        tab_stg.buffer,
                        sb.buffer,
                        &[vk::BufferCopy {
                            src_offset: 0,
                            dst_offset: dst_off,
                            size: tab_bytes_len,
                        }],
                    );
                }
            }
            vk.end_cmd(cmd);
            vk.submit_wait(vk.transfer.handle, cmd, fence);
            unsafe {
                vk.device.destroy_fence(fence, None);
                vk.device.destroy_command_pool(pool, None);
            }
            vk.destroy_buffer(tab_stg);
        }

        // ---- descriptor sets ----
        let set_rms_xn = mk_set(vk, &kernels.rmsnorm, &[(&x, 0), (&res, 0), (&xn, 0)]);
        let set_q = mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&q_buf, 0)]);
        let set_k = mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&k_buf, 0)]);
        let set_v = mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&v_buf, 0)]);
        let set_o = mk_set(vk, &kernels.gemv_add_q4k, &[(&res, 0), (&attn_out, 0), (&x, 0)]);
        let set_o_iq = mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&attn_out, 0), (&moe_h, 0)]);
        let set_add_o_iq = mk_set(vk, &kernels.add, &[(&x, 0), (&moe_h, 0)]);
        let set_add_cpu = mk_set(vk, &kernels.add, &[(&x, 0), (&cpu_dx_dev, 0)]);
        let set_lm = mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&logits, 0)]);
        // Batched head for speculative verification (out_norm_batch rows -> logits_cap rows).
        let set_head_cap = mk_set(
            vk,
            &kernels.gemm_q4k,
            &[(&res, 0), (&out_norm_batch, 0), (&logits_cap, 0)],
        );
        let set_router = mk_set(vk, &kernels.gemv_f32, &[(&res, 0), (&xn, 0), (&router_logits, 0)]);
        let set_deq = mk_set(vk, &kernels.deq_q4k, &[(&res, 0), (&x, 0)]);
        let set_moe_gu: Vec<vk::DescriptorSet> = slot_bufs
            .iter()
            .map(|sb| mk_set(vk, &kernels.moe_gate_up_q4k, &[(sb, 0), (&xn, 0), (&moe_h, 0)]))
            .collect();
        let set_moe_down: Vec<vk::DescriptorSet> = slot_bufs
            .iter()
            .map(|sb| mk_set(vk, &kernels.moe_down_q4k, &[(sb, 0), (&moe_h, 0), (&moe_part, 0)]))
            .collect();
        let set_moe_reduce =
            mk_set(vk, &kernels.moe_reduce_residual, &[(&moe_part, 0), (&x, 0)]);
        let set_kv_both = mk_set(
            vk,
            &kernels.kv_store_both_f16,
            &[
                (&k_buf, 0),
                (&v_buf, 0),
                (&kcache, 0),
                (&vcache, 0),
                (&block_table, 0),
            ],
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
        let set_qk_norm_rope =
            mk_set(vk, &kernels.qk_norm_rope, &[(&res, 0), (&q_buf, 0), (&k_buf, 0)]);

        // ---- grouped prefill descriptor sets ----
        let set_rms_xn_batch =
            mk_set(vk, &kernels.rmsnorm, &[(&x_batch, 0), (&res, 0), (&xn_batch, 0)]);
        let set_deq_batch = mk_set(vk, &kernels.deq_q4k, &[(&res, 0), (&x_batch, 0)]);
        let set_gemm_q = mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&q_batch, 0)]);
        let set_gemm_k = mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&k_batch, 0)]);
        let set_gemm_v = mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&v_batch, 0)]);
        let set_gemm_o =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&attn_out_batch, 0), (&proj_batch, 0)]);
        let set_add_proj = mk_set(vk, &kernels.add, &[(&x_batch, 0), (&proj_batch, 0)]);
        let set_qk_norm_rope_batch = mk_set(
            vk,
            &kernels.qk_norm_rope,
            &[(&res, 0), (&q_batch, 0), (&k_batch, 0)],
        );
        let set_kv_both_batch = mk_set(
            vk,
            &kernels.kv_store_both_f16,
            &[
                (&k_batch, 0),
                (&v_batch, 0),
                (&kcache, 0),
                (&vcache, 0),
                (&block_table, 0),
            ],
        );
        let set_attn_prefill_batch = mk_set(
            vk,
            &kernels.attn_prefill_f16,
            &[
                (&q_batch, 0),
                (&kcache, 0),
                (&vcache, 0),
                (&block_table, 0),
                (&attn_out_batch, 0),
            ],
        );
        let set_router_batch =
            mk_set(vk, &kernels.gemm_f32, &[(&res, 0), (&xn_batch, 0), (&router_logits_batch, 0)]);
        let set_lm_batch =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&out_norm_batch, 0), (&logits, 0)]);
        let set_rms_last =
            mk_set(vk, &kernels.rmsnorm, &[(&x_batch, 0), (&res, 0), (&out_norm_batch, 0)]);
        let set_silu_batch =
            mk_set(vk, &kernels.silu_mul, &[(&g_batch, 0), (&u_batch, 0), (&g_batch, 0)]);
        // Round 23: ERNIE-4.5 NORM RoPE sets + dense/shared-expert FFN sets.
        let set_rope_q = mk_set(vk, &kernels.rope_norm, &[(&q_buf, 0)]);
        let set_rope_k = mk_set(vk, &kernels.rope_norm, &[(&k_buf, 0)]);
        let set_rope_qb = mk_set(vk, &kernels.rope_norm, &[(&q_batch, 0)]);
        let set_rope_kb = mk_set(vk, &kernels.rope_norm, &[(&k_batch, 0)]);
        let up_off = max_ff as u64 * 4;
        let set_dffn_gate =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&ffn_scratch, 0)]);
        let set_dffn_up =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&xn, 0), (&ffn_scratch, up_off)]);
        let set_dffn_down =
            mk_set(vk, &kernels.gemv_q4k, &[(&res, 0), (&ffn_scratch, 0), (&moe_part, 0)]);
        let set_dffn_silu = mk_set(
            vk,
            &kernels.silu_mul,
            &[(&ffn_scratch, 0), (&ffn_scratch, up_off), (&ffn_scratch, 0)],
        );
        let set_add_part = mk_set(vk, &kernels.add, &[(&x, 0), (&moe_part, 0)]);
        let set_dffn_gate_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&ffn_g_batch, 0)]);
        let set_dffn_up_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&xn_batch, 0), (&ffn_u_batch, 0)]);
        let set_dffn_down_b =
            mk_set(vk, &kernels.gemm_q4k, &[(&res, 0), (&ffn_g_batch, 0), (&proj_batch, 0)]);
        let set_dffn_silu_b = mk_set(
            vk,
            &kernels.silu_mul,
            &[(&ffn_g_batch, 0), (&ffn_u_batch, 0), (&ffn_g_batch, 0)],
        );
        // Expert gate/up take the FFN-normalized input (xn_batch), like the decode path.
        let set_gather =
            mk_set(vk, &kernels.gather_rows, &[(&xn_batch, 0), (&grp_idx_host, 0), (&gx_batch, 0)]);
        let set_accum = mk_set(
            vk,
            &kernels.moe_group_accum,
            &[(&og_batch, 0), (&grp_idx_host, 0), (&grp_w_host, 0), (&x_batch, 0)],
        );
        let set_ffn_gate: Vec<vk::DescriptorSet> = slot_bufs
            .iter()
            .map(|sb| {
                mk_set(
                    vk,
                    &kernels.moe_group_gemm_q4k,
                    &[(sb, 0), (&gx_batch, 0), (&g_batch, 0)],
                )
            })
            .collect();
        let set_ffn_up: Vec<vk::DescriptorSet> = slot_bufs
            .iter()
            .map(|sb| {
                mk_set(
                    vk,
                    &kernels.moe_group_gemm_q4k,
                    &[(sb, 0), (&gx_batch, 0), (&u_batch, 0)],
                )
            })
            .collect();
        let set_ffn_down: Vec<vk::DescriptorSet> = slot_bufs
            .iter()
            .map(|sb| {
                mk_set(
                    vk,
                    &kernels.moe_group_gemm_q4k,
                    &[(sb, 0), (&g_batch, 0), (&og_batch, 0)],
                )
            })
            .collect();

        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let ov_pool = vk.create_command_pool(vk.transfer.family);
        let ov_t_cmds = vk.allocate_command_buffers(ov_pool, OV_MAX_CMDS as u32);
        let ov_c_cmds = vk.allocate_command_buffers(cmd_pool, OV_MAX_CMDS as u32);
        let tl_t = vk.create_timeline_semaphore();
        let tl_c = vk.create_timeline_semaphore();

        let layer_owner: Vec<Vec<u32>> =
            vec![vec![u32::MAX; slots_per_layer as usize]; cfg.n_layers as usize];
        let layer_last: Vec<Vec<u64>> =
            vec![vec![0u64; slots_per_layer as usize]; cfg.n_layers as usize];

        if let Some((b, u)) = vk.device_memory_budget() {
            eprintln!(
                "[moe] device-local budget {:.2} GiB, used {:.2} GiB, free {:.2} GiB after allocations",
                b as f64 / 1073741824.0,
                u as f64 / 1073741824.0,
                b.saturating_sub(u) as f64 / 1073741824.0
            );
        }
        eprintln!(
            "[moe] resident {:.0} MiB; expert cache {} slots ({}/layer, {} buffers x <=1.75 GiB) x {:.2} MiB = {:.0} MiB; KV {} {:.0} MiB",
            res_bytes as f64 / 1048576.0,
            n_slots,
            slots_per_layer,
            n_bufs,
            slot_bytes as f64 / 1048576.0,
            slots_bytes as f64 / 1048576.0,
            kv.name(),
            2.0 * kv_bytes as f64 / 1048576.0
        );

        let group16_min: u32 = std::env::var("INF_MOE_GROUP16_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12);
        let group16_q6 = std::env::var("INF_MOE_GROUP16_Q6K")
            .map(|v| v != "0")
            .unwrap_or(true);
        let group16_q6_min: u32 = std::env::var("INF_MOE_GROUP16_Q6_MIN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(group16_min);
        let attn_gqa = std::env::var("INF_MOE_ATTN_GQA")
            .map(|v| v != "0")
            .unwrap_or(true)
            && cfg.n_heads / cfg.n_kv_heads == 8;
        let group16_n64 = std::env::var("INF_MOE_GROUP_N64")
            .map(|v| v != "0")
            .unwrap_or(true);
        // Negative experiment (round 15): the Q6_K 16x64 tile needs 32
        // accumulators and was 3.5-5% slower; opt-in only.
        let group_q6_n64 = std::env::var("INF_MOE_GROUP_Q6_N64")
            .map(|v| v != "0")
            .unwrap_or(false);
        let down_2r = std::env::var("INF_MOE_DOWN2R")
            .map(|v| v != "0")
            .unwrap_or(true);
        let protect_override = std::env::var("INF_MOE_PROTECT")
            .ok()
            .and_then(|v| v.parse::<u32>().ok());
        eprintln!(
            "[moe] grouped FFN 16-token tile: Q4_K count >= {group16_min}, Q6_K {} (count >= {group16_q6_min}); 16x64 tiles Q4 {} Q6 {}; GQA prefill attention {}; q6 down 2-row {}; hot protect {}",
            if group16_q6 { "on" } else { "off" },
            if group16_n64 { "on" } else { "off" },
            if group_q6_n64 { "on" } else { "off" },
            if attn_gqa { "on" } else { "off" },
            if down_2r { "on" } else { "off" },
            match protect_override {
                Some(n) => format!("{n} (env)"),
                None => "slots/8 (min 2)".to_string(),
            }
        );
        // Env-gated route trace (off by default): never alters routing or math.
        let trace = match std::env::var("INF_MOE_ROUTE_TRACE") {
            Ok(p) if !p.is_empty() => {
                let f = File::create(&p)
                    .map_err(|e| format!("INF_MOE_ROUTE_TRACE: cannot create '{p}': {e}"))?;
                let mut w = BufWriter::new(f);
                // Header: geometry/cache facts needed to interpret the route lines.
                let _ = writeln!(
                    w,
                    "{{\"v\":1,\"type\":\"meta\",\"arch\":\"{}\",\"layers\":{},\"experts\":{},\"topk\":{},\"slots_per_layer\":{},\"slots\":{},\"slot_bytes\":{},\"slot_mib\":{:.3},\"chunk\":{},\"expert_cache_mib\":{}}}",
                    cfg.arch,
                    cfg.n_layers,
                    cfg.n_experts,
                    cfg.n_experts_used,
                    slots_per_layer,
                    n_slots,
                    slot_bytes,
                    slot_bytes as f64 / 1048576.0,
                    chunk,
                    opts.expert_cache_mib
                );
                eprintln!("[moe] route trace -> {p}");
                Some(w)
            }
            _ => None,
        };
        Ok(Self {
            vk,
            cfg,
            kernels,
            kv,
            yarn,
            max_ctx,
            max_blocks,
            chunk,
            slot_gate_off: slot_gate_off as u32,
            slot_up_off: slot_up_off as u32,
            slot_down_off: slot_down_off as u32,
            slot_bytes: slot_bytes as u32,
            slots_per_layer,
            layers_per_buf,
            arena_bufs,
            arena_ptrs,
            res,
            slot_bufs,
            kcache,
            vcache,
            block_table,
            x,
            xn,
            q_buf,
            k_buf,
            v_buf,
            attn_out,
            moe_h,
            moe_part,
            router_logits,
            router_host,
            router_host_ptr,
            poll_on,
            poll_seq: 0,
            poll_marker,
            poll_marker_ptr,
            poll_router_host,
            poll_router_host_ptr,
            poll_kernel,
            poll_set,
            logits,
            logits_host,
            logits_host_ptr,
            logits_cap,
            logits_cap_host,
            logits_cap_host_ptr,
            cpu_share: cpu_share_eff,
            cpu_pool,
            cpu_xn_host,
            cpu_xn_host_ptr,
            cpu_dx_host,
            cpu_dx_host_ptr,
            cpu_dx_dev,
            set_add_cpu,
            partial,
            set_rms_xn,
            set_q,
            set_k,
            set_v,
            set_o,
            set_o_iq,
            set_add_o_iq,
            set_lm,
            set_head_cap,
            set_router,
            set_deq,
            set_moe_gu,
            set_moe_down,
            set_moe_reduce,
            set_kv_both,
            set_attn_decode,
            set_attn_reduce,
            set_qk_norm_rope,
            x_batch,
            xn_batch,
            q_batch,
            k_batch,
            v_batch,
            attn_out_batch,
            proj_batch,
            out_norm_batch,
            router_logits_batch,
            router_host_batch,
            router_host_batch_ptr,
            gx_batch,
            g_batch,
            u_batch,
            og_batch,
            grp_idx_host,
            grp_w_host,
            grp_idx_ptr,
            grp_w_ptr,
            set_rms_xn_batch,
            set_deq_batch,
            set_gemm_q,
            set_gemm_k,
            set_gemm_v,
            set_gemm_o,
            set_add_proj,
            set_qk_norm_rope_batch,
            set_kv_both_batch,
            set_attn_prefill_batch,
            set_router_batch,
            set_lm_batch,
            set_rms_last,
            set_silu_batch,
            set_gather,
            set_accum,
            set_ffn_gate,
            set_ffn_up,
            set_ffn_down,
            set_dffn_gate,
            set_dffn_up,
            set_dffn_down,
            set_rope_q,
            set_rope_k,
            set_rope_qb,
            set_rope_kb,
            set_dffn_silu,
            set_add_part,
            set_dffn_gate_b,
            set_dffn_up_b,
            set_dffn_down_b,
            set_dffn_silu_b,
            layers,
            router_bias,
            tok_embd,
            out_norm,
            out_w,
            res_tab_word,
            max_ff,
            ffn_scratch,
            ffn_g_batch,
            ffn_u_batch,
            layer_owner,
            layer_last,
            tick: 1,
            group16_min,
            group16_q6,
            group16_q6_min,
            attn_gqa,
            group16_n64,
            group_q6_n64,
            down_2r,
            protect_override,
            hot_rank: Vec::new(),
            hot_order: Vec::new(),
            calib: None,
            trace,
            in_prefill: false,
            cmd_pool,
            cmd,
            fence,
            ov_pool,
            ov_t_cmds,
            ov_c_cmds,
            tl_t,
            tl_c,
            tl_tv: 0,
            tl_cv: 0,
            pos: 0,
            stats: MoeStats::default(),
            prof_stage_ns: [0; 6],
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn kv_format(&self) -> KvFormat {
        self.kv
    }
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }
    pub fn reset(&mut self) {
        self.pos = 0;
    }
    /// Enable routing-histogram collection (for `inferdna2 calibrate`).
    pub fn start_calibration(&mut self) {
        self.calib = Some(vec![
            0u64;
            (self.cfg.n_layers as usize) * (self.cfg.n_experts as usize)
        ]);
    }
    pub fn take_calibration(&mut self) -> Option<Vec<u64>> {
        self.calib.take()
    }
    /// Record one routing decision in the env-gated trace (no-op when
    /// `INF_MOE_ROUTE_TRACE` is unset). JSONL: one line per (token, layer) with
    /// `kind`, absolute `token` position, `layer`, top-k `experts`, per-expert
    /// slot-cache `hit` flags (1/0), and the full `resident` expert set at the
    /// start of that layer (so offline replay can tell resident from remote
    /// candidates, not only for experts that were used).
    fn trace_route(&mut self, kind: &str, token: u32, layer: u32, ids: &[u32]) {
        if self.trace.is_none() {
            return;
        }
        let mut resident: Vec<u32> = self.layer_owner[layer as usize]
            .iter()
            .copied()
            .filter(|&o| o != u32::MAX)
            .collect();
        resident.sort_unstable();
        let Some(w) = self.trace.as_mut() else {
            return;
        };
        let mut line = String::with_capacity(96 + (ids.len() + resident.len()) * 5);
        let _ = write!(
            line,
            "{{\"v\":1,\"kind\":\"{kind}\",\"token\":{token},\"layer\":{layer},\"experts\":["
        );
        for (i, e) in ids.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            let _ = write!(line, "{e}");
        }
        line.push_str("],\"hit\":[");
        for (i, e) in ids.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            line.push(if resident.binary_search(e).is_ok() { '1' } else { '0' });
        }
        line.push_str("],\"resident\":[");
        for (i, e) in resident.iter().enumerate() {
            if i > 0 {
                line.push(',');
            }
            let _ = write!(line, "{e}");
        }
        line.push_str("]}\n");
        // Tracing must never affect inference: ignore I/O errors.
        let _ = w.write_all(line.as_bytes());
    }
    fn flush_trace(&mut self) {
        if let Some(w) = self.trace.as_mut() {
            let _ = w.flush();
        }
    }
    /// Apply a calibrated hot-set order per layer (`hot[layer]` = expert ids hottest
    /// first). The first `slots_per_layer` experts of each layer are protected from
    /// LRU eviction while any non-protected expert is resident.
    pub fn apply_profile(&mut self, hot: &[Vec<u32>]) -> Result<(), String> {
        let (nl, ne) = (self.cfg.n_layers as usize, self.cfg.n_experts as usize);
        if hot.len() != nl {
            return Err(format!(
                "profile has {} layers but model has {nl}",
                hot.len()
            ));
        }
        let mut ranks = vec![vec![u32::MAX; ne]; nl];
        for (l, list) in hot.iter().enumerate() {
            for (r, &e) in list.iter().enumerate() {
                if (e as usize) < ne {
                    ranks[l][e as usize] = r as u32;
                }
            }
        }
        self.hot_rank = ranks;
        self.hot_order = hot.iter().map(|l| l.clone()).collect();
        Ok(())
    }

    /// Preload the top hot experts (from the calibrated profile) into the slot cache
    /// at load time, so both prefill and the decode turns that follow start with the
    /// hot set resident. Returns bytes copied. Not counted in per-token stats (it is
    /// a one-time load cost; the caller logs it).
    pub fn preload_hot(&mut self) -> Result<u64, String> {
        if self.hot_order.is_empty() {
            return Ok(0);
        }
        let n_layers = self.cfg.n_layers as usize;
        let per = self.slots_per_layer as usize;
        let mut copies: Vec<StageCopy> = Vec::new();
        let mut bytes = 0u64;
        for layer in 0..n_layers {
            let lw = self.layers[layer];
            let buf = (layer as u32 / self.layers_per_buf) as usize;
            let preload_cap = std::env::var("INF_MOE_PRELOAD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(per);
            let n = preload_cap.min(per).min(self.hot_order[layer].len());
            // Round 18: reversed ticks / fewer preloaded experts were both
            // worse (44.6 -> 46.1 ms at p8 64-gen; prompt cost shifted), so the
            // hottest-first preload order is kept (rank 4 evicted first).
            for s in 0..n {
                let e = self.hot_order[layer][s];
                let (base, _, _, _) = self.slot_offsets(layer as u32, s as u32);
                self.layer_owner[layer][s] = e;
                self.layer_last[layer][s] = self.tick;
                for (loc, sub_off) in [
                    (lw.gate, self.slot_gate_off as u64),
                    (lw.up, self.slot_up_off as u64),
                    (lw.down, self.slot_down_off as u64),
                ] {
                    copies.push(StageCopy {
                        arena: loc.arena_idx,
                        dst_buf: buf,
                        src_off: e as u64 * loc.expert_bytes,
                        dst_off: base as u64 + sub_off,
                        size: loc.expert_bytes,
                    });
                    bytes += loc.expert_bytes;
                }
                self.tick += 1;
            }
        }
        // apply_copies groups consecutive copies with the same (arena, dst_buf);
        // sorting makes that one vkCmdCopyBuffer per arena buffer.
        copies.sort_by_key(|c| (c.arena, c.dst_buf));
        let cmd = self.cmd;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.apply_copies(cmd, &copies);
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        Ok(bytes)
    }
    pub fn logits(&self) -> Vec<f32> {
        read_host_f32(self.logits_host_ptr, self.cfg.vocab as usize)
    }
    fn read_router(&self) -> Vec<f32> {
        if self.poll_on {
            read_host_f32(self.poll_router_host_ptr, self.cfg.n_experts as usize)
        } else {
            read_host_f32(self.router_host_ptr, self.cfg.n_experts as usize)
        }
    }

    /// Top-k routing for one layer/token; applies the per-layer selection bias
    /// when present (ERNIE-4.5 `exp_probs_b.bias`).
    fn route(&self, layer: u32, logits: &[f32]) -> Result<(Vec<u32>, Vec<f32>), String> {
        let k = self.cfg.n_experts_used as usize;
        let bias = &self.router_bias[layer as usize];
        if bias.is_empty() {
            topk_softmax(logits, k)
        } else {
            topk_softmax_bias(logits, bias, k)
        }
    }

    fn append_embed(&self, cmd: vk::CommandBuffer, token: u32) -> Result<(), String> {
        let h = self.cfg.hidden;
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.dispatch_deq_row(
            cmd,
            self.tok_embd.ty,
            self.tok_embd.off + token * rb,
            0,
            h,
            self.set_deq,
            self.res_tab_word,
        )?;
        barrier(self.vk, cmd);
        Ok(())
    }

    /// Attention block + FFN norm + router GEMV + router logits copy to host buffer.
    fn append_pre_attn(&mut self, cmd: vk::CommandBuffer, layer: u32, pos: u32) -> Result<(), String> {
        let prof_attn = std::env::var("INF_MOE_PROF_ATTN").is_ok();
        let cfg = self.cfg.clone();
        let lw = self.layers[layer as usize];
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let eps = cfg.rms_eps;
        let theta = cfg.rope_theta;
        let mb = self.max_blocks;
        dispatch_rmsnorm(
            self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
            h, 1, h, 0, lw.attn_norm.off_f32, 0, eps,
        );
        barrier(self.vk, cmd);
        self.prof_split(cmd, 0, prof_attn);
        // q/k/v GEMVs are independent (same barrier after all three).
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_q, &lw.q, self.res_tab_word)?;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_k, &lw.k, self.res_tab_word)?;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_v, &lw.v, self.res_tab_word)?;
        barrier(self.vk, cmd);
        self.prof_split(cmd, 1, prof_attn);
        if cfg.rope_norm_style {
            // ERNIE-4.5: NORM-style (interleaved pair) RoPE, no q/k norms.
            for (set, nh) in [(self.set_rope_q, cfg.n_heads), (self.set_rope_k, cfg.n_kv_heads)] {
                self.kernels.rope_norm.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[
                        nh,
                        hd,
                        pos,
                        theta.to_bits(),
                        1u32,
                        self.yarn.factor.to_bits(),
                        self.yarn.low.to_bits(),
                        self.yarn.high.to_bits(),
                        self.yarn.attn_factor.to_bits(),
                    ]),
                    [nh, 1, 1],
                );
            }
        } else {
            // Fused per-head q/k RMSNorm + RoPE (one dispatch; previously 4 kernels).
            self.kernels.qk_norm_rope.dispatch(
                self.vk,
                cmd,
                self.set_qk_norm_rope,
                &push_u32s(&[
                    pos,
                    theta.to_bits(),
                    eps.to_bits(),
                    lw.q_norm.map(|n| n.off_f32).unwrap_or(0),
                    lw.k_norm.map(|n| n.off_f32).unwrap_or(0),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.yarn.factor.to_bits(),
                    self.yarn.low.to_bits(),
                    self.yarn.high.to_bits(),
                    self.yarn.attn_factor.to_bits(),
                ]),
                [cfg.n_heads + cfg.n_kv_heads, 1, 1],
            );
        }
        barrier(self.vk, cmd);
        // Fused K+V paged cache append.
        let kvs = match self.kv {
            KvFormat::F16 => &self.kernels.kv_store_both_f16,
            KvFormat::Q8 => &self.kernels.kv_store_both_q8,
            KvFormat::Q4 => &self.kernels.kv_store_both_q4,
        };
        kvs.dispatch(
            self.vk,
            cmd,
            self.set_kv_both,
            &push_u32s(&[layer, pos, 1, cfg.n_kv_heads, hd, mb]),
            [cfg.n_kv_heads, 1, 1],
        );
        barrier(self.vk, cmd);
        self.prof_split(cmd, 2, prof_attn);
        // Split-K decode attention; writes attn_out directly when n_splits == 1.
        dispatch_attn_decode(
            self.vk, &self.kernels, self.kv, cmd, self.set_attn_decode, self.set_attn_reduce,
            cfg.n_heads, cfg.n_kv_heads, hd, pos + 1, layer, mb,
        );
        barrier(self.vk, cmd);
        self.prof_split(cmd, 3, prof_attn);
        // Fused output projection + residual: x += W_o . attn_out (Q4_K).
        // Round 22: IQ/other o projections run through dispatch_gemv into moe_h,
        // then a separate residual add.
        let o = &lw.o;
        if o.ty == GgmlType::Q4_K {
            if super::gemv_r4_on() {
                self.kernels.gemv_add_q4k_r4.dispatch(
                    self.vk,
                    cmd,
                    self.set_o,
                    &push_u32s(&[o.off, o.in_dim, o.out_dim]),
                    [o.out_dim.div_ceil(4).max(1), 1, 1],
                );
            } else {
                self.kernels.gemv_add_q4k.dispatch(
                    self.vk,
                    cmd,
                    self.set_o,
                    &push_u32s(&[o.off, o.in_dim, o.out_dim]),
                    [o.out_dim.min(2048), o.out_dim.div_ceil(2048), 1],
                );
            }
            barrier(self.vk, cmd);
        } else {
            dispatch_gemv(self.vk, &self.kernels, cmd, self.set_o_iq, o, self.res_tab_word)?;
            barrier(self.vk, cmd);
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_o_iq, h);
            barrier(self.vk, cmd);
        }
        self.prof_split(cmd, 4, prof_attn);
        // ffn norm + router (F32 GEMV, 128 outputs)
        dispatch_rmsnorm(
            self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
            h, 1, h, 0, lw.ffn_norm.off_f32, 0, eps,
        );
        barrier(self.vk, cmd);
        if self.cpu_share > 0 {
            // CPU-share: ship the ffn-norm input to the host together with the
            // router readback (tiny: h f32 = 8-10 KB) so missed experts can be
            // computed on the CPU while the GPU runs the cached ones.
            copy_to_host(self.vk, cmd, &self.xn, &self.cpu_xn_host, h as u64 * 4);
        }
        if lw.is_moe {
        self.kernels.gemv_f32.dispatch(
            self.vk,
            cmd,
            self.set_router,
            &push_u32s(&[lw.router.w_off_f32, lw.router.in_dim, lw.router.out_dim]),
            [lw.router.out_dim, 1, 1],
        );
        barrier(self.vk, cmd);
        if self.poll_on {
            let seq = self.poll_seq.wrapping_add(1);
            self.poll_seq = seq;
            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits,
                &self.poll_router_host,
                cfg.n_experts as u64 * 4,
            );
            // Order the marker write after the router copy, then make both writes
            // available to the host (device-coherent memory).
            unsafe {
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_WRITE,
                    ..Default::default()
                };
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            if let Some(k) = &self.poll_kernel {
                k.dispatch(self.vk, cmd, self.poll_set, &push_u32s(&[seq]), [1, 1, 1]);
            }
            unsafe {
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::HOST_READ,
                    ..Default::default()
                };
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
        } else {
            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits,
                &self.router_host,
                cfg.n_experts as u64 * 4,
            );
        }
        }
        self.prof_split(cmd, 5, prof_attn);
        Ok(())
    }

    fn append_ffn(
        &self,
        cmd: vk::CommandBuffer,
        layer: u32,
        weights: &[f32],
        slots: &[u32],
    ) -> Result<(), String> {
        let cfg = &self.cfg;
        let lw = self.layers[layer as usize];
        let h = cfg.hidden;
        let ff = cfg.moe_ffn;
        // Works for a full 8-expert set or a slice (decode overlap uses halves).
        let n_use = slots.len().min(8);
        let gu = match lw.gate.ty {
            GgmlType::Q4_K => &self.kernels.moe_gate_up_q4k,
            GgmlType::Q6_K => &self.kernels.moe_gate_up_q6k,
            GgmlType::IQ3_XXS | GgmlType::IQ3_S => &self.kernels.moe_gate_up_iq,
            t => return Err(format!("moe gate type {} unsupported", t.name())),
        };
        let dn = match lw.down.ty {
            GgmlType::Q4_K => &self.kernels.moe_down_q4k,
            GgmlType::Q6_K => {
                if self.down_2r {
                    &self.kernels.moe_down_q6k_2r
                } else {
                    &self.kernels.moe_down_q6k
                }
            }
            GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS => &self.kernels.moe_down_iq,
            t => return Err(format!("moe down type {} unsupported", t.name())),
        };
        let dn_gx = if lw.down.ty == GgmlType::Q6_K && self.down_2r {
            h.div_ceil(2)
        } else {
            h
        };
        if n_use > 0 {
        let buf = (layer / self.layers_per_buf) as usize;
        let slot_tab = self.slot_tab_word(buf);
        let within = (layer % self.layers_per_buf) as u64;
        let layer_base = layer * self.slots_per_layer;
        // Push constants are fixed 8-entry arrays; unused entries stay 0.
        let mut goff = [0u32; 8];
        let mut uoff = [0u32; 8];
        let mut doff = [0u32; 8];
        let mut scales = [0u32; 8];
        for i in 0..n_use {
            let local_in_layer = (slots[i] - layer_base) as u64;
            let slot_in_buf = within * self.slots_per_layer as u64 + local_in_layer;
            let base = slot_in_buf * self.slot_bytes as u64;
            if base + self.slot_bytes as u64 > 0x8000_0000u64 {
                return Err("slot offset overflow".into());
            }
            let base = base as u32;
            goff[i] = base + self.slot_gate_off;
            uoff[i] = base + self.slot_up_off;
            doff[i] = base + self.slot_down_off;
            scales[i] = weights[i].to_bits();
        }
        // One fused gate+up+SiLU dispatch for all k experts: grid (ff, k).
        let mut pgu: Vec<u32> = Vec::with_capacity(20);
        pgu.extend_from_slice(&goff);
        pgu.extend_from_slice(&uoff);
        pgu.push(h);
        pgu.push(ff);
        if matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
            pgu.push(slot_tab);
            pgu.push(if lw.gate.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 });
        }
        gu.dispatch(
            self.vk,
            cmd,
            self.set_moe_gu[buf],
            &push_u32s(&pgu),
            [ff, n_use as u32, 1],
        );
        barrier(self.vk, cmd);
        // One fused down dispatch for all k experts -> moe_part[e*hidden + row].
        let mut pdn: Vec<u32> = Vec::with_capacity(20);
        pdn.extend_from_slice(&doff);
        pdn.extend_from_slice(&scales);
        pdn.push(ff);
        pdn.push(h);
        if matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS) {
            pdn.push(slot_tab);
            pdn.push(match lw.down.ty {
                GgmlType::IQ3_XXS => 2u32,
                GgmlType::IQ3_S => 3u32,
                _ => 4u32,
            });
        }
        dn.dispatch(
            self.vk,
            cmd,
            self.set_moe_down[buf],
            &push_u32s(&pdn),
            [dn_gx, n_use as u32, 1],
        );
        barrier(self.vk, cmd);
        // x += sum_e moe_part[e*hidden ..].
        self.kernels.moe_reduce_residual.dispatch(
            self.vk,
            cmd,
            self.set_moe_reduce,
            &push_u32s(&[n_use as u32, h]),
            [h.div_ceil(64), 1, 1],
        );
        barrier(self.vk, cmd);
        }
        // ERNIE-4.5: always-on shared expert FFN on the same ffn_norm input (xn).
        if let Some(sh) = lw.shexp {
            self.append_ffn_gemv(cmd, sh.gate, sh.up, sh.down, sh.ff)?;
        }
        Ok(())
    }

    /// Decode-path dense FFN (dense layer or shared expert): xn -> gate/up ->
    /// silu -> down -> x += out (uses ffn_scratch + moe_part).
    fn append_ffn_gemv(
        &self,
        cmd: vk::CommandBuffer,
        gate: MatRef,
        up: MatRef,
        down: MatRef,
        ff: u32,
    ) -> Result<(), String> {
        let h = self.cfg.hidden;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_dffn_gate, &gate, self.res_tab_word)?;
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_dffn_up, &up, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_dffn_silu, ff);
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_dffn_down, &down, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_part, h);
        barrier(self.vk, cmd);
        Ok(())
    }

    /// Grouped-prefill dense/shared-expert FFN: xn_batch -> gate/up batches ->
    /// silu -> down (into proj_batch) -> x_batch += proj_batch.
    fn append_ffn_gemm_batch(
        &self,
        cmd: vk::CommandBuffer,
        gate: MatRef,
        up: MatRef,
        down: MatRef,
        ff: u32,
        m: u32,
    ) -> Result<(), String> {
        let h = self.cfg.hidden;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_dffn_gate_b, &gate, m, self.res_tab_word)?;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_dffn_up_b, &up, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_silu(self.vk, &self.kernels.silu_mul, cmd, self.set_dffn_silu_b, m * ff);
        barrier(self.vk, cmd);
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_dffn_down_b, &down, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, m * h);
        barrier(self.vk, cmd);
        Ok(())
    }

    fn append_head(&self, cmd: vk::CommandBuffer) -> Result<(), String> {
        let cfg = &self.cfg;
        dispatch_rmsnorm(
            self.vk, &self.kernels.rmsnorm, cmd, self.set_rms_xn,
            cfg.hidden, 1, cfg.hidden, 0, self.out_norm.off_f32, 0, cfg.rms_eps,
        );
        barrier(self.vk, cmd);
        dispatch_gemv(self.vk, &self.kernels, cmd, self.set_lm, &self.out_w, self.res_tab_word)?;
        barrier(self.vk, cmd);
        copy_to_host(
            self.vk,
            cmd,
            &self.logits,
            &self.logits_host,
            cfg.vocab as u64 * 4,
        );
        Ok(())
    }

    fn apply_copies(&self, cmd: vk::CommandBuffer, copies: &[StageCopy]) {
        if copies.is_empty() {
            return;
        }
        // Copies are grouped by arena buffer (gate copies, then up, then down) so each
        // arena needs one vkCmdCopyBuffer with many regions.
        let mut i = 0usize;
        while i < copies.len() {
            let arena = copies[i].arena;
            let dst_buf = copies[i].dst_buf;
            let mut j = i;
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            while j < copies.len() && copies[j].arena == arena && copies[j].dst_buf == dst_buf {
                regions.push(vk::BufferCopy {
                    src_offset: copies[j].src_off,
                    dst_offset: copies[j].dst_off,
                    size: copies[j].size,
                });
                j += 1;
            }
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.arena_bufs[arena].buffer,
                    self.slot_bufs[dst_buf].buffer,
                    &regions,
                );
            }
            i = j;
        }
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
    }

    /// Absolute byte offsets (base, gate, up, down) of a local slot within the slot
    /// buffer that holds `layer` (offsets are relative to that buffer's start).
    /// Copy a batch on the transfer queue: no compute barrier (cross-queue ordering
    /// is handled by timeline semaphores).
    fn apply_copies_transfer(&self, cmd: vk::CommandBuffer, copies: &[StageCopy]) {
        if copies.is_empty() {
            return;
        }
        let mut i = 0usize;
        while i < copies.len() {
            let arena = copies[i].arena;
            let dst_buf = copies[i].dst_buf;
            let mut j = i;
            let mut regions: Vec<vk::BufferCopy> = Vec::new();
            while j < copies.len() && copies[j].arena == arena && copies[j].dst_buf == dst_buf {
                regions.push(vk::BufferCopy {
                    src_offset: copies[j].src_off,
                    dst_offset: copies[j].dst_off,
                    size: copies[j].size,
                });
                j += 1;
            }
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.arena_bufs[arena].buffer,
                    self.slot_bufs[dst_buf].buffer,
                    &regions,
                );
            }
            i = j;
        }
    }

    /// Encode one expert group's grouped FFN compute (gather -> gate/up -> SiLU ->
    /// down -> weighted scatter-add) into `cmd`. `slot` is the local slot index.
    fn encode_expert_group(
        &self,
        cmd: vk::CommandBuffer,
        layer: u32,
        count: u32,
        idx_off: u32,
        slot: u32,
    ) -> Result<(), String> {
        let lw = self.layers[layer as usize];
        let h = self.cfg.hidden;
        let ff = self.cfg.moe_ffn;
        let (_base, goff, uoff, doff) = self.slot_offsets(layer, slot);
        let buf = (layer / self.layers_per_buf) as usize;
        // 16-token tile for large groups (count >= 16): 4 tokens/thread halves W
        // load+dequant work per FMA; smaller groups keep the 8-token kernel.
        let big = count >= self.group16_min;
        let big_q6 = count >= self.group16_q6_min && self.group16_q6;
        let kgu = match lw.gate.ty {
            GgmlType::Q4_K => {
                if big {
                    if self.group16_n64 {
                        &self.kernels.moe_group_gemm_q4k_n64
                    } else {
                        &self.kernels.moe_group_gemm_q4k_16t
                    }
                } else {
                    &self.kernels.moe_group_gemm_q4k
                }
            }
            GgmlType::Q6_K => {
                if big_q6 {
                    if self.group_q6_n64 {
                        &self.kernels.moe_group_gemm_q6k_n64
                    } else {
                        &self.kernels.moe_group_gemm_q6k_16t
                    }
                } else {
                    &self.kernels.moe_group_gemm_q6k
                }
            }
            GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
            GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
            t => return Err(format!("moe gate quant type {} unsupported", t.name())),
        };
        let kdn = match lw.down.ty {
            GgmlType::Q4_K => {
                if big {
                    if self.group16_n64 {
                        &self.kernels.moe_group_gemm_q4k_n64
                    } else {
                        &self.kernels.moe_group_gemm_q4k_16t
                    }
                } else {
                    &self.kernels.moe_group_gemm_q4k
                }
            }
            GgmlType::Q6_K => {
                if big_q6 {
                    if self.group_q6_n64 {
                        &self.kernels.moe_group_gemm_q6k_n64
                    } else {
                        &self.kernels.moe_group_gemm_q6k_16t
                    }
                } else {
                    &self.kernels.moe_group_gemm_q6k
                }
            }
            GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
            GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
            t => return Err(format!("moe down quant type {} unsupported", t.name())),
        };
        // 64-output tiles need half the grid-x tiles of 32-output tiles.
        let n64_gu = (matches!(lw.gate.ty, GgmlType::Q4_K) && big && self.group16_n64)
            || (matches!(lw.gate.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64)
            || matches!(lw.gate.ty, GgmlType::IQ3_XXS);
        let n64_dn = (matches!(lw.down.ty, GgmlType::Q4_K) && big && self.group16_n64)
            || (matches!(lw.down.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64)
            || matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S);
        let gx_gu = if n64_gu { ff.div_ceil(64) } else { ff.div_ceil(32) };
        let gx_dn = if n64_dn { h.div_ceil(64) } else { h.div_ceil(32) };
        // Grid y depends on the tile actually selected for each projection:
        // a 16-token kernel needs ceil(count/16), an 8-token kernel ceil(count/8).
        let tile_gu = match lw.gate.ty {
            GgmlType::Q4_K => big,
            GgmlType::Q6_K => big_q6,
            GgmlType::IQ3_XXS => true,
            _ => false,
        };
        let tile_dn = match lw.down.ty {
            GgmlType::Q4_K => big,
            GgmlType::Q6_K => big_q6,
            GgmlType::IQ3_XXS | GgmlType::IQ3_S => true,
            _ => false,
        };
        let slot_tab = self.slot_tab_word(buf);
        let gy_gu = if tile_gu {
            count.div_ceil(16)
        } else {
            count.div_ceil(8)
        };
        let gy_dn = if tile_dn {
            count.div_ceil(16)
        } else {
            count.div_ceil(8)
        };
        self.kernels.gather_rows.dispatch(
            self.vk,
            cmd,
            self.set_gather,
            &push_u32s(&[h, count, idx_off]),
            [h.div_ceil(256), count, 1],
        );
        barrier(self.vk, cmd);
        let pgate = if lw.gate.ty == GgmlType::IQ3_XXS {
            push_u32s(&[goff, h, ff, count, 2u32, slot_tab])
        } else {
            push_u32s(&[goff, h, ff, count])
        };
        let pup = if lw.up.ty == GgmlType::IQ3_XXS {
            push_u32s(&[uoff, h, ff, count, 2u32, slot_tab])
        } else {
            push_u32s(&[uoff, h, ff, count])
        };
        kgu.dispatch(self.vk, cmd, self.set_ffn_gate[buf], &pgate, [gx_gu, gy_gu, 1]);
        kgu.dispatch(self.vk, cmd, self.set_ffn_up[buf], &pup, [gx_gu, gy_gu, 1]);
        barrier(self.vk, cmd);
        dispatch_silu(
            self.vk,
            &self.kernels.silu_mul,
            cmd,
            self.set_silu_batch,
            count * ff,
        );
        barrier(self.vk, cmd);
        let pdn = if matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
            let ty = if lw.down.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
            push_u32s(&[doff, ff, h, count, ty, slot_tab])
        } else {
            push_u32s(&[doff, ff, h, count])
        };
        kdn.dispatch(self.vk, cmd, self.set_ffn_down[buf], &pdn, [gx_dn, gy_dn, 1]);
        barrier(self.vk, cmd);
        self.kernels.moe_group_accum.dispatch(
            self.vk,
            cmd,
            self.set_accum,
            &push_u32s(&[h, count, idx_off, idx_off]),
            [h.div_ceil(256), count, 1],
        );
        barrier(self.vk, cmd);
        Ok(())
    }

    /// Encode the final-layer head for a grouped chunk: RMSNorm of the last row +
    /// lm_head GEMV + logits copy.
    fn encode_last_head(&self, cmd: vk::CommandBuffer, m: u32) -> Result<(), String> {
        let cfg = &self.cfg;
        let h = cfg.hidden;
        dispatch_rmsnorm(
            self.vk,
            &self.kernels.rmsnorm,
            cmd,
            self.set_rms_last,
            h,
            1,
            h,
            (m - 1) * h,
            self.out_norm.off_f32,
            0,
            cfg.rms_eps,
        );
        barrier(self.vk, cmd);
        dispatch_gemv(
            self.vk,
            &self.kernels,
            cmd,
            self.set_lm_batch,
            &self.out_w,
            self.res_tab_word,
        )?;
        barrier(self.vk, cmd);
        copy_to_host(
            self.vk,
            cmd,
            &self.logits,
            &self.logits_host,
            cfg.vocab as u64 * 4,
        );
        Ok(())
    }

    /// Word offset of the IQ lookup tables at the end of slot buffer `buf`.
    fn slot_tab_word(&self, buf: usize) -> u32 {
        let layers_in_buf =
            self.layers_per_buf.min(self.cfg.n_layers - (buf as u32) * self.layers_per_buf);
        let bytes = layers_in_buf as u64 * self.slots_per_layer as u64 * self.slot_bytes as u64;
        (bytes / 4) as u32
    }

    /// Dequantize one quantized row into `out` (embedding lookup), for all quant
    /// types supported by the resident-weight dequant kernels.
    #[allow(clippy::too_many_arguments)]
    fn dispatch_deq_row(
        &self,
        cmd: vk::CommandBuffer,
        ty: GgmlType,
        w_off: u32,
        out_off: u32,
        n: u32,
        set: vk::DescriptorSet,
        tab: u32,
    ) -> Result<(), String> {
        let push = match ty {
            GgmlType::Q4_K => {
                self.kernels.deq_q4k.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[w_off, out_off, n]),
                    [n / 256, 1, 1],
                );
                return Ok(());
            }
            GgmlType::Q6_K => {
                self.kernels.deq_q6k.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[w_off, out_off, n]),
                    [n / 256, 1, 1],
                );
                return Ok(());
            }
            GgmlType::Q5_K => push_u32s(&[w_off, out_off, n, tab]),
            t if super::iq_ty_code(t).is_some() => {
                push_u32s(&[w_off, out_off, n, super::iq_ty_code(t).unwrap(), tab])
            }
            t => return Err(format!("dequant row: unsupported quant type {}", t.name())),
        };
        let k = match ty {
            GgmlType::Q5_K => &self.kernels.deq_q5k,
            _ => &self.kernels.deq_iq,
        };
        k.dispatch(self.vk, cmd, set, &push, [n / 256, 1, 1]);
        Ok(())
    }

    fn slot_offsets(&self, layer: u32, slot_local: u32) -> (u32, u32, u32, u32) {
        let within = (layer % self.layers_per_buf) as u64;
        let slot_in_buf = within * self.slots_per_layer as u64 + slot_local as u64;
        let base = (slot_in_buf * self.slot_bytes as u64) as u32;
        (
            base,
            base + self.slot_gate_off,
            base + self.slot_up_off,
            base + self.slot_down_off,
        )
    }

    /// Pick a slot for expert `e` in `layer` for the grouped prefill: existing slot
    /// (hit) or victim (prefer not needed by the rest of this chunk, then
    /// non-protected, then LRU). Returns (local slot, hit).
    fn resolve_group_slot(&mut self, layer: u32, e: u32, remaining: &[bool]) -> (u32, bool) {
        let li = layer as usize;
        let per = self.slots_per_layer as usize;
        for s in 0..per {
            if self.layer_owner[li][s] == e {
                self.layer_last[li][s] = self.tick;
                self.tick += 1;
                return (s as u32, true);
            }
        }
        let has_hot = !self.hot_rank.is_empty();
        let mut best: Option<(u8, u64, usize)> = None;
        for s in 0..per {
            let oe = self.layer_owner[li][s];
            let needed =
                oe != u32::MAX && (oe as usize) < remaining.len() && remaining[oe as usize];
            let prot =
                has_hot && oe != u32::MAX && self.hot_rank[li][oe as usize] < self.slots_per_layer;
            let cat = (if needed { 2u8 } else { 0u8 }) + (if prot { 1u8 } else { 0u8 });
            let last = self.layer_last[li][s];
            let key = (cat, last, s);
            if best.map(|b| (key.0, key.1) < (b.0, b.1)).unwrap_or(true) {
                best = Some(key);
            }
        }
        let s = best.map(|b| b.2).unwrap_or(0);
        self.layer_owner[li][s] = e;
        self.layer_last[li][s] = self.tick;
        self.tick += 1;
        (s as u32, false)
    }

    /// ComputeÃ¢â€ â€™transfer barrier so a copy can overwrite a slot that earlier
    /// dispatches in this command buffer read from.
    fn barrier_compute_to_transfer(&self, cmd: vk::CommandBuffer) {
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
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
        }
    }

    /// Batched attention block + FFN norm + router GEMM + router logits copy for a
    /// chunk of `m` tokens starting at `base_pos`. Uses the dense-style batched
    /// kernels (rmsnorm/gemm/qk-norm-rope/kv-store/attn-prefill) on the [m][*] scratch
    /// buffers.
    /// Env-gated profiling: finish/submit the current stage command buffer, add its
    /// GPU time to stage `idx`, then start a fresh command buffer.
    fn prof_split(&mut self, cmd: vk::CommandBuffer, idx: usize, on: bool) {
        if !on {
            return;
        }
        self.vk.end_cmd(cmd);
        let tw = Instant::now();
        self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
        self.prof_stage_ns[idx] += tw.elapsed().as_nanos() as u64;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
    }

    fn append_group_pre_attn(
        &mut self,
        cmd: vk::CommandBuffer,
        layer: u32,
        base_pos: u32,
        m: u32,
    ) -> Result<(), String> {
        let prof_attn = std::env::var("INF_MOE_PROF_ATTN").is_ok();
        let cfg = self.cfg.clone();
        let lw = self.layers[layer as usize];
        let h = cfg.hidden;
        let hd = cfg.head_dim;
        let eps = cfg.rms_eps;
        let theta = cfg.rope_theta;
        let mb = self.max_blocks;
        dispatch_rmsnorm(
            self.vk,
            &self.kernels.rmsnorm,
            cmd,
            self.set_rms_xn_batch,
            h,
            m,
            h,
            0,
            lw.attn_norm.off_f32,
            0,
            eps,
        );
        barrier(self.vk, cmd);
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_gemm_q, &lw.q, m, self.res_tab_word)?;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_gemm_k, &lw.k, m, self.res_tab_word)?;
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_gemm_v, &lw.v, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        self.prof_split(cmd, 0, prof_attn);
        if cfg.rope_norm_style {
            for (set, nh) in [(self.set_rope_qb, cfg.n_heads), (self.set_rope_kb, cfg.n_kv_heads)] {
                self.kernels.rope_norm.dispatch(
                    self.vk,
                    cmd,
                    set,
                    &push_u32s(&[
                        nh,
                        hd,
                        base_pos,
                        theta.to_bits(),
                        m,
                        self.yarn.factor.to_bits(),
                        self.yarn.low.to_bits(),
                        self.yarn.high.to_bits(),
                        self.yarn.attn_factor.to_bits(),
                    ]),
                    [m * nh, 1, 1],
                );
            }
        } else {
            self.kernels.qk_norm_rope.dispatch(
                self.vk,
                cmd,
                self.set_qk_norm_rope_batch,
                &push_u32s(&[
                    base_pos,
                    theta.to_bits(),
                    eps.to_bits(),
                    lw.q_norm.map(|n| n.off_f32).unwrap_or(0),
                    lw.k_norm.map(|n| n.off_f32).unwrap_or(0),
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    self.yarn.factor.to_bits(),
                    self.yarn.low.to_bits(),
                    self.yarn.high.to_bits(),
                    self.yarn.attn_factor.to_bits(),
                ]),
                [cfg.n_heads + cfg.n_kv_heads, m, 1],
            );
        }
        barrier(self.vk, cmd);
        let kvs = match self.kv {
            KvFormat::F16 => &self.kernels.kv_store_both_f16,
            KvFormat::Q8 => &self.kernels.kv_store_both_q8,
            KvFormat::Q4 => &self.kernels.kv_store_both_q4,
        };
        kvs.dispatch(
            self.vk,
            cmd,
            self.set_kv_both_batch,
            &push_u32s(&[layer, base_pos, m, cfg.n_kv_heads, hd, mb]),
            [m * cfg.n_kv_heads, 1, 1],
        );
        barrier(self.vk, cmd);
        self.prof_split(cmd, 1, prof_attn);
        if self.attn_gqa && matches!(self.kv, KvFormat::Q8) && hd == 128 {
            // 4 q-heads per WG share one K/V load+unpack; grid.x = kv-head groups.
            let ratio = cfg.n_heads / cfg.n_kv_heads;
            let gpk = ratio.div_ceil(4);
            self.kernels.attn_prefill_gqa_q8.dispatch(
                self.vk,
                cmd,
                self.set_attn_prefill_batch,
                &push_u32s(&[
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    base_pos,
                    m,
                    layer,
                    mb,
                    0,
                ]),
                [cfg.n_kv_heads * gpk, m, 1],
            );
        } else {
            let ka = match self.kv {
                KvFormat::F16 => &self.kernels.attn_prefill_f16,
                KvFormat::Q8 => &self.kernels.attn_prefill_q8,
                KvFormat::Q4 => &self.kernels.attn_prefill_q4,
            };
            ka.dispatch(
                self.vk,
                cmd,
                self.set_attn_prefill_batch,
                &push_u32s(&[
                    cfg.n_heads,
                    cfg.n_kv_heads,
                    hd,
                    base_pos,
                    m,
                    layer,
                    mb,
                    0,
                ]),
                [cfg.n_heads, m, 1],
            );
        }
        barrier(self.vk, cmd);
        self.prof_split(cmd, 2, prof_attn);
        dispatch_gemm(self.vk, &self.kernels, cmd, self.set_gemm_o, &lw.o, m, self.res_tab_word)?;
        barrier(self.vk, cmd);
        dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_proj, m * h);
        barrier(self.vk, cmd);
        self.prof_split(cmd, 3, prof_attn);
        dispatch_rmsnorm(
            self.vk,
            &self.kernels.rmsnorm,
            cmd,
            self.set_rms_xn_batch,
            h,
            m,
            h,
            0,
            lw.ffn_norm.off_f32,
            0,
            eps,
        );
        barrier(self.vk, cmd);
        if lw.is_moe {
            self.kernels.gemm_f32.dispatch(
                self.vk,
                cmd,
                self.set_router_batch,
                &push_u32s(&[
                    lw.router.w_off_f32,
                    lw.router.in_dim,
                    lw.router.out_dim,
                    m,
                ]),
                [lw.router.out_dim.div_ceil(16), m.div_ceil(16), 1],
            );
            barrier(self.vk, cmd);
            copy_to_host(
                self.vk,
                cmd,
                &self.router_logits_batch,
                &self.router_host_batch,
                m as u64 * cfg.n_experts as u64 * 4,
            );
        }
        self.prof_split(cmd, 4, prof_attn);
        Ok(())
    }

    /// Grouped/chunked prefill of one chunk (`m <= chunk` tokens) starting at
    /// `self.pos`: batched attention + router, then host top-k over all tokens and
    /// per-expert grouped GEMMs (each touched expert is loaded at most once per layer
    /// and reused across all tokens routed to it). If `want_logits`, the last token's
    /// logits are copied to the host logits buffer.
    fn prefill_grouped_chunk(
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
        if m > self.chunk.max(1) {
            return Err(format!("chunk of {m} exceeds prefill capacity {}", self.chunk));
        }
        let base_pos = self.pos;
        if base_pos + m > self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        let t0 = Instant::now();
        let mut gpu_ns: u64 = 0;
        // INF_MOE_PROF=1 splits each layer's submit into FFN / attention+router to
        // measure the prefill stage breakdown (slightly more syncs; same math).
        let prof = std::env::var("INF_MOE_PROF").is_ok();
        let prof_attn = std::env::var("INF_MOE_PROF_ATTN").is_ok();
        if prof_attn {
            self.prof_stage_ns = [0; 6];
        }
        let bytes0 = self.stats.bytes_uploaded;
        let mut attn_ns: u64 = 0;
        let mut ffn_ns: u64 = 0;
        let cmd = self.cmd;
        let h = cfg.hidden;
        let ff = cfg.moe_ffn;
        let ne = cfg.n_experts as usize;
        let n_use = cfg.n_experts_used as usize;

        // embed all chunk tokens into x_batch, then layer 0 attention/router
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        for (t, &token) in tokens.iter().enumerate() {
            if token >= cfg.vocab {
                return Err(format!("token id {token} >= vocab {}", cfg.vocab));
            }
            self.dispatch_deq_row(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + token * rb,
                t as u32 * h,
                h,
                self.set_deq_batch,
                self.res_tab_word,
            )?;
        }
        barrier(self.vk, cmd);
        self.append_group_pre_attn(cmd, 0, base_pos, m)?;
        self.vk.end_cmd(cmd);
        {
            let tw = Instant::now();
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            let dt = tw.elapsed().as_nanos() as u64;
            gpu_ns += dt;
            attn_ns += dt;
        }
        let mut router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);

        for layer in 0..cfg.n_layers {
            // host top-k over all tokens, group by expert
            let mut groups: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
            let calib_base = layer as usize * ne;
            for t in 0..m as usize {
                let (ids, ws) = topk_softmax(&router[t * ne..(t + 1) * ne], n_use)?;
                if let Some(c) = self.calib.as_mut() {
                    for &e in &ids {
                        c[calib_base + (e as usize).min(ne - 1)] += 1;
                    }
                }
                if self.trace.is_some() {
                    self.trace_route("prefill", base_pos + t as u32, layer, &ids);
                }
                for (k, &e) in ids.iter().enumerate() {
                    groups[e as usize].push((t as u32, ws[k]));
                }
            }
            // write per-expert token index / weight tables into the host-visible buffers
            let mut starts = vec![0u32; ne];
            let mut idx_pos = 0usize;
            for e in 0..ne {
                starts[e] = idx_pos as u32;
                for &(t, w) in &groups[e] {
                    unsafe {
                        *(self.grp_idx_ptr as *mut u32).add(idx_pos) = t;
                        *(self.grp_w_ptr as *mut f32).add(idx_pos) = w;
                    }
                    idx_pos += 1;
                }
            }
            let mut remaining = vec![false; ne];
            for e in 0..ne {
                remaining[e] = !groups[e].is_empty();
            }
            // Process order: experts already cached in slots are computed first
            // (while their slots still hold them, so they never need reloading),
            // coldest-first within each class, so the most-used misses are loaded
            // last and remain resident for the decode tokens that follow.
            let per = self.slots_per_layer as usize;
            let li = layer as usize;
            let cached: Vec<bool> = (0..ne)
                .map(|e| {
                    let eu = e as u32;
                    (0..per).any(|s| self.layer_owner[li][s] == eu)
                })
                .collect();
            let mut order: Vec<usize> = (0..ne).filter(|&e| !groups[e].is_empty()).collect();
            order.sort_by_key(|&e| (!cached[e] as u8, groups[e].len(), e));

            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            for e in order {
                let count = groups[e].len() as u32;
                remaining[e] = false;
                let lw = self.layers[layer as usize];
                let (slot, hit) = self.resolve_group_slot(layer, e as u32, &remaining);
                if hit {
                    self.stats.hits += count as u64;
                } else {
                    self.stats.misses += count as u64;
                }
                let (base, goff, uoff, doff) = self.slot_offsets(layer, slot);
                let buf = (layer / self.layers_per_buf) as usize;
                if !hit {
                    let copies = [
                        StageCopy {
                            arena: lw.gate.arena_idx,
                            dst_buf: buf,
                            src_off: e as u64 * lw.gate.expert_bytes,
                            dst_off: (base + self.slot_gate_off) as u64,
                            size: lw.gate.expert_bytes,
                        },
                        StageCopy {
                            arena: lw.up.arena_idx,
                            dst_buf: buf,
                            src_off: e as u64 * lw.up.expert_bytes,
                            dst_off: (base + self.slot_up_off) as u64,
                            size: lw.up.expert_bytes,
                        },
                        StageCopy {
                            arena: lw.down.arena_idx,
                            dst_buf: buf,
                            src_off: e as u64 * lw.down.expert_bytes,
                            dst_off: (base + self.slot_down_off) as u64,
                            size: lw.down.expert_bytes,
                        },
                    ];
                    self.stats.bytes_uploaded +=
                        lw.gate.expert_bytes + lw.up.expert_bytes + lw.down.expert_bytes;
                    self.barrier_compute_to_transfer(cmd);
                    self.apply_copies(cmd, &copies);
                }
                let big = count >= self.group16_min;
                let big_q6 = count >= self.group16_q6_min && self.group16_q6;
                let kgu = match lw.gate.ty {
                    GgmlType::Q4_K => {
                        if big {
                            if self.group16_n64 {
                                &self.kernels.moe_group_gemm_q4k_n64
                            } else {
                                &self.kernels.moe_group_gemm_q4k_16t
                            }
                        } else {
                            &self.kernels.moe_group_gemm_q4k
                        }
                    }
                    GgmlType::Q6_K => {
                        if big_q6 {
                            if self.group_q6_n64 {
                                &self.kernels.moe_group_gemm_q6k_n64
                            } else {
                                &self.kernels.moe_group_gemm_q6k_16t
                            }
                        } else {
                            &self.kernels.moe_group_gemm_q6k
                        }
                    }
                    GgmlType::IQ3_XXS => &self.kernels.gemm_iq_n64,
                    t => return Err(format!("moe gate quant type {} unsupported", t.name())),
                };
                let kdn = match lw.down.ty {
                    GgmlType::Q4_K => {
                        if big {
                            if self.group16_n64 {
                                &self.kernels.moe_group_gemm_q4k_n64
                            } else {
                                &self.kernels.moe_group_gemm_q4k_16t
                            }
                        } else {
                            &self.kernels.moe_group_gemm_q4k
                        }
                    }
                    GgmlType::Q6_K => {
                        if big_q6 {
                            if self.group_q6_n64 {
                                &self.kernels.moe_group_gemm_q6k_n64
                            } else {
                                &self.kernels.moe_group_gemm_q6k_16t
                            }
                        } else {
                            &self.kernels.moe_group_gemm_q6k
                        }
                    }
                    GgmlType::IQ3_XXS | GgmlType::IQ3_S => &self.kernels.gemm_iq_n64,
                    t => return Err(format!("moe down quant type {} unsupported", t.name())),
                };
                let n64_gu = (matches!(lw.gate.ty, GgmlType::Q4_K) && big && self.group16_n64)
                    || (matches!(lw.gate.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64)
                    || matches!(lw.gate.ty, GgmlType::IQ3_XXS);
                let n64_dn = (matches!(lw.down.ty, GgmlType::Q4_K) && big && self.group16_n64)
                    || (matches!(lw.down.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64)
                    || matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S);
                let gx_gu = if n64_gu { ff.div_ceil(64) } else { ff.div_ceil(32) };
                let gx_dn = if n64_dn { h.div_ceil(64) } else { h.div_ceil(32) };
                let tile_gu = match lw.gate.ty {
                    GgmlType::Q4_K => big,
                    GgmlType::Q6_K => big_q6,
                    GgmlType::IQ3_XXS => true,
                    _ => false,
                };
                let tile_dn = match lw.down.ty {
                    GgmlType::Q4_K => big,
                    GgmlType::Q6_K => big_q6,
                    GgmlType::IQ3_XXS | GgmlType::IQ3_S => true,
                    _ => false,
                };
                let slot_tab = self.slot_tab_word(buf);
                let gy_gu = if tile_gu {
                    count.div_ceil(16)
                } else {
                    count.div_ceil(8)
                };
                let gy_dn = if tile_dn {
                    count.div_ceil(16)
                } else {
                    count.div_ceil(8)
                };
                let idx_off = starts[e];
                self.kernels.gather_rows.dispatch(
                    self.vk,
                    cmd,
                    self.set_gather,
                    &push_u32s(&[h, count, idx_off]),
                    [h.div_ceil(256), count, 1],
                );
                barrier(self.vk, cmd);
                let pgate = if lw.gate.ty == GgmlType::IQ3_XXS {
                    push_u32s(&[goff, h, ff, count, 2u32, slot_tab])
                } else {
                    push_u32s(&[goff, h, ff, count])
                };
                let pup = if lw.up.ty == GgmlType::IQ3_XXS {
                    push_u32s(&[uoff, h, ff, count, 2u32, slot_tab])
                } else {
                    push_u32s(&[uoff, h, ff, count])
                };
                kgu.dispatch(self.vk, cmd, self.set_ffn_gate[buf], &pgate, [gx_gu, gy_gu, 1]);
                kgu.dispatch(self.vk, cmd, self.set_ffn_up[buf], &pup, [gx_gu, gy_gu, 1]);
                barrier(self.vk, cmd);
                dispatch_silu(
                    self.vk,
                    &self.kernels.silu_mul,
                    cmd,
                    self.set_silu_batch,
                    count * ff,
                );
                barrier(self.vk, cmd);
                let pdn = if matches!(lw.down.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                    let ty = if lw.down.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
                    push_u32s(&[doff, ff, h, count, ty, slot_tab])
                } else {
                    push_u32s(&[doff, ff, h, count])
                };
                kdn.dispatch(self.vk, cmd, self.set_ffn_down[buf], &pdn, [gx_dn, gy_dn, 1]);
                barrier(self.vk, cmd);
                self.kernels.moe_group_accum.dispatch(
                    self.vk,
                    cmd,
                    self.set_accum,
                    &push_u32s(&[h, count, idx_off, idx_off]),
                    [h.div_ceil(256), count, 1],
                );
                barrier(self.vk, cmd);
            }

            if prof {
                // End the FFN-only command buffer here and account its GPU time.
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                let dt = tw.elapsed().as_nanos() as u64;
                ffn_ns += dt;
                gpu_ns += dt;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
            }
            if layer + 1 == cfg.n_layers {
                if capture_logits {
                    dispatch_rmsnorm(
                        self.vk,
                        &self.kernels.rmsnorm,
                        cmd,
                        self.set_rms_last,
                        h,
                        m,
                        h,
                        0,
                        self.out_norm.off_f32,
                        0,
                        cfg.rms_eps,
                    );
                    barrier(self.vk, cmd);
                    dispatch_gemm(
                        self.vk,
                        &self.kernels,
                        cmd,
                        self.set_head_cap,
                        &self.out_w,
                        m,
                        self.res_tab_word,
                    )?;
                    barrier(self.vk, cmd);
                    copy_to_host(
                        self.vk,
                        cmd,
                        &self.logits_cap,
                        &self.logits_cap_host,
                        m as u64 * cfg.vocab as u64 * 4,
                    );
                } else if want_logits {
                    dispatch_rmsnorm(
                        self.vk,
                        &self.kernels.rmsnorm,
                        cmd,
                        self.set_rms_last,
                        h,
                        1,
                        h,
                        (m - 1) * h,
                        self.out_norm.off_f32,
                        0,
                        cfg.rms_eps,
                    );
                    barrier(self.vk, cmd);
                    dispatch_gemv(
                        self.vk,
                        &self.kernels,
                        cmd,
                        self.set_lm_batch,
                        &self.out_w,
                        self.res_tab_word,
                    )?;
                    barrier(self.vk, cmd);
                    copy_to_host(
                        self.vk,
                        cmd,
                        &self.logits,
                        &self.logits_host,
                        cfg.vocab as u64 * 4,
                    );
                }
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                let dt = tw.elapsed().as_nanos() as u64;
                gpu_ns += dt;
                if prof {
                    attn_ns += dt;
                }
            } else {
                self.append_group_pre_attn(cmd, layer + 1, base_pos, m)?;
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                let dt = tw.elapsed().as_nanos() as u64;
                gpu_ns += dt;
                if prof {
                    attn_ns += dt;
                }
                router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);
            }
        }
        if prof {
            let chunk_bytes = self.stats.bytes_uploaded - bytes0;
            eprintln!(
                "[moe-prof] chunk m={} x {} layers: attn+router {:.1} ms, ffn(+copies) {:.1} ms; uploaded {:.0} MB (dma@6.7GB/s ~{:.0} ms)",
                m,
                cfg.n_layers,
                attn_ns as f64 / 1e6,
                ffn_ns as f64 / 1e6,
                chunk_bytes as f64 / 1e6,
                chunk_bytes as f64 / 6.7e9 * 1000.0
            );
        }
        if prof_attn {
            let s = self.prof_stage_ns;
            eprintln!(
                "[moe-prof] attn stages total (ms): norm+qkv {:.1}, rope+kv {:.1}, attn_prefill {:.1}, o+add {:.1}, ffn_norm+router+copy {:.1}",
                s[0] as f64 / 1e6,
                s[1] as f64 / 1e6,
                s[2] as f64 / 1e6,
                s[3] as f64 / 1e6,
                s[4] as f64 / 1e6
            );
        }

        self.pos += m;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += m as u64;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

    /// Resolve slots for this layer's experts (per-layer LRU eviction) and stage any
    /// misses from the GGUF mmap into the host staging buffer. Returns the slot per
    /// expert and the staged copy list. (No CPU-share; used by prefill paths.)
    fn resolve_and_stage(
        &mut self,
        layer: u32,
        expert_ids: &[u32],
        weights: &[f32],
    ) -> Result<(Vec<u32>, Vec<StageCopy>), String> {
        let (slots, copies, _) = self.resolve_and_stage_ex(layer, expert_ids, weights, false)?;
        Ok((slots, copies))
    }

    /// `resolve_and_stage` with optional CPU-share of misses (round 25): when
    /// `allow_cpu` and the layer's expert types have CPU kernels, misses are
    /// returned with `slots[i] = u32::MAX`, `cpu_mask[i] = true`, and are NOT
    /// staged/uploaded (the caller computes them on the CPU pool). Hits always
    /// stay on the GPU; CPU-assigned misses are counted as cache misses.
    fn resolve_and_stage_ex(
        &mut self,
        layer: u32,
        expert_ids: &[u32],
        weights: &[f32],
        allow_cpu: bool,
    ) -> Result<(Vec<u32>, Vec<StageCopy>, Vec<bool>), String> {
        let _ = weights;
        let n = expert_ids.len();
        let li = layer as usize;
        let per = self.slots_per_layer as usize;
        let layer_base = layer * self.slots_per_layer;
        let mut slots_used = vec![u32::MAX; n];
        let mut cpu_mask = vec![false; n];
        let mut miss_idx: Vec<usize> = Vec::new();
        for (i, &e) in expert_ids.iter().enumerate() {
            let mut found: Option<usize> = None;
            for s in 0..per {
                if self.layer_owner[li][s] == e {
                    found = Some(s);
                    break;
                }
            }
            if let Some(s) = found {
                self.layer_last[li][s] = self.tick;
                self.tick += 1;
                self.stats.hits += 1;
                slots_used[i] = layer_base + s as u32;
            } else {
                miss_idx.push(i);
            }
        }
        let min_cpu = std::env::var("INF_CPU_SHARE_MIN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2);
        let max_cpu = std::env::var("INF_CPU_SHARE_MAX")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(1);
        let lw = self.layers[li];
        let layer_cpu_ok = allow_cpu
            && self.cpu_share > 0
            && lw.is_moe
            && crate::cpu_share::expert_supported(lw.gate.ty, lw.up.ty, lw.down.ty)
            && lw.gate.in_dim == self.cfg.hidden
            && lw.up.in_dim == self.cfg.hidden
            && lw.gate.out_dim == self.cfg.moe_ffn
            && lw.up.out_dim == self.cfg.moe_ffn
            && lw.down.in_dim == self.cfg.moe_ffn
            && lw.down.out_dim == self.cfg.hidden;
        let mut cpu_take = 0usize;
        if layer_cpu_ok && miss_idx.len() >= min_cpu {
            cpu_take = miss_idx.len().min(max_cpu);
            for &i in &miss_idx[..cpu_take] {
                cpu_mask[i] = true;
                self.stats.cpu_experts += 1;
                self.stats.misses += 1;
            }
        }
        let mut misses: Vec<(u32, u32)> = Vec::new(); // (expert, slot)
        for &i in &miss_idx[cpu_take..] {
            let e = expert_ids[i];
            // victim: least recently used slot not holding a current-batch expert.
            // With a calibrated profile, non-protected experts are evicted first;
            // protected (hot) experts are evicted only if every candidate is hot.
            let has_hot = !self.hot_rank.is_empty();
            let protect_n = self
                .protect_override
                .unwrap_or((self.slots_per_layer / 8).max(2));
            let mut victim_pref: Option<(usize, u64)> = None;
            let mut victim_any: Option<(usize, u64)> = None;
            for s in 0..per {
                let oe = self.layer_owner[li][s];
                if oe != u32::MAX && expert_ids.contains(&oe) {
                    continue;
                }
                let last = self.layer_last[li][s];
                let protected = has_hot
                    && oe != u32::MAX
                    && self.hot_rank[li][oe as usize] < protect_n;
                if !protected && victim_pref.map(|(_, bl)| last < bl).unwrap_or(true) {
                    victim_pref = Some((s, last));
                }
                if victim_any.map(|(_, bl)| last < bl).unwrap_or(true) {
                    victim_any = Some((s, last));
                }
            }
            let s = victim_pref
                .or(victim_any)
                .ok_or("no evictable expert slot in layer partition")?
                .0;
            self.layer_owner[li][s] = e;
            self.layer_last[li][s] = self.tick;
            self.tick += 1;
            self.stats.misses += 1;
            let slot = layer_base + s as u32;
            slots_used[i] = slot;
            misses.push((e, slot));
        }
        let mut copies = Vec::with_capacity(misses.len() * 3);
        if !misses.is_empty() {
            let lw = self.layers[li];
            let dst_buf = (layer / self.layers_per_buf) as usize;
            let within = (layer % self.layers_per_buf) as u64;
            let mut bytes = 0u64;
            // Group by arena (all gate copies, then up, then down) so each arena
            // buffer needs a single vkCmdCopyBuffer with multiple regions.
            for (loc, sub_off) in [
                (lw.gate, self.slot_gate_off as u64),
                (lw.up, self.slot_up_off as u64),
                (lw.down, self.slot_down_off as u64),
            ] {
                for &(e, slot) in &misses {
                    let local_in_layer = (slot - layer * self.slots_per_layer) as u64;
                    let slot_in_buf = within * self.slots_per_layer as u64 + local_in_layer;
                    let slot_base = slot_in_buf * self.slot_bytes as u64;
                    copies.push(StageCopy {
                        arena: loc.arena_idx,
                        dst_buf,
                        src_off: e as u64 * loc.expert_bytes,
                        dst_off: slot_base + sub_off,
                        size: loc.expert_bytes,
                    });
                    bytes += loc.expert_bytes;
                }
            }
            self.stats.bytes_uploaded += bytes;
        }
        Ok((slots_used, copies, cpu_mask))
    }

    /// ERNIE-4.5-MoE token decode: dense layer 0 with IQ4_XS FFN, then 27 MoE
    /// layers (64 experts top-6 + IQ2_S q/k, Q4_K v, IQ3_S o, IQ3_S gate/up,
    /// IQ4_XS down, always-on Q5_K/Q8_0 shared expert, router bias, NORM RoPE).
    /// Sequential per layer (no overlap pipeline); same math as the grouped path.
    /// Round 25: ERNIE-4.5-MoE decode with CPU-share of missed experts.
    /// Same per-layer pipeline as the Qwen3 CPU-share path; ERNIE routing uses
    /// per-layer bias (`route`) and its MoE layers carry an always-on GPU shared
    /// expert (inside `append_ffn`). Leading dense layers (layer 0) run first.
    fn decode_token_ernie_cpu_share(
        &mut self,
        token: u32,
        want_logits: bool,
    ) -> Result<(), String> {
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
        let t0 = Instant::now();
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;
        let h = cfg.hidden as usize;
        let ff = cfg.moe_ffn;
        let poll = self.poll_on;
        let mut gpu_ns: u64 = 0;
        let mut cpu_ns: u64 = 0;
        let bytes0 = self.stats.bytes_uploaded;
        macro_rules! submit_cmd {
            () => {{
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                if poll {
                    let seq = self.poll_seq;
                    self.vk.submit_poll_wait(
                        self.vk.compute.handle,
                        cmd,
                        self.fence,
                        self.poll_marker_ptr,
                        seq,
                    );
                } else {
                    self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                }
                gpu_ns += tw.elapsed().as_nanos() as u64;
            }};
        }
        let first_moe = (0..n_layers as usize)
            .find(|&l| self.layers[l].is_moe)
            .ok_or("ERNIE decode: no MoE layer")? as u32;
        // Embed + leading dense layers (with pre-attn between) + first MoE pre-attn.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        for l in 0..first_moe {
            let lw = self.layers[l as usize];
            if !lw.is_moe {
                let dg = lw.dense_gate.ok_or("ERNIE dense layer missing ffn_gate")?;
                let du = lw.dense_up.ok_or("ERNIE dense layer missing ffn_up")?;
                let dd = lw.dense_down.ok_or("ERNIE dense layer missing ffn_down")?;
                self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
            }
            self.append_pre_attn(cmd, l + 1, pos)?;
        }
        submit_cmd!();
        let mut router = self.read_router();
        let mut xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);

        for layer in first_moe..n_layers {
            let lw = self.layers[layer as usize];
            if !lw.is_moe {
                continue;
            }
            let (ids, ws) = self.route(layer, &router)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            let (slots, copies, cpu_mask) =
                self.resolve_and_stage_ex(layer, &ids, &ws, true)?;
            let mut gpu_slots: Vec<u32> = Vec::new();
            let mut gpu_ws: Vec<f32> = Vec::new();
            let mut cpu_idx: Vec<usize> = Vec::new();
            for i in 0..ids.len() {
                if cpu_mask[i] {
                    cpu_idx.push(i);
                } else {
                    gpu_slots.push(slots[i]);
                    gpu_ws.push(ws[i]);
                }
            }
            let last = layer + 1 == n_layers;
            if cpu_idx.is_empty() {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.apply_copies(cmd, &copies);
                self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
                if !last {
                    self.append_pre_attn(cmd, layer + 1, pos)?;
                } else if want_logits {
                    self.append_head(cmd)?;
                }
                submit_cmd!();
                if !last {
                    router = self.read_router();
                    xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
                }
                continue;
            }
            let ncpu = cpu_idx.len();
            let ff_us = ff as usize;
            let mut acts = vec![0f32; ncpu * ff_us];
            let mut jobs_out = vec![0f32; ncpu * h];
            let mut cpu_ws: Vec<f32> = Vec::with_capacity(ncpu);
            let nthreads = self.cpu_pool.as_ref().map(|p| p.threads()).unwrap_or(1);
            let chunks = nthreads.div_ceil(ncpu).clamp(1, 8) as u32;
            let mut gp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut up_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut dp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            for &i in &cpu_idx {
                let e = ids[i];
                cpu_ws.push(ws[i]);
                let g_off = (e as u64 * lw.gate.expert_bytes) as usize;
                let u_off = (e as u64 * lw.up.expert_bytes) as usize;
                let d_off = (e as u64 * lw.down.expert_bytes) as usize;
                gp_v.push(unsafe { self.arena_ptrs[lw.gate.arena_idx].add(g_off) } as *const u8);
                up_v.push(unsafe { self.arena_ptrs[lw.up.arena_idx].add(u_off) } as *const u8);
                dp_v.push(unsafe { self.arena_ptrs[lw.down.arena_idx].add(d_off) } as *const u8);
            }
            let mut t1: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (ff + chunks - 1) / chunks;
                    let rs = (c * per).min(ff);
                    let re = ((c + 1) * per).min(ff);
                    if rs >= re {
                        continue;
                    }
                    t1.push(crate::cpu_share::CpuTask::GateUp {
                        gate: gp_v[j],
                        up: up_v[j],
                        gate_ty: lw.gate.ty,
                        up_ty: lw.up.ty,
                        h: cfg.hidden,
                        x: xn.as_ptr(),
                        act: unsafe { acts.as_mut_ptr().add(j * ff_us) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            let mut t2: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (cfg.hidden + chunks - 1) / chunks;
                    let rs = (c * per).min(cfg.hidden);
                    let re = ((c + 1) * per).min(cfg.hidden);
                    if rs >= re {
                        continue;
                    }
                    t2.push(crate::cpu_share::CpuTask::Down {
                        down: dp_v[j],
                        down_ty: lw.down.ty,
                        ff,
                        act: unsafe { acts.as_ptr().add(j * ff_us) },
                        out: unsafe { jobs_out.as_mut_ptr().add(j * h) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            // Phase A: GPU FFN (cached/uploaded experts + shared expert) async.
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
            self.vk.end_cmd(cmd);
            self.vk.submit_timeline(
                self.vk.compute.handle,
                cmd,
                None,
                None,
                self.fence,
            );
            let tc = Instant::now();
            {
                let pool = self
                    .cpu_pool
                    .as_mut()
                    .ok_or("cpu-share pool missing during ERNIE decode")?;
                pool.run(t1);
                pool.run(t2);
            }
            cpu_ns += tc.elapsed().as_nanos() as u64;
            let tw = Instant::now();
            self.vk.wait_fence(self.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            let mut partial = vec![0f32; h];
            for (j, &w) in cpu_ws.iter().enumerate() {
                let ob = &jobs_out[j * h..(j + 1) * h];
                for r in 0..h {
                    partial[r] += w * ob[r];
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    partial.as_ptr(),
                    self.cpu_dx_host_ptr as *mut f32,
                    h,
                );
            }
            // Phase B: upload partial, x += partial, then next layer or head.
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.cpu_dx_host.buffer,
                    self.cpu_dx_dev.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: h as u64 * 4,
                    }],
                );
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    ..Default::default()
                };
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_cpu, h as u32);
            barrier(self.vk, cmd);
            if !last {
                self.append_pre_attn(cmd, layer + 1, pos)?;
            } else if want_logits {
                self.append_head(cmd)?;
            }
            submit_cmd!();
            if !last {
                router = self.read_router();
                xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
            }
        }
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        self.stats.cpu_ms += cpu_ns as f64 / 1e6;
        if std::env::var("INF_CPU_SHARE_DEBUG").is_ok() {
            eprintln!(
                "[cpu-share] pos={} total {:.1} ms (gpu-wait {:.1}, cpu {:.1}) uploaded {:.0} MB",
                pos,
                total_ms,
                gpu_ms,
                cpu_ns as f64 / 1e6,
                (self.stats.bytes_uploaded - bytes0) as f64 / 1e6
            );
        }
        Ok(())
    }

    fn decode_token_ernie(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if self.cpu_share > 0 {
            return self.decode_token_ernie_cpu_share(token, want_logits);
        }
        let cfg = self.cfg.clone();
        let t0 = Instant::now();
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;
        let mut gpu_ns: u64 = 0;
        let mut submit = |this: &mut Self, cmd: vk::CommandBuffer| -> Result<(), String> {
            this.vk.end_cmd(cmd);
            let tw = Instant::now();
            this.vk.submit_wait(this.vk.compute.handle, cmd, this.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            Ok(())
        };
        // Layer 0: embed + attention + (dense FFN if layer 0 is dense).
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        let lw0 = self.layers[0];
        if !lw0.is_moe {
            let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
            let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
            let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
            self.append_ffn_gemv(cmd, dg, du, dd, cfg.ffn)?;
        }
        submit(self, cmd)?;
        // MoE layers (layer 0 too if a model has no dense lead).
        for layer in 0..n_layers {
            let lw = self.layers[layer as usize];
            if !lw.is_moe {
                continue;
            }
            if layer > 0 {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_pre_attn(cmd, layer, pos)?;
                submit(self, cmd)?;
            }
            let router = self.read_router();
            let (ids, ws) = self.route(layer, &router)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            let (slots, copies) = self.resolve_and_stage(layer, &ids, &ws)?;
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &ws, &slots)?;
            submit(self, cmd)?;
        }
        // Final norm + lm_head.
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        if want_logits {
            self.append_head(cmd)?;
        }
        submit(self, cmd)?;
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

    /// ERNIE-4.5-MoE grouped/chunked prefill (sequential FFN per layer):
    /// batched attention + ffn_norm + router, host routing with bias, per-expert
    /// grouped IQ GEMMs, then shared-expert/dense FFN.
    fn prefill_grouped_chunk_ernie(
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
        if m > self.chunk.max(1) {
            return Err(format!("chunk of {m} exceeds prefill capacity {}", self.chunk));
        }
        let base_pos = self.pos;
        if base_pos + m > self.max_ctx {
            return Err(format!("context limit {} reached; raise --ctx", self.max_ctx));
        }
        let t0 = Instant::now();
        let mut gpu_ns: u64 = 0;
        let cmd = self.cmd;
        let h = cfg.hidden;
        let ff = cfg.moe_ffn;
        let ne = cfg.n_experts as usize;
        let n_use = cfg.n_experts_used as usize;
        let n_layers = cfg.n_layers;
        let mut submit = |this: &mut Self, cmd: vk::CommandBuffer| -> Result<(), String> {
            this.vk.end_cmd(cmd);
            let tw = Instant::now();
            this.vk.submit_wait(this.vk.compute.handle, cmd, this.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            Ok(())
        };
        // Embed all chunk tokens.
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        for (ti, &token) in tokens.iter().enumerate() {
            if token >= cfg.vocab {
                return Err(format!("token id {token} >= vocab {}", cfg.vocab));
            }
            self.dispatch_deq_row(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + token * rb,
                ti as u32 * h,
                h,
                self.set_deq_batch,
                self.res_tab_word,
            )?;
        }
        barrier(self.vk, cmd);
        // Layer 0 attention (+ dense FFN if layer 0 is dense).
        self.append_group_pre_attn(cmd, 0, base_pos, m)?;
        let lw0 = self.layers[0];
        if !lw0.is_moe {
            let dg = lw0.dense_gate.ok_or("dense layer 0 missing ffn_gate")?;
            let du = lw0.dense_up.ok_or("dense layer 0 missing ffn_up")?;
            let dd = lw0.dense_down.ok_or("dense layer 0 missing ffn_down")?;
            self.append_ffn_gemm_batch(cmd, dg, du, dd, cfg.ffn, m)?;
        }
        submit(self, cmd)?;
        for layer in 0..n_layers {
            let lw = self.layers[layer as usize];
            if lw.is_moe {
                let router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);
                let mut groups: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
                let calib_base = layer as usize * ne;
                for ti in 0..m as usize {
                    let (ids, ws) = self.route(layer, &router[ti * ne..(ti + 1) * ne])?;
                    if let Some(c) = self.calib.as_mut() {
                        for &e in &ids {
                            c[calib_base + (e as usize).min(ne - 1)] += 1;
                        }
                    }
                    for (k, &e) in ids.iter().enumerate() {
                        groups[e as usize].push((ti as u32, ws[k]));
                    }
                }
                let mut starts = vec![0u32; ne];
                let mut idx_pos = 0usize;
                for e in 0..ne {
                    starts[e] = idx_pos as u32;
                    for &(ti, w) in &groups[e] {
                        unsafe {
                            *(self.grp_idx_ptr as *mut u32).add(idx_pos) = ti;
                            *(self.grp_w_ptr as *mut f32).add(idx_pos) = w;
                        }
                        idx_pos += 1;
                    }
                }
                let mut remaining = vec![false; ne];
                for e in 0..ne {
                    remaining[e] = !groups[e].is_empty();
                }
                let per = self.slots_per_layer as usize;
                let li = layer as usize;
                let cached: Vec<bool> = (0..ne)
                    .map(|e| {
                        let eu = e as u32;
                        (0..per).any(|s| self.layer_owner[li][s] == eu)
                    })
                    .collect();
                let mut order: Vec<usize> = (0..ne).filter(|&e| !groups[e].is_empty()).collect();
                order.sort_by_key(|&e| (!cached[e] as u8, groups[e].len(), e));
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                for e in order {
                    let count = groups[e].len() as u32;
                    remaining[e] = false;
                    let (slot, hit) = self.resolve_group_slot(layer, e as u32, &remaining);
                    if hit {
                        self.stats.hits += count as u64;
                    } else {
                        self.stats.misses += count as u64;
                    }
                    let (base, goff, uoff, doff) = self.slot_offsets(layer, slot);
                    let buf = (layer / self.layers_per_buf) as usize;
                    if !hit {
                        let copies = [
                            StageCopy {
                                arena: lw.gate.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.gate.expert_bytes,
                                dst_off: (base + self.slot_gate_off) as u64,
                                size: lw.gate.expert_bytes,
                            },
                            StageCopy {
                                arena: lw.up.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.up.expert_bytes,
                                dst_off: (base + self.slot_up_off) as u64,
                                size: lw.up.expert_bytes,
                            },
                            StageCopy {
                                arena: lw.down.arena_idx,
                                dst_buf: buf,
                                src_off: e as u64 * lw.down.expert_bytes,
                                dst_off: (base + self.slot_down_off) as u64,
                                size: lw.down.expert_bytes,
                            },
                        ];
                        self.stats.bytes_uploaded +=
                            lw.gate.expert_bytes + lw.up.expert_bytes + lw.down.expert_bytes;
                        self.barrier_compute_to_transfer(cmd);
                        self.apply_copies(cmd, &copies);
                    }
                    let big = count >= self.group16_min;
                    let big_q6 = count >= self.group16_q6_min && self.group16_q6;
                    let kgu = match lw.gate.ty {
                        GgmlType::Q4_K => {
                            if big {
                                if self.group16_n64 {
                                    &self.kernels.moe_group_gemm_q4k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q4k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q4k
                            }
                        }
                        GgmlType::Q6_K => {
                            if big_q6 {
                                if self.group_q6_n64 {
                                    &self.kernels.moe_group_gemm_q6k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q6k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q6k
                            }
                        }
                        GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
                        GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
                        t => return Err(format!("moe gate quant type {} unsupported", t.name())),
                    };
                    let kdn = match lw.down.ty {
                        GgmlType::Q4_K => {
                            if big {
                                if self.group16_n64 {
                                    &self.kernels.moe_group_gemm_q4k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q4k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q4k
                            }
                        }
                        GgmlType::Q6_K => {
                            if big_q6 {
                                if self.group_q6_n64 {
                                    &self.kernels.moe_group_gemm_q6k_n64
                                } else {
                                    &self.kernels.moe_group_gemm_q6k_16t
                                }
                            } else {
                                &self.kernels.moe_group_gemm_q6k
                            }
                        }
                        GgmlType::IQ3_XXS => &self.kernels.gemm_iq3x_n64,
                        GgmlType::IQ3_S => &self.kernels.gemm_iq3s_n64,
                        GgmlType::IQ4_XS => &self.kernels.gemm_iq4xs_n64,
                        t => return Err(format!("moe down quant type {} unsupported", t.name())),
                    };
                    let n64_gu = matches!(
                        lw.gate.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S
                    ) || (matches!(lw.gate.ty, GgmlType::Q4_K) && big && self.group16_n64)
                        || (matches!(lw.gate.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64);
                    let n64_dn = matches!(
                        lw.down.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                    ) || (matches!(lw.down.ty, GgmlType::Q4_K) && big && self.group16_n64)
                        || (matches!(lw.down.ty, GgmlType::Q6_K) && big_q6 && self.group_q6_n64);
                    let gx_gu = if n64_gu { ff.div_ceil(64) } else { ff.div_ceil(32) };
                    let gx_dn = if n64_dn { h.div_ceil(64) } else { h.div_ceil(32) };
                    let tile_gu = match lw.gate.ty {
                        GgmlType::Q4_K => big,
                        GgmlType::Q6_K => big_q6,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S => true,
                        _ => false,
                    };
                    let tile_dn = match lw.down.ty {
                        GgmlType::Q4_K => big,
                        GgmlType::Q6_K => big_q6,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS => true,
                        _ => false,
                    };
                    let slot_tab = self.slot_tab_word(buf);
                    let gy_gu = if tile_gu { count.div_ceil(16) } else { count.div_ceil(8) };
                    let gy_dn = if tile_dn { count.div_ceil(16) } else { count.div_ceil(8) };
                    let idx_off = starts[e];
                    self.kernels.gather_rows.dispatch(
                        self.vk,
                        cmd,
                        self.set_gather,
                        &push_u32s(&[h, count, idx_off]),
                        [h.div_ceil(256), count, 1],
                    );
                    barrier(self.vk, cmd);
                    let pgate = if matches!(lw.gate.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                        let ty = if lw.gate.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
                        push_u32s(&[goff, h, ff, count, ty, slot_tab])
                    } else {
                        push_u32s(&[goff, h, ff, count])
                    };
                    let pup = if matches!(lw.up.ty, GgmlType::IQ3_XXS | GgmlType::IQ3_S) {
                        let ty = if lw.up.ty == GgmlType::IQ3_XXS { 2u32 } else { 3u32 };
                        push_u32s(&[uoff, h, ff, count, ty, slot_tab])
                    } else {
                        push_u32s(&[uoff, h, ff, count])
                    };
                    kgu.dispatch(self.vk, cmd, self.set_ffn_gate[buf], &pgate, [gx_gu, gy_gu, 1]);
                    kgu.dispatch(self.vk, cmd, self.set_ffn_up[buf], &pup, [gx_gu, gy_gu, 1]);
                    barrier(self.vk, cmd);
                    dispatch_silu(
                        self.vk,
                        &self.kernels.silu_mul,
                        cmd,
                        self.set_silu_batch,
                        count * ff,
                    );
                    barrier(self.vk, cmd);
                    let pdn = if matches!(
                        lw.down.ty,
                        GgmlType::IQ3_XXS | GgmlType::IQ3_S | GgmlType::IQ4_XS
                    ) {
                        let ty = match lw.down.ty {
                            GgmlType::IQ3_XXS => 2u32,
                            GgmlType::IQ3_S => 3u32,
                            _ => 4u32,
                        };
                        push_u32s(&[doff, ff, h, count, ty, slot_tab])
                    } else {
                        push_u32s(&[doff, ff, h, count])
                    };
                    kdn.dispatch(self.vk, cmd, self.set_ffn_down[buf], &pdn, [gx_dn, gy_dn, 1]);
                    barrier(self.vk, cmd);
                    self.kernels.moe_group_accum.dispatch(
                        self.vk,
                        cmd,
                        self.set_accum,
                        &push_u32s(&[h, count, idx_off, idx_off]),
                        [h.div_ceil(256), count, 1],
                    );
                    barrier(self.vk, cmd);
                }
                if let Some(sh) = lw.shexp {
                    self.append_ffn_gemm_batch(cmd, sh.gate, sh.up, sh.down, sh.ff, m)?;
                }
                submit(self, cmd)?;
            }
            if layer + 1 < n_layers {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.append_group_pre_attn(cmd, layer + 1, base_pos, m)?;
                submit(self, cmd)?;
            }
        }
        if capture_logits {
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            dispatch_rmsnorm(
                self.vk,
                &self.kernels.rmsnorm,
                cmd,
                self.set_rms_last,
                h,
                m,
                h,
                0,
                self.out_norm.off_f32,
                0,
                cfg.rms_eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemm(
                self.vk,
                &self.kernels,
                cmd,
                self.set_head_cap,
                &self.out_w,
                m,
                self.res_tab_word,
            )?;
            barrier(self.vk, cmd);
            copy_to_host(
                self.vk,
                cmd,
                &self.logits_cap,
                &self.logits_cap_host,
                m as u64 * cfg.vocab as u64 * 4,
            );
            submit(self, cmd)?;
        } else if want_logits {
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            dispatch_rmsnorm(
                self.vk,
                &self.kernels.rmsnorm,
                cmd,
                self.set_rms_last,
                h,
                1,
                h,
                (m - 1) * h,
                self.out_norm.off_f32,
                0,
                cfg.rms_eps,
            );
            barrier(self.vk, cmd);
            dispatch_gemv(
                self.vk,
                &self.kernels,
                cmd,
                self.set_lm_batch,
                &self.out_w,
                self.res_tab_word,
            )?;
            barrier(self.vk, cmd);
            copy_to_host(
                self.vk,
                cmd,
                &self.logits,
                &self.logits_host,
                cfg.vocab as u64 * 4,
            );
            submit(self, cmd)?;
        }
        self.pos += m;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += m as u64;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

    /// Round 25: Qwen3-MoE decode with CPU-share of missed experts.
    ///
    /// Sequential per-layer pipeline (no transfer overlap): per layer the GPU
    /// runs the cached/hit experts (async), the CPU pool computes the missed
    /// experts from the host arena using the ffn-norm input copied to the host
    /// with the router readback, then the CPU partial is uploaded (h f32) and
    /// added to the residual before the next layer's attention. When a layer has
    /// no CPU-assigned experts the path degenerates to one command per layer.
    fn decode_token_qwen_cpu_share(
        &mut self,
        token: u32,
        want_logits: bool,
    ) -> Result<(), String> {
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
        let t0 = Instant::now();
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;
        let h = cfg.hidden as usize;
        let ff = cfg.moe_ffn;
        let poll = self.poll_on;
        let mut gpu_ns: u64 = 0;
        let mut cpu_ns: u64 = 0;
        let bytes0 = self.stats.bytes_uploaded;
        macro_rules! submit_cmd {
            () => {{
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                if poll {
                    let seq = self.poll_seq;
                    self.vk.submit_poll_wait(
                        self.vk.compute.handle,
                        cmd,
                        self.fence,
                        self.poll_marker_ptr,
                        seq,
                    );
                } else {
                    self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                }
                gpu_ns += tw.elapsed().as_nanos() as u64;
            }};
        }
        // Embed + layer 0 attention/router (+ CPU copy of the ffn-norm input).
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        submit_cmd!();
        let mut router = self.read_router();
        let mut xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);

        for layer in 0..n_layers {
            let (ids, ws) = topk_softmax(&router, cfg.n_experts_used as usize)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            let (slots, copies, cpu_mask) =
                self.resolve_and_stage_ex(layer, &ids, &ws, true)?;
            let mut gpu_slots: Vec<u32> = Vec::new();
            let mut gpu_ws: Vec<f32> = Vec::new();
            let mut cpu_idx: Vec<usize> = Vec::new();
            for i in 0..ids.len() {
                if cpu_mask[i] {
                    cpu_idx.push(i);
                } else {
                    gpu_slots.push(slots[i]);
                    gpu_ws.push(ws[i]);
                }
            }
            let last = layer + 1 == n_layers;
            if cpu_idx.is_empty() {
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
                self.apply_copies(cmd, &copies);
                self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
                if !last {
                    self.append_pre_attn(cmd, layer + 1, pos)?;
                } else if want_logits {
                    self.append_head(cmd)?;
                }
                submit_cmd!();
                if !last {
                    router = self.read_router();
                    xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
                }
                continue;
            }
            // Build row-split CPU tasks for the missed experts (read from the
            // host arena). Splitting rows across the pool lets 1-2 experts per
            // layer use all worker threads.
            let lw = self.layers[layer as usize];
            let ncpu = cpu_idx.len();
            let ff_us = ff as usize;
            let mut acts = vec![0f32; ncpu * ff_us];
            let mut jobs_out = vec![0f32; ncpu * h];
            let mut cpu_ws: Vec<f32> = Vec::with_capacity(ncpu);
            let nthreads = self.cpu_pool.as_ref().map(|p| p.threads()).unwrap_or(1);
            let chunks = nthreads.div_ceil(ncpu).clamp(1, 8) as u32;
            let mut gp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut up_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            let mut dp_v: Vec<*const u8> = Vec::with_capacity(ncpu);
            for (j, &i) in cpu_idx.iter().enumerate() {
                let e = ids[i];
                cpu_ws.push(ws[i]);
                let g_off = (e as u64 * lw.gate.expert_bytes) as usize;
                let u_off = (e as u64 * lw.up.expert_bytes) as usize;
                let d_off = (e as u64 * lw.down.expert_bytes) as usize;
                gp_v.push(unsafe { self.arena_ptrs[lw.gate.arena_idx].add(g_off) } as *const u8);
                up_v.push(unsafe { self.arena_ptrs[lw.up.arena_idx].add(u_off) } as *const u8);
                dp_v.push(unsafe { self.arena_ptrs[lw.down.arena_idx].add(d_off) } as *const u8);
            }
            let mut t1: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (ff + chunks - 1) / chunks;
                    let rs = (c * per).min(ff);
                    let re = ((c + 1) * per).min(ff);
                    if rs >= re {
                        continue;
                    }
                    t1.push(crate::cpu_share::CpuTask::GateUp {
                        gate: gp_v[j],
                        up: up_v[j],
                        gate_ty: lw.gate.ty,
                        up_ty: lw.up.ty,
                        h: cfg.hidden,
                        x: xn.as_ptr(),
                        act: unsafe { acts.as_mut_ptr().add(j * ff_us) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            let mut t2: Vec<crate::cpu_share::CpuTask> = Vec::new();
            for j in 0..ncpu {
                for c in 0..chunks {
                    let per = (cfg.hidden + chunks - 1) / chunks;
                    let rs = (c * per).min(cfg.hidden);
                    let re = ((c + 1) * per).min(cfg.hidden);
                    if rs >= re {
                        continue;
                    }
                    t2.push(crate::cpu_share::CpuTask::Down {
                        down: dp_v[j],
                        down_ty: lw.down.ty,
                        ff,
                        act: unsafe { acts.as_ptr().add(j * ff_us) },
                        out: unsafe { jobs_out.as_mut_ptr().add(j * h) },
                        row_start: rs,
                        row_end: re,
                    });
                }
            }
            // Phase A: GPU FFN for hits/uploaded experts (async).
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &gpu_ws, &gpu_slots)?;
            self.vk.end_cmd(cmd);
            self.vk.submit_timeline(
                self.vk.compute.handle,
                cmd,
                None,
                None,
                self.fence,
            );
            // CPU computes missed experts while the GPU runs phase A.
            let tc = Instant::now();
            {
                let pool = self
                    .cpu_pool
                    .as_mut()
                    .ok_or("cpu-share pool missing during decode")?;
                pool.run(t1);
                pool.run(t2);
            }
            let layer_cpu_ns = tc.elapsed().as_nanos() as u64;
            cpu_ns += layer_cpu_ns;
            // Wait for the GPU FFN, fold CPU outputs and ship the h-float partial.
            let tw = Instant::now();
            self.vk.wait_fence(self.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
            let mut partial = vec![0f32; h];
            for (j, &w) in cpu_ws.iter().enumerate() {
                let ob = &jobs_out[j * h..(j + 1) * h];
                for r in 0..h {
                    partial[r] += w * ob[r];
                }
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    partial.as_ptr(),
                    self.cpu_dx_host_ptr as *mut f32,
                    h,
                );
            }
            // Phase B: upload partial, x += partial, then next layer or head.
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    self.cpu_dx_host.buffer,
                    self.cpu_dx_dev.buffer,
                    &[vk::BufferCopy {
                        src_offset: 0,
                        dst_offset: 0,
                        size: h as u64 * 4,
                    }],
                );
                let mb = vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                    dst_access_mask: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    ..Default::default()
                };
                self.vk.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &[mb],
                    &[],
                    &[],
                );
            }
            dispatch_add(self.vk, &self.kernels.add, cmd, self.set_add_cpu, cfg.hidden);
            barrier(self.vk, cmd);
            if !last {
                self.append_pre_attn(cmd, layer + 1, pos)?;
            } else if want_logits {
                self.append_head(cmd)?;
            }
            submit_cmd!();
            if !last {
                router = self.read_router();
                xn = read_host_f32(self.cpu_xn_host_ptr as *const u8, h);
            }
        }
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        self.stats.cpu_ms += cpu_ns as f64 / 1e6;
        if std::env::var("INF_CPU_SHARE_DEBUG").is_ok() {
            eprintln!(
                "[cpu-share] pos={} total {:.1} ms (gpu-wait {:.1}, cpu {:.1}) uploaded {:.0} MB",
                pos,
                total_ms,
                gpu_ms,
                cpu_ns as f64 / 1e6,
                (self.stats.bytes_uploaded - bytes0) as f64 / 1e6
            );
        }
        Ok(())
    }

    fn decode_token_inner(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if self.cfg.arch == "ernie4_5-moe" {
            return self.decode_token_ernie(token, want_logits);
        }
        if self.cpu_share > 0 {
            return self.decode_token_qwen_cpu_share(token, want_logits);
        }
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
        let t0 = Instant::now();
        let mut gpu_ns: u64 = 0;
        let prof = std::env::var("INF_MOE_PROF_DECODE").is_ok();
        let prof_attn = std::env::var("INF_MOE_PROF_ATTN").is_ok();
        let poll = self.poll_on && !prof && !prof_attn;
        if prof && prof_attn {
            self.prof_stage_ns = [0; 6];
        }
        let bytes0 = self.stats.bytes_uploaded;
        let mut attn_ns: u64 = 0;
        let mut ffn_ns: u64 = 0;
        let pos = self.pos;
        let cmd = self.cmd;
        let n_layers = cfg.n_layers;

        // embed + layer 0 attention/router, then read router logits
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        self.append_embed(cmd, token)?;
        self.append_pre_attn(cmd, 0, pos)?;
        self.vk.end_cmd(cmd);
        {
            let tw = Instant::now();
            if poll {
                let seq = self.poll_seq;
                self.vk.submit_poll_wait(
                    self.vk.compute.handle,
                    cmd,
                    self.fence,
                    self.poll_marker_ptr,
                    seq,
                );
            } else {
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            }
            let dt = tw.elapsed().as_nanos() as u64;
            gpu_ns += dt;
            if prof {
                attn_ns += dt;
            }
        }
        let mut router = self.read_router();

        // Decode overlap: split the 8 experts into two 4-expert halves, copy half 0
        // and half 1 on the transfer queue while the FFN halves compute (timeline
        // semaphores; one fence + one host wait per layer). Disabled by
        // INF_MOE_DECODE_OV=0 and by the stage profilers.
        let dec_ov = std::env::var("INF_MOE_DECODE_OV")
            .map(|v| v != "0")
            .unwrap_or(true)
            && !prof
            && !prof_attn;

        for layer in 0..n_layers {
            let (ids, ws) = topk_softmax(&router, cfg.n_experts_used as usize)?;
            if let Some(c) = self.calib.as_mut() {
                let base = layer as usize * cfg.n_experts as usize;
                for &e in &ids {
                    let idx = base + (e as usize).min(cfg.n_experts as usize - 1);
                    c[idx] += 1;
                }
            }
            if self.trace.is_some() {
                let kind = if self.in_prefill { "prefill" } else { "decode" };
                self.trace_route(kind, pos, layer, &ids);
            }
            let (slots, copies) = self.resolve_and_stage(layer, &ids, &ws)?;
            if dec_ov && !copies.is_empty() && slots.len() == 8 {
                let lstart = Instant::now();
                let tv0 = self.tl_tv;
                let cv0 = self.tl_cv;
                let c0 = self.filter_copies_for_slots(layer, &slots[0..4], &copies);
                let c1 = self.filter_copies_for_slots(layer, &slots[4..8], &copies);
                // T0 / T1: copy the two expert halves on the transfer queue.
                for (k, cps) in [(0usize, &c0), (1usize, &c1)] {
                    let tcb = self.ov_t_cmds[k];
                    self.vk.reset_cmd(tcb);
                    self.vk.begin_cmd(tcb);
                    self.apply_copies_transfer(tcb, cps);
                    self.vk.end_cmd(tcb);
                    self.vk.submit_timeline(
                        self.vk.transfer.handle,
                        tcb,
                        None,
                        Some((self.tl_t, tv0 + 1 + k as u64)),
                        vk::Fence::null(),
                    );
                }
                // E0: FFN half 0 (waits T0).
                {
                    let cb = self.ov_c_cmds[0];
                    self.vk.reset_cmd(cb);
                    self.vk.begin_cmd(cb);
                    barrier(self.vk, cb);
                    self.append_ffn(cb, layer, &ws[0..4], &slots[0..4])?;
                    self.vk.end_cmd(cb);
                    self.vk.submit_timeline(
                        self.vk.compute.handle,
                        cb,
                        Some((
                            self.tl_t,
                            tv0 + 1,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                        )),
                        Some((self.tl_c, cv0 + 1)),
                        vk::Fence::null(),
                    );
                }
                // E1: FFN half 1 (waits T1) + next layer attention/router or head.
                {
                    let cb = self.ov_c_cmds[1];
                    self.vk.reset_cmd(cb);
                    self.vk.begin_cmd(cb);
                    barrier(self.vk, cb);
                    self.append_ffn(cb, layer, &ws[4..8], &slots[4..8])?;
                    let last = layer + 1 == n_layers;
                    if !last {
                        self.append_pre_attn(cb, layer + 1, pos)?;
                    } else if want_logits {
                        self.append_head(cb)?;
                    }
                    self.vk.end_cmd(cb);
                    self.vk.submit_timeline(
                        self.vk.compute.handle,
                        cb,
                        Some((
                            self.tl_t,
                            tv0 + 2,
                            vk::PipelineStageFlags::COMPUTE_SHADER,
                        )),
                        Some((self.tl_c, cv0 + 2)),
                        self.fence,
                    );
                }
                self.tl_tv = tv0 + 2;
                self.tl_cv = cv0 + 2;
                if poll && layer + 1 < n_layers {
                    let seq = self.poll_seq;
                    self.vk.wait_marker(self.poll_marker_ptr, seq);
                }
                self.vk.wait_fence(self.fence);
                gpu_ns += lstart.elapsed().as_nanos() as u64;
                if layer + 1 < n_layers {
                    router = self.read_router();
                }
                continue;
            }
            self.vk.reset_cmd(cmd);
            self.vk.begin_cmd(cmd);
            self.apply_copies(cmd, &copies);
            self.append_ffn(cmd, layer, &ws, &slots)?;
            if prof {
                // account FFN(+copies) separately from the next layer's attention
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                let dt = tw.elapsed().as_nanos() as u64;
                ffn_ns += dt;
                gpu_ns += dt;
                self.vk.reset_cmd(cmd);
                self.vk.begin_cmd(cmd);
            }
            let last = layer + 1 == n_layers;
            if !last {
                self.append_pre_attn(cmd, layer + 1, pos)?;
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                if poll {
                    let seq = self.poll_seq;
                    self.vk.submit_poll_wait(
                        self.vk.compute.handle,
                        cmd,
                        self.fence,
                        self.poll_marker_ptr,
                        seq,
                    );
                } else {
                    self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                }
                let dt = tw.elapsed().as_nanos() as u64;
                gpu_ns += dt;
                if prof {
                    attn_ns += dt;
                }
                router = self.read_router();
            } else {
                if want_logits {
                    self.append_head(cmd)?;
                }
                self.vk.end_cmd(cmd);
                let tw = Instant::now();
                self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
                let dt = tw.elapsed().as_nanos() as u64;
                gpu_ns += dt;
                if prof {
                    attn_ns += dt;
                }
            }
        }
        if prof {
            eprintln!(
                "[moe-dec] pos={} ffn+copies {:.1} ms, attn+router+head {:.1} ms, new DMA {:.0} MB",
                pos,
                ffn_ns as f64 / 1e6,
                attn_ns as f64 / 1e6,
                (self.stats.bytes_uploaded - bytes0) as f64 / 1e6
            );
            if prof_attn {
                let s = self.prof_stage_ns;
                eprintln!(
                    "[moe-dec-attn] pos={}: attn_norm {:.1}, qkv {:.1}, rope+kv {:.1}, attn_decode {:.1}, o+add {:.1}, ffn_norm+router+copy {:.1} ms",
                    pos,
                    s[0] as f64 / 1e6,
                    s[1] as f64 / 1e6,
                    s[2] as f64 / 1e6,
                    s[3] as f64 / 1e6,
                    s[4] as f64 / 1e6,
                    s[5] as f64 / 1e6
                );
            }
        }
        self.pos += 1;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += 1;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

    /// Filter role-grouped copies to those targeting the given global slot ids
    /// (used to split decode copies into two expert halves), preserving order.
    fn filter_copies_for_slots(
        &self,
        layer: u32,
        slots: &[u32],
        copies: &[StageCopy],
    ) -> Vec<StageCopy> {
        let per = self.slots_per_layer as u64;
        let within = (layer % self.layers_per_buf) as u64;
        let bases: Vec<(u64, u64)> = slots
            .iter()
            .map(|&sl| {
                let local = (sl as u64).saturating_sub(layer as u64 * per);
                let sb = (within * per + local) * self.slot_bytes as u64;
                (sb, sb + self.slot_bytes as u64)
            })
            .collect();
        copies
            .iter()
            .filter(|c| bases.iter().any(|&(a, b)| c.dst_off >= a && c.dst_off < b))
            .copied()
            .collect()
    }

    /// Build the transfer copies for one overlap miss batch (entries are
    /// `(expert, count, idx_off, slot_local)`), grouped by arena role.
    fn overlap_batch_copies(&self, layer: u32, batch: &[(u32, u32, u32, u32)]) -> Vec<StageCopy> {
        let lw = self.layers[layer as usize];
        let buf = (layer / self.layers_per_buf) as usize;
        let within = (layer % self.layers_per_buf) as u64;
        let mut copies = Vec::with_capacity(batch.len() * 3);
        for (loc, sub_off) in [
            (lw.gate, self.slot_gate_off as u64),
            (lw.up, self.slot_up_off as u64),
            (lw.down, self.slot_down_off as u64),
        ] {
            for &(e, _count, _idx_off, slot) in batch {
                let slot_base =
                    (within * self.slots_per_layer as u64 + slot as u64) * self.slot_bytes as u64;
                copies.push(StageCopy {
                    arena: loc.arena_idx,
                    dst_buf: buf,
                    src_off: e as u64 * loc.expert_bytes,
                    dst_off: slot_base + sub_off,
                    size: loc.expert_bytes,
                });
            }
        }
        copies
    }

    /// Grouped/chunked prefill with **transfer-queue overlap**. Per layer the slots
    /// are split into two halves (P0/P1); hit groups are computed per half while the
    /// transfer queue fills the other half's misses, then miss batches ping-pong
    /// between the halves so the DMA of batch k+1 overlaps the compute of batch k.
    /// Timeline semaphores order slot reuse (transfer waits the compute that last
    /// read the target slots) and cross-queue visibility (compute waits the copies).
    /// Slot eviction order within each half is LRU at layer start; misses keep
    /// count-ascending order. Numerically only the order of the (few) hit groups is
    /// partitioned by half; miss accumulation order is unchanged.
    fn prefill_grouped_chunk_overlap(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
    ) -> Result<(), String> {
        let cfg = self.cfg.clone();
        let m = tokens.len() as u32;
        if m == 0 {
            return Err("empty prefill chunk".into());
        }
        if m > self.chunk.max(1) {
            return Err(format!(
                "chunk of {m} exceeds prefill capacity {}",
                self.chunk
            ));
        }
        let base_pos = self.pos;
        if base_pos + m > self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        let t0 = Instant::now();
        let mut gpu_ns: u64 = 0;
        let cmd = self.cmd;
        let h = cfg.hidden;
        let ne = cfg.n_experts as usize;
        let n_use = cfg.n_experts_used as usize;
        let per = self.slots_per_layer as usize;

        // ---- embed + layer 0 attention/router ----
        let rb = row_bytes(self.tok_embd.ty, self.tok_embd.in_dim)?;
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        for (t, &token) in tokens.iter().enumerate() {
            if token >= cfg.vocab {
                return Err(format!("token id {token} >= vocab {}", cfg.vocab));
            }
            self.dispatch_deq_row(
                cmd,
                self.tok_embd.ty,
                self.tok_embd.off + token * rb,
                t as u32 * h,
                h,
                self.set_deq_batch,
                self.res_tab_word,
            )?;
        }
        barrier(self.vk, cmd);
        self.append_group_pre_attn(cmd, 0, base_pos, m)?;
        self.vk.end_cmd(cmd);
        {
            let tw = Instant::now();
            self.vk.submit_wait(self.vk.compute.handle, cmd, self.fence);
            gpu_ns += tw.elapsed().as_nanos() as u64;
        }
        let mut router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);

        for layer in 0..cfg.n_layers {
            // ---- host top-k + grouping ----
            let mut groups: Vec<Vec<(u32, f32)>> = vec![Vec::new(); ne];
            let calib_base = layer as usize * ne;
            for t in 0..m as usize {
                let (ids, ws) = topk_softmax(&router[t * ne..(t + 1) * ne], n_use)?;
                if let Some(c) = self.calib.as_mut() {
                    for &e in &ids {
                        c[calib_base + (e as usize).min(ne - 1)] += 1;
                    }
                }
                if self.trace.is_some() {
                    self.trace_route("prefill", base_pos + t as u32, layer, &ids);
                }
                for (k, &e) in ids.iter().enumerate() {
                    groups[e as usize].push((t as u32, ws[k]));
                }
            }
            let mut starts = vec![0u32; ne];
            let mut idx_pos = 0usize;
            for e in 0..ne {
                starts[e] = idx_pos as u32;
                for &(t, w) in &groups[e] {
                    unsafe {
                        *(self.grp_idx_ptr as *mut u32).add(idx_pos) = t;
                        *(self.grp_w_ptr as *mut f32).add(idx_pos) = w;
                    }
                    idx_pos += 1;
                }
            }

            // ---- host slot/batch plan ----
            let li = layer as usize;
            let owners = self.layer_owner[li].clone();
            let mut hit_slot: Vec<Option<usize>> = vec![None; ne];
            for e in 0..ne {
                if !groups[e].is_empty() {
                    if let Some(s) = owners.iter().position(|&o| o == e as u32) {
                        hit_slot[e] = Some(s);
                    }
                }
            }
            // ---- value-based final resident set (round 9) ----
            // The old planner wrote every miss into its own slot and kept all
            // misses at the end, evicting the hot/preloaded hit experts (e.g. p2:
            // 30 misses + 2 hits kept). Decode then missed the hot experts that
            // prefill had just evicted. Now score candidates by prompt count with
            // bonuses for resident hits and profile-hot experts; retain the top
            // `per` (the wanted set), keep all wanted hit/resident slots untouched,
            // and route misses through a reusable pool of non-wanted slots. Cold
            // misses cycle through the pool first; wanted (hot) misses are loaded
            // last so they occupy every pool slot at the end. Pool slots are split
            // evenly into ping-pong halves; batch k still targets half k&1 so the
            // timeline protocol (T_k waits E_k) is unchanged.
            let hot: Vec<bool> = (0..ne)
                .map(|e| {
                    self.hot_rank
                        .get(li)
                        .and_then(|r| r.get(e))
                        .map(|&x| (x as usize) < per)
                        .unwrap_or(false)
                })
                .collect();
            let mut misses: Vec<usize> = (0..ne)
                .filter(|&e| !groups[e].is_empty() && hit_slot[e].is_none())
                .collect();
            misses.sort_by_key(|&e| (groups[e].len(), e));
            // candidate: (score, resident, expert)
            let mut cand: Vec<(u32, u8, u32)> = Vec::new();
            for e in 0..ne {
                if !groups[e].is_empty() {
                    let hit = hit_slot[e].is_some();
                    let sc = groups[e].len() as u32 * 4
                        + if hit { 4 } else { 0 }
                        + if hot[e] { 1 } else { 0 };
                    cand.push((sc, hit as u8, e as u32));
                }
            }
            // Non-routed resident profile-hot experts are also worth keeping over
            // cold prompt misses (score equals a count-1 hit-less expert + hot bonus).
            for s in 0..per {
                let o = owners[s];
                if o != u32::MAX && (o as usize) < ne && groups[o as usize].is_empty() && hot[o as usize] {
                    cand.push((5, 1, o));
                }
            }
            cand.sort_by_key(|&(sc, res, e)| (std::cmp::Reverse(sc), std::cmp::Reverse(res), e));
            let mut wanted = vec![false; ne];
            let mut wanted_res = 0usize; // resident experts selected (one slot each)
            let mut wanted_total = 0usize;
            for &(_, res, e) in &cand {
                if wanted_total == per {
                    break;
                }
                let e = e as usize;
                if wanted[e] {
                    continue;
                }
                wanted[e] = true;
                wanted_total += 1;
                wanted_res += res as usize;
            }
            if !misses.is_empty() {
                // Keep at least a small reusable pool so batches stay parallel and
                // cold misses can be overwritten by newer ones.
                let need_pool = 2usize.min(per).max(8usize.min(per));
                let max_kept = per.saturating_sub(need_pool);
                if wanted_res > max_kept {
                    for &(_, res, e) in cand.iter().rev() {
                        if wanted_res <= max_kept {
                            break;
                        }
                        let e = e as usize;
                        if res == 1 && wanted[e] {
                            wanted[e] = false;
                            wanted_total -= 1;
                            wanted_res -= 1;
                        }
                    }
                }
                // Fill the remaining wanted slots with the hottest misses.
                for &(_, res, e) in &cand {
                    if wanted_total == per {
                        break;
                    }
                    if res == 0 {
                        let e = e as usize;
                        if !wanted[e] {
                            wanted[e] = true;
                            wanted_total += 1;
                        }
                    }
                }
            }
            let kept_slot: Vec<bool> = (0..per)
                .map(|s| {
                    let o = owners[s];
                    o != u32::MAX && (o as usize) < ne && wanted[o as usize]
                })
                .collect();
            // Pool = slots not kept; split LRU-oldest-first into ping-pong halves.
            let mut pool_slots: Vec<usize> = (0..per).filter(|&s| !kept_slot[s]).collect();
            pool_slots.sort_by_key(|&s| (self.layer_last[li][s], s));
            let (mut pool0, mut pool1): (Vec<usize>, Vec<usize>) = (Vec::new(), Vec::new());
            for (i, &s) in pool_slots.iter().enumerate() {
                if i & 1 == 0 {
                    pool0.push(s);
                } else {
                    pool1.push(s);
                }
            }
            let mut slot_half: Vec<u8> = vec![2; per];
            for &s in &pool0 {
                slot_half[s] = 0;
            }
            for &s in &pool1 {
                slot_half[s] = 1;
            }
            // Balance hit compute across halves: pool-slot hits first, then kept hits.
            let (mut w0, mut w1) = (0usize, 0usize);
            for e in 0..ne {
                if let Some(s) = hit_slot[e] {
                    if !wanted[e] {
                        let c = groups[e].len();
                        if slot_half[s] == 0 {
                            w0 += c;
                        } else {
                            w1 += c;
                        }
                    }
                }
            }
            let mut kept_hits: Vec<(usize, usize, usize)> = (0..ne)
                .filter_map(|e| {
                    let s = hit_slot[e]?;
                    if wanted[e] {
                        Some((groups[e].len(), e, s))
                    } else {
                        None
                    }
                })
                .collect();
            kept_hits.sort_by_key(|&(c, e, _)| (std::cmp::Reverse(c), e));
            let (mut n0, mut n1) = (pool0.len(), pool1.len());
            for &(c, _e, s) in &kept_hits {
                if (w0, n0) <= (w1, n1) {
                    slot_half[s] = 0;
                    w0 += c;
                    n0 += 1;
                } else {
                    slot_half[s] = 1;
                    w1 += c;
                    n1 += 1;
                }
            }
            // Hits: all routed hit experts (kept or evicted) computed in E0/E1
            // before their slots are overwritten; kept-hit slots are never written.
            let mut hits0: Vec<usize> = (0..ne)
                .filter(|&e| hit_slot[e].map(|s| slot_half[s] == 0).unwrap_or(false))
                .collect();
            hits0.sort_by_key(|&e| (groups[e].len(), e));
            let mut hits1: Vec<usize> = (0..ne)
                .filter(|&e| hit_slot[e].map(|s| slot_half[s] == 1).unwrap_or(false))
                .collect();
            hits1.sort_by_key(|&e| (groups[e].len(), e));
            let mut hit0: Vec<(u32, u32, u32)> = Vec::new();
            for &e in &hits0 {
                let s = hit_slot[e].unwrap();
                let c = groups[e].len() as u32;
                self.stats.hits += c as u64;
                hit0.push((c, starts[e], s as u32));
            }
            let mut hit1: Vec<(u32, u32, u32)> = Vec::new();
            for &e in &hits1 {
                let s = hit_slot[e].unwrap();
                let c = groups[e].len() as u32;
                self.stats.hits += c as u64;
                hit1.push((c, starts[e], s as u32));
            }
            let cold: Vec<usize> = misses.iter().copied().filter(|&e| !wanted[e]).collect();
            let tmiss: Vec<usize> = misses.iter().copied().filter(|&e| wanted[e]).collect();
            let lw = self.layers[li];
            // batches: entries (expert, count, idx_off, slot_local)
            let mut batches: Vec<Vec<(u32, u32, u32, u32)>> = Vec::new();
            // Cold (non-wanted) misses first: cycle through each half's pool.
            let mut ci = 0usize;
            while ci < cold.len() {
                let h = batches.len() & 1;
                let slots: &Vec<usize> = if h == 0 { &pool0 } else { &pool1 };
                let mut batch: Vec<(u32, u32, u32, u32)> = Vec::new();
                for &s in slots.iter() {
                    if ci >= cold.len() {
                        break;
                    }
                    let e = cold[ci];
                    ci += 1;
                    let c = groups[e].len() as u32;
                    self.layer_owner[li][s] = e as u32;
                    self.layer_last[li][s] = self.tick;
                    self.tick += 1;
                    self.stats.misses += c as u64;
                    self.stats.bytes_uploaded +=
                        lw.gate.expert_bytes + lw.up.expert_bytes + lw.down.expert_bytes;
                    batch.push((e as u32, c, starts[e], s as u32));
                }
                batches.push(batch);
            }
            // Wanted (hot) misses last: each fills its half's pool slots, so the
            // final resident set is exactly the wanted set (plus untouched kept
            // slots). The two final batches cover pool0 and pool1 fully.
            let mut ti = 0usize;
            let hstart = batches.len() & 1;
            for off in 0..2 {
                let h = (hstart + off) & 1;
                let slots: &Vec<usize> = if h == 0 { &pool0 } else { &pool1 };
                let mut batch: Vec<(u32, u32, u32, u32)> = Vec::new();
                for &s in slots.iter() {
                    if ti >= tmiss.len() {
                        break;
                    }
                    let e = tmiss[ti];
                    ti += 1;
                    let c = groups[e].len() as u32;
                    self.layer_owner[li][s] = e as u32;
                    self.layer_last[li][s] = self.tick;
                    self.tick += 1;
                    self.stats.misses += c as u64;
                    self.stats.bytes_uploaded +=
                        lw.gate.expert_bytes + lw.up.expert_bytes + lw.down.expert_bytes;
                    batch.push((e as u32, c, starts[e], s as u32));
                }
                if !batch.is_empty() {
                    batches.push(batch);
                }
            }
            // Touch kept experts after the misses so decode LRU evicts non-wanted
            // slots first; ascending count -> hottest are newest.
            let mut kept_order: Vec<(usize, usize)> = (0..ne)
                .filter_map(|e| {
                    let s = hit_slot[e]?;
                    if wanted[e] {
                        Some((groups[e].len(), s))
                    } else {
                        None
                    }
                })
                .collect();
            for s in 0..per {
                let o = owners[s] as usize;
                if kept_slot[s] && o < ne && groups[o].is_empty() {
                    kept_order.push((0, s));
                }
            }
            kept_order.sort_by_key(|&(c, s)| (c, s));
            for &(_c, s) in &kept_order {
                self.layer_last[li][s] = self.tick;
                self.tick += 1;
            }
            let nb = batches.len();
            if 2 + nb > OV_MAX_CMDS {
                return Err(format!(
                    "overlap batch count {nb} exceeds command buffer pool {OV_MAX_CMDS}"
                ));
            }
            let c0 = self.tl_cv;
            let tv0 = self.tl_tv;
            let lstart = Instant::now();

            // E0 = hits in half 0, E1 = hits in half 1 (compute timeline signals c0+1/c0+2).
            for (ev, plan, sig) in [(0usize, &hit0, c0 + 1), (1usize, &hit1, c0 + 2)] {
                let cb = self.ov_c_cmds[ev];
                self.vk.reset_cmd(cb);
                self.vk.begin_cmd(cb);
                for &(count, idx_off, slot) in plan.iter() {
                    self.encode_expert_group(cb, layer, count, idx_off, slot)?;
                }
                self.vk.end_cmd(cb);
                self.vk.submit_timeline(
                    self.vk.compute.handle,
                    cb,
                    None,
                    Some((self.tl_c, sig)),
                    vk::Fence::null(),
                );
            }
            // First two transfer batches (half 0 waits E0, half 1 waits E1).
            for k in 0..nb.min(2) {
                let cb = self.ov_t_cmds[k];
                self.vk.reset_cmd(cb);
                self.vk.begin_cmd(cb);
                let copies = self.overlap_batch_copies(layer, &batches[k]);
                self.apply_copies_transfer(cb, &copies);
                self.vk.end_cmd(cb);
                self.vk.submit_timeline(
                    self.vk.transfer.handle,
                    cb,
                    Some((
                        self.tl_c,
                        c0 + 1 + k as u64,
                        vk::PipelineStageFlags::TRANSFER,
                    )),
                    Some((self.tl_t, tv0 + 1 + k as u64)),
                    vk::Fence::null(),
                );
            }
            // Miss batches: compute E_{2+j} waits T_j; T_{j+2} (same half) waits E_{2+j}.
            for j in 0..nb {
                let last_batch = j + 1 == nb;
                let cb = self.ov_c_cmds[2 + j];
                self.vk.reset_cmd(cb);
                self.vk.begin_cmd(cb);
                barrier(self.vk, cb);
                for &(_e, count, idx_off, slot) in &batches[j] {
                    self.encode_expert_group(cb, layer, count, idx_off, slot)?;
                }
                if last_batch {
                    if layer + 1 == cfg.n_layers {
                        if want_logits {
                            self.encode_last_head(cb, m)?;
                        }
                    } else {
                        self.append_group_pre_attn(cb, layer + 1, base_pos, m)?;
                    }
                }
                self.vk.end_cmd(cb);
                let fence = if last_batch {
                    self.fence
                } else {
                    vk::Fence::null()
                };
                self.vk.submit_timeline(
                    self.vk.compute.handle,
                    cb,
                    Some((
                        self.tl_t,
                        tv0 + 1 + j as u64,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                    )),
                    Some((self.tl_c, c0 + 3 + j as u64)),
                    fence,
                );
                if j + 2 < nb {
                    let tk = j + 2;
                    let tcb = self.ov_t_cmds[tk];
                    self.vk.reset_cmd(tcb);
                    self.vk.begin_cmd(tcb);
                    let copies = self.overlap_batch_copies(layer, &batches[tk]);
                    self.apply_copies_transfer(tcb, &copies);
                    self.vk.end_cmd(tcb);
                    self.vk.submit_timeline(
                        self.vk.transfer.handle,
                        tcb,
                        Some((
                            self.tl_c,
                            c0 + 3 + j as u64,
                            vk::PipelineStageFlags::TRANSFER,
                        )),
                        Some((self.tl_t, tv0 + 3 + j as u64)),
                        vk::Fence::null(),
                    );
                }
            }
            if nb == 0 {
                // no misses: final event E2 = next-layer attention / head.
                let cb = self.ov_c_cmds[2];
                self.vk.reset_cmd(cb);
                self.vk.begin_cmd(cb);
                barrier(self.vk, cb);
                if layer + 1 == cfg.n_layers {
                    if want_logits {
                        self.encode_last_head(cb, m)?;
                    }
                } else {
                    self.append_group_pre_attn(cb, layer + 1, base_pos, m)?;
                }
                self.vk.end_cmd(cb);
                self.vk.submit_timeline(
                    self.vk.compute.handle,
                    cb,
                    None,
                    Some((self.tl_c, c0 + 3)),
                    self.fence,
                );
            }
            self.tl_cv = c0 + 3 + nb as u64;
            self.tl_tv = tv0 + nb as u64;
            self.vk.wait_fence(self.fence);
            gpu_ns += lstart.elapsed().as_nanos() as u64;
            if layer + 1 < cfg.n_layers {
                router = read_host_f32(self.router_host_batch_ptr, m as usize * ne);
            }
        }

        self.pos += m;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let gpu_ms = gpu_ns as f64 / 1e6;
        self.stats.steps += m as u64;
        self.stats.total_ms += total_ms;
        self.stats.gpu_ms += gpu_ms;
        self.stats.host_ms += (total_ms - gpu_ms).max(0.0);
        Ok(())
    }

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
        // Long prompts use the grouped/chunked prefill path (amortises expert loads
        // and uses batched GEMMs); short prompts and `--chunk 0` use token-by-token.
        // `INF_MOE_PREFILL=token` forces the token-by-token path for parity testing.
        self.in_prefill = true;
        if self.cfg.arch == "ernie4_5-moe" {
            let pm = std::env::var("INF_MOE_PREFILL").ok();
            let ft = pm.as_deref() == Some("token");
            let fg = pm.as_deref() == Some("group");
            let chunk = self.chunk as usize;
            if !fg && (ft || chunk == 0 || prompt.len() < MOE_GROUP_MIN) {
                let n = prompt.len();
                for (i, &tk) in prompt.iter().enumerate() {
                    self.decode_token_ernie(tk, i + 1 == n)?;
                }
            } else {
                let mut off = 0usize;
                while off < prompt.len() {
                    let end = (off + chunk).min(prompt.len());
                    let want = end == prompt.len();
                    self.prefill_grouped_chunk_ernie(&prompt[off..end], want, false)?;
                    off = end;
                }
            }
            self.in_prefill = false;
            self.flush_trace();
            return Ok(());
        }
        let prefill_mode = std::env::var("INF_MOE_PREFILL").ok();
        let force_token = prefill_mode.as_deref() == Some("token");
        let force_group = prefill_mode.as_deref() == Some("group");
        let chunk = self.chunk as usize;
        if !force_group && (force_token || chunk == 0 || prompt.len() < MOE_GROUP_MIN) {
            let n = prompt.len();
            for (i, &t) in prompt.iter().enumerate() {
                self.decode_token_inner(t, i + 1 == n)?;
            }
            self.in_prefill = false;
            self.flush_trace();
            return Ok(());
        }
        // Transfer-queue DMA/compute overlap (default on; INF_MOE_OVERLAP=0 disables;
        // needs at least two slots/layer). The stage profilers split submissions and
        // therefore force the sequential path.
        let overlap = self.slots_per_layer >= 2
            && std::env::var("INF_MOE_OVERLAP")
                .map(|v| v != "0")
                .unwrap_or(true)
            && std::env::var("INF_MOE_PROF").is_err()
            && std::env::var("INF_MOE_PROF_ATTN").is_err();
        let mut off = 0usize;
        while off < prompt.len() {
            let end = (off + chunk).min(prompt.len());
            let want = end == prompt.len();
            if overlap {
                self.prefill_grouped_chunk_overlap(&prompt[off..end], want)?;
            } else {
                self.prefill_grouped_chunk(&prompt[off..end], want, false)?;
            }
            off = end;
        }
        self.in_prefill = false;
        self.flush_trace();
        Ok(())
    }

    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        self.in_prefill = false;
        let r = self.decode_token_inner(token, true);
        self.flush_trace();
        r
    }

    /// Speculative verification: feed `drafts` as one grouped batch (sequential
    /// grouped path, including ERNIE's) and return the target logits after each
    /// drafted token (`[drafts.len()][vocab]`). The caller rolls back the KV
    /// position past any rejected suffix via `set_pos`.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > crate::SPEC_MAX_DRAFTS {
            return Err(format!(
                "verify_drafts: {} drafts exceeds SPEC_MAX_DRAFTS {}",
                drafts.len(),
                crate::SPEC_MAX_DRAFTS
            ));
        }
        if self.chunk < drafts.len() as u32 {
            return Err(format!(
                "speculative verification needs --moe-chunk >= {} (currently {})",
                drafts.len(),
                self.chunk
            ));
        }
        if self.cfg.arch == "ernie4_5-moe" {
            self.prefill_grouped_chunk_ernie(drafts, false, true)?;
        } else {
            self.prefill_grouped_chunk(drafts, false, true)?;
        }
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

impl Drop for MoeEngine<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            self.vk.unmap(&self.router_host);
            self.vk.unmap(&self.logits_host);
            self.vk.unmap(&self.logits_cap_host);
            self.vk.unmap(&self.cpu_xn_host);
            self.vk.unmap(&self.cpu_dx_host);
            self.vk.unmap(&self.router_host_batch);
            self.vk.unmap(&self.grp_idx_host);
            self.vk.unmap(&self.grp_w_host);
            let _ = self.vk.device.destroy_fence(self.fence, None);
            let _ = self.vk.device.destroy_semaphore(self.tl_t, None);
            let _ = self.vk.device.destroy_semaphore(self.tl_c, None);
            let _ = self.vk.device.destroy_command_pool(self.ov_pool, None);
            let _ = self.vk.device.destroy_command_pool(self.cmd_pool, None);
        }
        for b in [
            self.res,
            self.kcache,
            self.vcache,
            self.block_table,
            self.x,
            self.xn,
            self.q_buf,
            self.k_buf,
            self.v_buf,
            self.attn_out,
            self.moe_h,
            self.moe_part,
            self.router_logits,
            self.router_host,
            self.logits,
            self.logits_host,
            self.logits_cap,
            self.logits_cap_host,
            self.cpu_xn_host,
            self.cpu_dx_host,
            self.cpu_dx_dev,
            self.partial,
            self.x_batch,
            self.xn_batch,
            self.q_batch,
            self.k_batch,
            self.v_batch,
            self.attn_out_batch,
            self.proj_batch,
            self.out_norm_batch,
            self.router_logits_batch,
            self.router_host_batch,
            self.gx_batch,
            self.g_batch,
            self.u_batch,
            self.og_batch,
            self.grp_idx_host,
            self.grp_w_host,
        ] {
            self.vk.destroy_buffer(b);
        }
        for i in 0..self.arena_bufs.len() {
            let b = self.arena_bufs[i];
            self.vk.destroy_buffer(b);
        }
        for i in 0..self.slot_bufs.len() {
            let b = self.slot_bufs[i];
            self.vk.destroy_buffer(b);
        }
        // Imported host memory must be freed after the Vulkan buffer/memory.
        for &p in &self.arena_ptrs {
            unsafe {
                VirtualFree(p as *mut c_void, 0, MEM_RELEASE);
            }
        }
    }
}
