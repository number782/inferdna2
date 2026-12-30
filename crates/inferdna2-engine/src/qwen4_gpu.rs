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

use inferdna2_gguf::{GgmlType, GgufSet, dequantize_row, f32_to_f16};
use inferdna2_kernels::FwdKernels;
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s};

use crate::qwen4exp::f32_to_bf16;

use super::{
    MatRef, alloc_bytes, alloc_f32, barrier, dispatch_gemv, dispatch_gemv_extra,
    dispatch_gemv_extra_batch, dispatch_gemv_iq_batch, dispatch_gemm, extra_iq_table_bytes,
    gemv_r4_on, iq_extra_ty_code, iq_ty_code, mk_set, upload_bytes, upload_bytes_at,
    upload_bytes_at_reuse_host,
    snap_fence_barrier, snap_read_regions, snap_write_regions,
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
/// Words per layer in `moe_meta` (round 106 GPU-decided MoE).
const GPU_MOE_META_WORDS: usize = 64;
/// QSA GPU attention geometry (round 107): the shaders are specialised to the
/// Qwen4-35B-A3B shapes and `prepare_qsa` falls back to the host path if the
/// model differs. `QSA_MAX_CTX` is the largest context the GPU history
/// supports (shared-memory score table = ctx/kpool pools).
const QSA_NH: usize = 16;
const QSA_NKV: usize = 2;
const QSA_HD: usize = 256;
const QSA_IDX_H: usize = 4;
const QSA_IDX_DIM: usize = 128;
const QSA_KPOOL: usize = 4;
const QSA_TOPK: usize = 2048;
const QSA_NROT: usize = 64;
const QSA_MAX_CTX: usize = 131072;
/// QSA K/V history storage (round 109): q8_0 blocks of 32 values (9 u32 words:
/// f32 scale + 8 words of signed int8) => 72 words per 256-dim KV head row and
/// 144 words per cell for both KV heads. `INF_QWEN4_QSA_KV=f16` selects the
/// round-108 packed-half2 layout instead (128 words per row, 256 per cell).
const QSA_HDW: usize = 72;
const QSA_KVW: usize = QSA_NKV * QSA_HDW;
/// Dense/sparse cell count from which the GQA-shared attention kernel
/// is used when `INF_QWEN4_QSA_GQA=auto` (round 110). Default is off: the
/// 16-workgroup per-head kernel is faster on RX 6600M at every tested cell
/// count (the GQA-shared kernel is latency-bound with only 2 workgroups).
const QSA_GQA_MIN_CELLS: usize = 512;
/// Split-K QSA attention (round 122): min selected cells to use the split
/// kernel (below it the extra merge submit costs more than it saves).
const QSA_SPLIT_MIN_SEL: usize = 64;
/// Max splits accepted from `INF_QWEN4_QSA_SPLITS` (matches merge shader).
const QSA_MAX_SPLITS: usize = 8;
/// Row-oriented multi-head QSA attention (round 126; **default on** since
/// round 128 after e2e A/B: 2058 -2.4 % prefill / -2.3 % decode, 4096 -4.0 %
/// / -3.8 %, 8000 -4.9 % / -2.4 %, identical outputs): one WG per (KV head,
/// split) handles all 8 query heads of the GQA group, so the partial buffer
/// must hold up to `QSA_ROWS_MAX_SPLITS` splits per head (its merge shader
/// accepts up to 32). `INF_QWEN4_QSA_ROWS=0` disables (back to per-head
/// split-K); `INF_QWEN4_QSA_ROWS_SPLITS=2..32` picks splits, else splits
/// auto-scale with n_sel (8 up to 1500 selected cells, 12 above; r126 bench:
/// 8 best at n_sel~1000, 12 best at 2041/2051).
const QSA_ROWS_MAX_SPLITS: usize = 32;
/// Min selected cells for the row kernel (below this the per-head split-K
/// kernel has more workgroups for the same work and wins).
const QSA_ROWS_MIN_SEL: usize = 256;
/// Partial record stride: bmax, sum, HD V accumulators.
const QSA_PART_STRIDE: usize = QSA_HD + 2;
/// Sparse QSA selection switches from the O(n_pool^2) rank kernel to the
/// radix top-k kernel from this many pools (8192 pools = 32k context).
const QSA_RADIX_MIN_POOL: usize = 512;
/// Free-VRAM baseline assumed when auto-sizing the expert cache alongside a
/// GPU QSA history (MiB): with 90 slots the 4 GiB u32 cap leaves ~160-200 MiB
/// of the 7.21 GiB device-local budget free on the 8 GB card.
const QSA_BASE_FREE_MIB: u64 = 160;
const QSA_FREE_MARGIN_MIB: u64 = 64;
/// Qwen4 full-state snapshot format (round 111; prompt-prefix reuse).
const Q4_SNAP_MAGIC: u32 = u32::from_le_bytes(*b"Q4SN");
const Q4_SNAP_VERSION: u32 = 1;
const Q4_SNAP_HEADER_WORDS: usize = 16;

fn qsa_kv_f16() -> bool {
    std::env::var("INF_QWEN4_QSA_KV")
        .map(|v| v.eq_ignore_ascii_case("f16"))
        .unwrap_or(false)
        || std::env::var_os("INF_QWEN4_QSA_F16").is_some()
}

/// Opt-in: host-decided MoE + CPU-share, but keep GPU QSA attention and
/// snapshots (used by the fast Q6_K path; `INF_QWEN4_HOST_MOE=1` +
/// `INF_QWEN4_HOST_MOE_GPU_QSA=1`).
fn host_moe_gpu_qsa_mode() -> bool {
    std::env::var("INF_QWEN4_HOST_MOE_GPU_QSA")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Quantize an f32 row-major matrix (`out_dim` rows of `in_dim` values) to
/// Q8_0 blocks (34 B per 32 values: f16 scale + 32 int8), the layout read by
/// `gemv_q8_0` and by GGUF Q8_0 tensors.
fn quant_q8_0_weights(vals: &[f32], in_dim: usize) -> Result<Vec<u8>, String> {
    if in_dim == 0 || in_dim % 32 != 0 || vals.len() % in_dim != 0 {
        return Err(format!(
            "quant_q8_0_weights: shape {} not row-aligned to 32 ({in_dim})",
            vals.len()
        ));
    }
    let mut out = Vec::with_capacity(vals.len() / 32 * 34);
    for chunk in vals.chunks_exact(32) {
        let amax = chunk.iter().fold(0f32, |m, &v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in chunk {
            out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    Ok(out)
}

fn qsa_use_gqa(n_cells: usize) -> bool {
    match std::env::var("INF_QWEN4_QSA_GQA").ok().as_deref() {
        Some("1") => true,
        Some("auto") => n_cells >= QSA_GQA_MIN_CELLS,
        _ => false,
    }
}

fn qsa_split_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INF_QWEN4_QSA_SPLIT")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn qsa_split_count() -> usize {
    static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *N.get_or_init(|| {
        std::env::var("INF_QWEN4_QSA_SPLITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(2, QSA_MAX_SPLITS)
    })
}

fn qsa_rows_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INF_QWEN4_QSA_ROWS")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

fn qsa_rows_splits(n_sel: usize) -> usize {
    static ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    if let Some(n) = *ENV.get_or_init(|| {
        std::env::var("INF_QWEN4_QSA_ROWS_SPLITS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .map(|n| n.clamp(2, QSA_ROWS_MAX_SPLITS))
    }) {
        return n;
    }
    if n_sel >= 1500 { 12 } else { 8 }
}

fn qsa_radix_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("INF_QWEN4_QSA_RADIX")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// QSA geometry passed from the model config (validated against the shader
/// constants in `prepare_qsa`).
#[derive(Clone, Copy)]
pub struct QsaGpuCfg {
    pub nh: usize,
    pub nkv: usize,
    pub hd: usize,
    pub nrot: usize,
    pub idx_h: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub topk: usize,
    pub theta: f32,
    pub eps: f32,
}

struct QsaGpu {
    ctx: usize,
    maxpools: usize,
    /// 0 = q8_0 (default), 1 = f16 packed half2 (`INF_QWEN4_QSA_KV=f16`).
    fmt: u8,
    khist: Buffer,
    vhist: Buffer,
    pool: Buffer,
    prep_set: vk::DescriptorSet,
    select_set: vk::DescriptorSet,
    attend_set: vk::DescriptorSet,
    gqa_set: vk::DescriptorSet,
    score_set: vk::DescriptorSet,
    topk_set: vk::DescriptorSet,
    _keys: Buffer,
    /// Shared split-K / row-oriented partials (16 heads × up to
    /// QSA_ROWS_MAX_SPLITS splits × 258 floats) + descriptor sets.
    _part: Buffer,
    split_set: vk::DescriptorSet,
    merge_set: vk::DescriptorSet,
    rows_set: vk::DescriptorSet,
    rows_merge_set: vk::DescriptorSet,
    /// Round 133: device-local per-row QSA input block (five `O_SLOT` slots:
    /// idx_q, idx_k, qg, kraw, vraw) and cached per-row descriptor sets for
    /// the batch path: prep reads row `r`'s block; attention outputs write
    /// row `r` directly into `batch_x` (packed `[rows, 4096]` for batched wo).
    qsa_in: Buffer,
    prep_row_sets: Vec<vk::DescriptorSet>,
    out_attend_row_sets: Vec<vk::DescriptorSet>,
    out_gqa_row_sets: Vec<vk::DescriptorSet>,
    out_merge_row_sets: Vec<vk::DescriptorSet>,
    out_rows_merge_row_sets: Vec<vk::DescriptorSet>,
}
/// Batch slots: X slots hold input vectors (`X_SLOT` f32 each; slot 0 shared
/// by gate/up batches, slots 0..8 the selected experts' h for down, slot 8
/// the shared h); O slots hold outputs (`O_SLOT` f32 each).
const X_SLOT: usize = 8192;
const N_XSLOT: usize = 9;
const O_SLOT: usize = 12288;
const N_OSLOT: usize = 20;
/// Batched dense GEMM scratch (round 129): up to 16 rows of X (`BATCH_X_CAP`
/// f32/row) and O (`BATCH_O_CAP` f32/row), host-visible for upload/readback.
pub(crate) const BATCH_M: usize = 15;
const BATCH_X_CAP: usize = 8192;
const BATCH_O_CAP: usize = 12288;
/// Round 133: per-row QSA input block in `qsa_in` (5 O slots) for the batched
/// QSA path; lets wq batch output and BF16 projections land device-local.
const QSA_IN_ROW: usize = 5 * O_SLOT;
/// Kinds of BF16 QSA projections written into `qsa_in` slots (indices into
/// `qsa_mats`: idx_q, idx_k, wk, wv -> prep slots 0, 1, 3, 4).
const QSA_BF16_SLOTS: [usize; 4] = [0, 1, 3, 4];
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
pub(crate) enum WKind {
    Head,
    Shared,
    Scratch,
    Dense,
    Cache,
}

/// Shape-aware projection strategy for the round-129 batch primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchProjectPolicy {
    BatchGemm,
    PackedGemv,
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
    /// GPU-decided MoE (round 106): router logits stay on device, top-8 +
    /// expert-cache LRU state + cache fill + meta-driven MoE kernels all run
    /// without a host read. `ring_*` is the async submit ring for GDN/QSA-ffn
    /// submits (deferred; waited only at the next host-visible sync point).
    router_dev: Buffer,
    mhc_router_logits_set: vk::DescriptorSet,
    moe_meta: Buffer,
    moe_meta_host: Buffer,
    cache_ids_dev: Buffer,
    cache_tick_dev: Buffer,
    moe_select_set: vk::DescriptorSet,
    moe_cache_copy_sets: Vec<vk::DescriptorSet>,
    moe_gateup_iq_dev_set: vk::DescriptorSet,
    moe_down8_iq_dev_set: vk::DescriptorSet,
    moe_gateup_q6k_dev_set: vk::DescriptorSet,
    moe_down_q6k_dev_set: vk::DescriptorSet,
    moe_extra_gateup_dev_set: vk::DescriptorSet,
    moe_extra_down_dev_set: vk::DescriptorSet,
    moe_reduce_dev_set: vk::DescriptorSet,
    moe_clock: std::cell::Cell<u32>,
    /// Round 146: CPU-share hybrid MoE state for host-decided non-IQ experts
    /// (Q6_K/Q4_K): host-visible copy of each missed expert's down output,
    /// per-layer per-expert reference counts for admission, and the persistent
    /// row-parallel CPU expert pool. `cpu_share` env `INF_QWEN4_CPU_SHARE=0`
    /// restores the pure DMA/LRU path.
    cpu_o_host: Buffer,
    cache_seen: std::cell::RefCell<Vec<Vec<u32>>>,
    cpu_pool: std::cell::RefCell<Option<crate::cpu_share::CpuPool>>,
    ring_cmds: Vec<vk::CommandBuffer>,
    ring_fences: Vec<vk::Fence>,
    ring_pending: Vec<std::cell::Cell<bool>>,
    ring_next: std::cell::Cell<usize>,
    /// QSA GPU attention (round 107): geometry, norms/rope-inv, scratch, and
    /// the lazily allocated (ctx-sized) K/V history + pool state.
    qsa_cfg: QsaGpuCfg,
    qsa_slots: Vec<Option<usize>>,
    qsa_n: usize,
    qsa_norms: Buffer,
    qsa_rope_inv: Buffer,
    qsa_tmp: Buffer,
    qsa_sel: Buffer,
    qsa_attn: Buffer,
    qsa_state: std::cell::RefCell<Option<QsaGpu>>,
    qsa_on: std::cell::Cell<bool>,
    qsa_ctx: std::cell::Cell<usize>,
    qsa_attempted: std::cell::Cell<usize>,
    /// Reusable host-visible staging buffer for full-state snapshots/restores.
    snap_buf: Option<Buffer>,
    snap_dev: Vec<Buffer>,
    snap_cmd: vk::CommandBuffer,
    snap_pool: vk::CommandPool,
    wo_qsa_sets: std::cell::RefCell<std::collections::HashMap<u8, vk::DescriptorSet>>,
    x_buf: Buffer,
    o_buf: Buffer,
    extra_tab: Buffer,
    x_cap: usize,
    o_cap: usize,
    batch_sets:
        std::cell::RefCell<std::collections::HashMap<(u8, u8, u16, u16), vk::DescriptorSet>>,
    /// Round-129 batched dense projection buffers and descriptor-set cache
    /// keyed `(WKind id, gemm kernel id)`.
    batch_x: Buffer,
    batch_o: Buffer,
    /// Host-visible staging for the public `batch_gemm`/`batch_project` API
    /// (round 132): the e2e batch path keeps `batch_x`/`batch_o` device-local so
    /// `vkCmdCopyBuffer` row staging and batched GEMM never touch PCIe; the
    /// host API uploads/downloads through these buffers with one copy each way.
    batch_x_host: Buffer,
    batch_o_host: Buffer,
    batch_gemm_sets: std::cell::RefCell<std::collections::HashMap<(u8, u8), vk::DescriptorSet>>,
    /// Round 133: cached batch-GEMM sets reading X from `batch_xn` (attention
    /// output rows) for the batched QSA `wo` projection.
    batch_xn_gemm_sets: std::cell::RefCell<std::collections::HashMap<(u8, u8), vk::DescriptorSet>>,
    /// Round-130 layer-major batch prefill (experimental, `INF_QWEN4_BATCH`):
    /// per-row residual buffers (up to `BATCH_M`) used by the batch layer
    /// recorders, which swap each row through the single-token `mhc_res`
    /// pipeline with small device copies; plus one host staging buffer for the
    /// chunk's initial embeddings.
    batch_res: Vec<Buffer>,
    batch_res_host: Buffer,
    /// Round-130 batch GDN extras: per-row beta/alpha (2*ssm_rank) and the
    /// per-row mHC inject vector (hc), saved across the batched projection
    /// phases.
    batch_ba: Buffer,
    batch_inj: Buffer,
    /// Round-130 batch mHC read scratch: per-row normalized residuals
    /// (`batch_xn`) and low-rank activations (`batch_lo`).
    batch_xn: Buffer,
    batch_lo: Buffer,
    /// Round 133: device-local per-row QSA input blocks (`BATCH_M × QSA_IN_ROW`)
    /// and cached per-row BF16 projection sets (X = `batch_x` row, O = qsa_in).
    qsa_in: Buffer,
    qsa_bf16_row_sets: Vec<[vk::DescriptorSet; 4]>,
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
    /// Optional int8-dot Q8_0 head (`INF_QWEN4_DENSE_I8=1|head`): x is
    /// quantized to int8 per 32-block in LDS, 16 rows/WG (gemv_i8_q8_0).
    head_i8_set: Option<vk::DescriptorSet>,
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
    /// Round 133: per-row combine(wo) reading `wo` row `r` directly from
    /// device-local `batch_o` (no `wo_out` copy in the batched QSA path).
    mhc_combine_wo_row_sets: Vec<vk::DescriptorSet>,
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
    /// Routed experts used per token (`cfg.n_experts_used`); batch CPU MoE
    /// picks the same top-k as the token path.
    n_used: usize,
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
    /// Raw mmap pointers (gate, up, down) for each layer's routed experts
    /// (`GgufSet` stays alive in `Qwen4Cpu`). Used by the opt-in batch CPU MoE
    /// path to read expert weights from the page cache instead of the
    /// imported arena; valid while the model is open.
    expert_mmap: Vec<[usize; 3]>,
    arena_idx: Vec<[usize; 3]>,
    /// Prompt-prefill admission phase (`moe()` host cache): long prompts
    /// (>=128 tokens) promote less eagerly (admit=12) so the prompt does not
    /// spend ~1 s on PCIe promotions; decode uses the admit=4 hot-set policy.
    prefill_phase: std::cell::Cell<bool>,
    prefill_admit: std::cell::Cell<u32>,
    pub calls: std::cell::Cell<u64>,
    /// GPU-native MTP draft block (`blk.40`) loaded via `--mtp`: dense weights
    /// and Q8_0 output head staged on device.
    #[cfg(feature = "qwen4-mtp")]
    mtp_head: Option<MtpHeadGpu>,
}

#[cfg(feature = "qwen4-mtp")]
struct MtpHeadGpu {
    wb: WBuf,
    set: vk::DescriptorSet,
    argmax_set: vk::DescriptorSet,
    off: u32,
    in_dim: u32,
    out_dim: u32,
    hx: Buffer,
    hx_host: Buffer,
    ho: Buffer,
    argmax_out: Buffer,
    /// Dense `blk.40` weights (Q8_0 / F32, ~57 MiB) and own QSA state.
    dense: Option<MtpDenseGpu>,
}

/// MTP blk.40 QSA state: own KV/pool buffers (ctx 64), prep + select + attend
/// descriptor sets reusing the target QSA shaders with `layer = n_layer` (40).
#[cfg(feature = "qwen4-mtp")]
struct MtpQsaGpu {
    khist: Buffer,
    vhist: Buffer,
    pool: Buffer,
    prep_set: vk::DescriptorSet,
    select_set: vk::DescriptorSet,
    attend_set: vk::DescriptorSet,
    o: Buffer,
    tmp: Buffer,
    sel: Buffer,
    attn: Buffer,
    proj_sets: Vec<vk::DescriptorSet>,
    wo_set: vk::DescriptorSet,
    tab_word: u32,
}

/// GPU MTP draft stage for `blk.40` (step 3 of qwen4_mtp_gpu_design.md).
#[cfg(feature = "qwen4-mtp")]
pub(crate) struct MtpDraftStage {
    pub hnorm_set: vk::DescriptorSet,
    pub wo_set: vk::DescriptorSet,
}

#[cfg(feature = "qwen4-mtp")]
struct MtpDenseGpu {
    wb: WBuf,
    /// Index of every dense `blk.40` tensor (excluding the 3 routed experts
    /// and the output head) for host-side `Qwen4Mtp` dequant reference.
    mats: Vec<MatRef>,
    x: Buffer,
    x_host: Buffer,
    o: Buffer,
    qsa: Option<MtpQsaGpu>,
    /// Own scratch for the MTP GPU draft (residual streams, mHC read/combine
    /// intermediates, QSA input/output). All device-local except `res_host`.
    res: Buffer,
    res_host: Buffer,
    xn: Buffer,
    proj: Buffer,
    lo: Buffer,
    gate: Buffer,
    mix: Buffer,
    inj: Buffer,
    wo_in: Buffer,
    wo_out: Buffer,
    norm_set_attn: vk::DescriptorSet,
    norm_set_ffn: vk::DescriptorSet,
    combine_attn: vk::DescriptorSet,
    combine_ffn: vk::DescriptorSet,
    mhc_lo_set: vk::DescriptorSet,
    mhc_mixed_set: vk::DescriptorSet,
    /// Cached GEMV sets reading `x` (4096 f32 QSA inputs or MTP eh_proj
    /// concat vector) and writing `o` (2048 f32).
    gemv_sets: std::cell::RefCell<std::collections::HashMap<(GgmlType, u32), vk::DescriptorSet>>,
    /// mhc_norm set for `nextn.hnorm` (F32 weights, hc=1 over 8192 f32).
    hnorm_set: vk::DescriptorSet,
    /// GEMV set for `attn_output [4096, 2048]` reading `wo_in`, writing `wo_out`.
    wo_set: vk::DescriptorSet,
    /// Cached GEMV sets for `hc_attn_down` / `hc_attn_up` / `hc_ffn_down` /
    /// `hc_ffn_up`, reading `proj`/`lo` and writing `gate`/`mix`.
    mhc_down_set: vk::DescriptorSet,
    mhc_up_set: vk::DescriptorSet,
    /// GEMV set for `nextn.hc_head_down` / `hc_head_up` reading xn/lo and writing proj/gate.
    head_down_set: vk::DescriptorSet,
    head_up_set: vk::DescriptorSet,
    /// GEMV sets for `ffn_gate_shexp` / `ffn_up_shexp` / `ffn_down_shexp`
    /// reading `x` (2048) / `wo_in` (512) and writing `o` / `wo_out`.
    sh_gate_set: vk::DescriptorSet,
    sh_up_set: vk::DescriptorSet,
    sh_down_set: vk::DescriptorSet,
    /// GPU MTP MoE staging (opt-in INF_QWEN4_MTP_GPU_MOE=1).
    mtp_moe: Option<MtpMoeGpu>,
}

#[cfg(feature = "qwen4-mtp")]
struct MtpMoeGpu {
    g: GgufSet,
    exp_w: Buffer,
    exp_w_host: Buffer,
    exp_g: Buffer,
    exp_u: Buffer,
    exp_h: Buffer,
    exp_o: Buffer,
    exp_o_host: Buffer,
    exp_bytes: usize,
    gate_set: vk::DescriptorSet,
    up_set: vk::DescriptorSet,
    down_set: vk::DescriptorSet,
    silu_set: vk::DescriptorSet,
    sh_g_buf: Buffer,
    sh_u_buf: Buffer,
    sh_d_buf: Buffer,
    sh_g_set: vk::DescriptorSet,
    sh_u_set: vk::DescriptorSet,
    sh_d_set: vk::DescriptorSet,
}

#[cfg(feature = "qwen4-mtp")]
impl MtpHeadGpu {
    fn open(
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        path: &str,
        qsa_norms: &Buffer,
        qsa_rope_inv: &Buffer,
        mtp_layer: usize,
    ) -> Result<Self, String> {
        let g = GgufSet::open(path).map_err(|e| format!("MTP head open {path}: {e}"))?;
        let t = g
            .tensor("output.weight")
            .ok_or("MTP head: missing output.weight")?;
        if t.ty != GgmlType::Q8_0 {
            return Err(format!("MTP head: output.weight must be Q8_0, got {}", t.ty.name()));
        }
        let b = g
            .tensor_bytes("output.weight")
            .ok_or("MTP head: cannot read output.weight")?;
        let in_dim = *t.dims.first().ok_or("MTP head: bad output.weight dims")? as u32;
        let out_dim = *t.dims.get(1).ok_or("MTP head: bad output.weight dims")? as u32;
        let hx = alloc_f32(vk, in_dim as u64, false)?;
        let hx_host = alloc_f32(vk, in_dim as u64, true)?;
        let ho = alloc_f32(vk, out_dim as u64, true)?;
        let (wb, offs) = build_weight_buffer(vk, kernels, &[b], &hx, &ho, &ho)?;
        let set = mk_set(vk, &kernels.gemv_i8_q8k0, &[(&wb.buf, 0), (&hx, 0), (&ho, 0)]);
        let argmax_out = alloc_f32(vk, 2, true)?;
        let argmax_set = mk_set(vk, &kernels.q35_argmax, &[(&ho, 0), (&ho, 0), (&argmax_out, 0)]);
        eprintln!(
            "[qwen4-mtp] GPU head: {} ({}x{}, {:.1} MiB)",
            path,
            out_dim,
            in_dim,
            b.len() as f64 / (1024.0 * 1024.0)
        );
        let dense = match MtpDenseGpu::open(vk, kernels, &g, path, cmd, qsa_norms, qsa_rope_inv, mtp_layer) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("[qwen4-mtp] GPU dense staging failed ({e}); host dense fallback");
                None
            }
        };
        Ok(Self {
            wb,
            set,
            argmax_set,
            off: offs[0] as u32,
            in_dim,
            out_dim,
            hx,
            hx_host,
            ho,
            argmax_out,
            dense,
        })
    }

    fn upload_hx(&self, vk: &Vulkan, x: &[f32]) {
        unsafe {
            let p = vk.map_raw(&self.hx_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, x.len().min(self.in_dim as usize));
            vk.unmap(&self.hx_host);
        }
    }

    fn head_and_argmax(&self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer) -> u32 {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd, self.hx_host.buffer, self.hx.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: self.in_dim as u64 * 4 }],
        ) };
        barrier(vk, cmd);
        kernels.gemv_i8_q8k0.dispatch(
            vk, cmd, self.set,
            &push_u32s(&[self.off, self.in_dim, self.out_dim]),
            [(self.out_dim / 16).max(1), 1, 1],
        );
        barrier(vk, cmd);
        kernels.q35_argmax.dispatch(
            vk, cmd, self.argmax_set,
            &push_u32s(&[self.out_dim, 0]), [1, 1, 1],
        );
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
            &[], &[],
        ) };
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        unsafe {
            let p = vk.map_raw(&self.argmax_out) as *const u32;
            let t = p.read();
            vk.unmap(&self.argmax_out);
            t
        }
    }

    /// Greedy argmax on device: reads only 8 bytes (token id + max logit)
    /// back to the host instead of the 1 MB `[vocab]` logits vector.
    fn argmax(&self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer) -> u32 {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        kernels.q35_argmax.dispatch(
            vk,
            cmd,
            self.argmax_set,
            &push_u32s(&[self.out_dim, 0]),
            [1, 1, 1],
        );
        unsafe {
            vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE,
                    dst_access_mask: vk::AccessFlags::HOST_READ,
                    ..Default::default()
                }],
                &[],
                &[],
            );
        }
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        unsafe {
            let p = vk.map_raw(&self.argmax_out) as *const u32;
            let t = p.read();
            vk.unmap(&self.argmax_out);
            t
        }
    }

    /// Replace the host ~465 ms Q8_0 head matvec with the int8-dot
    /// `gemv_i8_q8k0` kernel (16 rows/WG, same as the target lm_head).
    fn logits(
        &self,
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        unsafe {
            let p = vk.map_raw(&self.hx_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, x.len().min(self.in_dim as usize));
            vk.unmap(&self.hx_host);
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        #[cfg(feature = "qwen4-mtp")]
        let _ = kernels;
        unsafe { vk.device.cmd_copy_buffer(
            cmd,
            self.hx_host.buffer,
            self.hx.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.in_dim as u64 * 4,
            }],
        ) };
        barrier(vk, cmd);
        kernels.gemv_i8_q8k0.dispatch(
            vk,
            cmd,
            self.set,
            &push_u32s(&[self.off, self.in_dim, self.out_dim]),
            [(self.out_dim / 16).max(1), 1, 1],
        );
        // Make the SHADER_WRITE visible to the host before queue submission
        // completes (the copy->GEMV barrier above is COMPUTE->COMPUTE only).
        unsafe {
            vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier {
                    src_access_mask: vk::AccessFlags::SHADER_WRITE,
                    dst_access_mask: vk::AccessFlags::HOST_READ,
                    ..Default::default()
                }],
                &[],
                &[],
            );
        }
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        let mut out = vec![0f32; self.out_dim as usize];
        unsafe {
            let p = vk.map_raw(&self.ho) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len());
            vk.unmap(&self.ho);
        }
        Ok(out)
    }

}

#[cfg(feature = "qwen4-mtp")]
fn mtp_stage_weight(vk: &Vulkan, bytes: &[u8]) -> Result<Buffer, String> {
    let d = alloc_f32(vk, ((bytes.len() + 3) / 4) as u64, false)?;
    upload_bytes(vk, &d, bytes)?;
    Ok(d)
}

#[cfg(feature = "qwen4-mtp")]
impl MtpMoeGpu {
    fn open(
        vk: &Vulkan, kernels: &FwdKernels, mtp_path: &str, mix: &Buffer,
    ) -> Result<Self, String> {
        let g = GgufSet::open(std::path::Path::new(mtp_path))?;
        let mut exp_bytes = 0usize;
        for name in ["blk.40.ffn_gate_exps.weight", "blk.40.ffn_up_exps.weight", "blk.40.ffn_down_exps.weight"] {
            let t = g.tensor(name).ok_or_else(|| format!("MTP MoE: missing {name}"))?;
            let (be, bb) = t.ty.block_layout().ok_or("MTP MoE: bad expert type")?;
            let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
            let per = (t.n_elements as usize / ne) / (be as usize) * (bb as usize);
            exp_bytes = exp_bytes.max(per);
        }
        let exp_w = alloc_f32(vk, ((exp_bytes as u64 + 3) / 4), false)?;
        let exp_w_host = alloc_f32(vk, ((exp_bytes as u64 + 3) / 4), true)?;
        let exp_g = alloc_f32(vk, 512, false)?;
        let exp_u = alloc_f32(vk, 512, false)?;
        let exp_h = alloc_f32(vk, 512, false)?;
        let exp_o = alloc_f32(vk, 2048, false)?;
        let exp_o_host = alloc_f32(vk, 2048, true)?;
        let sh_g_buf = mtp_stage_weight(vk, g.tensor_bytes("blk.40.ffn_gate_shexp.weight")
            .ok_or("missing ffn_gate_shexp")?)?;
        let sh_u_buf = mtp_stage_weight(vk, g.tensor_bytes("blk.40.ffn_up_shexp.weight")
            .ok_or("missing ffn_up_shexp")?)?;
        let sh_d_buf = mtp_stage_weight(vk, g.tensor_bytes("blk.40.ffn_down_shexp.weight")
            .ok_or("missing ffn_down_shexp")?)?;
        let gate_set = mk_set(vk, &kernels.gemv_q8k0, &[(&exp_w, 0), (mix, 0), (&exp_g, 0)]);
        let up_set = mk_set(vk, &kernels.gemv_q8k0, &[(&exp_w, 0), (mix, 0), (&exp_u, 0)]);
        let down_set = mk_set(vk, &kernels.gemv_q8k0, &[(&exp_w, 0), (&exp_h, 0), (&exp_o, 0)]);
        let silu_set = mk_set(vk, &kernels.silu_mul, &[(&exp_g, 0), (&exp_u, 0), (&exp_h, 0)]);
        let sh_g_set = mk_set(vk, &kernels.gemv_q8k0, &[(&sh_g_buf, 0), (mix, 0), (&exp_g, 0)]);
        let sh_u_set = mk_set(vk, &kernels.gemv_q8k0, &[(&sh_u_buf, 0), (mix, 0), (&exp_u, 0)]);
        let sh_d_set = mk_set(vk, &kernels.gemv_q8k0, &[(&sh_d_buf, 0), (&exp_h, 0), (&exp_o, 0)]);
        eprintln!("[qwen4-mtp] GPU MoE staging: {} bytes/expert", exp_bytes);
        Ok(Self {
            g, exp_w, exp_w_host, exp_g, exp_u, exp_h, exp_o, exp_o_host, exp_bytes,
            gate_set, up_set, down_set, silu_set,
            sh_g_buf, sh_u_buf, sh_d_buf, sh_g_set, sh_u_set, sh_d_set,
        })
    }

    fn expert_bytes(&self, e: usize) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
        let slice = |name: &str| -> Result<Vec<u8>, String> {
            let t = self.g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
            let d = self.g.tensor_bytes(name).ok_or_else(|| format!("cannot read {name}"))?;
            let ne = t.dims.get(2).copied().unwrap_or(1) as usize;
            let per = d.len() / ne;
            Ok(d[e * per..(e + 1) * per].to_vec())
        };
        Ok((
            slice("blk.40.ffn_gate_exps.weight")?,
            slice("blk.40.ffn_up_exps.weight")?,
            slice("blk.40.ffn_down_exps.weight")?,
        ))
    }

    /// Run shared expert + routed top-k experts on GPU; returns 2048 f32 MoE output.
    fn forward(
        &self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer,
        ids: &[usize], ws: &[f32], sh_gate: f32, tab_word: u32,
    ) -> Result<Vec<f32>, String> {
        let m = |in_dim, out_dim| MatRef { ty: GgmlType::Q8_0, off: 0, in_dim, out_dim };
        let mut out = vec![0f32; 2048];
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        dispatch_gemv(vk, kernels, cmd, self.sh_g_set, &m(2048, 512), tab_word)?;
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.sh_u_set, &m(2048, 512), tab_word)?;
        barrier(vk, cmd);
        kernels.silu_mul.dispatch(vk, cmd, self.silu_set, &push_u32s(&[512]), [8, 1, 1]);
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.sh_d_set, &m(512, 2048), tab_word)?;
        self.read_o(vk, cmd, &mut out, sh_gate);
        for (&e, &w) in ids.iter().zip(ws.iter()) {
            let (gb, ub, db) = self.expert_bytes(e)?;
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            self.stage(vk, cmd, &gb);
            barrier(vk, cmd);
            dispatch_gemv(vk, kernels, cmd, self.gate_set, &m(2048, 512), tab_word)?;
            barrier(vk, cmd);
            self.stage(vk, cmd, &ub);
            barrier(vk, cmd);
            dispatch_gemv(vk, kernels, cmd, self.up_set, &m(2048, 512), tab_word)?;
            barrier(vk, cmd);
            kernels.silu_mul.dispatch(vk, cmd, self.silu_set, &push_u32s(&[512]), [8, 1, 1]);
            barrier(vk, cmd);
            self.stage(vk, cmd, &db);
            barrier(vk, cmd);
            dispatch_gemv(vk, kernels, cmd, self.down_set, &m(512, 2048), tab_word)?;
            self.read_o(vk, cmd, &mut out, w);
        }
        Ok(out)
    }

    fn stage(&self, vk: &Vulkan, cmd: vk::CommandBuffer, bytes: &[u8]) {
        unsafe {
            let p = vk.map_raw(&self.exp_w_host) as *mut u8;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len());
            vk.unmap(&self.exp_w_host);
        }
        unsafe { vk.device.cmd_copy_buffer(cmd, self.exp_w_host.buffer, self.exp_w.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes.len() as u64 }]) };
    }

    fn read_o(&self, vk: &Vulkan, cmd: vk::CommandBuffer, out: &mut [f32], weight: f32) {
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
            &[], &[],
        ) };
        unsafe { vk.device.cmd_copy_buffer(cmd, self.exp_o.buffer, self.exp_o_host.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (out.len() * 4) as u64 }]) };
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
            &[], &[],
        ) };
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        let mut v = vec![0f32; out.len()];
        unsafe {
            let p = vk.map_raw(&self.exp_o_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), out.len());
            vk.unmap(&self.exp_o_host);
        }
        for i in 0..out.len() { out[i] += weight * v[i]; }
    }
}

#[cfg(feature = "qwen4-mtp")]
fn gpu_mtp_router(router: &[f32], x: &[f32], n_exp: usize, n_used: usize) -> (Vec<usize>, Vec<f32>) {
    let mut logits = vec![0f32; n_exp];
    for e in 0..n_exp {
        let mut s = 0f32;
        let off = e * x.len();
        for i in 0..x.len() { s += router[off + i] * x[i]; }
        logits[e] = s;
    }
    let mut order: Vec<usize> = (0..n_exp).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    let top = &order[..n_used];
    let mx = logits[top[0]];
    let mut es = Vec::with_capacity(n_used);
    let mut e_sum = 0f32;
    for &e in top { let v = (logits[e] - mx).exp(); es.push(v); e_sum += v; }
    (top.to_vec(), es.iter().map(|v| v / e_sum).collect())
}

#[cfg(feature = "qwen4-mtp")]
impl MtpDenseGpu {
    fn open(
        vk: &Vulkan,
        kernels: &FwdKernels,
        g: &GgufSet,
        mtp_path: &str,
        cmd: vk::CommandBuffer,
        qsa_norms: &Buffer,
        qsa_rope_inv: &Buffer,
        mtp_layer: usize,
    ) -> Result<Self, String> {
        let mut parts: Vec<Vec<u8>> = Vec::new();
        let mut info: Vec<(GgmlType, u32, u32)> = Vec::new();
        let names = [
            "blk.40.attn_q.weight", "blk.40.attn_k.weight", "blk.40.attn_v.weight",
            "blk.40.attn_output.weight",
            "blk.40.indexer.q_proj.weight", "blk.40.indexer.k_proj.weight",
            "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight",
            "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight",
            "blk.40.ffn_gate_inp.weight",
            "blk.40.ffn_gate_shexp.weight", "blk.40.ffn_up_shexp.weight",
            "blk.40.ffn_down_shexp.weight", "blk.40.nextn.eh_proj.weight",
            "blk.40.nextn.hc_head_down.weight", "blk.40.nextn.hc_head_up.weight",
        ];
        for name in names {
            push_dense(g, &mut parts, &mut info, name)?;
        }
        // 1-D norm vectors are dequantized separately (small F32 tensors).
        let norm_names = [
            "blk.40.attn_q_norm.weight", "blk.40.attn_k_norm.weight",
            "blk.40.indexer.q_norm.weight", "blk.40.indexer.k_norm.weight",
            "blk.40.hc_attn_norm.weight", "blk.40.hc_ffn_norm.weight",
            "blk.40.nextn.enorm.weight", "blk.40.nextn.hnorm.weight",
            "blk.40.nextn.hc_head_norm.weight",
            "blk.40.ffn_gate_inp_shexp.weight",
        ];
        for name in norm_names {
            let b = g.tensor_bytes(name).ok_or_else(|| format!("missing {name}"))?;
            parts.push(b.to_vec());
            info.push((GgmlType::F32, b.len() as u32 / 4, 1));
        }
        let x = alloc_f32(vk, 4096, true)?;
        let o = alloc_f32(vk, 2048, true)?;
        let x_host = alloc_f32(vk, 4096, true)?;
        let refs: Vec<&[u8]> = parts.iter().map(|p| p.as_slice()).collect();
        let (wb, offs) = build_weight_buffer(vk, kernels, &refs, &x, &o, &o)?;
        let mib: f64 = parts.iter().map(|p| p.len() as f64).sum::<f64>() / 1048576.0;
        eprintln!("[qwen4-mtp] GPU dense weights: {:.1} MiB ({} tensors)", mib, parts.len());
        let mats: Vec<MatRef> = offs.iter().zip(info.iter()).map(|(&off, &(ty, in_dim, out_dim))| MatRef {
            off: off as u32,
            ty,
            in_dim,
            out_dim,
        }).collect();
        let mhc_dim = 4 * 2048;
        let res = alloc_f32(vk, mhc_dim as u64, false)?;
        let res_host = alloc_f32(vk, mhc_dim as u64, true)?;
        let xn = alloc_f32(vk, mhc_dim as u64, false)?;
        let proj = alloc_f32(vk, 260, false)?;
        let lo = alloc_f32(vk, 256, false)?;
        let gate = alloc_f32(vk, mhc_dim as u64, false)?;
        let mix = alloc_f32(vk, 2048, false)?;
        let inj = alloc_f32(vk, 4, false)?;
        let wo_in = alloc_f32(vk, 4096, false)?;
        let wo_out = alloc_f32(vk, 2048, false)?;
        // mHC norm gammas are F32 vectors in `wb.buf` (norm_names[4]/[5] ->
        // mats[21]/[22]), NOT the QSA norms in `qsa_norms`.
        let norm_set_attn = mk_set(vk, &kernels.mhc_norm, &[(&res, 0), (&wb.buf, mats[21].off as u64), (&xn, 0)]);
        let norm_set_ffn = mk_set(vk, &kernels.mhc_norm, &[(&res, 0), (&wb.buf, mats[22].off as u64), (&xn, 0)]);
        let combine_attn = mk_set(vk, &kernels.mhc_combine, &[(&res, 0), (&wo_out, 0), (&inj, 0)]);
        let combine_ffn = mk_set(vk, &kernels.mhc_combine, &[(&res, 0), (&mix, 0), (&inj, 0)]);
        let mhc_lo_set = mk_set(vk, &kernels.mhc_lo, &[(&proj, 0), (&lo, 0), (&inj, 0)]);
        let mhc_mixed_set = mk_set(vk, &kernels.mhc_mixed, &[(&xn, 0), (&gate, 0), (&mix, 0)]);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            for (i, m) in mats.iter().enumerate() {
                eprintln!("[mtp-cmp] mat[{i}] ty={} in={} out={} off={}", m.ty.name(), m.in_dim, m.out_dim, m.off);
            }
        }
        let qsa = MtpQsaGpu::open(
            vk, kernels, qsa_norms, qsa_rope_inv, mtp_layer,
            &wb, &mats, &mix, &wo_out,
            &wo_in,
        ).ok();
        // `MatRef.off` is already a byte offset into `wb.buf` (F32 weights are
        // stored raw in the weight buffer), so do NOT multiply by 4.
        let hnorm_off = mats[24].off as u64;
        let hnorm_set = mk_set(vk, &kernels.mhc_norm, &[(&res, 0), (&wb.buf, hnorm_off), (&xn, 0)]);
        let wo_set = qsa.as_ref().map(|q| q.wo_set).unwrap_or_else(|| {
            mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&res, 0), (&wo_out, 0)])
        });
        let mhc_down_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&xn, 0), (&proj, 0)]);
        let mhc_up_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&lo, 0), (&gate, 0)]);
        let head_down_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&xn, 0), (&proj, 0)]);
        let head_up_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&lo, 0), (&gate, 0)]);
        let sh_gate_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&x, 0), (&o, 0)]);
        let sh_up_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&x, 0), (&o, 0)]);
        let sh_down_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&wo_in, 0), (&wo_out, 0)]);
        let mtp_moe = if std::env::var("INF_QWEN4_MTP_GPU_MOE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            match MtpMoeGpu::open(vk, kernels, mtp_path, &mix) {
                Ok(m) => Some(m),
                Err(e) => { eprintln!("[qwen4-mtp] GPU MoE staging failed ({e}); host MoE"); None }
            }
        } else {
            None
        };
        Ok(Self {
            wb, mats, x, x_host, o, qsa,
            res, res_host, xn, proj, lo, gate, mix, inj, wo_in, wo_out,
            norm_set_attn, norm_set_ffn, combine_attn, combine_ffn, mhc_lo_set, mhc_mixed_set,
            gemv_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            hnorm_set,
            wo_set,
            mhc_down_set,
            mhc_up_set,
            head_down_set,
            head_up_set,
            sh_gate_set,
            sh_up_set,
            sh_down_set,
            mtp_moe,
        })
    }

    fn gemv_set(&self, vk: &Vulkan, kernels: &FwdKernels, mat: &MatRef) -> vk::DescriptorSet {
        let key = (mat.ty, mat.out_dim);
        if let Some(&s) = self.gemv_sets.borrow().get(&key) {
            return s;
        }
        let k = match mat.ty {
            GgmlType::Q8_0 => &kernels.gemv_q8k0,
            GgmlType::BF16 => &kernels.gemv_bf16,
            GgmlType::F32 => &kernels.gemv_f32,
            _ => &kernels.gemv_q8k0,
        };
        let s = mk_set(vk, k, &[(&self.wb.buf, 0), (&self.x, 0), (&self.o, 0)]);
        self.gemv_sets.borrow_mut().insert(key, s);
        s
    }

    /// GPU `eh_proj` for all 4 mHC streams, writing into `self.res` (device).
    /// `e_norm` [hidden], `h_norm` [hc*hidden] are computed on host (tiny).
    fn eh_proj_all(
        &self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer,
        e_norm: &[f32], h_norm: &[f32],
    ) -> Result<(), String> {
        let hidden = 2048usize;
        let hc = 4usize;
        let set = self.gemv_set(vk, kernels, &self.mats[14]);
        let mut inp = vec![0f32; 2 * hidden];
        inp[..hidden].copy_from_slice(&e_norm[..hidden]);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            eprintln!("[mtp-cmp] gpu in_dim={} out_dim={} inp0={:.5} inp2048={:.5} e0={:.5}",
                self.mats[14].in_dim, self.mats[14].out_dim, inp[0], inp[2048], e_norm[0]);
        }
        for s in 0..hc {
            inp[hidden..].copy_from_slice(&h_norm[s * hidden..(s + 1) * hidden]);
            unsafe {
                let p = vk.map_raw(&self.x_host) as *mut f32;
                std::ptr::copy_nonoverlapping(inp.as_ptr(), p, inp.len());
                vk.unmap(&self.x_host);
            }
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, self.x_host.buffer, self.x.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (inp.len() * 4) as u64 }],
            ) };
            barrier(vk, cmd);
            dispatch_gemv(vk, kernels, cmd, set, &self.mats[14], self.wb.tab_word)?;
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut row = vec![0f32; hidden];
            unsafe {
                let p = vk.map_raw(&self.o) as *const f32;
                std::ptr::copy_nonoverlapping(p, row.as_mut_ptr(), hidden);
                vk.unmap(&self.o);
            }
            unsafe {
                let p = vk.map_raw(&self.res_host) as *mut f32;
                std::ptr::copy_nonoverlapping(row.as_ptr(), p.add(s * hidden), hidden);
                vk.unmap(&self.res_host);
            }
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd, self.res_host.buffer, self.res.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (hc * hidden * 4) as u64 }],
        ) };
        Ok(())
    }

    /// GPU MTP draft attention stage: eh_proj (4 streams) -> mHC attn read ->
    /// MTP QSA (own state) -> combine -> mHC FFN read. Leaves `mix` ready for
    /// MoE and `res_host` holding the updated residual streams.
    pub fn draft_attn_stage(
        &self,
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        e_norm: &[f32],
        h_norm: &[f32],
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        mtp_layer: usize,
        rope_pos: u32,
    ) -> Result<(), String> {
        let qsa = self.qsa.as_ref().ok_or("MTP QSA state missing")?;
        self.eh_proj_all(vk, kernels, cmd, e_norm, h_norm)?;
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            let mut v = vec![0f32; 8];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 8);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu eh_res0={:.4} eh_res1={:.4}", v[0], v[1]);
        }
        barrier(vk, cmd);
        kernels.mhc_norm.dispatch(vk, cmd, self.norm_set_attn, &push_u32s(&[2048, 4, eps_bits]), [4, 1, 1]);
        barrier(vk, cmd);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
                &[], &[],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, self.xn.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }],
            ) };
            barrier(vk, cmd);
            let mut v = vec![0f32; 4];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 4);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu xn0={:.5} xn1={:.5}", v[0], v[1]);
        }
        dispatch_gemv(vk, kernels, cmd, self.mhc_down_set, &self.mats[6], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_lo.dispatch(vk, cmd, self.mhc_lo_set, &push_u32s(&[256, 4, (1.0f32 / 4.0).to_bits()]), [1, 1, 1]);
        barrier(vk, cmd);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
                &[], &[],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, self.proj.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }],
            ) };
            barrier(vk, cmd);
            let mut v = vec![0f32; 4];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 4);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu proj0={:.5} proj1={:.5}", v[0], v[1]);
        }
        dispatch_gemv(vk, kernels, cmd, self.mhc_up_set, &self.mats[7], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_mixed.dispatch(vk, cmd, self.mhc_mixed_set, &push_u32s(&[2048, 4]), [8, 1, 1]);
        barrier(vk, cmd);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
                &[], &[],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, self.mix.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }],
            ) };
            barrier(vk, cmd);
            let mut v = vec![0f32; 4];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 4);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu attn_mix0={:.5}", v[0]);
        }
        qsa.step(vk, kernels, cmd, &self.mats, mtp_layer, pos, theta_bits, eps_bits, &self.wo_in, rope_pos)?;
        barrier(vk, cmd);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
                &[], &[],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.attn.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 16 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::SHADER_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
                &[], &[],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.tmp.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 512 * 4, dst_offset: 64, size: 16 }],
            ) };
            barrier(vk, cmd);
            let mut v = vec![0f32; 20];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), 20);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu attn0={:.5} qn0={:.5} qn1={:.5}", v[0], v[16], v[17]);
        }
        kernels.mhc_combine.dispatch(vk, cmd, self.combine_attn, &push_u32s(&[2048, 4, eps_bits]), [8, 4, 1]);
        barrier(vk, cmd);
        kernels.mhc_norm.dispatch(vk, cmd, self.norm_set_ffn, &push_u32s(&[2048, 4, eps_bits]), [4, 1, 1]);
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.mhc_down_set, &self.mats[8], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_lo.dispatch(vk, cmd, self.mhc_lo_set, &push_u32s(&[256, 4, (1.0f32 / 4.0).to_bits()]), [1, 1, 1]);
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.mhc_up_set, &self.mats[9], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_mixed.dispatch(vk, cmd, self.mhc_mixed_set, &push_u32s(&[2048, 4]), [8, 1, 1]);
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd, self.res.buffer, self.res_host.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (4 * 2048 * 4) as u64 }],
        ) };
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
            &[], &[],
        ) };
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        Ok(())
    }

    pub fn read_res(&self, vk: &Vulkan) -> Vec<f32> {
        let mut out = vec![0f32; 4 * 2048];
        unsafe {
            let p = vk.map_raw(&self.res_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len());
            vk.unmap(&self.res_host);
        }
        out
    }

    /// Advance the MTP QSA KV/pool state by one target token (catch-up or
    /// lockstep). Runs eh_proj -> mHC attn read -> MTP QSA projections +
    /// qsa_prep, without select/attend/wo/MoE or head.
    pub fn mtp_qsa_advance(
        &self,
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        e_norm: &[f32],
        h_norm: &[f32],
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        mtp_layer: usize,
        rope_pos: u32,
    ) -> Result<(), String> {
        let qsa = self.qsa.as_ref().ok_or("MTP QSA state missing")?;
        self.eh_proj_all(vk, kernels, cmd, e_norm, h_norm)?;
        barrier(vk, cmd);
        kernels.mhc_norm.dispatch(vk, cmd, self.norm_set_attn, &push_u32s(&[2048, 4, eps_bits]), [4, 1, 1]);
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.mhc_down_set, &self.mats[6], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_lo.dispatch(vk, cmd, self.mhc_lo_set, &push_u32s(&[256, 4, (1.0f32 / 4.0).to_bits()]), [1, 1, 1]);
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.mhc_up_set, &self.mats[7], self.wb.tab_word)?;
        barrier(vk, cmd);
        kernels.mhc_mixed.dispatch(vk, cmd, self.mhc_mixed_set, &push_u32s(&[2048, 4]), [8, 1, 1]);
        barrier(vk, cmd);
        qsa.prep_only(vk, kernels, cmd, &self.mats, mtp_layer, pos, theta_bits, eps_bits, rope_pos)?;
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        Ok(())
    }

    /// Diagnostic: upload host `attn_mix` (2048 f32) directly into `self.mix`,
    /// run only the MTP QSA step, and return the updated residual on host.
    #[cfg(feature = "qwen4-mtp")]
    pub fn draft_qsa_only(
        &self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer,
        res_in: &[f32], attn_mix: &[f32], ffn_inject: &[f32],
        pos: u32, theta_bits: u32, eps_bits: u32, mtp_layer: usize, rope_pos: u32,
    ) -> Result<Vec<f32>, String> {
        let qsa = self.qsa.as_ref().ok_or("MTP QSA state missing")?;
        // Upload attn_mix to host staging, copy to device mix.
        unsafe {
            let p = vk.map_raw(&self.x_host) as *mut f32;
            std::ptr::copy_nonoverlapping(attn_mix.as_ptr(), p, attn_mix.len().min(4096));
            vk.unmap(&self.x_host);
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd, self.x_host.buffer, self.mix.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 2048 * 4 }],
        ) };
        barrier(vk, cmd);
        qsa.step(vk, kernels, cmd, &self.mats, mtp_layer, pos, theta_bits, eps_bits, &self.wo_in, rope_pos)?;
        // Host does combine(attn) + ffn_mHC + moe + combine, using res_in.
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        // Read qsa.attn via res_host
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd, qsa.attn.buffer, self.res_host.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 4096 * 4 }],
        ) };
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
            &[], &[],
        ) };
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        let mut attn = vec![0f32; 4096];
        unsafe {
            let p = vk.map_raw(&self.res_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, attn.as_mut_ptr(), 4096);
            vk.unmap(&self.res_host);
        }
        eprintln!("[mtp-cmp] gpu_qsa_only attn0={:.5}", attn[0]);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.tmp.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 512 * 4, dst_offset: 0, size: 4 }],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.tmp.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 4608 * 4, dst_offset: 4, size: 4 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut qg = vec![0f32; 2];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, qg.as_mut_ptr(), 2);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu qn0={:.5} gate0={:.5}", qg[0], qg[1]);
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.o.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 2 * 12288 * 4, dst_offset: 0, size: 2 * 256 * 4 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut qgr = vec![0f32; 512];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, qgr.as_mut_ptr(), 512);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu qg0={:.5} gate_raw0={:.5}", qgr[0], qgr[256]);
            // 3*O_SLOT = kraw; qsa_norms is not bound here, read norms slot 40 from hc_norm_gpu? skip
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.o.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 3 * 12288 * 4, dst_offset: 0, size: 4 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut kr = vec![0f32; 1];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const f32;
                std::ptr::copy_nonoverlapping(p, kr.as_mut_ptr(), 1);
                vk.unmap(&self.res_host);
            }
            eprintln!("[mtp-cmp] gpu kraw0={:.5}", kr[0]);
        }
        eprintln!("[mtp-cmp] gpu_qsa_only attn0={:.5}", attn[0]);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.khist.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 8 * 144 * 4, dst_offset: 0, size: 36 * 4 }],
            ) };
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.vhist.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 36 * 4 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut kv = vec![0u32; 36];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const u32;
                std::ptr::copy_nonoverlapping(p, kv.as_mut_ptr(), 36);
                vk.unmap(&self.res_host);
            }
            let d = f32::from_bits(kv[0]);
            let q0 = (kv[1] & 0xFF) as i8 as f32;
            eprintln!("[mtp-cmp] gpu khist cell0 d={:.5} q0={} dq0={:.5}; vhist cell0 d={:.5} q0={} dq0={:.5}", d, q0, d * q0, f32::from_bits(kv[0]), (kv[1] & 0xFF) as i8 as f32, f32::from_bits(kv[0]) * ((kv[1] & 0xFF) as i8 as f32));
        }
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            unsafe { vk.device.cmd_copy_buffer(
                cmd, qsa.khist.buffer, self.res_host.buffer,
                &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: 36 * 4 }],
            ) };
            unsafe { vk.device.cmd_pipeline_barrier(
                cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::HOST_READ, ..Default::default() }],
                &[], &[],
            ) };
            vk.end_cmd(cmd);
            let fence = vk.create_fence();
            vk.submit_wait(vk.compute.handle, cmd, fence);
            unsafe { vk.device.destroy_fence(fence, None) };
            let mut kv = vec![0u32; 36];
            unsafe {
                let p = vk.map_raw(&self.res_host) as *const u32;
                std::ptr::copy_nonoverlapping(p, kv.as_mut_ptr(), 36);
                vk.unmap(&self.res_host);
            }
            let d = f32::from_bits(kv[0]);
            let q0 = (kv[1] & 0xFF) as i8 as f32;
            eprintln!("[mtp-cmp] gpu khist cell0 d={:.5} q0={} dq0={:.5}", d, q0, d * q0);
        }
        Ok(res_in.to_vec())
    }

    /// GPU MTP MoE: runs `mix` (device) through shared + top-k routed experts.
    pub fn moe_gpu(
        &self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer,
        ids: &[usize], ws: &[f32], sh_gate: f32,
    ) -> Result<Vec<f32>, String> {
        let m = self.mtp_moe.as_ref().ok_or("MTP GPU MoE not staged")?;
        m.forward(vk, kernels, cmd, ids, ws, sh_gate, self.wb.tab_word)
    }

    /// `eh_proj [4096, 2048] @ concat(e_norm, h_norm[s])` for one stream.
    fn eh_proj(&self, vk: &Vulkan, kernels: &FwdKernels, cmd: vk::CommandBuffer, inp: &[f32]) -> Result<Vec<f32>, String> {
        unsafe {
            let p = vk.map_raw(&self.x_host) as *mut f32;
            std::ptr::copy_nonoverlapping(inp.as_ptr(), p, inp.len().min(4096));
            vk.unmap(&self.x_host);
        }
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        unsafe { vk.device.cmd_copy_buffer(
            cmd,
            self.x_host.buffer,
            self.x.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: inp.len() as u64 * 4 }],
        ) };
        barrier(vk, cmd);
        // GEMV reads x from `x` and writes to `o` (both host-visible here).
        let set = mk_set(vk, &kernels.gemv_q8k0, &[(&self.wb.buf, 0), (&self.x, 0), (&self.o, 0)]);
        dispatch_gemv(vk, kernels, cmd, set, &self.mats[14], self.wb.tab_word)?;
        unsafe { vk.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_WRITE,
                dst_access_mask: vk::AccessFlags::HOST_READ,
                ..Default::default()
            }],
            &[],
            &[],
        ) };
        vk.end_cmd(cmd);
        let fence = vk.create_fence();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        unsafe { vk.device.destroy_fence(fence, None) };
        let mut out = vec![0f32; self.mats[14].out_dim as usize];
        unsafe {
            let p = vk.map_raw(&self.o) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), out.len());
            vk.unmap(&self.o);
        }
        Ok(out)
    }
}

#[cfg(feature = "qwen4-mtp")]
impl MtpQsaGpu {
    const CTX: usize = 64;

    fn open(
        vk: &Vulkan,
        kernels: &FwdKernels,
        qsa_norms: &Buffer,
        qsa_rope_inv: &Buffer,
        mtp_layer: usize,
        wb: &WBuf,
        mats: &[MatRef],
        mix: &Buffer,
        wo_out: &Buffer,
        wo_in: &Buffer,
    ) -> Result<Self, String> {
        let ctx = Self::CTX;
        let maxpools = ctx / QSA_KPOOL;
        let kvw = if qsa_kv_f16() { QSA_NKV * (QSA_HD / 2) } else { QSA_KVW };
        let kbytes = (ctx * kvw * 4) as u64; // slot 0 only
        let pbytes = ((maxpools * QSA_IDX_DIM + QSA_KPOOL * QSA_IDX_DIM) * 4) as u64;
        let khist = alloc_bytes(vk, kbytes)?;
        let vhist = alloc_bytes(vk, kbytes)?;
        let pool = alloc_bytes(vk, pbytes)?;
        // O slots 0..4: idx_q(512) + idx_k(128) + qg(8192) + kraw(512) + vraw(512)
        // = 5 * O_SLOT (12288) f32. Tmp holds qrows(512) + qn(4096) + gate(4096).
        let o = alloc_f32(vk, (5 * O_SLOT) as u64, false)?;
        let tmp = alloc_f32(vk, 8704, false)?;
        let sel = alloc_f32(vk, (QSA_TOPK + QSA_KPOOL) as u64 * 4, false)?;
        let attn = alloc_f32(vk, (QSA_NH * QSA_HD) as u64, false)?;
        let prep_kernel = if qsa_kv_f16() { &kernels.qsa_prep_f16 } else { &kernels.qsa_prep };
        let prep_set = mk_set(
            vk,
            prep_kernel,
            &[(&o, 0), (&khist, 0), (&vhist, 0), (&pool, 0), (&tmp, 0), (qsa_norms, 0), (qsa_rope_inv, 0)],
        );
        let select_set = mk_set(vk, &kernels.qsa_select, &[(&tmp, 0), (&pool, 0), (&sel, 0)]);
        let attend_kernel = if qsa_kv_f16() { &kernels.qsa_attend_f16 } else { &kernels.qsa_attend };
        let attend_set = mk_set(
            vk,
            attend_kernel,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&attn, 0)],
        );
        // Cached GEMV sets for the five MTP QSA projections. Each reads mix
        // (2048 f32) and writes into its O slot inside `qsa.o` at the element
        // offset `r * O_SLOT`; the weight offset is `mat.off` (bytes).
        let mut proj_sets = Vec::with_capacity(5);
        for (os, mat) in [&mats[4], &mats[5], &mats[0], &mats[1], &mats[2]].iter().enumerate() {
            let k = match mat.ty {
                GgmlType::BF16 => &kernels.gemv_bf16,
                GgmlType::F32 => &kernels.gemv_f32,
                _ => &kernels.gemv_q8k0,
            };
            let ooff = (os * O_SLOT * 4) as u64;
            proj_sets.push(mk_set(vk, k, &[(&wb.buf, 0), (&mix, 0), (&o, ooff)]));
        }
        let wo_set = mk_set(vk, &kernels.gemv_q8k0, &[(&wb.buf, 0), (&wo_in, 0), (&wo_out, 0)]);
        eprintln!("[qwen4-mtp] own QSA GPU state: ctx {ctx} (layer {mtp_layer})");
        Ok(Self {
            khist, vhist, pool, prep_set, select_set, attend_set,
            o, tmp, sel, attn, proj_sets, wo_set, tab_word: wb.tab_word,
        })
    }

    /// Full MTP QSA step: five input projections (from `mix` into O slots
    /// 0..4), `qsa_prep` (layer = mtp_layer, slot 0), dense `qsa_select`,
    /// `qsa_attend`, and `attn_output` -> `wo_out`.
    fn step(
        &self,
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        mats: &[MatRef],
        mtp_layer: usize,
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        wo_in: &Buffer,
        rope_pos: u32,
    ) -> Result<(), String> {
        let n_cells = pos + 1;
        let n_pool = n_cells / QSA_KPOOL as u32;
        let n_sel = n_cells.min((QSA_TOPK + QSA_KPOOL - 1) as u32);
        for (i, os) in [4usize, 5, 0, 1, 2].iter().enumerate() {
            dispatch_gemv(vk, kernels, cmd, self.proj_sets[i], &mats[*os], self.tab_word)?;
            barrier(vk, cmd);
        }
        kernels.qsa_prep.dispatch(
            vk, cmd, self.prep_set,
            &push_u32s(&[
                mtp_layer as u32, 0, pos, Self::CTX as u32,
                (mtp_layer * 768) as u32, theta_bits, eps_bits, 1, rope_pos,
            ]),
            [1, 1, 1],
        );
        barrier(vk, cmd);
        kernels.qsa_select.dispatch(
            vk, cmd, self.select_set,
            &push_u32s(&[
                n_cells, n_pool as u32, n_sel as u32, 0,
                (1.0f32 / (QSA_IDX_DIM as f32).sqrt()).to_bits(),
            ]),
            [1, 1, 1],
        );
        barrier(vk, cmd);
        kernels.qsa_attend.dispatch(
            vk, cmd, self.attend_set,
            &push_u32s(&[0, Self::CTX as u32, n_cells, n_sel as u32]),
            [QSA_NH as u32, 1, 1],
        );
        barrier(vk, cmd);
        // Copy qsa.attn -> wo_in before the attn_output GEMV.
        unsafe { vk.device.cmd_copy_buffer(
            cmd, self.attn.buffer, wo_in.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: (QSA_NH * QSA_HD * 4) as u64 }],
        ) };
        barrier(vk, cmd);
        dispatch_gemv(vk, kernels, cmd, self.wo_set, &mats[3], self.tab_word)?;
        Ok(())
    }

    /// Advance MTP QSA KV/pool state by one token (projections + qsa_prep
    /// only; no select/attend/wo). `mix` holds the mHC attn-read vector.
    pub fn prep_only(
        &self,
        vk: &Vulkan,
        kernels: &FwdKernels,
        cmd: vk::CommandBuffer,
        mats: &[MatRef],
        mtp_layer: usize,
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        rope_pos: u32,
    ) -> Result<(), String> {
        for (i, os) in [4usize, 5, 0, 1, 2].iter().enumerate() {
            dispatch_gemv(vk, kernels, cmd, self.proj_sets[i], &mats[*os], self.tab_word)?;
            barrier(vk, cmd);
        }
        kernels.qsa_prep.dispatch(
            vk, cmd, self.prep_set,
            &push_u32s(&[
                mtp_layer as u32, 0, pos, Self::CTX as u32,
                (mtp_layer * 768) as u32, theta_bits, eps_bits, 1, rope_pos,
            ]),
            [1, 1, 1],
        );
        Ok(())
    }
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

/// Re-quantize one f32 row (length multiple of 256) to a Q6_K block row
/// (210 bytes per 256 values). Used for the opt-in Q6_K lm_head: the GGUF
/// stores `output.weight` as Q8_0 (515 MiB); a Q6_K head is ~398 MiB, enough
/// to fit a 38th expert-cache slot (~98 MiB short at 37 slots). Scale/group
/// layout matches `dequant_q6_k`: scales[16] cover consecutive 16-value
/// groups; ql carries low nibbles and qh the high 2 bits.
pub(crate) fn quantize_q6_k_row(x: &[f32], out: &mut Vec<u8>) {
    let nb = x.len() / 256;
    for b in 0..nb {
        let xb = &x[b * 256..(b + 1) * 256];
        let mut amax = [0f32; 16];
        for g in 0..16 {
            let mut m = 0f32;
            for t in 0..16 {
                let a = xb[g * 16 + t].abs();
                if a > m {
                    m = a;
                }
            }
            amax[g] = m;
        }
        let block_max = amax.iter().copied().fold(0f32, f32::max);
        let d = block_max / (32.0 * 127.0);
        let mut sc = [0i8; 16];
        let mut scales = [0f32; 16];
        if d > 0.0 {
            for g in 0..16 {
                let sv = (amax[g] / (32.0 * d)).round().clamp(1.0, 127.0);
                sc[g] = sv as i8;
                scales[g] = d * sv;
            }
        }
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        for g in 0..16 {
            for t in 0..16 {
                let v = xb[g * 16 + t];
                let q = if scales[g] > 0.0 {
                    (v / scales[g]).round().clamp(-32.0, 31.0) as i32 + 32
                } else {
                    32
                };
                let q = (q & 63) as u32;
                let n128 = g / 8;
                let gp = g % 8;
                let is = gp % 2;
                let part = gp / 2;
                let l = is * 16 + t;
                let lo = (q & 15) as u8;
                let hi = ((q >> 4) & 3) as u8;
                match part {
                    0 => {
                        ql[n128 * 64 + l] |= lo;
                        qh[n128 * 32 + l] |= hi;
                    }
                    1 => {
                        ql[n128 * 64 + l + 32] |= lo;
                        qh[n128 * 32 + l] |= hi << 2;
                    }
                    2 => {
                        ql[n128 * 64 + l] |= lo << 4;
                        qh[n128 * 32 + l] |= hi << 4;
                    }
                    _ => {
                        ql[n128 * 64 + l + 32] |= lo << 4;
                        qh[n128 * 32 + l] |= hi << 6;
                    }
                }
            }
        }
        out.extend_from_slice(&ql);
        out.extend_from_slice(&qh);
        for g in 0..16 {
            out.push(sc[g] as u8);
        }
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
    }
}

    struct BatchCpuWork {
        _mact: Vec<f32>,
        mout: Vec<f32>,
        _actq: Vec<crate::cpu_share::Q8KBlock>,
        _xq: Vec<crate::cpu_share::Q8KBlock>,
        _slot_lists: Vec<Vec<u32>>,
        ws_slot: Vec<f32>,
        slot_row: Vec<u32>,
        row_list: Vec<usize>,
        total: usize,
        hidden: usize,
        l: usize,
        maxrows: usize,
        n_tasks: usize,
        t_build: f64,
        trace: bool,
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
        n_used: usize,
        vocab: usize,
        recurrent: &[bool],
        hc: usize,
        lo_rank: usize,
        eps: f32,
        ssm_groups: usize,
        ssm_rank: usize,
        ssm_state: usize,
        ssm_conv: usize,
        qsa: QsaGpuCfg,
        qsa_ctx_hint: Option<usize>,
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let vk = Vulkan::new()?;
        let kernels = FwdKernels::new(&vk)?;
        let pool = vk.create_command_pool(vk.compute.family);
        const RING: usize = 8;
        let cmds = vk.allocate_command_buffers(pool, 2 + RING as u32);
        let cmd = cmds[0];
        let snap_pool = vk.create_command_pool(vk.compute.family);
        let snap_cmd = vk.allocate_command_buffers(snap_pool, 1)[0];
        let moe_cmd = cmds[1];
        let ring_cmds: Vec<vk::CommandBuffer> = cmds[2..].to_vec();
        let fence = vk.create_fence();
        let moe_fence = vk.create_fence();
        let ring_fences: Vec<vk::Fence> = (0..RING).map(|_| vk.create_fence()).collect();
        // Host-visible mapped I/O vectors.
        let x_cap = X_SLOT;
        let o_cap = vocab.max(O_SLOT * N_OSLOT);
        let x_buf = alloc_f32(&vk, (X_SLOT * N_XSLOT) as u64, true)?;
        let o_buf = alloc_f32(&vk, o_cap as u64, true)?;
        // Round 132: device-local e2e scratch (host-visible staging below).
        let batch_x = alloc_f32(&vk, (BATCH_M * BATCH_X_CAP) as u64, false)?;
        let batch_o = alloc_f32(&vk, (BATCH_M * BATCH_O_CAP) as u64, false)?;
        let batch_x_host = alloc_f32(&vk, (BATCH_M * BATCH_X_CAP) as u64, true)?;
        let batch_o_host = alloc_f32(&vk, (BATCH_M * BATCH_O_CAP) as u64, true)?;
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

        // ---- head: output.weight Q6_K (or opt-in Q6_K re-quantization)
        let head_name = "output.weight";
        let ht = g.tensor(head_name).ok_or("missing output.weight")?;
        let hb = g.tensor_bytes(head_name).ok_or("cannot read output.weight")?;
        let head_q6 = std::env::var("INF_QWEN4_HEAD_Q6")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
            && ht.ty != GgmlType::Q6_K;
        let (head_wb, head_ty) = if head_q6 {
            if ht.ty != GgmlType::Q8_0 || hidden % 256 != 0 || hidden % 32 != 0 {
                return Err(format!(
                    "INF_QWEN4_HEAD_Q6: unsupported head type {} (need Q8_0, hidden%256==0)",
                    ht.ty.name()
                ));
            }
            let rowb = (hidden / 32) * 34;
            if hb.len() < vocab * rowb {
                return Err("INF_QWEN4_HEAD_Q6: output.weight too short".into());
            }
            let t_q = Instant::now();
            let mut q6: Vec<u8> = Vec::with_capacity(vocab * (hidden / 256) * 210);
            let mut row = vec![0f32; hidden];
            for r in 0..vocab {
                let rb = &hb[r * rowb..(r + 1) * rowb];
                dequantize_row(ht.ty, rb, &mut row)
                    .map_err(|e| format!("head q6 dequant row {r}: {e}"))?;
                quantize_q6_k_row(&row, &mut q6);
            }
            let (wb, _) = build_weight_buffer(&vk, &kernels, &[&q6], &x_buf, &o_buf, &extra_tab)?;
            eprintln!(
                "[qwen4-gpu] head Q6_K re-quantized from {} in {:.2}s ({:.1} MiB vs {:.1} MiB)",
                ht.ty.name(),
                t_q.elapsed().as_secs_f64(),
                q6.len() as f64 / (1024.0 * 1024.0),
                hb.len() as f64 / (1024.0 * 1024.0)
            );
            drop(q6);
            (wb, GgmlType::Q6_K)
        } else {
            let (wb, _) = build_weight_buffer(&vk, &kernels, &[hb], &x_buf, &o_buf, &extra_tab)?;
            (wb, ht.ty)
        };
        let head_mat = MatRef {
            off: 0,
            ty: head_ty,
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
        let batch_res: Vec<Buffer> = (0..BATCH_M)
            .map(|_| alloc_f32(&vk, mhc_dim as u64, false))
            .collect::<Result<Vec<_>, _>>()?;
        let batch_res_host = alloc_f32(&vk, (BATCH_M * mhc_dim) as u64, true)?;
        let batch_xn = alloc_f32(&vk, (BATCH_M * mhc_dim) as u64, false)?;
        let batch_lo = alloc_f32(&vk, (BATCH_M * lo_rank) as u64, false)?;
        let qsa_in = alloc_f32(&vk, (BATCH_M * QSA_IN_ROW) as u64, false)?;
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
        // int8-dot Q8_0 head (gemv_i8_q8_0: x quantized to int8 in LDS, 16
        // rows/WG) is the default: ~1-4 % faster decode, and greedy output is
        // identical on the tested near-tie prompts (Germany Berlin, France,
        // 2+2). `INF_QWEN4_DENSE_I8=0` restores the f32-x head.
        let head_i8_set = if (head_mat.ty == GgmlType::Q8_0 || head_mat.ty == GgmlType::Q6_K)
            && std::env::var("INF_QWEN4_DENSE_I8")
                .map(|v| {
                    let v = v.to_ascii_lowercase();
                    !(v == "0" || v == "false" || v == "off" || v == "none")
                })
                .unwrap_or(true)
        {
            let i8k = if head_mat.ty == GgmlType::Q6_K {
                &kernels.gemv_i8_q6k
            } else {
                &kernels.gemv_i8_q8k0
            };
            Some(mk_set(
                &vk,
                i8k,
                &[(&head_wb.buf, 0), (&mhc_mix, 0), (&o_buf, 0)],
            ))
        } else {
            None
        };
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
        // Round 133: per-row descriptor sets for the batched QSA path.
        let mut qsa_bf16_row_sets: Vec<[vk::DescriptorSet; 4]> = Vec::with_capacity(BATCH_M);
        for r in 0..BATCH_M {
            let x_off = (r * hidden * 4) as u64;
            let mut row = [vk::DescriptorSet::null(); 4];
            for (k, &slot) in QSA_BF16_SLOTS.iter().enumerate() {
                let o_off = ((r * QSA_IN_ROW + slot * O_SLOT) * 4) as u64;
                row[k] = mk_set(
                    &vk,
                    &kernels.gemv_bf16,
                    &[(&dense_wb.buf, 0), (&batch_x, x_off), (&qsa_in, o_off)],
                );
            }
            qsa_bf16_row_sets.push(row);
        }
        let mhc_combine_wo_row_sets: Vec<vk::DescriptorSet> = (0..BATCH_M)
            .map(|r| {
                mk_set(
                    &vk,
                    &kernels.mhc_combine,
                    &[(&mhc_res, 0), (&batch_o, (r * hidden * 4) as u64), (&mhc_inj, 0)],
                )
            })
            .collect();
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
        // Host-visible so the CPU-share MoE path can read the ffn mixed input
        // without a separate staging copy (host path only; 8 KB per layer).
        let mhc_mix_dev = alloc_f32(&vk, hidden as u64, true)?;
        // Host staging for CPU-computed missed-expert down outputs (8 slots x hidden).
        let cpu_o_host = alloc_f32(&vk, (8 * hidden) as u64, true)?;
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
        let router_dev = alloc_f32(&vk, n_experts as u64, false)?;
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
        let mhc_router_logits_set = mk_set(
            &vk,
            &kernels.gemv_f32,
            &[(&router_w, 0), (&mhc_mix_dev, 0), (&router_dev, 0)],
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
        let batch_ba = alloc_f32(&vk, (BATCH_M * 2 * ssm_rank) as u64, false)?;
        let batch_inj = alloc_f32(&vk, (BATCH_M * hc) as u64, false)?;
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
        let mut expert_mmap: Vec<[usize; 3]> = Vec::with_capacity(n_layer);
        let mut arena_idx = vec![[usize::MAX; 3]; n_layer];
        let mut arena_bytes = 0u64;
        let mut max_stride = 0u64;
        for l in 0..n_layer {
            let mut ty = [GgmlType::Q8_0; 3];
            let mut per = [0u64; 3];
            let mut mm = [0usize; 3];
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
                let raw = g.tensor_bytes(&name).ok_or_else(|| format!("cannot read {name}"))?;
                // Q4_K routed experts are converted to Q6_K on load so the
                // existing Q6_K GPU dev-cache and batch CPU MoE fast paths
                // work on Q4_K_XL packs (e.g. trunk40-Qwen4-35B-A3B-UD-Q4_K_XL).
                let q4k_convert = matches!(t.ty, GgmlType::Q4_K | GgmlType::Q5_K)
                    && t.dims.len() == 3
                    && std::env::var("INF_QWEN4_Q4K_TO_Q6K")
                        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                        .unwrap_or(false);
                let owned: Vec<u8>;
                let data: &[u8] = if q4k_convert {
                    let in_dim = t.dims[0] as usize;
                    let rows = t.dims[1] as usize * n_experts;
                    let rb = t.ty.block_layout().unwrap().1 as usize * (in_dim / 256);
                    let mut conv = Vec::with_capacity(rows * (in_dim / 256) * 210);
                    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
                    let chunk = rows.div_ceil(nt);
                    let parts: Vec<Vec<u8>> = std::thread::scope(|sc| {
                        (0..nt).map(|ci| sc.spawn(move || {
                            let r0 = ci * chunk;
                            let r1 = (r0 + chunk).min(rows);
                            let mut out = Vec::with_capacity((r1 - r0) * (in_dim / 256) * 210);
                            let mut tmp = vec![0f32; in_dim];
                            for r in r0..r1 {
                                dequantize_row(t.ty, &raw[r * rb..(r + 1) * rb], &mut tmp)
                                    .expect("Q4_K dequant");
                                quantize_q6_k_row(&tmp, &mut out);
                            }
                            out
                        })).collect::<Vec<_>>().into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for p in parts { conv.extend_from_slice(&p); }
                    owned = conv;
                    if k == 0 && l == 0 {
                        eprintln!("[qwen4-gpu] converting routed Q4_K experts to Q6_K on load");
                    }
                    &owned
                } else {
                    raw
                };
                mm[k] = if q4k_convert { 0 } else { raw.as_ptr() as usize };
                ty[k] = if q4k_convert { GgmlType::Q6_K } else { t.ty };
                if data.len() % n_experts != 0 {
                    return Err(format!("{name}: byte_size {} not divisible by {n_experts}", data.len()));
                }
                per[k] = (data.len() / n_experts) as u64;
                let host = unsafe {
                    VirtualAlloc(std::ptr::null_mut(), data.len(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
                } as *mut u8;
                if host.is_null() {
                    return Err(format!("VirtualAlloc failed for {name} ({} bytes)", data.len()));
                }
                unsafe {
                    std::ptr::copy_nonoverlapping(data.as_ptr(), host, data.len());
                }
                if q4k_convert { mm[k] = host as usize; }
                match vk.import_host_buffer(
                    host as *mut c_void,
                    data.len() as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
                ) {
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
            expert_mmap.push(mm);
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
        // Reserve ~0.6 GiB for the MTP head + dense blk.40 before sizing the
        // expert cache; otherwise 41 slots starves the MTP GPU head and forces
        // the slow 248k-logits host head fallback (3.6 tok/s vs 8.8 tok/s).
        let mtp_slot_cap = if std::env::var_os("INF_QWEN4_MTP").is_some() {
            36usize
        } else {
            CACHE_SLOTS_MAX
        };
        let mut slots = match slots_env {
            Some(s) => {
                let req = s.clamp(1, mtp_slot_cap);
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
        // Large-expert packs (Q6_K: ~98 MiB per slot across 40 layers) can
        // exhaust VRAM late in init when auto-fit scoops up almost all of the
        // current free budget (observed: auto picked 41 slots on a quiet
        // desktop, then `vkAllocateMemory` failed for a tiny buffer and the
        // engine silently fell back to the CPU reference). Default to a safe
        // 32-slot cache; 36-38 fits only on a quiet desktop and is opt-in via
        // INF_QWEN4_CACHE_SLOTS. Small-expert packs (IQ3 ~44 MiB/slot) keep the
        // existing auto-fit behavior.
        if slots_env.is_none() && per_slot_bytes(1) > 64 * 1024 * 1024 && slots > 32 {
            slots = 32;
        }
        if slots_env.is_none()
            && std::env::var_os("INF_QWEN4_HOST_QSA").is_none()
            && std::env::var_os("INF_QWEN4_HOST_MOE").is_none()
            && std::env::var_os("INF_QWEN4_GPU_TRACE").is_none()
        {
            if let Some(c) = qsa_ctx_hint.filter(|&c| c <= QSA_MAX_CTX) {
                let ctx_al = (c.max(1) + QSA_KPOOL - 1) / QSA_KPOOL * QSA_KPOOL;
                let qsa_layers = recurrent.iter().filter(|r| !**r).count();
                // K/V history: q8_0 by default (144 words/cell), f16 via env
                // (256 words/cell); the indexer pool stays f32.
                let kvw = if qsa_kv_f16() {
                    QSA_NKV * (QSA_HD / 2)
                } else {
                    QSA_KVW
                };
                let qsa_bytes = 2 * qsa_layers * ctx_al * kvw * 4
                    + (qsa_layers * (ctx_al / QSA_KPOOL) * QSA_IDX_DIM
                        + qsa_layers * QSA_KPOOL * QSA_IDX_DIM)
                        * 4;
                let qsa_bytes = qsa_bytes as u64;
                if qsa_bytes > 120 * 1024 * 1024 {
                    let per_slot = cache_data_for(1).max(1);
                    let need =
                        qsa_bytes + QSA_FREE_MARGIN_MIB * 1048576;
                    let base = QSA_BASE_FREE_MIB * 1048576;
                    let extra = need.saturating_sub(base);
                    let cap = 90usize
                        .saturating_sub(extra.div_ceil(per_slot) as usize)
                        .max(8);
                    if slots > cap {
                        slots = cap;
                    }
                }
            }
        }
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
        if table_bytes > 0 && x_buf.size >= table_bytes {
            // Reuse the host-visible x_buf for this small table upload: avoids
            // allocating a fresh staging buffer when the host-visible heap is
            // nearly full (36/38 cache slots under external GPU load).
            upload_bytes_at_reuse_host(&vk, &cbuf, cache_data, &x_buf, &tbuf)?;
        } else {
            upload_bytes_at(&vk, &cbuf, cache_data, &tbuf)?;
        }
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
        // ---- GPU-decided MoE (round 106): per-layer meta (64 u32 words),
        //      device cache LRU state (ids/tick per layer x slot), select +
        //      device cache-fill + meta-driven MoE kernel sets, and the async
        //      submit ring.
        let moe_meta = alloc_bytes(&vk, (n_layer * GPU_MOE_META_WORDS * 4) as u64)?;
        let moe_meta_host = alloc_f32(&vk, (n_layer * GPU_MOE_META_WORDS) as u64, true)?;
        let cache_ids_dev = alloc_bytes(&vk, (n_layer * slots * 4) as u64)?;
        upload_bytes(&vk, &cache_ids_dev, &vec![0xFFu8; n_layer * slots * 4])?;
        let cache_tick_dev = alloc_bytes(&vk, (n_layer * slots * 4) as u64)?;
        upload_bytes(&vk, &cache_tick_dev, &vec![0u8; n_layer * slots * 4])?;
        let moe_select_set = mk_set(
            &vk,
            &kernels.moe_select,
            &[
                (&router_dev, 0),
                (&moe_meta, 0),
                (&cache_ids_dev, 0),
                (&cache_tick_dev, 0),
            ],
        );
        let moe_cache_copy_sets: Vec<vk::DescriptorSet> = (0..n_layer)
            .map(|l| {
                mk_set(
                    &vk,
                    &kernels.moe_cache_copy,
                    &[
                        (&arena[arena_idx[l][0]], 0),
                        (&arena[arena_idx[l][1]], 0),
                        (&arena[arena_idx[l][2]], 0),
                        (&cache.buf, 0),
                        (&moe_meta, 0),
                    ],
                )
            })
            .collect();
        let moe_gateup_iq_dev_set = mk_set(
            &vk,
            &kernels.gemv_iq_gateup_dev,
            &[
                (&cache.buf, 0),
                (&mhc_mix_dev, 0),
                (&x_buf, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_down8_iq_dev_set = mk_set(
            &vk,
            &kernels.gemv_iq_down8_dev,
            &[
                (&cache.buf, 0),
                (&x_buf, 0),
                (&o_buf, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_extra_gateup_dev_set = mk_set(
            &vk,
            &kernels.gemv_iq_extra_batch_dev,
            &[
                (&cache.buf, 0),
                (&mhc_mix_dev, 0),
                (&o_buf, 0),
                (&extra_tab, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_extra_down_dev_set = mk_set(
            &vk,
            &kernels.gemv_iq_extra_batch_dev,
            &[
                (&cache.buf, 0),
                (&x_buf, 0),
                (&o_buf, 0),
                (&extra_tab, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_gateup_q6k_dev_set = mk_set(
            &vk,
            &kernels.gemv_q6k_gateup_dev,
            &[
                (&cache.buf, 0),
                (&mhc_mix_dev, 0),
                (&x_buf, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_down_q6k_dev_set = mk_set(
            &vk,
            &kernels.gemv_q6k_down_dev,
            &[
                (&cache.buf, 0),
                (&x_buf, 0),
                (&o_buf, 0),
                (&moe_meta, 0),
            ],
        );
        let moe_reduce_dev_set = mk_set(
            &vk,
            &kernels.moe_reduce_mix_dev,
            &[
                (&o_buf, 0),
                (&mhc_mix_dev, 0),
                (&shexp_gate_gpu, 0),
                (&moe_out_dev, 0),
                (&moe_meta, 0),
            ],
        );
        // ---- QSA GPU attention (round 107): per-layer norm vectors, RoPE
        //      inverse frequencies, fixed scratch; ctx-sized K/V history and
        //      pool state are allocated in `prepare_qsa` once the context
        //      length is known.
        let qsa_tmp = alloc_f32(&vk, 8704, false)?;
        let qsa_sel = alloc_f32(&vk, 2060, false)?;
        let qsa_attn = alloc_f32(&vk, (QSA_NH * QSA_HD) as u64, false)?;
        #[cfg(feature = "qwen4-mtp")]
        let qsa_norms_layers = n_layer + 1;
        #[cfg(not(feature = "qwen4-mtp"))]
        let qsa_norms_layers = n_layer;
        let mut qsa_norms_bytes = vec![0u8; qsa_norms_layers * 768 * 4];
        let mut qsa_slots: Vec<Option<usize>> = vec![None; n_layer];
        let mut qsa_n = 0usize;
        for l in 0..n_layer {
            if recurrent.get(l).copied().unwrap_or(false) {
                continue;
            }
            let pre = format!("blk.{l}.");
            let qn = load_tensor_f32(&g, &format!("{pre}attn_q_norm.weight"))?;
            let kn = load_tensor_f32(&g, &format!("{pre}attn_k_norm.weight"))?;
            let iqn = load_tensor_f32(&g, &format!("{pre}indexer.q_norm.weight"))?;
            let ikn = load_tensor_f32(&g, &format!("{pre}indexer.k_norm.weight"))?;
            if qn.len() != QSA_HD
                || kn.len() != QSA_HD
                || iqn.len() != QSA_IDX_DIM
                || ikn.len() != QSA_IDX_DIM
            {
                return Err(format!(
                    "qsa norms: layer {l} lengths {}/{}/{}/{}",
                    qn.len(),
                    kn.len(),
                    iqn.len(),
                    ikn.len()
                ));
            }
            qsa_slots[l] = Some(qsa_n);
            qsa_n += 1;
            let base = l * 768 * 4;
            for (i, v) in qn.iter().enumerate() {
                qsa_norms_bytes[base + i * 4..base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in kn.iter().enumerate() {
                qsa_norms_bytes[base + (256 + i) * 4..base + (256 + i) * 4 + 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in iqn.iter().enumerate() {
                qsa_norms_bytes[base + (512 + i) * 4..base + (512 + i) * 4 + 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
            for (i, v) in ikn.iter().enumerate() {
                qsa_norms_bytes[base + (640 + i) * 4..base + (640 + i) * 4 + 4]
                    .copy_from_slice(&v.to_le_bytes());
            }
        }
        #[cfg(feature = "qwen4-mtp")]
        if let Some(path) = std::env::var("INF_QWEN4_MTP").ok() {
            if let Ok(mg) = GgufSet::open(&path) {
                let pre = format!("blk.{n_layer}.");
                let qn = load_tensor_f32(&mg, &format!("{pre}attn_q_norm.weight"));
                let kn = load_tensor_f32(&mg, &format!("{pre}attn_k_norm.weight"));
                let iqn = load_tensor_f32(&mg, &format!("{pre}indexer.q_norm.weight"));
                let ikn = load_tensor_f32(&mg, &format!("{pre}indexer.k_norm.weight"));
                if let (Ok(qn), Ok(kn), Ok(iqn), Ok(ikn)) = (qn, kn, iqn, ikn) {
                    if qn.len() == QSA_HD && kn.len() == QSA_HD
                        && iqn.len() == QSA_IDX_DIM && ikn.len() == QSA_IDX_DIM
                    {
                        let base = n_layer * 768 * 4;
                        for (i, v) in qn.iter().enumerate() {
                            qsa_norms_bytes[base + i * 4..base + i * 4 + 4].copy_from_slice(&v.to_le_bytes());
                        }
                        for (i, v) in kn.iter().enumerate() {
                            qsa_norms_bytes[base + (256 + i) * 4..base + (256 + i) * 4 + 4]
                                .copy_from_slice(&v.to_le_bytes());
                        }
                        for (i, v) in iqn.iter().enumerate() {
                            qsa_norms_bytes[base + (512 + i) * 4..base + (512 + i) * 4 + 4]
                                .copy_from_slice(&v.to_le_bytes());
                        }
                        for (i, v) in ikn.iter().enumerate() {
                            qsa_norms_bytes[base + (640 + i) * 4..base + (640 + i) * 4 + 4]
                                .copy_from_slice(&v.to_le_bytes());
                        }
                        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
                            eprintln!("[mtp-cmp] packed kn0={:.5} qn0={:.5} base={} theta={}", kn[0], qn[0], base, qsa.theta);
                        }
                        eprintln!("[qwen4-mtp] QSA norms packed at norm slot {n_layer}");
                    }
                }
            }
        }
        let qsa_norms = alloc_bytes(&vk, qsa_norms_bytes.len() as u64)?;
        upload_bytes(&vk, &qsa_norms, &qsa_norms_bytes)?;
        let mut rope_bytes = vec![0u8; 32 * 4];
        for j in 0..32 {
            let inv = qsa.theta.powf(-2.0 * j as f32 / QSA_NROT as f32);
            rope_bytes[j * 4..j * 4 + 4].copy_from_slice(&inv.to_le_bytes());
        }
        let qsa_rope_inv = alloc_bytes(&vk, 32 * 4)?;
        upload_bytes(&vk, &qsa_rope_inv, &rope_bytes)?;
        #[cfg(feature = "qwen4-mtp")]
        let mtp_head = std::env::var("INF_QWEN4_MTP")
            .ok()
            .filter(|_| std::env::var("INF_QWEN4_MTP_GPU_HEAD").map(|v| v != "0").unwrap_or(true))
            .and_then(|p| match MtpHeadGpu::open(&vk, &kernels, cmd, &p, &qsa_norms, &qsa_rope_inv, n_layer) {
                Ok(h) => Some(h),
                Err(e) => {
                    eprintln!("[qwen4-mtp] GPU head disabled ({e})");
                    None
                }
            });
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
            router_dev,
            mhc_router_logits_set,
            moe_meta,
            moe_meta_host,
            cache_ids_dev,
            cache_tick_dev,
            moe_select_set,
            moe_cache_copy_sets,
            moe_gateup_iq_dev_set,
            moe_down8_iq_dev_set,
            moe_gateup_q6k_dev_set,
            moe_down_q6k_dev_set,
            moe_extra_gateup_dev_set,
            moe_extra_down_dev_set,
            moe_reduce_dev_set,
            moe_clock: std::cell::Cell::new(0),
            cpu_o_host,
            cache_seen: std::cell::RefCell::new(vec![vec![0u32; n_experts]; n_layer]),
            cpu_pool: std::cell::RefCell::new(None),
            ring_cmds,
            ring_fences,
            ring_pending: (0..RING).map(|_| std::cell::Cell::new(false)).collect(),
            ring_next: std::cell::Cell::new(0),
            qsa_cfg: qsa,
            qsa_slots,
            qsa_n,
            qsa_norms,
            qsa_rope_inv,
            qsa_tmp,
            qsa_sel,
            qsa_attn,
            qsa_state: std::cell::RefCell::new(None),
            qsa_on: std::cell::Cell::new(false),
            qsa_ctx: std::cell::Cell::new(0),
            qsa_attempted: std::cell::Cell::new(0),
            snap_buf: None,
            snap_dev: Vec::new(),
            snap_cmd,
            snap_pool,
            wo_qsa_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            x_buf,
            o_buf,
        batch_x,
        batch_o,
        batch_x_host,
        batch_o_host,
            batch_gemm_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            batch_xn_gemm_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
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
            batch_res,
            batch_res_host,
            batch_ba,
            batch_inj,
            batch_xn,
            batch_lo,
            qsa_in,
            qsa_bf16_row_sets,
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
            head_i8_set,
            hc_norm_gpu,
            gdn_blk_dev,
            moe_out_dev,
            mhc_combine_moe_set,
            mhc_combine_gdn_set,
            wo_in,
            wo_out,
            wo_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            mhc_combine_wo_set,
            mhc_combine_wo_row_sets,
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
            n_used,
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
            expert_mmap,
            arena_idx,
            prefill_phase: std::cell::Cell::new(false),
            prefill_admit: std::cell::Cell::new(4),
            calls: std::cell::Cell::new(0),
            #[cfg(feature = "qwen4-mtp")]
            mtp_head,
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

    /// Select the GEMM kernel `dispatch_gemm` will use for `ty`, returning
    /// `(kernel, n64_tile, tag)`; `tag` keys the descriptor-set cache.
    fn gemm_batch_kernel_mode(
        &self,
        ty: GgmlType,
        force_n32: bool,
    ) -> Result<(&Kernel, bool, u8), String> {
        if let Some(code) = iq_ty_code(ty) {
            let n64 = (code == 4 || code == 5)
                || std::env::var("INF_IQ_GEMM64").map(|v| v != "0").unwrap_or(true);
            let k = if n64 {
                match code {
                    2 => &self.kernels.gemm_iq3x_n64,
                    3 => &self.kernels.gemm_iq3s_n64,
                    1 => &self.kernels.gemm_iq2s_n64,
                    4 => &self.kernels.gemm_iq4xs_n64,
                    5 => &self.kernels.gemm_iq4nl_n64,
                    _ => &self.kernels.gemm_iq_n64,
                }
            } else {
                &self.kernels.gemm_iq
            };
            return Ok((k, n64, (0x80u32 | (code << 1) | n64 as u32) as u8));
        }
        let n64_on = std::env::var("INF_GEMM64").map(|v| v != "0").unwrap_or(true);
        let use_n64 =
            matches!(ty, GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q8_0) && n64_on && !force_n32;
        let (k, tag) = match ty {
            GgmlType::Q4_K if use_n64 => (&self.kernels.gemm_q4k_n64, 0x10u8),
            GgmlType::Q4_K => (&self.kernels.gemm_q4k, 0x11),
            GgmlType::Q5_K if use_n64 => (&self.kernels.gemm_q5k_n64, 0x12),
            GgmlType::Q5_K => (&self.kernels.gemm_q5k, 0x13),
            GgmlType::Q6_K => (&self.kernels.gemm_q6k, 0x14),
            GgmlType::Q8_0 if use_n64 => (&self.kernels.gemm_q8k0_n64, 0x15),
            GgmlType::Q8_0 => (&self.kernels.gemm_q8k0, 0x16),
            t => {
                return Err(format!(
                    "batch_gemm: unsupported type {} (Q4_K/Q5_K/Q6_K/Q8_0/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS; BF16/F32 fall back per-row)",
                    t.name()
                ));
            }
        };
        Ok((k, use_n64, tag))
    }

    fn gemm_batch_kernel(&self, ty: GgmlType) -> Result<(&Kernel, bool, u8), String> {
        self.gemm_batch_kernel_mode(ty, false)
    }

    fn gemm_batch_set(
        &self,
        kind: WKind,
        ty: GgmlType,
        force_n32: bool,
    ) -> Result<vk::DescriptorSet, String> {
        let (kern, _, tag) = self.gemm_batch_kernel_mode(ty, force_n32)?;
        let key = (kind.id(), tag);
        if let Some(&s) = self.batch_gemm_sets.borrow().get(&key) {
            return Ok(s);
        }
        let wb = self.wbuf(kind);
        let set = mk_set(
            &self.vk,
            kern,
            &[(&wb.buf, 0), (&self.batch_x, 0), (&self.batch_o, 0)],
        );
        self.batch_gemm_sets.borrow_mut().insert(key, set);
        Ok(set)
    }

    /// Round-129 batched dense projection: `C[m, out] = X[m, in] @ W^T` for
    /// `m <= 16`, using the existing `gemm_*` kernels on the resident weights
    /// buffer `kind` (Dense/Shared). `x` is row-major `[m, in_dim]`; returns
    /// row-major `[m, out_dim]`. This is the projection primitive for a future
    /// layer-major batch prefill; it does not touch model state.
    fn batch_gemm_impl(
        &self,
        kind: WKind,
        mat: &MatRef,
        x: &[f32],
        m: usize,
        force_n32: bool,
    ) -> Result<Vec<f32>, String> {
        let ind = mat.in_dim as usize;
        let outd = mat.out_dim as usize;
        if m == 0 || m > BATCH_M {
            return Err(format!("batch_gemm: m={m} not in 1..={BATCH_M}"));
        }
        if ind > BATCH_X_CAP || outd > BATCH_O_CAP {
            return Err(format!(
                "batch_gemm: shape {m}x{ind}->{outd} exceeds scratch caps {BATCH_X_CAP}/{BATCH_O_CAP}"
            ));
        }
        if x.len() != m * ind {
            return Err(format!(
                "batch_gemm: x len {} != m*in_dim {}",
                x.len(),
                m * ind
            ));
        }
        let wb = self.wbuf(kind);
        let set = self.gemm_batch_set(kind, mat.ty, force_n32)?;
        unsafe {
            let p = self.vk.map_raw(&self.batch_x_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, m * ind);
            self.vk.unmap(&self.batch_x_host);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        // Stage host x into device-local batch_x (e2e path uses device-local
        // scratch directly; this public API pays one copy each way).
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.batch_x_host.buffer,
                self.batch_x.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (m * ind * 4) as u64,
                }],
            );
        }
        self.batch_post_transfer(self.cmd);
        if force_n32 && iq_ty_code(mat.ty).is_none() {
            // Local n32 dispatch for kernels whose n64 tile loses (Q5_K wo).
            let k = match mat.ty {
                GgmlType::Q4_K => &self.kernels.gemm_q4k,
                GgmlType::Q5_K => &self.kernels.gemm_q5k,
                GgmlType::Q6_K => &self.kernels.gemm_q6k,
                GgmlType::Q8_0 => &self.kernels.gemm_q8k0,
                t => return Err(format!("n32 GEMM: unsupported type {}", t.name())),
            };
            let gx = mat.out_dim.div_ceil(32).max(1);
            let gy = (m as u32).div_ceil(16).max(1);
            k.dispatch(
                &self.vk,
                self.cmd,
                set,
                &push_u32s(&[mat.off, mat.in_dim, mat.out_dim, m as u32]),
                [gx, gy, 1],
            );
        } else {
            // `dispatch_gemm` selects the same kernel/geometry as `gemm_batch_kernel`.
            dispatch_gemm(
                &self.vk,
                &self.kernels,
                self.cmd,
                set,
                mat,
                m as u32,
                wb.tab_word,
            )?;
        }
        self.batch_pre_transfer(self.cmd);
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.batch_o.buffer,
                self.batch_o_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (m * outd * 4) as u64,
                }],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        let mut out = vec![0f32; m * outd];
        unsafe {
            let p = self.vk.map_raw(&self.batch_o_host) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), m * outd);
            self.vk.unmap(&self.batch_o_host);
        }
        self.calls.set(self.calls.get() + 1);
        Ok(out)
    }

    /// Validated batched dense projection using existing GEMMs; see
    /// `batch_project` for the shape-aware policy.
    pub fn batch_gemm(
        &self,
        kind: WKind,
        mat: &MatRef,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, String> {
        self.batch_gemm_impl(kind, mat, x, m, false)
    }

    /// Shape-aware projection policy (round 129): batch GEMM where it wins,
    /// packed per-row GEMVs where the GEMM tile loses (mHC down N=260; BF16/F32
    /// without GEMM kernels). Q5_K uses n32 tiles.
    pub fn batch_projection_policy(&self, kind: WKind, mat: &MatRef) -> BatchProjectPolicy {
        if self.gemm_batch_kernel_mode(mat.ty, false).is_err() {
            return BatchProjectPolicy::PackedGemv;
        }
        // Q8_0 [8192->260] mHC down: 5 n64 WGs on 28 CUs -> slower than GEMV.
        if kind.id() == WKind::Dense.id()
            && mat.ty == GgmlType::Q8_0
            && mat.out_dim <= 320
        {
            return BatchProjectPolicy::PackedGemv;
        }
        BatchProjectPolicy::BatchGemm
    }

    /// Packed per-row GEMV fallback (`m <= 16`, 8 rows per submit with X/O
    /// slots), used for BF16/F32 and mHC-down projections.
    fn packed_gemv_project(
        &self,
        kind: WKind,
        mat: &MatRef,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, String> {
        let ind = mat.in_dim as usize;
        let outd = mat.out_dim as usize;
        let mut out = vec![0f32; m * outd];
        let mut base = 0usize;
        while base < m {
            let n = (m - base).min(8);
            let mut xs = Vec::with_capacity(n);
            for r in 0..n {
                let row = &x[(base + r) * ind..(base + r + 1) * ind];
                self.put_x(r, row)?;
                xs.push(row);
            }
            let _ = xs;
            let jobs: Vec<(WKind, MatRef, usize, usize)> =
                (0..n).map(|r| (kind, *mat, r, r)).collect();
            let outs = self.run_jobs(&jobs)?;
            for r in 0..n {
                out[(base + r) * outd..(base + r + 1) * outd].copy_from_slice(&outs[r]);
            }
            base += n;
        }
        Ok(out)
    }

    /// Shape-aware batched projection: batch GEMM where faster, packed
    /// per-row GEMV otherwise. All dense/shared/F32/BF16 projections are
    /// covered; `x` row-major `[m, in_dim]`.
    pub fn batch_project(
        &self,
        kind: WKind,
        mat: &MatRef,
        x: &[f32],
        m: usize,
    ) -> Result<Vec<f32>, String> {
        let ind = mat.in_dim as usize;
        let outd = mat.out_dim as usize;
        if m == 0 || m > BATCH_M {
            return Err(format!("batch_project: m={m} not in 1..={BATCH_M}"));
        }
        if ind > BATCH_X_CAP || outd > BATCH_O_CAP {
            return Err(format!(
                "batch_project: shape {m}x{ind}->{outd} exceeds scratch caps"
            ));
        }
        if x.len() != m * ind {
            return Err(format!(
                "batch_project: x len {} != m*in_dim {}",
                x.len(),
                m * ind
            ));
        }
        match self.batch_projection_policy(kind, mat) {
            BatchProjectPolicy::BatchGemm => {
                let force_n32 = mat.ty == GgmlType::Q5_K;
                self.batch_gemm_impl(kind, mat, x, m, force_n32)
            }
            BatchProjectPolicy::PackedGemv => self.packed_gemv_project(kind, mat, x, m),
        }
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
        // PLE key/value are read every token (84 MiB of f32 at emb_dim 2048).
        // Keeping them as Q8_0 (~21 MiB) frees ~63 MiB of VRAM, which is the
        // difference between PLE fitting and falling back to the ~10 ms host
        // PLE at a 37-slot expert cache. `gemv_q8_0` takes f32 activations.
        let key_q = quant_q8_0_weights(key, emb_dim)?;
        let val_q = quant_q8_0_weights(value, emb_dim)?;
        let key_b = alloc_bytes(&self.vk, key_q.len() as u64)?;
        upload_bytes(&self.vk, &key_b, &key_q)?;
        let val_b = alloc_bytes(&self.vk, val_q.len() as u64)?;
        upload_bytes(&self.vk, &val_b, &val_q)?;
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
            &self.kernels.gemv_q8k0,
            &[(&key_b, 0), (&emb_b, 0), (&key_out, 0)],
        );
        let set_val = mk_set(
            &self.vk,
            &self.kernels.gemv_q8k0,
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
        self.kernels.gemv_q8k0.dispatch(
            &self.vk,
            self.cmd,
            p.set_key,
            &push_u32s(&[0, p.emb_dim as u32, hc_dim as u32]),
            [hc_dim as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.gemv_q8k0.dispatch(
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

    /// Deferred variant of `ple_pipe` for the GPU-MoE pipeline: the same
    /// combine + PLE kernels are recorded on the async ring (no wait). Only
    /// used when there is a single PLE layer per token (Qwen4 layer 1), so the
    /// host `p.emb` upload cannot race an earlier deferred PLE.
    pub fn ple_pipe_deferred(&self, emb: &[f32], comb_moe: bool) -> Result<(), String> {
        let p = self.ple.as_ref().ok_or("PLE GPU pipeline not initialized")?;
        let hc_dim = p.hc * p.hidden;
        let trace = std::env::var_os("INF_QWEN4_PLE_TRACE").is_some();
        let t0 = Instant::now();
        if emb.len() != p.emb_dim {
            return Err(format!(
                "ple_pipe_deferred: emb {} vs {}",
                emb.len(),
                p.emb_dim
            ));
        }
        unsafe {
            let q = self.vk.map_raw(&p.emb) as *mut f32;
            std::ptr::copy_nonoverlapping(emb.as_ptr(), q, p.emb_dim);
            self.vk.unmap(&p.emb);
        }
        let t_map = t0.elapsed();
        let eps_bits = p.eps.to_bits();
        let inv_sqrt = (1.0f32 / (p.hidden as f32).sqrt()).to_bits();
        let hist_len = (p.kern - 1) * p.ngram;
        let (ridx, cmd) = self.ring_acquire();
        let t_ring = t0.elapsed();
        if comb_moe {
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
        }
        self.kernels.gemv_q8k0.dispatch(
            &self.vk,
            cmd,
            p.set_key,
            &push_u32s(&[0, p.emb_dim as u32, hc_dim as u32]),
            [hc_dim as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.gemv_q8k0.dispatch(
            &self.vk,
            cmd,
            p.set_val,
            &push_u32s(&[0, p.emb_dim as u32, p.hidden as u32]),
            [p.hidden as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            cmd,
            p.set_norm_key,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk,
            cmd,
            p.set_norm_q,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.ple_gate.dispatch(
            &self.vk,
            cmd,
            p.set_gate,
            &push_u32s(&[p.hidden as u32, p.hc as u32, inv_sqrt]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.ple_norm_gated.dispatch(
            &self.vk,
            cmd,
            p.set_ng,
            &push_u32s(&[p.hidden as u32, p.hc as u32, eps_bits]),
            [p.hc as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.kernels.ple_conv_add.dispatch(
            &self.vk,
            cmd,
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
        let t_rec = t0.elapsed();
        self.ring_submit(ridx);
        if trace {
            let el = t0.elapsed();
            eprintln!(
                "[qwen4-ple-gpu] map={:.2}ms ring={:.2}ms record={:.2}ms submit={:.2}ms total={:.2}ms",
                t_map.as_secs_f64() * 1000.0,
                (t_ring - t_map).as_secs_f64() * 1000.0,
                (t_rec - t_ring).as_secs_f64() * 1000.0,
                (el - t_rec).as_secs_f64() * 1000.0,
                el.as_secs_f64() * 1000.0
            );
        }
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Full GDN layer on GPU in one submit: qkv/beta-alpha projections from
    /// the dense buffer, causal conv+SiLU, gated delta rule, sigmoid-gated
    /// RMSNorm and ssm_out. Recurrent state stays in VRAM across calls.
    /// Fused delta + gnorm (Qwen4) with `INF_QWEN4_GDN_OLD=1` fallback to the
    /// separate `q35_delta` + `q4_gnorm` pair.
    fn gdn_delta_gnorm(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        off: [u32; 4],
        eps: f32,
    ) -> Result<(), String> {
        if std::env::var_os("INF_QWEN4_GDN_OLD").is_none() {
            self.kernels.q4_delta_gnorm.dispatch(
                &self.vk,
                cmd,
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
            cmd,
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
        barrier(&self.vk, cmd);
        self.kernels.q4_gnorm.dispatch(
            &self.vk,
            cmd,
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
        self.gdn_delta_gnorm(self.cmd, l, off, eps)?;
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

    /// Deferred variant of `write_residual` for the GPU-MoE pipeline: the
    /// staging->residual copy is queued on the async ring (no wait); the first
    /// GDN/QSA layer and the head wait for it in queue order.
    pub fn write_residual_deferred(&self, x: &[f32]) -> Result<(), String> {
        let dim = self.mhc_hc * self.gdn_hidden;
        if x.len() != dim {
            return Err(format!("write_residual_deferred: len {} != {dim}", x.len()));
        }
        unsafe {
            let p = self.vk.map_raw(&self.res_host) as *mut f32;
            std::ptr::copy_nonoverlapping(x.as_ptr(), p, dim);
            self.vk.unmap(&self.res_host);
        }
        let (ridx, cmd) = self.ring_acquire();
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.res_host.buffer,
                self.mhc_res.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (dim * 4) as u64,
                }],
            );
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
        self.ring_submit(ridx);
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

    /// Wait until all deferred ring/MoE work has completed. Used between
    /// prefill tokens when the final head is skipped: the next token uploads
    /// its embedding/residual into host-mapped staging buffers (`res_host`,
    /// `ple.emb`) and snapshots read device state, both of which require the
    /// previous token's submits to be finished first.
    pub fn wait_deferred(&self) -> Result<(), String> {
        unsafe {
            self.vk
                .device
                .device_wait_idle()
                .map_err(|e| format!("Qwen4 wait_deferred: {e}"))
        }
    }

    /// Finish a token in one submit: combine the last MoE output
    /// (`moe_out_dev`, `mhc_inj`) into the device residual -> head mHC read
    /// (cached norm, head down -> `mhc_lo` -> head up -> `mhc_mixed`) ->
    /// lm_head GEMV into `o_buf`; returns `logits[vocab]`.
    /// Compute logits for batch row `r` whose final MoE combine already ran
    /// (`batch_res[r]` holds the combined residual); skips the pre-head combine.
    pub fn finish_head_row(&self, r: usize) -> Result<Vec<f32>, String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let lo_rank = self.mhc_lo_rank;
        let vocab = self.o_cap;
        let eps_bits = self.mhc_eps.to_bits();
        let dim = hidden * hc * 4;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        unsafe { self.vk.device.cmd_copy_buffer(
            self.cmd, self.batch_res[r].buffer, self.mhc_res.buffer,
            &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: dim as u64 }],
        ) };
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_norm.dispatch(
            &self.vk, self.cmd, self.mhc_head_norm_set,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_gemv(&self.vk, &self.kernels, self.cmd,
            self.head_down_set, &self.head_down, self.dense.tab_word)?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_lo.dispatch(&self.vk, self.cmd, self.mhc_lo_set,
            &push_u32s(&[lo_rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [lo_rank.div_ceil(256) as u32, 1, 1]);
        barrier(&self.vk, self.cmd);
        dispatch_gemv(&self.vk, &self.kernels, self.cmd,
            self.head_up_set, &self.head_up, self.dense.tab_word)?;
        barrier(&self.vk, self.cmd);
        self.kernels.mhc_mixed.dispatch(&self.vk, self.cmd, self.mhc_mixed_set,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1]);
        barrier(&self.vk, self.cmd);
        if let Some(i8set) = self.head_i8_set {
            let i8k = if self.head_mat.ty == GgmlType::Q6_K {
                &self.kernels.gemv_i8_q6k
            } else {
                &self.kernels.gemv_i8_q8k0
            };
            i8k.dispatch(&self.vk, self.cmd, i8set,
                &push_u32s(&[self.head_mat.off, self.head_mat.in_dim, self.head_mat.out_dim]),
                [(self.head_mat.out_dim / 16).max(1), 1, 1]);
        } else {
            dispatch_gemv(&self.vk, &self.kernels, self.cmd,
                self.head_x_set, &self.head_mat, self.head.tab_word)?;
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 4);
        Ok(self.read_host(&self.o_buf, vocab))
    }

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
        if let Some(i8set) = self.head_i8_set {
            let i8k = if self.head_mat.ty == GgmlType::Q6_K {
                &self.kernels.gemv_i8_q6k
            } else {
                &self.kernels.gemv_i8_q8k0
            };
            i8k.dispatch(
                &self.vk,
                self.cmd,
                i8set,
                &push_u32s(&[
                    self.head_mat.off,
                    self.head_mat.in_dim,
                    self.head_mat.out_dim,
                ]),
                [(self.head_mat.out_dim / 16).max(1), 1, 1],
            );
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                self.cmd,
                self.head_x_set,
                &self.head_mat,
                self.head.tab_word,
            )?;
        }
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

    /// GPU-accelerated Q8_0 draft head for `--spec mtp` (replaces the ~470 ms
    /// host matvec with a single `gemv_i8_q8k0` dispatch).
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_head_logits(&self, hvec: &[f32]) -> Option<Result<Vec<f32>, String>> {
        self.mtp_head.as_ref().map(|m| m.logits(&self.vk, &self.kernels, self.cmd, hvec))
    }
    /// GPU `blk.40` draft attention stage (eh_proj -> mHC -> QSA -> mHC FFN
    /// read). Returns the updated residual streams `[hc, hidden]` for host
    /// MoE + hc_head mix, or None if GPU MTP dense state is unavailable.
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_draft_attn_gpu(
        &self,
        e_norm: &[f32],
        h_norm: &[f32],
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        n_layer: usize,
        rope_pos: u32,
    ) -> Option<Result<Vec<f32>, String>> {
        let dense = self.mtp_head.as_ref()?.dense.as_ref()?;
        Some(dense.draft_attn_stage(
            &self.vk, &self.kernels, self.cmd,
            e_norm, h_norm, pos, theta_bits, eps_bits, n_layer, rope_pos,
        ).map(|_| dense.read_res(&self.vk)))
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn has_mtp_head(&self) -> bool {
        self.mtp_head.is_some()
    }
    /// Upload `hvec` then dispatch GPU draft head + argmax in one submit
    /// (8 B readback). Returns None if the GPU head is unavailable.
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_moe_gpu(
        &self, ids: &[usize], ws: &[f32], sh_gate: f32,
    ) -> Option<Result<Vec<f32>, String>> {
        let dense = self.mtp_head.as_ref()?.dense.as_ref()?;
        Some(dense.moe_gpu(&self.vk, &self.kernels, self.cmd, ids, ws, sh_gate))
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_qsa_only(
        &self, res_in: &[f32], attn_mix: &[f32], ffn_inject: &[f32],
        pos: u32, theta_bits: u32, eps_bits: u32, n_layer: usize, rope_pos: u32,
    ) -> Option<Result<Vec<f32>, String>> {
        let dense = self.mtp_head.as_ref()?.dense.as_ref()?;
        Some(dense.draft_qsa_only(
            &self.vk, &self.kernels, self.cmd,
            res_in, attn_mix, ffn_inject, pos, theta_bits, eps_bits, n_layer, rope_pos,
        ))
    }

    /// Read host-visible `batch_res_host` row `r` (`dim` f32).
    pub fn batch_res_row(&self, r: usize, dim: usize) -> Vec<f32> {
        let mut out = vec![0f32; dim];
        unsafe {
            let p = self.vk.map_raw(&self.batch_res_host) as *const f32;
            std::ptr::copy_nonoverlapping(p.add(r * dim), out.as_mut_ptr(), dim);
            self.vk.unmap(&self.batch_res_host);
        }
        out
    }

    /// Copy device `batch_res[r]` to `batch_res_host` and return its f32 row
    /// (post-layer combined residual, used to catch MTP QSA up over the prompt).
    pub fn finish_batch_res_row(&self, r: usize, dim: usize) -> Result<Vec<f32>, String> {
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        unsafe { self.vk.device.cmd_copy_buffer(
            self.cmd, self.batch_res[r].buffer, self.batch_res_host.buffer,
            &[vk::BufferCopy {
                src_offset: 0,
                dst_offset: (r * dim * 4) as u64,
                size: (dim * 4) as u64,
            }],
        ) };
        unsafe { self.vk.device.cmd_pipeline_barrier(
            self.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::HOST_READ,
                ..Default::default()
            }],
            &[], &[],
        ) };
        self.vk.end_cmd(self.cmd);
        let fence = self.vk.create_fence();
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, fence);
        unsafe { self.vk.device.destroy_fence(fence, None) };
        Ok(self.batch_res_row(r, dim))
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_qsa_advance(
        &self,
        e_norm: &[f32],
        h_norm: &[f32],
        pos: u32,
        theta_bits: u32,
        eps_bits: u32,
        n_layer: usize,
        rope_pos: u32,
    ) -> Option<Result<(), String>> {
        let dense = self.mtp_head.as_ref()?.dense.as_ref()?;
        Some(dense.mtp_qsa_advance(
            &self.vk, &self.kernels, self.cmd,
            e_norm, h_norm, pos, theta_bits, eps_bits, n_layer, rope_pos,
        ))
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_head_argmax_for(&self, hvec: &[f32]) -> Option<u32> {
        let m = self.mtp_head.as_ref()?;
        m.upload_hx(&self.vk, hvec);
        Some(m.head_and_argmax(&self.vk, &self.kernels, self.cmd))
    }

    /// On-device greedy argmax over the MTP draft logits (8 B readback).
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_head_argmax(&self) -> Option<u32> {
        self.mtp_head
            .as_ref()
            .map(|m| m.argmax(&self.vk, &self.kernels, self.cmd))
    }
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_dense_mats(&self) -> Option<&[MatRef]> {
        self.mtp_head.as_ref()?.dense.as_ref().map(|d| d.mats.as_slice())
    }

    /// Debug: download the per-layer MoE meta (round 106). Must only be called
    /// at a sync point (after `finish_head`); forces a small sync submit.
    pub fn read_moe_stats(&self) -> Vec<u32> {
        let n = self.exp.len() * GPU_MOE_META_WORDS;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.moe_meta.buffer,
                self.moe_meta_host.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: (n * 4) as u64,
                }],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        let mut v = vec![0u32; n];
        unsafe {
            let p = self.vk.map_raw(&self.moe_meta_host) as *const u32;
            std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), n);
            self.vk.unmap(&self.moe_meta_host);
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

    fn dispatch_dev(&self, cmd: vk::CommandBuffer, mat: &MatRef, os: usize) -> Result<(), String> {
        let set = self.dev_set(mat.ty, os)?;
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, mat, code, 0)
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                cmd,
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
        self.gdn_delta_gnorm(self.cmd, l, off, eps)?;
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

    // ---- round 106: GPU-decided MoE + deferred GDN/QSA-ffn submits ----

    /// True when the GPU-decided MoE path is enabled (default; `INF_QWEN4_HOST_MOE=1`
    /// or `INF_QWEN4_GPU_TRACE=1` fall back to the round-105 host top-k/cache path).
    pub fn gpu_moe_on(&self) -> bool {
        std::env::var_os("INF_QWEN4_HOST_MOE").is_none()
            && std::env::var_os("INF_QWEN4_GPU_TRACE").is_none()
            && self.router_n <= 256
    }

    fn ring_acquire(&self) -> (usize, vk::CommandBuffer) {
        let idx = self.ring_next.get();
        let n = self.ring_cmds.len();
        self.ring_next.set((idx + 1) % n);
        let cmd = self.ring_cmds[idx];
        if self.ring_pending[idx].get() {
            self.vk.wait_fence(self.ring_fences[idx]);
            self.ring_pending[idx].set(false);
        }
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        (idx, cmd)
    }

    fn ring_submit(&self, idx: usize) {
        let cmd = self.ring_cmds[idx];
        self.vk.end_cmd(cmd);
        self.vk
            .submit_async(self.vk.compute.handle, cmd, self.ring_fences[idx]);
        self.ring_pending[idx].set(true);
    }

    /// Record the whole GPU-decided MoE block for layer `l` into `cmd`:
    /// `moe_select` (top-8 + softmax + exact host-LRU-equivalent cache update)
    /// -> `moe_cache_copy` (device-side fill of missed experts) -> routed
    /// gate/up+SwiGLU (+ shared) -> routed down (+ shared) -> `moe_reduce_mix_dev`.
    /// All per-expert offsets/ids/weights stay in the layer's meta; no host read.
    fn record_moe_gpu(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        hidden: usize,
        ff: usize,
    ) -> Result<(), String> {
        // Timing-only diagnostic: skip the whole MoE block (output stale/wrong)
        // to measure how much of decode is MoE vs attention/GDN/head.
        if std::env::var_os("INF_QWEN4_SKIP_MOE").is_some() {
            return Ok(());
        }
        let e = &self.exp[l];
        let sg = self.shared_mats[l][0];
        let su = self.shared_mats[l][1];
        let sd = self.shared_mats[l][2];
        let meta_off = (l * GPU_MOE_META_WORDS) as u32;
        let cache_base_l = u32::try_from(self.cache_base[l])
            .map_err(|_| format!("record_moe_gpu: layer {l} cache_base exceeds u32"))?;
        let stride = u32::try_from(e.stride)
            .map_err(|_| format!("record_moe_gpu: layer {l} stride exceeds u32"))?;
        let ag = e.ag as u32;
        let au = e.au as u32;
        let gate_b = e.gate_b as u32;
        let up_b = e.up_b as u32;
        let down_b = e.down_b as u32;
        let clock = if self.moe_clock.get() == 0 {
            1
        } else {
            self.moe_clock.get().wrapping_add(1).max(1)
        };
        self.moe_clock.set(clock);
        let dld = crate::qwen4_cpu::dld_k().unwrap_or(8);
        self.kernels.moe_select.dispatch(
            &self.vk,
            cmd,
            self.moe_select_set,
            &push_u32s(&[
                meta_off,
                l as u32,
                self.cache_slots as u32,
                self.router_n as u32,
                cache_base_l,
                stride,
                ag,
                au,
                clock,
                dld as u32,
            ]),
            [1, 1, 1],
        );
        barrier(&self.vk, cmd);
        // Timing-only diagnostic: skip device-side cache fills (stale slots ->
        // wrong output) to measure the PCIe-DMA share of the dev path.
        if std::env::var_os("INF_QWEN4_MOE_NODMA").is_none() {
            let gx = gate_b.max(up_b).max(down_b).div_ceil(4096);
            self.kernels.moe_cache_copy.dispatch(
                &self.vk,
                cmd,
                self.moe_cache_copy_sets[l],
                &push_u32s(&[meta_off, gate_b, up_b, down_b, ag]),
                [gx, 1, 24],
            );
            barrier(&self.vk, cmd);
        }

        let gate_iq = iq_ty_code(e.gate_ty);
        let gate_extra = iq_extra_ty_code(e.gate_ty);
        if let Some(code) = gate_iq {
            if e.up_ty != e.gate_ty || e.ag != e.gate_b {
                return Err(format!(
                    "record_moe_gpu: layer {l} routed gate/up layout unsupported (ty {:?}/{:?}, ag {} gate_b {})",
                    e.gate_ty, e.up_ty, e.ag, e.gate_b
                ));
            }
            self.kernels.gemv_iq_gateup_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_gateup_iq_dev_set,
                &push_u32s(&[
                    meta_off,
                    ag,
                    hidden as u32,
                    ff as u32,
                    code,
                    self.cache.tab_word,
                    0,
                    X_SLOT as u32,
                ]),
                [(ff as u32).div_ceil(8).max(1), 1, 8],
            );
            if sg.ty != GgmlType::Q8_0 || su.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "record_moe_gpu: layer {l} shared gate/up must be Q8_0 (got {:?}/{:?})",
                    sg.ty, su.ty
                ));
            }
            self.kernels.gemv_q8_gateup.dispatch(
                &self.vk,
                cmd,
                self.shexp_gateup_set,
                &push_u32s(&[sg.off, su.off, hidden as u32, ff as u32]),
                [ff as u32, 1, 1],
            );
        } else if let Some(code) = gate_extra {
            let out = 2 * ff;
            let (gx, gy) = if hidden > 512 {
                let gx = out.min(2048).max(1);
                (gx, out.div_ceil(gx))
            } else {
                (out.div_ceil(2).max(1), 1)
            };
            self.kernels.gemv_iq_extra_batch_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_extra_gateup_dev_set,
                &push_u32s(&[
                    meta_off,
                    hidden as u32,
                    out as u32,
                    code,
                    0,
                    0,
                    0,
                    O_SLOT as u32,
                    0,
                ]),
                [gx as u32, gy as u32, 8],
            );
            self.moe_gate_dispatch(cmd, WKind::Shared, &sg, 16)?;
            self.moe_gate_dispatch(cmd, WKind::Shared, &su, 17)?;
            barrier(&self.vk, cmd);
            self.kernels.silu_mul_multi.dispatch(
                &self.vk,
                cmd,
                self.moe_silu_set,
                &push_u32s(&[ff as u32]),
                [(ff as u32).div_ceil(64), 9, 1],
            );
        } else if e.gate_ty == GgmlType::Q6_K {
            // Non-IQ packs (UD-Q6_K_XL): routed Q6_K gate/up fused kernel
            // reading the device meta (all 8 experts, one dispatch) plus the
            // shared Q8_0 gate/up fused kernel -> X slots 0..7 / 8.
            if e.up_ty != GgmlType::Q6_K || e.ag != e.gate_b {
                return Err(format!(
                    "record_moe_gpu: layer {l} routed Q6_K gate/up layout unsupported (up {:?}, ag {} gate_b {})",
                    e.up_ty, e.ag, e.gate_b
                ));
            }
            if sg.ty != GgmlType::Q8_0 || su.ty != GgmlType::Q8_0 {
                return Err(format!(
                    "record_moe_gpu: layer {l} shared gate/up must be Q8_0 (got {:?}/{:?})",
                    sg.ty, su.ty
                ));
            }
            self.kernels.gemv_q6k_gateup_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_gateup_q6k_dev_set,
                &push_u32s(&[
                    meta_off,
                    e.ag as u32,
                    hidden as u32,
                    ff as u32,
                    0,
                    X_SLOT as u32,
                ]),
                [(ff as u32).div_ceil(8).max(1), 1, 8],
            );
            self.kernels.gemv_q8_gateup.dispatch(
                &self.vk,
                cmd,
                self.shexp_gateup_set,
                &push_u32s(&[sg.off, su.off, hidden as u32, ff as u32]),
                [ff as u32, 1, 1],
            );
        } else {
            return Err(format!(
                "record_moe_gpu: layer {l} routed gate type {:?} unsupported",
                e.gate_ty
            ));
        }
        barrier(&self.vk, cmd);

        if let Some(code) = iq_ty_code(e.down_ty) {
            if ff > 512 {
                return Err(format!(
                    "record_moe_gpu: layer {l} IQ down path needs ff <= 512 (ff={ff})"
                ));
            }
            self.kernels.gemv_iq_down8_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_down8_iq_dev_set,
                &push_u32s(&[
                    meta_off,
                    ff as u32,
                    hidden as u32,
                    code,
                    self.cache.tab_word,
                    0,
                    2048,
                    0,
                    O_SLOT as u32,
                ]),
                [(hidden as u32).div_ceil(64).max(1), 1, 8],
            );
        } else if let Some(code) = iq_extra_ty_code(e.down_ty) {
            if ff > 512 {
                return Err(format!(
                    "record_moe_gpu: layer {l} extra down needs ff <= 512 (ff={ff})"
                ));
            }
            let gx = (hidden as u32).div_ceil(2).max(1);
            self.kernels.gemv_iq_extra_batch_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_extra_down_dev_set,
                &push_u32s(&[
                    meta_off,
                    ff as u32,
                    hidden as u32,
                    code,
                    0,
                    2048,
                    0,
                    O_SLOT as u32,
                    1,
                ]),
                [gx, 1, 8],
            );
        } else if e.down_ty == GgmlType::Q6_K {
            // Routed Q6_K down for all 8 experts in one meta-driven dispatch:
            // X slots 0..7 -> O slots 0..7; shared Q8_0 down below writes slot 8.
            self.kernels.gemv_q6k_down_dev.dispatch(
                &self.vk,
                cmd,
                self.moe_down_q6k_dev_set,
                &push_u32s(&[
                    meta_off,
                    ff as u32,
                    hidden as u32,
                    0,
                    (X_SLOT / 4) as u32,
                    0,
                    O_SLOT as u32,
                ]),
            // 4 rows/wave x 8 waves/WG = 32 rows/WG (gemv_q6k_down_dev).
            [(hidden as u32).div_ceil(32).max(1), 1, 8],
            );
        } else {
            return Err(format!(
                "record_moe_gpu: layer {l} routed down type {:?} unsupported",
                e.down_ty
            ));
        }
        {
            let mut mat = sd;
            mat.in_dim = ff as u32;
            mat.out_dim = hidden as u32;
            let set = self.batch_set(WKind::Shared, mat.ty, 8, 8)?;
            if let Some(code) = iq_extra_ty_code(mat.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, &mat, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    cmd,
                    set,
                    &mat,
                    self.wbuf(WKind::Shared).tab_word,
                )?;
            }
        }
        barrier(&self.vk, cmd);
        self.kernels.moe_reduce_mix_dev.dispatch(
            &self.vk,
            cmd,
            self.moe_reduce_dev_set,
            &push_u32s(&[hidden as u32, (l * hidden) as u32, meta_off]),
            [(hidden as u32).div_ceil(256), 1, 1],
        );
        Ok(())
    }

    /// Deferred GPU GDN layer: attn mHC + GDN + ffn mHC + router + GPU-decided
    /// MoE recorded into one ring command buffer and submitted async; no host
    /// read (router logits stay on device). Waited by the next host-visible
    /// sync point (QSA pipe, PLE pipe, finish_head) in queue order.
    pub fn gdn_layer_gpu(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        eps: f32,
        ffn_mats: Option<(MatRef, MatRef)>,
        ff: usize,
    ) -> Result<(), String> {
        let (ridx, cmd) = self.ring_acquire();
        let gm = self.gdn_mats(l).ok_or("gdn_layer_gpu: GDN layer missing")?;
        let gs = self
            .gdn_sets
            .get(l)
            .and_then(|o| o.as_ref())
            .ok_or("gdn_layer_gpu: GDN sets missing")?;
        let off = self.gdn_aux_off[l];
        if comb_moe {
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
        }
        self.mhc_stage(cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, cmd);
        let qkv_dev = self
            .gdn_qkv_dev
            .get(l)
            .and_then(|o| *o)
            .ok_or("gdn_layer_gpu: GDN qkv dev set missing")?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            qkv_dev,
            &gm[0],
            self.dense.tab_word,
        )?;
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            self.gdn_ba_dev_set,
            &gm[1],
            self.dense.tab_word,
        )?;
        barrier(&self.vk, cmd);
        self.kernels.q35_conv.dispatch(
            &self.vk,
            cmd,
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
        barrier(&self.vk, cmd);
        self.gdn_delta_gnorm(cmd, l, off, eps)?;
        barrier(&self.vk, cmd);
        dispatch_gemv(
            &self.vk,
            &self.kernels,
            cmd,
            gs.out,
            &gm[2],
            self.dense.tab_word,
        )?;
        let has_ffn = ffn_mats.is_some();
        if let Some(ffn_mats) = ffn_mats {
            let roff = *self
                .router_off
                .get(l)
                .ok_or_else(|| format!("gdn_layer_gpu: layer {l} out of range"))?;
            barrier(&self.vk, cmd);
            self.dispatch_combine(cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                cmd,
                self.mhc_router_logits_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.record_moe_gpu(cmd, l, self.gdn_hidden, ff)?;
        }
        self.ring_submit(ridx);
        self.calls
            .set(self.calls.get() + if has_ffn { 12 } else { 4 });
        Ok(())
    }

    /// Deferred QSA FFN+MoE submit: upload the host-computed attention block,
    /// run wo GEMV + combine + FFN mHC read + router + GPU-decided MoE in one
    /// ring command buffer, submit async (no router-logit host read).
    pub fn qsa_ffn_moe_gpu(
        &self,
        l: usize,
        mat: MatRef,
        attn: &[f32],
        ff: usize,
    ) -> Result<(), String> {
        let hidden = self.gdn_hidden;
        if attn.len() != mat.in_dim as usize || attn.len() > hidden * 2 {
            return Err(format!(
                "qsa_ffn_moe_gpu: wo attn len {} != in_dim {}",
                attn.len(),
                mat.in_dim
            ));
        }
        unsafe {
            let p = self.vk.map_raw(&self.wo_in) as *mut f32;
            std::ptr::copy_nonoverlapping(attn.as_ptr(), p, attn.len());
            self.vk.unmap(&self.wo_in);
        }
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("qsa_ffn_moe_gpu: layer {l} out of range"))?;
        let (ridx, cmd) = self.ring_acquire();
        let set = self.wo_set(mat.ty)?;
        if let Some(code) = iq_extra_ty_code(mat.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, &mat, code, 0)?;
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                cmd,
                set,
                &mat,
                self.dense.tab_word,
            )?;
        }
        barrier(&self.vk, cmd);
        self.dispatch_combine(cmd, self.mhc_combine_wo_set);
        barrier(&self.vk, cmd);
        let mats = self.mhc_mats(l, false);
        self.mhc_stage(cmd, mats, self.mhc_norm_sets[l][1], true)?;
        barrier(&self.vk, cmd);
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            cmd,
            self.mhc_router_logits_set,
            &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.record_moe_gpu(cmd, l, hidden, ff)?;
        self.ring_submit(ridx);
        self.calls.set(self.calls.get() + 12);
        Ok(())
    }

    // ---- round 107: QSA attention on GPU (prep, selection, GQA, wo) ----

    /// Allocate ctx-sized QSA history/pool state and build the QSA kernel
    /// sets. Falls back to the host QSA attention path (returns with
    /// `gpu_qsa_on() == false`) when disabled, out of VRAM, ctx > 32768, or
    /// the model geometry differs from the specialised shaders.
    pub fn prepare_qsa(&mut self, max_ctx: usize) {
        if self.qsa_on.get() && self.qsa_ctx.get() >= max_ctx {
            return;
        }
        if self.qsa_attempted.get() == max_ctx {
            return;
        }
        self.qsa_attempted.set(max_ctx);
        if (!self.gpu_moe_on() && !host_moe_gpu_qsa_mode())
            || std::env::var_os("INF_QWEN4_HOST_QSA").is_some()
        {
            self.qsa_on.set(false);
            return;
        }
        let c = &self.qsa_cfg;
        let shapes_ok = c.nh == QSA_NH
            && c.nkv == QSA_NKV
            && c.hd == QSA_HD
            && c.nrot == QSA_NROT
            && c.idx_h == QSA_IDX_H
            && c.idx_dim == QSA_IDX_DIM
            && c.kpool == QSA_KPOOL
            && c.topk == QSA_TOPK;
        if !shapes_ok || self.qsa_n == 0 || max_ctx > QSA_MAX_CTX {
            if max_ctx > QSA_MAX_CTX {
                eprintln!(
                    "[qwen4-gpu] QSA GPU attention: ctx {max_ctx} > {QSA_MAX_CTX}; using host QSA attention"
                );
            }
            self.qsa_on.set(false);
            return;
        }
        let ctx = (max_ctx.max(1) + QSA_KPOOL - 1) / QSA_KPOOL * QSA_KPOOL;
        let maxpools = ctx / QSA_KPOOL;
        let f16 = qsa_kv_f16();
        let kvw = if f16 {
            QSA_NKV * (QSA_HD / 2)
        } else {
            QSA_KVW
        };
        let kbytes = (self.qsa_n * ctx * kvw * 4) as u64;
        let pbytes = ((self.qsa_n * maxpools * QSA_IDX_DIM
            + self.qsa_n * QSA_KPOOL * QSA_IDX_DIM)
            * 4) as u64;
        let khist = alloc_bytes(&self.vk, kbytes);
        let vhist = alloc_bytes(&self.vk, kbytes);
        let pool = alloc_bytes(&self.vk, pbytes);
        let (khist, vhist, pool) = match (khist, vhist, pool) {
            (Ok(a), Ok(b), Ok(c)) => (a, b, c),
            (a, b, c) => {
                let bud = self
                    .vk
                    .device_memory_budget()
                    .map(|(b, u)| format!(", budget {:.0}/{:.0} MiB", b as f64 / 1048576.0, u as f64 / 1048576.0))
                    .unwrap_or_default();
                eprintln!(
                    "[qwen4-gpu] QSA GPU attention: state alloc failed (ctx {ctx}, {:.0} MiB{bud}: k={:?} v={:?} p={:?}); using host QSA attention",
                    (2 * kbytes + pbytes) as f64 / 1048576.0,
                    a.err().map(|e| e.split(':').next().unwrap_or("").to_string()),
                    b.err().map(|e| e.split(':').next().unwrap_or("").to_string()),
                    c.err().map(|e| e.split(':').next().unwrap_or("").to_string())
                );
                self.qsa_on.set(false);
                return;
            }
        };
        let prep_kernel = if f16 {
            &self.kernels.qsa_prep_f16
        } else {
            &self.kernels.qsa_prep
        };
        let prep_set = mk_set(
            &self.vk,
            prep_kernel,
            &[
                (&self.o_buf, 0),
                (&khist, 0),
                (&vhist, 0),
                (&pool, 0),
                (&self.qsa_tmp, 0),
                (&self.qsa_norms, 0),
                (&self.qsa_rope_inv, 0),
            ],
        );
        let select_set = mk_set(
            &self.vk,
            &self.kernels.qsa_select,
            &[(&self.qsa_tmp, 0), (&pool, 0), (&self.qsa_sel, 0)],
        );
        // Radix selection writes one ordered key per pool: allocate for this
        // context (maxpools) rather than the 32768-pool 131k maximum, saving
        // ~124 KiB at ctx 4096 for the 36/38-slot cache budget.
        let keys = match alloc_f32(&self.vk, maxpools as u64, false) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen4-gpu] QSA radix keys alloc failed ({e}); using 16-WG QSA attention");
                self.qsa_on.set(false);
                return;
            }
        };
        let score_set = mk_set(
            &self.vk,
            &self.kernels.qsa_select_score,
            &[(&self.qsa_tmp, 0), (&pool, 0), (&keys, 0)],
        );
        let topk_set = mk_set(
            &self.vk,
            &self.kernels.qsa_select_topk,
            &[(&keys, 0), (&self.qsa_sel, 0)],
        );
        let attend_kernel = if f16 {
            &self.kernels.qsa_attend_f16
        } else {
            &self.kernels.qsa_attend
        };
        let attend_set = mk_set(
            &self.vk,
            attend_kernel,
            &[
                (&self.qsa_tmp, 0),
                (&khist, 0),
                (&vhist, 0),
                (&self.qsa_sel, 0),
                (&self.qsa_attn, 0),
            ],
        );
        let gqa_set = mk_set(
            &self.vk,
            &self.kernels.qsa_attend_gqa,
            &[
                (&self.qsa_tmp, 0),
                (&khist, 0),
                (&vhist, 0),
                (&self.qsa_sel, 0),
                (&self.qsa_attn, 0),
            ],
        );
        let part = match alloc_f32(
            &self.vk,
            (QSA_NH * QSA_ROWS_MAX_SPLITS * QSA_PART_STRIDE) as u64,
            false,
        ) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[qwen4-gpu] QSA split scratch alloc failed ({e}); using host QSA attention");
                self.qsa_on.set(false);
                return;
            }
        };
        let split_set = mk_set(
            &self.vk,
            &self.kernels.qsa_attend_split,
            &[
                (&self.qsa_tmp, 0),
                (&khist, 0),
                (&vhist, 0),
                (&self.qsa_sel, 0),
                (&part, 0),
            ],
        );
        let merge_set = mk_set(
            &self.vk,
            &self.kernels.qsa_attend_merge,
            &[(&self.qsa_tmp, 0), (&part, 0), (&self.qsa_attn, 0)],
        );
        let rows_set = mk_set(
            &self.vk,
            &self.kernels.qsa_attend_rows,
            &[
                (&self.qsa_tmp, 0),
                (&khist, 0),
                (&vhist, 0),
                (&self.qsa_sel, 0),
                (&part, 0),
            ],
        );
        let rows_merge_set = mk_set(
            &self.vk,
            &self.kernels.qsa_attend_rows_merge,
            &[(&self.qsa_tmp, 0), (&part, 0), (&self.qsa_attn, 0)],
        );
        // Round 133: per-row sets for the batched QSA path. `prep_row_sets[r]`
        // reads the row's qsa_in block; attention output sets write row `r`
        // into `batch_x` at `r * 4096` (packed input for batched wo).
        let attn_len = QSA_NH * QSA_HD;
        let mut prep_row_sets = Vec::with_capacity(BATCH_M);
        let mut out_attend_row_sets = Vec::with_capacity(BATCH_M);
        let mut out_gqa_row_sets = Vec::with_capacity(BATCH_M);
        let mut out_merge_row_sets = Vec::with_capacity(BATCH_M);
        let mut out_rows_merge_row_sets = Vec::with_capacity(BATCH_M);
        for r in 0..BATCH_M {
            let in_off = (r * QSA_IN_ROW * 4) as u64;
            let out_off = (r * attn_len * 4) as u64;
            prep_row_sets.push(mk_set(
                &self.vk,
                prep_kernel,
                &[
                    (&self.qsa_in, in_off),
                    (&khist, 0),
                    (&vhist, 0),
                    (&pool, 0),
                    (&self.qsa_tmp, 0),
                    (&self.qsa_norms, 0),
                    (&self.qsa_rope_inv, 0),
                ],
            ));
            out_attend_row_sets.push(mk_set(
                &self.vk,
                attend_kernel,
                &[
                    (&self.qsa_tmp, 0),
                    (&khist, 0),
                    (&vhist, 0),
                    (&self.qsa_sel, 0),
                    (&self.batch_xn, out_off),
                ],
            ));
            out_gqa_row_sets.push(mk_set(
                &self.vk,
                &self.kernels.qsa_attend_gqa,
                &[
                    (&self.qsa_tmp, 0),
                    (&khist, 0),
                    (&vhist, 0),
                    (&self.qsa_sel, 0),
                    (&self.batch_xn, out_off),
                ],
            ));
            out_merge_row_sets.push(mk_set(
                &self.vk,
                &self.kernels.qsa_attend_merge,
                &[(&self.qsa_tmp, 0), (&part, 0), (&self.batch_xn, out_off)],
            ));
            out_rows_merge_row_sets.push(mk_set(
                &self.vk,
                &self.kernels.qsa_attend_rows_merge,
                &[(&self.qsa_tmp, 0), (&part, 0), (&self.batch_xn, out_off)],
            ));
        }
        *self.qsa_state.borrow_mut() = Some(QsaGpu {
            ctx,
            maxpools,
            fmt: if f16 { 1 } else { 0 },
            khist,
            vhist,
            pool,
            prep_set,
            select_set,
            score_set,
            topk_set,
            _keys: keys,
            attend_set,
            gqa_set,
            _part: part,
            split_set,
            merge_set,
            rows_set,
            rows_merge_set,
            qsa_in: self.qsa_in,
            prep_row_sets,
            out_attend_row_sets,
            out_gqa_row_sets,
            out_merge_row_sets,
            out_rows_merge_row_sets,
        });
        self.qsa_ctx.set(ctx);
        self.qsa_on.set(true);
        eprintln!(
            "[qwen4-gpu] QSA GPU attention: ctx={ctx}, {:.0} MiB K/V+pool state ({})",
            (2 * kbytes + pbytes) as f64 / 1048576.0,
            if f16 { "f16" } else { "q8_0" }
        );
    }

    pub fn gpu_qsa_on(&self) -> bool {
        self.qsa_on.get()
    }

    // ---- round 111: full-state snapshots for prompt-prefix reuse ----

    /// True when the GPU owns the recurrent state (GDN conv/delta + PLE conv
    /// history), so host-QSA mode can snapshot it even without GPU QSA state.
    pub fn recurrent_snapshot_ready(&self) -> bool {
        !self.gdn_sets.is_empty()
    }

    /// Snapshot only the GPU-owned recurrent state (GDN conv/delta + PLE conv
    /// history). Used by host-QSA snapshots, where QSA K/V history lives in
    /// `Qwen4Cpu::qsa` instead of VRAM. Caller must sync first.
    pub fn snapshot_recurrent(&mut self) -> Result<Vec<u8>, String> {
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len())
            .filter(|&l| self.gdn_sets[l].is_some())
            .collect();
        let conv_b = self.gdn_conv_stride as u64 * 4;
        let delta_b = self.gdn_delta_stride as u64 * 4;
        let ple_bytes = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        let need = conv_b
            .max(delta_b)
            .max(ple_bytes)
            .max(4096)
            .max(16 * 1024 * 1024);
        self.ensure_snap(need)?;
        let mut out = Vec::new();
        for v in [
            gdn_layers.len() as u32,
            conv_b as u32,
            delta_b as u32,
            ple_bytes as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        let snap = self.snap_buf.as_ref().unwrap();
        if !gdn_layers.is_empty() {
            let conv_regions: Vec<(u64, u64)> = gdn_layers
                .iter()
                .map(|&l| (l as u64 * conv_b, conv_b))
                .collect();
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_conv_state,
                &conv_regions,
                &mut out,
            )?;
            let delta_regions: Vec<(u64, u64)> = gdn_layers
                .iter()
                .map(|&l| (l as u64 * delta_b, delta_b))
                .collect();
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_delta_state,
                &delta_regions,
                &mut out,
            )?;
        }
        if ple_bytes > 0 {
            let p = self.ple.as_ref().unwrap();
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &p.hist,
                &[(0, ple_bytes)],
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Restore the buffer produced by `snapshot_recurrent`. Caller must sync
    /// first; all writes are fenced before returning.
    pub fn restore_recurrent(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 16 {
            return Err("Qwen4 recurrent snapshot too short".into());
        }
        let rd = |i: usize| -> u32 {
            u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
        };
        let n_gdn = rd(0) as usize;
        let conv_b = rd(1) as u64;
        let delta_b = rd(2) as u64;
        let ple_bytes = rd(3) as u64;
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len())
            .filter(|&l| self.gdn_sets[l].is_some())
            .collect();
        let cur_conv_b = self.gdn_conv_stride as u64 * 4;
        let cur_delta_b = self.gdn_delta_stride as u64 * 4;
        let cur_ple = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        if n_gdn != gdn_layers.len()
            || conv_b != cur_conv_b
            || delta_b != cur_delta_b
            || ple_bytes != cur_ple
        {
            return Err("Qwen4 recurrent snapshot layout mismatch".into());
        }
        let expected = 16u64 + n_gdn as u64 * (conv_b + delta_b) + ple_bytes;
        if data.len() as u64 != expected {
            return Err(format!(
                "Qwen4 recurrent snapshot size {} != expected {expected}",
                data.len()
            ));
        }
        let need = conv_b
            .max(delta_b)
            .max(ple_bytes)
            .max(4096)
            .max(16 * 1024 * 1024);
        self.ensure_snap(need)?;
        let mut off = 16usize;
        let snap = self.snap_buf.as_ref().unwrap();
        if !gdn_layers.is_empty() {
            let conv_regions: Vec<(u64, u64)> = gdn_layers
                .iter()
                .map(|&l| (l as u64 * conv_b, conv_b))
                .collect();
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_conv_state,
                &conv_regions,
                data,
                &mut off,
            )?;
            let delta_regions: Vec<(u64, u64)> = gdn_layers
                .iter()
                .map(|&l| (l as u64 * delta_b, delta_b))
                .collect();
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_delta_state,
                &delta_regions,
                data,
                &mut off,
            )?;
        }
        if ple_bytes > 0 {
            let p = self.ple.as_ref().unwrap();
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &p.hist,
                &[(0, ple_bytes)],
                data,
                &mut off,
            )?;
        }
        Ok(())
    }

    /// Qwen4 snapshots need the GPU MoE path (device GDN/PLE state) and the GPU
    /// QSA attention state (the QSA history/pool buffers are snapshotted).
    pub fn supports_snapshot(&self) -> bool {
        (self.gpu_moe_on() || host_moe_gpu_qsa_mode())
            && self.qsa_on.get()
            && self.qsa_state.borrow().is_some()
    }

    fn ensure_snap(&mut self, need: u64) -> Result<(), String> {
        if let Some(b) = &self.snap_buf {
            if b.size >= need {
                return Ok(());
            }
        }
        let cap = align_up(need.max(4096), 4096);
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let b = match self.vk.create_buffer(
            cap,
            usage,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        ) {
            Ok(b) => b,
            Err(_) => self.vk.create_buffer(
                cap,
                usage,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?,
        };
        self.snap_buf = Some(b);
        Ok(())
    }

    /// Serialize the full Qwen4 sequence state at `tokens.len()`:
    /// GDN conv/delta state (all recurrent layers), PLE conv history, QSA K/V
    /// history cells `0..pos`, completed pooled blocks + raw ring (4 cells), and
    /// the token sequence. Scratch/MoE-cache state is not part of the math.
    pub fn snapshot_state(&mut self, tokens: &[u32]) -> Result<Vec<u8>, String> {
        if !self.supports_snapshot() {
            return Err("Qwen4 snapshots require GPU MoE + GPU QSA attention".into());
        }
        let pos = tokens.len();
        let (ctx, kvw, fmt, maxpools) = {
            let st = self.qsa_state.borrow();
            let q = st.as_ref().unwrap();
            let kvw = if q.fmt == 1 {
                QSA_NKV * (QSA_HD / 2)
            } else {
                QSA_KVW
            };
            (q.ctx, kvw, q.fmt, q.maxpools)
        };
        if pos > ctx {
            return Err(format!("Qwen4 snapshot pos {pos} > ctx {ctx}"));
        }
        let qsa_layers: Vec<usize> = self.qsa_slots.iter().filter_map(|s| *s).collect();
        if qsa_layers.len() != self.qsa_n {
            return Err("Qwen4 snapshot: QSA layer map mismatch".into());
        }
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len())
            .filter(|&l| self.gdn_sets[l].is_some())
            .collect();
        let conv_b = self.gdn_conv_stride as u64 * 4;
        let delta_b = self.gdn_delta_stride as u64 * 4;
        let ple_bytes = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        let n_blocks = pos / QSA_KPOOL;
        let kv_used = pos as u64 * kvw as u64 * 4;
        let pool_used = n_blocks as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_b = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        let need = conv_b
            .max(delta_b)
            .max(ple_bytes)
            .max(kv_used)
            .max(pool_used)
            .max(raw_b)
            .max(4096)
            // Batch several GDN layers per submit (delta layer = 2 MiB).
            .max(16 * 1024 * 1024);
        self.ensure_snap(need)?;

        let mut hdr = [0u32; Q4_SNAP_HEADER_WORDS];
        hdr[0] = Q4_SNAP_MAGIC;
        hdr[1] = Q4_SNAP_VERSION;
        hdr[2] = pos as u32;
        hdr[3] = tokens.len() as u32;
        hdr[4] = self.qsa_slots.len() as u32;
        hdr[5] = self.qsa_n as u32;
        hdr[6] = ctx as u32;
        hdr[7] = kvw as u32;
        hdr[8] = fmt as u32;
        hdr[9] = maxpools as u32;
        hdr[10] = gdn_layers.len() as u32;
        hdr[11] = conv_b as u32;
        hdr[12] = delta_b as u32;
        hdr[13] = ple_bytes as u32;
        let mut out = Vec::new();
        for w in hdr {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for &t in tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        let st = self.qsa_state.borrow();
        let q = st.as_ref().unwrap();
        let snap = self.snap_buf.as_ref().unwrap();
        let conv_regions: Vec<(u64, u64)> = gdn_layers
            .iter()
            .map(|&l| (l as u64 * conv_b, conv_b))
            .collect();
        if !conv_regions.is_empty() {
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_conv_state,
                &conv_regions,
                &mut out,
            )?;
        }
        let delta_regions: Vec<(u64, u64)> = gdn_layers
            .iter()
            .map(|&l| (l as u64 * delta_b, delta_b))
            .collect();
        if !delta_regions.is_empty() {
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_delta_state,
                &delta_regions,
                &mut out,
            )?;
        }
        if ple_bytes > 0 {
            let p = self.ple.as_ref().unwrap();
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &p.hist,
                &[(0, ple_bytes)],
                &mut out,
            )?;
        }
        if kv_used > 0 {
            let cell_bytes = ctx as u64 * kvw as u64 * 4;
            let kregions: Vec<(u64, u64)> = qsa_layers
                .iter()
                .map(|&slot| (slot as u64 * cell_bytes, kv_used))
                .collect();
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.khist,
                &kregions,
                &mut out,
            )?;
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.vhist,
                &kregions,
                &mut out,
            )?;
        }
        let mut pool_regions: Vec<(u64, u64)> = Vec::new();
        if pool_used > 0 {
            let pooled_stride = maxpools as u64 * QSA_IDX_DIM as u64 * 4;
            for &slot in &qsa_layers {
                pool_regions.push((slot as u64 * pooled_stride, pool_used));
            }
        }
        let raw_base = self.qsa_n as u64 * maxpools as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_stride = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        for &slot in &qsa_layers {
            pool_regions.push((raw_base + slot as u64 * raw_stride, raw_b));
        }
        if !pool_regions.is_empty() {
            snap_read_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.pool,
                &pool_regions,
                &mut out,
            )?;
        }
        Ok(out)
    }

    /// Restore a snapshot produced by `snapshot_state`; returns the token
    /// sequence so the host can restore `Qwen4Cpu::tokens`. All device state is
    /// written back via the staging buffer and fenced before returning.
    /// Device-resident Q4SN checkpoint: all recurrent-state regions copied in
    /// one submit into a device-local buffer (no host round-trip).
    pub fn snapshot_dev(&mut self, tokens: &[u32], slot: usize) -> Result<Vec<u8>, String> {
        if !self.supports_snapshot() {
            return Err("Qwen4 snapshot_dev requires GPU MoE + GPU QSA".into());
        }
        let pos = tokens.len();
        let (ctx, kvw, maxpools) = {
            let st = self.qsa_state.borrow();
            let q = st.as_ref().unwrap();
            (q.ctx, if q.fmt == 1 { QSA_NKV * (QSA_HD / 2) } else { QSA_KVW }, q.maxpools)
        };
        if pos > ctx { return Err("Qwen4 snapshot_dev pos > ctx".into()); }
        let qsa_layers: Vec<usize> = self.qsa_slots.iter().filter_map(|s| *s).collect();
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len()).filter(|&l| self.gdn_sets[l].is_some()).collect();
        let conv_b = self.gdn_conv_stride as u64 * 4;
        let delta_b = self.gdn_delta_stride as u64 * 4;
        let ple_bytes = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        let kv_used = pos as u64 * kvw as u64 * 4;
        let pool_used = (pos / QSA_KPOOL) as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_b = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        let total = gdn_layers.len() as u64 * (conv_b + delta_b)
            + ple_bytes
            + if kv_used > 0 { 2 * qsa_layers.len() as u64 * kv_used } else { 0 }
            + qsa_layers.len() as u64 * (pool_used + raw_b);
        // Fixed generous capacity (worst-case ctx=4096) so pos growth never
        // triggers a second device allocation.
        let need = align_up(total.max(128 * 1024 * 1024), 4096);
        if self.snap_dev.len() <= slot {
            while self.snap_dev.len() <= slot {
                self.snap_dev.push(self.vk.create_buffer(
                    need,
                    vk::BufferUsageFlags::STORAGE_BUFFER
                        | vk::BufferUsageFlags::TRANSFER_SRC
                        | vk::BufferUsageFlags::TRANSFER_DST,
                    vk::MemoryPropertyFlags::DEVICE_LOCAL,
                )?);
            }
            eprintln!("[qwen4-mtp] device snapshot slots: {} x {:.1} MiB", self.snap_dev.len(), need as f64 / 1048576.0);
        }
        let dev = &self.snap_dev[slot];
        let st = self.qsa_state.borrow();
        let q = st.as_ref().unwrap();
        let mut groups: Vec<(&Buffer, Vec<(u64, u64)>)> = Vec::new();
        if !gdn_layers.is_empty() {
            groups.push((&self.gdn_conv_state, gdn_layers.iter().map(|&l| (l as u64 * conv_b, conv_b)).collect()));
            groups.push((&self.gdn_delta_state, gdn_layers.iter().map(|&l| (l as u64 * delta_b, delta_b)).collect()));
        }
        if ple_bytes > 0 { groups.push((&self.ple.as_ref().unwrap().hist, vec![(0, ple_bytes)])); }
        if kv_used > 0 {
            let cell_bytes = ctx as u64 * kvw as u64 * 4;
            let kregions: Vec<(u64, u64)> = qsa_layers.iter().map(|&slot| (slot as u64 * cell_bytes, kv_used)).collect();
            groups.push((&q.khist, kregions.clone()));
            groups.push((&q.vhist, kregions));
        }
        let mut pool_regions: Vec<(u64, u64)> = Vec::new();
        if pool_used > 0 {
            let pooled_stride = maxpools as u64 * QSA_IDX_DIM as u64 * 4;
            for &slot in &qsa_layers { pool_regions.push((slot as u64 * pooled_stride, pool_used)); }
        }
        let raw_base = self.qsa_n as u64 * maxpools as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_stride = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        for &slot in &qsa_layers { pool_regions.push((raw_base + slot as u64 * raw_stride, raw_b)); }
        if !pool_regions.is_empty() { groups.push((&q.pool, pool_regions)); }
        self.vk.reset_cmd(self.snap_cmd);
        self.vk.begin_cmd(self.snap_cmd);
        unsafe { self.vk.device.cmd_pipeline_barrier(
            self.snap_cmd, vk::PipelineStageFlags::ALL_COMMANDS, vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::MEMORY_WRITE, dst_access_mask: vk::AccessFlags::TRANSFER_READ, ..Default::default() }],
            &[], &[],
        ) };
        let mut off = 0u64;
        for (src, regions) in &groups {
            for &(so, len) in regions {
                if len == 0 { continue; }
                assert!(off + len <= dev.size, "snap_dev overflow {} > {}", off + len, dev.size);
                unsafe { self.vk.device.cmd_copy_buffer(self.snap_cmd, src.buffer, dev.buffer,
                    &[vk::BufferCopy { src_offset: so, dst_offset: off, size: len }]) };
                off += len;
            }
        }
        self.vk.end_cmd(self.snap_cmd);
        let fence = self.vk.create_fence();
        self.vk.submit_wait(self.vk.compute.handle, self.snap_cmd, fence);
        unsafe { self.vk.device.destroy_fence(fence, None) };
        let mut hdr = Vec::new();
        for w in [Q4_SNAP_MAGIC, Q4_SNAP_VERSION, pos as u32, tokens.len() as u32] {
            hdr.extend_from_slice(&w.to_le_bytes());
        }
        for &t in tokens { hdr.extend_from_slice(&t.to_le_bytes()); }
        Ok(hdr)
    }

    /// Restore a `snapshot_dev` checkpoint via one device->device submit.
    pub fn restore_dev(&mut self, hdr: &[u8], slot: usize) -> Result<Vec<u32>, String> {
        if hdr.len() < 16 || slot >= self.snap_dev.len() {
            return Err("Qwen4 restore_dev: missing device snapshot".into());
        }
        let rd = |i: usize| -> u32 { u32::from_le_bytes(hdr[i * 4..i * 4 + 4].try_into().unwrap()) };
        if rd(0) != Q4_SNAP_MAGIC || rd(1) != Q4_SNAP_VERSION {
            return Err("Qwen4 restore_dev: header mismatch".into());
        }
        let pos = rd(2) as usize;
        let n_tokens = rd(3) as usize;
        let tokens: Vec<u32> = (0..n_tokens).map(|i| rd(4 + i)).collect();
        if tokens.len() != pos { return Err("Qwen4 restore_dev: token/pos mismatch".into()); }
        let (ctx, kvw, maxpools) = {
            let st = self.qsa_state.borrow();
            let q = st.as_ref().unwrap();
            (q.ctx, if q.fmt == 1 { QSA_NKV * (QSA_HD / 2) } else { QSA_KVW }, q.maxpools)
        };
        if pos > ctx { return Err("Qwen4 restore_dev: pos > ctx".into()); }
        let qsa_layers: Vec<usize> = self.qsa_slots.iter().filter_map(|s| *s).collect();
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len()).filter(|&l| self.gdn_sets[l].is_some()).collect();
        let conv_b = self.gdn_conv_stride as u64 * 4;
        let delta_b = self.gdn_delta_stride as u64 * 4;
        let ple_bytes = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        let kv_used = pos as u64 * kvw as u64 * 4;
        let pool_used = (pos / QSA_KPOOL) as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_b = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        let dev = &self.snap_dev[slot];
        let st = self.qsa_state.borrow();
        let q = st.as_ref().unwrap();
        let mut groups: Vec<(&Buffer, Vec<(u64, u64)>)> = Vec::new();
        if !gdn_layers.is_empty() {
            groups.push((&self.gdn_conv_state, gdn_layers.iter().map(|&l| (l as u64 * conv_b, conv_b)).collect()));
            groups.push((&self.gdn_delta_state, gdn_layers.iter().map(|&l| (l as u64 * delta_b, delta_b)).collect()));
        }
        if ple_bytes > 0 { groups.push((&self.ple.as_ref().unwrap().hist, vec![(0, ple_bytes)])); }
        if kv_used > 0 {
            let cell_bytes = ctx as u64 * kvw as u64 * 4;
            let kregions: Vec<(u64, u64)> = qsa_layers.iter().map(|&s| (s as u64 * cell_bytes, kv_used)).collect();
            groups.push((&q.khist, kregions.clone()));
            groups.push((&q.vhist, kregions));
        }
        let mut pool_regions: Vec<(u64, u64)> = Vec::new();
        if pool_used > 0 {
            let pooled_stride = maxpools as u64 * QSA_IDX_DIM as u64 * 4;
            for &slot in &qsa_layers { pool_regions.push((slot as u64 * pooled_stride, pool_used)); }
        }
        let raw_base = self.qsa_n as u64 * maxpools as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_stride = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        for &slot in &qsa_layers { pool_regions.push((raw_base + slot as u64 * raw_stride, raw_b)); }
        if !pool_regions.is_empty() { groups.push((&q.pool, pool_regions)); }
        self.vk.reset_cmd(self.snap_cmd);
        self.vk.begin_cmd(self.snap_cmd);
        let mut off = 0u64;
        for (dst, regions) in &groups {
            for &(do_, len) in regions {
                if len == 0 { continue; }
                assert!(off + len <= dev.size, "restore_dev overflow");
                unsafe { self.vk.device.cmd_copy_buffer(self.snap_cmd, dev.buffer, dst.buffer,
                    &[vk::BufferCopy { src_offset: off, dst_offset: do_, size: len }]) };
                off += len;
            }
        }
        unsafe { self.vk.device.cmd_pipeline_barrier(
            self.snap_cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[vk::MemoryBarrier { src_access_mask: vk::AccessFlags::TRANSFER_WRITE, dst_access_mask: vk::AccessFlags::MEMORY_READ, ..Default::default() }],
            &[], &[],
        ) };
        self.vk.end_cmd(self.snap_cmd);
        let fence = self.vk.create_fence();
        self.vk.submit_wait(self.vk.compute.handle, self.snap_cmd, fence);
        unsafe { self.vk.device.destroy_fence(fence, None) };
        Ok(tokens)
    }

    pub fn restore_state(&mut self, data: &[u8]) -> Result<Vec<u32>, String> {
        if (!self.gpu_moe_on() && !host_moe_gpu_qsa_mode())
            || !self.qsa_on.get()
            || self.qsa_state.borrow().is_none()
        {
            return Err("Qwen4 snapshots require GPU MoE + GPU QSA attention".into());
        }
        if data.len() < Q4_SNAP_HEADER_WORDS * 4 {
            return Err("Qwen4 snapshot too short".into());
        }
        let rd = |i: usize| -> u32 {
            u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
        };
        if rd(0) != Q4_SNAP_MAGIC {
            return Err("Qwen4 snapshot magic mismatch".into());
        }
        if rd(1) != Q4_SNAP_VERSION {
            return Err(format!("Qwen4 snapshot version {} unsupported", rd(1)));
        }
        let pos = rd(2) as usize;
        let n_tokens = rd(3) as usize;
        let n_layer = rd(4) as usize;
        let qsa_n = rd(5) as usize;
        let ctx = rd(6) as usize;
        let kvw = rd(7) as usize;
        let fmt = rd(8);
        let maxpools = rd(9) as usize;
        let n_gdn = rd(10) as usize;
        let conv_b = rd(11) as u64;
        let delta_b = rd(12) as u64;
        let ple_bytes = rd(13) as u64;
        let (cur_ctx, cur_kvw, cur_fmt, cur_maxpools) = {
            let st = self.qsa_state.borrow();
            let q = st.as_ref().unwrap();
            let kvw = if q.fmt == 1 {
                QSA_NKV * (QSA_HD / 2)
            } else {
                QSA_KVW
            };
            (q.ctx, kvw, q.fmt as u32, q.maxpools)
        };
        if n_layer != self.qsa_slots.len()
            || qsa_n != self.qsa_n
            || ctx != cur_ctx
            || kvw != cur_kvw
            || fmt != cur_fmt
            || maxpools != cur_maxpools
        {
            return Err("Qwen4 snapshot layout mismatch with this engine".into());
        }
        if n_tokens != pos {
            return Err("Qwen4 snapshot token/pos mismatch".into());
        }
        let qsa_layers: Vec<usize> = self.qsa_slots.iter().filter_map(|s| *s).collect();
        let gdn_layers: Vec<usize> = (0..self.gdn_sets.len())
            .filter(|&l| self.gdn_sets[l].is_some())
            .collect();
        let cur_conv_b = self.gdn_conv_stride as u64 * 4;
        let cur_delta_b = self.gdn_delta_stride as u64 * 4;
        let cur_ple = self.ple.as_ref().map(|p| p.hist.size).unwrap_or(0);
        if qsa_layers.len() != self.qsa_n
            || n_gdn != gdn_layers.len()
            || conv_b != cur_conv_b
            || delta_b != cur_delta_b
            || ple_bytes != cur_ple
        {
            return Err("Qwen4 snapshot layout mismatch with this engine".into());
        }
        if pos > cur_ctx {
            return Err(format!("Qwen4 snapshot pos {pos} > ctx {cur_ctx}"));
        }
        let n_blocks = pos / QSA_KPOOL;
        let kv_used = pos as u64 * kvw as u64 * 4;
        let pool_used = n_blocks as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_b = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        let header_bytes = Q4_SNAP_HEADER_WORDS * 4 + n_tokens * 4;
        let expected = header_bytes as u64
            + n_gdn as u64 * (conv_b + delta_b)
            + ple_bytes
            + if kv_used > 0 { 2 * qsa_n as u64 * kv_used } else { 0 }
            + qsa_n as u64 * pool_used
            + qsa_n as u64 * raw_b;
        if data.len() as u64 != expected {
            return Err(format!(
                "Qwen4 snapshot size {} != expected {expected}",
                data.len()
            ));
        }
        let mut tokens = Vec::with_capacity(n_tokens);
        for i in 0..n_tokens {
            let o = Q4_SNAP_HEADER_WORDS * 4 + i * 4;
            tokens.push(u32::from_le_bytes(data[o..o + 4].try_into().unwrap()));
        }
        let mut off = header_bytes;
        let need = conv_b
            .max(delta_b)
            .max(ple_bytes)
            .max(kv_used)
            .max(pool_used)
            .max(raw_b)
            .max(4096)
            .max(16 * 1024 * 1024);
        self.ensure_snap(need)?;
        let st = self.qsa_state.borrow();
        let q = st.as_ref().unwrap();
        let snap = self.snap_buf.as_ref().unwrap();
        let conv_regions: Vec<(u64, u64)> = gdn_layers
            .iter()
            .map(|&l| (l as u64 * conv_b, conv_b))
            .collect();
        if !conv_regions.is_empty() {
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_conv_state,
                &conv_regions,
                data,
                &mut off,
            )?;
        }
        let delta_regions: Vec<(u64, u64)> = gdn_layers
            .iter()
            .map(|&l| (l as u64 * delta_b, delta_b))
            .collect();
        if !delta_regions.is_empty() {
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &self.gdn_delta_state,
                &delta_regions,
                data,
                &mut off,
            )?;
        }
        if ple_bytes > 0 {
            let p = self.ple.as_ref().unwrap();
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &p.hist,
                &[(0, ple_bytes)],
                data,
                &mut off,
            )?;
        }
        if kv_used > 0 {
            let cell_bytes = ctx as u64 * kvw as u64 * 4;
            let kregions: Vec<(u64, u64)> = qsa_layers
                .iter()
                .map(|&slot| (slot as u64 * cell_bytes, kv_used))
                .collect();
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.khist,
                &kregions,
                data,
                &mut off,
            )?;
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.vhist,
                &kregions,
                data,
                &mut off,
            )?;
        }
        let mut pool_regions: Vec<(u64, u64)> = Vec::new();
        if pool_used > 0 {
            let pooled_stride = maxpools as u64 * QSA_IDX_DIM as u64 * 4;
            for &slot in &qsa_layers {
                pool_regions.push((slot as u64 * pooled_stride, pool_used));
            }
        }
        let raw_base = self.qsa_n as u64 * maxpools as u64 * QSA_IDX_DIM as u64 * 4;
        let raw_stride = (QSA_KPOOL * QSA_IDX_DIM * 4) as u64;
        for &slot in &qsa_layers {
            pool_regions.push((raw_base + slot as u64 * raw_stride, raw_b));
        }
        if !pool_regions.is_empty() {
            snap_write_regions(
                &self.vk,
                self.cmd,
                self.fence,
                snap,
                &q.pool,
                &pool_regions,
                data,
                &mut off,
            )?;
        }
        if off != data.len() {
            return Err("Qwen4 snapshot consume mismatch".into());
        }
        snap_fence_barrier(&self.vk, self.cmd, self.fence);
        Ok(tokens)
    }

    /// `wo` GEMV set reading the attention output from device `qsa_attn`.
    fn wo_qsa_set(&self, ty: GgmlType) -> Result<vk::DescriptorSet, String> {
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
                other => return Err(format!("wo_qsa_set: unsupported type {}", other.name())),
            }
        };
        if let Some(&s) = self.wo_qsa_sets.borrow().get(&kid) {
            return Ok(s);
        }
        let set = if is_extra {
            mk_set(
                &self.vk,
                &self.kernels.gemv_iq_extra,
                &[
                    (&self.dense.buf, 0),
                    (&self.qsa_attn, 0),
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
                _ => return Err("wo_qsa_set: bad kernel id".into()),
            };
            mk_set(
                &self.vk,
                k,
                &[(&self.dense.buf, 0), (&self.qsa_attn, 0), (&self.wo_out, 0)],
            )
        };
        self.wo_qsa_sets.borrow_mut().insert(kid, set);
        Ok(set)
    }

    /// Record the three QSA attention kernels for layer `l` at `pos`:
    /// prep (norms/RoPE/pool/history) -> select (dense fill or indexer top-k)
    /// -> attend (16-head GQA over selected cells -> `qsa_attn`).
    fn record_qsa_attn(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        pos: usize,
    ) -> Result<(), String> {
        self.record_qsa_attn_row(cmd, l, pos, None)
    }

    /// `row = Some(r)`: round-133 batch variant reading the row's device-local
    /// `qsa_in` block for prep and writing attention output into `batch_x` row
    /// `r` (no host-visible O-buffer round trip, no `qsa_attn` copy).
    fn record_qsa_attn_row(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        pos: usize,
        row: Option<usize>,
    ) -> Result<(), String> {
        let st = self.qsa_state.borrow();
        let q = st
            .as_ref()
            .ok_or("record_qsa_attn: QSA GPU state not initialised")?;
        let slot = self.qsa_slots[l].ok_or_else(|| format!("record_qsa_attn: layer {l} is not QSA"))?;
        let ctx = q.ctx;
        let n_cells = pos + 1;
        let n_pool = n_cells / QSA_KPOOL;
        let dense = n_cells <= QSA_TOPK + QSA_KPOOL - 1;
        let n_sel = if dense { n_cells } else { QSA_TOPK + QSA_KPOOL - 1 };
        let pooled_off = slot * q.maxpools * QSA_IDX_DIM;
        let idx_scale = (1.0f32 / (QSA_IDX_DIM as f32).sqrt()).to_bits();
        let theta_bits = self.qsa_cfg.theta.to_bits();
        let eps_bits = self.qsa_cfg.eps.to_bits();
        let prep_kernel = if q.fmt == 1 {
            &self.kernels.qsa_prep_f16
        } else {
            &self.kernels.qsa_prep
        };
        let attend_kernel = if q.fmt == 1 {
            &self.kernels.qsa_attend_f16
        } else {
            &self.kernels.qsa_attend
        };
        let prep_set = match row {
            Some(r) => q.prep_row_sets[r],
            None => q.prep_set,
        };
        prep_kernel.dispatch(
            &self.vk,
            cmd,
            prep_set,
            &push_u32s(&[
                l as u32,
                slot as u32,
                pos as u32,
                ctx as u32,
                (l * 768) as u32,
                theta_bits,
                eps_bits,
                self.qsa_n as u32,
            ]),
            [1, 1, 1],
        );
        barrier(&self.vk, cmd);
        // The tiled `qsa_select` keeps all pool scores in `shared float
        // s_scores[8192]`, so it cannot serve n_pool > 8192 (ctx > 32768).
        // Always use the radix path once the pool count exceeds that, even if
        // INF_QWEN4_QSA_RADIX=0; radix handles arbitrary n_pool.
        let radix = (qsa_radix_on() || n_pool > 8192) && !dense && n_pool >= QSA_RADIX_MIN_POOL;
        if radix {
            self.kernels.qsa_select_score.dispatch(
                &self.vk,
                cmd,
                q.score_set,
                &push_u32s(&[n_pool as u32, pooled_off as u32, idx_scale, 0]),
                [((n_pool + 255) / 256) as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.kernels.qsa_select_topk.dispatch(
                &self.vk,
                cmd,
                q.topk_set,
                &push_u32s(&[n_cells as u32, n_pool as u32, n_sel as u32, 0]),
                [1, 1, 1],
            );
        } else {
            self.kernels.qsa_select.dispatch(
                &self.vk,
                cmd,
                q.select_set,
                &push_u32s(&[
                    n_cells as u32,
                    n_pool as u32,
                    n_sel as u32,
                    pooled_off as u32,
                    idx_scale,
                ]),
                [1, 1, 1],
            );
        }
        barrier(&self.vk, cmd);
        let push = push_u32s(&[slot as u32, ctx as u32, n_cells as u32, n_sel as u32]);
        if q.fmt == 0 && qsa_use_gqa(n_cells) {
            let set = match row {
                Some(r) => q.out_gqa_row_sets[r],
                None => q.gqa_set,
            };
            self.kernels.qsa_attend_gqa.dispatch(
                &self.vk,
                cmd,
                set,
                &push,
                [QSA_NKV as u32, 1, 1],
            );
        } else if q.fmt == 0 && qsa_rows_on() && n_sel >= QSA_ROWS_MIN_SEL {
            let splits = qsa_rows_splits(n_sel);
            let merge_set = match row {
                Some(r) => q.out_rows_merge_row_sets[r],
                None => q.rows_merge_set,
            };
            self.kernels.qsa_attend_rows.dispatch(
                &self.vk,
                cmd,
                q.rows_set,
                &push_u32s(&[
                    slot as u32,
                    ctx as u32,
                    n_cells as u32,
                    n_sel as u32,
                    splits as u32,
                ]),
                [QSA_NKV as u32, splits as u32, 1],
            );
            barrier(&self.vk, cmd);
            self.kernels.qsa_attend_rows_merge.dispatch(
                &self.vk,
                cmd,
                merge_set,
                &push_u32s(&[splits as u32, 0, 0, 0]),
                [QSA_NH as u32, 1, 1],
            );
        } else if q.fmt == 0 && qsa_split_on() && n_sel >= QSA_SPLIT_MIN_SEL {
            let splits = qsa_split_count();
            let merge_set = match row {
                Some(r) => q.out_merge_row_sets[r],
                None => q.merge_set,
            };
            self.kernels.qsa_attend_split.dispatch(
                &self.vk,
                cmd,
                q.split_set,
                &push_u32s(&[
                    slot as u32,
                    ctx as u32,
                    n_cells as u32,
                    n_sel as u32,
                    splits as u32,
                ]),
                [QSA_NH as u32, splits as u32, 1],
            );
            barrier(&self.vk, cmd);
            self.kernels.qsa_attend_merge.dispatch(
                &self.vk,
                cmd,
                merge_set,
                &push_u32s(&[splits as u32, 0, 0, 0]),
                [QSA_NH as u32, 1, 1],
            );
        } else {
            let set = match row {
                Some(r) => q.out_attend_row_sets[r],
                None => q.attend_set,
            };
            attend_kernel.dispatch(&self.vk, cmd, set, &push, [QSA_NH as u32, 1, 1]);
        }
        Ok(())
    }

    /// Whole QSA layer in one deferred ring submit: combine(prev MoE) -> attn
    /// mHC -> five projections -> GPU QSA attention -> wo GEMV -> combine ->
    /// FFN mHC -> router -> GPU-decided MoE. No host reads, no host attention.
    pub fn qsa_layer_gpu(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        pos: usize,
        ff: usize,
    ) -> Result<(), String> {
        let (ridx, cmd) = self.ring_acquire();
        if comb_moe {
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
        }
        self.mhc_stage(cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, cmd);
        for (i, mat) in qsa_mats.iter().take(5).enumerate() {
            self.dispatch_dev(cmd, mat, i)?;
        }
        barrier(&self.vk, cmd);
        self.record_qsa_attn(cmd, l, pos)?;
        barrier(&self.vk, cmd);
        let wo = qsa_mats[5];
        let set = self.wo_qsa_set(wo.ty)?;
        if let Some(code) = iq_extra_ty_code(wo.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, &wo, code, 0)?;
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                cmd,
                set,
                &wo,
                self.dense.tab_word,
            )?;
        }
        barrier(&self.vk, cmd);
        self.dispatch_combine(cmd, self.mhc_combine_wo_set);
        barrier(&self.vk, cmd);
        let mats = self.mhc_mats(l, false);
        self.mhc_stage(cmd, mats, self.mhc_norm_sets[l][1], true)?;
        barrier(&self.vk, cmd);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("qsa_layer_gpu: layer {l} out of range"))?;
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            cmd,
            self.mhc_router_logits_set,
            &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        barrier(&self.vk, cmd);
        self.record_moe_gpu(cmd, l, self.gdn_hidden, ff)?;
        self.ring_submit(ridx);
        self.calls.set(self.calls.get() + 16);
        Ok(())
    }

    /// Host-MoE + GPU-QSA path (`INF_QWEN4_HOST_MOE=1 INF_QWEN4_HOST_MOE_GPU_QSA=1`):
    /// same GPU QSA projections/attention/wo + ffn mHC as `qsa_layer_gpu`, but
    /// stops after the router logits and returns them to the host, which then
    /// runs the host top-k / CPU-share MoE (`moe()`). One synchronous submit
    /// (`self.cmd`), like `mhc_ffn_pipe` on the older host-QSA path.
    pub fn qsa_attn_ffn_pipe(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        comb_moe: bool,
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if comb_moe {
            self.dispatch_combine(self.cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, self.cmd);
        }
        self.mhc_stage(self.cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
        barrier(&self.vk, self.cmd);
        for (i, mat) in qsa_mats.iter().take(5).enumerate() {
            self.dispatch_dev(self.cmd, mat, i)?;
        }
        barrier(&self.vk, self.cmd);
        self.record_qsa_attn(self.cmd, l, pos)?;
        barrier(&self.vk, self.cmd);
        let wo = qsa_mats[5];
        let set = self.wo_qsa_set(wo.ty)?;
        if let Some(code) = iq_extra_ty_code(wo.ty) {
            dispatch_gemv_extra(&self.vk, &self.kernels, self.cmd, set, &wo, code, 0)?;
        } else {
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                self.cmd,
                set,
                &wo,
                self.dense.tab_word,
            )?;
        }
        barrier(&self.vk, self.cmd);
        self.dispatch_combine(self.cmd, self.mhc_combine_wo_set);
        barrier(&self.vk, self.cmd);
        let mats = self.mhc_mats(l, false);
        self.mhc_stage(self.cmd, mats, self.mhc_norm_sets[l][1], true)?;
        barrier(&self.vk, self.cmd);
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("qsa_attn_ffn_pipe: layer {l} out of range"))?;
        self.kernels.gemv_f32.dispatch(
            &self.vk,
            self.cmd,
            self.mhc_router_dev_set,
            &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
            [self.router_n as u32, 1, 1],
        );
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 9);
        Ok(self.read_host(&self.router_out, self.router_n))
    }

    // ---- round 130: layer-major batched prefill (`INF_QWEN4_BATCH`) ----
    //
    // The per-layer pipelines are built around the single-token `mhc_res`
    // working residual and shared device scratch. The batch path keeps one
    // residual buffer per row (`batch_res`), swaps rows through `mhc_res` with
    // device copies inside a single ring command buffer per layer, and runs
    // the existing layer recorders row-by-row in order. That keeps all state
    // (GDN conv/delta, QSA history/pool, PLE history, expert cache) advancing
    // sequentially per row while removing the token path's per-token submit
    // ring and host sync walls; dense projections can then be replaced by
    // batched GEMMs inside the same command buffer incrementally.

    /// True when the batch prefill prerequisites are initialised.
    pub fn batch_ready(&self) -> bool {
        self.qsa_state.borrow().is_some() && self.ple.is_some() && self.router_n <= 256
    }

    fn batch_res_bytes(&self) -> u64 {
        (self.mhc_hc * self.gdn_hidden * 4) as u64
    }

    /// Stage `rows.len()` initial residuals into `batch_res[0..]` (one submit).
    pub fn batch_write_residuals(&self, rows: &[Vec<f32>]) -> Result<(), String> {
        let dim = self.mhc_hc * self.gdn_hidden;
        if rows.is_empty() || rows.len() > BATCH_M {
            return Err(format!(
                "batch_write_residuals: {} rows not in 1..={BATCH_M}",
                rows.len()
            ));
        }
        for (r, row) in rows.iter().enumerate() {
            if row.len() != dim {
                return Err(format!(
                    "batch_write_residuals: row {r} len {} != {dim}",
                    row.len()
                ));
            }
        }
        unsafe {
            let p = self.vk.map_raw(&self.batch_res_host) as *mut f32;
            for (r, row) in rows.iter().enumerate() {
                std::ptr::copy_nonoverlapping(row.as_ptr(), p.add(r * dim), dim);
            }
            self.vk.unmap(&self.batch_res_host);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            for r in 0..rows.len() {
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.batch_res_host.buffer,
                    self.batch_res[r].buffer,
                    &[vk::BufferCopy {
                        src_offset: (r * dim * 4) as u64,
                        dst_offset: 0,
                        size: (dim * 4) as u64,
                    }],
                );
            }
            let mb2 = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                ..Default::default()
            };
            self.vk.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb2],
                &[],
                &[],
            );
        }
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(self.calls.get() + 1);
        Ok(())
    }

    /// Copy `batch_res[r]` into the working `mhc_res` and make it visible to
    /// the compute shaders recorded next in `cmd`.
    fn batch_copy_in(&self, cmd: vk::CommandBuffer, r: usize) {
        let bytes = self.batch_res_bytes();
        unsafe {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::TRANSFER_READ
                    | vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                ..Default::default()
            };
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.batch_res[r].buffer,
                self.mhc_res.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes,
                }],
            );
            let mb2 = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                ..Default::default()
            };
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[mb2],
                &[],
                &[],
            );
        }
    }

    /// Copy the working `mhc_res` back to `batch_res[r]` after the row's
    /// combine steps.
    fn batch_copy_out(&self, cmd: vk::CommandBuffer, r: usize) {
        let bytes = self.batch_res_bytes();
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
                &[mb],
                &[],
                &[],
            );
            self.vk.device.cmd_copy_buffer(
                cmd,
                self.mhc_res.buffer,
                self.batch_res[r].buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes,
                }],
            );
        }
    }

    /// PLE layer of a batch chunk, row `r`: copy the row's residual into
    /// `mhc_res`, run the existing host-visible PLE pipe, copy back.
    pub fn ple_batch_row(&self, r: usize, emb: &[f32]) -> Result<(), String> {
        if r >= BATCH_M {
            return Err(format!("ple_batch_row: row {r} >= {BATCH_M}"));
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.batch_copy_in(self.cmd, r);
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.ple_pipe(emb, false)?;
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        self.batch_copy_out(self.cmd, r);
        self.poll.finish(&self.vk, self.cmd, self.fence);
        Ok(())
    }

    /// Transfer barrier before a burst of `vkCmdCopyBuffer` reads/writes in a
    /// batch layer command buffer (all prior compute/transfer work -> transfer).
    fn batch_pre_transfer(&self, cmd: vk::CommandBuffer) {
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_READ
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_READ
                | vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
        }
    }

    /// Transfer barrier after a burst of copies, before compute reads.
    fn batch_post_transfer(&self, cmd: vk::CommandBuffer) {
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

    fn batch_copy_slice(
        &self,
        cmd: vk::CommandBuffer,
        src: &Buffer,
        src_off: usize,
        dst: &Buffer,
        dst_off: usize,
        n_f32: usize,
    ) {
        unsafe {
            self.vk.device.cmd_copy_buffer(
                cmd,
                src.buffer,
                dst.buffer,
                &[vk::BufferCopy {
                    src_offset: (src_off * 4) as u64,
                    dst_offset: (dst_off * 4) as u64,
                    size: (n_f32 * 4) as u64,
                }],
            );
        }
    }

    fn batch_proj_supported(&self, kind: WKind, mat: &MatRef) -> bool {
        self.batch_projection_policy(kind, mat) == BatchProjectPolicy::BatchGemm
            && self.gemm_batch_kernel_mode(mat.ty, mat.ty == GgmlType::Q5_K).is_ok()
    }

    /// Record a batched projection into `cmd` using the existing `batch_x`
    /// (`[m, in_dim]` packed) and `batch_o` (`[m, out_dim]` packed) scratch.
    fn record_batch_proj(
        &self,
        cmd: vk::CommandBuffer,
        kind: WKind,
        mat: &MatRef,
        m: usize,
    ) -> Result<(), String> {
        let force_n32 = mat.ty == GgmlType::Q5_K;
        let set = self.gemm_batch_set(kind, mat.ty, force_n32)?;
        let wb = self.wbuf(kind);
        if force_n32 && iq_ty_code(mat.ty).is_none() {
            let k = match mat.ty {
                GgmlType::Q4_K => &self.kernels.gemm_q4k,
                GgmlType::Q5_K => &self.kernels.gemm_q5k,
                GgmlType::Q6_K => &self.kernels.gemm_q6k,
                GgmlType::Q8_0 => &self.kernels.gemm_q8k0,
                t => return Err(format!("batch n32 GEMM: unsupported type {}", t.name())),
            };
            k.dispatch(
                &self.vk,
                cmd,
                set,
                &push_u32s(&[mat.off, mat.in_dim, mat.out_dim, m as u32]),
                [
                    mat.out_dim.div_ceil(32).max(1),
                    (m as u32).div_ceil(16).max(1),
                    1,
                ],
            );
        } else {
            dispatch_gemm(
                &self.vk,
                &self.kernels,
                cmd,
                set,
                mat,
                m as u32,
                wb.tab_word,
            )?;
        }
        Ok(())
    }

    /// Round 133: batched projection reading X from device-local `batch_xn`
    /// (rows packed `[m, in_dim]`) instead of `batch_x`; used by batched QSA
    /// `wo` after per-row attention wrote rows straight into `batch_xn`.
    fn record_batch_proj_xn(
        &self,
        cmd: vk::CommandBuffer,
        kind: WKind,
        mat: &MatRef,
        m: usize,
    ) -> Result<(), String> {
        let force_n32 = mat.ty == GgmlType::Q5_K;
        let (kern, _, tag) = self.gemm_batch_kernel_mode(mat.ty, force_n32)?;
        let key = (kind.id(), tag);
        let set = if let Some(&s) = self.batch_xn_gemm_sets.borrow().get(&key) {
            s
        } else {
            let wb = self.wbuf(kind);
            let s = mk_set(
                &self.vk,
                kern,
                &[(&wb.buf, 0), (&self.batch_xn, 0), (&self.batch_o, 0)],
            );
            self.batch_xn_gemm_sets.borrow_mut().insert(key, s);
            s
        };
        let wb = self.wbuf(kind);
        if force_n32 && iq_ty_code(mat.ty).is_none() {
            let k = match mat.ty {
                GgmlType::Q4_K => &self.kernels.gemm_q4k,
                GgmlType::Q5_K => &self.kernels.gemm_q5k,
                GgmlType::Q6_K => &self.kernels.gemm_q6k,
                GgmlType::Q8_0 => &self.kernels.gemm_q8k0,
                t => return Err(format!("batch n32 GEMM: unsupported type {}", t.name())),
            };
            k.dispatch(
                &self.vk,
                cmd,
                set,
                &push_u32s(&[mat.off, mat.in_dim, mat.out_dim, m as u32]),
                [
                    mat.out_dim.div_ceil(32).max(1),
                    (m as u32).div_ceil(16).max(1),
                    1,
                ],
            );
        } else {
            dispatch_gemm(
                &self.vk,
                &self.kernels,
                cmd,
                set,
                mat,
                m as u32,
                wb.tab_word,
            )?;
        }
        Ok(())
    }

    /// Batched GDN layer: batched qkv_gate + ssm_out projections and per-row
    /// built-in mHC reads are per-row; GDN recurrence / router / routed MoE
    /// advance sequentially per row in one ring command buffer. The last row of
    /// the final layer (head_last) leaves its pre-MoE residual in mhc_res
    /// for inish_head.
    pub fn gdn_layer_batch_gpu(
        &self,
        l: usize,
        mhc_mats: (MatRef, MatRef),
        eps: f32,
        ffn_mats: Option<(MatRef, MatRef)>,
        ff: usize,
        rows: usize,
        head_last: bool,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_M {
            return Err(format!("gdn_layer_batch_gpu: rows {rows} not in 1..={BATCH_M}"));
        }
        let ffn_mats = ffn_mats.ok_or("gdn_layer_batch_gpu: ffn_mats required")?;
        let gm = self.gdn_mats(l).ok_or("gdn_layer_batch_gpu: GDN layer missing")?;
        let off = self.gdn_aux_off[l];
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("gdn_layer_batch_gpu: layer {l} out of range"))?;
        if !self.batch_proj_supported(WKind::Dense, &gm[0])
            || !self.batch_proj_supported(WKind::Dense, &gm[2])
        {
            return Err(format!(
                "gdn_layer_batch_gpu: unsupported projection types qkv={} ssm_out={}",
                gm[0].ty.name(),
                gm[2].ty.name()
            ));
        }
        let qkv_out = gm[0].out_dim as usize;
        let ssm_in = gm[2].in_dim as usize;
        let rank2 = self.gdn_rank * 2;
        let (ridx, cmd) = self.ring_acquire();

        // Phase A (per row): attn mHC read + cheap BF16 beta/alpha GEMV; stash
        // the device-only mixed vector, inject vector and beta/alpha so the
        // big qkv projection can run once for all rows.
        for r in 0..rows {
            self.batch_copy_in(cmd, r);
            self.mhc_stage(cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
            barrier(&self.vk, cmd);
            dispatch_gemv(
                &self.vk,
                &self.kernels,
                cmd,
                self.gdn_ba_dev_set,
                &gm[1],
                self.dense.tab_word,
            )?;
            barrier(&self.vk, cmd);
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(
                cmd,
                &self.mhc_mix_dev,
                0,
                &self.batch_x,
                r * self.gdn_hidden,
                self.gdn_hidden,
            );
            self.batch_copy_slice(
                cmd,
                &self.mhc_inj,
                0,
                &self.batch_inj,
                r * self.mhc_hc,
                self.mhc_hc,
            );
            self.batch_copy_slice(cmd, &self.gdn_ba, 0, &self.batch_ba, r * rank2, rank2);
            self.batch_post_transfer(cmd);
        }

        // Batched qkv_gate: [rows, hidden] @ W_qkv^T -> batch_o[rows, 12288].
        self.record_batch_proj(cmd, WKind::Dense, &gm[0], rows)?;
        barrier(&self.vk, cmd);

        // Phase B1 (per row): conv + delta/gnorm; stash gn rows for the
        // batched ssm_out projection.
        for r in 0..rows {
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.batch_o, r * qkv_out, &self.gdn_qkvz, 0, qkv_out);
            self.batch_copy_slice(cmd, &self.batch_ba, r * rank2, &self.gdn_ba, 0, rank2);
            self.batch_post_transfer(cmd);
            self.kernels.q35_conv.dispatch(
                &self.vk,
                cmd,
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
            barrier(&self.vk, cmd);
            self.gdn_delta_gnorm(cmd, l, off, eps)?;
            barrier(&self.vk, cmd);
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.gdn_gn, 0, &self.batch_x, r * ssm_in, ssm_in);
            self.batch_post_transfer(cmd);
        }

        // Batched ssm_out: [rows, 4096] @ W_out^T -> batch_o[rows, hidden].
        self.record_batch_proj(cmd, WKind::Dense, &gm[2], rows)?;
        barrier(&self.vk, cmd);

        if self.batch_hybrid_on() {
            // Row-split hybrid GDN MoE: odd rows (+ last) on the CPU pool,
            // even rows (excluding last) on the GPU cache/DMA path, overlapped.
            let hidden = self.gdn_hidden;
            // CPU share: every `mod`-th row (default 2 = odd rows, ~50 %),
            // always including the last row so head_last is posted last.
            let hybrid_mod = std::env::var("INF_QWEN4_BATCH_HYBRID_MOD")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(2, 8);
            let mut cpu_rows: Vec<usize> =
                (0..rows).filter(|r| r % hybrid_mod == hybrid_mod - 1).collect();
            if rows > 0 && !cpu_rows.contains(&(rows - 1)) {
                cpu_rows.push(rows - 1);
            }
            let gpu_rows: Vec<usize> = (0..rows).filter(|r| !cpu_rows.contains(r)).collect();
            let combine = vec![self.mhc_combine_gdn_set; rows];
            self.batch_cpu_moe_pre(cmd, l, rows, ffn_mats, &combine, true, &cpu_rows)?;
            self.ring_submit(ridx);
            self.vk.wait_fence(self.ring_fences[ridx]);
            self.ring_pending[ridx].set(false);
            let work = self.batch_cpu_moe_start(l, &cpu_rows, ff)?;
            let (ridx2, cmd2) = self.ring_acquire();
            for &r in &gpu_rows {
                self.batch_pre_transfer(cmd2);
                self.batch_copy_slice(
                    cmd2,
                    &self.batch_res[r],
                    0,
                    &self.mhc_res,
                    0,
                    self.mhc_hc * hidden,
                );
                self.batch_copy_slice(
                    cmd2,
                    &self.batch_o,
                    r * hidden,
                    &self.gdn_blk_dev,
                    0,
                    hidden,
                );
                self.batch_copy_slice(
                    cmd2,
                    &self.batch_inj,
                    r * self.mhc_hc,
                    &self.mhc_inj,
                    0,
                    self.mhc_hc,
                );
                self.batch_post_transfer(cmd2);
                self.dispatch_combine(cmd2, self.mhc_combine_gdn_set);
                barrier(&self.vk, cmd2);
                self.mhc_stage(cmd2, ffn_mats, self.mhc_norm_sets[l][1], true)?;
                barrier(&self.vk, cmd2);
                self.kernels.gemv_f32.dispatch(
                    &self.vk,
                    cmd2,
                    self.mhc_router_logits_set,
                    &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
                    [self.router_n as u32, 1, 1],
                );
                barrier(&self.vk, cmd2);
                self.record_moe_gpu(cmd2, l, hidden, ff)?;
                barrier(&self.vk, cmd2);
                if head_last && r + 1 == rows {
                    continue;
                }
                self.dispatch_combine(cmd2, self.mhc_combine_moe_set);
                barrier(&self.vk, cmd2);
                self.batch_copy_out(cmd2, r);
            }
            self.ring_submit(ridx2);
            self.batch_cpu_moe_finish(work)?;
            let (ridx3, cmd3) = self.ring_acquire();
            self.batch_cpu_moe_post(
                cmd3, l, rows, ff, head_last, ffn_mats, &combine, true, &cpu_rows,
            )?;
            self.ring_submit(ridx3);
            self.calls.set(self.calls.get() + (rows * 20) as u64);
            return Ok(());
        }

        if self.batch_cpu_moe_on() {
            // CPU batch MoE: pre-MoE per row -> host top-k + AVX2 experts ->
            // post-MoE per row (shared expert on GPU).
            let combine = vec![self.mhc_combine_gdn_set; rows];
            self.batch_cpu_moe_pre(
                cmd,
                l,
                rows,
                ffn_mats,
                &combine,
                true,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx);
            self.vk.wait_fence(self.ring_fences[ridx]);
            self.ring_pending[ridx].set(false);
            self.batch_cpu_moe_compute(l, rows, ff)?;
            let (ridx2, cmd2) = self.ring_acquire();
            self.batch_cpu_moe_post(
                cmd2,
                l,
                rows,
                ff,
                head_last,
                ffn_mats,
                &combine,
                true,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx2);
            self.calls.set(self.calls.get() + (rows * 18) as u64);
            return Ok(());
        }

        // Phase B2 (per row): combine GDN block, FFN mHC read + router + MoE,
        // combine MoE, write the row residual back.
        for r in 0..rows {
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(
                cmd,
                &self.batch_res[r],
                0,
                &self.mhc_res,
                0,
                self.mhc_hc * self.gdn_hidden,
            );
            self.batch_copy_slice(
                cmd,
                &self.batch_o,
                r * self.gdn_hidden,
                &self.gdn_blk_dev,
                0,
                self.gdn_hidden,
            );
            self.batch_copy_slice(
                cmd,
                &self.batch_inj,
                r * self.mhc_hc,
                &self.mhc_inj,
                0,
                self.mhc_hc,
            );
            self.batch_post_transfer(cmd);
            self.dispatch_combine(cmd, self.mhc_combine_gdn_set);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                cmd,
                self.mhc_router_logits_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.record_moe_gpu(cmd, l, self.gdn_hidden, ff)?;
            barrier(&self.vk, cmd);
            if head_last && r + 1 == rows {
                // Leave mhc_res (pre-MoE residual) + moe_out_dev/mhc_inj for
                // finish_head's combine.
                continue;
            }
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
            self.batch_copy_out(cmd, r);
        }
        self.ring_submit(ridx);
        self.calls.set(self.calls.get() + (rows * 12) as u64);
        Ok(())
    }

    /// Batch CPU MoE: compute all routed experts for every batch row on the
    /// CPU pool (Q6_K x Q8_K AVX2) instead of the GPU expert cache fill +
    /// 8-expert GEMV per row. This removes the prefill PCIe expert DMA
    /// (8.07 s of the 13.24 s p257 prefill) and reuses each expert's weights
    /// across rows through L3 by scheduling tasks grouped by expert id.
    fn batch_cpu_moe_on(&self) -> bool {
        // All-CPU batch MoE wins cold prefill across cache sizes at BATCH_M=15
        // (p257 9.07 s vs 13.26 s GPU, p617 22.27 vs 38.56 s at 36 slots),
        // while snapshots/prefix reuse stay on the GPU decode path.
        // Default on; `INF_QWEN4_BATCH_CPU_MOE=0` restores the GPU batch path.
        std::env::var("INF_QWEN4_BATCH_CPU_MOE")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false") || v.eq_ignore_ascii_case("off")))
            .unwrap_or(true)
    }

    /// Row-split hybrid batch MoE for GDN layers: half the rows use the CPU
    /// pool (mmap experts) while the other half run the normal GPU cache/DMA
    /// path concurrently. `INF_QWEN4_BATCH_HYBRID=1`; QSA layers keep the GPU
    /// MoE path so the cache stays warm from the first half of each layer.
    fn batch_hybrid_on(&self) -> bool {
        // CPU batch MoE is now default-on; hybrid requires it explicitly so
        // setting INF_QWEN4_BATCH_HYBRID=1 alone selects the row split.
        self.batch_cpu_moe_on()
            && std::env::var("INF_QWEN4_BATCH_HYBRID")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
    }

    /// Shared state for an async batch CPU-MoE job: owns the buffers the
    /// worker tasks write into plus slot->row mapping and gate weights.

    fn batch_cpu_moe_pool_ready(&self) -> Result<(), String> {
        let mut cp = self.cpu_pool.borrow_mut();
        if cp.is_none() {
            let t = std::env::var("INF_QWEN4_BATCH_CPU_MOE_THREADS")
                .or_else(|_| std::env::var("INF_QWEN4_CPU_SHARE_THREADS"))
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or_else(|| {
                    std::thread::available_parallelism()
                        .map(|n| n.get())
                        .unwrap_or(8)
                        .min(8)
                })
                .clamp(1, 16);
            *cp = Some(crate::cpu_share::CpuPool::new(t)?);
        }
        Ok(())
    }

    /// Start an async CPU-MoE job for `row_list` (actual batch row indices):
    /// read those rows' FFN mixed inputs + router logits from `batch_x_host`,
    /// select top-k, group slots by unique expert, submit the CPU tasks and
    /// return immediately (the caller overlaps GPU work, then calls
    /// [`batch_cpu_moe_finish`]).
    fn batch_cpu_moe_start(
        &self,
        l: usize,
        row_list: &[usize],
        ff: usize,
    ) -> Result<BatchCpuWork, String> {
        let t_all = Instant::now();
        let hidden = self.gdn_hidden;
        let n_used = self.n_used.clamp(1, 8);
        let e = &self.exp[l];
        if e.gate_ty != GgmlType::Q6_K || e.up_ty != GgmlType::Q6_K || e.down_ty != GgmlType::Q6_K
        {
            return Err(format!(
                "batch_cpu_moe: layer {l} needs Q6_K routed experts (got {:?}/{:?}/{:?})",
                e.gate_ty, e.up_ty, e.down_ty
            ));
        }
        let nrows = row_list.iter().copied().max().map(|m| m + 1).unwrap_or(0);
        let mut mixes: Vec<Vec<f32>> = Vec::with_capacity(row_list.len());
        let mut logits: Vec<Vec<f32>> = Vec::with_capacity(row_list.len());
        unsafe {
            let p = self.vk.map_raw(&self.batch_x_host) as *const f32;
            for &r in row_list {
                let base = r * BATCH_X_CAP;
                mixes.push(std::slice::from_raw_parts(p.add(base), hidden).to_vec());
                logits.push(
                    std::slice::from_raw_parts(p.add(base + hidden), self.router_n).to_vec(),
                );
            }
            self.vk.unmap(&self.batch_x_host);
        }
        let mut ids_all: Vec<Vec<usize>> = Vec::with_capacity(row_list.len());
        let mut ws_all: Vec<Vec<f32>> = Vec::with_capacity(row_list.len());
        for lg in &logits {
            let (ids, ws) = crate::qwen4_cpu::topk_softmax_dld(lg, n_used);
            ids_all.push(ids);
            ws_all.push(ws);
        }
        let blocks = hidden / 256;
        let mut xq_flat = vec![crate::cpu_share::Q8KBlock::ZERO; nrows * blocks];
        for (ri, &r) in row_list.iter().enumerate() {
            let xq = crate::cpu_share::Q8KAct::quantize(&mixes[ri]);
            xq_flat[r * blocks..(r + 1) * blocks].copy_from_slice(xq.blocks());
        }
        let total = row_list.len() * n_used;
        let mut mact = vec![0f32; total * ff];
        let mut mout = vec![0f32; total * hidden];
        let mut actq_all = vec![crate::cpu_share::Q8KBlock::ZERO; total * (ff / 256)];
        let mut slot_row = vec![0u32; total];
        let mut ws_slot = vec![0f32; total];
        let mut by_ex: std::collections::BTreeMap<usize, Vec<u32>> =
            std::collections::BTreeMap::new();
        for (ri, &r) in row_list.iter().enumerate() {
            for k in 0..n_used {
                let m = ri * n_used + k;
                slot_row[m] = r as u32;
                ws_slot[m] = ws_all[ri][k];
                by_ex.entry(ids_all[ri][k]).or_default().push(m as u32);
            }
        }
        let mut ex_list: Vec<usize> = Vec::with_capacity(by_ex.len());
        let mut slot_lists: Vec<Vec<u32>> = Vec::with_capacity(by_ex.len());
        for (ex, sl) in by_ex {
            ex_list.push(ex);
            slot_lists.push(sl);
        }
        let maxrows = slot_lists.iter().map(|v| v.len()).max().unwrap_or(0);
        // Read experts from the GGUF mmap/page cache instead of the imported
        // arena (default; ~10-18% faster in the batch CPU pool).
        // `INF_QWEN4_BATCH_CPU_MOE_MMAP=0` restores the arena.
        let use_mmap = std::env::var("INF_QWEN4_BATCH_CPU_MOE_MMAP")
            .map(|v| !(v == "0" || v.eq_ignore_ascii_case("false")))
            .unwrap_or(true);
        let (gate_base, up_base, down_base) = if use_mmap {
            (
                self.expert_mmap[l][0] as *const u8,
                self.expert_mmap[l][1] as *const u8,
                self.expert_mmap[l][2] as *const u8,
            )
        } else {
            (
                self.arena_ptrs[self.arena_idx[l][0]] as *const u8,
                self.arena_ptrs[self.arena_idx[l][1]] as *const u8,
                self.arena_ptrs[self.arena_idx[l][2]] as *const u8,
            )
        };
        let mut tasks = Vec::with_capacity(ex_list.len());
        for (ti, &ex) in ex_list.iter().enumerate() {
            let sl = &slot_lists[ti];
            let gptr = unsafe { gate_base.add(ex * e.gate_b as usize) };
            let uptr = unsafe { up_base.add(ex * e.up_b as usize) };
            let dptr = unsafe { down_base.add(ex * e.down_b as usize) };
            tasks.push(crate::cpu_share::CpuTask::ExpertQ6KQ8Rows {
                gate: gptr,
                up: uptr,
                down: dptr,
                h: hidden as u32,
                ff: ff as u32,
                xq: xq_flat.as_ptr(),
                xq_stride: blocks as u32,
                act: mact.as_mut_ptr(),
                out: mout.as_mut_ptr(),
                actq: actq_all.as_mut_ptr(),
                slots: sl.as_ptr(),
                row_of_m: slot_row.as_ptr(),
                nrows: sl.len() as u32,
                n_slots: total as u32,
            });
        }
        self.batch_cpu_moe_pool_ready()?;
        let n_submit = {
            let mut cp = self.cpu_pool.borrow_mut();
            let pool = cp.as_mut().ok_or("batch_cpu_moe: CPU pool missing")?;
            pool.submit(tasks)
        };
        let trace = std::env::var_os("INF_QWEN4_BATCH_CPU_MOE_TRACE").is_some();
        let t_build = t_all.elapsed().as_secs_f64() * 1000.0;
        Ok(BatchCpuWork {
            _mact: mact,
            mout,
            _actq: actq_all,
            _xq: xq_flat,
            _slot_lists: slot_lists,
            ws_slot,
            slot_row,
            row_list: row_list.to_vec(),
            total,
            hidden,
            l,
            maxrows,
            n_tasks: n_submit,
            t_build,
            trace,
        })
    }

    /// Wait for a started CPU-MoE job and write each row's weighted expert
    /// sum back to `batch_x_host` (row stride `BATCH_X_CAP`) for the post-MoE
    /// GPU command.
    fn batch_cpu_moe_finish(&self, w: BatchCpuWork) -> Result<(), String> {
        let t_fin = Instant::now();
        {
            let mut cp = self.cpu_pool.borrow_mut();
            let pool = cp.as_mut().ok_or("batch_cpu_moe: CPU pool missing")?;
            pool.wait(w.n_tasks);
        }
        let t_pool = w.t_build + t_fin.elapsed().as_secs_f64() * 1000.0;
        if w.trace {
            let thr = self
                .cpu_pool
                .borrow()
                .as_ref()
                .map(|p| p.threads())
                .unwrap_or(0);
            eprintln!(
                "[batch-cpu-moe] l={} rows={} thr={} tasks={} maxrows={} slots={} build={:.2} pool={:.2} total={:.2}",
                w.l,
                w.row_list.len(),
                thr,
                w.n_tasks,
                w.maxrows,
                w.total,
                w.t_build,
                t_pool,
                w.t_build + t_pool
            );
        }
        unsafe {
            let p = self.vk.map_raw(&self.batch_x_host) as *mut f32;
            for &r in &w.row_list {
                let base = r * BATCH_X_CAP;
                for i in 0..w.hidden {
                    *p.add(base + i) = 0.0;
                }
            }
            for m in 0..w.total {
                let r = w.slot_row[m] as usize;
                let weight = w.ws_slot[m];
                let base = r * BATCH_X_CAP;
                let src = &w.mout[m * w.hidden..(m + 1) * w.hidden];
                for i in 0..w.hidden {
                    *p.add(base + i) += weight * src[i];
                }
            }
            self.vk.unmap(&self.batch_x_host);
        }
        Ok(())
    }

    /// Synchronous all-rows batch CPU MoE (used by the all-CPU path).
    fn batch_cpu_moe_compute(&self, l: usize, rows: usize, ff: usize) -> Result<(), String> {
        let row_list: Vec<usize> = (0..rows).collect();
        let w = self.batch_cpu_moe_start(l, &row_list, ff)?;
        self.batch_cpu_moe_finish(w)
    }

    /// Record the per-row pre-MoE part of a batch layer into `cmd`: residual +
    /// block combine (`combine[r]`, with `gdn_blk` selecting the GDN block
    /// copy), FFN mHC read, router into `router_out`, then copy the mixed
    /// vector and router logits into the host-visible `batch_x_host` rows.
    fn batch_cpu_moe_pre(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        _rows: usize,
        ffn_mats: (MatRef, MatRef),
        combine: &[vk::DescriptorSet],
        gdn_blk: bool,
        row_list: &[usize],
    ) -> Result<(), String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("batch_cpu_moe_pre: layer {l} out of range"))?;
        for &r in row_list {
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.batch_res[r], 0, &self.mhc_res, 0, hc * hidden);
            if gdn_blk {
                self.batch_copy_slice(
                    cmd,
                    &self.batch_o,
                    r * hidden,
                    &self.gdn_blk_dev,
                    0,
                    hidden,
                );
            }
            self.batch_copy_slice(cmd, &self.batch_inj, r * hc, &self.mhc_inj, 0, hc);
            self.batch_post_transfer(cmd);
            self.dispatch_combine(cmd, combine[r]);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                cmd,
                self.mhc_router_dev_set,
                &push_u32s(&[roff, hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(
                cmd,
                &self.mhc_mix_dev,
                0,
                &self.batch_x_host,
                r * BATCH_X_CAP,
                hidden,
            );
            self.batch_copy_slice(
                cmd,
                &self.router_out,
                0,
                &self.batch_x_host,
                r * BATCH_X_CAP + hidden,
                self.router_n,
            );
        }
        Ok(())
    }

    /// Record the per-row post-MoE part into `cmd`: residual + block combine,
    /// FFN mHC read, CPU routed output upload (O slot 0), shared expert on GPU
    /// (Q8_0 gate/up -> silu -> down in O slot 8), reduce (routed weight 1 +
    /// shared gate), then combine MoE and copy the row back.
    fn batch_cpu_moe_post(
        &self,
        cmd: vk::CommandBuffer,
        l: usize,
        rows: usize,
        ff: usize,
        head_last: bool,
        ffn_mats: (MatRef, MatRef),
        combine: &[vk::DescriptorSet],
        gdn_blk: bool,
        row_list: &[usize],
    ) -> Result<(), String> {
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let sg = self.shared_mats[l][0];
        let su = self.shared_mats[l][1];
        let sd = self.shared_mats[l][2];
        let ff_u = ff as u32;
        for &r in row_list {
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.batch_res[r], 0, &self.mhc_res, 0, hc * hidden);
            if gdn_blk {
                self.batch_copy_slice(
                    cmd,
                    &self.batch_o,
                    r * hidden,
                    &self.gdn_blk_dev,
                    0,
                    hidden,
                );
            }
            self.batch_copy_slice(cmd, &self.batch_inj, r * hc, &self.mhc_inj, 0, hc);
            self.batch_post_transfer(cmd);
            self.dispatch_combine(cmd, combine[r]);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            // CPU routed result -> O slot 0 (the reduce uses ws[0]=1, n_used=1).
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(
                cmd,
                &self.batch_x_host,
                r * BATCH_X_CAP,
                &self.o_buf,
                0,
                hidden,
            );
            self.batch_post_transfer(cmd);
            // Shared expert on GPU: gate/up read mhc_mix_dev, silu writes X
            // slot 8, down reads X slot 8 and writes O slot 8.
            self.moe_gate_dispatch(cmd, WKind::Shared, &sg, 16)?;
            self.moe_gate_dispatch(cmd, WKind::Shared, &su, 17)?;
            barrier(&self.vk, cmd);
            self.kernels.silu_mul_multi.dispatch(
                &self.vk,
                cmd,
                self.moe_silu_set,
                &push_u32s(&[ff_u]),
                [ff_u.div_ceil(64), 9, 1],
            );
            barrier(&self.vk, cmd);
            {
                let mut mat = sd;
                mat.in_dim = ff as u32;
                mat.out_dim = hidden as u32;
                let set = self.batch_set(WKind::Shared, mat.ty, 8, 8)?;
                if let Some(code) = iq_extra_ty_code(mat.ty) {
                    dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, &mat, code, 0)?;
                } else {
                    dispatch_gemv(
                        &self.vk,
                        &self.kernels,
                        cmd,
                        set,
                        &mat,
                        self.shared.tab_word,
                    )?;
                }
            }
            barrier(&self.vk, cmd);
            let mut pc: Vec<u32> = Vec::with_capacity(11);
            pc.push(hidden as u32);
            pc.push(1);
            pc.push((l * hidden) as u32);
            pc.push(1.0f32.to_bits());
            for _ in 0..7 {
                pc.push(0);
            }
            self.kernels.moe_reduce_mix.dispatch(
                &self.vk,
                cmd,
                self.moe_reduce_set,
                &push_u32s(&pc),
                [(hidden as u32).div_ceil(256), 1, 1],
            );
            barrier(&self.vk, cmd);
            if head_last && r + 1 == rows {
                // Leave mhc_res (pre-MoE residual) + moe_out_dev/mhc_inj for
                // finish_head's combine.
                continue;
            }
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
            self.batch_copy_out(cmd, r);
        }
        Ok(())
    }

    /// Round-133 batched QSA layer, device-local fast path: batched `wq` into
    /// `batch_o` (staged once per chunk into `qsa_in` slot 2), per-row BF16
    /// `idx_q/idx_k/wk/wv` reading the row's `batch_x` mixed vector directly
    /// into the row's `qsa_in` block (no copies, no host-visible `o_buf`),
    /// per-row prep/select/attend writing attention output straight into
    /// `batch_xn` rows, batched `wo` from `batch_xn` into `batch_o`, then
    /// per-row combine(wo row) + FFN mHC/router/MoE. Falls back to the r130
    /// per-row loop when shapes/types/QSA format differ.
    pub fn qsa_layer_batch_gpu(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        pos_base: usize,
        ff: usize,
        rows: usize,
        head_last: bool,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_M {
            return Err(format!("qsa_layer_batch_gpu: rows {rows} not in 1..={BATCH_M}"));
        }
        let ffn_mats = self.mhc_mats(l, false);
        let wo = qsa_mats[5];
        let wq = qsa_mats[2];
        let hidden = self.gdn_hidden;
        let hc = self.mhc_hc;
        let attn_len = QSA_NH * QSA_HD;
        let fast = {
            let st = self.qsa_state.borrow();
            match st.as_ref() {
                Some(q) => {
                    q.fmt == 0
                        && q.prep_row_sets.len() == BATCH_M
                        && q.out_attend_row_sets.len() == BATCH_M
                        && q.out_gqa_row_sets.len() == BATCH_M
                        && q.out_merge_row_sets.len() == BATCH_M
                        && q.out_rows_merge_row_sets.len() == BATCH_M
                }
                None => false,
            }
        } && wq.in_dim as usize == hidden
            && wq.out_dim as usize <= BATCH_O_CAP
            && wo.in_dim as usize == attn_len
            && wo.out_dim as usize == hidden
            && qsa_mats[0].ty == GgmlType::BF16
            && qsa_mats[1].ty == GgmlType::BF16
            && qsa_mats[3].ty == GgmlType::BF16
            && qsa_mats[4].ty == GgmlType::BF16
            && self.batch_proj_supported(WKind::Dense, &wq)
            && self.batch_proj_supported(WKind::Dense, &wo);
        if !fast {
            return self.qsa_layer_batch_gpu_rows(
                l, qsa_mats, mhc_mats, pos_base, ff, rows, head_last,
            );
        }
        if std::env::var_os("INF_QWEN4_BATCH_DEBUG").is_some() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                eprintln!(
                    "[qwen4-batch] QSA fast path: device-local qsa_in rows, batched wq/wo, per-row BF16 + attention output sets"
                );
            });
        }
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("qsa_layer_batch_gpu: layer {l} out of range"))?;
        let wq_out = wq.out_dim as usize;
        let (ridx, cmd) = self.ring_acquire();

        // Phase A (per row): attn mHC read -> batch_x[r] mixed + batch_inj[r].
        for r in 0..rows {
            self.batch_copy_in(cmd, r);
            self.mhc_stage(cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
            barrier(&self.vk, cmd);
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.mhc_mix_dev, 0, &self.batch_x, r * hidden, hidden);
            self.batch_copy_slice(cmd, &self.mhc_inj, 0, &self.batch_inj, r * hc, hc);
            self.batch_post_transfer(cmd);
        }
        // Batched wq: batch_x [rows, hidden] -> batch_o [rows, 8192]; stage the
        // rows into qsa_in slot 2 in one transfer burst.
        self.record_batch_proj(cmd, WKind::Dense, &wq, rows)?;
        barrier(&self.vk, cmd);
        self.batch_pre_transfer(cmd);
        for r in 0..rows {
            self.batch_copy_slice(
                cmd,
                &self.batch_o,
                r * wq_out,
                &self.qsa_in,
                r * QSA_IN_ROW + 2 * O_SLOT,
                wq_out,
            );
        }
        self.batch_post_transfer(cmd);

        // Per row: BF16 projections (batch_x row -> qsa_in row) + attention
        // output directly into batch_xn row (packed [rows, 4096] for wo).
        for r in 0..rows {
            for (k, &mi) in [0usize, 1usize, 3usize, 4usize].iter().enumerate() {
                let set = self.qsa_bf16_row_sets[r][k];
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    cmd,
                    set,
                    &qsa_mats[mi],
                    self.dense.tab_word,
                )?;
            }
            barrier(&self.vk, cmd);
            self.record_qsa_attn_row(cmd, l, pos_base + r, Some(r))?;
            barrier(&self.vk, cmd);
        }
        // Batched wo: batch_xn [rows, 4096] -> batch_o [rows, hidden].
        self.record_batch_proj_xn(cmd, WKind::Dense, &wo, rows)?;
        barrier(&self.vk, cmd);

        if self.batch_cpu_moe_on() && !self.batch_hybrid_on() {
            let combine: Vec<vk::DescriptorSet> =
                self.mhc_combine_wo_row_sets[..rows].to_vec();
            self.batch_cpu_moe_pre(
                cmd,
                l,
                rows,
                ffn_mats,
                &combine,
                false,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx);
            self.vk.wait_fence(self.ring_fences[ridx]);
            self.ring_pending[ridx].set(false);
            self.batch_cpu_moe_compute(l, rows, ff)?;
            let (ridx2, cmd2) = self.ring_acquire();
            self.batch_cpu_moe_post(
                cmd2,
                l,
                rows,
                ff,
                head_last,
                ffn_mats,
                &combine,
                false,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx2);
            self.calls.set(self.calls.get() + (rows * 22) as u64);
            return Ok(());
        }

        // Phase C (per row): combine(wo row from batch_o), FFN mHC, router,
        // MoE; head_last leaves the last row's pre-MoE state for finish_head.
        for r in 0..rows {
            self.batch_pre_transfer(cmd);
            self.batch_copy_slice(cmd, &self.batch_res[r], 0, &self.mhc_res, 0, hc * hidden);
            self.batch_copy_slice(cmd, &self.batch_inj, r * hc, &self.mhc_inj, 0, hc);
            self.batch_post_transfer(cmd);
            self.dispatch_combine(cmd, self.mhc_combine_wo_row_sets[r]);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                cmd,
                self.mhc_router_logits_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.record_moe_gpu(cmd, l, self.gdn_hidden, ff)?;
            barrier(&self.vk, cmd);
            if head_last && r + 1 == rows {
                continue;
            }
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
            self.batch_copy_out(cmd, r);
        }
        self.ring_submit(ridx);
        self.calls.set(self.calls.get() + (rows * 18) as u64);
        Ok(())
    }

    /// Per-row QSA batch fallback (r130/r131 path): all `rows` in one ring
    /// submit, layer-major, each row's QSA attention replayed at `pos_base + r`
    /// against the shared K/V + pool state.
    fn qsa_layer_batch_gpu_rows(
        &self,
        l: usize,
        qsa_mats: [MatRef; 6],
        mhc_mats: (MatRef, MatRef),
        pos_base: usize,
        ff: usize,
        rows: usize,
        head_last: bool,
    ) -> Result<(), String> {
        if rows == 0 || rows > BATCH_M {
            return Err(format!("qsa_layer_batch_gpu: rows {rows} not in 1..={BATCH_M}"));
        }
        let ffn_mats = self.mhc_mats(l, false);
        let wo = qsa_mats[5];
        let roff = *self
            .router_off
            .get(l)
            .ok_or_else(|| format!("qsa_layer_batch_gpu: layer {l} out of range"))?;
        let (ridx, cmd) = self.ring_acquire();
        for r in 0..rows {
            self.batch_copy_in(cmd, r);
            self.mhc_stage(cmd, mhc_mats, self.mhc_norm_sets[l][0], true)?;
            barrier(&self.vk, cmd);
            for (i, mat) in qsa_mats.iter().take(5).enumerate() {
                self.dispatch_dev(cmd, mat, i)?;
            }
            barrier(&self.vk, cmd);
            self.record_qsa_attn(cmd, l, pos_base + r)?;
            barrier(&self.vk, cmd);
            let set = self.wo_qsa_set(wo.ty)?;
            if let Some(code) = iq_extra_ty_code(wo.ty) {
                dispatch_gemv_extra(&self.vk, &self.kernels, cmd, set, &wo, code, 0)?;
            } else {
                dispatch_gemv(
                    &self.vk,
                    &self.kernels,
                    cmd,
                    set,
                    &wo,
                    self.dense.tab_word,
                )?;
            }
            barrier(&self.vk, cmd);
            if self.batch_cpu_moe_on() && !self.batch_hybrid_on() {
                self.batch_pre_transfer(cmd);
                self.batch_copy_slice(
                    cmd,
                    &self.wo_out,
                    0,
                    &self.batch_o,
                    r * self.gdn_hidden,
                    self.gdn_hidden,
                );
                self.batch_post_transfer(cmd);
                continue;
            }
            self.dispatch_combine(cmd, self.mhc_combine_wo_set);
            barrier(&self.vk, cmd);
            self.mhc_stage(cmd, ffn_mats, self.mhc_norm_sets[l][1], true)?;
            barrier(&self.vk, cmd);
            self.kernels.gemv_f32.dispatch(
                &self.vk,
                cmd,
                self.mhc_router_logits_set,
                &push_u32s(&[roff, self.gdn_hidden as u32, self.router_n as u32]),
                [self.router_n as u32, 1, 1],
            );
            barrier(&self.vk, cmd);
            self.record_moe_gpu(cmd, l, self.gdn_hidden, ff)?;
            barrier(&self.vk, cmd);
            if head_last && r + 1 == rows {
                continue;
            }
            self.dispatch_combine(cmd, self.mhc_combine_moe_set);
            barrier(&self.vk, cmd);
            self.batch_copy_out(cmd, r);
        }
        if self.batch_cpu_moe_on() && !self.batch_hybrid_on() {
            let combine: Vec<vk::DescriptorSet> =
                self.mhc_combine_wo_row_sets[..rows].to_vec();
            self.batch_cpu_moe_pre(
                cmd,
                l,
                rows,
                ffn_mats,
                &combine,
                false,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx);
            self.vk.wait_fence(self.ring_fences[ridx]);
            self.ring_pending[ridx].set(false);
            self.batch_cpu_moe_compute(l, rows, ff)?;
            let (ridx2, cmd2) = self.ring_acquire();
            self.batch_cpu_moe_post(
                cmd2,
                l,
                rows,
                ff,
                head_last,
                ffn_mats,
                &combine,
                false,
                &(0..rows).collect::<Vec<usize>>(),
            )?;
            self.ring_submit(ridx2);
            self.calls.set(self.calls.get() + (rows * 22) as u64);
            return Ok(());
        }
        self.ring_submit(ridx);
        self.calls.set(self.calls.get() + (rows * 14) as u64);
        Ok(())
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
            self.dispatch_dev(self.cmd, mat, i)?;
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

    /// Hybrid CPU-share MoE for host-decided non-IQ packs (Q6_K/Q4_K routes).
    ///
    /// The host already knows the top-8 ids; `hit_ks` are experts resident in
    /// the VRAM cache (computed on GPU), `miss_ks` are computed by the
    /// persistent AVX2 CPU pool directly from the host-imported arena (no PCIe
    /// weight copy). Promotions (`gc/uc/dc`) are copied asynchronously to VRAM
    /// so reused experts become GPU hits. CPU work and the GPU hit/shared-expert
    /// command buffer run concurrently; after both finish, CPU down outputs are
    /// staged into O slots and `moe_reduce_mix` combines all slots.
    #[allow(clippy::too_many_arguments)]
    fn moe_cpu_share(
        &self,
        l: usize,
        ids: &[usize],
        ws: &[f32],
        hidden: usize,
        ff: usize,
        e: &ExpertInfo,
        sg: &MatRef,
        su: &MatRef,
        sd: &MatRef,
        hit_ks: &[usize],
        miss_ks: &[usize],
        slots: &[usize],
        gc: &[vk::BufferCopy],
        uc: &[vk::BufferCopy],
        dc: &[vk::BufferCopy],
        t_moe: Instant,
    ) -> Result<(), String> {
        let nm = miss_ks.len();
        let trace = std::env::var_os("INF_QWEN4_CPU_SHARE_TRACE").is_some();
        let x_host: Vec<f32> = if nm > 0 {
            self.read_host(&self.mhc_mix_dev, hidden)
        } else {
            Vec::new()
        };
        let t_read = t_moe.elapsed().as_secs_f64() * 1000.0;
        let q8k_on = std::env::var("INF_QWEN4_CPU_SHARE_Q8K")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let use_q8k_gateup = q8k_on
            && e.gate_ty == GgmlType::Q6_K
            && e.up_ty == GgmlType::Q6_K
            && hidden % 256 == 0
            && ff % 256 == 0;
        let use_q8k_down = q8k_on
            && e.down_ty == GgmlType::Q6_K
            && ff % 256 == 0
            && hidden % 256 == 0;
        let fused_q6k = use_q8k_gateup
            && use_q8k_down
            && nm > 0
            && std::env::var("INF_QWEN4_CPU_SHARE_FUSED")
                .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                .unwrap_or(true);
        let threads = {
            let mut cp = self.cpu_pool.borrow_mut();
            if cp.is_none() && nm > 0 {
                let t = std::env::var("INF_QWEN4_CPU_SHARE_THREADS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or_else(|| {
                        std::thread::available_parallelism()
                            .map(|n| n.get())
                            .unwrap_or(8)
                            // 6 workers best with the GPU/driver threads on
                            // this box (8 = 19.6, 6 = 19.9-20.2, 10+ slower).
                            .min(6)
                    })
                    .clamp(1, 16);
                *cp = Some(crate::cpu_share::CpuPool::new(t)?);
            }
            cp.as_ref().map(|p| p.threads()).unwrap_or(1)
        };
        let mut mact = vec![0f32; nm * ff];
        let mut mout = vec![0f32; nm * hidden];
        // Q8_K activation quantized once per layer for the gate/up stage.
        let xq = if (use_q8k_gateup || fused_q6k) && nm > 0 {
            Some(crate::cpu_share::Q8KAct::quantize(&x_host))
        } else {
            None
        };
        // Fused one-stage path (Q6_K gate/up/down, in-task barrier): one pool
        // submit+wait per layer instead of two. `q6k_fused_chunks` keeps an
        // expert's chunk tasks on distinct workers so the barrier cannot
        // deadlock.
        let chunks_fused = if fused_q6k {
            crate::cpu_share::q6k_fused_chunks(threads, nm)
        } else {
            0
        };
        let t_sub = t_moe.elapsed().as_secs_f64() * 1000.0;
        let barriers: Vec<std::sync::atomic::AtomicUsize> = if fused_q6k {
            (0..nm).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect()
        } else {
            Vec::new()
        };
        // ---- stage 1: launch CPU gate+up+SiLU for every missed expert
        let n1 = if nm > 0 {
            let gate_base = self.arena_ptrs[self.arena_idx[l][0]] as *const u8;
            let up_base = self.arena_ptrs[self.arena_idx[l][1]] as *const u8;
            if fused_q6k {
                let down_base = self.arena_ptrs[self.arena_idx[l][2]] as *const u8;
                let mut jobs = Vec::with_capacity(nm * chunks_fused);
                for (i, &k) in miss_ks.iter().enumerate() {
                    let ex = ids[k];
                    let gptr = unsafe { gate_base.add(ex * e.gate_b as usize) };
                    let uptr = unsafe { up_base.add(ex * e.up_b as usize) };
                    let dptr = unsafe { down_base.add(ex * e.down_b as usize) };
                    let act = unsafe { mact.as_mut_ptr().add(i * ff) };
                    let out = unsafe { mout.as_mut_ptr().add(i * hidden) };
                    let rg = ff.div_ceil(chunks_fused).max(1);
                    let rd = hidden.div_ceil(chunks_fused).max(1);
                    for c in 0..chunks_fused {
                        let g0 = (c * rg).min(ff);
                        let g1 = ((c + 1) * rg).min(ff);
                        let d0 = (c * rd).min(hidden);
                        let d1 = ((c + 1) * rd).min(hidden);
                        if g0 >= g1 && d0 >= d1 {
                            continue;
                        }
                        jobs.push(crate::cpu_share::CpuTask::ExpertQ6KQ8 {
                            gate: gptr,
                            up: uptr,
                            down: dptr,
                            h: hidden as u32,
                            ff: ff as u32,
                            xq: xq.as_ref().unwrap().as_ptr(),
                            act,
                            out,
                            gate_row_start: g0 as u32,
                            gate_row_end: g1 as u32,
                            down_row_start: d0 as u32,
                            down_row_end: d1 as u32,
                            barrier: &barriers[i] as *const std::sync::atomic::AtomicUsize,
                            chunks: chunks_fused as u32,
                        });
                    }
                }
                self.cpu_pool
                    .borrow_mut()
                    .as_mut()
                    .ok_or("cpu-share pool missing")?
                    .submit(jobs)
            } else {
            let chunks = if use_q8k_gateup {
                crate::cpu_share::Q6K_Q8K_CHUNKS
            } else {
                threads
            };
            let rows_per = ff.div_ceil(chunks).max(1);
            let mut jobs = Vec::with_capacity(nm * chunks);
            for (i, &k) in miss_ks.iter().enumerate() {
                let ex = ids[k];
                let gptr = unsafe { gate_base.add(ex * e.gate_b as usize) };
                let uptr = unsafe { up_base.add(ex * e.up_b as usize) };
                let act = unsafe { mact.as_mut_ptr().add(i * ff) };
                let mut r0 = 0usize;
                while r0 < ff {
                    let r1 = (r0 + rows_per).min(ff);
                    if let Some(xq) = &xq {
                        jobs.push(crate::cpu_share::CpuTask::GateUpQ6KQ8 {
                            gate: gptr,
                            up: uptr,
                            h: hidden as u32,
                            xq: xq.as_ptr(),
                            act,
                            row_start: r0 as u32,
                            row_end: r1 as u32,
                        });
                    } else {
                        jobs.push(crate::cpu_share::CpuTask::GateUp {
                            gate: gptr,
                            up: uptr,
                            gate_ty: e.gate_ty,
                            up_ty: e.up_ty,
                            h: hidden as u32,
                            x: x_host.as_ptr(),
                            act,
                            row_start: r0 as u32,
                            row_end: r1 as u32,
                        });
                    }
                    r0 = r1;
                }
            }
            self.cpu_pool
                .borrow_mut()
                .as_mut()
                .ok_or("cpu-share pool missing")?
                .submit(jobs)
            }
        } else {
            0
        };
        // ---- GPU side, overlapped with the CPU GateUp stage: promotions DMA,
        //      shared gate/up, hit gate/up, SiLU, shared down, hit down.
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
                    gc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.moe_cmd,
                    self.arena[self.arena_idx[l][1]].buffer,
                    self.cache.buf.buffer,
                    uc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.moe_cmd,
                    self.arena[self.arena_idx[l][2]].buffer,
                    self.cache.buf.buffer,
                    dc,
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
        self.moe_gate_dispatch(self.moe_cmd, WKind::Shared, sg, 16)?;
        self.moe_gate_dispatch(self.moe_cmd, WKind::Shared, su, 17)?;
        for &k in hit_ks {
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            let mat = MatRef {
                off: base as u32,
                ty: e.gate_ty,
                in_dim: hidden as u32,
                out_dim: (2 * ff) as u32,
            };
            self.moe_gate_dispatch(self.moe_cmd, WKind::Cache, &mat, k)?;
        }
        barrier(&self.vk, self.moe_cmd);
        self.kernels.silu_mul_multi.dispatch(
            &self.vk,
            self.moe_cmd,
            self.moe_silu_set,
            &push_u32s(&[ff as u32]),
            [(ff as u32).div_ceil(64), 9, 1],
        );
        barrier(&self.vk, self.moe_cmd);
        {
            let mut mat = *sd;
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
        for &k in hit_ks {
            let base = self.cache_base[l] + slots[k] as u64 * e.stride + e.ag + e.au;
            let mat = MatRef {
                off: base as u32,
                ty: e.down_ty,
                in_dim: ff as u32,
                out_dim: hidden as u32,
            };
            let set = self.batch_set(WKind::Cache, e.down_ty, k, k)?;
            if let Some(code) = iq_extra_ty_code(e.down_ty) {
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
        }
        barrier(&self.vk, self.moe_cmd);
        let t_part1 = t_moe.elapsed().as_secs_f64() * 1000.0;
        self.vk.end_cmd(self.moe_cmd);
        self.vk
            .submit_async(self.vk.compute.handle, self.moe_cmd, self.moe_fence);
        self.moe_pending.set(true);

        // ---- stage 2: waiting for GateUp, then launch CPU down for misses.
        let mut actqs: Vec<crate::cpu_share::Q8KAct> = Vec::new();
        let nm2 = if nm > 0 {
            self.cpu_pool
                .borrow_mut()
                .as_mut()
                .ok_or("cpu-share pool missing")?
                .wait(n1);
            if fused_q6k {
                0
            } else {
            let down_base = self.arena_ptrs[self.arena_idx[l][2]] as *const u8;
            if use_q8k_down {
                actqs = (0..nm)
                    .map(|i| crate::cpu_share::Q8KAct::quantize(&mact[i * ff..(i + 1) * ff]))
                    .collect();
            }
            let chunks = if use_q8k_down {
                crate::cpu_share::Q6K_Q8K_CHUNKS
            } else {
                threads
            };
            let rows_per = hidden.div_ceil(chunks).max(1);
            let mut jobs = Vec::with_capacity(nm * chunks);
            for (i, &k) in miss_ks.iter().enumerate() {
                let ex = ids[k];
                let dptr = unsafe { down_base.add(ex * e.down_b as usize) };
                let act = unsafe { mact.as_ptr().add(i * ff) };
                let out = unsafe { mout.as_mut_ptr().add(i * hidden) };
                let mut r0 = 0usize;
                while r0 < hidden {
                    let r1 = (r0 + rows_per).min(hidden);
                    if use_q8k_down {
                        jobs.push(crate::cpu_share::CpuTask::DownQ6KQ8 {
                            down: dptr,
                            ff: ff as u32,
                            actq: actqs[i].as_ptr(),
                            out,
                            row_start: r0 as u32,
                            row_end: r1 as u32,
                        });
                    } else {
                        jobs.push(crate::cpu_share::CpuTask::Down {
                            down: dptr,
                            down_ty: e.down_ty,
                            ff: ff as u32,
                            act,
                            out,
                            row_start: r0 as u32,
                            row_end: r1 as u32,
                        });
                    }
                    r0 = r1;
                }
            }
            self.cpu_pool
                .borrow_mut()
                .as_mut()
                .ok_or("cpu-share pool missing")?
                .submit(jobs)
            }
        } else {
            0
        };
        // GPU part 1 should be or become done while CPU down runs.
        if self.moe_pending.get() {
            self.vk.wait_fence(self.moe_fence);
            self.moe_pending.set(false);
        }
        if nm > 0 {
            self.cpu_pool
                .borrow_mut()
                .as_mut()
                .ok_or("cpu-share pool missing")?
                .wait(nm2);
            // Stage CPU down outputs into the host-visible buffer.
            unsafe {
                let p = self.vk.map_raw(&self.cpu_o_host) as *mut f32;
                std::ptr::copy_nonoverlapping(mout.as_ptr(), p, nm * hidden);
            }
            unsafe {
                self.vk.unmap(&self.cpu_o_host);
            }
        }
        let t_cpu = t_moe.elapsed().as_secs_f64() * 1000.0;
        let t_pool = t_moe.elapsed().as_secs_f64() * 1000.0;

        // ---- part 2: copy CPU outputs into the missed O slots, then reduce.
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        if nm > 0 {
            let mut copies = Vec::with_capacity(nm);
            for (i, &k) in miss_ks.iter().enumerate() {
                copies.push(vk::BufferCopy {
                    src_offset: (i * hidden * 4) as u64,
                    dst_offset: (k * O_SLOT * 4) as u64,
                    size: (hidden * 4) as u64,
                });
            }
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.cpu_o_host.buffer,
                    self.o_buf.buffer,
                    &copies,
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
        }
        let mut pc: Vec<u32> = Vec::with_capacity(11);
        pc.push(hidden as u32);
        pc.push(ids.len() as u32);
        pc.push((l * hidden) as u32);
        for k in 0..8 {
            pc.push(ws.get(k).copied().unwrap_or(0.0).to_bits());
        }
        self.kernels.moe_reduce_mix.dispatch(
            &self.vk,
            self.cmd,
            self.moe_reduce_set,
            &push_u32s(&pc),
            [(hidden as u32).div_ceil(256), 1, 1],
        );
        // `poll.finish` appends its completion marker and ends the command
        // buffer itself (do not end it here).
        self.poll.finish(&self.vk, self.cmd, self.fence);
        self.calls.set(
            self.calls
                .get()
                + (hit_ks.len() as u64) * 2
                + 3,
        );
        if trace {
            eprintln!(
                "[qwen4-cpu-share] l={l} hit={} miss={} promo={} thr={} fused={} chunks={} read={:.2} sub={:.2} rec={:.2} rest={:.2} total={:.2}ms",
                hit_ks.len(),
                nm,
                gc.len(),
                threads,
                fused_q6k as u8,
                chunks_fused,
                t_read,
                t_sub - t_read,
                t_part1 - t_sub,
                t_pool - t_part1,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    /// MoE FFN for one layer, all on device: merged expert-cache DMA copies ->
    /// 18 gate/up GEMVs reading X from `mhc_mix_dev` -> one 9-way
    /// `silu_mul_multi` -> 9 down GEMVs -> `moe_reduce_mix` (weighted sum +
    /// shared-expert sigmoid gate) into `moe_out_dev`. No host I/O; the shared
    /// gate vector lives in `shexp_gate_gpu`.
    /// Mark the start/end of host-path prompt prefill for cache admission:
    /// long prompts promote less eagerly (admit=12; p257 fast prefill 14.0 s
    /// vs 15.1 s at admit=4), short prompts and decode keep admit=4.
    pub fn begin_prefill(&self, prompt_tokens: usize) {
        // Longer prompts favour even less eager promotion: p617 admit 12 =
        // 40.4 s, 16 = 37.95 s, 24 = 37.8 s, 32 = 38.3 s; p257 stays best at
        // 12 (14.03 s at 12 vs 14.29 s at 16).
        let auto = if prompt_tokens >= 512 {
            16
        } else if prompt_tokens >= 128 {
            12
        } else {
            4
        };
        let a = std::env::var("INF_QWEN4_PREFILL_ADMIT")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .unwrap_or(auto)
            .max(1);
        self.prefill_admit.set(a);
        self.prefill_phase.set(true);
    }

    pub fn end_prefill(&self) {
        self.prefill_phase.set(false);
    }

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
        if self.moe_pending.get() {
            self.vk.wait_fence(self.moe_fence);
            self.moe_pending.set(false);
        }
        let e = &self.exp[l];
        // CPU-share hybrid for Q6_K/Q4_K routed experts (opt-in,
        // `INF_QWEN4_CPU_SHARE=1`): missed experts are computed by the
        // persistent AVX2 CPU pool from the host arena (no PCIe weight DMA);
        // the VRAM cache fills empty slots and promotes a hot expert after
        // admit=4 selections. On the host-decided Q6_K path this removes the
        // ~28 ms/token PCIe cache-fill bottleneck (17.4 -> 20-22.5 tok/s at
        // 37 slots; admit=4: 22.5 t/s at 128 gen, 25.7 t/s repeat serve).
        let cpu_share_on = ids.len() <= 8
            && crate::cpu_share::expert_supported(e.gate_ty, e.up_ty, e.down_ty)
            && std::env::var("INF_QWEN4_CPU_SHARE")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        let admit_env: u32 = std::env::var("INF_QWEN4_CPU_SHARE_ADMIT")
            .ok()
            .and_then(|v| v.parse().ok())
            // Promote an expert into the VRAM cache once it has been selected
            // this many times. fill-only (`admit=999`) looked best on 16-64
            // token runs, but on longer generations the hot set drifts: at
            // 128-gen 37 slots, admit=4 gives 22.5 t/s vs 18.5 (999), 64-gen
            // 21.8 vs 20.2, 32-gen 20.5 vs 19.8, 16-gen 20.0 vs 19.8; repeat
            // serve 25.7 vs 22.9 tok/s. Promotions cost ~0.4 ms/copy but pay
            // back once an expert is reused a handful of times.
            .unwrap_or(4)
            .max(1);
        let admit_thr: u32 = if self.prefill_phase.get() {
            self.prefill_admit.get().max(1)
        } else {
            admit_env
        };
        // ---- expert cache lookup (LRU slots/layer) + DMA promotions from the
        //      imported host arena into cache slots.
        let mut slots: Vec<usize> = Vec::with_capacity(ids.len());
        let mut gc: Vec<vk::BufferCopy> = Vec::new();
        let mut uc: Vec<vk::BufferCopy> = Vec::new();
        let mut dc: Vec<vk::BufferCopy> = Vec::new();
        let mut hit_ks: Vec<usize> = Vec::new();
        let mut miss_ks: Vec<usize> = Vec::new();
        let clock = self.cache_clock.get() + 1;
        self.cache_clock.set(clock);
        {
            let mut cids = self.cache_ids.borrow_mut();
            let mut ctick = self.cache_tick.borrow_mut();
            for (k, &ex) in ids.iter().enumerate() {
                let ce = ex as u32;
                if let Some(s) = cids[l].iter().position(|&v| v == ce) {
                    ctick[l][s] = clock;
                    slots.push(s);
                    if cpu_share_on {
                        hit_ks.push(k);
                    }
                    continue;
                }
                let promote = if cpu_share_on {
                    if cids[l].iter().any(|&v| v == u32::MAX) {
                        // Cache still warming: take a free slot immediately.
                        true
                    } else {
                        let mut seen = self.cache_seen.borrow_mut();
                        let c = &mut seen[l][ex];
                        *c = c.saturating_add(1);
                        *c >= admit_thr
                    }
                } else {
                    true
                };
                if promote {
                    let s = cids[l]
                        .iter()
                        .position(|&v| v == u32::MAX)
                        .unwrap_or_else(|| {
                            (0..self.cache_slots)
                                .min_by_key(|&s| ctick[l][s])
                                .unwrap_or(0)
                        });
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
                    slots.push(s);
                    if cpu_share_on {
                        miss_ks.push(k);
                    }
                } else {
                    slots.push(0);
                    miss_ks.push(k);
                }
            }
        }
        let [sg, su, sd] = self.shared_mats[l];
        if cpu_share_on && !miss_ks.is_empty() {
            return self.moe_cpu_share(
                l, ids, ws, hidden, ff, e, &sg, &su, &sd, &hit_ks, &miss_ks, &slots, &gc, &uc,
                &dc, t_moe,
            );
        }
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

#[cfg(test)]
mod dev_moe_bench {
    use super::*;
    use std::time::Instant;

    #[test]
    fn q6_k_head_row_roundtrip() {
        let mut x = vec![0f32; 512];
        let mut s = 0x1234_5678u64;
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = ((s >> 33) as f32 / (1u64 << 31) as f32 - 0.5) * 3.0;
        }
        let mut q = Vec::new();
        quantize_q6_k_row(&x, &mut q);
        assert_eq!(q.len(), 2 * 210);
        let mut y = vec![0f32; 512];
        dequantize_row(GgmlType::Q6_K, &q, &mut y).unwrap();
        let mut max_abs = 0f32;
        let mut max_err = 0f32;
        for i in 0..x.len() {
            max_abs = max_abs.max(x[i].abs());
            max_err = max_err.max((x[i] - y[i]).abs());
        }
        eprintln!("[q6-head] roundtrip max_err={max_err:e} max_abs={max_abs:e}");
        eprintln!(
            "[q6-head] x0..4={:?} y0..4={:?} qbytes={:?}",
            &x[..4],
            &y[..4],
            &q[..8]
        );
        assert!(max_err < 0.12 * max_abs, "Q6_K quantizer error too large: {max_err}");
    }

    fn topk_cpu(logits: &[f32], k: usize, dld: usize) -> (Vec<usize>, Vec<f32>) {
        let mut order: Vec<usize> = (0..logits.len()).collect();
        order.sort_by(|&a, &b| {
            logits[b]
                .partial_cmp(&logits[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let ids: Vec<usize> = order.into_iter().take(k).collect();
        let mx = ids.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = ids.iter().map(|&i| (logits[i] - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        let mut ws: Vec<f32> = exps.into_iter().map(|e| e / sum).collect();
        let d = dld.min(ids.len());
        let mut ids = ids;
        if dld < k {
            ids.truncate(d);
            ws.truncate(d);
            let s: f32 = ws.iter().sum();
            if s > 0.0 {
                for w in &mut ws {
                    *w /= s;
                }
            }
        }
        (ids, ws)
    }

    /// Select kernel vs CPU topk/LRU model (ids, ws accuracy, cache state, DLD)
    /// and device-side cache-copy bandwidth from an imported host arena.
    #[test]
    #[ignore]
    fn qwen4_select_copy_bench() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();

        // ---- select: 20 token-steps on a fresh cache vs CPU LRU model ----
        let ne = 256usize;
        let nslots = 90usize;
        let router = alloc_f32(&vk, ne as u64, true).expect("router");
        let meta = alloc_f32(&vk, 64, true).expect("meta");
        let cids = alloc_f32(&vk, nslots as u64, true).expect("cids");
        let ctick = alloc_f32(&vk, nslots as u64, true).expect("ctick");
        unsafe {
            let p = vk.map_raw(&cids) as *mut u32;
            for i in 0..nslots {
                *p.add(i) = u32::MAX;
            }
            vk.unmap(&cids);
            let p = vk.map_raw(&ctick) as *mut u32;
            for i in 0..nslots {
                *p.add(i) = 0;
            }
            vk.unmap(&ctick);
        }
        let sel = mk_set(
            &vk,
            &kernels.moe_select,
            &[(&router, 0), (&meta, 0), (&cids, 0), (&ctick, 0)],
        );
        let mut m_ids = vec![u32::MAX; nslots];
        let mut m_tick = vec![0u32; nslots];
        let cache_base = 0u32;
        let stride = 1351680u32;
        let ag = 450560u32;
        let au = 450560u32;
        let mut worst_ws = 0f32;
        let mut all_ids_eq = true;
        let mut all_cache_eq = true;
        let mut exp_bits_eq = true;
        for step in 0..20u32 {
            // deterministic pseudo-random router logits with ties occasionally
            let mut logits = vec![0f32; ne];
            for i in 0..ne {
                let h = (i as u32).wrapping_mul(2654435761).wrapping_add(step.wrapping_mul(40503));
                let h = h ^ (h >> 13);
                logits[i] = ((h & 0xFFFF) as f32) * 1.5e-5 - 0.5;
                if i % 37 == 0 && step % 3 == 0 {
                    logits[i] = logits[i / 2.max(1)] + 0.001; // near-ties
                }
            }
            unsafe {
                let p = vk.map_raw(&router) as *mut f32;
                for i in 0..ne {
                    *p.add(i) = logits[i];
                }
                vk.unmap(&router);
            }
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernels.moe_select.dispatch(
                &vk,
                cmd,
                sel,
                &push_u32s(&[
                    0,
                    0,
                    nslots as u32,
                    ne as u32,
                    cache_base,
                    stride,
                    ag,
                    au,
                    step + 1,
                    8,
                ]),
                [1, 1, 1],
            );
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
            // GPU meta / cache
            let mv = unsafe {
                let p = vk.map_raw(&meta) as *const u32;
                let v: Vec<u32> = (0..64).map(|i| *p.add(i)).collect();
                vk.unmap(&meta);
                v
            };
            let g_ids: Vec<u32> = mv[16..24].to_vec();
            let g_ws: Vec<f32> = mv[34..42].iter().map(|&b| f32::from_bits(b)).collect();
            let g_cids = unsafe {
                let p = vk.map_raw(&cids) as *const u32;
                let v: Vec<u32> = (0..nslots).map(|i| *p.add(i)).collect();
                vk.unmap(&cids);
                v
            };
            let g_tick = unsafe {
                let p = vk.map_raw(&ctick) as *const u32;
                let v: Vec<u32> = (0..nslots).map(|i| *p.add(i)).collect();
                vk.unmap(&ctick);
                v
            };
            // CPU model
            let (c_ids, c_ws) = topk_cpu(&logits, 8, 8);
            if g_ids != c_ids.iter().map(|&x| x as u32).collect::<Vec<u32>>() {
                all_ids_eq = false;
                println!("step {step}: ids differ gpu={g_ids:?} cpu={c_ids:?}");
            }
            for k in 0..8 {
                let d = (g_ws[k] - c_ws[k]).abs();
                worst_ws = worst_ws.max(d);
                if g_ws[k].to_bits() != c_ws[k].to_bits() {
                    exp_bits_eq = false;
                }
            }
            let mut miss = 0u32;
            for k in 0..8 {
                let id = c_ids[k] as u32;
                match m_ids.iter().position(|&v| v == id) {
                    Some(s) => {
                        m_tick[s] = step + 1;
                        if mv[k] != cache_base + (s as u32) * stride {
                            all_cache_eq = false;
                        }
                    }
                    None => {
                        let s = (0..nslots).min_by_key(|&s| m_tick[s]).unwrap();
                        m_ids[s] = id;
                        m_tick[s] = step + 1;
                        miss |= 1 << k;
                        if mv[k] != cache_base + (s as u32) * stride
                            || mv[8 + k] != cache_base + (s as u32) * stride + ag + au
                        {
                            all_cache_eq = false;
                        }
                    }
                }
            }
            if mv[24] != miss || mv[25] != 8 || g_cids != m_ids || g_tick != m_tick {
                all_cache_eq = false;
                println!("step {step}: cache/miss mismatch miss gpu={} cpu={miss} meta25={}", mv[24], mv[25]);
            }
        }
        println!(
            "select 20 steps: ids_eq={all_ids_eq} cache_eq={all_cache_eq} ws_bits_eq={exp_bits_eq} max_ws_diff={worst_ws:e}"
        );
        // DLD=6 accuracy check on a fresh instance
        {
            let (c_ids, c_ws) = topk_cpu(&{
                let mut logits = vec![0f32; ne];
                for i in 0..ne {
                    let h = (i as u32).wrapping_mul(2654435761);
                    logits[i] = ((h & 0xFFFF) as f32) * 1.5e-5 - 0.5;
                }
                logits
            }, 8, 6);
            let mut logits = vec![0f32; ne];
            for i in 0..ne {
                let h = (i as u32).wrapping_mul(2654435761);
                logits[i] = ((h & 0xFFFF) as f32) * 1.5e-5 - 0.5;
            }
            unsafe {
                let p = vk.map_raw(&router) as *mut f32;
                for i in 0..ne {
                    *p.add(i) = logits[i];
                }
                vk.unmap(&router);
            }
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernels.moe_select.dispatch(
                &vk,
                cmd,
                sel,
                &push_u32s(&[0, 0, nslots as u32, ne as u32, 0, stride, ag, au, 99, 6]),
                [1, 1, 1],
            );
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
            let mv = unsafe {
                let p = vk.map_raw(&meta) as *const u32;
                let v: Vec<u32> = (0..64).map(|i| *p.add(i)).collect();
                vk.unmap(&meta);
                v
            };
            let n_used = mv[25];
            let g_ws: Vec<f32> = mv[34..42].iter().map(|&b| f32::from_bits(b)).collect();
            let mut maxd = 0f32;
            for k in 0..6 {
                maxd = maxd.max((g_ws[k] - c_ws[k]).abs());
            }
            println!(
                "DLD6: n_used={n_used} ids_eq={} ws_tail0={} max_ws_diff={maxd:e}",
                n_used == 6 && mv[16..22].iter().map(|&x| x as usize).eq(c_ids.iter().copied()),
                g_ws[6] == 0.0 && g_ws[7] == 0.0
            );
        }

        // ---- copy bandwidth: 1 miss vs 8 misses, arena imported host RAM ----
        let gate_b = 450560usize;
        let up_b = 450560usize;
        let down_b = 450560usize;
        let nexp = 8usize;
        let cstride = 1351680usize;
        let alloc_host = |bytes: usize| -> Buffer {
            let n = (bytes + 4095) & !4095;
            let p = unsafe {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    n,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            assert!(!p.is_null());
            unsafe {
                std::ptr::write_bytes(p as *mut u8, 0x5a, n);
            }
            vk.import_host_buffer(
                p,
                n as u64,
                vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .expect("import arena")
        };
        let ag_buf = alloc_host(nexp * gate_b);
        let au_buf = alloc_host(nexp * up_b);
        let ad_buf = alloc_host(nexp * down_b);
        let cache = alloc_bytes(&vk, (nexp * cstride) as u64).expect("cache");
        let copymeta = alloc_f32(&vk, 64, true).expect("copymeta");
        let cset = mk_set(
            &vk,
            &kernels.moe_cache_copy,
            &[(&ag_buf, 0), (&au_buf, 0), (&ad_buf, 0), (&cache, 0), (&copymeta, 0)],
        );
        let gx = gate_b.max(up_b).max(down_b).div_ceil(4096) as u32;
        let run_copy = |nmiss: u32, reps: usize| -> f64 {
            unsafe {
                let p = vk.map_raw(&copymeta) as *mut u32;
                for i in 0..64 {
                    *p.add(i) = 0;
                }
                *p.add(25) = 8;
                *p.add(24) = if nmiss == 8 { 0xFF } else { 1 };
                for k in 0..8 {
                    *p.add(16 + k) = k as u32;
                    *p.add(k) = (k * cstride) as u32;
                    *p.add(8 + k) = (k * cstride + gate_b + up_b) as u32;
                }
                vk.unmap(&copymeta);
            }
            let iters = 20usize;
            let t = Instant::now();
            for _ in 0..iters {
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                for _ in 0..reps {
                    kernels.moe_cache_copy.dispatch(
                        &vk,
                        cmd,
                        cset,
                        &push_u32s(&[
                            0,
                            gate_b as u32,
                            up_b as u32,
                            down_b as u32,
                            gate_b as u32,
                        ]),
                        [gx, 1, 24],
                    );
                }
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
            }
            let secs = t.elapsed().as_secs_f64() / (iters * reps) as f64;
            let bytes = nmiss as f64 * (gate_b + up_b + down_b) as f64;
            secs
        };
        for (nmiss, reps) in [(1u32, 20usize), (8, 4)] {
            let per = run_copy(nmiss, reps);
            let bytes = nmiss as f64 * (gate_b + up_b + down_b) as f64;
            println!(
                "copy {nmiss} miss ({} MB): {:.3} ms, {:.2} GB/s",
                bytes / 1048576.0,
                per * 1000.0,
                bytes / per / 1e9
            );
        }
    }
}

#[cfg(test)]
mod qsa_gpu_bench {
    use super::*;
    use crate::qwen4exp::{QsaAttnShape, QsaKeyPool, qsa_attention_pre};

    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*state >> 33) as u32) as f32 / (u32::MAX as f32)) * 1.0 - 0.5
    }

    /// Host model of the kernel's q8_0 row layout: symmetric per-32 blocks,
    /// f32 scale, 32 signed int8 (LE bytes). Returns the dequantized row and
    /// the 72 u32 words for one 256-dim KV head row.
    fn q8_row(vals: &[f32]) -> (Vec<f32>, Vec<u32>) {
        assert_eq!(vals.len(), 256);
        let mut deq = vec![0f32; 256];
        let mut words = Vec::with_capacity(72);
        for blk in 0..8 {
            let src = &vals[blk * 32..blk * 32 + 32];
            let amax = src.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let scale = amax / 127.0;
            let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
            words.push(scale.to_bits());
            for w in 0..8 {
                let mut word = 0u32;
                for k in 0..4 {
                    let q = (src[w * 4 + k] * inv).round().clamp(-127.0, 127.0) as i32;
                    deq[blk * 32 + w * 4 + k] = q as f32 * scale;
                    word |= ((q as u32) & 0xFF) << (8 * k);
                }
                words.push(word);
            }
        }
        (deq, words)
    }

    /// Validate qsa_prep/qsa_select/qsa_attend against the CPU reference
    /// (dense short history + sparse 2100-cell history) and time a token.
    #[test]
    #[ignore]
    fn qsa_gpu_bench() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool_cmd = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool_cmd, 1)[0];
        let fence = vk.create_fence();

        const NH: usize = 16;
        const NKV: usize = 2;
        const HD: usize = 256;
        const IH: usize = 4;
        const ID: usize = 128;
        const KPOOL: usize = 4;
        const NROT: usize = 64;
        const HALF: usize = 32;
        const O_SLOT: usize = 12288;
        const KV: usize = NKV * HD;
        let sparse_pos: usize = std::env::var("INF_QSA_TEST_POS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2100);
        let ctx: usize = (sparse_pos + KPOOL) / KPOOL * KPOOL;
        let maxpools: usize = ctx / KPOOL;
        let theta = 1000000.0f32;
        let eps = 1e-6f32;
        let sh = QsaAttnShape {
            hidden: 2048,
            n_head: NH,
            n_kv: NKV,
            hd: HD,
            idx_h: IH,
            idx_dim: ID,
            kpool: KPOOL,
            top_k: 2048,
            n_rot: NROT,
            theta,
            eps,
        };
        let mut st = 0x1234_5678_9abc_def0u64;
        let q_norm: Vec<f32> = (0..HD).map(|_| 0.5 + lcg(&mut st)).collect();
        let k_norm: Vec<f32> = (0..HD).map(|_| 0.5 + lcg(&mut st)).collect();
        let idx_q_norm: Vec<f32> = (0..ID).map(|_| 0.5 + lcg(&mut st)).collect();
        let idx_k_norm: Vec<f32> = (0..ID).map(|_| 0.5 + lcg(&mut st)).collect();
        let mut norms_v = vec![0f32; 768];
        norms_v[0..HD].copy_from_slice(&q_norm);
        norms_v[HD..2 * HD].copy_from_slice(&k_norm);
        norms_v[512..512 + ID].copy_from_slice(&idx_q_norm);
        norms_v[640..640 + ID].copy_from_slice(&idx_k_norm);
        let ropeinv_v: Vec<f32> = (0..HALF)
            .map(|j| theta.powf(-2.0 * j as f32 / NROT as f32))
            .collect();

        // Host-visible buffers (test only; production uses device-local).
        let o = alloc_f32(&vk, (N_OSLOT * O_SLOT) as u64, true).unwrap();
        // q8_0: QSA_KVW u32 words per cell (alloc_f32(n) = n f32 = n words).
        let khist = alloc_f32(&vk, (ctx * QSA_KVW) as u64, true).unwrap();
        let vhist = alloc_f32(&vk, (ctx * QSA_KVW) as u64, true).unwrap();
        let poolb = alloc_f32(&vk, (maxpools * ID + KPOOL * ID) as u64, true).unwrap();
        let tmp = alloc_f32(&vk, 8704, true).unwrap();
        let norms = alloc_f32(&vk, 768, true).unwrap();
        let ropeinv = alloc_f32(&vk, 32, true).unwrap();
        let sel = alloc_f32(&vk, 2060, true).unwrap();
        let attn = alloc_f32(&vk, (NH * HD) as u64, true).unwrap();
        unsafe {
            let p = vk.map_raw(&norms) as *mut f32;
            for i in 0..768 {
                *p.add(i) = norms_v[i];
            }
            vk.unmap(&norms);
            let p = vk.map_raw(&ropeinv) as *mut f32;
            for i in 0..HALF {
                *p.add(i) = ropeinv_v[i];
            }
            vk.unmap(&ropeinv);
        }
        let prep_set = mk_set(
            &vk,
            &kernels.qsa_prep,
            &[
                (&o, 0),
                (&khist, 0),
                (&vhist, 0),
                (&poolb, 0),
                (&tmp, 0),
                (&norms, 0),
                (&ropeinv, 0),
            ],
        );
        let select_set = mk_set(
            &vk,
            &kernels.qsa_select,
            &[(&tmp, 0), (&poolb, 0), (&sel, 0)],
        );
        // Radix selection path (production default for sparse n_pool >= 512):
        // score all pools into `keys`, then radix top-k into `sel`.
        let keys = alloc_f32(&vk, maxpools as u64, true).unwrap();
        let score_set = mk_set(
            &vk,
            &kernels.qsa_select_score,
            &[(&tmp, 0), (&poolb, 0), (&keys, 0)],
        );
        let topk_set = mk_set(&vk, &kernels.qsa_select_topk, &[(&keys, 0), (&sel, 0)]);
        let attend_set = mk_set(
            &vk,
            &kernels.qsa_attend,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&attn, 0)],
        );
        let gqa_set = mk_set(
            &vk,
            &kernels.qsa_attend_gqa,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&attn, 0)],
        );
        let part = alloc_f32(&vk, (NH * QSA_MAX_SPLITS * QSA_PART_STRIDE) as u64, true).unwrap();
        let split_set = mk_set(
            &vk,
            &kernels.qsa_attend_split,
            &[
                (&tmp, 0),
                (&khist, 0),
                (&vhist, 0),
                (&sel, 0),
                (&part, 0),
            ],
        );
        let merge_set = mk_set(
            &vk,
            &kernels.qsa_attend_merge,
            &[(&tmp, 0), (&part, 0), (&attn, 0)],
        );
        let scale_bits = (1.0f32 / (ID as f32).sqrt()).to_bits();
        let theta_bits = theta.to_bits();
        let eps_bits = eps.to_bits();

        // Build projections for one token.
        let mut proj = |st: &mut u64, o: &Buffer, vk: &Vulkan| -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
            let iq: Vec<f32> = (0..IH * ID).map(|_| lcg(st)).collect();
            let rawkey: Vec<f32> = (0..ID).map(|_| lcg(st)).collect();
            let qg: Vec<f32> = (0..NH * 2 * HD).map(|_| lcg(st)).collect();
            let kraw: Vec<f32> = (0..KV).map(|_| lcg(st)).collect();
            let vraw: Vec<f32> = (0..KV).map(|_| lcg(st)).collect();
            unsafe {
                let p = vk.map_raw(o) as *mut f32;
                for i in 0..IQ_LEN { *p.add(i) = iq[i]; }
                for i in 0..ID { *p.add(O_SLOT + i) = rawkey[i]; }
                for i in 0..NH * 2 * HD { *p.add(2 * O_SLOT + i) = qg[i]; }
                for i in 0..KV { *p.add(3 * O_SLOT + i) = kraw[i]; }
                for i in 0..KV { *p.add(4 * O_SLOT + i) = vraw[i]; }
                vk.unmap(o);
            }
            (iq, rawkey, qg, kraw, vraw)
        };
        const IQ_LEN: usize = IH * ID;

        let run_gpu = |pos: usize, gqa: bool, p: &Vulkan, st: &mut u64| -> Vec<f32> {
            let _ = st;
            let n_cells = pos + 1;
            let n_pool = n_cells / KPOOL;
            let dense = n_cells <= 2048 + KPOOL - 1;
            let n_sel = if dense { n_cells } else { 2048 + KPOOL - 1 };
            p.reset_cmd(cmd);
            p.begin_cmd(cmd);
            kernels.qsa_prep.dispatch(
                p,
                cmd,
                prep_set,
                &push_u32s(&[0, 0, pos as u32, ctx as u32, 0, theta_bits, eps_bits, 1]),
                [1, 1, 1],
            );
            barrier(p, cmd);
            if !dense && n_pool >= 512 {
                kernels.qsa_select_score.dispatch(
                    p,
                    cmd,
                    score_set,
                    &push_u32s(&[n_pool as u32, 0, scale_bits, 0]),
                    [((n_pool + 255) / 256) as u32, 1, 1],
                );
                barrier(p, cmd);
                kernels.qsa_select_topk.dispatch(
                    p,
                    cmd,
                    topk_set,
                    &push_u32s(&[n_cells as u32, n_pool as u32, n_sel as u32, 0]),
                    [1, 1, 1],
                );
            } else {
                kernels.qsa_select.dispatch(
                    p,
                    cmd,
                    select_set,
                    &push_u32s(&[n_cells as u32, n_pool as u32, n_sel as u32, (0) as u32, scale_bits]),
                    [1, 1, 1],
                );
            }
            barrier(p, cmd);
            let push = push_u32s(&[0, ctx as u32, n_cells as u32, n_sel as u32]);
            if gqa {
                kernels.qsa_attend_gqa.dispatch(p, cmd, gqa_set, &push, [NKV as u32, 1, 1]);
            } else {
                kernels.qsa_attend.dispatch(p, cmd, attend_set, &push, [NH as u32, 1, 1]);
            }
            p.end_cmd(cmd);
            p.submit_wait(p.compute.handle, cmd, fence);
            let mut v = vec![0f32; NH * HD];
            unsafe {
                let q = p.map_raw(&attn) as *const f32;
                std::ptr::copy_nonoverlapping(q, v.as_mut_ptr(), NH * HD);
                p.unmap(&attn);
            }
            v
        };

        // ---- dense: 8 tokens incrementally ----
        let mut cpu_k: Vec<f32> = Vec::new();
        let mut cpu_v: Vec<f32> = Vec::new();
        let mut cpu_pool = QsaKeyPool::new(ID, KPOOL, NROT, theta, eps, idx_k_norm.clone());
        let mut worst = 0f32;
        let mut worst_gqa = 0f32;
        for pos in 0..8usize {
            let (iq, rawkey, qg, kraw, vraw) = proj(&mut st, &o, &vk);
            let (c_attn, _sel, _mask, knew, vnew) = qsa_attention_pre(
                &iq, &rawkey, &qg, &kraw, &vraw, pos, &cpu_k, &cpu_v, &mut cpu_pool,
                &q_norm, &k_norm, &idx_q_norm, &idx_k_norm, &sh,
            );
            cpu_k.extend_from_slice(&knew);
            cpu_v.extend_from_slice(&vnew);
            let g = run_gpu(pos, false, &vk, &mut st);
            let gg = run_gpu(pos, true, &vk, &mut st);
            let mut d = 0f32;
            let mut dg = 0f32;
            for i in 0..NH * HD {
                d = d.max((g[i] - c_attn[i]).abs());
                dg = dg.max((gg[i] - c_attn[i]).abs());
            }
            worst = worst.max(d);
            worst_gqa = worst_gqa.max(dg);
            println!("dense pos={pos} maxdiff={d:e} gqa={dg:e}");
        }
        println!("dense worst={worst:e} gqa_worst={worst_gqa:e}");
        assert!(worst < 5e-3 && worst_gqa < 5e-3);

        // ---- sparse: sparse_pos-cell synthetic history ----
        let mut st2 = 0xdead_beef_1234_5678u64;
        let mut hist_k = vec![0f32; sparse_pos * KV];
        let mut hist_v = vec![0f32; sparse_pos * KV];
        for i in 0..hist_k.len() {
            hist_k[i] = lcg(&mut st2);
            hist_v[i] = lcg(&mut st2);
        }
        // Validate against the reference over the same q8_0-rounded history the
        // GPU stores (the new cell at pos sparse_pos is still compared f32 vs q8).
        let mut kwords: Vec<u32> = Vec::with_capacity(sparse_pos * QSA_KVW);
        let mut vwords: Vec<u32> = Vec::with_capacity(sparse_pos * QSA_KVW);
        for c in 0..sparse_pos {
            for h in 0..NKV {
                let off = c * KV + h * HD;
                let (dk, wk) = q8_row(&hist_k[off..off + HD]);
                hist_k[off..off + HD].copy_from_slice(&dk);
                kwords.extend_from_slice(&wk);
                let (dv, wv) = q8_row(&hist_v[off..off + HD]);
                hist_v[off..off + HD].copy_from_slice(&dv);
                vwords.extend_from_slice(&wv);
            }
        }
        let mut pool2 = QsaKeyPool::new(ID, KPOOL, NROT, theta, eps, idx_k_norm.clone());
        for c in 0..sparse_pos {
            let rk: Vec<f32> = (0..ID).map(|_| lcg(&mut st2)).collect();
            pool2.push_key(&rk);
        }
        assert_eq!(pool2.n_cells, sparse_pos);
        assert_eq!(pool2.n_pool(), sparse_pos / KPOOL);
        unsafe {
            let p = vk.map_raw(&khist) as *mut u32;
            for i in 0..kwords.len() { *p.add(i) = kwords[i]; }
            vk.unmap(&khist);
            let p = vk.map_raw(&vhist) as *mut u32;
            for i in 0..vwords.len() { *p.add(i) = vwords[i]; }
            vk.unmap(&vhist);
            let p = vk.map_raw(&poolb) as *mut f32;
            // raw ring: cells 2096..2099 at slots 0..3
            for c in sparse_pos - 4..sparse_pos {
                for d in 0..ID {
                    *p.add(maxpools * ID + (c % KPOOL) * ID + d) = pool2.raw[c * ID + d];
                }
            }
            // pooled blocks at offset 0
            for i in 0..pool2.pooled.len() {
                *p.add(i) = pool2.pooled[i];
            }
            vk.unmap(&poolb);
        }
        let (iq, rawkey, qg, kraw, vraw) = proj(&mut st, &o, &vk);
        let (c_attn, c_sel, _mask, _knew, _vnew) = qsa_attention_pre(
            &iq, &rawkey, &qg, &kraw, &vraw, sparse_pos, &hist_k, &hist_v, &mut pool2,
            &q_norm, &k_norm, &idx_q_norm, &idx_k_norm, &sh,
        );
        let g = run_gpu(sparse_pos, false, &vk, &mut st);
        let gg = run_gpu(sparse_pos, true, &vk, &mut st);
        let mut d = 0f32;
        let mut dg = 0f32;
        for i in 0..NH * HD {
            d = d.max((g[i] - c_attn[i]).abs());
            dg = dg.max((gg[i] - c_attn[i]).abs());
        }
        let gsel: Vec<u32> = unsafe {
            let p = vk.map_raw(&sel) as *const u32;
            let v: Vec<u32> = (0..2051).map(|i| *p.add(i)).collect();
            vk.unmap(&sel);
            v
        };
        let sel_eq = gsel.len() == c_sel.len() && gsel.iter().zip(c_sel.iter()).all(|(a, b)| a == b);
        let mut gs_sorted = gsel.clone();
        gs_sorted.sort_unstable();
        let mut cs_sorted = c_sel.clone();
        cs_sorted.sort_unstable();
        let set_diff = gs_sorted
            .iter()
            .zip(cs_sorted.iter())
            .filter(|(a, b)| a != b)
            .count();
        println!(
            "sparse pos=sparse_pos maxdiff={d:e} gqa={dg:e} n_sel_cpu={} sel_eq={sel_eq} set_diff={set_diff}",
            c_sel.len()
        );
        println!(
            "gsel_max={:?} gsel_hi={} csel_max={:?} csel_hi={}",
            gsel.iter().max(),
            gsel.iter().filter(|&&c| c >= 32768).count(),
            c_sel.iter().max(),
            c_sel.iter().filter(|&&c| c >= 32768).count()
        );
        {
            let qrows = crate::qwen4exp::qsa_query_rows(
                &iq,
                &idx_q_norm,
                IH,
                ID,
                sh.n_rot.min(ID),
                theta,
                eps,
                sparse_pos,
            );
            let cpu_scores =
                crate::qwen4exp::qsa_indexer_scores(&qrows, &pool2.pooled, IH, ID, None);
            let kv: Vec<u32> = unsafe {
                let p = vk.map_raw(&keys) as *const u32;
                let v: Vec<u32> = (0..cpu_scores.len()).map(|i| *p.add(i)).collect();
                vk.unmap(&keys);
                v
            };
            let mut md = 0f32;
            for (p, &k) in kv.iter().enumerate() {
                let bits = if k & 0x8000_0000 != 0 { k & 0x7fff_ffff } else { !k };
                let sc = f32::from_bits(bits);
                md = md.max((sc - cpu_scores[p]).abs());
            }
            println!("keys_vs_cpu maxdiff={md:e} n_pool={}", cpu_scores.len());
            assert!(
                md < 5e-3,
                "QSA indexer keys differ from CPU scores: {md:e} (f32 accumulation expected <= ~2e-4)"
            );
        }
        if !sel_eq {
            let mut first = None;
            for i in 0..gsel.len() {
                if gsel[i] != c_sel[i] {
                    first = Some(i);
                    break;
                }
            }
            if let Some(fi) = first {
                println!(
                    "first sel diff at {fi}: gpu={:?} cpu={:?}",
                    &gsel[fi.saturating_sub(2)..(fi + 4).min(gsel.len())],
                    &c_sel[fi.saturating_sub(2)..(fi + 4).min(c_sel.len())]
                );
            }
            let mut gs = gsel.clone();
            let mut cs = c_sel.clone();
            gs.sort_unstable();
            cs.sort_unstable();
            println!("sel sets equal={}", gs == cs);
        }
        assert!(d < 2e-3, "QSA attention diff too large: {d}");
        assert!(dg < 2e-3, "QSA GQA attention diff too large: {dg}");

        // ---- cross-check the two attention kernels on a long dense list ----
        for nd in [100usize, 300, 600] {
            unsafe {
                let p = vk.map_raw(&sel) as *mut u32;
                for i in 0..nd {
                    *p.add(i) = i as u32;
                }
                vk.unmap(&sel);
            }
            let run_att = |gqa: bool| -> Vec<f32> {
                let push = push_u32s(&[0, ctx as u32, nd as u32, nd as u32]);
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                if gqa {
                    kernels
                        .qsa_attend_gqa
                        .dispatch(&vk, cmd, gqa_set, &push, [NKV as u32, 1, 1]);
                } else {
                    kernels
                        .qsa_attend
                        .dispatch(&vk, cmd, attend_set, &push, [NH as u32, 1, 1]);
                }
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
                let mut v = vec![0f32; NH * HD];
                unsafe {
                    let q = vk.map_raw(&attn) as *const f32;
                    std::ptr::copy_nonoverlapping(q, v.as_mut_ptr(), NH * HD);
                    vk.unmap(&attn);
                }
                v
            };
            let a = run_att(false);
            let b = run_att(true);
            let mut dd = 0f32;
            for i in 0..NH * HD {
                dd = dd.max((a[i] - b[i]).abs());
            }
            println!("dense kernels n={nd}: maxdiff={dd:e}");
        }

        // ---- timing: dense token with 50 cells (repeated) ----
        // Reuse current state; write 50 cells of history.
        unsafe {
            let mut kw: Vec<u32> = Vec::with_capacity(50 * QSA_KVW);
            let mut vw: Vec<u32> = Vec::with_capacity(50 * QSA_KVW);
            for c in 0..50usize {
                for h in 0..NKV {
                    let rowk: Vec<f32> = (0..HD)
                        .map(|i| 0.01 * (((h * HD + i + c) % 7) as f32))
                        .collect();
                    let rowv: Vec<f32> = (0..HD)
                        .map(|i| 0.01 * (((h * HD + i + c) % 5) as f32))
                        .collect();
                    kw.extend_from_slice(&q8_row(&rowk).1);
                    vw.extend_from_slice(&q8_row(&rowv).1);
                }
            }
            let p = vk.map_raw(&khist) as *mut u32;
            for i in 0..kw.len() { *p.add(i) = kw[i]; }
            vk.unmap(&khist);
            let p = vk.map_raw(&vhist) as *mut u32;
            for i in 0..vw.len() { *p.add(i) = vw[i]; }
            vk.unmap(&vhist);
        }
        let run_dense = |pos: usize, gqa: bool| {
            let n_cells = pos + 1;
            let n_pool = n_cells / KPOOL;
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernels.qsa_prep.dispatch(&vk, cmd, prep_set, &push_u32s(&[0, 0, pos as u32, ctx as u32, 0, theta_bits, eps_bits, 1]), [1, 1, 1]);
            barrier(&vk, cmd);
            kernels.qsa_select.dispatch(&vk, cmd, select_set, &push_u32s(&[n_cells as u32, n_pool as u32, n_cells as u32, 0, scale_bits]), [1, 1, 1]);
            barrier(&vk, cmd);
            let push = push_u32s(&[0, ctx as u32, n_cells as u32, n_cells as u32]);
            if gqa {
                kernels.qsa_attend_gqa.dispatch(&vk, cmd, gqa_set, &push, [NKV as u32, 1, 1]);
            } else {
                kernels.qsa_attend.dispatch(&vk, cmd, attend_set, &push, [NH as u32, 1, 1]);
            }
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        };
        let run_split = |pos: usize, splits: usize| -> Vec<f32> {
            let n_cells = pos + 1;
            let n_pool = n_cells / KPOOL;
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernels.qsa_prep.dispatch(&vk, cmd, prep_set, &push_u32s(&[0, 0, pos as u32, ctx as u32, 0, theta_bits, eps_bits, 1]), [1, 1, 1]);
            barrier(&vk, cmd);
            kernels.qsa_select.dispatch(&vk, cmd, select_set, &push_u32s(&[n_cells as u32, n_pool as u32, n_cells as u32, 0, scale_bits]), [1, 1, 1]);
            barrier(&vk, cmd);
            kernels.qsa_attend_split.dispatch(
                &vk,
                cmd,
                split_set,
                &push_u32s(&[0, ctx as u32, n_cells as u32, n_cells as u32, splits as u32]),
                [NH as u32, splits as u32, 1],
            );
            barrier(&vk, cmd);
            kernels.qsa_attend_merge.dispatch(&vk, cmd, merge_set, &push_u32s(&[splits as u32, 0, 0, 0]), [NH as u32, 1, 1]);
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
            let mut v = vec![0f32; NH * HD];
            unsafe {
                let q = vk.map_raw(&attn) as *const f32;
                std::ptr::copy_nonoverlapping(q, v.as_mut_ptr(), NH * HD);
                vk.unmap(&attn);
            }
            v
        };
        for pos in [50usize, 200, 1000, 2040] {
            let reps = if pos > 500 { 4 } else { 8 };
            let mut vals = Vec::new();
            for gqa in [false, true] {
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    run_dense(pos, gqa);
                }
                let per = t.elapsed().as_secs_f64() / reps as f64;
                vals.push(per * 1e6);
            }
            println!(
                "attend pos={pos} n_sel={} : 16wg={:.1} us/token gqa={:.1} us/token",
                pos + 1,
                vals[0],
                vals[1]
            );
            let base = run_gpu(pos, false, &vk, &mut st);
            for splits in [2usize, 4, 8] {
                let v = run_split(pos, splits);
                let mut dd = 0f32;
                for i in 0..NH * HD {
                    dd = dd.max((base[i] - v[i]).abs());
                }
                let t = std::time::Instant::now();
                for _ in 0..reps {
                    let _ = run_split(pos, splits);
                }
                let per = t.elapsed().as_secs_f64() / reps as f64;
                println!(
                    "  split={splits}: {:.1} us/token (maxdiff vs 16wg={dd:e})",
                    per * 1e6
                );
                assert!(dd < 2e-3, "split qsa attention diff too large: {dd}");
            }
        }
    }

    /// Round-126 prototype: validate and time the row-oriented multi-head QSA
    /// attention (`qsa_attend_rows` + `qsa_attend_rows_merge`, one WG per
    /// (KV head, split) with 8 query heads sharing staged K/V) against the
    /// 16-WG per-head kernel and split-K `qsa_attend_split` at dense pos
    /// 1000/2040 and sparse 2100 (2051 selected cells), then time all
    /// variants (attention dispatch only, same history/selection).
    #[test]
    #[ignore]
    fn qsa_rows_bench() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool_cmd = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool_cmd, 1)[0];
        let fence = vk.create_fence();
        const NH: usize = 16;
        const NKV: usize = 2;
        const HD: usize = 256;
        const CTX: usize = 2104;
        const ROWS_SPLITS: usize = 32;
        const PS: usize = QSA_PART_STRIDE;
        // Production QSA history is device-local VRAM; the older qsa_gpu_bench
        // fixtures are host-visible. `INF_ROWS_DEV_KV=1` benches against
        // device-local K/V (uploaded once), default keeps host-visible K/V so
        // numbers are directly comparable to qsa_gpu_bench.
        let dev_kv = std::env::var_os("INF_ROWS_DEV_KV").is_some();
        let tmp = alloc_f32(&vk, 8704, true).unwrap();
        let sel = alloc_f32(&vk, 2060, true).unwrap();
        let attn = alloc_f32(&vk, (NH * HD) as u64, true).unwrap();
        let part = alloc_f32(&vk, (NH * ROWS_SPLITS * PS) as u64, true).unwrap();

        // q8_0 history for 2101 cells (both KV heads), as the GPU stores it.
        let mut st = 0x1234_5678_9abc_def0u64;
        let mut kw: Vec<u32> = Vec::with_capacity(2101 * QSA_KVW);
        let mut vw: Vec<u32> = Vec::with_capacity(2101 * QSA_KVW);
        for _c in 0..2101usize {
            for _h in 0..NKV {
                let rowk: Vec<f32> = (0..HD).map(|_| 2.0 * lcg(&mut st)).collect();
                let rowv: Vec<f32> = (0..HD).map(|_| 2.0 * lcg(&mut st)).collect();
                kw.extend_from_slice(&q8_row(&rowk).1);
                vw.extend_from_slice(&q8_row(&rowv).1);
            }
        }
        let (khist, vhist) = if dev_kv {
            let mut kb = Vec::with_capacity(kw.len() * 4);
            let mut vb = Vec::with_capacity(vw.len() * 4);
            for w in &kw {
                kb.extend_from_slice(&w.to_le_bytes());
            }
            for w in &vw {
                vb.extend_from_slice(&w.to_le_bytes());
            }
            let k = alloc_bytes(&vk, kb.len() as u64).unwrap();
            let v = alloc_bytes(&vk, vb.len() as u64).unwrap();
            upload_bytes(&vk, &k, &kb).unwrap();
            upload_bytes(&vk, &v, &vb).unwrap();
            (k, v)
        } else {
            let k = alloc_f32(&vk, (CTX * QSA_KVW) as u64, true).unwrap();
            let v = alloc_f32(&vk, (CTX * QSA_KVW) as u64, true).unwrap();
            unsafe {
                let p = vk.map_raw(&k) as *mut u32;
                for i in 0..kw.len() {
                    *p.add(i) = kw[i];
                }
                vk.unmap(&k);
                let p = vk.map_raw(&v) as *mut u32;
                for i in 0..vw.len() {
                    *p.add(i) = vw[i];
                }
                vk.unmap(&v);
            }
            (k, v)
        };
        println!(
            "qsa_rows_bench: K/V history = {}",
            if dev_kv { "device-local (VRAM, production-like)" } else { "host-visible (qsa_gpu_bench fixtures)" }
        );
        let mut st2 = 0xdead_beef_1234_5678u64;
        unsafe {
            let p = vk.map_raw(&tmp) as *mut f32;
            for i in 0..NH * HD {
                *p.add(512 + i) = 6.0 * lcg(&mut st2);
            }
            for i in 0..NH * HD {
                *p.add(4608 + i) = 0.5 + lcg(&mut st2);
            }
            vk.unmap(&tmp);
        }

        let attend_set = mk_set(
            &vk,
            &kernels.qsa_attend,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&attn, 0)],
        );
        let split_set = mk_set(
            &vk,
            &kernels.qsa_attend_split,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&part, 0)],
        );
        let merge_set = mk_set(
            &vk,
            &kernels.qsa_attend_merge,
            &[(&tmp, 0), (&part, 0), (&attn, 0)],
        );
        let rows_set = mk_set(
            &vk,
            &kernels.qsa_attend_rows,
            &[(&tmp, 0), (&khist, 0), (&vhist, 0), (&sel, 0), (&part, 0)],
        );
        let rows_merge_set = mk_set(
            &vk,
            &kernels.qsa_attend_rows_merge,
            &[(&tmp, 0), (&part, 0), (&attn, 0)],
        );

        // Fill `sel`: dense = all cells in order; sparse = 512 pseudo-random
        // pools (4 cells each) in rank order + the incomplete tail + sentinels.
        let set_sel = |n_cells: usize, sparse: bool| -> usize {
            let n_sel = if sparse { 2051 } else { n_cells };
            let mut cells: Vec<u32> = Vec::with_capacity(n_sel);
            if !sparse {
                for i in 0..n_cells {
                    cells.push(i as u32);
                }
            } else {
                let n_pool = n_cells / 4;
                for i in 0..512usize {
                    let p = (i * 97 + 13) % n_pool;
                    for k in 0..4 {
                        cells.push((p * 4 + k) as u32);
                    }
                }
                let rem = n_cells - n_pool * 4;
                let tstart = n_cells - rem;
                for t in 0..3usize {
                    cells.push(if t < rem { (tstart + t) as u32 } else { n_cells as u32 });
                }
            }
            assert_eq!(cells.len(), n_sel);
            unsafe {
                let p = vk.map_raw(&sel) as *mut u32;
                for i in 0..n_sel {
                    *p.add(i) = cells[i];
                }
                vk.unmap(&sel);
            }
            n_sel
        };

        // kind: 0 = 16-WG per-head, 1 = split-K per-head, 2 = row multi-head
        // (+merge), 3 = row multi-head main only, 4 = row merge only.
        let launch = |kind: u8, n_cells: usize, n_sel: usize, splits: usize| {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            let push = push_u32s(&[0, CTX as u32, n_cells as u32, n_sel as u32]);
            match kind {
                0 => {
                    kernels
                        .qsa_attend
                        .dispatch(&vk, cmd, attend_set, &push, [NH as u32, 1, 1]);
                }
                1 => {
                    kernels.qsa_attend_split.dispatch(
                        &vk,
                        cmd,
                        split_set,
                        &push_u32s(&[
                            0,
                            CTX as u32,
                            n_cells as u32,
                            n_sel as u32,
                            splits as u32,
                        ]),
                        [NH as u32, splits as u32, 1],
                    );
                    barrier(&vk, cmd);
                    kernels.qsa_attend_merge.dispatch(
                        &vk,
                        cmd,
                        merge_set,
                        &push_u32s(&[splits as u32, 0, 0, 0]),
                        [NH as u32, 1, 1],
                    );
                }
                2 | 3 => {
                    kernels.qsa_attend_rows.dispatch(
                        &vk,
                        cmd,
                        rows_set,
                        &push_u32s(&[
                            0,
                            CTX as u32,
                            n_cells as u32,
                            n_sel as u32,
                            splits as u32,
                        ]),
                        [NKV as u32, splits as u32, 1],
                    );
                    if kind == 2 {
                        barrier(&vk, cmd);
                        kernels.qsa_attend_rows_merge.dispatch(
                            &vk,
                            cmd,
                            rows_merge_set,
                            &push_u32s(&[splits as u32, 0, 0, 0]),
                            [NH as u32, 1, 1],
                        );
                    }
                }
                _ => {
                    kernels.qsa_attend_rows_merge.dispatch(
                        &vk,
                        cmd,
                        rows_merge_set,
                        &push_u32s(&[splits as u32, 0, 0, 0]),
                        [NH as u32, 1, 1],
                    );
                }
            }
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        };
        let read_attn = || -> Vec<f32> {
            let mut v = vec![0f32; NH * HD];
            unsafe {
                let p = vk.map_raw(&attn) as *const f32;
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), NH * HD);
                vk.unmap(&attn);
            }
            v
        };
        let time = |kind: u8, n_cells: usize, n_sel: usize, splits: usize, reps: usize| -> f64 {
            launch(kind, n_cells, n_sel, splits);
            let t = std::time::Instant::now();
            for _ in 0..reps {
                launch(kind, n_cells, n_sel, splits);
            }
            t.elapsed().as_secs_f64() * 1e6 / reps as f64
        };
        let maxdiff = |a: &[f32], b: &[f32]| -> f32 {
            let mut d = 0f32;
            for i in 0..a.len() {
                d = d.max((a[i] - b[i]).abs());
            }
            d
        };

        let rows_split_list = [2usize, 4, 7, 8, 12, 14, 16, 20, 24, 28, 32];
        for (pos, sparse) in [(1000usize, false), (2040, false), (2100, true)] {
            let n_cells = pos + 1;
            let n_sel = set_sel(n_cells, sparse);
            launch(0, n_cells, n_sel, 0);
            let base = read_attn();
            launch(1, n_cells, n_sel, 4);
            let sp4 = read_attn();
            println!(
                "rows validation pos={pos} n_cells={n_cells} n_sel={n_sel}: split4_vs_16wg={:e}",
                maxdiff(&base, &sp4)
            );
            for splits in rows_split_list {
                launch(2, n_cells, n_sel, splits);
                let r = read_attn();
                let d16 = maxdiff(&base, &r);
                let d4 = maxdiff(&sp4, &r);
                println!(
                    "  rows splits={splits}: maxdiff_vs_16wg={d16:e} vs_split4={d4:e}"
                );
                assert!(
                    d16 < 2e-3 && d4 < 2e-3,
                    "rows attention diff too large at pos={pos} splits={splits}: 16wg={d16} split4={d4}"
                );
            }

            let reps = if pos >= 2000 { 6 } else { 10 };
            let t16 = time(0, n_cells, n_sel, 0, reps);
            let ts4 = time(1, n_cells, n_sel, 4, reps);
            let ts8 = time(1, n_cells, n_sel, 8, reps);
            let mut tr: Vec<(usize, f64)> = Vec::new();
            for splits in rows_split_list {
                tr.push((splits, time(2, n_cells, n_sel, splits, reps)));
            }
            let best = tr.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
            let best_sp = tr.iter().min_by(|a, b| a.1.partial_cmp(&b.1).unwrap()).unwrap().0;
            let mut tm: Vec<(usize, f64, f64)> = Vec::new();
            for splits in rows_split_list {
                tm.push((
                    splits,
                    time(3, n_cells, n_sel, splits, reps),
                    time(4, n_cells, n_sel, splits, reps),
                ));
            }
            println!(
                "timing pos={pos} n_sel={n_sel}: 16wg={t16:.1} split4={ts4:.1} split8={ts8:.1} us  | rows(total): {} us  | best rows{best_sp}={best:.1} ({:.2}x split4, {:.2}x 16wg)",
                tr.iter()
                    .map(|(s, t)| format!("s{s}={t:.1}"))
                    .collect::<Vec<_>>()
                    .join(" "),
                ts4 / best,
                t16 / best
            );
            println!(
                "  rows main-only: {} us",
                tm.iter()
                    .map(|(s, m, _)| format!("s{s}={m:.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            println!(
                "  rows merge-only: {} us",
                tm.iter()
                    .map(|(s, _, m)| format!("s{s}={m:.1}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
    }

    /// Validate the radix top-k QSA selector against a CPU ranking and time
    /// it against the O(n_pool^2) rank kernel for 513..8192 pools (round 124).
    #[test]
    #[ignore]
    fn qsa_select_bench() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool_cmd = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool_cmd, 1)[0];
        let fence = vk.create_fence();

        const ID: usize = 128;
        const IH: usize = 4;
        const MAXPOOL: usize = 8192;
        const NTOPPOOL: usize = 512;
        let qrows = alloc_f32(&vk, (IH * ID) as u64, true).unwrap();
        let pool = alloc_f32(&vk, (MAXPOOL * ID) as u64, true).unwrap();
        let sel = alloc_f32(&vk, 2060, true).unwrap();
        let keys = alloc_f32(&vk, 8192, true).unwrap();
        let scale = 1.0f32 / (ID as f32).sqrt();
        let scale_bits = scale.to_bits();

        let mut st = 0x1234_5678_9abc_def0u64;
        let qv: Vec<f32> = (0..IH * ID).map(|_| lcg(&mut st)).collect();
        let pv: Vec<f32> = (0..MAXPOOL * ID).map(|_| lcg(&mut st)).collect();
        unsafe {
            let p = vk.map_raw(&qrows) as *mut f32;
            for i in 0..qv.len() {
                *p.add(i) = qv[i];
            }
            vk.unmap(&qrows);
            let p = vk.map_raw(&pool) as *mut f32;
            for i in 0..pv.len() {
                *p.add(i) = pv[i];
            }
            vk.unmap(&pool);
        }
        let set_old = mk_set(
            &vk,
            &kernels.qsa_select,
            &[(&qrows, 0), (&pool, 0), (&sel, 0)],
        );
        let score_set = mk_set(
            &vk,
            &kernels.qsa_select_score,
            &[(&qrows, 0), (&pool, 0), (&keys, 0)],
        );
        let topk_set = mk_set(
            &vk,
            &kernels.qsa_select_topk,
            &[(&keys, 0), (&sel, 0)],
        );

        let ordered_key = |sc: f32| -> u32 {
            let bits = sc.to_bits();
            if bits & 0x8000_0000 != 0 {
                !bits
            } else {
                bits | 0x8000_0000
            }
        };
        let cpu_ref = |n_pool: usize, pv: &[f32]| -> Vec<u32> {
            let n_cells = n_pool * 4 + 1;
            let mut keys: Vec<(u32, u32)> = Vec::with_capacity(n_pool);
            for p in 0..n_pool {
                let mut acc = 0.0f32;
                for h in 0..IH {
                    let mut dot = 0.0f32;
                    for d in 0..ID {
                        dot += qv[h * ID + d] * pv[p * ID + d];
                    }
                    acc += dot.max(0.0);
                }
                keys.push((ordered_key(acc * scale), p as u32));
            }
            keys.sort_unstable_by(|a, b| b.0.cmp(&a.0).then(a.1.cmp(&b.1)));
            let mut out = Vec::with_capacity(2051);
            for &(_, p) in keys.iter().take(NTOPPOOL) {
                for k in 0..4 {
                    out.push(p * 4 + k);
                }
            }
            // n_cells = n_pool*4 + 1 => rem = 1 tail cell + 2 sentinels.
            out.push((n_cells - 1) as u32);
            out.push(n_cells as u32);
            out.push(n_cells as u32);
            out
        };

        let run = |radix: bool, n_cells: usize| -> Vec<u32> {
            let n_pool = n_cells / 4;
            let n_sel = 2051usize;
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            if radix {
                kernels.qsa_select_score.dispatch(
                    &vk,
                    cmd,
                    score_set,
                    &push_u32s(&[n_pool as u32, 0, scale_bits, 0]),
                    [((n_pool + 255) / 256) as u32, 1, 1],
                );
                barrier(&vk, cmd);
                kernels.qsa_select_topk.dispatch(
                    &vk,
                    cmd,
                    topk_set,
                    &push_u32s(&[n_cells as u32, n_pool as u32, n_sel as u32, 0]),
                    [1, 1, 1],
                );
            } else {
                kernels.qsa_select.dispatch(
                    &vk,
                    cmd,
                    set_old,
                    &push_u32s(&[
                        n_cells as u32,
                        n_pool as u32,
                        n_sel as u32,
                        0,
                        scale_bits,
                    ]),
                    [1, 1, 1],
                );
            }
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
            let out: Vec<u32> = unsafe {
                let p = vk.map_raw(&sel) as *const u32;
                let v: Vec<u32> = (0..n_sel).map(|i| *p.add(i)).collect();
                vk.unmap(&sel);
                v
            };
            out
        };
        let sorted = |v: &[u32]| -> Vec<u32> {
            let mut x = v.to_vec();
            x.sort_unstable();
            x
        };

        for n_pool in [513usize, 525, 1024, 2048, 4096, 8192] {
            let n_cells = n_pool * 4 + 1;
            let expect = cpu_ref(n_pool, &pv);
            let old = run(false, n_cells);
            let rad = run(true, n_cells);
            assert_eq!(
                sorted(&old),
                sorted(&expect),
                "old select set mismatch at n_pool={n_pool}"
            );
            assert_eq!(
                sorted(&rad),
                sorted(&expect),
                "radix select set mismatch at n_pool={n_pool}"
            );
            let reps = if n_pool >= 4096 {
                2
            } else if n_pool >= 2048 {
                4
            } else {
                10
            };
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = run(false, n_cells);
            }
            let old_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let t = std::time::Instant::now();
            for _ in 0..reps {
                let _ = run(true, n_cells);
            }
            let rad_us = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
            println!(
                "select n_pool={n_pool}: old={old_us:.1} us radix={rad_us:.1} us ({:.2}x)",
                old_us / rad_us
            );
        }

        // All-equal scores: tie-break must pick the lowest pool indices.
        unsafe {
            let p = vk.map_raw(&pool) as *mut f32;
            for i in 0..MAXPOOL * ID {
                *p.add(i) = 0.0;
            }
            vk.unmap(&pool);
        }
        let zeros = vec![0f32; MAXPOOL * ID];
        let n_pool = 2048usize;
        let n_cells = n_pool * 4 + 1;
        let expect = cpu_ref(n_pool, &zeros);
        let old = run(false, n_cells);
        let rad = run(true, n_cells);
        assert_eq!(sorted(&old), sorted(&expect), "old tie set mismatch");
        assert_eq!(sorted(&rad), sorted(&expect), "radix tie set mismatch");
        println!("tie case n_pool={n_pool}: both select pools 0..511");
    }
}

/// Round-129 batch-GEMM validation/bench on real Qwen4 dense/shared weights:
/// compare `Qwen4Gpu::batch_gemm` (m=16 rows, one GEMM) against 16 per-row
/// `gemv`s and time both. Ignored: needs the Qwen4 model + GPU.
#[cfg(test)]
mod batch_gemm_bench {
    use super::*;
    use crate::qwen4_cpu::Qwen4Cpu;

    fn model_path() -> String {
        std::env::var("INF_QWEN4_MODEL").unwrap_or_else(|_| {
            r"S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf".into()
        })
    }

    fn gen_rows(m: usize, ind: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        (0..m * ind).map(|_| next() * 0.4).collect()
    }

    #[test]
    #[ignore]
    fn qwen4_batch_gemm_bench() {
        let e = Qwen4Cpu::open_gpu(&model_path()).expect("open Qwen4 GPU");
        let gpu = e.gpu_ref().expect("GPU offload");
        let (mut lg, mut lq) = (None, None);
        for l in 0..gpu.gdn.len() {
            if lg.is_none() && gpu.gdn_mats(l).is_some() {
                lg = Some(l);
            }
            if lq.is_none() && gpu.qsa_mats(l).is_some() {
                lq = Some(l);
            }
        }
        let mut cases: Vec<(String, WKind, MatRef)> = Vec::new();
        if let Some(l) = lg {
            let gm = gpu.gdn_mats(l).unwrap();
            cases.push((format!("l{l}.gdn.qkv_gate"), WKind::Dense, gm[0]));
            cases.push((format!("l{l}.gdn.beta_alpha(BF16)"), WKind::Dense, gm[1]));
            cases.push((format!("l{l}.gdn.ssm_out"), WKind::Dense, gm[2]));
        }
        if let Some(l) = lq {
            let qm = gpu.qsa_mats(l).unwrap();
            let names = ["idx_q", "idx_k", "wq", "wk", "wv", "wo"];
            for (i, n) in names.iter().enumerate() {
                cases.push((format!("l{l}.qsa.{n}"), WKind::Dense, qm[i]));
            }
        }
        for l in [0usize, 1, 2] {
            let (d, u) = gpu.mhc_mats(l, true);
            let (df, uf) = gpu.mhc_mats(l, false);
            cases.push((format!("l{l}.mhc.attn.down"), WKind::Dense, d));
            cases.push((format!("l{l}.mhc.attn.up"), WKind::Dense, u));
            cases.push((format!("l{l}.mhc.ffn.down"), WKind::Dense, df));
            cases.push((format!("l{l}.mhc.ffn.up"), WKind::Dense, uf));
        }
        for (i, n) in ["shexp.gate", "shexp.up", "shexp.down"].iter().enumerate() {
            cases.push((format!("l0.{n}"), WKind::Shared, gpu.shared_mats[0][i]));
        }
        let m = 16usize;
        let mut total_ref_us = 0f64;
        let mut total_batch_us = 0f64;
        let mut fair8_ref_us = 0f64;
        let mut fair8_batch_us = 0f64;
        let mut fair8_proj_us = 0f64;
        for (name, kind, mat) in cases {
            if gpu.gemm_batch_kernel(mat.ty).is_err() {
                println!(
                    "SKIP {name}: type {} (per-row GEMV fallback in first cut)",
                    mat.ty.name()
                );
                continue;
            }
            let ind = mat.in_dim as usize;
            let outd = mat.out_dim as usize;
            let x = gen_rows(m, ind, 0x1234_5678 + ind as u64 + outd as u64);
            let mut refs: Vec<Vec<f32>> = Vec::with_capacity(m);
            for r in 0..m {
                refs.push(
                    gpu.gemv(kind, &mat, &x[r * ind..(r + 1) * ind])
                        .expect("gemv"),
                );
            }
            let got = gpu.batch_gemm(kind, &mat, &x, m).expect("batch_gemm");
            let mut max_abs = 0f32;
            let mut max_rel = 0f32;
            let mut max_ref = 0f32;
            for r in 0..m {
                for j in 0..outd {
                    let a = got[r * outd + j];
                    let b = refs[r][j];
                    max_abs = max_abs.max((a - b).abs());
                    max_ref = max_ref.max(b.abs());
                }
            }
            if max_ref > 0.0 {
                max_rel = max_abs / max_ref;
            }
            let reps = 3usize;
            let t0 = Instant::now();
            for _ in 0..reps {
                for r in 0..m {
                    let _ = gpu.gemv(kind, &mat, &x[r * ind..(r + 1) * ind]);
                }
            }
            let ref_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            let t0 = Instant::now();
            for _ in 0..reps {
                let _ = gpu.batch_gemm(kind, &mat, &x, m);
            }
            let batch_us = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
            total_ref_us += ref_us;
            total_batch_us += batch_us;
            // Fair kernel-only reference for dense cases: 8 row-GEMVs in ONE
            // submit (X/O slots 0..7, as the layer path does per submit), vs
            // batch_gemm m=8 in one submit. Excludes per-row submit overhead.
            if matches!(kind, WKind::Dense) {
                // 16 row-GEMVs in two submits of 8 (X/O slot limit) vs
                // batch_gemm m=16 in one submit: fair kernel-throughput test.
                let jobs: Vec<(MatRef, usize, usize)> = (0..8).map(|r| (mat, r, r)).collect();
                let t0 = Instant::now();
                for _ in 0..reps {
                    for half in 0..2 {
                        let off = half * 8;
                        let xs: Vec<(usize, &[f32])> = (0..8)
                            .map(|r| (r, &x[(off + r) * ind..(off + r + 1) * ind]))
                            .collect();
                        let _ = gpu.dense_batch(&jobs, &xs).expect("dense_batch");
                    }
                }
                let r16 = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = gpu.batch_gemm(kind, &mat, &x, m).expect("batch m16");
                }
                let b16 = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let pol = gpu.batch_projection_policy(kind, &mat);
                let t0 = Instant::now();
                for _ in 0..reps {
                    let _ = gpu.batch_project(kind, &mat, &x, m).expect("batch_project");
                }
                let p16 = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
                fair8_ref_us += r16;
                fair8_batch_us += b16;
                fair8_proj_us += p16;
                println!(
                    "  FAIR {name:22} m=16: 16xGEMV(2x8)={r16:7.1}us batchGEMM={b16:7.1}us hybrid({pol:?})={p16:7.1}us speedup={:.2}x",
                    r16 / p16.max(1e-9)
                );
            }
            let tol = 3e-4 + 3e-5 * max_ref;
            println!(
                "{name:24} {} [{ind}->{outd}] m={m}: max_abs={max_abs:.3e} rel={max_rel:.3e} | 16 gemv={ref_us:8.1}us batch={batch_us:8.1}us speedup={:.2}x",
                mat.ty.name(),
                ref_us / batch_us.max(1e-9),
            );
            assert!(max_abs <= tol, "{name}: max_abs {max_abs} > tol {tol}");
        }
        println!(
            "TOTAL dense+shared cases (16 rows, per-row submits): 16xGEMV={:.2} ms, batchGEMM={:.2} ms, sum speedup={:.2}x",
            total_ref_us / 1000.0,
            total_batch_us / 1000.0,
            total_ref_us / total_batch_us.max(1e-9)
        );
        println!(
            "TOTAL dense cases FAIR m=16: 16xGEMV(2x8)={:.2} ms, batchGEMM={:.2} ms, hybrid(project)={:.2} ms; speedup batch={:.2}x hybrid={:.2}x",
            fair8_ref_us / 1000.0,
            fair8_batch_us / 1000.0,
            fair8_proj_us / 1000.0,
            fair8_ref_us / fair8_batch_us.max(1e-9),
            fair8_ref_us / fair8_proj_us.max(1e-9)
        );
    }
}
