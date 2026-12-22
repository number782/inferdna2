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

use inferdna2_gguf::{GgmlType, GgufSet};
use inferdna2_kernels::FwdKernels;
use inferdna2_vulkan::{Buffer, Vulkan};

use super::{
    MatRef, alloc_bytes, alloc_f32, dispatch_gemv, dispatch_gemv_extra, extra_iq_table_bytes,
    gemv_r4_on, iq_extra_ty_code, mk_set, upload_bytes,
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
/// the host arena on misses; LRU eviction).
const CACHE_SLOTS: usize = 32;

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

/// GPU offload context owned by `Qwen4Cpu` (`INF_QWEN4_GPU=1`).
pub struct Qwen4Gpu {
    vk: Vulkan,
    kernels: FwdKernels,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    x_buf: Buffer,
    o_buf: Buffer,
    extra_tab: Buffer,
    x_cap: usize,
    o_cap: usize,
    batch_sets:
        std::cell::RefCell<std::collections::HashMap<(u8, u8, u16, u16), vk::DescriptorSet>>,
    head: WBuf,
    head_mat: MatRef,
    shared: WBuf,
    shared_mats: Vec<[MatRef; 3]>,
    scratch: WBuf,
    dense: WBuf,
    cache: WBuf,
    cache_base: Vec<u64>,
    cache_ids: std::cell::RefCell<Vec<[u32; CACHE_SLOTS]>>,
    cache_tick: std::cell::RefCell<Vec<[u64; CACHE_SLOTS]>>,
    cache_clock: std::cell::Cell<u64>,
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
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let vk = Vulkan::new()?;
        let kernels = FwdKernels::new(&vk)?;
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        // Host-visible mapped I/O vectors.
        let x_cap = X_SLOT;
        let o_cap = vocab.max(O_SLOT * N_OSLOT);
        let x_buf = alloc_f32(&vk, (X_SLOT * N_XSLOT) as u64, true)?;
        let o_buf = alloc_f32(&vk, o_cap as u64, true)?;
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
        // ---- per-layer VRAM expert cache (16 slots/layer, LRU) so repeated
        //      experts are not re-copied from the host arena each token.
        let mut cache_base = Vec::with_capacity(n_layer);
        let mut cache_data = 0u64;
        for l in 0..n_layer {
            cache_base.push(cache_data);
            cache_data += align_up(exp[l].stride * CACHE_SLOTS as u64, ALIGN);
        }
        let cache_data = align_up(cache_data, ALIGN);
        let mut cbytes = vec![0u8; (cache_data + table_bytes) as usize];
        for (i, w) in tw.iter().enumerate() {
            let o = cache_data as usize + i * 4;
            cbytes[o..o + 4].copy_from_slice(&w.to_le_bytes());
        }
        let cbuf = alloc_bytes(&vk, cbytes.len() as u64)?;
        upload_bytes(&vk, &cbuf, &cbytes)?;
        drop(cbytes);
        let csets = KSets::new(&vk, &kernels, &cbuf, &x_buf, &o_buf, &extra_tab);
        let cache = WBuf {
            buf: cbuf,
            tab_word: (cache_data / 4) as u32,
            sets: csets,
        };
        let cache_ids = vec![[u32::MAX; CACHE_SLOTS]; n_layer];
        let cache_tick = vec![[0u64; CACHE_SLOTS]; n_layer];
        eprintln!(
            "[qwen4-gpu] ready in {:.1}s: arena {:.2} GiB ({} tensors), scratch {:.1} MiB, cache {:.0} MiB, head {} MiB, shared {} MiB, dense {:.0} MiB",
            t0.elapsed().as_secs_f64(),
            arena_bytes as f64 / 1073741824.0,
            arena.len(),
            scratch_cap as f64 / 1048576.0,
            cache_data as f64 / 1048576.0,
            head_wb.buf.size as f64 / 1048576.0,
            shared_wb.buf.size as f64 / 1048576.0,
            dense_mib
        );
        Ok(Self {
            vk,
            kernels,
            cmd,
            fence,
            x_buf,
            o_buf,
            extra_tab,
            x_cap,
            o_cap,
            batch_sets: std::cell::RefCell::new(std::collections::HashMap::new()),
            head: head_wb,
            head_mat,
            shared: shared_wb,
            shared_mats,
            scratch,
            dense: dense_wb,
            cache,
            cache_base,
            cache_ids: std::cell::RefCell::new(cache_ids),
            cache_tick: std::cell::RefCell::new(cache_tick),
            cache_clock: std::cell::Cell::new(0),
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
        self.vk.end_cmd(self.cmd);
        let t_disp = t_start.elapsed().as_secs_f64() * 1000.0;
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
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
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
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

    /// lm_head: logits = output.weight * h.
    pub fn head(&self, h: &[f32]) -> Result<Vec<f32>, String> {
        self.gemv(WKind::Head, &self.head_mat, h)
    }

    /// Dense projection GEMV from the resident dense buffer.
    pub fn gemv_dense(&self, m: &MatRef, x: &[f32]) -> Result<Vec<f32>, String> {
        self.gemv(WKind::Dense, m, x)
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

    /// MoE FFN for one layer: copy the 8 selected experts to scratch, run
    /// gate/up/down per expert, add shared expert (sigmoid gated).
    pub fn moe(
        &self,
        l: usize,
        ids: &[usize],
        ws: &[f32],
        x: &[f32],
        hidden: usize,
        ff: usize,
        shexp_gate_inp: &[f32],
    ) -> Result<Vec<f32>, String> {
        let t_moe = Instant::now();
        let e = &self.exp[l];
        // ---- expert cache lookup (16 LRU slots/layer) + DMA misses from the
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
                        let s = (0..CACHE_SLOTS)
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
        if !gc.is_empty() {
            let mb = vk::MemoryBarrier {
                src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
                dst_access_mask: vk::AccessFlags::SHADER_READ,
                ..Default::default()
            };
            self.vk.reset_cmd(self.cmd);
            self.vk.begin_cmd(self.cmd);
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][0]].buffer,
                    self.cache.buf.buffer,
                    &gc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][1]].buffer,
                    self.cache.buf.buffer,
                    &uc,
                );
                self.vk.device.cmd_copy_buffer(
                    self.cmd,
                    self.arena[self.arena_idx[l][2]].buffer,
                    self.cache.buf.buffer,
                    &dc,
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
            self.vk.end_cmd(self.cmd);
            self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        }
        let t_copy = t_moe.elapsed().as_secs_f64() * 1000.0;

        // ---- batched routed+shared experts: all 18 gate/up GEMVs share x
        //      (one submit), then all 9 down GEMVs share h (one submit).
        let mut out = vec![0f32; hidden];
        self.put_x(0, x)?;
        let [sg, su, sd] = self.shared_mats[l];
        let mut jobs_a: Vec<(WKind, MatRef, usize, usize)> =
            Vec::with_capacity(2 * ids.len() + 2);
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride;
            jobs_a.push((
                WKind::Cache,
                MatRef {
                    off: base as u32,
                    ty: e.gate_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                0,
                2 * k,
            ));
            jobs_a.push((
                WKind::Cache,
                MatRef {
                    off: (base + e.ag) as u32,
                    ty: e.up_ty,
                    in_dim: hidden as u32,
                    out_dim: ff as u32,
                },
                0,
                2 * k + 1,
            ));
        }
        jobs_a.push((WKind::Shared, sg, 0, 16));
        jobs_a.push((WKind::Shared, su, 0, 17));
        let outs_a = self.run_jobs(&jobs_a)?;
        for k in 0..ids.len() {
            let gv = &outs_a[2 * k];
            let uv = &outs_a[2 * k + 1];
            let mut h = vec![0f32; ff];
            for j in 0..ff {
                h[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
            }
            self.put_x(k, &h)?;
        }
        let mut sh = vec![0f32; ff];
        for j in 0..ff {
            let gv = outs_a[16][j];
            sh[j] = (gv / (1.0 + (-gv).exp())) * outs_a[17][j];
        }
        self.put_x(8, &sh)?;
        let mut jobs_b: Vec<(WKind, MatRef, usize, usize)> =
            Vec::with_capacity(ids.len() + 1);
        for (k, &ex) in ids.iter().enumerate() {
            let _ = ex;
            let base = self.cache_base[l] + slots[k] as u64 * e.stride + e.ag + e.au;
            jobs_b.push((
                WKind::Cache,
                MatRef {
                    off: base as u32,
                    ty: e.down_ty,
                    in_dim: ff as u32,
                    out_dim: hidden as u32,
                },
                k,
                k,
            ));
        }
        jobs_b.push((WKind::Shared, sd, 8, 8));
        let outs_b = self.run_jobs(&jobs_b)?;
        for k in 0..ids.len() {
            let d = &outs_b[k];
            for i in 0..hidden {
                out[i] += ws[k] * d[i];
            }
        }
        let so = &outs_b[ids.len()];
        let mut dot = 0f32;
        for i in 0..hidden {
            dot += x[i] * shexp_gate_inp[i];
        }
        let gate = 1.0 / (1.0 + (-dot).exp());
        for i in 0..hidden {
            out[i] += gate * so[i];
        }
        if std::env::var("INF_QWEN4_GPU_TRACE").is_ok() {
            eprintln!(
                "[qwen4-gpu] moe l={} ids={:?} copy={:.1}ms total={:.1}ms",
                l,
                ids,
                t_copy,
                t_moe.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(out)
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
