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

enum WKind {
    Head,
    Shared,
    Scratch,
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
    x_cap: usize,
    o_cap: usize,
    head: WBuf,
    head_mat: MatRef,
    shared: WBuf,
    shared_mats: Vec<[MatRef; 3]>,
    scratch: WBuf,
    exp: Vec<ExpertInfo>,
    arena: Vec<Buffer>,
    arena_ptrs: Vec<*mut u8>,
    arena_idx: Vec<[usize; 3]>,
    pub calls: std::cell::Cell<u64>,
}

fn table_words() -> Vec<u32> {
    inferdna2_gguf::iq_tables::table_words()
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
    ) -> Result<Self, String> {
        let t0 = Instant::now();
        let vk = Vulkan::new()?;
        let kernels = FwdKernels::new(&vk)?;
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        // Host-visible mapped I/O vectors.
        let x_cap = 8192usize;
        let o_cap = vocab.max(4096);
        let x_buf = alloc_f32(&vk, x_cap as u64, true)?;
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
        eprintln!(
            "[qwen4-gpu] ready in {:.1}s: arena {:.2} GiB ({} tensors), scratch {:.1} MiB, head {} MiB, shared {} MiB",
            t0.elapsed().as_secs_f64(),
            arena_bytes as f64 / 1073741824.0,
            arena.len(),
            scratch_cap as f64 / 1048576.0,
            head_wb.buf.size as f64 / 1048576.0,
            shared_wb.buf.size as f64 / 1048576.0
        );
        Ok(Self {
            vk,
            kernels,
            cmd,
            fence,
            x_buf,
            o_buf,
            x_cap,
            o_cap,
            head: head_wb,
            head_mat,
            shared: shared_wb,
            shared_mats,
            scratch,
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

    /// lm_head: logits = output.weight * h.
    pub fn head(&self, h: &[f32]) -> Result<Vec<f32>, String> {
        self.gemv(WKind::Head, &self.head_mat, h)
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
        // ---- DMA the selected experts from the imported arena to scratch.
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let mut gc: Vec<vk::BufferCopy> = Vec::with_capacity(ids.len());
        let mut uc: Vec<vk::BufferCopy> = Vec::with_capacity(ids.len());
        let mut dc: Vec<vk::BufferCopy> = Vec::with_capacity(ids.len());
        for (k, &ex) in ids.iter().enumerate() {
            // Scratch holds slot k (0..7), not expert index ex.
            let dst = k as u64 * e.stride;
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
        }
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::SHADER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.arena[self.arena_idx[l][0]].buffer,
                self.scratch.buf.buffer,
                &gc,
            );
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.arena[self.arena_idx[l][1]].buffer,
                self.scratch.buf.buffer,
                &uc,
            );
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                self.arena[self.arena_idx[l][2]].buffer,
                self.scratch.buf.buffer,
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
        let t_copy = t_moe.elapsed().as_secs_f64() * 1000.0;

        // ---- routed experts (per-call submits; exact f32 dot per GEMV).
        let mut out = vec![0f32; hidden];
        for (k, &ex) in ids.iter().enumerate() {
            let base = k as u64 * e.stride;
            let gate_mat = MatRef {
                off: base as u32,
                ty: e.gate_ty,
                in_dim: hidden as u32,
                out_dim: ff as u32,
            };
            let up_mat = MatRef {
                off: (base + e.ag) as u32,
                ty: e.up_ty,
                in_dim: hidden as u32,
                out_dim: ff as u32,
            };
            let down_mat = MatRef {
                off: (base + e.ag + e.au) as u32,
                ty: e.down_ty,
                in_dim: ff as u32,
                out_dim: hidden as u32,
            };
            let gv = self.gemv(WKind::Scratch, &gate_mat, x)?;
            let uv = self.gemv(WKind::Scratch, &up_mat, x)?;
            let mut h = vec![0f32; ff];
            for j in 0..ff {
                h[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
            }
            let d = self.gemv(WKind::Scratch, &down_mat, &h)?;
            for i in 0..hidden {
                out[i] += ws[k] * d[i];
            }
        }
        // ---- shared expert (resident Q8_0 weights).
        let [sg, su, sd] = self.shared_mats[l];
        let gv = self.gemv(WKind::Shared, &sg, x)?;
        let uv = self.gemv(WKind::Shared, &su, x)?;
        let mut sh = vec![0f32; ff];
        for j in 0..ff {
            sh[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
        }
        let so = self.gemv(WKind::Shared, &sd, &sh)?;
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
