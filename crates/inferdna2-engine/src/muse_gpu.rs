//! Vulkan projection/FFN/LM-head offload for the Muse-Glimmer decoder.
//!
//! The dense 52-layer Muse body (IQ3_XXS/Q4_K, ~10.4 GiB) does not fit the
//! 8 GiB RX 6600M, so the first `ngl` decoder layers' heavy GEMVs are kept
//! resident in VRAM while the remaining layers stay on the AVX2 CPU backend.
//! Everything stateful and cheap stays on the host: RMSNorm, qk-norm, RoPE,
//! causal SWA/GQA attention, the sigmoid output gate, the f32 KV cache and
//! snapshots. Prompt prefill and speculative verification also stay on the
//! CPU path; `MuseCpu::forward_one` routes the decode layers `0..ngl` here.
//!
//! Per offloaded layer the host performs three submits:
//!  1. q/k/v/gate projections (shared input vector) -> host
//!  2. host attention, then `wo` -> host
//!  3. host FFN norm, then gate+up -> SiLU*up -> down -> host
//! The Q5_K LM head (924 MiB) can also live in VRAM (8.3 ms vs ~30 ms CPU).

use std::time::Instant;

use ash::vk;

use inferdna2_gguf::{GgmlType, Gguf};
use inferdna2_kernels::FwdKernels;
use inferdna2_vulkan::{Buffer, Vulkan, push_u32s};

use crate::muse_cpu::{MatLoc, MuseLayer, MuseParams};

use super::{
    MatRef, alloc_bytes, alloc_f32, barrier, dispatch_gemv, gemv_r4_on, iq_ty_code, mk_set,
    upload_bytes,
};

#[derive(Clone, Copy)]
struct GMat {
    m: MatRef,
    /// Word offset of the IQ lookup tables inside the matrix' weight buffer.
    tab: u32,
}

struct GpuHead {
    mat: GMat,
    set: vk::DescriptorSet,
    _buf: Buffer,
}

struct GpuLayer {
    swa: bool,
    /// KV slots: `min(swa_window, max_ctx)` for SWA (ring) or `max_ctx`.
    cache_len: usize,
    wq: GMat,
    wk: GMat,
    wv: GMat,
    wgate: GMat,
    wo: GMat,
    ffn_gate: GMat,
    ffn_up: GMat,
    ffn_down: GMat,
    set_q: vk::DescriptorSet,
    set_k: vk::DescriptorSet,
    set_v: vk::DescriptorSet,
    set_gate: vk::DescriptorSet,
    set_wo: vk::DescriptorSet,
    set_fg: vk::DescriptorSet,
    set_fu: vk::DescriptorSet,
    set_fd: vk::DescriptorSet,
    set_kvprep: vk::DescriptorSet,
    set_attn: vk::DescriptorSet,
    // Host-attention path (short contexts): projections read/write host
    // buffers, `wo` reads the host attention result via `xin`.
    set_qh: vk::DescriptorSet,
    set_kh: vk::DescriptorSet,
    set_vh: vk::DescriptorSet,
    set_gh: vk::DescriptorSet,
    set_woh: vk::DescriptorSet,
    _bufs: Vec<Buffer>,
}

pub(crate) struct MuseGpu {
    vk: Vulkan,
    kernels: FwdKernels,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    layers: Vec<GpuLayer>,
    head: Option<GpuHead>,
    ffn: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    eps_bits: u32,
    max_ctx: usize,
    // Host-visible scratch (mapped on demand).
    xin: Buffer,
    proj: Buffer,
    ffn_out: Buffer,
    logits: Buffer,
    kout: Buffer,
    vout: Buffer,
    rope: Buffer,
    qh: Buffer,
    kh: Buffer,
    vh: Buffer,
    gh: Buffer,
    // Device-local projection outputs + FFN intermediates.
    q: Buffer,
    k: Buffer,
    v: Buffer,
    gate: Buffer,
    attn: Buffer,
    ffn_g: Buffer,
    ffn_u: Buffer,
    ffn_act: Buffer,
    set_silu: vk::DescriptorSet,
    // Persistent host mappings for the small I/O buffers (map once, not per
    // layer; `vkMapMemory`/`vkUnmapMemory` per stage was measurable overhead).
    xin_p: *mut f32,
    proj_p: *mut f32,
    ffn_out_p: *mut f32,
    logits_p: *mut f32,
    kout_p: *mut f32,
    vout_p: *mut f32,
    rope_p: *mut f32,
    qh_p: *mut f32,
    kh_p: *mut f32,
    vh_p: *mut f32,
    gh_p: *mut f32,
}

// The mapped pointers are only dereferenced by the session thread that owns
// `MuseCpu`; the surrounding Session serialises access with a Mutex.
unsafe impl Send for MuseGpu {}

fn tensor_slice<'a>(g: &'a Gguf, loc: &MatLoc) -> Result<&'a [u8], String> {
    let base = g.tensor_data_section();
    let wbytes = loc
        .row_bytes
        .checked_mul(loc.out_dim)
        .ok_or("muse: matrix size overflow")?;
    let end = loc
        .off
        .checked_add(wbytes)
        .ok_or("muse: matrix offset overflow")?;
    if end > base.len() {
        return Err(format!(
            "muse: tensor at {}..{} outside data section ({})",
            loc.off,
            end,
            base.len()
        ));
    }
    Ok(&base[loc.off..end])
}

/// In-place zero-size SoA repack of an IQ3_XXS matrix: per row
/// `[d: 2*nb][qs: 64*nb][gas: 32*nb]` (same 98 B per 256-value block) so
/// `gemv_iq3_soa.comp` reads q3 index bytes and aux words dword-aligned.
/// Even `nb` keeps every qs/gas group 4-aligned (Muse: 26 / 78 blocks).
fn repack_iq3xxs_soa(src: &[u8], dst: &mut [u8], rows: usize, in_dim: usize) -> Result<(), String> {
    let nb = in_dim / 256;
    if in_dim % 256 != 0 || nb == 0 || nb % 2 != 0 {
        return Err(format!(
            "muse: IQ3_XXS in_dim {in_dim} needs an even number of 256-blocks for the SoA repack"
        ));
    }
    let row_bytes = nb * 98;
    if src.len() != rows * row_bytes || dst.len() != src.len() {
        return Err(format!(
            "muse: IQ3_XXS repack size mismatch (rows={rows} nb={nb} src={} dst={})",
            src.len(),
            dst.len()
        ));
    }
    for r in 0..rows {
        let s = &src[r * row_bytes..(r + 1) * row_bytes];
        let o = &mut dst[r * row_bytes..(r + 1) * row_bytes];
        for b in 0..nb {
            o[2 * b..2 * b + 2].copy_from_slice(&s[b * 98..b * 98 + 2]);
            o[2 * nb + 64 * b..2 * nb + 64 * b + 64]
                .copy_from_slice(&s[b * 98 + 2..b * 98 + 66]);
            o[66 * nb + 32 * b..66 * nb + 32 * b + 32]
                .copy_from_slice(&s[b * 98 + 66..b * 98 + 98]);
        }
    }
    Ok(())
}

/// Pack all eight projection/FFN matrices of one decoder layer into a single
/// device allocation (256-byte aligned slices) with the IQ lookup tables
/// appended once. One allocation per layer keeps VRAM from fragmenting (the
/// per-matrix version could fail to fit 31 layers on this 8 GiB card) and
/// makes each layer's weight upload a single transfer.
fn load_layer(
    vk: &Vulkan,
    g: &Gguf,
    ly: &MuseLayer,
    tbytes: &[u8],
) -> Result<(Vec<GMat>, Buffer), String> {
    let locs: [&MatLoc; 8] = [
        &ly.wq,
        &ly.wk,
        &ly.wv,
        &ly.wgate,
        &ly.wo,
        &ly.ffn_gate,
        &ly.ffn_up,
        &ly.ffn_down,
    ];
    let mut offs = [0usize; 8];
    let mut end = 0usize;
    for (i, loc) in locs.iter().enumerate() {
        offs[i] = end;
        let wbytes = loc
            .row_bytes
            .checked_mul(loc.out_dim)
            .ok_or("muse: matrix size overflow")?;
        end = (end + wbytes + 255) & !255usize;
    }
    let tab_off = end;
    let size = tab_off
        .checked_add(tbytes.len())
        .ok_or("muse: layer buffer overflow")?;
    let mut host = vec![0u8; size];
    let mut mats = Vec::with_capacity(8);
    for (i, loc) in locs.iter().enumerate() {
        let data = tensor_slice(g, loc)?;
        let wbytes = data.len();
        if loc.ty == GgmlType::IQ3_XXS {
            repack_iq3xxs_soa(
                data,
                &mut host[offs[i]..offs[i] + wbytes],
                loc.out_dim,
                loc.in_dim,
            )?;
        } else {
            host[offs[i]..offs[i] + wbytes].copy_from_slice(data);
        }
        let is_iq = iq_ty_code(loc.ty).is_some();
        mats.push(GMat {
            m: MatRef {
                off: offs[i] as u32,
                ty: loc.ty,
                in_dim: loc.in_dim as u32,
                out_dim: loc.out_dim as u32,
            },
            tab: if is_iq { (tab_off / 4) as u32 } else { 0 },
        });
    }
    host[tab_off..tab_off + tbytes.len()].copy_from_slice(tbytes);
    let buf = alloc_bytes(vk, size as u64)?;
    upload_bytes(vk, &buf, &host)?;
    Ok((mats, buf))
}

fn load_one(vk: &Vulkan, g: &Gguf, loc: &MatLoc) -> Result<(GMat, Buffer), String> {
    let data = tensor_slice(g, loc)?;
    let buf = alloc_bytes(vk, data.len() as u64)?;
    upload_bytes(vk, &buf, data)?;
    Ok((
        GMat {
            m: MatRef {
                off: 0,
                ty: loc.ty,
                in_dim: loc.in_dim as u32,
                out_dim: loc.out_dim as u32,
            },
            tab: 0,
        },
        buf,
    ))
}

/// Muse layer GEMVs: IQ3_XXS weights were SoA-repacked at load and use the
/// aligned `gemv_iq3_soa` kernel; everything else goes through the generic
/// dispatch (Q4_K wk/wv, Q5_K head, ...).
fn dispatch_muse_gemv(
    vk: &Vulkan,
    kernels: &FwdKernels,
    cmd: vk::CommandBuffer,
    set: vk::DescriptorSet,
    m: &MatRef,
    tab: u32,
) -> Result<(), String> {
    if m.ty == GgmlType::IQ3_XXS {
        let total = m.out_dim.div_ceil(16).max(1);
        let gx = total.min(2048).max(1);
        let gy = total.div_ceil(gx);
        kernels.gemv_iq3_soa.dispatch(
            vk,
            cmd,
            set,
            &push_u32s(&[m.off, m.in_dim, m.out_dim, tab]),
            [gx, gy, 1],
        );
        Ok(())
    } else {
        dispatch_gemv(vk, kernels, cmd, set, m, tab)
    }
}

fn set_for(
    vk: &Vulkan,
    k: &FwdKernels,
    mat: &GMat,
    w: &Buffer,
    x: &Buffer,
    o: &Buffer,
) -> vk::DescriptorSet {
    let kernel = match mat.m.ty {
        GgmlType::Q4_K if gemv_r4_on() => &k.gemv_q4k_r4,
        GgmlType::Q4_K => &k.gemv_q4k,
        GgmlType::Q5_K => &k.gemv_q5k,
        GgmlType::Q6_K => &k.gemv_q6k,
        GgmlType::Q8_0 => &k.gemv_q8k0,
        _ => &k.gemv_iq,
    };
    mk_set(vk, kernel, &[(w, 0), (x, 0), (o, 0)])
}

impl MuseGpu {
    pub(crate) fn open(
        g: &Gguf,
        p: &MuseParams,
        layers: &[MuseLayer],
        output: &MatLoc,
        ngl: usize,
        want_head: bool,
        max_ctx: usize,
        window: usize,
    ) -> Result<Self, String> {
        let ngl = ngl.min(layers.len());
        if ngl == 0 {
            return Err("ngl=0".into());
        }
        if p.hd != 128 {
            return Err(format!("GPU offload requires head_dim 128 (got {})", p.hd));
        }
        let max_ctx = max_ctx.max(1);
        let t0 = Instant::now();
        let vk = Vulkan::new()?;
        let kernels = FwdKernels::new(&vk)?;
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();

        let tw = inferdna2_gguf::iq_tables::table_words();
        let mut tbytes = vec![0u8; tw.len() * 4];
        for (i, w) in tw.iter().enumerate() {
            tbytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }

        let max_dim = p.hidden.max(p.q_dim).max(p.ffn);
        let xin = alloc_f32(&vk, max_dim as u64, true)?;
        let proj = alloc_f32(&vk, p.hidden as u64, true)?;
        let ffn_out = alloc_f32(&vk, p.hidden as u64, true)?;
        let logits = alloc_f32(&vk, p.vocab as u64, true)?;
        let kout = alloc_f32(&vk, p.kv_dim as u64, true)?;
        let vout = alloc_f32(&vk, p.kv_dim as u64, true)?;
        let rope = alloc_f32(&vk, p.hd as u64, true)?;
        let qh = alloc_f32(&vk, p.q_dim as u64, true)?;
        let kh = alloc_f32(&vk, p.kv_dim as u64, true)?;
        let vh = alloc_f32(&vk, p.kv_dim as u64, true)?;
        let gh = alloc_f32(&vk, p.q_dim as u64, true)?;
        let q = alloc_f32(&vk, p.q_dim as u64, false)?;
        let k = alloc_f32(&vk, p.kv_dim as u64, false)?;
        let v = alloc_f32(&vk, p.kv_dim as u64, false)?;
        let gate = alloc_f32(&vk, p.q_dim as u64, false)?;
        let attn = alloc_f32(&vk, p.q_dim as u64, false)?;
        let ffn_g = alloc_f32(&vk, p.ffn as u64, false)?;
        let ffn_u = alloc_f32(&vk, p.ffn as u64, false)?;
        let ffn_act = alloc_f32(&vk, p.ffn as u64, false)?;
        let set_silu = mk_set(
            &vk,
            &kernels.silu_mul,
            &[(&ffn_g, 0), (&ffn_u, 0), (&ffn_act, 0)],
        );

        let mut out_layers = Vec::with_capacity(ngl);
        let mut layer_err: Option<String> = None;
        let try_head = || -> Option<GpuHead> {
            match load_one(&vk, g, output) {
                Ok((m, b)) => {
                    let set = mk_set(&vk, &kernels.gemv_q5k, &[(&b, 0), (&xin, 0), (&logits, 0)]);
                    Some(GpuHead {
                        mat: m,
                        set,
                        _buf: b,
                    })
                }
                Err(e) => {
                    if std::env::var_os("INF_MUSE_GPU_DEBUG").is_some() {
                        eprintln!(
                            "[muse] GPU offload: head allocation failed ({e}); keeping head on CPU"
                        );
                    }
                    None
                }
            }
        };
        // Default/reserved splits (<= 32 layers) reserve the GPU head first so
        // that a tight VRAM budget keeps 31 + head (fast) instead of landing on
        // 31 + CPU head; max-layer requests (--ngl 40) fill layers first and
        // add the head only if room remains.
        let head_first = want_head && ngl <= 32;
        let mut head = if head_first { try_head() } else { None };
        for l in 0..ngl {
            let ly = &layers[l];
            let (mats, wbuf) = match load_layer(&vk, g, ly, &tbytes) {
                Ok(v) => v,
                Err(e) => {
                    if std::env::var_os("INF_MUSE_GPU_DEBUG").is_some() {
                        eprintln!("[muse] GPU offload: layer {l} allocation failed ({e}); using {l} layers");
                    }
                    layer_err = Some(e);
                    break;
                }
            };
            let mk = |i: usize, xb: &Buffer, ob: &Buffer| {
                set_for(&vk, &kernels, &mats[i], &wbuf, xb, ob)
            };
            let swa = ly.swa;
            let cache_len = if swa { window.min(max_ctx).max(1) } else { max_ctx };
            let kv_elems = (cache_len * p.n_kv * p.hd) as u64;
            let kcache = match alloc_f32(&vk, kv_elems, false) {
                Ok(b) => b,
                Err(e) => {
                    if std::env::var_os("INF_MUSE_GPU_DEBUG").is_some() {
                        eprintln!("[muse] GPU offload: layer {l} KV allocation failed ({e}); using {l} layers");
                    }
                    layer_err = Some(e);
                    break;
                }
            };
            let vcache = match alloc_f32(&vk, kv_elems, false) {
                Ok(b) => b,
                Err(e) => {
                    if std::env::var_os("INF_MUSE_GPU_DEBUG").is_some() {
                        eprintln!("[muse] GPU offload: layer {l} KV allocation failed ({e}); using {l} layers");
                    }
                    layer_err = Some(e);
                    break;
                }
            };
            let qw = alloc_f32(&vk, p.hd as u64, false)?;
            let kw = alloc_f32(&vk, p.hd as u64, false)?;
            let qwb = unsafe {
                std::slice::from_raw_parts(ly.q_norm.as_ptr() as *const u8, ly.q_norm.len() * 4)
            };
            let kwb = unsafe {
                std::slice::from_raw_parts(ly.k_norm.as_ptr() as *const u8, ly.k_norm.len() * 4)
            };
            upload_bytes(&vk, &qw, qwb)?;
            upload_bytes(&vk, &kw, kwb)?;
            // Layout: 0 wq, 1 wk, 2 wv, 3 wgate, 4 wo, 5 ffn_gate,
            // 6 ffn_up, 7 ffn_down.
            let set_q = mk(0, &xin, &q);
            let set_k = mk(1, &xin, &k);
            let set_v = mk(2, &xin, &v);
            let set_gate = mk(3, &xin, &gate);
            let set_wo = mk(4, &attn, &proj);
            let set_fg = mk(5, &xin, &ffn_g);
            let set_fu = mk(6, &xin, &ffn_u);
            let set_fd = mk(7, &ffn_act, &ffn_out);
            let set_kvprep = mk_set(
                &vk,
                &kernels.muse_qkprep,
                &[
                    (&q, 0), (&k, 0), (&v, 0), (&qw, 0), (&kw, 0), (&kcache, 0), (&vcache, 0),
                    (&rope, 0), (&kout, 0), (&vout, 0),
                ],
            );
            let set_attn = mk_set(
                &vk,
                &kernels.muse_attn,
                &[(&q, 0), (&gate, 0), (&kcache, 0), (&vcache, 0), (&attn, 0)],
            );
            let set_qh = mk(0, &xin, &qh);
            let set_kh = mk(1, &xin, &kh);
            let set_vh = mk(2, &xin, &vh);
            let set_gh = mk(3, &xin, &gh);
            let set_woh = mk(4, &xin, &proj);
            out_layers.push(GpuLayer {
                swa,
                cache_len,
                wq: mats[0],
                wk: mats[1],
                wv: mats[2],
                wgate: mats[3],
                wo: mats[4],
                ffn_gate: mats[5],
                ffn_up: mats[6],
                ffn_down: mats[7],
                set_q,
                set_k,
                set_v,
                set_gate,
                set_wo,
                set_fg,
                set_fu,
                set_fd,
                set_kvprep,
                set_attn,
                set_qh,
                set_kh,
                set_vh,
                set_gh,
                set_woh,
                _bufs: vec![wbuf, kcache, vcache, qw, kw],
            });
        }

        if want_head && head.is_none() && !head_first && layer_err.is_none() {
            head = try_head();
        }
        if out_layers.is_empty() && head.is_none() {
            return Err(layer_err.unwrap_or_else(|| "no GPU layers or head fit".into()));
        }

        let xin_p = unsafe { vk.map_raw(&xin) as *mut f32 };
        let proj_p = unsafe { vk.map_raw(&proj) as *mut f32 };
        let ffn_out_p = unsafe { vk.map_raw(&ffn_out) as *mut f32 };
        let logits_p = unsafe { vk.map_raw(&logits) as *mut f32 };
        let kout_p = unsafe { vk.map_raw(&kout) as *mut f32 };
        let vout_p = unsafe { vk.map_raw(&vout) as *mut f32 };
        let rope_p = unsafe { vk.map_raw(&rope) as *mut f32 };
        let qh_p = unsafe { vk.map_raw(&qh) as *mut f32 };
        let kh_p = unsafe { vk.map_raw(&kh) as *mut f32 };
        let vh_p = unsafe { vk.map_raw(&vh) as *mut f32 };
        let gh_p = unsafe { vk.map_raw(&gh) as *mut f32 };
        let gpu = Self {
            vk,
            kernels,
            cmd,
            fence,
            layers: out_layers,
            head,
            ffn: p.ffn,
            n_heads: p.n_heads,
            n_kv: p.n_kv,
            hd: p.hd,
            eps_bits: p.eps.to_bits(),
            max_ctx,
            xin,
            proj,
            ffn_out,
            logits,
            kout,
            vout,
            rope,
            qh,
            kh,
            vh,
            gh,
            q,
            k,
            v,
            gate,
            attn,
            ffn_g,
            ffn_u,
            ffn_act,
            set_silu,
            xin_p,
            proj_p,
            ffn_out_p,
            logits_p,
            kout_p,
            vout_p,
            rope_p,
            qh_p,
            kh_p,
            vh_p,
            gh_p,
        };
        if std::env::var_os("INF_MUSE_GPU_PROF").is_some() {
            eprintln!(
                "[muse] GPU offload loaded in {:.0} ms ({} layers, head={}, requested {})",
                t0.elapsed().as_secs_f64() * 1000.0,
                gpu.layers.len(),
                gpu.has_head(),
                ngl
            );
        }
        Ok(gpu)
    }

    pub(crate) fn ngl(&self) -> usize {
        self.layers.len()
    }

    pub(crate) fn has_head(&self) -> bool {
        self.head.is_some()
    }

    fn write_x(&self, data: &[f32]) {
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), self.xin_p, data.len());
        }
    }

    fn read_buf(&self, src: *const f32, dst: &mut [f32]) {
        unsafe {
            std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len());
        }
    }

    fn submit(&self) {
        self.vk.end_cmd(self.cmd);
        self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
    }

    /// One submit for layer `l`: q/k/v/gate projections -> QK-norm/RoPE/KV
    /// write -> GPU causal GQA/SWA attention (+ sigmoid gate) -> `wo`.
    /// The host receives only `proj` and the post-norm/rope K + raw V rows
    /// (`kout`/`vout`) needed to keep the host KV cache canonical.
    pub(crate) fn qkv_attn_wo(
        &self,
        l: usize,
        x: &[f32],
        pos: usize,
        rope_cs: &[f32],
        proj: &mut [f32],
        kout: &mut [f32],
        vout: &mut [f32],
    ) -> Result<(), String> {
        let ly = &self.layers[l];
        self.write_x(x);
        unsafe {
            let n = rope_cs.len().min(self.hd);
            std::ptr::copy_nonoverlapping(rope_cs.as_ptr(), self.rope_p, n);
        }
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        for (set, mat) in [
            (&ly.set_q, &ly.wq),
            (&ly.set_gate, &ly.wgate),
            (&ly.set_k, &ly.wk),
            (&ly.set_v, &ly.wv),
        ] {
            dispatch_muse_gemv(&self.vk, &self.kernels, self.cmd, *set, &mat.m, mat.tab)?;
        }
        barrier(&self.vk, self.cmd);
        let ring = if ly.swa { 1u32 } else { 0u32 };
        let swa = ring;
        self.kernels.muse_qkprep.dispatch(
            &self.vk,
            self.cmd,
            ly.set_kvprep,
            &push_u32s(&[
                pos as u32,
                self.n_heads as u32,
                self.n_kv as u32,
                self.hd as u32,
                ly.cache_len as u32,
                ring,
                swa,
                self.eps_bits,
            ]),
            [(self.n_heads + self.n_kv) as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        self.kernels.muse_attn.dispatch(
            &self.vk,
            self.cmd,
            ly.set_attn,
            &push_u32s(&[
                pos as u32,
                self.n_heads as u32,
                self.n_kv as u32,
                self.hd as u32,
                ly.cache_len as u32,
                ring,
                swa,
            ]),
            [self.n_heads as u32, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            ly.set_wo,
            &ly.wo.m,
            ly.wo.tab,
        )?;
        self.submit();
        self.read_buf(self.proj_p, proj);
        self.read_buf(self.kout_p, kout);
        self.read_buf(self.vout_p, vout);
        Ok(())
    }

    /// Host-attention path (short contexts, parity): q/k/v/gate projections
    /// into host-visible buffers; qk-norm/RoPE/attention/`wo` stay on the host.
    pub(crate) fn qkv_host(
        &self,
        l: usize,
        x: &[f32],
        q: &mut [f32],
        k: &mut [f32],
        v: &mut [f32],
        gate: &mut [f32],
    ) -> Result<(), String> {
        let ly = &self.layers[l];
        self.write_x(x);
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        for (set, mat) in [
            (&ly.set_qh, &ly.wq),
            (&ly.set_gh, &ly.wgate),
            (&ly.set_kh, &ly.wk),
            (&ly.set_vh, &ly.wv),
        ] {
            dispatch_muse_gemv(&self.vk, &self.kernels, self.cmd, *set, &mat.m, mat.tab)?;
        }
        self.submit();
        self.read_buf(self.qh_p, q);
        self.read_buf(self.gh_p, gate);
        self.read_buf(self.kh_p, k);
        self.read_buf(self.vh_p, v);
        Ok(())
    }

    /// `wo` projection from a host gated-attention result (short-context path).
    pub(crate) fn wo_host(&self, l: usize, attn: &[f32], proj: &mut [f32]) -> Result<(), String> {
        let ly = &self.layers[l];
        self.write_x(attn);
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            ly.set_woh,
            &ly.wo.m,
            ly.wo.tab,
        )?;
        self.submit();
        self.read_buf(self.proj_p, proj);
        Ok(())
    }

    /// Upload host KV tokens `[from, pos)` for all offloaded layers in one
    /// staging buffer and one transfer submit. `kc`/`vc` are the full host
    /// caches `[n_layer][n_kv][max_ctx][hd]`.
    ///
    /// `from` is the first token the VRAM caches lack: 0 after prefill/restore
    /// (full prefix), or `gpu_kv_pos` after speculative verify so only the
    /// accepted draft rows are uploaded. SWA layers additionally cap the start
    /// at `pos + 1 - cache_len` (the oldest token the next attention reads);
    /// tokens are staged in token order and copied to destination ring slots
    /// (up to two contiguous runs, wrapping at `cache_len`). The slot for the
    /// current token (`pos % cache_len`) is written by `muse_qkprep`. Full
    /// layers copy `[from, pos)` contiguously. No-op when `from >= pos`.
    pub(crate) fn upload_kv_all(
        &self,
        kc: &[f32],
        vc: &[f32],
        from: usize,
        pos: usize,
    ) -> Result<(), String> {
        let hd = self.hd;
        let nkv = self.n_kv;
        let max_ctx = self.max_ctx;
        let row = nkv * hd;
        let l_len = nkv * max_ctx * hd;
        let ngl = self.layers.len();
        // Per layer: (layer, first token t, active token count, destination
        // ranges (dst_slot, slot_count, staging_token_offset)).
        let mut plan: Vec<(usize, usize, usize, Vec<(usize, usize, usize)>)> =
            Vec::with_capacity(ngl);
        let mut total_floats = 0usize;
        for l in 0..ngl {
            let ly = &self.layers[l];
            let cl = ly.cache_len;
            let start = if ly.swa {
                (pos + 1).saturating_sub(cl)
            } else {
                0
            };
            let from_eff = from.max(start).min(pos);
            let active = pos - from_eff;
            if active == 0 {
                continue;
            }
            let ranges: Vec<(usize, usize, usize)> = if ly.swa {
                let mut r = Vec::with_capacity(2);
                let mut t = from_eff;
                while t < pos {
                    let slot = t % cl;
                    let run = (cl - slot).min(pos - t);
                    r.push((slot, run, t - from_eff));
                    t += run;
                }
                r
            } else {
                vec![(from_eff, active, 0)]
            };
            total_floats += active * row;
            plan.push((l, from_eff, active, ranges));
        }
        if total_floats == 0 {
            return Ok(());
        }
        let k_bytes = total_floats * 4;
        let total_bytes = k_bytes * 2;
        let staging = self.vk.create_buffer(
            total_bytes as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
        let mut kcopies: Vec<(usize, u64, u64, u64)> = Vec::new();
        let mut vcopies: Vec<(usize, u64, u64, u64)> = Vec::new();
        let mut flat = 0usize;
        unsafe {
            let base = self.vk.map_raw(&staging) as *mut u8;
            for (l, start, active, ranges) in &plan {
                let l = *l;
                let kb = flat * 4;
                let vb = k_bytes + flat * 4;
                for ti in 0..*active {
                    let t = *start + ti;
                    for kvh in 0..nkv {
                        let src = l * l_len + (kvh * max_ctx + t) * hd;
                        let dst = (ti * row + kvh * hd) * 4;
                        std::ptr::copy_nonoverlapping(
                            kc.as_ptr().add(src) as *const u8,
                            base.add(kb + dst),
                            hd * 4,
                        );
                        std::ptr::copy_nonoverlapping(
                            vc.as_ptr().add(src) as *const u8,
                            base.add(vb + dst),
                            hd * 4,
                        );
                    }
                }
                for &(slot, count, tok) in ranges {
                    let dst = (slot * row) as u64 * 4;
                    let so = (tok * row) as u64 * 4;
                    let len = (count * row) as u64 * 4;
                    kcopies.push((l, dst, kb as u64 + so, len));
                    vcopies.push((l, dst, vb as u64 + so, len));
                }
                flat += *active * row;
            }
            self.vk.unmap(&staging);
        }
        let pool = self.vk.create_command_pool(self.vk.transfer.family);
        let cmd = self.vk.allocate_command_buffers(pool, 1)[0];
        let fence = self.vk.create_fence();
        self.vk.reset_cmd(cmd);
        self.vk.begin_cmd(cmd);
        for &(l, dst_off, src_off, size) in &kcopies {
            let dst = self.layers[l]._bufs[1].buffer;
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    staging.buffer,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: dst_off,
                        size,
                    }],
                );
            }
        }
        for &(l, dst_off, src_off, size) in &vcopies {
            let dst = self.layers[l]._bufs[2].buffer;
            unsafe {
                self.vk.device.cmd_copy_buffer(
                    cmd,
                    staging.buffer,
                    dst,
                    &[vk::BufferCopy {
                        src_offset: src_off,
                        dst_offset: dst_off,
                        size,
                    }],
                );
            }
        }
        self.vk.end_cmd(cmd);
        self.vk.submit_wait(self.vk.transfer.handle, cmd, fence);
        unsafe {
            self.vk.device.destroy_fence(fence, None);
            self.vk.device.destroy_command_pool(pool, None);
        }
        self.vk.destroy_buffer(staging);
        Ok(())
    }

    /// gate/up -> SiLU*up -> down for layer `l`, from the host FFN-normed input.
    pub(crate) fn ffn(&self, l: usize, x: &[f32], down: &mut [f32]) -> Result<(), String> {
        let ly = &self.layers[l];
        self.write_x(x);
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            ly.set_fg,
            &ly.ffn_gate.m,
            ly.ffn_gate.tab,
        )?;
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            ly.set_fu,
            &ly.ffn_up.m,
            ly.ffn_up.tab,
        )?;
        barrier(&self.vk, self.cmd);
        self.kernels.silu_mul.dispatch(
            &self.vk,
            self.cmd,
            self.set_silu,
            &push_u32s(&[self.ffn as u32]),
            [(self.ffn as u32 + 63) / 64, 1, 1],
        );
        barrier(&self.vk, self.cmd);
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            ly.set_fd,
            &ly.ffn_down.m,
            ly.ffn_down.tab,
        )?;
        self.submit();
        self.read_buf(self.ffn_out_p, down);
        Ok(())
    }

    /// Q5_K LM head from the host output-normed hidden vector.
    pub(crate) fn head(&self, x: &[f32], logits: &mut [f32]) -> Result<(), String> {
        let h = self.head.as_ref().ok_or("muse: GPU head not loaded")?;
        self.write_x(x);
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        dispatch_muse_gemv(
            &self.vk,
            &self.kernels,
            self.cmd,
            h.set,
            &h.mat.m,
            h.mat.tab,
        )?;
        self.submit();
        self.read_buf(self.logits_p, logits);
        Ok(())
    }
}

impl Drop for MuseGpu {
    fn drop(&mut self) {
        unsafe {
            for b in [
                &self.xin,
                &self.proj,
                &self.ffn_out,
                &self.logits,
                &self.kout,
                &self.vout,
                &self.rope,
                &self.qh,
                &self.kh,
                &self.vh,
                &self.gh,
            ] {
                self.vk.unmap(b);
            }
        }
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::muse_gpu::GMat;
    use std::time::Instant;

    #[test]
    #[ignore]
    fn muse_gemv_bench() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        let tw = inferdna2_gguf::iq_tables::table_words();
        let mut tbytes = vec![0u8; tw.len() * 4];
        for (i, w) in tw.iter().enumerate() {
            tbytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let cases: &[(&str, GgmlType, usize, usize)] = &[
            ("IQ3_XXS ffn gate/up 19968x6656", GgmlType::IQ3_XXS, 19968, 6656),
            ("IQ3_XXS ffn down 6656x19968", GgmlType::IQ3_XXS, 6656, 19968),
            ("IQ3_XXS wq 4096x6656", GgmlType::IQ3_XXS, 4096, 6656),
            ("Q4_K ffn gate/up 19968x6656", GgmlType::Q4_K, 19968, 6656),
            ("Q5_K ffn gate/up 19968x6656", GgmlType::Q5_K, 19968, 6656),
            ("Q4_K wk 256x6656", GgmlType::Q4_K, 256, 6656),
            ("Q8_0 12288x2048", GgmlType::Q8_0, 12288, 2048),
            ("Q8_0 4096x2048", GgmlType::Q8_0, 4096, 2048),
            ("BF16 2048x2048", GgmlType::BF16, 2048, 2048),
            ("Q6_K 2048x4096", GgmlType::Q6_K, 2048, 4096),
            ("Q6_K 2048x2048", GgmlType::Q6_K, 2048, 2048),
            ("IQ4_XS 12288x2048", GgmlType::IQ4_XS, 12288, 2048),
            ("IQ4_XS 2048x4096", GgmlType::IQ4_XS, 2048, 4096),
            ("IQ2_S gate/up 1024x2048", GgmlType::IQ2_S, 1024, 2048),
            ("IQ3_S gate/up 1024x2048", GgmlType::IQ3_S, 1024, 2048),
            ("IQ3_XXS gate/up 1024x2048", GgmlType::IQ3_XXS, 1024, 2048),
            ("IQ2_S down 2048x512", GgmlType::IQ2_S, 2048, 512),
            ("IQ3_S down 2048x512", GgmlType::IQ3_S, 2048, 512),
            ("IQ3_XXS down 2048x512", GgmlType::IQ3_XXS, 2048, 512),
            ("Q8_0 gate/up 512x2048", GgmlType::Q8_0, 512, 2048),
            ("Q8_0 down 2048x512", GgmlType::Q8_0, 2048, 512),
            ("Q4_K qkv 12288x2048", GgmlType::Q4_K, 12288, 2048),
            ("Q5_K qkv 12288x2048", GgmlType::Q5_K, 12288, 2048),
            ("IQ4_XS qkv 12288x2048", GgmlType::IQ4_XS, 12288, 2048),
            ("Q6_K out 2048x4096", GgmlType::Q6_K, 2048, 4096),
            ("Q5_K out 2048x4096", GgmlType::Q5_K, 2048, 4096),
            ("Q4_K out 2048x4096", GgmlType::Q4_K, 2048, 4096),
            ("BF16 ba 64x2048", GgmlType::BF16, 64, 2048),
            ("Q8_0 mhc down 260x8192", GgmlType::Q8_0, 260, 8192),
            ("Q8_0 mhc up 8192x256", GgmlType::Q8_0, 8192, 256),
            ("Q5_K head 202048x6656", GgmlType::Q5_K, 202048, 6656),
        ];
        for &(name, ty, out_dim, in_dim) in cases {
            let (be, bb) = ty.block_layout().expect("layout");
            let row_bytes = (in_dim as u64 / be) * bb;
            let wbytes = row_bytes * out_dim as u64;
            let is_iq = iq_ty_code(ty).is_some();
            let (size, tab_word) = if is_iq {
                let tab_off = (wbytes + 3) & !3u64;
                (tab_off + tbytes.len() as u64, (tab_off / 4) as u32)
            } else {
                (wbytes, 0u32)
            };
            let mut wdata = vec![0u8; size as usize];
            if is_iq {
                let off = ((wbytes + 3) & !3u64) as usize;
                wdata[off..off + tbytes.len()].copy_from_slice(&tbytes);
            }
            for i in (0..wdata.len()).step_by(97) {
                wdata[i] = (i as u8).wrapping_mul(37).wrapping_add(11);
            }
            // INF_MUSE_GPU_BENCH_SOA=1: repack IQ3_XXS rows into the Muse SoA
            // layout and time gemv_iq3_soa instead of the generic raw-layout
            // kernel (use on the post-swap GPU to see the new bandwidth).
            let soa = ty == GgmlType::IQ3_XXS
                && std::env::var("INF_MUSE_GPU_BENCH_SOA")
                    .map(|v| v != "0")
                    .unwrap_or(false);
            if soa {
                let mut rep = vec![0u8; wbytes as usize];
                repack_iq3xxs_soa(&wdata[..wbytes as usize], &mut rep, out_dim, in_dim)
                    .expect("repack");
                wdata[..wbytes as usize].copy_from_slice(&rep);
            }
            let w = alloc_bytes(&vk, size).expect("alloc w");
            upload_bytes(&vk, &w, &wdata).expect("upload");
            drop(wdata);
            let x = alloc_f32(&vk, in_dim as u64, true).expect("x");
            let o = alloc_f32(&vk, out_dim as u64, true).expect("o");
            unsafe {
                let p = vk.map_raw(&x) as *mut f32;
                for i in 0..in_dim {
                    *p.add(i) = ((i % 7) as f32 - 3.0) * 0.01;
                }
                vk.unmap(&x);
            }
            let gm = GMat {
                m: MatRef { off: 0, ty, in_dim: in_dim as u32, out_dim: out_dim as u32 },
                tab: tab_word,
            };
            let set = if soa {
                mk_set(&vk, &kernels.gemv_iq3_soa, &[(&w, 0), (&x, 0), (&o, 0)])
            } else {
                set_for(&vk, &kernels, &gm, &w, &x, &o)
            };
            let issue = || {
                if soa {
                    let total = (out_dim as u32).div_ceil(16).max(1);
                    let gx = total.min(2048).max(1);
                    let gy = total.div_ceil(gx);
                    kernels.gemv_iq3_soa.dispatch(
                        &vk,
                        cmd,
                        set,
                        &push_u32s(&[0, in_dim as u32, out_dim as u32, tab_word]),
                        [gx, gy, 1],
                    );
                } else {
                    dispatch_gemv(&vk, &kernels, cmd, set, &gm.m, gm.tab)
                        .expect("dispatch");
                }
            };
            // INF_MUSE_GPU_BENCH_BURST=N: issue N dispatches per submit so
            // small kernels are timed without one submit_wait (~54 us) each.
            let burst: usize = std::env::var("INF_MUSE_GPU_BENCH_BURST")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1)
                .max(1);
            let n = std::env::var("INF_MUSE_GPU_BENCH_N")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(if wbytes > 100_000_000 { 12 } else { 40 });
            let n = if burst > 1 { n.max(burst * 4) } else { n };
            let batches = n.div_ceil(burst);
            let mut total = 0f64;
            let mut measured = 0usize;
            for b in 0..batches {
                let cnt = burst.min(n - b * burst);
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                for _ in 0..cnt {
                    issue();
                }
                vk.end_cmd(cmd);
                let t = Instant::now();
                vk.submit_wait(vk.compute.handle, cmd, fence);
                if b >= 2 {
                    total += t.elapsed().as_secs_f64();
                    measured += cnt;
                }
            }
            let per = total / measured.max(1) as f64;
            println!("{name}: {:.3} ms/gemv, {:.1} GB/s", per * 1000.0, wbytes as f64 / per / 1e9);
        }
    }

    /// SoA-repacked IQ3_XXS (`gemv_iq3_soa`) must be bit-identical to the
    /// generic raw-layout IQ3_XXS path for every Muse shape (in_dim 4096/6656/
    /// 19968, all even block counts) and arbitrary finite weights.
    #[test]
    #[ignore]
    fn muse_iq3_soa_matches_generic() {
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        let tw = inferdna2_gguf::iq_tables::table_words();
        let mut tbytes = vec![0u8; tw.len() * 4];
        for (i, w) in tw.iter().enumerate() {
            tbytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        for &(rows, in_dim) in &[(128usize, 6656usize), (128, 19968), (64, 4096), (128, 1024)] {
            let nb = in_dim / 256;
            let rb = nb * 98;
            let wbytes = rows * rb;
            let mut raw = vec![0u8; wbytes];
            for (i, b) in raw.iter_mut().enumerate() {
                *b = (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8;
            }
            for r in 0..rows {
                for blk in 0..nb {
                    let p = r * rb + blk * 98;
                    raw[p] = 0;
                    raw[p + 1] = 0x3c; // f16 1.0 -> finite finite dot products
                }
            }
            let mut soa = vec![0u8; wbytes];
            repack_iq3xxs_soa(&raw, &mut soa, rows, in_dim).expect("repack");
            let x = alloc_f32(&vk, in_dim as u64, true).expect("x");
            unsafe {
                let p = vk.map_raw(&x) as *mut f32;
                for i in 0..in_dim {
                    *p.add(i) = ((i * 7 + 3) % 17) as f32 * 0.1 - 0.8;
                }
                vk.unmap(&x);
            }
            let make = |data: &[u8]| -> Buffer {
                let mut wd = vec![0u8; wbytes + tbytes.len()];
                wd[..wbytes].copy_from_slice(data);
                wd[wbytes..].copy_from_slice(&tbytes);
                let w = alloc_bytes(&vk, wd.len() as u64).expect("w");
                upload_bytes(&vk, &w, &wd).expect("upload");
                w
            };
            let wg = make(&raw);
            let ws = make(&soa);
            let og = alloc_f32(&vk, rows as u64, true).expect("o");
            let os = alloc_f32(&vk, rows as u64, true).expect("o2");
            let gm = GMat {
                m: MatRef { off: 0, ty: GgmlType::IQ3_XXS, in_dim: in_dim as u32, out_dim: rows as u32 },
                tab: (wbytes / 4) as u32,
            };
            let run = |w: &Buffer, o: &Buffer, soa: bool| -> Vec<f32> {
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                if soa {
                    let total = (rows as u32).div_ceil(16).max(1);
                    let gx = total.min(2048).max(1);
                    let gy = total.div_ceil(gx);
                    let set = mk_set(&vk, &kernels.gemv_iq3_soa, &[(w, 0), (&x, 0), (o, 0)]);
                    kernels.gemv_iq3_soa.dispatch(
                        &vk,
                        cmd,
                        set,
                        &push_u32s(&[0, in_dim as u32, rows as u32, gm.tab]),
                        [gx, gy, 1],
                    );
                } else {
                    let set = set_for(&vk, &kernels, &gm, w, &x, o);
                    dispatch_gemv(&vk, &kernels, cmd, set, &gm.m, gm.tab).expect("dispatch");
                }
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
                let mut v = vec![0f32; rows];
                unsafe {
                    let p = vk.map_raw(o) as *const f32;
                    std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), rows);
                    vk.unmap(o);
                }
                v
            };
            let a = run(&wg, &og, false);
            let b = run(&ws, &os, true);
            let mut md = 0f32;
            let mut exact = true;
            for i in 0..rows {
                let d = (a[i] - b[i]).abs();
                if d != 0.0 {
                    exact = false;
                }
                md = md.max(d);
            }
            let mism: Vec<usize> = (0..rows).filter(|&i| a[i] != b[i]).collect();
            let first: Vec<(usize, f32, f32)> = mism.iter().take(4).map(|&i| (i, a[i], b[i])).collect();
            println!(
                "soa-check rows={rows} in={in_dim}: exact={exact} max_diff={md:e} mism_rows={} first={:?}",
                mism.len(),
                first
            );
            assert!(exact, "SoA kernel differs from generic at rows={rows} in={in_dim}: max_diff={md:e}");
        }
    }

    /// Qwen4 MoE kernel timing (IQ3_S gate/up + shared Q8_0 + down), old path
    /// vs round-104 fused kernels, burst so per-layer GPU time is measured
    /// without a submit wait per kernel.
    #[test]
    #[ignore]
    fn qwen4_moe_kernels_bench() {
        use crate::dispatch_gemv_iq_batch;
        let vk = Vulkan::new().expect("vk");
        let kernels = FwdKernels::new(&vk).expect("kernels");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        let tw = inferdna2_gguf::iq_tables::table_words();
        let mut tbytes = vec![0u8; tw.len() * 4];
        for (i, w) in tw.iter().enumerate() {
            tbytes[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        let hidden = 2048usize;
        let ff = 512usize;
        let nexp = 8usize;
        // IQ3_S: 110 B per 256-value block; gate/up rows = ff (hidden=2048 ->
        // 8 blocks), down rows = hidden (ff=512 -> 2 blocks).
        let gate_b = ff * (hidden / 256) * 110;
        let down_b = hidden * (ff / 256) * 110;
        let stride = gate_b * 2 + down_b;
        let wbytes = stride * nexp;
        let mut wdata = vec![0u8; wbytes];
        for (i, b) in wdata.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37).wrapping_add(11) & 0xFF) as u8;
        }
        for p in (0..wbytes).step_by(110) {
            wdata[p] = 0x00;
            wdata[p + 1] = 0x3c; // f16 1.0 scale
        }
        let tab_off = (wbytes + 3) & !3usize;
        let tab_word = (tab_off / 4) as u32;
        let mut wfull = vec![0u8; tab_off as usize + tbytes.len()];
        wfull[..wbytes].copy_from_slice(&wdata);
        wfull[tab_off as usize..].copy_from_slice(&tbytes);
        let w = alloc_bytes(&vk, wfull.len() as u64).expect("w");
        upload_bytes(&vk, &w, &wfull).expect("upload w");
        // Shared Q8_0: gate [ff, hidden], up [ff, hidden], down [hidden, ff].
        let q8_gu = ff * (hidden / 32) * 34;
        let q8_d = hidden * (ff / 32) * 34;
        let sbytes = 2 * q8_gu + q8_d;
        let mut sdata = vec![0u8; sbytes];
        for (i, b) in sdata.iter_mut().enumerate() {
            *b = (i.wrapping_mul(29).wrapping_add(7) & 0xFF) as u8;
        }
        for p in (0..sbytes).step_by(34) {
            sdata[p] = 0x00;
            sdata[p + 1] = 0x3c;
        }
        let sw = alloc_bytes(&vk, sbytes as u64).expect("sw");
        upload_bytes(&vk, &sw, &sdata).expect("upload sw");
        // X/O: same layout/size class as Qwen4 (X 9*8192, O 20*12288 f32).
        let xin = alloc_f32(&vk, hidden as u64, true).expect("xin");
        let xbuf = alloc_f32(&vk, (9 * 8192) as u64, true).expect("xbuf");
        let obuf = alloc_f32(&vk, (20 * 12288) as u64, true).expect("obuf");
        for (name, b, n) in [("xin", &xin, hidden), ("xbuf", &xbuf, 9 * 8192), ("obuf", &obuf, 20 * 12288)] {
            unsafe {
                let p = vk.map_raw(b) as *mut f32;
                for i in 0..n {
                    *p.add(i) = ((i + name.len()) % 11) as f32 * 0.01 - 0.05;
                }
                vk.unmap(b);
            }
        }
        let g_old = mk_set(&vk, &kernels.gemv_iq_batch, &[(&w, 0), (&xin, 0), (&obuf, 0)]);
        let g_fused = mk_set(&vk, &kernels.gemv_iq_gateup, &[(&w, 0), (&xin, 0), (&xbuf, 0)]);
        let silu = mk_set(&vk, &kernels.silu_mul_multi, &[(&obuf, 0), (&xbuf, 0)]);
        let sg_old = mk_set(&vk, &kernels.gemv_q8k0, &[(&sw, 0), (&xin, 0), (&obuf, (16 * 12288 * 4) as u64)]);
        let su_old = mk_set(&vk, &kernels.gemv_q8k0, &[(&sw, 0), (&xin, 0), (&obuf, (17 * 12288 * 4) as u64)]);
        let su_fused = mk_set(
            &vk,
            &kernels.gemv_q8_gateup,
            &[(&sw, 0), (&xin, 0), (&xbuf, (8 * 8192 * 4) as u64)],
        );
        let d_old = mk_set(&vk, &kernels.gemv_iq_batch, &[(&w, 0), (&xbuf, 0), (&obuf, 0)]);
        let d8 = mk_set(&vk, &kernels.gemv_iq_down8, &[(&w, 0), (&xbuf, 0), (&obuf, 0)]);
        let sd_old = mk_set(
            &vk,
            &kernels.gemv_q8k0,
            &[(&sw, 0), (&xbuf, (8 * 8192 * 4) as u64), (&obuf, (8 * 12288 * 4) as u64)],
        );
        let w_offs: [u32; 8] = std::array::from_fn(|k| (k as u64 * stride as u64) as u32);
        let w_offs_d: [u32; 8] =
            std::array::from_fn(|k| (k as u64 * stride as u64 + 2 * gate_b as u64) as u32);
        let burst = 20usize;
        let mut run = |name: &str, issue: &dyn Fn()| {
            for _ in 0..2 {
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                for _ in 0..burst {
                    issue();
                }
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
            }
            let t = Instant::now();
            for _ in 0..4 {
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                for _ in 0..burst {
                    issue();
                }
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
            }
            let per = t.elapsed().as_secs_f64() / (4 * burst) as f64;
            println!("{name}: {:.4} ms/layer", per * 1000.0);
        };
        // Old routed gate/up: batch (out=1024) + silu_mul_multi.
        run("old routed gate/up+silu", &|| {
            let mut pc = [0u32; 17];
            pc[..8].copy_from_slice(&w_offs);
            pc[8..].copy_from_slice(&[hidden as u32, (2 * ff) as u32, 3, tab_word, 0, 0, 0, 12288, nexp as u32]);
            kernels.gemv_iq_batch.dispatch(&vk, cmd, g_old, &push_u32s(&pc), [128, 1, nexp as u32]);
            kernels.silu_mul_multi.dispatch(&vk, cmd, silu, &push_u32s(&[ff as u32]), [8, 9, 1]);
        });
        // Fused routed gate/up+SwiGLU.
        run("fused routed gate/up", &|| {
            let mut pc = [0u32; 16];
            pc[..8].copy_from_slice(&w_offs);
            pc[8..].copy_from_slice(&[gate_b as u32, hidden as u32, ff as u32, 3, tab_word, 0, 8192, nexp as u32]);
            kernels.gemv_iq_gateup.dispatch(&vk, cmd, g_fused, &push_u32s(&pc), [64, 1, nexp as u32]);
        });
        // Old shared Q8_0 gate/up (2 GEMVs) vs fused.
        run("old shared gate/up", &|| {
            dispatch_gemv(&vk, &kernels, cmd, sg_old, &MatRef { off: 0, ty: GgmlType::Q8_0, in_dim: hidden as u32, out_dim: ff as u32 }, 0).unwrap();
            dispatch_gemv(&vk, &kernels, cmd, su_old, &MatRef { off: q8_gu as u32, ty: GgmlType::Q8_0, in_dim: hidden as u32, out_dim: ff as u32 }, 0).unwrap();
        });
        run("fused shared gate/up", &|| {
            kernels.gemv_q8_gateup.dispatch(&vk, cmd, su_fused, &push_u32s(&[0, q8_gu as u32, hidden as u32, ff as u32]), [ff as u32, 1, 1]);
        });
        // Routed down batch.
        run("routed down batch", &|| {
            dispatch_gemv_iq_batch(&vk, &kernels, cmd, d_old, ff as u32, hidden as u32, 3, tab_word, &w_offs_d, nexp as u32, 0, 2048, 0, 12288).unwrap();
        });
        run("routed down 8-row", &|| {
            let mut pc = [0u32; 17];
            pc[..8].copy_from_slice(&w_offs_d);
            pc[8..].copy_from_slice(&[ff as u32, hidden as u32, 3, tab_word, 0, 2048, 0, 12288, nexp as u32]);
            kernels.gemv_iq_down8.dispatch(&vk, cmd, d8, &push_u32s(&pc), [(hidden as u32).div_ceil(64).max(1), 1, nexp as u32]);
        });
        // Shared down Q8_0.
        run("shared down", &|| {
            dispatch_gemv(&vk, &kernels, cmd, sd_old, &MatRef { off: (2 * q8_gu) as u32, ty: GgmlType::Q8_0, in_dim: ff as u32, out_dim: hidden as u32 }, 0).unwrap();
        });
    }
}
