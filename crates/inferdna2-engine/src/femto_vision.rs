//! CPU vision tower for Inkling-2 (`inkling2v` mmproj GGUF, projector type
//! `inkling2v`, used by `femto-mini-1.0_26B` / `inkling2_loop`).
//!
//! Graph (23-layer ViT + 2-layer spatial merger, see
//! `tools/ref/scan_work/magnitude/inference/engine/families/inkling2/src/projector.rs`
//! and `family.rs` for the reference description):
//! 1. RGB -> `patch_budget_size` (patch 20, merge 2, max 1024 patches = 256
//!    merged cells) -> bicubic (PIL a=-0.5, scale-aware antialias) resize ->
//!    normalize (mean/std from mmproj) -> 20x20 patches in 2x2 cell-major order.
//! 2. Linear patch embed `[N][1200] @ v.patch_embd.weight` (F32,
//!    `[20,20,3,1024]`, memory `[1024][3][20][20]`) + bilinearly sampled
//!    32x32 `v.position_embd.weight`; prepend CLS = `v.class_embd +
//!    v.class_position_embd.weight` at row 0; apply `v.pre_ln` LayerNorm.
//! 3. 23 blocks: LayerNorm(ln1) -> Q/K/V (+bias) -> 2D axial RoPE (base 10000,
//!    1-indexed `[col+1, row+1]`, CLS `[0,0]`, first half of each head rotates
//!    by column, second half by row) -> full non-causal attention (16 heads x
//!    64, scale 1/8) -> attn_out (+bias) -> LayerScale(ls1) residual ->
//!    LayerNorm(ln2) -> ffn_up (+bias) -> GELU(erf) -> ffn_down (+bias) ->
//!    LayerScale(ls2) residual.
//! 4. Slice off CLS, concatenate each 2x2 group of 4 consecutive patch rows
//!    (`[n_out][4096]`), then `mm.1.weight` (Q8_0, 4096->4096) -> GELU(erf) ->
//!    `mm.2.weight` (Q8_0, 4096->2304) returns raw projected rows. The text
//!    decoder's `token_embd_norm` is text-only, so media rows bypass it.

use std::path::Path;

use inferdna2_gguf::{Gguf, GgmlType};

use crate::muse_vision::{VisionEmbeddings, load_image_rgb};

/// Inkling-2 image markers emitted by the GGUF chat template:
/// `<|content_image|><|unused_200054|><|end_message|>`.
pub const FEMTO_IMAGE_START_TOKEN: u32 = 200005;
pub const FEMTO_IMAGE_PATCH_TOKEN: u32 = 200054;
pub const FEMTO_IMAGE_END_TOKEN: u32 = 200010;

const HIDDEN: usize = 1024;
const FFN: usize = 4096;
const HEADS: usize = 16;
const HEAD_DIM: usize = 64;
const N_LAYERS: usize = 23;
const PATCH: usize = 20;
const MERGE: usize = 2;
const POS_SIDE: usize = 32;
const PROJ_HIDDEN: usize = 4096;
const OUT_HIDDEN: usize = 2304;
const VISION_EPS: f32 = 1e-5;
const ROTARY_BASE: f64 = 10_000.0;

#[derive(Clone, Debug)]
struct VisionCfg {
    image_size: usize,
    max_patches: usize,
    max_cells: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
}

pub struct FemtoVision {
    g: Gguf,
    cfg: VisionCfg,
}

/// Simple Send wrapper for sharing raw pointers across scoped worker threads.
#[derive(Clone, Copy)]
struct SendPtr<T>(*mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    fn new(p: *mut T) -> Self {
        Self(p)
    }
    fn get(&self) -> *mut T {
        self.0
    }
}

fn threads() -> usize {
    std::env::var("INF_VISION_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8)
        })
        .clamp(1, 16)
}

fn split_ranges(n: usize, threads: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let p = threads.max(1).min(n);
    let chunk = n.div_ceil(p).max(1);
    let mut out = Vec::new();
    let mut a = 0;
    while a < n {
        let b = (a + chunk).min(n);
        out.push((a, b));
        a = b;
    }
    out
}

/// GELU with exact erf (Abramowitz-Stegun 7.1.26, |err| < 1.5e-7).
#[inline]
fn gelu_erf(x: f32) -> f32 {
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let az = z.abs();
    let t = 1.0 / (1.0 + 0.3275911 * az);
    let poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t
        - 0.284496736)
        * t
        + 0.254829592)
        * t;
    let erf = 1.0 - poly * (-az * az).exp();
    let erf = if z < 0.0 { -erf } else { erf };
    0.5 * x * (1.0 + erf)
}

fn layernorm_rows(x: &mut [f32], nt: usize, h: usize, w: &[f32], b: &[f32], eps: f32) {
    for t in 0..nt {
        let row = &mut x[t * h..(t + 1) * h];
        let mut mean = 0f32;
        for &v in row.iter() {
            mean += v;
        }
        mean /= h as f32;
        let mut var = 0f32;
        for &v in row.iter() {
            let d = v - mean;
            var += d * d;
        }
        let inv = 1.0 / (var / h as f32 + eps).sqrt();
        for i in 0..h {
            row[i] = ((row[i] - mean) * inv) * w[i] + b[i];
        }
    }
}

fn layernorm_par(
    x: &mut [f32],
    nt: usize,
    h: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
    threads: usize,
) {
    let xp = SendPtr::new(x.as_mut_ptr());
    let wp = SendPtr::new(w.as_ptr() as *mut f32);
    let bp = SendPtr::new(b.as_ptr() as *mut f32);
    let ranges = split_ranges(nt, threads);
    std::thread::scope(|s| {
        for (t0, t1) in ranges {
            let (xp, wp, bp) = (xp, wp, bp);
            s.spawn(move || unsafe {
                let x = std::slice::from_raw_parts_mut(xp.get().add(t0 * h), (t1 - t0) * h);
                let w = std::slice::from_raw_parts(wp.get(), h);
                let b = std::slice::from_raw_parts(bp.get(), h);
                layernorm_rows(x, t1 - t0, h, w, b, eps);
            });
        }
    });
}

fn gelu_par(buf: &mut [f32], threads: usize) {
    let p = SendPtr::new(buf.as_mut_ptr());
    let ranges = split_ranges(buf.len(), threads);
    std::thread::scope(|s| {
        for (a, b) in ranges {
            let p = p;
            s.spawn(move || unsafe {
                let s = std::slice::from_raw_parts_mut(p.get().add(a), b - a);
                for v in s.iter_mut() {
                    *v = gelu_erf(*v);
                }
            });
        }
    });
}

fn add_scaled_par(dst: &mut [f32], src: &[f32], scale: Option<&[f32]>, threads: usize) {
    let n = dst.len().min(src.len());
    let dp = SendPtr::new(dst.as_mut_ptr());
    let sp = SendPtr::new(src.as_ptr() as *mut f32);
    let sc = scale.map(|s| SendPtr::new(s.as_ptr() as *mut f32));
    let sc_len = scale.map_or(0, |s| s.len().max(1));
    let ranges = split_ranges(n, threads);
    std::thread::scope(|s| {
        for (a, b) in ranges {
            let (dp, sp, sc) = (dp, sp, sc);
            s.spawn(move || unsafe {
                let d = std::slice::from_raw_parts_mut(dp.get().add(a), b - a);
                let v = std::slice::from_raw_parts(sp.get().add(a), b - a);
                if let Some(sc) = sc {
                    let sc = std::slice::from_raw_parts(sc.get(), sc_len);
                    for i in 0..d.len() {
                        d[i] += v[i] * sc[(a + i) % sc_len];
                    }
                } else {
                    for i in 0..d.len() {
                        d[i] += v[i];
                    }
                }
            });
        }
    });
}

/// Y[nt][m] = X[nt][k] * W[m][k]^T + bias, with W row-major `[m][k]`.
fn gemm_rows_par(
    w: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    nt: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
    threads: usize,
) {
    if nt == 0 || m == 0 {
        return;
    }
    if let Some(b) = bias {
        for t in 0..nt {
            out[t * m..(t + 1) * m].copy_from_slice(&b[..m]);
        }
    } else {
        out[..nt * m].fill(0.0);
    }
    let xp = SendPtr::new(x.as_ptr() as *mut f32);
    let wp = SendPtr::new(w.as_ptr() as *mut f32);
    let op = SendPtr::new(out.as_mut_ptr());
    let ranges = split_ranges(nt, threads);
    std::thread::scope(|s| {
        for (t0, t1) in ranges {
            let (xp, wp, op) = (xp, wp, op);
            s.spawn(move || unsafe {
                matrixmultiply::sgemm(
                    t1 - t0,
                    k,
                    m,
                    1.0,
                    xp.get().add(t0 * k),
                    k as isize,
                    1,
                    wp.get(),
                    1,
                    k as isize,
                    1.0,
                    op.get().add(t0 * m),
                    m as isize,
                    1,
                );
            });
        }
    });
}

/// Read an F32 tensor as a flat vector (used for the 4D patch-embed weight).
fn g_tensor_f32(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 || t.n_elements as usize != n {
        return Err(format!(
            "mmproj tensor '{name}': expected F32 with {n} elems, got {} {:?} ({} elems)",
            t.ty.name(),
            t.dims.as_slice(),
            t.n_elements
        ));
    }
    let b = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("mmproj tensor '{name}' has no data"))?;
    let mut out = Vec::with_capacity(n);
    for ch in b[..n * 4].chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn tensor_dims<'a>(g: &'a Gguf, name: &str) -> Result<&'a [u64], String> {
    g.tensor(name)
        .map(|t| t.dims.as_slice())
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))
}

fn load_f32(g: &Gguf, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 {
        return Err(format!(
            "mmproj tensor '{name}': expected F32, got {}",
            t.ty.name()
        ));
    }
    if t.dims.as_slice() != dims {
        return Err(format!(
            "mmproj tensor '{name}': dims {:?}, expected {dims:?}",
            t.dims
        ));
    }
    let b = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("mmproj tensor '{name}' has no data"))?;
    let n = t.n_elements as usize;
    if b.len() < n * 4 {
        return Err(format!("mmproj tensor '{name}' short data"));
    }
    let mut out = Vec::with_capacity(n);
    for ch in b[..n * 4].chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

/// Dequantize a Q8_0 weight whose GGUF dims are `[in, out]` to f32 row-major
/// `[out][in]` (ggml's 2D memory order), ready for `gemm_rows_par`.
fn check_q8_0(g: &Gguf, name: &str, in_dim: usize, out_dim: usize) -> Result<(), String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))?;
    if t.ty != GgmlType::Q8_0 {
        return Err(format!(
            "mmproj tensor '{name}': expected Q8_0, got {}",
            t.ty.name()
        ));
    }
    let want = [in_dim as u64, out_dim as u64];
    if t.dims.as_slice() != want {
        return Err(format!(
            "mmproj tensor '{name}': dims {:?}, expected {want:?}",
            t.dims
        ));
    }
    Ok(())
}

fn load_q8_0(g: &Gguf, name: &str, in_dim: usize, out_dim: usize) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))?;
    if t.ty != GgmlType::Q8_0 {
        return Err(format!(
            "mmproj tensor '{name}': expected Q8_0, got {}",
            t.ty.name()
        ));
    }
    let want = [in_dim as u64, out_dim as u64];
    if t.dims.as_slice() != want {
        return Err(format!(
            "mmproj tensor '{name}': dims {:?}, expected {want:?}",
            t.dims
        ));
    }
    let n = in_dim * out_dim;
    let b = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("mmproj tensor '{name}' has no data"))?;
    let mut out = vec![0f32; n];
    inferdna2_gguf::dequantize_row(GgmlType::Q8_0, b, &mut out)?;
    Ok(out)
}

fn linear_q8_0(
    g: &Gguf,
    name: &str,
    bias_name: Option<&str>,
    x: &[f32],
    nt: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
    threads: usize,
) -> Result<(), String> {
    let w = load_q8_0(g, name, k, m)?;
    let bias = match bias_name {
        Some(bn) => Some(load_f32(g, bn, &[m as u64])?),
        None => None,
    };
    gemm_rows_par(&w, bias.as_deref(), x, nt, k, m, out, threads);
    Ok(())
}

// ------------------------------------------------------------------ image I/O

/// PIL cubic kernel (a = -0.5), matching magnitude's `Resampling::Bicubic`.
#[inline]
fn cubic(value: f64) -> f64 {
    let v = value.abs();
    if v < 1.0 {
        ((1.5 * v - 2.5) * v) * v + 1.0
    } else if v < 2.0 {
        ((-0.5 * v + 2.5) * v - 4.0) * v + 2.0
    } else {
        0.0
    }
}

fn filter_spans(input: usize, output: usize) -> Vec<(usize, Vec<f32>)> {
    let scale = input as f64 / output as f64;
    let filter_scale = scale.max(1.0);
    let support = 2.0 * filter_scale;
    let mut spans = Vec::with_capacity(output);
    for d in 0..output {
        let center = (d as f64 + 0.5) * scale;
        let first = (center - support + 0.5).floor().max(0.0) as usize;
        let end = (center + support + 0.5).floor().min(input as f64) as usize;
        let first = first.min(end.max(first));
        let mut weights = (first..end)
            .map(|s| cubic((s as f64 + 0.5 - center) / filter_scale))
            .collect::<Vec<_>>();
        let sum = weights.iter().sum::<f64>();
        if !sum.is_finite() || sum == 0.0 {
            let nearest = (center - 0.5).round().clamp(0.0, (input - 1) as f64) as usize;
            spans.push((nearest, vec![1.0f32]));
        } else {
            spans.push((first, weights.iter().map(|&w| (w / sum) as f32).collect()));
        }
    }
    spans
}

/// Bicubic a=-0.5 RGB8 resize with scale-aware antialiasing (PIL-like).
fn resize_bicubic(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let wx = filter_spans(sw, dw);
    let wy = filter_spans(sh, dh);
    let mut tmp = vec![0f32; sh * dw * 3];
    for y in 0..sh {
        for (x, (first, weights)) in wx.iter().enumerate() {
            let mut r = 0f32;
            let mut g = 0f32;
            let mut b = 0f32;
            for (k, &w) in weights.iter().enumerate() {
                let o = (y * sw + first + k) * 3;
                r += src[o] as f32 * w;
                g += src[o + 1] as f32 * w;
                b += src[o + 2] as f32 * w;
            }
            let o = (y * dw + x) * 3;
            tmp[o] = r;
            tmp[o + 1] = g;
            tmp[o + 2] = b;
        }
    }
    let mut out = vec![0u8; dw * dh * 3];
    for (y, (first, weights)) in wy.iter().enumerate() {
        for x in 0..dw {
            let mut r = 0f32;
            let mut g = 0f32;
            let mut b = 0f32;
            for (k, &w) in weights.iter().enumerate() {
                let o = ((first + k) * dw + x) * 3;
                r += tmp[o] * w;
                g += tmp[o + 1] * w;
                b += tmp[o + 2] * w;
            }
            let o = (y * dw + x) * 3;
            out[o] = r.round().clamp(0.0, 255.0) as u8;
            out[o + 1] = g.round().clamp(0.0, 255.0) as u8;
            out[o + 2] = b.round().clamp(0.0, 255.0) as u8;
        }
    }
    out
}

/// `patch_budget_size` from the Inkling-2 reference processor: largest sides
/// that are multiples of `patch * merge` with at most `max_patches` patches.
fn patch_budget_size(
    height: usize,
    width: usize,
    patch: usize,
    merge: usize,
    max_patches: usize,
) -> Result<(usize, usize), String> {
    let target_pixels = max_patches * patch * patch;
    let factor = (target_pixels as f64 / (height as f64 * width as f64)).sqrt();
    let side = merge * patch;
    let max_cells = max_patches / (merge * merge);
    let mut oh = ((factor * height as f64 / side as f64).floor() as usize) * side;
    let mut ow = ((factor * width as f64 / side as f64).floor() as usize) * side;
    if oh == 0 && ow == 0 {
        return Err("image resizes to no patch".into());
    }
    if oh == 0 {
        oh = side;
        ow = ((width as f64 / height as f64).floor() as usize)
            .min(max_cells)
            * side;
    } else if ow == 0 {
        ow = side;
        oh = ((height as f64 / width as f64).floor() as usize)
            .min(max_cells)
            * side;
    }
    if oh == 0 || ow == 0 || oh * ow > target_pixels {
        return Err("image resizes outside the patch budget".into());
    }
    Ok((oh, ow))
}

/// Bilinear sampling (`align_corners=False`, edge-clamped) of one position axis.
fn bilinear_axis(index: usize, size: usize, side: usize) -> (usize, usize, f32) {
    let source = ((index as f32 + 0.5) * side as f32 / size as f32 - 0.5)
        .clamp(0.0, (side - 1) as f32);
    let low = (source.floor() as usize).min(side - 1);
    let high = (low + 1).min(side - 1);
    (low, high, (source - low as f32).clamp(0.0, 1.0))
}

/// Cell-major patch order (2x2 groups contiguous), matching
/// `inkling2_spatial_controls` in the reference family.
fn patch_coords(gh: usize, gw: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(gh * gw);
    for cy in 0..gh / MERGE {
        for cx in 0..gw / MERGE {
            for ir in 0..MERGE {
                for ic in 0..MERGE {
                    out.push((cy * MERGE + ir, cx * MERGE + ic));
                }
            }
        }
    }
    out
}

/// Bilinearly sampled 32x32 position embeddings in cell-major patch order.
fn position_embeddings(table: &[f32], gh: usize, gw: usize) -> Vec<f32> {
    let mut out = vec![0f32; gh * gw * HIDDEN];
    for (p, &(row, col)) in patch_coords(gh, gw).iter().enumerate() {
        let (y0, y1, dy) = bilinear_axis(row, gh, POS_SIDE);
        let (x0, x1, dx) = bilinear_axis(col, gw, POS_SIDE);
        let planes = [
            (y0 * POS_SIDE + x0, (1.0 - dy) * (1.0 - dx)),
            (y0 * POS_SIDE + x1, (1.0 - dy) * dx),
            (y1 * POS_SIDE + x0, dy * (1.0 - dx)),
            (y1 * POS_SIDE + x1, dy * dx),
        ];
        let dst = &mut out[p * HIDDEN..(p + 1) * HIDDEN];
        for (pos, coeff) in planes {
            if coeff == 0.0 {
                continue;
            }
            let src = &table[pos * HIDDEN..(pos + 1) * HIDDEN];
            for i in 0..HIDDEN {
                dst[i] += src[i] * coeff;
            }
        }
    }
    out
}

/// Patch matrix `[N][1200]` in cell-major order, each patch `[c][ky][kx]`.
fn patch_matrix(rgb: &[u8], w: usize, h: usize, mean: &[f32; 3], std: &[f32; 3]) -> Vec<f32> {
    let gh = h / PATCH;
    let gw = w / PATCH;
    let width = PATCH * PATCH * 3;
    let mut out = vec![0f32; gh * gw * width];
    for (p, &(row, col)) in patch_coords(gh, gw).iter().enumerate() {
        let base = p * width;
        for c in 0..3 {
            for ky in 0..PATCH {
                for kx in 0..PATCH {
                    let pix = ((row * PATCH + ky) * w + (col * PATCH + kx)) * 3 + c;
                    out[base + c * PATCH * PATCH + ky * PATCH + kx] =
                        (rgb[pix] as f32 / 255.0 - mean[c]) / std[c];
                }
            }
        }
    }
    out
}

fn patch_matrix_norm(norm: &[f32], w: usize, h: usize) -> Vec<f32> {
    let gh = h / PATCH;
    let gw = w / PATCH;
    let width = PATCH * PATCH * 3;
    let mut out = vec![0f32; gh * gw * width];
    for (p, &(row, col)) in patch_coords(gh, gw).iter().enumerate() {
        let base = p * width;
        for c in 0..3 {
            for ky in 0..PATCH {
                for kx in 0..PATCH {
                    let pix = ((row * PATCH + ky) * w + (col * PATCH + kx)) * 3 + c;
                    out[base + c * PATCH * PATCH + ky * PATCH + kx] = norm[pix];
                }
            }
        }
    }
    out
}

/// 2D axial RoPE on Q/K `[L][HEADS][HEAD_DIM]`: pair `i < 16` with `i + 16`
/// inside each head, first half rotated by `coord[0]`, second half by `coord[1]`.
fn apply_rope_2d(x: &mut [f32], coords: &[[i32; 2]], n: usize, freqs: &[f32]) {
    let quarter = HEAD_DIM / 4;
    let half_head = HEAD_DIM / 2;
    for t in 0..n {
        let (c0, c1) = (coords[t][0] as f32, coords[t][1] as f32);
        for h in 0..HEADS {
            let base = t * HIDDEN + h * HEAD_DIM;
            for i in 0..quarter {
                let f = freqs[i];
                let (s0, c_0) = (c0 * f).sin_cos();
                let (s1, c_1) = (c1 * f).sin_cos();
                let a = x[base + i];
                let b = x[base + half_head + i];
                x[base + i] = a * c_0 - b * s0;
                x[base + half_head + i] = b * c_0 + a * s0;
                let a2 = x[base + quarter + i];
                let b2 = x[base + half_head + quarter + i];
                x[base + quarter + i] = a2 * c_1 - b2 * s1;
                x[base + half_head + quarter + i] = b2 * c_1 + a2 * s1;
            }
        }
    }
}

/// Non-causal full self-attention: `out[t][h][d] = sum_s softmax(q_t·k_s/scale) v_s`.
fn attention_par(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    n: usize,
    out: &mut [f32],
    threads: usize,
) {
    let scale = 1.0 / (HEAD_DIM as f32).sqrt();
    let qp = SendPtr::new(q.as_ptr() as *mut f32);
    let kp = SendPtr::new(k.as_ptr() as *mut f32);
    let vp = SendPtr::new(v.as_ptr() as *mut f32);
    let op = SendPtr::new(out.as_mut_ptr());
    let scores = vec![0f32; n];
    let ranges = split_ranges(n, threads);
    std::thread::scope(|s| {
        for (t0, t1) in ranges {
            let (qp, kp, vp, op) = (qp, kp, vp, op);
            let mut scores = scores.clone();
            s.spawn(move || unsafe {
                for t in t0..t1 {
                    for h in 0..HEADS {
                        let qo = t * HIDDEN + h * HEAD_DIM;
                        let mut max_s = -f32::INFINITY;
                        for u in 0..n {
                            let ko = u * HIDDEN + h * HEAD_DIM;
                            let mut dot = 0f32;
                            for d in 0..HEAD_DIM {
                                dot += *qp.get().add(qo + d) * *kp.get().add(ko + d);
                            }
                            let val = dot * scale;
                            scores[u] = val;
                            if val > max_s {
                                max_s = val;
                            }
                        }
                        let mut sum = 0f32;
                        for u in 0..n {
                            let e = (scores[u] - max_s).exp();
                            scores[u] = e;
                            sum += e;
                        }
                        let inv = 1.0 / sum;
                        let oo = t * HIDDEN + h * HEAD_DIM;
                        for d in 0..HEAD_DIM {
                            *op.get().add(oo + d) = 0.0;
                        }
                        for u in 0..n {
                            let p = scores[u] * inv;
                            let vo = u * HIDDEN + h * HEAD_DIM;
                            for d in 0..HEAD_DIM {
                                *op.get().add(oo + d) += p * *vp.get().add(vo + d);
                            }
                        }
                    }
                }
            });
        }
    });
}

/// Expand each `<|content_image|><|unused_200054|><|end_message|>` marker
/// triple emitted by the Inkling-2 chat template into
/// `<|content_image|> + n_out*<|unused_200054|> + <|end_message|>`, returning
/// the expanded ids plus `(first_image_row_position, embedding_rows)` ranges.
pub fn expand_femto_image_placeholders(
    tokens: Vec<u32>,
    images: &[VisionEmbeddings],
) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
    let mut out = Vec::with_capacity(tokens.len() + images.len() * 64);
    let mut ranges = Vec::with_capacity(images.len());
    let mut idx = 0usize;
    let mut i = 0usize;
    while i < tokens.len() {
        if i + 2 < tokens.len()
            && tokens[i] == FEMTO_IMAGE_START_TOKEN
            && tokens[i + 1] == FEMTO_IMAGE_PATCH_TOKEN
            && tokens[i + 2] == FEMTO_IMAGE_END_TOKEN
        {
            let Some(img) = images.get(idx) else {
                return Err(format!(
                    "prompt has more image placeholders than images ({})",
                    images.len()
                ));
            };
            if img.embeddings.len() != img.n_out * OUT_HIDDEN {
                return Err(format!(
                    "image {} has {} floats for {} rows of {OUT_HIDDEN} dims",
                    idx,
                    img.embeddings.len(),
                    img.n_out
                ));
            }
            out.push(FEMTO_IMAGE_START_TOKEN);
            let start = out.len();
            out.extend(std::iter::repeat(FEMTO_IMAGE_PATCH_TOKEN).take(img.n_out));
            out.push(FEMTO_IMAGE_END_TOKEN);
            ranges.push((start, img.embeddings.clone()));
            idx += 1;
            i += 3;
        } else {
            out.push(tokens[i]);
            i += 1;
        }
    }
    if idx != images.len() {
        return Err(format!(
            "prompt has {idx} image placeholder(s) but {} image(s) were given",
            images.len()
        ));
    }
    Ok((out, ranges))
}

impl FemtoVision {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, String> {
        let p = path.as_ref();
        let g = Gguf::open(p).map_err(|e| format!("open mmproj {}: {e}", p.display()))?;
        let arch = g.architecture().unwrap_or("");
        if arch != "clip" {
            return Err(format!(
                "mmproj {}: expected architecture 'clip', got '{arch}'",
                p.display()
            ));
        }
        let proj = g
            .get_str("clip.vision.projector_type")
            .ok_or("mmproj missing clip.vision.projector_type")?;
        if proj != "inkling2v" {
            return Err(format!(
                "mmproj projector type '{proj}' unsupported (expected 'inkling2v')"
            ));
        }
        if g.get_bool("clip.has_vision_encoder") == Some(false) {
            return Err("mmproj has no vision encoder".into());
        }
        let image_size = g.get_u32("clip.vision.image_size").unwrap_or(640) as usize;
        let patch_size = g.get_u32("clip.vision.patch_size").unwrap_or(PATCH as u32) as usize;
        let hidden = g
            .get_u32("clip.vision.embedding_length")
            .unwrap_or(HIDDEN as u32) as usize;
        let ffn = g
            .get_u32("clip.vision.feed_forward_length")
            .unwrap_or(FFN as u32) as usize;
        let layers = g
            .get_u32("clip.vision.block_count")
            .unwrap_or(N_LAYERS as u32) as usize;
        let heads = g
            .get_u32("clip.vision.attention.head_count")
            .unwrap_or(HEADS as u32) as usize;
        let merge = g
            .get_u32("clip.vision.spatial_merge_size")
            .unwrap_or(MERGE as u32) as usize;
        let proj_dim = g
            .get_u32("clip.vision.projection_dim")
            .unwrap_or(OUT_HIDDEN as u32) as usize;
        let eps = g
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(VISION_EPS);
        if patch_size != PATCH
            || hidden != HIDDEN
            || ffn != FFN
            || layers != N_LAYERS
            || heads != HEADS
            || merge != MERGE
            || proj_dim != OUT_HIDDEN
            || image_size % patch_size != 0
        {
            return Err(format!(
                "mmproj geometry unsupported: image_size {image_size} patch {patch_size} hidden {hidden} ffn {ffn} layers {layers} heads {heads} merge {merge} proj {proj_dim}"
            ));
        }
        let side = image_size / patch_size;
        let max_patches = side * side;
        let max_cells = max_patches / (merge * merge);
        let mean_v = g
            .get_array("clip.vision.image_mean")
            .map(|a| a.iter().filter_map(|v| v.as_f32()).collect::<Vec<_>>())
            .unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        let std_v = g
            .get_array("clip.vision.image_std")
            .map(|a| a.iter().filter_map(|v| v.as_f32()).collect::<Vec<_>>())
            .unwrap_or_else(|| vec![0.5, 0.5, 0.5]);
        if mean_v.len() != 3 || std_v.len() != 3 {
            return Err(format!(
                "mmproj image_mean/std must have 3 values (got {} / {})",
                mean_v.len(),
                std_v.len()
            ));
        }
        // Validate the full tensor set up front.
        if tensor_dims(&g, "v.class_embd")? != [HIDDEN as u64] {
            return Err("v.class_embd: unexpected dims".into());
        }
        load_f32(&g, "v.class_embd", &[HIDDEN as u64])?;
        load_f32(&g, "v.class_position_embd.weight", &[HIDDEN as u64])?;
        if tensor_dims(&g, "v.patch_embd.weight")? != [PATCH as u64, PATCH as u64, 3, HIDDEN as u64]
            || g.tensor("v.patch_embd.weight").map(|t| t.ty) != Some(GgmlType::F32)
        {
            return Err("v.patch_embd.weight: unexpected dims or type".into());
        }
        load_f32(
            &g,
            "v.position_embd.weight",
            &[max_patches as u64, HIDDEN as u64],
        )?;
        load_f32(&g, "v.pre_ln.weight", &[HIDDEN as u64])?;
        load_f32(&g, "v.pre_ln.bias", &[HIDDEN as u64])?;
        for il in 0..N_LAYERS {
            let pfx = format!("v.blk.{il}");
            for stem in ["ln1", "ln2"] {
                load_f32(&g, &format!("{pfx}.{stem}.weight"), &[HIDDEN as u64])?;
                load_f32(&g, &format!("{pfx}.{stem}.bias"), &[HIDDEN as u64])?;
            }
            for stem in ["ls1", "ls2"] {
                load_f32(&g, &format!("{pfx}.{stem}.weight"), &[HIDDEN as u64])?;
            }
            for stem in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                check_q8_0(&g, &format!("{pfx}.{stem}.weight"), HIDDEN, HIDDEN)?;
                load_f32(&g, &format!("{pfx}.{stem}.bias"), &[HIDDEN as u64])?;
            }
            check_q8_0(&g, &format!("{pfx}.ffn_up.weight"), HIDDEN, FFN)?;
            load_f32(&g, &format!("{pfx}.ffn_up.bias"), &[FFN as u64])?;
            check_q8_0(&g, &format!("{pfx}.ffn_down.weight"), FFN, HIDDEN)?;
            load_f32(&g, &format!("{pfx}.ffn_down.bias"), &[HIDDEN as u64])?;
        }
        check_q8_0(&g, "mm.1.weight", PROJ_HIDDEN, PROJ_HIDDEN)?;
        check_q8_0(&g, "mm.2.weight", PROJ_HIDDEN, OUT_HIDDEN)?;
        let cfg = VisionCfg {
            image_size,
            max_patches,
            max_cells,
            eps,
            mean: [mean_v[0], mean_v[1], mean_v[2]],
            std: [std_v[0], std_v[1], std_v[2]],
        };
        Ok(Self { g, cfg })
    }

    pub fn config_summary(&self) -> String {
        format!(
            "inkling2v grid={}x{} layers={} heads={}x{} patch={} merge={} image_size={} max_cells={} max_patches={} hidden={} ffn={} proj={} eps={} mean={:?} std={:?}",
            self.cfg.image_size / PATCH / MERGE,
            self.cfg.image_size / PATCH / MERGE,
            N_LAYERS,
            HEADS,
            HEAD_DIM,
            PATCH,
            MERGE,
            self.cfg.image_size,
            self.cfg.max_cells,
            self.cfg.max_patches,
            HIDDEN,
            FFN,
            OUT_HIDDEN,
            self.cfg.eps,
            self.cfg.mean,
            self.cfg.std
        )
    }

    /// Plan dimensions for an image without encoding: returns
    /// `(target_h, target_w, grid_h, grid_w, n_out)`. `max_tokens` is a budget
    /// in merged cells, clamped to the mmproj's maximum (256 for 640/20/2).
    pub fn plan_image(
        &self,
        width: usize,
        height: usize,
        max_tokens: usize,
    ) -> Result<(usize, usize, usize, usize, usize), String> {
        if width == 0 || height == 0 {
            return Err("image has zero width/height".into());
        }
        let max_cells = max_tokens.clamp(1, self.cfg.max_cells);
        let max_patches = max_cells * MERGE * MERGE;
        let (th, tw) = patch_budget_size(height, width, PATCH, MERGE, max_patches)?;
        let gh = th / PATCH;
        let gw = tw / PATCH;
        let n_out = (gh / MERGE) * (gw / MERGE);
        Ok((th, tw, gh, gw, n_out))
    }

    pub fn encode_file(
        &self,
        path: &Path,
        max_tokens: usize,
    ) -> Result<VisionEmbeddings, String> {
        let (rgb, w, h) = load_image_rgb(path)?;
        self.encode_rgb(&rgb, w, h, max_tokens)
    }

    pub fn encode_rgb(
        &self,
        rgb: &[u8],
        width: usize,
        height: usize,
        max_tokens: usize,
    ) -> Result<VisionEmbeddings, String> {
        self.encode_impl(rgb, None, width, height, max_tokens)
    }

    /// Encode an image already in model-normalized space (`width*height*3` f32),
    /// which must already match `plan_image(width, height, max_tokens)`.
    pub fn encode_normalized_rgb(
        &self,
        norm: &[f32],
        width: usize,
        height: usize,
        max_tokens: usize,
    ) -> Result<VisionEmbeddings, String> {
        if norm.len() < width * height * 3 {
            return Err("normalized rgb buffer too short".into());
        }
        let (th, tw, _, _, _) = self.plan_image(width, height, max_tokens)?;
        if th != height || tw != width {
            return Err(format!(
                "encode_normalized_rgb expects target size {tw}x{th}, got {width}x{height}"
            ));
        }
        self.encode_impl(&[], Some(norm), width, height, max_tokens)
    }

    fn encode_impl(
        &self,
        rgb: &[u8],
        norm_rgb: Option<&[f32]>,
        width: usize,
        height: usize,
        max_tokens: usize,
    ) -> Result<VisionEmbeddings, String> {
        if norm_rgb.is_none() && rgb.len() < width * height * 3 {
            return Err("rgb buffer too short".into());
        }
        if width > 8192 || height > 8192 {
            return Err(format!("image {width}x{height} too large (max 8192)"));
        }
        let threads = threads();
        let (th, tw, gh, gw, n_out) = self.plan_image(width, height, max_tokens)?;
        let n_patches = gh * gw;
        let t_all = std::time::Instant::now();

        // 1. resize + normalize + cell-major patchify
        let patches = if let Some(norm) = norm_rgb {
            patch_matrix_norm(norm, width, height)
        } else {
            let resized = if tw == width && th == height {
                rgb[..width * height * 3].to_vec()
            } else {
                resize_bicubic(rgb, width, height, tw, th)
            };
            patch_matrix(&resized, tw, th, &self.cfg.mean, &self.cfg.std)
        };
        let patch_width = PATCH * PATCH * 3;
        let l = n_patches + 1;
        let mut x = vec![0f32; l * HIDDEN];
        let wpat = g_tensor_f32(&self.g, "v.patch_embd.weight", HIDDEN * patch_width)?;
        gemm_rows_par(
            &wpat,
            None,
            &patches,
            n_patches,
            patch_width,
            HIDDEN,
            &mut x[HIDDEN..],
            threads,
        );
        drop(wpat);
        drop(patches);

        // 2. bilinear 32x32 position embeddings + CLS prepend
        let pos_table = load_f32(
            &self.g,
            "v.position_embd.weight",
            &[self.cfg.max_patches as u64, HIDDEN as u64],
        )?;
        let pos = position_embeddings(&pos_table, gh, gw);
        drop(pos_table);
        add_scaled_par(&mut x[HIDDEN..], &pos, None, threads);
        drop(pos);
        let cls = load_f32(&self.g, "v.class_embd", &[HIDDEN as u64])?;
        let cls_pos = load_f32(&self.g, "v.class_position_embd.weight", &[HIDDEN as u64])?;
        for i in 0..HIDDEN {
            x[i] = cls[i] + cls_pos[i];
        }
        drop(cls);
        drop(cls_pos);

        // 3. pre-LN over CLS + patches
        let pre_w = load_f32(&self.g, "v.pre_ln.weight", &[HIDDEN as u64])?;
        let pre_b = load_f32(&self.g, "v.pre_ln.bias", &[HIDDEN as u64])?;
        layernorm_par(&mut x, l, HIDDEN, &pre_w, &pre_b, self.cfg.eps, threads);
        drop(pre_w);
        drop(pre_b);

        // 2D RoPE coordinates: CLS [0,0], patches [col+1, row+1].
        let mut coords = Vec::with_capacity(l);
        coords.push([0i32; 2]);
        for &(row, col) in patch_coords(gh, gw).iter() {
            coords.push([col as i32 + 1, row as i32 + 1]);
        }
        let mut freqs = vec![0f32; HEAD_DIM / 4];
        for (i, f) in freqs.iter_mut().enumerate() {
            *f = ROTARY_BASE.powf(-(i as f64) / (HEAD_DIM / 4) as f64) as f32;
        }

        // 4. 23 transformer blocks
        let mut q = vec![0f32; l * HIDDEN];
        let mut k = vec![0f32; l * HIDDEN];
        let mut v = vec![0f32; l * HIDDEN];
        let mut attn = vec![0f32; l * HIDDEN];
        let mut tmp = vec![0f32; l * HIDDEN];
        let mut up = vec![0f32; l * FFN];
        let mut down = vec![0f32; l * HIDDEN];
        for il in 0..N_LAYERS {
            let pfx = format!("v.blk.{il}");
            let ln1w = load_f32(&self.g, &format!("{pfx}.ln1.weight"), &[HIDDEN as u64])?;
            let ln1b = load_f32(&self.g, &format!("{pfx}.ln1.bias"), &[HIDDEN as u64])?;
            tmp.copy_from_slice(&x);
            layernorm_par(&mut tmp, l, HIDDEN, &ln1w, &ln1b, self.cfg.eps, threads);
            drop(ln1w);
            drop(ln1b);
            for (stem, dst) in [("attn_q", &mut q), ("attn_k", &mut k), ("attn_v", &mut v)] {
                linear_q8_0(
                    &self.g,
                    &format!("{pfx}.{stem}.weight"),
                    Some(&format!("{pfx}.{stem}.bias")),
                    &tmp,
                    l,
                    HIDDEN,
                    HIDDEN,
                    dst,
                    threads,
                )?;
            }
            apply_rope_2d(&mut q, &coords, l, &freqs);
            apply_rope_2d(&mut k, &coords, l, &freqs);
            attention_par(&q, &k, &v, l, &mut attn, threads);
            linear_q8_0(
                &self.g,
                &format!("{pfx}.attn_out.weight"),
                Some(&format!("{pfx}.attn_out.bias")),
                &attn,
                l,
                HIDDEN,
                HIDDEN,
                &mut tmp,
                threads,
            )?;
            let ls1 = load_f32(&self.g, &format!("{pfx}.ls1.weight"), &[HIDDEN as u64])?;
            add_scaled_par(&mut x, &tmp, Some(&ls1), threads);
            drop(ls1);

            let ln2w = load_f32(&self.g, &format!("{pfx}.ln2.weight"), &[HIDDEN as u64])?;
            let ln2b = load_f32(&self.g, &format!("{pfx}.ln2.bias"), &[HIDDEN as u64])?;
            tmp.copy_from_slice(&x);
            layernorm_par(&mut tmp, l, HIDDEN, &ln2w, &ln2b, self.cfg.eps, threads);
            drop(ln2w);
            drop(ln2b);
            linear_q8_0(
                &self.g,
                &format!("{pfx}.ffn_up.weight"),
                Some(&format!("{pfx}.ffn_up.bias")),
                &tmp,
                l,
                HIDDEN,
                FFN,
                &mut up,
                threads,
            )?;
            gelu_par(&mut up, threads);
            linear_q8_0(
                &self.g,
                &format!("{pfx}.ffn_down.weight"),
                Some(&format!("{pfx}.ffn_down.bias")),
                &up,
                l,
                FFN,
                HIDDEN,
                &mut down,
                threads,
            )?;
            let ls2 = load_f32(&self.g, &format!("{pfx}.ls2.weight"), &[HIDDEN as u64])?;
            add_scaled_par(&mut x, &down, Some(&ls2), threads);
            drop(ls2);
            if std::env::var_os("INF_VISION_PROGRESS").is_some() {
                eprintln!(
                    "[femto-vision] layer {}/{} {:.0} ms elapsed={:.1} s",
                    il + 1,
                    N_LAYERS,
                    t_all.elapsed().as_secs_f64() * 1000.0,
                    t_all.elapsed().as_secs_f64()
                );
            }
        }
        drop(q);
        drop(k);
        drop(v);
        drop(attn);
        drop(tmp);
        drop(up);
        drop(down);
        let t_layers = t_all.elapsed().as_secs_f64() * 1000.0;

        // 5. slice off CLS; concatenate 4 consecutive patch rows per merged cell
        let mut shuf = vec![0f32; n_out * PROJ_HIDDEN];
        for cell in 0..n_out {
            let dst = &mut shuf[cell * PROJ_HIDDEN..(cell + 1) * PROJ_HIDDEN];
            for s in 0..MERGE * MERGE {
                let src = &x[(1 + cell * MERGE * MERGE + s) * HIDDEN
                    ..(1 + cell * MERGE * MERGE + s + 1) * HIDDEN];
                dst[s * HIDDEN..(s + 1) * HIDDEN].copy_from_slice(src);
            }
        }
        drop(x);

        // 6. mm.1 -> GELU -> mm.2
        let mut a = vec![0f32; n_out * PROJ_HIDDEN];
        linear_q8_0(
            &self.g,
            "mm.1.weight",
            None,
            &shuf,
            n_out,
            PROJ_HIDDEN,
            PROJ_HIDDEN,
            &mut a,
            threads,
        )?;
        drop(shuf);
        gelu_par(&mut a, threads);
        let mut emb = vec![0f32; n_out * OUT_HIDDEN];
        linear_q8_0(
            &self.g,
            "mm.2.weight",
            None,
            &a,
            n_out,
            PROJ_HIDDEN,
            OUT_HIDDEN,
            &mut emb,
            threads,
        )?;
        drop(a);
        if std::env::var_os("INF_VISION_PROGRESS").is_some() {
            eprintln!(
                "[femto-vision] image {}x{} -> {}x{} px, {}x{} patches, {} emb; layers={:.0} ms total={:.0} ms",
                width, height, tw, th, gw, gh, n_out, t_layers,
                t_all.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(VisionEmbeddings {
            embeddings: emb,
            n_out,
            grid_h: gh,
            grid_w: gw,
            width: tw,
            height: th,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_budget_matches_reference() {
        assert_eq!(patch_budget_size(640, 640, 20, 2, 1024), Ok((640, 640)));
        assert_eq!(patch_budget_size(480, 640, 20, 2, 1024), Ok((520, 720)));
        assert_eq!(patch_budget_size(64, 64, 20, 2, 1024), Ok((640, 640)));
        assert_eq!(patch_budget_size(64, 64, 20, 2, 16), Ok((80, 80)));
        assert_eq!(patch_budget_size(100, 200, 20, 2, 1024), Ok((440, 880)));
    }

    #[test]
    fn cell_major_order_keeps_2x2_groups_contiguous() {
        assert_eq!(
            patch_coords(4, 6),
            vec![
                (0, 0),
                (0, 1),
                (1, 0),
                (1, 1), // cell (0,0)
                (0, 2),
                (0, 3),
                (1, 2),
                (1, 3), // cell (0,1)
                (0, 4),
                (0, 5),
                (1, 4),
                (1, 5), // cell (0,2)
                (2, 0),
                (2, 1),
                (3, 0),
                (3, 1),
                (2, 2),
                (2, 3),
                (3, 2),
                (3, 3),
                (2, 4),
                (2, 5),
                (3, 4),
                (3, 5),
            ]
        );
    }

    #[test]
    fn bilinear_position_axis_matches_reference() {
        assert_eq!(bilinear_axis(0, 32, 32), (0, 1, 0.0));
        assert_eq!(bilinear_axis(0, 16, 32), (0, 1, 0.5));
        assert_eq!(bilinear_axis(15, 16, 32), (30, 31, 0.5));
        assert_eq!(bilinear_axis(0, 64, 32), (0, 1, 0.0));
        assert_eq!(bilinear_axis(63, 64, 32), (31, 31, 0.0));
    }

    #[test]
    fn expand_femto_placeholders() {
        let mk = |n_out: usize, tag: f32| VisionEmbeddings {
            embeddings: vec![tag; n_out * OUT_HIDDEN],
            n_out,
            grid_h: 2,
            grid_w: 4,
            width: 80,
            height: 40,
        };
        let imgs = [mk(2, 1.0), mk(3, 2.0)];
        let tokens = vec![
            7,
            FEMTO_IMAGE_START_TOKEN,
            FEMTO_IMAGE_PATCH_TOKEN,
            FEMTO_IMAGE_END_TOKEN,
            8,
            FEMTO_IMAGE_START_TOKEN,
            FEMTO_IMAGE_PATCH_TOKEN,
            FEMTO_IMAGE_END_TOKEN,
            9,
        ];
        let (ids, ranges) = expand_femto_image_placeholders(tokens, &imgs).unwrap();
        assert_eq!(
            ids,
            vec![
                7,
                200005,
                200054,
                200054,
                200010,
                8,
                200005,
                200054,
                200054,
                200054,
                200010,
                9
            ]
        );
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].0, 2);
        assert_eq!(ranges[0].1.len(), 2 * OUT_HIDDEN);
        assert_eq!(ranges[1].0, 7);
        assert_eq!(ranges[1].1.len(), 3 * OUT_HIDDEN);
        assert!(expand_femto_image_placeholders(
            vec![200005, 200054, 200010, 200005, 200054, 200010],
            &imgs[..1]
        )
        .is_err());
        assert!(expand_femto_image_placeholders(vec![7], &imgs[..1]).is_err());
    }

    #[test]
    fn gelu_erf_sanity() {
        assert!(gelu_erf(0.0).abs() < 1e-7);
        assert!((gelu_erf(1.0) - 0.8413447).abs() < 2e-4);
        assert!((gelu_erf(-1.0) + 0.1586553).abs() < 2e-4);
    }

    #[test]
    fn rope_frequencies_and_cubic_kernel() {
        let q = HEAD_DIM / 4;
        let f0 = ROTARY_BASE.powf(0.0) as f32;
        let f1 = ROTARY_BASE.powf(-1.0 / q as f64) as f32;
        assert!((f0 - 1.0).abs() < 1e-6);
        assert!((f1 - 0.5623413).abs() < 1e-4);
        assert_eq!(cubic(0.0), 1.0);
        assert_eq!(cubic(1.0), 0.0);
        assert_eq!(cubic(2.0), 0.0);
        assert!(cubic(0.5) > 0.0);
    }
}
