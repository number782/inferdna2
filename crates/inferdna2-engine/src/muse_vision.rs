//! CPU vision tower for Muse-Glimmer-1.5 (mmproj GGUF, projector type
//! `muse-glimmer-1.5`).
//!
//! Graph (per image, see `tools/ref/round72_vision_probe.md` and
//! `tools/ref/r75_vision_ref_facts.md`):
//! 1. RGB -> smart_resize (patch 14, merge 2, max_tokens 1024 default) ->
//!    stretch Lanczos resize -> normalize (mean/std from mmproj) -> 14x14 patches.
//! 2. patch embed = conv2d(w0, x) + conv2d(w1, x) (folded), add bilinear
//!    position-embedding table (32x32 base, half-pixel, zero pad; patch (h,w)
//!    reads table (w,h)).
//! 3. LayerNorm(pre); reorder patches into 32x32-patch windows.
//! 4. 50 blocks: pre-LN -> QKV (+bias) -> 2D axial RoPE (dims 0..47 pos_w,
//!    48..95 pos_h; pairs 2j/2j+1) -> non-causal attention within window
//!    (37 layers) or full image (13 layers: il%4==3 plus il==49) -> O (+bias)
//!    residual -> pre-LN -> FFN up 8960 + GELU(erf) + down (+bias) residual.
//! 5. Unpermute to raster; LN(post); pixel shuffle 2x2 -> 6144; adapter
//!    6144->4096 GELU -> 4096->4096 GELU -> 4096->6656; returns raw projected
//!    rows (the text CPU backend applies the weightless RMSNorm eps 1e-5 like
//!    for token embeddings, matching llama.cpp's first text-graph norm).
//!
//! Image embeddings are injected at consecutive text positions by
//! `MuseCpu::set_image_embeddings`; the image start/end tokens keep their
//! normal token embeddings. Only the 1.5 graph is implemented (the local
//! mmproj is `muse-glimmer-1.5`; llama.cpp b13413 cannot load it).

use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::Path;

use inferdna2_gguf::{Gguf, GgmlType};

use crate::muse_cpu::{disable_power_throttling, f16_to_f32, Job, MusePool, SendPtr};

const HIDDEN: usize = 1536;
const FFN: usize = 8960;
const HEADS: usize = 16;
const HEAD_DIM: usize = 96;
const N_LAYERS: usize = 50;
const PATCH: usize = 14;
const MERGE: usize = 2;
const OUT_HIDDEN: usize = 6656;
const PROJ_HIDDEN: usize = 4096;
const POS_SIDE: usize = 32;
const WINDOW_PATCHES: usize = 32;
const VISION_EPS: f32 = 1e-5;

#[derive(Clone, Debug)]
pub struct VisionEmbeddings {
    /// Row-major `[n_out][6656]` projected image embeddings (raw adapter
    /// output; the text backend applies the weightless RMSNorm).
    pub embeddings: Vec<f32>,
    pub n_out: usize,
    /// Patch grid before 2x2 merge (e.g. 64x64 for 896x896).
    pub grid_h: usize,
    pub grid_w: usize,
    /// Resized image dimensions.
    pub width: usize,
    pub height: usize,
}

#[derive(Clone, Debug)]
struct VisionCfg {
    image_size: usize,
    patch_size: usize,
    hidden: usize,
    ffn: usize,
    layers: usize,
    heads: usize,
    head_dim: usize,
    merge: usize,
    eps: f32,
    mean: [f32; 3],
    std: [f32; 3],
}

pub struct MuseVision {
    g: Gguf,
    cfg: VisionCfg,
}

fn f16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = Vec::with_capacity(n);
    for chunk in bytes.chunks_exact(2) {
        out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
    }
    out
}

/// Convert an F16 tensor to f32 in parallel (chunks of elements).
fn f16_to_f32_par(pool: &MusePool, bytes: &[u8]) -> Vec<f32> {
    let n = bytes.len() / 2;
    let mut out = vec![0f32; n];
    if n == 0 {
        return out;
    }
    let src = SendPtr(bytes.as_ptr() as *mut u8);
    let dst = SendPtr(out.as_mut_ptr());
    let nt = pool.threads().max(1).min(n.div_ceil(4096).max(1));
    let chunk = n.div_ceil(nt).max(1);
    let mut jobs: Vec<Job> = Vec::with_capacity(nt);
    for w in 0..nt {
        let a = w * chunk;
        if a >= n {
            break;
        }
        let b = (a + chunk).min(n);
        jobs.push(Box::new(move || unsafe {
            let s = std::slice::from_raw_parts(src.get().add(a * 2), (b - a) * 2);
            let d = std::slice::from_raw_parts_mut(dst.get().add(a), b - a);
            for (i, ch) in s.chunks_exact(2).enumerate() {
                d[i] = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            }
        }));
    }
    pool.run(jobs);
    out
}

fn load_f32(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))?;
    if t.ty != GgmlType::F32 {
        return Err(format!(
            "mmproj tensor '{name}': expected F32, got {}",
            t.ty.name()
        ));
    }
    if t.n_elements as usize != n {
        return Err(format!(
            "mmproj tensor '{name}': {} elems, expected {n}",
            t.n_elements
        ));
    }
    let b = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("mmproj tensor '{name}' has no data"))?;
    let mut out = Vec::with_capacity(n);
    for ch in b.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn tensor_info<'a>(g: &'a Gguf, name: &str) -> Result<&'a inferdna2_gguf::TensorInfo, String> {
    g.tensor(name)
        .ok_or_else(|| format!("mmproj missing tensor '{name}'"))
}

fn f32_slice(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 4);
    for ch in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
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

fn layernorm_rows_par(
    pool: &MusePool,
    x: &mut [f32],
    nt: usize,
    h: usize,
    w: &[f32],
    b: &[f32],
    eps: f32,
) {
    let xp = SendPtr(x.as_mut_ptr());
    let wp = SendPtr(w.as_ptr() as *mut f32);
    let bp = SendPtr(b.as_ptr() as *mut f32);
    let pnt = pool.threads().max(1).min(nt.max(1));
    let chunk = nt.div_ceil(pnt).max(1);
    let mut jobs: Vec<Job> = Vec::with_capacity(pnt);
    for k in 0..pnt {
        let t0 = k * chunk;
        if t0 >= nt {
            break;
        }
        let t1 = (t0 + chunk).min(nt);
        jobs.push(Box::new(move || unsafe {
            let x = std::slice::from_raw_parts_mut(xp.get().add(t0 * h), (t1 - t0) * h);
            let w = std::slice::from_raw_parts(wp.get(), h);
            let b = std::slice::from_raw_parts(bp.get(), h);
            layernorm_rows(x, t1 - t0, h, w, b, eps);
        }));
    }
    pool.run(jobs);
}

/// Split `[0, n)` into per-thread contiguous ranges.
fn split_ranges(pool: &MusePool, n: usize) -> Vec<(usize, usize)> {
    if n == 0 {
        return Vec::new();
    }
    let pnt = pool.threads().max(1).min(n);
    let chunk = n.div_ceil(pnt).max(1);
    let mut out = Vec::new();
    let mut a = 0usize;
    while a < n {
        let b = (a + chunk).min(n);
        out.push((a, b));
        a = b;
    }
    out
}

fn gelu_inplace_par(pool: &MusePool, buf: &mut [f32]) {
    let n = buf.len();
    if n == 0 {
        return;
    }
    let p = SendPtr(buf.as_mut_ptr());
    let ranges = split_ranges(pool, n);
    let mut jobs: Vec<Job> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        jobs.push(Box::new(move || unsafe {
            let s = std::slice::from_raw_parts_mut(p.get().add(a), b - a);
            for v in s.iter_mut() {
                *v = gelu_erf(*v);
            }
        }));
    }
    pool.run(jobs);
}

/// Add `src` into `dst` in parallel.
fn add_inplace_par(pool: &MusePool, dst: &mut [f32], src: &[f32]) {
    let n = dst.len().min(src.len());
    if n == 0 {
        return;
    }
    let dp = SendPtr(dst.as_mut_ptr());
    let sp = SendPtr(src.as_ptr() as *mut f32);
    let ranges = split_ranges(pool, n);
    let mut jobs: Vec<Job> = Vec::with_capacity(ranges.len());
    for (a, b) in ranges {
        jobs.push(Box::new(move || unsafe {
            let d = std::slice::from_raw_parts_mut(dp.get().add(a), b - a);
            let s = std::slice::from_raw_parts(sp.get().add(a), b - a);
            for i in 0..d.len() {
                d[i] += s[i];
            }
        }));
    }
    pool.run(jobs);
}

/// Y[nt][m] = X[nt][k] * W[m][k]^T + (bias if given), with W already f32
/// row-major `[m][k]`. Tokens are split across the pool; each worker calls
/// `matrixmultiply::sgemm` on its token range.
fn gemm_f32_rows(
    pool: &MusePool,
    w: &[f32],
    bias: Option<&[f32]>,
    x: &[f32],
    nt: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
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
    let xp = SendPtr(x.as_ptr() as *mut f32);
    let wp = SendPtr(w.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    let ranges = split_ranges(pool, nt);
    let mut jobs: Vec<Job> = Vec::with_capacity(ranges.len());
    for (t0, t1) in ranges {
        jobs.push(Box::new(move || unsafe {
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
        }));
    }
    pool.run(jobs);
}

struct WCache<'a> {
    g: &'a Gguf,
}

impl<'a> WCache<'a> {
    /// f32 row-major `[out][in]` from an F16 weight tensor `[in, out]`.
    fn f16(
        &self,
        pool: &MusePool,
        name: &str,
        in_dim: usize,
        out_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let t = tensor_info(self.g, name)?;
        if t.ty != GgmlType::F16 {
            return Err(format!(
                "mmproj '{name}': expected F16 weight, got {}",
                t.ty.name()
            ));
        }
        if t.dims.as_slice() != [in_dim as u64, out_dim as u64] {
            return Err(format!(
                "mmproj '{name}': dims {:?}, expected [{in_dim}, {out_dim}]",
                t.dims
            ));
        }
        let b = self
            .g
            .tensor_bytes(name)
            .ok_or_else(|| format!("mmproj '{name}' has no data"))?;
        Ok(f16_to_f32_par(pool, b))
    }

    fn f32(&self, name: &str, n: usize) -> Result<Vec<f32>, String> {
        load_f32(self.g, name, n)
    }
}

fn linear_f16(
    pool: &MusePool,
    g: &Gguf,
    wname: &str,
    bname: Option<&str>,
    x: &[f32],
    nt: usize,
    k: usize,
    m: usize,
    out: &mut [f32],
) -> Result<(), String> {
    let wc = WCache { g };
    let w = wc.f16(pool, wname, k, m)?;
    let bias = match bname {
        Some(n) => Some(wc.f32(n, m)?),
        None => None,
    };
    gemm_f32_rows(pool, &w, bias.as_deref(), x, nt, k, m, out);
    Ok(())
}

// ------------------------------------------------------------------ image I/O

fn decode_png(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let dec = png::Decoder::new(Cursor::new(bytes));
    let mut reader = dec.read_info().map_err(|e| format!("png header: {e}"))?;
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap_or(0)];
    let info = reader
        .next_frame(&mut buf)
        .map_err(|e| format!("png decode: {e}"))?;
    let w = info.width as usize;
    let h = info.height as usize;
    let data = &buf[..info.buffer_size()];
    let mut rgb = vec![0u8; w * h * 3];
    match info.color_type {
        png::ColorType::Rgb => {
            if info.bit_depth != png::BitDepth::Eight {
                return Err(format!("png RGB bit depth {:?} unsupported", info.bit_depth));
            }
            rgb.copy_from_slice(&data[..w * h * 3]);
        }
        png::ColorType::Rgba => {
            if info.bit_depth != png::BitDepth::Eight {
                return Err(format!("png RGBA bit depth {:?} unsupported", info.bit_depth));
            }
            for i in 0..w * h {
                rgb[i * 3..i * 3 + 3].copy_from_slice(&data[i * 4..i * 4 + 3]);
            }
        }
        png::ColorType::Grayscale => {
            if info.bit_depth != png::BitDepth::Eight {
                return Err(format!("png gray bit depth {:?} unsupported", info.bit_depth));
            }
            for i in 0..w * h {
                let v = data[i];
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = v;
                rgb[i * 3 + 2] = v;
            }
        }
        png::ColorType::GrayscaleAlpha => {
            if info.bit_depth != png::BitDepth::Eight {
                return Err(format!("png gray-alpha bit depth {:?} unsupported", info.bit_depth));
            }
            for i in 0..w * h {
                let v = data[i * 2];
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = v;
                rgb[i * 3 + 2] = v;
            }
        }
        other => return Err(format!("png color type {other:?} unsupported")),
    }
    Ok((rgb, w, h))
}

fn decode_jpeg(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    let mut dec = jpeg_decoder::Decoder::new(Cursor::new(bytes));
    let pixels = dec.decode().map_err(|e| format!("jpeg decode: {e}"))?;
    let info = dec.info().ok_or("jpeg info missing")?;
    let w = info.width as usize;
    let h = info.height as usize;
    let mut rgb = vec![0u8; w * h * 3];
    match info.pixel_format {
        jpeg_decoder::PixelFormat::RGB24 => {
            if pixels.len() < w * h * 3 {
                return Err("jpeg RGB24 short buffer".into());
            }
            rgb.copy_from_slice(&pixels[..w * h * 3]);
        }
        jpeg_decoder::PixelFormat::L8 => {
            for i in 0..w * h {
                let v = pixels[i];
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = v;
                rgb[i * 3 + 2] = v;
            }
        }
        jpeg_decoder::PixelFormat::L16 => {
            for i in 0..w * h {
                let v = (pixels[i * 2] as u16 >> 8) as u8;
                rgb[i * 3] = v;
                rgb[i * 3 + 1] = v;
                rgb[i * 3 + 2] = v;
            }
        }
        other => return Err(format!("jpeg pixel format {other:?} unsupported")),
    }
    Ok((rgb, w, h))
}

pub fn load_image_rgb(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let mut f = File::open(path).map_err(|e| format!("open image {}: {e}", path.display()))?;
    let mut bytes = Vec::new();
    f.read_to_end(&mut bytes)
        .map_err(|e| format!("read image {}: {e}", path.display()))?;
    decode_image_bytes(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// Decode PNG or JPEG bytes to tight RGB8 + dimensions (no preprocessing).
pub fn decode_image_bytes(bytes: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    if bytes.len() >= 8 && bytes[..8] == [0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a] {
        return decode_png(bytes);
    }
    if bytes.len() >= 3 && bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff {
        return decode_jpeg(bytes);
    }
    Err("unsupported image format (PNG/JPEG only)".into())
}

pub const IMAGE_START_TOKEN: u32 = 200080;
pub const IMAGE_END_TOKEN: u32 = 200081;
pub const IMAGE_PATCH_TOKEN: u32 = 200092;

/// Expand each `<|patch|>` (200092) placeholder emitted by the Muse chat
/// template into `<|image_start|> + n_out*<|patch|> + <|image_end|>` and
/// return the expanded ids plus `(first_image_row_position, embedding_rows)`
/// ranges for `Runner::set_image_embeddings`.
pub fn expand_image_placeholders(
    tokens: Vec<u32>,
    images: &[VisionEmbeddings],
) -> Result<(Vec<u32>, Vec<(usize, Vec<f32>)>), String> {
    let mut out = Vec::with_capacity(tokens.len() + images.len() * 1200);
    let mut ranges = Vec::with_capacity(images.len());
    let mut idx = 0usize;
    for t in tokens {
        if t == IMAGE_PATCH_TOKEN {
            let Some(img) = images.get(idx) else {
                return Err(format!(
                    "prompt has more <|patch|> placeholders than images ({})",
                    images.len()
                ));
            };
            out.push(IMAGE_START_TOKEN);
            let start = out.len();
            out.extend(std::iter::repeat(IMAGE_PATCH_TOKEN).take(img.n_out));
            out.push(IMAGE_END_TOKEN);
            ranges.push((start, img.embeddings.clone()));
            idx += 1;
        } else {
            out.push(t);
        }
    }
    if idx != images.len() {
        return Err(format!(
            "prompt has {idx} <|patch|> placeholder(s) but {} image(s) were given",
            images.len()
        ));
    }
    Ok((out, ranges))
}

/// `smart_resize` with patch=14, merge=2 (patch_hw=28), max_tokens default
/// 1024: target dimensions are multiples of 28 with at most `max_tokens`
/// merged cells (28x28 each); pick the candidate grid closest to the original
/// aspect ratio, tie -> larger token count. Returns (target_h, target_w).
pub fn smart_resize(h: usize, w: usize, max_tokens: usize) -> (usize, usize) {
    let max_tokens = max_tokens.max(4);
    let unit = 28.0f64;
    let h0 = h.max(1) as f64;
    let w0 = w.max(1) as f64;
    let mut ih = (h0 / unit).max(1.0);
    let mut iw = (w0 / unit).max(1.0);
    let ratio = iw / ih;
    if ih * iw > max_tokens as f64 {
        ih = (max_tokens as f64 / ratio).sqrt().max(1.0);
        iw = ih * ratio;
    }
    let mut best: Option<(f64, usize, usize)> = None;
    for ch in [ih.floor(), ih.ceil()] {
        for cw in [iw.floor(), iw.ceil()] {
            let (ch, cw) = (ch.max(1.0) as usize, cw.max(1.0) as usize);
            if ch * cw > max_tokens {
                continue;
            }
            let err = ((ch as f64 / cw as f64) - (h0 / w0)).abs();
            let better = match best {
                None => true,
                Some((be, _, bc)) => {
                    err < be - 1e-9 || ((err - be).abs() <= 1e-9 && ch * cw > bc)
                }
            };
            if better {
                best = Some((err, ch, cw));
            }
        }
    }
    let (ch, cw) = best.map(|(_, a, b)| (a, b)).unwrap_or((1, 1));
    (ch * 28, cw * 28)
}

#[inline]
fn lanczos3(x: f32) -> f32 {
    let a = 3.0f32;
    let ax = x.abs();
    if ax < 1e-6 {
        return 1.0;
    }
    if ax >= a {
        return 0.0;
    }
    let px = std::f32::consts::PI * x;
    (a * px.sin() * (px / a).sin()) / (px * px)
}

fn axis_weights(src_len: usize, dst_len: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = src_len as f32 / dst_len as f32;
    let fscale = scale.max(1.0);
    let support = 3.0 * fscale;
    let mut all = Vec::with_capacity(dst_len);
    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * scale - 0.5;
        let left = (center - support).ceil() as isize;
        let right = (center + support).floor() as isize;
        let mut taps: Vec<(usize, f32)> = Vec::new();
        let mut sum = 0f32;
        for i in left..=right {
            if i < 0 || i >= src_len as isize {
                continue;
            }
            let w = lanczos3((i as f32 - center) / fscale);
            if w != 0.0 {
                taps.push((i as usize, w));
                sum += w;
            }
        }
        if sum.abs() < 1e-9 {
            // degenerate: nearest
            let i = center.round().clamp(0.0, (src_len - 1) as f32) as usize;
            taps = vec![(i, 1.0)];
        } else {
            for t in taps.iter_mut() {
                t.1 /= sum;
            }
        }
        all.push(taps);
    }
    all
}

/// Stretch resize RGB8 (Lanczos-3 antialiased, separable f32 intermediate,
/// final u8 round/clamp), approximating torchvision/PIL `LANCZOS` + antialias.
fn resize_rgb(src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<u8> {
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let wx = axis_weights(sw, dw);
    let wy = axis_weights(sh, dh);
    // horizontal: [sh][dw][3] f32
    let mut tmp = vec![0f32; sh * dw * 3];
    for y in 0..sh {
        for x in 0..dw {
            let mut r = 0f32;
            let mut g = 0f32;
            let mut b = 0f32;
            for &(sx, w) in &wx[x] {
                let o = (y * sw + sx) * 3;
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
    // vertical: [dh][dw][3] u8
    let mut out = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        for x in 0..dw {
            let mut r = 0f32;
            let mut g = 0f32;
            let mut b = 0f32;
            for &(sy, w) in &wy[y] {
                let o = (sy * dw + x) * 3;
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

/// Normalized patch matrix `[grid_h*grid_w][588]` where each patch vector is
/// `[c][ky][kx]` (c outer, 14x14 inner): matches folded conv weights
/// `[c][ky][kx][out]`.
fn patch_matrix(
    rgb: &[u8],
    w: usize,
    h: usize,
    mean: &[f32; 3],
    std: &[f32; 3],
) -> (Vec<f32>, usize, usize) {
    let grid_h = h / PATCH;
    let grid_w = w / PATCH;
    let mut out = vec![0f32; grid_h * grid_w * 588];
    for py in 0..grid_h {
        for px in 0..grid_w {
            let base = (py * grid_w + px) * 588;
            for c in 0..3 {
                for ky in 0..PATCH {
                    for kx in 0..PATCH {
                        let pix = ((py * PATCH + ky) * w + (px * PATCH + kx)) * 3 + c;
                        let v = (rgb[pix] as f32 / 255.0 - mean[c]) / std[c];
                        out[base + c * 196 + ky * 14 + kx] = v;
                    }
                }
            }
        }
    }
    (out, grid_h, grid_w)
}

fn patch_matrix_norm(norm: &[f32], w: usize, h: usize) -> Vec<f32> {
    let grid_h = h / PATCH;
    let grid_w = w / PATCH;
    let mut out = vec![0f32; grid_h * grid_w * 588];
    for py in 0..grid_h {
        for px in 0..grid_w {
            let base = (py * grid_w + px) * 588;
            for c in 0..3 {
                for ky in 0..PATCH {
                    for kx in 0..PATCH {
                        let pix = ((py * PATCH + ky) * w + (px * PATCH + kx)) * 3 + c;
                        out[base + c * 196 + ky * 14 + kx] = norm[pix];
                    }
                }
            }
        }
    }
    out
}

/// Folded patch-embed weights `[1536][588]`: sum of the two conv tensors
/// `[14,14,3,1536]` (`kw + 14*kh + 196*c + 588*out`), transposed to
/// `[out][c*196+kh*14+kw]`.
fn patch_weights(g: &Gguf, pool: &MusePool) -> Result<Vec<f32>, String> {
    let mut acc = vec![0f32; HIDDEN * 588];
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        let t = tensor_info(g, name)?;
        if t.ty != GgmlType::F16 || t.dims.as_slice() != [14, 14, 3, HIDDEN as u64] {
            return Err(format!(
                "mmproj '{name}': expected F16 [14,14,3,1536], got {} {:?}",
                t.ty.name(),
                t.dims
            ));
        }
        let b = g
            .tensor_bytes(name)
            .ok_or_else(|| format!("mmproj '{name}' has no data"))?;
        let wf = f16_to_f32_par(pool, b);
        // wf[out*588 + kw + 14*kh + 196*c] -> acc[out*588 + c*196 + kh*14 + kw]
        for out_c in 0..HIDDEN {
            let src = &wf[out_c * 588..(out_c + 1) * 588];
            let dst = &mut acc[out_c * 588..(out_c + 1) * 588];
            for c in 0..3 {
                for kh in 0..14 {
                    for kw in 0..14 {
                        dst[c * 196 + kh * 14 + kw] += src[kw + 14 * kh + 196 * c];
                    }
                }
            }
        }
    }
    Ok(acc)
}

/// Bilinear resample of the 32x32 learned position table for the target patch
/// grid. Matches llama.cpp's ggml UPSCALE (bilinear, half-pixel centres,
/// border clamp; verified against b13565 encode node_20): base table memory is
/// `[h_base][w_base][1536]` (index h*32+w); target token (h,w) reads base at
/// (h,w) with w on the fast axis and h on the slow axis. (HF's grid_sample
/// path uses zero padding, which differs at the border patches; the local
/// reference/oracle is llama.cpp.)
fn pos_embeddings(
    base: &[f32],
    grid_h: usize,
    grid_w: usize,
) -> Vec<f32> {
    let axis = |n_out: usize| -> Vec<(usize, usize, f32)> {
        let mut v = Vec::with_capacity(n_out);
        for d in 0..n_out {
            let x = (d as f32 + 0.5) * POS_SIDE as f32 / n_out as f32 - 0.5;
            let x0 = x.floor();
            let x1 = x0 + 1.0;
            let x0c = (x0 as isize).clamp(0, POS_SIDE as isize - 1) as usize;
            let x1c = (x1 as isize).clamp(0, POS_SIDE as isize - 1) as usize;
            let dx = (x - x0c as f32).clamp(0.0, 1.0);
            v.push((x0c, x1c, dx));
        }
        v
    };
    let ah = axis(grid_h);
    let aw = axis(grid_w);
    let mut out = vec![0f32; grid_h * grid_w * HIDDEN];
    for h in 0..grid_h {
        for w in 0..grid_w {
            let dst = &mut out[(h * grid_w + w) * HIDDEN..(h * grid_w + w + 1) * HIDDEN];
            let (h0, h1, dh) = ah[h];
            let (w0, w1, dw) = aw[w];
            for (yi, wy) in [(h0, 1.0 - dh), (h1, dh)] {
                for (xi, wx) in [(w0, 1.0 - dw), (w1, dw)] {
                    let wgt = wy * wx;
                    if wgt == 0.0 {
                        continue;
                    }
                    let src = &base[(yi * POS_SIDE + xi) * HIDDEN
                        ..(yi * POS_SIDE + xi) * HIDDEN + HIDDEN];
                    for i in 0..HIDDEN {
                        dst[i] += src[i] * wgt;
                    }
                }
            }
        }
    }
    out
}

/// Window-order permutation: windows of 32x32 patches, window grid row-major,
/// patches row-major inside a window. Returns (window_index raster->window
/// order list, window ranges in window order).
fn window_plan(grid_h: usize, grid_w: usize) -> (Vec<usize>, Vec<(usize, usize)>) {
    let nwy = grid_h.div_ceil(WINDOW_PATCHES);
    let nwx = grid_w.div_ceil(WINDOW_PATCHES);
    let mut idx = Vec::with_capacity(grid_h * grid_w);
    let mut ranges = Vec::with_capacity(nwy * nwx);
    for wy in 0..nwy {
        for wx in 0..nwx {
            let h0 = wy * WINDOW_PATCHES;
            let w0 = wx * WINDOW_PATCHES;
            let h1 = (h0 + WINDOW_PATCHES).min(grid_h);
            let w1 = (w0 + WINDOW_PATCHES).min(grid_w);
            let start = idx.len();
            for h in h0..h1 {
                for w in w0..w1 {
                    idx.push(h * grid_w + w);
                }
            }
            ranges.push((start, idx.len() - start));
        }
    }
    (idx, ranges)
}

fn rope_tables(window_index: &[usize], grid_w: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    // Per window-order token: 24 cos/sin for w and 24 for h.
    let n = window_index.len();
    let inv: Vec<f32> = (0..24)
        .map(|j| 1.0 / 10000f32.powf((2 * j) as f32 / 48.0))
        .collect();
    let mut cw = vec![0f32; n * 24];
    let mut sw = vec![0f32; n * 24];
    let mut ch = vec![0f32; n * 24];
    let mut sh = vec![0f32; n * 24];
    for p in 0..n {
        let r = window_index[p];
        let h = r / grid_w;
        let w = r % grid_w;
        let pw = (w + 1) as f32;
        let ph = (h + 1) as f32;
        for j in 0..24 {
            let aw = pw * inv[j];
            let ah = ph * inv[j];
            cw[p * 24 + j] = aw.cos();
            sw[p * 24 + j] = aw.sin();
            ch[p * 24 + j] = ah.cos();
            sh[p * 24 + j] = ah.sin();
        }
    }
    (cw, sw, ch, sh)
}

fn apply_rope(
    x: &mut [f32],
    n: usize,
    cw: &[f32],
    sw: &[f32],
    ch: &[f32],
    sh: &[f32],
) {
    for p in 0..n {
        for h in 0..HEADS {
            let base = p * HIDDEN + h * HEAD_DIM;
            let q = &mut x[base..base + HEAD_DIM];
            for j in 0..24 {
                let c = cw[p * 24 + j];
                let s = sw[p * 24 + j];
                let (a, b) = (q[2 * j], q[2 * j + 1]);
                q[2 * j] = a * c - b * s;
                q[2 * j + 1] = a * s + b * c;
            }
            for j in 0..24 {
                let c = ch[p * 24 + j];
                let s = sh[p * 24 + j];
                let (a, b) = (q[48 + 2 * j], q[48 + 2 * j + 1]);
                q[48 + 2 * j] = a * c - b * s;
                q[48 + 2 * j + 1] = a * s + b * c;
            }
        }
    }
}

struct AttnTask {
    head: usize,
    start: usize,
    len: usize,
}

#[allow(clippy::too_many_arguments)]
fn attention_par(
    pool: &MusePool,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    tasks: &[AttnTask],
    out: &mut [f32],
) {
    let qp = SendPtr(q.as_ptr() as *mut f32);
    let kp = SendPtr(k.as_ptr() as *mut f32);
    let vp = SendPtr(v.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
    let mut jobs: Vec<Job> = Vec::with_capacity(tasks.len());
    for task in tasks {
        let head = task.head;
        let start = task.start;
        let len = task.len;
        jobs.push(Box::new(move || unsafe {
            let mut scores = vec![0f32; len * len];
            let qbase = qp.get().add(start * HIDDEN + head * HEAD_DIM);
            let kbase = kp.get().add(start * HIDDEN + head * HEAD_DIM);
            let vbase = vp.get().add(start * HIDDEN + head * HEAD_DIM);
            let obase = op.get().add(start * HIDDEN + head * HEAD_DIM);
            // scores = scale * Q(L,96) * K^T(96,L)
            matrixmultiply::sgemm(
                len,
                HEAD_DIM,
                len,
                scale,
                qbase,
                HIDDEN as isize,
                1,
                kbase,
                1,
                HIDDEN as isize,
                0.0,
                scores.as_mut_ptr(),
                len as isize,
                1,
            );
            for i in 0..len {
                let row = &mut scores[i * len..(i + 1) * len];
                let mut mx = f32::NEG_INFINITY;
                for &x in row.iter() {
                    if x > mx {
                        mx = x;
                    }
                }
                let mut sum = 0f32;
                for x in row.iter_mut() {
                    let e = (*x - mx).exp();
                    *x = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for x in row.iter_mut() {
                    *x *= inv;
                }
            }
            // out(L,96) = probs(L,L) * V(L,96)
            matrixmultiply::sgemm(
                len,
                len,
                HEAD_DIM,
                1.0,
                scores.as_ptr(),
                len as isize,
                1,
                vbase,
                HIDDEN as isize,
                1,
                0.0,
                obase,
                HIDDEN as isize,
                1,
            );
        }));
    }
    pool.run(jobs);
}

fn dump_tensor(name: &str, data: &[f32], dims: &[usize]) {
    let Ok(dir) = std::env::var("INF_VISION_DUMP") else {
        return;
    };
    if dir.is_empty() {
        return;
    }
    let _ = std::fs::create_dir_all(&dir);
    let p = Path::new(&dir).join(format!("{name}.f32"));
    if let Ok(mut f) = File::create(&p) {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        let _ = f.write_all(&bytes);
    }
    let stats = format!(
        "name={name} dims={dims:?} n={} mean={:.6} min={:.6} max={:.6} first8={:?}\n",
        data.len(),
        data.iter().sum::<f32>() / data.len().max(1) as f32,
        data.iter().cloned().fold(f32::INFINITY, f32::min),
        data.iter().cloned().fold(f32::NEG_INFINITY, f32::max),
        &data[..data.len().min(8)]
    );
    let _ = std::fs::write(Path::new(&dir).join(format!("{name}.txt")), stats);
}

impl MuseVision {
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
        if proj != "muse-glimmer-1.5" {
            return Err(format!(
                "mmproj projector type '{proj}' unsupported (only muse-glimmer-1.5; the 1.0 conv0-only/pos-swap graph differs)"
            ));
        }
        if g.get_bool("clip.has_vision_encoder") == Some(false) {
            return Err("mmproj has no vision encoder".into());
        }
        let image_size = g.get_u32("clip.vision.image_size").unwrap_or(896) as usize;
        let patch_size = g.get_u32("clip.vision.patch_size").unwrap_or(14) as usize;
        let hidden = g.get_u32("clip.vision.embedding_length").unwrap_or(HIDDEN as u32) as usize;
        let ffn = g
            .get_u32("clip.vision.feed_forward_length")
            .unwrap_or(FFN as u32) as usize;
        let layers = g.get_u32("clip.vision.block_count").unwrap_or(N_LAYERS as u32) as usize;
        let heads = g
            .get_u32("clip.vision.attention.head_count")
            .unwrap_or(HEADS as u32) as usize;
        let merge = g
            .get_u32("clip.vision.spatial_merge_size")
            .unwrap_or(MERGE as u32) as usize;
        let eps = g
            .get_f32("clip.vision.attention.layer_norm_epsilon")
            .unwrap_or(VISION_EPS);
        let proj_dim = g
            .get_u32("clip.vision.projection_dim")
            .unwrap_or(OUT_HIDDEN as u32) as usize;
        if patch_size != PATCH
            || hidden != HIDDEN
            || ffn != FFN
            || layers != N_LAYERS
            || heads != HEADS
            || merge != MERGE
            || proj_dim != OUT_HIDDEN
        {
            return Err(format!(
                "mmproj geometry unsupported: patch {patch_size} hidden {hidden} ffn {ffn} layers {layers} heads {heads} merge {merge} proj {proj_dim} (expected 14/{HIDDEN}/{FFN}/{N_LAYERS}/{HEADS}/{MERGE}/{OUT_HIDDEN})"
            ));
        }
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
        let cfg = VisionCfg {
            image_size,
            patch_size,
            hidden,
            ffn,
            layers,
            heads,
            head_dim: hidden / heads,
            merge,
            eps,
            mean: [mean_v[0], mean_v[1], mean_v[2]],
            std: [std_v[0], std_v[1], std_v[2]],
        };
        // Validate a representative tensor set up front.
        if tensor_info(&g, "v.position_embd.weight")?.dims.as_slice() != [HIDDEN as u64, 1024] {
            return Err(format!(
                "v.position_embd.weight: unexpected dims {:?}",
                tensor_info(&g, "v.position_embd.weight")?.dims
            ));
        }
        Ok(Self { g, cfg })
    }

    pub fn config_summary(&self) -> String {
        format!(
            "clip {}/{}/{}x{} layers={} hidden={} ffn={} heads={}x{} merge={} proj={} eps={} image_size={} mean={:?} std={:?}",
            self.cfg.layers,
            self.cfg.ffn,
            self.cfg.heads,
            self.cfg.head_dim,
            self.cfg.layers,
            self.cfg.hidden,
            self.cfg.ffn,
            self.cfg.heads,
            self.cfg.head_dim,
            self.cfg.merge,
            OUT_HIDDEN,
            self.cfg.eps,
            self.cfg.image_size,
            self.cfg.mean,
            self.cfg.std
        )
    }

    /// Plan dimensions for an image without encoding: returns
    /// `(target_h, target_w, grid_h, grid_w, n_out)`.
    pub fn plan_image(&self, width: usize, height: usize, max_tokens: usize) -> Result<(usize, usize, usize, usize, usize), String> {
        if width == 0 || height == 0 {
            return Err("image has zero width/height".into());
        }
        let (th, tw) = smart_resize(height, width, max_tokens);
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

    /// Encode an RGB image already in model-normalized space (mean/std
    /// applied; `width*height*3` f32). The image must already match
    /// `smart_resize(height,width,max_tokens)` (used for reference-pattern
    /// validation against llama.cpp's raw debug inputs).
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
        let (th, tw) = smart_resize(height, width, max_tokens);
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
        let _ = disable_power_throttling();
        let threads = std::env::var("INF_VISION_THREADS")
            .or_else(|_| std::env::var("INF_MUSE_THREADS"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(8)
            })
            .clamp(1, 16);
        let pool = MusePool::new(threads)?;
        let (th, tw) = smart_resize(height, width, max_tokens);
        let gh = th / PATCH;
        let gw = tw / PATCH;
        let n = gh * gw;
        let n_out = (gh / MERGE) * (gw / MERGE);
        let t_all = std::time::Instant::now();

        // 1. resize + normalize + patchify (or use pre-normalized pixels)
        let patches = if let Some(norm) = norm_rgb {
            patch_matrix_norm(norm, width, height)
        } else {
            let resized = if tw == width && th == height {
                rgb[..width * height * 3].to_vec()
            } else {
                resize_rgb(rgb, width, height, tw, th)
            };
            patch_matrix(&resized, tw, th, &self.cfg.mean, &self.cfg.std).0
        };
        let mut x = vec![0f32; n * HIDDEN];
        let wpat = patch_weights(&self.g, &pool)?;
        let mut patches_t = vec![0f32; n * 588];
        patches_t.copy_from_slice(&patches);
        gemm_f32_rows(&pool, &wpat, None, &patches_t, n, 588, HIDDEN, &mut x);
        drop(patches_t);
        drop(wpat);
        let t_patch = t_all.elapsed().as_secs_f64() * 1000.0;

        // 2. position embedding add (raster order)
        let pos_base = load_f32(&self.g, "v.position_embd.weight", POS_SIDE * POS_SIDE * HIDDEN)?;
        let pos = pos_embeddings(&pos_base, gh, gw);
        drop(pos_base);
        add_inplace_par(&pool, &mut x, &pos);
        drop(pos);
        dump_tensor("after_posemb", &x, &[n, HIDDEN]);

        // 3. pre-LN, then window reorder
        let pre_w = load_f32(&self.g, "v.pre_ln.weight", HIDDEN)?;
        let pre_b = load_f32(&self.g, "v.pre_ln.bias", HIDDEN)?;
        layernorm_rows_par(&pool, &mut x, n, HIDDEN, &pre_w, &pre_b, self.cfg.eps);
        drop(pre_w);
        drop(pre_b);
        dump_tensor("after_ln_pre_raster", &x, &[n, HIDDEN]);
        let (win_index, win_ranges) = window_plan(gh, gw);
        let mut xw = vec![0f32; n * HIDDEN];
        for (p, &r) in win_index.iter().enumerate() {
            xw[p * HIDDEN..(p + 1) * HIDDEN]
                .copy_from_slice(&x[r * HIDDEN..(r + 1) * HIDDEN]);
        }
        drop(x);
        let (cw, sw, ch, sh) = rope_tables(&win_index, gw);
        let t_pre = t_all.elapsed().as_secs_f64() * 1000.0;

        // 4. encoder layers
        let mut q = vec![0f32; n * HIDDEN];
        let mut k = vec![0f32; n * HIDDEN];
        let mut v = vec![0f32; n * HIDDEN];
        let mut attn_out = vec![0f32; n * HIDDEN];
        let mut tmp = vec![0f32; n * HIDDEN];
        let mut up = vec![0f32; n * FFN];
        let mut down = vec![0f32; n * HIDDEN];
        let wc = WCache { g: &self.g };
        for il in 0..N_LAYERS {
            let pfx = format!("v.blk.{il}");
            let ln1w = wc.f32(&format!("{pfx}.ln1.weight"), HIDDEN)?;
            let ln1b = wc.f32(&format!("{pfx}.ln1.bias"), HIDDEN)?;
            let ln2w = wc.f32(&format!("{pfx}.ln2.weight"), HIDDEN)?;
            let ln2b = wc.f32(&format!("{pfx}.ln2.bias"), HIDDEN)?;
            // attention pre-LN
            tmp.copy_from_slice(&xw);
            layernorm_rows_par(&pool, &mut tmp, n, HIDDEN, &ln1w, &ln1b, self.cfg.eps);
            // q,k,v projections (+bias)
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.attn_q.weight"),
                Some(&format!("{pfx}.attn_q.bias")),
                &tmp,
                n,
                HIDDEN,
                HIDDEN,
                &mut q,
            )?;
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.attn_k.weight"),
                Some(&format!("{pfx}.attn_k.bias")),
                &tmp,
                n,
                HIDDEN,
                HIDDEN,
                &mut k,
            )?;
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.attn_v.weight"),
                Some(&format!("{pfx}.attn_v.bias")),
                &tmp,
                n,
                HIDDEN,
                HIDDEN,
                &mut v,
            )?;
            apply_rope(&mut q, n, &cw, &sw, &ch, &sh);
            apply_rope(&mut k, n, &cw, &sw, &ch, &sh);
            // attention: full if (il+1)%4==0 or il==49; else per-window
            let full = (il + 1) % 4 == 0 || il + 1 == N_LAYERS;
            let mut tasks: Vec<AttnTask> = Vec::new();
            if full {
                for h in 0..HEADS {
                    tasks.push(AttnTask {
                        head: h,
                        start: 0,
                        len: n,
                    });
                }
            } else {
                for &(start, len) in &win_ranges {
                    for h in 0..HEADS {
                        tasks.push(AttnTask { head: h, start, len });
                    }
                }
            }
            attention_par(&pool, &q, &k, &v, &tasks, &mut attn_out);
            // output projection + bias + residual
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.attn_out.weight"),
                Some(&format!("{pfx}.attn_out.bias")),
                &attn_out,
                n,
                HIDDEN,
                HIDDEN,
                &mut tmp,
            )?;
            add_inplace_par(&pool, &mut xw, &tmp);
            // FFN pre-LN
            tmp.copy_from_slice(&xw);
            layernorm_rows_par(&pool, &mut tmp, n, HIDDEN, &ln2w, &ln2b, self.cfg.eps);
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.ffn_up.weight"),
                Some(&format!("{pfx}.ffn_up.bias")),
                &tmp,
                n,
                HIDDEN,
                FFN,
                &mut up,
            )?;
            gelu_inplace_par(&pool, &mut up);
            linear_f16(
                &pool,
                &self.g,
                &format!("{pfx}.ffn_down.weight"),
                Some(&format!("{pfx}.ffn_down.bias")),
                &up,
                n,
                FFN,
                HIDDEN,
                &mut down,
            )?;
            add_inplace_par(&pool, &mut xw, &down);
            if std::env::var_os("INF_VISION_PROGRESS").is_some() {
                eprintln!(
                    "[vision] layer {}/{} {:.1} ms elapsed={:.1} s",
                    il + 1,
                    N_LAYERS,
                    t_pre + t_all.elapsed().as_secs_f64() * 1000.0 - t_pre,
                    t_all.elapsed().as_secs_f64()
                );
            }
        }
        dump_tensor("encoder_out_window", &xw, &[n, HIDDEN]);
        let t_layers = t_all.elapsed().as_secs_f64() * 1000.0;

        // 5. unpermute to raster, post-LN
        let mut xr = vec![0f32; n * HIDDEN];
        for (p, &r) in win_index.iter().enumerate() {
            xr[r * HIDDEN..(r + 1) * HIDDEN]
                .copy_from_slice(&xw[p * HIDDEN..(p + 1) * HIDDEN]);
        }
        drop(xw);
        let post_w = load_f32(&self.g, "v.post_ln.weight", HIDDEN)?;
        let post_b = load_f32(&self.g, "v.post_ln.bias", HIDDEN)?;
        layernorm_rows_par(&pool, &mut xr, n, HIDDEN, &post_w, &post_b, self.cfg.eps);
        drop(post_w);
        drop(post_b);
        dump_tensor("encoder_out", &xr, &[n, HIDDEN]);

        // 6. pixel shuffle 2x2 -> [n_out][6144] (c outer, s fastest)
        let merged_h = gh / MERGE;
        let merged_w = gw / MERGE;
        let mut shuf = vec![0f32; n_out * HIDDEN * 4];
        for oy in 0..merged_h {
            for ox in 0..merged_w {
                let o = oy * merged_w + ox;
                for s in 0..4 {
                    let sy = s / 2;
                    let sx = s % 2;
                    let src = (oy * MERGE + sy) * gw + (ox * MERGE + sx);
                    let src_row = &xr[src * HIDDEN..(src + 1) * HIDDEN];
                    let dst_row = &mut shuf[o * HIDDEN * 4..(o + 1) * HIDDEN * 4];
                    for c in 0..HIDDEN {
                        dst_row[c * 4 + s] = src_row[c];
                    }
                }
            }
        }
        drop(xr);
        dump_tensor("pixel_shuffle", &shuf, &[n_out, HIDDEN * 4]);

        // 7. adapter + projection (no bias; GELU after fc1 and fc2)
        let mm0 = wc.f16(&pool, "mm.0.weight", HIDDEN * 4, PROJ_HIDDEN)?;
        let mut a = vec![0f32; n_out * PROJ_HIDDEN];
        gemm_f32_rows(&pool, &mm0, None, &shuf, n_out, HIDDEN * 4, PROJ_HIDDEN, &mut a);
        drop(shuf);
        drop(mm0);
        gelu_inplace_par(&pool, &mut a);
        let mm1 = wc.f16(&pool, "mm.1.weight", PROJ_HIDDEN, PROJ_HIDDEN)?;
        let mut b = vec![0f32; n_out * PROJ_HIDDEN];
        gemm_f32_rows(&pool, &mm1, None, &a, n_out, PROJ_HIDDEN, PROJ_HIDDEN, &mut b);
        drop(a);
        drop(mm1);
        gelu_inplace_par(&pool, &mut b);
        let mm2 = wc.f16(&pool, "mm.2.weight", PROJ_HIDDEN, OUT_HIDDEN)?;
        let mut emb = vec![0f32; n_out * OUT_HIDDEN];
        gemm_f32_rows(&pool, &mm2, None, &b, n_out, PROJ_HIDDEN, OUT_HIDDEN, &mut emb);
        drop(b);
        drop(mm2);
        dump_tensor("projected", &emb, &[n_out, OUT_HIDDEN]);
        let total = t_all.elapsed().as_secs_f64() * 1000.0;
        if std::env::var_os("INF_VISION_PROGRESS").is_some() {
            eprintln!(
                "[vision] image {}x{} -> {}x{} patches {}x{} -> {} emb; patch={:.0} pre={:.0} layers={:.0} total={:.0} ms",
                width, height, tw, th, gh, gw, n_out, t_patch, t_pre, t_layers, total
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
    fn smart_resize_matches_muse_rules() {
        assert_eq!(smart_resize(896, 896, 1024), (896, 896));
        assert_eq!(smart_resize(896, 448, 1024), (896, 448));
        assert_eq!(smart_resize(448, 896, 1024), (448, 896));
        assert_eq!(smart_resize(64, 64, 1024), (84, 84));
        assert_eq!(smart_resize(64, 128, 1024), (56, 112));
        assert_eq!(smart_resize(128, 128, 1024), (140, 140));
        assert_eq!(smart_resize(32, 32, 1024), (56, 56));
        assert_eq!(smart_resize(100, 100, 1024), (112, 112));
        assert_eq!(smart_resize(897, 896, 1024), (896, 896));
        // llama b13565 table cases (input WxH -> target WxH, returned HxW)
        assert_eq!(smart_resize(768, 1024, 1024), (756, 1008));
        assert_eq!(smart_resize(200, 300, 1024), (196, 308));
        assert_eq!(smart_resize(480, 640, 1024), (476, 644));
        assert_eq!(smart_resize(100, 200, 1024), (112, 224));
        assert_eq!(smart_resize(500, 1500, 1024), (504, 1512));
        assert_eq!(smart_resize(1000, 1000, 1024), (896, 896));
    }

    #[test]
    fn expand_image_placeholders_positions_and_errors() {
        let mk = |n_out: usize, tag: f32| VisionEmbeddings {
            embeddings: vec![tag; n_out * 6656],
            n_out,
            grid_h: 2,
            grid_w: 2,
            width: 28,
            height: 28,
        };
        let imgs = [mk(3, 1.0), mk(2, 2.0)];
        let tokens = vec![7, IMAGE_PATCH_TOKEN, 8, IMAGE_PATCH_TOKEN, 9];
        let (ids, ranges) = expand_image_placeholders(tokens, &imgs).unwrap();
        assert_eq!(
            ids,
            vec![
                7,
                IMAGE_START_TOKEN,
                IMAGE_PATCH_TOKEN,
                IMAGE_PATCH_TOKEN,
                IMAGE_PATCH_TOKEN,
                IMAGE_END_TOKEN,
                8,
                IMAGE_START_TOKEN,
                IMAGE_PATCH_TOKEN,
                IMAGE_PATCH_TOKEN,
                IMAGE_END_TOKEN,
                9
            ]
        );
        assert_eq!(ranges.len(), 2);
        assert_eq!(ranges[0].0, 2);
        assert_eq!(ranges[0].1.len(), 3 * 6656);
        assert!(ranges[0].1.iter().all(|&v| v == 1.0));
        assert_eq!(ranges[1].0, 8);
        assert_eq!(ranges[1].1.len(), 2 * 6656);
        assert!(ranges[1].1.iter().all(|&v| v == 2.0));

        // More placeholders than images.
        let e = expand_image_placeholders(vec![IMAGE_PATCH_TOKEN, IMAGE_PATCH_TOKEN], &imgs[..1])
            .unwrap_err();
        assert!(e.contains("more <|patch|>"), "{e}");
        // Fewer placeholders than images.
        let e = expand_image_placeholders(vec![1, 2], &imgs[..1]).unwrap_err();
        assert!(e.contains("placeholder(s) but 1 image"), "{e}");
        // No images, no placeholder: unchanged.
        let (ids, ranges) = expand_image_placeholders(vec![1, 2, 3], &[]).unwrap();
        assert_eq!(ids, vec![1, 2, 3]);
        assert!(ranges.is_empty());
    }

    #[test]
    fn window_plan_64_is_4_windows_of_1024_in_window_order() {
        let (idx, ranges) = window_plan(64, 64);
        assert_eq!(idx.len(), 4096);
        assert_eq!(ranges, vec![(0, 1024), (1024, 1024), (2048, 1024), (3072, 1024)]);
        // window (0,0): patches 0..31 rows x 0..31 cols
        assert_eq!(&idx[0..4], &[0, 1, 2, 3]);
        assert_eq!(idx[31], 31);
        assert_eq!(idx[32], 64);
        // window (0,1): rows 0..31, cols 32..63
        assert_eq!(&idx[1024..1028], &[32, 33, 34, 35]);
        // window (1,0): rows 32..63, cols 0..31
        assert_eq!(&idx[2048..2052], &[32 * 64, 32 * 64 + 1, 32 * 64 + 2, 32 * 64 + 3]);
        // last window: rows 32..63, cols 32..63
        assert_eq!(&idx[4092..4096], &[4092, 4093, 4094, 4095]);
    }

    #[test]
    fn gelu_and_pos_axis_sanity() {
        assert!((gelu_erf(0.0)).abs() < 1e-7);
        assert!((gelu_erf(1.0) - 0.8413447).abs() < 2e-4);
        assert!((gelu_erf(-1.0) + 0.1586553).abs() < 2e-4);
        // 32 -> 64 border-clamp bilinear: first/last target sample the edge
        // base positions (0.5*(0+1) coordinate -> idx0 border, idx63 -> base31).
        let mut base = vec![0f32; 32 * 32 * HIDDEN];
        for h in 0..32 {
            for w in 0..32 {
                base[(h * 32 + w) * HIDDEN] = (h * 100 + w) as f32;
            }
        }
        let pe = pos_embeddings(&base, 64, 64);
        assert_eq!(pe[0], 0.0);
        assert!((pe[(63 * 64 + 63) * HIDDEN] - (31.0 * 100.0 + 31.0)).abs() < 1e-4);
        // corner target (h=63,w=0) reads base (31,0) -> 3100
        assert!((pe[(63 * 64) * HIDDEN] - 3100.0).abs() < 1e-4);
    }

    /// Reference-pattern encode for numeric comparison with llama.cpp b13565
    /// encode dumps (`--image gray|red|cb`, 896x896). Ignored because it loads
    /// the 3.67 GiB mmproj and runs the full 50-layer ViT (~45 s on 16 threads).
    #[test]
    #[ignore]
    fn vision_encode_synthetic_reference() {
        let mm = std::env::var("INF_VISION_MMPROJ")
            .unwrap_or_else(|_| r"S:\qwen4\mmproj-muse-glimmer-1.5-30b-f16.gguf".into());
        let pattern = std::env::var("INF_VISION_PATTERN").unwrap_or_else(|_| "gray".into());
        let v = MuseVision::open(&mm).expect("open mmproj");
        let (w, h) = (896usize, 896usize);
        let mut pix = vec![0f32; w * h * 3];
        match pattern.as_str() {
            "gray" => pix.fill(0.5),
            "red" => {
                for px in pix.chunks_exact_mut(3) {
                    px[0] = 1.0;
                }
            }
            "cb" => {
                for y in 0..h {
                    for x in 0..w {
                        let val = if (x + y) % 2 == 0 { 1.0 } else { 0.0 };
                        let o = (y * w + x) * 3;
                        pix[o] = val;
                        pix[o + 1] = val;
                        pix[o + 2] = val;
                    }
                }
            }
            other => panic!("unknown pattern {other}"),
        }
        let emb = v
            .encode_normalized_rgb(&pix, w, h, 1024)
            .expect("encode");
        assert_eq!(emb.n_out, 1024);
        let sum: f64 = emb.embeddings.iter().map(|&x| x as f64).sum();
        eprintln!(
            "[vision-test] pattern={} n_out={} projected_sum_f64={:.4} first8={:?}",
            pattern,
            emb.n_out,
            sum,
            &emb.embeddings[..8]
        );
    }
}
