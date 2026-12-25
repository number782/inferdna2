//! CPU backend for Meta Muse-Glimmer-1.5-30B (`muse-glimmer` GGUF).
//!
//! The text decoder is a 52-layer dense transformer (hidden 6656, FFN 19968,
//! 32 query / 2 KV heads x 128, 3:1 sliding-window+RoPE / NoPE full attention,
//! gated attention output, post-attention and post-FFN RMSNorm eps 1e-8,
//! logit scale + tanh softcap 20, separate Q5_K LM head).
//!
//! Muse-Glimmer's IQ3_XXS weights are 10.7 GiB, which does not fit the RX
//! 6600M's VRAM budget, so this backend runs the dense model on the CPU from
//! the mmap'd GGUF with AVX2 kernels matching llama.cpp's Q8_K activation
//! quantization:
//! - IQ3_XXS x Q8_K (`ggml_vec_dot_iq3_xxs_q8_K` layout: grid + even-sign
//!   tables, `maddubs`/`madd`),
//! - Q5_K x Q8_K for the LM head (bsums min term + 5-bit high bit planes),
//! - Q4_K x F32 for the tiny K/V projections,
//! - f32 RMSNorm, QK-norm, RoPE (NEOX), GQA softmax attention, SwiGLU FFN.
//!
//! The forward is token-by-token; prompt prefill runs the same path (the head
//! is skipped for all but the last prompt token). `inferdna2 flow` reports
//! this backend as the current Muse route; the Vulkan hybrid route is future
//! work (the full model cannot stay resident on this 8 GiB card).

use inferdna2_gguf::iq_tables::{IQ3XXS_GRID, KSIGNS_IQ2XS};
use inferdna2_gguf::{dequantize_row, GgmlType, Gguf};
use inferdna2_model::ModelConfig;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::Instant;

const QK_K: usize = 256;

/// Windows 11 Power Throttling (EcoQoS) parks a windowless process's threads
/// on a couple of cores after a few seconds, collapsing CPU throughput even
/// though every worker is runnable. ggml/llama.cpp exempt themselves via
/// `SetProcessInformation(ProcessPowerThrottling, StateMask=0)`; do the same
/// for this CPU backend (`INF_MUSE_ECOQOS=1` keeps Windows' default).
#[cfg(windows)]
pub(crate) fn disable_power_throttling() -> bool {
    use std::ffi::c_void;
    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    const PROCESS_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const PROCESS_POWER_THROTTLING_EXECUTION_SPEED: u32 = 1;
    const PROCESS_POWER_THROTTLING: u32 = 4;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn SetProcessInformation(
            process: *mut c_void,
            class: u32,
            info: *mut c_void,
            size: u32,
        ) -> i32;
    }
    let mut state = PowerThrottlingState {
        version: PROCESS_POWER_THROTTLING_CURRENT_VERSION,
        control_mask: PROCESS_POWER_THROTTLING_EXECUTION_SPEED,
        state_mask: 0,
    };
    unsafe {
        SetProcessInformation(
            GetCurrentProcess(),
            PROCESS_POWER_THROTTLING,
            &mut state as *mut _ as *mut c_void,
            std::mem::size_of::<PowerThrottlingState>() as u32,
        ) != 0
    }
}

#[cfg(not(windows))]
pub(crate) fn disable_power_throttling() -> bool {
    false
}

#[inline]
pub(crate) fn f16_to_f32(h: u16) -> f32 {
    let s = ((h >> 15) & 1) as u32;
    let e = ((h >> 10) & 0x1f) as u32;
    let m = (h & 0x3ff) as u32;
    let bits = if e == 0 {
        if m == 0 {
            s << 31
        } else {
            let mut e2 = 127 - 14;
            let mut m2 = m;
            while (m2 & 0x400) == 0 {
                m2 <<= 1;
                e2 -= 1;
            }
            m2 &= 0x3ff;
            (s << 31) | ((e2 as u32) << 23) | (m2 << 13)
        }
    } else if e == 31 {
        (s << 31) | 0x7f80_0000 | (m << 13)
    } else {
        (s << 31) | ((e + 112) << 23) | (m << 13)
    };
    f32::from_bits(bits)
}

#[inline]
fn f16_at(row: &[u8], off: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([row[off], row[off + 1]]))
}

fn row_bytes_for(ty: GgmlType, in_dim: usize) -> usize {
    let nb = in_dim / QK_K;
    match ty {
        GgmlType::IQ3_XXS => nb * 98,
        GgmlType::Q4_K => nb * 144,
        GgmlType::Q5_K => nb * 176,
        GgmlType::IQ3_S => nb * 110,
        _ => 0,
    }
}

// ------------------------------------------------------------------ pool

pub(crate) struct SendPtr<T>(pub(crate) *mut T);
impl<T> Clone for SendPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SendPtr<T> {}
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    #[inline]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}

pub(crate) type Job = Box<dyn FnOnce() + Send + 'static>;

/// Small persistent pool: one row-range job per worker per matvec.
pub(crate) struct MusePool {
    senders: Vec<Sender<Job>>,
    done_tx: Sender<()>,
    done_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
    /// Panic messages from worker jobs (round 78: a panicking job used to
    /// stop sending `done`, deadlocking the caller forever; now it is
    /// recorded and re-raised on the calling thread after all jobs finish).
    errs: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl MusePool {
    pub(crate) fn new(threads: usize) -> Result<Self, String> {
        let n = threads.max(1);
        let (done_tx, done_rx) = channel::<()>();
        let mut senders = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);
        let errs = std::sync::Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        for t in 0..n {
            let (tx, rx) = channel::<Job>();
            let done = done_tx.clone();
            let errs = errs.clone();
            let h = std::thread::Builder::new()
                .name(format!("inferdna2-muse-{t}"))
                .spawn(move || loop {
                    let Ok(job) = rx.recv() else { break };
                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(job));
                    if let Err(e) = res {
                        let msg = if let Some(s) = e.downcast_ref::<&str>() {
                            (*s).to_string()
                        } else if let Some(s) = e.downcast_ref::<String>() {
                            s.clone()
                        } else {
                            "unknown worker panic".to_string()
                        };
                        if let Ok(mut v) = errs.lock() {
                            v.push(msg);
                        }
                    }
                    let _ = done.send(());
                })
                .map_err(|e| format!("muse cpu thread spawn: {e}"))?;
            senders.push(tx);
            handles.push(h);
        }
        Ok(Self {
            senders,
            done_tx,
            done_rx,
            handles,
            errs,
        })
    }

    pub(crate) fn threads(&self) -> usize {
        self.senders.len()
    }

    pub(crate) fn run(&self, jobs: Vec<Job>) {
        let n = jobs.len();
        if n == 0 {
            return;
        }
        let w = self.senders.len();
        for (i, job) in jobs.into_iter().enumerate() {
            let _ = self.senders[i % w].send(job);
        }
        for _ in 0..n {
            if self.done_rx.recv().is_err() {
                break;
            }
        }
        let panic_msg = self.errs.lock().ok().and_then(|mut v| {
            if v.is_empty() {
                None
            } else {
                Some(std::mem::take(&mut *v))
            }
        });
        if let Some(msgs) = panic_msg {
            panic!("muse cpu worker panic: {}", msgs.join("; "));
        }
    }
}

impl Drop for MusePool {
    fn drop(&mut self) {
        self.senders.clear();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

/// Evaluate `f(row)` for all rows in parallel and write to `out`.
fn par_rows<F>(pool: &MusePool, rows: usize, out: *mut f32, f: F)
where
    F: Fn(usize) -> f32 + Send + Sync + Copy + 'static,
{
    if rows == 0 {
        return;
    }
    let nt = pool.threads().max(1);
    let chunk = rows.div_ceil(nt).max(1);
    let out = SendPtr(out);
    let mut jobs: Vec<Job> = Vec::with_capacity(nt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            for r in r0..r1 {
                *out.get().add(r) = f(r);
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}

/// Batched variant: for every row `r` in a worker's range compute `f(r, t)`
/// for `t in 0..m` and write `out[t * out_stride + r]`. One weight row is
/// visited once for all `m` tokens (stays hot in L1/L2 across the batch).
fn par_rows_batch<F>(
    pool: &MusePool,
    rows: usize,
    m: usize,
    out: *mut f32,
    out_stride: usize,
    f: F,
) where
    F: Fn(usize, usize) -> f32 + Send + Sync + Copy + 'static,
{
    if rows == 0 || m == 0 {
        return;
    }
    let nt = pool.threads().max(1);
    let chunk = rows.div_ceil(nt).max(1);
    let out = SendPtr(out);
    let mut jobs: Vec<Job> = Vec::with_capacity(nt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            for r in r0..r1 {
                for t in 0..m {
                    *out.get().add(t * out_stride + r) = f(r, t);
                }
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}

/// Run `f(start, end)` over `n` work items split into one job per worker
/// (round 78: parallelize main-thread elementwise norms/SiLU/attention).
fn par_ranges<F>(pool: &MusePool, n: usize, f: F)
where
    F: Fn(usize, usize) + Send + Sync + Copy + 'static,
{
    if n == 0 {
        return;
    }
    let nt = pool.threads().max(1);
    let chunk = n.div_ceil(nt).max(1);
    let mut jobs: Vec<Job> = Vec::with_capacity(nt);
    let mut s = 0usize;
    while s < n {
        let a = s;
        let b = (s + chunk).min(n);
        jobs.push(Box::new(move || f(a, b)));
        s = b;
    }
    pool.run(jobs);
}

// ------------------------------------------------------------- Q8_K blocks

struct Q8K {
    blocks: usize,
    d: Vec<f32>,
    qs: Vec<i8>,
    bsums: Vec<i16>,
}

/// llama.cpp `quantize_row_q8_K_ref`: one scalar per 256 values, scale chosen
/// so the largest-magnitude value maps to -127 (`d = -max/127`, possibly
/// negative); 16-value i16 sums per block for the Q5_K min term.
fn quantize_q8k(x: &[f32]) -> Q8K {
    let nb = x.len() / QK_K;
    let mut d = vec![0f32; nb];
    let mut qs = vec![0i8; nb * QK_K];
    let mut bsums = vec![0i16; nb * 16];
    quantize_q8k_into(x, &mut d, &mut qs, &mut bsums);
    Q8K {
        blocks: nb,
        d,
        qs,
        bsums,
    }
}

fn quantize_q8k_into(x: &[f32], d: &mut [f32], qs: &mut [i8], bsums: &mut [i16]) {
    let nb = x.len() / QK_K;
    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            continue;
        }
        let iscale = -127.0f32 / max;
        d[b] = 1.0f32 / iscale;
        let qb = &mut qs[b * QK_K..(b + 1) * QK_K];
        for j in 0..QK_K {
            let v = (iscale * xb[j]).round();
            qb[j] = v.clamp(-127.0, 127.0) as i8;
        }
        for g in 0..16 {
            let mut s = 0i32;
            for j in 0..16 {
                s += qb[g * 16 + j] as i32;
            }
            bsums[b * 16 + g] = s as i16;
        }
    }
}

/// Dequantized Q8_K copy of `x` (block scale Ã— int8 value). The Vulkan GEMV
/// path uses f32 activations; feeding it the CPU path's Q8_K-quantized
/// activation keeps hybrid and CPU logits on the same side of near-ties.
/// `x.len()` must be a multiple of 256.
fn q8k_dequant(x: &[f32], out: &mut [f32]) {
    let nb = x.len() / QK_K;
    for b in 0..nb {
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0f32;
        let mut max = 0f32;
        for &v in xb {
            let ax = v.abs();
            if ax > amax {
                amax = ax;
                max = v;
            }
        }
        if amax == 0.0 {
            out[b * QK_K..(b + 1) * QK_K].fill(0.0);
            continue;
        }
        let iscale = -127.0f32 / max;
        let d = 1.0f32 / iscale;
        let ob = &mut out[b * QK_K..(b + 1) * QK_K];
        for j in 0..QK_K {
            let q = (iscale * xb[j]).round().clamp(-127.0, 127.0);
            ob[j] = q * d;
        }
    }
}

/// Activation handed to the Vulkan GEMVs. Default: Q8_K-quantized-then-
/// dequantized (same activation quantization the CPU kernels use, which
/// keeps hybrid logits close to the CPU path on near-ties). `INF_MUSE_Q8K=0`
/// uses the raw f32 activations instead (diagnostic / A-B).
fn gpu_input<'a>(src: &'a [f32], xq: &'a mut [f32], use_q8k: bool) -> &'a [f32] {
    if use_q8k {
        q8k_dequant(src, xq);
        &xq[..src.len()]
    } else {
        src
    }
}

/// Quantize `m` rows of `dim` f32 values in parallel (round 79); used by
/// chunked prefill where the per-token scalar Q8_K quantization was a
/// measurable serial phase (ffn_act 55x19968 x 52 layers).
fn quantize_q8k_rows(pool: &MusePool, x: &[f32], m: usize, dim: usize) -> Vec<Q8K> {
    let nb = dim / QK_K;
    let mut out: Vec<Q8K> = (0..m)
        .map(|_| Q8K {
            blocks: nb,
            d: vec![0f32; nb],
            qs: vec![0i8; nb * QK_K],
            bsums: vec![0i16; nb * 16],
        })
        .collect();
    if m == 0 {
        return out;
    }
    if m == 1 {
        out[0] = quantize_q8k(&x[..dim]);
        return out;
    }
    let xp = SendPtr(x.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    par_ranges(pool, m, move |t0, t1| unsafe {
        for t in t0..t1 {
            let q = &mut *op.get().add(t);
            let xb = std::slice::from_raw_parts(xp.get().add(t * dim), dim);
            quantize_q8k_into(xb, &mut q.d, &mut q.qs, &mut q.bsums);
        }
    });
    out
}

// ------------------------------------------------------------- IQ3_XXS dot

/// `keven_signs_q2xs` expanded to 8 sign bytes stored in a u64 (byte j = 0xff
/// when sign bit j is set, else 0x01).
const fn make_signs64() -> [u64; 128] {
    let mut out = [0u64; 128];
    let mut i = 0usize;
    while i < 128 {
        let m = KSIGNS_IQ2XS[i];
        let mut v = 0u64;
        let mut j = 0usize;
        while j < 8 {
            let byte = if (m >> j) & 1 != 0 { 0xffu8 } else { 0x01u8 };
            v |= (byte as u64) << (8 * j);
            j += 1;
        }
        out[i] = v;
        i += 1;
    }
    out
}

static SIGNS64: [u64; 128] = make_signs64();

fn iq3xxs_dot_q8k_scalar(row: &[u8], xq: &Q8K) -> f32 {
    let nb = xq.blocks;
    let mut out = 0f32;
    for b in 0..nb {
        let p = b * 98;
        let d = f16_at(row, p) * xq.d[b];
        let qs = &row[p + 2..p + 66];
        let ss = &row[p + 66..p + 98];
        let q8 = &xq.qs[b * QK_K..(b + 1) * QK_K];
        for sub in 0..8usize {
            let aux = u32::from_le_bytes([
                ss[4 * sub],
                ss[4 * sub + 1],
                ss[4 * sub + 2],
                ss[4 * sub + 3],
            ]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let mut sum = 0f32;
            for l in 0..4usize {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize];
                let g1 = IQ3XXS_GRID[qs[8 * sub + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * sub + 2 * l + 1] as usize];
                let base = 32 * sub + 8 * l;
                for k in 0..4usize {
                    let v = ((g1 >> (8 * k)) & 0xFF) as f32;
                    let s = if (signs >> k) & 1 != 0 { -1.0 } else { 1.0 };
                    sum += v * s * q8[base + k] as f32;
                }
                for k in 0..4usize {
                    let v = ((g2 >> (8 * k)) & 0xFF) as f32;
                    let s = if (signs >> (4 + k)) & 1 != 0 { -1.0 } else { 1.0 };
                    sum += v * s * q8[base + 4 + k] as f32;
                }
            }
            out += db * sum;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq3xxs_dot_q8k_avx2(row: &[u8], xq: &Q8K) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let nb = xq.blocks;
    let mut accumf = _mm256_setzero_ps();
    for i in 0..nb {
        let p = i * 98;
        let d = f16_at(row, p) * xq.d[i];
        let q3 = row[p + 2..].as_ptr();
        let gas = row[p + 66..].as_ptr();
        let q8 = xq.qs[i * QK_K..].as_ptr() as *const i8;
        let mut sumi1 = _mm256_setzero_si256();
        let mut sumi2 = _mm256_setzero_si256();
        let mut q3o = 0usize;
        let mut gaso = 0usize;
        let mut q8o = 0usize;
        let mut ib = 0usize;
        while ib < 8 {
            let q8_1 = _mm256_loadu_si256(q8.add(q8o) as *const __m256i);
            q8o += 32;
            let q8_2 = _mm256_loadu_si256(q8.add(q8o) as *const __m256i);
            q8o += 32;
            let q2_1 = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            q3o += 8;
            let q2_2 = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            q3o += 8;
            let aux0 = u32::from_le_bytes([
                *gas.add(gaso),
                *gas.add(gaso + 1),
                *gas.add(gaso + 2),
                *gas.add(gaso + 3),
            ]);
            let aux1 = u32::from_le_bytes([
                *gas.add(gaso + 4),
                *gas.add(gaso + 5),
                *gas.add(gaso + 6),
                *gas.add(gaso + 7),
            ]);
            gaso += 8;
            let s2_1 = _mm256_set_epi64x(
                SIGNS64[((aux0 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux0 & 127) as usize] as i64,
            );
            let s2_2 = _mm256_set_epi64x(
                SIGNS64[((aux1 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux1 & 127) as usize] as i64,
            );
            let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
            let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
            let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            let ls1 = (aux0 >> 28) as i16;
            let ls2 = (aux1 >> 28) as i16;
            let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
            ib += 2;
        }
        accumf = _mm256_fmadd_ps(
            _mm256_set1_ps(d),
            _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)),
            accumf,
        );
    }
    0.25f32 * hsum(accumf)
}

fn iq3xxs_dot_q8k(row: &[u8], xq: &Q8K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { iq3xxs_dot_q8k_avx2(row, xq) };
        }
    }
    iq3xxs_dot_q8k_scalar(row, xq)
}

/// Four tokens against one IQ3_XXS row at once. The grid/sign/scale decoding
/// (the expensive part of the scalar work) happens once per 64 weights and
/// is shared by all four tokens; only the q8 load/sign/maddubs dot is per
/// token. Used by batched prompt prefill so a weight block pays its table
/// lookups 4x less often.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq3xxs_dot_q8k_m4_avx2(row: &[u8], xs: &[&Q8K; 4]) -> [f32; 4] {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let nb = xs[0].blocks;
    let q8base = [
        xs[0].qs.as_ptr() as *const i8,
        xs[1].qs.as_ptr() as *const i8,
        xs[2].qs.as_ptr() as *const i8,
        xs[3].qs.as_ptr() as *const i8,
    ];
    let z = _mm256_setzero_ps();
    let mut acc = [z, z, z, z];
    for i in 0..nb {
        let p = i * 98;
        let d0 = f16_at(row, p);
        let q3 = row[p + 2..].as_ptr();
        let gas = row[p + 66..].as_ptr();
        let zs = _mm256_setzero_si256();
        let mut sumi = [zs, zs, zs, zs];
        let mut q3o = 0usize;
        let mut gaso = 0usize;
        let mut ib = 0usize;
        while ib < 8 {
            let q2_1 = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            q3o += 8;
            let q2_2 = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            q3o += 8;
            let aux0 = u32::from_le_bytes([
                *gas.add(gaso),
                *gas.add(gaso + 1),
                *gas.add(gaso + 2),
                *gas.add(gaso + 3),
            ]);
            let aux1 = u32::from_le_bytes([
                *gas.add(gaso + 4),
                *gas.add(gaso + 5),
                *gas.add(gaso + 6),
                *gas.add(gaso + 7),
            ]);
            gaso += 8;
            let s2_1 = _mm256_set_epi64x(
                SIGNS64[((aux0 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux0 & 127) as usize] as i64,
            );
            let s2_2 = _mm256_set_epi64x(
                SIGNS64[((aux1 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux1 & 127) as usize] as i64,
            );
            let ls1 = _mm256_set1_epi16((2 * ((aux0 >> 28) as i16)) + 1);
            let ls2 = _mm256_set1_epi16((2 * ((aux1 >> 28) as i16)) + 1);
            let q8off = i * QK_K + ib * 32;
            for t in 0..4 {
                let q8p = q8base[t].add(q8off);
                let q8_1 = _mm256_loadu_si256(q8p as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8p.add(32) as *const __m256i);
                let q8s_1 = _mm256_sign_epi8(q8_1, s2_1);
                let q8s_2 = _mm256_sign_epi8(q8_2, s2_2);
                let dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
                let p1 = _mm256_madd_epi16(dot1, ls1);
                let p2 = _mm256_madd_epi16(dot2, ls2);
                sumi[t] = _mm256_add_epi32(sumi[t], _mm256_add_epi32(p1, p2));
            }
            ib += 2;
        }
        for t in 0..4 {
            acc[t] = _mm256_fmadd_ps(
                _mm256_set1_ps(d0 * xs[t].d[i]),
                _mm256_cvtepi32_ps(sumi[t]),
                acc[t],
            );
        }
    }
    [
        0.25f32 * hsum(acc[0]),
        0.25f32 * hsum(acc[1]),
        0.25f32 * hsum(acc[2]),
        0.25f32 * hsum(acc[3]),
    ]
}

fn iq3xxs_dot_q8k_m4(row: &[u8], xs: &[&Q8K; 4]) -> [f32; 4] {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { iq3xxs_dot_q8k_m4_avx2(row, xs) };
        }
    }
    [
        iq3xxs_dot_q8k(row, xs[0]),
        iq3xxs_dot_q8k(row, xs[1]),
        iq3xxs_dot_q8k(row, xs[2]),
        iq3xxs_dot_q8k(row, xs[3]),
    ]
}

/// Many-token IQ3_XXS row dot (`1..=16` tokens): decode each 64-weight block's
/// grid/sign/scale once into stack-resident vectors, then reuse them for every
/// token in the chunk. This is the M4 idea generalized to the whole prompt
/// chunk so the LUT decode is amortized by up to 16x instead of 4x.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn iq3xxs_dot_q8k_many_avx2(row: &[u8], xs: &[&Q8K], out: &mut [f32]) {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let m = xs.len();
    debug_assert!(m >= 1 && m <= 16);
    let nb = xs[0].blocks;
    let z = _mm256_setzero_si256();
    let zf = _mm256_setzero_ps();
    let mut acc = [zf; 16];
    let mut q8base = [std::ptr::null::<i8>(); 16];
    for (t, xq) in xs.iter().enumerate() {
        q8base[t] = xq.qs.as_ptr() as *const i8;
    }
    for i in 0..nb {
        let p = i * 98;
        let di = f16_at(row, p);
        let q3 = row[p + 2..].as_ptr();
        let gas = row[p + 66..].as_ptr();
        let mut q2a = [z; 4];
        let mut q2b = [z; 4];
        let mut s2a = [z; 4];
        let mut s2b = [z; 4];
        let mut lsa = [0i16; 4];
        let mut lsb = [0i16; 4];
        for g in 0..4 {
            let mut q3o = g * 16;
            let mut gaso = g * 8;
            q2a[g] = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            q3o += 8;
            q2b[g] = _mm256_set_epi32(
                IQ3XXS_GRID[*q3.add(q3o + 7) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 6) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 5) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 4) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 3) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 2) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o + 1) as usize] as i32,
                IQ3XXS_GRID[*q3.add(q3o) as usize] as i32,
            );
            let aux0 = u32::from_le_bytes([
                *gas.add(gaso),
                *gas.add(gaso + 1),
                *gas.add(gaso + 2),
                *gas.add(gaso + 3),
            ]);
            let aux1 = u32::from_le_bytes([
                *gas.add(gaso + 4),
                *gas.add(gaso + 5),
                *gas.add(gaso + 6),
                *gas.add(gaso + 7),
            ]);
            gaso += 8;
            s2a[g] = _mm256_set_epi64x(
                SIGNS64[((aux0 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux0 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux0 & 127) as usize] as i64,
            );
            s2b[g] = _mm256_set_epi64x(
                SIGNS64[((aux1 >> 21) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 14) & 127) as usize] as i64,
                SIGNS64[((aux1 >> 7) & 127) as usize] as i64,
                SIGNS64[(aux1 & 127) as usize] as i64,
            );
            lsa[g] = (2 * ((aux0 >> 28) as i16)) + 1;
            lsb[g] = (2 * ((aux1 >> 28) as i16)) + 1;
        }
        for t in 0..m {
            let q8 = q8base[t].add(i * QK_K);
            let mut sumi = z;
            for g in 0..4 {
                let q8_1 = _mm256_loadu_si256(q8.add(g * 64) as *const __m256i);
                let q8_2 = _mm256_loadu_si256(q8.add(g * 64 + 32) as *const __m256i);
                let q8s_1 = _mm256_sign_epi8(q8_1, s2a[g]);
                let q8s_2 = _mm256_sign_epi8(q8_2, s2b[g]);
                let dot1 = _mm256_maddubs_epi16(q2a[g], q8s_1);
                let dot2 = _mm256_maddubs_epi16(q2b[g], q8s_2);
                let p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(lsa[g]));
                let p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(lsb[g]));
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));
            }
            let scale = di * xs[t].d[i];
            acc[t] = _mm256_fmadd_ps(
                _mm256_set1_ps(scale),
                _mm256_cvtepi32_ps(sumi),
                acc[t],
            );
        }
    }
    for t in 0..m {
        out[t] = 0.25f32 * hsum(acc[t]);
    }
}

fn iq3xxs_dot_q8k_many(row: &[u8], xs: &[&Q8K], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            unsafe { iq3xxs_dot_q8k_many_avx2(row, xs, out) };
            return;
        }
    }
    for (t, xq) in xs.iter().enumerate() {
        out[t] = iq3xxs_dot_q8k(row, xq);
    }
}

// ---------------------------------------------- IQ3_XXS tiled prompt GEMM
//
// Round 78: decode one 256-value weight block into signed bytes, then run
// `GROUP=8` token accumulators in YMM registers against it. The activation
// is pre-biased (`q1 = q8 ^ 0x80`, unsigned 0..255), so `maddubs(q1, w)`
// is direct; the 128*sum(w) bias is removed per block via a precomputed
// `corr = 128 * sum_s scale_s * sum(w)` (weights are signed, no min term
// for IQ3_XXS). Unlike the round-71 many kernel (which kept all 16 weight
// vectors live and spilled), the inner loop only holds 8 accumulators + w +
// scale + temps, and the decoded 32-value weight chunk is reused for every
// token group of the block.

#[inline]
#[target_feature(enable = "avx2")]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_hadd_epi32(s, s);
    let s = _mm_hadd_epi32(s, s);
    _mm_cvtsi128_si32(s)
}

/// Decode one IQ3_XXS 256-value block into signed weight bytes (`[-62, 62]`),
/// per-32-value scales `(2*ls+1)` and the activation-bias correction
/// `corr = 128 * sum_s scale_s * sum(w_signed)`.
#[target_feature(enable = "avx2")]
unsafe fn iq3xxs_unpack_block_tile(
    blk: *const u8,
    qrow: *mut i8,
    scales: &mut [i16; 8],
) -> (f32, i32) {
    use std::arch::x86_64::*;
    let d = f16_to_f32(u16::from_le_bytes([*blk, *blk.add(1)])) * 0.25f32;
    let qs = blk.add(2);
    let gas = blk.add(66);
    let ones = _mm256_set1_epi8(1);
    let sel = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    let shuf = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3,
        3, 3, 3,
    );
    let mut corr_v = _mm256_setzero_si256();
    for ib in 0..8usize {
        let a = gas.add(ib * 4);
        let aux = u32::from_le_bytes([*a, *a.add(1), *a.add(2), *a.add(3)]);
        let scale = (((aux >> 28) & 15) as i32) * 2 + 1;
        scales[ib] = scale as i16;
        let qb = qs.add(ib * 8);
        let mut g = [0u64; 4];
        for l in 0..4usize {
            let e1 = *qb.add(2 * l) as usize;
            let e2 = *qb.add(2 * l + 1) as usize;
            g[l] = IQ3XXS_GRID[e1] as u64 | ((IQ3XXS_GRID[e2] as u64) << 32);
        }
        let v = _mm256_set_epi64x(g[3] as i64, g[2] as i64, g[1] as i64, g[0] as i64);
        let sbytes = KSIGNS_IQ2XS[((aux >> 0) & 127) as usize] as u32
            | ((KSIGNS_IQ2XS[((aux >> 7) & 127) as usize] as u32) << 8)
            | ((KSIGNS_IQ2XS[((aux >> 14) & 127) as usize] as u32) << 16)
            | ((KSIGNS_IQ2XS[((aux >> 21) & 127) as usize] as u32) << 24);
        let sv = _mm256_shuffle_epi8(_mm256_set1_epi32(sbytes as i32), shuf);
        let mask = _mm256_cmpeq_epi8(_mm256_and_si256(sv, sel), sel);
        let sgn = _mm256_or_si256(mask, ones);
        let w = _mm256_sign_epi8(v, sgn);
        _mm256_storeu_si256(qrow.add(ib * 32) as *mut __m256i, w);
        let wp = _mm256_maddubs_epi16(ones, w);
        let ws = _mm256_madd_epi16(_mm256_set1_epi16(scale as i16), wp);
        corr_v = _mm256_add_epi32(corr_v, ws);
    }
    (d, 128 * hsum_i32_avx2(corr_v))
}

/// Accumulate one weight row's contribution from K-block `b` into
/// `outrow[0..nt]`. `q1` is the pre-biased token matrix; within a row tile the
/// `b`-th 256-byte slice of every token stays hot in L1 across the 16 rows.
#[target_feature(enable = "avx2,fma")]
unsafe fn iq3xxs_tiled_add_block(
    qrow: *const i8,
    scales: &[i16; 8],
    d: f32,
    corr: i32,
    // Block-major pre-biased Q8_K matrix: [b][t][256], so one K-block's token
    // slice is contiguous (14 KiB for nt=55) instead of 6.6 KiB-strided.
    q1: *const u8,
    nt: usize,
    sd: *const f32,
    b: usize,
    outrow: &mut [f32],
) {
    use std::arch::x86_64::*;
    let z = _mm256_setzero_si256();
    let mut tg = 0usize;
    while tg < nt {
        let ntg = (nt - tg).min(8);
        let mut acc = [z; 8];
        for s in 0..8usize {
            let w = _mm256_loadu_si256(qrow.add(s * 32) as *const __m256i);
            let sc = _mm256_set1_epi16(scales[s]);
            let qb = q1.add((b * nt + tg) * 256 + s * 32);
            for t in 0..ntg {
                let qv = _mm256_loadu_si256(qb.add(t * 256) as *const __m256i);
                let d16 = _mm256_maddubs_epi16(qv, w);
                let d32 = _mm256_madd_epi16(d16, sc);
                acc[t] = _mm256_add_epi32(acc[t], d32);
            }
        }
        if ntg == 8 {
            // Reduce all 8 token accumulators with a hadd tree so token totals
            // land in lanes 0..7 of one vector (round 79; replaces 8 per-token
            // hsums + scalar packing). acc[t] = [p0..p7], pj = K positions
            // 4j..4j+3 of the current block.
            let h1 = _mm256_hadd_epi32(acc[0], acc[1]);
            let h2 = _mm256_hadd_epi32(acc[2], acc[3]);
            let h3 = _mm256_hadd_epi32(acc[4], acc[5]);
            let h4 = _mm256_hadd_epi32(acc[6], acc[7]);
            let q1 = _mm256_hadd_epi32(h1, h2);
            let q2 = _mm256_hadd_epi32(h3, h4);
            let lo = _mm256_permute2x128_si256::<0x20>(q1, q2);
            let hi = _mm256_permute2x128_si256::<0x31>(q1, q2);
            let si = _mm256_sub_epi32(_mm256_add_epi32(lo, hi), _mm256_set1_epi32(corr));
            let sf = _mm256_cvtepi32_ps(si);
            let sdc = _mm256_loadu_ps(sd.add(b * nt + tg));
            let v = _mm256_mul_ps(_mm256_mul_ps(sf, _mm256_set1_ps(d)), sdc);
            let o = _mm256_loadu_ps(outrow.as_ptr().add(tg));
            _mm256_storeu_ps(outrow.as_mut_ptr().add(tg), _mm256_add_ps(o, v));
        } else {
            for t in 0..ntg {
                let s = (hsum_i32_avx2(acc[t]) - corr) as f32;
                outrow[tg + t] += d * s * *sd.add(b * nt + tg + t);
            }
        }
        tg += 8;
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_iq3xxs_tiled_avx2(
    pool: &MusePool,
    m: MatLoc,
    base: *const u8,
    xs: &[Q8K],
    out: &mut [f32],
    out_stride: usize,
) {
    let nt = xs.len();
    if nt == 0 || m.out_dim == 0 {
        return;
    }
    let rows = m.out_dim;
    let nb = xs[0].blocks;
    let kdim = nb * QK_K;
    debug_assert_eq!(m.in_dim, kdim);
    let mut q1b = vec![0u8; nt * kdim];
    let mut sd = vec![0f32; nb * nt];
    for b in 0..nb {
        for t in 0..nt {
            let src = &xs[t].qs[b * QK_K..(b + 1) * QK_K];
            let dst = &mut q1b[(b * nt + t) * QK_K..(b * nt + t + 1) * QK_K];
            for (i, &v) in src.iter().enumerate() {
                dst[i] = (v as u8) ^ 0x80;
            }
            sd[b * nt + t] = xs[t].d[b];
        }
    }
    let q1p = SendPtr(q1b.as_ptr() as *mut u8);
    let sdp = SendPtr(sd.as_ptr() as *mut f32);
    let basep = SendPtr(base as *mut u8);
    let outp = SendPtr(out.as_mut_ptr());
    let off = m.off;
    let rb = m.row_bytes;
    // Row tile for the tiled kernel (default 16; env for tuning A/B).
    let rtile = std::env::var("INF_MUSE_TILE_R")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(16)
        .clamp(1, 64);
    let pnt = pool.threads().max(1);
    let chunk = rows.div_ceil(pnt).max(1);
    let mut jobs: Vec<Job> = Vec::with_capacity(pnt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            // Row tile: for each 256-K block, the token slice for block `b`
            // (nt*256 bytes, <= 32 KiB for nt=128) is reused across 16 rows
            // so it stays in L1 instead of being re-read per row/strided.
            let mut qrow = [0i8; 256];
            let mut scales = [0i16; 8];
            let mut rt = r0;
            while rt < r1 {
                let nr = (r1 - rt).min(rtile);
                let mut acc = vec![0f32; nr * nt];
                for b in 0..nb {
                    for rr in 0..nr {
                        let row = basep.get().add(off + (rt + rr) * rb);
                        let (d, corr) =
                            iq3xxs_unpack_block_tile(row.add(b * 98), qrow.as_mut_ptr(), &mut scales);
                        iq3xxs_tiled_add_block(
                            qrow.as_ptr(),
                            &scales,
                            d,
                            corr,
                            q1p.get(),
                            nt,
                            sdp.get(),
                            b,
                            &mut acc[rr * nt..(rr + 1) * nt],
                        );
                    }
                }
                for rr in 0..nr {
                    for t in 0..nt {
                        *outp.get().add(t * out_stride + rt + rr) = acc[rr * nt + t];
                    }
                }
                rt += nr;
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}


// --------------------------------------------------------------- Q5_K dot

const fn make_shuf_k4() -> [[u8; 32]; 8] {
    let mut t = [[0u8; 32]; 8];
    let mut i = 0usize;
    while i < 8 {
        let mut j = 0usize;
        while j < 32 {
            t[i][j] = if j % 2 == 0 { (2 * i) as u8 } else { (2 * i + 1) as u8 };
            j += 1;
        }
        i += 1;
    }
    t
}

static SHUF_K4: [[u8; 32]; 8] = make_shuf_k4();

fn q5k_dot_q8k_scalar(row: &[u8], xq: &Q8K) -> f32 {
    let nb = xq.blocks;
    let mut wbuf = vec![0f32; QK_K];
    let mut out = 0f32;
    for b in 0..nb {
        let p = b * 176;
        dequantize_row(GgmlType::Q5_K, &row[p..p + 176], &mut wbuf).expect("q5k dequant");
        let d = xq.d[b];
        let xb = &xq.qs[b * QK_K..(b + 1) * QK_K];
        for j in 0..QK_K {
            out += wbuf[j] * d * xb[j] as f32;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q5k_dot_q8k_avx2(row: &[u8], xq: &Q8K) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let nb = xq.blocks;
    let m4 = _mm256_set1_epi8(0x0f);
    let mzero = _mm_setzero_si128();
    let mone = _mm256_set1_epi8(1);
    let mut acc = _mm256_setzero_ps();
    let mut summs = 0f32;
    for i in 0..nb {
        let p = i * 176;
        // block_q5_K: d(0..2), dmin(2..4), scales(4..16), qh(16..48), qs(48..176)
        let q5 = row[p + 48..].as_ptr();
        let d = xq.d[i] * f16_at(row, p);
        let dmin = -xq.d[i] * f16_at(row, p + 2);
        let mut utmp = [0u32; 4];
        for k in 0..3 {
            let o = p + 4 + 4 * k;
            utmp[k] = u32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
        }
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let q8sums =
            _mm256_loadu_si256(xq.bsums[i * 16..].as_ptr() as *const __m256i);
        let q8s = _mm_hadd_epi16(
            _mm256_castsi256_si128(q8sums),
            _mm256_extracti128_si256::<1>(q8sums),
        );
        let prod = _mm_madd_epi16(
            _mm256_extracti128_si256::<1>(mins_and_scales),
            q8s,
        );
        let hsum0 = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * _mm_cvtsi128_si32(hsum0) as f32;

        let sc128 = _mm256_castsi256_si128(mins_and_scales);
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
        let hbits = _mm256_loadu_si256(row[p + 16..].as_ptr() as *const __m256i);
        let mut hmask = mone;
        let mut sumi = _mm256_setzero_si256();
        let mut bit = 0u32;
        let mut q5o = 0usize;
        for j in 0..4usize {
            let sh0 = _mm256_loadu_si256(
                SHUF_K4[2 * j].as_ptr() as *const __m256i
            );
            let sh1 = _mm256_loadu_si256(
                SHUF_K4[2 * j + 1].as_ptr() as *const __m256i
            );
            let scale_0 = _mm256_shuffle_epi8(scales, sh0);
            let scale_1 = _mm256_shuffle_epi8(scales, sh1);
            let q5bits = _mm256_loadu_si256(q5.add(q5o) as *const __m256i);
            q5o += 32;
            let q5l_0 = _mm256_and_si256(q5bits, m4);
            let cnt0 = _mm_cvtsi32_si128(bit as i32);
            let q5h_0 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), cnt0),
                4,
            );
            bit += 1;
            let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);
            let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            let cnt1 = _mm_cvtsi32_si128(bit as i32);
            let q5h_1 = _mm256_slli_epi16(
                _mm256_srl_epi16(_mm256_and_si256(hbits, hmask), cnt1),
                4,
            );
            bit += 1;
            let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);
            let q8o = i * QK_K + j * 64;
            let q8_0 = _mm256_loadu_si256(
                xq.qs[q8o..].as_ptr() as *const __m256i
            );
            let q8_1 = _mm256_loadu_si256(
                xq.qs[q8o + 32..].as_ptr() as *const __m256i
            );
            let p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            let p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
            let p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            let p16_1 = _mm256_madd_epi16(scale_1, p16_1);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }
        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }
    hsum(acc) + summs
}

fn q5k_dot_q8k(row: &[u8], xq: &Q8K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { q5k_dot_q8k_avx2(row, xq) };
        }
    }
    q5k_dot_q8k_scalar(row, xq)
}

/// Batched Q5_K x Q8_K dot for `m` tokens (m multiple of 4, <= 16): each
/// 176-byte weight block (d/dmin/scales/qh/qs) is decoded once per row and
/// reused for a group of 4 tokens; the min/bsums term is per token. This is
/// the LM-head analogue of the many-token IQ3_XXS prefill kernel: verify(k)
/// reads the 924 MB Q5_K head once instead of k times.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q5k_dot_q8k_many_avx2(row: &[u8], xs: &[&Q8K], out: &mut [f32]) {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsumi(v: __m256i) -> i32 {
        let lo = _mm256_castsi256_si128(v);
        let hi = _mm256_extracti128_si256::<1>(v);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_hadd_epi32(s, s);
        let s = _mm_hadd_epi32(s, s);
        _mm_cvtsi128_si32(s)
    }
    const KMASK1: u32 = 0x3f3f_3f3f;
    const KMASK2: u32 = 0x0f0f_0f0f;
    const KMASK3: u32 = 0x0303_0303;
    let m = xs.len();
    debug_assert!(m >= 4 && m <= 16 && m % 4 == 0);
    let nb = xs[0].blocks;
    let m4 = _mm256_set1_epi8(0x0f);
    let mzero = _mm_setzero_si128();
    let mone = _mm256_set1_epi8(1);
    let mut accf = [0f32; 16];
    let mut summs = [0f32; 16];
    for i in 0..nb {
        let p = i * 176;
        let q5 = row[p + 48..].as_ptr();
        let d_row = f16_at(row, p);
        let dmin_row = f16_at(row, p + 2);
        let mut utmp = [0u32; 4];
        for k in 0..3 {
            let o = p + 4 + 4 * k;
            utmp[k] = u32::from_le_bytes([row[o], row[o + 1], row[o + 2], row[o + 3]]);
        }
        utmp[3] = ((utmp[2] >> 4) & KMASK2) | (((utmp[1] >> 6) & KMASK3) << 4);
        let uaux = utmp[1] & KMASK1;
        utmp[1] = (utmp[2] & KMASK2) | (((utmp[0] >> 6) & KMASK3) << 4);
        utmp[2] = uaux;
        utmp[0] &= KMASK1;
        let mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(
            utmp[3] as i32,
            utmp[2] as i32,
            utmp[1] as i32,
            utmp[0] as i32,
        ));
        let sc128 = _mm256_castsi256_si128(mins_and_scales);
        let scales = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(sc128), sc128);
        let min_hi = _mm256_extracti128_si256::<1>(mins_and_scales);
        // Q5_K min term per token: sum over 16 subblocks of min*bsum (Q8_K).
        for t in 0..m {
            let q8sums = _mm256_loadu_si256(xs[t].bsums[i * 16..].as_ptr() as *const __m256i);
            let q8s = _mm_hadd_epi16(
                _mm256_castsi256_si128(q8sums),
                _mm256_extracti128_si256::<1>(q8sums),
            );
            let prod = _mm_madd_epi16(min_hi, q8s);
            let h0 = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
            summs[t] += (-xs[t].d[i] * dmin_row) * _mm_cvtsi128_si32(h0) as f32;
        }
        let hbits = _mm256_loadu_si256(row[p + 16..].as_ptr() as *const __m256i);
        let mut g = 0usize;
        while g < m {
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();
            let mut hmask = mone;
            let mut bit = 0u32;
            let mut q5o = 0usize;
            for j in 0..4usize {
                let sh0 = _mm256_loadu_si256(SHUF_K4[2 * j].as_ptr() as *const __m256i);
                let sh1 = _mm256_loadu_si256(SHUF_K4[2 * j + 1].as_ptr() as *const __m256i);
                let scale_0 = _mm256_shuffle_epi8(scales, sh0);
                let scale_1 = _mm256_shuffle_epi8(scales, sh1);
                let q5bits = _mm256_loadu_si256(q5.add(q5o) as *const __m256i);
                q5o += 32;
                let q5l_0 = _mm256_and_si256(q5bits, m4);
                let q5h_0 = _mm256_slli_epi16(
                    _mm256_srl_epi16(
                        _mm256_and_si256(hbits, hmask),
                        _mm_cvtsi32_si128(bit as i32),
                    ),
                    4,
                );
                bit += 1;
                hmask = _mm256_slli_epi16(hmask, 1);
                let q5_0 = _mm256_add_epi8(q5l_0, q5h_0);
                let q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
                let q5h_1 = _mm256_slli_epi16(
                    _mm256_srl_epi16(
                        _mm256_and_si256(hbits, hmask),
                        _mm_cvtsi32_si128(bit as i32),
                    ),
                    4,
                );
                bit += 1;
                hmask = _mm256_slli_epi16(hmask, 1);
                let q5_1 = _mm256_add_epi8(q5l_1, q5h_1);
                let q8o = i * QK_K + j * 64;
                macro_rules! dot_tok {
                    ($t:expr, $acc:ident) => {{
                        let xq = xs[g + $t];
                        let q8_0 =
                            _mm256_loadu_si256(xq.qs.as_ptr().add(q8o) as *const __m256i);
                        let q8_1 =
                            _mm256_loadu_si256(xq.qs.as_ptr().add(q8o + 32) as *const __m256i);
                        let p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
                        let p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
                        let p0 = _mm256_madd_epi16(scale_0, p16_0);
                        let p1 = _mm256_madd_epi16(scale_1, p16_1);
                        $acc = _mm256_add_epi32($acc, _mm256_add_epi32(p0, p1));
                    }};
                }
                dot_tok!(0, a0);
                dot_tok!(1, a1);
                dot_tok!(2, a2);
                dot_tok!(3, a3);
            }
            accf[g] += (xs[g].d[i] * d_row) * hsumi(a0) as f32;
            accf[g + 1] += (xs[g + 1].d[i] * d_row) * hsumi(a1) as f32;
            accf[g + 2] += (xs[g + 2].d[i] * d_row) * hsumi(a2) as f32;
            accf[g + 3] += (xs[g + 3].d[i] * d_row) * hsumi(a3) as f32;
            g += 4;
        }
    }
    for t in 0..m {
        out[t] = accf[t] + summs[t];
    }
}

fn q5k_dot_many(row: &[u8], xs: &[&Q8K], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if xs.len() >= 4
            && xs.len() % 4 == 0
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { q5k_dot_q8k_many_avx2(row, xs, out) };
            return;
        }
    }
    for (t, xq) in xs.iter().enumerate() {
        out[t] = q5k_dot_q8k(row, xq);
    }
}

// --------------------------------------------------------------- Q4_K dot

#[inline]
fn q4k_dot_scalar(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / QK_K;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 144;
        let d = f16_at(row, p);
        let dmin = f16_at(row, p + 2);
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        for j in 0..8usize {
            let (s, mn) = if j < 4 {
                ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as f32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as f32,
                )
            };
            let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
            let xq = &xb[j * 32..j * 32 + 32];
            let mut sumq = 0f32;
            let mut sumx = 0f32;
            for l in 0..32usize {
                let qv = if j % 2 == 0 { q[l] & 0xF } else { q[l] >> 4 } as f32;
                sumq += qv * xq[l];
                sumx += xq[l];
            }
            out += d * s * sumq - dmin * mn * sumx;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q4k_dot_avx2(row: &[u8], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let lo = _mm256_castps256_ps128(v);
        let hi = _mm256_extractf128_ps(v, 1);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_hadd_ps(s, s);
        let s = _mm_hadd_ps(s, s);
        _mm_cvtss_f32(s)
    }
    let nblocks = x.len() / QK_K;
    let mut out = 0f32;
    let mask = _mm256_set1_epi32(0xf);
    for b in 0..nblocks {
        let p = b * 144;
        let d = f16_at(row, p);
        let dmin = f16_at(row, p + 2);
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let xb = &x[b * QK_K..(b + 1) * QK_K];
        for g in 0..4usize {
            let j = 2 * g;
            let (se, mne) = if j < 4 {
                ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xf)) as f32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as f32,
                )
            };
            let j2 = j + 1;
            let (so, mno) = if j2 < 4 {
                ((sc[j2] & 63) as f32, (sc[j2 + 4] & 63) as f32)
            } else {
                (
                    (((sc[j2 - 4] >> 6) << 4) | (sc[j2 + 4] & 0xf)) as f32,
                    (((sc[j2] >> 6) << 4) | (sc[j2 + 4] >> 4)) as f32,
                )
            };
            let q = &qs[g * 32..g * 32 + 32];
            let xe = &xb[g * 64..g * 64 + 32];
            let xo = &xb[g * 64 + 32..g * 64 + 64];
            let mut sumq_e = _mm256_setzero_ps();
            let mut sumq_o = _mm256_setzero_ps();
            let mut sumx_e = _mm256_setzero_ps();
            let mut sumx_o = _mm256_setzero_ps();
            for c in (0..32usize).step_by(8) {
                let q8 = _mm_loadl_epi64(q.as_ptr().add(c) as *const __m128i);
                let q32 = _mm256_cvtepu8_epi32(q8);
                let lo = _mm256_and_si256(q32, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi32(q32, 4), mask);
                let lof = _mm256_cvtepi32_ps(lo);
                let hif = _mm256_cvtepi32_ps(hi);
                let xev = _mm256_loadu_ps(xe.as_ptr().add(c));
                let xov = _mm256_loadu_ps(xo.as_ptr().add(c));
                sumq_e = _mm256_fmadd_ps(lof, xev, sumq_e);
                sumq_o = _mm256_fmadd_ps(hif, xov, sumq_o);
                sumx_e = _mm256_add_ps(sumx_e, xev);
                sumx_o = _mm256_add_ps(sumx_o, xov);
            }
            out += d * se * hsum(sumq_e) - dmin * mne * hsum(sumx_e);
            out += d * so * hsum(sumq_o) - dmin * mno * hsum(sumx_o);
        }
    }
    out
}

/// Q4_K x Q8_K integer dot (AVX2): reference-style path for prefill K/V.
/// Weights `d*s*q - dmin*mn`; activations `dq*q8`; min term via Q8_K bsums.
#[target_feature(enable = "avx2")]
unsafe fn q4k_dot_q8k_avx2(row: &[u8], xq: &Q8K) -> f32 {
    use std::arch::x86_64::*;
    let nb = xq.blocks;
    let mut out = 0f32;
    let mask = _mm256_set1_epi8(0x0f);
    for b in 0..nb {
        let p = b * 144;
        let d = f16_at(row, p);
        let dmin = f16_at(row, p + 2);
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let q8 = &xq.qs[b * QK_K..(b + 1) * QK_K];
        let dq = xq.d[b];
        let mut sumi = _mm256_setzero_si256();
        let mut minsum = 0i32;
        for j in 0..8usize {
            let (s, mn) = if j < 4 {
                ((sc[j] & 63) as i32, (sc[j + 4] & 63) as i32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as i32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as i32,
                )
            };
            let qb = _mm256_loadu_si256(qs.as_ptr().add((j / 2) * 32) as *const __m256i);
            let nib = if j % 2 == 0 {
                _mm256_and_si256(qb, mask)
            } else {
                _mm256_and_si256(_mm256_srli_epi16(qb, 4), mask)
            };
            let qv = _mm256_loadu_si256(q8.as_ptr().add(j * 32) as *const __m256i);
            let dot = _mm256_maddubs_epi16(nib, qv);
            let scaled = _mm256_madd_epi16(dot, _mm256_set1_epi16(s as i16));
            sumi = _mm256_add_epi32(sumi, scaled);
            minsum += mn
                * (xq.bsums[b * 16 + 2 * j] as i32 + xq.bsums[b * 16 + 2 * j + 1] as i32);
        }
        let qsum = hsum_i32_avx2(sumi);
        out += d * dq * qsum as f32 - dmin * dq * minsum as f32;
    }
    out
}

fn q4k_dot_q8k_scalar(row: &[u8], xq: &Q8K) -> f32 {
    let nb = xq.blocks;
    let mut out = 0f32;
    for b in 0..nb {
        let p = b * 144;
        let d = f16_at(row, p);
        let dmin = f16_at(row, p + 2);
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let q8 = &xq.qs[b * QK_K..(b + 1) * QK_K];
        let dq = xq.d[b];
        let mut qsum = 0i32;
        let mut minsum = 0i32;
        for j in 0..8usize {
            let (s, mn) = if j < 4 {
                ((sc[j] & 63) as i32, (sc[j + 4] & 63) as i32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as i32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as i32,
                )
            };
            let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
            let mut ssum = 0i32;
            for l in 0..32usize {
                let nib = if j % 2 == 0 { q[l] & 0x0F } else { q[l] >> 4 } as i32;
                ssum += nib * q8[j * 32 + l] as i32;
            }
            qsum += s * ssum;
            minsum += mn
                * (xq.bsums[b * 16 + 2 * j] as i32 + xq.bsums[b * 16 + 2 * j + 1] as i32);
        }
        out += d * dq * qsum as f32 - dmin * dq * minsum as f32;
    }
    out
}

fn q4k_dot_q8k(row: &[u8], xq: &Q8K) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return unsafe { q4k_dot_q8k_avx2(row, xq) };
        }
    }
    q4k_dot_q8k_scalar(row, xq)
}

/// Q4_K batched matvec against Q8_K activations (prefill K/V); token-major
/// output `[t][row]` with `out_stride`.
fn gemm_q4k_q8k_batch(
    pool: &MusePool,
    m: MatLoc,
    base: *const u8,
    xs: &[Q8K],
    out: &mut [f32],
    out_stride: usize,
) {
    let nt = xs.len();
    if nt == 0 || m.out_dim == 0 {
        return;
    }
    let xsp = SendPtr(xs.as_ptr() as *mut Q8K);
    let basep = SendPtr(base as *mut u8);
    let outp = SendPtr(out.as_mut_ptr());
    let off = m.off;
    let rb = m.row_bytes;
    let rows = m.out_dim;
    let pnt = pool.threads().max(1);
    let chunk = rows.div_ceil(pnt).max(1);
    let mut jobs: Vec<Job> = Vec::with_capacity(pnt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            for r in r0..r1 {
                let row = std::slice::from_raw_parts(basep.get().add(off + r * rb), rb);
                for t in 0..nt {
                    let xq = &*xsp.get().add(t);
                    *outp.get().add(t * out_stride + r) = q4k_dot_q8k(row, xq);
                }
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}

fn q4k_dot(row: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { q4k_dot_avx2(row, x) };
        }
    }
    q4k_dot_scalar(row, x)
}

// -------------------------------------------------------------- norm / rope

fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / n as f32 + eps).sqrt();
    match w {
        Some(w) => {
            let wl = w.len();
            for i in 0..n {
                out[i] = x[i] * scale * w[i % wl];
            }
        }
        None => {
            for i in 0..n {
                out[i] = x[i] * scale;
            }
        }
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let scale = 1.0f32 / (ss / n as f32 + eps).sqrt();
    let wl = w.len();
    for i in 0..n {
        x[i] = x[i] * scale * w[i % wl];
    }
}

fn qk_norm(x: &mut [f32], w: &[f32], heads: usize, hd: usize, eps: f32) {
    let mut tmp = vec![0f32; hd];
    for h in 0..heads {
        let s = &mut x[h * hd..(h + 1) * hd];
        let mut ss = 0f32;
        for &v in s.iter() {
            ss += v * v;
        }
        let scale = 1.0f32 / (ss / hd as f32 + eps).sqrt();
        for i in 0..hd {
            tmp[i] = s[i] * scale * w[i];
        }
        s.copy_from_slice(&tmp);
    }
}

fn rope(x: &mut [f32], pos: u32, heads: usize, hd: usize, inv_freq: &[f32]) {
    let half = hd / 2;
    let p = pos as f32;
    let mut cs = vec![0f32; half];
    let mut sn = vec![0f32; half];
    for i in 0..half {
        let a = p * inv_freq[i];
        cs[i] = a.cos();
        sn[i] = a.sin();
    }
    for h in 0..heads {
        let s = &mut x[h * hd..(h + 1) * hd];
        for i in 0..half {
            // Muse-Glimmer uses llama.cpp LLAMA_ROPE_TYPE_NORM: consecutive
            // pairs (2i, 2i+1), not the NEOX half-split rotation.
            let x0 = s[2 * i];
            let x1 = s[2 * i + 1];
            s[2 * i] = x0 * cs[i] - x1 * sn[i];
            s[2 * i + 1] = x0 * sn[i] + x1 * cs[i];
        }
    }
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

// ------------------------------------------------------------- tensor locs

#[derive(Clone, Copy, Debug)]
pub(crate) struct MatLoc {
    pub(crate) off: usize,
    pub(crate) in_dim: usize,
    pub(crate) out_dim: usize,
    pub(crate) row_bytes: usize,
    pub(crate) ty: GgmlType,
}

pub(crate) struct MuseLayer {
    pub(crate) swa: bool,
    pub(crate) attn_norm: Vec<f32>,
    pub(crate) post_attn_norm: Vec<f32>,
    pub(crate) ffn_norm: Vec<f32>,
    pub(crate) post_ffn_norm: Vec<f32>,
    pub(crate) q_norm: Vec<f32>,
    pub(crate) k_norm: Vec<f32>,
    pub(crate) wq: MatLoc,
    pub(crate) wk: MatLoc,
    pub(crate) wv: MatLoc,
    pub(crate) wgate: MatLoc,
    pub(crate) wo: MatLoc,
    pub(crate) ffn_gate: MatLoc,
    pub(crate) ffn_up: MatLoc,
    pub(crate) ffn_down: MatLoc,
}

pub(crate) struct MuseParams {
    pub(crate) n_layers: usize,
    pub(crate) hidden: usize,
    pub(crate) ffn: usize,
    pub(crate) n_heads: usize,
    pub(crate) n_kv: usize,
    pub(crate) hd: usize,
    pub(crate) q_dim: usize,
    pub(crate) kv_dim: usize,
    pub(crate) vocab: usize,
    pub(crate) eps: f32,
    pub(crate) post_eps: f32,
    pub(crate) swa_window: u32,
    pub(crate) logit_scale: f32,
    pub(crate) logit_softcap: f32,
    pub(crate) inv_freq: Vec<f32>,
}

fn mat_loc(g: &Gguf, name: &str, in_dim: usize, out_dim: usize, ty: GgmlType) -> Result<MatLoc, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if t.ty != ty {
        return Err(format!(
            "tensor '{name}': expected {}, got {}",
            ty.name(),
            t.ty.name()
        ));
    }
    if t.dims.len() != 2 || t.dims[0] as usize != in_dim || t.dims[1] as usize != out_dim {
        return Err(format!(
            "tensor '{name}': expected dims [{in_dim}, {out_dim}], got {:?}",
            t.dims
        ));
    }
    let rb = row_bytes_for(ty, in_dim);
    if rb == 0 || t.byte_size < (out_dim * rb) as u64 {
        return Err(format!(
            "tensor '{name}': byte_size {} < {} rows x {} B",
            t.byte_size, out_dim, rb
        ));
    }
    Ok(MatLoc {
        off: t.offset as usize,
        in_dim,
        out_dim,
        row_bytes: rb,
        ty,
    })
}

fn load_f32(g: &Gguf, name: &str, want: usize) -> Result<Vec<f32>, String> {
    let b = g.tensor_bytes(name).ok_or_else(|| format!("missing tensor '{name}'"))?;
    if b.len() != want * 4 {
        return Err(format!(
            "tensor '{name}': expected {} F32 bytes, got {}",
            want * 4,
            b.len()
        ));
    }
    let mut v = Vec::with_capacity(want);
    for c in b.chunks_exact(4) {
        v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(v)
}

fn gemm_rows<F>(pool: &MusePool, m: MatLoc, base: *const u8, out: &mut [f32], f: F)
where
    F: Fn(&[u8]) -> f32 + Send + Sync + Copy + 'static,
{
    let off = m.off;
    let rb = m.row_bytes;
    let base = SendPtr(base as *mut u8);
    par_rows(pool, m.out_dim, out.as_mut_ptr(), move |r| {
        let row = unsafe { std::slice::from_raw_parts(base.get().add(off + r * rb), rb) };
        f(row)
    });
}

fn gemm_iq3xxs(pool: &MusePool, m: MatLoc, base: *const u8, xq: &Q8K, out: &mut [f32]) {
    let xqp = SendPtr(xq as *const Q8K as *mut Q8K);
    gemm_rows(pool, m, base, out, move |row| {
        iq3xxs_dot_q8k(row, unsafe { &*xqp.get() })
    });
}

fn gemm_q5k(pool: &MusePool, m: MatLoc, base: *const u8, xq: &Q8K, out: &mut [f32]) {
    let xqp = SendPtr(xq as *const Q8K as *mut Q8K);
    gemm_rows(pool, m, base, out, move |row| {
        q5k_dot_q8k(row, unsafe { &*xqp.get() })
    });
}

/// Batched Q5_K head: each head row is decoded once and dotted with all `xs`
/// (padded to a multiple of 4, duplicate last token ignored by caller). Output
/// is row-major `[token][row]` with `out_stride = vocab`.
fn gemm_q5k_batch(
    pool: &MusePool,
    m: MatLoc,
    base: *const u8,
    xs: &[Q8K],
    out: &mut [f32],
    out_stride: usize,
    m_pad: usize,
) {
    let nt = xs.len();
    if nt == 0 {
        return;
    }
    let _ = m_pad;
    let xsp = SendPtr(xs.as_ptr() as *mut Q8K);
    let base = SendPtr(base as *mut u8);
    let off = m.off;
    let rb = m.row_bytes;
    let rows = m.out_dim;
    let pnt = pool.threads().max(1);
    let chunk = rows.div_ceil(pnt).max(1);
    let outp = SendPtr(out.as_mut_ptr());
    let mut jobs: Vec<Job> = Vec::with_capacity(pnt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            let mut refs: [&Q8K; 16] = [&*xsp.get(); 16];
            for r in r0..r1 {
                let row = std::slice::from_raw_parts(base.get().add(off + r * rb), rb);
                // Process <=16 tokens per call; pad each group to a multiple
                // of 4 (duplicate last token) so the AVX2 many kernel runs.
                let mut g = 0usize;
                while g < nt {
                    let take = (nt - g).min(16);
                    let pad = (take + 3) & !3;
                    for t in 0..pad {
                        refs[t] = &*xsp.get().add(g + t.min(take - 1));
                    }
                    let mut vals = [0f32; 16];
                    q5k_dot_many(row, &refs[..pad], &mut vals[..pad]);
                    for t in 0..take {
                        *outp.get().add((g + t) * out_stride + r) = vals[t];
                    }
                    g += take;
                }
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}

fn gemm_q4k(pool: &MusePool, m: MatLoc, base: *const u8, x: &[f32], out: &mut [f32]) {
    let xp = SendPtr(x.as_ptr() as *mut f32);
    let xlen = x.len();
    gemm_rows(pool, m, base, out, move |row| {
        let xs = unsafe { std::slice::from_raw_parts(xp.get(), xlen) };
        q4k_dot(row, xs)
    });
}

fn gemm_iq3xxs_batch(
    pool: &MusePool,
    m: MatLoc,
    base: *const u8,
    xs: &[Q8K],
    out: &mut [f32],
    out_stride: usize,
) {
    let nt = xs.len();
    if nt == 0 {
        return;
    }
    // Round 78 tiled kernel: one weight-block decode serves all tokens in
    // groups of 8, token-batched outputs. Used for prompt prefill/verify
    // batches; `INF_MUSE_TILED=0` keeps the old many kernel for A/B.
    #[cfg(target_arch = "x86_64")]
    {
        let tiled = std::env::var("INF_MUSE_TILED").map(|v| v != "0").unwrap_or(true);
        if tiled
            && nt >= 4
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            unsafe { gemm_iq3xxs_tiled_avx2(pool, m, base, xs, out, out_stride) };
            return;
        }
    }
    let xsp = SendPtr(xs.as_ptr() as *mut Q8K);
    let off = m.off;
    let rb = m.row_bytes;
    let base = SendPtr(base as *mut u8);
    let rows = m.out_dim;
    let pnt = pool.threads().max(1);
    let chunk = rows.div_ceil(pnt).max(1);
    let out = SendPtr(out.as_mut_ptr());
    // Kernel selection: default = round-71 shared-decode many kernel;
    // INF_MUSE_M4=1 selects the round-70 4-token kernel for A/B.
    let use_many = std::env::var_os("INF_MUSE_M4").is_none();
    let mut jobs: Vec<Job> = Vec::with_capacity(pnt);
    let mut w = 0usize;
    while w * chunk < rows {
        let r0 = w * chunk;
        let r1 = (r0 + chunk).min(rows);
        jobs.push(Box::new(move || unsafe {
            let dummy = &*xsp.get();
            let mut refs: [&Q8K; 16] = [dummy; 16];
            for r in r0..r1 {
                let row = std::slice::from_raw_parts(base.get().add(off + r * rb), rb);
                // Arbitrary token count: process groups of <=16 so the
                // fixed refs/vals arrays are never overrun (round 78 fix:
                // INF_MUSE_BATCH>16 with snapshots disabled panicked here).
                let mut g = 0usize;
                while g < nt {
                    let cnt = (nt - g).min(16);
                    for t in 0..cnt {
                        refs[t] = &*xsp.get().add(g + t);
                    }
                    let mut vals = [0f32; 16];
                    if use_many || cnt < 4 {
                        iq3xxs_dot_q8k_many(row, &refs[..cnt], &mut vals[..cnt]);
                        for t in 0..cnt {
                            *out.get().add((g + t) * out_stride + r) = vals[t];
                        }
                        g += cnt;
                    } else {
                        // INF_MUSE_M4 A/B: groups of four, remainder many.
                        let mut q = 0usize;
                        while q + 4 <= cnt {
                            let arr = [refs[q], refs[q + 1], refs[q + 2], refs[q + 3]];
                            let v4 = iq3xxs_dot_q8k_m4(row, &arr);
                            for t in 0..4 {
                                *out.get().add((g + q + t) * out_stride + r) = v4[t];
                            }
                            q += 4;
                        }
                        if q < cnt {
                            iq3xxs_dot_q8k_many(row, &refs[q..cnt], &mut vals[..cnt - q]);
                            for t in 0..cnt - q {
                                *out.get().add((g + q + t) * out_stride + r) = vals[t];
                            }
                        }
                        g += cnt;
                    }
                }
            }
        }));
        w += 1;
    }
    pool.run(jobs);
}

/// Q4_K batched matvec with f32 activations (`xs` is `[m][in_dim]`).
fn gemm_q4k_batch(
    pool: &MusePool,
    m: MatLoc,
    base: *const u8,
    in_dim: usize,
    xs: &[f32],
    out: &mut [f32],
    out_stride: usize,
) {
    let nb = xs.len() / in_dim;
    let xsp = SendPtr(xs.as_ptr() as *mut f32);
    let off = m.off;
    let rb = m.row_bytes;
    let base = SendPtr(base as *mut u8);
    par_rows_batch(pool, m.out_dim, nb, out.as_mut_ptr(), out_stride, move |r, t| {
        let row = unsafe { std::slice::from_raw_parts(base.get().add(off + r * rb), rb) };
        let x = unsafe { std::slice::from_raw_parts(xsp.get().add(t * in_dim), in_dim) };
        q4k_dot(row, x)
    });
}

/// Round-133: tiled packed-Q4_K GEMM for the DFlash draft (`muse_dflash.rs`).
/// Raw GGUF rows `[out_dim][in_dim/256 * 144]` times f32 activations
/// `[tokens][in_dim]` -> `[tokens][out_dim]` row-major (`out_stride = out_dim`).
/// Per row: each 256-value Q4_K block is dequantized once into a 1 KiB scratch
/// and dotted (AVX2 FMA, 4 accumulators) against all `tokens <= 16` rows, so a
/// weight block is unpacked once instead of once per token (`q4k_dot` per token
/// was no faster than the f32 sgemm it replaced: ~110 GF both, 0.56 s ffn).
/// Weights stay packed: ~1.4 GiB per draft block instead of ~10 GiB f32.
pub(crate) fn dflash_q4k_gemm(
    pool: &MusePool,
    w: &[u8],
    out_dim: usize,
    in_dim: usize,
    xs: &[f32],
    tokens: usize,
    out: &mut [f32],
) {
    if out_dim == 0 || in_dim == 0 || tokens == 0 {
        return;
    }
    let rb = (in_dim / 256) * 144;
    let nb = in_dim / 256;
    assert!(tokens <= 16, "dflash_q4k_gemm tokens {tokens} > 16");
    debug_assert!(w.len() >= out_dim * rb);
    debug_assert!(xs.len() >= tokens * in_dim);
    debug_assert!(out.len() >= tokens * out_dim);
    let nt = pool.threads().max(1);
    let chunk = out_dim.div_ceil(nt).max(1);
    let wp = SendPtr(w.as_ptr() as *mut u8);
    let xp = SendPtr(xs.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    let mut jobs: Vec<Job> = Vec::with_capacity(nt);
    let mut r0 = 0usize;
    while r0 < out_dim {
        let r1 = (r0 + chunk).min(out_dim);
        jobs.push(Box::new(move || unsafe {
            // 8 output rows at a time: the 15-token x block stays hot in L1
            // and is reused by all 8 rows instead of being re-read per row.
            const RG: usize = 8;
            for rg in (r0..r1).step_by(RG) {
                let nr = (r1 - rg).min(RG);
                let mut acc = [[0f32; 16]; RG];
                let mut wbuf = [[0f32; 256]; RG];
                for b in 0..nb {
                    for rr in 0..nr {
                        let row = std::slice::from_raw_parts(wp.get().add((rg + rr) * rb + b * 144), 144);
                        dequant_q4k_block(row, &mut wbuf[rr]);
                    }
                    let bptr = xp.get().add(b * 256);
                    for t in 0..tokens {
                        let xrow = bptr.add(t * in_dim);
                        for rr in 0..nr {
                            acc[rr][t] += dot_256_avx2(&wbuf[rr], xrow);
                        }
                    }
                }
                for rr in 0..nr {
                    for t in 0..tokens {
                        *op.get().add(t * out_dim + rg + rr) = acc[rr][t];
                    }
                }
            }
        }));
        r0 = r1;
    }
    pool.run(jobs);
}

/// Dequantize one Q4_K block (144 bytes -> 256 f32) into `ob` (scalar; the
/// measured round-133 variant; an AVX2-nibble version was written but not
/// A/B-measured before the halt, so it is not carried).
#[inline]
fn dequant_q4k_block(row: &[u8], ob: &mut [f32; 256]) {
    let d = f16_to_f32(u16::from_le_bytes([row[0], row[1]]));
    let dmin = f16_to_f32(u16::from_le_bytes([row[2], row[3]]));
    let sc = &row[4..16];
    let qs = &row[16..144];
    for j in 0..8usize {
        let (s, mn) = if j < 4 {
            ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
        } else {
            (
                (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as f32,
                (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as f32,
            )
        };
        let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
        let mul = d * s;
        let add = dmin * mn;
        let o = &mut ob[j * 32..(j + 1) * 32];
        if j % 2 == 0 {
            for l in 0..32usize {
                o[l] = mul * (q[l] & 0xF) as f32 - add;
            }
        } else {
            for l in 0..32usize {
                o[l] = mul * (q[l] >> 4) as f32 - add;
            }
        }
    }
}

/// 256-float dot product (AVX2 FMA, 4 accumulators) with scalar fallback.
#[inline]
unsafe fn dot_256_avx2(a: &[f32; 256], b: *const f32) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
            return unsafe { dot_256_avx2_fma(a, b) };
        }
    }
    let bs = std::slice::from_raw_parts(b, 256);
    let mut s = 0f32;
    for i in 0..256 {
        s += a[i] * bs[i];
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_256_avx2_fma(a: &[f32; 256], b: *const f32) -> f32 {
    use core::arch::x86_64::*;
    let ap = a.as_ptr();
    let mut s0 = _mm256_setzero_ps();
    let mut s1 = _mm256_setzero_ps();
    let mut s2 = _mm256_setzero_ps();
    let mut s3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i < 256 {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(b.add(i)), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(b.add(i + 8)), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(b.add(i + 16)), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(b.add(i + 24)), s3);
        i += 32;
    }
    let s = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    let lo = _mm256_castps256_ps128(s);
    let hi = _mm256_extractf128_ps(s, 1);
    let q = _mm_add_ps(lo, hi);
    let q = _mm_add_ps(q, _mm_movehl_ps(q, q));
    let q = _mm_add_ss(q, _mm_shuffle_ps(q, q, 1));
    _mm_cvtss_f32(q)
}

// ---------------------------------------------------------------- attention

/// Causal GQA attention for one token at `pos`. `q` is [n_heads*hd]; caches are
/// [n_kv][max_ctx][hd] for one layer; `out` is [n_heads*hd].
#[allow(clippy::too_many_arguments)]
fn attention_scalar_heads(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    h0: usize,
    h1: usize,
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    let scale = 1.0f32 / (hd as f32).sqrt();
    let group = n_heads / n_kv;
    let start = if swa {
        (pos + 1).saturating_sub(window)
    } else {
        0
    };
    let n = pos + 1 - start;
    for h in h0..h1 {
        let kvh = h / group;
        let kbase = kvh * max_ctx * hd;
        let qh = &q[h * hd..(h + 1) * hd];
        let mut mx = f32::NEG_INFINITY;
        for ti in 0..n {
            let t = start + ti;
            let kt = &kc[kbase + t * hd..kbase + (t + 1) * hd];
            let mut d = 0f32;
            for i in 0..hd {
                d += qh[i] * kt[i];
            }
            let s = d * scale;
            scores[ti] = s;
            if s > mx {
                mx = s;
            }
        }
        let mut den = 0f32;
        for ti in 0..n {
            let e = (scores[ti] - mx).exp();
            scores[ti] = e;
            den += e;
        }
        let inv = 1.0f32 / den;
        let oh = &mut out[h * hd..(h + 1) * hd];
        for v in oh.iter_mut() {
            *v = 0.0;
        }
        for ti in 0..n {
            let t = start + ti;
            let w = scores[ti] * inv;
            let vt = &vc[kbase + t * hd..kbase + (t + 1) * hd];
            for i in 0..hd {
                oh[i] += w * vt[i];
            }
        }
    }
}

fn attention_scalar(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    attention_scalar_heads(
        q, kc, vc, out, scores, 0, n_heads, pos, n_heads, n_kv, hd, max_ctx, swa, window,
    );
}

/// AVX2/FMA attention: 8-wide dot products (qÂ·k) and 8-wide weighted V sums.
/// Wire-level math is identical to `attention_scalar`; only the f32 reduction
/// order differs, which is far below the Q8_K activation quantization noise.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn attention_avx2_heads(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    h0: usize,
    h1: usize,
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    use std::arch::x86_64::*;
    let scale = 1.0f32 / (hd as f32).sqrt();
    let group = n_heads / n_kv;
    let start = if swa {
        (pos + 1).saturating_sub(window)
    } else {
        0
    };
    let n = pos + 1 - start;
    let hd8 = hd & !7usize;
    let qp = q.as_ptr();
    let kp = kc.as_ptr();
    let vp = vc.as_ptr();
    let op = out.as_mut_ptr();
    let sp = scores.as_mut_ptr();
    for h in h0..h1 {
        let kvh = h / group;
        let kbase = kvh * max_ctx * hd;
        let qh = qp.add(h * hd);
        let mut mx = f32::NEG_INFINITY;
        for ti in 0..n {
            let t = start + ti;
            let kt = kp.add(kbase + t * hd);
            let mut acc = _mm256_setzero_ps();
            let mut i = 0usize;
            while i < hd8 {
                let qv = _mm256_loadu_ps(qh.add(i));
                let kv = _mm256_loadu_ps(kt.add(i));
                acc = _mm256_fmadd_ps(qv, kv, acc);
                i += 8;
            }
            let mut tmp = [0f32; 8];
            _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
            let mut d = tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
            while i < hd {
                d += *qh.add(i) * *kt.add(i);
                i += 1;
            }
            let s = d * scale;
            *sp.add(ti) = s;
            if s > mx {
                mx = s;
            }
        }
        let mut den = 0f32;
        for ti in 0..n {
            let e = (*sp.add(ti) - mx).exp();
            *sp.add(ti) = e;
            den += e;
        }
        let inv = 1.0 / den;
        let oh = op.add(h * hd);
        let mut i = 0usize;
        while i < hd8 {
            let mut acc = _mm256_setzero_ps();
            for ti in 0..n {
                let w = *sp.add(ti) * inv;
                let vt = vp.add(kbase + (start + ti) * hd + i);
                acc = _mm256_fmadd_ps(_mm256_set1_ps(w), _mm256_loadu_ps(vt), acc);
            }
            _mm256_storeu_ps(oh.add(i), acc);
            i += 8;
        }
        while i < hd {
            let mut a = 0f32;
            for ti in 0..n {
                a += *sp.add(ti) * inv * *vp.add(kbase + (start + ti) * hd + i);
            }
            *oh.add(i) = a;
            i += 1;
        }
    }
}

/// Dispatch a contiguous head range to the AVX2 or scalar per-head loop.
fn attention_heads(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    h0: usize,
    h1: usize,
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if hd % 8 == 0 && is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                attention_avx2_heads(
                    q, kc, vc, out, scores, h0, h1, pos, n_heads, n_kv, hd, max_ctx, swa, window,
                );
            }
            return;
        }
    }
    attention_scalar_heads(
        q, kc, vc, out, scores, h0, h1, pos, n_heads, n_kv, hd, max_ctx, swa, window,
    );
}

fn attention(
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    attention_heads(
        q, kc, vc, out, scores, 0, n_heads, pos, n_heads, n_kv, hd, max_ctx, swa, window,
    );
}

/// Parallel attention for a single token: split the query heads across the
/// CPU pool (each worker gets its own `max_ctx` score scratch at
/// `scores[worker*max_ctx..]`). Per-head math and reduction order are identical
/// to `attention`, so results are bit-identical to the serial path. Short
/// contexts stay serial (pool dispatch costs more than the work).
#[allow(clippy::too_many_arguments)]
fn attention_par(
    pool: &MusePool,
    q: &[f32],
    kc: &[f32],
    vc: &[f32],
    out: &mut [f32],
    scores: &mut [f32],
    pos: usize,
    n_heads: usize,
    n_kv: usize,
    hd: usize,
    max_ctx: usize,
    swa: bool,
    window: usize,
) {
    let nt = pool.threads().max(1);
    let n = if swa {
        (pos + 1).min(window)
    } else {
        pos + 1
    };
    // ~32 heads x 64 tokens x 128 dim: below this the serial AVX2 loop is
    // ~0.1-0.2 ms and the 25-30 us pool dispatch + scratch setup is not free.
    let force_serial = std::env::var("INF_MUSE_ATTN_PAR")
        .map(|v| v == "0")
        .unwrap_or(false);
    if force_serial || nt <= 1 || n_heads * n * hd < 32 * 64 * 128 || scores.len() < nt * max_ctx {
        attention(q, kc, vc, out, scores, pos, n_heads, n_kv, hd, max_ctx, swa, window);
        return;
    }
    let chunk = n_heads.div_ceil(nt);
    let jobs = n_heads.div_ceil(chunk);
    let qp = SendPtr(q.as_ptr() as *mut f32);
    let kp = SendPtr(kc.as_ptr() as *mut f32);
    let vp = SendPtr(vc.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    let sp = SendPtr(scores.as_mut_ptr());
    par_ranges(pool, jobs, move |j0, j1| unsafe {
        let qs = std::slice::from_raw_parts(qp.get(), n_heads * hd);
        let ks = std::slice::from_raw_parts(kp.get(), n_kv * max_ctx * hd);
        let vs = std::slice::from_raw_parts(vp.get(), n_kv * max_ctx * hd);
        let os_ = std::slice::from_raw_parts_mut(op.get(), n_heads * hd);
        for j in j0..j1 {
            let h0 = j * chunk;
            let h1 = (h0 + chunk).min(n_heads);
            if h0 >= h1 {
                continue;
            }
            let sc = std::slice::from_raw_parts_mut(sp.get().add(j * max_ctx), max_ctx);
            attention_heads(
                qs, ks, vs, os_, sc, h0, h1, pos, n_heads, n_kv, hd, max_ctx, swa, window,
            );
        }
    });
}

// ------------------------------------------------------------------- engine

/// One operation recorded by the round-134 rollback journal (see
/// `MuseCpu::verify_journal`): a forward that ran on a state that may already
/// differ from the CPU-verify baseline. Chunks keep their full original token
/// list so the replay uses the same batch width (CPU GEMM numerics depend on
/// `m`); `set_pos` drops ops that were rolled back completely.
#[derive(Clone, Debug)]
enum VerifyOp {
    /// Batched chunk. `verify = true`: baseline is a CPU verify chunk (replayed
    /// with the GPU chunk path disabled); `verify = false`: baseline is a normal
    /// prefill chunk (replayed with its normal GPU/CPU prefill mode).
    Chunk {
        start: usize,
        tokens: Vec<u32>,
        verify: bool,
    },
    /// Single-token decode: baseline is `forward_one` (normal GPU layer path).
    Decode { start: usize, token: u32 },
}

pub struct MuseCpu {
    cfg: ModelConfig,
    p: MuseParams,
    g: Gguf,
    token_embd_off: usize,
    token_embd_rb: usize,
    out_norm: Vec<f32>,
    output: MatLoc,
    layers: Vec<MuseLayer>,
    pool: MusePool,
    max_ctx: u32,
    pos: u32,
    // KV cache: [n_layer][n_kv][max_ctx][hd] f32.
    kcache: Vec<f32>,
    vcache: Vec<f32>,
    // Per-token scratch.
    x: Vec<f32>,
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    gate: Vec<f32>,
    attn: Vec<f32>,
    proj: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_act: Vec<f32>,
    ffn_down: Vec<f32>,
    scores: Vec<f32>,
    /// Per-worker score scratch for `attention_par` (`threads * max_ctx`).
    scores_par: Vec<f32>,
    last_logits: Vec<f32>,
    /// Per-token logits captured by `verify_drafts` (one vector per draft).
    verify_logits: Vec<Vec<f32>>,
    /// Image embedding rows injected at absolute text positions (each range is
    /// `(start_pos, rows)` with `rows.len() = n * hidden`; used by the prompt
    /// path instead of `token_embd` lookup, then weightless-RMSNormed).
    image_ranges: Vec<(usize, Vec<f32>)>,
    /// When set, every forward captures the residual inputs of the DFlash
    /// target layers (0-based 2,14,26,38,50) as `[token][5][hidden]` f32.
    tap_capture: bool,
    taps: Vec<f32>,
    /// Optional Vulkan projection/FFN/head offload for layers `0..ngl`.
    gpu: Option<crate::muse_gpu::MuseGpu>,
    ngl: usize,
    /// Scratch for Q8_K-dequantized GPU activations (see `q8k_dequant`).
    xq: Vec<f32>,
    /// Host-visible copies of the post-norm/rope K and raw V for the current
    /// GPU layer (kept into the host KV cache for snapshots/rollback).
    kout: Vec<f32>,
    vout: Vec<f32>,
    /// RoPE cos/sin table for the current position (GPU attention path).
    rope_cs: Vec<f32>,
    rope_pos: u32,
    /// Number of positions currently present in the VRAM KV caches of all
    /// offloaded layers; a mismatch with `pos` triggers `sync_gpu_kv`.
    gpu_kv_pos: usize,
    /// Context threshold for the VRAM attention/KV path: below it the host
    /// attention path (round-96 numerics) is used for id parity; at/above it
    /// the GPU attention shaders run. `usize::MAX` disables GPU attention
    /// (`INF_MUSE_GPU_ATTN=0`); `INF_MUSE_GPU_ATTN_MIN` overrides (default 64).
    gpu_attn_min: usize,
    /// Round-131 batched GPU chunk path: run offloaded layers' matmuls on GPU
    /// for prompt prefill chunks (`INF_MUSE_GPU_PREFILL=1`, default off) and/or
    /// for DFlash / prompt-lookup verify chunks. Round 134: verify is **on by
    /// default** (`INF_MUSE_GPU_VERIFY=0/off/false/no/empty` opts out, which
    /// also keeps `MuseGpu::open` batch staging allocation-free), gated to
    /// chunks `start >= gpu_verify_min_ctx` (auto default 32; explicit `=1`
    /// forces all chunks) with the near-tie fallback below keeping CPU-greedy
    /// parity. The CPU paths are unchanged when the flags are off.
    /// Round-132: GPU prefill is gated to chunks `m <= gpu_prefill_max`
    /// (`INF_MUSE_GPU_PREFILL_MAX`, default 16) because r131 measured a win
    /// for short chunks and a small loss at p2's 55-token chunk; `64` restores
    /// the old all-chunks behaviour.
    gpu_prefill: bool,
    gpu_verify: bool,
    /// Minimum chunk start position (context length before the verify chunk)
    /// that uses the GPU path in auto mode (round 134). Auto default
    /// (`INF_MUSE_GPU_VERIFY` unset) is 32: the measured short-prompt cases
    /// (context 2-19) were near-tie prone and DFlash is a net loss there, so
    /// they stay on the CPU baseline (no regression); p2 (context 55) is the
    /// measured GPU win. Explicit `INF_MUSE_GPU_VERIFY=1/on/...` forces all
    /// chunks (`min_ctx = 0`); `INF_MUSE_GPU_VERIFY_MIN_CTX` overrides either.
    gpu_verify_min_ctx: usize,
    /// Near-tie fallback threshold for GPU verify chunks (round 134): top-1
    /// minus top-2 margin of each GPU-logit row. If any row is below it, the
    /// whole chunk is replayed on the CPU path so logits, KV, taps and the
    /// resulting greedy tokens are the exact CPU-verify path.
    /// `INF_MUSE_GPU_VERIFY_MARGIN` overrides; `0` disables the fallback.
    gpu_verify_margin: f32,
    /// Round-134 rollback journal: ops applied since `verify_dirty_from`, the
    /// first position whose host KV/taps may differ from the CPU-verify
    /// baseline. Empty/None while the state matches the baseline. A near-tie
    /// fallback replays this journal on the CPU-baseline path before replaying
    /// the risky chunk, so the chunk starts from the exact CPU state (the plain
    /// "replay the chunk on the current state" was measured NOT to be enough:
    /// r131 had verify1-GPU rows 0.05 logit off, which still flipped the r131
    /// verify2 near-tie even though verify2 itself was replayed on the CPU).
    verify_journal: Vec<VerifyOp>,
    verify_dirty_from: Option<usize>,
    /// Number of GPU verify chunks replayed on the CPU by the near-tie
    /// fallback (round 134; diagnostic + ignored-test assertion).
    verify_fallbacks: u64,
    gpu_prefill_max: usize,
}

/// 0-based layer indices whose residual **inputs** (before attn_norm) are the
/// DFlash target features (GGUF `dflash.target_layers = [2,14,26,38,50]`).
pub(crate) const TARGET_TAP_LAYERS: [usize; 5] = [2, 14, 26, 38, 50];

/// Default near-tie fallback threshold for GPU verify chunks: a row whose
/// GPU-logit top-1/top-2 gap is below this is treated as unsafe and the chunk
/// is replayed on the CPU. GPU f32 accumulation vs CPU tiled Q8_K integer dot
/// moves scaled logits by up to ~1.6 (r131), and the r134 sweep's flipped
/// rows had GPU margins 0.0413/0.0480/0.0765 (CPU margins 0.0018-0.0985), so
/// 0.5 keeps a ~6.5x safety factor over the worst measured flip margin while
/// staying rare: all p2 chunks had min margins >= 2.41, and most rows are
/// 2-16.
pub(crate) const DEFAULT_GPU_VERIFY_MARGIN: f32 = 0.5;

/// `(top-1 token, top-1 value, top-1 minus top-2 margin)` of one logits row.
fn top1_margin(row: &[f32]) -> (u32, f32, f32) {
    let (mut i1, mut v1, mut v2) = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for (i, &x) in row.iter().enumerate() {
        if x > v1 {
            v2 = v1;
            v1 = x;
            i1 = i as u32;
        } else if x > v2 {
            v2 = x;
        }
    }
    (i1, v1, v1 - v2)
}

/// The least-safe row of `rows` whose top-1/top-2 margin is below `threshold`,
/// as `(row index, margin, top-1 token)`; `None` when every row is safe or
/// `threshold <= 0` (fallback disabled). Shared by the verify chunk path and
/// the unit test.
fn worst_near_tie(rows: &[Vec<f32>], threshold: f32) -> Option<(usize, f32, u32)> {
    if !(threshold > 0.0) {
        return None;
    }
    let mut worst: Option<(usize, f32, u32)> = None;
    for (i, row) in rows.iter().enumerate() {
        let (top1, _, margin) = top1_margin(row);
        if margin < threshold && worst.map(|(_, wm, _)| margin < wm).unwrap_or(true) {
            worst = Some((i, margin, top1));
        }
    }
    worst
}

#[inline]
fn gpu_verify_debug_on() -> bool {
    std::env::var_os("INF_MUSE_GPU_VERIFY_DEBUG").is_some()
}

/// One diagnostic line per verify chunk (`INF_MUSE_GPU_VERIFY_DEBUG=1`):
/// `path=cpu` on the CPU baseline, `path=gpu` on a GPU chunk (and again as
/// `path=cpu` for the replay when the near-tie fallback triggers). Used by the
/// r134 sweep to tune the margin threshold and record fallback rates.
fn verify_rows_debug(start: usize, m: usize, path: &str, rows: &[Vec<f32>]) {
    let mut top1 = Vec::with_capacity(rows.len());
    let mut margins = Vec::with_capacity(rows.len());
    for row in rows {
        let (t, _, mg) = top1_margin(row);
        top1.push(t);
        margins.push(format!("{mg:.4}"));
    }
    eprintln!(
        "[muse-verify-dbg] start={start} m={m} path={path} top1={top1:?} margins=[{}]",
        margins.join(", ")
    );
}

/// Round-131 opt-in chunk-path stage timers in microseconds, printed when
/// `INF_MUSE_GPU_CHUNK_PROF=1`: 0 qkv, 1 attn, 2 wo, 3 ffn (GPU offloaded
/// layers), 4 batch head, 5 everything else in the chunk.
static CHUNK_PROF: [AtomicU64; 6] = [
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
    AtomicU64::new(0),
];

#[inline]
fn chunk_prof_on() -> bool {
    std::env::var_os("INF_MUSE_GPU_CHUNK_PROF").is_some()
}

#[inline]
fn chunk_prof_add(i: usize, t: &Instant) {
    if chunk_prof_on() {
        CHUNK_PROF[i].fetch_add(t.elapsed().as_micros() as u64, Ordering::Relaxed);
    }
}

impl MuseCpu {
    pub fn new(g: Gguf, max_ctx: u32) -> Result<Self, String> {
        let ngl = std::env::var("INF_MUSE_NGL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0);
        Self::new_with_ngl(g, max_ctx, ngl)
    }

    /// Open the Muse backend with `ngl` decoder layers' projections/FFN (and
    /// the LM head when enabled) offloaded to Vulkan; `ngl = 0` is CPU-only.
    /// Attention, norms, KV state and snapshots stay on the host path.
    pub fn new_with_ngl(g: Gguf, max_ctx: u32, ngl: usize) -> Result<Self, String> {
        let gpu_attn_min = if std::env::var("INF_MUSE_GPU_ATTN")
            .map(|v| v != "0")
            .unwrap_or(true)
        {
            std::env::var("INF_MUSE_GPU_ATTN_MIN")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .unwrap_or(64)
        } else {
            usize::MAX
        };
        if std::env::var_os("INF_MUSE_ECOQOS").is_none() {
            disable_power_throttling();
        }
        let cfg = ModelConfig::from_gguf(&g)?;
        let muse = cfg
            .muse
            .as_ref()
            .ok_or_else(|| format!("MuseCpu requires muse-glimmer (got {})", cfg.arch))?
            .clone();
        if cfg.is_moe || cfg.n_experts != 0 {
            return Err("MuseCpu is for the dense Muse-Glimmer text decoder".into());
        }
        let n_layers = cfg.n_layers as usize;
        let hidden = cfg.hidden as usize;
        let ffn = cfg.ffn as usize;
        let n_heads = cfg.n_heads as usize;
        let n_kv = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let vocab = cfg.vocab as usize;
        if hidden % QK_K != 0 || ffn % QK_K != 0 || (n_heads * hd) % QK_K != 0 || (n_kv * hd) % QK_K != 0 {
            return Err(format!(
                "MuseCpu: hidden {hidden}, ffn {ffn}, q_dim {}, kv_dim {} must be multiples of 256",
                n_heads * hd,
                n_kv * hd
            ));
        }
        if hd % 2 != 0 || n_heads % n_kv != 0 {
            return Err(format!("MuseCpu: unsupported head geometry {n_heads}/{n_kv}x{hd}"));
        }
        let max_ctx = max_ctx.max(1);
        let q_dim = n_heads * hd;
        let kv_dim = n_kv * hd;
        let mut inv_freq = Vec::with_capacity(hd / 2);
        for i in 0..(hd / 2) {
            inv_freq.push(cfg.rope_theta.powf(-(2.0 * i as f32) / hd as f32));
        }
        let p = MuseParams {
            n_layers,
            hidden,
            ffn,
            n_heads,
            n_kv,
            hd,
            q_dim,
            kv_dim,
            vocab,
            eps: cfg.rms_eps,
            post_eps: muse.post_norm_eps,
            swa_window: muse.swa_window,
            logit_scale: muse.logit_scale,
            logit_softcap: muse.logit_softcap,
            inv_freq,
        };
        let t = g
            .tensor("token_embd.weight")
            .ok_or("missing tensor 'token_embd.weight'")?;
        if t.ty != GgmlType::IQ3_S {
            return Err(format!("token_embd.weight: expected IQ3_S, got {}", t.ty.name()));
        }
        let token_embd_rb = row_bytes_for(GgmlType::IQ3_S, hidden);
        if t.dims != vec![hidden as u64, vocab as u64] {
            return Err(format!("token_embd.weight: unexpected dims {:?}", t.dims));
        }
        let token_embd_off = t.offset as usize;
        let output = mat_loc(&g, "output.weight", hidden, vocab, GgmlType::Q5_K)?;
        let out_norm = load_f32(&g, "output_norm.weight", hidden)?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let b = format!("blk.{l}.");
            let swa = muse
                .swa_pattern
                .get(l)
                .copied()
                .unwrap_or(0)
                != 0;
            let qn = load_f32(&g, &format!("{b}attn_q_norm.weight"), hd)?;
            let kn = load_f32(&g, &format!("{b}attn_k_norm.weight"), hd)?;
            layers.push(MuseLayer {
                swa,
                attn_norm: load_f32(&g, &format!("{b}attn_norm.weight"), hidden)?,
                post_attn_norm: load_f32(&g, &format!("{b}post_attention_norm.weight"), hidden)?,
                ffn_norm: load_f32(&g, &format!("{b}ffn_norm.weight"), hidden)?,
                post_ffn_norm: load_f32(&g, &format!("{b}post_ffw_norm.weight"), hidden)?,
                q_norm: qn,
                k_norm: kn,
                wq: mat_loc(&g, &format!("{b}attn_q.weight"), hidden, q_dim, GgmlType::IQ3_XXS)?,
                wk: mat_loc(&g, &format!("{b}attn_k.weight"), hidden, kv_dim, GgmlType::Q4_K)?,
                wv: mat_loc(&g, &format!("{b}attn_v.weight"), hidden, kv_dim, GgmlType::Q4_K)?,
                wgate: mat_loc(&g, &format!("{b}attn_gate.weight"), hidden, q_dim, GgmlType::IQ3_XXS)?,
                wo: mat_loc(&g, &format!("{b}attn_output.weight"), q_dim, hidden, GgmlType::IQ3_XXS)?,
                ffn_gate: mat_loc(&g, &format!("{b}ffn_gate.weight"), hidden, ffn, GgmlType::IQ3_XXS)?,
                ffn_up: mat_loc(&g, &format!("{b}ffn_up.weight"), hidden, ffn, GgmlType::IQ3_XXS)?,
                ffn_down: mat_loc(&g, &format!("{b}ffn_down.weight"), ffn, hidden, GgmlType::IQ3_XXS)?,
            });
        }
        // Reading 200K rows of vocab logits on the CPU is bandwidth/stall
        // bound; 16 threads (all logical CPUs on the 5700X) measured fastest
        // (392 ms/step vs 564 ms at 8). INF_MUSE_THREADS overrides.
        let avail = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads = std::env::var("INF_MUSE_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(avail.clamp(1, 16))
            .clamp(1, 32);
        let pool = MusePool::new(threads)?;
        let kv_len = n_layers
            .checked_mul(n_kv)
            .and_then(|x| x.checked_mul(max_ctx as usize))
            .and_then(|x| x.checked_mul(hd))
            .ok_or("MuseCpu: KV cache size overflow")?;
        let mut kcache: Vec<f32> = Vec::new();
        let mut vcache: Vec<f32> = Vec::new();
        kcache
            .try_reserve_exact(kv_len)
            .map_err(|e| format!("MuseCpu: KV cache reserve failed ({e})"))?;
        vcache
            .try_reserve_exact(kv_len)
            .map_err(|e| format!("MuseCpu: KV cache reserve failed ({e})"))?;
        kcache.resize(kv_len, 0.0);
        vcache.resize(kv_len, 0.0);
        let ngl = ngl.min(n_layers);
        let want_head = std::env::var("INF_MUSE_GPU_HEAD")
            .map(|v| v != "0")
            .unwrap_or(true);
        let gpu = if ngl > 0 {
            // `MuseGpu::open` fits greedily: it keeps allocating layers until
            // VRAM is exhausted (or the requested `ngl` is reached) and then
            // adds the head only if it still fits. A single pass therefore
            // lands on the best split for the current VRAM budget without
            // uploading a rejected prefix repeatedly.
            match crate::muse_gpu::MuseGpu::open(
                &g,
                &p,
                &layers,
                &output,
                ngl,
                want_head,
                max_ctx as usize,
                p.swa_window as usize,
            ) {
                Ok(gpu) => {
                    eprintln!(
                        "[muse] GPU offload: {}/{} layers + {} head (Vulkan; GPU projections/FFN/head; GPU attention/KV {}; host norms/snapshots{})",
                        gpu.ngl(),
                        n_layers,
                        if gpu.has_head() { "GPU" } else { "CPU" },
                        if gpu_attn_min == usize::MAX { "off".to_string() } else { format!("for ctx >= {gpu_attn_min}") },
                        if gpu.ngl() < ngl { format!("; requested {ngl}, VRAM-limited") } else { String::new() }
                    );
                    Some(gpu)
                }
                Err(e) => {
                    eprintln!("[muse] GPU offload unavailable ({e}); running CPU-only");
                    None
                }
            }
        } else {
            None
        };
        let ngl = gpu.as_ref().map(|g| g.ngl()).unwrap_or(0);
        let nthreads = pool.threads().max(1);
        let gpu_prefill = std::env::var("INF_MUSE_GPU_PREFILL")
            .map(|v| v != "0")
            .unwrap_or(false);
        // Round 134: GPU verify defaults ON (`INF_MUSE_GPU_VERIFY=0/off/false/
        // no/empty` opts out); the near-tie fallback keeps CPU-greedy output.
        let gpu_verify = crate::muse_gpu::gpu_verify_env_on();
        let verify_explicit = std::env::var_os("INF_MUSE_GPU_VERIFY").is_some();
        let gpu_verify_min_ctx = std::env::var("INF_MUSE_GPU_VERIFY_MIN_CTX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(if verify_explicit { 0 } else { 32 });
        let gpu_verify_margin = std::env::var("INF_MUSE_GPU_VERIFY_MARGIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite() && *v >= 0.0)
            .unwrap_or(DEFAULT_GPU_VERIFY_MARGIN);
        let gpu_prefill_max = std::env::var("INF_MUSE_GPU_PREFILL_MAX")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .clamp(1, crate::muse_gpu::BATCH_M);
        if gpu.is_some() && gpu_verify {
            eprintln!(
                "[muse] GPU verify: on (chunks start>={}, {}; near-tie fallback margin {:.2})",
                gpu_verify_min_ctx,
                if verify_explicit { "explicit env" } else { "default auto gate" },
                gpu_verify_margin
            );
        }
        Ok(Self {
            cfg,
            p,
            g,
            token_embd_off,
            token_embd_rb,
            out_norm,
            output,
            layers,
            pool,
            max_ctx,
            pos: 0,
            kcache,
            vcache,
            x: vec![0.0; hidden],
            normed: vec![0.0; hidden],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            gate: vec![0.0; q_dim],
            attn: vec![0.0; q_dim],
            proj: vec![0.0; hidden],
            ffn_gate: vec![0.0; ffn],
            ffn_up: vec![0.0; ffn],
            ffn_act: vec![0.0; ffn],
            ffn_down: vec![0.0; hidden],
            scores: vec![0.0; max_ctx as usize],
            scores_par: vec![0.0; nthreads * max_ctx as usize],
            last_logits: vec![0.0; vocab],
            verify_logits: Vec::new(),
            image_ranges: Vec::new(),
            tap_capture: false,
            taps: Vec::new(),
            gpu,
            ngl,
            xq: vec![0.0; hidden.max(q_dim).max(ffn)],
            kout: vec![0.0; kv_dim],
            vout: vec![0.0; kv_dim],
            rope_cs: vec![0.0; hd],
            rope_pos: u32::MAX,
            gpu_kv_pos: 0,
            gpu_attn_min,
            gpu_prefill,
            gpu_verify,
            gpu_verify_min_ctx,
            gpu_verify_margin,
            verify_journal: Vec::new(),
            verify_dirty_from: None,
            verify_fallbacks: 0,
            gpu_prefill_max,
        })
    }

    /// Effective number of Vulkan-offloaded decoder layers (0 = CPU-only).
    pub fn gpu_ngl(&self) -> usize {
        self.ngl
    }

    /// Round-134 GPU verify knobs as resolved at open (`INF_MUSE_GPU_VERIFY`
    /// default on; `INF_MUSE_GPU_VERIFY_MARGIN` near-tie threshold).
    pub fn gpu_verify_enabled(&self) -> bool {
        self.gpu_verify
    }

    /// Near-tie fallback threshold in scaled-logit top-1/top-2 margin units
    /// (`0` = fallback disabled).
    pub fn gpu_verify_margin(&self) -> f32 {
        self.gpu_verify_margin
    }

    /// Minimum verify-chunk start position (context length) that uses the GPU
    /// path (`0` when forced by an explicit `INF_MUSE_GPU_VERIFY=1`; `32` on
    /// the default auto gate).
    pub fn gpu_verify_min_ctx(&self) -> usize {
        self.gpu_verify_min_ctx
    }

    /// Number of GPU verify chunks replayed on the CPU by the near-tie
    /// fallback so far (`INF_MUSE_GPU_VERIFY_MARGIN=0` keeps this at 0).
    pub fn verify_fallback_count(&self) -> u64 {
        self.verify_fallbacks
    }

    /// Enable/disable the opt-in batched GPU chunk path per chunk kind (tests
    /// and benchmarks); the CLI/`INF_MUSE_GPU_PREFILL`/`INF_MUSE_GPU_VERIFY`
    /// env flags set the same fields at open.
    pub fn set_gpu_chunk(&mut self, prefill: bool, verify: bool) {
        self.gpu_prefill = prefill;
        self.gpu_verify = verify;
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Inject image embeddings at absolute text positions for subsequent
    /// prefill calls (empty vec clears). Each tuple is `(start_pos, rows)` with
    /// contiguous `rows.len()=(end-start)*hidden` f32 rows (already projected
    /// by the vision tower; the prompt path applies the weightless RMSNorm).
    pub fn set_image_embeddings(&mut self, ranges: Vec<(usize, Vec<f32>)>) {
        self.image_ranges = ranges;
    }

    pub fn clear_image_embeddings(&mut self) {
        self.image_ranges.clear();
    }

    fn image_row(&self, pos: usize) -> Option<&[f32]> {
        let h = self.p.hidden;
        for (start, data) in &self.image_ranges {
            if pos >= *start {
                let off = (pos - *start).saturating_mul(h);
                if off + h <= data.len() {
                    return Some(&data[off..off + h]);
                }
            }
        }
        None
    }

    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }

    pub fn pos(&self) -> u32 {
        self.pos
    }

    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    /// Enable/disable DFlash target-tap capture (residuals entering layers
    /// `TARGET_TAP_LAYERS`). Disabling clears any buffered taps.
    pub fn set_tap_capture(&mut self, on: bool) {
        self.tap_capture = on;
        if !on {
            self.taps.clear();
        }
    }

    /// Take captured taps accumulated since the last call: flattened
    /// `[token][5][hidden]` in forward order.
    pub fn take_taps(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.taps)
    }

    /// Raw target `token_embd` rows (IQ3_S dequantized, **no** RMSNorm/scale).
    pub fn token_embd_rows_raw(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let h = self.p.hidden;
        let base = self.g.tensor_data_section().as_ptr();
        let mut out = vec![0f32; tokens.len() * h];
        for (t, &tok) in tokens.iter().enumerate() {
            if tok as usize >= self.p.vocab {
                return Err(format!("token id {tok} >= vocab {}", self.p.vocab));
            }
            let row = unsafe {
                std::slice::from_raw_parts(
                    base.add(self.token_embd_off + tok as usize * self.token_embd_rb),
                    self.token_embd_rb,
                )
            };
            dequantize_row(GgmlType::IQ3_S, row, &mut out[t * h..(t + 1) * h])?;
        }
        Ok(out)
    }

    /// Raw Q5_K head over already output-normed hidden rows `[n][hidden]`:
    /// returns `[n][vocab]` **without** logit_scale or tanh softcap (used for
    /// DFlash2 selector U_t / selector hidden inputs).
    pub fn raw_head_rows(&self, hidden: &[f32], n: usize) -> Result<Vec<f32>, String> {
        let h = self.p.hidden;
        let vocab = self.p.vocab;
        if hidden.len() < n * h {
            return Err("raw_head_rows: hidden buffer too short".into());
        }
        if n == 0 {
            return Ok(Vec::new());
        }
        if n > 16 {
            return Err(format!("raw_head_rows: {n} rows > 16"));
        }
        let qs: Vec<Q8K> = (0..n)
            .map(|t| quantize_q8k(&hidden[t * h..(t + 1) * h]))
            .collect();
        let m_pad = n.div_ceil(4) * 4;
        let mut out = vec![0f32; n * vocab];
        let base = self.g.tensor_data_section().as_ptr();
        gemm_q5k_batch(&self.pool, self.output, base, &qs, &mut out, vocab, m_pad);
        Ok(out)
    }

    /// Target verify with a leading anchor token: feeds `[anchor] + drafts`
    /// (<= 16 tokens) and returns one logits row per fed token (`k+1` rows).
    /// `verify_logits[0]` is the target distribution after the anchor (compared
    /// with `drafts[0]`); `verify_logits[i]` follows `drafts[i-1]`.
    pub fn verify_anchor_drafts(
        &mut self,
        anchor: u32,
        drafts: &[u32],
    ) -> Result<Vec<Vec<f32>>, String> {
        if drafts.len() + 1 > 16 {
            return Err(format!(
                "Muse anchor+verify batch {} exceeds 16 tokens",
                drafts.len() + 1
            ));
        }
        let mut toks = Vec::with_capacity(drafts.len() + 1);
        toks.push(anchor);
        toks.extend_from_slice(drafts);
        self.verify_logits.clear();
        self.forward_chunk_opts(&toks, false, true)?;
        Ok(std::mem::take(&mut self.verify_logits))
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.gpu_kv_pos = 0;
        self.rope_pos = u32::MAX;
        self.verify_journal.clear();
        self.verify_dirty_from = None;
    }

    pub fn set_pos(&mut self, pos: u32) {
        if pos <= self.max_ctx {
            self.pos = pos;
            self.trim_verify_journal(pos as usize);
        }
    }

    /// Trim the rollback journal when the session rewinds `pos` past rejected
    /// drafts: ops starting at/after `pos` are dropped. A chunk that starts
    /// before `pos` keeps its **full** original token list: the CPU batch GEMM
    /// numerics depend on the batch width (m=2 vs m=7 picks different
    /// kernels/padding), so replaying only the retained prefix would not
    /// reproduce the baseline rows bit-for-bit (measured 0.05 logit shift).
    /// Replaying the full chunk writes later rows too, but the following
    /// journal ops and the current chunk overwrite `[pos, ..)` just like the
    /// original run did. Rewinding to/before the first dirty position makes
    /// the state clean again.
    fn trim_verify_journal(&mut self, pos: usize) {
        let Some(dirty) = self.verify_dirty_from else {
            return;
        };
        if pos <= dirty {
            self.verify_journal.clear();
            self.verify_dirty_from = None;
            return;
        }
        let mut keep: Vec<VerifyOp> = Vec::with_capacity(self.verify_journal.len());
        for op in self.verify_journal.drain(..) {
            match op {
                VerifyOp::Chunk {
                    start,
                    tokens,
                    verify,
                } => {
                    if start >= pos {
                        continue;
                    }
                    keep.push(VerifyOp::Chunk {
                        start,
                        tokens,
                        verify,
                    });
                }
                VerifyOp::Decode { start, token } => {
                    if start >= pos {
                        continue;
                    }
                    keep.push(VerifyOp::Decode { start, token });
                }
            }
        }
        self.verify_journal = keep;
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {
        self.check_prefill(prompt)?;
        self.prefill_segment(prompt, true)
    }

    fn check_prefill(&self, prompt: &[u32]) -> Result<(), String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if self.pos as usize + prompt.len() > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens at pos {}) exceeds --ctx {}",
                prompt.len(),
                self.pos,
                self.max_ctx
            ));
        }
        Ok(())
    }

    fn prefill_segment(&mut self, prompt: &[u32], want_last: bool) -> Result<(), String> {
        let n = prompt.len();
        // Batched prompt prefill: one weight pass per chunk. Round 78 raises
        // the default from 16 to 64 now that the tiled IQ3_XXS kernel handles
        // arbitrary token counts; `INF_MUSE_BATCH=1` restores token-by-token.
        let batch = Self::prefill_batch();
        if batch <= 1 {
            for (i, &t) in prompt.iter().enumerate() {
                self.forward_one(t, want_last && i + 1 == n)?;
            }
            return Ok(());
        }
        let mut off = 0usize;
        while off < n {
            let len = (n - off).min(batch);
            let want = want_last && off + len == n;
            self.forward_chunk(&prompt[off..off + len], want)?;
            off += len;
        }
        Ok(())
    }

    fn prefill_batch() -> usize {
        std::env::var("INF_MUSE_BATCH")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(64)
            .clamp(1, 128)
    }

    /// Prefill `prompt` and capture full-state snapshots after the requested
    /// token offsets (offsets are relative to the start of `prompt`, matching
    /// the session's snapshot-point list). The returned position is absolute
    /// (`self.pos` after the segment).
    ///
    /// Round 78: snapshots are sliced from the KV cache *after* all chunks are
    /// prefilled, instead of forcing a new forward chunk at every snapshot
    /// boundary. KV rows for positions `< p` are final once the causal chunk
    /// containing them has run (later chunks only write positions `>=` their
    /// start), so the bytes are identical while the whole suffix is prefilled
    /// in full `prefill_batch()` chunks (one weight pass per chunk instead of
    /// one per 16-token snapshot interval).
    pub fn prefill_with_snapshots(
        &mut self,
        prompt: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        self.check_prefill(prompt)?;
        let start_pos = self.pos as usize;
        let n = prompt.len();
        let batch = Self::prefill_batch();
        if batch <= 1 {
            for (i, &t) in prompt.iter().enumerate() {
                self.forward_one(t, i + 1 == n)?;
            }
        } else {
            let mut off = 0usize;
            while off < n {
                let len = (n - off).min(batch);
                let want_last = off + len == n;
                self.forward_chunk(&prompt[off..off + len], want_last)?;
                off += len;
            }
        }
        let mut points: Vec<usize> = snap_after
            .iter()
            .copied()
            .filter(|&p| p > 0 && p <= n)
            .collect();
        points.sort_unstable();
        points.dedup();
        let mut out = Vec::new();
        for p in points {
            let abs = start_pos + p;
            out.push((abs as u32, self.snapshot_state_at(abs)?));
        }
        Ok(out)
    }

    /// Snapshot the full Muse state: position + the valid prefix of the K and
    /// V caches (`[layer][kv][0..pos][128]` f32). No recurrent/conv state
    /// exists for this dense model, so this is a complete restorable state.
    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        self.snapshot_state_at(self.pos as usize)
    }

    /// Snapshot the KV prefix up to `pos` (absolute), regardless of the
    /// current `self.pos` (used for post-hoc boundary snapshots).
    fn snapshot_state_at(&self, pos: usize) -> Result<Vec<u8>, String> {
        if pos > self.max_ctx as usize {
            return Err(format!(
                "Muse snapshot pos {pos} > ctx {}",
                self.max_ctx
            ));
        }
        let max_ctx = self.max_ctx as usize;
        let n_layers = self.p.n_layers;
        let n_kv = self.p.n_kv;
        let hd = self.p.hd;
        let per_head = pos.checked_mul(hd).ok_or("snapshot size overflow")?;
        let total_vals = n_layers
            .checked_mul(n_kv)
            .and_then(|x| x.checked_mul(per_head))
            .ok_or("snapshot size overflow")?;
        let mut out = Vec::with_capacity(12 + total_vals * 4 * 2);
        out.extend_from_slice(b"MUSE");
        out.extend_from_slice(&(pos as u32).to_le_bytes());
        out.extend_from_slice(&(self.max_ctx).to_le_bytes());
        for l in 0..n_layers {
            for kvh in 0..n_kv {
                let base = (l * n_kv + kvh) * max_ctx * hd;
                for cache in [&self.kcache, &self.vcache] {
                    let slice = &cache[base..base + per_head];
                    let bytes = unsafe {
                        std::slice::from_raw_parts(slice.as_ptr() as *const u8, per_head * 4)
                    };
                    out.extend_from_slice(bytes);
                }
            }
        }
        Ok(out)
    }

    /// Restore a snapshot produced by `snapshot_state` (same model/ctx).
    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), String> {
        if data.len() < 12 || &data[0..4] != b"MUSE" {
            return Err("bad Muse snapshot header".into());
        }
        let pos = u32::from_le_bytes(data[4..8].try_into().unwrap());
        let max_ctx = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if max_ctx != self.max_ctx {
            return Err(format!(
                "Muse snapshot ctx {max_ctx} != current ctx {}",
                self.max_ctx
            ));
        }
        if pos > self.max_ctx {
            return Err(format!("Muse snapshot pos {pos} > ctx {}", self.max_ctx));
        }
        let pos = pos as usize;
        let max_ctx = max_ctx as usize;
        let n_layers = self.p.n_layers;
        let n_kv = self.p.n_kv;
        let hd = self.p.hd;
        let per_head = pos * hd;
        let expected = 12 + n_layers * n_kv * per_head * 4 * 2;
        if data.len() != expected {
            return Err(format!(
                "Muse snapshot size {} != expected {expected}",
                data.len()
            ));
        }
        let mut off = 12usize;
        for l in 0..n_layers {
            for kvh in 0..n_kv {
                let base = (l * n_kv + kvh) * max_ctx * hd;
                for cache in [&mut self.kcache, &mut self.vcache] {
                    let slice = &mut cache[base..base + per_head];
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(slice.as_mut_ptr() as *mut u8, per_head * 4)
                    };
                    bytes.copy_from_slice(&data[off..off + per_head * 4]);
                    off += per_head * 4;
                }
            }
        }
        self.pos = pos as u32;
        // Host KV was replaced by the snapshot; force a VRAM resync on the
        // next decode (even if the position happens to match).
        self.gpu_kv_pos = usize::MAX;
        self.rope_pos = u32::MAX;
        // Snapshots are treated as the baseline state; the rollback journal
        // does not cross a restore.
        self.verify_journal.clear();
        self.verify_dirty_from = None;
        Ok(())
    }

    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        self.forward_one(token, true)
    }

    /// Final RMSNorm + Q5_K LM head + output scale + tanh softcap from the
    /// single-token residual `self.x` (the last token of a chunk).
    /// `INF_MUSE_TOP=1` prints the top-5 log-softmax entries (parity probes).
    fn head_from_x(&mut self, _pos: u32) {
        rmsnorm(&self.x, Some(&self.out_norm), self.p.eps, &mut self.normed);
        if self.gpu.as_ref().map(|g| g.has_head()).unwrap_or(false) {
            let gpu = self.gpu.as_ref().expect("gpu checked above");
            let use_q8k = std::env::var("INF_MUSE_Q8K").map(|v| v != "0").unwrap_or(true);
            let inp = gpu_input(&self.normed, &mut self.xq, use_q8k);
            match gpu.head(inp, &mut self.last_logits) {
                Ok(()) => {
                    let scale = self.p.logit_scale;
                    let cap = self.p.logit_softcap;
                    if scale != 1.0 || cap > 0.0 {
                        for v in self.last_logits.iter_mut() {
                            let mut x = *v * scale;
                            if cap > 0.0 {
                                x = cap * (x / cap).tanh();
                            }
                            *v = x;
                        }
                    }
                    return;
                }
                Err(e) => eprintln!("[muse] GPU head failed ({e}); using CPU head"),
            }
        }
        let xq = quantize_q8k(&self.normed);
        let base = self.g.tensor_data_section().as_ptr();
        gemm_q5k(&self.pool, self.output, base, &xq, &mut self.last_logits);
        let scale = self.p.logit_scale;
        let cap = self.p.logit_softcap;
        if scale != 1.0 || cap > 0.0 {
            for v in self.last_logits.iter_mut() {
                let mut x = *v * scale;
                if cap > 0.0 {
                    x = cap * (x / cap).tanh();
                }
                *v = x;
            }
        }
    }

    /// One decoder layer through the Vulkan projection/FFN/head path. The host
    /// keeps RMSNorm, qk-norm, RoPE, KV cache, attention, output gate and the
    /// residual/post-norm updates, so snapshots/prefix state stay identical to
    /// the CPU path.
    fn forward_layer_gpu(&mut self, l: usize, pos: usize) -> Result<(f64, f64, f64), String> {
        let gpu = self
            .gpu
            .as_ref()
            .ok_or("muse: GPU offload not loaded")?;
        let layer = &self.layers[l];
        let t0 = Instant::now();
        rmsnorm(&self.x, Some(&layer.attn_norm), self.p.eps, &mut self.normed);
        if layer.swa && self.rope_pos != self.pos {
            let half = self.p.hd / 2;
            let pf = self.pos as f32;
            for i in 0..half {
                let a = pf * self.p.inv_freq[i];
                self.rope_cs[i] = a.cos();
                self.rope_cs[half + i] = a.sin();
            }
            self.rope_pos = self.pos;
        }
        let use_q8k = std::env::var("INF_MUSE_Q8K").map(|v| v != "0").unwrap_or(true);
        let (t_qkv, t_attn);
        if pos < self.gpu_attn_min {
            // Short-context host attention: identical numerics to round 96
            // (parity on short 16-gen, 24-gen, p2/DFlash).
            let inp = gpu_input(&self.normed, &mut self.xq, use_q8k);
            gpu.qkv_host(l, inp, &mut self.q, &mut self.k, &mut self.v, &mut self.gate)?;
            t_qkv = t0.elapsed().as_secs_f64() * 1000.0;
            qk_norm(&mut self.q, &layer.q_norm, self.p.n_heads, self.p.hd, self.p.eps);
            qk_norm(&mut self.k, &layer.k_norm, self.p.n_kv, self.p.hd, self.p.eps);
            if layer.swa {
                rope(&mut self.q, self.pos, self.p.n_heads, self.p.hd, &self.p.inv_freq);
                rope(&mut self.k, self.pos, self.p.n_kv, self.p.hd, &self.p.inv_freq);
            }
            {
                let max_ctx = self.max_ctx as usize;
                let hd = self.p.hd;
                let row_base = l * self.p.n_kv * max_ctx * hd;
                for kvh in 0..self.p.n_kv {
                    let src = &self.k[kvh * hd..(kvh + 1) * hd];
                    let dst = row_base + (kvh * max_ctx + pos) * hd;
                    self.kcache[dst..dst + hd].copy_from_slice(src);
                    let srcv = &self.v[kvh * hd..(kvh + 1) * hd];
                    self.vcache[dst..dst + hd].copy_from_slice(srcv);
                }
            }
            {
                let max_ctx = self.max_ctx as usize;
                let hd = self.p.hd;
                let l_off = l * self.p.n_kv * max_ctx * hd;
                let l_len = self.p.n_kv * max_ctx * hd;
                attention_par(
                    &self.pool,
                    &self.q,
                    &self.kcache[l_off..l_off + l_len],
                    &self.vcache[l_off..l_off + l_len],
                    &mut self.attn,
                    &mut self.scores_par,
                    pos,
                    self.p.n_heads,
                    self.p.n_kv,
                    hd,
                    max_ctx,
                    layer.swa,
                    self.p.swa_window as usize,
                );
            }
            for i in 0..self.p.q_dim {
                self.attn[i] *= sigmoid(self.gate[i]);
            }
            let inp = gpu_input(&self.attn, &mut self.xq, use_q8k);
            gpu.wo_host(l, inp, &mut self.proj)?;
            rmsnorm(
                &self.proj,
                Some(&layer.post_attn_norm),
                self.p.post_eps,
                &mut self.normed,
            );
            for i in 0..self.p.hidden {
                self.x[i] += self.normed[i];
            }
            t_attn = t0.elapsed().as_secs_f64() * 1000.0 - t_qkv;
        } else {
            // Long-context path: QK-norm/RoPE/KV write + causal attention +
            // sigmoid gate + `wo` run on the GPU in one submit.
            let inp = gpu_input(&self.normed, &mut self.xq, use_q8k);
            gpu.qkv_attn_wo(
                l,
                inp,
                pos,
                &self.rope_cs,
                &mut self.proj,
                &mut self.kout,
                &mut self.vout,
            )?;
            t_qkv = t0.elapsed().as_secs_f64() * 1000.0;
            {
                let max_ctx = self.max_ctx as usize;
                let hd = self.p.hd;
                let row_base = l * self.p.n_kv * max_ctx * hd;
                for kvh in 0..self.p.n_kv {
                    let src = &self.kout[kvh * hd..(kvh + 1) * hd];
                    let dst = row_base + (kvh * max_ctx + pos) * hd;
                    self.kcache[dst..dst + hd].copy_from_slice(src);
                    let srcv = &self.vout[kvh * hd..(kvh + 1) * hd];
                    self.vcache[dst..dst + hd].copy_from_slice(srcv);
                }
            }
            rmsnorm(
                &self.proj,
                Some(&layer.post_attn_norm),
                self.p.post_eps,
                &mut self.normed,
            );
            for i in 0..self.p.hidden {
                self.x[i] += self.normed[i];
            }
            t_attn = t0.elapsed().as_secs_f64() * 1000.0 - t_qkv;
        }

        let ts = Instant::now();
        rmsnorm(&self.x, Some(&layer.ffn_norm), self.p.eps, &mut self.normed);
        let inp = gpu_input(&self.normed, &mut self.xq, use_q8k);
        gpu.ffn(l, inp, &mut self.ffn_down)?;
        rmsnorm(
            &self.ffn_down,
            Some(&layer.post_ffn_norm),
            self.p.post_eps,
            &mut self.normed,
        );
        for i in 0..self.p.hidden {
            self.x[i] += self.normed[i];
        }
        let t_ffn = ts.elapsed().as_secs_f64() * 1000.0;
        Ok((t_qkv, t_attn, t_ffn))
    }

    /// Bring the VRAM KV caches up to `pos`: upload `[gpu_kv_pos, pos)` when
    /// the cache is still valid (speculative verify accepted only a few draft
    /// rows), else the whole active prefix (after prefill from scratch or a
    /// snapshot restore). Normal decode keeps the VRAM cache current, so there
    /// is no per-token upload.
    fn sync_gpu_kv(&mut self, pos: usize) -> Result<(), String> {
        let from = match self.gpu_kv_pos {
            p if p != usize::MAX && p <= pos => p,
            _ => 0,
        };
        {
            let gpu = self.gpu.as_ref().ok_or("muse: GPU offload not loaded")?;
            gpu.upload_kv_all(&self.kcache, &self.vcache, from, pos)?;
        }
        self.gpu_kv_pos = pos;
        Ok(())
    }

    // (Round-131 opt-in GPU chunk layer helper lives below as a free function
    // `chunk_layer_gpu` so `forward_chunk_opts` can keep its `p`/`layer`
    // borrows while mutating the host KV/score buffers.)
    /// Batched prompt chunk: `1..=128` tokens through all 52 layers, one pass
    /// over each weight matrix per chunk. Same math as `forward_one` (which
    /// remains the single-token decode path), with layer-major batching:
    /// projections/FFN reuse each dequantized weight row across the chunk's
    /// tokens, attention is still per-token over the KV cache, and only the
    /// final chunk computes the LM head. Positions `self.pos..self.pos+m`
    /// must fit `max_ctx`.
    fn forward_chunk(&mut self, tokens: &[u32], want_logits: bool) -> Result<(), String> {
        self.forward_chunk_opts(tokens, want_logits, false)
    }

    /// Batched speculative verification: feed `drafts` as one chunk (weights
    /// reused across all draft positions, causal+SWA attention per position,
    /// KV appended), then compute the Q5_K head at every position. Returns
    /// `logits_after_draft[i]` (the distribution for the token after draft i)
    /// plus `self.pos` advanced by `drafts.len()`. The caller (Session) rolls
    /// back with `set_pos` past rejected drafts; Muse has no recurrent state,
    /// so position truncation is a complete rollback.
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        if drafts.is_empty() {
            return Ok(Vec::new());
        }
        if drafts.len() > 16 {
            return Err(format!(
                "Muse verify batch {} exceeds 16 tokens",
                drafts.len()
            ));
        }
        self.verify_logits.clear();
        self.forward_chunk_opts(drafts, false, true)?;
        Ok(std::mem::take(&mut self.verify_logits))
    }

    fn forward_chunk_opts(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        all_logits: bool,
    ) -> Result<(), String> {
        self.forward_chunk_impl(tokens, want_logits, all_logits, true)
    }

    /// Row index, top-1 token and top-1/top-2 margin of the least-safe row
    /// when at least one GPU verify row's margin is below `gpu_verify_margin`.
    fn gpu_verify_near_tie(&self) -> Option<(usize, f32, u32)> {
        worst_near_tie(&self.verify_logits, self.gpu_verify_margin)
    }

    /// `allow_gpu_chunk = false` forces the CPU path for this chunk; the
    /// near-tie fallback uses it to replay a risky verify chunk.
    fn forward_chunk_impl(
        &mut self,
        tokens: &[u32],
        want_logits: bool,
        all_logits: bool,
        allow_gpu_chunk: bool,
    ) -> Result<(), String> {
        let m = tokens.len();
        if m == 0 {
            return Ok(());
        }
        if self.pos as usize + m > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens at pos {}) exceeds --ctx {}",
                m, self.pos, self.max_ctx
            ));
        }
        for &t in tokens {
            if t as usize >= self.p.vocab {
                return Err(format!("token id {t} >= vocab {}", self.p.vocab));
            }
        }
        let p = &self.p;
        let h = p.hidden;
        let ff = p.ffn;
        let qd = p.q_dim;
        let kvd = p.kv_dim;
        let nh = p.n_heads;
        let nkv = p.n_kv;
        let hd = p.hd;
        let eps = p.eps;
        let post_eps = p.post_eps;
        let start = self.pos as usize;
        let max_ctx = self.max_ctx as usize;
        let tap_tok0 = self.taps.len() / (TARGET_TAP_LAYERS.len() * h);
        if self.tap_capture {
            self.taps
                .resize(self.taps.len() + m * TARGET_TAP_LAYERS.len() * h, 0.0);
        }
        let prof = std::env::var_os("INF_MUSE_PROF").is_some();
        let trace = std::env::var_os("INF_MUSE_TRACE").is_some();
        let t_all = Instant::now();
        let mut t_emb = 0f64;
        let mut t_qkv = 0f64;
        let mut t_attn = 0f64;
        let mut t_wo = 0f64;
        let mut t_ffn = 0f64;
        let mut q_norm = 0f64;
        let mut q_quant = 0f64;
        let mut q_proj = 0f64;
        let mut q_post = 0f64;
        let mut w_quant = 0f64;
        let mut w_gemm = 0f64;
        let mut w_post = 0f64;
        let mut f_norm = 0f64;
        let mut f_quant = 0f64;
        let mut f_gu = 0f64;
        let mut f_silu = 0f64;
        let mut f_qact = 0f64;
        let mut f_down = 0f64;
        let mut f_post = 0f64;
        let base = self.g.tensor_data_section().as_ptr();
        let emb_off = self.token_embd_off;
        let emb_rb = self.token_embd_rb;
        let mut x = vec![0f32; m * h];
        let mut normed = vec![0f32; m * h];
        let mut q = vec![0f32; m * qd];
        let mut k = vec![0f32; m * kvd];
        let mut v = vec![0f32; m * kvd];
        let mut gate = vec![0f32; m * qd];
        let mut attn = vec![0f32; m * qd];
        let mut proj = vec![0f32; m * h];
        let mut ffn_gate = vec![0f32; m * ff];
        let mut ffn_up = vec![0f32; m * ff];
        let mut ffn_act = vec![0f32; m * ff];
        let mut ffn_down = vec![0f32; m * h];
        // 1. Embedding rows + weightless RMSNorm.
        let ts = Instant::now();
        for t in 0..m {
            let abs_pos = start + t;
            if let Some(emb) = self.image_row(abs_pos) {
                x[t * h..(t + 1) * h].copy_from_slice(emb);
            } else {
                let row = unsafe {
                    std::slice::from_raw_parts(
                        base.add(emb_off + tokens[t] as usize * emb_rb),
                        emb_rb,
                    )
                };
                dequantize_row(GgmlType::IQ3_S, row, &mut x[t * h..(t + 1) * h])?;
            }
            rmsnorm(&x[t * h..(t + 1) * h], None, eps, &mut normed[t * h..(t + 1) * h]);
        }
        x.copy_from_slice(&normed);
        if prof {
            t_emb += ts.elapsed().as_secs_f64();
        }

        // Round-131 batched GPU chunk path: offloaded layers `0..ngl` run their
        // projections/FFN on the GPU for prefill chunks (`INF_MUSE_GPU_PREFILL=1`,
        // gated to `m <= gpu_prefill_max`, default 16; `INF_MUSE_GPU_PREFILL_MAX`
        // overrides) and/or verify chunks (round 134: `INF_MUSE_GPU_VERIFY`
        // default ON, auto-gated to `start >= gpu_verify_min_ctx`, with the
        // near-tie fallback below); everything else is unchanged. Requires the
        // batch staging allocated in `MuseGpu::open`.
        let gpu_chunk = allow_gpu_chunk
            && self.gpu.as_ref().map(|gpu| gpu.has_batch()).unwrap_or(false)
            && m <= crate::muse_gpu::BATCH_M
            && self.ngl > 0
            && if all_logits {
                self.gpu_verify && start >= self.gpu_verify_min_ctx
            } else {
                self.gpu_prefill && m <= self.gpu_prefill_max
            };
        let mut gx: Vec<f32> = if gpu_chunk {
            vec![0.0; m * ff.max(h).max(qd)]
        } else {
            Vec::new()
        };

        for l in 0..p.n_layers {
            let layer = &self.layers[l];
            if self.tap_capture {
                if let Some(k) = TARGET_TAP_LAYERS.iter().position(|&x| x == l) {
                    for t in 0..m {
                        let dst = (tap_tok0 + t) * TARGET_TAP_LAYERS.len() * h + k * h;
                        self.taps[dst..dst + h].copy_from_slice(&x[t * h..(t + 1) * h]);
                    }
                }
            }
            if gpu_chunk && l < self.ngl {
                let gpu = self
                    .gpu
                    .as_ref()
                    .ok_or("muse: GPU offload not loaded")?;
                chunk_layer_gpu(
                    p,
                    layer,
                    gpu,
                    &self.pool,
                    &mut self.kcache,
                    &mut self.vcache,
                    &mut self.scores_par,
                    max_ctx,
                    l,
                    start,
                    m,
                    &mut x,
                    &mut normed,
                    &mut q,
                    &mut k,
                    &mut v,
                    &mut gate,
                    &mut attn,
                    &mut proj,
                    &mut ffn_gate,
                    &mut ffn_up,
                    &mut ffn_act,
                    &mut ffn_down,
                    &mut gx,
                )?;
                continue;
            }
            // --- attention block
            let ts = Instant::now();
            {
                let xp = SendPtr(x.as_ptr() as *mut f32);
                let np = SendPtr(normed.as_mut_ptr());
                let wp = SendPtr(layer.attn_norm.as_ptr() as *mut f32);
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    let w = std::slice::from_raw_parts(wp.get(), h);
                    for t in t0..t1 {
                        let xs = std::slice::from_raw_parts(xp.get().add(t * h), h);
                        let ns = std::slice::from_raw_parts_mut(np.get().add(t * h), h);
                        rmsnorm(xs, Some(w), eps, ns);
                    }
                });
            }
            if prof {
                q_norm += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            let xq_norm = quantize_q8k_rows(&self.pool, &normed, m, h);
            if prof {
                q_quant += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            // Q4_K K/V default stays f32-activation (round-79 greedy parity:
            // q8k activations flip `primes` off llama at token 9); opt-in
            // `INF_MUSE_Q4K_Q8K=1` for A/B/experiments.
            let q4k_q8k = std::env::var("INF_MUSE_Q4K_Q8K").map(|v| v != "0").unwrap_or(false);
            gemm_iq3xxs_batch(&self.pool, layer.wq, base, &xq_norm, &mut q, qd);
            if q4k_q8k {
                gemm_q4k_q8k_batch(&self.pool, layer.wk, base, &xq_norm, &mut k, kvd);
                gemm_q4k_q8k_batch(&self.pool, layer.wv, base, &xq_norm, &mut v, kvd);
            } else {
                gemm_q4k_batch(&self.pool, layer.wk, base, h, &normed, &mut k, kvd);
                gemm_q4k_batch(&self.pool, layer.wv, base, h, &normed, &mut v, kvd);
            }
            gemm_iq3xxs_batch(&self.pool, layer.wgate, base, &xq_norm, &mut gate, qd);
            if prof {
                q_proj += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            for t in 0..m {
                qk_norm(
                    &mut q[t * qd..(t + 1) * qd],
                    &layer.q_norm,
                    nh,
                    hd,
                    eps,
                );
                qk_norm(
                    &mut k[t * kvd..(t + 1) * kvd],
                    &layer.k_norm,
                    nkv,
                    hd,
                    eps,
                );
                if layer.swa {
                    rope(
                        &mut q[t * qd..(t + 1) * qd],
                        (start + t) as u32,
                        nh,
                        hd,
                        &p.inv_freq,
                    );
                    rope(
                        &mut k[t * kvd..(t + 1) * kvd],
                        (start + t) as u32,
                        nkv,
                        hd,
                        &p.inv_freq,
                    );
                }
            }
            let l_off = l * nkv * max_ctx * hd;
            let l_len = nkv * max_ctx * hd;
            for t in 0..m {
                let pos = start + t;
                for kvh in 0..nkv {
                    let dst = l_off + (kvh * max_ctx + pos) * hd;
                    self.kcache[dst..dst + hd]
                        .copy_from_slice(&k[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd]);
                    self.vcache[dst..dst + hd]
                        .copy_from_slice(&v[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd]);
                }
            }
            if prof {
                q_post += ts.elapsed().as_secs_f64();
                t_qkv = q_norm + q_quant + q_proj + q_post;
            }
            if trace {
                eprintln!(
                    "[trace] l={l} start={start} q0={:.7} k0={:.7} gate0={:.7}",
                    q[0], k[0], gate[0]
                );
            }
            let ts = Instant::now();
            {
                let qp = SendPtr(q.as_ptr() as *mut f32);
                let ap = SendPtr(attn.as_mut_ptr());
                let gp = SendPtr(gate.as_ptr() as *mut f32);
                let kp = SendPtr(self.kcache.as_ptr() as *mut f32);
                let vp = SendPtr(self.vcache.as_ptr() as *mut f32);
                let swa = layer.swa;
                let swa_w = p.swa_window as usize;
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    let mut scores = vec![0f32; max_ctx];
                    let ks = std::slice::from_raw_parts(kp.get().add(l_off), l_len);
                    let vs = std::slice::from_raw_parts(vp.get().add(l_off), l_len);
                    for t in t0..t1 {
                        let qs = std::slice::from_raw_parts(qp.get().add(t * qd), qd);
                        let gs = std::slice::from_raw_parts(gp.get().add(t * qd), qd);
                        let as_ = std::slice::from_raw_parts_mut(ap.get().add(t * qd), qd);
                        attention(
                            qs, ks, vs, as_, &mut scores, start + t, nh, nkv, hd, max_ctx, swa,
                            swa_w,
                        );
                        for i in 0..qd {
                            as_[i] *= sigmoid(gs[i]);
                        }
                    }
                });
            }
            if prof {
                t_attn += ts.elapsed().as_secs_f64();
            }
            if trace {
                eprintln!("[trace] l={l} attn0={:.7}", attn[0]);
            }
            let ts = Instant::now();
            let xq_attn = quantize_q8k_rows(&self.pool, &attn, m, qd);
            if prof {
                w_quant += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            gemm_iq3xxs_batch(&self.pool, layer.wo, base, &xq_attn, &mut proj, h);
            if prof {
                w_gemm += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            {
                let xp = SendPtr(x.as_mut_ptr());
                let pp = SendPtr(proj.as_mut_ptr());
                let wp = SendPtr(layer.post_attn_norm.as_ptr() as *mut f32);
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    let w = std::slice::from_raw_parts(wp.get(), h);
                    for t in t0..t1 {
                        let xs = std::slice::from_raw_parts_mut(xp.get().add(t * h), h);
                        let ps = std::slice::from_raw_parts_mut(pp.get().add(t * h), h);
                        rmsnorm_inplace(ps, w, post_eps);
                        for i in 0..h {
                            xs[i] += ps[i];
                        }
                    }
                });
            }
            if prof {
                w_post += ts.elapsed().as_secs_f64();
                t_wo = w_quant + w_gemm + w_post;
            }
            if trace {
                eprintln!("[trace] l={l} proj0={:.7} x0={:.7}", proj[0], x[0]);
            }
            // --- dense SwiGLU FFN
            let ts = Instant::now();
            {
                let xp = SendPtr(x.as_ptr() as *mut f32);
                let np = SendPtr(normed.as_mut_ptr());
                let wp = SendPtr(layer.ffn_norm.as_ptr() as *mut f32);
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    let w = std::slice::from_raw_parts(wp.get(), h);
                    for t in t0..t1 {
                        let xs = std::slice::from_raw_parts(xp.get().add(t * h), h);
                        let ns = std::slice::from_raw_parts_mut(np.get().add(t * h), h);
                        rmsnorm(xs, Some(w), eps, ns);
                    }
                });
            }
            if prof {
                f_norm += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            if trace {
                eprintln!(
                    "[trace] l={l} ffn_gate0={:.7} ffn_up0={:.7} ffn_act0={:.7}",
                    ffn_gate[0], ffn_up[0], ffn_act[0]
                );
            }
            let xq_ffn = quantize_q8k_rows(&self.pool, &normed, m, h);
            if prof {
                f_quant += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            gemm_iq3xxs_batch(&self.pool, layer.ffn_gate, base, &xq_ffn, &mut ffn_gate, ff);
            gemm_iq3xxs_batch(&self.pool, layer.ffn_up, base, &xq_ffn, &mut ffn_up, ff);
            if prof {
                f_gu += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            {
                let gp = SendPtr(ffn_gate.as_ptr() as *mut f32);
                let up = SendPtr(ffn_up.as_ptr() as *mut f32);
                let ap = SendPtr(ffn_act.as_mut_ptr());
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    for t in t0..t1 {
                        let g = std::slice::from_raw_parts(gp.get().add(t * ff), ff);
                        let u = std::slice::from_raw_parts(up.get().add(t * ff), ff);
                        let a = std::slice::from_raw_parts_mut(ap.get().add(t * ff), ff);
                        for i in 0..ff {
                            a[i] = silu(g[i]) * u[i];
                        }
                    }
                });
            }
            if prof {
                f_silu += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            let xq_act = quantize_q8k_rows(&self.pool, &ffn_act, m, ff);
            if prof {
                f_qact += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            gemm_iq3xxs_batch(&self.pool, layer.ffn_down, base, &xq_act, &mut ffn_down, h);
            if prof {
                f_down += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            {
                let xp = SendPtr(x.as_mut_ptr());
                let dp = SendPtr(ffn_down.as_mut_ptr());
                let wp = SendPtr(layer.post_ffn_norm.as_ptr() as *mut f32);
                par_ranges(&self.pool, m, move |t0, t1| unsafe {
                    let w = std::slice::from_raw_parts(wp.get(), h);
                    for t in t0..t1 {
                        let xs = std::slice::from_raw_parts_mut(xp.get().add(t * h), h);
                        let ds = std::slice::from_raw_parts_mut(dp.get().add(t * h), h);
                        rmsnorm_inplace(ds, w, post_eps);
                        for i in 0..h {
                            xs[i] += ds[i];
                        }
                    }
                });
            }
            if prof {
                f_post += ts.elapsed().as_secs_f64();
                t_ffn = f_norm + f_quant + f_gu + f_silu + f_qact + f_down + f_post;
            }
            if trace {
                eprintln!("[trace] l={l} ffn_down0={:.7} x0={:.7}", ffn_down[0], x[0]);
            }
        }
        if all_logits {
            if m == 1 {
                self.x.copy_from_slice(&x[..h]);
                self.head_from_x(start as u32);
                self.verify_logits.push(self.last_logits.clone());
            } else if gpu_chunk && self.gpu.as_ref().map(|g| g.has_batch_head()).unwrap_or(false) {
                // Round-131: batched GPU Q5_K head for the verify rows (one
                // GEMM pass over the 924.6 MB head for up to 16 rows; the
                // caller applies scale/softcap identically to the CPU path).
                let gpu = self.gpu.as_ref().ok_or("muse: GPU offload not loaded")?;
                let vocab = self.p.vocab;
                let t_head_gpu = Instant::now();
                let mut xq = vec![0f32; m * h];
                for t in 0..m {
                    rmsnorm(
                        &x[t * h..(t + 1) * h],
                        Some(&self.out_norm),
                        self.p.eps,
                        &mut self.normed,
                    );
                    q8k_dequant(&self.normed, &mut xq[t * h..(t + 1) * h]);
                }
                let mut all = vec![0f32; m * vocab];
                gpu.batch_head(&xq, m, &mut all)?;
                let scale = self.p.logit_scale;
                let cap = self.p.logit_softcap;
                for t in 0..m {
                    let row = &mut all[t * vocab..(t + 1) * vocab];
                    if scale != 1.0 || cap > 0.0 {
                        for v in row.iter_mut() {
                            let mut y = *v * scale;
                            if cap > 0.0 {
                                y = cap * (y / cap).tanh();
                            }
                            *v = y;
                        }
                    }
                    self.verify_logits.push(row.to_vec());
                }
                chunk_prof_add(4, &t_head_gpu);
            } else {
                // Batched LM head: quantize every position after its own
                // RMSNorm, then read the Q5_K head once for all rows (padded
                // to a multiple of 4; duplicate last token ignored).
                let mut qs: Vec<Q8K> = Vec::with_capacity(m);
                for t in 0..m {
                    rmsnorm(
                        &x[t * h..(t + 1) * h],
                        Some(&self.out_norm),
                        self.p.eps,
                        &mut self.normed,
                    );
                    qs.push(quantize_q8k(&self.normed));
                }
                let m_pad = m.div_ceil(4) * 4;
                let vocab = self.p.vocab;
                let mut all = vec![0f32; m * vocab];
                let base = self.g.tensor_data_section().as_ptr();
                gemm_q5k_batch(
                    &self.pool,
                    self.output,
                    base,
                    &qs,
                    &mut all,
                    vocab,
                    m_pad,
                );
                let scale = self.p.logit_scale;
                let cap = self.p.logit_softcap;
                for t in 0..m {
                    let row = &mut all[t * vocab..(t + 1) * vocab];
                    if scale != 1.0 || cap > 0.0 {
                        for v in row.iter_mut() {
                            let mut y = *v * scale;
                            if cap > 0.0 {
                                y = cap * (y / cap).tanh();
                            }
                            *v = y;
                        }
                    }
                    self.verify_logits.push(row.to_vec());
                }
            }
        } else if want_logits {
            let pos_last = (start + m - 1) as u32;
            self.x.copy_from_slice(&x[(m - 1) * h..m * h]);
            self.head_from_x(pos_last);
        }
        if all_logits && gpu_verify_debug_on() {
            verify_rows_debug(
                start,
                m,
                if gpu_chunk { "gpu" } else { "cpu" },
                &self.verify_logits,
            );
        }
        // Round-134 near-tie fallback: a GPU verify row whose top-1/top-2
        // margin is below `gpu_verify_margin` can resolve a near-tie
        // differently from the CPU path (r131 short DFlash: GPU margin 0.0765
        // on the flipped row, CPU margin 0.0018). Roll the chunk back and
        // replay the same tokens with the GPU chunk path disabled: `self.pos`
        // is still `start`, the replay overwrites the host KV rows
        // `start..start+m`, `self.taps` is truncated to its pre-chunk length so
        // the replayed taps land in the same slots, and `verify_logits` is
        // replaced by the CPU rows. Everything else in the chunk (embedding,
        // norms, attention, head, pos) then follows the exact CPU verify path.
        if all_logits && gpu_chunk && self.gpu_verify_margin > 0.0 {
            if let Some((row, margin, top1)) = self.gpu_verify_near_tie() {
                let taps_base = tap_tok0 * TARGET_TAP_LAYERS.len() * h;
                if self.tap_capture {
                    self.taps.truncate(taps_base);
                }
                self.verify_logits.clear();
                self.verify_fallbacks += 1;
                eprintln!(
                    "[muse-gpu-verify] near-tie fallback: m={m} start={start} row={row} gpu_top1={top1} gpu_margin={margin:.4} < threshold {:.4}; replaying on CPU",
                    self.gpu_verify_margin
                );
                // 1. Restore the exact CPU-verify prefix state. A GPU verify
                //    chunk leaves GPU-derived rows in the host KV cache/taps;
                //    replaying only the current chunk on that state was measured
                //    NOT to be enough (r131: verify2 replayed on verify1-GPU
                //    rows picked 26049, margin 0.0516, while exact CPU verify
                //    picks 11698, margin 0.0018). Replay every op journaled
                //    since the state first became dirty on its CPU-baseline
                //    path, so KV/taps/`gpu_kv_pos` match an all-CPU-verify run.
                let journal = std::mem::take(&mut self.verify_journal);
                let dirty = self.verify_dirty_from.take().is_some();
                if dirty {
                    let t_replay = Instant::now();
                    self.gpu_kv_pos = usize::MAX;
                    for op in journal {
                        match op {
                            VerifyOp::Chunk {
                                start: op_start,
                                tokens: op_tokens,
                                verify,
                            } => {
                                self.pos = op_start as u32;
                                if self.tap_capture {
                                    self.taps.truncate(taps_base);
                                }
                                self.forward_chunk_impl(&op_tokens, false, false, !verify)?;
                            }
                            VerifyOp::Decode {
                                start: op_start,
                                token: op_token,
                            } => {
                                self.pos = op_start as u32;
                                if self.tap_capture {
                                    self.taps.truncate(taps_base);
                                }
                                self.forward_one(op_token, false)?;
                            }
                        }
                    }
                    self.pos = start as u32;
                    if self.tap_capture {
                        self.taps.truncate(taps_base);
                    }
                    eprintln!(
                        "[muse-gpu-verify] rollback replay: restored CPU-verify prefix up to start={start} in {:.1} ms",
                        t_replay.elapsed().as_secs_f64() * 1000.0
                    );
                }
                // 2. Replay the risky chunk itself on the exact CPU path.
                self.forward_chunk_impl(tokens, false, true, false)?;
                return Ok(());
            }
        }
        // Journal bookkeeping for ops that ran on a state that may now differ
        // from the CPU-verify baseline (internal replays pass
        // `allow_gpu_chunk=false` and skip this).
        if allow_gpu_chunk {
            if all_logits && gpu_chunk {
                if self.verify_dirty_from.is_none() {
                    self.verify_dirty_from = Some(start);
                }
                self.verify_journal.push(VerifyOp::Chunk {
                    start,
                    tokens: tokens.to_vec(),
                    verify: true,
                });
            } else if self.verify_dirty_from.is_some() {
                self.verify_journal.push(VerifyOp::Chunk {
                    start,
                    tokens: tokens.to_vec(),
                    verify: all_logits,
                });
            }
        }
        self.pos += m as u32;
        if prof {
            let tot = t_all.elapsed().as_secs_f64();
            eprintln!(
                "[muse-prof2] qnorm={:.1} qquant={:.1} qproj={:.1} qpost={:.1} | wquant={:.1} wgemm={:.1} wpost={:.1} | fnorm={:.1} fquant={:.1} fgu={:.1} fsilu={:.1} fqact={:.1} fdown={:.1} fpost={:.1}",
                q_norm * 1000.0,
                q_quant * 1000.0,
                q_proj * 1000.0,
                q_post * 1000.0,
                w_quant * 1000.0,
                w_gemm * 1000.0,
                w_post * 1000.0,
                f_norm * 1000.0,
                f_quant * 1000.0,
                f_gu * 1000.0,
                f_silu * 1000.0,
                f_qact * 1000.0,
                f_down * 1000.0,
                f_post * 1000.0
            );
            eprintln!(
                "[muse-prof] chunk m={m} start={start} total={:.1}ms emb={:.1} qkv={:.1} attn={:.1} wo={:.1} ffn={:.1} other/logits={:.1}",
                tot * 1000.0,
                t_emb * 1000.0,
                t_qkv * 1000.0,
                t_attn * 1000.0,
                t_wo * 1000.0,
                t_ffn * 1000.0,
                (tot - t_emb - t_qkv - t_attn - t_wo - t_ffn) * 1000.0
            );
        }
        if chunk_prof_on() {
            let v: Vec<f64> = CHUNK_PROF
                .iter()
                .map(|a| a.swap(0, Ordering::Relaxed) as f64 / 1000.0)
                .collect();
            eprintln!(
                "[muse-gpu-chunk] m={m} start={start} gpu_layers: qkv={:.1} attn={:.1} wo={:.1} ffn={:.1} head={:.1} ms | chunk total={:.1}",
                v[0],
                v[1],
                v[2],
                v[3],
                v[4],
                t_all.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    fn forward_one(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if token as usize >= self.p.vocab {
            return Err(format!("token id {token} >= vocab {}", self.p.vocab));
        }
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        // Round-134 rollback journal: a decode executed on an already-dirty
        // state (after a GPU verify chunk) must be replayed when a later
        // near-tie fallback restores the CPU-baseline prefix. Decode baseline
        // is this same `forward_one` path.
        let dirty_before = self.verify_dirty_from.is_some();
        let start_pos = self.pos as usize;
        let base = self.g.tensor_data_section().as_ptr();
        let prof = std::env::var_os("INF_MUSE_PROF").is_some();
        let t_all = Instant::now();
        let mut t_qkv = 0f64;
        let mut t_attn = 0f64;
        let mut t_ffn = 0f64;
        let mut t_head = 0f64;
        // 1. Embedding row (IQ3_S) -> RMSNorm without weight (eps 1e-5).
        let emb_off = self.token_embd_off + token as usize * self.token_embd_rb;
        {
            let row = unsafe {
                std::slice::from_raw_parts(base.add(emb_off), self.token_embd_rb)
            };
            dequantize_row(GgmlType::IQ3_S, row, &mut self.x)?;
        }
        rmsnorm(&self.x, None, self.p.eps, &mut self.normed);
        self.x.copy_from_slice(&self.normed);

        let pos = self.pos as usize;
        // GPU KV caches were filled by CPU prefill/verify or a snapshot; bring
        // them up to `pos` before decoding with the VRAM attention path. The
        // host attention path is used below `gpu_attn_min` (short-context
        // parity), so the VRAM cache is only valid once we cross the threshold.
        let gpu_attn_on = self.ngl > 0 && self.gpu.is_some() && pos >= self.gpu_attn_min;
        if gpu_attn_on && self.gpu_kv_pos != pos {
            self.sync_gpu_kv(pos)?;
        }
        let tap_tok0 = self.taps.len() / (TARGET_TAP_LAYERS.len() * self.p.hidden);
        if self.tap_capture {
            self.taps
                .resize(self.taps.len() + TARGET_TAP_LAYERS.len() * self.p.hidden, 0.0);
        }
        for l in 0..self.p.n_layers {
            if self.tap_capture {
                if let Some(k) = TARGET_TAP_LAYERS.iter().position(|&x| x == l) {
                    let dst = tap_tok0 * TARGET_TAP_LAYERS.len() * self.p.hidden + k * self.p.hidden;
                    self.taps[dst..dst + self.p.hidden].copy_from_slice(&self.x);
                }
            }
            if l < self.ngl && self.gpu.is_some() {
                let (dq, da, df) = self.forward_layer_gpu(l, pos)?;
                if prof {
                    // `forward_layer_gpu` returns milliseconds; the CPU path
                    // accumulates seconds (and t_attn includes the qkv stage).
                    t_qkv += dq / 1000.0;
                    t_attn += (dq + da) / 1000.0;
                    t_ffn += df / 1000.0;
                }
                continue;
            }
            let layer = &self.layers[l];
            // --- attention block
            let ts = Instant::now();
            rmsnorm(&self.x, Some(&layer.attn_norm), self.p.eps, &mut self.normed);
            let xq = quantize_q8k(&self.normed);
            gemm_iq3xxs(&self.pool, layer.wq, base, &xq, &mut self.q);
            gemm_q4k(&self.pool, layer.wk, base, &self.normed, &mut self.k);
            gemm_q4k(&self.pool, layer.wv, base, &self.normed, &mut self.v);
            gemm_iq3xxs(&self.pool, layer.wgate, base, &xq, &mut self.gate);
            qk_norm(&mut self.q, &layer.q_norm, self.p.n_heads, self.p.hd, self.p.eps);
            qk_norm(&mut self.k, &layer.k_norm, self.p.n_kv, self.p.hd, self.p.eps);
            if layer.swa {
                rope(&mut self.q, self.pos, self.p.n_heads, self.p.hd, &self.p.inv_freq);
                rope(&mut self.k, self.pos, self.p.n_kv, self.p.hd, &self.p.inv_freq);
            }
            if prof {
                t_qkv += ts.elapsed().as_secs_f64();
            }
            // Store K/V for this token in this layer's cache.
            {
                let max_ctx = self.max_ctx as usize;
                let hd = self.p.hd;
                let row_base = l * self.p.n_kv * max_ctx * hd;
                for kvh in 0..self.p.n_kv {
                    let src = &self.k[kvh * hd..(kvh + 1) * hd];
                    let dst = row_base + (kvh * max_ctx + pos) * hd;
                    self.kcache[dst..dst + hd].copy_from_slice(src);
                    let srcv = &self.v[kvh * hd..(kvh + 1) * hd];
                    self.vcache[dst..dst + hd].copy_from_slice(srcv);
                }
            }
            {
                let max_ctx = self.max_ctx as usize;
                let hd = self.p.hd;
                let l_off = l * self.p.n_kv * max_ctx * hd;
                let l_len = self.p.n_kv * max_ctx * hd;
                attention_par(
                    &self.pool,
                    &self.q,
                    &self.kcache[l_off..l_off + l_len],
                    &self.vcache[l_off..l_off + l_len],
                    &mut self.attn,
                    &mut self.scores_par,
                    pos,
                    self.p.n_heads,
                    self.p.n_kv,
                    hd,
                    max_ctx,
                    layer.swa,
                    self.p.swa_window as usize,
                );
            }
            for i in 0..self.p.q_dim {
                self.attn[i] *= sigmoid(self.gate[i]);
            }
            let xq_a = quantize_q8k(&self.attn);
            gemm_iq3xxs(&self.pool, layer.wo, base, &xq_a, &mut self.proj);
            rmsnorm(
                &self.proj,
                Some(&layer.post_attn_norm),
                self.p.post_eps,
                &mut self.normed,
            );
            for i in 0..self.p.hidden {
                self.x[i] += self.normed[i];
            }
            if prof {
                t_attn += ts.elapsed().as_secs_f64();
            }
            // --- dense SwiGLU FFN with post-FFN norm
            let ts = Instant::now();
            rmsnorm(&self.x, Some(&layer.ffn_norm), self.p.eps, &mut self.normed);
            let xq_f = quantize_q8k(&self.normed);
            gemm_iq3xxs(&self.pool, layer.ffn_gate, base, &xq_f, &mut self.ffn_gate);
            gemm_iq3xxs(&self.pool, layer.ffn_up, base, &xq_f, &mut self.ffn_up);
            {
                // Elementwise (no reductions): parallel partition is
                // bit-identical to the serial loop, so ids are unchanged.
                let ff = self.p.ffn;
                let gp = SendPtr(self.ffn_gate.as_ptr() as *mut f32);
                let up = SendPtr(self.ffn_up.as_ptr() as *mut f32);
                let ap = SendPtr(self.ffn_act.as_mut_ptr());
                let silu_par = std::env::var("INF_MUSE_SILU_PAR")
                    .map(|v| v != "0")
                    .unwrap_or(true);
                if silu_par && ff >= 2048 && self.pool.threads() > 1 {
                    par_ranges(&self.pool, ff, move |a, b| unsafe {
                        for i in a..b {
                            let g = *gp.get().add(i);
                            let u = *up.get().add(i);
                            *ap.get().add(i) = silu(g) * u;
                        }
                    });
                } else {
                    for i in 0..ff {
                        unsafe {
                            *ap.get().add(i) = silu(*gp.get().add(i)) * *up.get().add(i);
                        }
                    }
                }
            }
            let xq_act = quantize_q8k(&self.ffn_act);
            gemm_iq3xxs(&self.pool, layer.ffn_down, base, &xq_act, &mut self.ffn_down);
            rmsnorm(
                &self.ffn_down,
                Some(&layer.post_ffn_norm),
                self.p.post_eps,
                &mut self.normed,
            );
            for i in 0..self.p.hidden {
                self.x[i] += self.normed[i];
            }
            if prof {
                t_ffn += ts.elapsed().as_secs_f64();
            }
        }

        if want_logits {
            let ts = Instant::now();
            self.head_from_x(pos as u32);
            if prof {
                t_head += ts.elapsed().as_secs_f64();
            }
        }
        if prof {
            eprintln!(
                "[muse] pos={} total={:.1}ms qkv={:.1} attn={:.1} ffn={:.1} head={:.1}",
                self.pos,
                t_all.elapsed().as_secs_f64() * 1000.0,
                t_qkv * 1000.0,
                (t_attn - t_qkv).max(0.0) * 1000.0,
                t_ffn * 1000.0,
                t_head * 1000.0
            );
        }
        if self.ngl > 0 && self.gpu.is_some() {
            self.gpu_kv_pos = if gpu_attn_on { pos + 1 } else { usize::MAX };
        }
        self.pos += 1;
        if dirty_before {
            self.verify_journal.push(VerifyOp::Decode {
                start: start_pos,
                token,
            });
        }
        Ok(())
    }
}

/// Round-131 opt-in GPU chunk path for one offloaded decoder layer (`l < ngl`),
/// used by prompt prefill (`INF_MUSE_GPU_PREFILL=1`) and DFlash /
/// prompt-lookup verify (`INF_MUSE_GPU_VERIFY=1`). The eight matrix products
/// run on the packed VRAM weights with the batched GEMM kernels
/// (`muse_gemm_iq3_soa` for IQ3_XXS, `gemm_q4k_n64` for Q4_K); RMSNorm,
/// qk-norm, RoPE, attention, the output gate, SwiGLU and the host KV cache
/// stay on the CPU, so state/taps/snapshots match the CPU chunk path.
/// `x`, `q`, ... are the caller's `[m, *]` row-major scratch buffers; `gx` is a
/// `[m, max(h, qd, ff)]` scratch for Q8_K-dequantized activations.
#[allow(clippy::too_many_arguments)]
fn chunk_layer_gpu(
    p: &MuseParams,
    layer: &MuseLayer,
    gpu: &crate::muse_gpu::MuseGpu,
    pool: &MusePool,
    kcache: &mut [f32],
    vcache: &mut [f32],
    scores_par: &mut [f32],
    max_ctx: usize,
    l: usize,
    start: usize,
    m: usize,
    x: &mut [f32],
    normed: &mut [f32],
    q: &mut [f32],
    k: &mut [f32],
    v: &mut [f32],
    gate: &mut [f32],
    attn: &mut [f32],
    proj: &mut [f32],
    ffn_gate: &mut [f32],
    ffn_up: &mut [f32],
    ffn_act: &mut [f32],
    ffn_down: &mut [f32],
    gx: &mut [f32],
) -> Result<(), String> {
    let h = p.hidden;
    let ff = p.ffn;
    let qd = p.q_dim;
    let kvd = p.kv_dim;
    let nh = p.n_heads;
    let nkv = p.n_kv;
    let hd = p.hd;
    let eps = p.eps;
    let post_eps = p.post_eps;
    let swa_w = p.swa_window as usize;
    let t_stage = Instant::now();
    // --- attention norm; IQ3_XXS GEMMs read Q8_K-dequantized rows, Q4_K
    //     (wk/wv) reads the raw f32 rows (same activation choice as the CPU
    //     chunk path's `gemm_iq3xxs_batch` / `gemm_q4k_batch`).
    for t in 0..m {
        rmsnorm(
            &x[t * h..(t + 1) * h],
            Some(&layer.attn_norm),
            eps,
            &mut normed[t * h..(t + 1) * h],
        );
    }
    for t in 0..m {
        q8k_dequant(
            &normed[t * h..(t + 1) * h],
            &mut gx[t * h..(t + 1) * h],
        );
    }
    gpu.batch_qkv(l, &gx[..m * h], &normed[..m * h], m, q, k, v, gate)?;
    chunk_prof_add(0, &t_stage);
    let t_stage = Instant::now();
    // --- qk-norm / NORM RoPE (SWA layers) / host KV write
    let l_off = l * nkv * max_ctx * hd;
    let l_len = nkv * max_ctx * hd;
    for t in 0..m {
        let pos = start + t;
        let qs = &mut q[t * qd..(t + 1) * qd];
        let ks = &mut k[t * kvd..(t + 1) * kvd];
        qk_norm(qs, &layer.q_norm, nh, hd, eps);
        qk_norm(ks, &layer.k_norm, nkv, hd, eps);
        if layer.swa {
            rope(qs, pos as u32, nh, hd, &p.inv_freq);
            rope(ks, pos as u32, nkv, hd, &p.inv_freq);
        }
        for kvh in 0..nkv {
            let dst = l_off + (kvh * max_ctx + pos) * hd;
            kcache[dst..dst + hd].copy_from_slice(&ks[kvh * hd..(kvh + 1) * hd]);
            vcache[dst..dst + hd]
                .copy_from_slice(&v[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd]);
        }
    }
    // --- causal GQA/SWA attention + sigmoid output gate, one token at a time
    //     against the host KV cache (exactly like the CPU chunk path).
    for t in 0..m {
        let pos = start + t;
        let ks = &kcache[l_off..l_off + l_len];
        let vs = &vcache[l_off..l_off + l_len];
        attention_par(
            pool,
            &q[t * qd..(t + 1) * qd],
            ks,
            vs,
            &mut attn[t * qd..(t + 1) * qd],
            scores_par,
            pos,
            nh,
            nkv,
            hd,
            max_ctx,
            layer.swa,
            swa_w,
        );
    }
    for i in 0..m * qd {
        attn[i] *= sigmoid(gate[i]);
    }
    chunk_prof_add(1, &t_stage);
    let t_stage = Instant::now();
    for t in 0..m {
        q8k_dequant(&attn[t * qd..(t + 1) * qd], &mut gx[t * qd..(t + 1) * qd]);
    }
    gpu.batch_wo(l, &gx[..m * qd], m, proj)?;
    for t in 0..m {
        let ps = &mut proj[t * h..(t + 1) * h];
        rmsnorm_inplace(ps, &layer.post_attn_norm, post_eps);
        for i in 0..h {
            x[t * h + i] += ps[i];
        }
    }
    chunk_prof_add(2, &t_stage);
    let t_stage = Instant::now();
    // --- dense SwiGLU FFN: norm -> gate/up (batch) -> SiLU*up -> down
    for t in 0..m {
        rmsnorm(
            &x[t * h..(t + 1) * h],
            Some(&layer.ffn_norm),
            eps,
            &mut normed[t * h..(t + 1) * h],
        );
        q8k_dequant(
            &normed[t * h..(t + 1) * h],
            &mut gx[t * h..(t + 1) * h],
        );
    }
    gpu.batch_ffn_gu(l, &gx[..m * h], m, ffn_gate, ffn_up)?;
    for i in 0..m * ff {
        ffn_act[i] = silu(ffn_gate[i]) * ffn_up[i];
    }
    for t in 0..m {
        q8k_dequant(
            &ffn_act[t * ff..(t + 1) * ff],
            &mut gx[t * ff..(t + 1) * ff],
        );
    }
    gpu.batch_ffn_down(l, &gx[..m * ff], m, ffn_down)?;
    for t in 0..m {
        let ds = &mut ffn_down[t * h..(t + 1) * h];
        rmsnorm_inplace(ds, &layer.post_ffn_norm, post_eps);
        for i in 0..h {
            x[t * h + i] += ds[i];
        }
    }
    chunk_prof_add(3, &t_stage);
    Ok(())
}

impl Drop for MuseCpu {
    fn drop(&mut self) {
        // Pool joins in its own Drop; nothing else to release.
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_bytes(seed: &mut u64, n: usize) -> Vec<u8> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (*seed >> 33) as u8
            })
            .collect()
    }

    fn rand_f32(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let v = ((*seed >> 40) as f32) / 16777216.0;
                (v - 0.5) * 4.0
            })
            .collect()
    }

    #[test]
    fn q8k_roundtrip_is_close() {
        let mut seed = 7u64;
        let x = rand_f32(&mut seed, 512);
        let q = quantize_q8k(&x);
        let mut maxe = 0f32;
        for b in 0..2 {
            for j in 0..QK_K {
                let v = q.d[b] * q.qs[b * QK_K + j] as f32;
                maxe = maxe.max((v - x[b * QK_K + j]).abs());
            }
        }
        assert!(maxe < 0.05, "q8k error {maxe}");
    }

    #[test]
    fn iq3xxs_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            let mut seed = 11u64;
            let mut row = rand_bytes(&mut seed, 4 * 98);
            let mut x = rand_f32(&mut seed, 4 * QK_K);
            // valid IQ3_XXS footer: 4-byte aux per 32-value subblock, scale byte
            // in bits 28..31 and sign indices in bits 0..28.
            for b in 0..4 {
                for sub in 0..8 {
                    let o = b * 98 + 66 + 4 * sub;
                    for k in 0..4 {
                        row[o + k] = (seed.wrapping_mul(31 + k as u64) >> 20) as u8;
                    }
                }
            }
            // keep x moderate; q8k quantizes internally
            for v in x.iter_mut() {
                *v = (*v).clamp(-3.0, 3.0);
            }
            let q = quantize_q8k(&x);
            let a = unsafe { iq3xxs_dot_q8k_avx2(&row, &q) };
            let s = iq3xxs_dot_q8k_scalar(&row, &q);
            // f32 dequant oracle (same Q8_K operands)
            let mut w = vec![0f32; 4 * QK_K];
            dequantize_row(GgmlType::IQ3_XXS, &row, &mut w).unwrap();
            let mut r = 0f32;
            for b in 0..4 {
                for j in 0..QK_K {
                    r += w[b * QK_K + j] * q.d[b] * q.qs[b * QK_K + j] as f32;
                }
            }
            assert!(
                (a - s).abs() <= 1e-4 * s.abs().max(1.0),
                "iq3xxs avx2 {a} vs scalar {s}"
            );
            assert!(
                (a - r).abs() <= 2e-4 * r.abs().max(1.0),
                "iq3xxs avx2 {a} vs dequant {r}"
            );
            // M4 batched kernel must match four independent single dots.
            let mut xs: Vec<Q8K> = Vec::new();
            for _ in 0..4 {
                let mut xv = rand_f32(&mut seed, 4 * QK_K);
                for v in xv.iter_mut() {
                    *v = (*v).clamp(-3.0, 3.0);
                }
                xs.push(quantize_q8k(&xv));
            }
            let refs = [
                iq3xxs_dot_q8k(&row, &xs[0]),
                iq3xxs_dot_q8k(&row, &xs[1]),
                iq3xxs_dot_q8k(&row, &xs[2]),
                iq3xxs_dot_q8k(&row, &xs[3]),
            ];
            let got = unsafe {
                iq3xxs_dot_q8k_m4_avx2(&row, &[&xs[0], &xs[1], &xs[2], &xs[3]])
            };
            for t in 0..4 {
                assert!(
                    (got[t] - refs[t]).abs() <= 1e-4 * refs[t].abs().max(1.0),
                    "iq3xxs m4[{t}] {} vs single {}",
                    got[t],
                    refs[t]
                );
            }
            // Many-token (shared decode) kernel: 7 tokens must match singles.
            let mut xs7: Vec<Q8K> = Vec::new();
            for _ in 0..7 {
                let mut xv = rand_f32(&mut seed, 4 * QK_K);
                for v in xv.iter_mut() {
                    *v = (*v).clamp(-3.0, 3.0);
                }
                xs7.push(quantize_q8k(&xv));
            }
            let refs7: Vec<f32> = xs7.iter().map(|q| iq3xxs_dot_q8k(&row, q)).collect();
            let mut got7 = [0f32; 7];
            let refs7_refs: Vec<&Q8K> = xs7.iter().collect();
            iq3xxs_dot_q8k_many(&row, &refs7_refs, &mut got7);
            for t in 0..7 {
                assert!(
                    (got7[t] - refs7[t]).abs() <= 1e-4 * refs7[t].abs().max(1.0),
                    "iq3xxs many[{t}] {} vs single {}",
                    got7[t],
                    refs7[t]
                );
            }
        }
    }

    #[test]
    fn q5k_avx2_matches_reference() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            let mut seed = 19u64;
            let mut row = rand_bytes(&mut seed, 2 * 176);
            // make fp16 scales finite/small: zero d/dmin and run with zero-ish
            for b in 0..2 {
                row[b * 176] = 0;
                row[b * 176 + 1] = 0x3c; // 1.0-ish (positive normal)
                row[b * 176 + 2] = 0;
                row[b * 176 + 3] = 0x34;
            }
            let mut x = rand_f32(&mut seed, 2 * QK_K);
            for v in x.iter_mut() {
                *v = v.clamp(-2.0, 2.0);
            }
            let q = quantize_q8k(&x);
            let a = unsafe { q5k_dot_q8k_avx2(&row, &q) };
            let s = q5k_dot_q8k_scalar(&row, &q);
            assert!(
                (a - s).abs() <= 1e-4 * s.abs().max(1.0),
                "q5k avx2 {a} vs ref {s}"
            );
        }
    }

    #[test]
    fn q4k_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            let mut seed = 23u64;
            let mut row = rand_bytes(&mut seed, 2 * 144);
            for b in 0..2 {
                row[b * 144] = 0;
                row[b * 144 + 1] = 0x38;
                row[b * 144 + 2] = 0;
                row[b * 144 + 3] = 0x30;
            }
            let x = rand_f32(&mut seed, 2 * QK_K);
            let a = unsafe { q4k_dot_avx2(&row, &x) };
            let s = q4k_dot_scalar(&row, &x);
            assert!(
                (a - s).abs() <= 1e-4 * s.abs().max(1.0),
                "q4k avx2 {a} vs scalar {s}"
            );
        }
    }

    #[test]
    fn q4k_q8k_dot_avx2_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !std::arch::is_x86_feature_detected!("avx2") {
                return;
            }
            let mut seed = 29u64;
            let nb = 3usize;
            let mut row = rand_bytes(&mut seed, nb * 144);
            for b in 0..nb {
                row[b * 144] = 0;
                row[b * 144 + 1] = 0x38;
                row[b * 144 + 2] = 0;
                row[b * 144 + 3] = 0x30;
            }
            let mut x = rand_f32(&mut seed, nb * QK_K);
            for v in x.iter_mut() {
                *v = (*v).clamp(-3.0, 3.0);
            }
            let q = quantize_q8k(&x);
            let a = unsafe { q4k_dot_q8k_avx2(&row, &q) };
            let s = q4k_dot_q8k_scalar(&row, &q);
            assert!(
                (a - s).abs() <= 2e-5 * s.abs().max(1.0),
                "q4k q8k avx2 {a} vs scalar {s}"
            );
            // The Q8_K path must stay close to the f32-activation kernel.
            let f = q4k_dot(&row, &x);
            assert!(
                (a - f).abs() <= 0.02 * f.abs().max(1.0),
                "q4k q8k avx2 {a} vs f32 {f}"
            );
        }
    }

    #[test]
    fn q5k_many_matches_single() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            let mut seed = 41u64;
            let mut row = rand_bytes(&mut seed, 2 * 176);
            for b in 0..2 {
                row[b * 176] = 0;
                row[b * 176 + 1] = 0x38; // d ~0.5
                row[b * 176 + 2] = 0;
                row[b * 176 + 3] = 0x30; // dmin ~0.125
            }
            let mut xs: Vec<Q8K> = Vec::new();
            for _ in 0..8 {
                let mut x = rand_f32(&mut seed, 2 * QK_K);
                for v in x.iter_mut() {
                    *v = (*v).clamp(-3.0, 3.0);
                }
                xs.push(quantize_q8k(&x));
            }
            let exp: Vec<f32> = xs.iter().map(|q| q5k_dot_q8k(&row, q)).collect();
            for mtest in [4usize, 8] {
                let refs: Vec<&Q8K> = xs[..mtest].iter().collect();
                let mut got = [0f32; 8];
                q5k_dot_many(&row, &refs, &mut got[..mtest]);
                for t in 0..mtest {
                    assert!(
                        (got[t] - exp[t]).abs() <= 2e-3 * exp[t].abs().max(1.0),
                        "q5k many m={mtest} [{t}] {} vs single {}",
                        got[t],
                        exp[t]
                    );
                }
            }
        }
    }

    #[test]
    fn iq3xxs_tiled_matches_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            if !(std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma"))
            {
                return;
            }
            let mut seed = 77u64;
            let rows = 19usize;
            let nb = 2usize;
            let rb = nb * 98;
            let in_dim = nb * QK_K;
            let mut data = rand_bytes(&mut seed, rows * rb);
            for r in 0..rows {
                for b in 0..nb {
                    let o = (r * nb + b) * 98;
                    data[o] = 0;
                    data[o + 1] = 0x38; // d = 0.5
                    for sub in 0..8 {
                        for k in 0..4 {
                            data[o + 66 + 4 * sub + k] =
                                (seed.wrapping_mul(31 + k as u64) >> 20) as u8;
                        }
                    }
                }
            }
            let nt = 19usize;
            let mut xs: Vec<Q8K> = Vec::new();
            for _ in 0..nt {
                let mut x = rand_f32(&mut seed, in_dim);
                for v in x.iter_mut() {
                    *v = (*v).clamp(-3.0, 3.0);
                }
                xs.push(quantize_q8k(&x));
            }
            let mat = MatLoc {
                off: 0,
                in_dim,
                out_dim: rows,
                row_bytes: rb,
                ty: GgmlType::IQ3_XXS,
            };
            let pool = MusePool::new(4).unwrap();
            for &m in &[1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19] {
                let mut out = vec![0f32; rows * m];
                unsafe {
                    gemm_iq3xxs_tiled_avx2(
                        &pool,
                        mat,
                        data.as_ptr(),
                        &xs[..m],
                        &mut out,
                        rows,
                    );
                }
                for t in 0..m {
                    for r in 0..rows {
                        let row = &data[r * rb..(r + 1) * rb];
                        let want = iq3xxs_dot_q8k(row, &xs[t]);
                        let got = out[t * rows + r];
                        assert!(
                            (got - want).abs() <= 3e-4 * want.abs().max(1.0),
                            "tiled m={m} t={t} r={r}: got {got} want {want}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn muse_snapshot_and_batch_smoke() {
        let path = std::env::var("INF_MUSE_SMOKE_MODEL").unwrap_or_else(|_| {
            r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf".into()
        });
        // "The capital of France is" (BOS + 5 tokens).
        let prompt = [200000u32, 954, 7963, 323, 11698, 373];
        let maxdiff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        // Tiled chunked prefill (batch 64, one chunk) and post-hoc snapshots.
        let g1 = Gguf::open(&path).expect("open model");
        let mut a = MuseCpu::new(g1, 512).expect("MuseCpu");
        a.prefill(&prompt).expect("prefill");
        let la = a.logits().to_vec();
        let g2 = Gguf::open(&path).expect("open model");
        let mut b = MuseCpu::new(g2, 512).expect("MuseCpu");
        let snaps = b
            .prefill_with_snapshots(&prompt, &[2, 4])
            .expect("snapshot prefill");
        assert_eq!(snaps.len(), 2);
        assert_eq!(snaps[0].0, 2);
        assert_eq!(snaps[1].0, 4);
        assert_eq!(&snaps[0].1[..4], b"MUSE");
        assert_eq!(
            u32::from_le_bytes(snaps[0].1[4..8].try_into().unwrap()),
            2
        );
        let maxl = maxdiff(&la, &b.logits());
        assert!(maxl <= 2e-5, "logits diff after snapshot prefill {maxl}");
        // Restore the post-hoc pos-2 snapshot and prefill the suffix; the
        // result must match the full one-chunk prefill (suffix m=4 tiled).
        let g3 = Gguf::open(&path).expect("open model");
        let mut h = MuseCpu::new(g3, 512).expect("MuseCpu");
        h.restore_state(&snaps[0].1).expect("restore");
        h.prefill(&prompt[2..]).expect("suffix prefill");
        let maxh = maxdiff(&la, &h.logits());
        assert!(maxh <= 2e-5, "logits diff after restore+prefill {maxh}");

        // Single-token path (no tiled GEMM): post-hoc snapshot bytes must be
        // identical to snapshotting the prefix alone, and restore+continue
        // must equal the full single-token prefill exactly.
        unsafe { std::env::set_var("INF_MUSE_BATCH", "1") };
        let g4 = Gguf::open(&path).expect("open model");
        let mut c = MuseCpu::new(g4, 512).expect("MuseCpu");
        let snaps1 = c
            .prefill_with_snapshots(&prompt, &[2, 4])
            .expect("single-token snapshot prefill");
        let g5 = Gguf::open(&path).expect("open model");
        let mut d = MuseCpu::new(g5, 512).expect("MuseCpu");
        d.prefill(&prompt[..2]).expect("prefix prefill");
        let direct = d.snapshot_state().expect("snapshot");
        assert_eq!(direct, snaps1[0].1, "post-hoc snapshot bytes differ");
        let g6 = Gguf::open(&path).expect("open model");
        let mut e = MuseCpu::new(g6, 512).expect("MuseCpu");
        e.restore_state(&snaps1[0].1).expect("restore");
        e.prefill(&prompt[2..]).expect("suffix prefill");
        let g7 = Gguf::open(&path).expect("open model");
        let mut f = MuseCpu::new(g7, 512).expect("MuseCpu");
        f.prefill(&prompt).expect("full single-token prefill");
        unsafe { std::env::remove_var("INF_MUSE_BATCH") };
        let maxe = maxdiff(&e.logits(), &f.logits());
        assert!(maxe <= 1e-6, "restore single-token logits diff {maxe}");
    }

    /// Round-134 near-tie fallback detector + env parsing (no model/GPU).
    #[test]
    fn verify_near_tie_and_env_defaults() {
        // top1_margin / worst_near_tie: least-safe row below the threshold,
        // strict `<`, `0` disables the fallback.
        let rows = vec![
            vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 10.0, 9.5], // top1 9, margin 0.5
            vec![1.0, 0.875, 0.0],                                         // top1 0, margin 0.125
            vec![2.0, 1.75, 0.0],                                          // top1 0, margin 0.25
        ];
        assert_eq!(top1_margin(&rows[0]), (9, 10.0, 0.5));
        assert_eq!(top1_margin(&rows[1]), (0, 1.0, 0.125));
        assert_eq!(worst_near_tie(&rows, 0.0), None);
        assert_eq!(worst_near_tie(&rows, 0.5), Some((1, 0.125, 0)));
        assert_eq!(worst_near_tie(&rows, 0.125), None, "strict <: margin == threshold is safe");
        assert_eq!(worst_near_tie(&rows, 0.26), Some((1, 0.125, 0)));
        // A tie (margin 0) at the top; first index wins.
        let tie = vec![1.0, 1.0, 0.0, 0.0];
        assert_eq!(top1_margin(&tie), (0, 1.0, 0.0));
        assert_eq!(worst_near_tie(&[tie], 0.5), Some((0, 0.0, 0)));
        // Large-vocab row with top-1 and top-2 at the two ends.
        let mut sparse = vec![0.0f32; 202_048];
        sparse[1234] = 3.0;
        sparse[202_047] = 2.5;
        assert_eq!(top1_margin(&sparse), (1234, 3.0, 0.5));
        // `INF_MUSE_GPU_VERIFY` defaults ON; explicit falsy values opt out.
        use crate::muse_gpu::verify_env_value;
        assert!(verify_env_value(None), "unset INF_MUSE_GPU_VERIFY means default ON");
        for v in ["1", "on", "ON", "true", "yes", "anything"] {
            assert!(verify_env_value(Some(v)), "{v:?} should keep verify on");
        }
        for v in ["0", "off", "OFF", "false", "False", "no", "NO", "", "  "] {
            assert!(!verify_env_value(Some(v)), "{v:?} should opt out");
        }
    }

    /// Round-134 GPU verify parity + near-tie fallback (the r131 `/muse/` case):
    ///
    /// 1. Forced mode (`INF_MUSE_GPU_VERIFY=1`): verify1 runs on the GPU
    ///    (margins 0.87..16, no fallback), verify2 hits the r131 near tie
    ///    (GPU top1 `26049` margin 0.0765 vs CPU top1 `11698` margin 0.0018).
    ///    The fallback must roll back verify1's retained rows and replay the
    ///    prefix on the CPU path, so verify2's logits are bit-identical to the
    ///    CPU-verify run and pick `11698`.
    /// 2. Opt-out (`INF_MUSE_GPU_VERIFY=0`): no batch staging allocated and the
    ///    logits equal the CPU-verify baseline.
    /// 3. Default (env unset): verify is ON with the auto gate `start >= 32`,
    ///    so these short DFlash chunks (start=6, start=9) stay on the CPU
    ///    path, the fallback count is 0 and logits are bit-identical to the
    ///    baseline.
    ///
    /// Ignored: needs the Muse model and Vulkan (`cargo test --release
    /// -p inferdna2-engine muse_gpu_verify_matches_cpu -- --ignored --nocapture`).
    #[test]
    #[ignore]
    fn muse_gpu_verify_matches_cpu() {
        let path = std::env::var("INF_MUSE_SMOKE_MODEL").unwrap_or_else(|_| {
            r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf".into()
        });
        if !std::path::Path::new(&path).exists() {
            eprintln!("skip: {path} missing");
            return;
        }
        let clear_env = || unsafe {
            for k in [
                "INF_MUSE_GPU_VERIFY",
                "INF_MUSE_GPU_VERIFY_MIN_CTX",
                "INF_MUSE_GPU_VERIFY_MARGIN",
                "INF_MUSE_GPU_PREFILL",
                "INF_MUSE_GPU_PREFILL_MAX",
            ] {
                std::env::remove_var(k);
            }
        };
        // Optional `INF_MUSE_TEST_NGL` shrinks the offloaded layer count for
        // diagnostics (how fast the CPU/GPU divergence grows with ngl).
        let ngl = std::env::var("INF_MUSE_TEST_NGL")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(31);
        let open = || {
            MuseCpu::new_with_ngl(Gguf::open(&path).expect("open model"), 2048, ngl)
                .expect("MuseCpu")
        };
        // "The capital of France is" (BOS + 5 tokens).
        let prompt = [200000u32, 954, 7963, 323, 11698, 373];
        // Short-prompt DFlash step 1 and step 2 (from the debug trace).
        let anchor1 = 13796u32;
        let drafts1 = [26u32, 200007, 200022, 140680, 328, 41];
        let anchor2 = 7963u32;
        let drafts2 = [323u32, 11698, 373];
        let top2 = |v: &[f32]| -> (u32, f32, f32) {
            let (mut i1, mut v1, mut v2) = (0u32, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for (i, &x) in v.iter().enumerate() {
                if x > v1 {
                    v2 = v1;
                    v1 = x;
                    i1 = i as u32;
                } else if x > v2 {
                    v2 = x;
                }
            }
            (i1, v1, v2)
        };
        let run = |m: &mut MuseCpu, gpu: bool| -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
            m.reset();
            m.set_gpu_chunk(false, false);
            m.prefill(&prompt).expect("prefill");
            m.set_gpu_chunk(false, gpu);
            let v1 = m.verify_anchor_drafts(anchor1, &drafts1).expect("verify1");
            // DFlash step 1 committed anchor + draft[0] + `next` = 589, which
            // is decoded as a normal single-token step at position 8.
            m.set_gpu_chunk(false, false);
            m.set_pos(8);
            m.decode_token(589).expect("decode 589");
            m.set_gpu_chunk(false, gpu);
            let v2 = m.verify_anchor_drafts(anchor2, &drafts2).expect("verify2");
            (v1, v2)
        };
        // (label, max allowed |gpu-cpu|, require argmax agreement)
        let compare = |label: &str, cpu: &[Vec<f32>], gpu: &[Vec<f32>]| -> f32 {
            assert_eq!(cpu.len(), gpu.len(), "{label}: row count");
            let mut maxd = 0f32;
            for (i, (a, b)) in cpu.iter().zip(gpu.iter()).enumerate() {
                let (ta, va1, va2) = top2(a);
                let (tb, vb1, vb2) = top2(b);
                let mut rowd = 0f32;
                for (x, y) in a.iter().zip(b.iter()) {
                    rowd = rowd.max((x - y).abs());
                }
                maxd = maxd.max(rowd);
                println!(
                    "[{label}] row {i}: cpu top1={ta} ({va1:.6}, margin {:.6}) gpu top1={tb} ({vb1:.6}, margin {:.6}) row_maxdiff={rowd:.6}",
                    va1 - va2,
                    vb1 - vb2
                );
                assert_eq!(ta, tb, "{label} row {i}: argmax must match CPU verify");
            }
            println!("[{label}] rows={} max_abs_diff={maxd:.6e}", cpu.len());
            maxd
        };

        // --- 1. Forced mode: INF_MUSE_GPU_VERIFY=1 -> all chunks GPU + fallback.
        clear_env();
        unsafe { std::env::set_var("INF_MUSE_GPU_VERIFY", "1") };
        let mut m = open();
        unsafe { std::env::remove_var("INF_MUSE_GPU_VERIFY") };
        assert!(m.gpu_ngl() > 0, "no GPU layers fit");
        assert!(m.gpu_verify_enabled(), "explicit INF_MUSE_GPU_VERIFY=1 must enable verify");
        assert_eq!(m.gpu_verify_min_ctx(), 0, "explicit env forces every verify chunk");
        assert!((m.gpu_verify_margin() - DEFAULT_GPU_VERIFY_MARGIN).abs() < 1e-6);
        assert!(
            m.gpu.as_ref().map(|g| g.has_batch()).unwrap_or(false),
            "batch staging must be allocated when verify is on"
        );
        let (c1, c2) = run(&mut m, false);
        let (g1, g2) = run(&mut m, true);
        let d1 = compare("verify1", &c1, &g1);
        assert!(d1 > 0.1, "verify1 must have run on the GPU path (maxdiff {d1})");
        assert!(d1 < 3.0, "verify1 GPU vs CPU logit gap too large: {d1}");
        // verify2 hits the r131 near tie: the fallback rolls back verify1's
        // retained rows and replays verify2 (and the decode) on the CPU path,
        // so its logits must be bit-identical to the CPU-verify run.
        let d2 = compare("verify2", &c2, &g2);
        assert_eq!(
            top2(&g2[1]).0,
            11698,
            "verify2 row 1 must be the CPU-verify token 11698, not GPU 26049"
        );
        assert!(
            d2 <= 1e-6,
            "verify2 fallback logits must match CPU verify exactly (maxdiff {d2})"
        );
        assert_eq!(
            m.verify_fallback_count(),
            1,
            "exactly verify2 should take the near-tie fallback"
        );
        drop(m);

        // --- 2. Opt-out: INF_MUSE_GPU_VERIFY=0 -> no batch staging, CPU verify.
        clear_env();
        unsafe {
            std::env::set_var("INF_MUSE_GPU_VERIFY", "0");
            std::env::set_var("INF_MUSE_GPU_VERIFY_MARGIN", "0.25");
        }
        let mut off = open();
        clear_env();
        assert!(off.gpu_ngl() > 0);
        assert!(!off.gpu_verify_enabled(), "INF_MUSE_GPU_VERIFY=0 must opt out");
        assert!(
            (off.gpu_verify_margin() - 0.25).abs() < 1e-6,
            "INF_MUSE_GPU_VERIFY_MARGIN override must be parsed"
        );
        assert!(
            !off.gpu.as_ref().map(|g| g.has_batch()).unwrap_or(false),
            "INF_MUSE_GPU_VERIFY=0 must keep the batch staging allocation-free"
        );
        let (o1, o2) = run(&mut off, false);
        let od1 = compare("optout1", &c1, &o1);
        let od2 = compare("optout2", &c2, &o2);
        assert!(od1 <= 1e-6 && od2 <= 1e-6, "opt-out CPU verify must match baseline");
        assert_eq!(off.verify_fallback_count(), 0);
        drop(off);

        // --- 3. Default (env unset): on, auto gate start >= 32 -> short chunks CPU.
        clear_env();
        let mut def = open();
        assert!(def.gpu_verify_enabled(), "INF_MUSE_GPU_VERIFY must default ON");
        assert_eq!(
            def.gpu_verify_min_ctx(),
            32,
            "auto gate keeps short-context (start < 32) verify chunks on CPU"
        );
        assert!((def.gpu_verify_margin() - DEFAULT_GPU_VERIFY_MARGIN).abs() < 1e-6);
        assert!(
            def.gpu.as_ref().map(|g| g.has_batch()).unwrap_or(false),
            "batch staging must be allocated by default"
        );
        let (d1v, d2v) = run(&mut def, true);
        assert_eq!(
            def.verify_fallback_count(),
            0,
            "start=6/9 chunks stay on the CPU path under the auto gate"
        );
        let dd1 = compare("default1", &c1, &d1v);
        let dd2 = compare("default2", &c2, &d2v);
        assert!(
            dd1 <= 1e-6 && dd2 <= 1e-6,
            "auto-gated default must equal the CPU baseline exactly"
        );
    }

    #[test]
    fn quantize_q8k_rows_matches_single() {
        let mut seed = 91u64;
        let pool = MusePool::new(3).unwrap();
        let dim = 2 * QK_K;
        let m = 9usize;
        let mut x = rand_f32(&mut seed, m * dim);
        for v in x.iter_mut() {
            *v = (*v).clamp(-3.0, 3.0);
        }
        let rows = quantize_q8k_rows(&pool, &x, m, dim);
        assert_eq!(rows.len(), m);
        for t in 0..m {
            let one = quantize_q8k(&x[t * dim..(t + 1) * dim]);
            assert_eq!(rows[t].blocks, one.blocks);
            assert_eq!(rows[t].d, one.d, "d mismatch row {t}");
            assert_eq!(rows[t].qs, one.qs, "qs mismatch row {t}");
            assert_eq!(rows[t].bsums, one.bsums, "bsums mismatch row {t}");
        }
    }

    #[test]
    fn muse_pool_panic_is_reported_not_deadlock() {
        let pool = MusePool::new(2).unwrap();
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.run(vec![Box::new(|| panic!("intentional test panic"))]);
        }));
        assert!(r.is_err(), "worker panic must surface on the caller");
        // The pool must remain usable for subsequent jobs.
        let count = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let c = count.clone();
        pool.run(vec![
            Box::new(move || {
                c.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }),
            Box::new(|| {}),
        ]);
        assert_eq!(count.load(std::sync::atomic::Ordering::SeqCst), 1);
    }

    #[test]
    #[ignore]
    fn microbench_iq3_row() {
        if std::env::var_os("INF_MUSE_ECOQOS").is_none() {
            disable_power_throttling();
        }
        let threads: usize = std::env::var("INF_MUSE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let rows: usize = std::env::var("INF_MUSE_MICRO_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(19968);
        let in_dim: usize = std::env::var("INF_MUSE_MICRO_IN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6656);
        let iters: usize = std::env::var("INF_MUSE_MICRO_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(40);
        let mode = std::env::var("INF_MUSE_MICRO_MODE").unwrap_or_else(|_| "row".into());
        assert!(in_dim % QK_K == 0);
        let nb = in_dim / QK_K;
        let rb = nb * 98;
        let mut seed = 123u64;
        let mut data = rand_bytes(&mut seed, rows * rb);
        for blk in 0..rows * nb {
            data[blk * 98] = 0x00;
            data[blk * 98 + 1] = 0x3c; // f16 1.0 -> finite dot products
        }
        let pool = MusePool::new(threads).unwrap();
        let mat = MatLoc {
            off: 0,
            in_dim,
            out_dim: rows,
            row_bytes: rb,
            ty: GgmlType::IQ3_XXS,
        };
        let mut x = rand_f32(&mut seed, in_dim);
        for v in x.iter_mut() {
            *v = (*v).clamp(-3.0, 3.0);
        }
        let xq = quantize_q8k(&x);
        let xqs = vec![quantize_q8k(&x)];
        let mut out = vec![0f32; rows];
        let base = data.as_ptr();
        let wbytes = (rows * rb) as f64;
        if mode == "dispatch" {
            // Trivial 16-job dispatch overhead: one par_rows call.
            let out = SendPtr(out.as_mut_ptr());
            let n = 5000usize;
            let t0 = Instant::now();
            for _ in 0..n {
                par_rows(&pool, 16, out.get(), |r| r as f32);
            }
            let el = t0.elapsed().as_secs_f64();
            eprintln!(
                "[micro-dispatch t={}] per_call={:.1}us",
                threads,
                el * 1e6 / n as f64
            );
            return;
        }
        for _ in 0..3 {
            if mode == "batch1" {
                gemm_iq3xxs_batch(&pool, mat, base, &xqs, &mut out, rows);
            } else {
                gemm_iq3xxs(&pool, mat, base, &xq, &mut out);
            }
        }
        let t0 = Instant::now();
        for _ in 0..iters {
            if mode == "batch1" {
                gemm_iq3xxs_batch(&pool, mat, base, &xqs, &mut out, rows);
            } else {
                gemm_iq3xxs(&pool, mat, base, &xq, &mut out);
            }
        }
        let el = t0.elapsed().as_secs_f64();
        let per = el * 1000.0 / iters as f64;
        eprintln!(
            "[micro-row t={} mode={} rows={} in={}] per={:.2}ms {:.1} GB/s out0={}",
            threads,
            mode,
            rows,
            in_dim,
            per,
            wbytes / (per / 1000.0) / 1e9,
            out[0]
        );
    }

    #[test]
    #[ignore]
    fn microbench_iq3_batch() {
        if std::env::var_os("INF_MUSE_ECOQOS").is_none() {
            disable_power_throttling();
        }
        let threads: usize = std::env::var("INF_MUSE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let m: usize = std::env::var("INF_MUSE_MICRO_M")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(16);
        let rows: usize = std::env::var("INF_MUSE_MICRO_ROWS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(19968);
        let iters: usize = std::env::var("INF_MUSE_MICRO_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(100);
        let in_dim: usize = std::env::var("INF_MUSE_MICRO_IN")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6656);
        assert!(in_dim % QK_K == 0);
        let nb = in_dim / QK_K;
        let rb = nb * 98;
        let mut seed = 123u64;
        let data = rand_bytes(&mut seed, rows * rb);
        let pool = MusePool::new(threads).unwrap();
        let mat = MatLoc {
            off: 0,
            in_dim,
            out_dim: rows,
            row_bytes: rb,
            ty: GgmlType::IQ3_XXS,
        };
        let mut xs: Vec<Q8K> = Vec::new();
        for _ in 0..m {
            let mut x = rand_f32(&mut seed, in_dim);
            for v in x.iter_mut() {
                *v = (*v).clamp(-3.0, 3.0);
            }
            xs.push(quantize_q8k(&x));
        }
        let mut out = vec![0f32; rows * m];
        let base = data.as_ptr();
        // warmup
        gemm_iq3xxs_batch(&pool, mat, base, &xs, &mut out, rows);
        let t0 = Instant::now();
        for _ in 0..iters {
            gemm_iq3xxs_batch(&pool, mat, base, &xs, &mut out, rows);
        }
        let el = t0.elapsed().as_secs_f64();
        let per_iter = el * 1000.0 / iters as f64;
        let per_tok = per_iter / m as f64;
        let flops = 2.0 * rows as f64 * in_dim as f64 * m as f64;
        eprintln!(
            "[micro-batch t={} m={} rows={} iters={}] per_iter={:.2}ms per_tok={:.3}ms gflops={:.1}",
            threads,
            m,
            rows,
            iters,
            per_iter,
            per_tok,
            flops * iters as f64 / el / 1e9
        );
        let _ = out[0];
    }

    #[test]
    fn attention_avx2_matches_scalar() {
        let (nh, nkv, hd, max_ctx) = (8usize, 2usize, 128usize, 96usize);
        let pos = 57usize;
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut q = rand_f32(&mut seed, nh * hd);
        let mut kc = rand_f32(&mut seed, nkv * max_ctx * hd);
        let mut vc = rand_f32(&mut seed, nkv * max_ctx * hd);
        for v in q.iter_mut().chain(kc.iter_mut()).chain(vc.iter_mut()) {
            *v = (*v).clamp(-2.0, 2.0);
        }
        for swa in [false, true] {
            for window in [8usize, 2048usize] {
                let mut o1 = vec![0f32; nh * hd];
                let mut o2 = vec![0f32; nh * hd];
                let mut s1 = vec![0f32; max_ctx];
                let mut s2 = vec![0f32; max_ctx];
                attention_scalar(
                    &q, &kc, &vc, &mut o1, &mut s1, pos, nh, nkv, hd, max_ctx, swa, window,
                );
                attention(
                    &q, &kc, &vc, &mut o2, &mut s2, pos, nh, nkv, hd, max_ctx, swa, window,
                );
                let mut md = 0f32;
                for (a, b) in o1.iter().zip(o2.iter()) {
                    md = md.max((a - b).abs());
                }
                assert!(md < 2e-5, "swa={swa} window={window}: max diff {md}");
            }
        }
    }

    #[test]
    fn attention_par_matches_serial() {
        // Parallel heads must produce bit-identical output to the serial loop
        // (each head's math is unchanged; only the scheduler differs).
        let (nh, nkv, hd, max_ctx) = (32usize, 2usize, 128usize, 512usize);
        let pool = MusePool::new(4).unwrap();
        let nt = pool.threads();
        for (pos, swa, window) in [
            (200usize, false, 2048usize),
            (200, true, 64),
            (300, true, 128),
            (40, true, 2048),
        ] {
            let mut seed = 0x51ed_270b_2a3c_4d5eu64 ^ (pos as u64) << 17 ^ (window as u64);
            let mut q = rand_f32(&mut seed, nh * hd);
            let mut kc = rand_f32(&mut seed, nkv * max_ctx * hd);
            let mut vc = rand_f32(&mut seed, nkv * max_ctx * hd);
            for v in q.iter_mut().chain(kc.iter_mut()).chain(vc.iter_mut()) {
                *v = (*v).clamp(-2.0, 2.0);
            }
            let mut o1 = vec![0f32; nh * hd];
            let mut o2 = vec![0f32; nh * hd];
            let mut s1 = vec![0f32; max_ctx];
            let mut s2 = vec![0f32; nt * max_ctx];
            attention(
                &q, &kc, &vc, &mut o1, &mut s1, pos, nh, nkv, hd, max_ctx, swa, window,
            );
            attention_par(
                &pool, &q, &kc, &vc, &mut o2, &mut s2, pos, nh, nkv, hd, max_ctx, swa, window,
            );
            assert_eq!(o1, o2, "par != serial for pos={pos} swa={swa} window={window}");
        }
    }
}
