//! CPU-share of missed MoE experts (round 25).
//!
//! A small persistent thread pool plus AVX2/scalar expert GEMV kernels
//! (Q4_K + Q6_K first). The MoE decode path copies the ffn-norm input (`xn`)
//! to the host with the router readback, assigns missed experts to the CPU
//! pool (skipping their VRAM slot upload), and adds the CPU partial to the
//! residual on the GPU. See docs/M6_RESULTS.md round 25.
//!
//! Q6_K experts also have a llama.cpp-style integer path
//! (`q6k_q8k_dot_avx2`, Q6_K x Q8_K with `Q8KAct` activation quantization,
//! `CpuTask::GateUpQ6KQ8` / `DownQ6KQ8`). It is ~1.4-1.8x faster than the
//! f32-activation AVX2 path at 8 threads and sits at the DRAM streaming
//! ceiling; the f32 variants remain for parity A/B and non-Q6_K types.

use inferdna2_gguf::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use inferdna2_gguf::GgmlType;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{channel, Receiver, Sender};
use std::thread::JoinHandle;


#[inline]
fn f16_to_f32(h: u16) -> f32 {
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
fn ld16(p: *const u8) -> u16 {
    unsafe { u16::from_le_bytes([*p, *p.add(1)]) }
}

/// Bytes per row of a quantized matrix with `in_dim` columns.
pub fn row_bytes(ty: GgmlType, in_dim: u32) -> usize {
    match ty {
        GgmlType::Q4_K => (in_dim as usize / 256) * 144,
        GgmlType::Q6_K => (in_dim as usize / 256) * 210,
        GgmlType::IQ3_XXS => (in_dim as usize / 256) * 98,
        GgmlType::IQ3_S => (in_dim as usize / 256) * 110,
        GgmlType::IQ4_XS => (in_dim as usize / 256) * 136,
        _ => 0,
    }
}

/// CPU-share supported expert quant types for the enabled decode path.
/// IQ3_XXS/IQ3_S/IQ4_XS dot kernels exist below as a drafted port, but they are
/// not enabled yet: in the round-25 ERNIE attempt the scalar IQ path was both
/// ~12 ms/expert (too slow vs 0.76 ms upload) and produced wrong greedy ids, so
/// `supported()` deliberately stays Q4_K/Q6_K until the IQ port is validated and
/// vectorized (and the ERNIE CPU-share loop is debugged).
pub fn supported(ty: GgmlType) -> bool {
    // Undocumented diagnostic override (e.g. INF_CPU_SHARE_TYPES=iq3_xxs,iq3_s)
    // used while validating the drafted IQ kernels; default is Q4_K/Q6_K only.
    if let Ok(spec) = std::env::var("INF_CPU_SHARE_TYPES") {
        return spec.split(',').any(|t| match t.trim().to_ascii_lowercase().as_str() {
            "q4_k" | "q4k" => ty == GgmlType::Q4_K,
            "q6_k" | "q6k" => ty == GgmlType::Q6_K,
            "iq3_xxs" | "iq3xxs" => ty == GgmlType::IQ3_XXS,
            "iq3_s" | "iq3s" => ty == GgmlType::IQ3_S,
            "iq4_xs" | "iq4xs" => ty == GgmlType::IQ4_XS,
            _ => false,
        });
    }
    matches!(ty, GgmlType::Q4_K | GgmlType::Q6_K)
}

pub fn expert_supported(gate: GgmlType, up: GgmlType, down: GgmlType) -> bool {
    supported(gate) && supported(up) && supported(down)
}

#[inline]
fn q4k_dot_scalar(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 144;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let dmin = f16_to_f32(ld16(row[p + 2..].as_ptr()));
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let xb = &x[b * 256..b * 256 + 256];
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
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    let mask = _mm256_set1_epi32(0xF);
    for b in 0..nblocks {
        let p = b * 144;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let dmin = f16_to_f32(ld16(row[p + 2..].as_ptr()));
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        let xb = &x[b * 256..b * 256 + 256];
        for g in 0..4usize {
            let j = 2 * g;
            let (se, mne) = if j < 4 {
                ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as f32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as f32,
                )
            };
            let j2 = j + 1;
            let (so, mno) = if j2 < 4 {
                ((sc[j2] & 63) as f32, (sc[j2 + 4] & 63) as f32)
            } else {
                (
                    (((sc[j2 - 4] >> 6) << 4) | (sc[j2 + 4] & 0xF)) as f32,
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

#[inline]
fn q6k_dot_scalar(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 210;
        let d = f16_to_f32(ld16(row[p + 208..].as_ptr()));
        let ql = &row[p..p + 128];
        let qh = &row[p + 128..p + 192];
        let sc = &row[p + 192..p + 208];
        let xb = &x[b * 256..b * 256 + 256];
        for n in 0..2usize {
            for l in 0..32usize {
                let is = l / 16;
                let h = qh[n * 32 + l];
                let l0 = ql[n * 64 + l];
                let l1 = ql[n * 64 + l + 32];
                let q1 = ((l0 & 0xF) | (((h >> 0) & 3) << 4)) as i32 - 32;
                let q2 = ((l1 & 0xF) | (((h >> 2) & 3) << 4)) as i32 - 32;
                let q3 = ((l0 >> 4) | (((h >> 4) & 3) << 4)) as i32 - 32;
                let q4 = ((l1 >> 4) | (((h >> 6) & 3) << 4)) as i32 - 32;
                let s = &sc[n * 8 + is..];
                let base = n * 128 + l;
                out += d
                    * ((sc_i8(s[0]) as f32) * q1 as f32 * xb[base]
                        + (sc_i8(s[2]) as f32) * q2 as f32 * xb[base + 32]
                        + (sc_i8(s[4]) as f32) * q3 as f32 * xb[base + 64]
                        + (sc_i8(s[6]) as f32) * q4 as f32 * xb[base + 96]);
            }
        }
    }
    out
}

#[inline]
fn sc_i8(b: u8) -> i8 {
    b as i8
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6k_dot_avx2(row: &[u8], x: &[f32]) -> f32 {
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
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    let mask15 = _mm256_set1_epi32(0xF);
    let mask3 = _mm256_set1_epi32(3);
    let c32 = _mm256_set1_ps(32.0);
    for b in 0..nblocks {
        let p = b * 210;
        let d = f16_to_f32(ld16(row[p + 208..].as_ptr()));
        let ql = row[p..].as_ptr();
        let qh = row[p + 128..].as_ptr();
        let sc = row[p + 192..].as_ptr();
        let xb = x[b * 256..].as_ptr();
        for n in 0..2usize {
            for c in (0..32usize).step_by(8) {
                let q8h = _mm_loadl_epi64(qh.add(n * 32 + c) as *const __m128i);
                let h = _mm256_cvtepu8_epi32(q8h);
                let q0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    ql.add(n * 64 + c) as *const __m128i
                ));
                let q1b = _mm256_cvtepu8_epi32(_mm_loadl_epi64(
                    ql.add(n * 64 + c + 32) as *const __m128i
                ));
                let i1 = _mm256_or_si256(
                    _mm256_and_si256(q0, mask15),
                    _mm256_slli_epi32(_mm256_and_si256(h, mask3), 4),
                );
                let i2 = _mm256_or_si256(
                    _mm256_and_si256(q1b, mask15),
                    _mm256_slli_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(h, 2), mask3),
                        4,
                    ),
                );
                let i3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi32(q0, 4), mask15),
                    _mm256_slli_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(h, 4), mask3),
                        4,
                    ),
                );
                let i4 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi32(q1b, 4), mask15),
                    _mm256_slli_epi32(
                        _mm256_and_si256(_mm256_srli_epi32(h, 6), mask3),
                        4,
                    ),
                );
                let f1 = _mm256_sub_ps(_mm256_cvtepi32_ps(i1), c32);
                let f2 = _mm256_sub_ps(_mm256_cvtepi32_ps(i2), c32);
                let f3 = _mm256_sub_ps(_mm256_cvtepi32_ps(i3), c32);
                let f4 = _mm256_sub_ps(_mm256_cvtepi32_ps(i4), c32);
                let base = n * 128 + c;
                let x1 = _mm256_loadu_ps(xb.add(base));
                let x2 = _mm256_loadu_ps(xb.add(base + 32));
                let x3 = _mm256_loadu_ps(xb.add(base + 64));
                let x4 = _mm256_loadu_ps(xb.add(base + 96));
                let is = c / 16;
                let s1 = sc_i8(*sc.add(n * 8 + is)) as f32;
                let s2 = sc_i8(*sc.add(n * 8 + is + 2)) as f32;
                let s3 = sc_i8(*sc.add(n * 8 + is + 4)) as f32;
                let s4 = sc_i8(*sc.add(n * 8 + is + 6)) as f32;
                let z = _mm256_add_ps(
                    _mm256_add_ps(
                        _mm256_mul_ps(_mm256_mul_ps(f1, x1), _mm256_set1_ps(s1)),
                        _mm256_mul_ps(_mm256_mul_ps(f2, x2), _mm256_set1_ps(s2)),
                    ),
                    _mm256_add_ps(
                        _mm256_mul_ps(_mm256_mul_ps(f3, x3), _mm256_set1_ps(s3)),
                        _mm256_mul_ps(_mm256_mul_ps(f4, x4), _mm256_set1_ps(s4)),
                    ),
                );
                out += d * hsum(z);
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Q6_K x Q8_K integer path (port of llama.cpp ggml_vec_dot_q6_K_q8_K).
//
// The existing Q6_K kernels above dequantize every weight to f32 and multiply
// by f32 activations. That is ~4x more SIMD work per element than the integer
// kernel llama.cpp uses: Q6_K quants (0..63) are multiplied directly against
// Q8_K activation quants with `vpmaddubsw`/`vpmaddwd`, and the -32 offset is
// folded into one correction per 256-block using the Q8_K `bsums`.
// ---------------------------------------------------------------------------

/// One Q8_K activation block, byte-compatible with llama.cpp `block_q8_K`:
/// f32 scale, 256 signed quants, and the 16 i16 sums of each 16-value group.
/// 292 bytes. `d` is `1 / iscale` with `iscale = -127 / max|x|` (may be
/// negative), so `d * qs[j]` reconstructs `x[j]` to within half a step.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Q8KBlock {
    d: f32,
    qs: [i8; 256],
    bsums: [i16; 16],
}

impl Q8KBlock {
    pub const ZERO: Q8KBlock = Q8KBlock {
        d: 0.0,
        qs: [0; 256],
        bsums: [0; 16],
    };
}

/// A Q8_K-quantized activation vector: `dim / 256` blocks. Quantize the FFN
/// input once per layer (and share `as_ptr()` across all missed-expert
/// `GateUpQ6KQ8` tasks); quantize `act` once per expert for `DownQ6KQ8`.
/// Keep the `Q8KAct` alive until the pool has finished the tasks that point at
/// it (`CpuPool::run`, or `submit` + `wait`).
pub struct Q8KAct {
    blocks: Vec<Q8KBlock>,
    dim: usize,
}

/// llama.cpp `nearest_int`: round to nearest, ties to even, via the
/// magic-add trick. Using the same rounding keeps Q8_K activation
/// quantization bit-identical to llama.cpp.
#[inline]
fn nearest_int(f: f32) -> i32 {
    let val = f + 12_582_912.0f32; // 1.5 * 2^23
    let bits = val.to_bits();
    ((bits & 0x007f_ffff) as i32) - 0x0040_0000
}

impl Q8KAct {
    /// Quantize `x` to Q8_K exactly like llama.cpp `quantize_row_q8_K_ref`
    /// (same max selection, scale, nearest-int rounding and group sums).
    /// `x.len()` must be a multiple of 256.
    pub fn quantize(x: &[f32]) -> Self {
        let mut blocks = vec![Q8KBlock::ZERO; x.len() / 256];
        Self::quantize_into(x, &mut blocks);
        Self {
            blocks,
            dim: x.len(),
        }
    }

    /// Allocating-free variant of [`quantize`]: writes into a caller-owned
    /// `blocks` slice (`x.len() / 256` entries). Used by the batch multi-row
    /// worker so its hot path does no heap allocation under the heap lock.
    pub fn quantize_into(x: &[f32], blocks: &mut [Q8KBlock]) {
        assert!(
            x.len() % 256 == 0,
            "Q8_K activation dim {} is not a multiple of 256",
            x.len()
        );
        let nb = x.len() / 256;
        assert_eq!(blocks.len(), nb, "quantize_into: blocks len mismatch");
        for b in 0..nb {
            let xb = &x[b * 256..(b + 1) * 256];
            let mut blk = Q8KBlock::ZERO;
            let mut amax = 0f32;
            let mut max = 0f32;
            for &v in xb {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                    max = v;
                }
            }
            if amax != 0.0 {
                let iscale = -127.0f32 / max;
                blk.d = 1.0f32 / iscale;
                for j in 0..256 {
                    // llama: qs[j] = MIN(127, nearest_int(iscale*x[j]))
                    blk.qs[j] = nearest_int(iscale * xb[j]).clamp(-127, 127) as i8;
                }
                for g in 0..16 {
                    let mut s = 0i32;
                    for j in 0..16 {
                        s += blk.qs[g * 16 + j] as i32;
                    }
                    blk.bsums[g] = s as i16;
                }
            }
            blocks[b] = blk;
        }
    }

    #[inline]
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Number of Q8_K blocks (`dim / 256`).
    #[inline]
    pub fn blocks(&self) -> &[Q8KBlock] {
        &self.blocks
    }

    /// Raw pointer for `CpuTask::GateUpQ6KQ8` / `DownQ6KQ8` (`blocks.len()`
    /// `Q8KBlock`s). Valid until this `Q8KAct` is dropped or moved.
    #[inline]
    pub fn as_ptr(&self) -> *const Q8KBlock {
        self.blocks.as_ptr()
    }

    /// Dequantized f32 copy (`d * qs`), for diagnostics/tests and for proving
    /// the integer kernel equals the f32 kernel evaluated on the Q8_K values.
    pub fn dequant(&self, out: &mut [f32]) {
        assert_eq!(out.len(), self.dim);
        for (b, blk) in self.blocks.iter().enumerate() {
            for j in 0..256 {
                out[b * 256 + j] = blk.d * blk.qs[j] as f32;
            }
        }
    }
}

/// Scalar reference for the integer Q6_K x Q8_K dot. Mirrors
/// `ggml_vec_dot_q6_K_q8_K_generic`: unpack q6 (0..63) to q-32 in x order,
/// group by 16 (one Q6_K scale per group), sum `q * q8` exactly in i64, then
/// scale each 256-block by `d = Q6_K.d * Q8_K.d` and add in f64. Because the
/// per-block integer sum is exact, this is the correctness reference for the
/// AVX2 port (the AVX2 kernel keeps the same integer sum, only reordered into
/// 8 i32 lanes and accumulated in f32).
fn q6k_q8k_dot_scalar(row: &[u8], xq: &[Q8KBlock]) -> f32 {
    let mut out = 0f64;
    for (b, y) in xq.iter().enumerate() {
        let p = b * 210;
        let d = f16_to_f32(ld16(row[p + 208..].as_ptr())) as f64 * y.d as f64;
        let ql = &row[p..p + 128];
        let qh = &row[p + 128..p + 192];
        let sc = &row[p + 192..p + 208];
        let mut sum: i64 = 0;
        for n in 0..2usize {
            for l in 0..32usize {
                let h = qh[n * 32 + l];
                let l0 = ql[n * 64 + l];
                let l1 = ql[n * 64 + l + 32];
                let q1 = ((l0 & 0xF) | ((h & 3) << 4)) as i64 - 32;
                let q2 = ((l1 & 0xF) | (((h >> 2) & 3) << 4)) as i64 - 32;
                let q3 = ((l0 >> 4) | (((h >> 4) & 3) << 4)) as i64 - 32;
                let q4 = ((l1 >> 4) | (((h >> 6) & 3) << 4)) as i64 - 32;
                let s = &sc[n * 8 + l / 16..];
                let base = n * 128 + l;
                sum += (sc_i8(s[0]) as i64 * q1) * y.qs[base] as i64
                    + (sc_i8(s[2]) as i64 * q2) * y.qs[base + 32] as i64
                    + (sc_i8(s[4]) as i64 * q3) * y.qs[base + 64] as i64
                    + (sc_i8(s[6]) as i64 * q4) * y.qs[base + 96] as i64;
            }
        }
        out += d * sum as f64;
    }
    out as f32
}

/// Scale-expansion masks for `vpshufb`: entry `i` selects scale byte `2i` for
/// the low 8 i16 lanes and `2i+1` for the high 8 (16 values per scale group).
/// Same table as llama.cpp `get_scale_shuffle`.
const Q6K_SCALE_SHUFFLE: [u8; 128] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, //
    2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3, //
    4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5, //
    6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7, //
    8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9, //
    10, 10, 10, 10, 10, 10, 10, 10, 11, 11, 11, 11, 11, 11, 11, 11, //
    12, 12, 12, 12, 12, 12, 12, 12, 13, 13, 13, 13, 13, 13, 13, 13, //
    14, 14, 14, 14, 14, 14, 14, 14, 15, 15, 15, 15, 15, 15, 15, 15, //
];

/// AVX2+FMA Q6_K x Q8_K dot, ported from llama.cpp
/// `ggml_vec_dot_q6_K_q8_K` (AVX2 branch): 32-byte loads of `ql`/`qh`,
/// `vpmaddubsw` against the Q8_K quants, `vpmaddwd` with byte scales expanded
/// via `vpshufb`, and the -32 offset applied once per block from `bsums`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn q6k_q8k_dot_avx2(row: &[u8], xq: &[Q8KBlock]) -> f32 {
    use std::arch::x86_64::*;
    let m3 = _mm256_set1_epi8(3);
    let m15 = _mm256_set1_epi8(15);
    let m12 = _mm256_set1_epi8(12);
    let m48 = _mm256_set1_epi8(48);
    let m64 = _mm256_set1_epi8(-64);
    let mut acc = _mm256_setzero_ps();
    let rbase = row.as_ptr();
    for (i, y) in xq.iter().enumerate() {
        let p = rbase.add(i * 210);
        let xd = f16_to_f32(ld16(p.add(208)));
        let d = y.d * xd;
        let mut q4p = p;
        let mut qhp = p.add(128);
        let mut q8p = y.qs.as_ptr();
        let q8sums = _mm256_loadu_si256(y.bsums.as_ptr() as *const __m256i);
        let scales = _mm_loadu_si128(p.add(192) as *const __m128i);
        let scales_16 = _mm256_cvtepi8_epi16(scales);
        let q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);
        let mut sumi = _mm256_setzero_si256();
        let mut is = 0usize;
        for _ in 0..2 {
            let q4bits1 = _mm256_loadu_si256(q4p as *const __m256i);
            let q4bits2 = _mm256_loadu_si256(q4p.add(32) as *const __m256i);
            q4p = q4p.add(64);
            let q4bitsh = _mm256_loadu_si256(qhp as *const __m256i);
            qhp = qhp.add(32);

            let q4h0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m3), 4);
            let q4h1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsh, m12), 2);
            let q4h2 = _mm256_and_si256(q4bitsh, m48);
            let q4h3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsh, m64), 2);

            let q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h0);
            let q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h1);
            let q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h2);
            let q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h3);

            let q8_0 = _mm256_loadu_si256(q8p as *const __m256i);
            let q8_1 = _mm256_loadu_si256(q8p.add(32) as *const __m256i);
            let q8_2 = _mm256_loadu_si256(q8p.add(64) as *const __m256i);
            let q8_3 = _mm256_loadu_si256(q8p.add(96) as *const __m256i);
            q8p = q8p.add(128);

            let p0 = _mm256_maddubs_epi16(q4_0, q8_0);
            let p1 = _mm256_maddubs_epi16(q4_1, q8_1);
            let p2 = _mm256_maddubs_epi16(q4_2, q8_2);
            let p3 = _mm256_maddubs_epi16(q4_3, q8_3);

            let tbl = Q6K_SCALE_SHUFFLE.as_ptr();
            let s0 = _mm_shuffle_epi8(scales, _mm_loadu_si128(tbl.add(is * 16) as *const __m128i));
            let s1 =
                _mm_shuffle_epi8(scales, _mm_loadu_si128(tbl.add((is + 1) * 16) as *const __m128i));
            let s2 =
                _mm_shuffle_epi8(scales, _mm_loadu_si128(tbl.add((is + 2) * 16) as *const __m128i));
            let s3 =
                _mm_shuffle_epi8(scales, _mm_loadu_si128(tbl.add((is + 3) * 16) as *const __m128i));
            is += 4;

            let p0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s0), p0);
            let p1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s1), p1);
            let p2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s2), p2);
            let p3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(s3), p3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p2, p3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        let vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }
    // hsum_float_8
    let lo = _mm256_castps256_ps128(acc);
    let hi = _mm256_extractf128_ps(acc, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    _mm_cvtss_f32(s)
}

#[inline]
fn q6k_q8k_dot(row: &[u8], xq: &[Q8KBlock]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return unsafe { q6k_q8k_dot_avx2(row, xq) };
        }
    }
    q6k_q8k_dot_scalar(row, xq)
}

#[inline]
fn q6k_q8k_avx2_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Row-range gate/up for the Q6_K x Q8_K path. `#[target_feature]` so the
/// per-row dot can inline into the loop (one feature check per task, not per
/// row). `xq.len() == h / 256`, `gate`/`up` rows are Q6_K.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gateup_q6k_q8k_rows_avx2(
    gate: *const u8,
    up: *const u8,
    h: usize,
    xq: &[Q8KBlock],
    act: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let rb = row_bytes(GgmlType::Q6_K, h as u32);
    for r in row_start..row_end {
        let g_row = std::slice::from_raw_parts(gate.add(r * rb), rb);
        let u_row = std::slice::from_raw_parts(up.add(r * rb), rb);
        let g = q6k_q8k_dot_avx2(g_row, xq);
        let u = q6k_q8k_dot_avx2(u_row, xq);
        *act.add(r) = silu(g) * u;
    }
}

/// Scalar fallback for [`gateup_q6k_q8k_rows_avx2`].
unsafe fn gateup_q6k_q8k_rows_scalar(
    gate: *const u8,
    up: *const u8,
    h: usize,
    xq: &[Q8KBlock],
    act: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let rb = row_bytes(GgmlType::Q6_K, h as u32);
    for r in row_start..row_end {
        let g_row = std::slice::from_raw_parts(gate.add(r * rb), rb);
        let u_row = std::slice::from_raw_parts(up.add(r * rb), rb);
        let g = q6k_q8k_dot_scalar(g_row, xq);
        let u = q6k_q8k_dot_scalar(u_row, xq);
        *act.add(r) = silu(g) * u;
    }
}

/// Row-range down for the Q6_K x Q8_K path; `aq.len() == ff / 256`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn down_q6k_q8k_rows_avx2(
    down: *const u8,
    ff: usize,
    aq: &[Q8KBlock],
    out: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let rb = row_bytes(GgmlType::Q6_K, ff as u32);
    for r in row_start..row_end {
        let d_row = std::slice::from_raw_parts(down.add(r * rb), rb);
        *out.add(r) = q6k_q8k_dot_avx2(d_row, aq);
    }
}

/// Scalar fallback for [`down_q6k_q8k_rows_avx2`].
unsafe fn down_q6k_q8k_rows_scalar(
    down: *const u8,
    ff: usize,
    aq: &[Q8KBlock],
    out: *mut f32,
    row_start: usize,
    row_end: usize,
) {
    let rb = row_bytes(GgmlType::Q6_K, ff as u32);
    for r in row_start..row_end {
        let d_row = std::slice::from_raw_parts(down.add(r * rb), rb);
        *out.add(r) = q6k_q8k_dot_scalar(d_row, aq);
    }
}

/// Multi-row Q6_K expert FFN with weight rows loaded once and reused across
/// all rows that selected this expert (batch prefill). `slots[i]` is the
/// global output slot for group row i, `row_of_m[slot]` the source row.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn expert_q6k_q8k_rows_avx2(
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    h: usize,
    ff: usize,
    xq: *const Q8KBlock,
    xq_stride: usize,
    act: *mut f32,
    out: *mut f32,
    actq: *mut Q8KBlock,
    slots: *const u32,
    row_of_m: *const u32,
    nrows: usize,
) {
    let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
    let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
    let blocks = h / 256;
    let mut xqr: [*const Q8KBlock; 64] = [std::ptr::null(); 64];
    let mut aptr: [*mut f32; 64] = [std::ptr::null_mut(); 64];
    let mut optr: [*mut f32; 64] = [std::ptr::null_mut(); 64];
    for i in 0..nrows {
        let m = *slots.add(i) as usize;
        let r = *row_of_m.add(m) as usize;
        xqr[i] = xq.add(r * xq_stride);
        aptr[i] = act.add(m * ff);
        optr[i] = out.add(m * h);
    }
    // Tile rows so the Q8_K activations (and actq) stay L1-resident while a
    // weight row is applied to several rows. The expert weights are re-read
    // per tile but stay hot in the shared L3.
    const TILE: usize = 64;
    let mut t0 = 0usize;
    while t0 < nrows {
        let t1 = (t0 + TILE).min(nrows);
        for j in 0..ff {
            let grow = std::slice::from_raw_parts(gate.add(j * rb_g), rb_g);
            let urow = std::slice::from_raw_parts(up.add(j * rb_g), rb_g);
            for i in t0..t1 {
                let x = std::slice::from_raw_parts(xqr[i], blocks);
                let g = q6k_q8k_dot_avx2(grow, x);
                let u = q6k_q8k_dot_avx2(urow, x);
                *aptr[i].add(j) = silu(g) * u;
            }
        }
        let qblocks = ff / 256;
        for i in t0..t1 {
            let m = *slots.add(i) as usize;
            Q8KAct::quantize_into(
                std::slice::from_raw_parts(aptr[i], ff),
                std::slice::from_raw_parts_mut(actq.add(m * qblocks), qblocks),
            );
        }
        for j in 0..h {
            let drow = std::slice::from_raw_parts(down.add(j * rb_d), rb_d);
            for i in t0..t1 {
                let m = *slots.add(i) as usize;
                let aq = std::slice::from_raw_parts(actq.add(m * qblocks), qblocks);
                let v = q6k_q8k_dot_avx2(drow, aq);
                *optr[i].add(j) = v;
            }
        }
        t0 = t1;
    }
}

/// Scalar fallback for [`expert_q6k_q8k_rows_avx2`].
unsafe fn expert_q6k_q8k_rows_scalar(
    gate: *const u8,
    up: *const u8,
    down: *const u8,
    h: usize,
    ff: usize,
    xq: *const Q8KBlock,
    xq_stride: usize,
    act: *mut f32,
    out: *mut f32,
    actq: *mut Q8KBlock,
    slots: *const u32,
    row_of_m: *const u32,
    nrows: usize,
) {
    let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
    let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
    let blocks = h / 256;
    let mut xqr: [*const Q8KBlock; 64] = [std::ptr::null(); 64];
    let mut aptr: [*mut f32; 64] = [std::ptr::null_mut(); 64];
    let mut optr: [*mut f32; 64] = [std::ptr::null_mut(); 64];
    for i in 0..nrows {
        let m = *slots.add(i) as usize;
        let r = *row_of_m.add(m) as usize;
        xqr[i] = xq.add(r * xq_stride);
        aptr[i] = act.add(m * ff);
        optr[i] = out.add(m * h);
    }
    for j in 0..ff {
        let grow = std::slice::from_raw_parts(gate.add(j * rb_g), rb_g);
        let urow = std::slice::from_raw_parts(up.add(j * rb_g), rb_g);
        for i in 0..nrows {
            let x = std::slice::from_raw_parts(xqr[i], blocks);
            let g = q6k_q8k_dot_scalar(grow, x);
            let u = q6k_q8k_dot_scalar(urow, x);
            *aptr[i].add(j) = silu(g) * u;
        }
    }
    let qblocks = ff / 256;
    for i in 0..nrows {
        let m = *slots.add(i) as usize;
        Q8KAct::quantize_into(
            std::slice::from_raw_parts(aptr[i], ff),
            std::slice::from_raw_parts_mut(actq.add(m * qblocks), qblocks),
        );
    }
    for j in 0..h {
        let drow = std::slice::from_raw_parts(down.add(j * rb_d), rb_d);
        for i in 0..nrows {
            let m = *slots.add(i) as usize;
            let aq = std::slice::from_raw_parts(actq.add(m * qblocks), qblocks);
            let v = q6k_q8k_dot_scalar(drow, aq);
            *optr[i].add(j) = v;
        }
    }
}

#[inline]
fn sgn(mask: u32, bit: u32) -> f32 {
    if (mask >> bit) & 1 != 0 {
        -1.0
    } else {
        1.0
    }
}

fn iq3xxs_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 98;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let qs = &row[p + 2..p + 66];
        let ss = &row[p + 66..p + 98];
        for sub in 0..8usize {
            let aux = u32::from_le_bytes([
                ss[4 * sub],
                ss[4 * sub + 1],
                ss[4 * sub + 2],
                ss[4 * sub + 3],
            ]);
            let db = d * (0.5 + (aux >> 28) as f32) * 0.5;
            let xb = b * 256 + sub * 32;
            for l in 0..4usize {
                let signs = KSIGNS_IQ2XS[((aux >> (7 * l)) & 127) as usize] as u32;
                let g1 = IQ3XXS_GRID[qs[8 * sub + 2 * l] as usize];
                let g2 = IQ3XXS_GRID[qs[8 * sub + 2 * l + 1] as usize];
                for k in 0..4u32 {
                    let v = ((g1 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(signs, k) * x[xb + 8 * l + k as usize];
                }
                for k in 0..4u32 {
                    let v = ((g2 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(signs, 4 + k) * x[xb + 8 * l + 4 + k as usize];
                }
            }
        }
    }
    out
}

fn iq3s_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 110;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let qs = &row[p + 2..p + 66];
        let qh = &row[p + 66..p + 74];
        let signs_all = &row[p + 74..p + 106];
        let sc = &row[p + 106..p + 110];
        for sub in 0..8usize {
            let sb = sc[sub >> 1] as u32;
            let db = if sub & 1 == 0 {
                d * (1.0 + 2.0 * (sb & 0xF) as f32)
            } else {
                d * (1.0 + 2.0 * (sb >> 4) as f32)
            };
            let xb = b * 256 + sub * 32;
            let q = qh[sub] as u32;
            for l in 0..4u32 {
                let k1 = qs[8 * sub + 2 * l as usize] as u32;
                let k2 = qs[8 * sub + 2 * l as usize + 1] as u32;
                let i1 = (k1 | ((q << (8 - 2 * l)) & 256)) as usize;
                let i2 = (k2 | ((q << (7 - 2 * l)) & 256)) as usize;
                let sg = signs_all[4 * sub + l as usize] as u32;
                let g1 = IQ3S_GRID[i1];
                let g2 = IQ3S_GRID[i2];
                let base = xb + 8 * l as usize;
                for k in 0..4u32 {
                    let v = ((g1 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(sg, k) * x[base + k as usize];
                }
                for k in 0..4u32 {
                    let v = ((g2 >> (8 * k)) & 0xFF) as f32;
                    out += db * v * sgn(sg, 4 + k) * x[base + 4 + k as usize];
                }
            }
        }
    }
    out
}

fn iq4xs_dot(row: &[u8], x: &[f32]) -> f32 {
    let nblocks = x.len() / 256;
    let mut out = 0f32;
    for b in 0..nblocks {
        let p = b * 136;
        let d = f16_to_f32(ld16(row[p..].as_ptr()));
        let sh = ld16(row[p + 2..].as_ptr()) as u32;
        let sl = &row[p + 4..p + 8];
        let qs = &row[p + 8..p + 136];
        for sub in 0..8usize {
            let slb = sl[sub >> 1] as u32;
            let ls = ((slb >> (4 * (sub & 1))) & 0xF) | (((sh >> (2 * sub)) & 3) << 4);
            let dl = d * (ls as i32 - 32) as f32;
            let xb = b * 256 + sub * 32;
            let q = &qs[16 * sub..16 * sub + 16];
            for pass in 0..2usize {
                for g in 0..4usize {
                    for k in 0..4usize {
                        let byte = q[g * 4 + k];
                        let nib = if pass == 0 { byte & 0xF } else { byte >> 4 };
                        let kv = KVALUES_IQ4NL[nib as usize] as f32;
                        out += dl * kv * x[xb + pass * 16 + g * 4 + k];
                    }
                }
            }
        }
    }
    out
}

#[inline]
fn dot_row(ty: GgmlType, row: &[u8], x: &[f32]) -> f32 {
    match ty {
        GgmlType::Q4_K => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return unsafe { q4k_dot_avx2(row, x) };
                }
            }
            q4k_dot_scalar(row, x)
        }
        GgmlType::Q6_K => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return unsafe { q6k_dot_avx2(row, x) };
                }
            }
            q6k_dot_scalar(row, x)
        }
        GgmlType::IQ3_XXS => iq3xxs_dot(row, x),
        GgmlType::IQ3_S => iq3s_dot(row, x),
        GgmlType::IQ4_XS => iq4xs_dot(row, x),
        _ => 0.0,
    }
}

/// One row-range task of an expert FFN. GateUp computes
/// act[r] = silu(W_gate[r] . x) * (W_up[r] . x); Down computes
/// out[r] = W_down[r] . act. Splitting rows lets one/two missed experts per
/// layer use the whole CPU pool.
///
/// Recommended job split for the Q6_K x Q8_K variants (`GateUpQ6KQ8` /
/// `DownQ6KQ8`): [`Q6K_Q8K_CHUNKS`] row chunks per expert per stage — 128
/// gate/up rows and 512 down rows at Qwen4 geometry. Four chunks saturate this
/// box's DRAM read ceiling (~33 GB/s at 8 threads) with fewer worker wakeups
/// than one job per pool thread, so per-expert latency is lowest at 4 chunks
/// (bench: 0.093 ms seq / 0.079 ms layer-batched at 8 threads; 4-thread pool
/// 0.093 / 0.074 ms). The f32 variants are compute-bound and want one chunk
/// per thread.
pub const Q6K_Q8K_CHUNKS: usize = 4;

/// Chunk count for `CpuTask::ExpertQ6KQ8` (fused gate/up + down per layer):
/// largest divisor of `threads` that is `<= threads / nm`, so an expert's
/// `chunks` tasks are dispatched to distinct workers in the same round-robin
/// wave and the in-task barrier cannot deadlock. For 8 threads: nm=1→8,
/// nm=2→4, nm=3→2, nm=4→2, nm=5..8→1. Larger `nm` falls back to whole-expert
/// tasks (barrier target 1). `nm` may exceed `threads` safely (chunks=1).
pub fn q6k_fused_chunks(threads: usize, nm: usize) -> usize {
    if threads == 0 || nm == 0 {
        return 1;
    }
    let target = (threads / nm).max(1);
    (1..=target)
        .filter(|c| threads % c == 0)
        .max()
        .unwrap_or(1)
}

pub enum CpuTask {
    GateUp {
        gate: *const u8,
        up: *const u8,
        gate_ty: GgmlType,
        up_ty: GgmlType,
        h: u32,
        x: *const f32,
        act: *mut f32,
        row_start: u32,
        row_end: u32,
    },
    Down {
        down: *const u8,
        down_ty: GgmlType,
        ff: u32,
        act: *const f32,
        out: *mut f32,
        row_start: u32,
        row_end: u32,
    },
    /// Q6_K gate+up using a Q8_K-quantized input shared across rows. `xq`
    /// points to `h / 256` [`Q8KBlock`]s (from [`Q8KAct::as_ptr`]); quantize
    /// `x` once per FFN/layer and reuse it for every missed expert. Both
    /// matrices must be Q6_K (see [`expert_supported`] / `row_bytes`).
    GateUpQ6KQ8 {
        gate: *const u8,
        up: *const u8,
        h: u32,
        xq: *const Q8KBlock,
        act: *mut f32,
        row_start: u32,
        row_end: u32,
    },
    /// Q6_K down using a Q8_K-quantized `act` (`actq` points to `ff / 256`
    /// [`Q8KBlock`]s). `down` must be Q6_K. Quantize `act` once per expert
    /// after the gate+up stage.
    DownQ6KQ8 {
        down: *const u8,
        ff: u32,
        actq: *const Q8KBlock,
        out: *mut f32,
        row_start: u32,
        row_end: u32,
    },
    /// Fused single-stage Q6_K expert FFN for small-batch layers: computes a
    /// slice of gate/up rows, spin-synchronizes with the other `chunks` tasks
    /// of the same expert on `barrier`, quantizes this expert's `act` to Q8_K,
    /// then computes a slice of down rows. One submit + one pool wait per
    /// layer instead of two (the old GateUp -> host wait -> Down pattern).
    ///
    /// Caller contract: `barrier` points at a fresh `AtomicUsize` (0) used for
    /// exactly one expert in one layer; exactly `chunks` tasks reference it
    /// (all with disjoint gate/up and down row ranges); `chunks` divides the
    /// pool's thread count (use [`q6k_fused_chunks`]). `xq`/`act`/`out` stay
    /// alive until the pool wait. `act` is this expert's `ff`-value f32 buffer.
    ExpertQ6KQ8 {
        gate: *const u8,
        up: *const u8,
        down: *const u8,
        h: u32,
        ff: u32,
        xq: *const Q8KBlock,
        act: *mut f32,
        out: *mut f32,
        gate_row_start: u32,
        gate_row_end: u32,
        down_row_start: u32,
        down_row_end: u32,
        barrier: *const AtomicUsize,
        chunks: u32,
    },
    /// Multi-row Q6_K expert FFN for batch prefill: one task per **unique**
    /// expert, reusing each weight row across all rows that selected it.
    /// `slots[i]` is the global output slot for row i, `row_of_m[slot]` the
    /// source row; `xq` is flat `[rows][h/256]` Q8_K blocks and `act`/`out`
    /// are flat `[n_slots][ff]` / `[n_slots][hidden]`. All rows of one expert
    /// are processed with the weight row loaded once, so DRAM traffic scales
    /// with unique experts rather than selections.
    ExpertQ6KQ8Rows {
        gate: *const u8,
        up: *const u8,
        down: *const u8,
        h: u32,
        ff: u32,
        xq: *const Q8KBlock,
        xq_stride: u32,
        act: *mut f32,
        out: *mut f32,
        /// Per-slot Q8_K-quantized `act` scratch (`[n_slots][ff/256]`),
        /// caller-owned; avoids per-row heap allocation in the worker.
        actq: *mut Q8KBlock,
        slots: *const u32,
        row_of_m: *const u32,
        nrows: u32,
        n_slots: u32,
    },
}
unsafe impl Send for CpuTask {}

#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

unsafe fn run_task(t: &CpuTask) {
    match t {
        CpuTask::GateUp {
            gate,
            up,
            gate_ty,
            up_ty,
            h,
            x,
            act,
            row_start,
            row_end,
        } => {
            let xv = std::slice::from_raw_parts(*x, *h as usize);
            let rb_g = row_bytes(*gate_ty, *h);
            let rb_u = row_bytes(*up_ty, *h);
            for r in *row_start..*row_end {
                let g_row = std::slice::from_raw_parts(gate.add(r as usize * rb_g), rb_g);
                let u_row = std::slice::from_raw_parts(up.add(r as usize * rb_u), rb_u);
                let g = dot_row(*gate_ty, g_row, xv);
                let u = dot_row(*up_ty, u_row, xv);
                *act.add(r as usize) = silu(g) * u;
            }
        }
        CpuTask::Down {
            down,
            down_ty,
            ff,
            act,
            out,
            row_start,
            row_end,
        } => {
            let av = std::slice::from_raw_parts(*act, *ff as usize);
            let rb_d = row_bytes(*down_ty, *ff);
            for r in *row_start..*row_end {
                let d_row = std::slice::from_raw_parts(down.add(r as usize * rb_d), rb_d);
                *out.add(r as usize) = dot_row(*down_ty, d_row, av);
            }
        }
        CpuTask::GateUpQ6KQ8 {
            gate,
            up,
            h,
            xq,
            act,
            row_start,
            row_end,
        } => {
            let h = *h as usize;
            let nb = h / 256;
            // SAFETY: caller guarantees `xq` points at `nb` valid Q8KBlocks
            // and `gate`/`up` at `h/256*210` bytes per row.
            let xq = std::slice::from_raw_parts(*xq, nb);
            if q6k_q8k_avx2_available() {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gateup_q6k_q8k_rows_avx2(
                        *gate,
                        *up,
                        h,
                        xq,
                        *act,
                        *row_start as usize,
                        *row_end as usize,
                    );
                }
            } else {
                unsafe {
                    gateup_q6k_q8k_rows_scalar(
                        *gate,
                        *up,
                        h,
                        xq,
                        *act,
                        *row_start as usize,
                        *row_end as usize,
                    );
                }
            }
        }
        CpuTask::DownQ6KQ8 {
            down,
            ff,
            actq,
            out,
            row_start,
            row_end,
        } => {
            let ff = *ff as usize;
            let nb = ff / 256;
            // SAFETY: caller guarantees `actq` points at `nb` valid Q8KBlocks
            // and `down` at `ff/256*210` bytes per row.
            let aq = std::slice::from_raw_parts(*actq, nb);
            if q6k_q8k_avx2_available() {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    down_q6k_q8k_rows_avx2(
                        *down,
                        ff,
                        aq,
                        *out,
                        *row_start as usize,
                        *row_end as usize,
                    );
                }
            } else {
                unsafe {
                    down_q6k_q8k_rows_scalar(
                        *down,
                        ff,
                        aq,
                        *out,
                        *row_start as usize,
                        *row_end as usize,
                    );
                }
            }
        }
        CpuTask::ExpertQ6KQ8 {
            gate,
            up,
            down,
            h,
            ff,
            xq,
            act,
            out,
            gate_row_start,
            gate_row_end,
            down_row_start,
            down_row_end,
            barrier,
            chunks,
        } => {
            let h = *h as usize;
            let ff = *ff as usize;
            let xq = std::slice::from_raw_parts(*xq, h / 256);
            let g0 = *gate_row_start as usize;
            let g1 = *gate_row_end as usize;
            let d0 = *down_row_start as usize;
            let d1 = *down_row_end as usize;
            // SAFETY: caller guarantees gate/up/down row ranges are valid and
            // disjoint across the `chunks` tasks of this expert; act is an
            // ff-element f32 buffer shared by those tasks (raw-pointer writes
            // only, no &mut aliasing).
            if q6k_q8k_avx2_available() {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    gateup_q6k_q8k_rows_avx2(*gate, *up, h, xq, *act, g0, g1);
                }
            } else {
                unsafe {
                    gateup_q6k_q8k_rows_scalar(*gate, *up, h, xq, *act, g0, g1);
                }
            }
            // In-task barrier: all `chunks` tasks of this expert must finish
            // writing act before anyone quantizes it for down. The barrier
            // target is per-expert, so different experts never wait on each
            // other; `q6k_fused_chunks` keeps a task's peers in the same
            // dispatch wave, so this cannot deadlock.
            let b: &AtomicUsize = unsafe { &**barrier };
            b.fetch_add(1, Ordering::AcqRel);
            let target = *chunks as usize;
            // A pure spin barrier can starve a worker that has not been
            // scheduled yet (Windows can delay its wakeup by a quantum while
            // 7 peers burn all cores); yield after a short spin so the laggard
            // runs and releases everyone.
            let mut spins = 0u32;
            while b.load(Ordering::Acquire) < target {
                std::hint::spin_loop();
                spins = spins.wrapping_add(1);
                if spins & 255 == 0 {
                    std::thread::yield_now();
                }
            }
            let act_ref = std::slice::from_raw_parts(*act, ff);
            let aq = Q8KAct::quantize(act_ref);
            if q6k_q8k_avx2_available() {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    down_q6k_q8k_rows_avx2(*down, ff, aq.blocks(), *out, d0, d1);
                }
            } else {
                unsafe {
                    down_q6k_q8k_rows_scalar(*down, ff, aq.blocks(), *out, d0, d1);
                }
            }
        }
        CpuTask::ExpertQ6KQ8Rows {
            gate,
            up,
            down,
            h,
            ff,
            xq,
            xq_stride,
            act,
            out,
            actq,
            slots,
            row_of_m,
            nrows,
            n_slots,
        } => {
            let hidden = *h as usize;
            let ff = *ff as usize;
            let nrows = *nrows as usize;
            let stride = *xq_stride as usize;
            #[cfg(target_arch = "x86_64")]
            {
            if q6k_q8k_avx2_available() {
                unsafe {
                    expert_q6k_q8k_rows_avx2(
            *gate, *up, *down, hidden, ff, *xq, stride, *act, *out, *actq, *slots, *row_of_m,
            nrows,
                    );
                }
            } else {
                unsafe {
                    expert_q6k_q8k_rows_scalar(
            *gate, *up, *down, hidden, ff, *xq, stride, *act, *out, *actq, *slots, *row_of_m,
            nrows,
                    );
                }
            }
            }
            #[cfg(not(target_arch = "x86_64"))]
            unsafe {
                expert_q6k_q8k_rows_scalar(
            *gate, *up, *down, hidden, ff, *xq, stride, *act, *out, *actq, *slots, *row_of_m,
            nrows,
                );
            }
        }
    }
}

enum Msg {
    Job(CpuTask, Sender<()>),
    Quit,
}

/// Persistent worker pool (threads spawned once per MoeEngine). Each worker has
/// its own channel so all workers can wait concurrently; jobs are assigned
/// round-robin across workers (tasks are row chunks of similar cost).
pub struct CpuPool {
    senders: Vec<Sender<Msg>>,
    done_tx: Sender<()>,
    done_rx: Receiver<()>,
    handles: Vec<JoinHandle<()>>,
}

impl CpuPool {
    pub fn new(threads: usize) -> Result<Self, String> {
        let n = threads.max(1);
        let mut senders = Vec::with_capacity(n);
        let mut handles = Vec::with_capacity(n);
        let (done_tx, done_rx) = channel::<()>();
        for t in 0..n {
            let (tx, rx) = channel::<Msg>();
            let done = done_tx.clone();
            // Optional idle spin window (microseconds): after finishing a job,
            // keep polling the channel this long before blocking, so the next
            // stage/layer's jobs don't pay an OS wakeup. 0 = block immediately.
            let spin_us: u64 = std::env::var("INF_CPU_SHARE_SPIN_US")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            let h = std::thread::Builder::new()
                .name(format!("inferdna2-cpu-share-{t}"))
                .spawn(move || loop {
                    let msg = if spin_us == 0 {
                        rx.recv().ok()
                    } else {
                        let deadline =
                            std::time::Instant::now() + std::time::Duration::from_micros(spin_us);
                        let mut spins = 0u32;
                        loop {
                            match rx.try_recv() {
                                Ok(m) => break Some(m),
                                Err(std::sync::mpsc::TryRecvError::Disconnected) => break None,
                                Err(std::sync::mpsc::TryRecvError::Empty) => {
                                    spins = spins.wrapping_add(1);
                                    if spins & 63 == 0 && std::time::Instant::now() >= deadline {
                                        break rx.recv().ok();
                                    }
                                    std::hint::spin_loop();
                                }
                            }
                        }
                    };
                    let msg = match msg {
                        Some(m) => m,
                        None => break,
                    };
                    match msg {
                        Msg::Job(job, done) => {
                            unsafe { run_task(&job) };
                            let _ = done.send(());
                        }
                        Msg::Quit => break,
                    }
                })
                .map_err(|e| format!("cpu-share thread spawn: {e}"))?;
            senders.push(tx);
            handles.push(h);
        }
        Ok(Self {
            senders,
            done_tx,
            done_rx,
            handles,
        })
    }

    pub fn threads(&self) -> usize {
        self.handles.len()
    }

    /// Enqueue all jobs without waiting; returns the number of jobs submitted
    /// (must be passed to `wait`). Lets the caller overlap CPU expert work with
    /// GPU work between `submit` and `wait`.
    pub fn submit(&mut self, jobs: Vec<CpuTask>) -> usize {
        let n = jobs.len();
        if n == 0 || self.senders.is_empty() {
            return 0;
        }
        let w = self.senders.len();
        let mut sent = 0usize;
        for (i, j) in jobs.into_iter().enumerate() {
            if self.senders[i % w]
                .send(Msg::Job(j, self.done_tx.clone()))
                .is_err()
            {
                break;
            }
            sent += 1;
        }
        sent
    }

    /// Wait for `n` previously submitted jobs to finish.
    pub fn wait(&mut self, n: usize) {
        for _ in 0..n {
            if self.done_rx.recv().is_err() {
                break;
            }
        }
    }

    /// Run all jobs to completion; each job writes its own `out` slice.
    pub fn run(&mut self, jobs: Vec<CpuTask>) {
        let n = self.submit(jobs);
        self.wait(n);
    }
}

impl Drop for CpuPool {
    fn drop(&mut self) {
        for tx in self.senders.drain(..) {
            let _ = tx.send(Msg::Quit);
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 33) as u8
    }

    #[test]
    fn q4k_avx2_matches_scalar() {
        let mut seed = 0x1234_5678u64;
        let n = 2 * 256;
        let mut row = vec![0u8; (n / 256) * 144];
        for b in 0..(n / 256) {
            let p = b * 144;
            row[p..p + 2].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
            row[p + 2..p + 4].copy_from_slice(&0x3800u16.to_le_bytes()); // dmin = 0.5
            for i in p + 4..p + 144 {
                row[i] = lcg(&mut seed);
            }
        }
        let x: Vec<f32> = (0..n).map(|_| (lcg(&mut seed) as f32 / 255.0) - 0.5).collect();
        let s = q4k_dot_scalar(&row, &x);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let v = unsafe { q4k_dot_avx2(&row, &x) };
                assert!((s - v).abs() <= 1e-2 * s.abs().max(1.0), "s={s} v={v}");
            }
        }
    }

    #[test]
    fn q6k_avx2_matches_scalar() {
        let mut seed = 0x9abc_def0u64;
        let n = 2 * 256;
        let mut row = vec![0u8; (n / 256) * 210];
        for b in 0..(n / 256) {
            let p = b * 210;
            row[p + 208..p + 210].copy_from_slice(&0x3c00u16.to_le_bytes()); // d = 1.0
            for i in p..p + 208 {
                row[i] = lcg(&mut seed);
            }
            // keep scales small so values stay in a sane range
            for i in p + 192..p + 208 {
                row[i] = ((lcg(&mut seed) % 9) as i8 - 4) as u8;
            }
        }
        let x: Vec<f32> = (0..n).map(|_| (lcg(&mut seed) as f32 / 255.0) - 0.5).collect();
        let s = q6k_dot_scalar(&row, &x);
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                let v = unsafe { q6k_dot_avx2(&row, &x) };
                assert!((s - v).abs() <= 1e-2 * s.abs().max(1.0), "s={s} v={v}");
            }
        }
    }

    /// Microbenchmark: Q6_K routed-expert FFN (512x2048 gate+up, 2048x512 down)
    /// through the persistent CPU pool. Run with:
    /// `cargo test --release -p inferdna2-engine bench_q6k_cpu_pool -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_q6k_cpu_pool() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let nexp: usize = std::env::var("INF_CPU_SHARE_BENCH_EXPERTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64usize);
        let mut gate = vec![0x11u8; nexp * ff * rb_g];
        let mut up = vec![0x22u8; nexp * ff * rb_g];
        let mut down = vec![0x33u8; nexp * h * rb_d];
        for e in 0..nexp {
            gate[e * ff * rb_g] = (e & 0xFF) as u8;
            up[e * ff * rb_g] = (e & 0x7F) as u8;
            down[e * h * rb_d] = (e & 0x3F) as u8;
        }
        let x = vec![0.01f32; h];
        let mut act = vec![0f32; ff];
        let mut out = vec![0f32; h];
        let threads = std::env::var("INF_CPU_SHARE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        let mut pool = CpuPool::new(threads).unwrap();
        let run_one = |pool: &mut CpuPool, e: usize, act: &mut [f32], out: &mut [f32]| {
            let gate = &gate[e * ff * rb_g..(e + 1) * ff * rb_g];
            let up = &up[e * ff * rb_g..(e + 1) * ff * rb_g];
            let down = &down[e * h * rb_d..(e + 1) * h * rb_d];
            let mut jobs = Vec::new();
            let rows_per = ff / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    ff as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::GateUp {
                    gate: gate.as_ptr(),
                    up: up.as_ptr(),
                    gate_ty: GgmlType::Q6_K,
                    up_ty: GgmlType::Q6_K,
                    h: h as u32,
                    x: x.as_ptr(),
                    act: act.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
            let mut jobs = Vec::new();
            let rows_per = h / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    h as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::Down {
                    down: down.as_ptr(),
                    down_ty: GgmlType::Q6_K,
                    ff: ff as u32,
                    act: act.as_ptr(),
                    out: out.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
        };
        for e in 0..2.min(nexp) {
            run_one(&mut pool, e, &mut act, &mut out);
        }
        let reps = 3usize;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            for e in 0..nexp {
                run_one(&mut pool, e, &mut act, &mut out);
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0 / (reps * nexp) as f64;
        eprintln!(
            "[cpu-share bench] threads={threads} nexp={nexp} expert(ffn)={ms:.3} ms -> 105 experts/token={:.1} ms, 320 experts/token={:.1} ms (act[0]={}, out[0]={})",
            ms * 105.0,
            ms * 320.0,
            act[0],
            out[0]
        );
    }

    // ------------------------------------------------------ Q6_K x Q8_K tests

    fn lcg_f32(seed: &mut u64) -> f32 {
        let hi = lcg(seed) as u16;
        let lo = lcg(seed) as u16;
        ((hi << 8) | lo) as f32 / 32768.0 - 1.0
    }

    fn rand_f32(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| scale * lcg_f32(seed)).collect()
    }

    /// Sum of 4 uniforms scaled to unit variance (Gaussian-ish).
    fn lcg_gauss(seed: &mut u64) -> f32 {
        (lcg_f32(seed) + lcg_f32(seed) + lcg_f32(seed) + lcg_f32(seed)) * 1.732
    }

    fn rand_gauss(seed: &mut u64, n: usize, std: f32) -> Vec<f32> {
        (0..n).map(|_| std * lcg_gauss(seed)).collect()
    }

    /// f32 -> f16 round-to-nearest-even (for building realistic Q6_K blocks).
    fn f32_to_f16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32;
        let mant = bits & 0x007f_ffff;
        if exp == 0xff {
            return sign | 0x7c00 | ((mant >> 13) as u16).min(0x3ff);
        }
        let e = exp - 127 + 15;
        if e <= 0 {
            if e < -10 {
                return sign;
            }
            let m = (mant | 0x0080_0000) >> (1 - e + 13);
            return sign | (m as u16);
        }
        if e >= 31 {
            return sign | 0x7c00;
        }
        let mut m = mant >> 13;
        let rem = mant & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) != 0) {
            m += 1;
        }
        let mut e = e;
        if m == 0x400 {
            m = 0;
            e += 1;
        }
        if e >= 31 {
            return sign | 0x7c00;
        }
        sign | ((e as u16) << 10) | (m as u16)
    }

    /// Build Q6_K rows from Gaussian weights with a simple real quantizer:
    /// per-16-group amax scale, one f16 super-block d, 6-bit packed quants.
    /// This gives realistic weight/scale magnitudes (unlike raw random bytes).
    fn rand_q6k_rows_quant(seed: &mut u64, rows: usize, h: usize, sigma: f32) -> Vec<u8> {
        let nb = h / 256;
        let rb = nb * 210;
        let mut out = vec![0u8; rows * rb];
        for r in 0..rows {
            let w = rand_gauss(seed, h, sigma);
            for blk in 0..nb {
                let p = r * rb + blk * 210;
                let wb = &w[blk * 256..(blk + 1) * 256];
                let mut amax = 0f32;
                for g in 0..16 {
                    let a = wb[g * 16..(g + 1) * 16]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0f32, f32::max);
                    amax = amax.max(a);
                }
                let d16 = f32_to_f16((amax / (31.0 * 127.0)).max(1e-8));
                let d = f16_to_f32(d16);
                out[p + 208..p + 210].copy_from_slice(&d16.to_le_bytes());
                let mut sc = [0i8; 16];
                for g in 0..16 {
                    let amax_g = wb[g * 16..(g + 1) * 16]
                        .iter()
                        .map(|v| v.abs())
                        .fold(0f32, f32::max);
                    let s = if d > 0.0 {
                        (amax_g / (31.0 * d)).round().clamp(0.0, 127.0) as i32
                    } else {
                        0
                    };
                    sc[g] = s as i8;
                    out[p + 192 + g] = sc[g] as u8;
                }
                let mut q = [0u8; 256];
                for g in 0..16 {
                    let denom = d * sc[g] as f32;
                    for j in 0..16 {
                        let idx = g * 16 + j;
                        let v = if denom != 0.0 {
                            (wb[idx] / denom).round() + 32.0
                        } else {
                            32.0
                        };
                        q[idx] = v.clamp(0.0, 63.0) as u8;
                    }
                }
                for n in 0..2usize {
                    for l in 0..32usize {
                        let q1 = q[n * 128 + l];
                        let q2 = q[n * 128 + l + 32];
                        let q3 = q[n * 128 + l + 64];
                        let q4 = q[n * 128 + l + 96];
                        out[p + n * 64 + l] = (q1 & 0xF) | ((q3 & 0xF) << 4);
                        out[p + n * 64 + l + 32] = (q2 & 0xF) | ((q4 & 0xF) << 4);
                        out[p + 128 + n * 32 + l] = ((q1 >> 4) & 3)
                            | (((q2 >> 4) & 3) << 2)
                            | (((q3 >> 4) & 3) << 4)
                            | (((q4 >> 4) & 3) << 6);
                    }
                }
            }
        }
        out
    }

    /// Random Q6_K rows with a realistic-ish block scale (f16 d ~ 0.001..0.004)
    /// and super-block scales in -20..20. Used for numeric parity tests.
    fn rand_q6k_rows(seed: &mut u64, rows: usize, h: usize) -> Vec<u8> {
        let nb = h / 256;
        let rb = nb * 210;
        let mut v = vec![0u8; rows * rb];
        for r in 0..rows {
            for b in 0..nb {
                let p = r * rb + b * 210;
                let dbits = 0x1600u16 + (lcg(seed) as u16 % 0x0600);
                v[p + 208..p + 210].copy_from_slice(&dbits.to_le_bytes());
                for i in p..p + 208 {
                    v[i] = lcg(seed);
                }
                for i in p + 192..p + 208 {
                    v[i] = ((lcg(seed) as i32 % 41) - 20) as i8 as u8;
                }
            }
        }
        v
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max)
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f32 {
        let (mut num, mut den) = (0f64, 0f64);
        for (x, y) in a.iter().zip(b) {
            let d = (*x as f64) - (*y as f64);
            num += d * d;
            den += (*x as f64) * (*x as f64);
        }
        (num / den.max(1e-30)).sqrt() as f32
    }

    /// Max relative error restricted to entries that carry at least 10% of the
    /// vector's peak magnitude (near-zero entries make pointwise rel useless).
    fn max_rel_strong(a: &[f32], b: &[f32]) -> f32 {
        let peak = a.iter().map(|x| x.abs()).fold(0f32, f32::max);
        let floor = 0.1 * peak;
        a.iter()
            .zip(b)
            .filter(|(x, _)| x.abs() >= floor && floor > 0.0)
            .map(|(x, y)| (x - y).abs() / x.abs())
            .fold(0f32, f32::max)
    }

    /// Old f32 AVX2/scalar dot with a runtime feature check (test helper).
    fn old_q6k_dot(row: &[u8], x: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                return unsafe { q6k_dot_avx2(row, x) };
            }
        }
        q6k_dot_scalar(row, x)
    }

    #[test]
    fn q8k_quantize_roundtrip() {
        let mut seed = 0x5eed_1234_u64;
        for n in [256usize, 512, 2048] {
            let x = rand_f32(&mut seed, n, 2.0);
            let q = Q8KAct::quantize(&x);
            assert_eq!(q.dim(), n);
            assert_eq!(q.blocks().len(), n / 256);
            let mut dq = vec![0f32; n];
            q.dequant(&mut dq);
            for b in 0..n / 256 {
                let xb = &x[b * 256..(b + 1) * 256];
                let peak = xb.iter().map(|v| v.abs()).fold(0f32, f32::max);
                let step = peak / 127.0;
                for j in 0..256 {
                    let err = (xb[j] - dq[b * 256 + j]).abs();
                    assert!(
                        err <= 0.5 * step + 1e-5 * peak,
                        "n={n} b={b} j={j} x={} dq={} err={err} step={step}",
                        xb[j],
                        dq[b * 256 + j]
                    );
                }
            }
        }
        // All-zero block: d=0, qs=0, bsums=0, dequantizes to zeros.
        let z = vec![0f32; 512];
        let qz = Q8KAct::quantize(&z);
        assert!(qz.blocks().iter().all(|b| b.d == 0.0 && b.qs.iter().all(|&q| q == 0)));
        let mut dz = vec![1f32; 512];
        qz.dequant(&mut dz);
        assert!(dz.iter().all(|&v| v == 0.0));

        // Constant block: max = 1 -> iscale = -127, every q = -127, bsums =
        // 16*-127 = -2032, d = 1/-127 (llama.cpp Q8_K convention: positive
        // values map to negative quants and d is negative).
        let c = vec![1.0f32; 256];
        let qc = Q8KAct::quantize(&c);
        let b = &qc.blocks()[0];
        assert_eq!(b.d, 1.0f32 / -127.0f32);
        assert!(b.qs.iter().all(|&q| q == -127));
        assert!(b.bsums.iter().all(|&s| s == -2032));
        let mut dc = vec![0f32; 256];
        qc.dequant(&mut dc);
        assert!(dc.iter().all(|&v| (v - 1.0).abs() < 1e-6));
    }

    #[test]
    fn q6k_q8k_avx2_matches_scalar() {
        let mut seed = 0x0bad_f00d_u64;
        let mut worst_int = 0f32;
        let mut worst_f32 = 0f32;
        for &n in &[256usize, 512, 2048] {
            let rows = rand_q6k_rows(&mut seed, 6, n);
            let rb = row_bytes(GgmlType::Q6_K, n as u32);
            let x = rand_f32(&mut seed, n, 2.0);
            let xq = Q8KAct::quantize(&x);
            let mut xdq = vec![0f32; n];
            xq.dequant(&mut xdq);
            for r in 0..6 {
                let row = &rows[r * rb..(r + 1) * rb];
                let s = q6k_q8k_dot_scalar(row, xq.blocks());
                // Integer kernel vs f32 Q6_K dot on the dequantized Q8_K values:
                // both see identical inputs, so they must agree to float rounding.
                let f = q6k_dot_scalar(row, &xdq);
                let e_f32 = (s - f).abs() / f.abs().max(1e-3);
                worst_f32 = worst_f32.max(e_f32);
                assert!(
                    e_f32 <= 2e-5,
                    "n={n} r={r}: q8k_scalar={s} f32_on_dequant={f} rel={e_f32}"
                );
                #[cfg(target_arch = "x86_64")]
                if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                    let v = unsafe { q6k_q8k_dot_avx2(row, xq.blocks()) };
                    let e = (s - v).abs() / s.abs().max(1e-3);
                    worst_int = worst_int.max(e);
                    assert!(e <= 2e-5, "n={n} r={r}: scalar={s} avx2={v} rel={e}");
                }
            }
        }
        eprintln!(
            "[q6k_q8k test] avx2-vs-scalar max rel={worst_int:.3e}; q8k-integer-vs-f32-on-dequant max rel={worst_f32:.3e}"
        );
    }

    /// Full Q6_K expert FFN (gate+up -> SiLU -> down) on realistic pseudo-random
    /// rows (Gaussian weights quantized to Q6_K, Gaussian-ish activations):
    /// new integer path (Q8_K activation, through CpuPool tasks) vs existing
    /// f32 AVX2 path. Prints overall and per-source (x quant / act quant) error.
    #[test]
    fn q6k_q8k_ffn_matches_f32() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let mut seed = 0x1234_abcd_u64;
        let gate = rand_q6k_rows_quant(&mut seed, ff, h, 0.02);
        let up = rand_q6k_rows_quant(&mut seed, ff, h, 0.02);
        let down = rand_q6k_rows_quant(&mut seed, h, ff, 0.02);
        let x = rand_gauss(&mut seed, h, 1.0);
        let threads = 4usize;

        // Old f32 path: row chunks through CpuPool using existing variants.
        let mut pool = CpuPool::new(threads).unwrap();
        let mut act_old = vec![0f32; ff];
        let mut out_old = vec![0f32; h];
        {
            let mut jobs = Vec::new();
            let rows_per = ff / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    ff as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::GateUp {
                    gate: gate.as_ptr(),
                    up: up.as_ptr(),
                    gate_ty: GgmlType::Q6_K,
                    up_ty: GgmlType::Q6_K,
                    h: h as u32,
                    x: x.as_ptr(),
                    act: act_old.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
            let mut jobs = Vec::new();
            let rows_per = h / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    h as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::Down {
                    down: down.as_ptr(),
                    down_ty: GgmlType::Q6_K,
                    ff: ff as u32,
                    act: act_old.as_ptr(),
                    out: out_old.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
        }

        // New Q8_K integer path through CpuPool.
        let xq = Q8KAct::quantize(&x);
        let mut act_new = vec![0f32; ff];
        let mut out_new = vec![0f32; h];
        {
            let mut jobs = Vec::new();
            let rows_per = ff / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    ff as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::GateUpQ6KQ8 {
                    gate: gate.as_ptr(),
                    up: up.as_ptr(),
                    h: h as u32,
                    xq: xq.as_ptr(),
                    act: act_new.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
            let actq = Q8KAct::quantize(&act_new);
            let mut jobs = Vec::new();
            let rows_per = h / threads;
            for t in 0..threads {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == threads {
                    h as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::DownQ6KQ8 {
                    down: down.as_ptr(),
                    ff: ff as u32,
                    actq: actq.as_ptr(),
                    out: out_new.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
            pool.run(jobs);
        }

        // Also compare the pooled integer result against the scalar Q8_K
        // reference row by row (should match to f32 rounding).
        let act_ref: Vec<f32> = (0..ff)
            .map(|r| {
                let g = q6k_q8k_dot_scalar(&gate[r * rb_g..(r + 1) * rb_g], xq.blocks());
                let u = q6k_q8k_dot_scalar(&up[r * rb_g..(r + 1) * rb_g], xq.blocks());
                silu(g) * u
            })
            .collect();
        let actq_ref = Q8KAct::quantize(&act_ref);
        let out_ref: Vec<f32> = (0..h)
            .map(|r| q6k_q8k_dot_scalar(&down[r * rb_d..(r + 1) * rb_d], actq_ref.blocks()))
            .collect();
        let pool_vs_scalar_out = max_abs_diff(&out_new, &out_ref);
        let pool_vs_scalar_act = max_abs_diff(&act_new, &act_ref);

        // Isolate the two Q8_K approximation sources on top of the f32 path:
        // (a) x quantized for gate/up only (down on f32 act);
        let out_xq: Vec<f32> = (0..h)
            .map(|r| q6k_dot_scalar(&down[r * rb_d..(r + 1) * rb_d], &act_new))
            .collect();
        // (b) act quantized for down only (gate/up on f32 x).
        let actq_old = Q8KAct::quantize(&act_old);
        let out_aq: Vec<f32> = (0..h)
            .map(|r| q6k_q8k_dot_scalar(&down[r * rb_d..(r + 1) * rb_d], actq_old.blocks()))
            .collect();

        let act_abs = max_abs_diff(&act_old, &act_new);
        let act_rel = rel_l2(&act_old, &act_new);
        let act_srel = max_rel_strong(&act_old, &act_new);
        let out_abs = max_abs_diff(&out_old, &out_new);
        let out_rel = rel_l2(&out_old, &out_new);
        let out_srel = max_rel_strong(&out_old, &out_new);
        eprintln!(
            "[q6k_q8k ffn] act: max_abs={act_abs:.4e} rel_l2={act_rel:.3e} max_rel(|x|>=0.1peak)={act_srel:.3e} | \
             out: max_abs={out_abs:.4e} rel_l2={out_rel:.3e} max_rel(|x|>=0.1peak)={out_srel:.3e} | \
             pool-vs-scalar: act_max_abs={pool_vs_scalar_act:.3e} out_max_abs={pool_vs_scalar_out:.3e}"
        );
        eprintln!(
            "[q6k_q8k ffn] source split: x-quant-only out rel_l2={:.3e} max_abs={:.4e}; act-quant-only out rel_l2={:.3e} max_abs={:.4e}; full rel_l2={out_rel:.3e}",
            rel_l2(&out_old, &out_xq),
            max_abs_diff(&out_old, &out_xq),
            rel_l2(&out_old, &out_aq),
            max_abs_diff(&out_old, &out_aq),
        );
        assert!(
            out_rel <= 2e-2,
            "Q8_K activation error too large: out rel_l2={out_rel}"
        );
        assert!(
            pool_vs_scalar_out <= 1e-3 * out_ref.iter().map(|v| v.abs()).fold(1f32, f32::max),
            "pooled AVX2 vs scalar Q8_K mismatch: {pool_vs_scalar_out}"
        );
    }

    /// Bench: old f32 vs new Q6_K x Q8_K expert FFN on >L3 buffers.
    /// `cargo test --release -p inferdna2-engine bench_q6k_q8k_cpu_pool -- --ignored --nocapture`
    /// Env: INF_CPU_SHARE_THREADS (default 8), INF_CPU_SHARE_BENCH_EXPERTS
    /// (default 64), INF_CPU_SHARE_BENCH_ROUNDS (default 5).
    /// Modes: per-expert sequential (same shape as bench_q6k_cpu_pool: two
    /// pool.run barriers per expert) and layer-batched (all experts' gate+up in
    /// one pool.run, then all down in one pool.run, as a real layer does).
    #[test]
    #[ignore]
    fn bench_q6k_q8k_cpu_pool() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let nexp: usize = std::env::var("INF_CPU_SHARE_BENCH_EXPERTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64usize);
        let rounds: usize = std::env::var("INF_CPU_SHARE_BENCH_ROUNDS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(5usize);
        let threads = std::env::var("INF_CPU_SHARE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        assert!(threads >= 1 && threads <= ff && h % threads == 0);
        // Number of row-chunk jobs per expert/stage (can be < pool threads:
        // fewer worker wakeups for a single expert, less bandwidth scaling).
        let chunks: usize = std::env::var("INF_CPU_SHARE_BENCH_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(threads);
        assert!(chunks >= 1 && ff % chunks == 0 && h % chunks == 0);

        // Random-ish contents (realistic d/scales), 64 experts x 3 matrices
        // ~ 165 MiB for nexp=64 -> well beyond the 32 MiB L3.
        let mut seed = 0xfeed_beef_u64;
        let gate = rand_q6k_rows(&mut seed, nexp * ff, h);
        let up = rand_q6k_rows(&mut seed, nexp * ff, h);
        let down = rand_q6k_rows(&mut seed, nexp * h, ff);
        let x = rand_f32(&mut seed, h, 2.0);
        let mut act_all = vec![0f32; nexp * ff];
        let mut out_all = vec![0f32; nexp * h];
        let mut act = vec![0f32; ff];
        let mut out = vec![0f32; h];
        let mut pool = CpuPool::new(threads).unwrap();
        let bytes_expert = (2 * ff * rb_g + h * rb_d) as f64;

        // -------- old f32 path job builders --------
        let old_gateup = |e: usize,
                          act: &mut [f32],
                          jobs: &mut Vec<CpuTask>| {
            let g = &gate[e * ff * rb_g..(e + 1) * ff * rb_g];
            let u = &up[e * ff * rb_g..(e + 1) * ff * rb_g];
            let rows_per = ff / chunks;
            for t in 0..chunks {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == chunks {
                    ff as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::GateUp {
                    gate: g.as_ptr(),
                    up: u.as_ptr(),
                    gate_ty: GgmlType::Q6_K,
                    up_ty: GgmlType::Q6_K,
                    h: h as u32,
                    x: x.as_ptr(),
                    act: act.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
        };
        let old_down = |e: usize,
                        act: &[f32],
                        out: &mut [f32],
                        jobs: &mut Vec<CpuTask>| {
            let d = &down[e * h * rb_d..(e + 1) * h * rb_d];
            let rows_per = h / chunks;
            for t in 0..chunks {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == chunks {
                    h as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::Down {
                    down: d.as_ptr(),
                    down_ty: GgmlType::Q6_K,
                    ff: ff as u32,
                    act: act.as_ptr(),
                    out: out.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
        };
        // -------- new Q8_K path job builders --------
        let new_gateup = |e: usize,
                          xq: &Q8KAct,
                          act: &mut [f32],
                          jobs: &mut Vec<CpuTask>| {
            let g = &gate[e * ff * rb_g..(e + 1) * ff * rb_g];
            let u = &up[e * ff * rb_g..(e + 1) * ff * rb_g];
            let rows_per = ff / chunks;
            for t in 0..chunks {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == chunks {
                    ff as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::GateUpQ6KQ8 {
                    gate: g.as_ptr(),
                    up: u.as_ptr(),
                    h: h as u32,
                    xq: xq.as_ptr(),
                    act: act.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
        };
        let new_down = |e: usize,
                        aq: &Q8KAct,
                        out: &mut [f32],
                        jobs: &mut Vec<CpuTask>| {
            let d = &down[e * h * rb_d..(e + 1) * h * rb_d];
            let rows_per = h / chunks;
            for t in 0..chunks {
                let rs = (t * rows_per) as u32;
                let re = if t + 1 == chunks {
                    h as u32
                } else {
                    ((t + 1) * rows_per) as u32
                };
                jobs.push(CpuTask::DownQ6KQ8 {
                    down: d.as_ptr(),
                    ff: ff as u32,
                    actq: aq.as_ptr(),
                    out: out.as_mut_ptr(),
                    row_start: rs,
                    row_end: re,
                });
            }
        };

        let xq = Q8KAct::quantize(&x);
        let quant_x_us = {
            let n = 2000;
            let t0 = std::time::Instant::now();
            let mut sink = 0f32;
            for _ in 0..n {
                let q = Q8KAct::quantize(&x);
                sink += q.blocks()[0].d;
            }
            std::hint::black_box(sink);
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        };
        let quant_act_us = {
            let n = 4000;
            let qv = rand_f32(&mut seed, ff, 2.0);
            let t0 = std::time::Instant::now();
            let mut sink = 0f32;
            for _ in 0..n {
                let q = Q8KAct::quantize(&qv);
                sink += q.blocks()[0].d;
            }
            std::hint::black_box(sink);
            t0.elapsed().as_secs_f64() * 1e6 / n as f64
        };

        // Warmup + old-vs-new output comparison on expert 0 (same x).
        {
            let mut jobs = Vec::new();
            old_gateup(0, &mut act, &mut jobs);
            pool.run(jobs);
            let mut jobs = Vec::new();
            old_down(0, &act, &mut out, &mut jobs);
            pool.run(jobs);
            let act_old = act.clone();
            let out_old = out.clone();
            let mut jobs = Vec::new();
            new_gateup(0, &xq, &mut act, &mut jobs);
            pool.run(jobs);
            let actq = Q8KAct::quantize(&act);
            let act_new = act.clone();
            let mut jobs = Vec::new();
            new_down(0, &actq, &mut out, &mut jobs);
            pool.run(jobs);
            eprintln!(
                "[q6k_q8k bench] output expert0 old-vs-new: act rel_l2={:.3e} max_rel_strong={:.3e} | out rel_l2={:.3e} max_rel_strong={:.3e} max_abs={:.3e}",
                rel_l2(&act_old, &act_new),
                max_rel_strong(&act_old, &act_new),
                rel_l2(&out_old, &out),
                max_rel_strong(&out_old, &out),
                max_abs_diff(&out_old, &out),
            );
        }

        let mut seq_old = Vec::new();
        let mut seq_new = Vec::new();
        let mut layer_old = Vec::new();
        let mut layer_new = Vec::new();
        for _ in 0..rounds {
            // --- per-expert sequential (same shape as bench_q6k_cpu_pool) ---
            let t0 = std::time::Instant::now();
            for e in 0..nexp {
                let mut jobs = Vec::with_capacity(threads);
                old_gateup(e, &mut act, &mut jobs);
                pool.run(jobs);
                let mut jobs = Vec::with_capacity(threads);
                old_down(e, &act, &mut out, &mut jobs);
                pool.run(jobs);
            }
            seq_old.push(t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64);

            let t0 = std::time::Instant::now();
            for e in 0..nexp {
                let mut jobs = Vec::with_capacity(threads);
                new_gateup(e, &xq, &mut act, &mut jobs);
                pool.run(jobs);
                let actq = Q8KAct::quantize(&act);
                let mut jobs = Vec::with_capacity(threads);
                new_down(e, &actq, &mut out, &mut jobs);
                pool.run(jobs);
            }
            seq_new.push(t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64);

            // --- layer-batched: all experts' gate+up, then all down ---
            let t0 = std::time::Instant::now();
            {
                let mut jobs = Vec::with_capacity(nexp * chunks);
                for e in 0..nexp {
                    let a = &mut act_all[e * ff..(e + 1) * ff];
                    old_gateup(e, a, &mut jobs);
                }
                pool.run(jobs);
                let mut jobs = Vec::with_capacity(nexp * chunks);
                for e in 0..nexp {
                    let a = &act_all[e * ff..(e + 1) * ff];
                    let o = &mut out_all[e * h..(e + 1) * h];
                    old_down(e, a, o, &mut jobs);
                }
                pool.run(jobs);
            }
            layer_old.push(t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64);

            let t0 = std::time::Instant::now();
            {
                let mut jobs = Vec::with_capacity(nexp * chunks);
                for e in 0..nexp {
                    let a = &mut act_all[e * ff..(e + 1) * ff];
                    new_gateup(e, &xq, a, &mut jobs);
                }
                pool.run(jobs);
                let actq: Vec<Q8KAct> = (0..nexp)
                    .map(|e| Q8KAct::quantize(&act_all[e * ff..(e + 1) * ff]))
                    .collect();
                let mut jobs = Vec::with_capacity(nexp * chunks);
                for e in 0..nexp {
                    let o = &mut out_all[e * h..(e + 1) * h];
                    new_down(e, &actq[e], o, &mut jobs);
                }
                pool.run(jobs);
            }
            layer_new.push(t0.elapsed().as_secs_f64() * 1000.0 / nexp as f64);
        }

        let stat = |v: &mut Vec<f64>| -> (f64, f64, f64) {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let min = v[0];
            let med = v[v.len() / 2];
            let max = *v.last().unwrap();
            (min, med, max)
        };
        let (so_min, so_med, so_max) = stat(&mut seq_old);
        let (sn_min, sn_med, sn_max) = stat(&mut seq_new);
        let (lo_min, lo_med, lo_max) = stat(&mut layer_old);
        let (ln_min, ln_med, ln_max) = stat(&mut layer_new);
        let bw = |ms: f64| bytes_expert / (ms * 1e-3) / 1e9;
        eprintln!(
            "[q6k_q8k bench] threads={threads} chunks={chunks} nexp={nexp} bytes/expert={:.2} MiB rounds={rounds}",
            bytes_expert / (1024.0 * 1024.0),
        );
        eprintln!(
            "[q6k_q8k bench] per-expert sequential: old {so_min:.4}/{so_med:.4}/{so_max:.4} ms (min/med/max), new {sn_min:.4}/{sn_med:.4}/{sn_max:.4} ms -> speedup(med) {:.2}x",
            so_med / sn_med
        );
        eprintln!(
            "[q6k_q8k bench] layer-batched (all {nexp} experts per stage): old {lo_min:.4}/{lo_med:.4}/{lo_max:.4} ms, new {ln_min:.4}/{ln_med:.4}/{ln_max:.4} ms -> speedup(med) {:.2}x",
            lo_med / ln_med
        );
        eprintln!(
            "[q6k_q8k bench] effective GB/s (per-expert seq): old {:.1}, new {:.1}; (layer-batched): old {:.1}, new {:.1}",
            bw(so_med), bw(sn_med), bw(lo_med), bw(ln_med)
        );
        eprintln!(
            "[q6k_q8k bench] new med per-expert seq {:.3} ms -> 105 experts/token {:.1} ms, 320/token {:.1} ms | layer-batched {:.3} ms -> 105: {:.1} ms, 320: {:.1} ms",
            sn_med, sn_med * 105.0, sn_med * 320.0, ln_med, ln_med * 105.0, ln_med * 320.0
        );
        eprintln!(
            "[q6k_q8k bench] quantization: x(2048)={quant_x_us:.2} us once/layer, act(512)={quant_act_us:.2} us per expert"
        );
        eprintln!(
            "[q6k_q8k bench] outputs: act[0]={} out[0]={} (old seq) / act[0]={} out[0]={} (new seq)",
            act[0], out[0], act_all[0], out_all[0]
        );
    }

    /// 1-thread sanity/reference timing: old f32 vs new integer per expert.
    /// `cargo test --release -p inferdna2-engine bench_q6k_q8k_1t -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_q6k_q8k_1t() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let mut seed = 0xabcd_ef01_u64;
        let gate = rand_q6k_rows(&mut seed, ff, h);
        let up = rand_q6k_rows(&mut seed, ff, h);
        let down = rand_q6k_rows(&mut seed, h, ff);
        let x = rand_f32(&mut seed, h, 2.0);
        let xq = Q8KAct::quantize(&x);
        let mut act = vec![0f32; ff];
        let mut actq = Q8KAct::quantize(&act);
        let mut out = vec![0f32; h];
        let reps = 20usize;
        let mut old = Vec::new();
        let mut new = Vec::new();
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            for r in 0..ff {
                let g = old_q6k_dot(&gate[r * rb_g..(r + 1) * rb_g], &x);
                let u = old_q6k_dot(&up[r * rb_g..(r + 1) * rb_g], &x);
                act[r] = silu(g) * u;
            }
            for r in 0..h {
                out[r] = old_q6k_dot(&down[r * rb_d..(r + 1) * rb_d], &act);
            }
            old.push(t0.elapsed().as_secs_f64() * 1000.0);

            let t0 = std::time::Instant::now();
            for r in 0..ff {
                let g = q6k_q8k_dot(&gate[r * rb_g..(r + 1) * rb_g], xq.blocks());
                let u = q6k_q8k_dot(&up[r * rb_g..(r + 1) * rb_g], xq.blocks());
                act[r] = silu(g) * u;
            }
            actq = Q8KAct::quantize(&act);
            for r in 0..h {
                out[r] = q6k_q8k_dot(&down[r * rb_d..(r + 1) * rb_d], actq.blocks());
            }
            new.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let stat = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let o = stat(&mut old);
        let n = stat(&mut new);
        eprintln!(
            "[q6k_q8k 1t] old={o:.3} ms/expert, new={n:.3} ms/expert, speedup={:.2}x, new GB/s={:.1}, out0={}",
            o / n,
            (2.0 * ff as f64 * rb_g as f64 + h as f64 * rb_d as f64) / (n * 1e-3) / 1e9,
            out[0]
        );
    }

    /// Streaming-read ceiling for the same 64-expert working set (165 MiB), to
    /// tell how close the integer kernel is to the DRAM limit on this box.
    /// `cargo test --release -p inferdna2-engine bench_q6k_mem_bw -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn bench_q6k_mem_bw() {
        let h = 2048usize;
        let ff = 512usize;
        let nexp: usize = std::env::var("INF_CPU_SHARE_BENCH_EXPERTS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(64usize);
        let threads: usize = std::env::var("INF_CPU_SHARE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        let bytes = 2 * nexp * ff * (h / 256 * 210) + nexp * h * (ff / 256 * 210);
        let buf = vec![0x5au8; bytes];
        let rounds = 5usize;
        let mut samples = Vec::new();
        for _ in 0..rounds {
            let t0 = std::time::Instant::now();
            let sums: Vec<u64> = std::thread::scope(|s| {
                let chunk = (buf.len() + threads - 1) / threads;
                let mut hs = Vec::new();
                for t in 0..threads {
                    let lo = (t * chunk).min(buf.len());
                    let hi = ((t + 1) * chunk).min(buf.len());
                    let part = &buf[lo..hi];
                    hs.push(s.spawn(move || {
                        let mut acc = 0u64;
                        let (pre, tail) = part.split_at(part.len() / 8 * 8);
                        for w in pre.chunks_exact(8) {
                            acc = acc.wrapping_add(u64::from_le_bytes([
                                w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7],
                            ]));
                        }
                        for &b in tail {
                            acc = acc.wrapping_add(b as u64);
                        }
                        acc
                    }));
                }
                hs.into_iter().map(|h| h.join().unwrap()).collect()
            });
            std::hint::black_box(sums.iter().sum::<u64>());
            samples.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let med = samples[samples.len() / 2];
        eprintln!(
            "[mem-bw] threads={threads} working_set={:.1} MiB read in {med:.3} ms -> {:.1} GB/s streaming-read ceiling (contiguous; kernel streams 8 matrix rows in parallel)",
            bytes as f64 / (1024.0 * 1024.0),
            bytes as f64 / (med * 1e-3) / 1e9
        );
    }

    /// Real-weight parity: Qwen3-30B-A3B-Q4_K_M's `blk.*.ffn_down_exps` are
    /// Q6_K (768-wide rows, 3 blocks), so the new Q6_K x Q8_K kernel can be
    /// checked against the existing f32 path on genuine quantized weights.
    /// `INF_Q6K_REAL_GGUF` overrides the model path. Ignored (needs the 17 GB
    /// file; mmap only, no GPU).
    #[test]
    #[ignore]
    fn q6k_q8k_real_down_parity() {
        use inferdna2_gguf::Gguf;
        let path = std::env::var("INF_Q6K_REAL_GGUF")
            .unwrap_or_else(|_| "S:\\work\\inf\\models\\Qwen3-30B-A3B-Q4_K_M.gguf".to_string());
        let g = match Gguf::open(&path) {
            Ok(g) => g,
            Err(e) => {
                eprintln!("[real parity] skip (cannot open {path}): {e}");
                return;
            }
        };
        let mut seed = 0x51a7_0001_u64;
        let mut rows_checked = 0usize;
        let mut worst_rel = 0f32;
        let mut worst_abs = 0f32;
        let mut worst_int = 0f32;
        let mut sum_sq_err = 0f64;
        let mut sum_sq_old = 0f64;
        'outer: for t in &g.tensors {
            if t.ty != GgmlType::Q6_K || !t.name.contains("ffn_down_exps") {
                continue;
            }
            let n = t.dims[0] as usize;
            if n % 256 != 0 {
                continue;
            }
            let rb = (n / 256) * 210;
            let bytes = g.tensor_bytes(&t.name).unwrap();
            let rows = bytes.len() / rb;
            let step = (rows / 8).max(1);
            for r in (0..rows).step_by(step) {
                if rows_checked >= 32 {
                    break 'outer;
                }
                let row = &bytes[r * rb..(r + 1) * rb];
                // Heavy-tailed activation in the shape of silu(gate)*up (the
                // real down-stage input), std ~2 with outliers.
                let act: Vec<f32> = (0..n)
                    .map(|_| {
                        let gv = lcg_gauss(&mut seed);
                        let uv = lcg_gauss(&mut seed);
                        silu(gv) * uv * 2.0
                    })
                    .collect();
                let old = old_q6k_dot(row, &act);
                let q = Q8KAct::quantize(&act);
                let s = q6k_q8k_dot_scalar(row, q.blocks());
                let new = q6k_q8k_dot(row, q.blocks());
                worst_int = worst_int.max((s - new).abs() / s.abs().max(1e-3));
                worst_rel = worst_rel.max((old - new).abs() / old.abs().max(1e-3));
                worst_abs = worst_abs.max((old - new).abs());
                sum_sq_err += ((old - new) as f64).powi(2);
                sum_sq_old += (old as f64).powi(2);
                rows_checked += 1;
            }
        }
        if rows_checked == 0 {
            eprintln!("[real parity] no Q6_K ffn_down_exps tensors in {path}");
            return;
        }
        let rel_l2 = (sum_sq_err / sum_sq_old.max(1e-30)).sqrt();
        eprintln!(
            "[real parity] Qwen3-30B-A3B-Q4_K_M ffn_down_exps Q6_K (768-wide): rows={rows_checked} \
             old-f32-vs-new-Q8K: aggregate rel_l2={rel_l2:.3e} worst_row_rel={worst_rel:.3e} max_abs={worst_abs:.4e} \
             rms(old)={:.3e}; avx2-vs-scalar max_rel={worst_int:.3e}",
            (sum_sq_old / rows_checked as f64).sqrt()
        );
        assert!(worst_int <= 2e-5, "avx2 vs scalar mismatch: {worst_int}");
        assert!(rel_l2 <= 2e-2, "Q8_K parity error too large: {rel_l2}");
    }

    /// Fused `ExpertQ6KQ8` task (in-task barrier) must match the scalar
    /// Q8_K reference, i.e. the barrier/memory ordering and per-chunk row
    /// ranges are right.
    #[test]
    fn q6k_q8k_fused_matches_scalar() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let mut seed = 0xf00d_1234_u64;
        let gate = rand_q6k_rows_quant(&mut seed, ff, h, 0.02);
        let up = rand_q6k_rows_quant(&mut seed, ff, h, 0.02);
        let down = rand_q6k_rows_quant(&mut seed, h, ff, 0.02);
        let x = rand_gauss(&mut seed, h, 1.0);
        let xq = Q8KAct::quantize(&x);
        let threads = 8usize;
        let chunks = q6k_fused_chunks(threads, 1);
        assert_eq!(chunks, 8);
        let mut pool = CpuPool::new(threads).unwrap();
        let mut act = vec![0f32; ff];
        let mut out = vec![0f32; h];
        let barrier = AtomicUsize::new(0);
        let mut jobs = Vec::new();
        for c in 0..chunks {
            let rg = ff.div_ceil(chunks);
            let g0 = (c * rg).min(ff);
            let g1 = ((c + 1) * rg).min(ff);
            let rd = h.div_ceil(chunks);
            let d0 = (c * rd).min(h);
            let d1 = ((c + 1) * rd).min(h);
            jobs.push(CpuTask::ExpertQ6KQ8 {
                gate: gate.as_ptr(),
                up: up.as_ptr(),
                down: down.as_ptr(),
                h: h as u32,
                ff: ff as u32,
                xq: xq.as_ptr(),
                act: act.as_mut_ptr(),
                out: out.as_mut_ptr(),
                gate_row_start: g0 as u32,
                gate_row_end: g1 as u32,
                down_row_start: d0 as u32,
                down_row_end: d1 as u32,
                barrier: &barrier as *const AtomicUsize,
                chunks: chunks as u32,
            });
        }
        pool.run(jobs);
        let act_ref: Vec<f32> = (0..ff)
            .map(|r| {
                let g = q6k_q8k_dot_scalar(&gate[r * rb_g..(r + 1) * rb_g], xq.blocks());
                let u = q6k_q8k_dot_scalar(&up[r * rb_g..(r + 1) * rb_g], xq.blocks());
                silu(g) * u
            })
            .collect();
        let aq = Q8KAct::quantize(&act_ref);
        let out_ref: Vec<f32> = (0..h)
            .map(|r| q6k_q8k_dot_scalar(&down[r * rb_d..(r + 1) * rb_d], aq.blocks()))
            .collect();
        let act_peak = act_ref.iter().map(|v| v.abs()).fold(1f32, f32::max);
        let out_peak = out_ref.iter().map(|v| v.abs()).fold(1f32, f32::max);
        let da = max_abs_diff(&act, &act_ref);
        let do_ = max_abs_diff(&out, &out_ref);
        eprintln!(
            "[fused test] chunks={chunks} act max_abs={da:.3e} (peak {act_peak:.2}), out max_abs={do_:.3e} (peak {out_peak:.2})"
        );
        assert!(da <= 1e-4 * act_peak, "fused act mismatch {da}");
        assert!(do_ <= 1e-4 * out_peak, "fused out mismatch {do_}");
    }

    // ---- small-batch per-layer bench helpers ----
    fn q6k_ids(l: usize, nm: usize, nexp: usize) -> Vec<usize> {
        (0..nm).map(|j| (l * 8 + j * 7) % nexp).collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn push_old_gateup(
        gate: &[u8],
        up: &[u8],
        h: usize,
        ff: usize,
        rb: usize,
        x: &[f32],
        ids: &[usize],
        act_all: &mut [f32],
        chunks: usize,
        jobs: &mut Vec<CpuTask>,
    ) {
        for &e in ids {
            let g = &gate[e * ff * rb..(e + 1) * ff * rb];
            let u = &up[e * ff * rb..(e + 1) * ff * rb];
            let act = &mut act_all[e * ff..(e + 1) * ff];
            let rows_per = ff.div_ceil(chunks);
            for c in 0..chunks {
                let r0 = (c * rows_per).min(ff);
                let r1 = ((c + 1) * rows_per).min(ff);
                jobs.push(CpuTask::GateUp {
                    gate: g.as_ptr(),
                    up: u.as_ptr(),
                    gate_ty: GgmlType::Q6_K,
                    up_ty: GgmlType::Q6_K,
                    h: h as u32,
                    x: x.as_ptr(),
                    act: act.as_mut_ptr(),
                    row_start: r0 as u32,
                    row_end: r1 as u32,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_old_down(
        down: &[u8],
        h: usize,
        ff: usize,
        rb: usize,
        ids: &[usize],
        act_all: &[f32],
        out_all: &mut [f32],
        chunks: usize,
        jobs: &mut Vec<CpuTask>,
    ) {
        for &e in ids {
            let d = &down[e * h * rb..(e + 1) * h * rb];
            let act = &act_all[e * ff..(e + 1) * ff];
            let out = &mut out_all[e * h..(e + 1) * h];
            let rows_per = h.div_ceil(chunks);
            for c in 0..chunks {
                let r0 = (c * rows_per).min(h);
                let r1 = ((c + 1) * rows_per).min(h);
                jobs.push(CpuTask::Down {
                    down: d.as_ptr(),
                    down_ty: GgmlType::Q6_K,
                    ff: ff as u32,
                    act: act.as_ptr(),
                    out: out.as_mut_ptr(),
                    row_start: r0 as u32,
                    row_end: r1 as u32,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_new_gateup(
        gate: &[u8],
        up: &[u8],
        h: usize,
        ff: usize,
        rb: usize,
        xq: &Q8KAct,
        ids: &[usize],
        act_all: &mut [f32],
        chunks: usize,
        jobs: &mut Vec<CpuTask>,
    ) {
        for &e in ids {
            let g = &gate[e * ff * rb..(e + 1) * ff * rb];
            let u = &up[e * ff * rb..(e + 1) * ff * rb];
            let act = &mut act_all[e * ff..(e + 1) * ff];
            let rows_per = ff.div_ceil(chunks);
            for c in 0..chunks {
                let r0 = (c * rows_per).min(ff);
                let r1 = ((c + 1) * rows_per).min(ff);
                jobs.push(CpuTask::GateUpQ6KQ8 {
                    gate: g.as_ptr(),
                    up: u.as_ptr(),
                    h: h as u32,
                    xq: xq.as_ptr(),
                    act: act.as_mut_ptr(),
                    row_start: r0 as u32,
                    row_end: r1 as u32,
                });
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_new_down(
        down: &[u8],
        h: usize,
        ff: usize,
        rb: usize,
        ids: &[usize],
        actqs: &[Q8KAct],
        out_all: &mut [f32],
        chunks: usize,
        jobs: &mut Vec<CpuTask>,
    ) {
        for (i, &e) in ids.iter().enumerate() {
            let d = &down[e * h * rb..(e + 1) * h * rb];
            let out = &mut out_all[e * h..(e + 1) * h];
            let rows_per = h.div_ceil(chunks);
            for c in 0..chunks {
                let r0 = (c * rows_per).min(h);
                let r1 = ((c + 1) * rows_per).min(h);
                jobs.push(CpuTask::DownQ6KQ8 {
                    down: d.as_ptr(),
                    ff: ff as u32,
                    actq: actqs[i].as_ptr(),
                    out: out.as_mut_ptr(),
                    row_start: r0 as u32,
                    row_end: r1 as u32,
                });
            }
        }
    }

    /// Per-layer latency (gate/up + down) for a small number of missed experts
    /// (1/2/4/8) with 8 pool threads: old f32 two-stage, new Q8_K two-stage,
    /// and fused one-stage `ExpertQ6KQ8`. Hot (back-to-back layers) and cold
    /// (idle gap before each layer, like a real inter-layer gap) modes.
    /// Env: INF_CPU_SHARE_THREADS, INF_CPU_SHARE_BENCH_GAP_US (default 1000),
    /// INF_CPU_SHARE_SPIN_US (pool idle spin window in µs).
    /// `cargo test --release -p inferdna2-engine bench_q6k_small_batch -- --ignored --nocapture`

    #[test]
    #[ignore]
    fn bench_q6k_small_batch() {
        let h = 2048usize;
        let ff = 512usize;
        let rb_g = row_bytes(GgmlType::Q6_K, h as u32);
        let rb_d = row_bytes(GgmlType::Q6_K, ff as u32);
        let threads: usize = std::env::var("INF_CPU_SHARE_THREADS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8usize);
        let gap_us: u64 = std::env::var("INF_CPU_SHARE_BENCH_GAP_US")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1000);
        let nexp = 64usize;
        let layers = 16usize;
        let mut seed = 0x5a11_0001_u64;
        let gate = rand_q6k_rows(&mut seed, nexp * ff, h);
        let up = rand_q6k_rows(&mut seed, nexp * ff, h);
        let down = rand_q6k_rows(&mut seed, nexp * h, ff);
        let x = rand_f32(&mut seed, h, 2.0);
        let xq = Q8KAct::quantize(&x);
        let mut act_all = vec![0f32; nexp * ff];
        let mut out_all = vec![0f32; nexp * h];
        let mut pool = CpuPool::new(threads).unwrap();

        let measure = |gap_us: u64, f: &mut dyn FnMut(usize)| -> f64 {
            for l in 0..2 {
                f(l);
            }
            let mut times = Vec::with_capacity(layers);
            for l in 2..2 + layers {
                if gap_us > 0 {
                    let t = std::time::Instant::now();
                    while t.elapsed().as_micros() < gap_us as u128 {
                        std::hint::spin_loop();
                    }
                }
                let t0 = std::time::Instant::now();
                f(l);
                times.push(t0.elapsed().as_secs_f64() * 1000.0);
            }
            times.sort_by(|a, b| a.partial_cmp(b).unwrap());
            times[times.len() / 2]
        };

        for nm in [1usize, 2, 4, 8] {
            let chunks_old = threads; // current main-tree shape
            let chunks_new = Q6K_Q8K_CHUNKS;
            let chunks_fused = q6k_fused_chunks(threads, nm);
            let mut hot_old = 0.0;
            let mut hot_2s = 0.0;
            let mut hot_fused = 0.0;
            let mut cold_old = 0.0;
            let mut cold_2s = 0.0;
            let mut cold_fused = 0.0;
            {
                // old f32 two-stage
                let mut f = |l: usize| {
                    let ids = q6k_ids(l, nm, nexp);
                    let mut jobs = Vec::new();
                    push_old_gateup(
                        &gate, &up, h, ff, rb_g, &x, &ids, &mut act_all, chunks_old, &mut jobs,
                    );
                    pool.run(jobs);
                    let mut jobs = Vec::new();
                    push_old_down(
                        &down, h, ff, rb_d, &ids, &act_all, &mut out_all, chunks_old, &mut jobs,
                    );
                    pool.run(jobs);
                };
                hot_old = measure(0, &mut f);
                cold_old = measure(gap_us, &mut f);
            }
            {
                // new Q8_K two-stage
                let mut f = |l: usize| {
                    let ids = q6k_ids(l, nm, nexp);
                    let mut jobs = Vec::new();
                    push_new_gateup(
                        &gate, &up, h, ff, rb_g, &xq, &ids, &mut act_all, chunks_new, &mut jobs,
                    );
                    pool.run(jobs);
                    let actqs: Vec<Q8KAct> = ids
                        .iter()
                        .map(|&e| Q8KAct::quantize(&act_all[e * ff..(e + 1) * ff]))
                        .collect();
                    let mut jobs = Vec::new();
                    push_new_down(
                        &down, h, ff, rb_d, &ids, &actqs, &mut out_all, chunks_new, &mut jobs,
                    );
                    pool.run(jobs);
                };
                hot_2s = measure(0, &mut f);
                cold_2s = measure(gap_us, &mut f);
            }
            {
                // fused one-stage ExpertQ6KQ8
                let mut f = |l: usize| {
                    let ids = q6k_ids(l, nm, nexp);
                    let barriers: Vec<AtomicUsize> =
                        (0..nm).map(|_| AtomicUsize::new(0)).collect();
                    let mut jobs = Vec::with_capacity(nm * chunks_fused);
                    for (i, &e) in ids.iter().enumerate() {
                        let g = &gate[e * ff * rb_g..(e + 1) * ff * rb_g];
                        let u = &up[e * ff * rb_g..(e + 1) * ff * rb_g];
                        let d = &down[e * h * rb_d..(e + 1) * h * rb_d];
                        let act = &mut act_all[e * ff..(e + 1) * ff];
                        let out = &mut out_all[e * h..(e + 1) * h];
                        let rg = ff.div_ceil(chunks_fused);
                        let rd = h.div_ceil(chunks_fused);
                        for c in 0..chunks_fused {
                            let g0 = (c * rg).min(ff);
                            let g1 = ((c + 1) * rg).min(ff);
                            let d0 = (c * rd).min(h);
                            let d1 = ((c + 1) * rd).min(h);
                            jobs.push(CpuTask::ExpertQ6KQ8 {
                                gate: g.as_ptr(),
                                up: u.as_ptr(),
                                down: d.as_ptr(),
                                h: h as u32,
                                ff: ff as u32,
                                xq: xq.as_ptr(),
                                act: act.as_mut_ptr(),
                                out: out.as_mut_ptr(),
                                gate_row_start: g0 as u32,
                                gate_row_end: g1 as u32,
                                down_row_start: d0 as u32,
                                down_row_end: d1 as u32,
                                barrier: &barriers[i] as *const AtomicUsize,
                                chunks: chunks_fused as u32,
                            });
                        }
                    }
                    pool.run(jobs);
                };
                hot_fused = measure(0, &mut f);
                cold_fused = measure(gap_us, &mut f);
            }
            eprintln!(
                "[small-batch] threads={threads} nm={nm} chunks(old/new/fused)={chunks_old}/{chunks_new}/{chunks_fused} \
                 hot ms/layer: old2s={hot_old:.3} new2s={hot_2s:.3} fused={hot_fused:.3} | \
                 cold(gap={gap_us}us): old2s={cold_old:.3} new2s={cold_2s:.3} fused={cold_fused:.3}"
            );
        }
        eprintln!(
            "[small-batch] outputs act0={} out0={}",
            act_all[0], out_all[0]
        );
    }
}
