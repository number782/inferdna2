//! CPU-share of missed MoE experts (round 25).
//!
//! A small persistent thread pool plus AVX2/scalar expert GEMV kernels
//! (Q4_K + Q6_K first). The MoE decode path copies the ffn-norm input (`xn`)
//! to the host with the router readback, assigns missed experts to the CPU
//! pool (skipping their VRAM slot upload), and adds the CPU partial to the
//! residual on the GPU. See docs/M6_RESULTS.md round 25.

use inferdna2_gguf::iq_tables::{IQ3S_GRID, IQ3XXS_GRID, KSIGNS_IQ2XS, KVALUES_IQ4NL};
use inferdna2_gguf::GgmlType;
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
            let h = std::thread::Builder::new()
                .name(format!("inferdna2-cpu-share-{t}"))
                .spawn(move || loop {
                    let msg = match rx.recv() {
                        Ok(m) => m,
                        Err(_) => break,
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

    /// Run all jobs to completion; each job writes its own `out` slice.
    pub fn run(&mut self, jobs: Vec<CpuTask>) {
        let n = jobs.len();
        if n == 0 || self.senders.is_empty() {
            return;
        }
        let w = self.senders.len();
        for (i, j) in jobs.into_iter().enumerate() {
            if self.senders[i % w]
                .send(Msg::Job(j, self.done_tx.clone()))
                .is_err()
            {
                break;
            }
        }
        for _ in 0..n {
            if self.done_rx.recv().is_err() {
                break;
            }
        }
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
}
