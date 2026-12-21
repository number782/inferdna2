p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
anchor='''fn q4k_dot(row: &[u8], x: &[f32]) -> f32 {'''
assert anchor in s
new='''/// Q4_K x Q8_K integer dot (AVX2): reference-style path for prefill K/V.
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

fn q4k_dot(row: &[u8], x: &[f32]) -> f32 {'''
s=s.replace(anchor,new,1)
# forward_chunk K/V dispatch
old='''            let xq_norm = quantize_q8k_rows(&self.pool, &normed, m, h);
            if prof {
                q_quant += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            gemm_iq3xxs_batch(&self.pool, layer.wq, base, &xq_norm, &mut q, qd);
            gemm_q4k_batch(&self.pool, layer.wk, base, h, &normed, &mut k, kvd);
            gemm_q4k_batch(&self.pool, layer.wv, base, h, &normed, &mut v, kvd);
            gemm_iq3xxs_batch(&self.pool, layer.wgate, base, &xq_norm, &mut gate, qd);'''
assert old in s
new='''            let xq_norm = quantize_q8k_rows(&self.pool, &normed, m, h);
            if prof {
                q_quant += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            let q4k_q8k = std::env::var("INF_MUSE_TILED").map(|v| v != "0").unwrap_or(true);
            gemm_iq3xxs_batch(&self.pool, layer.wq, base, &xq_norm, &mut q, qd);
            if q4k_q8k {
                gemm_q4k_q8k_batch(&self.pool, layer.wk, base, &xq_norm, &mut k, kvd);
                gemm_q4k_q8k_batch(&self.pool, layer.wv, base, &xq_norm, &mut v, kvd);
            } else {
                gemm_q4k_batch(&self.pool, layer.wk, base, h, &normed, &mut k, kvd);
                gemm_q4k_batch(&self.pool, layer.wv, base, h, &normed, &mut v, kvd);
            }
            gemm_iq3xxs_batch(&self.pool, layer.wgate, base, &xq_norm, &mut gate, qd);'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('q4k q8k inserted')
