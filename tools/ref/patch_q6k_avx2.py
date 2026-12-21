p=r'crates\inf-engine\src\cpu_share.rs'
t=open(p,encoding='utf-8').read()
marker='''#[inline]
fn sc_i8(b: u8) -> i8 {
    b as i8
}
'''
assert marker in t
new = marker + r'''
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
'''
t=t.replace(marker,new,1)
old='''        GgmlType::Q6_K => q6k_dot_scalar(row, x),'''
new2='''        GgmlType::Q6_K => {
            #[cfg(target_arch = "x86_64")]
            {
                if std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
                {
                    return unsafe { q6k_dot_avx2(row, x) };
                }
            }
            q6k_dot_scalar(row, x)
        }'''
assert old in t
t=t.replace(old,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('q6k avx2 added')
