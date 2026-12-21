p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
old='''    if m == 1 {
        quantize_q8k_into(
            &x[..dim],
            &mut out[0].d,
            &mut out[0].qs,
            &mut out[0].bsums,
        );
        return out;
    }'''
assert old in s
s=s.replace(old,'''    if m == 1 {
        out[0] = quantize_q8k(&x[..dim]);
        return out;
    }''',1)
old='''        if ntg == 8 {
            let mut sums = [0i32; 8];
            for t in 0..8 {
                sums[t] = hsum_i32_avx2(acc[t]) - corr;
            }
            let si = _mm256_set_epi32(
                sums[7], sums[6], sums[5], sums[4], sums[3], sums[2], sums[1], sums[0],
            );
            let sf = _mm256_cvtepi32_ps(si);
            let sdc = _mm256_loadu_ps(sd.add(b * nt + tg));
            let v = _mm256_mul_ps(_mm256_mul_ps(sf, _mm256_set1_ps(d)), sdc);
            let o = _mm256_loadu_ps(outrow.as_ptr().add(tg));
            _mm256_storeu_ps(outrow.as_mut_ptr().add(tg), _mm256_add_ps(o, v));
        } else {'''
assert old in s
new='''        if ntg == 8 {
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
        } else {'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('patched')
