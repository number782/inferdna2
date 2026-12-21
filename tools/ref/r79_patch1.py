p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
start=s.index('fn quantize_q8k(x: &[f32]) -> Q8K {')
end=s.index('// ------------------------------------------------------------- IQ3_XXS dot', start)
new='''fn quantize_q8k(x: &[f32]) -> Q8K {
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
        quantize_q8k_into(
            &x[..dim],
            &mut out[0].d,
            &mut out[0].qs,
            &mut out[0].bsums,
        );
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

'''
s=s[:start]+new+s[end:]
# Replace call sites in forward_chunk_opts (the chunk path only; forward_one still uses single)
old_q_norm='''            let xq_norm: Vec<Q8K> = (0..m)
                .map(|t| quantize_q8k(&normed[t * h..(t + 1) * h]))
                .collect();'''
assert old_q_norm in s
s=s.replace(old_q_norm,'''            let xq_norm = quantize_q8k_rows(&self.pool, &normed, m, h);''',1)
old_q_attn='''            let xq_attn: Vec<Q8K> = (0..m)
                .map(|t| quantize_q8k(&attn[t * qd..(t + 1) * qd]))
                .collect();'''
assert old_q_attn in s
s=s.replace(old_q_attn,'''            let xq_attn = quantize_q8k_rows(&self.pool, &attn, m, qd);''',1)
old_q_ffn='''            let xq_ffn: Vec<Q8K> = (0..m)
                .map(|t| quantize_q8k(&normed[t * h..(t + 1) * h]))
                .collect();'''
assert old_q_ffn in s
s=s.replace(old_q_ffn,'''            let xq_ffn = quantize_q8k_rows(&self.pool, &normed, m, h);''',1)
old_q_act='''            let xq_act: Vec<Q8K> = (0..m)
                .map(|t| quantize_q8k(&ffn_act[t * ff..(t + 1) * ff]))
                .collect();'''
assert old_q_act in s
s=s.replace(old_q_act,'''            let xq_act = quantize_q8k_rows(&self.pool, &ffn_act, m, ff);''',1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('quantize patched')
