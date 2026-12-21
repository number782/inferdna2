p=r'crates/inferdna2-engine/src/muse_cpu.rs'
s=open(p,encoding='utf-8').read()
old='''        let mut t_wo = 0f64;
        let mut t_ffn = 0f64;'''
assert old in s
new='''        let mut t_wo = 0f64;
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
        let mut f_post = 0f64;'''
s=s.replace(old,new,1)
# qkv: norm end
old='''                });
            }
            let xq_norm = quantize_q8k_rows(&self.pool, &normed, m, h);
            gemm_iq3xxs_batch(&self.pool, layer.wq, base, &xq_norm, &mut q, qd);
            gemm_q4k_batch(&self.pool, layer.wk, base, h, &normed, &mut k, kvd);
            gemm_q4k_batch(&self.pool, layer.wv, base, h, &normed, &mut v, kvd);
            gemm_iq3xxs_batch(&self.pool, layer.wgate, base, &xq_norm, &mut gate, qd);
            for t in 0..m {'''
assert old in s
new='''                });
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
            gemm_iq3xxs_batch(&self.pool, layer.wq, base, &xq_norm, &mut q, qd);
            gemm_q4k_batch(&self.pool, layer.wk, base, h, &normed, &mut k, kvd);
            gemm_q4k_batch(&self.pool, layer.wv, base, h, &normed, &mut v, kvd);
            gemm_iq3xxs_batch(&self.pool, layer.wgate, base, &xq_norm, &mut gate, qd);
            if prof {
                q_proj += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            for t in 0..m {'''
s=s.replace(old,new,1)
old='''            if prof {
                t_qkv += ts.elapsed().as_secs_f64();
            }
            if trace {'''
assert old in s
s=s.replace(old,'''            if prof {
                q_post += ts.elapsed().as_secs_f64();
                t_qkv += q_norm + q_quant + q_proj + q_post;
            }
            if trace {''',1)
# wo
old='''            let ts = Instant::now();
            let xq_attn = quantize_q8k_rows(&self.pool, &attn, m, qd);
            gemm_iq3xxs_batch(&self.pool, layer.wo, base, &xq_attn, &mut proj, h);
            {
                let xp = SendPtr(x.as_mut_ptr());'''
assert old in s
new='''            let ts = Instant::now();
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
                let xp = SendPtr(x.as_mut_ptr());'''
s=s.replace(old,new,1)
old='''            if prof {
                t_wo += ts.elapsed().as_secs_f64();
            }
            if trace {'''
assert old in s
s=s.replace(old,'''            if prof {
                w_post += ts.elapsed().as_secs_f64();
                t_wo += w_quant + w_gemm + w_post;
            }
            if trace {''',1)
# ffn norm start exists before par_ranges; use anchor after // --- dense SwiGLU FFN
old='''            // --- dense SwiGLU FFN
            let ts = Instant::now();
            {'''
assert old in s
s=s.replace(old,'''            // --- dense SwiGLU FFN
            let ts = Instant::now();
            {''',1)
old='''                });
            }
            if trace {
                eprintln!(
                    "[trace] l={l} ffn_gate0={:.7} ffn_up0={:.7} ffn_act0={:.7}",'''
assert old in s
new='''                });
            }
            if prof {
                f_norm += ts.elapsed().as_secs_f64();
            }
            let ts = Instant::now();
            if trace {
                eprintln!(
                    "[trace] l={l} ffn_gate0={:.7} ffn_up0={:.7} ffn_act0={:.7}",'''
s=s.replace(old,new,1)
old='''            let xq_ffn = quantize_q8k_rows(&self.pool, &normed, m, h);
            gemm_iq3xxs_batch(&self.pool, layer.ffn_gate, base, &xq_ffn, &mut ffn_gate, ff);
            gemm_iq3xxs_batch(&self.pool, layer.ffn_up, base, &xq_ffn, &mut ffn_up, ff);
            {
                let gp = SendPtr(ffn_gate.as_ptr() as *mut f32);'''
assert old in s
new='''            let xq_ffn = quantize_q8k_rows(&self.pool, &normed, m, h);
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
                let gp = SendPtr(ffn_gate.as_ptr() as *mut f32);'''
s=s.replace(old,new,1)
old='''                });
            }
            let xq_act = quantize_q8k_rows(&self.pool, &ffn_act, m, ff);
            gemm_iq3xxs_batch(&self.pool, layer.ffn_down, base, &xq_act, &mut ffn_down, h);
            {
                let xp = SendPtr(x.as_mut_ptr());'''
assert old in s
new='''                });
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
                let xp = SendPtr(x.as_mut_ptr());'''
s=s.replace(old,new,1)
old='''            if prof {
                t_ffn += ts.elapsed().as_secs_f64();
            }
            if trace {
                eprintln!("[trace] l={l} ffn_down0'''
assert old in s
s=s.replace(old,'''            if prof {
                f_post += ts.elapsed().as_secs_f64();
                t_ffn += f_norm + f_quant + f_gu + f_silu + f_qact + f_down + f_post;
            }
            if trace {
                eprintln!("[trace] l={l} ffn_down0''',1)
# add extra print before existing muse-prof print
old='''            eprintln!(
                "[muse-prof] chunk m={m} start={start} total={:.1}ms emb={:.1} qkv={:.1} attn={:.1} wo={:.1} ffn={:.1} other/logits={:.1}",'''
assert old in s
new='''            eprintln!(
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
                "[muse-prof] chunk m={m} start={start} total={:.1}ms emb={:.1} qkv={:.1} attn={:.1} wo={:.1} ffn={:.1} other/logits={:.1}",'''
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('subprofile patched')
