p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
s=s.replace("        let mut t_comb = 0f64;\n        let t_step_start = Instant::now();","        let mut t_comb = 0f64;\n        let mut t_qsa_proj = 0f64;\n        let mut t_qsa_host = 0f64;\n        let mut t_gdn = 0f64;\n        let t_step_start = Instant::now();",1)
old='''                match &lw.mixer {
                    MixerW::Gdn(_) => (
                        gpu.gdn_mix_pipe(l, mhc_mats, comb.as_deref(), eps)?,
                        Vec::new(),
                    ),
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let outs =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, comb.as_deref())?;
                        let (iq, raw_key, qg, kraw, vraw) =
                            (&outs[0], &outs[1], &outs[2], &outs[3], &outs[4]);
                        let st = self.qsa[l].as_mut().ok_or("QSA state missing")?;
                        let (attn, _sel, _mask, knew, vnew) = qsa_attention_pre(
                            iq,
                            raw_key,
                            qg,
                            kraw,
                            vraw,
                            pos,
                            &st.k_hist,
                            &st.v_hist,
                            &mut st.pool,
                            &w.q_norm,
                            &w.k_norm,
                            &w.idx_q_norm,
                            &w.idx_k_norm,
                            &qsa_shape,
                        );
                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        // wo is fused into the combine+ffn submit.
                        let _ = mats;
                        (attn, Vec::new())
                    }
                }'''
new='''                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        let out = gpu.gdn_mix_pipe(l, mhc_mats, comb.as_deref(), eps)?;
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (out, Vec::new())
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let tsq = Instant::now();
                        let outs =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, comb.as_deref())?;
                        t_qsa_proj += tsq.elapsed().as_secs_f64();
                        let tsh = Instant::now();
                        let (iq, raw_key, qg, kraw, vraw) =
                            (&outs[0], &outs[1], &outs[2], &outs[3], &outs[4]);
                        let st = self.qsa[l].as_mut().ok_or("QSA state missing")?;
                        let (attn, _sel, _mask, knew, vnew) = qsa_attention_pre(
                            iq,
                            raw_key,
                            qg,
                            kraw,
                            vraw,
                            pos,
                            &st.k_hist,
                            &st.v_hist,
                            &mut st.pool,
                            &w.q_norm,
                            &w.k_norm,
                            &w.idx_q_norm,
                            &w.idx_k_norm,
                            &qsa_shape,
                        );
                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vnew);
                        t_qsa_host += tsh.elapsed().as_secs_f64();
                        // wo is fused into the combine+ffn submit.
                        let _ = mats;
                        (attn, Vec::new())
                    }
                }'''
assert old in s; s=s.replace(old,new,1)
old='''                "[qwen4-prof] pos={pos} token={token} step={:.2}ms ple={:.2} attn={:.2} ffn_mix={:.2} moe={:.2} comb={:.2} head={:.2}",
                t_step_start.elapsed().as_secs_f64() * 1000.0,
                t_ple * 1000.0,
                t_attn * 1000.0,
                (t_mix_ffn - t_head) * 1000.0,
                t_moe * 1000.0,
                t_comb * 1000.0,
                t_head * 1000.0
            );'''
new='''                "[qwen4-prof] pos={pos} token={token} step={:.2}ms ple={:.2} attn={:.2} (gdn={:.2} qsa_proj={:.2} qsa_host={:.2}) ffn_mix={:.2} moe={:.2} comb={:.2} head={:.2}",
                t_step_start.elapsed().as_secs_f64() * 1000.0,
                t_ple * 1000.0,
                t_attn * 1000.0,
                t_gdn * 1000.0,
                t_qsa_proj * 1000.0,
                t_qsa_host * 1000.0,
                (t_mix_ffn - t_head) * 1000.0,
                t_moe * 1000.0,
                t_comb * 1000.0,
                t_head * 1000.0
            );'''
assert old in s; s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('qsa prof patched')
