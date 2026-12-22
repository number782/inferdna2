p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
a=s.index('                match &lw.mixer {\n                    MixerW::Gdn(_) => {\n                        if std::env::var("INF_QWEN4_OLD_GDN")')
b=s.index('            } else {\n                let lw = &self.layers[l];\n                let attn_mix = mhc_mix_par(')
new='''                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        gpu.gdn_mix_pipe(l, mhc_mats, &lw.hc_attn_norm, &res, eps)?
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let (outs, inj) =
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, &lw.hc_attn_norm, &res)?;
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
                        let out = gpu.gemv_dense(&mats[5], &attn)?;
                        (out, inj)
                    }
                }
'''
s=s[:a]+new+s[b:]
open(p,'w',encoding='utf-8',newline='').write(s)
print('debug branches removed')
