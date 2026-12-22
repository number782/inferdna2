p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
a=s.index("            // Attention/linear mixer via mHC read (GPU projections when enabled).\n            let ts = Instant::now();")
b=s.index("            t_attn += ts.elapsed().as_secs_f64();\n            let ts = Instant::now();\n            mhc_combine(&mut res, &block, &attn_mix.inject, hc, hidden);")
new='''            // Attention/linear mixer: GPU path fuses the mHC read with the
            // GDN layer or QSA input projections in one submit; CPU path runs
            // mhc_mix_par then the reference step.
            let ts = Instant::now();
            let (block, attn_inject): (Vec<f32>, Vec<f32>) = if let Some(gpu) = &self.gpu {
                let lw = &self.layers[l];
                let mhc_mats = gpu.mhc_mats(l, true);
                match &lw.mixer {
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
            } else {
                let lw = &self.layers[l];
                let attn_mix = mhc_mix_par(
                    &res,
                    hc,
                    hidden,
                    &lw.hc_attn_norm,
                    &lw.hc_attn_down,
                    lo_rank,
                    &lw.hc_attn_up,
                    eps,
                    nt,
                );
                let block = match &lw.mixer {
                    MixerW::Gdn(w) => {
                        let st = self.gdn[l].as_mut().ok_or("GDN state missing")?;
                        gdn_step(
                            &attn_mix.mixed,
                            &GdnWeights {
                                qkv_gate: &w.qkv_gate,
                                beta_alpha: &w.beta_alpha,
                                conv: &w.conv,
                                dt: &w.dt,
                                a: &w.a,
                                norm: &w.norm,
                                ssm_out: &w.ssm_out,
                            },
                            &gdn_shape,
                            st,
                            eps,
                        )
                    }
                    MixerW::Qsa(w) => {
                        let st = self.qsa[l].as_mut().ok_or("QSA state missing")?;
                        let (out, _sel, _mask, knew, vraw) = qsa_attention_step_hist(
                            &attn_mix.mixed,
                            pos,
                            &st.k_hist,
                            &st.v_hist,
                            &mut st.pool,
                            &QsaAttnWeights {
                                wq: &w.wq,
                                wk: &w.wk,
                                wv: &w.wv,
                                wo: &w.wo,
                                q_norm: &w.q_norm,
                                k_norm: &w.k_norm,
                                idx_q: &w.idx_q,
                                idx_k: &w.idx_k,
                                idx_q_norm: &w.idx_q_norm,
                                idx_k_norm: &w.idx_k_norm,
                            },
                            &qsa_shape,
                        );
                        st.k_hist.extend_from_slice(&knew);
                        st.v_hist.extend_from_slice(&vraw);
                        out
                    }
                };
                (block, attn_mix.inject)
            };
'''
s=s[:a]+new+s[b:]
s=s.replace("            mhc_combine(&mut res, &block, &attn_mix.inject, hc, hidden);","            mhc_combine(&mut res, &block, &attn_inject, hc, hidden);",1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('step attn restructured')
