p=r'crates/inferdna2-engine/src/qwen4_cpu.rs'
s=open(p,encoding='utf-8').read()
old='''                match &lw.mixer {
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
new='''                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        if std::env::var("INF_QWEN4_OLD_GDN").is_ok() {
                            let (mix, _) = mhc_mix_gpu(
                                gpu, mhc_mats, &lw.hc_attn_norm, &res, hc, hidden, lo_rank,
                                eps, None,
                            )?;
                            let out = gpu.gdn_step_pipe(l, &mix.mixed, eps)?;
                            (out, mix.inject)
                        } else {
                            gpu.gdn_mix_pipe(l, mhc_mats, &lw.hc_attn_norm, &res, eps)?
                        }
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        let (outs, inj) = if std::env::var("INF_QWEN4_OLD_QSA").is_ok() {
                            let (mix, _) = mhc_mix_gpu(
                                gpu, mhc_mats, &lw.hc_attn_norm, &res, hc, hidden, lo_rank,
                                eps, None,
                            )?;
                            let old = gpu.dense_batch(
                                &[
                                    (mats[0], 0, 0),
                                    (mats[1], 0, 1),
                                    (mats[2], 0, 2),
                                    (mats[3], 0, 3),
                                    (mats[4], 0, 4),
                                ],
                                &[(0, &mix.mixed)],
                            )?;
                            (old, mix.inject)
                        } else {
                            gpu.qsa_mix_pipe(l, mats, mhc_mats, &lw.hc_attn_norm, &res)?
                        };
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
assert old in s
s=s.replace(old,new,1)
open(p,'w',encoding='utf-8',newline='').write(s)
print('fallbacks added')
