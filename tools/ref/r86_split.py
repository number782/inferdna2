p = r'crates/inferdna2-engine/src/qwen4exp.rs'
s = open(p, encoding='utf-8').read()

# ---------------- GDN split ----------------
i0 = s.index('pub fn gdn_step(')
i1 = s.index('fn rope_partial(')
gdn = '''pub fn gdn_step(
    x: &[f32],
    w: &GdnWeights,
    sh: &GdnShape,
    st: &mut GdnState,
    eps: f32,
) -> Vec<f32> {
    let hidden = sh.hidden;
    let hk = sh.state;
    let hv = sh.state;
    let key_dim = sh.groups * hk;
    let value_dim = sh.rank * hv;
    let conv_ch = 2 * key_dim + value_dim;
    let qkv_out = conv_ch + value_dim;
    assert_eq!(x.len(), hidden);
    assert_eq!(w.qkv_gate.len(), qkv_out * hidden);
    assert_eq!(w.beta_alpha.len(), 2 * sh.rank * hidden);
    assert_eq!(w.ssm_out.len(), hidden * value_dim);
    let qkvz = matvec_rows(w.qkv_gate, qkv_out, hidden, x);
    let ba = matvec_rows(w.beta_alpha, 2 * sh.rank, hidden, x);
    let gn = gdn_pre(&qkvz, &ba, w.conv, w.dt, w.a, w.norm, sh, st, eps);
    matvec_rows(w.ssm_out, hidden, value_dim, &gn)
}

/// Host-side GDN math after the `qkv_gate` and `beta_alpha` projections:
/// returns `gn` (`[value_dim]`) ready for the `ssm_out` projection. Shared by
/// the CPU reference and the GPU offload (which supplies GPU projections).
pub(crate) fn gdn_pre(
    qkvz: &[f32],
    ba: &[f32],
    conv: &[f32],
    dt: &[f32],
    a: &[f32],
    norm: &[f32],
    sh: &GdnShape,
    st: &mut GdnState,
    eps: f32,
) -> Vec<f32> {
    let hk = sh.state;
    let hv = sh.state;
    let key_dim = sh.groups * hk;
    let value_dim = sh.rank * hv;
    let conv_ch = 2 * key_dim + value_dim;
    let qkv_out = conv_ch + value_dim;
    assert_eq!(qkvz.len(), qkv_out);
    assert_eq!(ba.len(), 2 * sh.rank);
    assert_eq!(conv.len(), conv_ch * sh.conv);
    assert_eq!(dt.len(), sh.rank);
    assert_eq!(a.len(), sh.rank);
    assert_eq!(norm.len(), hv);
    assert_eq!(st.conv_hist.len(), conv_ch * (sh.conv - 1));
    assert_eq!(st.delta.len(), sh.rank * hv * hk);

    let qkv = &qkvz[..conv_ch];
    let z = &qkvz[conv_ch..];
    let mut b = vec![0f32; sh.rank];
    let mut gate = vec![0f32; sh.rank];
    for h in 0..sh.rank {
        b[h] = 1.0 / (1.0 + (-ba[h]).exp());
        let ab = ba[sh.rank + h] + dt[h];
        let sp = if ab > 20.0 {
            ab
        } else if ab < -20.0 {
            0.0
        } else {
            (1.0 + ab.exp()).ln()
        };
        gate[h] = sp * a[h];
    }
    // Depthwise causal conv (kernel K, history K-1) + SiLU.
    let kk = sh.conv - 1;
    let mut y = vec![0f32; conv_ch];
    for c in 0..conv_ch {
        let mut acc = 0f32;
        for k in 0..sh.conv {
            let xv = if k == kk {
                qkv[c]
            } else {
                st.conv_hist[c * kk + k]
            };
            acc += conv[c * sh.conv + k] * xv;
        }
        for k in 0..kk {
            st.conv_hist[c * kk + k] = if k + 1 == kk {
                qkv[c]
            } else {
                st.conv_hist[c * kk + k + 1]
            };
        }
        y[c] = acc / (1.0 + (-acc).exp());
    }
    let qraw = &y[..key_dim];
    let kraw = &y[key_dim..2 * key_dim];
    let vraw = &y[2 * key_dim..conv_ch];
    let l2norm = |src: &[f32]| -> Vec<f32> {
        let mut dst = vec![0f32; sh.groups * hk];
        for h in 0..sh.groups {
            let s = &src[h * hk..(h + 1) * hk];
            let ss: f32 = s.iter().map(|v| v * v).sum();
            let r = 1.0 / (ss + eps).sqrt();
            for d in 0..hk {
                dst[h * hk + d] = s[d] * r;
            }
        }
        dst
    };
    let qn = l2norm(qraw);
    let kn = l2norm(kraw);
    let scale = 1.0 / (sh.state as f32).sqrt();
    let mut out = vec![0f32; value_dim];
    for h_v in 0..sh.rank {
        let h_k = h_v % sh.groups;
        let q = &qn[h_k * hk..(h_k + 1) * hk];
        let k = &kn[h_k * hk..(h_k + 1) * hk];
        let v = &vraw[h_v * hv..(h_v + 1) * hv];
        let dec = gate[h_v].exp();
        let beta = b[h_v];
        let m = &mut st.delta[h_v * hv * hk..(h_v + 1) * hv * hk];
        let mut delta = vec![0f32; hv];
        for j in 0..hv {
            let row = &mut m[j * hk..(j + 1) * hk];
            for i in 0..hk {
                row[i] *= dec;
            }
            let mut s = 0f32;
            for i in 0..hk {
                s += row[i] * k[i];
            }
            delta[j] = (v[j] - s) * beta;
        }
        for j in 0..hv {
            let row = &mut m[j * hk..(j + 1) * hk];
            for i in 0..hk {
                row[i] += delta[j] * k[i];
            }
            let mut s = 0f32;
            for i in 0..hk {
                s += row[i] * q[i];
            }
            out[h_v * hv + j] = s * scale;
        }
    }
    // Gated RMSNorm with sigmoid(z) (qwen4exp difference vs Qwen3.5 SiLU gate).
    let mut gn = vec![0f32; value_dim];
    for h_v in 0..sh.rank {
        let s0 = h_v * hv;
        let ss: f32 = out[s0..s0 + hv].iter().map(|v| v * v).sum();
        let r = 1.0 / (ss / hv as f32 + eps).sqrt();
        for d in 0..hv {
            let sg = 1.0 / (1.0 + (-z[s0 + d]).exp());
            gn[s0 + d] = out[s0 + d] * r * norm[d] * sg;
        }
    }
    gn
}

'''
s = s[:i0] + gdn + s[i1:]

# ---------------- QSA split ----------------
j0 = s.index('/// CPU reference for one QSA attention layer step')
j1 = s.index('/// Wrapper matching the original step API')
qsa = '''/// Host-side QSA math after the five projections (`idx_q`, `idx_k`, `wq`,
/// `wk`, `wv`): indexer query norm/RoPE + key pooling, top-k cell selection,
/// Q/K norm+RoPE, sigmoid gate and GQA attention over selected cells. Returns
/// `(attn[nh*hd], sel, mask, k_n, vraw)`; the caller applies the `wo`
/// projection. Shared by the CPU reference and the GPU offload.
#[allow(clippy::too_many_arguments)]
pub(crate) fn qsa_attention_pre(
    iq: &[f32],
    raw_key: &[f32],
    qg: &[f32],
    kraw: &[f32],
    vraw: &[f32],
    pos: usize,
    k_hist: &[f32],
    v_hist: &[f32],
    pool: &mut QsaKeyPool,
    q_norm: &[f32],
    k_norm: &[f32],
    idx_q_norm: &[f32],
    idx_k_norm: &[f32],
    sh: &QsaAttnShape,
) -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (nh, nkv, hd) = (sh.n_head, sh.n_kv, sh.hd);
    let (ih, idim) = (sh.idx_h, sh.idx_dim);
    assert_eq!(iq.len(), ih * idim);
    assert_eq!(raw_key.len(), idim);
    assert_eq!(qg.len(), nh * 2 * hd);
    assert_eq!(kraw.len(), nkv * hd);
    assert_eq!(vraw.len(), nkv * hd);
    assert_eq!(q_norm.len(), hd);
    assert_eq!(k_norm.len(), hd);
    assert_eq!(idx_q_norm.len(), idim);
    assert_eq!(idx_k_norm.len(), idim);

    // 1) Indexer query rows + raw key; append the key to the pool (may complete
    //    a block, including this token's cell).
    let q_rows = qsa_query_rows(
        iq, idx_q_norm, ih, idim, sh.n_rot.min(idim), sh.theta, sh.eps, pos,
    );
    pool.push_key(raw_key);
    let n_cells = pool.n_cells;
    let n_prev = n_cells - 1;
    assert_eq!(k_hist.len(), n_prev * nkv * hd);
    assert_eq!(v_hist.len(), n_prev * nkv * hd);

    // 2) Selection: completed pool blocks + incomplete tail cells.
    let scores = qsa_indexer_scores(&q_rows, &pool.pooled, ih, idim, None);
    let pool_cells = pool.pool_cells();
    let tail = pool.tail_cells(n_cells as u32);
    let (sel, mask, _) = qsa_select_cells(
        &scores,
        &pool_cells,
        &tail,
        sh.kpool,
        sh.top_k,
        n_cells as u32,
    );

    // 3) Current token's Q (per head: q then gate), K, V.
    let mut q_n = vec![0f32; nh * hd];
    let mut gate = vec![0f32; nh * hd];
    for h in 0..nh {
        let src = &qg[h * 2 * hd..h * 2 * hd + hd];
        let mut ss = 0f32;
        for d in 0..hd {
            ss += src[d] * src[d];
        }
        let r = 1.0 / (ss / hd as f32 + sh.eps).sqrt();
        let dst = &mut q_n[h * hd..(h + 1) * hd];
        for d in 0..hd {
            dst[d] = src[d] * r * q_norm[d];
            gate[h * hd + d] = 1.0 / (1.0 + (-qg[h * 2 * hd + hd + d]).exp());
        }
        rope_partial(dst, pos, sh.n_rot.min(hd), sh.theta);
    }
    let mut k_n = vec![0f32; nkv * hd];
    for kh in 0..nkv {
        let src = &kraw[kh * hd..(kh + 1) * hd];
        let mut ss = 0f32;
        for d in 0..hd {
            ss += src[d] * src[d];
        }
        let r = 1.0 / (ss / hd as f32 + sh.eps).sqrt();
        let dst = &mut k_n[kh * hd..(kh + 1) * hd];
        for d in 0..hd {
            dst[d] = src[d] * r * k_norm[d];
        }
        rope_partial(dst, pos, sh.n_rot.min(hd), sh.theta);
    }
    let kv_n = nkv * hd;

    // 4) GQA attention over selected cells only (mask 0 live / -inf dead).
    let scale = 1.0 / (hd as f32).sqrt();
    let gqa = nh / nkv;
    let mut attn = vec![0f32; nh * hd];
    for h in 0..nh {
        let kh = h / gqa;
        let q = &q_n[h * hd..(h + 1) * hd];
        let mut best = f32::NEG_INFINITY;
        let mut sc = vec![f32::NEG_INFINITY; n_cells];
        for &c in &sel {
            let c = c as usize;
            if c >= n_cells {
                continue;
            }
            let kvec: &[f32] = if c == n_prev {
                &k_n[kh * hd..(kh + 1) * hd]
            } else {
                &k_hist[c * kv_n + kh * hd..c * kv_n + (kh + 1) * hd]
            };
            let mut dot = 0f32;
            for d in 0..hd {
                dot += q[d] * kvec[d];
            }
            let s = dot * scale;
            sc[c] = s;
            if s > best {
                best = s;
            }
        }
        let mut sum = 0f32;
        for s in sc.iter_mut() {
            if *s == f32::NEG_INFINITY {
                continue;
            }
            *s = (*s - best).exp();
            sum += *s;
        }
        for &c in &sel {
            let c = c as usize;
            if c >= n_cells || sc[c] == f32::NEG_INFINITY {
                continue;
            }
            let p = sc[c] / sum;
            let vvec: &[f32] = if c == n_prev {
                &vraw[kh * hd..(kh + 1) * hd]
            } else {
                &v_hist[c * kv_n + kh * hd..c * kv_n + (kh + 1) * hd]
            };
            for d in 0..hd {
                attn[h * hd + d] += p * vvec[d];
            }
        }
        for d in 0..hd {
            attn[h * hd + d] *= gate[h * hd + d];
        }
    }
    (attn, sel, mask, k_n, vraw.to_vec())
}

/// CPU reference for one QSA attention layer step (`build_qsa_sel` +
/// `build_attn_qsa`): five projections with `matvec_rows`, host attention via
/// `qsa_attention_pre`, then the `wo` projection.
pub(crate) fn qsa_attention_step_hist(
    x: &[f32],
    pos: usize,
    k_hist: &[f32],
    v_hist: &[f32],
    pool: &mut QsaKeyPool,
    w: &QsaAttnWeights,
    sh: &QsaAttnShape,
) -> (Vec<f32>, Vec<u32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let (hidden, nh, nkv, hd) = (sh.hidden, sh.n_head, sh.n_kv, sh.hd);
    let (ih, idim) = (sh.idx_h, sh.idx_dim);
    assert_eq!(x.len(), hidden);
    assert_eq!(w.wq.len(), nh * 2 * hd * hidden);
    assert_eq!(w.wk.len(), nkv * hd * hidden);
    assert_eq!(w.wv.len(), nkv * hd * hidden);
    assert_eq!(w.wo.len(), hidden * nh * hd);
    assert_eq!(w.q_norm.len(), hd);
    assert_eq!(w.k_norm.len(), hd);
    assert_eq!(w.idx_q.len(), ih * idim * hidden);
    assert_eq!(w.idx_k.len(), idim * hidden);
    assert_eq!(w.idx_q_norm.len(), idim);
    assert_eq!(w.idx_k_norm.len(), idim);

    let iq = matvec_rows(w.idx_q, ih * idim, hidden, x);
    let raw_key = matvec_rows(w.idx_k, idim, hidden, x);
    let qg = matvec_rows(w.wq, nh * 2 * hd, hidden, x);
    let kraw = matvec_rows(w.wk, nkv * hd, hidden, x);
    let vraw = matvec_rows(w.wv, nkv * hd, hidden, x);
    let (attn, sel, mask, k_n, vraw) = qsa_attention_pre(
        &iq,
        &raw_key,
        &qg,
        &kraw,
        &vraw,
        pos,
        k_hist,
        v_hist,
        pool,
        w.q_norm,
        w.k_norm,
        w.idx_q_norm,
        w.idx_k_norm,
        sh,
    );
    let out = matvec_rows(w.wo, hidden, nh * hd, &attn);
    (out, sel, mask, k_n, vraw)
}

'''
s = s[:j0] + qsa + s[j1:]
open(p, 'w', encoding='utf-8', newline='').write(s)
print('qwen4exp split done')
