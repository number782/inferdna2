//! qwen4exp (Qwen4-35B-A3B) inference foundation.
//!
//! Status: split-GGUF loading/tokenizer (round 41) + model config/plan
//! validation, mHC hyper-connection reference math and BF16 compute kernels
//! (round 50). The full forward graph (mHC-wrapped Gated DeltaNet / QSA sparse
//! attention with indexer + key pool, PLE n-gram embeddings, MoE with
//! IQ1_M/IQ2_XXS/IQ2_XS/IQ3_S experts, MTP block) is not implemented yet; the
//! plan below reports exactly which ops/tensors remain.

use inferdna2_gguf::{dequantize_row, GgmlType, GgufSet};
use inferdna2_model::{ModelConfig, Qwen4Config};

/// Decode one BF16 bit pattern to f32 (exact widening).
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Round-to-nearest-even f32 -> BF16 bit pattern.
pub fn f32_to_bf16(x: f32) -> u16 {
    let b = x.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        // NaN: keep a quiet NaN payload
        return ((b >> 16) | 0x0040) as u16;
    }
    let lsb = (b >> 16) & 1;
    ((b.wrapping_add(0x7fff + lsb)) >> 16) as u16
}

/// Hyper-connection mix result for one token: the mixed single-stream input
/// for the sublayer plus the `hc` scatter logits for the combine step.
pub struct HcMix {
    pub mixed: Vec<f32>,
    pub inject: Vec<f32>,
}

/// Reference mHC read (`build_hc_mix`, non-folded 1/hc weights):
/// 1. grouped RMSNorm per stream: xn[s,i] = rmsnorm(x[s])[i] * w_norm[s,i]
/// 2. fused down+inject: W_down_inject [lo_rank+hc, hc*hidden] @ xn, scaled by
///    1/hc; lo = first `lo_rank` rows, inject = last `hc` rows
/// 3. lo = SiLU(lo); gate = W_up [hc*hidden, lo_rank] @ lo
/// 4. gated[s,i] = xn[s,i] * sigmoid(gate[s,i]); mixed[i] = mean_s gated[s,i]
///
/// `w_down_inject` is row-major `[lo_rank+hc][hc*hidden]`; `w_norm` is
/// `[hc*hidden]` (gamma folded to 1+w by the converter); `w_up` is row-major
/// `[hc*hidden][lo_rank]`.
pub fn mhc_mix(
    x: &[f32],
    hc: usize,
    hidden: usize,
    w_norm: &[f32],
    w_down_inject: &[f32],
    lo_rank: usize,
    w_up: &[f32],
    eps: f32,
) -> HcMix {
    let dim = hc * hidden;
    assert_eq!(x.len(), dim);
    assert_eq!(w_norm.len(), dim);
    let rows = lo_rank + hc;
    assert_eq!(w_down_inject.len(), rows * dim);
    assert_eq!(w_up.len(), dim * lo_rank);
    let mut xn = vec![0f32; dim];
    for s in 0..hc {
        let off = s * hidden;
        let mut ms = 0f32;
        for i in 0..hidden {
            let v = x[off + i];
            ms += v * v;
        }
        let r = 1.0 / (ms / hidden as f32 + eps).sqrt();
        for i in 0..hidden {
            xn[off + i] = x[off + i] * r * w_norm[off + i];
        }
    }
    // Combined down+inject projection, then the default (unfolded) 1/hc scale.
    let mut proj = vec![0f32; rows];
    for r in 0..rows {
        let mut acc = 0f32;
        let wrow = &w_down_inject[r * dim..(r + 1) * dim];
        for j in 0..dim {
            acc += wrow[j] * xn[j];
        }
        proj[r] = acc / hc as f32;
    }
    let mut lo = vec![0f32; lo_rank];
    for r in 0..lo_rank {
        let v = proj[r];
        lo[r] = v / (1.0 + (-v).exp());
    }
    let inject = proj[lo_rank..rows].to_vec();
    let mut mixed = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        for i in 0..hidden {
            let r = off + i;
            let mut gate = 0f32;
            let wrow = &w_up[r * lo_rank..(r + 1) * lo_rank];
            for j in 0..lo_rank {
                gate += wrow[j] * lo[j];
            }
            let sig = 1.0 / (1.0 + (-gate).exp());
            mixed[i] += xn[r] * sig;
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    HcMix { mixed, inject }
}

/// Output (head) mixer reference for `output_hc_norm` / `output_hc_down`
/// [256, hc*hidden] / `output_hc_up` [hc*hidden, 256]: the same grouped
/// RMSNorm -> 1/hc-scaled down -> SiLU -> up -> sigmoid gate -> mean-over-
/// streams as `mhc_mix`, but with no inject rows and no combine output.
/// (tandem `build_hc_mix` at the head passes `w_inject = nullptr`.)
pub fn mhc_head_mix(
    x: &[f32],
    hc: usize,
    hidden: usize,
    w_norm: &[f32],
    w_down: &[f32],
    lo_rank: usize,
    w_up: &[f32],
    eps: f32,
) -> Vec<f32> {
    let dim = hc * hidden;
    assert_eq!(x.len(), dim);
    assert_eq!(w_norm.len(), dim);
    assert_eq!(w_down.len(), lo_rank * dim);
    assert_eq!(w_up.len(), dim * lo_rank);
    let mut xn = vec![0f32; dim];
    for s in 0..hc {
        let off = s * hidden;
        let mut ms = 0f32;
        for i in 0..hidden {
            let v = x[off + i];
            ms += v * v;
        }
        let r = 1.0 / (ms / hidden as f32 + eps).sqrt();
        for i in 0..hidden {
            xn[off + i] = x[off + i] * r * w_norm[off + i];
        }
    }
    let mut lo = vec![0f32; lo_rank];
    for r in 0..lo_rank {
        let mut acc = 0f32;
        let wrow = &w_down[r * dim..(r + 1) * dim];
        for j in 0..dim {
            acc += wrow[j] * xn[j];
        }
        let v = acc / hc as f32;
        lo[r] = v / (1.0 + (-v).exp());
    }
    let mut mixed = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        for i in 0..hidden {
            let r = off + i;
            let mut gate = 0f32;
            let wrow = &w_up[r * lo_rank..(r + 1) * lo_rank];
            for j in 0..lo_rank {
                gate += wrow[j] * lo[j];
            }
            let sig = 1.0 / (1.0 + (-gate).exp());
            mixed[i] += xn[r] * sig;
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    mixed
}

/// Reference mHC write (`build_hc_combine`): w[s] = 2*sigmoid(inject[s]);
/// residual[s,i] += block_out[i] * w[s]. `residual` is `[hc][hidden]`.
pub fn mhc_combine(
    residual: &mut [f32],
    block_out: &[f32],
    inject: &[f32],
    hc: usize,
    hidden: usize,
) {
    assert_eq!(residual.len(), hc * hidden);
    assert_eq!(block_out.len(), hidden);
    assert_eq!(inject.len(), hc);
    for s in 0..hc {
        let w = 2.0 / (1.0 + (-inject[s]).exp());
        let off = s * hidden;
        for i in 0..hidden {
            residual[off + i] += block_out[i] * w;
        }
    }
}

/// PLE n-gram row ids for one token context (`ctx[0]` = current token,
/// `ctx[s]` = predecessor `s` positions back after EOS-cut). Matches the
/// reference `qwen4exp_ple_rows_of`: for each n in 2..=ngram,
/// `mixed = (ctx[0]*m[0]) ^ ... ^ (ctx[n-1]*m[n-1])` (u64 wrapping), then for
/// each of `heads_per_ngram` heads `row = mixed % vocab[h] + offset[h]`.
pub fn ple_rows(
    ctx: &[i64],
    multipliers: &[u64],
    head_offsets: &[u32],
    head_vocab_sizes: &[u32],
    ngram: u32,
    heads_per_ngram: u32,
) -> Vec<u32> {
    let per = heads_per_ngram as usize;
    let n_heads = (ngram as usize - 1) * per;
    assert!(ctx.len() >= ngram as usize);
    assert!(multipliers.len() >= ngram as usize);
    assert!(head_offsets.len() >= n_heads && head_vocab_sizes.len() >= n_heads);
    let mut out = vec![0u32; n_heads];
    for n in 2..=ngram as usize {
        let mut mixed = (ctx[0] as u64).wrapping_mul(multipliers[0]);
        for j in 1..n {
            mixed ^= (ctx[j] as u64).wrapping_mul(multipliers[j]);
        }
        let base = (n - 2) * per;
        for g in 0..per {
            let h = base + g;
            out[h] = (mixed % head_vocab_sizes[h] as u64 + head_offsets[h] as u64) as u32;
        }
    }
    out
}

/// Row ids for each token of a standalone sequence (history before the first
/// token is missing = EOS; an EOS predecessor cuts its older window; a token's
/// own EOS does not cut its own context).
pub fn ple_rows_for_tokens(tokens: &[u32], eos: u32, q: &Qwen4Config) -> Vec<Vec<u32>> {
    let ngram = q.ple_ngram as usize;
    let mut out = Vec::with_capacity(tokens.len());
    for i in 0..tokens.len() {
        let mut ctx = vec![eos as i64; ngram];
        ctx[0] = tokens[i] as i64;
        let mut cut = false;
        for s in 1..ngram {
            if cut {
                ctx[s] = eos as i64;
                continue;
            }
            let t = if i >= s { tokens[i - s] as i64 } else { eos as i64 };
            if t == eos as i64 {
                cut = true;
                ctx[s] = eos as i64;
            } else {
                ctx[s] = t;
            }
        }
        out.push(ple_rows(
            &ctx,
            &q.ple_layer_multipliers,
            &q.ple_head_offsets,
            &q.ple_head_vocab_sizes,
            q.ple_ngram,
            q.ple_heads_per_ngram,
        ));
    }
    out
}

/// Dequantized PLE layer weights (row-major, as produced by `dequantize_row`):
/// `key` [hc*hidden, emb_dim], `value` [hidden, emb_dim], per-stream gammas
/// [hc*hidden], and depthwise conv `[hc*hidden, kern]` (channel-major rows).
pub struct PleWeights<'a> {
    pub key: &'a [f32],
    pub value: &'a [f32],
    pub norm_key: &'a [f32],
    pub norm_query: &'a [f32],
    pub norm_conv: &'a [f32],
    pub conv: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct PleShape {
    pub hc: usize,
    pub hidden: usize,
    pub emb_dim: usize,
    pub kern: usize,
    pub ngram: usize,
}

fn grouped_rmsnorm(x: &[f32], gamma: &[f32], hc: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for s in 0..hc {
        let off = s * hidden;
        let mut ms = 0f32;
        for i in 0..hidden {
            let v = x[off + i];
            ms += v * v;
        }
        let r = 1.0 / (ms / hidden as f32 + eps).sqrt();
        for i in 0..hidden {
            out[off + i] = x[off + i] * r * gamma[off + i];
        }
    }
    out
}

/// CPU reference for one PLE layer step (reference `build_ple`):
/// key/value projections from the gathered n-gram embedding, grouped RMSNorm
/// of key and of the residual streams, per-stream signed-sqrt(s) gate (s is
/// the key·query dot / sqrt(hidden)), gated value broadcast over streams,
/// grouped RMSNorm (`ple_norm_conv`), depthwise causal conv dilated by the
/// n-gram size using `conv_hist` (oldest..newest per channel, updated in
/// place), SiLU, then `hidden[s][i] += gated[s][i] + conv_out[s][i]`.
pub fn ple_layer(
    hidden_state: &mut [f32],
    emb: &[f32],
    w: &PleWeights,
    sh: &PleShape,
    conv_hist: &mut [f32],
    eps: f32,
) {
    let (hc, hidden, emb_dim, kern, ngram) = (sh.hc, sh.hidden, sh.emb_dim, sh.kern, sh.ngram);
    let hc_dim = hc * hidden;
    assert_eq!(hidden_state.len(), hc_dim);
    assert_eq!(emb.len(), emb_dim);
    assert_eq!(w.key.len(), hc_dim * emb_dim);
    assert_eq!(w.value.len(), hidden * emb_dim);
    assert_eq!(w.norm_key.len(), hc_dim);
    assert_eq!(w.norm_query.len(), hc_dim);
    assert_eq!(w.norm_conv.len(), hc_dim);
    assert_eq!(w.conv.len(), hc_dim * kern);
    let hist = (kern - 1) * ngram;
    assert_eq!(conv_hist.len(), hc_dim * hist);

    // Key/value projections dominate PLE: use the row-parallel matvec (same
    // per-row accumulation order as the scalar loop).
    let key_out = matvec_rows(&w.key, hc_dim, emb_dim, emb);
    let val_out = matvec_rows(&w.value, hidden, emb_dim, emb);
    let kn = grouped_rmsnorm(&key_out, w.norm_key, hc, hidden, eps);
    let qn = grouped_rmsnorm(hidden_state, w.norm_query, hc, hidden, eps);
    let mut gate = vec![0f32; hc];
    for s in 0..hc {
        let mut dot = 0f32;
        for i in 0..hidden {
            dot += kn[s * hidden + i] * qn[s * hidden + i];
        }
        let sv = dot / (hidden as f32).sqrt();
        let mag = sv.abs().max(1e-6).sqrt();
        let signed = if sv > 0.0 {
            mag
        } else if sv < 0.0 {
            -mag
        } else {
            0.0
        };
        gate[s] = 1.0 / (1.0 + (-signed).exp());
    }
    let mut gated = vec![0f32; hc_dim];
    for s in 0..hc {
        for i in 0..hidden {
            gated[s * hidden + i] = val_out[i] * gate[s];
        }
    }
    let norm = grouped_rmsnorm(&gated, w.norm_conv, hc, hidden, eps);
    let mut conv_out = vec![0f32; hc_dim];
    for c in 0..hc_dim {
        let mut acc = 0f32;
        for k in 0..kern {
            let lag = (kern - 1 - k) * ngram;
            let v = if lag == 0 {
                norm[c]
            } else {
                conv_hist[c * hist + (hist - lag)]
            };
            acc += w.conv[c * kern + k] * v;
        }
        conv_out[c] = acc / (1.0 + (-acc).exp());
    }
    if hist > 0 {
        for c in 0..hc_dim {
            let row = &mut conv_hist[c * hist..(c + 1) * hist];
            row.copy_within(1..hist, 0);
            row[hist - 1] = norm[c];
        }
    }
    for r in 0..hc_dim {
        hidden_state[r] += gated[r] + conv_out[r];
    }
}

/// Gather PLE n-gram rows of `per_layer_token_embd.weight` (`[head_dim,
/// rows]`, Q8_0 in the real model) into one flattened embedding
/// `[rows.len() * head_dim]`, head-major (head h at h*head_dim), applying the
/// optional F32 `per_layer_token_embd.scale` tensor when present.
pub fn ple_embedding(g: &GgufSet, rows: &[u32]) -> Result<Vec<f32>, String> {
    let name = "per_layer_token_embd.weight";
    let t = g.tensor(name).ok_or_else(|| format!("missing {name}"))?;
    let data = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("cannot read {name}"))?;
    if t.dims.len() != 2 {
        return Err(format!("{name}: expected 2-D, got {:?}", t.dims));
    }
    let row_elems = t.dims[0] as usize;
    let nrows = t.dims[1] as usize;
    let (be, bb) = t
        .ty
        .block_layout()
        .ok_or_else(|| format!("{name}: unsupported type {}", t.ty.name()))?;
    if row_elems as u64 % be != 0 {
        return Err(format!("{name}: row length {row_elems} not divisible by block {be}"));
    }
    let row_bytes = (row_elems as u64 / be * bb) as usize;
    let mut out = vec![0f32; rows.len() * row_elems];
    for (h, &r) in rows.iter().enumerate() {
        let r = r as usize;
        if r >= nrows {
            return Err(format!("{name}: row {r} >= {nrows}"));
        }
        let off = r * row_bytes;
        let rb = data
            .get(off..off + row_bytes)
            .ok_or_else(|| format!("{name}: row {r} out of data bounds"))?;
        dequantize_row(
            t.ty,
            rb,
            &mut out[h * row_elems..(h + 1) * row_elems],
        )?;
    }
    if g.tensor("per_layer_token_embd.scale").is_some() {
        if let Some(sb) = g.tensor_bytes("per_layer_token_embd.scale") {
            if sb.len() >= 4 {
                let s = f32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
                if s != 1.0 {
                    for v in &mut out {
                        *v *= s;
                    }
                }
            }
        }
    }
    Ok(out)
}

/// Real-model PLE smoke: n-gram hash rows for a fixed sample token sequence,
/// table gather from the split GGUF, and embedding statistics.
pub fn qwen4exp_ple_sample(g: &GgufSet) -> Result<Vec<String>, String> {
    let cfg = ModelConfig::from_gguf_set(g)?;
    let q4 = cfg.qwen4.as_ref().ok_or("not a qwen4exp model")?;
    let tokens: [u32; 5] = [11751, 13, 198, 32, 13];
    let rows = ple_rows_for_tokens(&tokens, q4.ple_eos, q4);
    let mut out = Vec::new();
    out.push(format!(
        "PLE sample: tokens {:?} (eos {}), {} heads/token",
        tokens, q4.ple_eos, rows[0].len()
    ));
    for (i, r) in rows.iter().enumerate() {
        out.push(format!("  token[{}]={} rows {:?}", i, tokens[i], r));
    }
    let last = rows.last().unwrap();
    let emb = ple_embedding(g, last)?;
    let n = emb.len();
    let (mut mn, mut mx, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0f64);
    let mut l2 = 0f64;
    for &v in &emb {
        mn = mn.min(v);
        mx = mx.max(v);
        sum += v as f64;
        l2 += (v as f64) * (v as f64);
    }
    out.push(format!(
        "  gathered {} rows -> {} f32; min {:.4} max {:.4} mean {:.4} l2 {:.3}; first 6 {:?}",
        last.len(),
        n,
        mn,
        mx,
        sum / n as f64,
        l2.sqrt(),
        &emb[..6.min(n)]
    ));
    Ok(out)
}

/// QSA lightning-indexer scores for one token (`ggml_lightning_indexer` with
/// every head weight set to `1/sqrt(idx_dim)`):
///   score[key] = (1/sqrt(idx_dim)) * sum_h ReLU(q[h]·key) + mask
/// `q` is `[n_heads][idx_dim]`, `keys` is `[n_keys][idx_dim]`; `visible[k] ==
/// false` (masked pool/key) gives `-inf`.
pub fn qsa_indexer_scores(
    q: &[f32],
    keys: &[f32],
    n_heads: usize,
    idx_dim: usize,
    visible: Option<&[bool]>,
) -> Vec<f32> {
    assert_eq!(q.len(), n_heads * idx_dim);
    assert_eq!(keys.len() % idx_dim, 0);
    let n_keys = keys.len() / idx_dim;
    let scale = 1.0 / (idx_dim as f32).sqrt();
    let mut out = vec![0f32; n_keys];
    for k in 0..n_keys {
        if visible.map(|v| !v[k]).unwrap_or(false) {
            out[k] = f32::NEG_INFINITY;
            continue;
        }
        let key = &keys[k * idx_dim..(k + 1) * idx_dim];
        let mut acc = 0f32;
        for h in 0..n_heads {
            let qh = &q[h * idx_dim..(h + 1) * idx_dim];
            let mut dot = 0f32;
            for d in 0..idx_dim {
                dot += qh[d] * key[d];
            }
            acc += dot.max(0.0);
        }
        out[k] = acc * scale;
    }
    out
}

/// QSA block selection for one token (`build_qsa_sel`): score pools with
/// `qsa_indexer_scores`, keep the top `top_k / kpool` pool blocks (score
/// descending, index tie-break), then the incomplete tail; dead slots (padded
/// members, invisible pools, tail sentinel `n_kv`) become sentinel `n_kv` in
/// the cell list and stay `-inf` in the dense mask.
///
/// `pool_idxs` is `[n_pool][kpool]` member cells (`n_kv` for padded members),
/// `tail_idxs` is `[kpool-1]`. Returns `(sel_cells, mask[n_kv], selected_pools)`.
pub fn qsa_select_cells(
    scores: &[f32],
    pool_idxs: &[u32],
    tail_idxs: &[u32],
    kpool: usize,
    top_k: usize,
    n_kv: u32,
) -> (Vec<u32>, Vec<f32>, Vec<usize>) {
    let n_pool = scores.len();
    assert!(kpool > 0 && top_k >= kpool);
    assert_eq!(pool_idxs.len(), n_pool * kpool);
    assert_eq!(tail_idxs.len(), kpool - 1);
    let n_top_pool = n_pool.min(top_k / kpool);
    let mut order: Vec<usize> = (0..n_pool).collect();
    order.sort_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let selected: Vec<usize> = order.into_iter().take(n_top_pool).collect();
    let mut sel: Vec<u32> = Vec::with_capacity(kpool * n_top_pool + tail_idxs.len());
    for &p in &selected {
        if scores[p].is_finite() {
            sel.extend_from_slice(&pool_idxs[p * kpool..(p + 1) * kpool]);
        } else {
            sel.extend(std::iter::repeat(n_kv).take(kpool));
        }
    }
    sel.extend_from_slice(tail_idxs);
    let mut mask = vec![f32::NEG_INFINITY; n_kv as usize];
    for &c in &sel {
        if c < n_kv {
            mask[c as usize] = 0.0;
        }
    }
    (sel, mask, selected)
}

/// Dequantized qwen4exp Gated DeltaNet layer weights (row-major f32)
/// (`build_layer_attn_linear`): fused `attn_qkv_gate` [conv_ch + value_dim,
/// hidden] (qkv rows then z/gate rows), fused `ssm_beta_alpha` [2*rank, hidden]
/// (beta rows 0..rank, alpha rows rank..2*rank), depthwise conv
/// `ssm_conv1d` [conv_ch, conv_kernel], `ssm_dt.bias`/`ssm_a` [rank],
/// `ssm_norm` [state], `ssm_out` [hidden, value_dim].
pub struct GdnWeights<'a> {
    pub qkv_gate: &'a [f32],
    pub beta_alpha: &'a [f32],
    pub conv: &'a [f32],
    pub dt: &'a [f32],
    pub a: &'a [f32],
    pub norm: &'a [f32],
    pub ssm_out: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct GdnShape {
    pub hidden: usize,
    pub groups: usize,
    pub rank: usize,
    pub state: usize,
    pub conv: usize,
}

/// Per-layer GDN recurrent state: conv history `[conv_ch][conv-1]` and delta
/// state `[rank][state][state]`.
pub struct GdnState {
    pub conv_hist: Vec<f32>,
    pub delta: Vec<f32>,
}

impl GdnState {
    pub fn new(sh: &GdnShape) -> Self {
        let key_dim = sh.groups * sh.state;
        let value_dim = sh.rank * sh.state;
        let conv_ch = 2 * key_dim + value_dim;
        Self {
            conv_hist: vec![0f32; conv_ch * (sh.conv - 1)],
            delta: vec![0f32; sh.rank * sh.state * sh.state],
        }
    }
}

/// Thread count for the Qwen4 CPU reference (`INF_QWEN4_THREADS`, default all
/// logical CPUs up to 16). Rows are independent so results are bit-identical
/// to the sequential path.
pub(crate) fn qwen4_threads() -> usize {
    std::env::var("INF_QWEN4_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or_else(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        })
        .clamp(1, 16)
}

/// Row-parallel f32 matvec (same per-row accumulation order as the scalar
/// loop; only large matrices are split, small ones stay inline).
pub(crate) fn matvec_rows_par(
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    nt: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; out_dim];
    if nt <= 1 || out_dim * in_dim < 2_000_000 || out_dim < 2 {
        for r in 0..out_dim {
            let row = &w[r * in_dim..(r + 1) * in_dim];
            let mut acc = 0f32;
            for i in 0..in_dim {
                acc += row[i] * x[i];
            }
            out[r] = acc;
        }
        return out;
    }
    let chunk = out_dim.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, chunk_out) in out.chunks_mut(chunk).enumerate() {
            let a = ci * chunk;
            let len = chunk_out.len();
            s.spawn(move || {
                for (k, slot) in chunk_out.iter_mut().enumerate() {
                    let r = a + k;
                    let row = &w[r * in_dim..(r + 1) * in_dim];
                    let mut acc = 0f32;
                    for i in 0..in_dim {
                        acc += row[i] * x[i];
                    }
                    *slot = acc;
                }
            });
            let _ = len;
        }
    });
    out
}

fn matvec_rows(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    matvec_rows_par(w, out_dim, in_dim, x, qwen4_threads())
}

/// CPU reference for one qwen4exp Gated DeltaNet layer step
/// (`build_layer_attn_linear`): fused QKV+z projection, fused beta/alpha with
/// `beta = sigmoid`, `gate = softplus(alpha + dt) * a`; depthwise causal conv
/// (history updated) + SiLU; per-head L2-norm of q/k (groups=16, state=128);
/// gated delta rule (rank=32 v-heads sharing 16 k-heads, decay `exp(gate)`,
/// `beta`, scale `1/sqrt(state)`); gated RMSNorm with **sigmoid** output gate
/// (qwen4exp's one numerical difference from Qwen3.5's SiLU gate) and
/// `ssm_norm`; then `ssm_out`. Returns the attention output `[hidden]` and
/// advances `st`.
pub fn gdn_step(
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

fn rope_partial(v: &mut [f32], pos: usize, n_rot: usize, theta: f32) {
    let half = n_rot / 2;
    assert!(n_rot <= v.len() && n_rot % 2 == 0);
    for j in 0..half {
        let inv = theta.powf(-2.0 * j as f32 / n_rot as f32);
        let ang = pos as f32 * inv;
        let (c, s) = (ang.cos(), ang.sin());
        let a = v[j];
        let b = v[j + half];
        v[j] = a * c - b * s;
        v[j + half] = b * c + a * s;
    }
}

/// QSA indexer query rows for one token (`build_qsa_sel`): per-head RMSNorm of
/// the indexer query with `index_q_norm` [idx_dim], then partial NeoX RoPE
/// (first `n_rot` dims, half-pairs, `theta^(-2j/n_rot)`) at `pos`. `q_raw` is
/// `[n_heads][idx_dim]`.
pub fn qsa_query_rows(
    q_raw: &[f32],
    norm_q: &[f32],
    n_heads: usize,
    idx_dim: usize,
    n_rot: usize,
    theta: f32,
    eps: f32,
    pos: usize,
) -> Vec<f32> {
    assert_eq!(q_raw.len(), n_heads * idx_dim);
    assert_eq!(norm_q.len(), idx_dim);
    let mut out = vec![0f32; n_heads * idx_dim];
    for h in 0..n_heads {
        let src = &q_raw[h * idx_dim..(h + 1) * idx_dim];
        let mut ss = 0f32;
        for d in 0..idx_dim {
            ss += src[d] * src[d];
        }
        let r = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
        let dst = &mut out[h * idx_dim..(h + 1) * idx_dim];
        for d in 0..idx_dim {
            dst[d] = src[d] * r * norm_q[d];
        }
        rope_partial(dst, pos, n_rot, theta);
    }
    out
}

/// QSA indexer key-pool state (CPU reference): raw indexer keys per KV cell,
/// pooled keys per completed block of `kpool` cells (sequence order; mean over
/// members -> RMSNorm with `index_k_norm` -> partial NeoX RoPE at the block's
/// first member position). Completed blocks are visible to selection as
/// `pool_cells` (`[n_pool*kpool]` member cells); the incomplete trailing block
/// is the tail (`kpool-1` entries, missing cells = `n_valid` sentinel).
pub struct QsaKeyPool {
    pub idx_dim: usize,
    pub kpool: usize,
    pub n_rot: usize,
    pub theta: f32,
    pub eps: f32,
    pub norm_k: Vec<f32>,
    pub raw: Vec<f32>,
    pub pooled: Vec<f32>,
    pub n_cells: usize,
}

impl QsaKeyPool {
    pub fn new(
        idx_dim: usize,
        kpool: usize,
        n_rot: usize,
        theta: f32,
        eps: f32,
        norm_k: Vec<f32>,
    ) -> Self {
        assert!(kpool > 0 && idx_dim > 0 && norm_k.len() == idx_dim);
        Self {
            idx_dim,
            kpool,
            n_rot,
            theta,
            eps,
            norm_k,
            raw: Vec::new(),
            pooled: Vec::new(),
            n_cells: 0,
        }
    }

    pub fn n_pool(&self) -> usize {
        self.pooled.len() / self.idx_dim
    }

    /// Append one cell's raw indexer key. Returns the new pool block index when
    /// this key completes a block (mean -> RMSNorm -> RoPE at first member pos).
    pub fn push_key(&mut self, raw_key: &[f32]) -> Option<usize> {
        assert_eq!(raw_key.len(), self.idx_dim);
        self.raw.extend_from_slice(raw_key);
        self.n_cells += 1;
        if self.n_cells % self.kpool != 0 {
            return None;
        }
        let start = self.n_cells - self.kpool;
        let mut pk = vec![0f32; self.idx_dim];
        for c in start..self.n_cells {
            for d in 0..self.idx_dim {
                pk[d] += self.raw[c * self.idx_dim + d];
            }
        }
        for v in &mut pk {
            *v /= self.kpool as f32;
        }
        let mut ss = 0f32;
        for v in &pk {
            ss += *v * *v;
        }
        let r = 1.0 / (ss / self.idx_dim as f32 + self.eps).sqrt();
        for d in 0..self.idx_dim {
            pk[d] = pk[d] * r * self.norm_k[d];
        }
        rope_partial(&mut pk, start, self.n_rot, self.theta);
        self.pooled.extend_from_slice(&pk);
        Some(self.n_pool() - 1)
    }

    /// Member cells of all completed pool blocks (contiguous in sequence order).
    pub fn pool_cells(&self) -> Vec<u32> {
        (0..(self.n_pool() * self.kpool) as u32).collect()
    }

    /// Tail cells for selection: existing cells of the incomplete block, padded
    /// with the `n_valid` sentinel to `kpool-1` entries.
    pub fn tail_cells(&self, n_valid: u32) -> Vec<u32> {
        let rem = self.n_cells % self.kpool;
        let mut t: Vec<u32> = ((self.n_cells - rem)..self.n_cells)
            .map(|c| c as u32)
            .collect();
        while t.len() < self.kpool - 1 {
            t.push(n_valid);
        }
        t
    }
}

/// Dequantized qwen4exp MoE FFN weights (row-major f32, `build_layer_ffn`):
/// router `ffn_gate_inp` [n_experts, hidden] (F32 in the model), routed experts
/// gate/up [n_experts, ff, hidden] and down [n_experts, hidden, ff] stored
/// expert-major flat slices, and the shared-expert gate vector
/// `ffn_gate_inp_shexp` [hidden], gate/up [shexp_ff, hidden], down
/// [hidden, shexp_ff].
pub struct MoeWeights<'a> {
    pub router: &'a [f32],
    pub gate_exps: &'a [f32],
    pub up_exps: &'a [f32],
    pub down_exps: &'a [f32],
    pub shexp_gate_inp: &'a [f32],
    pub shexp_gate: &'a [f32],
    pub shexp_up: &'a [f32],
    pub shexp_down: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct MoeShape {
    pub n_experts: usize,
    pub n_used: usize,
    pub hidden: usize,
    pub ff: usize,
    pub shexp_ff: usize,
}

pub(crate) fn topk_softmax_rows(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| {
        logits[b]
            .partial_cmp(&logits[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let ids: Vec<usize> = order.into_iter().take(k).collect();
    let mx = ids.iter().map(|&i| logits[i]).fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = ids.iter().map(|&i| (logits[i] - mx).exp()).collect();
    let sum: f32 = exps.iter().sum();
    let ws = exps.into_iter().map(|e| e / sum).collect();
    (ids, ws)
}

/// CPU reference for one qwen4exp MoE block (`build_layer_ffn`):
/// router logits `[n_experts]` = W_router·x, top-`n_used` softmax weights
/// (ties by expert index), each routed expert `down(SiLU(gate·x) * (up·x))`
/// accumulated by weight, plus the shared expert `down_s(SiLU(gate_s·x) *
/// (up_s·x))` gated by `sigmoid(dot(x, ffn_gate_inp_shexp))`.
pub fn moe_step(x: &[f32], w: &MoeWeights, sh: &MoeShape) -> Vec<f32> {
    let (hidden, ff, se) = (sh.hidden, sh.ff, sh.shexp_ff);
    assert_eq!(x.len(), hidden);
    assert!(sh.n_used > 0 && sh.n_used <= sh.n_experts);
    assert_eq!(w.router.len(), sh.n_experts * hidden);
    assert_eq!(w.gate_exps.len(), sh.n_experts * ff * hidden);
    assert_eq!(w.up_exps.len(), sh.n_experts * ff * hidden);
    assert_eq!(w.down_exps.len(), sh.n_experts * hidden * ff);
    assert_eq!(w.shexp_gate_inp.len(), hidden);
    assert_eq!(w.shexp_gate.len(), se * hidden);
    assert_eq!(w.shexp_up.len(), se * hidden);
    assert_eq!(w.shexp_down.len(), hidden * se);

    let logits = matvec_rows(w.router, sh.n_experts, hidden, x);
    let (ids, ws) = topk_softmax_rows(&logits, sh.n_used);
    let mut out = vec![0f32; hidden];
    for (k, &e) in ids.iter().enumerate() {
        let g = matvec_rows(
            &w.gate_exps[e * ff * hidden..(e + 1) * ff * hidden],
            ff,
            hidden,
            x,
        );
        let u = matvec_rows(
            &w.up_exps[e * ff * hidden..(e + 1) * ff * hidden],
            ff,
            hidden,
            x,
        );
        let mut h = vec![0f32; ff];
        for j in 0..ff {
            h[j] = (g[j] / (1.0 + (-g[j]).exp())) * u[j];
        }
        let d = matvec_rows(
            &w.down_exps[e * hidden * ff..(e + 1) * hidden * ff],
            hidden,
            ff,
            &h,
        );
        for i in 0..hidden {
            out[i] += ws[k] * d[i];
        }
    }
    // Shared expert with its own sigmoid gate (one scalar per token).
    let sg = matvec_rows(w.shexp_gate, se, hidden, x);
    let su = matvec_rows(w.shexp_up, se, hidden, x);
    let mut sh_h = vec![0f32; se];
    for j in 0..se {
        sh_h[j] = (sg[j] / (1.0 + (-sg[j]).exp())) * su[j];
    }
    let sh_out = matvec_rows(w.shexp_down, hidden, se, &sh_h);
    let mut dot = 0f32;
    for i in 0..hidden {
        dot += x[i] * w.shexp_gate_inp[i];
    }
    let gate = 1.0 / (1.0 + (-dot).exp());
    for i in 0..hidden {
        out[i] += gate * sh_out[i];
    }
    out
}

/// Dequantized qwen4exp QSA full-attention + indexer weights (row-major f32):
/// `wq` [n_head*2*hd, hidden] (q then gate per head), `wk`/`wv`
/// [n_kv*hd, hidden] (BF16 in the model), `wo` [hidden, n_head*hd],
/// `q_norm`/`k_norm` [hd], `idx_q` [idx_h*idx_dim, hidden] and `idx_k`
/// [idx_dim, hidden] (BF16, with `idx_q_norm`/`idx_k_norm` [idx_dim]).
pub struct QsaAttnWeights<'a> {
    pub wq: &'a [f32],
    pub wk: &'a [f32],
    pub wv: &'a [f32],
    pub wo: &'a [f32],
    pub q_norm: &'a [f32],
    pub k_norm: &'a [f32],
    pub idx_q: &'a [f32],
    pub idx_k: &'a [f32],
    pub idx_q_norm: &'a [f32],
    pub idx_k_norm: &'a [f32],
}

#[derive(Clone, Copy)]
pub struct QsaAttnShape {
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub idx_h: usize,
    pub idx_dim: usize,
    pub kpool: usize,
    pub top_k: usize,
    pub n_rot: usize,
    pub theta: f32,
    pub eps: f32,
}

/// Host-side QSA math after the five projections (`idx_q`, `idx_k`, `wq`,
/// `wk`, `wv`): indexer query norm/RoPE + key pooling, top-k cell selection,
/// Q/K norm+RoPE, sigmoid gate and GQA attention over selected cells. Returns
/// `(attn[nh*hd], sel, mask, k_n, vraw)`; the caller applies the `wo`
/// projection. Shared by the CPU reference and the GPU offload.
///
/// `INF_QWEN4_QSA_HOST_Q8=1` round-trips K/V through the same Q8_0 blocks the
/// GPU QSA path stores (per-32 `amax/127` scale, round-to-nearest int8,
/// clamp, dequant) before attention and history. Opt-in: f32 host QSA is the
/// default fast-mode path (faster; Germany→Berlin matches; France and Germany
/// are both coherent at the near-ties). q8 emulation matches the GPU q8/llama
/// France branch (`France is not London`) at some speed cost.
fn q8_0_roundtrip_inplace(v: &mut [f32]) {
    debug_assert!(v.len() % 32 == 0);
    for blk in v.chunks_mut(32) {
        let amax = blk.iter().fold(0f32, |m, &x| m.max(x.abs()));
        if amax <= 0.0 {
            continue;
        }
        let scale = amax / 127.0;
        let inv = 127.0 / amax;
        for x in blk.iter_mut() {
            let q = (*x * inv).round().clamp(-127.0, 127.0);
            *x = q * scale;
        }
    }
}

fn host_qsa_q8_emulation() -> bool {
    std::env::var("INF_QWEN4_QSA_HOST_Q8")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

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
    if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            eprintln!("[mtp-cmp] host qn0={:.5} gate0={:.5}", q_n[0], gate[0]);
        });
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
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() && kh == 0 {
            eprintln!("[mtp-cmp] host kraw0={:.5} k_norm0={:.5} kn_postrope0={:.5}",
                kraw[0], k_norm[0], dst[0]);
        }
    }
    let kv_n = nkv * hd;
    let emu_q8 = host_qsa_q8_emulation();
    let mut v_cur = Vec::new();
    let mut v_src: &[f32] = vraw;
    if emu_q8 {
        q8_0_roundtrip_inplace(&mut k_n);
        v_cur = vraw.to_vec();
        q8_0_roundtrip_inplace(&mut v_cur);
        v_src = &v_cur;
    }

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
                &v_src[kh * hd..(kh + 1) * hd]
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
    if emu_q8 {
        (attn, sel, mask, k_n, v_cur)
    } else {
        (attn, sel, mask, k_n, vraw.to_vec())
    }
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
    if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
        static ONCE_QG: std::sync::Once = std::sync::Once::new();
        ONCE_QG.call_once(|| {
            eprintln!("[mtp-cmp] host qg0={:.5} gate_raw0={:.5}", qg[0], qg[256]);
        });
    }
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

/// Wrapper matching the original step API (drops the new K/V rows needed by
/// callers that maintain the history between steps).
pub fn qsa_attention_step(
    x: &[f32],
    pos: usize,
    k_hist: &[f32],
    v_hist: &[f32],
    pool: &mut QsaKeyPool,
    w: &QsaAttnWeights,
    sh: &QsaAttnShape,
) -> (Vec<f32>, Vec<u32>, Vec<f32>) {
    let (out, sel, mask, _k, _v) = qsa_attention_step_hist(x, pos, k_hist, v_hist, pool, w, sh);
    (out, sel, mask)
}

/// Block-expert quant types currently decodable by the GPU engine's IQ/GEMV
/// kernels (single-token or grouped depending on type).
fn gpu_kernel_types() -> &'static [GgmlType] {
    &[
        GgmlType::Q4_K,
        GgmlType::Q5_K,
        GgmlType::Q6_K,
        GgmlType::Q8_0,
        GgmlType::BF16,
        GgmlType::IQ2_S,
        GgmlType::IQ3_XXS,
        GgmlType::IQ3_S,
        GgmlType::IQ4_XS,
        GgmlType::IQ4_NL,
    ]
}

/// Validate the qwen4exp tensor layout of a split GGUF and print the
/// inference plan (layers, mHC/PLE/QSA/MoE roles, quant formats, and what the
/// current GPU engine can/cannot execute yet).
pub fn qwen4exp_plan(g: &GgufSet) -> Result<Vec<String>, String> {
    let cfg = ModelConfig::from_gguf_set(g)?;
    let q4 = cfg
        .qwen4
        .as_ref()
        .ok_or("not a qwen4exp model (no qwen4 config)")?;
    let mut out: Vec<String> = Vec::new();
    out.push(format!(
        "qwen4exp config: {} blocks ({} main + {} MTP), hidden {}, heads {}/{}, head_dim {}, vocab {}, context {}",
        cfg.n_layers + q4.nextn_layers,
        cfg.n_layers,
        q4.nextn_layers,
        cfg.hidden,
        cfg.n_heads,
        cfg.n_kv_heads,
        cfg.head_dim,
        cfg.vocab,
        cfg.context_length
    ));
    out.push(format!(
        "  mHC: {} streams, low_rank {}; PLE: layers {:?}, ngram {} x {} heads/ngram, head_dim {}, conv {}; \
         indexer: {} heads x {} keys, top_k {}",
        q4.hc_count,
        q4.hc_low_rank,
        q4.ple_layers,
        q4.ple_ngram,
        q4.ple_heads_per_ngram,
        q4.ple_head_dim,
        q4.ple_conv,
        q4.indexer_heads,
        q4.indexer_key_len,
        q4.indexer_top_k
    ));
    out.push(format!(
        "  GDN: groups {}, rank {}, state {}, conv {}, inner {}; full_attention_interval {}",
        q4.ssm_groups,
        q4.ssm_rank,
        q4.ssm_state,
        q4.ssm_conv,
        q4.ssm_inner,
        q4.full_interval
    ));
    let n_blocks = cfg.n_layers + q4.nextn_layers;
    let mut missing: Vec<String> = Vec::new();
    let mut present = 0usize;
    let mut need = |name: String, missing: &mut Vec<String>, present: &mut usize| {
        if g.tensor(&name).is_some() {
            *present += 1;
        } else {
            missing.push(name);
        }
    };
    for l in 0..cfg.n_layers {
        let pre = format!("blk.{l}.");
        let recur = q4
            .recurrent_layers
            .get(l as usize)
            .copied()
            .unwrap_or_else(|| (l + 1) % q4.full_interval != 0);
        for t in [
            "hc_attn_norm.weight",
            "hc_attn_up.weight",
            "hc_attn_down_inject.weight",
            "hc_ffn_norm.weight",
            "hc_ffn_up.weight",
            "hc_ffn_down_inject.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
        ] {
            need(format!("{pre}{t}"), &mut missing, &mut present);
        }
        if recur {
            for t in [
                "attn_qkv_gate.weight",
                "ssm_a",
                "ssm_beta_alpha.weight",
                "ssm_conv1d.weight",
                "ssm_dt.bias",
                "ssm_norm.weight",
                "ssm_out.weight",
            ] {
                need(format!("{pre}{t}"), &mut missing, &mut present);
            }
        } else {
            for t in [
                "attn_q.weight",
                "attn_k.weight",
                "attn_v.weight",
                "attn_output.weight",
                "attn_q_norm.weight",
                "attn_k_norm.weight",
                "indexer.q_proj.weight",
                "indexer.k_proj.weight",
                "indexer.q_norm.weight",
                "indexer.k_norm.weight",
            ] {
                need(format!("{pre}{t}"), &mut missing, &mut present);
            }
        }
        if q4.ple_layers.contains(&l) {
            for t in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_conv1d.weight",
                "ple_norm_conv.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
            ] {
                need(format!("{pre}{t}"), &mut missing, &mut present);
            }
        }
    }
    // MTP block (last block): mHC attention/FFN + full attention + indexer + MoE.
    let mtp = format!("blk.{}.", cfg.n_layers);
    for t in [
        "hc_attn_norm.weight",
        "hc_attn_up.weight",
        "hc_attn_down_inject.weight",
        "hc_ffn_norm.weight",
        "hc_ffn_up.weight",
        "hc_ffn_down_inject.weight",
        "attn_q.weight",
        "attn_k.weight",
        "attn_v.weight",
        "attn_output.weight",
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "indexer.q_proj.weight",
        "indexer.k_proj.weight",
        "indexer.q_norm.weight",
        "indexer.k_norm.weight",
        "ffn_gate_inp.weight",
        "ffn_gate_inp_shexp.weight",
        "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight",
        "ffn_down_shexp.weight",
        "ffn_gate_exps.weight",
        "ffn_up_exps.weight",
        "ffn_down_exps.weight",
        "nextn.eh_proj.weight",
        "nextn.enorm.weight",
        "nextn.hnorm.weight",
        "nextn.hc_head_norm.weight",
        "nextn.hc_head_down.weight",
        "nextn.hc_head_up.weight",
    ] {
        need(format!("{mtp}{t}"), &mut missing, &mut present);
    }
    for t in [
        "token_embd.weight",
        "output.weight",
        "output_hc_norm.weight",
        "output_hc_down.weight",
        "output_hc_up.weight",
        "per_layer_token_embd.weight",
    ] {
        need(t.to_string(), &mut missing, &mut present);
    }
    out.push(format!(
        "  required tensor roles: {} present, {} missing{}",
        present,
        missing.len(),
        if missing.is_empty() {
            String::new()
        } else {
            format!(" ({})", missing.join(", "))
        }
    ));
    let mut hist: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    let gpu = gpu_kernel_types();
    let mut unsupported: std::collections::BTreeMap<String, usize> =
        std::collections::BTreeMap::new();
    let mut total_bytes = 0u64;
    let mut n_tensors = 0usize;
    for (t, _) in g.tensors() {
        n_tensors += 1;
        total_bytes += t.byte_size;
        *hist.entry(t.ty.name().to_string()).or_default() += 1;
        if !gpu.contains(&t.ty) {
            *unsupported.entry(t.ty.name().to_string()).or_default() += 1;
        }
    }
    out.push(format!(
        "  tensors: {} across {} shard(s), {:.1} MiB; quant histogram: {}",
        n_tensors,
        g.shards.len(),
        total_bytes as f64 / 1048576.0,
        hist.iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    if let Some(t) = g.tensor("per_layer_token_embd.weight") {
        out.push(format!(
            "  PLE table: dims {:?} type {}, {:.1} MiB",
            t.dims,
            t.ty.name(),
            t.byte_size as f64 / 1048576.0
        ));
    }
    let mut ex_hist: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
    for l in 0..cfg.n_layers + q4.nextn_layers {
        for nm in ["ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"] {
            if let Some(t) = g.tensor(&format!("blk.{l}.{nm}.weight")) {
                *ex_hist.entry(t.ty.name().to_string()).or_default() += 1;
            }
        }
    }
    out.push(format!(
        "  expert quant formats: {}",
        ex_hist
            .iter()
            .map(|(k, v)| format!("{k}:{v}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    out.push(format!(
        "  Still missing for qwen4exp forward: QSA GPU sparse attention/top-k selection, GDN engine wiring \
         (real IQ4_XS/BF16 projections), grouped/batched MoE GPU/engine, MTP block, and the engine wiring. Implemented: BF16 GEMV/dequant (round 50), CPU dequant \
         for IQ1_M/IQ2_XXS/IQ2_XS bit-exact vs ggml + single-token GPU GEMV `gemv_iq_extra` (rounds \
         51-52), mHC read/combine GPU kernels + Q8_0 down/up GEMV (round 53; validated vs CPU, max diff \
         4e-7), PLE n-gram hash rows + full PLE layer CPU reference (round 54), PLE table Q8_0 gather + \
         BF16 key/value + `ple_gate`/`ple_norm_gated`/`ple_conv_add` GPU kernels (round 55; pipeline \
         validated vs CPU at hc=4/hidden=2048/emb=2048/kern=4/ngram=3), QSA lightning-indexer scores + \
         top-k pool block/tail cell selection CPU reference (round 56; score = sum_h ReLU(q_h.k)/sqrt(dim)) \
         and GPU score kernel `qsa_score` (round 57; validated vs CPU at 4 heads x 128 dims), GDN \
         single-token CPU reference `gdn_step` (round 58; fused qkv+z, fused beta/alpha, conv, delta \
         rule, sigmoid-gated norm, hand test), QSA key-pool state `QsaKeyPool` (round 59; raw keys, \
         block mean+RMSNorm+partial-NeoX-RoPE pooling at first member pos, query rows, pool/tail cell \
         layout, hand test), MoE block CPU reference `moe_step` (round 61; router top-k softmax, routed \
         experts, shared expert with sigmoid gate, hand test), QSA full-attention step CPU reference \
         `qsa_attention_step` (round 62; indexer query/RoPE, pool push, selection, GQA over selected \
         cells with gates, hand test), GDN GPU pipeline `q4_gnorm` (sigmoid gate) + reused `q35_conv`/\
         `q35_delta` + `gemv_f32` (round 64; validated vs CPU `gdn_step`: max out diff 1.05e-9, conv 0, \
         delta 3.49e-10). \
         Tensors outside current GPU \
         GEMV/GEMM paths: {}",
        if unsupported.is_empty() {
            "none".to_string()
        } else {
            unsupported
                .iter()
                .map(|(k, v)| format!("{k}:{v}"))
                .collect::<Vec<_>>()
                .join(" ")
        }
    ));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_roundtrip_and_exact_values() {
        for v in [0.0f32, 1.0, -2.0, 0.5, 3.5, 0.001953125] {
            let h = f32_to_bf16(v);
            assert_eq!(bf16_to_f32(h), v, "exact f32 value {v} should survive BF16");
        }
        // 1.0 = 0x3f80; widening is a 16-bit shift.
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xbf80), -1.0);
    }

    #[test]
    fn mhc_mix_and_combine_reference_math() {
        // hc=2, hidden=2, lo_rank=1. RMSNorm per stream: both streams have
        // mean-square 1 -> normalized [1,1]; w_norm makes them [2,4,1,3].
        let x = [1.0f32, 1.0, 1.0, 1.0];
        let w_norm = [2.0f32, 4.0, 1.0, 3.0];
        let w_down = [
            // lo row: 0.5*2 + 0.5*4 + 0.5*1 + 0.5*3 = 5
            0.5f32, 0.5, 0.5, 0.5,
            // inject rows (scaled by 1/hc=0.5): row0 -> 5*0.5=2.5, row1 -> 3*0.5=1.5
            1.0, 2.0, 0.0, 0.0,
            0.0, 0.0, 1.0, 2.0,
        ];
        let w_up = [
            // gate rows for stream0 i0,i1 and stream1 i0,i1
            2.0f32, -1.0, 0.5, 0.0,
        ];
        let mix = mhc_mix(&x, 2, 2, &w_norm, &w_down, 1, &w_up, 1e-6);
        let lo = 5.0f32 / 2.0; // 1/hc before SiLU
        let silu_lo = lo / (1.0 + (-lo).exp());
        let g0 = 2.0 * silu_lo;
        let g1 = -1.0 * silu_lo;
        let g2 = 0.5 * silu_lo;
        let g3 = 0.0;
        let s = |v: f32| 1.0 / (1.0 + (-v).exp());
        let mixed = [
            (2.0 * s(g0) + 1.0 * s(g2)) / 2.0,
            (4.0 * s(g1) + 3.0 * s(g3)) / 2.0,
        ];
        assert!((mix.mixed[0] - mixed[0]).abs() < 1e-4);
        assert!((mix.mixed[1] - mixed[1]).abs() < 1e-4);
        assert!((mix.inject[0] - 5.0).abs() < 1e-4);
        assert!((mix.inject[1] - 3.5).abs() < 1e-4);
        // Combine: 2*sigmoid(inject) scales block output into every stream.
        let mut res = [1.0f32, 2.0, 3.0, 4.0];
        mhc_combine(&mut res, &[10.0, -10.0], &mix.inject, 2, 2);
        let w0 = 2.0 / (1.0 + (-5.0f32).exp());
        let w1 = 2.0 / (1.0 + (-3.5f32).exp());
        assert!((res[0] - (1.0 + 10.0 * w0)).abs() < 1e-4);
        assert!((res[1] - (2.0 - 10.0 * w0)).abs() < 1e-4);
        assert!((res[2] - (3.0 + 10.0 * w1)).abs() < 1e-4);
        assert!((res[3] - (4.0 - 10.0 * w1)).abs() < 1e-4);
    }

    #[test]
    fn mhc_head_mix_matches_mix_without_inject() {
        let x = [1.0f32, 2.0, -1.0, 0.5, 0.25, 3.0, -0.5, 1.5];
        let w_norm: Vec<f32> = (0..8).map(|i| 1.0 + 0.125 * i as f32).collect();
        let w_down: Vec<f32> = (0..(2 * 8)).map(|i| ((i * 7) % 11) as f32 * 0.1 - 0.5).collect();
        let w_up: Vec<f32> = (0..(8 * 2)).map(|i| ((i * 5) % 9) as f32 * 0.1 - 0.4).collect();
        let head = mhc_head_mix(&x, 2, 4, &w_norm, &w_down, 2, &w_up, 1e-6);
        // Same math as mhc_mix when the two inject rows are zero.
        let mut w_di = w_down.clone();
        w_di.extend(std::iter::repeat(0.0).take(2 * 8));
        let mix = mhc_mix(&x, 2, 4, &w_norm, &w_di, 2, &w_up, 1e-6);
        for i in 0..4 {
            assert!((head[i] - mix.mixed[i]).abs() < 1e-6, "head {i}: {} vs {}", head[i], mix.mixed[i]);
        }
    }

    #[test]
    fn bf16_gpu_gemv_and_dequant_match_cpu() {
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{alloc_bytes, alloc_f32, mk_set, upload_bytes, vk};

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return, // no GPU available: skip
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let submit = |vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence| {
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        };

        // ---- gemv_bf16: W [2][4] bf16, x [4] f32.
        let wvals = [1.0f32, 2.0, -1.5, 0.25, 0.5, -2.0, 3.0, 4.0];
        let mut wbytes = Vec::new();
        for v in wvals {
            wbytes.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        let wbuf = alloc_bytes(&vk, wbytes.len() as u64).unwrap();
        upload_bytes(&vk, &wbuf, &wbytes).unwrap();
        let xbuf = alloc_f32(&vk, 4, true).unwrap();
        let xval = [1.0f32, 2.0, 3.0, 4.0];
        unsafe {
            let p = vk.map_raw(&xbuf);
            std::ptr::copy_nonoverlapping(xval.as_ptr() as *const u8, p, 16);
            vk.unmap(&xbuf);
        }
        let obuf = alloc_f32(&vk, 2, true).unwrap();
        let set = mk_set(&vk, &kernels.gemv_bf16, &[(&wbuf, 0), (&xbuf, 0), (&obuf, 0)]);
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        kernels.gemv_bf16.dispatch(&vk, cmd, set, &push_u32s(&[0, 4, 2]), [2, 1, 1]);
        submit(&vk, cmd, fence);
        let mut got = [0f32; 2];
        unsafe {
            let p = vk.map_raw(&obuf);
            std::ptr::copy_nonoverlapping(p, got.as_mut_ptr() as *mut u8, 8);
            vk.unmap(&obuf);
        }
        for r in 0..2 {
            let mut acc = 0f32;
            for i in 0..4 {
                acc += bf16_to_f32(f32_to_bf16(wvals[r * 4 + i])) * xval[i];
            }
            assert!((got[r] - acc).abs() < 1e-6, "gemv row {r}: {} vs {acc}", got[r]);
        }

        // ---- deq_bf16: 256 bf16 values -> f32.
        let n = 256usize;
        let mut src = Vec::with_capacity(n);
        let mut wb = Vec::with_capacity(n * 2);
        for i in 0..n {
            let v = ((i as f32) - 128.0) * 0.25;
            let h = f32_to_bf16(v);
            src.push(bf16_to_f32(h));
            wb.extend_from_slice(&h.to_le_bytes());
        }
        let w2 = alloc_bytes(&vk, wb.len() as u64).unwrap();
        upload_bytes(&vk, &w2, &wb).unwrap();
        let o2 = alloc_f32(&vk, n as u64, true).unwrap();
        let set2 = mk_set(&vk, &kernels.deq_bf16, &[(&w2, 0), (&o2, 0)]);
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        kernels.deq_bf16.dispatch(&vk, cmd, set2, &push_u32s(&[0, 0, n as u32]), [1, 1, 1]);
        submit(&vk, cmd, fence);
        let mut out = vec![0f32; n];
        unsafe {
            let p = vk.map_raw(&o2);
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr() as *mut u8, n * 4);
            vk.unmap(&o2);
        }
        for i in 0..n {
            assert_eq!(out[i], src[i], "deq_bf16 index {i}");
        }
    }

    #[test]
    fn extra_iq_dispatch_table_size_and_codes() {
        assert_eq!(crate::iq_extra_ty_code(GgmlType::IQ2_XXS), Some(0));
        assert_eq!(crate::iq_extra_ty_code(GgmlType::IQ2_XS), Some(1));
        assert_eq!(crate::iq_extra_ty_code(GgmlType::IQ1_M), Some(2));
        assert_eq!(crate::iq_extra_ty_code(GgmlType::IQ3_XXS), None);
        assert_eq!(crate::extra_iq_table_bytes().len(), 5666 * 4);
    }

    #[test]
    fn iq_extra_gemv_matches_cpu_dequant() {
        use inferdna2_gguf::iq_tables::extra_table_words;
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{alloc_bytes, alloc_f32, mk_set, upload_bytes, vk};

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return,
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let submit = |vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence| {
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        };
        // Extra tables: KSIGNS@0, KMASK@32, IQ2XXS@34, IQ2XS@546, IQ1S@1570.
        let tw = extra_table_words();
        let mut tbytes = Vec::with_capacity(tw.len() * 4);
        for w in &tw {
            tbytes.extend_from_slice(&w.to_le_bytes());
        }
        let tab = alloc_bytes(&vk, tbytes.len() as u64).unwrap();
        upload_bytes(&vk, &tab, &tbytes).unwrap();

        let in_dim = 512usize;
        let out_dim = 3usize;
        // Synthetic row bytes for each type (2 blocks per row).
        let mk_block = |ty: GgmlType, salt: u8| -> Vec<u8> {
            let (bsz, fill_salt) = match ty {
                GgmlType::IQ2_XXS => (66usize, salt),
                GgmlType::IQ2_XS => (74usize, salt.wrapping_add(3)),
                GgmlType::IQ1_M => (56usize, salt.wrapping_add(7)),
                _ => unreachable!(),
            };
            let mut v: Vec<u8> = (0..bsz).map(|i| ((i * 37 + 11 + fill_salt as usize) & 0xff) as u8).collect();
            match ty {
                GgmlType::IQ2_XXS | GgmlType::IQ2_XS => {
                    // d = 1.0 (f16 0x3c00), little-endian bytes 00 3c.
                    v[0] = 0x00;
                    v[1] = 0x3c;
                }
                GgmlType::IQ1_M => {
                    for b in &mut v[48..56] {
                        *b = 0x33;
                    }
                }
                _ => {}
            }
            v
        };
        let xvals: Vec<f32> = (0..in_dim)
            .map(|i| ((i % 17) as f32 - 8.0) * 0.03125)
            .collect();
        let xbuf = alloc_f32(&vk, in_dim as u64, true).unwrap();
        unsafe {
            let p = vk.map_raw(&xbuf);
            std::ptr::copy_nonoverlapping(xvals.as_ptr() as *const u8, p, in_dim * 4);
            vk.unmap(&xbuf);
        }
        let obuf = alloc_f32(&vk, out_dim as u64, true).unwrap();
        for (ty, ty_code) in [
            (GgmlType::IQ2_XXS, 0u32),
            (GgmlType::IQ2_XS, 1u32),
            (GgmlType::IQ1_M, 2u32),
        ] {
            let mut wbytes = Vec::new();
            for r in 0..out_dim {
                let blk = mk_block(ty, r as u8);
                wbytes.extend_from_slice(&blk);
                wbytes.extend_from_slice(&blk);
            }
            let wbuf = alloc_bytes(&vk, wbytes.len() as u64).unwrap();
            upload_bytes(&vk, &wbuf, &wbytes).unwrap();
            let set = mk_set(
                &vk,
                &kernels.gemv_iq_extra,
                &[(&wbuf, 0), (&xbuf, 0), (&obuf, 0), (&tab, 0)],
            );
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            kernels.gemv_iq_extra.dispatch(
                &vk,
                cmd,
                set,
                &push_u32s(&[0, in_dim as u32, out_dim as u32, ty_code]),
                [out_dim as u32, 1, 1],
            );
            submit(&vk, cmd, fence);
            let mut got = vec![0f32; out_dim];
            unsafe {
                let p = vk.map_raw(&obuf);
                std::ptr::copy_nonoverlapping(p, got.as_mut_ptr() as *mut u8, out_dim * 4);
                vk.unmap(&obuf);
            }
            let row_bytes = wbytes.len() / out_dim;
            for r in 0..out_dim {
                let mut deq = vec![0f32; in_dim];
                dequantize_row(ty, &wbytes[r * row_bytes..(r + 1) * row_bytes], &mut deq).unwrap();
                let expect: f32 = deq.iter().zip(&xvals).map(|(a, b)| a * b).sum();
                let tol = 1e-4 * (1.0 + expect.abs());
                assert!(
                    (got[r] - expect).abs() <= tol,
                    "{ty:?} row {r}: gpu {} vs cpu {expect}",
                    got[r]
                );
            }
        }
    }

    #[test]
    fn mhc_gpu_pipeline_matches_cpu_reference() {
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{
            alloc_bytes, alloc_f32, barrier, dispatch_gemv, mk_set, upload_bytes, vk, MatRef,
        };

        fn f16_bits(x: f32) -> u16 {
            let b = x.to_bits();
            let sign = ((b >> 16) & 0x8000) as u16;
            if x == 0.0 {
                return sign;
            }
            let exp = ((b >> 23) & 0xFF) as i32 - 127 + 15;
            let mant = b & 0x7F_FFFF;
            if exp <= 0 {
                return sign;
            }
            if exp >= 31 {
                return sign | 0x7C00;
            }
            sign | ((exp as u16) << 10) | ((mant >> 13) as u16)
        }
        // Q8_0 encoder for synthetic weights (34 B per 32 values: f16 d + i8 qs).
        fn quant_q8_0(vals: &[f32]) -> Vec<u8> {
            let mut out = Vec::with_capacity(vals.len() / 32 * 34);
            for chunk in vals.chunks_exact(32) {
                let amax = chunk.iter().fold(0f32, |m, &v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d != 0.0 { 1.0 / d } else { 0.0 };
                out.extend_from_slice(&f16_bits(d).to_le_bytes());
                for &v in chunk {
                    out.push((v * id).round().clamp(-127.0, 127.0) as i8 as u8);
                }
            }
            out
        }

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return,
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();

        // Real qwen4exp geometry: hc=4 streams, hidden=2048, lo_rank=256.
        let (hc, hidden, rank) = (4usize, 2048usize, 256usize);
        let dim = hc * hidden;
        let rows = rank + hc;
        let x: Vec<f32> = (0..dim)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) / 100.0)
            .collect();
        let w_norm: Vec<f32> = (0..dim)
            .map(|i| 1.0 + (((i * 7 + 3) % 17) as f32 - 8.0) / 32.0)
            .collect();
        let wd_f: Vec<f32> = (0..rows * dim)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) / 1000.0)
            .collect();
        let wu_f: Vec<f32> = (0..dim * rank)
            .map(|i| (((i * 31 + 5) % 89) as f32 - 44.0) / 1000.0)
            .collect();
        let block_out: Vec<f32> = (0..hidden)
            .map(|i| (((i * 23 + 5) % 67) as f32 - 33.0) / 32.0)
            .collect();
        let wd_q = quant_q8_0(&wd_f);
        let wu_q = quant_q8_0(&wu_f);

        let wd_buf = alloc_bytes(&vk, wd_q.len() as u64).unwrap();
        upload_bytes(&vk, &wd_buf, &wd_q).unwrap();
        let wu_buf = alloc_bytes(&vk, wu_q.len() as u64).unwrap();
        upload_bytes(&vk, &wu_buf, &wu_q).unwrap();
        let host = |vals: &[f32]| -> inferdna2_vulkan::Buffer {
            let b = alloc_f32(&vk, vals.len() as u64, true).unwrap();
            unsafe {
                let p = vk.map_raw(&b);
                std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, p, vals.len() * 4);
                vk.unmap(&b);
            }
            b
        };
        let read = |b: &inferdna2_vulkan::Buffer, n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            unsafe {
                let p = vk.map_raw(b);
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr() as *mut u8, n * 4);
                vk.unmap(b);
            }
            v
        };
        let xb = host(&x);
        let wn_b = host(&w_norm);
        let blk_b = host(&block_out);
        let mut res_b = host(&x);
        let xn_b = alloc_f32(&vk, dim as u64, true).unwrap();
        let proj_b = alloc_f32(&vk, rows as u64, true).unwrap();
        let lo_b = alloc_f32(&vk, rank as u64, true).unwrap();
        let inj_b = alloc_f32(&vk, hc as u64, true).unwrap();
        let gate_b = alloc_f32(&vk, dim as u64, true).unwrap();
        let mix_b = alloc_f32(&vk, hidden as u64, true).unwrap();

        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        // 1) per-stream RMSNorm with folded per-stream gamma.
        let s = mk_set(&vk, &kernels.mhc_norm, &[(&xb, 0), (&wn_b, 0), (&xn_b, 0)]);
        kernels.mhc_norm.dispatch(
            &vk,
            cmd,
            s,
            &push_u32s(&[hidden as u32, hc as u32, 1e-6f32.to_bits()]),
            [hc as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // 2) fused down+inject projection: W Q8_0 [260, 8192] @ xn -> proj[260].
        let s = mk_set(&vk, &kernels.gemv_q8k0, &[(&wd_buf, 0), (&xn_b, 0), (&proj_b, 0)]);
        dispatch_gemv(
            &vk,
            &kernels,
            cmd,
            s,
            &MatRef { off: 0, ty: GgmlType::Q8_0, in_dim: dim as u32, out_dim: rows as u32 },
            0,
        )
        .unwrap();
        barrier(&vk, cmd);
        // 3) lo = SiLU(proj[..rank]/hc), inject = proj[rank..]/hc.
        let s = mk_set(&vk, &kernels.mhc_lo, &[(&proj_b, 0), (&lo_b, 0), (&inj_b, 0)]);
        kernels.mhc_lo.dispatch(
            &vk,
            cmd,
            s,
            &push_u32s(&[rank as u32, hc as u32, (1.0f32 / hc as f32).to_bits()]),
            [rank.div_ceil(256) as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // 4) up projection: W Q8_0 [8192, 256] @ lo -> gate[8192].
        let s = mk_set(&vk, &kernels.gemv_q8k0, &[(&wu_buf, 0), (&lo_b, 0), (&gate_b, 0)]);
        dispatch_gemv(
            &vk,
            &kernels,
            cmd,
            s,
            &MatRef { off: 0, ty: GgmlType::Q8_0, in_dim: rank as u32, out_dim: dim as u32 },
            0,
        )
        .unwrap();
        barrier(&vk, cmd);
        // 5) gated mean over streams -> mixed[hidden].
        let s = mk_set(&vk, &kernels.mhc_mixed, &[(&xn_b, 0), (&gate_b, 0), (&mix_b, 0)]);
        kernels.mhc_mixed.dispatch(
            &vk,
            cmd,
            s,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // 6) combine: residual += block_out * 2*sigmoid(inject) per stream.
        let s = mk_set(&vk, &kernels.mhc_combine, &[(&res_b, 0), (&blk_b, 0), (&inj_b, 0)]);
        kernels.mhc_combine.dispatch(
            &vk,
            cmd,
            s,
            &push_u32s(&[hidden as u32, hc as u32]),
            [hidden.div_ceil(256) as u32, hc as u32, 1],
        );
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);

        let got_mix = read(&mix_b, hidden);
        let got_res = read(&res_b, dim);
        // CPU reference on the dequantized Q8_0 weights.
        let mut wd_cpu = vec![0f32; rows * dim];
        dequantize_row(GgmlType::Q8_0, &wd_q, &mut wd_cpu).unwrap();
        let mut wu_cpu = vec![0f32; dim * rank];
        dequantize_row(GgmlType::Q8_0, &wu_q, &mut wu_cpu).unwrap();
        let mix = mhc_mix(&x, hc, hidden, &w_norm, &wd_cpu, rank, &wu_cpu, 1e-6);
        let mut res_cpu = x.clone();
        mhc_combine(&mut res_cpu, &block_out, &mix.inject, hc, hidden);
        let mut max_mix = 0f32;
        for i in 0..hidden {
            let d = (got_mix[i] - mix.mixed[i]).abs();
            max_mix = max_mix.max(d);
            assert!(
                d <= 1e-5 * (1.0 + mix.mixed[i].abs()),
                "mhc mixed[{i}]: gpu {} vs cpu {} (diff {d})",
                got_mix[i],
                mix.mixed[i]
            );
        }
        let mut max_res = 0f32;
        for i in 0..dim {
            let d = (got_res[i] - res_cpu[i]).abs();
            max_res = max_res.max(d);
            assert!(
                d <= 1e-5 * (1.0 + res_cpu[i].abs()),
                "mhc residual[{i}]: gpu {} vs cpu {} (diff {d})",
                got_res[i],
                res_cpu[i]
            );
        }
        eprintln!("mhc GPU vs CPU: max mix diff {max_mix:.2e}, max residual diff {max_res:.2e}");
    }

    fn test_q4cfg(ngram: u32, per: u32, mult: Vec<u64>, off: Vec<u32>, vocab: Vec<u32>) -> Qwen4Config {
        Qwen4Config {
            full_interval: 4,
            hc_count: 4,
            hc_low_rank: 256,
            rope_dim: 64,
            rope_sections: vec![11, 11, 10, 0],
            kpool: 4,
            ssm_conv: 4,
            ssm_state: 128,
            ssm_groups: 16,
            ssm_rank: 32,
            ssm_inner: 4096,
            indexer_heads: 4,
            indexer_key_len: 128,
            indexer_top_k: 2048,
            compress_ratios: vec![1; 41],
            recurrent_layers: vec![true; 41],
            ple_layers: vec![1],
            ple_ngram: ngram,
            ple_heads_per_ngram: per,
            ple_conv: 4,
            ple_eos: 2,
            ple_head_dim: 128,
            ple_layer_multipliers: mult,
            ple_head_offsets: off,
            ple_head_vocab_sizes: vocab,
            nextn_layers: 1,
        }
    }

    #[test]
    fn ple_rows_hash_matches_reference_formula() {
        // ngram=3, 2 heads per ngram -> 4 heads. ctx=[2,1,4].
        // n=2: mixed=(2*3)^(1*5)=6^5=3; n=3: 3^(4*7=28)=31.
        let r = ple_rows(
            &[2, 1, 4],
            &[3, 5, 7],
            &[10, 20, 30, 40],
            &[100, 100, 100, 100],
            3,
            2,
        );
        assert_eq!(r, vec![13, 23, 61, 71]);
        // Per-head modulo/offset: n=2 mixed=3 -> 3%7+0, 3%13+1000;
        // n=3 mixed=31 -> 31%3+0, 31%11+5.
        let r = ple_rows(
            &[2, 1, 4],
            &[3, 5, 7],
            &[0, 1000, 0, 5],
            &[7, 13, 3, 11],
            3,
            2,
        );
        assert_eq!(r, vec![3, 1003, 1, 14]);
        // u64 wrapping multiply is well-defined: large multiplier.
        let big = 0x9E37_79B9_7F4A_7C15u64;
        let r = ple_rows(&[1, 0], &[big, 1], &[0], &[1000], 2, 1);
        assert_eq!(r[0], (big % 1000) as u32);
    }

    #[test]
    fn ple_rows_for_tokens_cut_on_eos() {
        // ngram=3, per_ngram=2, multipliers [3,5,7], vocab 1000 each, offset 0.
        let q4 = test_q4cfg(3, 2, vec![3, 5, 7], vec![0; 4], vec![1000; 4]);
        // eos=2; tokens [5, 2, 7].
        // i0 ctx [5,2,2]: n2=5*3^2*5=15^10=5; n3=15^10^(2*7=14)=11 -> [5,5,11,11]
        // i1 (own EOS does not cut): ctx [2,5,2]: n2=6^25=31; n3=6^25^14=17
        // i2: predecessor 2 is EOS -> cut ctx [7,2,2]: n2=21^10=31; n3=21^10^14=17
        let rows = ple_rows_for_tokens(&[5, 2, 7], 2, &q4);
        assert_eq!(
            rows,
            vec![
                vec![5, 5, 11, 11],
                vec![31, 31, 17, 17],
                vec![31, 31, 17, 17],
            ]
        );
    }

    #[test]
    fn ple_layer_reference_hand_case() {
        // hc=2, hidden=2, emb_dim=2, kern=2, ngram=2 -> history len (2-1)*2=2.
        let sh = PleShape { hc: 2, hidden: 2, emb_dim: 2, kern: 2, ngram: 2 };
        let ones = [1f32; 4];
        let key = [1f32; 8]; // [hc*hidden=4][emb=2]
        let value = [1f32; 4]; // [hidden=2][emb=2]
        // conv rows [channel][k=0(lag2), k=1(lag0)]:
        let conv = [0.5f32, 1.0, 0.5, 1.0, 0.5, 1.0, 0.5, 1.0];
        let w = PleWeights {
            key: &key,
            value: &value,
            norm_key: &ones,
            norm_query: &ones,
            norm_conv: &ones,
            conv: &conv,
        };
        // hidden streams [1,1],[1,1]; emb=[1,1]; norm_key=ones -> kn=[1,1,...];
        // norm_query=ones, hidden rms=1 -> qn=[1,1,...];
        // dot=2/sqrt(2), gate=sigmoid(sqrt(dot)); value=[2,2]; gated=2*gate;
        // norm_conv of constant 2*gate -> [1,1] each stream; conv raw = 1.0
        // (lag2 history zero + lag0*1.0), silu(1.0).
        let s = 2.0f32 / 2f32.sqrt();
        let gate = 1.0 / (1.0 + (-s.sqrt()).exp());
        let silu1 = 1.0 / (1.0 + (-1.0f32).exp());
        let expect = 1.0 + 2.0 * gate + silu1;

        let mut hist = [0f32; 4 * 2];
        let mut hidden = [1f32; 4];
        ple_layer(&mut hidden, &[1.0, 1.0], &w, &sh, &mut hist, 1e-6);
        for v in hidden {
            assert!((v - expect).abs() < 1e-5, "got {v}, expect {expect}");
        }
        // History per channel: oldest dropped, current normalized value (=1) kept.
        for (i, &v) in hist.iter().enumerate() {
            let e = if i % 2 == 1 { 1.0 } else { 0.0 };
            assert!((v - e).abs() < 1e-5, "hist[{i}] = {v}, expect {e}");
        }

        // Second call with preloaded lag-2 history = 3.0 -> raw conv = 0.5*3 + 1*1 = 2.5.
        let mut hist = [3f32, 0.0, 3.0, 0.0, 3.0, 0.0, 3.0, 0.0];
        let mut hidden = [1f32; 4];
        let silu25 = 2.5 / (1.0 + (-2.5f32).exp());
        let expect2 = 1.0 + 2.0 * gate + silu25;
        ple_layer(&mut hidden, &[1.0, 1.0], &w, &sh, &mut hist, 1e-6);
        for v in hidden {
            assert!((v - expect2).abs() < 1e-5, "got {v}, expect {expect2}");
        }
        for (i, &v) in hist.iter().enumerate() {
            let e = if i % 2 == 1 { 1.0 } else { 0.0 };
            assert!((v - e).abs() < 1e-5, "hist[{i}] = {v}, expect {e}");
        }
    }

    #[test]
    fn ple_gpu_pipeline_matches_cpu_reference() {
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{
            alloc_bytes, alloc_f32, barrier, dispatch_gemv, mk_set, upload_bytes, vk, MatRef,
        };

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return,
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();

        // Real qwen4exp PLE geometry: hc=4, hidden=2048, emb=2048 (16 heads x
        // 128), conv kern=4 dilated by ngram=3 -> history 9 per channel.
        let (hc, hidden, emb_dim, kern, ngram) = (4usize, 2048usize, 2048usize, 4usize, 3usize);
        let hist = (kern - 1) * ngram;
        let hc_dim = hc * hidden;

        let key_f: Vec<f32> = (0..hc_dim * emb_dim)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) / 2200.0)
            .collect();
        let val_f: Vec<f32> = (0..hidden * emb_dim)
            .map(|i| (((i * 31 + 5) % 89) as f32 - 44.0) / 2200.0)
            .collect();
        let conv_f: Vec<f32> = (0..hc_dim * kern)
            .map(|i| (((i * 17 + 3) % 67) as f32 - 33.0) / 80.0)
            .collect();
        let gamma_key: Vec<f32> = (0..hc_dim)
            .map(|i| 1.0 + (((i * 5 + 1) % 9) as f32 - 4.0) / 32.0)
            .collect();
        let gamma_query: Vec<f32> = (0..hc_dim)
            .map(|i| 1.0 + (((i * 3 + 2) % 11) as f32 - 5.0) / 32.0)
            .collect();
        let gamma_conv: Vec<f32> = (0..hc_dim)
            .map(|i| 1.0 + (((i * 7 + 4) % 13) as f32 - 6.0) / 32.0)
            .collect();
        let emb: Vec<f32> = (0..emb_dim)
            .map(|i| (((i * 13 + 7) % 101) as f32 - 50.0) / 50.0)
            .collect();
        let hidden_init: Vec<f32> = (0..hc_dim)
            .map(|i| 1.0 + (((i * 7 + 3) % 17) as f32 - 8.0) / 16.0)
            .collect();

        // Encode weights to BF16 bytes; CPU reference uses their BF16 decode.
        let to_bf16 = |vals: &[f32]| -> (Vec<u8>, Vec<f32>) {
            let mut b = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                b.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
            }
            let mut d = vec![0f32; vals.len()];
            dequantize_row(GgmlType::BF16, &b, &mut d).unwrap();
            (b, d)
        };
        let (key_b, key_d) = to_bf16(&key_f);
        let (val_b, val_d) = to_bf16(&val_f);
        let (conv_b, conv_d) = to_bf16(&conv_f);

        let host = |vals: &[f32]| -> inferdna2_vulkan::Buffer {
            let b = alloc_f32(&vk, vals.len() as u64, true).unwrap();
            unsafe {
                let p = vk.map_raw(&b);
                std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, p, vals.len() * 4);
                vk.unmap(&b);
            }
            b
        };
        let read = |b: &inferdna2_vulkan::Buffer, n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            unsafe {
                let p = vk.map_raw(b);
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr() as *mut u8, n * 4);
                vk.unmap(b);
            }
            v
        };
        let emb_b = host(&emb);
        let hid_b = host(&hidden_init);
        let hist0 = vec![0f32; hc_dim * hist];
        let hist_b = host(&hist0);
        let gkey_b = host(&gamma_key);
        let gq_b = host(&gamma_query);
        let gconv_b = host(&gamma_conv);
        let wkey_buf = alloc_bytes(&vk, key_b.len() as u64).unwrap();
        upload_bytes(&vk, &wkey_buf, &key_b).unwrap();
        let wval_buf = alloc_bytes(&vk, val_b.len() as u64).unwrap();
        upload_bytes(&vk, &wval_buf, &val_b).unwrap();
        let wconv_buf = alloc_bytes(&vk, conv_b.len() as u64).unwrap();
        upload_bytes(&vk, &wconv_buf, &conv_b).unwrap();
        let key_out = alloc_f32(&vk, hc_dim as u64, true).unwrap();
        let val_out = alloc_f32(&vk, hidden as u64, true).unwrap();
        let kn_b = alloc_f32(&vk, hc_dim as u64, true).unwrap();
        let qn_b = alloc_f32(&vk, hc_dim as u64, true).unwrap();
        let gate_b = alloc_f32(&vk, hc as u64, true).unwrap();
        let norm_b = alloc_f32(&vk, hc_dim as u64, true).unwrap();

        let eps_bits = 1e-6f32.to_bits();
        let inv_sqrt_bits = (1.0f32 / (hidden as f32).sqrt()).to_bits();
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        // key = W_key(BF16) @ emb; value = W_value(BF16) @ emb.
        let s = mk_set(&vk, &kernels.gemv_bf16, &[(&wkey_buf, 0), (&emb_b, 0), (&key_out, 0)]);
        dispatch_gemv(
            &vk, &kernels, cmd, s,
            &MatRef { off: 0, ty: GgmlType::BF16, in_dim: emb_dim as u32, out_dim: hc_dim as u32 },
            0,
        )
        .unwrap();
        barrier(&vk, cmd);
        let s = mk_set(&vk, &kernels.gemv_bf16, &[(&wval_buf, 0), (&emb_b, 0), (&val_out, 0)]);
        dispatch_gemv(
            &vk, &kernels, cmd, s,
            &MatRef { off: 0, ty: GgmlType::BF16, in_dim: emb_dim as u32, out_dim: hidden as u32 },
            0,
        )
        .unwrap();
        barrier(&vk, cmd);
        // grouped RMSNorm of key and query (reuse mhc_norm: WG per stream).
        let s = mk_set(&vk, &kernels.mhc_norm, &[(&key_out, 0), (&gkey_b, 0), (&kn_b, 0)]);
        kernels.mhc_norm.dispatch(
            &vk, cmd, s,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&vk, cmd);
        let s = mk_set(&vk, &kernels.mhc_norm, &[(&hid_b, 0), (&gq_b, 0), (&qn_b, 0)]);
        kernels.mhc_norm.dispatch(
            &vk, cmd, s,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // gate = sigmoid(sign(s)*sqrt(max(|s|,1e-6))), s = dot/sqrt(hidden).
        let s = mk_set(&vk, &kernels.ple_gate, &[(&kn_b, 0), (&qn_b, 0), (&gate_b, 0)]);
        kernels.ple_gate.dispatch(
            &vk, cmd, s,
            &push_u32s(&[hidden as u32, hc as u32, inv_sqrt_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // norm = grouped RMSNorm(value * gate, gamma_conv).
        let s = mk_set(
            &vk,
            &kernels.ple_norm_gated,
            &[(&val_out, 0), (&gate_b, 0), (&gconv_b, 0), (&norm_b, 0)],
        );
        kernels.ple_norm_gated.dispatch(
            &vk, cmd, s,
            &push_u32s(&[hidden as u32, hc as u32, eps_bits]),
            [hc as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // conv + silu + history + residual add (updates hid_b and hist_b).
        let s = mk_set(
            &vk,
            &kernels.ple_conv_add,
            &[
                (&norm_b, 0),
                (&hist_b, 0),
                (&wconv_buf, 0),
                (&val_out, 0),
                (&gate_b, 0),
                (&hid_b, 0),
            ],
        );
        kernels.ple_conv_add.dispatch(
            &vk, cmd, s,
            &push_u32s(&[hidden as u32, hc as u32, kern as u32, ngram as u32, hist as u32]),
            [(hc_dim as u32).div_ceil(256), 1, 1],
        );
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);

        let got_hidden = read(&hid_b, hc_dim);
        let got_hist = read(&hist_b, hc_dim * hist);
        // CPU reference.
        let weights = PleWeights {
            key: &key_d,
            value: &val_d,
            norm_key: &gamma_key,
            norm_query: &gamma_query,
            norm_conv: &gamma_conv,
            conv: &conv_d,
        };
        let sh = PleShape { hc, hidden, emb_dim, kern, ngram };
        let mut hidden_cpu = hidden_init.clone();
        let mut hist_cpu = hist0.clone();
        ple_layer(&mut hidden_cpu, &emb, &weights, &sh, &mut hist_cpu, 1e-6);
        let mut max_h = 0f32;
        for i in 0..hc_dim {
            let d = (got_hidden[i] - hidden_cpu[i]).abs();
            max_h = max_h.max(d);
            assert!(
                d <= 1e-4 * (1.0 + hidden_cpu[i].abs()),
                "ple hidden[{i}]: gpu {} vs cpu {} (diff {d})",
                got_hidden[i],
                hidden_cpu[i]
            );
        }
        let mut max_hist = 0f32;
        for i in 0..hc_dim * hist {
            let d = (got_hist[i] - hist_cpu[i]).abs();
            max_hist = max_hist.max(d);
            assert!(
                d <= 1e-4 * (1.0 + hist_cpu[i].abs()),
                "ple hist[{i}]: gpu {} vs cpu {} (diff {d})",
                got_hist[i],
                hist_cpu[i]
            );
        }
        eprintln!("ple GPU vs CPU: max hidden diff {max_h:.2e}, max hist diff {max_hist:.2e}");
    }

    #[test]
    fn qsa_indexer_scores_hand_case() {
        // n_heads=2, idx_dim=2; q heads (1,0) and (0,1).
        // keys: (1,2) -> relu(1)+relu(2)=3; (3,-1) -> relu(3)+relu(-1)=3;
        // (1,-2) -> relu(1)+relu(-2)=1. All scaled by 1/sqrt(2).
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let keys = [1.0f32, 2.0, 3.0, -1.0, 1.0, -2.0];
        let inv = 1.0f32 / 2f32.sqrt();
        let s = qsa_indexer_scores(&q, &keys, 2, 2, None);
        assert!((s[0] - 3.0 * inv).abs() < 1e-6);
        assert!((s[1] - 3.0 * inv).abs() < 1e-6);
        assert!((s[2] - 1.0 * inv).abs() < 1e-6);
        let vis = [true, false, true];
        let s = qsa_indexer_scores(&q, &keys, 2, 2, Some(&vis));
        assert_eq!(s[1], f32::NEG_INFINITY);
        assert!((s[0] - 3.0 * inv).abs() < 1e-6);
        assert!((s[2] - 1.0 * inv).abs() < 1e-6);
    }

    #[test]
    fn qsa_select_cells_top_pools_tail_and_dead_slots() {
        // kpool=4, top_k=8 -> n_top_pool=2; 3 pools of cells 0..12, tail [12,13,14].
        let pool_idxs: Vec<u32> = (0..12).collect();
        let tail = [12u32, 13, 14];
        let scores = [2.0f32, f32::NEG_INFINITY, 0.5];
        let (sel, mask, pools) = qsa_select_cells(&scores, &pool_idxs, &tail, 4, 8, 15);
        assert_eq!(pools, vec![0, 2]);
        assert_eq!(sel, vec![0, 1, 2, 3, 8, 9, 10, 11, 12, 13, 14]);
        assert_eq!(mask.len(), 15);
        for i in 0..15 {
            let e = if i < 4 || i >= 8 { 0.0 } else { f32::NEG_INFINITY };
            assert_eq!(mask[i], e, "mask[{i}]");
        }

        // Padded members and missing tail sentinel (n_kv=12):
        // pool0 [0,1,2,12], pool1 [4,5,6,7], pool2 [8,9,12,12]; tail [10,12,11].
        // top_k=4 -> one pool -> pool0 + tail.
        let pool_idxs = [0u32, 1, 2, 12, 4, 5, 6, 7, 8, 9, 12, 12];
        let tail = [10u32, 12, 11];
        let (sel, mask, pools) = qsa_select_cells(&[2.0f32, 1.0, 0.5], &pool_idxs, &tail, 4, 4, 12);
        assert_eq!(pools, vec![0]);
        assert_eq!(sel, vec![0, 1, 2, 12, 10, 12, 11]);
        for i in 0..12 {
            let e = if matches!(i, 0 | 1 | 2 | 10 | 11) { 0.0 } else { f32::NEG_INFINITY };
            assert_eq!(mask[i], e, "mask2[{i}]");
        }

        // All pool scores invisible: pool cells become sentinels, tail still live.
        let scores = [f32::NEG_INFINITY; 3];
        let (sel, mask, _) = qsa_select_cells(&scores, &pool_idxs, &tail, 4, 8, 12);
        assert_eq!(&sel[..8], &[12u32; 8]);
        assert_eq!(&sel[8..], &[10, 12, 11]);
        for i in 0..12 {
            let e = if i == 10 || i == 11 { 0.0 } else { f32::NEG_INFINITY };
            assert_eq!(mask[i], e, "mask3[{i}]");
        }

        // top_k / kpool truncates the block budget: top_k=7 -> one pool, best score 3.0.
        let (_, _, pools) = qsa_select_cells(&[1.0f32, 3.0, 2.0], &pool_idxs, &tail, 4, 7, 12);
        assert_eq!(pools, vec![1]);
    }

    #[test]
    fn qsa_score_gpu_matches_cpu_reference() {
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{alloc_f32, mk_set, vk};

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return,
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();
        let (n_heads, idx_dim, n_keys) = (4usize, 128usize, 8usize);
        let q: Vec<f32> = (0..n_heads * idx_dim)
            .map(|i| (((i * 29 + 11) % 97) as f32 - 48.0) / 48.0)
            .collect();
        let keys: Vec<f32> = (0..n_keys * idx_dim)
            .map(|i| (((i * 31 + 5) % 89) as f32 - 44.0) / 44.0)
            .collect();
        let visible: Vec<bool> = (0..n_keys).map(|i| i % 3 != 1).collect();
        let mask: Vec<f32> = visible
            .iter()
            .map(|&v| if v { 0.0 } else { f32::NEG_INFINITY })
            .collect();
        let host = |vals: &[f32]| -> inferdna2_vulkan::Buffer {
            let b = alloc_f32(&vk, vals.len() as u64, true).unwrap();
            unsafe {
                let p = vk.map_raw(&b);
                std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, p, vals.len() * 4);
                vk.unmap(&b);
            }
            b
        };
        let q_b = host(&q);
        let k_b = host(&keys);
        let m_b = host(&mask);
        let o_b = alloc_f32(&vk, n_keys as u64, true).unwrap();
        let s = mk_set(
            &vk,
            &kernels.qsa_score,
            &[(&q_b, 0), (&k_b, 0), (&m_b, 0), (&o_b, 0)],
        );
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        kernels.qsa_score.dispatch(
            &vk,
            cmd,
            s,
            &push_u32s(&[
                n_heads as u32,
                idx_dim as u32,
                n_keys as u32,
                (1.0f32 / (idx_dim as f32).sqrt()).to_bits(),
            ]),
            [n_keys as u32, 1, 1],
        );
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let mut got = vec![0f32; n_keys];
        unsafe {
            let p = vk.map_raw(&o_b);
            std::ptr::copy_nonoverlapping(p, got.as_mut_ptr() as *mut u8, n_keys * 4);
            vk.unmap(&o_b);
        }
        let expect = qsa_indexer_scores(&q, &keys, n_heads, idx_dim, Some(&visible));
        let mut max_diff = 0f32;
        for k in 0..n_keys {
            if !visible[k] {
                assert_eq!(got[k], f32::NEG_INFINITY, "masked key {k}");
                assert_eq!(expect[k], f32::NEG_INFINITY);
            } else {
                let d = (got[k] - expect[k]).abs();
                max_diff = max_diff.max(d);
                assert!(
                    d <= 1e-5 * (1.0 + expect[k].abs()),
                    "qsa score[{k}]: gpu {} vs cpu {} (diff {d})",
                    got[k],
                    expect[k]
                );
            }
        }
        eprintln!("qsa_score GPU vs CPU: max diff {max_diff:.2e}");
    }

    #[test]
    fn gdn_step_hand_case() {
        // hidden=2, groups=1, rank=2, state=2, conv=2 -> key_dim=2,
        // value_dim=4, conv_ch=8, qkv_out=12.
        let sh = GdnShape { hidden: 2, groups: 1, rank: 2, state: 2, conv: 2 };
        // qkv = [0,1, 0,1, 1,0,0,1] (q=[0,1], k=[0,1], v=[1,0,0,1]); z=0.
        let mut qkv_gate = vec![0f32; 12 * 2];
        for row in [1usize, 3, 4, 7] {
            qkv_gate[row * 2] = 0.5;
            qkv_gate[row * 2 + 1] = 0.5;
        }
        let beta_alpha = vec![0f32; 4 * 2]; // beta logits 0, alpha logits 0
        let mut conv = vec![0f32; 8 * 2];
        for c in 0..8 {
            conv[c * 2 + 1] = 1.0; // only current value (k=1) contributes
        }
        let dt = [0.0f32, 0.0];
        let a = [0.0f32, 0.0]; // gate = 0 -> decay = 1
        let norm = [1.0f32, 1.0];
        let ssm_out = [1.0f32, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0];
        let w = GdnWeights {
            qkv_gate: &qkv_gate,
            beta_alpha: &beta_alpha,
            conv: &conv,
            dt: &dt,
            a: &a,
            norm: &norm,
            ssm_out: &ssm_out,
        };
        let mut st = GdnState::new(&sh);
        let out = gdn_step(&[1.0, 1.0], &w, &sh, &mut st, 1e-6);

        // silu(1) = s; v = diag(s, s) per v-head after L2 norm of q/k -> [0,1].
        // delta state: hv0 row0 col1 = 0.5*s; hv1 row1 col1 = 0.5*s.
        // out per head: [0, 0.5*s/sqrt(2)]; RMSNorm with sigmoid(z)=0.5 gives
        // [0, 1/sqrt(2)]; ssm_out rows [1,0,1,0]/[0,1,0,1] pick component 1
        // of each head -> [1/sqrt(2), 1/sqrt(2)].
        let s = 1.0 / (1.0 + (-1.0f32).exp());
        let expect = [1.0 / 2.0f32.sqrt(), 1.0 / 2.0f32.sqrt()];
        for i in 0..2 {
            assert!(
                (out[i] - expect[i]).abs() < 1e-4,
                "gdn out[{i}] = {} expect {}",
                out[i],
                expect[i]
            );
        }
        let mut delta_expect = [0f32; 8];
        delta_expect[1] = 0.5 * s;
        delta_expect[7] = 0.5 * s;
        for i in 0..8 {
            assert!(
                (st.delta[i] - delta_expect[i]).abs() < 1e-5,
                "gdn delta[{i}] = {} expect {}",
                st.delta[i],
                delta_expect[i]
            );
        }
        let hist_expect = [0.0f32, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0];
        for i in 0..8 {
            assert!(
                (st.conv_hist[i] - hist_expect[i]).abs() < 1e-5,
                "gdn conv_hist[{i}] = {} expect {}",
                st.conv_hist[i],
                hist_expect[i]
            );
        }
    }

    #[test]
    fn qsa_key_pool_pool_norm_rope_and_layout() {
        let idx_dim = 4usize;
        let kpool = 2usize;
        let n_rot = 2usize; // pairs (0,1)
        let theta = 10000.0f32;
        let eps = 1e-6f32;
        let norm_k = [1.0f32, 2.0, 1.0, 1.0];
        let mut p = QsaKeyPool::new(idx_dim, kpool, n_rot, theta, eps, norm_k.to_vec());

        // Block 0: raw [1,2,0,0], [3,2,0,0] -> mean [2,2,0,0]; RMSNorm over 4
        // dims: ms=2, r=1/sqrt(2+eps), *norm_k -> [2r, 4r, 0, 0]; RoPE at
        // pos 0 is identity.
        assert_eq!(p.push_key(&[1.0, 2.0, 0.0, 0.0]), None);
        assert_eq!(p.push_key(&[3.0, 2.0, 0.0, 0.0]), Some(0));
        assert_eq!(p.n_cells, 2);
        assert_eq!(p.n_pool(), 1);
        assert_eq!(p.pool_cells(), vec![0, 1]);
        assert_eq!(p.tail_cells(2), vec![2]);
        let r = 1.0 / (2.0f32 + eps).sqrt();
        for (i, e) in [2.0 * r, 4.0 * r, 0.0, 0.0].iter().enumerate() {
            assert!((p.pooled[i] - e).abs() < 1e-5, "pool0[{i}] = {} expect {e}", p.pooled[i]);
        }

        // Block 1: raw [0,1,0,0], [0,3,0,0] -> mean [0,2,0,0]; ms=1,
        // r1=1/sqrt(1+eps); * norm_k (dim1 gamma 2) -> [0,4r1,0,0]; RoPE at
        // pos 2 rotates dims (0,1): a=0,b=4r1 -> v0=-4r1*sin(2), v1=4r1*cos(2).
        assert_eq!(p.push_key(&[0.0, 1.0, 0.0, 0.0]), None);
        assert_eq!(p.push_key(&[0.0, 3.0, 0.0, 0.0]), Some(1));
        assert_eq!(p.n_cells, 4);
        assert_eq!(p.pool_cells(), vec![0, 1, 2, 3]);
        assert_eq!(p.tail_cells(4), vec![4]);
        let r1 = 1.0 / (1.0f32 + eps).sqrt();
        let exp1 = [-4.0 * r1 * 2.0f32.sin(), 4.0 * r1 * 2.0f32.cos(), 0.0, 0.0];
        for d in 0..4 {
            let got = p.pooled[idx_dim + d];
            assert!((got - exp1[d]).abs() < 1e-5, "pool1[{d}] = {got} expect {}", exp1[d]);
        }

        // Query rows: 2 heads x 4 dims, norm_q ones; head0 [1,0,0,0] -> RMS
        // over 4 dims (ms=0.25) gives rq=1/sqrt(0.25+eps) -> [rq,0,0,0];
        // head1 [0,1,0,0] -> [0,rq,0,0]; RoPE at pos 1 rotates each (0,1).
        let qraw = [1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let norm_q = [1.0f32; 4];
        let qr = qsa_query_rows(&qraw, &norm_q, 2, idx_dim, n_rot, theta, eps, 1);
        let rq = 1.0 / (0.25f32 + eps).sqrt();
        let (sn, cs) = (1.0f32.sin(), 1.0f32.cos());
        let exp = [rq * cs, rq * sn, 0.0, 0.0, -rq * sn, rq * cs, 0.0, 0.0];
        for i in 0..8 {
            assert!((qr[i] - exp[i]).abs() < 1e-5, "query[{i}] = {} expect {}", qr[i], exp[i]);
        }

        // Tail layout with kpool=4, 2 cells: rem=2 -> cells [0,1] padded to
        // kpool-1=3 entries with the n_valid sentinel (5).
        let mut p4 = QsaKeyPool::new(4, 4, 2, theta, eps, norm_k.to_vec());
        p4.push_key(&[1.0, 0.0, 0.0, 0.0]);
        p4.push_key(&[0.0, 1.0, 0.0, 0.0]);
        assert_eq!(p4.n_pool(), 0);
        assert!(p4.pool_cells().is_empty());
        assert_eq!(p4.tail_cells(5), vec![0, 1, 5]);
    }

    #[test]
    fn moe_step_hand_case() {
        // hidden=2, ff=2, shexp_ff=2, 2 experts; x=[1,0].
        let sh = MoeShape { n_experts: 2, n_used: 1, hidden: 2, ff: 2, shexp_ff: 2 };
        // Router: e0 row [2,0] -> logit 2; e1 row [0,0] -> logit 0.
        let router = [2.0f32, 0.0, 0.0, 0.0];
        // Expert 0: gate rows [1,0],[0,0] -> [1,0]; up rows [.5,.5] -> [.5,.5];
        // down rows [1,0],[0,1] -> [.5*s, 0] where s = silu(1).
        let gate_exps = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let up_exps = [0.5f32, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0];
        let down_exps = [1.0f32, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        // Shared: gate_inp zeros -> sigmoid 0.5; gate rows [1,0],[0,0];
        // up rows [.5,.5]; down rows [1,0],[0,1] -> [.5*s,0] -> scaled .25*s.
        let shexp_gate_inp = [0.0f32, 0.0];
        let shexp_gate = [1.0f32, 0.0, 0.0, 0.0];
        let shexp_up = [0.5f32, 0.5, 0.5, 0.5];
        let shexp_down = [1.0f32, 0.0, 0.0, 1.0];
        let w = MoeWeights {
            router: &router,
            gate_exps: &gate_exps,
            up_exps: &up_exps,
            down_exps: &down_exps,
            shexp_gate_inp: &shexp_gate_inp,
            shexp_gate: &shexp_gate,
            shexp_up: &shexp_up,
            shexp_down: &shexp_down,
        };
        let s = 1.0 / (1.0 + (-1.0f32).exp());

        // n_used=1: expert 0 weight 1 -> .5*s; shared .25*s -> total .75*s.
        let out = moe_step(&[1.0, 0.0], &w, &sh);
        for (i, e) in [0.75 * s, 0.0].iter().enumerate() {
            assert!((out[i] - e).abs() < 1e-5, "moe1[{i}] = {} expect {e}", out[i]);
        }

        // n_used=2: softmax([2,0]) -> w0=e^2/(e^2+1); expert 1 is all zeros,
        // so routed = w0*.5*s, shared .25*s.
        let sh2 = MoeShape { n_experts: 2, n_used: 2, hidden: 2, ff: 2, shexp_ff: 2 };
        let w0 = 2.0f32.exp() / (2.0f32.exp() + 1.0);
        let out = moe_step(&[1.0, 0.0], &w, &sh2);
        let e0 = w0 * 0.5 * s + 0.25 * s;
        for (i, e) in [e0, 0.0].iter().enumerate() {
            assert!((out[i] - e).abs() < 1e-5, "moe2[{i}] = {} expect {e}", out[i]);
        }
    }

    #[test]
    fn qsa_attention_step_hand_case() {
        // hidden=2, 1 q head, 1 kv head, hd=4, idx_h=1, idx_dim=4, kpool=2,
        // top_k=2, n_rot=2. x=[1,0]: q=[1,0,0,0] -> RMSNorm over 4 dims
        // (ms=.25) -> [rq,0,0,0] (RoPE pos 0 identity); gate logits 0 ->
        // sigmoid .5; K weights zero; V row0 [1,0] -> [1,0,0,0].
        let sh = QsaAttnShape {
            hidden: 2,
            n_head: 1,
            n_kv: 1,
            hd: 4,
            idx_h: 1,
            idx_dim: 4,
            kpool: 2,
            top_k: 2,
            n_rot: 2,
            theta: 10000.0,
            eps: 1e-6,
        };
        let mut wq = vec![0f32; 1 * 2 * 4 * 2];
        wq[0] = 1.0; // q dim0 row = [1,0]
        wq[1] = 0.0;
        let wk = vec![0f32; 4 * 2];
        let mut wv = vec![0f32; 4 * 2];
        wv[0] = 1.0; // v dim0 row = [1,0]
        let mut wo = vec![0f32; 2 * 4];
        wo[0] = 1.0; // out0 = attn dim0
        let qn = [1.0f32; 4];
        let kn = [1.0f32; 4];
        let iq = vec![0f32; 4 * 2];
        let ik = vec![0f32; 4 * 2];
        let iqn = [1.0f32; 4];
        let ikn = [1.0f32; 4];
        let w = QsaAttnWeights {
            wq: &wq,
            wk: &wk,
            wv: &wv,
            wo: &wo,
            q_norm: &qn,
            k_norm: &kn,
            idx_q: &iq,
            idx_k: &ik,
            idx_q_norm: &iqn,
            idx_k_norm: &ikn,
        };
        let mut pool = QsaKeyPool::new(4, 2, 2, 10000.0, 1e-6, vec![1.0; 4]);
        let (out, sel, mask) =
            qsa_attention_step(&[1.0, 0.0], 0, &[], &[], &mut pool, &w, &sh);
        assert_eq!(sel, vec![0]);
        assert_eq!(mask, vec![0.0]);
        assert!((out[0] - 0.5).abs() < 1e-5, "out0 = {} expect 0.5", out[0]);
        assert_eq!(out[1], 0.0);

        // pos 1: pool completes block 0 (cells 0,1); selection keeps it
        // (top_k/kpool=1) plus tail sentinel 2; previous cell0 K=0, V=[1,0,0,0],
        // current cell1 V=[1,0,0,0]; scores both 0 -> mean V=[1,0,0,0],
        // gate .5 -> [0.5,0,0,0], wo -> out [0.5,0].
        let k_hist = [0f32; 4];
        let v_hist = [1.0f32, 0.0, 0.0, 0.0];
        let (out, sel, mask) =
            qsa_attention_step(&[1.0, 0.0], 1, &k_hist, &v_hist, &mut pool, &w, &sh);
        assert_eq!(sel, vec![0, 1, 2]); // pool cells [0,1] + tail sentinel 2
        assert_eq!(mask, vec![0.0, 0.0]);
        assert!((out[0] - 0.5).abs() < 1e-5, "out0 pos1 = {} expect 0.5", out[0]);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn gdn_gpu_pipeline_matches_cpu_reference() {
        use inferdna2_kernels::FwdKernels;
        use inferdna2_vulkan::{push_u32s, Vulkan};
        use super::super::{
            alloc_bytes, alloc_f32, barrier, mk_set, upload_bytes, vk,
        };

        let vk = match Vulkan::new() {
            Ok(v) => v,
            Err(_) => return,
        };
        let kernels = match FwdKernels::new(&vk) {
            Ok(k) => k,
            Err(_) => return,
        };
        let cmd_pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(cmd_pool, 1)[0];
        let fence = vk.create_fence();

        // qwen4exp GDN dims: hidden=2, groups=1, rank=1, state=128, conv=2 ->
        // key_dim=128, value_dim=128, conv_ch=384, qkv_out=512.
        let (hidden, groups, rank, state, convk) = (2usize, 1usize, 1usize, 128usize, 2usize);
        let key_dim = groups * state;
        let value_dim = rank * state;
        let conv_ch = 2 * key_dim + value_dim;
        let qkv_out = conv_ch + value_dim;
        let n_qkv = qkv_out * hidden;
        let n_ba = 2 * rank * hidden;
        let n_conv = conv_ch * convk;
        let n_dt = rank;
        let n_norm = state;
        let n_out = hidden * value_dim;
        let off_ba = n_qkv;
        let off_conv = off_ba + n_ba;
        let off_dt = off_conv + n_conv;
        let off_a = off_dt + n_dt;
        let off_norm = off_a + rank;
        let off_out = off_norm + n_norm;
        let total = off_out + n_out;
        let mut wf = vec![0f32; total];
        for i in 0..n_qkv {
            wf[i] = (((i * 29 + 11) % 97) as f32 - 48.0) / 480.0;
        }
        for i in 0..n_ba {
            wf[off_ba + i] = (((i * 17 + 3) % 13) as f32 - 6.0) / 40.0;
        }
        for i in 0..n_conv {
            wf[off_conv + i] = (((i * 13 + 5) % 23) as f32 - 11.0) / 32.0;
        }
        wf[off_dt] = 0.05;
        wf[off_a] = 0.08;
        for i in 0..n_norm {
            wf[off_norm + i] = 1.0 + (((i * 7 + 3) % 9) as f32 - 4.0) / 32.0;
        }
        for i in 0..n_out {
            wf[off_out + i] = (((i * 31 + 7) % 89) as f32 - 44.0) / 440.0;
        }
        let xv = [1.0f32, -0.5];

        // CPU reference.
        let sh = GdnShape { hidden, groups, rank, state, conv: convk };
        let cw = GdnWeights {
            qkv_gate: &wf[..n_qkv],
            beta_alpha: &wf[off_ba..off_ba + n_ba],
            conv: &wf[off_conv..off_conv + n_conv],
            dt: &wf[off_dt..off_dt + n_dt],
            a: &wf[off_a..off_a + rank],
            norm: &wf[off_norm..off_norm + n_norm],
            ssm_out: &wf[off_out..off_out + n_out],
        };
        let mut st = GdnState::new(&sh);
        let cpu_out = gdn_step(&xv, &cw, &sh, &mut st, 1e-6);

        // GPU pipeline: gemv_f32 qkv_gate -> q35_conv -> q35_delta -> q4_gnorm
        // (sigmoid gate) -> gemv_f32 ssm_out.
        let wbuf = alloc_bytes(&vk, (total * 4) as u64).unwrap();
        let mut wbytes = Vec::with_capacity(total * 4);
        for v in &wf {
            wbytes.extend_from_slice(&v.to_le_bytes());
        }
        upload_bytes(&vk, &wbuf, &wbytes).unwrap();
        let host = |vals: &[f32]| -> inferdna2_vulkan::Buffer {
            let b = alloc_f32(&vk, vals.len().max(1) as u64, true).unwrap();
            unsafe {
                let p = vk.map_raw(&b);
                std::ptr::copy_nonoverlapping(vals.as_ptr() as *const u8, p, vals.len() * 4);
                vk.unmap(&b);
            }
            b
        };
        let read = |b: &inferdna2_vulkan::Buffer, n: usize| -> Vec<f32> {
            let mut v = vec![0f32; n];
            unsafe {
                let p = vk.map_raw(b);
                std::ptr::copy_nonoverlapping(p, v.as_mut_ptr() as *mut u8, n * 4);
                vk.unmap(b);
            }
            v
        };
        let x_b = host(&xv);
        let qkvz_b = alloc_f32(&vk, qkv_out as u64, true).unwrap();
        let ba_b = alloc_f32(&vk, (2 * rank) as u64, true).unwrap();
        let conv_st = host(&vec![0f32; conv_ch * (convk - 1)]);
        let y_b = alloc_f32(&vk, conv_ch as u64, true).unwrap();
        let delta_st = host(&vec![0f32; rank * state * state]);
        let dout_b = alloc_f32(&vk, value_dim as u64, true).unwrap();
        let gn_b = alloc_f32(&vk, value_dim as u64, true).unwrap();
        let out_b = alloc_f32(&vk, hidden as u64, true).unwrap();
        let eps_bits = 1e-6f32.to_bits();

        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        // qkvz = qkv_gate . x ; beta_alpha = beta_alpha_w . x
        let s = mk_set(&vk, &kernels.gemv_f32, &[(&wbuf, 0), (&x_b, 0), (&qkvz_b, 0)]);
        kernels.gemv_f32.dispatch(
            &vk, cmd, s,
            &push_u32s(&[0, hidden as u32, qkv_out as u32]),
            [qkv_out as u32, 1, 1],
        );
        let s = mk_set(&vk, &kernels.gemv_f32, &[(&wbuf, 0), (&x_b, 0), (&ba_b, 0)]);
        kernels.gemv_f32.dispatch(
            &vk, cmd, s,
            &push_u32s(&[off_ba as u32, hidden as u32, (2 * rank) as u32]),
            [(2 * rank) as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // conv: w at off_conv, state_off 0, conv_ch, k=2, count=1.
        let s = mk_set(
            &vk,
            &kernels.q35_conv,
            &[(&wbuf, 0), (&qkvz_b, 0), (&conv_st, 0), (&y_b, 0)],
        );
        kernels.q35_conv.dispatch(
            &vk, cmd, s,
            &push_u32s(&[off_conv as u32, 0, conv_ch as u32, convk as u32, 1]),
            [(conv_ch as u32).div_ceil(256), 1, 1],
        );
        barrier(&vk, cmd);
        // delta: beta at ba[0], alpha at ba[1]; dt/a offsets; state_off 0.
        let s = mk_set(
            &vk,
            &kernels.q35_delta,
            &[
                (&wbuf, 0),
                (&y_b, 0),
                (&ba_b, 4),
                (&ba_b, 0),
                (&delta_st, 0),
                (&dout_b, 0),
            ],
        );
        kernels.q35_delta.dispatch(
            &vk, cmd, s,
            &push_u32s(&[
                0,
                off_dt as u32,
                off_a as u32,
                eps_bits,
                groups as u32,
                rank as u32,
                state as u32,
                1,
            ]),
            [rank as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // q4 gnorm: IN=dout, Z=qkvz at conv_ch offset, W=wbuf, OUT=gn.
        let s = mk_set(
            &vk,
            &kernels.q4_gnorm,
            &[
                (&dout_b, 0),
                (&qkvz_b, (conv_ch * 4) as u64),
                (&wbuf, 0),
                (&gn_b, 0),
            ],
        );
        kernels.q4_gnorm.dispatch(
            &vk, cmd, s,
            &push_u32s(&[off_norm as u32, eps_bits, rank as u32, state as u32, 1]),
            [rank as u32, 1, 1],
        );
        barrier(&vk, cmd);
        // ssm_out . gn
        let s = mk_set(&vk, &kernels.gemv_f32, &[(&wbuf, 0), (&gn_b, 0), (&out_b, 0)]);
        kernels.gemv_f32.dispatch(
            &vk, cmd, s,
            &push_u32s(&[off_out as u32, value_dim as u32, hidden as u32]),
            [hidden as u32, 1, 1],
        );
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);

        let got_out = read(&out_b, hidden);
        let got_conv = read(&conv_st, conv_ch * (convk - 1));
        let got_delta = read(&delta_st, rank * state * state);
        let mut max_out = 0f32;
        for i in 0..hidden {
            let d = (got_out[i] - cpu_out[i]).abs();
            max_out = max_out.max(d);
            assert!(
                d <= 1e-4 * (1.0 + cpu_out[i].abs()),
                "gdn out[{i}]: gpu {} vs cpu {} (diff {d})",
                got_out[i],
                cpu_out[i]
            );
        }
        let mut max_conv = 0f32;
        for i in 0..got_conv.len() {
            let d = (got_conv[i] - st.conv_hist[i]).abs();
            max_conv = max_conv.max(d);
            assert!(
                d <= 1e-4 * (1.0 + st.conv_hist[i].abs()),
                "gdn conv_hist[{i}]: gpu {} vs cpu {}",
                got_conv[i],
                st.conv_hist[i]
            );
        }
        let mut max_delta = 0f32;
        // GPU state is transposed [hv][i][j] (coalesced thread j = row); the
        // CPU reference / st.delta is [hv][j][i]. Compare logically equal
        // entries: cpu[hv][j][i] == gpu[hv][i][j].
        for h in 0..rank {
            for j in 0..state {
                for i in 0..state {
                    let g = got_delta[h * state * state + i * state + j];
                    let c = st.delta[h * state * state + j * state + i];
                    let d = (g - c).abs();
                    max_delta = max_delta.max(d);
                    assert!(
                        d <= 1e-4 * (1.0 + c.abs()),
                        "gdn delta[hv={h} j={j} i={i}]: gpu {g} vs cpu {c} (diff {d})"
                    );
                }
            }
        }
        eprintln!(
            "gdn GPU vs CPU: max out diff {max_out:.2e}, conv {max_conv:.2e}, delta {max_delta:.2e}"
        );
    }
}
