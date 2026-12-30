//! DeepSeek-V4-Flash (`deepseek4`) CPU reference forward.
//!
//! Mmap-only bring-up backend: all quantized weights stay in the shard memory
//! maps ([`GgufSet::tensor_bytes`]); rows are dequantized on demand with
//! [`inferdna2_gguf::dequantize_row`] (including `MXFP4` for layers 26/42 down
//! experts). No full-model f32 copy is made; only small F32/BF16 control tensors
//! (norms, mHC projections, router matrices, sinks, biases) are cached as f32.
//!
//! Architecture implemented (43 layers, hidden 4096, 64 Q heads, 1 MLA KV
//! latent, hc=4 hyper-connection streams, top-6/256 MoE + 1 shared expert):
//!
//! * **mHC (manifold-constrained hyper-connections)** — per sublayer the
//!   flattened `hc*hidden` residual vector is projected by `*_hc_fn` and offset
//!   by `*_hc_base` to `hc^2 + 2*hc = 24` logits: `hc` `H_pre` logits, `hc`
//!   `H_post` logits and `hc*hc` residual-map logits. `H_res` is projected to
//!   the Birkhoff polytope with `hc_sinkhorn_iterations` (20) Sinkhorn-Knopp
//!   iterations. `H_pre = sigmoid`, `H_post = 2*sigmoid`, and `*_hc_scale`
//!   (`hc-1` scalars) scales the residual mixing delta of auxiliary streams
//!   1..hc-1 relative to stream 0. The sublayer input is
//!   `sum_s H_pre[s] * x[s]`; the output is scattered back with `H_post[s]`.
//!   At the head, `output_hc_fn`/`base` produces 4 sigmoid weights and
//!   `output_hc_scale[0]` scales auxiliary stream contributions.
//!   *Assumption*: the exact partition of the 24 logits is inferred from the
//!   trained `*_hc_base` values (the last 16 form an identity-like 4x4 matrix,
//!   the first 8 are pre/post gates); `*_hc_scale` is interpreted as an
//!   auxiliary-stream residual mixing strength.
//!
//! * **MLA attention with sinks** — `attn_norm` RMSNorm -> `attn_q_a`
//!   (4096->1024) -> `attn_q_a_norm` -> `attn_q_b` (1024->64*512), partial
//!   YaRN-RoPE on the last `rope.dimension_count=64` dims of each head.
//!   Compressed KV latent `c = RMSNorm(attn_kv @ x, attn_kv_a_norm)` (512),
//!   with YaRN-RoPE on its last 64 dims. In absorbed-MLA form each head scores
//!   `q_nope[h]·c_nope + q_rope[h]·c_rope` scaled by `1/sqrt(512)`, plus a
//!   per-head `attn_sinks[h]` logit with zero value. Value vectors are `c`
//!   (512); the 64 head outputs are averaged within `output_group_count=8`
//!   groups to form 8*512=4096 and passed through `attn_output_a` (4096->8192)
//!   -> SiLU -> `attn_output_b` (8192->4096).
//!   *Assumption*: the grouped value reduction and 2-layer output projection
//!   are inferred from `output_group_count`, `v_head_dim`, and the two
//!   `attn_output_{a,b}` shapes; no separate per-head value projection tensor
//!   exists in the GGUF.
//!
//! * **Compressed KV / indexer** — `compress_ratios[layer]` is 0 for layers
//!   0,1,42 (raw sliding window 128), 4 for even layers 2..40 (CSA, with
//!   `indexer.*` and `indexer_compressor_*`), 128 for odd layers 3..41 (HCA).
//!   Compressor layers compute
//!   `RMSNorm(attn_compressor_kv @ x + ape[pos] * sigmoid(attn_compressor_gate @ x),
//!   attn_compressor_norm)` per raw token, mean-pool each ratio-sized block,
//!   and apply RoPE with `compress_rope_freq_base=160000` at the compressed
//!   block index. Attention covers the last `sliding_window` raw latents plus
//!   all compressed blocks older than the raw window (indexer top-k=512
//!   selection is exact whenever fewer than 512 older blocks exist; for longer
//!   contexts all blocks are attended to, i.e. the indexer is approximated by
//!   full compressed attention).
//!
//! * **MoE** — `ffn_norm` RMSNorm -> `ffn_gate_inp` (4096->256) router;
//!   `exp_probs_b.bias` (layers 3..42) added before `sigmoid`; first 3 layers
//!   use `ffn_gate_tid2eid` (token-id -> 6 expert ids) instead of top-6.
//!   Selected expert weights are renormalized to sum 1 and scaled by
//!   `expert_weights_scale=1.5`. Each active expert runs
//!   `down(SiLU(clamp(gate)) * clamp(up))` with `swiglu_clamp_exp[layer]`,
//!   dequantized one row/slice at a time from the mmap (IQ2_XS/IQ3_XXS/MXFP4).
//!   The shared expert (`ffn_gate/up/down_shexp`, clamp `swiglu_clamp_shexp`)
//!   is added unconditionally.
//!
//! * **Head** — mHC output mix -> `output_norm` RMSNorm -> `output.weight`
//!   (row `tid` of `[4096, 129280]` Q4_K) -> logits.

use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

use inferdna2_gguf::{GgmlType, GgufSet, dequantize_row};
use inferdna2_model::{Deepseek4Config, ModelConfig};

use crate::{RopeScale, yarn_params};

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let mut ms = 0f32;
    for &v in x {
        ms += v * v;
    }
    let r = 1.0 / (ms / x.len() as f32 + eps).sqrt();
    x.iter().zip(w.iter()).map(|(&a, &b)| a * r * b).collect()
}

fn safe(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Reference to one tensor inside a shard's mmap.
#[derive(Clone)]
struct TRef {
    name: String,
    ty: GgmlType,
    dims: Vec<u64>,
}

impl TRef {
    fn get(g: &GgufSet, name: &str) -> Result<Self, String> {
        let (_, t) = g
            .tensor_with_shard(name)
            .ok_or_else(|| format!("deepseek4: missing tensor '{name}'"))?;
        Ok(Self {
            name: name.to_string(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
    }

    fn opt(g: &GgufSet, name: &str) -> Option<Self> {
        let (_, t) = g.tensor_with_shard(name)?;
        Some(Self {
            name: name.to_string(),
            ty: t.ty,
            dims: t.dims.clone(),
        })
    }

    fn bytes<'a>(&self, g: &'a GgufSet) -> &'a [u8] {
        g.tensor_bytes(&self.name)
            .unwrap_or_else(|| panic!("deepseek4: missing tensor '{}'", self.name))
    }

    /// Contiguous elements per row (`dims[0]`).
    fn in_dim(&self) -> usize {
        self.dims[0] as usize
    }

    /// Number of rows (product of `dims[1..]`).
    fn rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }

    fn row_bytes(&self) -> Result<usize, String> {
        let (be, bb) = self
            .ty
            .block_layout()
            .ok_or_else(|| format!("{}: unsupported quant type {}", self.name, self.ty.name()))?;
        let d = self.in_dim();
        if d as u64 % be != 0 {
            return Err(format!(
                "{}: row size {d} not divisible by block size {be}",
                self.name
            ));
        }
        Ok(d / be as usize * bb as usize)
    }

    fn dequant_row(&self, data: &[u8], r: usize, out: &mut [f32]) -> Result<(), String> {
        let rb = self.row_bytes()?;
        let off = r * rb;
        if out.len() != self.in_dim() {
            return Err(format!(
                "{}: dequant_row output len {} != in_dim {}",
                self.name,
                out.len(),
                self.in_dim()
            ));
        }
        if off + rb > data.len() {
            return Err(format!(
                "{}: row {r} ({}..{}) exceeds tensor bytes {}",
                self.name,
                off,
                off + rb,
                data.len()
            ));
        }
        dequantize_row(self.ty, &data[off..off + rb], out)
    }

    /// Full 1-D F32 vector (norm weight, sink, bias, base, scale).
    fn f32_vec(&self, g: &GgufSet, expected: usize) -> Result<Vec<f32>, String> {
        if self.ty != GgmlType::F32 || self.dims.len() != 1 {
            return Err(format!(
                "{}: expected F32 1-D tensor, got {:?} {}",
                self.name,
                self.dims,
                self.ty.name()
            ));
        }
        if self.dims[0] as usize != expected {
            return Err(format!(
                "{}: expected {expected} F32 values, got {}",
                self.name, self.dims[0]
            ));
        }
        let d = self.bytes(g);
        if d.len() < expected * 4 {
            return Err(format!("{}: F32 vector too short", self.name));
        }
        Ok(d[..expected * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// Whole small 2-D matrix cached as row-major `[rows][in_dim]`.
    fn f32_mat(&self, g: &GgufSet) -> Result<Vec<f32>, String> {
        let rows = self.rows();
        let inc = self.in_dim();
        let d = self.bytes(g);
        let mut out = vec![0f32; rows * inc];
        if matches!(self.ty, GgmlType::F32 | GgmlType::BF16) {
            let mut scratch = vec![0f32; inc];
            for r in 0..rows {
                self.dequant_row(d, r, &mut scratch)?;
                out[r * inc..(r + 1) * inc].copy_from_slice(&scratch);
            }
            return Ok(out);
        }
        let rb = self.row_bytes()?;
        if rows * rb > d.len() {
            return Err(format!("{}: f32_mat tensor bytes too short", self.name));
        }
        for r in 0..rows {
            dequantize_row(
                self.ty,
                &d[r * rb..(r + 1) * rb],
                &mut out[r * inc..(r + 1) * inc],
            )
            .map_err(|e| format!("{}: {e}", self.name))?;
        }
        Ok(out)
    }

    /// Row-parallel quantized matvec: `out[r] = sum_i dequant(W[r,i]) * x[i]`.
    fn matvec(&self, g: &GgufSet, x: &[f32], nt: usize) -> Result<Vec<f32>, String> {
        let inc = self.in_dim();
        let rows = self.rows();
        if x.len() != inc {
            return Err(format!(
                "{}: matvec x len {} != in_dim {inc}",
                self.name,
                x.len()
            ));
        }
        let d = self.bytes(g);
        let rb = self.row_bytes()?;
        if rows * rb > d.len() {
            return Err(format!(
                "{}: {rows} rows x {rb} B exceed tensor bytes {}",
                self.name,
                d.len()
            ));
        }
        let nt = nt.clamp(1, rows.max(1));
        let chunk = rows.div_ceil(nt);
        let err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let mut out = vec![0f32; rows];
        std::thread::scope(|s| {
            for (ci, co) in out.chunks_mut(chunk).enumerate() {
                let base = ci * chunk;
                let dd = d;
                let xx = x;
                let ee = &err;
                let sr = self;
                s.spawn(move || {
                    let mut row = vec![0f32; inc];
                    for (k, o) in co.iter_mut().enumerate() {
                        let r = base + k;
                        let off = r * rb;
                        if let Err(e) = dequantize_row(sr.ty, &dd[off..off + rb], &mut row) {
                            let mut guard = ee.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(format!("{} row {r}: {e}", sr.name));
                            }
                            *o = 0.0;
                            continue;
                        }
                        let mut acc = 0f32;
                        for i in 0..inc {
                            acc += row[i] * xx[i];
                        }
                        *o = acc;
                    }
                });
            }
        });
        if let Some(e) = err.lock().unwrap().take() {
            return Err(e);
        }
        Ok(out)
    }

    /// Matvec for one expert slice of a 3-D `[in_dim, rows, n_experts]`
    /// tensor (expert-major layout: expert `e` starts at `e*rows*row_bytes`).
    fn expert_matvec(
        &self,
        g: &GgufSet,
        e: usize,
        x: &[f32],
        nt: usize,
    ) -> Result<Vec<f32>, String> {
        if self.dims.len() != 3 {
            return Err(format!("{}: expert_matvec expected 3-D tensor", self.name));
        }
        let inc = self.in_dim();
        let rows = self.dims[1] as usize;
        let n_exp = self.dims[2] as usize;
        if e >= n_exp || x.len() != inc {
            return Err(format!(
                "{}: expert {e} out of range (n_exp {n_exp})",
                self.name
            ));
        }
        let d = self.bytes(g);
        let rb = self.row_bytes()?;
        let eb = rows * rb;
        let start = e * eb;
        if start + eb > d.len() {
            return Err(format!("{}: expert {e} slice exceeds tensor bytes", self.name));
        }
        let data = &d[start..start + eb];
        let nt = nt.clamp(1, rows.max(1));
        let chunk = rows.div_ceil(nt);
        let err: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
        let mut out = vec![0f32; rows];
        std::thread::scope(|s| {
            for (ci, co) in out.chunks_mut(chunk).enumerate() {
                let base = ci * chunk;
                let dd = data;
                let xx = x;
                let ee = &err;
                let sr = self;
                s.spawn(move || {
                    let mut row = vec![0f32; inc];
                    for (k, o) in co.iter_mut().enumerate() {
                        let r = base + k;
                        let off = r * rb;
                        if let Err(e) = dequantize_row(sr.ty, &dd[off..off + rb], &mut row) {
                            let mut guard = ee.lock().unwrap();
                            if guard.is_none() {
                                *guard = Some(format!("{} expert {e} row {r}: {e}", sr.name));
                            }
                            *o = 0.0;
                            continue;
                        }
                        let mut acc = 0f32;
                        for i in 0..inc {
                            acc += row[i] * xx[i];
                        }
                        *o = acc;
                    }
                });
            }
        });
        if let Some(e) = err.lock().unwrap().take() {
            return Err(e);
        }
        Ok(out)
    }
}

/// Row-parallel f32 matvec for cached small control matrices (`[rows][in_dim]`).
fn matvec_f32(w: &[f32], inc: usize, rows: usize, x: &[f32], nt: usize) -> Vec<f32> {
    let mut out = vec![0f32; rows];
    let nt = nt.clamp(1, rows.max(1));
    let chunk = rows.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, co) in out.chunks_mut(chunk).enumerate() {
            let base = ci * chunk;
            let xx = x;
            let ww = w;
            s.spawn(move || {
                for (k, o) in co.iter_mut().enumerate() {
                    let row = &ww[(base + k) * inc..(base + k + 1) * inc];
                    let mut acc = 0f32;
                    for i in 0..inc {
                        acc += row[i] * xx[i];
                    }
                    *o = acc;
                }
            });
        }
    });
    out
}

/// Sinkhorn-Knopp projection to the Birkhoff polytope (row+col stochastic).
fn sinkhorn(m: &mut [Vec<f32>], iters: u32, eps: f32) {
    let n = m.len();
    for _ in 0..iters {
        for row in m.iter_mut() {
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let s: f32 = row
                .iter()
                .map(|&v| (v - mx).exp())
                .sum::<f32>()
                .max(eps);
            for v in row.iter_mut() {
                *v = (*v - mx).exp() / s;
            }
        }
        for c in 0..n {
            let s: f32 = (0..n).map(|r| m[r][c]).sum::<f32>().max(eps);
            for r in 0..n {
                m[r][c] /= s;
            }
        }
    }
}

/// Numerically stable softmax in place.
fn softmax(v: &mut [f32]) {
    let mx = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !mx.is_finite() {
        v.fill(0.0);
        return;
    }
    let mut s = 0f32;
    for x in v.iter_mut() {
        *x = (*x - mx).exp();
        s += *x;
    }
    if s > 0.0 {
        for x in v.iter_mut() {
            *x /= s;
        }
    }
}

/// YaRN inverse frequencies for rotate-half RoPE (`d_rot` dims -> d_rot/2 pairs).
fn yarn_inv_freq(theta: f32, d_rot: usize, yarn: RopeScale) -> Vec<f32> {
    let half = d_rot / 2;
    let mut inv = Vec::with_capacity(half);
    for j in 0..half {
        let mut f = theta.powf(-2.0 * j as f32 / d_rot as f32);
        if yarn.is_on() {
            if (j as f32) < yarn.low {
                f /= yarn.factor;
            } else if (j as f32) < yarn.high {
                let ramp = (j as f32 - yarn.low) / (yarn.high - yarn.low).max(1e-6);
                f = f * ((1.0 - ramp) / yarn.factor + ramp);
            }
        }
        inv.push(f);
    }
    inv
}

/// Apply rotate-half RoPE to the first `inv.len()*2` elements of `v`.
fn rope_half(v: &mut [f32], inv: &[f32], pos: u32, attn_factor: f32) {
    let half = inv.len();
    for j in 0..half {
        let ang = pos as f32 * inv[j];
        let (c, s) = (ang.cos() * attn_factor, ang.sin() * attn_factor);
        let a = v[j];
        let b = v[j + half];
        v[j] = a * c - b * s;
        v[j + half] = b * c + a * s;
    }
}

struct Layer {
    idx: usize,
    ratio: u32,
    clamp_exp: f32,
    clamp_shexp: f32,
    // mHC (small matrices cached as f32)
    hc_attn_fn: Vec<f32>,
    hc_attn_base: Vec<f32>,
    hc_attn_scale: Vec<f32>,
    hc_ffn_fn: Vec<f32>,
    hc_ffn_base: Vec<f32>,
    hc_ffn_scale: Vec<f32>,
    // attention
    attn_norm: Vec<f32>,
    attn_q_a: TRef,
    attn_q_a_norm: Vec<f32>,
    attn_q_b: TRef,
    attn_kv: TRef,
    attn_kv_a_norm: Vec<f32>,
    attn_sinks: Vec<f32>,
    attn_output_a: TRef,
    attn_output_b: TRef,
    // compressed attention (ratio > 0)
    comp_kv: Option<TRef>,
    comp_gate: Option<TRef>,
    comp_norm: Option<Vec<f32>>,
    comp_ape: Option<TRef>,
    // MoE
    ffn_norm: Vec<f32>,
    ffn_gate_inp: Vec<f32>,
    tid2eid: Option<TRef>,
    exp_bias: Option<Vec<f32>>,
    ffn_gate_exps: TRef,
    ffn_up_exps: TRef,
    ffn_down_exps: TRef,
    ffn_gate_shexp: TRef,
    ffn_up_shexp: TRef,
    ffn_down_shexp: TRef,
}

/// Per-layer compressed KV state. `raw` holds the last `sliding_window`
/// uncompressed 512-dim MLA latents with their absolute token positions;
/// `blocks` holds pooled compressed latents for ratio > 0 layers.
struct KvLayer {
    raw: Vec<(u32, Vec<f32>)>,
    pending: Vec<f32>,
    pending_n: usize,
    blocks: Vec<(u32, Vec<f32>)>, // (compressed position, latent)
}

impl KvLayer {
    fn new() -> Self {
        Self {
            raw: Vec::new(),
            pending: Vec::new(),
            pending_n: 0,
            blocks: Vec::new(),
        }
    }
    fn clear(&mut self) {
        self.raw.clear();
        self.pending.clear();
        self.pending_n = 0;
        self.blocks.clear();
    }
}

/// mHC read for one sublayer: `(sublayer_input[H], residual_out[hc][H], post[hc])`.
fn mhc_read(
    x: &[f32],
    fn_w: &[f32],
    base: &[f32],
    scale: &[f32],
    hc: usize,
    hidden: usize,
    eps: f32,
    iters: u32,
    nt: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let dim = hc * hidden;
    let h: Vec<f32> = matvec_f32(fn_w, dim, hc * hc + 2 * hc, x, nt)
        .iter()
        .zip(base.iter())
        .map(|(&a, &b)| a + b)
        .collect();
    let mut pre = vec![0f32; hc];
    let mut post = vec![0f32; hc];
    for s in 0..hc {
        pre[s] = sigmoid(safe(h[s]));
        post[s] = 2.0 * sigmoid(safe(h[hc + s]));
    }
    let mut res_log = vec![vec![0f32; hc]; hc];
    for s in 0..hc {
        for c in 0..hc {
            res_log[s][c] = safe(h[2 * hc + s * hc + c]);
        }
    }
    sinkhorn(&mut res_log, iters, eps);

    // H_pre x_l: single-stream sublayer input.
    let mut sub = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        let w = pre[s];
        for i in 0..hidden {
            sub[i] += w * x[off + i];
        }
    }
    // H_res x_l with auxiliary-stream mixing strength controlled by hc_scale.
    let mut res = vec![0f32; dim];
    for s in 0..hc {
        let alpha = if s == 0 {
            1.0
        } else {
            scale.get(s - 1).copied().unwrap_or(1.0)
        };
        let off = s * hidden;
        for i in 0..hidden {
            let xv = x[off + i];
            let mut mix = 0f32;
            for c in 0..hc {
                mix += res_log[s][c] * x[c * hidden + i];
            }
            res[off + i] = xv + alpha * (mix - xv);
        }
    }
    (sub, res, post)
}

/// Scatter sublayer output back into the hc residual streams.
fn mhc_combine(res: &mut [f32], out: &[f32], post: &[f32], hc: usize, hidden: usize) {
    for s in 0..hc {
        let off = s * hidden;
        let w = safe(post[s]);
        for i in 0..hidden {
            res[off + i] += w * out[i];
        }
    }
}

/// Compressed KV latent for one raw token (post RMSNorm, YaRN-RoPE'd tail).
fn compute_compressed_raw(
    g: &GgufSet,
    l: &Layer,
    xn: &[f32],
    pos: u32,
    eps: f32,
    inv_freq: &[f32],
    attn_factor: f32,
    nt: usize,
) -> Result<Vec<f32>, String> {
    let mut c = l.attn_kv.matvec(g, xn, nt)?;
    c = rmsnorm(&c, &l.attn_kv_a_norm, eps);
    rope_half(&mut c, inv_freq, pos, attn_factor);
    Ok(c)
}

/// One compression-block row from the compressor branch of ratio > 0 layers.
fn compute_compressor_row(
    g: &GgufSet,
    l: &Layer,
    xn: &[f32],
    subpos: usize,
    eps: f32,
    nt: usize,
) -> Result<Vec<f32>, String> {
    let kv = l
        .comp_kv
        .as_ref()
        .ok_or("compressor_kv missing")?
        .matvec(g, xn, nt)?;
    let gate = l
        .comp_gate
        .as_ref()
        .ok_or("compressor_gate missing")?
        .matvec(g, xn, nt)?;
    let ape = l.comp_ape.as_ref().ok_or("compressor_ape missing")?;
    let ape_data = ape.bytes(g);
    let ape_rows = ape.rows();
    let mut row = vec![0f32; kv.len()];
    let sp = subpos.min(ape_rows.saturating_sub(1));
    if sp < ape_rows {
        ape.dequant_row(ape_data, sp, &mut row)?;
    }
    let mut out = Vec::with_capacity(kv.len());
    for i in 0..kv.len() {
        out.push((kv[i] + row[i]) * sigmoid(safe(gate[i])));
    }
    if let Some(norm) = &l.comp_norm {
        if norm.len() == out.len() {
            out = rmsnorm(&out, norm, eps);
        }
    }
    Ok(out)
}

/// Append the current token's KV state and build compressed blocks.
#[allow(clippy::too_many_arguments)]
fn append_kv(
    g: &GgufSet,
    kv: &mut KvLayer,
    l: &Layer,
    xn: &[f32],
    pos: u32,
    eps: f32,
    sliding_window: usize,
    max_ctx: usize,
    inv_freq: &[f32],
    attn_factor: f32,
    comp_inv_freq: &[f32],
    rank: usize,
    nt: usize,
) -> Result<(), String> {
    let c = compute_compressed_raw(g, l, xn, pos, eps, inv_freq, attn_factor, nt)?;
    kv.raw.push((pos, c));
    if kv.raw.len() > sliding_window {
        let drop = kv.raw.len() - sliding_window;
        kv.raw.drain(0..drop);
    }
    if l.ratio == 0 {
        return Ok(());
    }
    let crow = compute_compressor_row(g, l, xn, kv.pending_n, eps, nt)?;
    if crow.len() == rank {
        if kv.pending.len() != rank {
            kv.pending = vec![0f32; rank];
        }
        for i in 0..rank {
            kv.pending[i] += crow[i];
        }
        kv.pending_n += 1;
        if kv.pending_n >= l.ratio as usize {
            let mut block = kv.pending.clone();
            for v in &mut block {
                *v /= kv.pending_n as f32;
            }
            rope_half(&mut block, comp_inv_freq, pos / l.ratio, 1.0);
            kv.blocks.push((pos / l.ratio, block));
            let max_blocks = max_ctx / l.ratio as usize;
            if kv.blocks.len() > max_blocks {
                let drop = kv.blocks.len() - max_blocks;
                kv.blocks.drain(0..drop);
            }
            kv.pending.fill(0.0);
            kv.pending_n = 0;
        }
    }
    Ok(())
}

/// One MLA attention sublayer: Q projection, absorbed-MLA scoring with
/// attention sinks, grouped value reduction and 2-layer output projection.
#[allow(clippy::too_many_arguments)]
fn attention(
    g: &GgufSet,
    kv: &mut KvLayer,
    l: &Layer,
    sub: &[f32],
    pos: u32,
    cfg: &ModelConfig,
    ds4: &Deepseek4Config,
    eps: f32,
    sliding_window: usize,
    max_ctx: usize,
    inv_freq: &[f32],
    attn_factor: f32,
    comp_inv_freq: &[f32],
    nt: usize,
) -> Result<Vec<f32>, String> {
    let hidden = cfg.hidden as usize;
    let nh = cfg.n_heads as usize;
    let rank = ds4.kv_lora_rank as usize;
    let rope = ds4.qk_rope_head_dim as usize;
    let nope = rank - rope;
    let vdim = ds4.v_head_dim as usize;
    let groups = ds4.output_group_count as usize;
    let q_lora = ds4.q_lora_rank as usize;

    let xn = rmsnorm(sub, &l.attn_norm, eps);
    append_kv(
        g, kv, l, &xn, pos, eps, sliding_window, max_ctx, inv_freq, attn_factor, comp_inv_freq,
        rank, nt,
    )?;

    let qa = l.attn_q_a.matvec(g, &xn, nt)?;
    if qa.len() != q_lora {
        return Err(format!("attn_q_a: {} != q_lora {q_lora}", qa.len()));
    }
    let qa = rmsnorm(&qa, &l.attn_q_a_norm, eps);
    let mut q = l.attn_q_b.matvec(g, &qa, nt)?;
    if q.len() != nh * vdim {
        return Err(format!("attn_q_b produced {} != {}*{}", q.len(), nh, vdim));
    }
    let scale = 1.0 / (rank as f32).sqrt();
    for h in 0..nh {
        let off = h * vdim;
        rope_half(
            &mut q[off + nope..off + vdim],
            inv_freq,
            pos,
            attn_factor,
        );
        for i in off..off + vdim {
            q[i] *= scale;
        }
    }

    // Candidate KV entries: raw sliding window + compressed blocks older than it.
    let mut cands: Vec<(u32, &[f32])> = Vec::new();
    for (p, c) in &kv.raw {
        cands.push((*p, c.as_slice()));
    }
    if l.ratio > 0 {
        let window_start = pos.saturating_sub(sliding_window as u32);
        for (bp, bc) in &kv.blocks {
            // Block covers token range [bp*ratio, (bp+1)*ratio).
            if (bp + 1) as u32 * l.ratio <= window_start {
                cands.push((*bp, bc.as_slice()));
            }
        }
    }
    let mut partial: Option<Vec<f32>> = None;
    if l.ratio > 0 && kv.pending_n > 0 {
        let mut b = kv.pending.clone();
        for v in &mut b {
            *v /= kv.pending_n as f32;
        }
        rope_half(&mut b, comp_inv_freq, pos / l.ratio, 1.0);
        partial = Some(b);
    }
    let partial_ref = partial.as_deref();
    let n_cand = cands.len() + usize::from(partial_ref.is_some());

    let mut heads_out = vec![0f32; nh * rank];
    for h in 0..nh {
        let qh = &q[h * vdim..h * vdim + rank];
        let mut scores = Vec::with_capacity(n_cand + 1);
        for (_, c) in &cands {
            let mut dot = 0f32;
            for i in 0..rank {
                dot += qh[i] * c[i];
            }
            scores.push(safe(dot));
        }
        if let Some(b) = partial_ref {
            let mut dot = 0f32;
            for i in 0..rank {
                dot += qh[i] * b[i];
            }
            scores.push(safe(dot));
        }
        // Attention sink: extra zero-valued key with fixed logit.
        scores.push(safe(l.attn_sinks[h]));
        softmax(&mut scores);
        let ho = &mut heads_out[h * rank..(h + 1) * rank];
        for (ci, (_, c)) in cands.iter().enumerate() {
            let p = scores[ci];
            for i in 0..rank {
                ho[i] += p * c[i];
            }
        }
        if let Some(b) = partial_ref {
            let p = scores[n_cand - 1];
            for i in 0..rank {
                ho[i] += p * b[i];
            }
        }
    }

    // Group the 64 head outputs into `groups` (8) x 512 = 4096.
    let hpg = nh / groups;
    let mut grouped = vec![0f32; groups * rank];
    for g in 0..groups {
        let out = &mut grouped[g * rank..(g + 1) * rank];
        for h in g * hpg..(g + 1) * hpg {
            let ho = &heads_out[h * rank..(h + 1) * rank];
            for i in 0..rank {
                out[i] += ho[i] / hpg as f32;
            }
        }
    }
    if grouped.len() != hidden {
        return Err(format!(
            "grouped attention {} != hidden {hidden}",
            grouped.len()
        ));
    }
    // 2-layer low-rank output projection (4096 -> 8192 -> 4096).
    let mut mid = l.attn_output_a.matvec(g, &grouped, nt)?;
    for v in &mut mid {
        *v = *v / (1.0 + (-v.clamp(-30.0, 30.0)).exp());
    }
    l.attn_output_b.matvec(g, &mid, nt)
}

/// Sparse MoE + shared expert with on-demand expert row dequantization.
fn moe(
    g: &GgufSet,
    l: &Layer,
    sub: &[f32],
    tid: u32,
    cfg: &ModelConfig,
    ds4: &Deepseek4Config,
    nt: usize,
) -> Result<Vec<f32>, String> {
    let hidden = cfg.hidden as usize;
    let n_experts = cfg.n_experts as usize;
    let k = cfg.n_experts_used as usize;
    let ff = cfg.moe_ffn as usize;
    let xn = rmsnorm(sub, &l.ffn_norm, cfg.rms_eps);

    let mut logits = matvec_f32(&l.ffn_gate_inp, hidden, n_experts, &xn, nt);
    if let Some(b) = &l.exp_bias {
        for (v, &bv) in logits.iter_mut().zip(b.iter()) {
            *v += bv;
        }
    }
    let probs: Vec<f32> = logits.iter().map(|&v| sigmoid(safe(v))).collect();

    let (ids, mut weights): (Vec<usize>, Vec<f32>) = if let Some(t2e) = &l.tid2eid {
        let d = t2e.bytes(g);
        let rb = t2e.row_bytes()?;
        let off = tid as usize * rb;
        if off + rb > d.len() {
            return Err(format!("{}: tid2eid row {tid} out of range", t2e.name));
        }
        let mut ids = Vec::with_capacity(k);
        for i in 0..k {
            let b = [
                d[off + 4 * i],
                d[off + 4 * i + 1],
                d[off + 4 * i + 2],
                d[off + 4 * i + 3],
            ];
            let e = i32::from_le_bytes(b);
            if e < 0 || e as usize >= n_experts {
                return Err(format!("tid2eid[{tid},{i}] = {e} out of range"));
            }
            ids.push(e as usize);
        }
        let ws: Vec<f32> = ids.iter().map(|&e| probs[e]).collect();
        (ids, ws)
    } else {
        let mut order: Vec<usize> = (0..n_experts).collect();
        order.sort_by(|&a, &b| {
            probs[b]
                .partial_cmp(&probs[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let ids: Vec<usize> = order.into_iter().take(k).collect();
        let ws: Vec<f32> = ids.iter().map(|&e| probs[e]).collect();
        (ids, ws)
    };
    let s: f32 = weights.iter().sum();
    if s > 0.0 {
        for w in &mut weights {
            *w /= s;
        }
    }
    let scale = ds4.expert_weights_scale;
    let clamp = l.clamp_exp.clamp(0.1, 100.0);
    let mut out = vec![0f32; hidden];
    for (ki, &e) in ids.iter().enumerate() {
        let mut gate = l.ffn_gate_exps.expert_matvec(g, e, &xn, nt)?;
        let up = l.ffn_up_exps.expert_matvec(g, e, &xn, nt)?;
        if gate.len() != ff || up.len() != ff {
            return Err(format!("expert {e}: gate/up dim mismatch"));
        }
        for (g, u) in gate.iter_mut().zip(up.iter()) {
            let gc = g.clamp(-clamp, clamp);
            let uc = u.clamp(-clamp, clamp);
            *g = (gc * sigmoid(gc)) * uc;
        }
        let d = l.ffn_down_exps.expert_matvec(g, e, &gate, nt)?;
        if d.len() != hidden {
            return Err(format!("expert {e}: down dim {} != {hidden}", d.len()));
        }
        let w = safe(weights[ki]) * scale;
        for (o, &dv) in out.iter_mut().zip(d.iter()) {
            *o += w * dv;
        }
    }
    // Shared expert (unconditional).
    let sg = l.ffn_gate_shexp.matvec(g, &xn, nt)?;
    let su = l.ffn_up_shexp.matvec(g, &xn, nt)?;
    let cs = l.clamp_shexp.clamp(0.1, 100.0);
    let mut sh = Vec::with_capacity(sg.len());
    for (&gv, &uv) in sg.iter().zip(su.iter()) {
        let gc = gv.clamp(-cs, cs);
        let uc = uv.clamp(-cs, cs);
        sh.push((gc * sigmoid(gc)) * uc);
    }
    let sd = l.ffn_down_shexp.matvec(g, &sh, nt)?;
    for (o, &v) in out.iter_mut().zip(sd.iter()) {
        *o += v;
    }
    Ok(out)
}

/// DeepSeek-V4-Flash CPU f32 reference engine (mmap'd weights, on-demand
/// row dequantization). Intended for bring-up/correctness, not throughput.
pub struct Deepseek4Cpu {
    pub cfg: ModelConfig,
    ds4: Deepseek4Config,
    g: GgufSet,
    layers: Vec<Layer>,
    emb: TRef,
    out_w: TRef,
    out_hc_fn: Vec<f32>,
    out_hc_base: Vec<f32>,
    out_hc_scale: Vec<f32>,
    out_norm: Vec<f32>,
    yarn: RopeScale,
    inv_freq: Vec<f32>,
    comp_inv_freq: Vec<f32>,
    nthreads: usize,
    max_ctx: usize,
    sliding_window: usize,
    kvs: Vec<KvLayer>,
    tokens: Vec<u32>,
    pos: usize,
    last_logits: Vec<f32>,
    pub trace: bool,
}

impl Deepseek4Cpu {
    /// Open a split (or single) GGUF set and validate the DeepSeek-V4 layout.
    /// `max_ctx` bounds the KV history memory (weights remain in the mmap).
    pub fn open(path: impl AsRef<std::path::Path>, max_ctx: usize) -> Result<Self, String> {
        let t0 = Instant::now();
        let g = GgufSet::open(path)?;
        let cfg = ModelConfig::from_gguf_set(&g)?;
        if cfg.arch != "deepseek4" {
            return Err(format!("not a deepseek4 model (arch '{}')", cfg.arch));
        }
        let ds4 = cfg
            .deepseek4
            .clone()
            .ok_or("deepseek4 config missing from metadata")?;
        let n_layer = cfg.n_layers as usize;
        let hidden = cfg.hidden as usize;
        let hc = ds4.hc_count as usize;
        let nthreads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16);

        // YaRN scaling: factor 16 / original 65536 / beta_fast 32 / beta_slow 1,
        // mscale defaults to 1.0 (not present in GGUF metadata).
        let factor = g.get_f32("deepseek4.rope.scaling.factor").unwrap_or(1.0);
        let orig = g
            .get_u32("deepseek4.rope.scaling.original_context_length")
            .unwrap_or(65536);
        let bf = g
            .get_f32("deepseek4.rope.scaling.yarn_beta_fast")
            .unwrap_or(32.0);
        let bs = g
            .get_f32("deepseek4.rope.scaling.yarn_beta_slow")
            .unwrap_or(1.0);
        let yarn = yarn_params(factor, orig, bf, bs, 1.0, cfg.rope_theta, ds4.qk_rope_head_dim);
        let inv_freq = yarn_inv_freq(cfg.rope_theta, ds4.qk_rope_head_dim as usize, yarn);
        let comp_theta = g
            .get_f32("deepseek4.attention.compress_rope_freq_base")
            .unwrap_or(160_000.0);
        let comp_inv_freq = yarn_inv_freq(
            comp_theta,
            ds4.qk_rope_head_dim as usize,
            RopeScale::default(),
        );

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let ratio = ds4.compress_ratios.get(l).copied().unwrap_or(0);
            let sinks =
                TRef::get(&g, &p("attn_sinks.weight"))?.f32_vec(&g, cfg.n_heads as usize)?;
            let clamp_exp = ds4.swiglu_clamp_exp.get(l).copied().unwrap_or(10.0);
            let clamp_shexp = ds4.swiglu_clamp_shexp.get(l).copied().unwrap_or(10.0);
            let tid2eid = TRef::opt(&g, &p("ffn_gate_tid2eid.weight"))
                .filter(|t| t.dims.len() == 2 && t.dims[0] == cfg.n_experts_used as u64);
            let exp_bias = match TRef::opt(&g, &p("exp_probs_b.bias")) {
                Some(t) => Some(t.f32_vec(&g, cfg.n_experts as usize)?),
                None => None,
            };
            layers.push(Layer {
                idx: l,
                ratio,
                clamp_exp,
                clamp_shexp,
                hc_attn_fn: TRef::get(&g, &p("hc_attn_fn.weight"))?.f32_mat(&g)?,
                hc_attn_base: TRef::get(&g, &p("hc_attn_base.weight"))?
                    .f32_vec(&g, hc * hc + 2 * hc)?,
                hc_attn_scale: TRef::get(&g, &p("hc_attn_scale.weight"))?.f32_vec(&g, hc - 1)?,
                hc_ffn_fn: TRef::get(&g, &p("hc_ffn_fn.weight"))?.f32_mat(&g)?,
                hc_ffn_base: TRef::get(&g, &p("hc_ffn_base.weight"))?
                    .f32_vec(&g, hc * hc + 2 * hc)?,
                hc_ffn_scale: TRef::get(&g, &p("hc_ffn_scale.weight"))?.f32_vec(&g, hc - 1)?,
                attn_norm: TRef::get(&g, &p("attn_norm.weight"))?.f32_vec(&g, hidden)?,
                attn_q_a: TRef::get(&g, &p("attn_q_a.weight"))?,
                attn_q_a_norm: TRef::get(&g, &p("attn_q_a_norm.weight"))?
                    .f32_vec(&g, ds4.q_lora_rank as usize)?,
                attn_q_b: TRef::get(&g, &p("attn_q_b.weight"))?,
                attn_kv: TRef::get(&g, &p("attn_kv.weight"))?,
                attn_kv_a_norm: TRef::get(&g, &p("attn_kv_a_norm.weight"))?
                    .f32_vec(&g, ds4.kv_lora_rank as usize)?,
                attn_sinks: sinks,
                attn_output_a: TRef::get(&g, &p("attn_output_a.weight"))?,
                attn_output_b: TRef::get(&g, &p("attn_output_b.weight"))?,
                comp_kv: TRef::opt(&g, &p("attn_compressor_kv.weight")),
                comp_gate: TRef::opt(&g, &p("attn_compressor_gate.weight")),
                comp_norm: match TRef::opt(&g, &p("attn_compressor_norm.weight")) {
                    Some(t) => Some(t.f32_vec(&g, ds4.kv_lora_rank as usize)?),
                    None => None,
                },
                comp_ape: TRef::opt(&g, &p("attn_compressor_ape.weight")),
                ffn_norm: TRef::get(&g, &p("ffn_norm.weight"))?.f32_vec(&g, hidden)?,
                ffn_gate_inp: TRef::get(&g, &p("ffn_gate_inp.weight"))?.f32_mat(&g)?,
                tid2eid,
                exp_bias,
                ffn_gate_exps: TRef::get(&g, &p("ffn_gate_exps.weight"))?,
                ffn_up_exps: TRef::get(&g, &p("ffn_up_exps.weight"))?,
                ffn_down_exps: TRef::get(&g, &p("ffn_down_exps.weight"))?,
                ffn_gate_shexp: TRef::get(&g, &p("ffn_gate_shexp.weight"))?,
                ffn_up_shexp: TRef::get(&g, &p("ffn_up_shexp.weight"))?,
                ffn_down_shexp: TRef::get(&g, &p("ffn_down_shexp.weight"))?,
            });
        }
        // `output_hc_scale` is a single scalar (unlike the per-layer hc-1 scales).
        let out_hc_scale = TRef::get(&g, "output_hc_scale.weight")?.f32_vec(&g, 1)?;
        let emb = TRef::get(&g, "token_embd.weight")?;
        let out_w = TRef::get(&g, "output.weight")?;
        let out_hc_fn = TRef::get(&g, "output_hc_fn.weight")?.f32_mat(&g)?;
        let out_hc_base = TRef::get(&g, "output_hc_base.weight")?.f32_vec(&g, hc)?;
        let out_norm = TRef::get(&g, "output_norm.weight")?.f32_vec(&g, hidden)?;
        let sliding_window = ds4.sliding_window as usize;
        eprintln!(
            "[deepseek4] opened {} tensors ({} shards, {:.1} GiB mmap), {} layers, hc={}, {} threads, yarn factor={} in {:.1} ms",
            g.total_tensors(),
            g.shards.len(),
            g.total_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
            n_layer,
            hc,
            nthreads,
            factor,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        Ok(Self {
            cfg,
            ds4,
            g,
            layers,
            emb,
            out_w,
            out_hc_fn,
            out_hc_base,
            out_hc_scale,
            out_norm,
            yarn,
            inv_freq,
            comp_inv_freq,
            nthreads,
            max_ctx: max_ctx.max(1),
            sliding_window,
            kvs: (0..n_layer).map(|_| KvLayer::new()).collect(),
            tokens: Vec::new(),
            pos: 0,
            last_logits: Vec::new(),
            trace: std::env::var_os("INF_DS4_PROF").is_some(),
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn config_mut(&mut self) -> &mut ModelConfig {
        &mut self.cfg
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn pos(&self) -> usize {
        self.pos
    }
    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    pub fn set_pos(&mut self, pos: u32) {
        let p = (pos as usize).min(self.tokens.len());
        self.tokens.truncate(p);
        self.pos = p;
        // Stateful mHC + compressed KV: callers should replay from 0 after a
        // rewind (Session forces full prefix replay for deepseek4).
        for kv in &mut self.kvs {
            kv.clear();
        }
        self.last_logits.clear();
    }

    pub fn reset(&mut self) {
        self.tokens.clear();
        self.pos = 0;
        self.last_logits.clear();
        for kv in &mut self.kvs {
            kv.clear();
        }
    }

    /// Token-by-token prompt prefill; leaves `logits()` at the last prompt row.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        for &t in ids {
            self.decode_token(t)?;
        }
        Ok(())
    }

    /// Forward `t`, store its KV rows and return the next-token logits.
    pub fn decode(&mut self, t: u32) -> Result<Vec<f32>, String> {
        self.decode_token(t)?;
        Ok(self.last_logits.clone())
    }

    pub fn decode_token(&mut self, t: u32) -> Result<(), String> {
        if t as usize >= self.cfg.vocab as usize {
            return Err(format!("token {t} out of vocab {}", self.cfg.vocab));
        }
        if self.pos >= self.max_ctx {
            return Err(format!("context full ({} >= {})", self.pos, self.max_ctx));
        }
        let logits = self.forward(t)?;
        self.tokens.push(t);
        self.pos += 1;
        self.last_logits = logits;
        Ok(())
    }

    fn forward(&mut self, tid: u32) -> Result<Vec<f32>, String> {
        let cfg = self.cfg.clone();
        let ds4 = self.ds4.clone();
        let hidden = cfg.hidden as usize;
        let hc = ds4.hc_count as usize;
        let dim = hc * hidden;
        let mut emb = vec![0f32; hidden];
        self.emb
            .dequant_row(self.emb.bytes(&self.g), tid as usize, &mut emb)?;
        let mut res = vec![0f32; dim];
        for s in 0..hc {
            res[s * hidden..(s + 1) * hidden].copy_from_slice(&emb);
        }
        let pos = self.pos as u32;
        let nt = self.nthreads;
        let eps = cfg.rms_eps;
        for i in 0..self.layers.len() {
            let tl = Instant::now();
            let l = &self.layers[i];
            let kv = &mut self.kvs[i];
            let (sub1, mut r1, post1) = mhc_read(
                &res,
                &l.hc_attn_fn,
                &l.hc_attn_base,
                &l.hc_attn_scale,
                hc,
                hidden,
                eps,
                ds4.hc_sinkhorn_iterations,
                nt,
            );
            let att = attention(
                &self.g, kv, l, &sub1, pos, &cfg, &ds4, eps, self.sliding_window, self.max_ctx,
                &self.inv_freq, self.yarn.attn_factor, &self.comp_inv_freq, nt,
            )?;
            mhc_combine(&mut r1, &att, &post1, hc, hidden);

            let (sub2, mut r2, post2) = mhc_read(
                &r1,
                &l.hc_ffn_fn,
                &l.hc_ffn_base,
                &l.hc_ffn_scale,
                hc,
                hidden,
                eps,
                ds4.hc_sinkhorn_iterations,
                nt,
            );
            let ffn_out = moe(&self.g, l, &sub2, tid, &cfg, &ds4, nt)?;
            mhc_combine(&mut r2, &ffn_out, &post2, hc, hidden);
            res = r2;
            if self.trace {
                let nrm: f32 = res.iter().map(|v| v * v).sum::<f32>().sqrt();
                eprintln!(
                    "[ds4] layer {:2} ratio={:3} {:.1} ms |res|={:.2}",
                    l.idx,
                    l.ratio,
                    tl.elapsed().as_secs_f64() * 1000.0,
                    nrm
                );
            }
        }
        // Output hyper-connection mix -> RMSNorm -> vocabulary head.
        let out_h = matvec_f32(&self.out_hc_fn, dim, hc, &res, nt);
        let w: Vec<f32> = out_h
            .iter()
            .zip(self.out_hc_base.iter())
            .map(|(&a, &b)| sigmoid(safe(a + b)))
            .collect();
        let mut mixed = vec![0f32; hidden];
        for s in 0..hc {
            let alpha = if s == 0 {
                1.0
            } else {
                self.out_hc_scale.first().copied().unwrap_or(1.0)
            };
            let off = s * hidden;
            for i in 0..hidden {
                mixed[i] += alpha * w[s] * res[off + i];
            }
        }
        let h = rmsnorm(&mixed, &self.out_norm, eps);
        let logits = self.out_w.matvec(&self.g, &h, nt)?;
        if logits.len() != cfg.vocab as usize {
            return Err(format!(
                "output produced {} logits != {}",
                logits.len(),
                cfg.vocab
            ));
        }
        for v in &logits {
            if !v.is_finite() {
                return Err("non-finite logit produced by deepseek4 forward".into());
            }
        }
        Ok(logits)
    }
}
