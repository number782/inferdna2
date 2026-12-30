//! DeepSeek-V4-Flash (`deepseek4`) CPU reference forward.
//!
//! Mmap-only bring-up backend: all quantized weights stay in the shard memory
//! maps ([`GgufSet::tensor_bytes`]); rows are dequantized on demand with
//! [`inferdna2_gguf::dequantize_row`] (including `MXFP4` for layers 26/42 down
//! experts, mapped through [`dequant_row_fixed`] because llama.cpp packs MXFP4
//! low/high nibbles as first/second 16-element halves rather than interleaved).
//! No full-model f32 copy is made; only small F32/BF16 control tensors
//! (norms, mHC projections, router matrices, sinks, biases) are cached as f32.
//!
//! Architecture implemented (43 layers, hidden 4096, 64 Q heads, 1 MLA KV
//! latent, hc=4 hyper-connection streams, top-6/256 MoE + 1 shared expert),
//! following llama.cpp b13729 `src/models/deepseek4.cpp`:
//!
//! * **mHC (manifold-constrained hyper-connections)** — per sublayer the
//!   flattened `hc*hidden` residual vector is RMSNorm'd (over all `hc*hidden`
//!   dims) then projected by `*_hc_fn` and offset by `*_hc_base` to
//!   `hc^2 + 2*hc = 24` mixes: `hc` pre gates (`sigmoid(mix*scale[0]+base)+eps`),
//!   `hc` post gates (`2*sigmoid(mix*scale[1]+base)`), and `hc*hc` residual-map
//!   logits (`mix*scale[2]+base`) projected onto the Birkhoff polytope by
//!   softmax + 20 Sinkhorn iterations. The sublayer input is
//!   `sum_s pre[s] * x[s]`; `hc_post` replaces the streams by
//!   `res[dst] = post[dst]*out + sum_src comb[dst][src]*res[src]`.
//!   At the head, `output_hc_fn`/`base` (with `output_hc_scale[0]`) produces
//!   `pre` gates for `sum_s pre[s]*res[s]`.
//!
//! * **MLA attention with sinks** — `attn_norm` RMSNorm -> `attn_q_a`
//!   (4096->1024) -> `attn_q_a_norm` -> `attn_q_b` (1024->64*512) -> per-head
//!   RMSNorm -> interleaved-pair RoPE on the last `rope.dimension_count=64`
//!   dims (base 10000 for ratio=0 layers, base 160000 + YaRN factor 16 for
//!   compressed layers). Compressed KV latent
//!   `c = RMSNorm(attn_kv @ x, attn_kv_a_norm)` (512) with the same RoPE.
//!   Each head scores `q[h]·c` scaled by `1/sqrt(512)` plus the per-head
//!   `attn_sinks[h]` logit (zero value); values are `c`. Inverse RoPE is
//!   applied to the 64 head outputs, which are then concatenated in groups of
//!   `64/8=8` heads (8*512=4096 per group) and passed through
//!   `attn_output_a` (per-group 4096->1024, no activation) and
//!   `attn_output_b` (8192->4096). The orthonormal Hadamard rotation applied
//!   to q/k and inversely to the attention output by llama.cpp cancels
//!   algebraically (H^2 = I).
//!
//! * **Compressed KV / indexer** — `compress_ratios[layer]` is 0 for layers
//!   0,1 (raw sliding window 128), 4 for even layers 2..42 (CSA), 128 for odd
//!   layers 3..41 (HCA). Compressor layers produce per-token
//!   `state_kv` and `state_score = attn_compressor_gate @ x + ape[pos % ratio]`;
//!   each completed block softmax-pools `state_kv` over `state_score` per
//!   channel, applies `attn_compressor_norm` and RoPE at the block's first
//!   raw position (compress base 160000 + YaRN). CSA uses overlapping
//!   previous+current 4-token windows; HCA uses a single 128-token window.
//!   Attention covers the last `sliding_window` raw latents plus all visible
//!   compressed blocks (the lightning-indexer top-512 selection is exact for
//!   fewer than 512 compressed blocks).
//!
//! * **MoE** — `ffn_norm` RMSNorm -> `ffn_gate_inp` (4096->256) router with
//!   `sqrt(softplus(logits))` gating; `exp_probs_b.bias` (layers 3..42) is
//!   added to the probs for expert selection only; first 3 layers use
//!   `ffn_gate_tid2eid` (token-id -> 6 expert ids). Selected weights are
//!   renormalized to sum 1 and scaled by `expert_weights_scale=1.5`. Each
//!   active expert runs `down(swiglu_clamp(gate, up, limit))` with
//!   `gate=min(gate,limit)`, `up=clamp(up,-limit,limit)`,
//!   `limit = swiglu_clamp_exp[layer]`; the shared expert is added
//!   unconditionally with `swiglu_clamp_shexp[layer]`.
//!
//! * **Head** — mHC output mix -> `output_norm` RMSNorm -> `output.weight`
//!   (row `tid` of `[4096, 129280]` Q4_K) -> logits.
//!
//! **Fidelity notes** — this is an f32 reference; llama.cpp's CPU/GPU backends
//! run quantized matmuls with Q8_K/Q8_0-quantized activations, F16 KV caches and
//! F16 flash-attention operands, so logits differ at the ~1e-3..1e-2 level and
//! deeper layers can flip near-tied expert selections. Verified against
//! llama.cpp b13729 first-token greedy parity on the local
//! DeepSeek-V4-Flash-0731-UD-Q2_K_XL oracle (`"Hi"` -> 201,
//! `"The capital of France is"` -> 11111, `"2+2 ="` -> 223); for the latter two
//! the top-6 token ordering also matches the oracle. The lightning indexer is
//! exact below 512 compressed blocks and approximated by full compressed
//! attention above it.

use std::sync::Arc;
use std::sync::Mutex;
use std::time::Instant;

use inferdna2_gguf::{GgmlType, GgufSet, dequantize_row};
use inferdna2_model::{Deepseek4Config, ModelConfig};

/// MXFP4 dequantization matching llama.cpp `dequantize_row_mxfp4`:
/// 32 elements per 17-byte block (E8M0 scale byte + 16 packed nibbles).
/// Low nibbles hold the first 16 elements, high nibbles the next 16
/// (`inf-gguf`'s generic helper interleaves them, which scrambles rows).
fn dequant_row_fixed(ty: GgmlType, data: &[u8], out: &mut [f32]) -> Result<(), String> {
    if ty != GgmlType::MXFP4 {
        return dequantize_row(ty, data, out);
    }
    const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let nb = out.len() / 32;
    if data.len() < nb * 17 || out.len() % 32 != 0 {
        return Err("MXFP4 row size mismatch".into());
    }
    let val = |nib: u8| -> f32 {
        let v = E2M1[(nib & 7) as usize];
        if nib & 8 != 0 { -v } else { v }
    };
    for b in 0..nb {
        let blk = &data[b * 17..(b + 1) * 17];
        // GGML_E8M0_TO_FP32_HALF: 2^(e-128), with doubled kvalues_fp4 table
        // folded into E2M1, giving E2M1 * 2^(e-127).
        let scale = 2f32.powi(blk[0] as i32 - 127);
        let o = &mut out[b * 32..(b + 1) * 32];
        for j in 0..16 {
            let byte = blk[1 + j];
            o[j] = val(byte & 0x0F) * scale;
            o[j + 16] = val(byte >> 4) * scale;
        }
    }
    Ok(())
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.max(0.0) + (-x.abs()).exp().ln_1p()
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
        dequant_row_fixed(self.ty, &data[off..off + rb], out)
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
            dequant_row_fixed(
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
                        if let Err(e) = dequant_row_fixed(sr.ty, &dd[off..off + rb], &mut row) {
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
                        if let Err(e) = dequant_row_fixed(sr.ty, &dd[off..off + rb], &mut row) {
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

/// Birkhoff projection matching `ggml_compute_forward_dsv4_hc_comb_f32`.
/// `comb[dst + hc*src]` stores the [dst][src] mixing matrix; row-softmax is
/// over `dst` for each `src`, followed by `eps` and alternating column/row
/// normalization with `eps`.
fn hc_sinkhorn(comb: &mut [f32], hc: usize, iters: u32, eps: f32) {
    for src in 0..hc {
        let off = src * hc;
        let mx = comb[off..off + hc]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0f32;
        for dst in 0..hc {
            let v = (comb[off + dst] - mx).exp();
            comb[off + dst] = v;
            s += v;
        }
        let inv = 1.0 / s;
        for dst in 0..hc {
            comb[off + dst] = comb[off + dst] * inv + eps;
        }
    }
    // norm_cols: for each dst, sum over src and divide
    let norm_cols = |c: &mut [f32]| {
        for dst in 0..hc {
            let mut s = eps;
            for src in 0..hc {
                s += c[dst + hc * src];
            }
            let inv = 1.0 / s;
            for src in 0..hc {
                c[dst + hc * src] *= inv;
            }
        }
    };
    // norm_rows: for each src, sum over dst and divide
    let norm_rows = |c: &mut [f32]| {
        for src in 0..hc {
            let off = src * hc;
            let mut s = eps;
            for dst in 0..hc {
                s += c[off + dst];
            }
            let inv = 1.0 / s;
            for dst in 0..hc {
                c[off + dst] *= inv;
            }
        }
    };
    norm_cols(comb);
    for _ in 1..iters {
        norm_rows(comb);
        norm_cols(comb);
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

/// Per-pair RoPE angles for ggml `GGML_ROPE_TYPE_NORMAL` (interleaved pairs).
/// ggml's `rotate_pairs(..., src + n_offs, ...)` shifts the data pointer by
/// `n_offs` but indexes the cache from 0 (`cache[i0]` for i0 in 0..n_dims), so
/// the rotated last-`n_dims` dims use pair indices `j = 0..n_dims/2` and YaRN's
/// `rope_yarn_ramp` uses those same pair indices.
fn rope_angles(
    theta: f32,
    d_rot: usize,
    ext_factor: f32,
    beta_fast: f32,
    beta_slow: f32,
    n_ctx_orig: u32,
) -> Vec<f32> {
    let half = d_rot / 2;
    let inv_base = theta.ln();
    let corr = |beta: f32| -> f32 {
        (d_rot as f32 * (n_ctx_orig as f32 / (2.0 * std::f32::consts::PI * beta)).ln())
            / (2.0 * inv_base)
    };
    let (low, high) = if ext_factor != 0.0 {
        (corr(beta_fast), corr(beta_slow))
    } else {
        (0.0, 1.0)
    };
    let freq_scale = if ext_factor != 0.0 { 1.0 / ext_factor } else { 1.0 };
    let mut angles = Vec::with_capacity(half);
    for j in 0..half {
        let f = theta.powf(-2.0 * j as f32 / d_rot as f32);
        let a = if ext_factor != 0.0 {
            let y = (j as f32 - low) / (high - low).max(0.001);
            let ramp = 1.0 - y.clamp(0.0, 1.0);
            let mix = ramp * ext_factor;
            f * (freq_scale * (1.0 - mix) + mix)
        } else {
            f
        };
        angles.push(a);
    }
    angles
}

/// Apply interleaved-pair RoPE to the last `inv.len()*2` elements of `v`
/// (`off = v.len() - 2*inv.len()` is the first rotated dim).
fn rope_norm(v: &mut [f32], inv: &[f32], pos: u32, inverse: bool) {
    let off = v.len().saturating_sub(inv.len() * 2);
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    for (j, &f) in inv.iter().enumerate() {
        let ang = pos as f32 * f;
        let c = ang.cos();
        let s = ang.sin() * sign;
        let a = v[off + 2 * j];
        let b = v[off + 2 * j + 1];
        v[off + 2 * j] = a * c - b * s;
        v[off + 2 * j + 1] = b * c + a * s;
    }
}

struct Layer {
    idx: usize,
    ratio: u32,
    clamp_exp: f32,
    clamp_shexp: f32,
    raw_angles: Vec<f32>,
    comp_angles: Vec<f32>,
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
/// `state_kv`/`state_score` hold the per-token compressor state rows (needed
/// for CSA's overlapping previous+current windows) and `blocks` holds the
/// softmax-pooled compressed latents for ratio > 0 layers.
struct KvLayer {
    raw: Vec<(u32, Vec<f32>)>,
    state_kv: Vec<Vec<f32>>,
    state_score: Vec<Vec<f32>>,
    blocks: Vec<(u32, Vec<f32>)>, // (compressed position, latent)
}

impl KvLayer {
    fn new() -> Self {
        Self {
            raw: Vec::new(),
            state_kv: Vec::new(),
            state_score: Vec::new(),
            blocks: Vec::new(),
        }
    }
    fn clear(&mut self) {
        self.raw.clear();
        self.state_kv.clear();
        self.state_score.clear();
        self.blocks.clear();
    }
}

/// mHC read for one sublayer: `(sublayer_input[H], post[hc], comb[hc*hc])`.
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
    // `build_hc_mixes`: RMSNorm the flattened hc*hidden residual (across all
    // streams), then project to the 24 raw mixes.
    let flat_norm = rmsnorm(x, &vec![1.0; dim], eps);
    let raw_mixes = matvec_f32(fn_w, dim, hc * hc + 2 * hc, &flat_norm, nt);
    let mut pre = vec![0f32; hc];
    let mut post = vec![0f32; hc];
    let sp = scale.first().copied().unwrap_or(1.0);
    let spo = scale.get(1).copied().unwrap_or(1.0);
    let sc = scale.get(2).copied().unwrap_or(1.0);
    for s in 0..hc {
        pre[s] = sigmoid(safe(raw_mixes[s] * sp + base[s])) + eps;
        post[s] = 2.0 * sigmoid(safe(raw_mixes[hc + s] * spo + base[hc + s]));
    }
    let mut comb = vec![0f32; hc * hc];
    for s in 0..hc {
        for c in 0..hc {
            let j = s + c * hc;
            comb[j] = safe(raw_mixes[2 * hc + j] * sc + base[2 * hc + j]);
        }
    }
    hc_sinkhorn(&mut comb, hc, iters, eps);

    let mut sub = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        let w = pre[s];
        for i in 0..hidden {
            sub[i] += w * x[off + i];
        }
    }
    (sub, post, comb)
}

/// Scatter sublayer output back into the hc residual streams.
fn mhc_combine(
    res: &mut [f32],
    out: &[f32],
    post: &[f32],
    comb: &[f32],
    hc: usize,
    hidden: usize,
) {
    let old = res.to_vec();
    for s in 0..hc {
        let off = s * hidden;
        let pv = safe(post[s]);
        for i in 0..hidden {
            let mut acc = pv * out[i];
            for c in 0..hc {
                acc += comb[s + c * hc] * old[c * hidden + i];
            }
            res[off + i] = acc;
        }
    }
}

/// Compressed KV latent for one raw token (post RMSNorm, RoPE'd tail).
fn compute_compressed_raw(
    g: &GgufSet,
    l: &Layer,
    xn: &[f32],
    pos: u32,
    eps: f32,
    angles: &[f32],
    nt: usize,
) -> Result<Vec<f32>, String> {
    let mut c = l.attn_kv.matvec(g, xn, nt)?;
    c = rmsnorm(&c, &l.attn_kv_a_norm, eps);
    rope_norm(&mut c, angles, pos, false);
    Ok(c)
}

/// Per-token compressor state `(kv, score)` for ratio > 0 layers:
/// `kv = attn_compressor_kv @ xn`, `score = attn_compressor_gate @ xn + ape[pos%ratio]`.
fn compute_compressor_rows(
    g: &GgufSet,
    l: &Layer,
    xn: &[f32],
    subpos: usize,
    nt: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let mut kv = l
        .comp_kv
        .as_ref()
        .ok_or("compressor_kv missing")?
        .matvec(g, xn, nt)?;
    let mut score = l
        .comp_gate
        .as_ref()
        .ok_or("compressor_gate missing")?
        .matvec(g, xn, nt)?;
    let ape = l.comp_ape.as_ref().ok_or("compressor_ape missing")?;
    let ape_data = ape.bytes(g);
    let ape_rows = ape.rows();
    let sp = subpos % ape_rows.max(1);
    if sp < ape_rows && ape.in_dim() == kv.len() {
        let mut row = vec![0f32; kv.len()];
        ape.dequant_row(ape_data, sp, &mut row)?;
        for (v, &a) in score.iter_mut().zip(row.iter()) {
            *v += a;
        }
    }
    Ok((kv, score))
}

/// Softmax-pool `values` over `scores` per channel (each row has `rank` values
/// and `rank` scores): `out[d] = sum_r softmax_r(scores[r][d]) * values[r][d]`.
fn compress_pool(values: &[&[f32]], scores: &[&[f32]], rank: usize) -> Vec<f32> {
    let mut out = vec![0f32; rank];
    for d in 0..rank {
        let mut mx = f32::NEG_INFINITY;
        for s in scores {
            mx = mx.max(safe(s[d]));
        }
        let mut sum = 0f32;
        let mut ws = Vec::with_capacity(values.len());
        for s in scores {
            let w = (safe(s[d]) - mx).exp();
            ws.push(w);
            sum += w;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        let mut acc = 0f32;
        for (r, w) in ws.iter().enumerate() {
            acc += (*w * inv) * safe(values[r][d]);
        }
        out[d] = acc;
    }
    out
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
    angles: &[f32],
    comp_angles: &[f32],
    rank: usize,
    nt: usize,
) -> Result<(), String> {
    let c = compute_compressed_raw(g, l, xn, pos, eps, angles, nt)?;
    kv.raw.push((pos, c));
    if kv.raw.len() > sliding_window {
        let drop = kv.raw.len() - sliding_window;
        kv.raw.drain(0..drop);
    }
    if l.ratio == 0 {
        return Ok(());
    }
    let (skv, sscore) = compute_compressor_rows(g, l, xn, (pos % l.ratio) as usize, nt)?;
    kv.state_kv.push(skv);
    kv.state_score.push(sscore);
    let ratio = l.ratio as usize;
    if (pos + 1) % l.ratio == 0 && kv.state_kv.len() >= ratio {
        let n = kv.state_kv.len();
        let src_start = n - ratio;
        let mut vals: Vec<&[f32]> = Vec::new();
        let mut scs: Vec<&[f32]> = Vec::new();
        if l.ratio == 4 && n >= 2 * ratio {
            let prev_start = src_start - ratio;
            for j in 0..ratio {
                vals.push(&kv.state_kv[prev_start + j][..rank]);
                scs.push(&kv.state_score[prev_start + j][..rank]);
            }
            for j in 0..ratio {
                vals.push(&kv.state_kv[src_start + j][rank..2 * rank]);
                scs.push(&kv.state_score[src_start + j][rank..2 * rank]);
            }
        } else if l.ratio == 4 {
            // First CSA block: the previous window is the zero/-inf padded row
            // (softmax excludes it), so only the current-window (second) half
            // of each state row participates.
            for j in 0..ratio {
                vals.push(&kv.state_kv[src_start + j][rank..2 * rank]);
                scs.push(&kv.state_score[src_start + j][rank..2 * rank]);
            }
        } else {
            for j in 0..ratio {
                vals.push(&kv.state_kv[src_start + j][..rank]);
                scs.push(&kv.state_score[src_start + j][..rank]);
            }
        }
        let mut block = compress_pool(&vals, &scs, rank);
        if let Some(norm) = &l.comp_norm {
            if norm.len() == rank {
                block = rmsnorm(&block, norm, eps);
            }
        }
        rope_norm(&mut block, comp_angles, pos + 1 - l.ratio, false);
        kv.blocks.push((pos / l.ratio, block));
        let max_blocks = max_ctx / l.ratio as usize;
        if kv.blocks.len() > max_blocks {
            let drop = kv.blocks.len() - max_blocks;
            kv.blocks.drain(0..drop);
        }
        // Keep `2*ratio` state rows for CSA's overlapping previous window,
        // `ratio` for HCA (matching llama_dsv4_comp_state::state_size).
        let keep = if l.ratio == 4 { 2 * ratio } else { ratio };
        if kv.state_kv.len() > keep {
            let drop = kv.state_kv.len() - keep;
            kv.state_kv.drain(0..drop);
            kv.state_score.drain(0..drop);
        }
    }
    Ok(())
}

/// One MLA attention sublayer: Q projection, absorbed-MLA scoring with
/// attention sinks, RoPE-back, grouped head concatenation and 2-layer output
/// projection.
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
    angles: &[f32],
    comp_angles: &[f32],
    nt: usize,
) -> Result<Vec<f32>, String> {
    let hidden = cfg.hidden as usize;
    let nh = cfg.n_heads as usize;
    let rank = ds4.kv_lora_rank as usize;
    let vdim = ds4.v_head_dim as usize;
    let groups = ds4.output_group_count as usize;
    let q_lora = ds4.q_lora_rank as usize;

    let xn = rmsnorm(sub, &l.attn_norm, eps);
    append_kv(
        g, kv, l, &xn, pos, eps, sliding_window, max_ctx, angles, comp_angles, rank, nt,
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
        let mut qh = q[off..off + vdim].to_vec();
        // Per-head RMSNorm over the 512-dim head (`q_norm`, no weight).
        let qrms = (qh.iter().map(|v| v * v).sum::<f32>() / vdim as f32 + eps).sqrt().recip();
        for v in &mut qh {
            *v *= qrms;
        }
        rope_norm(&mut qh, angles, pos, false);
        for i in off..off + vdim {
            q[i] = qh[i - off] * scale;
        }
    }

    // Candidate KV entries: raw sliding window + all visible compressed blocks.
    // Indexer top-512 selection on CSA layers is exact below 512 blocks.
    let mut cands: Vec<&[f32]> = Vec::with_capacity(kv.raw.len() + kv.blocks.len());
    for (_, c) in &kv.raw {
        cands.push(c.as_slice());
    }
    for (_, bc) in &kv.blocks {
        cands.push(bc.as_slice());
    }
    let n_cand = cands.len();

    let mut heads_out = vec![0f32; nh * rank];
    for h in 0..nh {
        let qh = &q[h * vdim..h * vdim + rank];
        let mut scores = Vec::with_capacity(n_cand + 1);
        for c in &cands {
            let mut dot = 0f32;
            for i in 0..rank {
                dot += qh[i] * c[i];
            }
            scores.push(safe(dot));
        }
        // Attention sink: extra zero-valued key with fixed logit.
        scores.push(safe(l.attn_sinks[h]));
        softmax(&mut scores);
        let ho = &mut heads_out[h * rank..(h + 1) * rank];
        for (ci, c) in cands.iter().enumerate() {
            let p = scores[ci];
            for i in 0..rank {
                ho[i] += p * c[i];
            }
        }
        rope_norm(ho, angles, pos, true);
    }

    // Concatenate `nh/groups` (8) head outputs per output group (8*512=4096).
    let hpg = nh / groups;
    let o_group_dim = hpg * rank;
    let mut grouped = vec![0f32; groups * o_group_dim];
    for g in 0..groups {
        let out = &mut grouped[g * o_group_dim..(g + 1) * o_group_dim];
        for h in g * hpg..(g + 1) * hpg {
            let ho = &heads_out[h * rank..(h + 1) * rank];
            let dst = (h - g * hpg) * rank;
            out[dst..dst + rank].copy_from_slice(ho);
        }
    }
    if grouped.len() != groups * o_group_dim {
        return Err(format!(
            "grouped attention {} != hidden {hidden}",
            grouped.len()
        ));
    }
    // Per-group low-rank output projection (4096 -> 8*1024 -> 4096), no act.
    let o_lora = ds4.output_lora_rank as usize;
    let aw = l.attn_output_a.bytes(g);
    let arb = l.attn_output_a.row_bytes()?;
    let mut mid = vec![0f32; groups * o_lora];
    let mut row = vec![0f32; o_group_dim];
    for g in 0..groups {
        let gx = &grouped[g * o_group_dim..(g + 1) * o_group_dim];
        for j in 0..o_lora {
            let r = g * o_lora + j;
            let off = r * arb;
            if off + arb > aw.len() {
                return Err("attn_output_a row out of range".into());
            }
            dequant_row_fixed(l.attn_output_a.ty, &aw[off..off + arb], &mut row)?;
            let mut acc = 0f32;
            for i in 0..o_group_dim {
                acc += row[i] * gx[i];
            }
            mid[r] = acc;
        }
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
    // DeepSeek-V4 uses sqrt(softplus(logit)) scoring; exp_probs_b is added to
    // the probs (not logits) for expert selection only.
    let probs: Vec<f32> = logits
        .iter()
        .map(|&v| softplus(safe(v)).max(0.0).sqrt())
        .collect();
    let selection: Vec<f32> = match &l.exp_bias {
        Some(b) => probs
            .iter()
            .zip(b.iter())
            .map(|(&p, &bv)| p + bv)
            .collect(),
        None => probs.clone(),
    };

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
            selection[b]
                .partial_cmp(&selection[a])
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
            // ggml_swiglu_clamp: gate = min(gate, limit), up = clamp(up, -limit, limit)
            let gc = (*g).min(clamp);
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
        let gc = gv.min(cs);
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

        // YaRN: factor 16 / original 65536 / beta_fast 32 / beta_slow 1.
        // DeepSeek-V4 cancels ggml's rope mscale (`dsv4_rope_attn_factor`), so
        // effective mscale is 1.0. Raw layers (ratio=0) use base 10000 without
        // YaRN; compressed layers use base 160000 with YaRN ext_factor=factor.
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
        let rope_dims = ds4.qk_rope_head_dim as usize;
        let raw_angles = rope_angles(cfg.rope_theta, rope_dims, 0.0, 0.0, 0.0, orig);
        let comp_theta = g
            .get_f32("deepseek4.attention.compress_rope_freq_base")
            .unwrap_or(160_000.0);
        let comp_angles = rope_angles(comp_theta, rope_dims, factor, bf, bs, orig);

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
                raw_angles: raw_angles.clone(),
                comp_angles: comp_angles.clone(),
                hc_attn_fn: TRef::get(&g, &p("hc_attn_fn.weight"))?.f32_mat(&g)?,
                hc_attn_base: TRef::get(&g, &p("hc_attn_base.weight"))?
                    .f32_vec(&g, hc * hc + 2 * hc)?,
                hc_attn_scale: TRef::get(&g, &p("hc_attn_scale.weight"))?.f32_vec(&g, 3)?,
                hc_ffn_fn: TRef::get(&g, &p("hc_ffn_fn.weight"))?.f32_mat(&g)?,
                hc_ffn_base: TRef::get(&g, &p("hc_ffn_base.weight"))?
                    .f32_vec(&g, hc * hc + 2 * hc)?,
                hc_ffn_scale: TRef::get(&g, &p("hc_ffn_scale.weight"))?.f32_vec(&g, 3)?,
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
            let (sub1, post1, comb1) = mhc_read(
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
                &l.raw_angles, &l.comp_angles, nt,
            )?;
            mhc_combine(&mut res, &att, &post1, &comb1, hc, hidden);

            let (sub2, post2, comb2) = mhc_read(
                &res,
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
            mhc_combine(&mut res, &ffn_out, &post2, &comb2, hc, hidden);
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
        let flat_norm = rmsnorm(&res, &vec![1.0; dim], eps);
        let out_h = matvec_f32(&self.out_hc_fn, dim, hc, &flat_norm, nt);
        let sc = self.out_hc_scale.first().copied().unwrap_or(1.0);
        let w: Vec<f32> = out_h
            .iter()
            .zip(self.out_hc_base.iter())
            .map(|(&a, &b)| sigmoid(safe(a * sc + b)) + eps)
            .collect();
        let mut mixed = vec![0f32; hidden];
        for s in 0..hc {
            let off = s * hidden;
            for i in 0..hidden {
                mixed[i] += w[s] * res[off + i];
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
        // `INF_DS4_LOGITS=1` prints the top-10 logits/logprobs of each
        // processed position for oracle parity debugging.
        if std::env::var_os("INF_DS4_LOGITS").is_some() {
            let mut order: Vec<usize> = (0..logits.len()).collect();
            order.sort_by(|&a, &b| {
                logits[b]
                    .partial_cmp(&logits[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let mx = logits[order[0]];
            let mut z = 0f32;
            for &i in &order {
                z += (logits[i] - mx).exp();
            }
            eprintln!("[ds4] top logits (pos={}, tid={}):", self.pos, tid);
            for &i in order.iter().take(10) {
                eprintln!(
                    "  {:6}  {:10.5}  lp={:9.5}",
                    i,
                    logits[i],
                    (logits[i] - mx) - z.ln()
                );
            }
        }
        Ok(logits)
    }
}
