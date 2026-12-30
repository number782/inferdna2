//! CPU reference forward for Inkling-2-Looped (`inkling2_loop`, femto-mini-1.0_26B).
//!
//! Implements the validated reference graph from upstream llama.cpp master
//! `70138320` (`src/models/inkling2.cpp`, `inkling2-loop.cpp`): 24 physical
//! layers, loop core `[6, 18)` run 3 passes (48 cache slots), per-weight
//! Hadamard-folded matmuls (`prism.hadamard`), relative-position bias + per-query
//! attention sink (no RoPE), QK L2 clipping, short convolutions with per-slot
//! state, depth-attention residual blocks, loop control MLPs, sigmoid-routed
//! MoE with `exp_probs_b` bias + route scale and SiTU activation, and a folded
//! output head with tanh softcap and vocabulary unpadding.
//!
//! Scope: CPU reference for short prompts (token-by-token). It is numerically
//! f32 throughout; the oracle uses q8_0 quantized activations for the PTQ1_0
//! expert matmuls, so logits agree only to f32-vs-q8 tolerance while greedy
//! ids are expected to match. State is kept per cache slot: K/V for every
//! processed position (SWA layers simply mask keys older than 1024) and the
//! 3-tap short-conv history. Full-state snapshots are supported up to
//! `SNAP_MAX_POS` tokens; longer prompts replay from position 0.

use std::collections::HashMap;
use std::time::Instant;

use inferdna2_gguf::{dequantize_row, Gguf, GgmlType};
use inferdna2_model::{Inkling2Config, ModelConfig};

use crate::femto_prism::{validate_prism_weights, HadamardFold};
use crate::femto_gpu::FemtoGpuForward;

const SNAP_MAGIC: &[u8; 8] = b"FEMTSN01";
/// Snapshots serialize the full per-slot K/V history; cap them so a long
/// prompt cannot blow up host memory or copy time (longer prompts replay).
const SNAP_MAX_POS: usize = 256;
/// Loop control names in `LOOP_CTRL_*` order (Q, K, V, FFN).
const CTRL_NAMES: [&str; 4] = ["q", "k", "v", "ffn"];

/// Per-slot recurrent state: K/V history and short-conv taps.
struct FemtoState {
    pos: usize,
    /// `k[slot]` / `v[slot]`: `pos * kv_dim` floats (head-major per token).
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// `conv[slot]`: `3 * n_sconv_channels` floats; per channel 3 taps
    /// `[oldest, middle, newest]` at `c*3 + 0..3`.
    conv: Vec<Vec<f32>>,
}

impl FemtoState {
    fn new(ik: &Inkling2Config) -> Self {
        let n = ik.n_slots as usize;
        let nc = ik.n_sconv_channels as usize;
        Self {
            pos: 0,
            k: vec![Vec::new(); n],
            v: vec![Vec::new(); n],
            conv: vec![vec![0f32; nc * 3]; n],
        }
    }
    fn reset(&mut self) {
        self.pos = 0;
        for x in self.k.iter_mut() {
            x.clear();
        }
        for x in self.v.iter_mut() {
            x.clear();
        }
        for x in self.conv.iter_mut() {
            x.fill(0.0);
        }
    }
}

/// CPU reference runner for `inkling2_loop` / `inkling2`.
pub struct FemtoCpu {
    pub cfg: ModelConfig,
    pub ik: Inkling2Config,
    g: Gguf,
    ctx: usize,
    nthreads: usize,
    folds: HashMap<String, HadamardFold>,
    embed_inv: Option<HadamardFold>,
    state: FemtoState,
    last_logits: Vec<f32>,
    /// Print per-stage timings (`INF_FEMTO_TRACE=1`).
    pub trace: bool,
    /// Round-131 optional GPU forward backend (`INF_FEMTO_GPU=1` or CLI
    /// `--femto-gpu`; round-133 CLI/serve default = GPU via
    /// `open_default_gpu`, while direct `open` stays CPU reference for
    /// oracle/unit tests; `INF_FEMTO_GPU=0`/`--femto-cpu` forces CPU). When `Some`, the token
    /// loop/logits/position dispatch to `FemtoGpuForward`; snapshots are
    /// CPU-only (the GPU path reports `supports_state_snapshot() == false` and
    /// the session replays prefixes instead of restoring).
    gpu: Option<FemtoGpuForward>,
    /// Pre-projected image embedding rows `(start_pos, rows)` injected after
    /// `token_embd_norm` (text-only); empty when no image input is installed.
    image_ranges: Vec<(usize, Vec<f32>)>,
}

// ------------------------------------------------------------------ small math

#[inline]
fn sigmoid(v: f32) -> f32 {
    if v >= 0.0 {
        1.0 / (1.0 + (-v).exp())
    } else {
        let e = v.exp();
        e / (1.0 + e)
    }
}

fn rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0f32;
    for &v in x {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    let mut out = vec![0f32; n];
    match w {
        Some(w) => {
            for i in 0..n {
                out[i] = x[i] * scale * w[i];
            }
        }
        None => {
            for i in 0..n {
                out[i] = x[i] * scale;
            }
        }
    }
    out
}

fn rms_norm_inplace(x: &mut [f32], eps: f32) {
    let n = x.len();
    let mut sum = 0f32;
    for &v in x.iter() {
        sum += v * v;
    }
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    for v in x.iter_mut() {
        *v *= scale;
    }
}

/// `clip(x, scale, t)` from `inkling2.cpp`: optional per-channel scale, then
/// `t * x / max(||x||_2, t)` over each head's `dim` channels.
fn clip_heads(x: &mut [f32], scale: Option<&[f32]>, heads: usize, dim: usize, t: f32) {
    for h in 0..heads {
        let base = h * dim;
        let sl = &mut x[base..base + dim];
        let mut norm2 = 0f32;
        match scale {
            Some(s) => {
                for d in 0..dim {
                    sl[d] *= s[base + d];
                    norm2 += sl[d] * sl[d];
                }
            }
            None => {
                for d in 0..dim {
                    norm2 += sl[d] * sl[d];
                }
            }
        }
        let norm = norm2.sqrt();
        if norm > t {
            let f = t / norm;
            for d in 0..dim {
                sl[d] *= f;
            }
        }
    }
}

/// Depth attention `mix(blocks, cur, queries)`: states are
/// `[norm(blocks.last), ..., norm(blocks[0]), norm(cur)]`; each query produces
/// one weighted sum with softmax over states of `dot(state, query)/sqrt(hidden)`.
fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[Vec<f32>], hidden: usize) -> Vec<Vec<f32>> {
    const MIX_EPS: f32 = 1e-6;
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(rms_norm(b, None, MIX_EPS));
    }
    states.push(rms_norm(cur, None, MIX_EPS));
    let inv_sqrt = 1.0f32 / (hidden as f32).sqrt();
    let mut out = Vec::with_capacity(queries.len());
    for q in queries {
        let mut scores: Vec<f32> = states
            .iter()
            .map(|s| {
                let d: f32 = s.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                d * inv_sqrt
            })
            .collect();
        let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut den = 0f32;
        for s in scores.iter_mut() {
            *s = (*s - m).exp();
            den += *s;
        }
        let mut o = vec![0f32; hidden];
        for (s, &w) in states.iter().zip(scores.iter()) {
            let w = w / den;
            for i in 0..hidden {
                o[i] += w * s[i];
            }
        }
        out.push(o);
    }
    out
}

/// SiTU activation: `beta*tanh(g/beta)*sigmoid(g) * lb*tanh(u/lb)`.
#[inline]
fn situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
    let a = beta * (g / beta).tanh() * sigmoid(g);
    let b = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
    a * b
}

/// Sigmoid MoE selection: `probs = sigmoid(logits)`, `sel = probs + bias`, take
/// the top-`k` (descending `sel`, ties by lower expert id), return
/// `(expert_ids, weights)` with the unbiased probs normalized by
/// `sum + 1e-20` and scaled by `route_scale`.
fn moe_select(
    router_logits: &[f32],
    bias: &[f32],
    k: usize,
    route_scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = router_logits.iter().map(|&v| sigmoid(v)).collect();
    let mut sel: Vec<usize> = (0..probs.len()).collect();
    let sel_score = |e: usize| probs[e] + bias.get(e).copied().unwrap_or(0.0);
    sel.sort_by(|&a, &b| {
        sel_score(b)
            .partial_cmp(&sel_score(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    let top: Vec<usize> = sel.into_iter().take(k).collect();
    let mut ws: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
    let sum: f32 = ws.iter().sum();
    let inv = 1.0 / (sum + 1e-20);
    for w in ws.iter_mut() {
        *w *= inv * route_scale;
    }
    (top, ws)
}

/// One short-conv step for a single slot (channels `offset..offset+n_channels`
/// of the state) plus its state update. `weight` is `[n_conv, n_channels]`
/// (flat `ch*n_conv + tap`); `state` is the full per-slot state (flat
/// `channel*3 + tap`, oldest first); `dynamic` is `[n_conv, n_heads]` (flat
/// `lag + n_conv*head`) or empty. `n_conv` must be 4 (3 state taps).
fn convolve_core(
    cur: &[f32],
    weight: &[f32],
    state: &mut [f32],
    offset: usize,
    n_channels: usize,
    dynamic: &[f32],
    n_heads: usize,
    head_dim: usize,
    n_conv: usize,
) -> Vec<f32> {
    debug_assert_eq!(n_conv, 4);
    let ndyn = !dynamic.is_empty();
    let inv = 1.0f32 / (((if ndyn { 2 } else { 1 }) * n_conv + 1) as f32).sqrt();
    let mut out = vec![0f32; n_channels];
    for c in 0..n_channels {
        let s = &mut state[(offset + c) * 3..(offset + c) * 3 + 3];
        let (r0, r1, r2, r3) = (s[0], s[1], s[2], cur[c]);
        let w = &weight[c * n_conv..c * n_conv + n_conv];
        let mut acc = cur[c];
        // taps: weight[0] oldest (t-3) .. weight[3] current
        acc += w[0] * r0 + w[1] * r1 + w[2] * r2 + w[3] * r3;
        if ndyn {
            let head = c / head_dim;
            debug_assert!(head < n_heads);
            // lag 0 -> current, lag 3 -> oldest
            acc += dynamic[0 + n_conv * head] * r3
                + dynamic[1 + n_conv * head] * r2
                + dynamic[2 + n_conv * head] * r1
                + dynamic[3 + n_conv * head] * r0;
        }
        // shift: [t-2, t-1, t]
        s[0] = r1;
        s[1] = r2;
        s[2] = r3;
        out[c] = acc * inv;
    }
    out
}

// ------------------------------------------------------------------ raw matvec

fn matvec_raw(
    ty: GgmlType,
    data: &[u8],
    in_dim: usize,
    out_dim: usize,
    x: &[f32],
    nthreads: usize,
) -> Result<Vec<f32>, String> {
    let (be, bb) = ty
        .block_layout()
        .ok_or_else(|| format!("femto: unsupported quant type {}", ty.name()))?;
    if in_dim as u64 % be != 0 {
        return Err(format!(
            "femto: input dim {in_dim} not divisible by {} block {} ({ty:?})",
            be,
            ty.name()
        ));
    }
    let row_bytes = (in_dim as u64 / be * bb) as usize;
    if data.len() < out_dim * row_bytes {
        return Err(format!(
            "femto: tensor data too short: need {} bytes for {out_dim} rows of {in_dim} ({ty:?}), have {}",
            out_dim * row_bytes,
            data.len()
        ));
    }
    if x.len() != in_dim {
        return Err(format!("femto: matvec input len {} != {in_dim}", x.len()));
    }
    let mut out = vec![0f32; out_dim];
    let work = (in_dim as u64) * (out_dim as u64);
    let nt = if work >= (1 << 20) {
        nthreads.min(out_dim).max(1)
    } else {
        1
    };
    let row_dot = |o: usize, scratch: &mut [f32]| -> Result<f32, String> {
        let row = &data[o * row_bytes..(o + 1) * row_bytes];
        let mut sum = 0f32;
        if ty == GgmlType::F32 {
            for i in 0..in_dim {
                let w = f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap());
                sum += w * x[i];
            }
        } else {
            dequantize_row(ty, row, scratch)?;
            for i in 0..in_dim {
                sum += scratch[i] * x[i];
            }
        }
        Ok(sum)
    };
    if nt <= 1 {
        let mut scratch = vec![0f32; in_dim];
        for o in 0..out_dim {
            out[o] = row_dot(o, &mut scratch)?;
        }
    } else {
        let chunk = (out_dim + nt - 1) / nt;
        let mut errs: Vec<String> = Vec::new();
        std::thread::scope(|s| {
            let mut handles = Vec::new();
            for (ci, chunk_out) in out.chunks_mut(chunk).enumerate() {
                let base = ci * chunk;
                handles.push(s.spawn(move || -> Result<(), String> {
                    let mut scratch = vec![0f32; in_dim];
                    for (j, o) in chunk_out.iter_mut().enumerate() {
                        *o = row_dot(base + j, &mut scratch)?;
                    }
                    Ok(())
                }));
            }
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => errs.push(e),
                    Err(_) => errs.push("femto: matvec worker panicked".into()),
                }
            }
        });
        if !errs.is_empty() {
            return Err(errs.join("; "));
        }
    }
    Ok(out)
}

/// Entry for read-only tensors: F32 vector.
fn f32_vec(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("femto: missing tensor {name}"))?;
    if t.ty != GgmlType::F32 {
        return Err(format!(
            "femto: tensor {name} is {}, expected F32",
            t.ty.name()
        ));
    }
    let data = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("femto: cannot read tensor {name}"))?;
    let n = t.n_elements as usize;
    if data.len() < n * 4 {
        return Err(format!("femto: tensor {name} data truncated"));
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        out.push(f32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap()));
    }
    Ok(out)
}

fn fold_in(folds: &HashMap<String, HadamardFold>, name: &str, x: &[f32]) -> Vec<f32> {
    match folds.get(name) {
        Some(f) => {
            let mut out = vec![0f32; x.len()];
            // validated at open: block divides width and signs width matches
            f.transform(x, &mut out).expect("validated hadamard transform");
            out
        }
        None => x.to_vec(),
    }
}

struct Ctx<'a> {
    g: &'a Gguf,
    cfg: &'a ModelConfig,
    ik: &'a Inkling2Config,
    folds: &'a HashMap<String, HadamardFold>,
    embed_inv: Option<&'a HadamardFold>,
    nthreads: usize,
    trace: bool,
}

impl Ctx<'_> {
    fn mv(&self, name: &str, x: &[f32]) -> Result<Vec<f32>, String> {
        let t = self
            .g
            .tensor(name)
            .ok_or_else(|| format!("femto: missing tensor {name}"))?;
        let data = self
            .g
            .tensor_bytes(name)
            .ok_or_else(|| format!("femto: cannot read tensor {name}"))?;
        let in_dim = t.dims[0] as usize;
        let out_dim = if t.dims.len() >= 2 { t.dims[1] as usize } else { 1 };
        matvec_raw(t.ty, data, in_dim, out_dim, x, self.nthreads)
    }

    fn mv_rows(&self, name: &str, x: &[f32], rows: usize) -> Result<Vec<f32>, String> {
        let t = self
            .g
            .tensor(name)
            .ok_or_else(|| format!("femto: missing tensor {name}"))?;
        let data = self
            .g
            .tensor_bytes(name)
            .ok_or_else(|| format!("femto: cannot read tensor {name}"))?;
        let in_dim = t.dims[0] as usize;
        let out_dim = t.dims[1] as usize;
        if rows > out_dim {
            return Err(format!(
                "femto: {name} has {out_dim} rows, requested {rows}"
            ));
        }
        matvec_raw(t.ty, data, in_dim, rows, x, self.nthreads)
    }

    /// Matvec for one expert slice of a 3-D expert tensor `[in, out, n_expert]`.
    fn mv_expert(
        &self,
        name: &str,
        expert: usize,
        x: &[f32],
        out_dim: usize,
        in_dim: usize,
    ) -> Result<Vec<f32>, String> {
        let t = self
            .g
            .tensor(name)
            .ok_or_else(|| format!("femto: missing tensor {name}"))?;
        if t.dims.len() != 3 {
            return Err(format!("femto: expert tensor {name} is not 3-D"));
        }
        if t.dims[0] as usize != in_dim || t.dims[1] as usize != out_dim {
            return Err(format!(
                "femto: expert tensor {name} dims {:?} != [{in_dim}, {out_dim}, ?]",
                t.dims
            ));
        }
        if expert >= t.dims[2] as usize {
            return Err(format!("femto: expert {expert} out of range for {name}"));
        }
        let data = self
            .g
            .tensor_bytes(name)
            .ok_or_else(|| format!("femto: cannot read tensor {name}"))?;
        let (be, bb) = t
            .ty
            .block_layout()
            .ok_or_else(|| format!("femto: unsupported quant type {}", t.ty.name()))?;
        let row_bytes = (in_dim as u64 / be * bb) as usize;
        let per_expert = out_dim * row_bytes;
        let off = expert * per_expert;
        if off + per_expert > data.len() {
            return Err(format!("femto: expert {expert} out of data bounds for {name}"));
        }
        matvec_raw(
            t.ty,
            &data[off..off + per_expert],
            in_dim,
            out_dim,
            x,
            self.nthreads,
        )
    }

    fn embed_row(&self, token: u32) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden as usize;
        let name = "token_embd.weight";
        let t = self
            .g
            .tensor(name)
            .ok_or_else(|| format!("femto: missing tensor {name}"))?;
        let data = self
            .g
            .tensor_bytes(name)
            .ok_or_else(|| format!("femto: cannot read tensor {name}"))?;
        let (be, bb) = t
            .ty
            .block_layout()
            .ok_or_else(|| format!("femto: unsupported quant type {}", t.ty.name()))?;
        if hidden as u64 % be != 0 {
            return Err("femto: embedding width not block-divisible".into());
        }
        let row_bytes = (hidden as u64 / be * bb) as usize;
        let off = token as usize * row_bytes;
        if off + row_bytes > data.len() {
            return Err(format!(
                "femto: token {token} out of embedding bounds (vocab padded {})",
                t.dims.get(1).copied().unwrap_or(0)
            ));
        }
        let mut z = vec![0f32; hidden];
        dequantize_row(t.ty, &data[off..off + row_bytes], &mut z)?;
        // stored rows are latent: x = D(H z)
        match self.embed_inv {
            Some(inv) => {
                let mut x = vec![0f32; hidden];
                inv.inverse(&z, &mut x)?;
                Ok(x)
            }
            None => Ok(z),
        }
    }

    fn get_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        f32_vec(self.g, name)
    }

    /// Short convolution for slot `slot` at channel offset `offset`
    /// (`channels` channels); reads weight `blk.<phys>.<kind>.weight` and
    /// updates the slot's conv state.
    fn convolve(
        &self,
        st: &mut FemtoState,
        slot: usize,
        offset: usize,
        channels: usize,
        cur: &[f32],
        weight_name: &str,
        dynamic: &[f32],
        n_heads: usize,
    ) -> Result<Vec<f32>, String> {
        let n_conv = self.ik.n_shortconv as usize;
        let head_dim = self.ik.head_dim as usize;
        if n_conv != 4 {
            return Err(format!(
                "femto: shortconv kernel {n_conv} unsupported (expected 4)"
            ));
        }
        if offset + channels > self.ik.n_sconv_channels as usize {
            return Err("femto: conv channel range out of state bounds".into());
        }
        let weight = f32_vec(self.g, weight_name)?;
        if weight.len() != n_conv * channels {
            return Err(format!(
                "femto: conv weight {weight_name} has {} floats, expected {}",
                weight.len(),
                n_conv * channels
            ));
        }
        if !dynamic.is_empty() && dynamic.len() != n_conv * n_heads {
            return Err(format!(
                "femto: dynamic conv taps {} != {}",
                dynamic.len(),
                n_conv * n_heads
            ));
        }
        let state = &mut st.conv[slot];
        Ok(convolve_core(
            cur, &weight, state, offset, channels, dynamic, n_heads, head_dim, n_conv,
        ))
    }

    /// Loop control MLP: `(1 - forget) * cur + gain * message`, with
    /// `forget = tanh(W_forget * gate)`, `gain = tanh(W_gain * gate)` and
    /// `gate = W_down * [norm(cur); norm(message)]`.
    fn control(
        &self,
        phys: u32,
        ctrl: usize,
        cur: &[f32],
        message: &[f32],
        hidden: usize,
    ) -> Result<Vec<f32>, String> {
        const CTRL_EPS: f32 = 1e-6;
        let c = CTRL_NAMES[ctrl];
        let a = rms_norm(cur, None, CTRL_EPS);
        let b = rms_norm(message, None, CTRL_EPS);
        let mut z = Vec::with_capacity(2 * hidden);
        z.extend_from_slice(&a);
        z.extend_from_slice(&b);
        let down = self.mv(&format!("blk.{phys}.loop_{c}_ctrl_down.weight"), &z)?;
        let gain = self.mv(&format!("blk.{phys}.loop_{c}_ctrl_gain.weight"), &down)?;
        let forget = self.mv(&format!("blk.{phys}.loop_{c}_ctrl_forget.weight"), &down)?;
        let mut out = vec![0f32; hidden];
        for i in 0..hidden {
            out[i] = cur[i] - forget[i].tanh() * cur[i] + gain[i].tanh() * message[i];
        }
        Ok(out)
    }

    /// Self-attention for one query token at `pos` in slot `slot`, with the
    /// current K/V already appended to the slot state. `q` is head-major
    /// `[n_heads*head_dim]` (clipped, tau-scaled); `k`/`v` are head-major
    /// `[n_kv*head_dim]`; `r` is `[n_heads*n_rel]` (clipped, tau-scaled).
    fn attention(
        &self,
        st: &mut FemtoState,
        slot: usize,
        phys: u32,
        q: &[f32],
        k_cur: &[f32],
        v_cur: &[f32],
        r: &[f32],
        sinks: &[f32],
        pos: usize,
    ) -> Result<Vec<f32>, String> {
        let n_heads = self.ik.n_heads[phys as usize] as usize;
        let n_kv = self.ik.n_head_kv[phys as usize] as usize;
        let head_dim = self.ik.head_dim as usize;
        let group = n_heads / n_kv;
        let kv_dim = n_kv * head_dim;
        let is_swa = self.ik.is_swa[phys as usize];
        let n_rel = self.ik.n_relative as usize;
        let extent = self.ik.n_relative_extent as usize;
        let window = self.ik.swa_window as usize;
        let rel_bias = self.get_f32(&format!("blk.{phys}.attn_rel_bias.weight"))?;
        if rel_bias.len() != n_rel * extent {
            return Err(format!(
                "femto: attn_rel_bias has {} floats, expected {}",
                rel_bias.len(),
                n_rel * extent
            ));
        }
        // append the current key/value for this slot
        let kstore = &mut st.k[slot];
        let vstore = &mut st.v[slot];
        if kstore.len() != pos * kv_dim || vstore.len() != pos * kv_dim {
            return Err(format!(
                "femto: slot {slot} KV length mismatch at pos {pos} (k={}, v={})",
                kstore.len(),
                vstore.len()
            ));
        }
        kstore.extend_from_slice(k_cur);
        vstore.extend_from_slice(v_cur);
        let n_keys = pos + 1;
        let first_key = if is_swa && n_keys > window { n_keys - window } else { 0 };
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0f32; n_heads * head_dim];
        let mut logits: Vec<f32> = Vec::with_capacity(n_keys);
        for h in 0..n_heads {
            let kh = h / group;
            let qh = &q[h * head_dim..(h + 1) * head_dim];
            let sink_h = sinks[h];
            logits.clear();
            for kpos in first_key..n_keys {
                let dist = pos - kpos;
                let idx = if dist < extent { dist } else { extent };
                // row `idx` of the padded [n_rel, extent+1] table; row extent is 0
                let mut rel = 0f32;
                if idx < extent {
                    let base = idx * n_rel;
                    for rr in 0..n_rel {
                        rel += rel_bias[base + rr] * r[h * n_rel + rr];
                    }
                }
                let kk = &kstore[kpos * kv_dim + kh * head_dim..kpos * kv_dim + (kh + 1) * head_dim];
                let mut dot = 0f32;
                for d in 0..head_dim {
                    dot += qh[d] * kk[d];
                }
                logits.push(dot * scale + rel - sink_h);
            }
            // softmax over allowed keys plus the extra sink logit 0
            let mut m = 0f32;
            for &l in &logits {
                if l > m {
                    m = l;
                }
            }
            let mut den = (-m).exp(); // exp(0 - m): the sink contributes no value
            let mut exps: Vec<f32> = Vec::with_capacity(logits.len());
            for &l in &logits {
                let e = (l - m).exp();
                den += e;
                exps.push(e);
            }
            let inv_den = 1.0 / den;
            let oh = &mut out[h * head_dim..(h + 1) * head_dim];
            for (j, kpos) in (first_key..n_keys).enumerate() {
                let w = exps[j] * inv_den;
                let vv =
                    &vstore[kpos * kv_dim + kh * head_dim..kpos * kv_dim + (kh + 1) * head_dim];
                for d in 0..head_dim {
                    oh[d] += w * vv[d];
                }
            }
        }
        Ok(out)
    }

    /// MoE FFN: sigmoid routing with `exp_probs_b` bias, top-8, normalized and
    /// scaled by `expert_weights_scale`, PTQ1_0 experts, SiTU activation.
    fn moe(&self, phys: u32, x: &[f32]) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden as usize;
        let n_ff = self.ik.ffn as usize;
        let n_experts = self.ik.n_experts as usize;
        let k_used = self.ik.n_experts_used as usize;
        let beta = self.ik.situ_beta;
        let lb = self.ik.situ_linear_beta;
        let route_scale = self.ik.expert_weights_scale;
        let router = self.mv(&format!("blk.{phys}.ffn_gate_inp.weight"), x)?;
        if router.len() != n_experts {
            return Err(format!(
                "femto: router output {} != n_experts {n_experts}",
                router.len()
            ));
        }
        let bias_name = format!("blk.{phys}.exp_probs_b.bias");
        let bias = if self.g.tensor(&bias_name).is_some() {
            let b = self.get_f32(&bias_name)?;
            if b.len() != n_experts {
                return Err(format!(
                    "femto: {bias_name} has {} entries, expected {n_experts}",
                    b.len()
                ));
            }
            b
        } else {
            vec![0f32; n_experts]
        };
        let (top, weights) = moe_select(&router, &bias, k_used, route_scale);
        let gu_name = format!("blk.{phys}.ffn_gate_up_exps.weight");
        let down_name = format!("blk.{phys}.ffn_down_exps.weight");
        // both expert weights are folded; the gate_up input is shared
        let x_gu = fold_in(self.folds, &gu_name, x);
        let mut out = vec![0f32; hidden];
        for (t, &e) in top.iter().enumerate() {
            let gu = self.mv_expert(&gu_name, e, &x_gu, 2 * n_ff, hidden)?;
            let mut h = vec![0f32; n_ff];
            for j in 0..n_ff {
                h[j] = situ(gu[j], gu[n_ff + j], beta, lb);
            }
            let h_fold = fold_in(self.folds, &down_name, &h);
            let y = self.mv_expert(&down_name, e, &h_fold, hidden, n_ff)?;
            let w = weights[t];
            for i in 0..hidden {
                out[i] += w * y[i];
            }
        }
        Ok(out)
    }

    /// One physical layer visit in cache slot `il`, at logical position `ip`
    /// (selects SWA/full, block boundary). `messages` is present only for loop
    /// passes >= 1 (four `[hidden]` outputs of the cross-pass `msg_query` mix).
    fn layer(
        &self,
        st: &mut FemtoState,
        il: u32,
        ip: u32,
        x: Vec<f32>,
        blocks: &mut Vec<Vec<f32>>,
        messages: Option<&[Vec<f32>]>,
    ) -> Result<Vec<f32>, String> {
        let phys = self.ik.layer_phys(il);
        let is_swa = self.ik.is_swa[phys as usize];
        let hidden = self.cfg.hidden as usize;
        let n_heads = self.ik.n_heads[phys as usize] as usize;
        let n_kv = self.ik.n_head_kv[phys as usize] as usize;
        let head_dim = self.ik.head_dim as usize;
        let kv_dim = n_kv * head_dim;
        let n_rel = self.ik.n_relative as usize;
        let eps = self.cfg.rms_eps;
        let slot = il as usize;
        let pos = st.pos;
        let t0 = if self.trace { Some(Instant::now()) } else { None };

        let inp_sa = x.clone();
        let mut inputs: Vec<Vec<f32>> = vec![x.clone(), x.clone(), x.clone()];
        // 1. attention input depth mix (layers after 0 have attn_res_query)
        if phys > 0 {
            let qw = self.get_f32(&format!("blk.{phys}.attn_res_query.weight"))?;
            let nq = if is_swa { 1 } else { 3 };
            if qw.len() != hidden * nq {
                return Err(format!(
                    "femto: attn_res_query for layer {phys} has {} floats, expected {}",
                    qw.len(),
                    hidden * nq
                ));
            }
            let queries: Vec<Vec<f32>> = (0..nq)
                .map(|j| qw[j * hidden..(j + 1) * hidden].to_vec())
                .collect();
            let mixed = mix(blocks, &x, &queries, hidden);
            inputs[0] = mixed[0].clone();
            if is_swa {
                inputs[1] = mixed[0].clone();
                inputs[2] = mixed[0].clone();
            } else {
                inputs[1] = mixed[1].clone();
                inputs[2] = mixed[2].clone();
            }
        }
        // 2. loop control on the three attention inputs
        if let Some(msgs) = messages {
            for j in 0..3 {
                inputs[j] = self.control(phys, j, &inputs[j], &msgs[j], hidden)?;
            }
        }
        // 3. input norms
        let in0;
        let in1;
        let in2;
        if is_swa {
            let w = self.get_f32(&format!("blk.{phys}.attn_norm.weight"))?;
            in0 = rms_norm(&inputs[0], Some(&w), eps);
            if messages.is_some() {
                in1 = rms_norm(&inputs[1], Some(&w), eps);
                in2 = rms_norm(&inputs[2], Some(&w), eps);
            } else {
                in1 = in0.clone();
                in2 = in0.clone();
            }
        } else {
            let wq = self.get_f32(&format!("blk.{phys}.attn_q_inp_norm.weight"))?;
            let wk = self.get_f32(&format!("blk.{phys}.attn_k_inp_norm.weight"))?;
            let wv = self.get_f32(&format!("blk.{phys}.attn_v_inp_norm.weight"))?;
            in0 = rms_norm(&inputs[0], Some(&wq), eps);
            in1 = rms_norm(&inputs[1], Some(&wk), eps);
            in2 = rms_norm(&inputs[2], Some(&wv), eps);
        }
        // 4. Q, K, V, R projections (all folded)
        let wq_name = format!("blk.{phys}.attn_q.weight");
        let wk_name = format!("blk.{phys}.attn_k.weight");
        let wv_name = format!("blk.{phys}.attn_v.weight");
        let wr_name = format!("blk.{phys}.attn_rel.weight");
        let wg_name = format!("blk.{phys}.attn_gate.weight");
        let wo_name = format!("blk.{phys}.attn_output.weight");
        let mut q = self.mv(&wq_name, &fold_in(self.folds, &wq_name, &in0))?;
        let k_pre = self.mv(&wk_name, &fold_in(self.folds, &wk_name, &in1))?;
        let v_pre = self.mv(&wv_name, &fold_in(self.folds, &wv_name, &in2))?;
        let mut r = self.mv(&wr_name, &fold_in(self.folds, &wr_name, &in0))?;
        // 5. K/V cause convolutions (dynamic taps on full layers, projected from
        // the normalized layer inputs, not from K/V)
        let k_dyn = if is_swa {
            Vec::new()
        } else {
            self.mv(&format!("blk.{phys}.attn_k_conv_proj.weight"), &in1)?
        };
        let k_cur = self.convolve(
            st,
            slot,
            0,
            kv_dim,
            &k_pre,
            &format!("blk.{phys}.attn_k_conv.weight"),
            &k_dyn,
            n_kv,
        )?;
        let v_dyn = if is_swa {
            Vec::new()
        } else {
            self.mv(&format!("blk.{phys}.attn_v_conv_proj.weight"), &in2)?
        };
        let v_cur = self.convolve(
            st,
            slot,
            kv_dim,
            kv_dim,
            &v_pre,
            &format!("blk.{phys}.attn_v_conv.weight"),
            &v_dyn,
            n_kv,
        )?;
        // 6. clips / normalizations
        let q_clip = self.get_f32(&format!("blk.{phys}.attn_q_clip.weight"))?;
        clip_heads(&mut q, Some(&q_clip), n_heads, head_dim, self.ik.f_qk_clip);
        let mut k = k_cur;
        clip_heads(&mut k, None, n_kv, head_dim, self.ik.f_qk_clip);
        let mut v = v_cur;
        for h in 0..n_kv {
            rms_norm_inplace(&mut v[h * head_dim..(h + 1) * head_dim], eps);
        }
        let rel_clip = self.get_f32(&format!("blk.{phys}.attn_rel_clip.weight"))?;
        clip_heads(
            &mut r,
            Some(&rel_clip),
            n_heads,
            n_rel,
            self.ik.f_relative_clip,
        );
        // 7. full layers: log-scaled tau on Q and R
        if !is_swa {
            let floor = self.ik.n_log_scale_floor as f32;
            let tau = 1.0 + self.ik.f_log_scale_alpha * (((pos + 1) as f32 / floor).max(1.0)).ln();
            if tau != 1.0 {
                for v in q.iter_mut() {
                    *v *= tau;
                }
                for v in r.iter_mut() {
                    *v *= tau;
                }
            }
        }
        // 8. attention sinks
        let sinks = self.mv(&format!("blk.{phys}.attn_sink_proj.weight"), &in0)?;
        // 9-10. attention
        let attn = self.attention(st, slot, phys, &q, &k, &v, &r, &sinks, pos)?;
        // 11. output gate
        let gate_w = self.mv(&wg_name, &fold_in(self.folds, &wg_name, &in0))?;
        let gated: Vec<f32> = attn
            .iter()
            .zip(gate_w.iter())
            .map(|(&a, &g)| a * sigmoid(g))
            .collect();
        // 12. output projection + post-conv
        let a_proj = self.mv(&wo_name, &fold_in(self.folds, &wo_name, &gated))?;
        let attn_out = self.convolve(
            st,
            slot,
            2 * kv_dim,
            hidden,
            &a_proj,
            &format!("blk.{phys}.attn_post_conv.weight"),
            &[],
            n_kv,
        )?;
        // 13. residual / block bank
        let block_size = self.ik.attn_res_block_size;
        let cur = if ip % block_size == 0 {
            blocks.push(inp_sa);
            attn_out
        } else {
            inp_sa.iter().zip(attn_out.iter()).map(|(a, b)| a + b).collect()
        };
        // 14-15. FFN input depth mix, optional loop control, ffn norm
        let ffn_inp = cur.clone();
        let fq = self.get_f32(&format!("blk.{phys}.ffn_res_query.weight"))?;
        let mut ffn_cur = mix(blocks, &cur, &[fq], hidden).pop().unwrap();
        if let Some(msgs) = messages {
            ffn_cur = self.control(phys, 3, &ffn_cur, &msgs[3], hidden)?;
        }
        let ffn_norm_w = self.get_f32(&format!("blk.{phys}.ffn_norm.weight"))?;
        let ffn_normed = rms_norm(&ffn_cur, Some(&ffn_norm_w), eps);
        // 16. MoE
        let moe_out = self.moe(phys, &ffn_normed)?;
        // 17. FFN post-conv
        let ffn_post = self.convolve(
            st,
            slot,
            2 * kv_dim + hidden,
            hidden,
            &moe_out,
            &format!("blk.{phys}.ffn_post_conv.weight"),
            &[],
            n_kv,
        )?;
        // 18. residual
        let out: Vec<f32> = ffn_inp.iter().zip(ffn_post.iter()).map(|(a, b)| a + b).collect();
        if let Some(t) = t0 {
            eprintln!(
                "[femto] slot {slot} ip {ip} (phys {phys}, {}) {:.1} ms",
                if is_swa { "swa" } else { "full" },
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(out)
    }

    fn forward(
        &self,
        st: &mut FemtoState,
        token: u32,
        image_emb: Option<&[f32]>,
    ) -> Result<Vec<f32>, String> {
        let hidden = self.cfg.hidden as usize;
        let eps = self.cfg.rms_eps;
        let n_phys = self.ik.n_phys_layers as usize;
        let start = self.ik.loop_start as usize;
        let end = self.ik.loop_end as usize;
        let passes = self.ik.loop_count.max(1) as usize;
        let t_all = if self.trace { Some(Instant::now()) } else { None };

        // embedding: latent row lookup + inverse Hadamard + token_embd_norm
        // Media rows are pre-projected and bypass `token_embd_norm` (text-only).
        let mut cur = if let Some(row) = image_emb {
            if row.len() != hidden {
                return Err(format!(
                    "femto: image embedding row has {} floats, expected {hidden}",
                    row.len()
                ));
            }
            row.to_vec()
        } else {
            let emb = self.embed_row(token)?;
            let tok_norm = self.get_f32("token_embd_norm.weight")?;
            rms_norm(&emb, Some(&tok_norm), eps)
        };

        let mut blocks: Vec<Vec<f32>> = Vec::new();
        // prelude layers 0..start (all physical when non-looped: start = end = 0)
        for il in 0..start.min(n_phys) {
            cur = self.layer(st, il as u32, il as u32, cur, &mut blocks, None)?;
        }
        let prelude = cur.clone();
        let prelude_blocks = blocks.clone();
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();
        if end > start && passes > 0 {
            for pass in 0..passes {
                if pass > 0 {
                    // previous pass's blocks after the first core block, and its output
                    bank = blocks[prelude_blocks.len() + 1..].to_vec();
                    bank_out = cur.clone();
                    cur = prelude.clone();
                    blocks = prelude_blocks.clone();
                }
                for ip in start..end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        n_phys + (pass - 1) * (end - start) + (ip - start)
                    };
                    if pass == 0 {
                        cur = self.layer(st, slot as u32, ip as u32, cur, &mut blocks, None)?;
                    } else {
                        // cross-pass message: mix(bank, bank_out, loop_msg_query)
                        let mq = self.get_f32(&format!("blk.{ip}.loop_msg_query.weight"))?;
                        if mq.len() != hidden * 4 {
                            return Err(format!(
                                "femto: loop_msg_query for layer {ip} has {} floats, expected {}",
                                mq.len(),
                                hidden * 4
                            ));
                        }
                        let queries: Vec<Vec<f32>> = (0..4)
                            .map(|c| mq[c * hidden..(c + 1) * hidden].to_vec())
                            .collect();
                        let msgs = mix(&bank, &bank_out, &queries, hidden);
                        cur = self.layer(st, slot as u32, ip as u32, cur, &mut blocks, Some(&msgs))?;
                    }
                }
            }
        }
        // postlude (for non-loop start=end=0 this runs all layers)
        for il in end.max(start)..n_phys {
            cur = self.layer(st, il as u32, il as u32, cur, &mut blocks, None)?;
        }
        // output: depth mix, output_norm, folded head, softcap, unpadded slice
        let oq = self.get_f32("output_res_query.weight")?;
        let mut out = mix(&blocks, &cur, &[oq], hidden).pop().unwrap();
        let onorm = self.get_f32("output_norm.weight")?;
        out = rms_norm(&out, Some(&onorm), eps);
        let xout = fold_in(self.folds, "output.weight", &out);
        let mut logits = self.mv_rows("output.weight", &xout, self.ik.vocab_unpadded as usize)?;
        let cap = self.ik.final_logit_softcap;
        if cap != 0.0 {
            for v in logits.iter_mut() {
                *v = cap * (*v / cap).tanh();
            }
        }
        st.pos += 1;
        if let Some(t) = t_all {
            eprintln!(
                "[femto] token {token} pos {} forward {:.1} ms",
                st.pos - 1,
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        Ok(logits)
    }
}

// ------------------------------------------------------------------ open / validation

fn check_tensor(g: &Gguf, name: &str, dims: &[u64]) -> Result<(), String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("femto: missing tensor {name}"))?;
    if t.dims != dims {
        return Err(format!(
            "femto: tensor {name} dims {:?}, expected {dims:?}",
            t.dims
        ));
    }
    if t.ty.block_layout().is_none() {
        return Err(format!(
            "femto: tensor {name} has unsupported quant type {}",
            t.ty.name()
        ));
    }
    Ok(())
}

impl FemtoCpu {
    /// Build the CPU reference for an `inkling2_loop` / `inkling2` GGUF.
    /// With `INF_FEMTO_GPU=1` (or CLI `--femto-gpu`) the GPU forward is opened
    /// instead; any GPU init/allocation failure logs and falls back to the CPU
    /// reference. Unset env stays CPU here (`open_default_gpu` is the
    /// CLI/serve default-GPU entry point; oracle tests call `open`).
    pub fn open(g: Gguf, ctx: usize) -> Result<Self, String> {
        Self::open_impl(g, ctx, false)
    }

    /// Round-133 CLI/serve entry: the GPU forward is the default unless
    /// `INF_FEMTO_GPU=0/off/false/no` (or empty) is set; any GPU init/allocation
    /// failure logs and falls back to the CPU reference.
    pub fn open_default_gpu(g: Gguf, ctx: usize) -> Result<Self, String> {
        Self::open_impl(g, ctx, true)
    }

    /// Whether the GPU forward backend is active (CLI/serve default since r133).
    pub fn gpu_enabled(&self) -> bool {
        self.gpu.is_some()
    }

    fn open_impl(g: Gguf, ctx: usize, default_gpu: bool) -> Result<Self, String> {
        let want_gpu = match std::env::var("INF_FEMTO_GPU") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "" | "0" | "off" | "false" | "no"
            ),
            Err(_) => default_gpu,
        };
        if want_gpu {
            let path = g.path.clone();
            match Gguf::open(&path).and_then(|g2| FemtoGpuForward::open(g2, ctx)) {
                Ok(fwd) => {
                    let cfg = ModelConfig::from_gguf(&g)?;
                    let ik = cfg
                        .inkling2
                        .clone()
                        .ok_or("FemtoCpu: not an inkling2 model")?;
                    let cap = fwd.ctx_cap() as usize;
                    let trace = std::env::var("INF_FEMTO_TRACE")
                        .map(|v| v != "0")
                        .unwrap_or(false);
                    let state = FemtoState::new(&ik);
                    eprintln!(
                        "[femto] GPU forward backend (round 131): ctx {} (requested {}), {} expert-cache slots; snapshots disabled (replay)",
                        cap,
                        ctx,
                        fwd.expert_cache_slots()
                    );
                    return Ok(Self {
                        cfg,
                        ik,
                        g,
                        ctx: cap,
                        nthreads: 0,
                        folds: HashMap::new(),
                        embed_inv: None,
                        state,
                        last_logits: Vec::new(),
                        trace,
                        gpu: Some(fwd),
                        image_ranges: Vec::new(),
                    });
                }
                Err(e) => {
                    eprintln!(
                        "[femto] GPU backend unavailable ({e}); falling back to CPU reference"
                    );
                }
            }
        }
        Self::open_cpu(g, ctx)
    }

    fn open_cpu(g: Gguf, ctx: usize) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(&g)?;
        let ik = cfg
            .inkling2
            .clone()
            .ok_or("FemtoCpu: not an inkling2 model")?;
        let n_phys = ik.n_phys_layers as usize;
        let hidden = cfg.hidden as u64;
        let head_dim = ik.head_dim as u64;
        let ff = ik.ffn as u64;
        let n_conv = ik.n_shortconv as u64;
        let n_rel = ik.n_relative as u64;
        let extent = ik.n_relative_extent as u64;
        let n_exp = ik.n_experts as u64;
        let vocab_padded = ik.vocab_padded as u64;

        // non-layer tensors
        check_tensor(&g, "token_embd.weight", &[hidden, vocab_padded])?;
        check_tensor(&g, "token_embd_norm.weight", &[hidden])?;
        check_tensor(&g, "output.weight", &[hidden, vocab_padded])?;
        check_tensor(&g, "output_norm.weight", &[hidden])?;
        check_tensor(&g, "output_res_query.weight", &[hidden])?;
        for name in [
            "token_embd_norm.weight",
            "output_norm.weight",
            "output_res_query.weight",
        ] {
            if g.tensor(name).map(|t| t.ty) != Some(GgmlType::F32) {
                return Err(format!("femto: {name} must be F32"));
            }
        }

        let nheads = ik.n_heads[0] as u64;
        let nkv = ik.n_head_kv[0] as u64;
        let mut expected_folds: Vec<(String, u32)> = Vec::new();
        for i in 0..n_phys {
            let p = i as u32;
            let h = ik.n_heads[i] as u64;
            let kvh = ik.n_head_kv[i] as u64;
            let kv = kvh * head_dim;
            let qdim = h * head_dim;
            let pre = format!("blk.{i}.");
            let swa = ik.is_swa[i];
            let t = |n: &str| format!("{pre}{n}");
            check_tensor(&g, &t("attn_q.weight"), &[hidden, qdim])?;
            check_tensor(&g, &t("attn_k.weight"), &[hidden, kv])?;
            check_tensor(&g, &t("attn_v.weight"), &[hidden, kv])?;
            check_tensor(&g, &t("attn_output.weight"), &[qdim, hidden])?;
            check_tensor(&g, &t("attn_gate.weight"), &[hidden, qdim])?;
            check_tensor(&g, &t("attn_rel.weight"), &[hidden, n_rel * h])?;
            check_tensor(&g, &t("attn_rel_bias.weight"), &[n_rel, extent])?;
            check_tensor(&g, &t("attn_rel_clip.weight"), &[n_rel, h])?;
            check_tensor(&g, &t("attn_q_clip.weight"), &[head_dim, h])?;
            check_tensor(&g, &t("attn_sink_proj.weight"), &[hidden, h])?;
            check_tensor(&g, &t("attn_k_conv.weight"), &[n_conv, kv])?;
            check_tensor(&g, &t("attn_v_conv.weight"), &[n_conv, kv])?;
            check_tensor(&g, &t("attn_post_conv.weight"), &[n_conv, hidden])?;
            check_tensor(&g, &t("ffn_post_conv.weight"), &[n_conv, hidden])?;
            check_tensor(&g, &t("ffn_norm.weight"), &[hidden])?;
            check_tensor(&g, &t("ffn_gate_inp.weight"), &[hidden, n_exp])?;
            check_tensor(&g, &t("ffn_gate_up_exps.weight"), &[hidden, 2 * ff, n_exp])?;
            check_tensor(&g, &t("ffn_down_exps.weight"), &[ff, hidden, n_exp])?;
            check_tensor(&g, &t("ffn_res_query.weight"), &[hidden])?;
            check_tensor(&g, &t("exp_probs_b.bias"), &[n_exp])?;
            for name in [
                "attn_rel_bias.weight",
                "attn_rel_clip.weight",
                "attn_q_clip.weight",
                "attn_k_conv.weight",
                "attn_v_conv.weight",
                "attn_post_conv.weight",
                "ffn_post_conv.weight",
                "ffn_norm.weight",
                "ffn_gate_inp.weight",
                "ffn_res_query.weight",
                "exp_probs_b.bias",
            ] {
                if g.tensor(&t(name)).map(|x| x.ty) != Some(GgmlType::F32) {
                    return Err(format!("femto: {} must be F32", t(name)));
                }
            }
            if g.tensor(&t("attn_sink_proj.weight")).map(|x| x.ty) != Some(GgmlType::BF16) {
                return Err(format!("femto: {} must be BF16", t("attn_sink_proj.weight")));
            }
            if p > 0 {
                let nq = if swa { 1u64 } else { 3 };
                // GGUF drops trailing size-1 dims: SWA layers store [hidden],
                // full layers [hidden, 3].
                if nq == 1 {
                    check_tensor(&g, &t("attn_res_query.weight"), &[hidden])?;
                } else {
                    check_tensor(&g, &t("attn_res_query.weight"), &[hidden, nq])?;
                }
                if g.tensor(&t("attn_res_query.weight")).map(|x| x.ty) != Some(GgmlType::F32) {
                    return Err(format!("femto: {} must be F32", t("attn_res_query.weight")));
                }
            }
            if swa {
                check_tensor(&g, &t("attn_norm.weight"), &[hidden])?;
                if g.tensor(&t("attn_norm.weight")).map(|x| x.ty) != Some(GgmlType::F32) {
                    return Err(format!("femto: {} must be F32", t("attn_norm.weight")));
                }
            } else {
                for name in ["attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"] {
                    check_tensor(&g, &t(name), &[hidden])?;
                    if g.tensor(&t(name)).map(|x| x.ty) != Some(GgmlType::F32) {
                        return Err(format!("femto: {} must be F32", t(name)));
                    }
                }
                for name in ["attn_k_conv_proj.weight", "attn_v_conv_proj.weight"] {
                    check_tensor(&g, &t(name), &[hidden, n_conv * kvh])?;
                    if g.tensor(&t(name)).map(|x| x.ty) != Some(GgmlType::BF16) {
                        return Err(format!("femto: {} must be BF16", t(name)));
                    }
                }
            }
            // loop tensors (core layers only)
            if p >= ik.loop_start && p < ik.loop_end {
                let rank = ik.loop_gate_rank as u64;
                check_tensor(&g, &t("loop_msg_query.weight"), &[hidden, 4])?;
                for c in CTRL_NAMES {
                    check_tensor(&g, &t(&format!("loop_{c}_ctrl_down.weight")), &[2 * hidden, rank])?;
                    check_tensor(&g, &t(&format!("loop_{c}_ctrl_gain.weight")), &[rank, hidden])?;
                    check_tensor(&g, &t(&format!("loop_{c}_ctrl_forget.weight")), &[rank, hidden])?;
                    for kind in ["down", "gain", "forget"] {
                        let n = t(&format!("loop_{c}_ctrl_{kind}.weight"));
                        if g.tensor(&n).map(|x| x.ty) != Some(GgmlType::F32) {
                            return Err(format!("femto: {n} must be F32"));
                        }
                    }
                }
                if g.tensor(&t("loop_msg_query.weight")).map(|x| x.ty) != Some(GgmlType::F32) {
                    return Err(format!("femto: {} must be F32", t("loop_msg_query.weight")));
                }
            }
            for kind in [
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "attn_gate",
                "attn_rel",
            ] {
                expected_folds.push((format!("{pre}{kind}.weight"), 0));
            }
            expected_folds.push((format!("{pre}ffn_gate_up_exps.weight"), 0));
            expected_folds.push((format!("{pre}ffn_down_exps.weight"), 0));
        }
        expected_folds.push(("output.weight".to_string(), 0));

        // prism folding: validate the folded weight set and build transforms
        let mut folds: HashMap<String, HadamardFold> = HashMap::new();
        let mut embed_inv: Option<HadamardFold> = None;
        match cfg.prism.as_ref() {
            Some(prism) => {
                let mut expected_names: Vec<&str> =
                    expected_folds.iter().map(|(n, _)| n.as_str()).collect();
                expected_names.sort_unstable();
                let mut got: Vec<&str> = prism.weight_blocks.keys().map(|s| s.as_str()).collect();
                got.sort_unstable();
                if got != expected_names {
                    let missing: Vec<&str> = expected_names
                        .iter()
                        .filter(|n| !got.contains(n))
                        .copied()
                        .collect();
                    let extra: Vec<&str> = got
                        .iter()
                        .filter(|n| !expected_names.contains(n))
                        .copied()
                        .collect();
                    return Err(format!(
                        "femto: prism.hadamard weight set mismatch (missing: {missing:?}; unexpected: {extra:?})"
                    ));
                }
                let mut widths: Vec<(&str, u32)> = Vec::with_capacity(expected_folds.len());
                for (name, _) in &expected_folds {
                    let t = g
                        .tensor(name)
                        .ok_or_else(|| format!("femto: missing tensor {name}"))?;
                    let width = t.dims[0] as u32;
                    widths.push((name.as_str(), width));
                    let f = HadamardFold::for_weight(prism, name, width)?
                        .ok_or_else(|| format!("femto: prism weight {name} missing"))?;
                    folds.insert(name.clone(), f);
                }
                if let Some(t) = g.tensor("token_embd.weight") {
                    let width = t.dims[0] as u32;
                    if let Some(inv) = HadamardFold::for_inverse(prism, "token_embd.weight", width)? {
                        widths.push(("token_embd.weight", width));
                        embed_inv = Some(inv);
                    }
                }
                validate_prism_weights(prism, &widths)?;
                // sanity: explicit sign width for every folded weight's input
                if prism.sign_mode == "explicit" {
                    for (name, width) in &widths {
                        let w = *width;
                        if prism.signs_for_width(w).is_none() {
                            return Err(format!(
                                "femto: prism.hadamard has no sign vector for width {w} ({name})"
                            ));
                        }
                    }
                }
            }
            None => {
                // Only a non-folded inkling2 model may omit prism.hadamard.
                if cfg.arch == "inkling2_loop" {
                    return Err(
                        "femto: inkling2_loop model has no prism.hadamard metadata; refusing to run unfolded"
                            .into(),
                    );
                }
            }
        }

        let nthreads = std::env::var("INF_FEMTO_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
            })
            .min(16);
        let ctx = ctx.max(1);
        let trace = std::env::var("INF_FEMTO_TRACE").map(|v| v != "0").unwrap_or(false);
        let n_slots = ik.n_slots as usize;
        let state = FemtoState::new(&ik);
        if state.k.len() != n_slots {
            return Err("femto: internal slot count mismatch".into());
        }
        let _ = (nheads, nkv);
        Ok(Self {
            cfg,
            ik,
            g,
            ctx,
            nthreads,
            folds,
            embed_inv,
            state,
            last_logits: Vec::new(),
            trace,
            gpu: None,
            image_ranges: Vec::new(),
        })
    }

    /// Run one token at the current position; returns unpadded logits.
    fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if self.state.pos >= self.ctx {
            return Err(format!(
                "femto CPU: context length {} exceeded at position {}",
                self.ctx, self.state.pos
            ));
        }
        let image_emb = self.image_row(self.state.pos).map(|r| r.to_vec());
        // Disjoint field borrows: immutable weights/config + mutable state.
        let ctx = Ctx {
            g: &self.g,
            cfg: &self.cfg,
            ik: &self.ik,
            folds: &self.folds,
            embed_inv: self.embed_inv.as_ref(),
            nthreads: self.nthreads,
            trace: self.trace,
        };
        ctx.forward(&mut self.state, token, image_emb.as_deref())
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_image_embeddings(self.image_ranges.clone());
            gpu.prefill(ids)?;
            self.last_logits = gpu.logits();
            return Ok(());
        }
        for &t in ids {
            let logits = self.step(t)?;
            self.last_logits = logits;
        }
        Ok(())
    }

    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.set_image_embeddings(self.image_ranges.clone());
            gpu.decode_token(token)?;
            self.last_logits = gpu.logits();
            return Ok(());
        }
        let logits = self.step(token)?;
        self.last_logits = logits;
        Ok(())
    }

    /// Install pre-projected image embeddings at absolute text positions
    /// (empty vec clears). Each tuple is `(start_pos, rows)` with
    /// `rows.len() = n_rows * hidden` f32, injected after `token_embd_norm`.
    pub fn set_image_embeddings(&mut self, ranges: Vec<(usize, Vec<f32>)>) {
        self.image_ranges = ranges;
    }

    fn image_row(&self, pos: usize) -> Option<&[f32]> {
        let hidden = self.cfg.hidden as usize;
        for (start, data) in &self.image_ranges {
            if pos >= *start {
                let off = (pos - *start).saturating_mul(hidden);
                if off + hidden <= data.len() {
                    return Some(&data[off..off + hidden]);
                }
            }
        }
        None
    }

    pub fn logits(&self) -> Vec<f32> {
        if let Some(gpu) = &self.gpu {
            return gpu.logits();
        }
        self.last_logits.clone()
    }

    pub fn pos(&self) -> u32 {
        if let Some(gpu) = &self.gpu {
            return gpu.pos();
        }
        self.state.pos as u32
    }

    pub fn max_ctx(&self) -> u32 {
        if let Some(gpu) = &self.gpu {
            return gpu.ctx_cap();
        }
        self.ctx as u32
    }

    /// Worker threads used for the large (dense / expert / head) matvecs.
    pub fn nthreads(&self) -> usize {
        self.nthreads
    }

    pub fn reset(&mut self) {
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.reset();
            self.last_logits.clear();
            return;
        }
        self.state.reset();
        self.last_logits.clear();
    }

    /// Only full reset is exact for the recurrent conv state; snapshots are the
    /// supported way to resume at an arbitrary prefix.
    pub fn set_pos(&mut self, pos: u32) {
        if let Some(gpu) = self.gpu.as_mut() {
            if pos == 0 || pos != gpu.pos() {
                gpu.reset();
            }
            self.last_logits.clear();
            return;
        }
        if pos == 0 {
            self.reset();
        } else if pos as usize != self.state.pos {
            eprintln!(
                "[femto] set_pos({pos}) ignored (state at {}); full reset instead",
                self.state.pos
            );
            self.reset();
        }
    }

    /// Full-state snapshots (KV + conv + position) for prompt-prefix reuse.
    /// Capped at `SNAP_MAX_POS` tokens; longer positions return an error so
    /// the session replays from scratch instead.
    pub fn supports_state_snapshot(&self) -> bool {
        self.gpu.is_none()
    }

    fn write_vec(out: &mut Vec<u8>, v: &[f32]) {
        out.extend_from_slice(&(v.len() as u32).to_le_bytes());
        for f in v {
            out.extend_from_slice(&f.to_le_bytes());
        }
    }

    fn read_vec(data: &[u8], off: &mut usize) -> Result<Vec<f32>, String> {
        if *off + 4 > data.len() {
            return Err("femto snapshot: truncated length".into());
        }
        let n = u32::from_le_bytes(data[*off..*off + 4].try_into().unwrap()) as usize;
        *off += 4;
        if *off + n * 4 > data.len() {
            return Err("femto snapshot: truncated vector".into());
        }
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            v.push(f32::from_le_bytes(
                data[*off + i * 4..*off + i * 4 + 4].try_into().unwrap(),
            ));
        }
        *off += n * 4;
        Ok(v)
    }

    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        if self.gpu.is_some() {
            return Err(
                "femto snapshot: GPU backend does not support state snapshots (use INF_FEMTO_GPU=0 for the CPU reference)"
                    .into(),
            );
        }
        let pos = self.state.pos;
        if pos > SNAP_MAX_POS {
            return Err(format!(
                "femto snapshot: position {pos} exceeds cap {SNAP_MAX_POS} (replay instead)"
            ));
        }
        let nslots = self.ik.n_slots as usize;
        let mut out = Vec::new();
        out.extend_from_slice(SNAP_MAGIC);
        out.extend_from_slice(&(pos as u32).to_le_bytes());
        out.extend_from_slice(&(nslots as u32).to_le_bytes());
        out.extend_from_slice(&self.ik.n_sconv_channels.to_le_bytes());
        for s in 0..nslots {
            Self::write_vec(&mut out, &self.state.k[s]);
            Self::write_vec(&mut out, &self.state.v[s]);
        }
        for s in 0..nslots {
            Self::write_vec(&mut out, &self.state.conv[s]);
        }
        Ok(out)
    }

    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), String> {
        if self.gpu.is_some() {
            return Err(
                "femto snapshot: GPU backend does not support state snapshots (use INF_FEMTO_GPU=0 for the CPU reference)"
                    .into(),
            );
        }
        if data.len() < 8 + 12 || &data[..8] != SNAP_MAGIC {
            return Err("femto snapshot: bad magic".into());
        }
        let mut off = 8usize;
        let pos = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let nslots = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        let nch = u32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
        off += 4;
        if nslots != self.ik.n_slots as usize || nch != self.ik.n_sconv_channels as usize {
            return Err(format!(
                "femto snapshot: slot/channel mismatch ({nslots}/{nch} vs {}/{})",
                self.ik.n_slots, self.ik.n_sconv_channels
            ));
        }
        if pos > self.ctx {
            return Err(format!(
                "femto snapshot: position {pos} exceeds context {}",
                self.ctx
            ));
        }
        let mut k = Vec::with_capacity(nslots);
        let mut v = Vec::with_capacity(nslots);
        for s in 0..nslots {
            let phys = self.ik.layer_phys(s as u32) as usize;
            let kv_dim = self.ik.kv_dim_phys(phys as u32) as usize;
            let ks = Self::read_vec(data, &mut off)?;
            let vs = Self::read_vec(data, &mut off)?;
            if ks.len() != pos * kv_dim || vs.len() != pos * kv_dim {
                return Err(format!(
                    "femto snapshot: slot {s} KV len {}/{} != {}",
                    ks.len(),
                    vs.len(),
                    pos * kv_dim
                ));
            }
            k.push(ks);
            v.push(vs);
        }
        let mut conv = Vec::with_capacity(nslots);
        for _ in 0..nslots {
            let c = Self::read_vec(data, &mut off)?;
            if c.len() != nch * 3 {
                return Err(format!(
                    "femto snapshot: conv len {} != {}",
                    c.len(),
                    nch * 3
                ));
            }
            conv.push(c);
        }
        if off != data.len() {
            return Err("femto snapshot: trailing bytes".into());
        }
        self.state = FemtoState { pos, k, v, conv };
        self.last_logits.clear();
        Ok(())
    }

    /// Prefill while capturing snapshots at the given suffix token counts
    /// (absolute positions returned).
    pub fn prefill_with_snapshots(
        &mut self,
        ids: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        if self.gpu.is_some() {
            // GPU backend: no snapshots; the session replays prefixes instead.
            self.prefill(ids)?;
            let _ = snap_after;
            return Ok(Vec::new());
        }
        let base = self.state.pos;
        let mut out = Vec::new();
        let mut si = 0usize;
        for (i, &t) in ids.iter().enumerate() {
            self.decode_token(t)?;
            let done = i + 1;
            while si < snap_after.len() && snap_after[si] == done {
                // Points beyond the snapshot cap are skipped (the session
                // falls back to replay for long prompts), not fatal.
                if let Ok(data) = self.snapshot_state() {
                    out.push(((base + done) as u32, data));
                }
                si += 1;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_heads_scales_then_l2_clamps() {
        // scale 2 on channel 0: vector [3,4] * 2 -> [6,8], norm 10 > 5 -> [3,4]
        let mut x = vec![3.0f32, 4.0];
        clip_heads(&mut x, Some(&[2.0, 2.0]), 1, 2, 5.0);
        assert!((x[0] - 3.0).abs() < 1e-5 && (x[1] - 4.0).abs() < 1e-5, "{x:?}");
        // norm below the clip threshold: only the scale applies
        let mut y = vec![0.3f32, 0.4];
        clip_heads(&mut y, Some(&[2.0, 2.0]), 1, 2, 5.0);
        assert!((y[0] - 0.6).abs() < 1e-6 && (y[1] - 0.8).abs() < 1e-6, "{y:?}");
        // no scale: vector of norm 10 clamped to 5
        let mut z = vec![6.0f32, 8.0];
        clip_heads(&mut z, None, 1, 2, 5.0);
        assert!((z[0] - 3.0).abs() < 1e-5 && (z[1] - 4.0).abs() < 1e-5, "{z:?}");
        // per-head, not across heads
        let mut w = vec![6.0f32, 8.0, 0.0, 0.0];
        clip_heads(&mut w, None, 2, 2, 5.0);
        assert!((w[0] - 3.0).abs() < 1e-5 && w[2] == 0.0);
    }

    #[test]
    fn depth_mix_softmax_over_states() {
        let hidden = 4usize;
        let blocks = vec![vec![1.0f32, 0.0, 0.0, 0.0]];
        let cur = vec![0.0f32, 1.0, 0.0, 0.0];
        let q = vec![1.0f32, 0.0, 0.0, 0.0];
        // rms_norm over 4 dims: [1,0,0,0] -> [2,0,0,0] (mean sq 1/4 -> scale 2);
        // states = [2e0, 2e1]; scores = dot(state, [1,0,0,0])/sqrt(4) = [1, 0].
        let p0 = 1.0 / (1.0 + (-1.0f32).exp());
        let p1 = 1.0 - p0;
        let out = mix(&blocks, &cur, &[q], hidden);
        assert_eq!(out.len(), 1);
        assert!((out[0][0] - 2.0 * p0).abs() < 1e-5, "{:?}", out[0]);
        assert!((out[0][1] - 2.0 * p1).abs() < 1e-5, "{:?}", out[0]);
        // no blocks: one state, softmax weight 1 -> the normalized cur
        let out1 = mix(&[], &vec![3.0f32, 4.0, 0.0, 0.0], &[vec![0.0; 4]], hidden);
        // rms of [3,4,0,0]: mean sq 25/4 -> scale 2/5 -> [1.2, 1.6, 0, 0]
        assert!((out1[0][0] - 1.2).abs() < 1e-6 && (out1[0][1] - 1.6).abs() < 1e-6, "{:?}", out1[0]);
        // multiple queries give distinct outputs
        let out2 = mix(
            &blocks,
            &cur,
            &[vec![1.0, 0.0, 0.0, 0.0], vec![0.0, 1.0, 0.0, 0.0]],
            hidden,
        );
        assert_eq!(out2.len(), 2);
        assert!(out2[1][1] > out2[1][0]);
    }

    #[test]
    fn situ_matches_formula_and_zero_gate_is_zero() {
        let beta = 4.0f32;
        let lb = 25.0f32;
        assert_eq!(situ(0.0, 123.0, beta, lb), 0.0);
        let (g, u) = (1.7f32, -3.2f32);
        let want = beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp())) * (lb * (u / lb).tanh());
        assert!((situ(g, u, beta, lb) - want).abs() < 1e-6);
        // vector of shape params: big up -> linear-ish saturation
        let want2 = 4.0 * (0.5f32).tanh() * (1.0 / (1.0 + (-2.0f32).exp())) * 25.0 * (4.0f32).tanh();
        assert!((situ(2.0, 100.0, 4.0, 25.0) - want2).abs() < 1e-4);
    }

    #[test]
    fn moe_select_sigmoid_bias_norm_scaled() {
        // 4 experts, top 2; expert 2 wins only via the selection bias, but its
        // routing weight is the unbiased sigmoid probability.
        let logits = [0.0f32, 1.0, -1.0, 0.5];
        let bias = [0.0f32, 0.0, 5.0, 0.0];
        let (top, w) = moe_select(&logits, &bias, 2, 8.0);
        let sig: Vec<f32> = logits.iter().map(|&v| sigmoid(v)).collect();
        // selection scores: [0.5, 0.731, 0.269+5, 0.622] -> top: 2 then 1
        assert_eq!(top, vec![2, 1]);
        let sum = sig[2] + sig[1];
        assert!((w[0] - sig[2] / sum * 8.0).abs() < 1e-5, "{w:?}");
        assert!((w[1] - sig[1] / sum * 8.0).abs() < 1e-5, "{w:?}");
        assert!((w[0] + w[1] - 8.0).abs() < 1e-4, "weights sum to route scale: {w:?}");
        // tie in selection score -> lower expert id first
        let (top2, _) = moe_select(&[0.0, 0.0, 0.0], &[0.0, 0.0, 0.0], 2, 1.0);
        assert_eq!(top2, vec![0, 1]);
    }

    #[test]
    fn convolve_dynamic_and_plain_match_hand_formula() {
        // 2 heads x 2 channels per head = 4 channels; n_conv=4
        let n_conv = 4usize;
        let n_heads = 2usize;
        let head_dim = 2usize; // channels per head (`c / head_dim` selects the head)
        let n_channels = n_heads * head_dim; // 4
        let nc_total = 8usize; // state channels in this synthetic slot
        let offset = 4usize;
        // weight[ch*4 + tap] = ch + 0.1*tap
        let weight: Vec<f32> = (0..n_channels)
            .flat_map(|c| (0..4).map(move |k| c as f32 + 0.1 * k as f32))
            .collect();
        // dynamic: index lag + 4*head
        let mut dynv = vec![0f32; n_conv * n_heads];
        for head in 0..n_heads {
            for lag in 0..n_conv {
                dynv[lag + n_conv * head] = 0.5 + head as f32 + lag as f32;
            }
        }
        let mut state = vec![0f32; nc_total * 3];
        let inv = 1.0f32 / 3.0; // sqrt(2*4+1)
        let mut hist: Vec<Vec<f32>> = Vec::new();
        for t in 0..5 {
            let cur: Vec<f32> = (0..n_channels).map(|c| (t * 10 + c) as f32).collect();
            hist.push(cur.clone());
            let out = convolve_core(&cur, &weight, &mut state, offset, n_channels, &dynv, n_heads, head_dim, n_conv);
            for c in 0..n_channels {
                let w = |k: usize| weight[c * 4 + k];
                let x = |lag: usize| -> f32 {
                    if t >= lag {
                        hist[t - lag][c]
                    } else {
                        0.0
                    }
                };
                // weight[k] multiplies x_{t-3+k}; dynamic[lag] multiplies x_{t-lag}
                let mut conv = w(0) * x(3) + w(1) * x(2) + w(2) * x(1) + w(3) * x(0);
                let head = c / head_dim;
                for lag in 0..4 {
                    conv += dynv[lag + 4 * head] * x(lag);
                }
                let want = (cur[c] + conv) * inv;
                assert!(
                    (out[c] - want).abs() < 1e-4,
                    "t={t} c={c}: got {} want {want}",
                    out[c]
                );
                // state after step = [x_{t-2}, x_{t-1}, x_t] for this channel
                assert_eq!(state[(offset + c) * 3], x(2));
                assert_eq!(state[(offset + c) * 3 + 1], x(1));
                assert_eq!(state[(offset + c) * 3 + 2], x(0));
            }
        }
        // plain (non-dynamic) conv: /sqrt(5), no tap term
        let mut state2 = vec![0f32; nc_total * 3];
        let mut hist2: Vec<Vec<f32>> = Vec::new();
        for t in 0..4 {
            let cur: Vec<f32> = (0..n_channels).map(|c| (t + 1) as f32 * 0.25 * (c + 1) as f32).collect();
            hist2.push(cur.clone());
            let out = convolve_core(&cur, &weight, &mut state2, 0, n_channels, &[], n_heads, head_dim, n_conv);
            for c in 0..n_channels {
                let x = |lag: usize| -> f32 {
                    if t >= lag {
                        hist2[t - lag][c]
                    } else {
                        0.0
                    }
                };
                let w = |k: usize| weight[c * 4 + k];
                let conv = w(0) * x(3) + w(1) * x(2) + w(2) * x(1) + w(3) * x(0);
                let want = (cur[c] + conv) / 5.0f32.sqrt();
                assert!((out[c] - want).abs() < 1e-4, "plain t={t} c={c}: {} vs {want}", out[c]);
            }
        }
    }

    #[test]
    fn rms_norm_matches_definition() {
        let x = vec![3.0f32, 4.0];
        let y = rms_norm(&x, None, 0.0);
        // mean sq = 12.5, scale = 1/sqrt(12.5)
        let s = 1.0 / 12.5f32.sqrt();
        assert!((y[0] - 3.0 * s).abs() < 1e-6 && (y[1] - 4.0 * s).abs() < 1e-6);
        let yw = rms_norm(&x, Some(&[2.0, 0.5]), 0.0);
        assert!((yw[0] - 6.0 * s).abs() < 1e-6 && (yw[1] - 2.0 * s).abs() < 1e-6);
    }
}
