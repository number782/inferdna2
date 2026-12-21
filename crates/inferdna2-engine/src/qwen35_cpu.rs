//! CPU reference/fallback forward for the `qwen35` dense hybrid architecture
//! (Qwen3.5). This is the validated round-28 oracle: Gated DeltaNet layers +
//! full-attention layers every `full_attention_interval`, RMSNorm + SiLU FFN,
//! tied LM head. F32 weights are dequantized once (~16 GiB RAM for the 4B
//! model, ~6 s load, ~0.4 s/token); the Vulkan engine path is the production
//! target, this backend keeps Qwen3.5 models usable until the hybrid kernels
//! land and serves as a step-by-step oracle for them.
//!
//! MTP block (`blk.N.nextn.*`) is not executed here (main layers only).

use std::collections::HashMap;
use std::time::Instant;

use inferdna2_gguf::{dequantize_row, Gguf, GgmlType};
use inferdna2_model::ModelConfig;

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + 8 <= n {
        for k in 0..8 {
            s[k] += a[i + k] * b[i + k];
        }
        i += 8;
    }
    let mut acc = (s[0] + s[1]) + (s[2] + s[3]) + (s[4] + s[5]) + (s[6] + s[7]);
    while i < n {
        acc += a[i] * b[i];
        i += 1;
    }
    acc
}

/// Row-major matvec: out[r] = dot(w[r*in..(r+1)*in], x); GGUF [in, out] layout.
fn matvec(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    let mut out = vec![0f32; out_dim];
    for r in 0..out_dim {
        out[r] = dot(&w[r * in_dim..(r + 1) * in_dim], x);
    }
    out
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let r = 1.0 / (ss / n as f32 + eps).sqrt();
    (0..n).map(|i| x[i] * r * w[i]).collect()
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}
#[inline]
fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Linear,
    Full,
}

struct State {
    /// per layer: conv history [channels][k=0..conv-2]
    conv: Vec<Vec<f32>>,
    /// per layer: delta state [32][128][128]
    delta: Vec<Vec<f32>>,
    /// per full-attention layer: [token][kv_head][head_dim]
    kcache: Vec<Vec<f32>>,
    vcache: Vec<Vec<f32>>,
}

#[derive(Clone, Copy)]
struct Params {
    n_layer: usize,
    hidden: usize,
    ffn: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    theta: f32,
    n_rot: usize,
    full_interval: usize,
    ssm_conv: usize,
    ssm_state: usize,
    ssm_groups: usize,
    ssm_rank: usize,
    head_v: usize,
    head_k: usize,
    key_dim: usize,
    value_dim: usize,
    conv_ch: usize,
}

fn load_f32(g: &Gguf, name: &str) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("missing tensor {name}"))?;
    let n = t.n_elements as usize;
    let bytes = g
        .tensor_bytes(name)
        .ok_or_else(|| format!("no data {name}"))?;
    let mut v = vec![0f32; n];
    if t.ty == GgmlType::F32 {
        if bytes.len() < n * 4 {
            return Err(format!("{name}: short F32 data"));
        }
        for i in 0..n {
            v[i] = f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
        }
    } else {
        dequantize_row(t.ty, bytes, &mut v).map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(v)
}

/// CPU forward for `qwen35` dense (Qwen3.5-4B etc.). Greedy/sampling is done by
/// the caller from `logits()`; this type mirrors the `Runner` surface used by
/// `inferdna2-serve::Session` for the supported subset (prefill/decode/logits/
/// reset/pos/set_pos). `set_pos` replays the kept history; KV and SSM state are
/// f32 (the `--kv` flag is ignored by this backend).
pub struct Qwen35Cpu {
    cfg: ModelConfig,
    p: Params,
    w: HashMap<String, Vec<f32>>,
    st: State,
    pos: u32,
    max_ctx: u32,
    history: Vec<u32>,
    last_x: Vec<f32>,
    last_logits: Vec<f32>,
}

impl Qwen35Cpu {
    pub fn new(g: &Gguf, max_ctx: u32) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(g)?;
        if cfg.arch != "qwen35" {
            return Err(format!(
                "Qwen35Cpu handles arch qwen35 only (got {})",
                cfg.arch
            ));
        }
        let ku = |k: &str| -> Result<usize, String> {
            g.get_u32(&format!("qwen35.{k}"))
                .map(|x| x as usize)
                .ok_or_else(|| format!("missing qwen35.{k}"))
        };
        let hidden = cfg.hidden as usize;
        let n_head = cfg.n_heads as usize;
        let n_kv = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let n_rot = ku("rope.dimension_count")?;
        let full_interval = ku("full_attention_interval")?;
        let ssm_conv = ku("ssm.conv_kernel")?;
        let ssm_state = ku("ssm.state_size")?;
        let ssm_groups = ku("ssm.group_count")?;
        let ssm_rank = ku("ssm.time_step_rank")?;
        let ssm_inner = ku("ssm.inner_size")?;
        let head_v = ssm_inner / ssm_rank;
        let head_k = ssm_state;
        if head_v != head_k {
            return Err(format!(
                "qwen35: ssm inner/rank head_v {head_v} != state head_k {head_k}"
            ));
        }
        let key_dim = ssm_groups * head_k;
        let value_dim = ssm_rank * head_v;
        let conv_ch = key_dim * 2 + value_dim;
        let p = Params {
            n_layer: cfg.n_layers as usize,
            hidden,
            ffn: cfg.ffn as usize,
            n_head,
            n_kv,
            hd,
            eps: cfg.rms_eps,
            theta: cfg.rope_theta,
            n_rot,
            full_interval,
            ssm_conv,
            ssm_state,
            ssm_groups,
            ssm_rank,
            head_v,
            head_k,
            key_dim,
            value_dim,
            conv_ch,
        };
        let t0 = Instant::now();
        let verbose = std::env::var("QWEN35_LOAD_VERBOSE").is_ok();
        let mut w: HashMap<String, Vec<f32>> = HashMap::new();
        let mut load = |name: String| -> Result<(), String> {
            let t = Instant::now();
            let v = load_f32(g, &name)?;
            if verbose {
                eprintln!(
                    "[qwen35-cpu] load {name} ({} elems, {:.1}s)",
                    v.len(),
                    t.elapsed().as_secs_f64()
                );
            }
            w.insert(name, v);
            Ok(())
        };
        load("token_embd.weight".into())?;
        load("output_norm.weight".into())?;
        for l in 0..p.n_layer {
            for suffix in [
                "attn_norm.weight",
                "post_attention_norm.weight",
                "ffn_gate.weight",
                "ffn_up.weight",
                "ffn_down.weight",
            ] {
                load(format!("blk.{l}.{suffix}"))?;
            }
            if (l + 1) % p.full_interval != 0 {
                for suffix in [
                    "attn_qkv.weight",
                    "attn_gate.weight",
                    "ssm_alpha.weight",
                    "ssm_beta.weight",
                    "ssm_a",
                    "ssm_dt.bias",
                    "ssm_conv1d.weight",
                    "ssm_norm.weight",
                    "ssm_out.weight",
                ] {
                    load(format!("blk.{l}.{suffix}"))?;
                }
            } else {
                for suffix in [
                    "attn_q.weight",
                    "attn_k.weight",
                    "attn_v.weight",
                    "attn_output.weight",
                    "attn_q_norm.weight",
                    "attn_k_norm.weight",
                ] {
                    load(format!("blk.{l}.{suffix}"))?;
                }
            }
        }
        let st = State {
            conv: (0..p.n_layer)
                .map(|_| vec![0f32; p.ssm_conv * p.conv_ch])
                .collect(),
            delta: (0..p.n_layer)
                .map(|_| vec![0f32; p.ssm_rank * p.ssm_state * p.ssm_state])
                .collect(),
            kcache: (0..p.n_layer).map(|_| Vec::new()).collect(),
            vcache: (0..p.n_layer).map(|_| Vec::new()).collect(),
        };
        let bytes: usize = w.values().map(|v| v.len() * 4).sum();
        eprintln!(
            "[qwen35-cpu] {} main layers, H={}, F={}, {}/{} heads x{}, full every {}, ssm conv={} state={} groups={} rank={}; loaded {} tensors (~{:.1} GiB f32) in {:.1}s",
            p.n_layer, p.hidden, p.ffn, p.n_head, p.n_kv, p.hd, p.full_interval,
            p.ssm_conv, p.ssm_state, p.ssm_groups, p.ssm_rank,
            w.len(), bytes as f64 / 1073741824.0, t0.elapsed().as_secs_f64()
        );
        Ok(Self {
            cfg,
            p,
            w,
            st,
            pos: 0,
            max_ctx: max_ctx.max(1),
            history: Vec::new(),
            last_x: Vec::new(),
            last_logits: Vec::new(),
        })
    }

    pub fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx
    }
    pub fn pos(&self) -> u32 {
        self.pos
    }
    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    fn clear_state(&mut self) {
        for v in &mut self.st.conv {
            v.fill(0.0);
        }
        for v in &mut self.st.delta {
            v.fill(0.0);
        }
        for v in &mut self.st.kcache {
            v.clear();
        }
        for v in &mut self.st.vcache {
            v.clear();
        }
        self.pos = 0;
        self.last_x.clear();
        self.last_logits.clear();
    }

    pub fn reset(&mut self) {
        self.clear_state();
        self.history.clear();
    }

    /// Move the position to `pos`; if earlier than current, replay the kept
    /// token history from the start (CPU reference: correct, not fast).
    pub fn set_pos(&mut self, pos: u32) {
        let pos = pos as usize;
        if pos > self.history.len() {
            return;
        }
        if pos as u32 == self.pos {
            return;
        }
        let keep: Vec<u32> = self.history[..pos].to_vec();
        self.clear_state();
        self.history.clear();
        for &t in &keep {
            let _ = self.forward_token(t, false);
        }
        self.history = keep;
        if !self.last_x.is_empty() {
            self.compute_logits();
        }
    }

    pub fn prefill(&mut self, prompt: &[u32]) -> Result<(), String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if self.pos as usize + prompt.len() > self.max_ctx as usize {
            return Err(format!(
                "prompt ({} tokens) + pos {} exceeds context limit {}; raise --ctx",
                prompt.len(),
                self.pos,
                self.max_ctx
            ));
        }
        for &t in prompt {
            self.forward_token(t, false)?;
            self.history.push(t);
        }
        self.compute_logits();
        Ok(())
    }

    pub fn decode_token(&mut self, token: u32, want_logits: bool) -> Result<(), String> {
        if self.pos >= self.max_ctx {
            return Err(format!(
                "context limit {} reached; raise --ctx",
                self.max_ctx
            ));
        }
        self.forward_token(token, want_logits)?;
        self.history.push(token);
        if want_logits {
            self.compute_logits();
        }
        Ok(())
    }

    fn compute_logits(&mut self) {
        let h = self.p.hidden;
        let out_norm = self.w.get("output_norm.weight").unwrap();
        let tok_emb = self.w.get("token_embd.weight").unwrap();
        let norm = rmsnorm(&self.last_x, out_norm, self.p.eps);
        let vocab = tok_emb.len() / h;
        self.last_logits = matvec(tok_emb, vocab, h, &norm);
    }

    fn forward_token(&mut self, token: u32, _want_logits: bool) -> Result<(), String> {
        let p = self.p;
        if token >= self.cfg.vocab {
            return Err(format!("token id {token} >= vocab {}", self.cfg.vocab));
        }
        let pos = self.pos as usize;
        let w = &self.w;
        let st = &mut self.st;
        let get = |name: &str| -> &[f32] {
            w.get(name)
                .unwrap_or_else(|| panic!("missing weight {name}"))
                .as_slice()
        };
        let dbg_l0 = std::env::var("QWEN35_REF_L0").is_ok();
        let dbg_layers = std::env::var("QWEN35_REF_LAYERS").is_ok();

        let full_attn = |st: &mut State, l: usize, x: &[f32], pos: usize| -> Vec<f32> {
            let qg = matvec(
                get(&format!("blk.{l}.attn_q.weight")),
                p.n_head * p.hd * 2,
                p.hidden,
                x,
            );
            let kraw = matvec(
                get(&format!("blk.{l}.attn_k.weight")),
                p.n_kv * p.hd,
                p.hidden,
                x,
            );
            let vraw = matvec(
                get(&format!("blk.{l}.attn_v.weight")),
                p.n_kv * p.hd,
                p.hidden,
                x,
            );
            let qnw = get(&format!("blk.{l}.attn_q_norm.weight"));
            let knw = get(&format!("blk.{l}.attn_k_norm.weight"));
            let rope = |v: &mut [f32], pos: usize| {
                let half = p.n_rot / 2;
                for j in 0..half {
                    let inv = p.theta.powf(-2.0 * j as f32 / p.n_rot as f32);
                    let ang = pos as f32 * inv;
                    let (c, s) = (ang.cos(), ang.sin());
                    let a = v[j];
                    let b = v[j + half];
                    v[j] = a * c - b * s;
                    v[j + half] = b * c + a * s;
                }
            };
            let mut qs: Vec<Vec<f32>> = Vec::with_capacity(p.n_head);
            for h in 0..p.n_head {
                let mut q = rmsnorm(&qg[h * p.hd * 2..h * p.hd * 2 + p.hd], qnw, p.eps);
                rope(&mut q, pos);
                qs.push(q);
            }
            let mut ks: Vec<Vec<f32>> = Vec::with_capacity(p.n_kv);
            for h in 0..p.n_kv {
                let mut k = rmsnorm(&kraw[h * p.hd..(h + 1) * p.hd], knw, p.eps);
                rope(&mut k, pos);
                ks.push(k);
            }
            let kflat: Vec<f32> = ks.concat();
            st.kcache[l].extend_from_slice(&kflat);
            st.vcache[l].extend_from_slice(&vraw);
            let ntok = pos + 1;
            let kv_stride = p.n_kv * p.hd;
            let scale = 1.0 / (p.hd as f32).sqrt();
            let mut out = vec![0f32; p.n_head * p.hd];
            for h in 0..p.n_head {
                let kh = h / (p.n_head / p.n_kv);
                let q = &qs[h];
                let kc = &st.kcache[l];
                let vc = &st.vcache[l];
                let mut scores = vec![0f32; ntok];
                let mut mx = f32::NEG_INFINITY;
                for j in 0..ntok {
                    let kb = &kc[j * kv_stride + kh * p.hd..j * kv_stride + (kh + 1) * p.hd];
                    let s = dot(q, kb) * scale;
                    scores[j] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0f32;
                for s in scores.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                let gate = &qg[h * p.hd * 2 + p.hd..h * p.hd * 2 + 2 * p.hd];
                for j in 0..ntok {
                    let pr = scores[j] / sum;
                    let vb = &vc[j * kv_stride + kh * p.hd..j * kv_stride + (kh + 1) * p.hd];
                    for d in 0..p.hd {
                        out[h * p.hd + d] += pr * vb[d];
                    }
                }
                for d in 0..p.hd {
                    out[h * p.hd + d] *= sigmoid(gate[d]);
                }
            }
            matvec(
                get(&format!("blk.{l}.attn_output.weight")),
                p.hidden,
                p.n_head * p.hd,
                &out,
            )
        };

        let linear_attn = |st: &mut State, l: usize, x: &[f32]| -> Vec<f32> {
            let dbg0 = dbg_l0 && l == 0;
            let qkv = matvec(
                get(&format!("blk.{l}.attn_qkv.weight")),
                p.conv_ch,
                p.hidden,
                x,
            );
            let z = matvec(
                get(&format!("blk.{l}.attn_gate.weight")),
                p.value_dim,
                p.hidden,
                x,
            );
            let alpha = matvec(
                get(&format!("blk.{l}.ssm_alpha.weight")),
                p.ssm_rank,
                p.hidden,
                x,
            );
            let beta = matvec(
                get(&format!("blk.{l}.ssm_beta.weight")),
                p.ssm_rank,
                p.hidden,
                x,
            );
            let dt = get(&format!("blk.{l}.ssm_dt.bias"));
            let a = get(&format!("blk.{l}.ssm_a"));
            let mut gate = vec![0f32; p.ssm_rank];
            let mut b = vec![0f32; p.ssm_rank];
            for h in 0..p.ssm_rank {
                b[h] = sigmoid(beta[h]);
                gate[h] = softplus(alpha[h] + dt[h]) * a[h];
            }
            let cw = get(&format!("blk.{l}.ssm_conv1d.weight"));
            let hist = &mut st.conv[l];
            let mut y = vec![0f32; p.conv_ch];
            let kk = p.ssm_conv - 1;
            for c in 0..p.conv_ch {
                let mut acc = 0f32;
                for k in 0..p.ssm_conv {
                    let xv = if k == kk { qkv[c] } else { hist[c * kk + k] };
                    acc += cw[c * p.ssm_conv + k] * xv;
                }
                for k in 0..kk {
                    hist[c * kk + k] = if k + 1 == kk { qkv[c] } else { hist[c * kk + k + 1] };
                }
                y[c] = silu(acc);
            }
            let qraw = &y[0..p.key_dim];
            let kraw = &y[p.key_dim..2 * p.key_dim];
            let vraw = &y[2 * p.key_dim..p.conv_ch];
            let l2norm = |src: &[f32], heads: usize| -> Vec<f32> {
                let mut dst = vec![0f32; heads * p.head_k];
                for h in 0..heads {
                    let s = &src[h * p.head_k..(h + 1) * p.head_k];
                    let ss: f32 = s.iter().map(|v| v * v).sum();
                    let r = 1.0 / (ss + p.eps).sqrt();
                    for d in 0..p.head_k {
                        dst[h * p.head_k + d] = s[d] * r;
                    }
                }
                dst
            };
            let qn = l2norm(qraw, p.ssm_groups);
            let kn = l2norm(kraw, p.ssm_groups);
            let sd = &mut st.delta[l];
            let scale = 1.0 / (p.ssm_state as f32).sqrt();
            let mut out = vec![0f32; p.value_dim];
            for hv in 0..p.ssm_rank {
                let hk = hv % p.ssm_groups;
                let q = &qn[hk * p.head_k..(hk + 1) * p.head_k];
                let k = &kn[hk * p.head_k..(hk + 1) * p.head_k];
                let v = &vraw[hv * p.head_v..(hv + 1) * p.head_v];
                let dec = gate[hv].exp();
                let beta = b[hv];
                let m = &mut sd
                    [hv * p.ssm_state * p.ssm_state..(hv + 1) * p.ssm_state * p.ssm_state];
                let mut delta = vec![0f32; p.ssm_state];
                for j in 0..p.ssm_state {
                    let row = &mut m[j * p.ssm_state..(j + 1) * p.ssm_state];
                    for i in 0..p.ssm_state {
                        row[i] *= dec;
                    }
                    let mut s = 0f32;
                    for i in 0..p.ssm_state {
                        s += row[i] * k[i];
                    }
                    delta[j] = (v[j] - s) * beta;
                }
                for j in 0..p.ssm_state {
                    let row = &mut m[j * p.ssm_state..(j + 1) * p.ssm_state];
                    for i in 0..p.ssm_state {
                        row[i] += delta[j] * k[i];
                    }
                    let mut s = 0f32;
                    for i in 0..p.ssm_state {
                        s += row[i] * q[i];
                    }
                    out[hv * p.head_v + j] = s * scale;
                }
            }
            let nw = get(&format!("blk.{l}.ssm_norm.weight"));
            let mut gn = vec![0f32; p.value_dim];
            for hv in 0..p.ssm_rank {
                let s0 = hv * p.head_v;
                let ss: f32 = out[s0..s0 + p.head_v].iter().map(|v| v * v).sum();
                let r = 1.0 / (ss / p.head_v as f32 + p.eps).sqrt();
                for d in 0..p.head_v {
                    gn[s0 + d] = out[s0 + d] * r * nw[d] * silu(z[s0 + d]);
                }
            }
            matvec(
                get(&format!("blk.{l}.ssm_out.weight")),
                p.hidden,
                p.value_dim,
                &gn,
            )
        };

        let tok_emb = get("token_embd.weight");
        let mut cur = tok_emb[token as usize * p.hidden..(token as usize + 1) * p.hidden].to_vec();
        for l in 0..p.n_layer {
            let xin = cur.clone();
            let norm = rmsnorm(&cur, get(&format!("blk.{l}.attn_norm.weight")), p.eps);
            if dbg_l0 && l == 0 && pos == 0 {
                eprintln!("[L0] attn_norm[..8]={:?}", &norm[..8]);
            }
            let a = if (l + 1) % p.full_interval == 0 {
                full_attn(st, l, &norm, pos)
            } else {
                linear_attn(st, l, &norm)
            };
            if dbg_layers {
                let na = (a.iter().map(|v| v * v).sum::<f32>()).sqrt();
                eprintln!(
                    "[L{l}] {} pos={pos} attn_out_norm={na:.2}",
                    if (l + 1) % p.full_interval == 0 { "full" } else { "lin" }
                );
            }
            for i in 0..p.hidden {
                cur[i] = xin[i] + a[i];
            }
            let residual = cur.clone();
            let norm2 = rmsnorm(
                &cur,
                get(&format!("blk.{l}.post_attention_norm.weight")),
                p.eps,
            );
            let g = matvec(
                get(&format!("blk.{l}.ffn_gate.weight")),
                p.ffn,
                p.hidden,
                &norm2,
            );
            let u = matvec(
                get(&format!("blk.{l}.ffn_up.weight")),
                p.ffn,
                p.hidden,
                &norm2,
            );
            let act: Vec<f32> = (0..p.ffn).map(|i| silu(g[i]) * u[i]).collect();
            let d = matvec(
                get(&format!("blk.{l}.ffn_down.weight")),
                p.hidden,
                p.ffn,
                &act,
            );
            for i in 0..p.hidden {
                cur[i] = residual[i] + d[i];
            }
            if dbg_layers && pos == 0 {
                let n1 = (cur.iter().map(|v| v * v).sum::<f32>()).sqrt();
                eprintln!("[L{l}] out_norm={n1:.4} first8={:?}", &cur[..8]);
            }
        }
        self.last_x = cur;
        self.pos += 1;
        Ok(())
    }
}
