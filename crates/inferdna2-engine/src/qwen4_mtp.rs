//! Qwen4-35B-A3B MTP (`qwen4exp` NextN) draft engine, host reference path.
//!
//! Model semantics (llama.cpp `src/models/qwen4exp.cpp::graph_mtp` and
//! `common/speculative.cpp` draft-mtp, qwen4exp single NextN block):
//! - MTP position `p` consumes the **target hidden of position `p-1`** and
//!   token `x_p` and predicts `x_{p+1}`:
//!     `e = RMSNorm(embed(x_p), enorm)` (repeated over hc streams),
//!     `h = RMSNorm(h_{p-1}, hnorm)` over all `hc*hidden` (one RMS),
//!     `res[s] = eh_proj @ concat(e, h[s])` for s in 0..hc.
//! - One Qwen4 QSA layer (`blk.40`): mHC read, QSA attention with its own
//!   K/V history + indexer pool, mHC combine, mHC FFN read, 256-expert top-8
//!   routed MoE + shared expert, mHC combine.
//! - Draft head: `hc_head` mixer over the final residual, then the shared
//!   `output.weight`; the final residual feeds the next chained draft step.
//! - The first draft of a round pairs target hidden `h_{p-1}` with target
//!   token `x_p`; chained drafts pair the previous MTP residual with the
//!   previous drafted token. Verified/accepted tokens advance the MTP state
//!   with `(target h_{q-1}, x_q)` (the draft chain's hidden is only used for
//!   speculative steps).
//!
//! This reference path dequantizes only the small dense MTP tensors; the
//! token embedding, routed experts and `output.weight` stay Q8_0 and are
//! dequantized row-by-row around the dot products. It is intentionally
//! simple: its job is to prove the MTP math / measure greedy acceptance and to
//! provide the API the serve/session path (batched verify) will call.

use std::path::Path;
use std::time::Instant;

use inferdna2_gguf::{dequantize_row, GgmlType, GgufSet};
use inferdna2_model::{ModelConfig, Qwen4Config};

use crate::qwen4_cpu::{argmax, dequant_tensor, mhc_head_mix_par, mhc_mix_par};
use crate::qwen4exp::{
    mhc_combine, qsa_attention_step_hist, qwen4_threads, topk_softmax_rows, QsaAttnShape,
    QsaAttnWeights, QsaKeyPool,
};

/// Q8_0 (or other block-quant) matrix kept in the mmap: row-major
/// `[out_dim][in_dim]`, or `n_experts` slices of `[out_dim][in_dim]`.
struct RawMat {
    name: String,
    ty: GgmlType,
    out_dim: usize,
    in_dim: usize,
    row_bytes: usize,
    n_experts: Option<usize>,
}

impl RawMat {
    fn new(g: &GgufSet, name: &str, n_experts: Option<usize>) -> Result<Self, String> {
        let t = g.tensor(name).ok_or_else(|| format!("MTP: missing tensor {name}"))?;
        if t.dims.len() < 2 {
            return Err(format!("MTP: {name}: expected >=2-D, got {:?}", t.dims));
        }
        let in_dim = t.dims[0] as usize;
        let (be, bb) = t
            .ty
            .block_layout()
            .ok_or_else(|| format!("MTP: {name}: unsupported type {}", t.ty.name()))?;
        if in_dim == 0 || in_dim as u64 % be != 0 {
            return Err(format!("MTP: {name}: in_dim {in_dim} not block-divisible"));
        }
        let row_bytes = (in_dim as u64 / be * bb) as usize;
        let out_dim = match n_experts {
            Some(ne) => {
                if t.dims.len() != 3 || t.dims[2] as usize != ne {
                    return Err(format!(
                        "MTP: {name}: expected 3-D [in, rows, {ne}], got {:?}",
                        t.dims
                    ));
                }
                t.dims[1] as usize
            }
            None => (t.n_elements as usize) / in_dim.max(1),
        };
        Ok(Self {
            name: name.to_string(),
            ty: t.ty,
            out_dim,
            in_dim,
            row_bytes,
            n_experts,
        })
    }

    fn data<'a>(&self, g: &'a GgufSet) -> Result<&'a [u8], String> {
        let d = g
            .tensor_bytes(&self.name)
            .ok_or_else(|| format!("MTP: cannot read {}", self.name))?;
        let need = self.out_dim
            * self.row_bytes
            * self.n_experts.unwrap_or(1);
        if d.len() < need {
            return Err(format!(
                "MTP: {}: data {} < expected {need}",
                self.name,
                d.len()
            ));
        }
        Ok(d)
    }

    /// `out = W @ x` for the whole matrix (non-expert) or expert `e`.
    fn matvec(
        &self,
        g: &GgufSet,
        e: Option<usize>,
        x: &[f32],
        nt: usize,
    ) -> Result<Vec<f32>, String> {
        if x.len() != self.in_dim {
            return Err(format!(
                "MTP: {}: x len {} != in_dim {}",
                self.name,
                x.len(),
                self.in_dim
            ));
        }
        let d = self.data(g)?;
        let (off, rows) = match e {
            Some(e) => {
                let ne = self.n_experts.unwrap_or(0);
                if e >= ne {
                    return Err(format!("MTP: {}: expert {e} >= {ne}", self.name));
                }
                (e * self.out_dim * self.row_bytes, self.out_dim)
            }
            None => (0, self.out_dim),
        };
        quant_matvec(
            self.ty,
            &d[off..off + rows * self.row_bytes],
            rows,
            self.in_dim,
            x,
            nt,
        )
    }

    fn row(&self, g: &GgufSet, r: usize) -> Result<Vec<f32>, String> {
        let d = self.data(g)?;
        if r >= self.out_dim {
            return Err(format!("MTP: {}: row {r} >= {}", self.name, self.out_dim));
        }
        let mut out = vec![0f32; self.in_dim];
        dequantize_row(
            self.ty,
            &d[r * self.row_bytes..(r + 1) * self.row_bytes],
            &mut out,
        )?;
        Ok(out)
    }
}

/// Multi-threaded dequantize + dot over a row-major block-quant matrix.
fn quant_matvec(
    ty: GgmlType,
    data: &[u8],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    nt: usize,
) -> Result<Vec<f32>, String> {
    let (be, bb) = ty
        .block_layout()
        .ok_or_else(|| format!("MTP matvec: unsupported type {}", ty.name()))?;
    if in_dim as u64 % be != 0 {
        return Err(format!("MTP matvec: in_dim {in_dim} not block-divisible"));
    }
    let rb = (in_dim as u64 / be * bb) as usize;
    if data.len() < out_dim * rb {
        return Err(format!(
            "MTP matvec: data {} < {} rows x {rb}",
            data.len(),
            out_dim
        ));
    }
    let mut out = vec![0f32; out_dim];
    let nthreads = if out_dim.saturating_mul(in_dim) < 2_000_000 {
        1
    } else {
        nt.clamp(1, 16).min(out_dim.max(1))
    };
    if nthreads <= 1 {
        let mut tmp = vec![0f32; in_dim];
        for r in 0..out_dim {
            dequantize_row(ty, &data[r * rb..(r + 1) * rb], &mut tmp)?;
            let mut acc = 0f32;
            for i in 0..in_dim {
                acc += tmp[i] * x[i];
            }
            out[r] = acc;
        }
        return Ok(out);
    }
    let chunk = out_dim.div_ceil(nthreads);
    let rs: Vec<Result<(), String>> = std::thread::scope(|s| {
        let mut hs = Vec::new();
        for (ci, oc) in out.chunks_mut(chunk).enumerate() {
            let r0 = ci * chunk;
            hs.push(s.spawn(move || -> Result<(), String> {
                let mut tmp = vec![0f32; in_dim];
                for (k, o) in oc.iter_mut().enumerate() {
                    let r = r0 + k;
                    dequantize_row(ty, &data[r * rb..(r + 1) * rb], &mut tmp)?;
                    let mut acc = 0f32;
                    for i in 0..in_dim {
                        acc += tmp[i] * x[i];
                    }
                    *o = acc;
                }
                Ok(())
            }));
        }
        hs.into_iter()
            .map(|h| {
                h.join()
                    .map_err(|_| "MTP matvec worker panicked".to_string())?
            })
            .collect()
    });
    for r in rs {
        r?;
    }
    Ok(out)
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    assert_eq!(x.len(), w.len());
    let n = x.len();
    let mut ss = 0f32;
    for v in x {
        ss += v * v;
    }
    let r = 1.0 / (ss / n as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, g)| v * r * g).collect()
}

fn deq(g: &GgufSet, name: &str) -> Result<Vec<f32>, String> {
    dequant_tensor(g, name).map_err(|e| format!("Qwen4Mtp: {e}"))
}

/// QSA K/V history + indexer pool of the MTP layer (owns its own cache, like
/// llama.cpp's separate MTP context memory).
struct MtpState {
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    pool: QsaKeyPool,
}

impl MtpState {
    fn new(q4: &Qwen4Config, n_rot: usize, theta: f32, eps: f32, idx_k_norm: Vec<f32>) -> Self {
        Self {
            k_hist: Vec::new(),
            v_hist: Vec::new(),
            pool: QsaKeyPool::new(
                q4.indexer_key_len as usize,
                q4.kpool as usize,
                n_rot,
                theta,
                eps,
                idx_k_norm,
            ),
        }
    }

    fn snapshot(&self) -> Self {
        let p = &self.pool;
        Self {
            k_hist: self.k_hist.clone(),
            v_hist: self.v_hist.clone(),
            pool: QsaKeyPool {
                idx_dim: p.idx_dim,
                kpool: p.kpool,
                n_rot: p.n_rot,
                theta: p.theta,
                eps: p.eps,
                norm_k: p.norm_k.clone(),
                raw: p.raw.clone(),
                pooled: p.pooled.clone(),
                n_cells: p.n_cells,
            },
        }
    }

    fn restore(&mut self, s: Self) {
        *self = s;
    }
}

/// Result of one MTP block forward (`need_logits=false` leaves logits empty).
pub struct MtpForward {
    /// Final residual streams `[hc][hidden]` (the next chained draft input).
    pub h: Vec<f32>,
    /// Draft logits `[vocab]` when requested.
    pub logits: Vec<f32>,
    /// Head-mixer output `[hidden]` for an external GPU head matvec.
    #[cfg(feature = "qwen4-mtp")]
    pub hvec: Vec<f32>,
}

/// Standalone Qwen4 MTP draft engine (host reference path).
pub struct Qwen4Mtp {
    g: GgufSet,
    q4: Qwen4Config,
    hidden: usize,
    hc: usize,
    el: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    eps: f32,
    lo_rank: usize,
    n_rot: usize,
    theta: f32,
    n_experts: usize,
    n_used: usize,
    ff: usize,
    shexp_ff: usize,
    // dense f32 weights of the single QSA + nextn block
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_o: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
    hc_attn_norm: Vec<f32>,
    hc_attn_down: Vec<f32>,
    hc_attn_up: Vec<f32>,
    hc_ffn_norm: Vec<f32>,
    hc_ffn_down: Vec<f32>,
    hc_ffn_up: Vec<f32>,
    router: Vec<f32>,
    shexp_gate_inp: Vec<f32>,
    shexp_gate: Vec<f32>,
    shexp_up: Vec<f32>,
    shexp_down: Vec<f32>,
    enorm: Vec<f32>,
    hnorm: Vec<f32>,
    eh_proj: Vec<f32>,
    head_norm: Vec<f32>,
    head_down: Vec<f32>,
    head_up: Vec<f32>,
    // raw quantized big matrices
    gate_exps: RawMat,
    up_exps: RawMat,
    down_exps: RawMat,
    tok_embd: RawMat,
    out_mat: RawMat,
    st: MtpState,
    #[cfg(feature = "qwen4-mtp")]
    pub last_attn_mix: Vec<f32>,
    /// Lazily dequantized f32 Q8_0 expert rows (Arc avoids data clone).
    expert_cache: std::sync::Mutex<std::collections::HashMap<usize, (std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>)>>,
}

impl Qwen4Mtp {
    /// Open the standalone MTP GGUF (`mtp-Qwen4-...gguf`: 32 tensors: own
    /// `token_embd` + `blk.<n_layers>.*` + own `output.weight`). The Qwen4
    /// config comes from the target model because the MTP file carries only
    /// the decoder geometry metadata (no PLE section).
    pub fn open(target_cfg: &ModelConfig, mtp_path: impl AsRef<Path>) -> Result<Self, String> {
        let q4 = target_cfg
            .qwen4
            .clone()
            .ok_or("Qwen4Mtp: target is not qwen4exp")?;
        let path = mtp_path.as_ref();
        let g = GgufSet::open(path)?;
        let arch = g.get_str("general.architecture").unwrap_or("");
        if arch != "qwen4exp" {
            return Err(format!(
                "Qwen4Mtp: '{}' arch '{}' != qwen4exp",
                path.display(),
                arch
            ));
        }
        let n_layer_nextn = target_cfg.n_layers + q4.nextn_layers;
        let block_count = g.get_u32("qwen4exp.block_count").unwrap_or(0);
        if block_count != n_layer_nextn {
            return Err(format!(
                "Qwen4Mtp: block_count {block_count} != target n_layers+nextn {n_layer_nextn}"
            ));
        }
        let hidden = target_cfg.hidden as usize;
        let hc = q4.hc_count as usize;
        if let Some(h) = g.get_u32("qwen4exp.embedding_length") {
            if h as usize != hidden {
                return Err(format!("Qwen4Mtp: hidden {h} != target {hidden}"));
            }
        }
        let n_experts = target_cfg.n_experts as usize;
        let n_used = target_cfg.n_experts_used as usize;
        let ff = target_cfg.moe_ffn as usize;
        let shexp_ff = target_cfg.n_ff_shexp as usize;
        let eps = target_cfg.rms_eps;
        let lo_rank = q4.hc_low_rank as usize;
        let n_rot = q4.rope_dim as usize;
        let theta = target_cfg.rope_theta;
        let el = target_cfg.n_layers as usize;
        let pre = format!("blk.{el}.");
        let nx = format!("{pre}nextn.");
        let t_open = Instant::now();
        let tok_embd = RawMat::new(&g, "token_embd.weight", None)?;
        let out_mat = RawMat::new(&g, "output.weight", None)?;
        if tok_embd.out_dim != target_cfg.vocab as usize || tok_embd.in_dim != hidden {
            return Err(format!(
                "Qwen4Mtp: token_embd shape [{}, {}] != vocab {} x hidden {}",
                tok_embd.out_dim, tok_embd.in_dim, target_cfg.vocab, hidden
            ));
        }
        if out_mat.out_dim != target_cfg.vocab as usize || out_mat.in_dim != hidden {
            return Err(format!(
                "Qwen4Mtp: output shape [{}, {}] != vocab {} x hidden {}",
                out_mat.out_dim, out_mat.in_dim, target_cfg.vocab, hidden
            ));
        }
        let idx_k_norm = deq(&g, &format!("{pre}indexer.k_norm.weight"))?;
        let st = MtpState::new(&q4, n_rot, theta, eps, idx_k_norm.clone());
        let me = Self {
            q4,
            hidden,
            hc,
            el,
            n_head: target_cfg.n_heads as usize,
            n_kv: target_cfg.n_kv_heads as usize,
            hd: target_cfg.head_dim as usize,
            eps,
            lo_rank,
            n_rot,
            theta,
            n_experts,
            n_used,
            ff,
            shexp_ff,
            attn_q: deq(&g, &format!("{pre}attn_q.weight"))?,
            attn_k: deq(&g, &format!("{pre}attn_k.weight"))?,
            attn_v: deq(&g, &format!("{pre}attn_v.weight"))?,
            attn_o: deq(&g, &format!("{pre}attn_output.weight"))?,
            q_norm: deq(&g, &format!("{pre}attn_q_norm.weight"))?,
            k_norm: deq(&g, &format!("{pre}attn_k_norm.weight"))?,
            idx_q: deq(&g, &format!("{pre}indexer.q_proj.weight"))?,
            idx_k: deq(&g, &format!("{pre}indexer.k_proj.weight"))?,
            idx_q_norm: deq(&g, &format!("{pre}indexer.q_norm.weight"))?,
            idx_k_norm,
            hc_attn_norm: deq(&g, &format!("{pre}hc_attn_norm.weight"))?,
            hc_attn_down: deq(&g, &format!("{pre}hc_attn_down_inject.weight"))?,
            hc_attn_up: deq(&g, &format!("{pre}hc_attn_up.weight"))?,
            hc_ffn_norm: deq(&g, &format!("{pre}hc_ffn_norm.weight"))?,
            hc_ffn_down: deq(&g, &format!("{pre}hc_ffn_down_inject.weight"))?,
            hc_ffn_up: deq(&g, &format!("{pre}hc_ffn_up.weight"))?,
            router: deq(&g, &format!("{pre}ffn_gate_inp.weight"))?,
            shexp_gate_inp: deq(&g, &format!("{pre}ffn_gate_inp_shexp.weight"))?,
            shexp_gate: deq(&g, &format!("{pre}ffn_gate_shexp.weight"))?,
            shexp_up: deq(&g, &format!("{pre}ffn_up_shexp.weight"))?,
            shexp_down: deq(&g, &format!("{pre}ffn_down_shexp.weight"))?,
            enorm: deq(&g, &format!("{nx}enorm.weight"))?,
            hnorm: deq(&g, &format!("{nx}hnorm.weight"))?,
            eh_proj: deq(&g, &format!("{nx}eh_proj.weight"))?,
            head_norm: deq(&g, &format!("{nx}hc_head_norm.weight"))?,
            head_down: deq(&g, &format!("{nx}hc_head_down.weight"))?,
            head_up: deq(&g, &format!("{nx}hc_head_up.weight"))?,
            gate_exps: RawMat::new(&g, &format!("{pre}ffn_gate_exps.weight"), Some(n_experts))?,
            up_exps: RawMat::new(&g, &format!("{pre}ffn_up_exps.weight"), Some(n_experts))?,
            down_exps: RawMat::new(&g, &format!("{pre}ffn_down_exps.weight"), Some(n_experts))?,
            tok_embd,
            out_mat,
            st,
            #[cfg(feature = "qwen4-mtp")]
            last_attn_mix: Vec::new(),
            expert_cache: std::sync::Mutex::new(std::collections::HashMap::new()),
            g,
        };
        eprintln!(
            "[qwen4-mtp] loaded MTP block blk.{} from '{}' in {:.1}s: {} experts/top-{}, hidden {}, hc {} (Q8_0 big matrices stay mmap'd)",
            el,
            path.display(),
            t_open.elapsed().as_secs_f64(),
            n_experts,
            n_used,
            hidden,
            hc
        );
        Ok(me)
    }

    pub fn reset(&mut self) {
        self.st = MtpState::new(
            &self.q4,
            self.n_rot,
            self.theta,
            self.eps,
            self.idx_k_norm.clone(),
        );
    }

    /// Host FFN mHC read -> MoE -> combine -> hc_head mix, given the updated
    /// residual streams from the GPU draft attention stage. Returns `hvec`
    /// for the draft head (`output.weight`).
    #[cfg(feature = "qwen4-mtp")]
    pub fn moe_and_head(&self, res: &[f32]) -> Vec<f32> {
        let nt = qwen4_threads();
        let (hidden, hc, eps, lo_rank) = (self.hidden, self.hc, self.eps, self.lo_rank);
        let ffn_mix = mhc_mix_par(
            res, hc, hidden, &self.hc_ffn_norm, &self.hc_ffn_down,
            lo_rank, &self.hc_ffn_up, eps, nt,
        );
        let mut out = res.to_vec();
        let moe_out = self.moe(&ffn_mix.mixed).unwrap_or_else(|_| vec![0f32; hidden]);
        mhc_combine(&mut out, &moe_out, &ffn_mix.inject, hc, hidden);
        mhc_head_mix_par(
            &out, hc, hidden, &self.head_norm, &self.head_down,
            lo_rank, &self.head_up, eps, nt,
        )
    }

    /// Public accessors for the small host-side nextn norm inputs.
    #[cfg(feature = "qwen4-mtp")]
    pub fn nextn_enorm(&self) -> &[f32] { &self.enorm }
    #[cfg(feature = "qwen4-mtp")]
    pub fn nextn_hnorm(&self) -> &[f32] { &self.hnorm }
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_theta(&self) -> f32 { self.theta }
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_eps(&self) -> f32 { self.eps }
    #[cfg(feature = "qwen4-mtp")]
    pub fn n_layer(&self) -> usize { self.el }
    /// Compute the two small `nextn` norm inputs for the GPU draft stage.
    #[cfg(feature = "qwen4-mtp")]
    /// Host forward for comparing the GPU draft chain on identical norm inputs.
    #[cfg(feature = "qwen4-mtp")]
    pub fn forward_for_compare(&mut self, h_in: &[f32], token: u32, pos: usize, e_norm: &[f32], h_norm: &[f32]) -> Vec<f32> {
        let (hidden, hc, eps, lo_rank) = (self.hidden, self.hc, self.eps, self.lo_rank);
        let nt = qwen4_threads();
        let mut res = vec![0f32; hc * hidden];
        for s in 0..hc {
            let mut inp = Vec::with_capacity(2 * hidden);
            inp.extend_from_slice(e_norm);
            inp.extend_from_slice(&h_norm[s * hidden..(s + 1) * hidden]);
            let o = matvec_f32_par(&self.eh_proj, hidden, 2 * hidden, &inp, nt);
            res[s * hidden..(s + 1) * hidden].copy_from_slice(&o);
        }
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            eprintln!("[mtp-cmp] host eh_proj len={} w0={:.5}", self.eh_proj.len(), self.eh_proj[0]);
            eprintln!("[mtp-cmp] host eh_res0={:.4} eh_res1={:.4}", res[0], res[1]);
        }
        let attn_mix = mhc_mix_par(&res, hc, hidden, &self.hc_attn_norm, &self.hc_attn_down, lo_rank, &self.hc_attn_up, eps, nt);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            eprintln!("[mtp-cmp] host attn_mix0={:.5}", attn_mix.mixed[0]);
        }
        self.last_attn_mix = attn_mix.mixed.clone();
        let qsa_shape = QsaAttnShape {
            hidden, n_head: self.n_head, n_kv: self.n_kv, hd: self.hd,
            idx_h: self.q4.indexer_heads as usize, idx_dim: self.q4.indexer_key_len as usize,
            kpool: self.q4.kpool as usize, top_k: self.q4.indexer_top_k as usize,
            n_rot: self.n_rot, theta: self.theta, eps,
        };
        let (attn, _sel, _mask, knew, vraw) = qsa_attention_step_hist(
            &attn_mix.mixed, pos, &self.st.k_hist, &self.st.v_hist, &mut self.st.pool,
            &QsaAttnWeights {
                wq: &self.attn_q, wk: &self.attn_k, wv: &self.attn_v, wo: &self.attn_o,
                q_norm: &self.q_norm, k_norm: &self.k_norm, idx_q: &self.idx_q, idx_k: &self.idx_k,
                idx_q_norm: &self.idx_q_norm, idx_k_norm: &self.idx_k_norm,
            }, &qsa_shape,
        );
        self.st.k_hist.extend_from_slice(&knew);
        self.st.v_hist.extend_from_slice(&vraw);
        if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
            eprintln!("[mtp-cmp] host attn0={:.5} knew0={:.5} vraw0={:.5}", attn[0], knew[0], vraw[0]);
        }
        mhc_combine(&mut res, &attn, &attn_mix.inject, hc, hidden);
        let ffn_mix = mhc_mix_par(&res, hc, hidden, &self.hc_ffn_norm, &self.hc_ffn_down, lo_rank, &self.hc_ffn_up, eps, nt);
        let moe_out = self.moe(&ffn_mix.mixed).unwrap_or_else(|_| vec![0f32; hidden]);
        mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
        res
    }

    /// Host mHC attn read (`mixed` vector) for the GPU QSA-only diagnostic.
    #[cfg(feature = "qwen4-mtp")]
    pub fn host_attn_mix(&self, res: &[f32]) -> Vec<f32> {
        mhc_mix_par(
            res, self.hc, self.hidden, &self.hc_attn_norm, &self.hc_attn_down,
            self.lo_rank, &self.hc_attn_up, self.eps, qwen4_threads(),
        ).mixed
    }

    /// Compute FFN mHC read, expert router top-k, and shared-expert gate for
    /// the GPU MoE draft path.
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_moe_inputs(&self, res: &[f32]) -> (Vec<f32>, Vec<usize>, Vec<f32>, f32) {
        let nt = qwen4_threads();
        let ffn_mix = mhc_mix_par(
            res, self.hc, self.hidden, &self.hc_ffn_norm, &self.hc_ffn_down,
            self.lo_rank, &self.hc_ffn_up, self.eps, nt,
        );
        let logits = matvec_f32_par(&self.router, self.n_experts, self.hidden, &ffn_mix.mixed, nt);
        let (ids, ws) = topk_softmax_rows(&logits, self.n_used);
        let mut dot = 0f32;
        for i in 0..self.hidden { dot += ffn_mix.mixed[i] * self.shexp_gate_inp[i]; }
        let gate = 1.0 / (1.0 + (-dot).exp());
        (ffn_mix.inject, ids, ws, gate)
    }

    /// Combine GPU MoE output with the FFN mHC inject and run `hc_head` mix.
    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_head_after_moe(&self, res: &[f32], inject: &[f32], moe_out: &[f32]) -> Vec<f32> {
        let mut out = res.to_vec();
        mhc_combine(&mut out, moe_out, inject, self.hc, self.hidden);
        mhc_head_mix_par(
            &out, self.hc, self.hidden, &self.head_norm, &self.head_down,
            self.lo_rank, &self.head_up, self.eps, qwen4_threads(),
        )
    }

    pub fn nextn_norm_inputs(&self, token: u32, h_in: &[f32]) -> Result<(Vec<f32>, Vec<f32>), String> {
        let e = self.tok_embd.row(&self.g, token as usize)?;
        let e_norm = rmsnorm(&e, &self.enorm, self.eps);
        let h_norm = rmsnorm(h_in, &self.hnorm, self.eps);
        Ok((e_norm, h_norm))
    }

    /// Host fallback for the draft head (used when no GPU MTP head is loaded).
    #[cfg(feature = "qwen4-mtp")]
    pub fn head_logits(&self, hvec: &[f32]) -> Vec<f32> {
        let nt = qwen4_threads();
        let t = std::time::Instant::now();
        let o = self.out_mat.matvec(&self.g, None, hvec, nt).unwrap_or_default();
        o
    }

    fn dequant_expert(
        &self, e: usize,
    ) -> Result<(std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>, std::sync::Arc<Vec<f32>>), String> {
        let deq = |rm: &RawMat| -> Result<std::sync::Arc<Vec<f32>>, String> {
            let d = rm.data(&self.g)?;
            let off = e * rm.out_dim * rm.row_bytes;
            let slice = &d[off..off + rm.out_dim * rm.row_bytes];
            let mut out = vec![0f32; rm.out_dim * rm.in_dim];
            for r in 0..rm.out_dim {
                dequantize_row(
                    rm.ty,
                    &slice[r * rm.row_bytes..(r + 1) * rm.row_bytes],
                    &mut out[r * rm.in_dim..(r + 1) * rm.in_dim],
                )?;
            }
            Ok(std::sync::Arc::new(out))
        };
        Ok((deq(&self.gate_exps)?, deq(&self.up_exps)?, deq(&self.down_exps)?))
    }

    fn moe(&self, x: &[f32]) -> Result<Vec<f32>, String> {
        let (hidden, ff, n_experts, n_used) = (self.hidden, self.ff, self.n_experts, self.n_used);
        let nt = qwen4_threads();
        let logits = matvec_f32_par(&self.router, n_experts, hidden, x, nt);
        let (ids, ws) = topk_softmax_rows(&logits, n_used);
        // 8 routed experts are independent: one thread each (per-expert dot
        // order stays the single-thread f32 order); accumulate in slot order.
        let parts: Vec<Result<(usize, Vec<f32>), String>> = std::thread::scope(|s| {
            let mut hs = Vec::new();
            for (k, &e) in ids.iter().enumerate() {
                let wk = ws[k];
                hs.push(s.spawn(move || -> Result<(usize, Vec<f32>), String> {
                    let cached = if std::env::var("INF_QWEN4_MTP_EXPERT_CACHE")
                        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
                        .unwrap_or(true)
                    {
                        if !self.expert_cache.lock().unwrap().contains_key(&e) {
                            let w = self.dequant_expert(e)?;
                            self.expert_cache.lock().unwrap().insert(e, w);
                        }
                        Some(self.expert_cache.lock().unwrap().get(&e).unwrap().clone())
                    } else {
                        None
                    };
                    let (gv, d) = if let Some((gw, uw, dw)) = cached {
                        let gv = matvec_f32_par(&gw, ff, hidden, x, 1);
                        let uv = matvec_f32_par(&uw, ff, hidden, x, 1);
                        let mut h = vec![0f32; ff];
                        for j in 0..ff {
                            h[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
                        }
                        (gv, matvec_f32_par(&dw, hidden, ff, &h, 1))
                    } else {
                        let gv = self.gate_exps.matvec(&self.g, Some(e), x, 1)?;
                        let uv = self.up_exps.matvec(&self.g, Some(e), x, 1)?;
                        let mut h = vec![0f32; ff];
                        for j in 0..ff {
                            h[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
                        }
                        let d = self.down_exps.matvec(&self.g, Some(e), &h, 1)?;
                        (gv, d)
                    };
                    let mut acc = vec![0f32; hidden];
                    for i in 0..hidden {
                        acc[i] = wk * d[i];
                    }
                    Ok((k, acc))
                }));
            }
            hs.into_iter()
                .map(|h| {
                    h.join()
                        .map_err(|_| "MTP expert worker panicked".to_string())?
                })
                .collect()
        });
        let mut per: Vec<Vec<f32>> = vec![Vec::new(); ids.len()];
        for p in parts {
            let (k, acc) = p?;
            per[k] = acc;
        }
        let mut out = vec![0f32; hidden];
        for acc in per {
            for i in 0..hidden {
                out[i] += acc[i];
            }
        }
        // Shared expert (f32 regular path) + sigmoid gate.
        let shexp_ff = self.shexp_ff;
        let sg = matvec_f32_par(&self.shexp_gate, shexp_ff, hidden, x, nt);
        let su = matvec_f32_par(&self.shexp_up, shexp_ff, hidden, x, nt);
        let mut sh_h = vec![0f32; shexp_ff];
        for j in 0..shexp_ff {
            sh_h[j] = (sg[j] / (1.0 + (-sg[j]).exp())) * su[j];
        }
        let sh_out = matvec_f32_par(&self.shexp_down, hidden, shexp_ff, &sh_h, nt);
        let mut dot = 0f32;
        for i in 0..hidden {
            dot += x[i] * self.shexp_gate_inp[i];
        }
        let gate = 1.0 / (1.0 + (-dot).exp());
        for i in 0..hidden {
            out[i] += gate * sh_out[i];
        }
        Ok(out)
    }

    /// One MTP block forward at position `pos`.
    ///
    /// `h_in` is the target hidden state of position `pos-1` (first draft of a
    /// round, or verified/accepted catch-up) or the previous MTP residual
    /// (chained draft). `token` is the token at position `pos`. Returns the
    /// final MTP residual and, when `need_logits`, the logits predicting
    /// position `pos+1`.
    pub fn forward(
        &mut self,
        h_in: &[f32],
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<MtpForward, String> {
        let (hidden, hc, eps, lo_rank) = (self.hidden, self.hc, self.eps, self.lo_rank);
        if h_in.len() != hc * hidden {
            return Err(format!(
                "Qwen4Mtp: h_in len {} != hc*hidden {}",
                h_in.len(),
                hc * hidden
            ));
        }
        let nt = qwen4_threads();
        // 1) next-token embedding + nextn norms.
        let e = self.tok_embd.row(&self.g, token as usize)?;
        let e_norm = rmsnorm(&e, &self.enorm, eps);
        // llama.cpp: RMSNorm over hc*hidden=8192 with the [8192] hnorm weight
        // (one RMS across all streams), then reshape [hidden, hc].
        let h_norm = rmsnorm(h_in, &self.hnorm, eps);
        // 2) eh_proj per stream: res[s] = eh_proj @ concat(e_norm, h_norm[s]).
        let mut res = vec![0f32; hc * hidden];
        for s in 0..hc {
            let mut inp = Vec::with_capacity(2 * hidden);
            inp.extend_from_slice(&e_norm);
            inp.extend_from_slice(&h_norm[s * hidden..(s + 1) * hidden]);
            let o = matvec_f32_par(&self.eh_proj, hidden, 2 * hidden, &inp, nt);
            res[s * hidden..(s + 1) * hidden].copy_from_slice(&o);
        }
        // 3) QSA layer: mHC attn read -> QSA attention (own KV/pool) -> combine.
        let attn_mix = mhc_mix_par(
            &res,
            hc,
            hidden,
            &self.hc_attn_norm,
            &self.hc_attn_down,
            lo_rank,
            &self.hc_attn_up,
            eps,
            nt,
        );
        let qsa_shape = QsaAttnShape {
            hidden,
            n_head: self.n_head,
            n_kv: self.n_kv,
            hd: self.hd,
            idx_h: self.q4.indexer_heads as usize,
            idx_dim: self.q4.indexer_key_len as usize,
            kpool: self.q4.kpool as usize,
            top_k: self.q4.indexer_top_k as usize,
            n_rot: self.n_rot,
            theta: self.theta,
            eps,
        };
        let (attn, _sel, _mask, knew, vraw) = qsa_attention_step_hist(
            &attn_mix.mixed,
            pos,
            &self.st.k_hist,
            &self.st.v_hist,
            &mut self.st.pool,
            &QsaAttnWeights {
                wq: &self.attn_q,
                wk: &self.attn_k,
                wv: &self.attn_v,
                wo: &self.attn_o,
                q_norm: &self.q_norm,
                k_norm: &self.k_norm,
                idx_q: &self.idx_q,
                idx_k: &self.idx_k,
                idx_q_norm: &self.idx_q_norm,
                idx_k_norm: &self.idx_k_norm,
            },
            &qsa_shape,
        );
        self.st.k_hist.extend_from_slice(&knew);
        self.st.v_hist.extend_from_slice(&vraw);
        mhc_combine(&mut res, &attn, &attn_mix.inject, hc, hidden);
        // 4) mHC FFN read -> MoE -> combine.
        let ffn_mix = mhc_mix_par(
            &res,
            hc,
            hidden,
            &self.hc_ffn_norm,
            &self.hc_ffn_down,
            lo_rank,
            &self.hc_ffn_up,
            eps,
            nt,
        );
        let moe_out = self.moe(&ffn_mix.mixed)?;
        mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
        // 5) Optional draft head: hc_head mixer -> shared output.weight.
        let hvec = if need_logits {
            let hvec = mhc_head_mix_par(
                &res,
                hc,
                hidden,
                &self.head_norm,
                &self.head_down,
                lo_rank,
                &self.head_up,
                eps,
                nt,
            );
            Some(hvec)
        } else {
            None
        };
        #[cfg(feature = "qwen4-mtp")]
        let (logits, hvec) = (Vec::new(), hvec.unwrap_or_default());
        #[cfg(not(feature = "qwen4-mtp"))]
        let (logits, hvec) = if let Some(hvec) = hvec {
            (self.out_mat.matvec(&self.g, None, &hvec, nt)?, Vec::new())
        } else {
            (Vec::<f32>::new(), Vec::<f32>::new())
        };
        Ok(MtpForward {
            h: res,
            logits,
            #[cfg(feature = "qwen4-mtp")]
            hvec,
        })
    }

    fn snapshot_state(&self) -> MtpState {
        self.st.snapshot()
    }

    fn restore_state(&mut self, s: MtpState) {
        self.st.restore(s);
    }
}

/// Row-parallel f32 matvec wrapper with the same per-row order as the CPU
/// reference (reuses `matvec_rows_par` indirectly through a local copy so the
/// MTP code does not depend on qwen4 control flow).
fn matvec_f32_par(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32], nt: usize) -> Vec<f32> {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(x.len(), in_dim);
    if nt <= 1 || out_dim * in_dim < 2_000_000 || out_dim < 2 {
        let mut out = vec![0f32; out_dim];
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
    let mut out = vec![0f32; out_dim];
    let chunk = out_dim.div_ceil(nt);
    std::thread::scope(|s| {
        for (ci, oc) in out.chunks_mut(chunk).enumerate() {
            let r0 = ci * chunk;
            s.spawn(move || {
                for (k, o) in oc.iter_mut().enumerate() {
                    let r = r0 + k;
                    let row = &w[r * in_dim..(r + 1) * in_dim];
                    let mut acc = 0f32;
                    for i in 0..in_dim {
                        acc += row[i] * x[i];
                    }
                    *o = acc;
                }
            });
        }
    });
    out
}

/// One simulated greedy MTP round: anchor + drafted tokens and the target's
/// own greedy continuation for the same positions.
#[derive(Debug, Clone)]
pub struct MtpRound {
    pub base: usize,
    /// `drafts[0]` is the anchor (target argmax at `base`); `drafts[1..]` are
    /// chained MTP drafts.
    pub drafts: Vec<u32>,
    /// Target greedy tokens at `base..base+drafts.len()` (the ground truth).
    pub target: Vec<u32>,
    /// Length of the accepted prefix (>=1: the anchor always comes from the
    /// target).
    pub accepted: usize,
    pub draft_ms: f64,
}

/// Result of the offline greedy-acceptance simulation.
pub struct MtpEval {
    pub rounds: Vec<MtpRound>,
    pub drafted: usize,
    pub accepted: usize,
    /// Target tokens covered by the simulated rounds (anchor + accepted +
    /// replacement/bonus per round).
    pub covered: usize,
    pub draft_ms: f64,
}

/// Simulate llama.cpp's standalone MTP draft/verify policy against a target
/// greedy trajectory. `hidden[q]` is the target residual after processing
/// token `q` (the MTP `h_nextn` row); `tokens[..prompt_len]` is the prompt and
/// `tokens[prompt_len..]` the target's own greedy continuation. `draft_k` is
/// the number of MTP drafts *after* the anchor (llama.cpp
/// `--spec-draft-n-max`; total drafted tokens per round = `draft_k + 1`).
///
/// The committed MTP state is advanced only over accepted target tokens with
/// `(target h_{q-1}, x_q)`; draft-chain steps run against a scratch copy of the
/// state, mirroring llama.cpp overwriting draft-time MTP cells during verify.
pub fn evaluate_mtp(
    engine: &mut Qwen4Mtp,
    tokens: &[u32],
    hidden: &[Vec<f32>],
    prompt_len: usize,
    draft_k: usize,
    debug: bool,
) -> Result<MtpEval, String> {
    engine.reset();
    if hidden.is_empty() {
        return Err("evaluate_mtp: no target hidden rows (need at least one target head step)".into());
    }
    let hc_hidden = {
        // Check the first hidden row length lazily inside forward; just guard.
        if prompt_len == 0 {
            return Err("evaluate_mtp: empty prompt".into());
        }
        if hidden.len() + 1 < prompt_len {
            return Err(format!(
                "evaluate_mtp: {} hidden rows < prompt {}",
                hidden.len(),
                prompt_len
            ));
        }
        hidden[0].len()
    };
    let zeros = vec![0f32; hc_hidden];
    let total = tokens.len();
    // Catch the MTP layer up over the prompt: position q pairs target h_{q-1}
    // (zeros for q == 0) with prompt[q].
    for q in 0..prompt_len {
        let h = if q == 0 { &zeros } else { &hidden[q - 1] };
        engine.forward(h, tokens[q], q, false)?;
    }
    let mut rounds = Vec::new();
    let (mut drafted, mut accepted, mut draft_ms) = (0usize, 0usize, 0f64);
    let mut p = prompt_len;
    while p < total {
        let remaining = total - p;
        let k_total = (draft_k + 1).min(remaining);
        let committed = engine.snapshot_state();
        let t0 = Instant::now();
        let mut drafts = Vec::with_capacity(k_total);
        // Anchor: target token at p, paired with target hidden h_{p-1}.
        let anchor = tokens[p];
        drafts.push(anchor);
        let mut out = engine.forward(&hidden[p - 1], anchor, p, true)?;
        let mut prev_h = out.h;
        for j in 1..k_total {
            let nt = argmax(&out.logits);
            drafts.push(nt);
            out = engine.forward(&prev_h, nt, p + j, true)?;
            prev_h = out.h;
        }
        let draft_ms_round = t0.elapsed().as_secs_f64() * 1000.0;
        let n_truth = drafts.len().min(total - p);
        let target: Vec<u32> = tokens[p..p + n_truth].to_vec();
        let mut r = 0usize;
        while r < n_truth && drafts[r] == target[r] {
            r += 1;
        }
        if r == 0 {
            // Cannot happen for llama.cpp MTP (anchor is target argmax).
            r = 1;
        }
        // Restore committed state and catch it up over the accepted block plus
        // the target's replacement/bonus token (position p..=p+r), using target
        // hidden rows, exactly like llama.cpp's verify-time MTP catch-up.
        engine.restore_state(committed);
        let catch_end = (p + r).min(total - 1);
        for q in p..=catch_end {
            let h = if q == 0 { &zeros } else { &hidden[q - 1] };
            engine.forward(h, tokens[q], q, false)?;
        }
        drafted += drafts.len();
        accepted += r;
        draft_ms += draft_ms_round;
        if debug {
            eprintln!(
                "[q4-mtp] base={p} drafts={:?} target={:?} accepted={r}/{}",
                drafts,
                target,
                drafts.len()
            );
        }
        rounds.push(MtpRound {
            base: p,
            drafts,
            target,
            accepted: r,
            draft_ms: draft_ms_round,
        });
        p += r + 1;
    }
    Ok(MtpEval {
        rounds,
        drafted,
        accepted,
        covered: p,
        draft_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_global_matches_manual() {
        let x = [1f32, 2.0, 3.0, 4.0];
        let w = [1f32, 1.0, 1.0, 1.0];
        let y = rmsnorm(&x, &w, 0.0);
        let r = 1.0 / (7.5f32).sqrt();
        assert!((y[0] - x[0] * r).abs() < 1e-6);
        assert!((y[3] - x[3] * r).abs() < 1e-6);
    }
}
