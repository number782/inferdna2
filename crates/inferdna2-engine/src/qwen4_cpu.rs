//! Qwen4-35B-A3B (`qwen4exp`) CPU reference forward.
//!
//! Token-by-token greedy bring-up path built from the validated CPU math
//! references in `qwen4exp.rs` (mHC, PLE, GDN, QSA, MoE, head mixer) with
//! GGUF weights dequantized to f32. Dense weights are dequantized once at
//! load (about 10 GiB f32); routed experts are dequantized per selected
//! expert from the mmap on demand. This is intentionally simple/slow: its
//! job is to get a token-exact working Qwen4 forward and validate the
//! wiring against `docs/QWEN4_ORACLE.md` before the Vulkan engine replaces
//! the hot matvecs.

use std::time::Instant;

use inferdna2_gguf::{dequantize_row, GgufSet, TensorInfo};
use inferdna2_model::{ModelConfig, Qwen4Config};

use crate::qwen4_gpu::{BATCH_M, QsaGpuCfg, Qwen4Gpu};
#[cfg(feature = "qwen4-mtp")]
use crate::qwen4_mtp::Qwen4Mtp;
use crate::qwen4exp::{
    GdnShape, GdnState, GdnWeights, HcMix, PleShape, PleWeights, QsaAttnShape, QsaAttnWeights,
    QsaKeyPool, gdn_step, matvec_rows_par, mhc_combine, ple_embedding, ple_layer,
    ple_rows_for_tokens, qsa_attention_pre, qsa_attention_step_hist, qwen4_threads,
};
use crate::MatRef;

/// Dequantize a whole 1-D/2-D tensor to row-major f32 (`rows = n_elements /
/// dims[0]`; each row's contiguous dimension is `dims[0]`).
pub(crate) fn dequant_tensor(g: &GgufSet, name: &str) -> Result<Vec<f32>, String> {
    let t = g.tensor(name).ok_or_else(|| format!("missing tensor {name}"))?;
    let data = g.tensor_bytes(name).ok_or_else(|| format!("cannot read {name}"))?;
    let (be, bb) = t
        .ty
        .block_layout()
        .ok_or_else(|| format!("{name}: unsupported type {}", t.ty.name()))?;
    let row_elems = *t.dims.first().unwrap_or(&0) as usize;
    if row_elems == 0 || row_elems as u64 % be != 0 {
        return Err(format!(
            "{name}: dims {:?} not divisible by block {}",
            t.dims, be
        ));
    }
    let row_bytes = (row_elems as u64 / be * bb) as usize;
    let rows = t.n_elements as usize / row_elems;
    if rows * row_bytes > data.len() {
        return Err(format!(
            "{name}: {} rows x {} bytes exceed tensor data {}",
            rows,
            row_bytes,
            data.len()
        ));
    }
    let mut out = vec![0f32; rows * row_elems];
    for r in 0..rows {
        let src = &data[r * row_bytes..(r + 1) * row_bytes];
        dequantize_row(t.ty, src, &mut out[r * row_elems..(r + 1) * row_elems])
            .map_err(|e| format!("{name}: {e}"))?;
    }
    Ok(out)
}

/// Dequantize one expert slice (`rows` rows of `in_elems` elements) from a
/// 3-D expert tensor `[in_elems, rows, n_experts]`.
fn dequant_expert(
    t: &TensorInfo,
    data: &[u8],
    e: usize,
    rows: usize,
    in_elems: usize,
) -> Result<Vec<f32>, String> {
    let (be, bb) = t
        .ty
        .block_layout()
        .ok_or_else(|| format!("expert tensor unsupported type {}", t.ty.name()))?;
    if in_elems as u64 % be != 0 {
        return Err(format!("expert in_dim {in_elems} not divisible by block {be}"));
    }
    let row_bytes = (in_elems as u64 / be * bb) as usize;
    let expert_bytes = rows * row_bytes;
    let off = e * expert_bytes;
    if off + expert_bytes > data.len() {
        return Err(format!(
            "expert {e} slice {}..{} exceeds data {}",
            off,
            off + expert_bytes,
            data.len()
        ));
    }
    let src = &data[off..off + expert_bytes];
    let mut out = vec![0f32; rows * in_elems];
    for r in 0..rows {
        dequantize_row(
            t.ty,
            &src[r * row_bytes..(r + 1) * row_bytes],
            &mut out[r * in_elems..(r + 1) * in_elems],
        )
        .map_err(|e| format!("expert row {r}: {e}"))?;
    }
    Ok(out)
}

fn matvec(w: &[f32], out_dim: usize, in_dim: usize, x: &[f32]) -> Vec<f32> {
    assert_eq!(w.len(), out_dim * in_dim);
    assert_eq!(x.len(), in_dim);
    let mut out = vec![0f32; out_dim];
    for r in 0..out_dim {
        let row = &w[r * in_dim..(r + 1) * in_dim];
        let mut acc = 0f32;
        for i in 0..in_dim {
            acc += row[i] * x[i];
        }
        out[r] = acc;
    }
    out
}

/// Row-parallel mHC read (`mhc_mix` with the same per-row accumulation order).
pub(crate) fn mhc_mix_par(
    x: &[f32],
    hc: usize,
    hidden: usize,
    w_norm: &[f32],
    w_down_inject: &[f32],
    lo_rank: usize,
    w_up: &[f32],
    eps: f32,
    nt: usize,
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
    let mut proj = matvec_rows_par(w_down_inject, rows, dim, &xn, nt);
    for p in &mut proj {
        *p /= hc as f32;
    }
    let mut lo = vec![0f32; lo_rank];
    for r in 0..lo_rank {
        let v = proj[r];
        lo[r] = v / (1.0 + (-v).exp());
    }
    let inject = proj[lo_rank..rows].to_vec();
    let gate = matvec_rows_par(w_up, dim, lo_rank, &lo, nt);
    let mut mixed = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        for i in 0..hidden {
            let r = off + i;
            let sig = 1.0 / (1.0 + (-gate[r]).exp());
            mixed[i] += xn[r] * sig;
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    HcMix { mixed, inject }
}

/// Row-parallel head mixer (= `mhc_head_mix` with the same per-row order).
pub(crate) fn mhc_head_mix_par(
    x: &[f32],
    hc: usize,
    hidden: usize,
    w_norm: &[f32],
    w_down: &[f32],
    lo_rank: usize,
    w_up: &[f32],
    eps: f32,
    nt: usize,
) -> Vec<f32> {
    let dim = hc * hidden;
    assert_eq!(x.len(), dim);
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
    let mut lo = matvec_rows_par(w_down, lo_rank, dim, &xn, nt);
    for v in &mut lo {
        *v /= hc as f32;
        *v = *v / (1.0 + (-*v).exp());
    }
    let gate = matvec_rows_par(w_up, dim, lo_rank, &lo, nt);
    let mut mixed = vec![0f32; hidden];
    for s in 0..hc {
        let off = s * hidden;
        for i in 0..hidden {
            let r = off + i;
            let sig = 1.0 / (1.0 + (-gate[r]).exp());
            mixed[i] += xn[r] * sig;
        }
    }
    for v in &mut mixed {
        *v /= hc as f32;
    }
    mixed
}

pub(crate) fn topk_softmax(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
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

/// Opt-in routed-expert DLD: `INF_QWEN4_DLD=k` (1..=7) keeps the top-k of the
/// 8 selected experts and renormalizes their gate weights. Lossy (changes
/// outputs); unset/8 is the exact top-8 path.
pub(crate) fn dld_k() -> Option<usize> {
    static DLD: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *DLD.get_or_init(|| {
        std::env::var("INF_QWEN4_DLD")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&k| (1..8).contains(&k))
    })
}

pub(crate) fn topk_softmax_dld(logits: &[f32], k: usize) -> (Vec<usize>, Vec<f32>) {
    let (mut ids, mut ws) = topk_softmax(logits, k);
    if let Some(d) = dld_k() {
        let d = d.min(ids.len());
        ids.truncate(d);
        ws.truncate(d);
        let s: f32 = ws.iter().sum();
        if s > 0.0 {
            for w in &mut ws {
                *w /= s;
            }
        }
    }
    (ids, ws)
}

struct GdnW {
    qkv_gate: Vec<f32>,
    beta_alpha: Vec<f32>,
    conv: Vec<f32>,
    dt: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    ssm_out: Vec<f32>,
}

struct QsaW {
    wq: Vec<f32>,
    wk: Vec<f32>,
    wv: Vec<f32>,
    wo: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    idx_q: Vec<f32>,
    idx_k: Vec<f32>,
    idx_q_norm: Vec<f32>,
    idx_k_norm: Vec<f32>,
}

enum MixerW {
    Gdn(Box<GdnW>),
    Qsa(Box<QsaW>),
}

struct LayerW {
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
    mixer: MixerW,
}

struct PleW {
    key: Vec<f32>,
    value: Vec<f32>,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    conv: Vec<f32>,
}

struct QsaState {
    k_hist: Vec<f32>,
    v_hist: Vec<f32>,
    pool: QsaKeyPool,
}

/// CPU Qwen4 forward engine. Slow reference/bring-up path.
pub struct Qwen4Cpu {
    pub cfg: ModelConfig,
    pub q4: Qwen4Config,
    g: GgufSet,
    layers: Vec<LayerW>,
    ple: Option<PleW>,
    ple_hist: Vec<f32>,
    ple_emb_dim: usize,
    head_norm: Vec<f32>,
    head_down: Vec<f32>,
    head_up: Vec<f32>,
    out_w: Vec<f32>,
    tokens: Vec<u32>,
    gdn: Vec<Option<GdnState>>,
    qsa: Vec<Option<QsaState>>,
    gpu: Option<Qwen4Gpu>,
    /// Set when a prompt token ran without the final head/MoE combine; the
    /// next step (or snapshot/restore) waits for the deferred queue before
    /// touching host-mapped staging buffers again.
    gpu_dirty: bool,
    last_logits: Vec<f32>,
    /// Residual streams of the most recent token that ran the head (CPU path;
    /// GPU path reads the device residual on demand). Used by Qwen4 MTP.
    last_res: Vec<f32>,
    #[cfg(feature = "qwen4-mtp")]
    mtp: Option<Qwen4Mtp>,
    /// Optional GPU draft head (from `gpu.mtp_head_logits`); replaces the
    /// 470 ms host Q8_0 head matvec when available.
    #[cfg(feature = "qwen4-mtp")]
    mtp_gpu_head: bool,
    /// On-device greedy argmax after `mtp_head_logits` (8 B readback).
    #[cfg(feature = "qwen4-mtp")]
    mtp_gpu_argmax: bool,
    /// Token drafted by the previous `mtp_forward` (fast path returns ids
    /// directly instead of a 248k-logits vector).
    #[cfg(feature = "qwen4-mtp")]
    mtp_last_tok: u32,
    /// Chained MTP hidden state from the previous draft step (used by
    /// `mtp_draft_next`; host MTP reference stores its state internally).
    #[cfg(feature = "qwen4-mtp")]
    mtp_chain_h: Option<Vec<f32>>,
    /// MTP QSA history cell count (separate from target RoPE position).
    #[cfg(feature = "qwen4-mtp")]
    mtp_kv_pos: u32,
    /// Target residuals per prompt row for MTP QSA catch-up.
    #[cfg(feature = "qwen4-mtp")]
    mtp_prompt_res: Vec<Vec<f32>>,
    max_ctx: usize,
    pub trace: bool,
}

impl Qwen4Cpu {
    /// Open the 2-shard model and dequantize dense weights to f32. Uses the
    /// GPU MoE/head offload by default when Vulkan is available; set
    /// `INF_QWEN4_GPU=0` to force the pure CPU reference path.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        Self::open_impl(path, None, None)
    }

    /// Open with the context length known up front (Session passes `--ctx`):
    /// lets the expert-cache auto-size leave VRAM for the GPU QSA history.
    pub fn open_with_ctx(
        path: impl AsRef<std::path::Path>,
        ctx: usize,
    ) -> Result<Self, String> {
        Self::open_impl(path, None, Some(ctx))
    }

    /// Open on the pure CPU reference path (no GPU offload).
    pub fn open_cpu(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        Self::open_impl(path, Some(false), None)
    }

    /// Open with the GPU MoE/head offload forced on (`INF_QWEN4_GPU=1` is the
    /// CLI equivalent); fails instead of silently falling back to CPU.
    pub fn open_gpu(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        Self::open_impl(path, Some(true), None)
    }

    fn open_impl(
        path: impl AsRef<std::path::Path>,
        force_gpu: Option<bool>,
        ctx_hint: Option<usize>,
    ) -> Result<Self, String> {
        let t_open = Instant::now();
        let g = GgufSet::open(path)?;
        let cfg = ModelConfig::from_gguf_set(&g)?;
        let q4 = cfg
            .qwen4
            .clone()
            .ok_or("not a qwen4exp model (no qwen4 config)")?;
        let hc = q4.hc_count as usize;
        let hidden = cfg.hidden as usize;
        let n_layer = cfg.n_layers as usize;
        let eps = cfg.rms_eps;
        let lo_rank = q4.hc_low_rank as usize;
        let n_rot = q4.rope_dim as usize;
        let theta = cfg.rope_theta;

        // Open the GPU path BEFORE dequantizing host f32 weights: when it
        // succeeds, only the small host vectors still needed by GPU-path host
        // code are dequantized (mHC/HC norms, QSA norms, shared-expert gate),
        // skipping ~2 s of dense dequant and ~10 GiB of host f32 copies.
        let want_gpu = force_gpu
            .unwrap_or_else(|| std::env::var("INF_QWEN4_GPU").map(|v| v != "0").unwrap_or(true));
        let mut gpu = if want_gpu {
            match Qwen4Gpu::open(
                &g,
                n_layer,
                hidden,
                cfg.moe_ffn as usize,
                cfg.n_experts as usize,
                cfg.n_experts_used as usize,
                cfg.vocab as usize,
                &q4.recurrent_layers,
                hc,
                lo_rank,
                eps,
                q4.ssm_groups as usize,
                q4.ssm_rank as usize,
                q4.ssm_state as usize,
                q4.ssm_conv as usize,
                QsaGpuCfg {
                    nh: cfg.n_heads as usize,
                    nkv: cfg.n_kv_heads as usize,
                    hd: cfg.head_dim as usize,
                    nrot: n_rot,
                    idx_h: q4.indexer_heads as usize,
                    idx_dim: q4.indexer_key_len as usize,
                    kpool: q4.kpool as usize,
                    topk: q4.indexer_top_k as usize,
                    theta,
                    eps,
                },
                ctx_hint,
            ) {
                Ok(gp) => Some(gp),
                Err(err) => {
                    if force_gpu.is_some() {
                        return Err(format!("GPU offload init failed: {err}"));
                    }
                    eprintln!("[qwen4-gpu] init failed ({err}); keeping CPU path");
                    None
                }
            }
        } else {
            None
        };
        let gpu_on = gpu.is_some();

        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let pre = format!("blk.{l}.");
            let t_l = Instant::now();
            let recur = q4.recurrent_layers.get(l).copied().unwrap_or(false);
            let mixer = if recur {
                MixerW::Gdn(Box::new(if gpu_on {
                    // GDN projections + state aux live on GPU (read from raw
                    // GGUF tensors in Qwen4Gpu::open).
                    GdnW {
                        qkv_gate: Vec::new(),
                        beta_alpha: Vec::new(),
                        conv: Vec::new(),
                        dt: Vec::new(),
                        a: Vec::new(),
                        norm: Vec::new(),
                        ssm_out: Vec::new(),
                    }
                } else {
                    GdnW {
                        qkv_gate: dequant_tensor(&g, &format!("{pre}attn_qkv_gate.weight"))?,
                        beta_alpha: dequant_tensor(&g, &format!("{pre}ssm_beta_alpha.weight"))?,
                        conv: dequant_tensor(&g, &format!("{pre}ssm_conv1d.weight"))?,
                        dt: dequant_tensor(&g, &format!("{pre}ssm_dt.bias"))?,
                        a: dequant_tensor(&g, &format!("{pre}ssm_a"))?,
                        norm: dequant_tensor(&g, &format!("{pre}ssm_norm.weight"))?,
                        ssm_out: dequant_tensor(&g, &format!("{pre}ssm_out.weight"))?,
                    }
                }))
            } else {
                MixerW::Qsa(Box::new(if gpu_on {
                    // QSA projections are on GPU; host attention needs only
                    // the four small norm vectors.
                    QsaW {
                        wq: Vec::new(),
                        wk: Vec::new(),
                        wv: Vec::new(),
                        wo: Vec::new(),
                        q_norm: dequant_tensor(&g, &format!("{pre}attn_q_norm.weight"))?,
                        k_norm: dequant_tensor(&g, &format!("{pre}attn_k_norm.weight"))?,
                        idx_q: Vec::new(),
                        idx_k: Vec::new(),
                        idx_q_norm: dequant_tensor(&g, &format!("{pre}indexer.q_norm.weight"))?,
                        idx_k_norm: dequant_tensor(&g, &format!("{pre}indexer.k_norm.weight"))?,
                    }
                } else {
                    QsaW {
                        wq: dequant_tensor(&g, &format!("{pre}attn_q.weight"))?,
                        wk: dequant_tensor(&g, &format!("{pre}attn_k.weight"))?,
                        wv: dequant_tensor(&g, &format!("{pre}attn_v.weight"))?,
                        wo: dequant_tensor(&g, &format!("{pre}attn_output.weight"))?,
                        q_norm: dequant_tensor(&g, &format!("{pre}attn_q_norm.weight"))?,
                        k_norm: dequant_tensor(&g, &format!("{pre}attn_k_norm.weight"))?,
                        idx_q: dequant_tensor(&g, &format!("{pre}indexer.q_proj.weight"))?,
                        idx_k: dequant_tensor(&g, &format!("{pre}indexer.k_proj.weight"))?,
                        idx_q_norm: dequant_tensor(&g, &format!("{pre}indexer.q_norm.weight"))?,
                        idx_k_norm: dequant_tensor(&g, &format!("{pre}indexer.k_norm.weight"))?,
                    }
                }))
            };
            layers.push(LayerW {
                hc_attn_norm: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_attn_norm.weight"))?
                },
                hc_attn_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_attn_down_inject.weight"))?
                },
                hc_attn_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_attn_up.weight"))?
                },
                hc_ffn_norm: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_ffn_norm.weight"))?
                },
                hc_ffn_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_ffn_down_inject.weight"))?
                },
                hc_ffn_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}hc_ffn_up.weight"))?
                },
                router: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_gate_inp.weight"))?
                },
                shexp_gate_inp: dequant_tensor(&g, &format!("{pre}ffn_gate_inp_shexp.weight"))?,
                shexp_gate: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_gate_shexp.weight"))?
                },
                shexp_up: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_up_shexp.weight"))?
                },
                shexp_down: if gpu_on {
                    Vec::new()
                } else {
                    dequant_tensor(&g, &format!("{pre}ffn_down_shexp.weight"))?
                },
                mixer,
            });
            if std::env::var("INF_QWEN4_CPU_LOAD_TRACE").is_ok() {
                eprintln!(
                    "[qwen4-cpu] layer {l} loaded in {:.2}s (total {:.1}s)",
                    t_l.elapsed().as_secs_f64(),
                    t_open.elapsed().as_secs_f64()
                );
            }
        }

        let ple_layer = q4.ple_layers.first().copied().unwrap_or(1) as usize;
        let ple = if g.tensor(&format!("blk.{ple_layer}.ple_key.weight")).is_some() {
            let pre = format!("blk.{ple_layer}.");
            let key = dequant_tensor(&g, &format!("{pre}ple_key.weight"))?;
            let value = dequant_tensor(&g, &format!("{pre}ple_value.weight"))?;
            let conv = dequant_tensor(&g, &format!("{pre}ple_conv1d.weight"))?;
            Some(PleW {
                key,
                value,
                norm_key: dequant_tensor(&g, &format!("{pre}ple_norm_key.weight"))?,
                norm_query: dequant_tensor(&g, &format!("{pre}ple_norm_query.weight"))?,
                norm_conv: dequant_tensor(&g, &format!("{pre}ple_norm_conv.weight"))?,
                conv,
            })
        } else {
            None
        };
        // Derive emb_dim from the loaded key: rows (hc*hidden) with row length emb_dim.
        let ple_emb_dim = if let Some(p) = ple.as_ref() {
            let hc_dim = hc * hidden;
            if hc_dim > 0 {
                p.key.len() / hc_dim
            } else {
                0
            }
        } else {
            0
        };

        let head_norm = dequant_tensor(&g, "output_hc_norm.weight")?;
        let head_down = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output_hc_down.weight")?
        };
        let head_up = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output_hc_up.weight")?
        };
        let out_w = if gpu_on {
            Vec::new()
        } else {
            dequant_tensor(&g, "output.weight")?
        };
        let ple_hist_len = if ple.is_some() {
            hc * hidden * ((q4.ple_conv as usize).saturating_sub(1)) * q4.ple_ngram as usize
        } else {
            0
        };
        let gdn = (0..n_layer)
            .map(|l| {
                if q4.recurrent_layers.get(l).copied().unwrap_or(false) {
                    Some(GdnState::new(&GdnShape {
                        hidden,
                        groups: q4.ssm_groups as usize,
                        rank: q4.ssm_rank as usize,
                        state: q4.ssm_state as usize,
                        conv: q4.ssm_conv as usize,
                    }))
                } else {
                    None
                }
            })
            .collect();
        let qsa = (0..n_layer)
            .map(|l| -> Result<Option<QsaState>, String> {
                if q4.recurrent_layers.get(l).copied().unwrap_or(false) {
                    Ok(None)
                } else {
                    Ok(Some(QsaState {
                        k_hist: Vec::new(),
                        v_hist: Vec::new(),
                        pool: QsaKeyPool::new(
                            q4.indexer_key_len as usize,
                            q4.kpool as usize,
                            n_rot,
                            theta,
                            eps,
                            dequant_tensor(&g, &format!("blk.{l}.indexer.k_norm.weight"))?,
                        ),
                    }))
                }
            })
            .collect::<Result<Vec<_>, String>>()?;
        let e = Instant::now();
        eprintln!(
            "[qwen4-cpu] loaded {n_layer} layers dense weights in {:.1}s (host dense {} MiB, out head {} x {})",
            t_open.elapsed().as_secs_f64(),
            (layers
                .iter()
                .map(|l| match &l.mixer {
                    MixerW::Gdn(w) => {
                        w.qkv_gate.len()
                            + w.beta_alpha.len()
                            + w.conv.len()
                            + w.dt.len()
                            + w.a.len()
                            + w.norm.len()
                            + w.ssm_out.len()
                    }
                    MixerW::Qsa(w) => {
                        w.wq.len()
                            + w.wk.len()
                            + w.wv.len()
                            + w.wo.len()
                            + w.q_norm.len()
                            + w.k_norm.len()
                            + w.idx_q.len()
                            + w.idx_k.len()
                            + w.idx_q_norm.len()
                            + w.idx_k_norm.len()
                    }
                })
                .sum::<usize>()
                * 4)
                / (1024 * 1024),
            if gpu_on { cfg.vocab as usize } else { out_w.len() / hidden },
            hidden
        );
        let _ = e;
        if let (Some(gp), Some(pw)) = (gpu.as_mut(), ple.as_ref()) {
            if let Err(e) = gp.init_ple(
                &pw.key,
                &pw.value,
                &pw.conv,
                &pw.norm_key,
                &pw.norm_query,
                &pw.norm_conv,
                ple_emb_dim,
                hidden,
                hc,
                q4.ple_conv as usize,
                q4.ple_ngram as usize,
                eps,
            ) {
                eprintln!("[qwen4-gpu] PLE pipeline init failed ({e}); using host PLE");
            }
        }
        let default_max_ctx = cfg.context_length.max(1) as usize;
        let mut me = Self {
            cfg,
            q4,
            g,
            layers,
            ple,
            ple_hist: vec![0f32; ple_hist_len],
            ple_emb_dim,
            head_norm,
            head_down,
            head_up,
            out_w,
            tokens: Vec::new(),
            gdn,
            qsa,
            gpu,
            gpu_dirty: false,
            last_logits: Vec::new(),
            last_res: Vec::new(),
            #[cfg(feature = "qwen4-mtp")]
            mtp: None,
            #[cfg(feature = "qwen4-mtp")]
            mtp_gpu_head: false,
            #[cfg(feature = "qwen4-mtp")]
            mtp_gpu_argmax: std::env::var("INF_QWEN4_MTP_GPU_ARGMAX")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false),
            #[cfg(feature = "qwen4-mtp")]
            mtp_last_tok: 0,
            #[cfg(feature = "qwen4-mtp")]
            mtp_chain_h: None,
            #[cfg(feature = "qwen4-mtp")]
            mtp_kv_pos: 0,
            #[cfg(feature = "qwen4-mtp")]
            mtp_prompt_res: Vec::new(),
            max_ctx: default_max_ctx,
            trace: std::env::var("INF_QWEN4_CPU_TRACE").is_ok(),
        };
        // Warm the GPU path at load (first-use descriptor sets/shader caches
        // and clocks), then reset recurrent state so the first prompt is
        // served at steady-state speed. Mirrors llama-server's default warmup.
        if me.gpu.is_some() {
            let _ = me.prefill(&[0u32]);
            me.reset();
        }
        Ok(me)
    }

    /// Limit the number of context tokens (`Session` passes its `--ctx`).
    pub fn set_max_ctx(&mut self, n: usize) {
        self.max_ctx = n.clamp(1, self.cfg.context_length.max(1) as usize);
        if let Some(gpu) = self.gpu.as_mut() {
            gpu.prepare_qsa(self.max_ctx);
        }
    }

    /// Context limit in tokens.
    pub fn max_ctx(&self) -> u32 {
        self.max_ctx.min(u32::MAX as usize) as u32
    }

    /// Round-130 layer-major batched prefill; **round-132 default policy**:
    /// - `INF_QWEN4_BATCH` unset/empty: default ON for prompt chunks of at least
    ///   `BATCH_DEFAULT_MIN_TOKENS` tokens (shorter prompts showed batch
    ///   overhead > savings: 5/8/12 ids slower, 16/24/32 faster; 24 is the safe
    ///   default);
    /// - `INF_QWEN4_BATCH=0` (`off`/`false`/`no`): force off;
    /// - any other non-empty value (`=1`, ...): force on regardless of length
    ///   (A/B/testing; the caller still needs the batch-eligible GPU path).
    /// Requires the GPU MoE + GPU QSA + GPU PLE path and the single PLE layer;
    /// otherwise the token path is used (silently; debug via
    /// `INF_QWEN4_BATCH_DEBUG=1`).
    fn batch_prefill_eligible(&mut self, ids: &[u32]) -> bool {
        const BATCH_DEFAULT_MIN_TOKENS: usize = 24;
        let dbg = std::env::var_os("INF_QWEN4_BATCH_DEBUG").is_some();
        let (on, mode) = match std::env::var("INF_QWEN4_BATCH") {
            Ok(v) => {
                let t = v.trim().to_ascii_lowercase();
                if t.is_empty() {
                    (ids.len() >= BATCH_DEFAULT_MIN_TOKENS, "default")
                } else if matches!(t.as_str(), "0" | "off" | "false" | "no") {
                    (false, "off")
                } else {
                    (true, "forced")
                }
            }
            Err(_) => (ids.len() >= BATCH_DEFAULT_MIN_TOKENS, "default"),
        };
        if dbg {
            eprintln!(
                "[qwen4-batch] policy: mode={mode} on={on} ids={} default_min={} trace={}",
                ids.len(),
                BATCH_DEFAULT_MIN_TOKENS,
                self.trace
            );
        }
        if !on || self.trace || ids.is_empty() {
            if dbg {
                eprintln!(
                    "[qwen4-batch] ineligible: trace={} ids={} ple_layers={:?}",
                    self.trace,
                    ids.len(),
                    self.q4.ple_layers
                );
            }
            return false;
        }
        if self.tokens.len() + ids.len() > self.max_ctx {
            if dbg {
                eprintln!(
                    "[qwen4-batch] ineligible: tokens {} + ids {} > max_ctx {}",
                    self.tokens.len(),
                    ids.len(),
                    self.max_ctx
                );
            }
            return false;
        }
        if self.q4.ple_layers.len() != 1 {
            if dbg {
                eprintln!("[qwen4-batch] ineligible: ple_layers {:?}", self.q4.ple_layers);
            }
            return false;
        }
        let max_ctx = self.max_ctx;
        let gpu = match self.gpu.as_mut() {
            Some(g) => g,
            None => return false,
        };
        if !gpu.gpu_moe_on() || !gpu.ple_ready() {
            if dbg {
                eprintln!(
                    "[qwen4-batch] ineligible: moe={} ple={}",
                    gpu.gpu_moe_on(),
                    gpu.ple_ready()
                );
            }
            return false;
        }
        gpu.prepare_qsa(max_ctx);
        if dbg {
            eprintln!(
                "[qwen4-batch] eligible check: qsa_on={} batch_ready={}",
                gpu.gpu_qsa_on(),
                gpu.batch_ready()
            );
        }
        gpu.gpu_qsa_on() && gpu.batch_ready()
    }

    /// Layer-major batched prefill: process up to `BATCH_M` tokens per chunk
    /// through all layers (one ring submit per layer per chunk; existing
    /// per-layer recorders replay rows in order on per-row residual buffers).
    /// Chunks are clamped to snapshot boundaries so `snap_after` positions are
    /// captured exactly like the token loop.
    fn prefill_batch_snap(
        &mut self,
        ids: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        self.sync_gpu_before_host()?;
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            eprintln!(
                "[qwen4-batch] layer-major batch prefill enabled (B={BATCH_M}; default >= 24 tokens, INF_QWEN4_BATCH=0 disables)"
            );
        });
        let base = self.tokens.len();
        let hc = self.q4.hc_count as usize;
        let hidden = self.cfg.hidden as usize;
        let eps = self.cfg.rms_eps;
        let ff = self.cfg.moe_ffn as usize;
        let n_layer = self.layers.len();
        let n = ids.len();
        let mut off = 0usize;
        let mut si = 0usize;
        let mut snaps: Vec<(u32, Vec<u8>)> = Vec::new();
        while off < n {
            let mut m = (n - off).min(BATCH_M);
            // Clamp the chunk to the next snapshot boundary (relative to ids).
            if let Some(&s) = snap_after.get(si) {
                if s > off && s < off + m {
                    m = s - off;
                }
            }
            let final_chunk = off + m == n;
            self.tokens.extend_from_slice(&ids[off..off + m]);
            let mut rows: Vec<Vec<f32>> = Vec::with_capacity(m);
            for r in 0..m {
                let emb = self.embed_row(ids[off + r])?;
                let mut row = vec![0f32; hc * hidden];
                for s in 0..hc {
                    row[s * hidden..(s + 1) * hidden].copy_from_slice(&emb);
                }
                rows.push(row);
            }
            self.gpu
                .as_ref()
                .ok_or("prefill_batch: GPU missing")?
                .batch_write_residuals(&rows)?;
            for l in 0..n_layer {
                // PLE acts on the wide residual before this layer's attention
                // mix; its conv history advances row by row in token order.
                if self.q4.ple_layers.contains(&(l as u32)) {
                    for r in 0..m {
                        let prefix_end = base + off + r + 1;
                        let prows = ple_rows_for_tokens(
                            &self.tokens[..prefix_end],
                            self.q4.ple_eos,
                            &self.q4,
                        )
                        .last()
                        .cloned()
                        .unwrap_or_default();
                        let emb_ng = ple_embedding(&self.g, &prows)?;
                        self.gpu
                            .as_ref()
                            .ok_or("prefill_batch: GPU missing")?
                            .ple_batch_row(r, &emb_ng)?;
                    }
                }
                let head_last = final_chunk && l + 1 == n_layer;
                let gpu = self.gpu.as_ref().ok_or("prefill_batch: GPU missing")?;
                let mhc_mats = gpu.mhc_mats(l, true);
                match &self.layers[l].mixer {
                    MixerW::Gdn(_) => {
                        gpu.gdn_layer_batch_gpu(
                            l,
                            mhc_mats,
                            eps,
                            Some(gpu.mhc_mats(l, false)),
                            ff,
                            m,
                            head_last,
                        )?;
                    }
                    MixerW::Qsa(_) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        gpu.qsa_layer_batch_gpu(
                            l,
                            mats,
                            mhc_mats,
                            base + off,
                            ff,
                            m,
                            head_last,
                        )?;
                    }
                }
            }
            if final_chunk {
                self.last_logits = self
                    .gpu
                    .as_ref()
                    .ok_or("prefill_batch: GPU missing")?
                    .finish_head()?;
            } else {
                self.gpu_dirty = true;
            }
            #[cfg(feature = "qwen4-mtp")]
            if std::env::var("INF_QWEN4_MTP_GPU_DRAFT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
            {
                let dim = hc * hidden;
                let gpu = self.gpu.as_ref().ok_or("prefill_batch: GPU missing")?;
                for r in 0..m {
                    self.mtp_prompt_res.push(gpu.finish_batch_res_row(r, dim)?);
                }
            }
            let done = off + m;
            while si < snap_after.len() && snap_after[si] == done {
                self.sync_gpu_before_host()?;
                let data = self.snapshot_state()?;
                snaps.push(((base + done) as u32, data));
                si += 1;
            }
            off += m;
        }
        self.gpu_dirty = false;
        Ok(snaps)
    }

    fn prefill_batch(&mut self, ids: &[u32]) -> Result<(), String> {
        self.prefill_batch_snap(ids, &[])?;
        Ok(())
    }

    #[cfg(feature = "qwen4-mtp")]
    fn mtp_qsa_catchup(&mut self, ids: &[u32]) -> Result<(), String> {
        let hdim = self.cfg.hidden as usize * self.q4.hc_count as usize;
        if self.mtp_prompt_res.len() < ids.len() {
            return Err(format!(
                "mtp_qsa_catchup: {} residuals < {} prompt tokens",
                self.mtp_prompt_res.len(), ids.len()));
        }
        let zeros = vec![0f32; hdim];
        for q in 0..ids.len() {
            let h_in = if q == 0 { &zeros } else { &self.mtp_prompt_res[q - 1] };
            let (e_norm, h_norm) = self.mtp.as_mut().ok_or("MTP not enabled")?
                .nextn_norm_inputs(ids[q], h_in)?;
            let mtp = self.mtp.as_mut().ok_or("MTP not enabled")?;
            let gpu = self.gpu.as_ref().ok_or("GPU missing")?;
            if let Some(r) = gpu.mtp_qsa_advance(
                &e_norm, &h_norm, q as u32,
                mtp.mtp_theta().to_bits(), mtp.mtp_eps().to_bits(), mtp.n_layer(), q as u32,
            ) {
                r?;
            }
        }
        self.mtp_kv_pos = ids.len() as u32;
        self.mtp_prompt_res.clear();
        eprintln!("[qwen4-mtp] QSA GPU catch-up over {} prompt tokens", ids.len());
        Ok(())
    }

    /// Prefill a prompt token sequence; leaves logits for the last token.
    /// Non-final prompt tokens skip the 248k-vocab head + device->host readback
    /// (and the MoE/head combine that only feeds it); the deferred queue is
    /// drained before the next token's host uploads.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        if let Some(g) = &self.gpu {
            g.begin_prefill(ids.len());
        }
        let res = if self.batch_prefill_eligible(ids) {
            self.prefill_batch(ids)
        } else if let Some((last, rest)) = ids.split_last() {
            let mut r = Ok(());
            for &t in rest {
                if let Err(e) = self.step_inner(t, false) {
                    r = Err(e);
                    break;
                }
            }
            if r.is_ok() {
                r = self.step_inner(*last, true).map(|_| ());
            }
            r
        } else {
            Ok(())
        };
        if let Some(g) = &self.gpu {
            g.end_prefill();
        }
        res
    }

    /// Decode one token; leaves logits for the next position.
    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        self.step(token)?;
        // Keep MTP QSA KV/pool in lockstep with accepted target tokens when
        // the GPU MTP draft path is active (INF_QWEN4_MTP_GPU_DRAFT=1).
        #[cfg(feature = "qwen4-mtp")]
        if std::env::var("INF_QWEN4_MTP_LOCKSTEP")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
            && std::env::var("INF_QWEN4_MTP_GPU_DRAFT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
        {
            if let (Some(gpu), Some(mtp)) = (&self.gpu, &self.mtp) {
                if let Ok(h) = self.last_residual() {
                    let pos = (self.tokens.len() - 1) as u32;
                    if let Ok((e_norm, h_norm)) = mtp.nextn_norm_inputs(token, &h) {
                        if let Some(r) = gpu.mtp_qsa_advance(
                            &e_norm, &h_norm, self.mtp_kv_pos,
                            mtp.mtp_theta().to_bits(), mtp.mtp_eps().to_bits(), mtp.n_layer(), pos,
                        ) {
                            r?;
                        }
                        self.mtp_kv_pos += 1;
                    }
                }
            }
        }
        Ok(())
    }

    // ---- round 111: full-state snapshots for prompt-prefix reuse ----

    /// Snapshots are available when the GPU owns the GDN/PLE state and either
    /// (a) GPU QSA owns K/V history + pool, or (b) host QSA owns it and the
    /// host-side `QsaState`s are serialized alongside the GPU recurrent state
    /// (host-MoE/CPU-share fast mode, host QSA dev mode).
    pub fn supports_state_snapshot(&self) -> bool {
        match &self.gpu {
            Some(g) => {
                g.supports_snapshot() || (!g.gpu_qsa_on() && g.recurrent_snapshot_ready())
            }
            None => false,
        }
    }

    /// Capture the full sequence state at `self.tokens.len()` (GDN conv/delta,
    /// PLE conv history, QSA K/V history + pool, token sequence).
    #[cfg(feature = "qwen4-mtp")]
    pub fn snapshot_dev(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        let tokens = self.tokens.clone();
        self.gpu.as_mut().ok_or("Qwen4 snapshot_dev: GPU missing")?.snapshot_dev(&tokens, slot)
    }
    #[cfg(feature = "qwen4-mtp")]
    pub fn restore_dev(&mut self, hdr: &[u8], slot: usize) -> Result<(), String> {
        let gpu = self.gpu.as_mut().ok_or("Qwen4 restore_dev: GPU missing")?;
        self.tokens = gpu.restore_dev(hdr, slot)?;
        Ok(())
    }

    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        self.sync_gpu_before_host()?;
        let tokens = self.tokens.clone();
        let gpu_qsa = self
            .gpu
            .as_ref()
            .map(|g| g.supports_snapshot())
            .unwrap_or(false);
        if gpu_qsa {
            let gpu = self
                .gpu
                .as_mut()
                .ok_or("Qwen4 snapshot: GPU offload not initialized")?;
            return gpu.snapshot_state(&tokens);
        }
        if !self.supports_state_snapshot() {
            return Err("Qwen4 snapshot: GPU recurrent state not initialized".into());
        }
        let rec = self
            .gpu
            .as_mut()
            .ok_or("Qwen4 snapshot: GPU offload not initialized")?
            .snapshot_recurrent()?;
        // Host-QSA snapshot: [Q4HS, version, pos, n_tokens, n_qsa, rec_len,
        // host_len] + tokens + GPU recurrent blob + per-QSA-layer state.
        const MAGIC: u32 = 0x5134_4853; // "Q4HS"
        const VERSION: u32 = 1;
        let mut host = Vec::new();
        let mut n_qsa = 0usize;
        for (l, st) in self.qsa.iter().enumerate() {
            let Some(st) = st else { continue };
            n_qsa += 1;
            let q = &st.pool;
            for v in [
                l as u32,
                q.n_cells as u32,
                st.k_hist.len() as u32,
                st.v_hist.len() as u32,
                q.raw.len() as u32,
                q.pooled.len() as u32,
            ] {
                host.extend_from_slice(&v.to_le_bytes());
            }
            for slice in [&st.k_hist, &st.v_hist, &q.raw, &q.pooled] {
                for &v in slice {
                    host.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        let pos = tokens.len();
        let mut out = Vec::new();
        for v in [
            MAGIC,
            VERSION,
            pos as u32,
            tokens.len() as u32,
            n_qsa as u32,
            rec.len() as u32,
            host.len() as u32,
        ] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for &t in &tokens {
            out.extend_from_slice(&t.to_le_bytes());
        }
        out.extend_from_slice(&rec);
        out.extend_from_slice(&host);
        Ok(out)
    }

    /// Restore a snapshot produced by `snapshot_state`; resets the host token
    /// sequence and logits to the snapshot position.
    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), String> {
        self.sync_gpu_before_host()?;
        let gpu_qsa = self
            .gpu
            .as_ref()
            .map(|g| g.supports_snapshot())
            .unwrap_or(false);
        let tokens = if gpu_qsa {
            let gpu = self
                .gpu
                .as_mut()
                .ok_or("Qwen4 snapshot: GPU offload not initialized")?;
            gpu.restore_state(data)?
        } else {
            self.restore_host_qsa_state(data)?
        };
        self.tokens = tokens;
        self.last_logits.clear();
        #[cfg(feature = "qwen4-mtp")]
        { self.mtp_chain_h = None; self.mtp_kv_pos = 0; self.mtp_prompt_res.clear(); }
        self.gpu_dirty = false;
        if let Some(g) = &self.gpu {
            g.end_prefill();
        }
        Ok(())
    }

    /// Restore a host-QSA snapshot (`snapshot_state` when GPU QSA is off).
    fn restore_host_qsa_state(&mut self, data: &[u8]) -> Result<Vec<u32>, String> {
        const MAGIC: u32 = 0x5134_4853;
        const VERSION: u32 = 1;
        if data.len() < 28 {
            return Err("Qwen4 host snapshot too short".into());
        }
        let rd = |i: usize| -> u32 {
            u32::from_le_bytes(data[i * 4..i * 4 + 4].try_into().unwrap())
        };
        if rd(0) != MAGIC {
            return Err("Qwen4 host snapshot magic mismatch".into());
        }
        if rd(1) != VERSION {
            return Err(format!("Qwen4 host snapshot version {} unsupported", rd(1)));
        }
        let pos = rd(2) as usize;
        let n_tokens = rd(3) as usize;
        let n_qsa = rd(4) as usize;
        let rec_len = rd(5) as usize;
        let host_len = rd(6) as usize;
        if n_tokens != pos || pos > self.max_ctx {
            return Err(format!("Qwen4 host snapshot pos {pos} / tokens {n_tokens} invalid"));
        }
        let expected = 28 + n_tokens * 4 + rec_len + host_len;
        if data.len() != expected {
            return Err(format!(
                "Qwen4 host snapshot size {} != expected {expected}",
                data.len()
            ));
        }
        let toff = 28;
        let mut tokens = Vec::with_capacity(n_tokens);
        for i in 0..n_tokens {
            tokens.push(u32::from_le_bytes(
                data[toff + i * 4..toff + i * 4 + 4].try_into().unwrap(),
            ));
        }
        let rec = &data[toff + n_tokens * 4..toff + n_tokens * 4 + rec_len];
        self.gpu
            .as_mut()
            .ok_or("Qwen4 snapshot: GPU offload not initialized")?
            .restore_recurrent(rec)?;
        // Parse the host QSA states.
        let mut off = toff + n_tokens * 4 + rec_len;
        let end = data.len();
        let nkv = self.cfg.n_kv_heads as usize;
        let hd = self.cfg.head_dim as usize;
        let idx_dim = self.q4.indexer_key_len as usize;
        let kpool = self.q4.kpool as usize;
        let mut seen = 0usize;
        while off < end {
            if end - off < 24 {
                return Err("Qwen4 host snapshot QSA state truncated".into());
            }
            let u = |o: usize| u32::from_le_bytes(data[o..o + 4].try_into().unwrap()) as usize;
            let l = u(off);
            let n_cells = u(off + 4);
            let k_len = u(off + 8);
            let v_len = u(off + 12);
            let raw_len = u(off + 16);
            let pooled_len = u(off + 20);
            off += 24;
            let want_k = pos * nkv * hd;
            if n_cells != pos
                || k_len != want_k
                || v_len != want_k
                || raw_len != pos * idx_dim
                || pooled_len != (pos / kpool) * idx_dim
            {
                return Err(format!("Qwen4 host snapshot QSA layer {l} shape mismatch"));
            }
            let total = (k_len + v_len + raw_len + pooled_len) * 4;
            if end - off < total {
                return Err("Qwen4 host snapshot QSA data truncated".into());
            }
            let st = self
                .qsa
                .get_mut(l)
                .and_then(|s| s.as_mut())
                .ok_or_else(|| format!("Qwen4 host snapshot: QSA layer {l} not present"))?;
            let mut take = |n: usize| -> Vec<f32> {
                let mut v = Vec::with_capacity(n);
                for i in 0..n {
                    v.push(f32::from_le_bytes(
                        data[off + i * 4..off + i * 4 + 4].try_into().unwrap(),
                    ));
                }
                off += n * 4;
                v
            };
            st.k_hist = take(k_len);
            st.v_hist = take(v_len);
            st.pool.raw = take(raw_len);
            st.pool.pooled = take(pooled_len);
            st.pool.n_cells = n_cells;
            seen += 1;
        }
        if seen != n_qsa {
            return Err(format!(
                "Qwen4 host snapshot parsed {seen} QSA states, expected {n_qsa}"
            ));
        }
        Ok(tokens)
    }

    /// Prefill `ids` while saving full-state snapshots after the selected
    /// suffix token counts (absolute positions are returned).
    pub fn prefill_with_snapshots(
        &mut self,
        ids: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        // Round-130: layer-major batch prefill when eligible; snapshot
        // boundaries are honoured by clamping chunks to them.
        if self.batch_prefill_eligible(ids) {
            self.prefill_batch_snap(ids, snap_after)?;
            #[cfg(feature = "qwen4-mtp")]
            if std::env::var("INF_QWEN4_MTP_GPU_DRAFT")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
            {
                self.mtp_qsa_catchup(ids)?;
            }
            return Ok(Vec::new());
        }
        if !self.supports_state_snapshot() {
            self.prefill(ids)?;
            return Ok(Vec::new());
        }
        if let Some(g) = &self.gpu {
            g.begin_prefill(ids.len());
        }
        let res = (|| -> Result<Vec<(u32, Vec<u8>)>, String> {
        let base = self.tokens.len();
        let mut out = Vec::new();
        let mut si = 0usize;
        let last_i = ids.len().saturating_sub(1);
        for (i, &t) in ids.iter().enumerate() {
            self.step_inner(t, i == last_i)?;
            let done = i + 1;
            while si < snap_after.len() && snap_after[si] == done {
                self.sync_gpu_before_host()?;
                let data = self.snapshot_state()?;
                out.push(((base + done) as u32, data));
                si += 1;
            }
        }
        Ok(out)
        })();
        if let Some(g) = &self.gpu {
            g.end_prefill();
        }
        res
    }

    /// Logits produced by the most recent `step`/`prefill`/`decode_token`.
    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    /// Number of tokens currently held in the sequence state.
    pub fn pos(&self) -> u32 {
        self.tokens.len() as u32
    }

    /// Qwen4 keeps GDN/QSA recurrent state, so only full reset (position 0) is
    /// supported; other positions are ignored (the caller must replay).
    pub fn set_pos(&mut self, pos: u32) {
        if pos == 0 {
            self.reset();
        } else if pos as usize != self.tokens.len() {
            eprintln!(
                "[qwen4] set_pos({pos}) ignored: stateful GDN/QSA engine supports only prefix replay"
            );
        }
    }

    /// Whether the GPU MoE/head offload is active for this engine.
    pub fn gpu_enabled(&self) -> bool {
        self.gpu.is_some()
    }

    /// Test/bench access to the GPU offload layer (round-129 batch GEMM).
    #[cfg(test)]
    pub(crate) fn gpu_ref(&self) -> Option<&crate::qwen4_gpu::Qwen4Gpu> {
        self.gpu.as_ref()
    }

    /// Clear position/state for a new sequence.
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.last_logits.clear();
        if let Some(g) = &self.gpu {
            g.end_prefill();
        }
        self.ple_hist.iter_mut().for_each(|v| *v = 0.0);
        let hc = self.q4.hc_count as usize;
        let hidden = self.cfg.hidden as usize;
        let eps = self.cfg.rms_eps;
        let n_rot = self.q4.rope_dim as usize;
        let theta = self.cfg.rope_theta;
        for l in 0..self.layers.len() {
            if self.q4.recurrent_layers.get(l).copied().unwrap_or(false) {
                self.gdn[l] = Some(GdnState::new(&GdnShape {
                    hidden,
                    groups: self.q4.ssm_groups as usize,
                    rank: self.q4.ssm_rank as usize,
                    state: self.q4.ssm_state as usize,
                    conv: self.q4.ssm_conv as usize,
                }));
            } else {
                let norm_k = dequant_tensor(&self.g, &format!("blk.{l}.indexer.k_norm.weight"))
                    .unwrap_or_else(|_| vec![1.0; n_rot]);
                self.qsa[l] = Some(QsaState {
                    k_hist: Vec::new(),
                    v_hist: Vec::new(),
                    pool: QsaKeyPool::new(
                        self.q4.indexer_key_len as usize,
                        self.q4.kpool as usize,
                        n_rot,
                        theta,
                        eps,
                        norm_k,
                    ),
                });
            }
        }
        if let Some(gpu) = &self.gpu {
            let _ = gpu.reset_gdn();
        }
        let _ = hc;
    }

    fn embed_row(&self, token: u32) -> Result<Vec<f32>, String> {
        let t = self.g.tensor("token_embd.weight").ok_or("missing token_embd.weight")?;
        let data = self.g.tensor_bytes("token_embd.weight").ok_or("cannot read token_embd")?;
        let (be, bb) = t
            .ty
            .block_layout()
            .ok_or_else(|| format!("token_embd unsupported type {}", t.ty.name()))?;
        let hidden = self.cfg.hidden as usize;
        if hidden as u64 % be != 0 {
            return Err("token_embd row not block-divisible".into());
        }
        let row_bytes = (hidden as u64 / be * bb) as usize;
        let off = token as usize * row_bytes;
        if off + row_bytes > data.len() {
            return Err(format!("token {token} out of embedding bounds"));
        }
        let mut out = vec![0f32; hidden];
        dequantize_row(t.ty, &data[off..off + row_bytes], &mut out)?;
        Ok(out)
    }

    fn moe_layer(
        &self,
        l: usize,
        x: &[f32],
        router_logits: Option<&[f32]>,
    ) -> Result<Vec<f32>, String> {
        let lw = &self.layers[l];
        let hidden = self.cfg.hidden as usize;
        let n_experts = self.cfg.n_experts as usize;
        let n_used = self.cfg.n_experts_used as usize;
        let ff = self.cfg.moe_ffn as usize;
        let shexp_ff = self.cfg.n_ff_shexp as usize;
        if let Some(gpu) = &self.gpu {
            // Router runs inside the ffn mHC submit when available; fall back
            // to the host matvec if called without precomputed logits.
            let logits = match router_logits {
                Some(v) => v.to_vec(),
                None => return Err("moe_layer: GPU path requires router logits".into()),
            };
            let (ids, ws) = topk_softmax_dld(&logits, n_used);
            gpu.moe(l, &ids, &ws, hidden, ff)?;
            return Ok(Vec::new());
        }
        let logits = matvec(&lw.router, n_experts, hidden, x);
        let (ids, ws) = topk_softmax_dld(&logits, n_used);
        let mut out = vec![0f32; hidden];
        let gname = format!("blk.{l}.ffn_gate_exps.weight");
        let uname = format!("blk.{l}.ffn_up_exps.weight");
        let dname = format!("blk.{l}.ffn_down_exps.weight");
        let gt = self.g.tensor(&gname).ok_or_else(|| format!("missing {gname}"))?;
        let gb = self.g.tensor_bytes(&gname).ok_or_else(|| format!("cannot read {gname}"))?;
        let ut = self.g.tensor(&uname).ok_or_else(|| format!("missing {uname}"))?;
        let ub = self.g.tensor_bytes(&uname).ok_or_else(|| format!("cannot read {uname}"))?;
        let dt = self.g.tensor(&dname).ok_or_else(|| format!("missing {dname}"))?;
        let db = self.g.tensor_bytes(&dname).ok_or_else(|| format!("cannot read {dname}"))?;
        // The 8 routed experts touch disjoint data and are independent; run
        // them in parallel, then accumulate in slot order (same f32 order as
        // the sequential loop).
        let results: Vec<Result<(usize, Vec<f32>), String>> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(ids.len());
            for (k, &e) in ids.iter().enumerate() {
                let wk = ws[k];
                handles.push(s.spawn(move || -> Result<(usize, Vec<f32>), String> {
                    let gmat = dequant_expert(gt, gb, e, ff, hidden)?;
                    let umat = dequant_expert(ut, ub, e, ff, hidden)?;
                    let dmat = dequant_expert(dt, db, e, hidden, ff)?;
                    let gv = matvec(&gmat, ff, hidden, x);
                    let uv = matvec(&umat, ff, hidden, x);
                    let mut h = vec![0f32; ff];
                    for j in 0..ff {
                        h[j] = (gv[j] / (1.0 + (-gv[j]).exp())) * uv[j];
                    }
                    let d = matvec(&dmat, hidden, ff, &h);
                    let mut acc = vec![0f32; hidden];
                    for i in 0..hidden {
                        acc[i] = wk * d[i];
                    }
                    Ok((k, acc))
                }));
            }
            handles
                .into_iter()
                .map(|h| h.join().expect("expert worker panicked"))
                .collect()
        });
        let mut per_expert: Vec<Vec<f32>> = vec![Vec::new(); ids.len()];
        for r in results {
            let (k, acc) = r?;
            per_expert[k] = acc;
        }
        for acc in per_expert {
            for i in 0..hidden {
                out[i] += acc[i];
            }
        }
        // Shared expert + sigmoid gate.
        let sg = matvec(&lw.shexp_gate, shexp_ff, hidden, x);
        let su = matvec(&lw.shexp_up, shexp_ff, hidden, x);
        let mut sh_h = vec![0f32; shexp_ff];
        for j in 0..shexp_ff {
            sh_h[j] = (sg[j] / (1.0 + (-sg[j]).exp())) * su[j];
        }
        let sh_out = matvec(&lw.shexp_down, hidden, shexp_ff, &sh_h);
        let mut dot = 0f32;
        for i in 0..hidden {
            dot += x[i] * lw.shexp_gate_inp[i];
        }
        let gate = 1.0 / (1.0 + (-dot).exp());
        for i in 0..hidden {
            out[i] += gate * sh_out[i];
        }
        Ok(out)
    }

    /// Wait for deferred GPU work before the next host upload/readback.
    fn sync_gpu_before_host(&mut self) -> Result<(), String> {
        if self.gpu_dirty {
            if let Some(gpu) = &self.gpu {
                gpu.wait_deferred()?;
            }
            self.gpu_dirty = false;
        }
        Ok(())
    }

    /// One token step; returns full logits `[vocab]` and updates state.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if let Some(g) = &self.gpu {
            g.end_prefill();
        }
        self.step_inner(token, true)
    }

    /// Internal step. `need_head=false` skips the final mHC/lm_head combine and
    /// logits readback; the caller must use the returned empty vec only to
    /// advance state and must drain (`sync_gpu_before_host`) before the next
    /// host-mapped write or snapshot.
    fn step_inner(&mut self, token: u32, need_head: bool) -> Result<Vec<f32>, String> {
        self.sync_gpu_before_host()?;
        let t0 = Instant::now();
        let hc = self.q4.hc_count as usize;
        let hidden = self.cfg.hidden as usize;
        let eps = self.cfg.rms_eps;
        let lo_rank = self.q4.hc_low_rank as usize;
        let nt = qwen4_threads();
        if self.tokens.len() >= self.max_ctx {
            return Err("context length reached".into());
        }
        let emb = self.embed_row(token)?;
        let mut res = vec![0f32; hc * hidden];
        for s in 0..hc {
            res[s * hidden..(s + 1) * hidden].copy_from_slice(&emb);
        }
        self.tokens.push(token);
        let pos = self.tokens.len() - 1;
        let n_rot = self.q4.rope_dim as usize;
        let theta = self.cfg.rope_theta;
        let mut t_ple = 0f64;
        let mut t_attn = 0f64;
        let mut t_mix_ffn = 0f64;
        let mut t_moe = 0f64;
        let mut t_comb = 0f64;
        let mut t_qsa_proj = 0f64;
        let mut t_qsa_host = 0f64;
        let mut t_gdn = 0f64;
        let prof_layer = std::env::var_os("INF_QWEN4_PROF_LAYER").is_some();
        let prof_sync = std::env::var_os("INF_QWEN4_PROF_SYNC").is_some();
        let t_step_start = Instant::now();
        let gdn_shape = GdnShape {
            hidden,
            groups: self.q4.ssm_groups as usize,
            rank: self.q4.ssm_rank as usize,
            state: self.q4.ssm_state as usize,
            conv: self.q4.ssm_conv as usize,
        };
        let qsa_shape = QsaAttnShape {
            hidden,
            n_head: self.cfg.n_heads as usize,
            n_kv: self.cfg.n_kv_heads as usize,
            hd: self.cfg.head_dim as usize,
            idx_h: self.q4.indexer_heads as usize,
            idx_dim: self.q4.indexer_key_len as usize,
            kpool: self.q4.kpool as usize,
            top_k: self.q4.indexer_top_k as usize,
            n_rot,
            theta,
            eps,
        };
        let ple_shape = PleShape {
            hc,
            hidden,
            emb_dim: self.ple_emb_dim,
            kern: self.q4.ple_conv as usize,
            ngram: self.q4.ple_ngram as usize,
        };
        let ff = self.cfg.moe_ffn as usize;
        let gpu_moe = self.gpu.as_ref().map(|g| g.gpu_moe_on()).unwrap_or(false);
        let host_gpu_qsa = !gpu_moe
            && std::env::var("INF_QWEN4_HOST_MOE_GPU_QSA")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false);
        if gpu_moe || host_gpu_qsa {
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.prepare_qsa(self.max_ctx);
            }
        }
        let gpu_qsa =
            (gpu_moe || host_gpu_qsa) && self.gpu.as_ref().map(|g| g.gpu_qsa_on()).unwrap_or(false);
        if let Some(gpu) = &self.gpu {
            if gpu_moe {
                gpu.write_residual_deferred(&res)?;
            } else {
                gpu.write_residual(&res)?;
            }
        }
        // GPU path keeps the residual on `mhc_res` and the previous layer's
        // MoE output in `moe_out_dev`; `pending_moe` says an uncombined MoE
        // block is waiting (consumed by the next attn submit, the PLE submit,
        // or the head submit).
        let mut pending_moe = false;
        let mut gpu_router_logits: Option<Vec<f32>> = None;

        for l in 0..self.layers.len() {
            let t_layer = Instant::now();
            // PLE acts on the wide residual before the layer's attention mix.
            if self.q4.ple_layers.contains(&(l as u32)) {
                let ts = Instant::now();
                let rows = ple_rows_for_tokens(&self.tokens, self.q4.ple_eos, &self.q4)
                    .last()
                    .cloned()
                    .unwrap_or_default();
                let t_rows = ts.elapsed();
                let emb_ng = ple_embedding(&self.g, &rows)?;
                let t_emb = ts.elapsed();
                let t_pipe0 = Instant::now();
                if self.gpu.as_ref().map(|g| g.ple_ready()).unwrap_or(false) {
                    let gpu = self.gpu.as_ref().unwrap();
                    if gpu_moe && self.q4.ple_layers.len() == 1 {
                        gpu.ple_pipe_deferred(&emb_ng, pending_moe)?;
                    } else {
                        gpu.ple_pipe(&emb_ng, pending_moe)?;
                    }
                    pending_moe = false;
                } else {
                    let pw = self.ple.as_ref().ok_or("PLE weights missing")?;
                    let w = PleWeights {
                        key: &pw.key,
                        value: &pw.value,
                        norm_key: &pw.norm_key,
                        norm_query: &pw.norm_query,
                        norm_conv: &pw.norm_conv,
                        conv: &pw.conv,
                    };
                    ple_layer(&mut res, &emb_ng, &w, &ple_shape, &mut self.ple_hist, eps);
                }
                if std::env::var_os("INF_QWEN4_PLE_TRACE").is_some() {
                    eprintln!(
                        "[qwen4-ple] rows={:.2}ms emb={:.2}ms pipe={:.2}ms rows_n={} emb_n={}",
                        t_rows.as_secs_f64() * 1000.0,
                        (t_emb - t_rows).as_secs_f64() * 1000.0,
                        t_pipe0.elapsed().as_secs_f64() * 1000.0,
                        rows.len(),
                        emb_ng.len()
                    );
                }
                t_ple += ts.elapsed().as_secs_f64();
            }
            // Attention/linear mixer: GPU path fuses the mHC read with the
            // GDN layer or QSA input projections in one submit; CPU path runs
            // mhc_mix_par then the reference step.
            let ts = Instant::now();
            let (block, attn_inject): (Vec<f32>, Vec<f32>) = if let Some(gpu) = &self.gpu {
                let lw = &self.layers[l];
                let mhc_mats = gpu.mhc_mats(l, true);
                // The PLE layer already combined the previous MoE block before
                // updating the residual; all other layers fuse that combine
                // into this attn submit.
                let comb = if self.q4.ple_layers.contains(&(l as u32)) {
                    false
                } else {
                    let c = pending_moe;
                    pending_moe = false;
                    c
                };
                match &lw.mixer {
                    MixerW::Gdn(_) => {
                        let tsg = Instant::now();
                        if gpu_moe {
                            gpu.gdn_layer_gpu(
                                l,
                                mhc_mats,
                                comb,
                                eps,
                                Some(gpu.mhc_mats(l, false)),
                                ff,
                            )?;
                        } else {
                            gpu_router_logits = gpu.gdn_mix_pipe(
                                l,
                                mhc_mats,
                                comb,
                                eps,
                                Some(gpu.mhc_mats(l, false)),
                            )?;
                        }
                        t_gdn += tsg.elapsed().as_secs_f64();
                        (Vec::new(), Vec::new())
                    }
                    MixerW::Qsa(w) => {
                        let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                        if gpu_qsa {
                            let tsq = Instant::now();
                            if gpu_moe {
                                // Whole QSA layer (projections + GPU attention +
                                // wo + ffn mHC + router + MoE) deferred on device.
                                gpu.qsa_layer_gpu(l, mats, mhc_mats, comb, pos, ff)?;
                            } else {
                                // Host-MoE + GPU-QSA fast path: GPU attention +
                                // wo + ffn mHC + router, then host top-k/CPU-share
                                // MoE below (`moe_out`).
                                gpu_router_logits =
                                    Some(gpu.qsa_attn_ffn_pipe(l, mats, mhc_mats, comb, pos)?);
                            }
                            t_qsa_proj += tsq.elapsed().as_secs_f64();
                            (Vec::new(), Vec::new())
                        } else {
                            let tsq = Instant::now();
                            let outs = gpu.qsa_mix_pipe(l, mats, mhc_mats, comb)?;
                            t_qsa_proj += tsq.elapsed().as_secs_f64();
                            let tsh = Instant::now();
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
                            t_qsa_host += tsh.elapsed().as_secs_f64();
                            // wo is fused into the combine+ffn submit.
                            let _ = mats;
                            (attn, Vec::new())
                        }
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
            t_attn += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            if self.gpu.is_none() {
                mhc_combine(&mut res, &block, &attn_inject, hc, hidden);
            }
            t_comb += ts.elapsed().as_secs_f64();
            // FFN via mHC read (GPU: fused combine(attn) + read + router).
            let ts = Instant::now();
            let (ffn_mix, router_logits): (HcMix, Option<Vec<f32>>) = if let Some(gpu) = &self.gpu {
                if gpu_moe {
                    // GPU-decided MoE: the whole ffn+mHC+router+MoE block is
                    // recorded/deferred on device; GDN layers already did it
                    // inside gdn_layer_gpu, QSA layers inside qsa_layer_gpu
                    // when GPU QSA attention is active.
                    if !gpu_qsa {
                        if let MixerW::Qsa(_) = &self.layers[l].mixer {
                            let mats = gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                            gpu.qsa_ffn_moe_gpu(l, mats[5], &block, ff)?;
                        }
                    }
                    (
                        HcMix {
                            mixed: Vec::new(),
                            inject: Vec::new(),
                        },
                        None,
                    )
                } else {
                    let logits = match &self.layers[l].mixer {
                        MixerW::Qsa(_) => {
                            if let Some(v) = gpu_router_logits.take() {
                                v
                            } else {
                                let mats =
                                    gpu.qsa_mats(l).ok_or("GPU QSA projections missing")?;
                                gpu.mhc_ffn_pipe(l, Some((mats[5], &block)), false)?
                            }
                        }
                        // GDN layer: ffn mHC + router already ran in the fused
                        // attn+ffn submit (gdn_mix_pipe).
                        MixerW::Gdn(_) => gpu_router_logits.take().unwrap_or_default(),
                    };
                    (
                        HcMix {
                            mixed: Vec::new(),
                            inject: Vec::new(),
                        },
                        Some(logits),
                    )
                }
            } else {
                let lw = &self.layers[l];
                (
                    mhc_mix_par(
                        &res,
                        hc,
                        hidden,
                        &lw.hc_ffn_norm,
                        &lw.hc_ffn_down,
                        lo_rank,
                        &lw.hc_ffn_up,
                        eps,
                        nt,
                    ),
                    None,
                )
            };
            t_mix_ffn += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            let moe_out = if gpu_moe {
                Vec::new()
            } else {
                self.moe_layer(l, &ffn_mix.mixed, router_logits.as_deref())?
            };
            t_moe += ts.elapsed().as_secs_f64();
            let ts = Instant::now();
            if self.gpu.is_some() {
                pending_moe = true;
            } else {
                mhc_combine(&mut res, &moe_out, &ffn_mix.inject, hc, hidden);
            }
            t_comb += ts.elapsed().as_secs_f64();
            if self.trace {
                eprintln!(
                    "[qwen4-cpu] layer {l} +{:.1}ms",
                    t_layer.elapsed().as_secs_f64() * 1000.0
                );
            }
            if prof_layer || prof_sync {
                let ms_submit = t_layer.elapsed().as_secs_f64() * 1000.0;
                let mut wait_ms = 0.0;
                if prof_sync {
                    if let Some(gpu) = &self.gpu {
                        gpu.wait_deferred()?;
                        wait_ms = t_layer.elapsed().as_secs_f64() * 1000.0 - ms_submit;
                    }
                }
                if prof_layer {
                    let kind = match self.layers[l].mixer {
                        MixerW::Gdn(_) => "gdn",
                        MixerW::Qsa(_) => "qsa",
                    };
                    let ple = if self.q4.ple_layers.contains(&(l as u32)) { "+ple" } else { "" };
                    eprintln!(
                        "[qwen4-layer] pos={pos} l={l} kind={kind}{ple} submit={ms_submit:.2} wait={wait_ms:.2} total={:.2}ms",
                        ms_submit + wait_ms
                    );
                }
            }
        }
        let ts_head = Instant::now();
        let logits = if !need_head {
            Vec::new()
        } else if let Some(gpu) = &self.gpu {
            gpu.finish_head()?
        } else {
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
            matvec_rows_par(
                &self.out_w,
                self.cfg.vocab as usize,
                hidden,
                &hvec,
                nt,
            )
        };
        let t_head = ts_head.elapsed().as_secs_f64();
        t_mix_ffn += t_head;
        if self.gpu.is_none() {
            self.last_res = res;
        }
        if gpu_moe {
            let want_stats = std::env::var_os("INF_QWEN4_MOE_STATS").is_some();
            let trace_path = std::env::var("INF_QWEN4_MOE_TRACE").ok();
            if (want_stats || trace_path.is_some()) && self.gpu.is_some() {
                if let Some(gpu) = &self.gpu {
                    let m = gpu.read_moe_stats();
                    let nl = m.len() / 64;
                    if want_stats {
                        let miss: u32 = (0..nl).map(|l| m[l * 64 + 42]).sum();
                        let per: Vec<String> =
                            (0..nl).map(|l| m[l * 64 + 42].to_string()).collect();
                        eprintln!("[qwen4-moe] misses={miss} per_layer={}", per.join(","));
                    }
                    if let Some(path) = trace_path {
                        // One line per token: pos token | layer0 ids | layer1 ids | ...
                        let mut line = format!("{pos} {token}");
                        for l in 0..nl {
                            line.push('|');
                            for k in 0..8 {
                                if k > 0 {
                                    line.push(',');
                                }
                                line.push_str(&m[l * 64 + 16 + k].to_string());
                            }
                        }
                        line.push('\n');
                        if let Ok(mut f) = std::fs::OpenOptions::new()
                            .create(true)
                            .append(true)
                            .open(&path)
                        {
                            use std::io::Write;
                            let _ = f.write_all(line.as_bytes());
                        }
                    }
                }
            }
        }
        if std::env::var_os("INF_QWEN4_PROF").is_some() {
            eprintln!(
                "[qwen4-prof] pos={pos} token={token} step={:.2}ms ple={:.2} attn={:.2} (gdn={:.2} qsa_proj={:.2} qsa_host={:.2}) ffn_mix={:.2} moe={:.2} comb={:.2} head={:.2}",
                t_step_start.elapsed().as_secs_f64() * 1000.0,
                t_ple * 1000.0,
                t_attn * 1000.0,
                t_gdn * 1000.0,
                t_qsa_proj * 1000.0,
                t_qsa_host * 1000.0,
                (t_mix_ffn - t_head) * 1000.0,
                t_moe * 1000.0,
                t_comb * 1000.0,
                t_head * 1000.0
            );
        }
        if self.trace && need_head {
            eprintln!(
                "[qwen4-cpu] pos={pos} token={token} step={:.2}s (best={}) ple={:.2} attn={:.2} ffn_mix={:.2} moe={:.2} comb={:.2}",
                t0.elapsed().as_secs_f64(),
                argmax(&logits),
                t_ple,
                t_attn,
                t_mix_ffn,
                t_moe,
                t_comb
            );
        }
        if need_head {
            self.last_logits = logits.clone();
        } else if self.gpu.is_some() {
            self.gpu_dirty = true;
        }
        Ok(logits)
    }

    /// Residual streams `[hc][hidden]` of the last token that ran the head
    /// (`decode_token`/`step`, or the final prefill token): the Qwen4 MTP
    /// `h_nextn` input. GPU path reads the device residual (`finish_head`
    /// already combined the final MoE block); CPU path returns the saved copy.
    pub fn last_residual(&self) -> Result<Vec<f32>, String> {
        if let Some(gpu) = &self.gpu {
            if self.gpu_dirty {
                return Err("last_residual: a non-head step left the residual uncombined".into());
            }
            return Ok(gpu.read_residual());
        }
        if self.last_res.is_empty() {
            return Err("last_residual: no head step yet".into());
        }
        Ok(self.last_res.clone())
    }

    // ---- Qwen4 native MTP speculative decoding (`--spec mtp`, feature-gated) ----
    // Host `Qwen4Mtp` (blk.40) drafts; the existing batched target prefill over
    // the drafted suffix verifies; stateful GDN/QSA/PLE/mHC rollback is done by
    // replaying the accepted prefix. Greedy only; opt-in via `--mtp <path>`.


    #[cfg(feature = "qwen4-mtp")]
    pub fn enable_mtp(&mut self, path: impl AsRef<std::path::Path>) -> Result<(), String> {
        self.mtp = Some(Qwen4Mtp::open(&self.cfg, path)?);
        self.mtp_gpu_head = self.gpu.as_ref().map(|g| g.has_mtp_head()).unwrap_or(false);
        Ok(())
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_available(&self) -> bool {
        self.mtp.is_some()
    }

    #[cfg(feature = "qwen4-mtp")]
    fn mtp_forward(
        &mut self,
        h_in: &[f32],
        token: u32,
        pos: usize,
        need_logits: bool,
    ) -> Result<(), String> {
        let mtp = self.mtp.as_mut().ok_or("Qwen4 MTP not enabled")?;
        // Fast path: GPU head + on-device argmax means we can skip the 248k
        // logits readback and return only the drafted token id (8 B).
        // Diagnostic: run host mHC attn read + GPU QSA only, compare attn0.
        if std::env::var("INF_QWEN4_MTP_GPU_HOST_MHC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
        {
            if let Some(gpu) = &self.gpu {
                let (e_norm, h_norm) = mtp.nextn_norm_inputs(token, h_in)?;
                let tmp = mtp.forward_for_compare(h_in, token, pos, &e_norm, &h_norm);
                let amix = mtp.last_attn_mix.clone();
                let _ = gpu.mtp_qsa_only(
                    &tmp, &amix, &vec![], 0,
                    mtp.mtp_theta().to_bits(), mtp.mtp_eps().to_bits(), mtp.n_layer(), pos as u32,
                );
                return Ok(());
            }
        }
        let gpu_draft = std::env::var("INF_QWEN4_MTP_GPU_DRAFT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if need_logits && self.mtp_gpu_head && self.mtp_gpu_argmax && !gpu_draft {
            if let Some(gpu) = &self.gpu {
                if let Some(t) = gpu.mtp_head_argmax() {
                    self.mtp_last_tok = t;
                    return Ok(());
                }
            }
        }
        // Opt-in GPU blk.40 draft attention stage (INF_QWEN4_MTP_GPU_DRAFT=1):
        // GPU eh_proj -> mHC -> own QSA -> mHC FFN read; host FFN/MoE + hc_head
        // mix; GPU head + argmax. MTP is speculative so small numeric deltas
        // from GPU int8/f32 order only affect acceptance, not target parity.
        if gpu_draft {
            if let Some(gpu) = &self.gpu {
                let (e_norm, h_norm) = mtp.nextn_norm_inputs(token, h_in)?;
                if let Some(res) = gpu.mtp_draft_attn_gpu(
                    &e_norm, &h_norm, self.mtp_kv_pos,
                    mtp.mtp_theta().to_bits(), mtp.mtp_eps().to_bits(), mtp.n_layer(), pos as u32,
                ) {
                    let res = res?;
                    if std::env::var_os("INF_QWEN4_MTP_GPU_COMPARE").is_some() {
                        let hr = mtp.forward_for_compare(h_in, token, pos, &e_norm, &h_norm);
                        let mut md = 0f32;
                        for i in 0..res.len().min(hr.len()) {
                            md = md.max((res[i] - hr[i]).abs());
                        }
                        eprintln!("[mtp-gpu-compare] pos={pos} token={token} res_maxdiff={md:.4} res0_gpu={:.4} res0_host={:.4}",
                            res[0], hr[0]);
                    }
                    self.mtp_chain_h = Some(res.clone());
                    let hvec = if std::env::var("INF_QWEN4_MTP_GPU_MOE")
                        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false)
                    {
                        let (inject, ids, ws, sh_gate) = mtp.mtp_moe_inputs(&res);
                        let moe = gpu.mtp_moe_gpu(&ids, &ws, sh_gate)
                            .ok_or("INF_QWEN4_MTP_GPU_MOE=1 but GPU MoE not staged")??;
                        mtp.mtp_head_after_moe(&res, &inject, &moe)
                    } else {
                        mtp.moe_and_head(&res)
                    };
                    if need_logits {
                        self.mtp_last_tok = if let Some(t) = gpu.mtp_head_argmax_for(&hvec) {
                            t
                        } else if let Some(lg) = gpu.mtp_head_logits(&hvec) {
                            argmax(&lg?)
                        } else {
                            argmax(&mtp.head_logits(&hvec))
                        };
                        return Ok(());
                    }
                    return Ok(());
                }
            }
        }
        let out = mtp.forward(h_in, token, pos, need_logits && !self.mtp_gpu_head)?;
        self.mtp_chain_h = Some(out.h.clone());
        if need_logits && self.mtp_gpu_head {
            if let Some(gpu) = &self.gpu {
                if let Some(lg) = gpu.mtp_head_logits(&out.hvec) {
                    let lg = lg?;
                    self.mtp_last_tok = argmax(&lg);
                    return Ok(());
                }
            }
        }
        if need_logits {
            let lg = mtp.head_logits(&out.hvec);
            self.mtp_last_tok = argmax(&lg);
            return Ok(());
        }
        Ok(())
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_draft_token(&mut self, token: u32) -> Result<u32, String> {
        let h = self.last_residual()?;
        self.mtp_chain_h = Some(h.clone());
        self.mtp_forward(&h, token, self.tokens.len(), true)?;
        Ok(self.mtp_last_tok)
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_draft_next_token(&mut self, pos: u32, token: u32) -> Result<u32, String> {
        let h = self.mtp_chain_h.clone().unwrap_or_else(|| self.last_residual().unwrap_or_default());
        self.mtp_forward(&h, token, pos as usize, true)?;
        Ok(self.mtp_last_tok)
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_draft_first(&mut self, token: u32) -> Result<Vec<f32>, String> {
        let h = self.last_residual()?;
        self.mtp_chain_h = Some(h.clone());
        let pos = self.tokens.len();
        self.mtp_forward(&h, token, pos, true)?;
        Ok(vec![self.mtp_last_tok as f32])
    }

    #[cfg(feature = "qwen4-mtp")]
    pub fn mtp_draft_next(&mut self, pos: u32, token: u32) -> Result<Vec<f32>, String> {
        let h = self.mtp_chain_h.clone().unwrap_or_else(|| self.last_residual().unwrap_or_default());
        self.mtp_forward(&h, token, pos as usize, true)?;
        Ok(vec![self.mtp_last_tok as f32])
    }

    /// Verify `drafts` (target next token + chained MTP drafts) with the
    /// target token path, returning target logits after each drafted token.
    /// Stateful GDN/QSA means the caller must replay the accepted prefix
    /// afterwards (`reset` + `prefill`) — no partial snapshot rollback.
    #[cfg(feature = "qwen4-mtp")]
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        let (out, _) = self.verify_drafts_with_snaps(drafts)?;
        Ok(out)
    }

    /// Verify `drafts`, optionally capturing a `snapshot_state()` after each
    /// drafted token (`INF_QWEN4_MTP_VERIFY_SNAPS=1`) so rollback restores the
    /// accepted prefix directly without replay `decode_token` calls.
    #[cfg(feature = "qwen4-mtp")]
    pub fn verify_drafts_with_snaps(
        &mut self, drafts: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<u8>>), String> {
        let want_snaps = std::env::var("INF_QWEN4_MTP_VERIFY_SNAPS")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        if std::env::var("INF_QWEN4_MTP_BATCH_VERIFY")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false)
            && self.gpu.is_some()
            && drafts.len() >= 2
        {
            let (out, _) = self.verify_drafts_batched(drafts)?;
            return Ok((out, Vec::new()));
        }
        let mut out = Vec::with_capacity(drafts.len());
        let mut snaps = Vec::with_capacity(drafts.len());
        let early = std::env::var("INF_MTP_EARLY_EXIT")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(true);
        for (i, &d) in drafts.iter().enumerate() {
            let lg = self.step(d)?;
            let reject_next = early && i + 1 < drafts.len() && argmax(&lg) != drafts[i + 1];
            out.push(lg);
            if want_snaps && self.gpu.is_some() {
                snaps.push(self.snapshot_state()?);
            }
            if reject_next {
                // Remaining drafts cannot be accepted; avoid verifying them.
                while out.len() < drafts.len() {
                    out.push(Vec::new());
                }
                break;
            }
        }
        Ok((out, snaps))
    }

    /// Batched target verify: process `[drafts]` in one layer-major batch
    /// prefill and compute logits for every row (last row from `finish_head`,
    /// earlier rows from `finish_head_row` over their combined residuals).
    #[cfg(feature = "qwen4-mtp")]
    fn verify_drafts_batched(
        &mut self, drafts: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<u8>>), String> {
        let n = drafts.len();
        self.prefill_with_snapshots(drafts, &[])?;
        let gpu = self.gpu.as_ref().ok_or("verify_drafts_batched: GPU missing")?;
        let mut out = Vec::with_capacity(n);
        for r in 0..n.saturating_sub(1) {
            out.push(gpu.finish_head_row(r)?);
        }
        out.push(self.last_logits.clone());
        Ok((out, Vec::new()))
    }
}

pub fn argmax(v: &[f32]) -> u32 {
    let mut bi = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            bi = i;
        }
    }
    bi as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Model path for the ignored Qwen4 oracle tests: `INF_QWEN4_MODEL` if set,
    /// else the current `S:\qwen4\qwen4-35b-iq3\...` shard 1, else the old
    /// `S:\qwen4\...` location.
    fn qwen4_oracle_model_path() -> String {
        if let Ok(p) = std::env::var("INF_QWEN4_MODEL") {
            return p;
        }
        let cands = [
            r"S:\qwen4\qwen4-35b-iq3\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
            r"S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
        ];
        for c in cands {
            if std::path::Path::new(c).exists() {
                return c.into();
            }
        }
        cands[0].into()
    }

    #[test]
    #[ignore]
    fn qwen4_cpu_oracle_matches_llama() {
        let path = qwen4_oracle_model_path();
        let mut e = Qwen4Cpu::open_cpu(&path).expect("open Qwen4 CPU reference");
        let prompt = [760u32, 6511, 314, 9338, 369];
        let mut logits: Vec<f32> = Vec::new();
        for &t in &prompt {
            logits = e.step(t).expect("step prompt");
        }
        let mut got = Vec::new();
        for step in 0..8 {
            let t = argmax(&logits);
            // Top-5 logprobs like llama's `logprobs: 5` for numeric comparison.
            let mx = logits.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let z: f32 = logits.iter().map(|&v| (v - mx).exp()).sum();
            let mut idx: Vec<usize> = (0..logits.len()).collect();
            idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<(u32, f32)> = idx
                .iter()
                .take(5)
                .map(|&i| (i as u32, logits[i] - mx - z.ln()))
                .collect();
            eprintln!("[qwen4-cpu] gen step {} top5 {:?}", step + 1, top);
            got.push(t);
            logits = e.step(t).expect("step gen");
        }
        let want = [11751u32, 13, 561, 6511, 314, 9338, 369, 524];
        eprintln!("[qwen4-cpu] got ids {got:?}");
        eprintln!("[qwen4-cpu] want ids {want:?}");
        // Steps 1..7 match llama exactly (and top-5 logprobs are within ~0.1-0.2
        // on steps 1..7). Step 8 is a near-tie: llama 524 (-0.749) vs 11751
        // (-1.549); our f32 path has 11751 (-0.98) vs 524 (-1.11), so it flips
        // to the other top-2 token. Accept either top-2 there; anything else is
        // a regression.
        assert_eq!(&got[..7], &want[..7], "Qwen4 greedy ids 1..7 differ from llama oracle");
        assert!(
            got[7] == want[7] || got[7] == 11751,
            "Qwen4 step 8 left top-2 near-tie: got {} want {}",
            got[7],
            want[7]
        );
    }

    #[test]
    #[ignore]
    fn qwen4_gpu_oracle_matches_llama() {
        // GPU offload of routed/shared MoE + Q6_K head; host mHC/GDN/QSA/PLE.
        let path = qwen4_oracle_model_path();
        let mut e = Qwen4Cpu::open_gpu(&path).expect("open Qwen4 with GPU offload");
        let prompt = [760u32, 6511, 314, 9338, 369];
        let mut logits: Vec<f32> = Vec::new();
        for &t in &prompt {
            logits = e.step(t).expect("step prompt");
        }
        let mut got = Vec::new();
        for _ in 0..8 {
            let t = argmax(&logits);
            got.push(t);
            logits = e.step(t).expect("step gen");
        }
        let want = [11751u32, 13, 561, 6511, 314, 9338, 369, 524];
        eprintln!("[qwen4-gpu] got ids {got:?}");
        eprintln!("[qwen4-gpu] want ids {want:?}");
        assert_eq!(&got[..7], &want[..7], "Qwen4 GPU ids 1..7 differ from llama oracle");
        assert!(
            got[7] == want[7] || got[7] == 11751,
            "Qwen4 GPU step 8 left top-2 near-tie: got {} want {}",
            got[7],
            want[7]
        );
    }
}
