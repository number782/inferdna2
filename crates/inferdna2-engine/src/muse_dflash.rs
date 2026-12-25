//! Muse-Glimmer-1.5 DFlash2 draft runtime (CPU, `dflash` GGUF).
//!
//! Layout follows llama.cpp `dflash.cpp` / `dflash2.cpp` (b13565):
//! - target features = residual inputs of target layers 2,14,26,38,50
//!   (`dflash.target_layers`), concatenated in ascending order [5 x 6656];
//! - encoder: `fc` [6656, 33280] -> RMSNorm `enc.output_norm` -> `inp_g`;
//!   per layer K/V = wk/wv @ inp_g, K per-head RMSNorm + NeoX RoPE at the
//!   target position, then stored into the draft KV ring (all layers SWA 2048);
//! - draft block: tokens `[anchor, MASK x n_draft]` at positions `base..base+n`,
//!   raw target `token_embd` rows as inputs (no norm/scale); 5 layers of
//!   RMSNorm -> DFlash2 dynamic conv (side 0) -> Q/K/V -> Q/K RMSNorm -> NeoX
//!   RoPE (base 500000) -> non-causal attention (32 Q / 8 KV heads x 128,
//!   scale 1/sqrt(128), SWA 2048) -> Wo -> dynamic conv (side 1) -> residual
//!   -> RMSNorm -> conv (side 0) -> SwiGLU FFN -> conv (side 1) -> residual;
//!   final RMSNorm `output_norm` -> draft hidden h;
//! - logits: raw target Q5_K head over h (no logit_scale/tanh softcap);
//! - DFlash2 selector: per block row top-16 raw-logit candidates; rank-256
//!   predecessor/successor embeddings + selector_hidden gate; greedy lattice
//!   walk `S(a,b) = U_t(b) + <A(a) * g, B(b)>`.
//!
//! Q4_K weights stay packed (raw GGUF rows, ~1.44 GiB) and draft matmuls use
//! the Muse CPU `q4k_dot` AVX2 kernel via `muse_cpu::dflash_q4k_gemm`; small
//! BF16 conv projections and the selector hidden gate are dequantized to f32
//! at load, and the two large BF16 selector tables stay raw BF16 (only the
//! top-k candidate rows are converted during the greedy walk). This replaces
//! round-131's f32-dequantized draft (~10 GiB, `sgemm`): the draft forward was
//! reading ~10 GiB of f32 per block and took ~760 ms (attn 102 + ffn 567 + emb
//! 0.7 + head/selector ~91) for a 14-draft block. The target verify remains
//! the source of truth for greedy output; draft proposals only affect which
//! rows are verified.

use crate::muse_cpu::{
    disable_power_throttling, f16_to_f32, Job, MuseCpu, MusePool, SendPtr,
    TARGET_TAP_LAYERS,
};
use inferdna2_gguf::{Gguf, GgmlType, Value};
use std::time::Instant;

const NL: usize = 5;
const H: usize = 6656;
const FF: usize = 19968;
const NHEAD: usize = 32;
const NKV: usize = 8;
const HD: usize = 128;
const QDIM: usize = NHEAD * HD;
const KVDIM: usize = NKV * HD;
const VOCAB: usize = 202048;
const N_TAP: usize = 5;
const ENC_IN: usize = N_TAP * H;
/// Flattened target taps per token (`5 * 6656`).
pub const DFLASH_TAP_ROW: usize = ENC_IN;
const FFN_GROUPS: usize = 1664 / 4; // 416 = 2 taps x 2 sides
const CONV_GROUPS: usize = H / 16;
const CONV_W: usize = 2 * 2 * CONV_GROUPS; // 1664
const CONV_K: usize = 2;
const CONV_G: usize = 16;
const SEL_RANK: usize = 256;
const SEL_TOPK: usize = 16;
const SWA: usize = 2048;
const RING: usize = SWA;
const BLOCK_SIZE: usize = 16;
const DFLASH_EPS: f32 = 1e-5;
const ROPE_BASE: f32 = 500000.0;

/// Packed Q4_K matrix: raw GGUF rows `[out_dim][in_dim/256 * 144]`.
#[derive(Debug)]
struct Q4Mat {
    data: Vec<u8>,
    out_dim: usize,
    in_dim: usize,
}

impl Q4Mat {
    fn gemm(
        &self,
        pool: &MusePool,
        x: &[f32],
        tokens: usize,
        out: &mut [f32],
    ) {
        crate::muse_cpu::dflash_q4k_gemm(pool, &self.data, self.out_dim, self.in_dim, x, tokens, out);
    }
}

/// Raw little-endian BF16 rows `[rows][rank]` (selector predecessor/successor
/// tables: only the `top_k` candidate rows and the predecessor row are read).
#[derive(Debug)]
struct Bf16Rows {
    data: Vec<u8>,
    rows: usize,
    rank: usize,
}

impl Bf16Rows {
    fn row_into(&self, r: usize, out: &mut [f32]) {
        debug_assert!(r < self.rows);
        debug_assert!(out.len() >= self.rank);
        let base = r * self.rank * 2;
        let d = &self.data[base..base + self.rank * 2];
        for (i, c) in d.chunks_exact(2).enumerate() {
            let h = u16::from_le_bytes([c[0], c[1]]);
            out[i] = f32::from_bits((h as u32) << 16);
        }
    }
}

#[derive(Debug)]
struct DraftLayer {
    attn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    wq: Q4Mat, // [4096][6656]
    wk: Q4Mat, // [1024][6656]
    wv: Q4Mat, // [1024][6656]
    wo: Q4Mat, // [6656][4096]
    ffn_norm: Vec<f32>,
    ffn_gate: Q4Mat, // [19968][6656]
    ffn_up: Q4Mat,   // [19968][6656]
    ffn_down: Q4Mat, // [6656][19968]
    attn_conv_proj: Vec<f32>, // [1664][6656]
    attn_conv_base: Vec<f32>, // [6656][2][2] (ch + 6656*(tap+2*side))
    ffn_conv_proj: Vec<f32>,
    ffn_conv_base: Vec<f32>,
}

struct DraftWeights {
    fc: Q4Mat, // [6656][33280]
    enc_norm: Vec<f32>,
    out_norm: Vec<f32>,
    layers: Vec<DraftLayer>,
    sel_hidden: Vec<f32>, // [256][6656]
    sel_prev: Bf16Rows,   // [202048][256]
    sel_next: Bf16Rows,   // [202048][256]
}

/// Dequantize one Q4_K row (144 B per 256 values) to f32.
fn dequant_q4k_row(row: &[u8], out: &mut [f32]) {
    let nblocks = out.len() / 256;
    for b in 0..nblocks {
        let p = b * 144;
        let d = f16_to_f32(u16::from_le_bytes([row[p], row[p + 1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([row[p + 2], row[p + 3]]));
        let sc = &row[p + 4..p + 16];
        let qs = &row[p + 16..p + 144];
        for j in 0..8usize {
            let (s, mn) = if j < 4 {
                ((sc[j] & 63) as f32, (sc[j + 4] & 63) as f32)
            } else {
                (
                    (((sc[j - 4] >> 6) << 4) | (sc[j + 4] & 0xF)) as f32,
                    (((sc[j] >> 6) << 4) | (sc[j + 4] >> 4)) as f32,
                )
            };
            let q = &qs[(j / 2) * 32..(j / 2) * 32 + 32];
            let ob = &mut out[b * 256 + j * 32..b * 256 + (j + 1) * 32];
            for l in 0..32usize {
                let qv = if j % 2 == 0 { q[l] & 0xF } else { q[l] >> 4 } as f32;
                ob[l] = d * s * qv - dmin * mn;
            }
        }
    }
}

/// Load a tensor as row-major f32. For 2D GGUF dims `[in, out]` (ggml ne0,
/// ne1) the result is `[out][in]`; for `[rank, vocab]` tables it is
/// `[vocab][rank]`; F32 vectors/3D tensors are copied in file order.
fn load_dense(g: &Gguf, name: &str, dims: &[u64]) -> Result<Vec<f32>, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("draft: missing tensor '{name}'"))?;
    if t.dims != dims {
        return Err(format!(
            "draft: tensor '{name}' dims {:?} != expected {:?}",
            t.dims, dims
        ));
    }
    let data = g.tensor_data_section();
    let off = t.offset as usize;
    let nbytes = t.byte_size as usize;
    if off + nbytes > data.len() {
        return Err(format!("draft: tensor '{name}' out of data section"));
    }
    let raw = &data[off..off + nbytes];
    match t.ty {
        GgmlType::F32 => {
            let mut v = Vec::with_capacity(nbytes / 4);
            for c in raw.chunks_exact(4) {
                v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
            }
            Ok(v)
        }
        GgmlType::BF16 => {
            let mut v = Vec::with_capacity(nbytes / 2);
            for c in raw.chunks_exact(2) {
                let h = u16::from_le_bytes([c[0], c[1]]);
                v.push(f32::from_bits((h as u32) << 16));
            }
            Ok(v)
        }
        GgmlType::Q4_K => {
            if dims.len() != 2 {
                return Err(format!("draft: Q4_K tensor '{name}' is not 2D"));
            }
            let in_dim = dims[0] as usize;
            let out_dim = dims[1] as usize;
            if in_dim % 256 != 0 {
                return Err(format!("draft: Q4_K tensor '{name}' in_dim {in_dim} % 256"));
            }
            let rb = in_dim / 256 * 144;
            if nbytes < rb * out_dim {
                return Err(format!("draft: Q4_K tensor '{name}' byte size too small"));
            }
            let mut v = vec![0f32; out_dim * in_dim];
            for r in 0..out_dim {
                dequant_q4k_row(
                    &raw[r * rb..(r + 1) * rb],
                    &mut v[r * in_dim..(r + 1) * in_dim],
                );
            }
            Ok(v)
        }
        other => Err(format!(
            "draft: tensor '{name}' has unsupported type {}",
            other.name()
        )),
    }
}

fn load_vec(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    load_dense(g, name, &[n as u64])
}

/// Load a 2D Q4_K tensor as raw packed rows `[out_dim][in_dim/256 * 144]`.
fn load_q4k_mat(g: &Gguf, name: &str, dims: &[u64]) -> Result<Q4Mat, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("draft: missing tensor '{name}'"))?;
    if t.dims != dims {
        return Err(format!(
            "draft: tensor '{name}' dims {:?} != expected {:?}",
            t.dims, dims
        ));
    }
    if t.ty != GgmlType::Q4_K {
        return Err(format!(
            "draft: tensor '{name}' expected Q4_K, got {}",
            t.ty.name()
        ));
    }
    let in_dim = dims[0] as usize;
    let out_dim = dims[1] as usize;
    if in_dim % 256 != 0 {
        return Err(format!("draft: Q4_K tensor '{name}' in_dim {in_dim} % 256"));
    }
    let rb = in_dim / 256 * 144;
    let need = out_dim * rb;
    let data = g.tensor_data_section();
    let off = t.offset as usize;
    if off + need > data.len() || t.byte_size < need as u64 {
        return Err(format!("draft: Q4_K tensor '{name}' out of data section"));
    }
    Ok(Q4Mat {
        data: data[off..off + need].to_vec(),
        out_dim,
        in_dim,
    })
}

/// Load a BF16 table as raw little-endian rows `[rows][rank]` (row-major in
/// file order: `rows = dims[1]`, `rank = dims[0]`).
fn load_bf16_rows(g: &Gguf, name: &str, dims: &[u64]) -> Result<Bf16Rows, String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("draft: missing tensor '{name}'"))?;
    if t.dims != dims {
        return Err(format!(
            "draft: tensor '{name}' dims {:?} != expected {:?}",
            t.dims, dims
        ));
    }
    if t.ty != GgmlType::BF16 {
        return Err(format!(
            "draft: tensor '{name}' expected BF16, got {}",
            t.ty.name()
        ));
    }
    let rank = dims[0] as usize;
    let rows = dims[1] as usize;
    let need = rows * rank * 2;
    let data = g.tensor_data_section();
    let off = t.offset as usize;
    if off + need > data.len() || t.byte_size < need as u64 {
        return Err(format!("draft: BF16 tensor '{name}' out of data section"));
    }
    Ok(Bf16Rows {
        data: data[off..off + need].to_vec(),
        rows,
        rank,
    })
}

fn rmsnorm_w(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = x[i] * inv * w[i];
    }
}

fn neox_rope(x: &mut [f32], n_heads: usize, pos: usize, inv: &[f32; 64]) {
    for h in 0..n_heads {
        let b = h * HD;
        for i in 0..64 {
            let th = pos as f32 * inv[i];
            let (s, c) = th.sin_cos();
            let a = x[b + i];
            let bb = x[b + i + 64];
            x[b + i] = a * c - bb * s;
            x[b + i + 64] = bb * c + a * s;
        }
    }
}

/// `out[t, o] = sum_k x[t, k] * w[o, k]`, output rows split across the pool.
fn gemm(
    pool: &MusePool,
    w: &[f32],
    out_dim: usize,
    in_dim: usize,
    x: &[f32],
    tokens: usize,
    out: &mut [f32],
) {
    if tokens == 0 || out_dim == 0 || in_dim == 0 {
        return;
    }
    debug_assert!(w.len() >= out_dim * in_dim);
    debug_assert!(x.len() >= tokens * in_dim);
    debug_assert!(out.len() >= tokens * out_dim);
    let xp = SendPtr(x.as_ptr() as *mut f32);
    let wp = SendPtr(w.as_ptr() as *mut f32);
    let op = SendPtr(out.as_mut_ptr());
    let threads = pool.threads().max(1);
    let chunk = out_dim.div_ceil(threads).max(1);
    let mut jobs: Vec<Job> = Vec::new();
    let mut r0 = 0usize;
    while r0 < out_dim {
        let r1 = (r0 + chunk).min(out_dim);
        let n = r1 - r0;
        jobs.push(Box::new(move || unsafe {
            matrixmultiply::sgemm(
                tokens,
                in_dim,
                n,
                1.0,
                xp.get(),
                in_dim as isize,
                1,
                wp.get().add(r0 * in_dim),
                1,
                in_dim as isize,
                0.0,
                op.get().add(r0),
                out_dim as isize,
                1,
            );
        }));
        r0 = r1;
    }
    pool.run(jobs);
}

/// DFlash2 dynamic conv, one block of `n` tokens:
/// `out[t,ch] = sum_{tap<2, t>=tap} (base[ch,tap,side] +
///   dynamic[t, g, tap, side]) * values[t-tap, ch]`, `g = ch/16`.
fn conv_dflash(
    values: &[f32],
    dynamic: &[f32],
    base: &[f32],
    side: usize,
    n: usize,
    out: &mut [f32],
) {
    for t in 0..n {
        for ch in 0..H {
            let g = ch / CONV_G;
            let mut s = 0f32;
            for tap in 0..CONV_K {
                if t < tap {
                    continue;
                }
                let w = base[ch + H * (tap + 2 * side)]
                    + dynamic[t * CONV_W + side * 2 * CONV_GROUPS + tap * CONV_GROUPS + g];
                s += w * values[(t - tap) * H + ch];
            }
            out[t * H + ch] = s;
        }
    }
}

fn topk_candidates(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    // Descending logit, ties by ascending token id.
    let mut best: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
    for (id, &v) in logits.iter().enumerate() {
        if best.len() == k && v < best[k - 1].1 {
            continue;
        }
        let mut pos = best.len().min(k);
        while pos > 0 && (v > best[pos - 1].1 || (v == best[pos - 1].1 && (id as u32) < best[pos - 1].0))
        {
            pos -= 1;
        }
        if pos < k {
            if best.len() == k {
                best.pop();
            }
            best.insert(pos, (id as u32, v));
        }
    }
    best
}

pub struct MuseDraft {
    w: DraftWeights,
    pool: MusePool,
    threads: usize,
    kv_k: Vec<f32>, // [layer][kv][RING][128]
    kv_v: Vec<f32>,
    mask_token: u32,
    top_k: usize,
    n_draft_max: usize,
    target_layers: Vec<usize>,
    inv: [f32; 64],
}

impl MuseDraft {
    pub fn open(path: &str) -> Result<Self, String> {
        let g = Gguf::open(path).map_err(|e| format!("open draft '{path}': {e}"))?;
        let arch = g.architecture().unwrap_or("");
        if arch != "dflash" {
            return Err(format!(
                "draft '{path}': expected dflash architecture, got '{arch}'"
            ));
        }
        let t0 = Instant::now();
        let g_u32 = |k: &str| -> Result<u32, String> {
            g.get_u32(&format!("dflash.{k}"))
                .ok_or_else(|| format!("draft: missing metadata dflash.{k}"))
        };
        let nl = g_u32("block_count")? as usize;
        let hidden = g_u32("embedding_length")? as usize;
        let ffn = g_u32("feed_forward_length")? as usize;
        let nhead = g_u32("attention.head_count")? as usize;
        let nkv = g_u32("attention.head_count_kv")? as usize;
        let hd = g_u32("attention.key_length").unwrap_or(128) as usize;
        let block_size = g_u32("block_size")? as usize;
        let conv_k = g_u32("conv_kernel_size").unwrap_or(0) as usize;
        let conv_g = g_u32("conv_group_size").unwrap_or(0) as usize;
        let sel_rank = g_u32("selector_rank").unwrap_or(0) as usize;
        let sel_topk = g_u32("selector_top_k").unwrap_or(0) as usize;
        let swa = g_u32("attention.sliding_window").unwrap_or(0) as usize;
        if (nl, hidden, ffn, nhead, nkv, hd)
            != (NL, H, FF, NHEAD, NKV, HD)
        {
            return Err(format!(
                "draft: unsupported geometry layers={nl} hidden={hidden} ffn={ffn} heads={nhead}/{nkv}x{hd}"
            ));
        }
        if block_size != BLOCK_SIZE || conv_k != CONV_K || conv_g != CONV_G {
            return Err(format!(
                "draft: unsupported block/conv geometry block={block_size} kernel={conv_k} group={conv_g}"
            ));
        }
        if sel_rank != SEL_RANK || sel_topk != SEL_TOPK {
            return Err(format!(
                "draft: unsupported selector rank={sel_rank} top_k={sel_topk}"
            ));
        }
        if swa == 0 || swa > 4096 {
            return Err(format!("draft: unsupported sliding window {swa}"));
        }
        if g.get_bool("dflash.attention.causal").unwrap_or(false) {
            return Err("draft: causal draft attention is not supported".into());
        }
        let rope_base = g.get_f32("dflash.rope.freq_base").unwrap_or(ROPE_BASE);
        if (rope_base - ROPE_BASE).abs() > 1.0 {
            return Err(format!(
                "draft: unsupported rope base {rope_base} (expected {ROPE_BASE})"
            ));
        }
        let eps = g
            .get_f32("dflash.attention.layer_norm_rms_epsilon")
            .unwrap_or(DFLASH_EPS);
        if (eps - DFLASH_EPS).abs() > 1e-7 {
            return Err(format!("draft: unsupported rms eps {eps}"));
        }
        let target_layers: Vec<usize> = match g.get_array("dflash.target_layers") {
            Some(a) => a
                .iter()
                .filter_map(|v| match v {
                    Value::U32(x) => Some(*x as usize),
                    Value::I32(x) if *x >= 0 => Some(*x as usize),
                    Value::U64(x) => Some(*x as usize),
                    _ => None,
                })
                .collect(),
            None => Vec::new(),
        };
        if target_layers != TARGET_TAP_LAYERS.to_vec() {
            return Err(format!(
                "draft: target_layers {target_layers:?} != supported {TARGET_TAP_LAYERS:?}"
            ));
        }
        let mask_token = g
            .get_u32("tokenizer.ggml.mask_token_id")
            .ok_or("draft: missing tokenizer.ggml.mask_token_id")?;
        // Validate that the target head/embedding tables this draft relies on
        // have the expected geometry (shared from the Muse target at runtime).
        let vocab = g_u32("vocab_size").unwrap_or(VOCAB as u32) as usize;
        if vocab != VOCAB && g.tensor("output.weight").is_some() {
            // draft with its own head is not supported
            return Err("draft: draft-local LM head/d2t is not supported".into());
        }

        let fc = load_q4k_mat(&g, "fc.weight", &[ENC_IN as u64, H as u64])?;
        let enc_norm = load_vec(&g, "enc.output_norm.weight", H)?;
        let out_norm = load_vec(&g, "output_norm.weight", H)?;
        let sel_hidden = load_dense(
            &g,
            "selector_hidden.weight",
            &[H as u64, SEL_RANK as u64],
        )?;
        let sel_prev = load_bf16_rows(
            &g,
            "selector_predecessor.weight",
            &[SEL_RANK as u64, VOCAB as u64],
        )?;
        let sel_next = load_bf16_rows(
            &g,
            "selector_successor.weight",
            &[SEL_RANK as u64, VOCAB as u64],
        )?;
        let mut layers = Vec::with_capacity(NL);
        for l in 0..NL {
            let b = format!("blk.{l}.");
            layers.push(DraftLayer {
                attn_norm: load_vec(&g, &format!("{b}attn_norm.weight"), H)?,
                q_norm: load_vec(&g, &format!("{b}attn_q_norm.weight"), HD)?,
                k_norm: load_vec(&g, &format!("{b}attn_k_norm.weight"), HD)?,
                wq: load_q4k_mat(&g, &format!("{b}attn_q.weight"), &[H as u64, QDIM as u64])?,
                wk: load_q4k_mat(&g, &format!("{b}attn_k.weight"), &[H as u64, KVDIM as u64])?,
                wv: load_q4k_mat(&g, &format!("{b}attn_v.weight"), &[H as u64, KVDIM as u64])?,
                wo: load_q4k_mat(&g, &format!("{b}attn_output.weight"), &[QDIM as u64, H as u64])?,
                ffn_norm: load_vec(&g, &format!("{b}ffn_norm.weight"), H)?,
                ffn_gate: load_q4k_mat(&g, &format!("{b}ffn_gate.weight"), &[H as u64, FF as u64])?,
                ffn_up: load_q4k_mat(&g, &format!("{b}ffn_up.weight"), &[H as u64, FF as u64])?,
                ffn_down: load_q4k_mat(&g, &format!("{b}ffn_down.weight"), &[FF as u64, H as u64])?,
                attn_conv_proj: load_dense(
                    &g,
                    &format!("{b}attn_conv_proj.weight"),
                    &[H as u64, CONV_W as u64],
                )?,
                attn_conv_base: load_dense(
                    &g,
                    &format!("{b}attn_conv_base"),
                    &[H as u64, CONV_K as u64, 2],
                )?,
                ffn_conv_proj: load_dense(
                    &g,
                    &format!("{b}ffn_conv_proj.weight"),
                    &[H as u64, CONV_W as u64],
                )?,
                ffn_conv_base: load_dense(
                    &g,
                    &format!("{b}ffn_conv_base"),
                    &[H as u64, CONV_K as u64, 2],
                )?,
            });
        }
        let threads = std::env::var("INF_DFLASH_THREADS")
            .or_else(|_| std::env::var("INF_MUSE_THREADS"))
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(8)
            })
            .clamp(1, 16);
        let pool = MusePool::new(threads)?;
        let _ = disable_power_throttling();
        let mut inv = [0f32; 64];
        for i in 0..64 {
            inv[i] = ROPE_BASE.powf(-(2.0 * i as f32) / HD as f32);
        }
        let mut d = MuseDraft {
            w: DraftWeights {
                fc,
                enc_norm,
                out_norm,
                layers,
                sel_hidden,
                sel_prev,
                sel_next,
            },
            pool,
            threads,
            kv_k: vec![0f32; NL * NKV * RING * HD],
            kv_v: vec![0f32; NL * NKV * RING * HD],
            mask_token,
            top_k: sel_topk,
            n_draft_max: block_size - 1,
            target_layers,
            inv,
        };
        d.kv_k.shrink_to_fit();
        d.kv_v.shrink_to_fit();
        if std::env::var_os("INF_DFLASH_PROGRESS").is_some() {
            eprintln!(
                "[dflash] loaded draft '{path}': {} layers, block {} (max {} drafts), top_k {}, threads {} in {:.1} s",
                NL,
                BLOCK_SIZE,
                d.n_draft_max,
                d.top_k,
                d.threads,
                t0.elapsed().as_secs_f64()
            );
        }
        Ok(d)
    }

    pub fn mask_token(&self) -> u32 {
        self.mask_token
    }
    pub fn n_draft_max(&self) -> usize {
        self.n_draft_max
    }
    pub fn target_layers(&self) -> &[usize] {
        &self.target_layers
    }
    pub fn threads(&self) -> usize {
        self.threads
    }

    /// Encode target taps `[n][5][6656]` at absolute target positions and
    /// write the per-layer K/V into the draft SWA ring cache.
    pub fn encode_inject(
        &mut self,
        target: &MuseCpu,
        taps: &[f32],
        positions: &[usize],
    ) -> Result<(), String> {
        let _ = target;
        let n = positions.len();
        if n == 0 {
            return Ok(());
        }
        if taps.len() < n * ENC_IN {
            return Err(format!(
                "dflash encode: taps len {} < {} (n={n})",
                taps.len(),
                n * ENC_IN
            ));
        }
        let mut off = 0usize;
        while off < n {
            let m = (n - off).min(16);
            // Feature rows [m][33280].
            let mut feat = vec![0f32; m * ENC_IN];
            for t in 0..m {
                let src = (off + t) * ENC_IN;
                feat[t * ENC_IN..(t + 1) * ENC_IN]
                    .copy_from_slice(&taps[src..src + ENC_IN]);
            }
            let mut g = vec![0f32; m * H];
            self.w.fc.gemm(&self.pool, &feat, m, &mut g);
            for t in 0..m {
                let row = g[t * H..(t + 1) * H].to_vec();
                rmsnorm_w(
                    &row,
                    &self.w.enc_norm,
                    DFLASH_EPS,
                    &mut g[t * H..(t + 1) * H],
                );
            }
            let mut k = vec![0f32; m * KVDIM];
            let mut v = vec![0f32; m * KVDIM];
            let mut kn = vec![0f32; HD];
            for l in 0..NL {
                let layer = &self.w.layers[l];
                layer.wk.gemm(&self.pool, &g, m, &mut k);
                layer.wv.gemm(&self.pool, &g, m, &mut v);
                for t in 0..m {
                    let pos = positions[off + t];
                    let slot = pos % RING;
                    for kvh in 0..NKV {
                        let src = &k[t * KVDIM + kvh * HD..t * KVDIM + (kvh + 1) * HD];
                        rmsnorm_w(src, &layer.k_norm, DFLASH_EPS, &mut kn);
                        neox_rope(&mut kn, 1, pos, &self.inv);
                        let dst = ((l * NKV + kvh) * RING + slot) * HD;
                        self.kv_k[dst..dst + HD].copy_from_slice(&kn);
                        let vsrc = &v[t * KVDIM + kvh * HD..t * KVDIM + (kvh + 1) * HD];
                        self.kv_v[dst..dst + HD].copy_from_slice(vsrc);
                    }
                }
            }
            off += m;
        }
        Ok(())
    }

    /// Gather context K/V for `base` committed positions (j0..base, j0 =
    /// base-(SWA-1)) from the ring cache for layer `l`.
    fn gather_ctx(&self, l: usize, j0: usize, n_ctx: usize) -> (Vec<f32>, Vec<f32>) {
        let mut ck = vec![0f32; n_ctx * KVDIM];
        let mut cv = vec![0f32; n_ctx * KVDIM];
        for ci in 0..n_ctx {
            let pos = j0 + ci;
            let slot = pos % RING;
            for kvh in 0..NKV {
                let src = ((l * NKV + kvh) * RING + slot) * HD;
                let dst = ci * KVDIM + kvh * HD;
                ck[dst..dst + HD].copy_from_slice(&self.kv_k[src..src + HD]);
                cv[dst..dst + HD].copy_from_slice(&self.kv_v[src..src + HD]);
            }
        }
        (ck, cv)
    }

    /// Draft up to `n_draft` tokens after `anchor`; committed target positions
    /// are `0..base`, the block runs at positions `base..base+n_draft`.
    pub fn draft_block(
        &mut self,
        target: &MuseCpu,
        anchor: u32,
        base: usize,
        n_draft: usize,
    ) -> Result<Vec<u32>, String> {
        let n_draft = n_draft.min(self.n_draft_max);
        if n_draft == 0 {
            return Ok(Vec::new());
        }
        let dbg = std::env::var_os("INF_DFLASH_DEBUG").is_some();
        let prof = std::env::var_os("INF_DFLASH_PROGRESS").is_some();
        let t_all = Instant::now();
        let n = n_draft + 1;
        let mut toks = Vec::with_capacity(n);
        toks.push(anchor);
        for _ in 0..n_draft {
            toks.push(self.mask_token);
        }
        // Raw target token embeddings, no norm/scale.
        let mut x = target.token_embd_rows_raw(&toks)?;
        let t_emb = t_all.elapsed().as_secs_f64() * 1000.0;
        let mut normed = vec![0f32; n * H];
        let mut dyn_buf = vec![0f32; n * CONV_W];
        let mut conv_buf = vec![0f32; n * H];
        let mut q = vec![0f32; n * QDIM];
        let mut kb = vec![0f32; n * KVDIM];
        let mut vb = vec![0f32; n * KVDIM];
        let mut attn = vec![0f32; n * QDIM];
        let mut curv = vec![0f32; n * H];
        let mut x_after = vec![0f32; n * H];
        let mut gate = vec![0f32; n * FF];
        let mut up = vec![0f32; n * FF];
        let mut act = vec![0f32; n * FF];
        let mut down = vec![0f32; n * H];
        let mut t_attn_ms = 0f64;
        let mut t_ffn_ms = 0f64;
        let j0 = base.saturating_sub(SWA - 1);
        let n_ctx = base - j0;
        let mut qn = vec![0f32; HD];

        for l in 0..NL {
            let layer = &self.w.layers[l];
            let tl = Instant::now();
            // LN1 + conv-in
            for t in 0..n {
                let src = x[t * H..(t + 1) * H].to_vec();
                rmsnorm_w(
                    &src,
                    &layer.attn_norm,
                    DFLASH_EPS,
                    &mut normed[t * H..(t + 1) * H],
                );
            }
            gemm(
                &self.pool,
                &layer.attn_conv_proj,
                CONV_W,
                H,
                &normed,
                n,
                &mut dyn_buf,
            );
            conv_dflash(&normed, &dyn_buf, &layer.attn_conv_base, 0, n, &mut conv_buf);
            // Q/K/V
            layer.wq.gemm(&self.pool, &conv_buf, n, &mut q);
            layer.wk.gemm(&self.pool, &conv_buf, n, &mut kb);
            layer.wv.gemm(&self.pool, &conv_buf, n, &mut vb);
            for t in 0..n {
                let pos = base + t;
                for h in 0..NHEAD {
                    let src = &q[t * QDIM + h * HD..t * QDIM + (h + 1) * HD];
                    rmsnorm_w(src, &layer.q_norm, DFLASH_EPS, &mut qn);
                    neox_rope(&mut qn, 1, pos, &self.inv);
                    q[t * QDIM + h * HD..t * QDIM + (h + 1) * HD].copy_from_slice(&qn);
                }
                for h in 0..NKV {
                    let src = &kb[t * KVDIM + h * HD..t * KVDIM + (h + 1) * HD];
                    rmsnorm_w(src, &layer.k_norm, DFLASH_EPS, &mut qn);
                    neox_rope(&mut qn, 1, pos, &self.inv);
                    kb[t * KVDIM + h * HD..t * KVDIM + (h + 1) * HD].copy_from_slice(&qn);
                }
            }
            let (ck, cv) = self.gather_ctx(l, j0, n_ctx);
            // Non-causal attention: context positions j in [p-SWA+1, base) plus
            // all block positions base..base+n.
            let scale = 1.0f32 / (HD as f32).sqrt();
            let mut scores = vec![0f32; n_ctx + n];
            for t in 0..n {
                let p = base + t;
                let jmin = p.saturating_sub(SWA - 1);
                let c0 = jmin.saturating_sub(j0).min(n_ctx);
                for qh in 0..NHEAD {
                    let kvh = qh / 4;
                    let qv = &q[t * QDIM + qh * HD..t * QDIM + (qh + 1) * HD];
                    let mut cnt = 0usize;
                    let mut mx = f32::NEG_INFINITY;
                    for ci in c0..n_ctx {
                        let kv = &ck[ci * KVDIM + kvh * HD..ci * KVDIM + (kvh + 1) * HD];
                        let mut d = 0f32;
                        for i in 0..HD {
                            d += qv[i] * kv[i];
                        }
                        let s = d * scale;
                        scores[cnt] = s;
                        if s > mx {
                            mx = s;
                        }
                        cnt += 1;
                    }
                    for b in 0..n {
                        let kv = &kb[b * KVDIM + kvh * HD..b * KVDIM + (kvh + 1) * HD];
                        let mut d = 0f32;
                        for i in 0..HD {
                            d += qv[i] * kv[i];
                        }
                        let s = d * scale;
                        scores[cnt] = s;
                        if s > mx {
                            mx = s;
                        }
                        cnt += 1;
                    }
                    let mut sum = 0f32;
                    for i in 0..cnt {
                        let e = (scores[i] - mx).exp();
                        scores[i] = e;
                        sum += e;
                    }
                    let inv_sum = 1.0f32 / sum;
                    let out = &mut attn[t * QDIM + qh * HD..t * QDIM + (qh + 1) * HD];
                    out.fill(0.0);
                    let n_ctx_allowed = n_ctx - c0;
                    for i in 0..cnt {
                        let w = scores[i] * inv_sum;
                        let vv = if i < n_ctx_allowed {
                            &cv[(c0 + i) * KVDIM + kvh * HD..(c0 + i) * KVDIM + (kvh + 1) * HD]
                        } else {
                            let b = i - n_ctx_allowed;
                            &vb[b * KVDIM + kvh * HD..b * KVDIM + (kvh + 1) * HD]
                        };
                        for d in 0..HD {
                            out[d] += w * vv[d];
                        }
                    }
                }
            }
            // Wo + conv side 1 + residual
            layer.wo.gemm(&self.pool, &attn, n, &mut curv);
            conv_dflash(
                &curv,
                &dyn_buf,
                &layer.attn_conv_base,
                1,
                n,
                &mut conv_buf,
            );
            for i in 0..n * H {
                x_after[i] = x[i] + conv_buf[i];
            }
            t_attn_ms += tl.elapsed().as_secs_f64() * 1000.0;
            let tl = Instant::now();
            // FFN: LN2 + conv-in + SwiGLU + conv-out + residual
            for t in 0..n {
                let src = x_after[t * H..(t + 1) * H].to_vec();
                rmsnorm_w(
                    &src,
                    &layer.ffn_norm,
                    DFLASH_EPS,
                    &mut normed[t * H..(t + 1) * H],
                );
            }
            gemm(
                &self.pool,
                &layer.ffn_conv_proj,
                CONV_W,
                H,
                &normed,
                n,
                &mut dyn_buf,
            );
            conv_dflash(&normed, &dyn_buf, &layer.ffn_conv_base, 0, n, &mut conv_buf);
            layer.ffn_gate.gemm(&self.pool, &conv_buf, n, &mut gate);
            layer.ffn_up.gemm(&self.pool, &conv_buf, n, &mut up);
            for i in 0..n * FF {
                let g = gate[i];
                act[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            layer.ffn_down.gemm(&self.pool, &act, n, &mut down);
            conv_dflash(
                &down,
                &dyn_buf,
                &layer.ffn_conv_base,
                1,
                n,
                &mut conv_buf,
            );
            for i in 0..n * H {
                x[i] = x_after[i] + conv_buf[i];
            }
            t_ffn_ms += tl.elapsed().as_secs_f64() * 1000.0;
        }
        // Final output_norm for block rows 1..n_draft only.
        let mut hrows = vec![0f32; n_draft * H];
        for r in 0..n_draft {
            let src = &x[(r + 1) * H..(r + 2) * H];
            rmsnorm_w(src, &self.w.out_norm, DFLASH_EPS, &mut hrows[r * H..(r + 1) * H]);
        }
        // Raw target Q5_K head (no scale/softcap).
        let logits = target.raw_head_rows(&hrows, n_draft)?;
        // Selector gate [n_draft][256].
        let mut gates = vec![0f32; n_draft * SEL_RANK];
        gemm(
            &self.pool,
            &self.w.sel_hidden,
            SEL_RANK,
            H,
            &hrows,
            n_draft,
            &mut gates,
        );
        // Candidates per row and greedy lattice walk.
        let mut cand: Vec<Vec<(u32, f32)>> = Vec::with_capacity(n_draft);
        for r in 0..n_draft {
            cand.push(topk_candidates(&logits[r * VOCAB..(r + 1) * VOCAB], self.top_k));
        }
        let mut drafts = Vec::with_capacity(n_draft);
        let mut pred_idx = 0usize;
        let mut pred_id = anchor;
        let mut wd = vec![0f32; SEL_RANK];
        let mut a = vec![0f32; SEL_RANK];
        let mut b = vec![0f32; SEL_RANK];
        for i in 1..=n_draft {
            let r = i - 1;
            let g = &gates[r * SEL_RANK..(r + 1) * SEL_RANK];
            self.w.sel_prev.row_into(pred_id as usize, &mut a);
            for d in 0..SEL_RANK {
                wd[d] = a[d] * g[d];
            }
            let mut best_k = 0usize;
            let mut best_s = f32::NEG_INFINITY;
            for k in 0..self.top_k {
                let cid = cand[r][k].0;
                self.w.sel_next.row_into(cid as usize, &mut b);
                let mut corr = 0f32;
                for d in 0..SEL_RANK {
                    corr += wd[d] * b[d];
                }
                let s = cand[r][k].1 + corr;
                if s > best_s {
                    best_s = s;
                    best_k = k;
                }
            }
            pred_idx = best_k;
            pred_id = cand[r][best_k].0;
            if dbg {
                let top3: Vec<(u32, f32)> = cand[r][..3.min(self.top_k)].to_vec();
                eprintln!(
                    "[dflash] block pos {} pred={} -> cand_idx={} token={} score={:.5} top3={:?}",
                    base + i,
                    if i == 1 { anchor } else { cand[r - 1][0].0 },
                    pred_idx,
                    pred_id,
                    best_s,
                    top3
                );
            }
            drafts.push(pred_id);
        }
        if prof {
            eprintln!(
                "[dflash] block base={} n_draft={} total={:.1} ms (emb {:.1}, attn {:.1}, ffn {:.1})",
                base,
                n_draft,
                t_all.elapsed().as_secs_f64() * 1000.0,
                t_emb,
                t_attn_ms,
                t_ffn_ms
            );
        }
        Ok(drafts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4k_dequant_known_block() {
        // One Q4_K block: d=1, dmin=0.5, all scale/min codes 1,
        // low nibbles = 0..15 pattern, high nibbles = 0.
        let mut row = vec![0u8; 144];
        row[0..2].copy_from_slice(&0x3c00u16.to_le_bytes()); // f16 1.0
        row[2..4].copy_from_slice(&0x3800u16.to_le_bytes()); // f16 0.5
        for i in 4..16 {
            row[i] = 1; // 6-bit scales=1, mins=1 for j<4; for j>=4 high bits 0
        }
        // j=4..7: s = ((sc[j-4]>>6)<<4) | (sc[j+4]&0xF): sc[j-4]=1 -> 0,
        // sc[j+4]&0xF = 1 -> s=1; mn = ((sc[j]>>6)<<4)|(sc[j+4]>>4) = 0.
        // So j<4: s=1,mn=1; j>=4: s=1,mn=0.
        for i in 0..128 {
            let v = (i % 16) as u8;
            row[16 + i] = v | (v << 4);
        }
        let mut out = vec![0f32; 256];
        dequant_q4k_row(&row, &mut out);
        for j in 0..8 {
            for l in 0..32 {
                let expect = if j < 4 {
                    (l % 16) as f32 - 0.5
                } else {
                    (l % 16) as f32
                };
                assert!(
                    (out[j * 32 + l] - expect).abs() < 1e-5,
                    "j={j} l={l} got {} want {expect}",
                    out[j * 32 + l]
                );
            }
        }
    }

    #[test]
    fn topk_candidates_order_and_ties() {
        let lg = [0.1f32, 2.0, 2.0, -1.0, 3.0];
        let c = topk_candidates(&lg, 3);
        assert_eq!(c[0].0, 4);
        assert_eq!(c[1].0, 1);
        assert_eq!(c[2].0, 2);
        let c = topk_candidates(&[5.0, 5.0, 5.0, 5.0], 2);
        assert_eq!(c.iter().map(|x| x.0).collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn conv_dflash_formula() {
        // H is large; use a tiny slice? conv_dflash is fixed to H=6656, so
        // exercise one block of n=2 with zeros except a few channels.
        let mut values = vec![0f32; 2 * H];
        let mut dynamic = vec![0f32; 2 * CONV_W];
        let mut base = vec![0f32; H * 2 * 2];
        // channel 16 (group 1): base side 0 tap0=2, tap1=3.
        base[16 + H * 0 + H * 2 * 0] = 2.0;
        base[16 + H * 1 + H * 2 * 0] = 3.0;
        // dynamic side 0: group 1 tap0=0.5, tap1=0.25 for token 0.
        dynamic[0 * CONV_W + 0 + 0 * CONV_GROUPS + 1] = 0.5;
        dynamic[0 * CONV_W + 0 + 1 * CONV_GROUPS + 1] = 0.25;
        values[0 * H + 16] = 4.0;
        values[1 * H + 16] = 10.0;
        let mut out = vec![0f32; 2 * H];
        conv_dflash(&values, &dynamic, &base, 0, 2, &mut out);
        // t=0: tap0 only: (2+0.5)*4 = 10
        assert!((out[16] - 10.0).abs() < 1e-6, "{}", out[16]);
        // t=1: tap0 on value[1] + tap1 on value[0]:
        // w0 = base tap0 (2) + dyn token1 group1 (0) = 2 -> 20
        // w1 = base tap1 (3) + dyn token1 tap1 (0) = 3 -> 12
        assert!((out[H + 16] - 32.0).abs() < 1e-6, "{}", out[H + 16]);
    }

    #[test]
    fn neox_rope_rotates_halves() {
        let mut inv = [0f32; 64];
        for i in 0..64 {
            inv[i] = ROPE_BASE.powf(-(2.0 * i as f32) / HD as f32);
        }
        let mut x = vec![0f32; HD];
        x[0] = 1.0;
        neox_rope(&mut x, 1, 1, &inv);
        let (s, c) = inv[0].sin_cos();
        assert!((x[0] - c).abs() < 1e-6);
        assert!((x[64] - s).abs() < 1e-6);
    }

    /// End-to-end draft smoke on the real 1.755 GiB Q4_K_M draft + 10.7 GiB
    /// Muse target (slow load; ignored by default). Exercises target taps ->
    /// encoder injection -> draft block -> selector -> target verify.
    #[test]
    #[ignore]
    fn dflash_smoke_short_prompt() {
        use crate::muse_cpu::MuseCpu;
        let target_path = std::env::var("INF_DFLASH_TARGET")
            .unwrap_or_else(|_| r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf".into());
        let draft_path = std::env::var("INF_DFLASH_SMOKE_DRAFT").unwrap_or_else(|_| {
            r"S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf".into()
        });
        let g = Gguf::open(&target_path).expect("open target");
        let mut tgt = MuseCpu::new(g, 2048).expect("MuseCpu");
        tgt.set_tap_capture(true);
        // Raw "The capital of France is" -> BOS + 5 tokens.
        let prompt = [200000u32, 954, 7963, 323, 11698, 373];
        let t0 = Instant::now();
        tgt.prefill(&prompt).expect("prefill");
        let taps = tgt.take_taps();
        eprintln!(
            "[dflash-test] prompt prefill {} tok + taps {} in {:.1} ms",
            prompt.len(),
            taps.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );
        assert_eq!(taps.len(), prompt.len() * ENC_IN);
        let t1 = Instant::now();
        let mut d = MuseDraft::open(&draft_path).expect("open draft");
        eprintln!(
            "[dflash-test] draft weights loaded in {:.1} s",
            t1.elapsed().as_secs_f64()
        );
        let positions: Vec<usize> = (0..prompt.len()).collect();
        let t2 = Instant::now();
        d.encode_inject(&tgt, &taps, &positions).expect("inject");
        eprintln!(
            "[dflash-test] encode+inject {} tok in {:.1} ms",
            prompt.len(),
            t2.elapsed().as_secs_f64() * 1000.0
        );
        let lg = tgt.logits();
        let anchor = argmax(&lg);
        let t3 = Instant::now();
        let drafts = d
            .draft_block(&tgt, anchor, prompt.len(), 6)
            .expect("draft block");
        eprintln!(
            "[dflash-test] draft block n=6 in {:.1} ms -> anchor {anchor} drafts {:?}",
            t3.elapsed().as_secs_f64() * 1000.0,
            drafts
        );
        let lds = tgt
            .verify_anchor_drafts(anchor, &drafts)
            .expect("verify anchor");
        let preds: Vec<u32> = lds.iter().map(|l| argmax(l)).collect();
        let mut accepted = 0usize;
        for i in 0..drafts.len() {
            if preds[i] == drafts[i] {
                accepted += 1;
            } else {
                break;
            }
        }
        eprintln!(
            "[dflash-test] verify preds {:?} accepted {}/{}",
            preds,
            accepted,
            drafts.len()
        );
        assert!(!drafts.is_empty());
        assert_eq!(lds.len(), drafts.len() + 1);
    }

    /// Long-context SWA-ring smoke: inject >2048 positions (base=2049) and
    /// run a draft block across the ring wrap. Not a semantic oracle (taps are
    /// zero synthetic embeddings), only bounds/determinism of the ring path
    /// previously untested beyond 2048.
    #[test]
    #[ignore]
    fn dflash_long_ring_smoke() {
        use crate::muse_cpu::MuseCpu;
        let target_path = std::env::var("INF_DFLASH_TARGET")
            .unwrap_or_else(|_| r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf".into());
        let draft_path = std::env::var("INF_DFLASH_SMOKE_DRAFT").unwrap_or_else(|_| {
            r"S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf".into()
        });
        let g = Gguf::open(&target_path).expect("open target");
        let tgt = MuseCpu::new(g, 4096).expect("MuseCpu");
        let t0 = Instant::now();
        let mut d = MuseDraft::open(&draft_path).expect("open draft");
        eprintln!(
            "[dflash-long] draft loaded {:.2}s",
            t0.elapsed().as_secs_f64()
        );
        let base = 2049usize;
        let taps = vec![0f32; base * DFLASH_TAP_ROW];
        let positions: Vec<usize> = (0..base).collect();
        let te = Instant::now();
        d.encode_inject(&tgt, &taps, &positions).expect("inject");
        eprintln!(
            "[dflash-long] encode+inject {base} positions (ring wrap) {:.1} ms",
            te.elapsed().as_secs_f64() * 1000.0
        );
        let td = Instant::now();
        let drafts = d.draft_block(&tgt, 589, base, 4).expect("draft block");
        eprintln!(
            "[dflash-long] draft block base={base} n=4 {:.1} ms -> {drafts:?}",
            td.elapsed().as_secs_f64() * 1000.0
        );
        assert_eq!(drafts.len(), 4);
        assert!(drafts.iter().all(|&t| (t as usize) < 202048));
        let drafts2 = d.draft_block(&tgt, 589, base, 4).expect("draft block 2");
        assert_eq!(drafts, drafts2, "ring draft must be deterministic");
    }

    fn argmax(v: &[f32]) -> u32 {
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
}
