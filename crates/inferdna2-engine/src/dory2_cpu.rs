//! Dory 2.0 4B (`dory2`) CPU f32 reference forward + GGUF weight loader.
//!
//! Reference implementation of the looped-depth dense hybrid in the
//! `shan18/llama.cpp` `nemotron-academia` fork (`src/models/dory2.cpp`,
//! `src/models/delta-net-base.cpp`, the CPU `ggml_compute_forward_gated_delta_net`
//! / `ggml_compute_forward_ssm_conv` ops, and the attention path). Keep this
//! file in sync with the fork; it is the truth for the GPU/Vulkan port.
//!
//! Schedule (physical 52 = 14 input + 24 recurrent + 14 output, run `L` loops):
//!   embed -> input stack (no conditioning) -> `input_h = state = cur`
//!   for k in 0..L:
//!     loop_input = state + input_h
//!     cur = loop_input; if k > 0: loop-entry seam (RMSNorm + FiLM + input mix)
//!     cur = recurrent stack (conditioning c_k, gate = gate(c_k) + 1)
//!     beta = sigmoid(state_update(loop_input)) * softplus(state_alpha)
//!     new_state = state + beta * (cur - state)
//!     gate = exit_gate(c_k) + (k == 0 ? 1 : 0)
//!     state = state + gate * (new_state - state)
//!   cur = state -> output stack (conditioning c_{L-1}) -> final RMSNorm -> lm_head
//!
//! Per-layer details (every physical layer p, virtual layer il):
//!   residual = x
//!   x = RMSNorm(x, attn_norm)
//!   if conditioned (il >= n_input): x = x * (loop_gamma(c) + 1) + loop_beta(c);
//!       adapter = loop_adapter_down @ x; adapter *= loop_adapter_gate(c);
//!       x += loop_adapter_up @ adapter; gate = loop_gate(c) + 1
//!   sub = MLP: ffn_down @ relu(ffn_up @ x)^2
//!       *:   NoPE GQA (24 q / 8 kv, hd 128, scale 1/sqrt(128)); KV cache slot
//!            per virtual layer (`per_loop`) or shared per physical layer
//!            (`last_loop`)
//!       M:   gated DeltaProduct, Householder m=3, conv k=4, d_inner 3072,
//!            state 64, groups 8, dt rank 96 (see `gdp_forward`)
//!   x = residual + (gate ? sub * gate : sub)
//!
//! Weights stay quantized in the mmap; every matmul dequantizes one row at a
//! time (`inferdna2_gguf::dequantize_row`) and dots it against the activation
//! rows, so the resident footprint is ~the GGUF size plus small f32 state.
//! All arithmetic is f32 (RMSNorm mean accumulated in f64 like ggml).

use std::collections::HashMap;
use std::time::Instant;

use inferdna2_gguf::{dequantize_row, f16_to_f32, GgmlType, Gguf};
use inferdna2_model::{validate_dory2, Dory2Config, ModelConfig};

/// Default model used for the reference run (niruai Q4_K_M requant, the
/// intended inf target and the file the fork oracle runs on).
pub const DORY2_DEFAULT_GGUF: &str =
    r"S:\work\inf\tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf";

/// Static description of one weight matrix in the GGUF data section.
/// `in_dim` / `out_dim` follow the fork's `{in, out}` GGUF dim order: row `r`
/// is output feature `r` and stores `in_dim` values (the weight is `[out, in]`
/// in row-major memory, `y[r] = sum_k w[r, k] * x[k]`).
#[derive(Debug, Clone, Copy)]
struct W {
    idx: usize,
    ty: GgmlType,
    in_dim: usize,
    out_dim: usize,
    row_bytes: usize,
}

/// Linear layer with bias (bias stored f32; the fork's `build_linear`).
#[derive(Debug, Clone)]
struct Lin {
    w: W,
    b: Vec<f32>,
}

#[derive(Debug, Clone)]
struct MlpWeights {
    up: W,
    down: W,
}

#[derive(Debug, Clone)]
struct AttnWeights {
    q: W,
    k: W,
    v: W,
    o: W,
}

/// GDP weights. `conv` is the raw F32 conv1d kernel in GGUF order
/// (`[4, 11264]` -> `conv[c * 4 + j]`).
#[derive(Debug, Clone)]
struct GdpWeights {
    q: W,
    k: W,
    v: W,
    z: W,
    alpha: W,
    beta: W,
    out: W,
    conv: Vec<f32>,
    ssm_a: Vec<f32>,
    dt: Vec<f32>,
    norm: Vec<f32>,
}

#[derive(Debug, Clone)]
enum Kind {
    Mlp(MlpWeights),
    Attn(AttnWeights),
    Gdp(GdpWeights),
}

/// Loop conditioning heads of one physical layer (`p >= n_input`).
#[derive(Debug, Clone)]
struct LayerCond {
    gamma: Lin,
    beta: Lin,
    gate: Lin,
    adapter_gate: Option<Lin>,
    adapter_up: Option<W>,
    adapter_down: Option<W>,
}

#[derive(Debug, Clone)]
struct PhysLayer {
    kind: Kind,
    attn_norm: Vec<f32>,
    cond: Option<LayerCond>,
}

#[derive(Debug, Clone)]
struct KvSlot {
    /// `[max_ctx][n_kv_head][head_dim]`, f32 (the CPU reference uses f32 KV).
    k: Vec<f32>,
    v: Vec<f32>,
}

#[derive(Debug, Clone)]
struct GdpState {
    /// Conv history: `(d_conv - 1)` columns of `conv_dim` floats, oldest first.
    conv: Vec<f32>,
    /// Delta-net state per value head: `[hv][sv][sk]` floats
    /// (`s[h * sv * sk + jv * sk + ik]` = `S[ik][jv]` for head `h`).
    s: Vec<f32>,
}

/// Mutable per-run state: attention KV cache, GDP recurrent/conv states and
/// the current position. All zero at the start of a prompt; every virtual M
/// layer owns its own GDP/conv state and every KV slot is per virtual `*`
/// layer in `per_loop` mode (see `n_kv_slots`).
#[derive(Debug, Clone)]
struct Dory2State {
    max_ctx: usize,
    pos: usize,
    kv: Vec<KvSlot>,
    gdp: Vec<GdpState>,
}

impl Dory2State {
    fn reset(&mut self) {
        for slot in &mut self.kv {
            slot.k.fill(0.0);
            slot.v.fill(0.0);
        }
        for gs in &mut self.gdp {
            gs.conv.fill(0.0);
            gs.s.fill(0.0);
        }
        self.pos = 0;
    }
}

/// Immutable model weights + geometry. Shared by all mutable state operations.
struct Core {
    g: Gguf,
    d: Dory2Config,
    loops: u32,
    kv_mode: String,
    n_embd: usize,
    n_vocab: usize,
    n_head: usize,
    n_kv_head: usize,
    hd: usize,
    eps: f32,
    gqa_ratio: usize,
    // GDP geometry
    hv: usize,
    hk: usize,
    sk: usize,
    sv: usize,
    m: usize,
    d_conv: usize,
    kd: usize,
    vd: usize,
    cd: usize,
    cond_hidden: usize,
    rank: usize,
    // global weights
    tok_embd: W,
    output: W,
    output_norm: Vec<f32>,
    cond_up: Lin,
    cond_down: Lin,
    entry_gamma: Lin,
    entry_beta: Lin,
    exit_gate: Lin,
    input_mix: Option<Lin>,
    state_update: Lin,
    entry_norm: Vec<f32>,
    state_alpha: Vec<f32>,
    layers: Vec<PhysLayer>,
    // virtual schedule
    physical: Vec<u32>,
    cond_k: Vec<Option<usize>>,
    kv_slot: Vec<Option<usize>>,
    gdp_slot: Vec<Option<usize>>,
    n_kv: usize,
    n_gdp: usize,
    conds: Vec<Vec<f32>>,
    threads: usize,
    /// Emulate the fork's CPU numerics: Q8_K (or Q8_0/BF16) activation
    /// quantization for quantized weight matmuls and f16 KV cache. Set
    /// `INF_DORY_PURE_F32=1` to disable and get the pure f32 reference.
    emulate: bool,
    /// Per-component switches for the emulation (default all on):
    /// `INF_DORY_EMU_QUANT`, `INF_DORY_EMU_KV`, `INF_DORY_EMU_Q` = 0/1.
    emu_quant: bool,
    emu_kv: bool,
    emu_q: bool,
    /// Activation quantization variant: 1 = Q8_K everywhere (fork K-quant
    /// vec_dot_type), 2 = Q8_0 everywhere (diagnostic), 3 = Q8_K only for the
    /// lm_head/output matmul, 4 = Q8_K except lm_head (diagnostics).
    emu_act: u8,
}

/// Result of one greedy generation run.
#[derive(Debug, Clone)]
pub struct Dory2GenResult {
    pub prompt_ids: Vec<u32>,
    pub generated_ids: Vec<u32>,
    /// Row-major f32 `[n_predict][n_vocab]` when logits were requested; row 0 is
    /// the last prompt position (predicts `generated_ids[0]`), row `i` is the
    /// position that predicts `generated_ids[i]`. Empty when not kept.
    pub logits: Vec<f32>,
    pub n_vocab: usize,
    pub loops: u32,
    pub prefill_seconds: f64,
    pub decode_seconds: f64,
}

/// CPU f32 reference for Dory 2.0 4B (`dory2`), loaded from a GGUF file.
pub struct Dory2Cpu {
    core: Core,
    state: Dory2State,
    /// Logits from the latest prefill/decode token (Session/chat/serve).
    last_logits: Vec<f32>,
}

impl Dory2Cpu {
    /// Load with the GGUF's default loop count and KV cache mode.
    pub fn load(path: &str) -> Result<Self, String> {
        Self::load_with(path, 0, None)
    }

    /// Load with an optional loop-count override (`1..=max_loops`) and KV cache
    /// mode override (`"per_loop"` / `"last_loop"`). `loops = 0` keeps the GGUF
    /// default (`dory2.num_loops`).
    pub fn load_with(path: &str, loops: u32, kv_mode: Option<&str>) -> Result<Self, String> {
        let threads = std::env::var("INF_DORY_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .clamp(1, 8)
            });
        let core = Core::load(path, loops, kv_mode, threads)?;
        let state = core.new_state(0);
        Ok(Self {
            core,
            state,
            last_logits: Vec::new(),
        })
    }

    pub fn loop_count(&self) -> u32 {
        self.core.loops
    }
    pub fn kv_cache_mode(&self) -> &str {
        &self.core.kv_mode
    }
    pub fn n_vocab(&self) -> usize {
        self.core.n_vocab
    }
    pub fn n_embd(&self) -> usize {
        self.core.n_embd
    }
    pub fn virtual_layers(&self) -> usize {
        self.core.physical.len()
    }
    pub fn n_kv_slots(&self) -> usize {
        self.core.n_kv
    }
    pub fn n_gdp_states(&self) -> usize {
        self.core.n_gdp
    }
    pub fn threads(&self) -> usize {
        self.core.threads
    }
    /// Per-loop conditioning vectors `c_k` (`k = 0..loops`), computed exactly as
    /// the CPU reference does (f32 graph embedding + loop_cond_up/down with the
    /// fork's Q8_K-emulated linear path). The GPU engine uploads these at load.
    pub fn conditions(&self) -> &[Vec<f32>] {
        &self.core.conds
    }
    pub fn config(&self) -> &Dory2Config {
        &self.core.d
    }
    pub fn model_path(&self) -> String {
        self.core.g.path.display().to_string()
    }

    /// Reset all recurrent/conv/KV state (start of a new prompt).
    pub fn reset(&mut self) {
        self.state.reset();
        self.last_logits.clear();
    }

    /// Pre-allocate state buffers for `ctx` positions (Session ctx). Call before
    /// prefill so decoding never has to grow the buffers mid-sequence.
    pub fn reserve_ctx(&mut self, ctx: usize) {
        let need = ctx.max(1);
        if self.state.max_ctx < need {
            self.state = self.core.new_state(need);
        }
    }

    /// Ensure capacity for `need` positions; only grows a fresh (pos == 0)
    /// state, never reallocating mid-sequence.
    fn ensure_ctx(&mut self, need: usize) -> Result<(), String> {
        if self.state.max_ctx >= need {
            return Ok(());
        }
        if self.state.pos == 0 {
            self.state = self.core.new_state(need.max(4096));
            Ok(())
        } else {
            Err(format!(
                "dory2 CPU: context capacity {} exceeded at pos {} (set ctx before prefill)",
                self.state.max_ctx, self.state.pos
            ))
        }
    }

    /// Session prefill (token-by-token; the stateful recurrent/conv/KV caches
    /// make prompt batching non-trivial). Stores the final position's logits.
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        if ids.is_empty() {
            return Ok(());
        }
        self.ensure_ctx(self.state.pos + ids.len() + 1)?;
        let logits = self.core.forward(&mut self.state, ids)?;
        self.last_logits = logits;
        Ok(())
    }

    /// Session decode: one token forward + logits.
    pub fn decode_token(&mut self, tok: u32) -> Result<(), String> {
        self.ensure_ctx(self.state.pos + 2)?;
        let logits = self.core.forward(&mut self.state, &[tok])?;
        self.last_logits = logits;
        Ok(())
    }

    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    pub fn pos(&self) -> u32 {
        self.state.pos as u32
    }

    /// No state rewind (recurrent/KV state is not snapshotted); position 0 resets.
    pub fn set_pos(&mut self, pos: u32) {
        if pos == 0 {
            self.reset();
        }
    }

    /// Greedy decode: prefill `prompt_ids`, then generate `n_predict` tokens
    /// (argmax, lowest id on ties — same as the fork oracle). The final
    /// generated token is not re-fed (matches `oracle_gen`).
    pub fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        n_predict: usize,
        keep_logits: bool,
    ) -> Result<Dory2GenResult, String> {
        if prompt_ids.is_empty() {
            return Err("dory2: prompt_ids is empty".into());
        }
        if n_predict == 0 {
            return Err("dory2: n_predict must be > 0".into());
        }
        let max_ctx = prompt_ids.len() + n_predict + 4;
        if self.state.max_ctx < max_ctx {
            self.state = self.core.new_state(max_ctx);
        } else {
            self.state.reset();
        }
        let n_vocab = self.core.n_vocab;
        let mut all: Vec<f32> = Vec::new();
        if keep_logits {
            all.reserve(n_predict * n_vocab);
        }

        let t0 = Instant::now();
        let mut logits = self.core.forward(&mut self.state, prompt_ids)?;
        let prefill_seconds = t0.elapsed().as_secs_f64();
        if keep_logits {
            all.extend_from_slice(&logits);
        }

        let mut generated = Vec::with_capacity(n_predict);
        let mut decode_seconds = 0.0f64;
        for step in 0..n_predict {
            let tok = argmax_lowest_id(&logits) as u32;
            generated.push(tok);
            if step + 1 < n_predict {
                let t1 = Instant::now();
                logits = self.core.forward(&mut self.state, &[tok])?;
                decode_seconds += t1.elapsed().as_secs_f64();
                if keep_logits {
                    all.extend_from_slice(&logits);
                }
            }
        }
        Ok(Dory2GenResult {
            prompt_ids: prompt_ids.to_vec(),
            generated_ids: generated,
            logits: all,
            n_vocab,
            loops: self.core.loops,
            prefill_seconds,
            decode_seconds,
        })
    }
}

// ---------------------------------------------------------------------------
// small numeric helpers (f32 forward, formulas mirrored from ggml-cpu)
// ---------------------------------------------------------------------------

#[inline]
fn silu(x: f32) -> f32 {
    // ggml_silu_f32: x / (1 + exp(-x))
    x / (1.0 + (-x).exp())
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    // ggml op_sigmoid: 1 / (1 + exp(-x))
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn softplus(x: f32) -> f32 {
    // ggml op_softplus: x > 20 ? x : log1p(exp(x))
    if x > 20.0 {
        x
    } else {
        (x.exp()).ln_1p()
    }
}

/// Dot product with 8 independent accumulators (lets the compiler vectorize
/// the reduction; the reference is f32 like ggml, not double).
#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let n = a.len();
    let chunks = n / 8;
    let (mut s0, mut s1, mut s2, mut s3) = (0f32, 0f32, 0f32, 0f32);
    let (mut s4, mut s5, mut s6, mut s7) = (0f32, 0f32, 0f32, 0f32);
    let mut i = 0usize;
    for _ in 0..chunks {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
        s4 += a[i + 4] * b[i + 4];
        s5 += a[i + 5] * b[i + 5];
        s6 += a[i + 6] * b[i + 6];
        s7 += a[i + 7] * b[i + 7];
        i += 8;
    }
    let mut sum = ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }
    sum
}

/// argmax with lowest id on ties (matches `oracle_gen` top-1 tie-break).
fn argmax_lowest_id(logits: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}

/// `ggml_rms_norm` over contiguous rows: double-precision sum of squares,
/// `scale = 1 / sqrt(mean + eps)` in f32, multiply by weight.
fn rms_norm_rows(x: &[f32], n_tok: usize, dim: usize, eps: f32, w: &[f32]) -> Vec<f32> {
    debug_assert_eq!(x.len(), n_tok * dim);
    debug_assert_eq!(w.len(), dim);
    let mut out = vec![0f32; n_tok * dim];
    for t in 0..n_tok {
        let row = &x[t * dim..(t + 1) * dim];
        let mut sum = 0f64;
        for &v in row {
            sum += (v as f64) * (v as f64);
        }
        let mean = (sum / dim as f64) as f32;
        let scale = 1.0f32 / (mean + eps).sqrt();
        let dst = &mut out[t * dim..(t + 1) * dim];
        for i in 0..dim {
            dst[i] = row[i] * scale * w[i];
        }
    }
    out
}

/// `build_gdn_l2_norm`: `rms_norm(x, eps / n) * (1 / sqrt(n))`, i.e.
/// `x / sqrt(sum(x^2) + eps)` with `eps` inside (n = 64, eps = 1e-6).
#[inline]
fn l2_norm_scale(v: &[f32], eps: f64) -> f32 {
    let mut sum = 0f64;
    for &x in v {
        sum += (x as f64) * (x as f64);
    }
    (1.0f64 / (sum + eps).sqrt()) as f32
}

fn row_bytes_for(ty: GgmlType, in_dim: usize) -> Result<usize, String> {
    let (be, bb) = ty
        .block_layout()
        .ok_or_else(|| format!("dory2: unsupported quant type {} (no block layout)", ty.name()))?;
    if (in_dim as u64) % be != 0 {
        return Err(format!(
            "dory2: row width {in_dim} is not a multiple of {} block size {be}",
            ty.name()
        ));
    }
    Ok(((in_dim as u64 / be) * bb) as usize)
}

fn mk_w(g: &Gguf, name: &str, in_dim: usize, out_dim: usize) -> Result<W, String> {
    let idx = g
        .tensor_index
        .get(name)
        .copied()
        .ok_or_else(|| format!("dory2: missing tensor '{name}'"))?;
    let t = &g.tensors[idx];
    let dims: Vec<u64> = t.dims.clone();
    if dims.len() != 2 || dims[0] != in_dim as u64 || dims[1] != out_dim as u64 {
        return Err(format!(
            "dory2: tensor '{name}' GGUF dims {dims:?}, expected [{in_dim}, {out_dim}] (dims are [in, out])"
        ));
    }
    let row_bytes = row_bytes_for(t.ty, in_dim)?;
    let expect = row_bytes * out_dim;
    if t.byte_size as usize != expect {
        return Err(format!(
            "dory2: tensor '{name}' byte size {} != {expect} ({out_dim} rows x {row_bytes} B, {})",
            t.byte_size,
            t.ty.name()
        ));
    }
    Ok(W {
        idx,
        ty: t.ty,
        in_dim,
        out_dim,
        row_bytes,
    })
}

/// Load a 1-D / small F32-or-quantized vector with exact expected GGUF dims.
fn vec_f32_dims(g: &Gguf, name: &str, dims: &[usize]) -> Result<Vec<f32>, String> {
    let idx = g
        .tensor_index
        .get(name)
        .copied()
        .ok_or_else(|| format!("dory2: missing tensor '{name}'"))?;
    let t = &g.tensors[idx];
    let got: Vec<u64> = t.dims.clone();
    let want: Vec<u64> = dims.iter().map(|&d| d as u64).collect();
    if got != want {
        return Err(format!(
            "dory2: tensor '{name}' GGUF dims {got:?}, expected {want:?}"
        ));
    }
    let n: usize = dims.iter().product();
    let bytes = g.tensor_bytes_at(idx);
    let mut v = vec![0f32; n];
    dequantize_row(t.ty, bytes, &mut v).map_err(|e| format!("dory2: dequant '{name}': {e}"))?;
    Ok(v)
}

fn vec_f32(g: &Gguf, name: &str, n: usize) -> Result<Vec<f32>, String> {
    vec_f32_dims(g, name, &[n])
}

fn env_flag(key: &str, default: bool) -> bool {
    match std::env::var(key).ok().as_deref() {
        Some("1") | Some("true") | Some("TRUE") | Some("on") => true,
        Some("0") | Some("false") | Some("FALSE") | Some("off") => false,
        _ => default,
    }
}

// ---------------------------------------------------------------------------
// fork CPU matmul numerics emulation
//
// In the fork's CPU backend a `ggml_mul_mat(weight, x)` with a quantized
// weight quantizes the *activation* rows `x` to the weight's `vec_dot_type`
// before the integer dot: Q4_K / Q5_K / Q6_K / IQ* use Q8_K (block 256),
// Q8_0 uses Q8_0 (block 32), BF16 uses BF16. The dot is then mathematically
// `sum(dequant(weight) * dequant(quant(x)))`; reproducing that here makes the
// f32 reference track the oracle's logits closely enough for greedy parity.
// The reference is more accurate than the oracle by design when this is off.
// ---------------------------------------------------------------------------

/// `vec_dot_type` selector for an activation row against a weight of type `ty`.
/// 0: f32 as-is, 1: Q8_K, 2: Q8_0, 3: BF16.
fn act_quant_kind(ty: GgmlType) -> u8 {
    use GgmlType::*;
    match ty {
        Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Q8_K | IQ1_S | IQ1_M | IQ2_XXS | IQ2_XS | IQ2_S
        | IQ3_XXS | IQ3_S | IQ4_XS => 1,
        Q4_0 | Q4_1 | Q5_0 | Q5_1 | Q8_0 | Q8_1 => 2,
        BF16 => 3,
        _ => 0,
    }
}

/// ggml `nearest_int`: round to nearest, ties to even, via the 1.5*2^23 trick.
#[inline]
fn nearest_int(fval: f32) -> i32 {
    let val = fval + 12582912.0f32;
    let i = val.to_bits() as i32;
    (i & 0x007fffff) - 0x00400000
}

/// IEEE round-to-nearest-even f32 -> f16 (what ggml's `GGML_FP32_TO_FP16` /
/// F16C `vcvtps2ph` does). `inferdna2_gguf::f32_to_f16` truncates, which is
/// fine for packing tests but too lossy for emulating the fork's f16 KV cache.
fn f32_to_f16_rn(f: f32) -> u16 {
    let bits = f.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x007f_ffff;
    if exp == 0xff {
        if frac != 0 {
            return sign | 0x7c00 | ((frac >> 13) as u16).max(1);
        }
        return sign | 0x7c00;
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = 0x0080_0000u32 | frac;
        let shift = (14 - e) as u32;
        let q = m >> shift;
        let guard = (m >> (shift - 1)) & 1;
        let sticky = (m & ((1u32 << (shift - 1)) - 1)) != 0;
        let q = if guard == 1 && (sticky || (q & 1) == 1) { q + 1 } else { q };
        if q >= 0x400 {
            return sign | (1 << 10); // rounded up to smallest normal
        }
        return sign | (q as u16);
    }
    let round = 0x0fff + ((frac >> 13) & 1);
    let frac_r = frac + round;
    let mant = frac_r >> 13;
    if mant >= 0x400 {
        if e + 1 >= 31 {
            return sign | 0x7c00;
        }
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | (mant as u16)
}

#[inline]
fn f16_round(x: f32) -> f32 {
    f16_to_f32(f32_to_f16_rn(x))
}

/// Mirror of `quantize_row_q8_K_ref` followed by `dequantize_row_q8_K`.
/// Block 256: `iscale = -127 / max` (max = signed value with largest |x|,
/// first wins), `q = min(127, nearest_int(iscale * x))`, `d = 1 / iscale`,
/// `x' = d * q`.
fn q8k_quantize_rows(x: &[f32], n_tok: usize, in_dim: usize) -> Vec<f32> {
    debug_assert_eq!(in_dim % 256, 0);
    let mut out = vec![0f32; x.len()];
    let nb = in_dim / 256;
    for t in 0..n_tok {
        for b in 0..nb {
            let s = &x[t * in_dim + b * 256..t * in_dim + (b + 1) * 256];
            let mut amax = 0f32;
            let mut max = 0f32;
            for &v in s {
                let ax = v.abs();
                if ax > amax {
                    amax = ax;
                    max = v;
                }
            }
            let o = &mut out[t * in_dim + b * 256..t * in_dim + (b + 1) * 256];
            if amax == 0.0 {
                continue;
            }
            let iscale = -127.0f32 / max;
            let d = 1.0f32 / iscale;
            for j in 0..256 {
                let q = nearest_int(iscale * s[j]).min(127);
                o[j] = d * q as f32;
            }
        }
    }
    out
}

/// Mirror of `quantize_row_q8_0_ref` + dequant: block 32, `d = f16(amax/127)`,
/// `q = round(x / d)`; `x' = q * d`.
fn q8_0_quantize_rows(x: &[f32], n_tok: usize, in_dim: usize) -> Vec<f32> {
    debug_assert_eq!(in_dim % 32, 0);
    let mut out = vec![0f32; x.len()];
    let nb = in_dim / 32;
    for t in 0..n_tok {
        for b in 0..nb {
            let s = &x[t * in_dim + b * 32..t * in_dim + (b + 1) * 32];
            let mut amax = 0f32;
            for &v in s {
                let a = v.abs();
                if a > amax {
                    amax = a;
                }
            }
            let o = &mut out[t * in_dim + b * 32..t * in_dim + (b + 1) * 32];
            let d = amax / 127.0f32;
            if d == 0.0 {
                continue;
            }
            let id = 1.0f32 / d;
            let d16 = f16_round(d);
            for j in 0..32 {
                let q = (s[j] * id).round().clamp(-127.0, 127.0);
                o[j] = q * d16;
            }
        }
    }
    out
}

/// Round activations to bf16 (the fork's BF16 `vec_dot_type`).
fn bf16_round_rows(x: &[f32], n_tok: usize, in_dim: usize) -> Vec<f32> {
    let mut out = vec![0f32; x.len()];
    for t in 0..n_tok {
        for i in 0..in_dim {
            let v = x[t * in_dim + i];
            let bits = v.to_bits();
            let lsb = (bits >> 16) & 1;
            let rounded = (bits.wrapping_add(0x7fff + lsb)) & 0xffff_0000;
            out[t * in_dim + i] = f32::from_bits(rounded);
        }
    }
    out
}

impl Core {
    fn load(path: &str, loops: u32, kv_mode: Option<&str>, threads: usize) -> Result<Self, String> {
        let g = Gguf::open(path).map_err(|e| format!("dory2: open '{path}': {e}"))?;
        let cfg = ModelConfig::from_gguf(&g).map_err(|e| format!("dory2: parse config: {e}"))?;
        if cfg.arch != "dory2" {
            return Err(format!(
                "dory2: '{}' has architecture '{}', expected 'dory2'",
                path, cfg.arch
            ));
        }
        validate_dory2(&g, &cfg)?;
        let d = cfg
            .dory
            .clone()
            .ok_or_else(|| "dory2: ModelConfig has no dory2 section".to_string())?;

        let loops = if loops == 0 { d.n_loops } else { loops };
        if loops == 0 || loops > d.max_loops.max(1) {
            return Err(format!(
                "dory2: loop count {loops} outside 1..={} (max_loops from config)",
                d.max_loops
            ));
        }
        let kv_mode = kv_mode.unwrap_or(&d.kv_cache_mode).to_string();
        if kv_mode != "per_loop" && kv_mode != "last_loop" {
            return Err(format!(
                "dory2: recurrent_kv_cache_mode must be 'per_loop' or 'last_loop', got '{kv_mode}'"
            ));
        }

        let n_embd = cfg.hidden as usize;
        let n_vocab = cfg.vocab as usize;
        let n_ff = cfg.ffn as usize;
        let n_head = cfg.n_heads as usize;
        let n_kv_head = cfg.n_kv_heads as usize;
        let hd = cfg.head_dim as usize;
        let eps = cfg.rms_eps;
        if n_head == 0 || n_kv_head == 0 || n_head % n_kv_head != 0 || hd == 0 {
            return Err(format!(
                "dory2: bad attention geometry heads={n_head} kv={n_kv_head} hd={hd}"
            ));
        }
        let gqa_ratio = n_head / n_kv_head;

        let n_input = d.n_input as usize;
        let n_recurrent = d.n_recurrent as usize;
        let n_output = d.n_output as usize;
        let pat: Vec<u8> = d.layer_pattern.bytes().collect();
        if pat.len() != n_input + n_recurrent + n_output {
            return Err(format!(
                "dory2: layer_pattern len {} != {}",
                pat.len(),
                n_input + n_recurrent + n_output
            ));
        }

        // GDP geometry (all from metadata; see dory2.cpp / llama-hparams.cpp).
        let hv = d.ssm_dt_rank as usize;
        let hk = d.ssm_groups as usize;
        let sk = d.ssm_state as usize;
        let inner = d.ssm_inner as usize;
        let m = d.ssm_householder as usize;
        let d_conv = d.ssm_conv as usize;
        if hv == 0 || hk == 0 || sk == 0 || m == 0 || inner % hv != 0 || hv % hk != 0 || d_conv < 2 {
            return Err(format!(
                "dory2: bad GDP geometry hv={hv} hk={hk} sk={sk} inner={inner} m={m} conv={d_conv}"
            ));
        }
        let sv = inner / hv;
        let kd = hk * sk;
        let vd = inner;
        let cd = m * vd + (m + 1) * kd;
        let cond_hidden = d.cond_hidden as usize;
        let rank = d.adapter_rank as usize;
        if cond_hidden == 0 || cond_hidden % 2 != 0 || cond_hidden > n_embd {
            return Err(format!("dory2: bad loop cond hidden size {cond_hidden}"));
        }
        if rank > n_embd {
            return Err(format!("dory2: adapter rank {rank} > n_embd {n_embd}"));
        }

        // ---- global tensors ----
        let tok_embd = mk_w(&g, "token_embd.weight", n_embd, n_vocab)?;
        let output = if g.tensor_index.contains_key("output.weight") {
            mk_w(&g, "output.weight", n_embd, n_vocab)?
        } else {
            // fork: TENSOR_NOT_REQUIRED, falls back to duplicated token_embd
            tok_embd
        };
        let output_norm = vec_f32(&g, "output_norm.weight", n_embd)?;
        let cond_up = Lin {
            w: mk_w(&g, "loop_cond_up.weight", 2 * cond_hidden, cond_hidden)?,
            b: vec_f32(&g, "loop_cond_up.bias", cond_hidden)?,
        };
        let cond_down = Lin {
            w: mk_w(&g, "loop_cond_down.weight", cond_hidden, cond_hidden)?,
            b: vec_f32(&g, "loop_cond_down.bias", cond_hidden)?,
        };
        let entry_gamma = Lin {
            w: mk_w(&g, "loop_entry_gamma.weight", cond_hidden, n_embd)?,
            b: vec_f32(&g, "loop_entry_gamma.bias", n_embd)?,
        };
        let entry_beta = Lin {
            w: mk_w(&g, "loop_entry_beta.weight", cond_hidden, n_embd)?,
            b: vec_f32(&g, "loop_entry_beta.bias", n_embd)?,
        };
        let exit_gate = Lin {
            w: mk_w(&g, "loop_exit_gate.weight", cond_hidden, n_embd)?,
            b: vec_f32(&g, "loop_exit_gate.bias", n_embd)?,
        };
        let input_mix = if d.input_mixing {
            Some(Lin {
                w: mk_w(&g, "loop_input_mix.weight", cond_hidden, n_embd)?,
                b: vec_f32(&g, "loop_input_mix.bias", n_embd)?,
            })
        } else {
            None
        };
        let state_update = Lin {
            w: mk_w(&g, "state_update.weight", n_embd, n_embd)?,
            b: vec_f32(&g, "state_update.bias", n_embd)?,
        };
        let entry_norm = vec_f32(&g, "loop_entry_norm.weight", n_embd)?;
        let state_alpha = vec_f32(&g, "state_alpha.weight", n_embd)?;

        // ---- physical layers ----
        let mut layers: Vec<PhysLayer> = Vec::with_capacity(pat.len());
        for p in 0..pat.len() {
            let pre = format!("blk.{p}.");
            let attn_norm = vec_f32(&g, &format!("{pre}attn_norm.weight"), n_embd)?;
            let cond = if p >= n_input {
                let cpre = format!("{pre}loop_");
                let adapter_gate = if rank > 0 {
                    Some(Lin {
                        w: mk_w(&g, &format!("{cpre}adapter_gate.weight"), cond_hidden, rank)?,
                        b: vec_f32(&g, &format!("{cpre}adapter_gate.bias"), rank)?,
                    })
                } else {
                    None
                };
                let (adapter_up, adapter_down) = if rank > 0 {
                    (
                        Some(mk_w(&g, &format!("{cpre}adapter_up.weight"), rank, n_embd)?),
                        Some(mk_w(&g, &format!("{cpre}adapter_down.weight"), n_embd, rank)?),
                    )
                } else {
                    (None, None)
                };
                Some(LayerCond {
                    gamma: Lin {
                        w: mk_w(&g, &format!("{cpre}gamma.weight"), cond_hidden, n_embd)?,
                        b: vec_f32(&g, &format!("{cpre}gamma.bias"), n_embd)?,
                    },
                    beta: Lin {
                        w: mk_w(&g, &format!("{cpre}beta.weight"), cond_hidden, n_embd)?,
                        b: vec_f32(&g, &format!("{cpre}beta.bias"), n_embd)?,
                    },
                    gate: Lin {
                        w: mk_w(&g, &format!("{cpre}gate.weight"), cond_hidden, n_embd)?,
                        b: vec_f32(&g, &format!("{cpre}gate.bias"), n_embd)?,
                    },
                    adapter_gate,
                    adapter_up,
                    adapter_down,
                })
            } else {
                None
            };
            let kind = match pat[p] {
                b'-' => Kind::Mlp(MlpWeights {
                    up: mk_w(&g, &format!("{pre}ffn_up.weight"), n_embd, n_ff)?,
                    down: mk_w(&g, &format!("{pre}ffn_down.weight"), n_ff, n_embd)?,
                }),
                b'*' => Kind::Attn(AttnWeights {
                    q: mk_w(&g, &format!("{pre}attn_q.weight"), n_embd, n_head * hd)?,
                    k: mk_w(&g, &format!("{pre}attn_k.weight"), n_embd, n_kv_head * hd)?,
                    v: mk_w(&g, &format!("{pre}attn_v.weight"), n_embd, n_kv_head * hd)?,
                    o: mk_w(
                        &g,
                        &format!("{pre}attn_output.weight"),
                        n_head * hd,
                        n_embd,
                    )?,
                }),
                b'M' => {
                    let conv = vec_f32_dims(&g, &format!("{pre}ssm_conv1d.weight"), &[d_conv, cd])?;
                    Kind::Gdp(GdpWeights {
                        q: mk_w(&g, &format!("{pre}attn_q.weight"), n_embd, kd)?,
                        k: mk_w(&g, &format!("{pre}attn_k.weight"), n_embd, m * kd)?,
                        v: mk_w(&g, &format!("{pre}attn_v.weight"), n_embd, m * vd)?,
                        z: mk_w(&g, &format!("{pre}attn_gate.weight"), n_embd, vd)?,
                        alpha: mk_w(&g, &format!("{pre}ssm_alpha.weight"), n_embd, hv)?,
                        beta: mk_w(&g, &format!("{pre}ssm_beta.weight"), n_embd, m * hv)?,
                        out: mk_w(&g, &format!("{pre}ssm_out.weight"), vd, n_embd)?,
                        conv,
                        ssm_a: vec_f32(&g, &format!("{pre}ssm_a"), hv)?,
                        dt: vec_f32(&g, &format!("{pre}ssm_dt.bias"), hv)?,
                        norm: vec_f32(&g, &format!("{pre}ssm_norm.weight"), vd)?,
                    })
                }
                other => {
                    return Err(format!(
                        "dory2: layer pattern char '{}' at physical {p}",
                        other as char
                    ))
                }
            };
            layers.push(PhysLayer {
                kind,
                attn_norm,
                cond,
            });
        }

        // ---- virtual schedule (mirrors dory2.cpp load_arch_hparams) ----
        let physical: Vec<u32> = d.physical_schedule(loops);
        let n_virtual = physical.len();
        let mut cond_k = vec![None; n_virtual];
        for il in 0..n_virtual {
            if il < n_input {
                cond_k[il] = None;
            } else if il < n_input + n_recurrent * loops as usize {
                cond_k[il] = Some((il - n_input) / n_recurrent);
            } else {
                cond_k[il] = Some(loops as usize - 1);
            }
        }
        let mut kv_slot: Vec<Option<usize>> = vec![None; n_virtual];
        let mut kv_map: HashMap<u32, usize> = HashMap::new();
        let mut n_kv = 0usize;
        for il in 0..n_virtual {
            let p = physical[il];
            if pat[p as usize] != b'*' {
                continue;
            }
            let in_rec = p as usize >= n_input && (p as usize) < n_input + n_recurrent;
            // fork: cache_layer[il] = (recurrent_attn && last_loop) ? p : il
            let key = if in_rec && kv_mode == "last_loop" {
                p
            } else {
                il as u32
            };
            let slot = *kv_map.entry(key).or_insert_with(|| {
                let s = n_kv;
                n_kv += 1;
                s
            });
            kv_slot[il] = Some(slot);
        }
        // Effective slot count for the runtime KV mode (cfg.n_kv_slots() reflects
        // the GGUF metadata mode only, and the mode can be overridden here).
        let mut expect_kv = 0usize;
        for (p, c) in pat.iter().enumerate() {
            if *c != b'*' {
                continue;
            }
            let in_rec = p >= n_input && p < n_input + n_recurrent;
            expect_kv += if !in_rec || kv_mode == "last_loop" {
                1
            } else {
                loops as usize
            };
        }
        if n_kv != expect_kv {
            return Err(format!(
                "dory2: internal KV slot count {n_kv} != expected {expect_kv} for kv_mode '{kv_mode}', L={loops}"
            ));
        }
        let mut gdp_slot: Vec<Option<usize>> = vec![None; n_virtual];
        let mut n_gdp = 0usize;
        for il in 0..n_virtual {
            let p = physical[il];
            if pat[p as usize] == b'M' {
                gdp_slot[il] = Some(n_gdp);
                n_gdp += 1;
            }
        }

        let mut core = Core {
            g,
            d,
            loops,
            kv_mode,
            n_embd,
            n_vocab,
            n_head,
            n_kv_head,
            hd,
            eps,
            gqa_ratio,
            hv,
            hk,
            sk,
            sv,
            m,
            d_conv,
            kd,
            vd,
            cd,
            cond_hidden,
            rank,
            tok_embd,
            output,
            output_norm,
            cond_up,
            cond_down,
            entry_gamma,
            entry_beta,
            exit_gate,
            input_mix,
            state_update,
            entry_norm,
            state_alpha,
            layers,
            physical,
            cond_k,
            kv_slot,
            gdp_slot,
            n_kv,
            n_gdp,
            conds: Vec::new(),
            threads,
            emulate: !matches!(
                std::env::var("INF_DORY_PURE_F32").as_deref(),
                Ok("1") | Ok("true") | Ok("TRUE")
            ),
            emu_quant: env_flag("INF_DORY_EMU_QUANT", true),
            emu_kv: env_flag("INF_DORY_EMU_KV", true),
            emu_q: env_flag("INF_DORY_EMU_Q", true),
            emu_act: std::env::var("INF_DORY_EMU_ACT")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .filter(|&v| (1..=4).contains(&v))
                .unwrap_or(1),
        };
        let budget = (core.loops.min(core.d.max_loops) as f32) / (core.d.max_loops as f32);
        let conds: Vec<Vec<f32>> = (0..core.loops)
            .map(|k| {
                let progress = (k + 1) as f32 / core.loops as f32;
                core.build_condition(progress, budget)
            })
            .collect();
        core.conds = conds;
        Ok(core)
    }

    fn new_state(&self, max_ctx: usize) -> Dory2State {
        let max_ctx = max_ctx.max(1);
        let kv_len = max_ctx * self.n_kv_head * self.hd;
        let kv = (0..self.n_kv)
            .map(|_| KvSlot {
                k: vec![0f32; kv_len],
                v: vec![0f32; kv_len],
            })
            .collect();
        let gdp = (0..self.n_gdp)
            .map(|_| GdpState {
                conv: vec![0f32; (self.d_conv - 1) * self.cd],
                s: vec![0f32; self.hv * self.sv * self.sk],
            })
            .collect();
        Dory2State {
            max_ctx,
            pos: 0,
            kv,
            gdp,
        }
    }

    /// `build_condition` from dory2.cpp: sinusoidal progress/budget embedding
    /// (f32 graph ops in the fork) -> cond_up -> SiLU -> cond_down.
    fn build_condition(&self, progress: f32, budget: f32) -> Vec<f32> {
        let half = self.cond_hidden / 2;
        let mut emb = vec![0f32; 2 * self.cond_hidden];
        let scale_k = -((100.0f32).ln()) / (half as f32);
        for i in 0..half {
            let arg = (i as f32) * scale_k;
            let freq = arg.exp();
            let ap = freq * (100.0f32 * progress);
            let ab = freq * (100.0f32 * budget);
            emb[i] = ap.cos();
            emb[half + i] = ap.sin();
            emb[2 * half + i] = ab.cos();
            emb[3 * half + i] = ab.sin();
        }
        let up = self.linear(&self.cond_up, &emb);
        let mut act = up;
        for v in &mut act {
            *v = silu(*v);
        }
        self.linear(&self.cond_down, &act)
    }

    /// `build_linear`: y = W @ x + b (bias optional in caller).
    fn linear(&self, l: &Lin, x: &[f32]) -> Vec<f32> {
        let mut y = self.matmul(&l.w, x, 1);
        debug_assert_eq!(y.len(), l.w.out_dim);
        for i in 0..l.w.out_dim {
            y[i] += l.b[i];
        }
        y
    }

    fn read_row(&self, w: &W, row: usize, out: &mut [f32]) {
        debug_assert_eq!(out.len(), w.in_dim);
        debug_assert!(row < w.out_dim);
        let bytes = self.g.tensor_bytes_at(w.idx);
        let start = row * w.row_bytes;
        dequantize_row(w.ty, &bytes[start..start + w.row_bytes], out)
            .expect("dory2: dequantize_row failed for validated weight row");
    }

    /// y = W @ x for `n_tok` rows of `x` (`[n_tok][in_dim]`), returning
    /// `[n_tok][out_dim]`. Rows are split across `self.threads`; each row is
    /// dequantized once into a small scratch buffer and dotted against every
    /// token row.
    fn matmul(&self, w: &W, x: &[f32], n_tok: usize) -> Vec<f32> {
        let in_dim = w.in_dim;
        let out_dim = w.out_dim;
        debug_assert_eq!(x.len(), n_tok * in_dim);
        let bytes = self.g.tensor_bytes_at(w.idx);
        debug_assert_eq!(bytes.len(), out_dim * w.row_bytes);
        // Fork CPU emulation: quantize activation rows to the weight's
        // vec_dot_type before the dot product (Q8_K for K-quants, Q8_0 for
        // Q8_0 weights, BF16 for BF16 weights). See the module comment above.
        let mut act_kind = act_quant_kind(w.ty);
        let quantize = self.emulate
            && self.emu_quant
            && act_kind != 0
            && match self.emu_act {
                1 => true,
                2 => {
                    act_kind = 2;
                    true
                }
                3 => w.idx == self.output.idx,
                4 => w.idx != self.output.idx,
                _ => true,
            };
        let xq_store: Vec<f32>;
        let x_eff: &[f32] = if !quantize {
            x
        } else {
            match act_kind {
                1 => {
                    xq_store = q8k_quantize_rows(x, n_tok, in_dim);
                    &xq_store
                }
                2 => {
                    xq_store = q8_0_quantize_rows(x, n_tok, in_dim);
                    &xq_store
                }
                3 => {
                    xq_store = bf16_round_rows(x, n_tok, in_dim);
                    &xq_store
                }
                _ => x,
            }
        };
        let work = out_dim * in_dim * n_tok;
        let threads = if work >= 1_500_000 && out_dim >= 2 {
            self.threads.min(out_dim)
        } else {
            1
        };
        if threads <= 1 {
            let mut y = vec![0f32; n_tok * out_dim];
            let mut rowbuf = vec![0f32; in_dim];
            for r in 0..out_dim {
                let start = r * w.row_bytes;
                dequantize_row(w.ty, &bytes[start..start + w.row_bytes], &mut rowbuf)
                    .expect("dory2: dequantize_row failed for validated weight row");
                for t in 0..n_tok {
                    y[t * out_dim + r] =
                        dot_f32(&rowbuf, &x_eff[t * in_dim..(t + 1) * in_dim]);
                }
            }
            return y;
        }
        // Threads own a contiguous range of output rows and write a transposed
        // `[out_dim][n_tok]` buffer; we transpose to `[n_tok][out_dim]` after.
        let rows_per = (out_dim + threads - 1) / threads;
        let mut yt = vec![0f32; out_dim * n_tok];
        let mut scratch = vec![0f32; threads * in_dim];
        std::thread::scope(|scope| {
            for (ti, (chunk, rowbuf)) in yt
                .chunks_mut(rows_per * n_tok)
                .zip(scratch.chunks_mut(in_dim))
                .enumerate()
            {
                let r0 = ti * rows_per;
                let nr = chunk.len() / n_tok;
                scope.spawn(move || {
                    for rr in 0..nr {
                        let r = r0 + rr;
                        let start = r * w.row_bytes;
                        dequantize_row(w.ty, &bytes[start..start + w.row_bytes], rowbuf)
                            .expect("dory2: dequantize_row failed for validated weight row");
                        let dst = &mut chunk[rr * n_tok..(rr + 1) * n_tok];
                        for t in 0..n_tok {
                            dst[t] =
                                dot_f32(rowbuf, &x_eff[t * in_dim..(t + 1) * in_dim]);
                        }
                    }
                });
            }
        });
        let mut y = vec![0f32; n_tok * out_dim];
        for r in 0..out_dim {
            for t in 0..n_tok {
                y[t * out_dim + r] = yt[r * n_tok + t];
            }
        }
        y
    }

    fn embed_tokens(&self, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let n_tok = tokens.len();
        let mut out = vec![0f32; n_tok * self.n_embd];
        for (t, &tok) in tokens.iter().enumerate() {
            let tok = tok as usize;
            if tok >= self.n_vocab {
                return Err(format!(
                    "dory2: token id {tok} out of range (vocab {})",
                    self.n_vocab
                ));
            }
            self.read_row(
                &self.tok_embd,
                tok,
                &mut out[t * self.n_embd..(t + 1) * self.n_embd],
            );
        }
        Ok(out)
    }

    /// One forward over `tokens` appended at `state.pos`; returns logits of the
    /// **last** token (`[n_vocab]`) and advances `state.pos` by `tokens.len()`.
    fn forward(&self, state: &mut Dory2State, tokens: &[u32]) -> Result<Vec<f32>, String> {
        let n_tok = tokens.len();
        if n_tok == 0 {
            return Err("dory2: empty token batch".into());
        }
        let start_pos = state.pos;
        if start_pos + n_tok > state.max_ctx {
            return Err(format!(
                "dory2: context overflow (pos {start_pos} + {n_tok} > max_ctx {})",
                state.max_ctx
            ));
        }
        let n_embd = self.n_embd;
        let n_input = self.d.n_input as usize;
        let n_recurrent = self.d.n_recurrent as usize;
        let n_output = self.d.n_output as usize;
        let loops = self.loops as usize;

        let mut cur = self.embed_tokens(tokens)?;

        // input stack, unconditioned
        for il in 0..n_input {
            cur = self.run_layer(state, il, cur, n_tok, start_pos)?;
        }
        let input_h = cur.clone();
        let mut st = cur;

        for k in 0..loops {
            let c = &self.conds[k];
            let loop_input: Vec<f32> = st
                .iter()
                .zip(input_h.iter())
                .map(|(a, b)| a + b)
                .collect();
            let mut cur = loop_input.clone();
            if k > 0 {
                // loop entry seam:
                //   rms(loop_input, entry_norm) * (entry_gamma(c) + 1) + entry_beta(c)
                //   + input_h * input_mix(c)
                let gamma = self.linear(&self.entry_gamma, c);
                let beta = self.linear(&self.entry_beta, c);
                let mut x = rms_norm_rows(&cur, n_tok, n_embd, self.eps, &self.entry_norm);
                for t in 0..n_tok {
                    let row = &mut x[t * n_embd..(t + 1) * n_embd];
                    for d in 0..n_embd {
                        row[d] = row[d] * (gamma[d] + 1.0) + beta[d];
                    }
                }
                if let Some(im) = &self.input_mix {
                    let mix = self.linear(im, c);
                    for t in 0..n_tok {
                        let row = &mut x[t * n_embd..(t + 1) * n_embd];
                        let ih = &input_h[t * n_embd..(t + 1) * n_embd];
                        for d in 0..n_embd {
                            row[d] += ih[d] * mix[d];
                        }
                    }
                }
                cur = x;
            }
            // recurrent stack
            for i in 0..n_recurrent {
                let il = n_input + k * n_recurrent + i;
                cur = self.run_layer(state, il, cur, n_tok, start_pos)?;
            }
            // loop exit: state carries the updated hidden state
            // state_update is the only linear applied to the batched loop_input
            let mut upd = self.matmul(&self.state_update.w, &loop_input, n_tok);
            for t in 0..n_tok {
                for d in 0..n_embd {
                    upd[t * n_embd + d] += self.state_update.b[d];
                }
            }
            let alpha = &self.state_alpha;
            let mut alpha_sp = vec![0f32; n_embd];
            for d in 0..n_embd {
                alpha_sp[d] = softplus(alpha[d]);
            }
            let gate_vec = self.linear(&self.exit_gate, c);
            let mut next_state = vec![0f32; n_tok * n_embd];
            for t in 0..n_tok {
                for d in 0..n_embd {
                    let beta = sigmoid(upd[t * n_embd + d]) * alpha_sp[d];
                    let old = st[t * n_embd + d];
                    let nw = old + beta * (cur[t * n_embd + d] - old);
                    let g = gate_vec[d] + if k == 0 { 1.0 } else { 0.0 };
                    next_state[t * n_embd + d] = old + g * (nw - old);
                }
            }
            st = next_state;
        }

        // output stack, conditioned on the final loop's condition
        let mut out = st;
        let last_cond = loops - 1;
        for i in 0..n_output {
            let il = n_input + loops * n_recurrent + i;
            debug_assert_eq!(self.cond_k[il], Some(last_cond));
            out = self.run_layer(state, il, out, n_tok, start_pos)?;
        }

        // final RMSNorm + lm_head on the last position only
        let last_row = &out[(n_tok - 1) * n_embd..n_tok * n_embd];
        let normed = rms_norm_rows(last_row, 1, n_embd, self.eps, &self.output_norm);
        let logits = self.matmul(&self.output, &normed, 1);
        debug_assert_eq!(logits.len(), self.n_vocab);
        state.pos += n_tok;
        Ok(logits)
    }

    /// dory2.cpp `build_layer`: residual add + norm + (FiLM + adapter) +
    /// sublayer + gate.
    fn run_layer(
        &self,
        state: &mut Dory2State,
        il: usize,
        x: Vec<f32>,
        n_tok: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        let n_embd = self.n_embd;
        let p = self.physical[il] as usize;
        let layer = &self.layers[p];
        let mut cur = rms_norm_rows(&x, n_tok, n_embd, self.eps, &layer.attn_norm);
        let mut gate: Option<Vec<f32>> = None;

        if let Some(k) = self.cond_k[il] {
            let c = &self.conds[k];
            let lc = layer
                .cond
                .as_ref()
                .ok_or_else(|| format!("dory2: missing loop conditioning for physical layer {p}"))?;
            let gamma = self.linear(&lc.gamma, c);
            let beta = self.linear(&lc.beta, c);
            let g = self.linear(&lc.gate, c);
            for t in 0..n_tok {
                let row = &mut cur[t * n_embd..(t + 1) * n_embd];
                for d in 0..n_embd {
                    row[d] = row[d] * (gamma[d] + 1.0) + beta[d];
                }
            }
            // gate residual: x + sub * (loop_gate(c) + 1)
            let mut gv = vec![0f32; n_tok * n_embd];
            for t in 0..n_tok {
                for d in 0..n_embd {
                    gv[t * n_embd + d] = g[d] + 1.0;
                }
            }
            gate = Some(gv);
            // rank-r loop adapter: x += adapter_up @ (adapter_down @ x * adapter_gate(c))
            if self.rank > 0 {
                if let (Some(ag), Some(up), Some(down)) =
                    (&lc.adapter_gate, &lc.adapter_up, &lc.adapter_down)
                {
                    let mut ad = self.matmul(down, &cur, n_tok); // [n_tok, rank]
                    let agv = self.linear(ag, c); // [rank]
                    for t in 0..n_tok {
                        for r in 0..self.rank {
                            ad[t * self.rank + r] *= agv[r];
                        }
                    }
                    let upy = self.matmul(up, &ad, n_tok); // [n_tok, n_embd]
                    for i in 0..n_tok * n_embd {
                        cur[i] += upy[i];
                    }
                }
            }
        }

        let sub = match &layer.kind {
            Kind::Mlp(m) => {
                let up = self.matmul(&m.up, &cur, n_tok);
                let mut act = up;
                for v in &mut act {
                    let r = if *v > 0.0 { *v } else { 0.0 };
                    *v = r * r;
                }
                self.matmul(&m.down, &act, n_tok)
            }
            Kind::Attn(a) => self.attn_forward(state, il, a, &cur, n_tok, start_pos)?,
            Kind::Gdp(g) => self.gdp_forward(state, il, g, &cur, n_tok)?,
        };

        let mut out = x;
        match gate {
            Some(gv) => {
                for i in 0..n_tok * n_embd {
                    out[i] += sub[i] * gv[i];
                }
            }
            None => {
                for i in 0..n_tok * n_embd {
                    out[i] += sub[i];
                }
            }
        }
        Ok(out)
    }

    /// NoPE full GQA: 24 q heads / 8 kv heads, head_dim 128, no RoPE, no QK
    /// norm, scale 1/sqrt(128), causal over the per-virtual-layer KV slot.
    fn attn_forward(
        &self,
        state: &mut Dory2State,
        il: usize,
        a: &AttnWeights,
        x: &[f32],
        n_tok: usize,
        start_pos: usize,
    ) -> Result<Vec<f32>, String> {
        let slot = self
            .kv_slot[il]
            .ok_or_else(|| format!("dory2: virtual layer {il} has no KV slot"))?;
        let nq = self.n_head;
        let nkv = self.n_kv_head;
        let hd = self.hd;
        let q_dim = nq * hd;
        let kv_dim = nkv * hd;
        let mut q = self.matmul(&a.q, x, n_tok); // [n_tok, nq*hd]
        let mut k = self.matmul(&a.k, x, n_tok); // [n_tok, nkv*hd]
        let mut v = self.matmul(&a.v, x, n_tok); // [n_tok, nkv*hd]
        // fork CPU flash attention: K/V live in the default f16 KV cache and
        // the query row is converted to f16 (k_vec_dot_type = F16) before the
        // KQ dot; softmax and V accumulation stay f32.
        if self.emulate && self.emu_q {
            for val in q.iter_mut() {
                *val = f16_round(*val);
            }
        }
        if self.emulate && self.emu_kv {
            for val in k.iter_mut() {
                *val = f16_round(*val);
            }
            for val in v.iter_mut() {
                *val = f16_round(*val);
            }
        }
        {
            let kv = &mut state.kv[slot];
            for t in 0..n_tok {
                let pos = start_pos + t;
                let off = pos * kv_dim;
                kv.k[off..off + kv_dim].copy_from_slice(&k[t * kv_dim..(t + 1) * kv_dim]);
                kv.v[off..off + kv_dim].copy_from_slice(&v[t * kv_dim..(t + 1) * kv_dim]);
            }
        }
        let scale = 1.0f32 / (hd as f32).sqrt();
        let kv = &state.kv[slot];
        let max_rows = start_pos + n_tok;
        let mut attn = vec![0f32; n_tok * q_dim];
        let mut scores = vec![0f32; max_rows.max(1)];
        let mut probs = vec![0f32; max_rows.max(1)];
        for t in 0..n_tok {
            let limit = start_pos + t;
            for hq in 0..nq {
                let hk = hq / self.gqa_ratio;
                let qv = &q[t * q_dim + hq * hd..t * q_dim + (hq + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for pos in 0..=limit {
                    let kp = &kv.k[pos * kv_dim + hk * hd..pos * kv_dim + (hk + 1) * hd];
                    let s = dot_f32(qv, kp) * scale;
                    scores[pos] = s;
                    if s > mx {
                        mx = s;
                    }
                }
                let mut sum = 0f64;
                for pos in 0..=limit {
                    let e = (scores[pos] - mx).exp();
                    probs[pos] = e;
                    sum += e as f64;
                }
                let inv = (1.0f64 / sum) as f32;
                let ov = &mut attn[t * q_dim + hq * hd..t * q_dim + (hq + 1) * hd];
                for pos in 0..=limit {
                    let pr = probs[pos] * inv;
                    let vp = &kv.v[pos * kv_dim + hk * hd..pos * kv_dim + (hk + 1) * hd];
                    for d in 0..hd {
                        ov[d] += pr * vp[d];
                    }
                }
            }
        }
        Ok(self.matmul(&a.o, &attn, n_tok))
    }

    /// Gated DeltaProduct (`build_gdp` in dory2.cpp + CPU `gated_delta_net`):
    ///   v,k,q = conv4(mixed=[v|k|q]) split at [m*vd | m*kd | kd] -> silu
    ///   k,q L2-normalized (eps 1e-6) over sk=64; q shared across m subtasks
    ///   g = softplus(ssm_alpha(x)+ssm_dt) * ssm_a, decay exp(g) only on j=0
    ///   beta = sigmoid(ssm_beta(x)); state S[sk,sv] per value head
    ///   per substep j: S *= decay; delta = (v_j - S k_j) * beta_j;
    ///                  S += k_j delta^T; out_j = 0.125 * S q
    ///   output = out_{j=m-1} * silu(z); grouped RMSNorm (8 x 384) * ssm_norm;
    ///   ssm_out.
    fn gdp_forward(
        &self,
        state: &mut Dory2State,
        il: usize,
        g: &GdpWeights,
        x: &[f32],
        n_tok: usize,
    ) -> Result<Vec<f32>, String> {
        let slot = self
            .gdp_slot[il]
            .ok_or_else(|| format!("dory2: virtual layer {il} has no GDP state"))?;
        let hv = self.hv;
        let hk = self.hk;
        let sk = self.sk;
        let sv = self.sv;
        let m = self.m;
        let d_conv = self.d_conv;
        let kd = self.kd;
        let vd = self.vd;
        let cd = self.cd;
        let hk_per_hv = hv / hk; // 12 value heads per key head

        let q_raw = self.matmul(&g.q, x, n_tok); // [n_tok, kd]
        let k_raw = self.matmul(&g.k, x, n_tok); // [n_tok, m*kd]
        let v_raw = self.matmul(&g.v, x, n_tok); // [n_tok, m*vd]
        let z = self.matmul(&g.z, x, n_tok); // [n_tok, vd]

        // mixed token row = [v (m*vd) | k (m*kd) | q (kd)]
        let mut mixed = vec![0f32; n_tok * cd];
        for t in 0..n_tok {
            let row = &mut mixed[t * cd..(t + 1) * cd];
            row[..m * vd].copy_from_slice(&v_raw[t * m * vd..(t + 1) * m * vd]);
            row[m * vd..m * vd + m * kd]
                .copy_from_slice(&k_raw[t * m * kd..(t + 1) * m * kd]);
            row[m * vd + m * kd..].copy_from_slice(&q_raw[t * kd..(t + 1) * kd]);
        }

        // depthwise causal conv over time (state = last d_conv-1 input columns)
        let gs = &mut state.gdp[slot];
        let hist = d_conv - 1;
        let rows = hist + n_tok;
        let mut seq = vec![0f32; rows * cd];
        seq[..hist * cd].copy_from_slice(&gs.conv);
        seq[hist * cd..].copy_from_slice(&mixed);
        let mut conv_out = vec![0f32; n_tok * cd]; // silu(conv)
        {
            let w = &g.conv;
            for t in 0..n_tok {
                let yt = &mut conv_out[t * cd..(t + 1) * cd];
                let s0 = &seq[t * cd..(t + 1) * cd];
                let s1 = &seq[(t + 1) * cd..(t + 2) * cd];
                let s2 = &seq[(t + 2) * cd..(t + 3) * cd];
                let s3 = &seq[(t + 3) * cd..(t + 4) * cd];
                for c in 0..cd {
                    let acc = w[c * 4] * s0[c]
                        + w[c * 4 + 1] * s1[c]
                        + w[c * 4 + 2] * s2[c]
                        + w[c * 4 + 3] * s3[c];
                    yt[c] = silu(acc);
                }
            }
        }
        // shift conv history to the last `hist` input columns
        gs.conv.copy_from_slice(&seq[(rows - hist) * cd..rows * cd]);

        // gate/decay and beta projections
        let mut a = self.matmul(&g.alpha, x, n_tok); // [n_tok, hv]
        for t in 0..n_tok {
            for h in 0..hv {
                a[t * hv + h] += g.dt[h];
            }
        }
        // decay factor exp(softplus(a) * ssm_a) per (token, value head)
        let mut decay = vec![0f32; n_tok * hv];
        for t in 0..n_tok {
            for h in 0..hv {
                decay[t * hv + h] = (softplus(a[t * hv + h]) * g.ssm_a[h]).exp();
            }
        }
        let braw = self.matmul(&g.beta, x, n_tok); // [n_tok, m*hv]
        let mut beta = vec![0f32; n_tok * m * hv];
        for i in 0..beta.len() {
            beta[i] = sigmoid(braw[i]);
        }

        // L2-normalize conv outputs: q per (token, key head), k per (token, substep, key head)
        let eps = 1e-6f64;
        let mut qn = vec![0f32; n_tok * hk * sk];
        for t in 0..n_tok {
            for h in 0..hk {
                let src = &conv_out[t * cd + m * vd + m * kd + h * sk..];
                let src = &src[..sk];
                let sc = l2_norm_scale(src, eps);
                let dst = &mut qn[(t * hk + h) * sk..(t * hk + h + 1) * sk];
                for d in 0..sk {
                    dst[d] = src[d] * sc;
                }
            }
        }
        let mut kn = vec![0f32; n_tok * m * hk * sk];
        for t in 0..n_tok {
            for j in 0..m {
                for h in 0..hk {
                    let off = m * vd + j * kd + h * sk;
                    let src = &conv_out[t * cd + off..t * cd + off + sk];
                    let sc = l2_norm_scale(src, eps);
                    let dst = &mut kn[((t * m + j) * hk + h) * sk..((t * m + j) * hk + h + 1) * sk];
                    for d in 0..sk {
                        dst[d] = src[d] * sc;
                    }
                }
            }
        }

        // recurrent scan: C = m subtasks per token, per value head state S[sk, sv]
        let scale = 1.0f32 / (sk as f32).sqrt(); // 1/sqrt(64) = 0.125
        let mut out = vec![0f32; n_tok * vd];
        let sstate = &mut gs.s; // [hv][sv][sk]
        let mut delta = vec![0f32; sv];
        let mut out_h = vec![0f32; sv];
        for t in 0..n_tok {
            for j in 0..m {
                let v_off = j * vd;
                for h in 0..hv {
                    let hk_id = h / hk_per_hv; // contiguous mapping: hk = hv / (hv/hk)
                    let dec = if j == 0 { decay[t * hv + h] } else { 1.0 };
                    let b = beta[(t * m + j) * hv + h];
                    let kk = &kn[((t * m + j) * hk + hk_id) * sk..((t * m + j) * hk + hk_id + 1) * sk];
                    let qq = &qn[(t * hk + hk_id) * sk..(t * hk + hk_id + 1) * sk];
                    let vv = &conv_out[t * cd + v_off + h * sv..t * cd + v_off + (h + 1) * sv];
                    let sb = &mut sstate[h * sv * sk..(h + 1) * sv * sk];
                    if dec != 1.0 {
                        for x in sb.iter_mut() {
                            *x *= dec;
                        }
                    }
                    for jv in 0..sv {
                        let row = &mut sb[jv * sk..(jv + 1) * sk];
                        let mut dot = 0f32;
                        for d in 0..sk {
                            dot += row[d] * kk[d];
                        }
                        delta[jv] = (vv[jv] - dot) * b;
                        for d in 0..sk {
                            row[d] += kk[d] * delta[jv];
                        }
                        let mut o = 0f32;
                        for d in 0..sk {
                            o += row[d] * qq[d];
                        }
                        out_h[jv] = o * scale;
                    }
                    if j == m - 1 {
                        out[t * vd + h * sv..t * vd + (h + 1) * sv].copy_from_slice(&out_h);
                    }
                }
            }
        }

        // z gate and grouped RMSNorm over hk groups of (vd / hk) = 384
        let group = vd / hk;
        for t in 0..n_tok {
            for i in 0..vd {
                let zo = z[t * vd + i];
                out[t * vd + i] *= silu(zo);
            }
            for grp in 0..hk {
                let base = t * vd + grp * group;
                let mut sum = 0f64;
                for i in 0..group {
                    let v = out[base + i] as f64;
                    sum += v * v;
                }
                let mean = (sum / group as f64) as f32;
                let sc = 1.0f32 / (mean + self.eps).sqrt();
                for i in 0..group {
                    out[base + i] = out[base + i] * sc * g.norm[grp * group + i];
                }
            }
        }
        Ok(self.matmul(&g.out, &out, n_tok))
    }
}

// ---------------------------------------------------------------------------
// ignored end-to-end reference harness (compares against the fork oracle)
// ---------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::{Path, PathBuf};

    fn env_or(k: &str, default: &str) -> String {
        std::env::var(k).unwrap_or_else(|_| default.to_string())
    }

    fn root_dir() -> PathBuf {
        PathBuf::from(env_or("INF_DORY_ROOT", r"S:\work\inf"))
    }
    fn oracle_dir() -> PathBuf {
        PathBuf::from(env_or(
            "INF_DORY_ORACLE",
            &root_dir()
                .join(r"tools\ref\scan_work\dory_oracle")
                .display()
                .to_string(),
        ))
    }
    fn ref_dir() -> PathBuf {
        PathBuf::from(env_or(
            "INF_DORY_REF",
            &root_dir()
                .join(r"tools\ref\scan_work\dory_ref")
                .display()
                .to_string(),
        ))
    }

    fn read_u32_list(path: &Path) -> Option<Vec<u32>> {
        let s = fs::read_to_string(path).ok()?;
        let v: Vec<u32> = s
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|x| !x.is_empty())
            .filter_map(|x| x.parse::<u32>().ok())
            .collect();
        if v.is_empty() {
            None
        } else {
            Some(v)
        }
    }

    fn read_f32_file(path: &Path) -> Option<Vec<f32>> {
        let b = fs::read(path).ok()?;
        if b.len() % 4 != 0 {
            return None;
        }
        let mut v = Vec::with_capacity(b.len() / 4);
        for c in b.chunks_exact(4) {
            v.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
        }
        Some(v)
    }

    fn prompt_ids(name: &str) -> Vec<u32> {
        // Explicit override: INF_DORY_P1_IDS / INF_DORY_P2_IDS
        if let Ok(s) = std::env::var(format!("INF_DORY_{name}_IDS")) {
            let v: Vec<u32> = s
                .split(|c: char| c.is_whitespace() || c == ',')
                .filter(|x| !x.is_empty())
                .filter_map(|x| x.parse().ok())
                .collect();
            if !v.is_empty() {
                return v;
            }
        }
        // Oracle-written prompt ids (tokenizer truth) if available.
        let od = oracle_dir();
        let mut candidates = vec![
            od.join("gen").join(format!("{name}_L4")).join("prompt_ids.txt"),
            od.join("tok").join(format!("{name}_L4")).join("prompt_ids.txt"),
            od.join("gen").join(format!("{name}_L1")).join("prompt_ids.txt"),
            od.join("tok").join(format!("{name}.txt")),
        ];
        if name == "P1" {
            candidates.push(od.join("gen").join("probe_L1").join("prompt_ids.txt"));
        }
        for c in candidates {
            if let Some(v) = read_u32_list(&c) {
                return v;
            }
        }
        // Fallbacks: fork `llama-tokenize` output for the two oracle prompts.
        match name {
            "P1" => vec![1784, 8961, 1307, 5498, 1395],
            "P2" => vec![23322, 6610, 1261, 2142, 1044, 1294, 1261, 3709, 11525, 1536, 1278, 11196, 1044],
            _ => panic!("unknown prompt name {name}; use P1 or P2 or INF_DORY_*_IDS"),
        }
    }

    /// Locate the oracle output dir for a case (supports `probe_L*` for P1).
    fn oracle_gen_dir(name: &str, loops: u32) -> Option<PathBuf> {
        let od = oracle_dir().join("gen");
        let mut cands = vec![od.join(format!("{name}_L{loops}"))];
        if name == "P1" {
            cands.push(od.join(format!("probe_L{loops}")));
        }
        cands.into_iter().find(|d| d.join("gen_ids.txt").exists())
    }

    fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
        let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
        idx.sort_by(|&a, &b| {
            let la = logits[a as usize];
            let lb = logits[b as usize];
            lb.total_cmp(&la).then(a.cmp(&b))
        });
        idx.truncate(k.min(idx.len()));
        idx.into_iter()
            .map(|i| (i, logits[i as usize]))
            .collect()
    }

    fn topk_set(logits: &[f32], k: usize) -> Vec<u32> {
        top_k(logits, k).into_iter().map(|(i, _)| i).collect()
    }

    /// Write a full `logits.bin` + `gen_ids.txt` + `prompt_ids.txt` like the
    /// fork oracle tool, plus a per-case `result.json`.
    fn write_case_artifacts(
        dir: &Path,
        prompt_name: &str,
        prompt: &[u32],
        res: &Dory2GenResult,
        keep_logits: bool,
    ) -> Result<(), String> {
        fs::create_dir_all(dir).map_err(|e| format!("mkdir {}: {e}", dir.display()))?;
        fs::write(
            dir.join("prompt_ids.txt"),
            prompt
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(" ")
                + "\n",
        )
        .map_err(|e| e.to_string())?;
        fs::write(
            dir.join("gen_ids.txt"),
            res.generated_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(" ")
                + "\n",
        )
        .map_err(|e| e.to_string())?;
        if keep_logits {
            let mut bytes = Vec::with_capacity(res.logits.len() * 4);
            for f in &res.logits {
                bytes.extend_from_slice(&f.to_le_bytes());
            }
            fs::write(dir.join("logits.bin"), bytes).map_err(|e| e.to_string())?;
        }
        let mut j = String::new();
        j.push_str("{\n");
        j.push_str(&format!("  \"prompt_name\": \"{prompt_name}\",\n"));
        j.push_str(&format!("  \"loops\": {},\n", res.loops));
        j.push_str(&format!("  \"n_predict\": {},\n", res.generated_ids.len()));
        j.push_str(&format!("  \"n_vocab\": {},\n", res.n_vocab));
        j.push_str(&format!(
            "  \"prompt_ids\": [{}],\n",
            res.prompt_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        j.push_str(&format!(
            "  \"generated_ids\": [{}],\n",
            res.generated_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(", ")
        ));
        j.push_str(&format!(
            "  \"prefill_seconds\": {:.6},\n  \"decode_seconds\": {:.6},\n",
            res.prefill_seconds, res.decode_seconds
        ));
        j.push_str(&format!(
            "  \"ms_per_decode_token\": {:.2},\n",
            if res.generated_ids.len() > 1 {
                1000.0 * res.decode_seconds / (res.generated_ids.len() - 1) as f64
            } else {
                0.0
            }
        ));
        j.push_str("  \"logits_layout\": \"row-major float32, n_predict rows x n_vocab cols; row 0 = last prompt token prefill\",\n");
        j.push_str("  \"top20\": [\n");
        let nrows = res.generated_ids.len();
        for step in 0..nrows {
            if !keep_logits {
                break;
            }
            let row = &res.logits[step * res.n_vocab..(step + 1) * res.n_vocab];
            let t20 = top_k(row, 20);
            j.push_str("    [");
            for (i, (id, logit)) in t20.iter().enumerate() {
                if i > 0 {
                    j.push_str(", ");
                }
                j.push_str(&format!("{{\"id\": {id}, \"logit\": {logit:.6}}}"));
            }
            j.push_str("]");
            if step + 1 < nrows {
                j.push(',');
            }
            j.push('\n');
        }
        j.push_str("  ]\n}\n");
        fs::write(dir.join("result.json"), j).map_err(|e| e.to_string())?;
        Ok(())
    }

    #[derive(Default)]
    struct Cmp {
        oracle_dir: Option<String>,
        n_oracle_ids: usize,
        n_oracle_logit_rows: usize,
        matched_positions: Vec<bool>,
        prefix_match: usize,
        all_ids_match: bool,
        logit_rows_compared: usize,
        logit_max_abs: f32,
        logit_rms: f32,
        top1_matches: Vec<bool>,
        top5_overlap: Vec<usize>,
        // first-step focused
        prefill_top1_match: Option<bool>,
        prefill_max_abs: Option<f32>,
        prefill_rms: Option<f32>,
    }

    fn compare_with_oracle(res: &Dory2GenResult, prompt_name: &str) -> Cmp {
        let mut c = Cmp::default();
        let Some(odir) = oracle_gen_dir(prompt_name, res.loops) else {
            return c;
        };
        c.oracle_dir = Some(odir.display().to_string());
        if let Some(oids) = read_u32_list(&odir.join("gen_ids.txt")) {
            c.n_oracle_ids = oids.len();
            let n = oids.len().min(res.generated_ids.len());
            for i in 0..n {
                c.matched_positions.push(oids[i] == res.generated_ids[i]);
            }
            c.prefix_match = c.matched_positions.iter().take_while(|&&m| m).count();
            c.all_ids_match = c.n_oracle_ids == res.generated_ids.len() && c.prefix_match == n;
        }
        if let Some(olog) = read_f32_file(&odir.join("logits.bin")) {
            let nv = res.n_vocab;
            if olog.len() % nv == 0 {
                let orows = olog.len() / nv;
                c.n_oracle_logit_rows = orows;
                let nrows = orows.min(res.generated_ids.len());
                let mut max_abs = 0f32;
                let mut sq = 0f64;
                let mut cnt = 0u64;
                for row in 0..nrows {
                    let a = &olog[row * nv..(row + 1) * nv];
                    let b = &res.logits[row * nv..(row + 1) * nv];
                    let mut rmax = 0f32;
                    let mut rsq = 0f64;
                    for i in 0..nv {
                        let d = (a[i] - b[i]).abs();
                        if d > rmax {
                            rmax = d;
                        }
                        rsq += (d as f64) * (d as f64);
                    }
                    c.top1_matches
                        .push(argmax_lowest_id(a) == argmax_lowest_id(b));
                    let sa: std::collections::HashSet<u32> = topk_set(a, 5).into_iter().collect();
                    let sb: std::collections::HashSet<u32> = topk_set(b, 5).into_iter().collect();
                    c.top5_overlap.push(sa.intersection(&sb).count());
                    if row == 0 {
                        c.prefill_top1_match = Some(argmax_lowest_id(a) == argmax_lowest_id(b));
                        c.prefill_max_abs = Some(rmax);
                        c.prefill_rms = Some((rsq / nv as f64).sqrt() as f32);
                    }
                    if rmax > max_abs {
                        max_abs = rmax;
                    }
                    sq += rsq;
                    cnt += nv as u64;
                }
                c.logit_rows_compared = nrows;
                c.logit_max_abs = max_abs;
                c.logit_rms = (sq / cnt.max(1) as f64).sqrt() as f32;
            }
        }
        c
    }

    fn parse_case(case: &str) -> (String, u32) {
        // "P1_L4" -> ("P1", 4)
        let mut parts = case.split('_');
        let p = parts.next().unwrap_or("P1").to_string();
        let l = parts
            .next()
            .and_then(|s| s.trim_start_matches('L').parse::<u32>().ok())
            .unwrap_or(1);
        (p, l)
    }

    /// Fast, model-free checks of the numeric helpers used by the reference.
    #[test]
    fn dory2_ref_helpers() {
        // f32 -> f16 round-to-nearest-even
        assert_eq!(f32_to_f16_rn(1.0), 0x3c00);
        assert_eq!(f32_to_f16_rn(-2.0), 0xc000);
        assert_eq!(f32_to_f16_rn(1.5), 0x3e00);
        assert_eq!(f32_to_f16_rn(65504.0), 0x7bff);
        assert_eq!(f32_to_f16_rn(65536.0), 0x7c00);
        // ties to even
        assert_eq!(f32_to_f16_rn(1.0 + 2f32.powi(-11)), 0x3c00);
        assert_eq!(f32_to_f16_rn(1.0 + 3.0 * 2f32.powi(-11)), 0x3c02);
        // smallest subnormal and rounding up into the smallest normal
        assert_eq!(f32_to_f16_rn(2f32.powi(-24)), 0x0001);
        assert_eq!(f32_to_f16_rn(2f32.powi(-14)), 0x0400);
        for &v in &[0.0f32, 0.1, -0.1, 1.0, 1.0004, -3.14159, 123.456, 1e-5, 6e-8, 65504.0] {
            let r = f16_round(v);
            assert!((r - v).abs() <= v.abs() * 1e-3 + 1e-7, "{v} -> {r}");
        }
        // nearest_int: ties to even, exact like ggml
        assert_eq!(nearest_int(0.0), 0);
        assert_eq!(nearest_int(2.5), 2);
        assert_eq!(nearest_int(3.5), 4);
        assert_eq!(nearest_int(-2.5), -2);
        assert_eq!(nearest_int(127.0), 127);
        // greedy tie-break: lowest id wins
        assert_eq!(argmax_lowest_id(&[1.0, 2.0, 2.0, 1.0]), 1);
        // RMSNorm
        let y = rms_norm_rows(&[1.0, 2.0, 3.0, 4.0], 1, 4, 1e-5, &[1.0; 4]);
        let mean = (1.0 + 4.0 + 9.0 + 16.0) / 4.0;
        let sc = 1.0f32 / (mean + 1e-5f32).sqrt();
        for (i, v) in [1.0f32, 2.0, 3.0, 4.0].iter().enumerate() {
            assert!((y[i] - v * sc).abs() < 1e-6);
        }
        // Q8_K round trip stays within half a quantization step of the block max
        let x: Vec<f32> = (0..512).map(|i| ((i as f32 - 256.0) * 0.037).sin() * 1.7).collect();
        let q = q8k_quantize_rows(&x, 1, 512);
        for i in 0..512 {
            assert!((q[i] - x[i]).abs() <= 1.7 * 1.5 / 127.0, "q8k {i}: {} {}", x[i], q[i]);
        }
        // L2 norm (build_gdn_l2_norm): ||out||^2 ~= 1 for a nonzero vector
        let v = [3.0f32, 4.0, 0.0, 0.0];
        let s = l2_norm_scale(&v, 1e-6);
        let n2: f32 = v.iter().map(|&x| (x * s) * (x * s)).sum();
        assert!((n2 - 1.0).abs() < 1e-5);
    }

    /// End-to-end CPU f32 reference validation against the fork oracle.
    ///
    /// ```text
    /// cargo test -p inferdna2-engine --lib dory2_ref_validate -- --ignored --nocapture
    /// ```
    ///
    /// Env knobs:
    ///   INF_DORY_GGUF    model path (default: niruai Q4_K_M in dory_oracle)
    ///   INF_DORY_CASES   comma list, default "P1_L1,P1_L2,P1_L4,P2_L1,P2_L2,P2_L4"
    ///   INF_DORY_GEN     tokens to generate (default 16)
    ///   INF_DORY_THREADS worker threads per matmul (default min(cpus, 8))
    ///   INF_DORY_SAVE_LOGITS 1 (default) to write logits.bin
    ///   INF_DORY_OUT     per-case artifact dir (default dory_ref/out)
    ///   INF_DORY_RESULTS combined results json (default dory_ref/dory_ref_results.json)
    ///   INF_DORY_P1_IDS / INF_DORY_P2_IDS  override prompt token ids
    #[test]
    #[ignore]
    fn dory2_ref_validate() {
        let model = env_or("INF_DORY_GGUF", DORY2_DEFAULT_GGUF);
        let cases_s = env_or(
            "INF_DORY_CASES",
            "P1_L1,P1_L2,P1_L4,P2_L1,P2_L2,P2_L4",
        );
        let n_predict: usize = env_or("INF_DORY_GEN", "16").parse().unwrap_or(16);
        let keep_logits = env_or("INF_DORY_SAVE_LOGITS", "1") != "0";
        let out_dir = PathBuf::from(env_or(
            "INF_DORY_OUT",
            &ref_dir().join("out").display().to_string(),
        ));
        let results_path = PathBuf::from(env_or(
            "INF_DORY_RESULTS",
            &ref_dir().join("dory_ref_results.json").display().to_string(),
        ));
        fs::create_dir_all(&out_dir).expect("create out dir");

        // Load once per distinct loop count (cheap: mmap + validation).
        let mut engines: HashMap<u32, Dory2Cpu> = HashMap::new();
        let kv_mode_env = std::env::var("INF_DORY_KV_MODE").ok();
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str(&format!("  \"model\": \"{}\",\n", model.replace('\\', "/")));
        json.push_str(&format!("  \"n_predict\": {n_predict},\n"));
        json.push_str("  \"cases\": [\n");
        let mut case_entries: Vec<String> = Vec::new();
        for (ci, case) in cases_s.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).enumerate() {
            let (pname, loops) = parse_case(case);
            let pids = prompt_ids(&pname);
            if !engines.contains_key(&loops) {
                let t0 = Instant::now();
                let eng = Dory2Cpu::load_with(&model, loops, kv_mode_env.as_deref())
                    .unwrap_or_else(|e| panic!("load dory2 (L={loops}): {e}"));
                println!(
                    "[dory2] loaded L={loops}: virtual={} kv_slots={} gdp_states={} threads={} ({:.2}s)",
                    eng.virtual_layers(),
                    eng.n_kv_slots(),
                    eng.n_gdp_states(),
                    eng.threads(),
                    t0.elapsed().as_secs_f64()
                );
                engines.insert(loops, eng);
            }
            let eng = engines.get_mut(&loops).unwrap();
            let t0 = Instant::now();
            let res = eng
                .generate_greedy(&pids, n_predict, keep_logits)
                .unwrap_or_else(|e| panic!("generate {case}: {e}"));
            let wall = t0.elapsed().as_secs_f64();
            let ms_tok = if n_predict > 1 {
                1000.0 * res.decode_seconds / (n_predict - 1) as f64
            } else {
                0.0
            };
            let cachedir = out_dir.join(case);
            write_case_artifacts(&cachedir, &pname, &pids, &res, keep_logits)
                .unwrap_or_else(|e| panic!("write {case}: {e}"));
            let cmp = compare_with_oracle(&res, &pname);

            println!(
                "[dory2] {case}: prompt={} toks -> {} new | prefill {:.2}s | decode {:.2}s ({:.0} ms/tok) | wall {:.2}s",
                pids.len(),
                res.generated_ids.len(),
                res.prefill_seconds,
                res.decode_seconds,
                ms_tok,
                wall
            );
            println!("        gen_ids = {:?}", res.generated_ids);
            if cmp.oracle_dir.is_some() {
                println!(
                    "        oracle: {} ids, match {}/{} (prefix {}), logits rows {} max|d| {:.5} rms {:.5}, top1 {}/{} (prefill top1 {:?}, prefill max|d| {:?})",
                    cmp.n_oracle_ids,
                    cmp.matched_positions.iter().filter(|&&m| m).count(),
                    cmp.matched_positions.len(),
                    cmp.prefix_match,
                    cmp.logit_rows_compared,
                    cmp.logit_max_abs,
                    cmp.logit_rms,
                    cmp.top1_matches.iter().filter(|&&m| m).count(),
                    cmp.top1_matches.len(),
                    cmp.prefill_top1_match,
                    cmp.prefill_max_abs,
                );
                for (i, &m) in cmp.matched_positions.iter().enumerate() {
                    if !m {
                        println!("        MISMATCH at position {i}");
                    }
                }
            } else {
                println!("        oracle dir not found (run generate-only)");
            }

            let bools = |v: &Vec<bool>| {
                v.iter()
                    .map(|b| if *b { "true" } else { "false" })
                    .collect::<Vec<_>>()
                    .join(", ")
            };
            let mut e = String::new();
            e.push_str("    {\n");
            e.push_str(&format!("      \"case\": \"{case}\",\n"));
            e.push_str(&format!("      \"prompt\": \"{pname}\",\n"));
            e.push_str(&format!("      \"loops\": {},\n", res.loops));
            e.push_str(&format!(
                "      \"prompt_ids\": [{}],\n",
                pids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
            ));
            e.push_str(&format!(
                "      \"generated_ids\": [{}],\n",
                res.generated_ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
            ));
            e.push_str(&format!(
                "      \"prefill_seconds\": {:.4},\n      \"decode_seconds\": {:.4},\n      \"ms_per_decode_token\": {:.1},\n",
                res.prefill_seconds, res.decode_seconds, ms_tok
            ));
            e.push_str(&format!(
                "      \"oracle_dir\": {},\n",
                match &cmp.oracle_dir {
                    Some(d) => format!("\"{}\"", d.replace('\\', "/")),
                    None => "null".to_string(),
                }
            ));
            e.push_str(&format!(
                "      \"oracle_n_ids\": {}, \"prefix_match\": {}, \"all_ids_match\": {},\n",
                cmp.n_oracle_ids, cmp.prefix_match, cmp.all_ids_match
            ));
            e.push_str(&format!("      \"id_match\": [{}],\n", bools(&cmp.matched_positions)));
            e.push_str(&format!(
                "      \"logit_rows_compared\": {}, \"logit_max_abs\": {:.6}, \"logit_rms\": {:.6},\n",
                cmp.logit_rows_compared, cmp.logit_max_abs, cmp.logit_rms
            ));
            e.push_str(&format!(
                "      \"prefill_top1_match\": {}, \"prefill_max_abs\": {}, \"prefill_rms\": {},\n",
                cmp.prefill_top1_match
                    .map(|b| b.to_string())
                    .unwrap_or_else(|| "null".into()),
                cmp.prefill_max_abs
                    .map(|x| format!("{x:.6}"))
                    .unwrap_or_else(|| "null".into()),
                cmp.prefill_rms
                    .map(|x| format!("{x:.6}"))
                    .unwrap_or_else(|| "null".into()),
            ));
            e.push_str(&format!("      \"top1_match\": [{}],\n", bools(&cmp.top1_matches)));
            e.push_str(&format!(
                "      \"top5_overlap\": [{}]\n",
                cmp.top5_overlap
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            e.push_str("    }");
            case_entries.push(e);
            let _ = ci;
        }
        json.push_str(&case_entries.join(",\n"));
        json.push_str("\n  ]\n}\n");
        fs::write(&results_path, &json).expect("write results json");
        println!("[dory2] wrote {}", results_path.display());
        // Caller may re-run on each L in case of long runs; always keep going.
    }
}
