//! Model configuration and tensor-role conventions, read from GGUF metadata.

use inferdna2_gguf::{Gguf, GgufSet, Value};
use std::collections::HashMap;

/// Metadata source shared by single-file `Gguf` and split `GgufSet`.
trait Meta {
    fn arch(&self) -> Option<&str>;
    fn get_u32(&self, key: &str) -> Option<u32>;
    fn get_f32(&self, key: &str) -> Option<f32>;
    fn get_bool(&self, key: &str) -> Option<bool>;
    fn get_str(&self, key: &str) -> Option<&str>;
    fn get_array(&self, key: &str) -> Option<&[Value]>;
    fn has_tensor(&self, name: &str) -> bool;
}
impl Meta for Gguf {
    fn arch(&self) -> Option<&str> {
        self.architecture()
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        Gguf::get_u32(self, key)
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        Gguf::get_f32(self, key)
    }
    fn get_bool(&self, key: &str) -> Option<bool> {
        Gguf::get_bool(self, key)
    }
    fn get_str(&self, key: &str) -> Option<&str> {
        Gguf::get_str(self, key)
    }
    fn get_array(&self, key: &str) -> Option<&[Value]> {
        Gguf::get_array(self, key)
    }
    fn has_tensor(&self, name: &str) -> bool {
        self.tensor(name).is_some()
    }
}
impl Meta for GgufSet {
    fn arch(&self) -> Option<&str> {
        self.architecture()
    }
    fn get_u32(&self, key: &str) -> Option<u32> {
        GgufSet::get_u32(self, key)
    }
    fn get_f32(&self, key: &str) -> Option<f32> {
        GgufSet::get_f32(self, key)
    }
    fn get_bool(&self, key: &str) -> Option<bool> {
        GgufSet::get_bool(self, key)
    }
    fn get_str(&self, key: &str) -> Option<&str> {
        GgufSet::get_str(self, key)
    }
    fn get_array(&self, key: &str) -> Option<&[Value]> {
        GgufSet::get_array(self, key)
    }
    fn has_tensor(&self, name: &str) -> bool {
        self.tensor(name).is_some()
    }
}

/// qwen4exp-specific architecture parameters (hyper-connections / mHC, PLE
/// n-gram embeddings, QSA indexer, Gated DeltaNet geometry, MTP block).
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub full_interval: u32,
    pub hc_count: u32,
    pub hc_low_rank: u32,
    /// Partial-RoPE dimensions (`rope.dimension_count`, 64 for qwen4exp).
    pub rope_dim: u32,
    /// IMRoPE section widths (`rope.dimension_sections`, [11,11,10,0]); for
    /// text positions all sections share the same position.
    pub rope_sections: Vec<u32>,
    /// QSA pool/selection block size, derived from `attention.compress_ratios`
    /// (first ratio > 1; 4 for qwen4exp).
    pub kpool: u32,
    pub ssm_conv: u32,
    pub ssm_state: u32,
    pub ssm_groups: u32,
    pub ssm_rank: u32,
    pub ssm_inner: u32,
    pub indexer_heads: u32,
    pub indexer_key_len: u32,
    pub indexer_top_k: u32,
    pub compress_ratios: Vec<u32>,
    /// Per-block recurrent (Gated DeltaNet) flag for `block_count` blocks.
    pub recurrent_layers: Vec<bool>,
    pub ple_layers: Vec<u32>,
    pub ple_ngram: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_conv: u32,
    /// EOS token id used to cut/seed the PLE n-gram window.
    pub ple_eos: u32,
    pub ple_head_dim: u32,
    /// 64-bit n-gram hash multipliers (one per n-gram position).
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub nextn_layers: u32,
}

/// Muse-Glimmer (Meta, dense 3:1 SWA/NoPE, gated attention) parameters.
///
/// The text decoder is a dense 52-layer transformer: 32 query / 2 KV heads
/// (head_dim 128), 6656 hidden, 19968 SiLU FFN, post-attention and post-FFN
/// RMSNorm (eps 1e-8), an attention output gate, and logit scale + tanh
/// softcap after the LM head. `swa_pattern[l] == 1` means sliding-window
/// attention (window `swa_window`) with RoPE, `0` means full attention and
/// NoPE (per `layer_rope_theta == 0` in the model config).
#[derive(Debug, Clone)]
pub struct MuseConfig {
    pub swa_window: u32,
    pub swa_pattern: Vec<u8>,
    pub post_norm_eps: f32,
    pub logit_scale: f32,
    pub logit_softcap: f32,
}

/// Dory 2.0 4B (`dory2`) looped-depth dense hybrid parameters (round 138
/// Dory-in-inf deliverable). 52 physical layers = `n_input` (14) + `n_recurrent`
/// (24, run `n_loops`..=1 times) + `n_output` (14); virtual layers at L=4 = 124.
/// `layer_pattern` has one char per physical layer: `M` GDP linear attention,
/// `-` relu2 MLP, `*` NoPE full GQA. The GDP geometry below is the full
/// architecture config for the new-arch port; see tools/ref/DELIVERABLES.md.
#[derive(Debug, Clone)]
pub struct Dory2Config {
    pub n_input: u32,
    pub n_recurrent: u32,
    pub n_output: u32,
    /// Default loop count (`dory2.num_loops`); runtime override in 1..=max_loops.
    pub n_loops: u32,
    pub max_loops: u32,
    pub layer_pattern: String,
    /// `per_loop` (GGUF default: distinct attention KV per loop pass) or
    /// `last_loop` (recurrent full-attention layers share one KV slot).
    pub kv_cache_mode: String,
    pub cond_hidden: u32,
    pub adapter_rank: u32,
    pub input_mixing: bool,
    pub ssm_conv: u32,
    pub ssm_inner: u32,
    pub ssm_state: u32,
    pub ssm_dt_rank: u32,
    pub ssm_groups: u32,
    pub ssm_householder: u32,
}

impl Dory2Config {
    /// Physical layer indices of the virtual schedule at `loops` passes.
    pub fn physical_schedule(&self, loops: u32) -> Vec<u32> {
        let mut v = Vec::with_capacity((self.n_input + self.n_recurrent * loops + self.n_output) as usize);
        for i in 0..self.n_input {
            v.push(i);
        }
        for _ in 0..loops {
            for i in 0..self.n_recurrent {
                v.push(self.n_input + i);
            }
        }
        for i in 0..self.n_output {
            v.push(self.n_input + self.n_recurrent + i);
        }
        v
    }
    pub fn virtual_layers(&self, loops: u32) -> u32 {
        self.n_input + self.n_recurrent * loops + self.n_output
    }
    /// Number of attention KV slots: per-loop gives every virtual `*` layer a
    /// slot; last_loop shares recurrent-full-attention slots across loops.
    pub fn n_kv_slots(&self, loops: u32) -> u32 {
        let mut n = 0u32;
        for (p, c) in self.layer_pattern.bytes().enumerate() {
            if c != b'*' {
                continue;
            }
            let p = p as u32;
            let in_recurrent = p >= self.n_input && p < self.n_input + self.n_recurrent;
            n += if !in_recurrent {
                1
            } else if self.kv_cache_mode == "last_loop" {
                1
            } else {
                loops
            };
        }
        n
    }
}

/// `prism.hadamard`: Hadamard-folded weights. A folded weight stores
/// `W_f = W * D * H` (per-input-width +1/-1 signs `D`, normalized block
/// Sylvester-Walsh-Hadamard `H`); the forward pass must read the transformed
/// input `H(D x)` (signs first, then H) instead of `x`. Lookup tables listed in
/// `inverse_weight_names` store latent rows and get the inverse `D(H z)` after
/// lookup. Block sizes are per weight when `weight_block_sizes` is present.
#[derive(Debug, Clone, Default)]
pub struct PrismConfig {
    pub version: u32,
    pub tied_output: bool,
    /// Default block size (`prism.hadamard.block_size`).
    pub block_size: u32,
    pub transform: String,
    pub axis: String,
    pub sign_mode: String,
    /// Sign vector per input width (values are +1.0 / -1.0).
    pub signs: HashMap<u32, Vec<f32>>,
    /// Folded weight name -> block size on its input dimension.
    pub weight_blocks: HashMap<String, u32>,
    /// Inverse-after-lookup table name -> block size.
    pub inverse_blocks: HashMap<String, u32>,
}

impl PrismConfig {
    pub fn weight_block(&self, weight_name: &str) -> Option<u32> {
        self.weight_blocks.get(weight_name).copied()
    }
    pub fn inverse_block(&self, weight_name: &str) -> Option<u32> {
        self.inverse_blocks.get(weight_name).copied()
    }
    /// Sign vector for the input width of `weight_name`, if one is defined
    /// (width = the weight's `ne0`).
    pub fn signs_for_width(&self, width: u32) -> Option<&[f32]> {
        self.signs.get(&width).map(|v| v.as_slice())
    }
}

/// Inkling-2 / Inkling-2-Looped (`inkling2` / `inkling2_loop`) parameters:
/// looped MoE transformer with per-layer GQA heads, SWA/full pattern,
/// relative-position bias (no RoPE), short convolutions, depth-attention
/// residual blocks, and cross-pass loop control MLPs.
#[derive(Debug, Clone)]
pub struct Inkling2Config {
    /// Physical layers (24 for femto-mini).
    pub n_phys_layers: u32,
    pub hidden: u32,
    /// Per-physical-layer query heads.
    pub n_heads: Vec<u32>,
    /// Per-physical-layer KV heads.
    pub n_head_kv: Vec<u32>,
    pub head_dim: u32,
    /// Per-expert FFN width (1152).
    pub ffn: u32,
    pub n_experts: u32,
    pub n_experts_used: u32,
    pub vocab_padded: u32,
    pub vocab_unpadded: u32,
    pub swa_window: u32,
    /// Per-physical-layer SWA flag: true = sliding-window attention,
    /// false = full attention (femto: full at 5, 11, 17, 23).
    pub is_swa: Vec<bool>,
    /// Short-convolution kernel width (`shortconv.l_cache`, 4).
    pub n_shortconv: u32,
    /// Relative-position feature width (`attention.relative_length`, 16).
    pub n_relative: u32,
    /// Relative-position table extent (`attention.relative_extent`, 1024);
    /// distances >= extent read the zero row.
    pub n_relative_extent: u32,
    pub f_qk_clip: f32,
    pub f_relative_clip: f32,
    pub n_log_scale_floor: u32,
    pub f_log_scale_alpha: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// Attention-residual block size (`attn_res.block_size`, 6).
    pub attn_res_block_size: u32,
    pub final_logit_softcap: f32,
    pub expert_weights_scale: f32,
    /// Loop core range `[loop_start, loop_end)` and passes; the loop runs
    /// `loop_count` passes over the core (femto: [6, 18) x 3, 48 cache slots).
    pub loop_start: u32,
    pub loop_end: u32,
    pub loop_count: u32,
    pub loop_gate_rank: u32,
    pub loop_varying: bool,
    /// Cache slots: `n_phys + (count-1) * (end-start)` (48 for femto).
    pub n_slots: u32,
    /// Short-convolution state channels: `2*kv_dim + 2*hidden` (6656).
    pub n_sconv_channels: u32,
}

impl Inkling2Config {
    /// Map a cache slot to its physical layer: slots below `n_phys` are the
    /// physical layers; extra slots wrap over the loop core.
    pub fn layer_phys(&self, il: u32) -> u32 {
        if il < self.n_phys_layers || self.loop_end <= self.loop_start {
            il
        } else {
            self.loop_start + (il - self.n_phys_layers) % (self.loop_end - self.loop_start)
        }
    }
    pub fn is_swa_slot(&self, il: u32) -> bool {
        self.is_swa
            .get(self.layer_phys(il) as usize)
            .copied()
            .unwrap_or(true)
    }
    /// KV width of a physical layer (`n_head_kv * head_dim`).
    pub fn kv_dim_phys(&self, il: u32) -> u32 {
        self.n_head_kv[il as usize] * self.head_dim
    }
}

/// Parsed architecture parameters. Supports `qwen3` (dense), `qwen3moe`/`qwen3_moe`,
/// `ernie4_5-moe`, `qwen35`/`qwen35moe` and `qwen4exp` (round 50: mHC/PLE/QSA/GDN
/// geometry in `Qwen4Config`, parsed from single-file or split GGUF sets).
#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub arch: String,
    pub n_layers: u32,
    pub hidden: u32,
    pub ffn: u32,
    pub n_heads: u32,
    pub n_kv_heads: u32,
    pub head_dim: u32,
    pub vocab: u32,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub n_experts: u32,
    pub n_experts_used: u32,
    pub moe_ffn: u32,
    pub is_moe: bool,
    pub tie_embeddings: bool,
    pub context_length: u32,
    pub max_ctx_train: u32,
    /// Leading dense (non-MoE) layers before the MoE block (ERNIE: 1).
    pub leading_dense_layers: u32,
    /// Shared-expert FFN width (0 = no shared expert); ERNIE: 3072.
    pub n_ff_shexp: u32,
    /// One MoE layer every `moe_layer_step` layers after the dense lead.
    pub moe_layer_step: u32,
    /// Qwen3 per-head q/k RMSNorm tensors present (ERNIE: false).
    pub has_qk_norm: bool,
    /// NORM-style (interleaved pair) RoPE (ERNIE) vs NeoX rotate-half (Qwen3).
    pub rope_norm_style: bool,
    /// qwen4exp architecture parameters (None for other architectures).
    pub qwen4: Option<Qwen4Config>,
    /// Muse-Glimmer text decoder parameters (None for other architectures).
    pub muse: Option<MuseConfig>,
    /// Inkling-2 / Inkling-2-Looped architecture parameters (None otherwise).
    pub inkling2: Option<Inkling2Config>,
    /// Dory 2.0 4B architecture parameters (None for other architectures).
    pub dory: Option<Dory2Config>,
    /// DeepSeek-V4-Flash architecture parameters (None for other architectures).
    pub deepseek4: Option<Deepseek4Config>,
    /// `prism.hadamard` folded-weight metadata, when the model uses it.
    pub prism: Option<PrismConfig>,
}

/// DeepSeek-V4-Flash (`deepseek4`) geometry: hyper-connections, MLA-style
/// low-rank Q/KV projections with attention sinks, and sparse MoE.
#[derive(Debug, Clone)]
pub struct Deepseek4Config {
    pub hc_count: u32,
    pub hc_sinkhorn_iterations: u32,
    pub hc_epsilon: f32,
    pub q_lora_rank: u32,
    pub kv_lora_rank: u32,
    pub qk_rope_head_dim: u32,
    pub qk_nope_head_dim: u32,
    pub v_head_dim: u32,
    pub output_group_count: u32,
    pub output_lora_rank: u32,
    pub indexer_head_count: u32,
    pub indexer_key_len: u32,
    pub indexer_top_k: u32,
    pub sliding_window: u32,
    pub expert_shared_count: u32,
    pub expert_weights_scale: f32,
    pub expert_weights_norm: bool,
    pub expert_gating_func: u32,
    pub hash_layer_count: u32,
    pub compress_ratios: Vec<u32>,
    pub swiglu_clamp_exp: Vec<f32>,
    pub swiglu_clamp_shexp: Vec<f32>,
}

fn parse_deepseek4<M: Meta>(g: &M, block_count: u32) -> Result<Deepseek4Config, String> {
    let p = |k: &str| format!("deepseek4.{k}");
    let u32_or = |k: &str, d: u32| g.get_u32(&p(k)).unwrap_or(d);
    let f32_or = |k: &str, d: f32| g.get_f32(&p(k)).unwrap_or(d);
    let hd = u32_or("attention.key_length", 512);
    let qk_rope = u32_or("rope.dimension_count", 64);
    let u32_arr = |k: &str| -> Vec<u32> {
        g.get_array(&p(k)).unwrap_or_default().iter().filter_map(|v| v.as_u64().map(|x| x as u32)).collect()
    };
    let f32_arr = |k: &str| -> Vec<f32> {
        g.get_array(&p(k)).unwrap_or_default().iter().filter_map(|v| v.as_f32()).collect()
    };
    Ok(Deepseek4Config {
        hc_count: u32_or("hyper_connection.count", 4),
        hc_sinkhorn_iterations: u32_or("hyper_connection.sinkhorn_iterations", 20),
        hc_epsilon: f32_or("hyper_connection.epsilon", 1e-6),
        q_lora_rank: u32_or("attention.q_lora_rank", 1024),
        kv_lora_rank: hd,
        qk_rope_head_dim: qk_rope,
        qk_nope_head_dim: hd.saturating_sub(qk_rope),
        v_head_dim: u32_or("attention.value_length", hd),
        output_group_count: u32_or("attention.output_group_count", 8),
        output_lora_rank: u32_or("attention.output_lora_rank", 1024),
        indexer_head_count: u32_or("attention.indexer.head_count", 64),
        indexer_key_len: u32_or("attention.indexer.key_length", 128),
        indexer_top_k: u32_or("attention.indexer.top_k", 512),
        sliding_window: u32_or("attention.sliding_window", 128),
        expert_shared_count: u32_or("expert_shared_count", 1),
        expert_weights_scale: f32_or("expert_weights_scale", 1.5),
        expert_weights_norm: g.get_bool(&p("expert_weights_norm")).unwrap_or(true),
        expert_gating_func: u32_or("expert_gating_func", 4),
        hash_layer_count: u32_or("hash_layer_count", 3),
        compress_ratios: u32_arr("attention.compress_ratios"),
        swiglu_clamp_exp: f32_arr("swiglu_clamp_exp"),
        swiglu_clamp_shexp: f32_arr("swiglu_clamp_shexp"),
    })
}

fn val_u32(v: &Value) -> Option<u32> {
    v.as_u64().map(|x| x as u32)
}

/// Parse `prism.hadamard.*` metadata (returns None when the model does not
/// declare `prism.hadamard.version`).
fn parse_prism<M: Meta>(g: &M) -> Result<Option<PrismConfig>, String> {
    let Some(version) = g.get_u32("prism.hadamard.version") else {
        return Ok(None);
    };
    if version != 1 && version != 2 {
        return Err(format!("unsupported prism.hadamard.version: {version}"));
    }
    let tied_output = g.get_bool("prism.hadamard.tied_output").unwrap_or(false);
    if (version == 2) != tied_output {
        return Err(
            "prism.hadamard: version 2 requires tied_output=true; version 1 forbids it".into(),
        );
    }
    if tied_output && g.has_tensor("output.weight") {
        return Err("prism.hadamard.tied_output requires output.weight to be absent".into());
    }
    let block_size = g
        .get_u32("prism.hadamard.block_size")
        .ok_or("prism.hadamard.block_size missing")?;
    if block_size == 0 || !block_size.is_power_of_two() {
        return Err(format!("invalid prism.hadamard.block_size: {block_size}"));
    }
    let transform = g
        .get_str("prism.hadamard.transform")
        .ok_or("prism.hadamard.transform missing")?
        .to_string();
    let axis = g
        .get_str("prism.hadamard.axis")
        .ok_or("prism.hadamard.axis missing")?
        .to_string();
    let sign_mode = g
        .get_str("prism.hadamard.sign_mode")
        .ok_or("prism.hadamard.sign_mode missing")?
        .to_string();
    if transform != "normalized-sylvester-walsh-hadamard" {
        return Err(format!("unsupported prism.hadamard.transform: {transform}"));
    }
    if axis != "input-last-dimension" {
        return Err(format!("unsupported prism.hadamard.axis: {axis}"));
    }
    if sign_mode != "identity" && sign_mode != "explicit" {
        return Err(format!("unsupported prism.hadamard.sign_mode: {sign_mode}"));
    }
    let weight_names: Vec<String> = g
        .get_array("prism.hadamard.weight_names")
        .ok_or("prism.hadamard.weight_names missing")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(|s| s.to_string())
                .ok_or_else(|| "prism.hadamard.weight_names: non-string item".to_string())
        })
        .collect::<Result<_, _>>()?;
    if weight_names.is_empty() {
        return Err("prism.hadamard.weight_names is empty".into());
    }
    let weight_block_sizes: Option<Vec<u32>> = match g.get_array("prism.hadamard.weight_block_sizes")
    {
        Some(a) => Some(
            a.iter()
                .map(|v| {
                    val_u32(v).ok_or_else(|| {
                        "prism.hadamard.weight_block_sizes: non-integer item".to_string()
                    })
                })
                .collect::<Result<_, _>>()?,
        ),
        None => None,
    };
    if let Some(wbs) = &weight_block_sizes {
        if wbs.len() != weight_names.len() {
            return Err("prism.hadamard.weight_block_sizes length mismatch".into());
        }
    }
    let mut signs: HashMap<u32, Vec<f32>> = HashMap::new();
    if sign_mode == "explicit" {
        let widths: Vec<i64> = g
            .get_array("prism.hadamard.sign_widths")
            .ok_or("prism.hadamard.sign_widths missing")?
            .iter()
            .map(|v| {
                v.as_i64()
                    .ok_or_else(|| "prism.hadamard.sign_widths: non-integer item".to_string())
            })
            .collect::<Result<_, _>>()?;
        let values: Vec<i64> = g
            .get_array("prism.hadamard.sign_values")
            .ok_or("prism.hadamard.sign_values missing")?
            .iter()
            .map(|v| {
                v.as_i64()
                    .ok_or_else(|| "prism.hadamard.sign_values: non-integer item".to_string())
            })
            .collect::<Result<_, _>>()?;
        if widths.is_empty() {
            return Err("prism.hadamard.sign_mode is explicit but sign_widths is empty".into());
        }
        let mut off = 0usize;
        for w in widths {
            if w <= 0 || off + w as usize > values.len() {
                return Err(format!("invalid prism.hadamard sign width: {w}"));
            }
            let width = w as u32;
            if signs.contains_key(&width) {
                return Err(format!("duplicate prism.hadamard sign width: {width}"));
            }
            let slice = &values[off..off + width as usize];
            let mut vec = Vec::with_capacity(width as usize);
            for &v in slice {
                if v != 1 && v != -1 {
                    return Err("prism.hadamard sign values must be +/-1".into());
                }
                vec.push(v as f32);
            }
            signs.insert(width, vec);
            off += width as usize;
        }
        if off != values.len() {
            return Err("prism.hadamard.sign_values length mismatch".into());
        }
    }
    let mut weight_blocks = HashMap::with_capacity(weight_names.len());
    for (i, name) in weight_names.iter().enumerate() {
        let w_block = weight_block_sizes
            .as_ref()
            .map(|v| v[i])
            .unwrap_or(block_size);
        if w_block == 0 || !w_block.is_power_of_two() {
            return Err(format!(
                "invalid prism.hadamard block size {w_block} for {name}"
            ));
        }
        weight_blocks.insert(name.clone(), w_block);
    }
    let mut inverse_blocks = HashMap::new();
    if let Some(names) = g.get_array("prism.hadamard.inverse_weight_names") {
        for v in names {
            let name = v
                .as_str()
                .ok_or("prism.hadamard.inverse_weight_names: non-string item")?;
            if name != "token_embd.weight" {
                return Err(format!(
                    "prism.hadamard: weight '{name}' is not a verified inverse-after-lookup table"
                ));
            }
            if weight_blocks.contains_key(name) || inverse_blocks.insert(name.to_string(), block_size).is_some() {
                return Err(format!("duplicate prism.hadamard inverse weight: {name}"));
            }
        }
    }
    if tied_output {
        if let Some(&b) = inverse_blocks.get("token_embd.weight") {
            weight_blocks.entry("token_embd.weight".to_string()).or_insert(b);
        } else {
            return Err("prism.hadamard.tied_output requires a latent token embedding".into());
        }
    }
    Ok(Some(PrismConfig {
        version,
        tied_output,
        block_size,
        transform,
        axis,
        sign_mode,
        signs,
        weight_blocks,
        inverse_blocks,
    }))
}

fn scalar_or_arr_u32<M: Meta>(g: &M, key: &str, n: usize) -> Result<Vec<u32>, String> {
    match g.get_array(key) {
        Some(a) => {
            let v: Vec<u32> = a
                .iter()
                .map(|x| val_u32(x).ok_or_else(|| format!("'{key}': non-integer array item")))
                .collect::<Result<_, _>>()?;
            if v.len() != n {
                return Err(format!("'{key}' has {} entries, expected {n}", v.len()));
            }
            Ok(v)
        }
        None => {
            let v = g
                .get_u32(key)
                .ok_or_else(|| format!("missing metadata key '{key}'"))?;
            Ok(vec![v; n])
        }
    }
}

fn parse_inkling2<M: Meta>(g: &M, arch: &str) -> Result<ModelConfig, String> {
    let key = |k: &str| format!("{arch}.{k}");
    let need_u32 = |k: &str| -> Result<u32, String> {
        g.get_u32(&key(k))
            .ok_or_else(|| format!("missing metadata key '{}'", key(k)))
    };
    let need_f32 = |k: &str| -> Result<f32, String> {
        g.get_f32(&key(k))
            .ok_or_else(|| format!("missing metadata key '{}'", key(k)))
    };
    let looped = arch == "inkling2_loop";

    let n_phys = need_u32("block_count")?;
    let hidden = need_u32("embedding_length")?;
    let ffn = g
        .get_u32(&key("feed_forward_length"))
        .or_else(|| g.get_u32(&key("expert_feed_forward_length")))
        .ok_or_else(|| format!("missing metadata key '{}'", key("feed_forward_length")))?;
    let n_experts = need_u32("expert_count")?;
    let n_experts_used = need_u32("expert_used_count")?;
    let moe_ffn = g
        .get_u32(&key("expert_feed_forward_length"))
        .unwrap_or(ffn);
    let n_heads = scalar_or_arr_u32(g, &key("attention.head_count"), n_phys as usize)?;
    let n_head_kv = match g.get_array(&key("attention.head_count_kv")) {
        Some(_) => scalar_or_arr_u32(g, &key("attention.head_count_kv"), n_phys as usize)?,
        None => vec![
            g.get_u32(&key("attention.head_count_kv"))
                .ok_or_else(|| format!("missing metadata key '{}'", key("attention.head_count_kv")))?;
            n_phys as usize
        ],
    };
    let head_dim = match g.get_array(&key("attention.key_length")) {
        Some(a) => {
            let v: Vec<u32> = a
                .iter()
                .map(|x| {
                    val_u32(x).ok_or_else(|| "attention.key_length: non-integer item".to_string())
                })
                .collect::<Result<_, _>>()?;
            let first = *v.first().ok_or("attention.key_length is empty")?;
            if v.iter().any(|&x| x != first) {
                return Err("attention.key_length is not uniform across layers".into());
            }
            first
        }
        None => g
            .get_u32(&key("attention.key_length"))
            .or_else(|| g.get_u32(&key("attention.key_length_swa")))
            .unwrap_or(hidden / n_heads[0]),
    };
    let value_length = g
        .get_u32(&key("attention.value_length"))
        .or_else(|| g.get_u32(&key("attention.value_length_swa")))
        .unwrap_or(head_dim);
    if value_length != head_dim {
        return Err(format!(
            "inkling2: attention value_length {value_length} != key_length {head_dim}"
        ));
    }
    for il in 0..n_phys as usize {
        if n_head_kv[il] == 0 || n_heads[il] % n_head_kv[il] != 0 || n_experts_used > n_experts {
            return Err(format!(
                "inkling2: invalid attention/expert dimensions at layer {il}"
            ));
        }
    }
    let n_swa = need_u32("attention.sliding_window")?;
    let pat = g
        .get_array(&key("attention.sliding_window_pattern"))
        .ok_or_else(|| format!("missing metadata key '{}'", key("attention.sliding_window_pattern")))?;
    if pat.len() != n_phys as usize {
        return Err(format!(
            "inkling2: sliding_window_pattern length {} != block_count {n_phys}",
            pat.len()
        ));
    }
    let is_swa: Vec<bool> = pat
        .iter()
        .map(|v| {
            v.as_bool()
                .or_else(|| val_u32(v).map(|x| x != 0))
                .ok_or_else(|| "sliding_window_pattern: non-boolean item".to_string())
        })
        .collect::<Result<_, _>>()?;
    let n_shortconv = need_u32("shortconv.l_cache")?;
    let n_relative = need_u32("attention.relative_length")?;
    let n_relative_extent = need_u32("attention.relative_extent")?;
    let f_qk_clip = need_f32("attention.qk_clip")?;
    let f_relative_clip = need_f32("attention.relative_clip")?;
    let n_log_scale_floor = need_u32("attention.log_scale_floor")?;
    let f_log_scale_alpha = need_f32("attention.log_scale_alpha")?;
    let situ_beta = need_f32("activation.situ_beta")?;
    let situ_linear_beta = need_f32("activation.situ_linear_beta")?;
    let attn_res_block_size = need_u32("attn_res.block_size")?;
    let final_logit_softcap = g.get_f32(&key("final_logit_softcapping")).unwrap_or(0.0);
    let expert_weights_scale = g.get_f32(&key("expert_weights_scale")).unwrap_or(1.0);
    let vocab_padded = need_u32("vocab_size")?;
    let vocab_unpadded = need_u32("vocab_size_unpadded")?;
    if vocab_unpadded == 0 || vocab_unpadded > vocab_padded {
        return Err(format!(
            "inkling2: invalid vocab sizes padded={vocab_padded} unpadded={vocab_unpadded}"
        ));
    }
    if let Some(tokens) = g.get_array("tokenizer.ggml.tokens") {
        if tokens.len() != vocab_unpadded as usize {
            return Err(format!(
                "inkling2: tokenizer size {} != vocab_size_unpadded {vocab_unpadded}",
                tokens.len()
            ));
        }
    }
    if n_relative == 0 || n_relative_extent == 0 || n_shortconv < 2 || attn_res_block_size == 0 {
        return Err("inkling2: invalid relative/shortconv/attn_res dimensions".into());
    }
    if n_log_scale_floor == 0 || f_log_scale_alpha < 0.0 {
        return Err("inkling2: invalid log-scale parameters".into());
    }
    let (loop_start, loop_end, loop_count, loop_gate_rank, loop_varying) = if looped {
        let start = need_u32("loop.start")?;
        let end = need_u32("loop.end")?;
        let count = need_u32("loop.count")?;
        let gate_rank = need_u32("loop.gate_rank")?;
        let varying = g.get_bool(&key("loop.varying")).unwrap_or(false);
        if count < if varying { 1 } else { 2 }
            || gate_rank == 0
            || start == 0
            || start >= end
            || end > n_phys
            || start % attn_res_block_size != 0
            || end % attn_res_block_size != 0
        {
            return Err(format!(
                "inkling2_loop: invalid loop core [{start}, {end}) block {attn_res_block_size} {count} passes rank {gate_rank} for {n_phys} layers"
            ));
        }
        (start, end, count, gate_rank, varying)
    } else {
        (0, 0, 1, 0, false)
    };
    let n_slots = if looped {
        n_phys + (loop_count - 1) * (loop_end - loop_start)
    } else {
        n_phys
    };
    if n_slots > 512 {
        return Err(format!("inkling2: {n_slots} cache slots exceed 512"));
    }
    let mut n_sconv_channels = 0u32;
    for il in 0..n_phys as usize {
        let kv_dim = n_head_kv[il] * head_dim;
        n_sconv_channels = n_sconv_channels.max(2 * kv_dim + 2 * hidden);
    }
    let context_length = g.get_u32(&key("context_length")).unwrap_or(1_048_576);
    let rms_eps = g
        .get_f32(&key("attention.layer_norm_rms_epsilon"))
        .unwrap_or(1e-6);
    let prism = parse_prism(g)?;
    let inkling2 = Inkling2Config {
        n_phys_layers: n_phys,
        hidden,
        n_heads: n_heads.clone(),
        n_head_kv,
        head_dim,
        ffn,
        n_experts,
        n_experts_used,
        vocab_padded,
        vocab_unpadded,
        swa_window: n_swa,
        is_swa,
        n_shortconv,
        n_relative,
        n_relative_extent,
        f_qk_clip,
        f_relative_clip,
        n_log_scale_floor,
        f_log_scale_alpha,
        situ_beta,
        situ_linear_beta,
        attn_res_block_size,
        final_logit_softcap,
        expert_weights_scale,
        loop_start,
        loop_end,
        loop_count,
        loop_gate_rank,
        loop_varying,
        n_slots,
        n_sconv_channels,
    };
    Ok(ModelConfig {
        arch: arch.to_string(),
        n_layers: n_phys,
        hidden,
        ffn,
        n_heads: n_heads[0],
        n_kv_heads: inkling2.n_head_kv[0],
        head_dim,
        vocab: vocab_padded,
        rope_theta: 0.0,
        rms_eps,
        n_experts,
        n_experts_used,
        moe_ffn,
        is_moe: true,
        tie_embeddings: false,
        context_length,
        max_ctx_train: context_length,
        leading_dense_layers: 0,
        n_ff_shexp: 0,
        moe_layer_step: 1,
        has_qk_norm: false,
        rope_norm_style: false,
        qwen4: None,
        muse: None,
        inkling2: Some(inkling2),
        dory: None,
        deepseek4: None,
        prism,
    })
}

impl ModelConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self, String> {
        Self::from_meta(g)
    }

    /// Parse from a split-GGUF set (qwen4exp is a 2-shard model).
    pub fn from_gguf_set(g: &GgufSet) -> Result<Self, String> {
        Self::from_meta(g)
    }

    fn from_meta<M: Meta>(g: &M) -> Result<Self, String> {
        let arch = g
            .arch()
            .ok_or("general.architecture missing")?
            .to_string();
        let is_ernie = arch == "ernie4_5-moe";
        let is_qwen35 = arch == "qwen35" || arch == "qwen35moe";
        let is_qwen4 = arch == "qwen4exp";
        let is_muse = arch == "muse-glimmer" || arch == "muse_glimmer";
        let is_inkling2 = arch == "inkling2_loop" || arch == "inkling2";
        let is_dory = arch == "dory2";
        let is_deepseek4 = arch == "deepseek4";
        if is_inkling2 {
            return parse_inkling2(g, &arch);
        }
        if !arch.starts_with("qwen3") && !is_ernie && !is_qwen35 && !is_qwen4 && !is_muse && !is_dory && !is_deepseek4 {
            return Err(format!(
                "unsupported architecture '{arch}' (this engine targets qwen3 / qwen3moe / qwen35 / qwen4exp / ernie4_5-moe / muse-glimmer / inkling2_loop / dory2 / deepseek4)"
            ));
        }
        let key = |k: &str| format!("{arch}.{k}");
        let need_u32 = |k: &str| -> Result<u32, String> {
            g.get_u32(&key(k))
                .ok_or_else(|| format!("missing metadata key '{}'", key(k)))
        };

        let block_count = need_u32("block_count")?;
        // qwen35/qwen35moe store the MTP/nextn block(s) after the main decoder
        // layers in `block_count`; main layers = block_count - nextn.
        let nextn = if is_qwen35 || is_qwen4 {
            g.get_u32(&key("nextn_predict_layers")).unwrap_or(0)
        } else {
            0
        };
        let n_layers = block_count.saturating_sub(nextn);
        let hidden = need_u32("embedding_length")?;
        let n_heads = need_u32("attention.head_count")?;
        let n_kv_heads = need_u32("attention.head_count_kv").unwrap_or(n_heads);
        let head_dim = g
            .get_u32(&key("attention.key_length"))
            .unwrap_or(hidden / n_heads);
        // qwen35moe has no dense `feed_forward_length`: use the shared-expert
        // width (or the per-expert width) as the nominal FFN size.
        let ffn = g
            .get_u32(&key("feed_forward_length"))
            .or_else(|| g.get_u32(&key("expert_shared_feed_forward_length")))
            .or_else(|| g.get_u32(&key("expert_feed_forward_length")))
            .ok_or_else(|| format!("missing metadata key '{}'", key("feed_forward_length")))?;
        let rope_theta = g
            .get_f32(&key("rope.freq_base"))
            .unwrap_or(if is_dory { 0.0 } else { 1_000_000.0 });
        let rms_eps = g
            .get_f32(&key("attention.layer_norm_rms_epsilon"))
            .unwrap_or(1e-6);
        let n_experts = g.get_u32(&key("expert_count")).unwrap_or(0);
        let is_moe = n_experts > 0;
        let n_experts_used = g.get_u32(&key("expert_used_count")).unwrap_or(0);
        let moe_ffn = g.get_u32(&key("expert_feed_forward_length")).unwrap_or(0);
        let vocab = g
            .get_array("tokenizer.ggml.tokens")
            .map(|a| a.len() as u32)
            .ok_or("tokenizer.ggml.tokens missing; cannot determine vocab size")?;
        let tie_embeddings = !g.has_tensor("output.weight");
        let context_length = g.get_u32(&key("context_length")).unwrap_or(40960);
        let max_ctx_train = context_length;
        let leading_dense_layers = g.get_u32(&key("leading_dense_block_count")).unwrap_or(0);
        let n_ff_shexp = g
            .get_u32(&key("expert_shared_feed_forward_length"))
            .unwrap_or(0);
        let moe_layer_step = g
            .get_u32(&key("interleave_moe_layer_step"))
            .unwrap_or(1)
            .max(1);
        let has_qk_norm = !is_ernie && !is_dory;
        let rope_norm_style = is_ernie;

        if head_dim % 32 != 0 {
            return Err(format!(
                "head_dim {head_dim} is not divisible by 32 (attention kernel assumption)"
            ));
        }
        if hidden % 256 != 0 {
            return Err(format!(
                "hidden size {hidden} is not divisible by 256 (K-quant GEMV assumption)"
            ));
        }

        let qwen4: Option<Qwen4Config> = if is_qwen4 {
            let arr_u32 = |k: &str| -> Result<Vec<u32>, String> {
                let a = g
                    .get_array(&key(k))
                    .ok_or_else(|| format!("missing metadata array '{}'", key(k)))?;
                Ok(a.iter()
                    .map(|v| {
                        v.as_u64()
                            .ok_or_else(|| format!("'{}': non-integer array item", key(k)))
                            .map(|x| x as u32)
                    })
                    .collect::<Result<Vec<u32>, String>>()?)
            };
            let arr_u64 = |k: &str| -> Result<Vec<u64>, String> {
                let a = g
                    .get_array(&key(k))
                    .ok_or_else(|| format!("missing metadata array '{}'", key(k)))?;
                Ok(a.iter()
                    .map(|v| {
                        v.as_u64()
                            .ok_or_else(|| format!("'{}': non-integer array item", key(k)))
                    })
                    .collect::<Result<Vec<u64>, String>>()?)
            };
            let full_interval = need_u32("full_attention_interval")?;
            let compress_ratios = arr_u32("attention.compress_ratios")?;
            let rope_dim = need_u32("rope.dimension_count")?;
            let rope_sections = arr_u32("rope.dimension_sections")?;
            let kpool = compress_ratios.iter().copied().find(|&x| x > 1).unwrap_or(4);
            let recurrent_layers = g
                .get_array(&key("attention.recurrent_layers"))
                .ok_or_else(|| format!("missing metadata array '{}'", key("attention.recurrent_layers")))?
                .iter()
                .map(|v| {
                    v.as_bool()
                        .or_else(|| v.as_u64().map(|x| x != 0))
                        .unwrap_or(false)
                })
                .collect::<Vec<bool>>();
            Ok::<Option<Qwen4Config>, String>(Some(Qwen4Config {
                full_interval,
                hc_count: need_u32("hyper_connection.count")?,
                hc_low_rank: need_u32("hyper_connection.low_rank")?,
                rope_dim,
                rope_sections,
                kpool,
                ssm_conv: need_u32("ssm.conv_kernel")?,
                ssm_state: need_u32("ssm.state_size")?,
                ssm_groups: need_u32("ssm.group_count")?,
                ssm_rank: need_u32("ssm.time_step_rank")?,
                ssm_inner: need_u32("ssm.inner_size")?,
                indexer_heads: need_u32("attention.indexer.head_count")?,
                indexer_key_len: need_u32("attention.indexer.key_length")?,
                indexer_top_k: need_u32("attention.indexer.top_k")?,
                compress_ratios,
                recurrent_layers,
                ple_layers: arr_u32("ple.layers")?,
                ple_ngram: need_u32("ple.ngram_size")?,
                ple_heads_per_ngram: need_u32("ple.heads_per_ngram")?,
                ple_conv: need_u32("ple.conv_kernel")?,
                ple_eos: need_u32("ple.eos_token_id")?,
                ple_head_dim: need_u32("embedding_length_per_layer_input")?,
                ple_layer_multipliers: arr_u64("ple.layer_multipliers")?,
                ple_head_offsets: arr_u32("ple.head_offsets")?,
                ple_head_vocab_sizes: arr_u32("ple.head_vocab_sizes")?,
                nextn_layers: nextn,
            }))
        } else {
            Ok::<Option<Qwen4Config>, String>(None)
        }?;

        let muse: Option<MuseConfig> = if is_muse {
            let swa_window = need_u32("attention.sliding_window")?;
            let pattern = g
                .get_array(&key("attention.sliding_window_pattern"))
                .ok_or_else(|| {
                    format!(
                        "missing metadata array '{}'",
                        key("attention.sliding_window_pattern")
                    )
                })?;
            let swa_pattern: Vec<u8> = pattern
                .iter()
                .map(|v| {
                    v.as_u64()
                        .or_else(|| v.as_bool().map(|b| b as u64))
                        .unwrap_or(0) as u8
                })
                .collect();
            if swa_pattern.len() != n_layers as usize {
                return Err(format!(
                    "muse-glimmer sliding_window_pattern length {} != block_count {}",
                    swa_pattern.len(),
                    n_layers
                ));
            }
            let post_norm_eps = g
                .get_f32(&key("attention.post_norm_epsilon"))
                .or_else(|| g.get_f32("muse-glimmer.post_norm_eps"))
                .unwrap_or(1e-8);
            let logit_scale = g.get_f32(&key("logit_scale")).unwrap_or(1.0);
            let logit_softcap = g
                .get_f32(&key("final_logit_softcapping"))
                .unwrap_or(0.0);
            Some(MuseConfig {
                swa_window,
                swa_pattern,
                post_norm_eps,
                logit_scale,
                logit_softcap,
            })
        } else {
            None
        };

        // Dory 2.0 4B (`dory2`): looped-depth dense hybrid. Validate the
        // metadata invariants the fork's loader checks (pattern length,
        // positive loop counts, GDP Householder geometry, per_loop/last_loop).
        let dory: Option<Dory2Config> = if is_dory {
            let n_input = need_u32("input_layer_count")?;
            let n_recurrent = need_u32("recurrent_layer_count")?;
            let n_output = need_u32("output_layer_count")?;
            let n_loops = need_u32("num_loops")?;
            let max_loops = g.get_u32(&key("loop_conditioning.max_loops")).unwrap_or(n_loops);
            let pattern = g
                .get_str(&key("layer_pattern"))
                .ok_or_else(|| format!("missing metadata key '{}'", key("layer_pattern")))?
                .to_string();
            let kv_cache_mode = g
                .get_str(&key("recurrent_kv_cache_mode"))
                .unwrap_or("last_loop")
                .to_string();
            if kv_cache_mode != "per_loop" && kv_cache_mode != "last_loop" {
                return Err(format!(
                    "dory2.recurrent_kv_cache_mode must be per_loop or last_loop (got '{kv_cache_mode}')"
                ));
            }
            if n_recurrent == 0 || n_loops == 0 || max_loops == 0 {
                return Err("dory2: recurrent_layer_count/num_loops/max_loops must be > 0".into());
            }
            if pattern.len() != n_layers as usize {
                return Err(format!(
                    "dory2.layer_pattern length {} != block_count {}",
                    pattern.len(),
                    n_layers
                ));
            }
            if n_input + n_recurrent + n_output != n_layers {
                return Err(format!(
                    "dory2: input({n_input}) + recurrent({n_recurrent}) + output({n_output}) != block_count {n_layers}"
                ));
            }
            if pattern.bytes().any(|c| c != b'M' && c != b'-' && c != b'*') {
                return Err("dory2.layer_pattern may contain only 'M', '-', '*'".into());
            }
            let ssm_conv = need_u32("ssm.conv_kernel")?;
            let ssm_inner = need_u32("ssm.inner_size")?;
            let ssm_state = need_u32("ssm.state_size")?;
            let ssm_dt_rank = need_u32("ssm.time_step_rank")?;
            let ssm_groups = need_u32("ssm.group_count")?;
            let ssm_householder = need_u32("ssm.householder_count")?;
            if ssm_householder == 0 || ssm_householder > 16 || ssm_conv < 2
                || ssm_dt_rank == 0 || ssm_groups == 0 || ssm_state == 0
                || ssm_dt_rank % ssm_groups != 0
            {
                return Err(format!(
                    "dory2: invalid GDP geometry (conv={ssm_conv} inner={ssm_inner} state={ssm_state} dt_rank={ssm_dt_rank} groups={ssm_groups} householder={ssm_householder})"
                ));
            }
            Some(Dory2Config {
                n_input,
                n_recurrent,
                n_output,
                n_loops,
                max_loops,
                layer_pattern: pattern,
                kv_cache_mode,
                cond_hidden: need_u32("loop_conditioning.hidden_size")?,
                adapter_rank: g.get_u32(&key("loop_adapter_rank")).unwrap_or(0),
                input_mixing: g.get_bool(&key("loop_input_mixing")).unwrap_or(false),
                ssm_conv,
                ssm_inner,
                ssm_state,
                ssm_dt_rank,
                ssm_groups,
                ssm_householder,
            })
        } else {
            None
        };

        Ok(Self {
            arch,
            n_layers,
            hidden,
            ffn,
            n_heads,
            n_kv_heads,
            head_dim,
            vocab,
            rope_theta,
            rms_eps,
            n_experts,
            n_experts_used,
            moe_ffn,
            is_moe,
            tie_embeddings,
            context_length,
            max_ctx_train,
            leading_dense_layers,
            n_ff_shexp,
            moe_layer_step,
            has_qk_norm,
            rope_norm_style,
            qwen4,
            muse,
            inkling2: None,
            dory,
            deepseek4: if is_deepseek4 { Some(parse_deepseek4(g, block_count)?) } else { None },
            prism: None,
        })
    }

    /// Whether layer `layer` is an MoE layer (`leading_dense_block_count` dense
    /// layers first, then one MoE layer every `interleave_moe_layer_step`).
    pub fn is_moe_layer(&self, layer: u32) -> bool {
        self.is_moe
            && layer >= self.leading_dense_layers
            && (layer + 1) % self.moe_layer_step == 0
    }

    pub fn q_dim(&self) -> u32 {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> u32 {
        self.n_kv_heads * self.head_dim
    }
    pub fn kv_group(&self) -> u32 {
        self.n_heads / self.n_kv_heads
    }
}

/// Per-layer dense tensor role names (GGUF / llama.cpp naming).
pub struct DenseLayerNames {
    pub attn_norm: String,
    pub attn_q: String,
    pub attn_k: String,
    pub attn_v: String,
    pub attn_output: String,
    pub attn_q_norm: String,
    pub attn_k_norm: String,
    pub ffn_norm: String,
    pub ffn_gate: String,
    pub ffn_up: String,
    pub ffn_down: String,
}

impl DenseLayerNames {
    pub fn for_layer(layer: u32) -> Self {
        let p = format!("blk.{layer}.");
        Self {
            attn_norm: format!("{p}attn_norm.weight"),
            attn_q: format!("{p}attn_q.weight"),
            attn_k: format!("{p}attn_k.weight"),
            attn_v: format!("{p}attn_v.weight"),
            attn_output: format!("{p}attn_output.weight"),
            attn_q_norm: format!("{p}attn_q_norm.weight"),
            attn_k_norm: format!("{p}attn_k_norm.weight"),
            ffn_norm: format!("{p}ffn_norm.weight"),
            ffn_gate: format!("{p}ffn_gate.weight"),
            ffn_up: format!("{p}ffn_up.weight"),
            ffn_down: format!("{p}ffn_down.weight"),
        }
    }
}

/// Validate that all tensors a dense Qwen3 model needs exist with expected shapes.
pub fn validate_dense(g: &Gguf, cfg: &ModelConfig) -> Result<(), String> {
    let mut missing = Vec::new();
    let check = |name: &str, want_dims: &[u64], missing: &mut Vec<String>| match g.tensor(name) {
        None => missing.push(format!("{name} (missing)")),
        Some(t) => {
            if t.dims.as_slice() != want_dims {
                missing.push(format!(
                    "{name}: dims {:?}, expected {:?}",
                    t.dims, want_dims
                ));
            }
        }
    };
    check(
        "token_embd.weight",
        &[cfg.hidden as u64, cfg.vocab as u64],
        &mut missing,
    );
    if !cfg.tie_embeddings {
        check(
            "output.weight",
            &[cfg.hidden as u64, cfg.vocab as u64],
            &mut missing,
        );
    }
    check(
        "output_norm.weight",
        &[cfg.hidden as u64],
        &mut missing,
    );
    let h = cfg.hidden as u64;
    let q = cfg.q_dim() as u64;
    let kv = cfg.kv_dim() as u64;
    let ff = cfg.ffn as u64;
    for layer in 0..cfg.n_layers {
        let n = DenseLayerNames::for_layer(layer);
        check(&n.attn_norm, &[h], &mut missing);
        check(&n.attn_q, &[h, q], &mut missing);
        check(&n.attn_k, &[h, kv], &mut missing);
        check(&n.attn_v, &[h, kv], &mut missing);
        check(&n.attn_output, &[q, h], &mut missing);
        check(&n.attn_q_norm, &[cfg.head_dim as u64], &mut missing);
        check(&n.attn_k_norm, &[cfg.head_dim as u64], &mut missing);
        check(&n.ffn_norm, &[h], &mut missing);
        check(&n.ffn_gate, &[h, ff], &mut missing);
        check(&n.ffn_up, &[h, ff], &mut missing);
        check(&n.ffn_down, &[ff, h], &mut missing);
    }
    if missing.is_empty() {
        Ok(())
    } else {
        let shown: Vec<&str> = missing.iter().take(12).map(|s| s.as_str()).collect();
        Err(format!(
            "model layout validation failed ({} problems): {}",
            missing.len(),
            shown.join("; ")
        ))
    }
}

/// Validate the complete Dory 2.0 tensor map (774 tensors for the 4B model)
/// against the parsed `dory2` metadata. Every shape is `[in, out]` (GGUF ne0,
/// ne1) with trailing unit dims ignored; quant types are not restricted here
/// (all GGUF quants present in the supported pack are accepted).
pub fn validate_dory2(g: &Gguf, cfg: &ModelConfig) -> Result<(), String> {
    let d = cfg
        .dory
        .as_ref()
        .ok_or("validate_dory2: ModelConfig has no dory2 section")?;
    let h = cfg.hidden as u64;
    let ff = cfg.ffn as u64;
    let vocab = cfg.vocab as u64;
    let nh = cfg.n_heads as u64;
    let nk = cfg.n_kv_heads as u64;
    let hd = cfg.head_dim as u64;
    let hv = d.ssm_dt_rank as u64;
    let hk = d.ssm_groups as u64;
    let m = d.ssm_householder as u64;
    let sk = d.ssm_state as u64;
    let kd = sk * hk;
    let sv = d.ssm_inner as u64 / hv;
    let vd = sv * hv;
    let conv_ch = m * vd + (m + 1) * kd;
    let cond = d.cond_hidden as u64;
    let rank = d.adapter_rank as u64;
    if d.n_input + d.n_recurrent + d.n_output != cfg.n_layers {
        return Err("dory2: layer counts do not add up to block_count".into());
    }
    let mut bad: Vec<String> = Vec::new();
    {
        let check = |name: &str, want: &[u64], bad: &mut Vec<String>| match g.tensor(name) {
            None => bad.push(format!("{name} (missing)")),
            Some(t) => {
                let mut dims = t.dims.clone();
                while dims.len() > want.len() && dims.last() == Some(&1) {
                    dims.pop();
                }
                if dims != want {
                    bad.push(format!("{name}: dims {:?}, expected {:?}", t.dims, want));
                }
            }
        };
        check("token_embd.weight", &[h, vocab], &mut bad);
        check("output_norm.weight", &[h], &mut bad);
        if !cfg.tie_embeddings {
            check("output.weight", &[h, vocab], &mut bad);
        }
        check("state_alpha.weight", &[h], &mut bad);
        check("state_update.weight", &[h, h], &mut bad);
        check("state_update.bias", &[h], &mut bad);
        check("loop_cond_down.weight", &[cond, cond], &mut bad);
        check("loop_cond_down.bias", &[cond], &mut bad);
        check("loop_cond_up.weight", &[2 * cond, cond], &mut bad);
        check("loop_cond_up.bias", &[cond], &mut bad);
        check("loop_entry_norm.weight", &[h], &mut bad);
        check("loop_entry_gamma.weight", &[cond, h], &mut bad);
        check("loop_entry_gamma.bias", &[h], &mut bad);
        check("loop_entry_beta.weight", &[cond, h], &mut bad);
        check("loop_entry_beta.bias", &[h], &mut bad);
        check("loop_exit_gate.weight", &[cond, h], &mut bad);
        check("loop_exit_gate.bias", &[h], &mut bad);
        if d.input_mixing {
            check("loop_input_mix.weight", &[cond, h], &mut bad);
            check("loop_input_mix.bias", &[h], &mut bad);
        }
        for (p, kind) in d.layer_pattern.bytes().enumerate() {
            let pre = format!("blk.{p}.");
            check(&format!("{pre}attn_norm.weight"), &[h], &mut bad);
            match kind {
                b'M' => {
                    check(&format!("{pre}attn_q.weight"), &[h, kd], &mut bad);
                    check(&format!("{pre}attn_k.weight"), &[h, m * kd], &mut bad);
                    check(&format!("{pre}attn_v.weight"), &[h, m * vd], &mut bad);
                    check(&format!("{pre}attn_gate.weight"), &[h, vd], &mut bad);
                    check(&format!("{pre}ssm_alpha.weight"), &[h, hv], &mut bad);
                    check(&format!("{pre}ssm_beta.weight"), &[h, m * hv], &mut bad);
                    check(&format!("{pre}ssm_a"), &[hv], &mut bad);
                    check(&format!("{pre}ssm_dt.bias"), &[hv], &mut bad);
                    check(
                        &format!("{pre}ssm_conv1d.weight"),
                        &[d.ssm_conv as u64, conv_ch],
                        &mut bad,
                    );
                    check(&format!("{pre}ssm_norm.weight"), &[vd], &mut bad);
                    check(&format!("{pre}ssm_out.weight"), &[vd, h], &mut bad);
                }
                b'*' => {
                    check(&format!("{pre}attn_q.weight"), &[h, nh * hd], &mut bad);
                    check(&format!("{pre}attn_k.weight"), &[h, nk * hd], &mut bad);
                    check(&format!("{pre}attn_v.weight"), &[h, nk * hd], &mut bad);
                    check(&format!("{pre}attn_output.weight"), &[nh * hd, h], &mut bad);
                }
                b'-' => {
                    check(&format!("{pre}ffn_up.weight"), &[h, ff], &mut bad);
                    check(&format!("{pre}ffn_down.weight"), &[ff, h], &mut bad);
                }
                other => {
                    bad.push(format!("blk.{p}: invalid pattern char '{}'", other as char));
                }
            }
            if p as u32 >= d.n_input {
                check(&format!("{pre}loop_adapter_down.weight"), &[h, rank], &mut bad);
                check(&format!("{pre}loop_adapter_up.weight"), &[rank, h], &mut bad);
                check(
                    &format!("{pre}loop_adapter_gate.weight"),
                    &[rank, rank],
                    &mut bad,
                );
                check(&format!("{pre}loop_adapter_gate.bias"), &[rank], &mut bad);
                for nm in ["loop_gamma", "loop_beta", "loop_gate"] {
                    check(&format!("{pre}{nm}.weight"), &[cond, h], &mut bad);
                    check(&format!("{pre}{nm}.bias"), &[h], &mut bad);
                }
            } else if g.tensor(&format!("{pre}loop_gate.weight")).is_some() {
                bad.push(format!("blk.{p}: input layer must not carry loop conditioning"));
            }
        }
    }
    if bad.is_empty() {
        Ok(())
    } else {
        let shown: Vec<&str> = bad.iter().take(12).map(|s| s.as_str()).collect();
        Err(format!(
            "dory2 tensor map validation failed ({} problems): {}",
            bad.len(),
            shown.join("; ")
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeMeta {
        arch: String,
        u32s: HashMap<String, u32>,
        f32s: HashMap<String, f32>,
        bools: HashMap<String, bool>,
        strs: HashMap<String, String>,
        arrs: HashMap<String, Vec<Value>>,
        tensors: Vec<String>,
    }
    impl Meta for FakeMeta {
        fn arch(&self) -> Option<&str> {
            Some(&self.arch)
        }
        fn get_u32(&self, key: &str) -> Option<u32> {
            self.u32s.get(key).copied()
        }
        fn get_f32(&self, key: &str) -> Option<f32> {
            self.f32s.get(key).copied()
        }
        fn get_bool(&self, key: &str) -> Option<bool> {
            self.bools.get(key).copied()
        }
        fn get_str(&self, key: &str) -> Option<&str> {
            self.strs.get(key).map(|s| s.as_str())
        }
        fn get_array(&self, key: &str) -> Option<&[Value]> {
            self.arrs.get(key).map(|v| v.as_slice())
        }
        fn has_tensor(&self, name: &str) -> bool {
            self.tensors.iter().any(|t| t == name)
        }
    }

    #[test]
    fn parses_qwen4exp_metadata_and_arrays() {
        let k = |s: &str| format!("qwen4exp.{s}");
        let mut u32s = HashMap::new();
        for (name, v) in [
            ("block_count", 41u32),
            ("nextn_predict_layers", 1),
            ("embedding_length", 2048),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("expert_count", 256),
            ("expert_used_count", 8),
            ("expert_feed_forward_length", 512),
            ("expert_shared_feed_forward_length", 512),
            ("context_length", 1048576),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("attention.indexer.top_k", 2048),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("ple.eos_token_id", 248044),
            ("embedding_length_per_layer_input", 128),
            ("rope.dimension_count", 64),
        ] {
            u32s.insert(k(name), v);
        }
        let mut f32s = HashMap::new();
        f32s.insert(k("rope.freq_base"), 10_000_000.0);
        f32s.insert(k("attention.layer_norm_rms_epsilon"), 1e-6);
        let mut arrs = HashMap::new();
        arrs.insert(
            "tokenizer.ggml.tokens".to_string(),
            (0..4).map(|i| Value::String(format!("t{i}"))).collect(),
        );
        arrs.insert(
            k("attention.compress_ratios"),
            (0..41).map(|i| Value::U32(if i == 40 { 4 } else { 1 })).collect(),
        );
        arrs.insert(
            k("rope.dimension_sections"),
            vec![Value::U32(11), Value::U32(11), Value::U32(10), Value::U32(0)],
        );
        arrs.insert(
            k("attention.recurrent_layers"),
            (0..41)
                .map(|l| Value::U32(if l < 40 && (l + 1) % 4 != 0 { 1 } else { 0 }))
                .collect(),
        );
        arrs.insert(k("ple.layers"), vec![Value::U32(1)]);
        arrs.insert(
            k("ple.layer_multipliers"),
            vec![Value::U64(11), Value::U64(13), Value::U64(17)],
        );
        arrs.insert(
            k("ple.head_offsets"),
            (0..16).map(|h| Value::U32(h * 1024)).collect(),
        );
        arrs.insert(
            k("ple.head_vocab_sizes"),
            (0..16).map(|_| Value::U32(1024)).collect(),
        );
        let fake = FakeMeta {
            arch: "qwen4exp".into(),
            u32s,
            f32s,
            bools: HashMap::new(),
            strs: HashMap::new(),
            arrs,
            tensors: vec!["output.weight".into()],
        };
        let cfg = ModelConfig::from_meta(&fake).unwrap();
        assert_eq!(cfg.arch, "qwen4exp");
        assert_eq!(cfg.n_layers, 40);
        assert_eq!(cfg.hidden, 2048);
        assert_eq!(cfg.n_heads, 16);
        assert_eq!(cfg.n_kv_heads, 2);
        assert_eq!(cfg.head_dim, 256);
        assert_eq!(cfg.vocab, 4);
        assert_eq!(cfg.n_experts, 256);
        assert_eq!(cfg.n_experts_used, 8);
        assert_eq!(cfg.moe_ffn, 512);
        assert_eq!(cfg.n_ff_shexp, 512);
        assert_eq!(cfg.ffn, 512);
        assert!(cfg.is_moe);
        assert!(!cfg.tie_embeddings);
        let q4 = cfg.qwen4.as_ref().unwrap();
        assert_eq!(q4.hc_count, 4);
        assert_eq!(q4.hc_low_rank, 256);
        assert_eq!(q4.rope_dim, 64);
        assert_eq!(q4.rope_sections, vec![11, 11, 10, 0]);
        assert_eq!(q4.kpool, 4);
        assert_eq!(q4.indexer_heads, 4);
        assert_eq!(q4.indexer_top_k, 2048);
        assert_eq!(q4.ple_layers, vec![1]);
        assert_eq!(q4.ple_head_dim, 128);
        assert_eq!(q4.ple_head_offsets.len(), 16);
        assert_eq!(q4.ple_head_vocab_sizes.len(), 16);
        assert_eq!(q4.ple_ngram, 3);
        assert_eq!(q4.ple_heads_per_ngram, 8);
        assert_eq!(q4.ple_eos, 248044);
        assert_eq!(q4.compress_ratios.len(), 41);
        assert_eq!(q4.recurrent_layers.len(), 41);
        assert_eq!(q4.recurrent_layers.iter().filter(|&&b| b).count(), 30);
        assert!(!q4.recurrent_layers[3]);
        assert!(!q4.recurrent_layers[40]);
        assert!(q4.recurrent_layers[1]);
        assert_eq!(q4.nextn_layers, 1);
    }

    #[test]
    fn parses_inkling2_loop_metadata_and_prism() {
        let k = |s: &str| format!("inkling2_loop.{s}");
        let mut u32s = HashMap::new();
        for (name, v) in [
            ("block_count", 24u32),
            ("embedding_length", 2304),
            ("feed_forward_length", 1152),
            ("expert_feed_forward_length", 1152),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.key_length_swa", 128),
            ("attention.value_length_swa", 128),
            ("attention.sliding_window", 1024),
            ("shortconv.l_cache", 4),
            ("expert_count", 128),
            ("expert_used_count", 8),
            ("vocab_size", 201024),
            ("vocab_size_unpadded", 200058),
            ("attn_res.block_size", 6),
            ("attention.relative_length", 16),
            ("attention.relative_extent", 1024),
            ("attention.log_scale_floor", 8192),
            ("loop.start", 6),
            ("loop.end", 18),
            ("loop.count", 3),
            ("loop.gate_rank", 64),
            ("context_length", 1_048_576),
        ] {
            u32s.insert(k(name), v);
        }
        u32s.insert("prism.hadamard.version".to_string(), 1);
        u32s.insert("prism.hadamard.block_size".to_string(), 256);
        let mut f32s = HashMap::new();
        f32s.insert(k("attention.layer_norm_rms_epsilon"), 1e-6);
        f32s.insert(k("attention.qk_clip"), 22.627_417);
        f32s.insert(k("attention.relative_clip"), 8.0);
        f32s.insert(k("attention.log_scale_alpha"), 0.1);
        f32s.insert(k("activation.situ_beta"), 4.0);
        f32s.insert(k("activation.situ_linear_beta"), 25.0);
        f32s.insert(k("final_logit_softcapping"), 30.0);
        f32s.insert(k("expert_weights_scale"), 8.0);
        f32s.insert(k("rope.freq_base"), 0.0);
        let mut bools = HashMap::new();
        bools.insert(k("loop.varying"), false);
        bools.insert("prism.hadamard.tied_output".to_string(), false);
        let mut strs = HashMap::new();
        strs.insert(
            "prism.hadamard.transform".to_string(),
            "normalized-sylvester-walsh-hadamard".to_string(),
        );
        strs.insert(
            "prism.hadamard.axis".to_string(),
            "input-last-dimension".to_string(),
        );
        strs.insert("prism.hadamard.sign_mode".to_string(), "explicit".to_string());
        let mut arrs = HashMap::new();
        arrs.insert(
            k("attention.head_count"),
            (0..24).map(|_| Value::U32(24)).collect(),
        );
        arrs.insert(
            k("attention.head_count_kv"),
            (0..24).map(|_| Value::U32(8)).collect(),
        );
        arrs.insert(
            k("attention.sliding_window_pattern"),
            (0..24)
                .map(|l| Value::Bool(!matches!(l, 5 | 11 | 17 | 23)))
                .collect(),
        );
        // 200058 tokenizer entries: force the length check to pass.
        arrs.insert(
            "tokenizer.ggml.tokens".to_string(),
            (0..200058).map(|i| Value::String(format!("t{i}"))).collect(),
        );
        let mut names: Vec<String> = Vec::new();
        let mut wbs: Vec<Value> = Vec::new();
        for l in 0..24 {
            for (kind, bs) in [
                ("attn_gate", 256u32),
                ("attn_k", 256),
                ("attn_output", 1024),
                ("attn_q", 256),
                ("attn_rel", 256),
                ("attn_v", 256),
                ("ffn_gate_up_exps", 256),
                ("ffn_down_exps", 32),
            ] {
                names.push(format!("blk.{l}.{kind}.weight"));
                wbs.push(Value::I32(bs as i32));
            }
        }
        names.push("output.weight".into());
        wbs.push(Value::I32(256));
        arrs.insert(
            "prism.hadamard.weight_names".into(),
            names.into_iter().map(Value::String).collect(),
        );
        arrs.insert("prism.hadamard.weight_block_sizes".into(), wbs);
        arrs.insert(
            "prism.hadamard.inverse_weight_names".into(),
            vec![Value::String("token_embd.weight".into())],
        );
        arrs.insert(
            "prism.hadamard.sign_widths".into(),
            vec![Value::I32(1152), Value::I32(2304), Value::I32(3072)],
        );
        let mut signs = Vec::new();
        for w in [1152usize, 2304, 3072] {
            for i in 0..w {
                signs.push(Value::I32(if i % 3 == 0 { -1 } else { 1 }));
            }
        }
        arrs.insert("prism.hadamard.sign_values".into(), signs);
        let fake = FakeMeta {
            arch: "inkling2_loop".into(),
            u32s,
            f32s,
            bools,
            strs,
            arrs,
            tensors: vec!["output.weight".into()],
        };
        let cfg = ModelConfig::from_meta(&fake).unwrap();
        assert_eq!(cfg.arch, "inkling2_loop");
        assert_eq!(cfg.n_layers, 24);
        assert_eq!(cfg.hidden, 2304);
        assert_eq!(cfg.ffn, 1152);
        assert_eq!(cfg.n_heads, 24);
        assert_eq!(cfg.n_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128);
        assert_eq!(cfg.vocab, 201024);
        assert!(cfg.is_moe);
        assert!(!cfg.tie_embeddings);
        let ik = cfg.inkling2.as_ref().unwrap();
        assert_eq!(ik.n_phys_layers, 24);
        assert_eq!(ik.n_slots, 48);
        assert_eq!(ik.n_sconv_channels, 6656);
        assert_eq!(ik.swa_window, 1024);
        assert_eq!(ik.vocab_unpadded, 200058);
        assert_eq!(ik.loop_start, 6);
        assert_eq!(ik.loop_end, 18);
        assert_eq!(ik.loop_count, 3);
        assert_eq!(ik.loop_gate_rank, 64);
        assert_eq!(ik.f_qk_clip, 22.627_417);
        assert_eq!(ik.n_relative, 16);
        assert_eq!(ik.n_relative_extent, 1024);
        assert_eq!(ik.attn_res_block_size, 6);
        for l in 0..24u32 {
            assert_eq!(ik.is_swa_slot(l), !matches!(l, 5 | 11 | 17 | 23), "layer {l}");
        }
        // loop slots wrap over the core
        assert_eq!(ik.layer_phys(24), 6);
        assert_eq!(ik.layer_phys(29), 11);
        assert_eq!(ik.layer_phys(35), 17);
        assert_eq!(ik.layer_phys(36), 6);
        assert!(ik.is_swa_slot(24));
        assert!(!ik.is_swa_slot(29));
        assert!(!ik.is_swa_slot(35));
        let p = cfg.prism.as_ref().unwrap();
        assert_eq!(p.version, 1);
        assert_eq!(p.weight_blocks.len(), 193);
        assert_eq!(p.weight_block("blk.3.attn_output.weight"), Some(1024));
        assert_eq!(p.weight_block("blk.3.ffn_down_exps.weight"), Some(32));
        assert_eq!(p.weight_block("blk.3.attn_rel.weight"), Some(256));
        assert_eq!(p.weight_block("output.weight"), Some(256));
        assert_eq!(p.inverse_block("token_embd.weight"), Some(256));
        assert_eq!(p.weight_block("token_embd.weight"), None);
        assert_eq!(p.signs_for_width(2304).unwrap().len(), 2304);
        assert_eq!(p.signs_for_width(2304).unwrap()[0], -1.0);
        assert_eq!(p.signs_for_width(3072).unwrap().len(), 3072);
    }

    #[test]
    fn prism_requires_version2_for_tied_output() {
        let mut u32s = HashMap::new();
        u32s.insert("prism.hadamard.version".to_string(), 1);
        u32s.insert("prism.hadamard.block_size".to_string(), 256);
        let mut bools = HashMap::new();
        bools.insert("prism.hadamard.tied_output".to_string(), true);
        let fake = FakeMeta {
            arch: "inkling2_loop".into(),
            u32s,
            f32s: HashMap::new(),
            bools,
            strs: HashMap::new(),
            arrs: HashMap::new(),
            tensors: Vec::new(),
        };
        let err = parse_prism(&fake).unwrap_err();
        assert!(err.contains("version 2 requires tied_output"), "{err}");
    }

    /// Real Dory 2.0 GGUF metadata + tensor-map validation. Ignored by default;
    /// run with `INF_DORY_GGUF=<path>` (or the default niruai path under
    /// tools/ref/scan_work/dory_oracle) and `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn dory2_real_gguf_validates() {
        let path = std::env::var("INF_DORY_GGUF").unwrap_or_else(|_| {
            r"S:\work\inf\tools\ref\scan_work\dory_oracle\Dory2.0-4B-Q4_K_M.niruai.gguf".into()
        });
        let g = inferdna2_gguf::Gguf::open(&path).expect("open dory2 gguf");
        let cfg = ModelConfig::from_gguf(&g).expect("parse dory2 ModelConfig");
        assert_eq!(cfg.arch, "dory2");
        let d = cfg.dory.as_ref().expect("dory config");
        assert_eq!(
            (d.n_input, d.n_recurrent, d.n_output, d.n_loops, d.max_loops),
            (14, 24, 14, 4, 4)
        );
        assert_eq!((cfg.n_layers, cfg.hidden, cfg.ffn), (52, 3072, 12288));
        assert_eq!((cfg.n_heads, cfg.n_kv_heads, cfg.head_dim), (24, 8, 128));
        assert_eq!((cfg.vocab, d.kv_cache_mode.as_str()), (131072, "per_loop"));
        assert_eq!(d.physical_schedule(4).len(), 124);
        assert_eq!(d.n_kv_slots(4), 15);
        validate_dory2(&g, &cfg).expect("dory2 tensor map");
        eprintln!(
            "dory2 OK: {} physical ({} virtual at L=4), {} KV slots, all tensor shapes validated",
            cfg.n_layers,
            d.virtual_layers(4),
            d.n_kv_slots(4)
        );
    }

    #[test]
    #[ignore]
    fn deepseek4_real_gguf_parses() {
        let path = r"S:\qwen4\deepseek v4 flash\DeepSeek-V4-Flash-0731-UD-Q2_K_XL-00001-of-00003.gguf";
        let g = inferdna2_gguf::GgufSet::open(std::path::Path::new(path))
            .expect("open deepseek4 split gguf");
        let cfg = ModelConfig::from_gguf_set(&g).expect("parse deepseek4 config");
        assert_eq!(cfg.arch, "deepseek4");
        assert_eq!((cfg.n_layers, cfg.hidden, cfg.ffn), (43, 4096, 2048));
        assert_eq!((cfg.n_heads, cfg.n_kv_heads, cfg.head_dim), (64, 1, 512));
        assert_eq!((cfg.vocab, cfg.n_experts, cfg.n_experts_used), (129280, 256, 6));
        let d = cfg.deepseek4.as_ref().expect("deepseek4 config");
        assert_eq!(d.hc_count, 4);
        assert_eq!(d.q_lora_rank, 1024);
        assert_eq!(d.indexer_top_k, 512);
        assert_eq!(d.compress_ratios.len(), 46);
        assert_eq!(d.swiglu_clamp_exp.len(), 43);
    }
}
