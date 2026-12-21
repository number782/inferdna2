//! Model configuration and tensor-role conventions, read from GGUF metadata.

use inferdna2_gguf::{Gguf, GgufSet, Value};

/// Metadata source shared by single-file `Gguf` and split `GgufSet`.
trait Meta {
    fn arch(&self) -> Option<&str>;
    fn get_u32(&self, key: &str) -> Option<u32>;
    fn get_f32(&self, key: &str) -> Option<f32>;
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
        if !arch.starts_with("qwen3") && !is_ernie && !is_qwen35 && !is_qwen4 && !is_muse {
            return Err(format!(
                "unsupported architecture '{arch}' (this engine targets qwen3 / qwen3moe / qwen35 / qwen4exp / ernie4_5-moe / muse-glimmer)"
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
            .unwrap_or(1_000_000.0);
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
        let has_qk_norm = !is_ernie;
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    struct FakeMeta {
        arch: String,
        u32s: HashMap<String, u32>,
        f32s: HashMap<String, f32>,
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
}
