//! Unified handle over the dense and MoE engines, plus the calibration profile
//! structure used to protect hot experts from LRU eviction.

use inferdna2_model::ModelConfig;

use crate::{
    Deepseek4Cpu, Dory2Cpu, Dory2Gpu, Engine, FemtoCpu, KvFormat, MoeEngine, MoeStats, MuseCpu,
    Qwen35Cpu, Qwen35Engine, Qwen35MoeEngine, Qwen4Cpu,
};

/// Calibrated routing profile: per-layer expert order from hottest to coldest.
/// The MoeEngine protects the first `slots_per_layer` experts of each layer from
/// eviction while any non-protected expert is resident.
#[derive(Clone, Debug, Default)]
pub struct MoeProfile {
    pub n_layers: u32,
    pub n_experts: u32,
    /// hot[layer] = expert ids, hottest first (full order).
    pub hot: Vec<Vec<u32>>,
}

impl MoeProfile {
    /// Build a profile from raw per-layer expert counts (`counts[layer*n_experts + e]`).
    pub fn from_counts(n_layers: u32, n_experts: u32, counts: &[u64]) -> Self {
        let mut hot = Vec::with_capacity(n_layers as usize);
        for l in 0..n_layers as usize {
            let base = l * n_experts as usize;
            let mut order: Vec<u32> = (0..n_experts).collect();
            order.sort_by(|&a, &b| {
                counts[base + b as usize]
                    .cmp(&counts[base + a as usize])
                    .then(a.cmp(&b))
            });
            hot.push(order);
        }
        Self {
            n_layers,
            n_experts,
            hot,
        }
    }
}

pub enum Runner<'a> {
    Dense(Engine<'a>),
    Moe(MoeEngine<'a>),
    /// CPU reference/fallback for qwen35 dense (Vulkan hybrid engine pending).
    Qwen35Cpu(Qwen35Cpu),
    /// Vulkan qwen35 hybrid engine (token-by-token first).
    Qwen35(Qwen35Engine),
    /// Vulkan qwen35moe hybrid MoE engine (token-by-token, no expert cache yet).
    Qwen35Moe(Qwen35MoeEngine),
    /// CPU backend for Meta Muse-Glimmer dense 30B (mmap + AVX2 Q8_K kernels).
    MuseCpu(MuseCpu),
    /// Qwen4-35B-A3B (`qwen4exp`): host mHC/GDN/QSA/PLE state + Vulkan
    /// dense/MoE/head projections (CPU reference fallback via `INF_QWEN4_GPU=0`).
    Qwen4(Qwen4Cpu),
    /// Inkling-2-Looped (`inkling2_loop`, femto-mini-1.0_26B) CPU reference.
    FemtoCpu(FemtoCpu),
    /// Dory 2.0 4B (`dory2`) looped-depth hybrid: Vulkan engine (default) or
    /// CPU f32 reference. Session/chat/serve backend (GPU full-state snapshots
    /// + prompt-prefix reuse; no speculation).
    Dory2(Dory2Backend),
    /// DeepSeek-V4-Flash (`deepseek4`) CPU f32 reference (mmap'd split GGUF,
    /// on-demand row dequantization; mHC + absorbed MLA + sparse MoE).
    Deepseek4Cpu(Deepseek4Cpu),
}

/// Dory 2.0 backend behind [`Runner`]: Vulkan GPU engine (default) or the
/// CPU f32 reference (`INF_DORY_GPU=0` / `--dory-cpu`).
pub enum Dory2Backend {
    Gpu(Dory2Gpu),
    /// CPU f32 reference: engine + parsed ModelConfig/context for the Runner
    /// accessors (`Dory2Cpu` itself exposes only the `dory2` section).
    Cpu {
        eng: Dory2Cpu,
        cfg: ModelConfig,
        max_ctx: u32,
    },
}

impl Dory2Backend {
    fn config(&self) -> &ModelConfig {
        match self {
            Dory2Backend::Gpu(e) => e.config(),
            Dory2Backend::Cpu { cfg, .. } => cfg,
        }
    }
    fn max_ctx(&self) -> u32 {
        match self {
            Dory2Backend::Gpu(e) => e.max_ctx() as u32,
            Dory2Backend::Cpu { max_ctx, .. } => *max_ctx,
        }
    }
    fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        match self {
            Dory2Backend::Gpu(e) => e.prefill(ids),
            Dory2Backend::Cpu { eng, .. } => eng.prefill(ids),
        }
    }
    fn decode_token(&mut self, t: u32) -> Result<(), String> {
        match self {
            Dory2Backend::Gpu(e) => e.decode_token(t),
            Dory2Backend::Cpu { eng, .. } => eng.decode_token(t),
        }
    }
    fn logits(&self) -> Vec<f32> {
        match self {
            Dory2Backend::Gpu(e) => e.logits(),
            Dory2Backend::Cpu { eng, .. } => eng.logits(),
        }
    }
    fn reset(&mut self) {
        match self {
            Dory2Backend::Gpu(e) => {
                let _ = e.reset();
            }
            Dory2Backend::Cpu { eng, .. } => eng.reset(),
        }
    }
    fn pos(&self) -> u32 {
        match self {
            Dory2Backend::Gpu(e) => e.pos(),
            Dory2Backend::Cpu { eng, .. } => eng.pos(),
        }
    }
    fn set_pos(&mut self, pos: u32) {
        match self {
            Dory2Backend::Gpu(e) => e.set_pos(pos),
            Dory2Backend::Cpu { eng, .. } => eng.set_pos(pos),
        }
    }
}

impl Runner<'_> {
    pub fn config(&self) -> &ModelConfig {
        match self {
            Runner::Dense(e) => e.config(),
            Runner::Moe(e) => e.config(),
            Runner::Qwen35Cpu(e) => e.config(),
            Runner::Qwen35(e) => e.config(),
            Runner::Qwen35Moe(e) => e.config(),
            Runner::MuseCpu(e) => e.config(),
            Runner::Qwen4(e) => &e.cfg,
            Runner::FemtoCpu(e) => &e.cfg,
            Runner::Dory2(e) => e.config(),
            Runner::Deepseek4Cpu(e) => e.config(),
        }
    }
    pub fn kv_format(&self) -> KvFormat {
        match self {
            Runner::Dense(e) => e.kv_format(),
            Runner::Moe(e) => e.kv_format(),
            Runner::Qwen35Cpu(_) => KvFormat::F16,
            Runner::Qwen35(e) => e.kv_format(),
            Runner::Qwen35Moe(e) => e.kv_format(),
            Runner::MuseCpu(_) => KvFormat::F16,
            Runner::Qwen4(_) => KvFormat::F16,
            Runner::FemtoCpu(_) => KvFormat::F16,
            Runner::Dory2(_) => KvFormat::F16,
            Runner::Deepseek4Cpu(_) => KvFormat::F16,
        }
    }
    pub fn max_ctx(&self) -> u32 {
        match self {
            Runner::Dense(e) => e.max_ctx(),
            Runner::Moe(e) => e.max_ctx(),
            Runner::Qwen35Cpu(e) => e.max_ctx(),
            Runner::Qwen35(e) => e.max_ctx(),
            Runner::Qwen35Moe(e) => e.max_ctx(),
            Runner::MuseCpu(e) => e.max_ctx(),
            Runner::Qwen4(e) => e.max_ctx(),
            Runner::FemtoCpu(e) => e.max_ctx(),
            Runner::Dory2(e) => e.max_ctx(),
            Runner::Deepseek4Cpu(e) => e.max_ctx() as u32,
        }
    }
    pub fn chunk_size(&self) -> u32 {
        match self {
            Runner::Dense(e) => e.chunk_size(),
            Runner::Moe(_) => 0,
            Runner::Qwen35Cpu(_) => 1,
            Runner::Qwen35(_) => 1,
            Runner::Qwen35Moe(_) => 1,
            // MuseCpu internally runs batched prompt prefill (default chunk 16)
            // and token-by-token decode; the reported chunk is the prompt batch.
            Runner::MuseCpu(_) => 16,
            Runner::Qwen4(_) => 1,
            Runner::FemtoCpu(_) => 1,
            Runner::Dory2(_) => 1,
            Runner::Deepseek4Cpu(_) => 1,
        }
    }
    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        match self {
            Runner::Dense(e) => e.prefill(ids),
            Runner::Moe(e) => e.prefill(ids),
            Runner::Qwen35Cpu(e) => e.prefill(ids),
            Runner::Qwen35(e) => e.prefill(ids),
            Runner::Qwen35Moe(e) => e.prefill(ids),
            Runner::MuseCpu(e) => e.prefill(ids),
            Runner::Qwen4(e) => e.prefill(ids),
            Runner::FemtoCpu(e) => e.prefill(ids),
            Runner::Dory2(e) => e.prefill(ids),
            Runner::Deepseek4Cpu(e) => e.prefill(ids),
        }
    }
    /// Prefill and capture full-state snapshots after the given token counts
    /// (hybrid qwen35/qwen35moe, Muse CPU and Dory2 GPU; other backends ignore
    /// snapshots).
    pub fn prefill_with_snapshots(
        &mut self,
        ids: &[u32],
        snap_after: &[usize],
    ) -> Result<Vec<(u32, Vec<u8>)>, String> {
        match self {
            Runner::Qwen35(e) => e.prefill_with_snapshots(ids, snap_after),
            Runner::Qwen35Moe(e) => e.prefill_with_snapshots(ids, snap_after),
            Runner::MuseCpu(e) => e.prefill_with_snapshots(ids, snap_after),
            Runner::Qwen4(e) => e.prefill_with_snapshots(ids, snap_after),
            Runner::FemtoCpu(e) => e.prefill_with_snapshots(ids, snap_after),
            Runner::Dory2(Dory2Backend::Gpu(e)) => e.prefill_with_snapshots(ids, snap_after),
            Runner::Deepseek4Cpu(_) => {
                self.prefill(ids)?;
                Ok(Vec::new())
            }
            _ => {
                self.prefill(ids)?;
                Ok(Vec::new())
            }
        }
    }
    pub fn decode_token(&mut self, t: u32) -> Result<(), String> {
        match self {
            Runner::Dense(e) => e.decode_token(t),
            Runner::Moe(e) => e.decode_token(t),
            Runner::Qwen35Cpu(e) => e.decode_token(t, true),
            Runner::Qwen35(e) => e.decode_token(t),
            Runner::Qwen35Moe(e) => e.decode_token(t),
            Runner::MuseCpu(e) => e.decode_token(t),
            Runner::Qwen4(e) => e.decode_token(t),
            Runner::FemtoCpu(e) => e.decode_token(t),
            Runner::Dory2(e) => e.decode_token(t),
            Runner::Deepseek4Cpu(e) => e.decode_token(t),
        }
    }
    /// Round 138 greedy fast path: forward `t` and return the argmax token
    /// computed on device (skips the full logits readback). `Ok(None)` means
    /// this backend/engine cannot do it; nothing was advanced, so the caller
    /// falls back to `decode_token` + `logits`.
    pub fn decode_token_argmax(&mut self, t: u32) -> Result<Option<u32>, String> {
        match self {
            Runner::Qwen35(e) => e.decode_token_argmax(t),
            _ => Ok(None),
        }
    }
    /// Round 138: re-copy the last full logits vector to the host buffer after
    /// greedy fast-path steps (the head wrote only the argmax pair there).
    /// No-op for backends whose `logits` is always current.
    pub fn refresh_logits(&mut self) -> Result<(), String> {
        match self {
            Runner::Qwen35(e) => e.refresh_logits_host(),
            _ => Ok(()),
        }
    }
    /// Speculative verification: run `drafts` as one batch and return target
    /// logits after each drafted token. Caller must roll back `set_pos` past any
    /// rejected suffix.
    pub fn verify_drafts_with_snaps(
        &mut self, drafts: &[u32],
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<u8>>), String> {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.verify_drafts_with_snaps(drafts),
            _ => Ok((self.verify_drafts(drafts)?, Vec::new())),
        }
    }
    pub fn verify_drafts(&mut self, drafts: &[u32]) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Runner::Dense(e) => e.verify_drafts(drafts),
            Runner::Moe(e) => e.verify_drafts(drafts),
            Runner::Qwen35Cpu(_) => Err(
                "speculative decoding is not supported with the qwen35 CPU backend".into(),
            ),
            Runner::Qwen35(e) => e.verify_drafts(drafts),
            Runner::Qwen35Moe(e) => e.verify_drafts(drafts),
            Runner::MuseCpu(e) => e.verify_drafts(drafts),
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.verify_drafts(drafts),
            Runner::Qwen4(_) => {
                Err("speculative decoding is not yet supported with the qwen4exp backend".into())
            }
            Runner::FemtoCpu(_) => {
                Err("speculative decoding is not supported with the inkling2_loop CPU reference".into())
            }
            Runner::Dory2(_) => {
                Err("speculative decoding is not supported with the dory2 backend".into())
            }
            Runner::Deepseek4Cpu(_) => {
                Err("speculative decoding is not supported with the deepseek4 CPU reference".into())
            }
        }
    }
    /// Muse DFlash2: enable/disable target-tap capture (residual inputs of
    /// target layers 2,14,26,38,50).
    pub fn set_tap_capture(&mut self, on: bool) -> Result<(), String> {
        match self {
            Runner::MuseCpu(e) => {
                e.set_tap_capture(on);
                Ok(())
            }
            _ => Err("tap capture is only supported for the Muse CPU backend".into()),
        }
    }
    /// Muse DFlash2: take captured target taps `[tokens][5][6656]`.
    pub fn take_taps(&mut self) -> Result<Vec<f32>, String> {
        match self {
            Runner::MuseCpu(e) => Ok(e.take_taps()),
            _ => Err("tap capture is only supported for the Muse CPU backend".into()),
        }
    }
    /// Muse DFlash2 verify: feed `[anchor] + drafts` (`<= 16` tokens) and return
    /// target logits after each fed token (`drafts.len() + 1` rows).
    pub fn verify_anchor_drafts(
        &mut self,
        anchor: u32,
        drafts: &[u32],
    ) -> Result<Vec<Vec<f32>>, String> {
        match self {
            Runner::MuseCpu(e) => e.verify_anchor_drafts(anchor, drafts),
            _ => Err("anchor verify is only supported for the Muse CPU backend".into()),
        }
    }
    /// Native MTP head available in this model/backend (qwen35 / qwen35moe).
    pub fn mtp_available(&self) -> bool {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.mtp_available(),
            Runner::Qwen35(e) => e.mtp_available(),
            Runner::Qwen35Moe(e) => e.mtp_available(),
            _ => false,
        }
    }
    pub fn enable_mtp(&mut self) -> Result<(), String> {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.enable_mtp(std::env::var("INF_QWEN4_MTP").map_err(|_| {
                "--spec mtp for qwen4exp requires --mtp <mtp.gguf>".to_string()
            })?),
            Runner::Qwen35(e) => e.enable_mtp(),
            Runner::Qwen35Moe(e) => e.enable_mtp(),
            _ => Err("native MTP drafting is only supported for qwen35/qwen35moe (Vulkan)".into()),
        }
    }
    /// First draft token: MTP forward at the current target position using the
    /// pending target hidden state.
    pub fn mtp_draft_first(&mut self, token: u32) -> Result<Vec<f32>, String> {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.mtp_draft_first(token),
            Runner::Qwen35(e) => e.mtp_draft_first(token),
            Runner::Qwen35Moe(e) => e.mtp_draft_first(token),
            _ => Err("native MTP drafting is only supported for qwen35/qwen35moe (Vulkan)".into()),
        }
    }
    /// Chained MTP draft forward at `pos` using the previous MTP hidden output.
    /// Qwen4 MTP draft returning the drafted token id directly (no 248k-logits
    /// vector round-trip); None for other backends.
    pub fn mtp_qwen4_draft(&mut self, first: bool, pos: u32, token: u32) -> Option<Result<u32, String>> {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => Some(if first {
                e.mtp_draft_token(token)
            } else {
                e.mtp_draft_next_token(pos, token)
            }),
            _ => None,
        }
    }

    pub fn mtp_draft_next(&mut self, pos: u32, token: u32) -> Result<Vec<f32>, String> {
        match self {
            #[cfg(feature = "qwen4-mtp")]
            Runner::Qwen4(e) => e.mtp_draft_next(pos, token),
            Runner::Qwen35(e) => e.mtp_draft_next(pos, token),
            Runner::Qwen35Moe(e) => e.mtp_draft_next(pos, token),
            _ => Err("native MTP drafting is only supported for qwen35/qwen35moe (Vulkan)".into()),
        }
    }
    pub fn logits(&self) -> Vec<f32> {
        match self {
            Runner::Dense(e) => e.logits(),
            Runner::Moe(e) => e.logits(),
            Runner::Qwen35Cpu(e) => e.logits(),
            Runner::Qwen35(e) => e.logits(),
            Runner::Qwen35Moe(e) => e.logits(),
            Runner::MuseCpu(e) => e.logits(),
            Runner::Qwen4(e) => e.logits(),
            Runner::FemtoCpu(e) => e.logits(),
            Runner::Dory2(e) => e.logits(),
            Runner::Deepseek4Cpu(e) => e.logits(),
        }
    }
    pub fn stats(&self) -> Option<MoeStats> {
        match self {
            Runner::Moe(e) => Some(e.stats),
            Runner::Dense(_)
            | Runner::Qwen35Cpu(_)
            | Runner::Qwen35(_)
            | Runner::Qwen35Moe(_)
            | Runner::MuseCpu(_)
            | Runner::Qwen4(_)
            | Runner::FemtoCpu(_)
            | Runner::Dory2(_)
            | Runner::Deepseek4Cpu(_) => None,
        }
    }
    pub fn reset(&mut self) {
        match self {
            Runner::Dense(e) => e.reset(),
            Runner::Moe(e) => e.reset(),
            Runner::Qwen35Cpu(e) => e.reset(),
            Runner::Qwen35(e) => e.reset(),
            Runner::Qwen35Moe(e) => e.reset(),
            Runner::MuseCpu(e) => e.reset(),
            Runner::Qwen4(e) => e.reset(),
            Runner::FemtoCpu(e) => e.reset(),
            Runner::Dory2(e) => e.reset(),
            Runner::Deepseek4Cpu(e) => e.reset(),
        }
    }
    /// Current KV sequence position (tokens already in the KV cache).
    pub fn pos(&self) -> u32 {
        match self {
            Runner::Dense(e) => e.pos(),
            Runner::Moe(e) => e.pos,
            Runner::Qwen35Cpu(e) => e.pos(),
            Runner::Qwen35(e) => e.pos(),
            Runner::Qwen35Moe(e) => e.pos(),
            Runner::MuseCpu(e) => e.pos(),
            Runner::Qwen4(e) => e.pos(),
            Runner::FemtoCpu(e) => e.pos(),
            Runner::Dory2(e) => e.pos(),
            Runner::Deepseek4Cpu(e) => e.pos() as u32,
        }
    }
    /// Move the sequence position (resume prefill from a cached prefix).
    pub fn set_pos(&mut self, pos: u32) {
        match self {
            Runner::Dense(e) => e.set_pos(pos),
            Runner::Moe(e) => e.pos = pos,
            Runner::Qwen35Cpu(e) => e.set_pos(pos),
            Runner::Qwen35(e) => e.set_pos(pos),
            Runner::Qwen35Moe(e) => e.set_pos(pos),
            Runner::MuseCpu(e) => e.set_pos(pos),
            Runner::Qwen4(e) => e.set_pos(pos),
            Runner::FemtoCpu(e) => e.set_pos(pos),
            Runner::Dory2(e) => e.set_pos(pos),
            Runner::Deepseek4Cpu(e) => e.set_pos(pos),
        }
    }
    /// Qwen4 MTP rollback: capture/restore full stateful GDN/QSA/PLE/mHC
    /// snapshots around speculative verify (O(snapshot), no prefix replay).
    #[cfg(feature = "qwen4-mtp")]
    pub fn qwen4_snapshot(&mut self) -> Result<Vec<u8>, String> {
        match self {
            Runner::Qwen4(e) => e.snapshot_state(),
            _ => Err("qwen4_snapshot requires the qwen4exp backend".into()),
        }
    }
    #[cfg(feature = "qwen4-mtp")]
    #[cfg(feature = "qwen4-mtp")]
    pub fn qwen4_snapshot_dev(&mut self, slot: usize) -> Result<Vec<u8>, String> {
        match self { Runner::Qwen4(e) => e.snapshot_dev(slot), _ => Err("qwen4 only".into()) }
    }
    #[cfg(feature = "qwen4-mtp")]
    pub fn qwen4_restore_dev(&mut self, hdr: &[u8], slot: usize) -> Result<(), String> {
        match self { Runner::Qwen4(e) => e.restore_dev(hdr, slot), _ => Err("qwen4 only".into()) }
    }
    pub fn qwen4_restore(&mut self, snap: &[u8]) -> Result<(), String> {
        match self {
            Runner::Qwen4(e) => e.restore_state(snap),
            _ => Err("qwen4_restore requires the qwen4exp backend".into()),
        }
    }
    pub fn start_calibration(&mut self) {
        if let Runner::Moe(e) = self {
            e.start_calibration();
        }
    }
    pub fn take_calibration(&mut self) -> Option<Vec<u64>> {
        match self {
            Runner::Moe(e) => e.take_calibration(),
            Runner::Dense(_)
            | Runner::Qwen35Cpu(_)
            | Runner::Qwen35(_)
            | Runner::Qwen35Moe(_)
            | Runner::MuseCpu(_)
            | Runner::Qwen4(_)
            | Runner::FemtoCpu(_)
            | Runner::Dory2(_)
            | Runner::Deepseek4Cpu(_) => None,
        }
    }
    /// Apply a calibrated hot-set profile; returns true if it was applied (MoE only).
    pub fn apply_profile(&mut self, profile: &MoeProfile) -> Result<bool, String> {
        match self {
            Runner::Moe(e) => {
                e.apply_profile(&profile.hot)?;
                Ok(true)
            }
            Runner::Dense(_)
            | Runner::Qwen35Cpu(_)
            | Runner::Qwen35(_)
            | Runner::Qwen35Moe(_)
            | Runner::MuseCpu(_)
            | Runner::Qwen4(_)
            | Runner::FemtoCpu(_)
            | Runner::Dory2(_)
            | Runner::Deepseek4Cpu(_) => Ok(false),
        }
    }

    /// Preload the profile's hot experts into the slot cache (MoE only); returns
    /// bytes copied (0 for dense / no profile).
    pub fn preload_profile(&mut self) -> Result<u64, String> {
        match self {
            Runner::Moe(e) => e.preload_hot(),
            Runner::Dense(_)
            | Runner::Qwen35Cpu(_)
            | Runner::Qwen35(_)
            | Runner::Qwen35Moe(_)
            | Runner::MuseCpu(_)
            | Runner::Qwen4(_)
            | Runner::FemtoCpu(_)
            | Runner::Dory2(_)
            | Runner::Deepseek4Cpu(_) => Ok(0),
        }
    }

    /// Whether this backend can save/restore full hybrid state (KV + conv +
    /// delta state) for prompt-prefix reuse. Legacy dense/MoE backends use
    /// `set_pos` rollback instead.
    pub fn config_mut(&mut self) -> Option<&mut ModelConfig> {
        match self {
            Runner::Deepseek4Cpu(e) => Some(&mut e.cfg),
            _ => None,
        }
    }
    pub fn supports_state_snapshot(&self) -> bool {
        match self {
            Runner::Qwen35(e) => e.supports_state_snapshot(),
            Runner::Qwen35Moe(e) => e.supports_state_snapshot(),
            Runner::MuseCpu(_) => true,
            Runner::Qwen4(e) => e.supports_state_snapshot(),
            Runner::FemtoCpu(e) => e.supports_state_snapshot(),
            Runner::Dory2(Dory2Backend::Gpu(e)) => e.supports_state_snapshot(),
            _ => false,
        }
    }

    pub fn snapshot_state(&mut self) -> Result<Vec<u8>, String> {
        match self {
            Runner::Qwen35(e) => e.snapshot_state(),
            Runner::Qwen35Moe(e) => e.snapshot_state(),
            Runner::MuseCpu(e) => e.snapshot_state(),
            Runner::Qwen4(e) => e.snapshot_state(),
            Runner::FemtoCpu(e) => e.snapshot_state(),
            Runner::Dory2(Dory2Backend::Gpu(e)) => e.snapshot_state(),
            _ => Err("state snapshots are supported for qwen35/qwen35moe, muse-glimmer, qwen4exp (GPU) and dory2 (GPU) only".into()),
        }
    }

    pub fn restore_state(&mut self, data: &[u8]) -> Result<(), String> {
        match self {
            Runner::Qwen35(e) => e.restore_state(data),
            Runner::Qwen35Moe(e) => e.restore_state(data),
            Runner::MuseCpu(e) => e.restore_state(data),
            Runner::Qwen4(e) => e.restore_state(data),
            Runner::FemtoCpu(e) => e.restore_state(data),
            Runner::Dory2(Dory2Backend::Gpu(e)) => e.restore_state(data).map(|_| ()),
            _ => Err("state snapshots are supported for qwen35/qwen35moe, muse-glimmer, qwen4exp (GPU) and dory2 (GPU) only".into()),
        }
    }

    /// Install image embeddings at absolute text positions for the next
    /// prefill (Muse and Inkling-2/femto backends). `ranges` is
    /// `(start_pos, rows)` with `rows.len()` a multiple of the model hidden size.
    pub fn set_image_embeddings(&mut self, ranges: Vec<(usize, Vec<f32>)>) -> Result<(), String> {
        match self {
            Runner::MuseCpu(e) => {
                e.set_image_embeddings(ranges);
                Ok(())
            }
            Runner::FemtoCpu(e) => {
                e.set_image_embeddings(ranges);
                Ok(())
            }
            _ if ranges.is_empty() => Ok(()),
            _ => Err("image embeddings are supported only on the Muse and inkling2_loop backends".into()),
        }
    }
}
