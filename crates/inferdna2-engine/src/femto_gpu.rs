//! Vulkan prototype for femto-mini phase 2 (`inkling2_loop` / `femto-mini-1.0_26B`).
//!
//! This module is a **standalone prototype** (not wired into `FemtoCpu` /
//! `Runner` / serve). It holds two layers:
//!
//! 1. **`FemtoGpu`** — the round-126 validated kernels plus the round-130
//!    forward ops:
//!    - `ptq1_0_gemv.comp`: `out[row] = dot(dequant(W_row), x)` for ggml type 143
//!      PTQ1_0 (128 weights per 28-byte block; exact ggml ternary dequant),
//!      validated against `dequantize_row` / real expert tensors.
//!    - `fwht32.comp` / `fwht_block.comp`: 32-wide and generic 32/256/1024
//!      normalized Sylvester-Walsh-Hadamard block transforms matching
//!      `femto_prism::HadamardFold` (bit-exact vs CPU).
//!    - Round-130 ops (validated against CPU in `gpu_femto_ops_matches_cpu`,
//!      max_abs <= ~5e-5 / rel <= ~2e-6 unless noted):
//!      `femto_q3k_gemv.comp` (Q3_K dense/head GEMV, 2-D grid for the 200058-row
//!      head), `femto_q3k_row.comp` (latent embedding row dequant),
//!      `femto_clip.comp` (Q/R per-head scale + L2 clip + tau; K clip; V
//!      per-head RMSNorm), `femto_shortconv.comp` (k=4 shortconv, static and
//!      dynamic taps, per-slot state), `femto_mix.comp` (depth attention over
//!      the residual bank), `femto_attn.comp` (GQA, relative bias table, sink,
//!      SWA `first_key`, zero row for dist >= extent), `femto_situ.comp`,
//!      `femto_router.comp` (sigmoid probs + bias top-8, lower-id tie break,
//!      route scale), `femto_ctrl_apply.comp` (loop control tanh gates),
//!      `femto_gate.comp`, `femto_softcap.comp`, `femto_axpy.comp`; plus the
//!      existing `rmsnorm.comp`, `gemv_f32.comp`, `gemv_bf16.comp`,
//!      `add_inplace.comp`, `zero_f32.comp` and the round-126 PTQ1_0/FWHT
//!      kernels.
//! 2. **`FemtoGpuForward`** — full GPU forward for one token: embedding
//!    (Q3_K row + inverse FWHT + norm) -> prelude -> loop core (3 passes:
//!    depth mix, loop control MLPs, shortconv, GQA attention, gate, output
//!    proj, post-conv, router) -> postlude -> MoE (8 expert PTQ1_0 GEMV +
//!    SiTU + FWHT32 fold) -> depth mix -> output norm + folded Q3_K head +
//!    softcap. Per-slot K/V history and shortconv state live in device
//!    buffers; all dense Q3_K/F32/BF16 weights are uploaded once at open into
//!    three offset-addressed buffers; the 8 routed expert slices (13.9 MB) are
//!    streamed from the mmap per layer visit. `step`/`prefill`/`decode_token`/
//!    `logits`/`pos`/`reset` mirror `FemtoCpu`. Validated in
//!    `gpu_femto_forward_matches_cpu`: full 200058 logits vs `FemtoCpu` on
//!    prompt "The capital of France is" + 3 greedy steps: max_abs <= 4.9e-5,
//!    r = 1.00000000, argmax equal every step, greedy ids
//!    `[152717, 13, 68014]` (oracle-validated CPU greedy), reset reproduces
//!    the first-token logits bit-exactly.
//!
//! Measured on the RX 6600M (gfx1032), warm page cache, 16 threads, ctx 32:
//! GPU forward **276-350 ms/token** (mean ~290 ms after the first token;
//! ~6 ms/layer of which ~4.5-5 ms is the expert-slice upload) vs `FemtoCpu`
//! **~4.26 s/token** (about 14x), including the 800 KB logits readback.
//! `INF_FEMTO_GPU_TRACE=1` prints the per-layer breakdown
//! (rec1/sub1/meta/upload/phase2).
//!
//! Buffer conventions: weights/signs/x are plain device-local storage buffers;
//! the PTQ1_0 row start is word-aligned because 28 is a multiple of 4, and `x`
//! must be 16-byte aligned (`vec4` loads). Q3_K rows are 110-byte blocks (not
//! word-aligned), so `femto_q3k_*` read bytes with a word-shift helper.
//! GPU runs are serialized with `python tools\ref\scan_work\gpu_lock.py 900 -- <command>`;
//! tests are `#[ignore]` because they need the Vulkan device and the real model:
//!
//! ```text
//! cargo test --release -p inferdna2-engine femto_gpu::tests -- --ignored --nocapture
//! ```
//!
//! Still missing for a production phase-2 engine (round-130 prototype limits):
//! an expert-slice cache/pool (the 5.35 GB PTQ1_0 pool cannot sit in 8 GB VRAM;
//! per-visit DMA currently dominates the token), K/V capacity is fixed at open
//! (`48*ctx*1024*4*2` bytes; 25 MB at ctx=64, 200 MB at ctx=512) and full
//! attention requires `pos + 1 <= 4096` (shared tile in `femto_attn.comp`),
//! batching/multi-token prefill, snapshots/serve wiring, and the oracle check
//! (CPU reference is f32; prompt1/Hello greedy ids are the end-to-end gate).
#![allow(dead_code)]

use ash::vk;
use std::collections::HashMap;

use inferdna2_gguf::{Gguf, GgmlType};
use inferdna2_model::{Inkling2Config, ModelConfig};
use inferdna2_vulkan::{Buffer, Kernel, Vulkan, push_u32s, shaders};

/// PTQ1_0 block: 128 weights in 28 bytes (`qs[24]`, `qh[2]`, `d` f16).
pub const PTQ1_0_BLOCK_ELEMS: u32 = 128;
pub const PTQ1_0_BLOCK_BYTES: u32 = 28;
/// Packed block size in u32 words (28 / 4): every block and row is
/// 4-byte aligned in the raw GGUF tensor.
pub const PTQ1_0_BLOCK_WORDS: u32 = 7;
/// FWHT block sizes supported by the generic kernel, and the femto prism
/// widths they are used with (`ffn_down_exps` 32, `ffn_gate_up_exps` 256,
/// `attn_output` 1024).
pub const FWHT_BLOCKS: [u32; 3] = [32, 256, 1024];

/// Bytes in one PTQ1_0 row for `in_dim` inputs (`in_dim` must be a multiple of
/// 128; rows are blocks along the input dimension).
pub fn ptq1_0_row_bytes(in_dim: u32) -> Result<u32, String> {
    if in_dim == 0 || in_dim % PTQ1_0_BLOCK_ELEMS != 0 {
        return Err(format!(
            "PTQ1_0 in_dim {in_dim} is not a positive multiple of {PTQ1_0_BLOCK_ELEMS}"
        ));
    }
    Ok(in_dim / PTQ1_0_BLOCK_ELEMS * PTQ1_0_BLOCK_BYTES)
}

/// Scale factor of the normalized block Hadamard transform, computed exactly
/// like `femto_prism::HadamardFold` (`1 / sqrt(block)` in f32) and passed to
/// the shaders as f32 bits so GPU and CPU use the same factor.
fn fwht_scale(block: u32) -> f32 {
    1.0f32 / (block as f32).sqrt()
}

fn push_f32(v: &mut Vec<u8>, x: f32) {
    v.extend_from_slice(&x.to_bits().to_le_bytes());
}

/// Owned Vulkan context for the femto phase-2 prototype kernels.
///
/// `new()` brings up `Vulkan` (the same `Vulkan::new()` as Qwen4/Muse; picks
/// the RX 6600M on this host) and creates the three compute pipelines. One
/// command buffer/fence pair is used for all prototype work; `begin`/`submit`
/// bracket explicit multi-dispatch command buffers (used for FWHT -> barrier ->
/// GEMV and by the microbench), while the `*_full` helpers upload, run and
/// read back in one call.
pub struct FemtoGpu {
    vk: Vulkan,
    gemv: Kernel,
    fwht32: Kernel,
    fwht_block: Kernel,
    clip: Kernel,
    shortconv: Kernel,
    mix: Kernel,
    attn: Kernel,
    situ: Kernel,
    axpy: Kernel,
    gate: Kernel,
    softcap: Kernel,
    gemv8: Kernel,
    situ8: Kernel,
    sum8: Kernel,
    ctrl_apply: Kernel,
    router: Kernel,
    q3k_gemv: Kernel,
    q3k_row: Kernel,
    rmsnorm: Kernel,
    gemv_f32: Kernel,
    gemv_bf16: Kernel,
    zero: Kernel,
    add: Kernel,
    /// Reused staging buffer + transfer command buffer/fence for
    /// `upload_regions` (grows as needed; 16 MB minimum for expert slices).
    upload: std::cell::RefCell<Option<UploadScratch>>,
    /// Persistent readback staging (round 136), grows to the largest read.
    read_staging: std::cell::RefCell<Option<Buffer>>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

/// Round-133 pipelined expert upload: two staging buffers + two transfer
/// command buffers/fences, both persistently mapped, so the host memcpy of
/// chunk k+1 overlaps the PCIe transfer of chunk k. `cap` is the per-slot
/// capacity (>= 16 MiB; grows if a single chunk needs more).
const UPLOAD_SLOTS: usize = 2;

struct UploadSlot {
    staging: Buffer,
    /// Persistently mapped host address of `staging` (`vkMapMemory` once at
    /// creation; unmapped before destroy).
    map: usize,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    in_flight: bool,
}

struct UploadScratch {
    slots: [UploadSlot; UPLOAD_SLOTS],
    cap: usize,
    pool: vk::CommandPool,
    trace: bool,
}

impl Drop for FemtoGpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            self.vk.device.destroy_fence(self.fence, None);
            self.vk.device.destroy_command_pool(self.pool, None);
        }
        if let Some(b) = self.read_staging.borrow_mut().take() {
            unsafe {
                let _ = self.vk.device.device_wait_idle();
            }
            self.vk.destroy_buffer(b);
        }
        if let Some(u) = self.upload.borrow_mut().take() {
            let UploadScratch { slots, pool, .. } = u;
            unsafe {
                let _ = self.vk.device.device_wait_idle();
                for s in &slots {
                    self.vk.unmap(&s.staging);
                    self.vk.device.destroy_fence(s.fence, None);
                }
                self.vk.device.destroy_command_pool(pool, None);
            }
            for s in slots {
                self.vk.destroy_buffer(s.staging);
            }
        }
    }
}

impl FemtoGpu {
    /// Bring up Vulkan and compile the three prototype kernels.
    pub fn new() -> Result<Self, String> {
        let vk = Vulkan::new()?;
        // Bindings: W/S, X, O (all storage buffers). Push constants: u32-only,
        // 3 words for gemv/fwht32, 4 words for fwht_block.
        let gemv = vk.create_kernel(shaders::PTQ1_0_GEMV, None, 3, 12)?;
        let fwht32 = vk.create_kernel(shaders::FWHT32, None, 3, 12)?;
        let fwht_block = vk.create_kernel(shaders::FWHT_BLOCK, None, 3, 16)?;
        // femto forward ops (round 130): push-constant sizes match the GLSL
        // layouts; bindings are whole storage buffers.
        let clip = vk.create_kernel(shaders::FEMTO_CLIP, None, 2, 24)?;
        let shortconv = vk.create_kernel(shaders::FEMTO_SHORTCONV, None, 5, 24)?;
        let mix = vk.create_kernel(shaders::FEMTO_MIX, None, 4, 20)?;
        let attn = vk.create_kernel(shaders::FEMTO_ATTN, None, 7, 44)?;
        let situ = vk.create_kernel(shaders::FEMTO_SITU, None, 2, 12)?;
        let axpy = vk.create_kernel(shaders::FEMTO_AXPY, None, 2, 20)?;
        let gate = vk.create_kernel(shaders::FEMTO_GATE, None, 3, 4)?;
        let softcap = vk.create_kernel(shaders::FEMTO_SOFTCAP, None, 1, 8)?;
        let ctrl_apply = vk.create_kernel(shaders::FEMTO_CTRL_APPLY, None, 4, 8)?;
        let router = vk.create_kernel(shaders::FEMTO_ROUTER, None, 3, 16)?;
        let q3k_gemv = vk.create_kernel(shaders::FEMTO_Q3K_GEMV, None, 3, 12)?;
        let q3k_row = vk.create_kernel(shaders::FEMTO_Q3K_ROW, None, 2, 8)?;
        let rmsnorm = vk.create_kernel(shaders::RMSNORM, None, 3, 28)?;
        let gemv_f32 = vk.create_kernel(shaders::GEMV_F32, None, 3, 12)?;
        let gemv_bf16 = vk.create_kernel(shaders::GEMV_BF16, None, 3, 12)?;
        let zero = vk.create_kernel(shaders::ZERO_F32, None, 1, 4)?;
        let add = vk.create_kernel(shaders::ADD_INPLACE, None, 2, 4)?;
        // Round 136: batched 8-expert PTQ1_0 GEMV (52-byte push: base[8] +
        // in/out/n_exp/x_stride_v4/o_stride), batched SiTU (16 bytes),
        // weighted sum of 8 expert outputs (40 bytes: w[8] + n + y_stride+n_exp).
        let gemv8 = vk.create_kernel(shaders::FEMTO_PTQ_GEMV8, None, 4, 52)?;
        let situ8 = vk.create_kernel(shaders::FEMTO_SITU8, None, 2, 16)?;
        let sum8 = vk.create_kernel(shaders::FEMTO_SUM8, None, 2, 44)?;
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        Ok(Self {
            vk,
            gemv,
            fwht32,
            fwht_block,
            clip,
            shortconv,
            mix,
            attn,
            situ,
            axpy,
            gate,
            softcap,
            gemv8,
            situ8,
            sum8,
            ctrl_apply,
            router,
            q3k_gemv,
            q3k_row,
            rmsnorm,
            gemv_f32,
            gemv_bf16,
            zero,
            add,
            upload: std::cell::RefCell::new(None),
            read_staging: std::cell::RefCell::new(None),
            pool,
            cmd,
            fence,
        })
    }

    pub fn device_name(&self) -> String {
        inferdna2_vulkan::cstr_array_to_string(&self.vk.props.device_name)
    }

    /// Device feature flags relevant to phase-2 kernel choices (whether the
    /// q8_1/integer-dot PTQ1_0 variant from the PrismML fork is even available
    /// on this GPU). `shader_integer_dot_product` gates DP4A-style paths.
    pub fn features(&self) -> inferdna2_vulkan::FeatureSummary {
        self.vk.features
    }

    /// Upload arbitrary bytes into a device-local storage buffer, zero-padding
    /// to a 4-byte boundary so the shaders' u32 reads stay inside the buffer.
    pub fn upload(&self, bytes: &[u8]) -> Result<Buffer, String> {
        let padded = ((bytes.len() + 3) & !3).max(4);
        let b = crate::alloc_bytes(&self.vk, padded as u64)?;
        if !bytes.is_empty() {
            crate::upload_bytes_at(&self.vk, &b, 0, bytes)?;
        }
        Ok(b)
    }

    /// Upload f32 data into a device-local storage buffer.
    pub fn upload_f32(&self, data: &[f32]) -> Result<Buffer, String> {
        let mut bytes = Vec::with_capacity(data.len() * 4);
        for v in data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        self.upload(&bytes)
    }

    /// Device-local f32 storage buffer (also usable as a readback source).
    pub fn alloc_f32(&self, n: usize) -> Result<Buffer, String> {
        crate::alloc_f32(&self.vk, n.max(1) as u64, false)
    }

    /// Copy `n` f32 values from a device buffer back to the host. Records on
    /// the prototype command buffer (resets/ends/submits it), so call it at a
    /// sync point, not while recording.
    pub fn read_f32(&self, b: &Buffer, n: usize) -> Result<Vec<f32>, String> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * 4) as vk::DeviceSize;
        if bytes > b.size {
            return Err(format!(
                "read_f32: {bytes} bytes requested from a {}-byte buffer",
                b.size
            ));
        }
        // Round 136: reuse a persistent staging buffer (was: create + destroy
        // an 800232-byte buffer every token; that per-token alloc was the
        // 800232-byte allocation that failed at large expert-pool sizes).
        let mut guard = self.read_staging.borrow_mut();
        let need_new = match guard.as_ref() {
            Some(b) => b.size < bytes,
            None => true,
        };
        if need_new {
            if let Some(old) = guard.take() {
                self.vk.destroy_buffer(old);
            }
            *guard = Some(self.vk.create_buffer(
                bytes,
                vk::BufferUsageFlags::TRANSFER_DST,
                vk::MemoryPropertyFlags::HOST_VISIBLE
                    | vk::MemoryPropertyFlags::HOST_COHERENT
                    | vk::MemoryPropertyFlags::HOST_CACHED,
            )?);
        }
        let staging = *guard.as_ref().unwrap();
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
        let mb = vk::MemoryBarrier {
            src_access_mask: vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE,
            dst_access_mask: vk::AccessFlags::TRANSFER_READ,
            ..Default::default()
        };
        unsafe {
            self.vk.device.cmd_pipeline_barrier(
                self.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[mb],
                &[],
                &[],
            );
            self.vk.device.cmd_copy_buffer(
                self.cmd,
                b.buffer,
                staging.buffer,
                &[vk::BufferCopy {
                    src_offset: 0,
                    dst_offset: 0,
                    size: bytes,
                }],
            );
        }
        self.vk.end_cmd(self.cmd);
        self.vk
            .submit_wait(self.vk.compute.handle, self.cmd, self.fence);
        let mut out = vec![0f32; n];
        unsafe {
            let p = self.vk.map_raw(&staging) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), n);
            self.vk.unmap(&staging);
        }
        Ok(out)
    }

    /// Round-132 fast readback: copy `n` f32 values from a **host-visible,
    /// host-coherent, host-cached** storage buffer that the GPU has finished
    /// writing (direct map copy; no staging allocation, no extra transfer
    /// submission). Caller must only use this for buffers allocated with
    /// `femto_mk_f32_host` and only after `submit()`/`submit_wait` has returned.
    pub fn read_f32_host(&self, b: &Buffer, n: usize) -> Result<Vec<f32>, String> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let bytes = (n * 4) as vk::DeviceSize;
        if bytes > b.size {
            return Err(format!(
                "read_f32_host: {bytes} bytes requested from a {}-byte buffer",
                b.size
            ));
        }
        let mut out = vec![0f32; n];
        unsafe {
            let p = self.vk.map_raw(b) as *const f32;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), n);
            self.vk.unmap(b);
        }
        Ok(out)
    }

    /// Descriptor set for `gemv` with whole-buffer bindings `(W, X, O)`.
    pub fn gemv_set(&self, w: &Buffer, x: &Buffer, o: &Buffer) -> vk::DescriptorSet {
        crate::mk_set(&self.vk, &self.gemv, &[(w, 0), (x, 0), (o, 0)])
    }

    /// Descriptor set for `fwht32` with whole-buffer bindings `(X, S, O)`.
    pub fn fwht32_set(&self, x: &Buffer, s: &Buffer, o: &Buffer) -> vk::DescriptorSet {
        crate::mk_set(&self.vk, &self.fwht32, &[(x, 0), (s, 0), (o, 0)])
    }

    /// Descriptor set for `fwht_block` with whole-buffer bindings `(X, S, O)`.
    pub fn fwht_block_set(&self, x: &Buffer, s: &Buffer, o: &Buffer) -> vk::DescriptorSet {
        crate::mk_set(&self.vk, &self.fwht_block, &[(x, 0), (s, 0), (o, 0)])
    }

    pub fn cmd(&self) -> vk::CommandBuffer {
        self.cmd
    }

    /// Reset and begin the prototype command buffer.
    pub fn begin(&self) {
        self.vk.reset_cmd(self.cmd);
        self.vk.begin_cmd(self.cmd);
    }

    /// End and submit the prototype command buffer, waiting on the GPU.
    pub fn submit(&self) {
        self.vk.end_cmd(self.cmd);
        self.vk
            .submit_wait(self.vk.compute.handle, self.cmd, self.fence);
    }

    /// Compute -> compute memory barrier (e.g. between FWHT and GEMV on the
    /// same command buffer).
    pub fn barrier(&self) {
        crate::barrier(&self.vk, self.cmd);
    }

    /// Record one PTQ1_0 GEMV dispatch: `o[row] = dot(W_row, x)`, `row` in
    /// `0..out_dim`; `w_word_off` is the u32 word offset of row 0 in W, so a
    /// slice at `byte_off` uses `byte_off / 4` (4-byte aligned).
    pub fn record_gemv(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w_word_off: u32,
        in_dim: u32,
        out_dim: u32,
    ) {
        self.gemv.dispatch(
            &self.vk,
            cmd,
            set,
            &push_u32s(&[w_word_off, in_dim, out_dim]),
            [out_dim.max(1), 1, 1],
        );
    }

    /// Record one 32-wide FWHT block transform: `n_blocks = x.len() / 32`.
    /// `inverse == false` -> `H(D x)`; `inverse == true` -> `D(H z)`.
    pub fn record_fwht32(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_blocks: u32,
        inverse: bool,
    ) {
        let mut pc = Vec::with_capacity(12);
        pc.extend_from_slice(&n_blocks.to_le_bytes());
        pc.extend_from_slice(&(inverse as u32).to_le_bytes());
        push_f32(&mut pc, fwht_scale(32));
        self.fwht32
            .dispatch(&self.vk, cmd, set, &pc, [n_blocks.max(1), 1, 1]);
    }

    /// Record one generic block FWHT: `block` in {32, 256, 1024}; `n_blocks =
    /// x.len() / block`. Same semantics as `record_fwht32`.
    pub fn record_fwht_block(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_blocks: u32,
        block: u32,
        inverse: bool,
    ) {
        let mut pc = Vec::with_capacity(16);
        pc.extend_from_slice(&n_blocks.to_le_bytes());
        pc.extend_from_slice(&block.to_le_bytes());
        pc.extend_from_slice(&(inverse as u32).to_le_bytes());
        push_f32(&mut pc, fwht_scale(block));
        self.fwht_block
            .dispatch(&self.vk, cmd, set, &pc, [n_blocks.max(1), 1, 1]);
    }

    /// Run one GEMV with an already-created descriptor set (begin + submit).
    pub fn gemv(
        &self,
        set: vk::DescriptorSet,
        w_word_off: u32,
        in_dim: u32,
        out_dim: u32,
    ) -> Result<(), String> {
        self.begin();
        self.record_gemv(self.cmd, set, w_word_off, in_dim, out_dim);
        self.submit();
        Ok(())
    }

    /// Run one 32-wide FWHT with an already-created descriptor set.
    pub fn fwht32(
        &self,
        set: vk::DescriptorSet,
        n_blocks: u32,
        inverse: bool,
    ) -> Result<(), String> {
        self.begin();
        self.record_fwht32(self.cmd, set, n_blocks, inverse);
        self.submit();
        Ok(())
    }

    /// Run one generic block FWHT with an already-created descriptor set.
    pub fn fwht_block(
        &self,
        set: vk::DescriptorSet,
        n_blocks: u32,
        block: u32,
        inverse: bool,
    ) -> Result<(), String> {
        self.begin();
        self.record_fwht_block(self.cmd, set, n_blocks, block, inverse);
        self.submit();
        Ok(())
    }

    /// Upload + run + read back a PTQ1_0 GEMV over raw packed rows.
    /// `w` is `out_dim * ptq1_0_row_bytes(in_dim)` bytes of PTQ1_0 blocks
    /// (row-major; extra trailing bytes are ignored), `x` is `in_dim` f32.
    pub fn gemv_full(
        &self,
        w: &[u8],
        in_dim: u32,
        out_dim: u32,
        x: &[f32],
    ) -> Result<Vec<f32>, String> {
        let row_bytes = ptq1_0_row_bytes(in_dim)? as usize;
        if out_dim == 0 {
            return Err("gemv_full: out_dim must be > 0".into());
        }
        if x.len() != in_dim as usize {
            return Err(format!(
                "gemv_full: x has {} values, expected in_dim {in_dim}",
                x.len()
            ));
        }
        let need = out_dim as usize * row_bytes;
        if w.len() < need {
            return Err(format!(
                "gemv_full: weight bytes {} < {need} needed for {out_dim} rows of {in_dim}",
                w.len()
            ));
        }
        let wb = self.upload(&w[..need])?;
        let xb = self.upload_f32(x)?;
        let ob = self.alloc_f32(out_dim as usize)?;
        let set = self.gemv_set(&wb, &xb, &ob);
        let res = (|| {
            self.gemv(set, 0, in_dim, out_dim)?;
            self.read_f32(&ob, out_dim as usize)
        })();
        self.vk.destroy_buffer(wb);
        self.vk.destroy_buffer(xb);
        self.vk.destroy_buffer(ob);
        res
    }

    /// Upload + run + read back the generic block FWHT (`block` in
    /// {32, 256, 1024}). `signs` is the per-element `D` vector (same length as
    /// `x`); pass all `+1.0` for a pure normalized FWHT.
    pub fn fwht_block_full(
        &self,
        x: &[f32],
        signs: &[f32],
        block: u32,
        inverse: bool,
    ) -> Result<Vec<f32>, String> {
        if !FWHT_BLOCKS.contains(&block) {
            return Err(format!(
                "fwht_block_full: block {block} unsupported (supported: {FWHT_BLOCKS:?})"
            ));
        }
        self.fwht_full_impl(x, signs, block, inverse, true)
    }

    /// Upload + run + read back the 32-wide subgroup FWHT (bit-exact
    /// alternative to `fwht_block_full(..., 32, ...)`).
    pub fn fwht32_full(&self, x: &[f32], signs: &[f32], inverse: bool) -> Result<Vec<f32>, String> {
        self.fwht_full_impl(x, signs, 32, inverse, false)
    }

    /// Convenience dispatcher: block 32 uses the fast subgroup kernel; 256 and
    /// 1024 use the generic shared-memory kernel.
    pub fn fwht_full(
        &self,
        x: &[f32],
        signs: &[f32],
        block: u32,
        inverse: bool,
    ) -> Result<Vec<f32>, String> {
        if !FWHT_BLOCKS.contains(&block) {
            return Err(format!(
                "fwht_full: block {block} unsupported (supported: {FWHT_BLOCKS:?})"
            ));
        }
        self.fwht_full_impl(x, signs, block, inverse, block != 32)
    }

    fn fwht_full_impl(
        &self,
        x: &[f32],
        signs: &[f32],
        block: u32,
        inverse: bool,
        generic: bool,
    ) -> Result<Vec<f32>, String> {
        let n = x.len();
        if n == 0 || n % block as usize != 0 {
            return Err(format!(
                "fwht: length {n} is not a positive multiple of block {block}"
            ));
        }
        if signs.len() != n {
            return Err(format!(
                "fwht: signs length {} != x length {n}",
                signs.len()
            ));
        }
        let n_blocks = (n / block as usize) as u32;
        let xb = self.upload_f32(x)?;
        let sb = self.upload_f32(signs)?;
        let ob = self.alloc_f32(n)?;
        let set = if generic {
            self.fwht_block_set(&xb, &sb, &ob)
        } else {
            self.fwht32_set(&xb, &sb, &ob)
        };
        let res = (|| {
            if generic {
                self.fwht_block(set, n_blocks, block, inverse)?;
            } else {
                self.fwht32(set, n_blocks, inverse)?;
            }
            self.read_f32(&ob, n)
        })();
        self.vk.destroy_buffer(xb);
        self.vk.destroy_buffer(sb);
        self.vk.destroy_buffer(ob);
        res
    }

    // ---------------------------------------------------------- forward ops

    /// Descriptor set over whole-buffer bindings `(buffer, byte_off)` for `k`.
    pub fn set(&self, k: &Kernel, bufs: &[(&Buffer, u64)]) -> vk::DescriptorSet {
        crate::mk_set(&self.vk, k, bufs)
    }

    /// Record one compute dispatch with raw u32 push-constant words (f32
    /// arguments are passed as `f32::to_bits()`).
    fn rec(
        &self,
        k: &Kernel,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        words: &[u32],
        grid: [u32; 3],
    ) {
        let mut pc = Vec::with_capacity(words.len() * 4);
        for w in words {
            pc.extend_from_slice(&w.to_le_bytes());
        }
        k.dispatch(&self.vk, cmd, set, &pc, grid);
    }

    fn cdiv(a: u32, b: u32) -> u32 {
        (a + b - 1) / b
    }

    /// One destination copy within a chunk: `region` index, source byte offset
    /// in that region's slice, destination device offset, staging offset and
    /// length.
    ///
    /// Upload several `(dst buffer, dst byte offset, bytes)` regions using one
    /// or more chunks over two persistently-mapped staging buffers + transfer
    /// command buffers. Chunk k+1 is copied on the host while chunk k is still
    /// in flight on the transfer queue (`submit_async` + per-slot fence wait),
    /// overlapping host memcpy with PCIe transfer. Small uploads (<
    /// `INF_FEMTO_GPU_UPLOAD_SPLIT_MIN_KB`, default 3072 KiB) stay a single
    /// chunk to avoid extra submissions; `INF_FEMTO_GPU_UPLOAD_CHUNK_KB`
    /// (default 4096, min 256) sets the chunk target; `INF_FEMTO_GPU_UPLOAD_PIPE=0`
    /// disables pipelining (single chunk) for A/B; `INF_FEMTO_GPU_UPLOAD_TRACE=1`
    /// prints copy/submit/wait timings. Used per layer visit for the expert
    /// slices.
    pub fn upload_regions(&self, regions: &[(&Buffer, u64, &[u8])]) -> Result<(), String> {
        let mut total = 0u64;
        for (b, off, data) in regions {
            if *off + data.len() as u64 > b.size {
                return Err(format!(
                    "upload_regions: {} + {} > buffer {} bytes",
                    off,
                    data.len(),
                    b.size
                ));
            }
            total += data.len() as u64;
        }
        if total == 0 {
            return Ok(());
        }
        let t_all = std::time::Instant::now();
        let env_u64 = |name: &str, default: u64| -> u64 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let pipe = !matches!(
            std::env::var("INF_FEMTO_GPU_UPLOAD_PIPE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "off" | "false" | "no"
        );
        let target = env_u64("INF_FEMTO_GPU_UPLOAD_CHUNK_KB", 4096).max(256) * 1024;
        let split_min = env_u64("INF_FEMTO_GPU_UPLOAD_SPLIT_MIN_KB", 3072) * 1024;
        // Default 4: same-window Hello16 A/B on this box: 1 thread 116.9 ms/tok,
        // 2 threads 107.8-111.1, 4 threads 106.1-107.5, 8 threads 110.7 (no
        // further gain); 4 also cuts prompt time ~40% vs the r132 single-thread
        // upload. `=1` restores single-thread memcpy for A/B.
        let copy_threads = env_u64("INF_FEMTO_GPU_UPLOAD_THREADS", 4).clamp(1, 8) as usize;
        let n_chunks = if pipe && total > split_min {
            ((total + target - 1) / target).clamp(2, 6) as usize
        } else {
            1
        };
        let chunk_bytes = (total + n_chunks as u64 - 1) / n_chunks as u64;
        // Persistent staging: at least 16 MiB per slot (as before); grow only if
        // a chunk needs more than that.
        let min_cap = (chunk_bytes as usize).max(16 << 20);
        let mut guard = self.upload.borrow_mut();
        let need_new = match guard.as_ref() {
            Some(u) => u.cap < min_cap,
            None => true,
        };
        if need_new {
            let trace = femto_env_flag("INF_FEMTO_GPU_UPLOAD_TRACE");
            if let Some(old) = guard.take() {
                let UploadScratch { slots, pool, .. } = old;
                unsafe {
                    let _ = self.vk.device.device_wait_idle();
                    for s in &slots {
                        self.vk.unmap(&s.staging);
                        self.vk.device.destroy_fence(s.fence, None);
                    }
                    self.vk.device.destroy_command_pool(pool, None);
                }
                for s in slots {
                    self.vk.destroy_buffer(s.staging);
                }
            }
            let pool = self.vk.create_command_pool(self.vk.transfer.family);
            let cmds = self.vk.allocate_command_buffers(pool, UPLOAD_SLOTS as u32);
            let mut slots = Vec::with_capacity(UPLOAD_SLOTS);
            for (i, cmd) in cmds.into_iter().enumerate() {
                let staging = self.vk.create_buffer(
                    min_cap as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    // HOST_CACHED staging: the host memcpy into write-combined
                    // memory was the slow part of the per-visit upload (~6.7 ms
                    // -> ~4.5-5 ms for 13.9 MB on this host).
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                )?;
                let map = unsafe { self.vk.map_raw(&staging) as usize };
                let fence = self.vk.create_fence();
                let _ = i;
                slots.push(UploadSlot {
                    staging,
                    map,
                    cmd,
                    fence,
                    in_flight: false,
                });
            }
            *guard = Some(UploadScratch {
                slots: slots.try_into().map_err(|_| "upload slots".to_string())?,
                cap: min_cap,
                pool,
                trace,
            });
        }
        let u = guard.as_mut().unwrap();
        // Split the regions into `n_chunks` byte chunks at chunk boundaries
        // (a single slice may span two chunks).
        struct Unit {
            r: usize,
            so: usize,
            doff: u64,
            soff: usize,
            len: usize,
        }
        let mut chunks: Vec<Vec<Unit>> = (0..n_chunks).map(|_| Vec::new()).collect();
        {
            let mut pos = 0u64;
            for (ri, (_, dst_off, data)) in regions.iter().enumerate() {
                let mut so = 0usize;
                while so < data.len() {
                    let ci = (pos / chunk_bytes) as usize;
                    let in_chunk = (pos % chunk_bytes) as usize;
                    let room = (chunk_bytes as usize) - in_chunk;
                    let take = (data.len() - so).min(room);
                    chunks[ci].push(Unit {
                        r: ri,
                        so,
                        doff: *dst_off + so as u64,
                        soff: in_chunk,
                        len: take,
                    });
                    so += take;
                    pos += take as u64;
                }
            }
        }
        let mut t_copy = 0f64;
        let mut t_submit = 0f64;
        let mut t_wait = 0f64;
        for (ci, units) in chunks.iter().enumerate() {
            if units.is_empty() {
                continue;
            }
            let slot = ci % UPLOAD_SLOTS;
            let s = &mut u.slots[slot];
            if s.in_flight {
                let t = std::time::Instant::now();
                self.vk.wait_fence(s.fence);
                t_wait += t.elapsed().as_secs_f64() * 1000.0;
                s.in_flight = false;
            }
            let t = std::time::Instant::now();
            unsafe {
                let base = s.map as *mut u8;
                let chunk_total: usize = units.iter().map(|u| u.len).sum();
                let nt = copy_threads.min(units.len().max(1));
                if nt > 1 && chunk_total >= 256 * 1024 {
                    // Split the chunk's bytes into `nt` balanced tasks and copy
                    // in parallel (single-thread mmap->HOST_CACHED copy is
                    // ~2.3-3 GB/s here; 2-4 threads scale it on this host).
                    let target_b = (chunk_total + nt - 1) / nt;
                    let mut tasks: Vec<Vec<(usize, usize, usize)>> =
                        (0..nt).map(|_| Vec::new()).collect();
                    let mut ti = 0usize;
                    let mut room = target_b;
                    for unit in units {
                        let mut so = unit.so;
                        let mut soff = unit.soff;
                        let mut rem = unit.len;
                        let src0 = regions[unit.r].2.as_ptr() as usize;
                        while rem > 0 {
                            if room == 0 {
                                ti += 1;
                                room = target_b;
                            }
                            let take = rem.min(room).min(rem);
                            if take == 0 {
                                break;
                            }
                            tasks[ti].push((src0 + so, s.map + soff, take));
                            so += take;
                            soff += take;
                            rem -= take;
                            room -= take;
                        }
                    }
                    let tasks: Vec<Vec<(usize, usize, usize)>> = tasks
                        .into_iter()
                        .filter(|t| !t.is_empty())
                        .collect();
                    std::thread::scope(|sc| {
                        for t in &tasks {
                            sc.spawn(move || {
                                for &(src, dst, len) in t {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            src as *const u8,
                                            dst as *mut u8,
                                            len,
                                        );
                                    }
                                }
                            });
                        }
                    });
                } else {
                    for unit in units {
                        let (_, _, data) = regions[unit.r];
                        if unit.len > 0 {
                            std::ptr::copy_nonoverlapping(
                                data.as_ptr().add(unit.so),
                                base.add(unit.soff),
                                unit.len,
                            );
                        }
                    }
                }
            }
            t_copy += t.elapsed().as_secs_f64() * 1000.0;
            let t = std::time::Instant::now();
            self.vk.reset_cmd(s.cmd);
            self.vk.begin_cmd(s.cmd);
            for unit in units {
                let (b, _, _) = regions[unit.r];
                unsafe {
                    self.vk.device.cmd_copy_buffer(
                        s.cmd,
                        s.staging.buffer,
                        b.buffer,
                        &[vk::BufferCopy {
                            src_offset: unit.soff as u64,
                            dst_offset: unit.doff,
                            size: unit.len as u64,
                        }],
                    );
                }
            }
            self.vk.end_cmd(s.cmd);
            self.vk.submit_async(self.vk.transfer.handle, s.cmd, s.fence);
            s.in_flight = true;
            t_submit += t.elapsed().as_secs_f64() * 1000.0;
        }
        for s in &mut u.slots {
            if s.in_flight {
                let t = std::time::Instant::now();
                self.vk.wait_fence(s.fence);
                t_wait += t.elapsed().as_secs_f64() * 1000.0;
                s.in_flight = false;
            }
        }
        if u.trace {
            let all = t_all.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[femto_gpu] upload: bytes={:.2}MB n_chunks={} copy={:.2} submit={:.2} wait={:.2} total={:.2} ms",
                total as f64 / 1e6,
                n_chunks,
                t_copy,
                t_submit,
                t_wait,
                all
            );
        }
        Ok(())
    }

    /// Read exactly `buf.len()` bytes at absolute file offset `off` into `buf`
    /// (pread; does not touch the file cursor, so it is safe from worker threads).
    fn pread_exact(file: &std::fs::File, mut buf: &mut [u8], mut off: u64) -> Result<(), String> {
        while !buf.is_empty() {
            #[cfg(windows)]
            let n = {
                use std::os::windows::fs::FileExt;
                file.seek_read(buf, off)
            };
            #[cfg(not(windows))]
            let n = {
                use std::os::unix::fs::FileExt;
                file.read_at(buf, off)
            };
            let n = n.map_err(|e| format!("upload pread at {off}: {e}"))?;
            if n == 0 {
                return Err(format!("upload pread: unexpected EOF at {off}"));
            }
            buf = &mut buf[n..];
            off += n as u64;
        }
        Ok(())
    }

    /// Round 136: like `upload_regions`, but the source bytes are read straight
    /// from the GGUF file (page cache -> persistently-mapped staging) with
    /// `pread`, instead of copying from the process mmap. Avoids the per-page
    /// mmap faults and the extra user-space copy; measured ~2-4x faster per
    /// missed expert slice. `regions` = (dst buffer, dst byte offset, file
    /// byte offset, length).
    pub fn upload_file_regions(
        &self,
        file: &std::fs::File,
        regions: &[(&Buffer, u64, u64, usize)],
    ) -> Result<(), String> {
        let mut total = 0u64;
        for (b, off, _, len) in regions {
            if *off + *len as u64 > b.size {
                return Err(format!(
                    "upload_file_regions: {} + {} > buffer {} bytes",
                    off, len, b.size
                ));
            }
            total += *len as u64;
        }
        if total == 0 {
            return Ok(());
        }
        let t_all = std::time::Instant::now();
        let env_u64 = |name: &str, default: u64| -> u64 {
            std::env::var(name)
                .ok()
                .and_then(|v| v.trim().parse::<u64>().ok())
                .unwrap_or(default)
        };
        let pipe = !matches!(
            std::env::var("INF_FEMTO_GPU_UPLOAD_PIPE")
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
                .as_str(),
            "0" | "off" | "false" | "no"
        );
        let target = env_u64("INF_FEMTO_GPU_UPLOAD_CHUNK_KB", 4096).max(256) * 1024;
        let split_min = env_u64("INF_FEMTO_GPU_UPLOAD_SPLIT_MIN_KB", 3072) * 1024;
        let copy_threads = env_u64("INF_FEMTO_GPU_UPLOAD_THREADS", 4).clamp(1, 8) as usize;
        let n_chunks = if pipe && total > split_min {
            ((total + target - 1) / target).clamp(2, 6) as usize
        } else {
            1
        };
        let chunk_bytes = (total + n_chunks as u64 - 1) / n_chunks as u64;
        let min_cap = (chunk_bytes as usize).max(16 << 20);
        let mut guard = self.upload.borrow_mut();
        let need_new = match guard.as_ref() {
            Some(u) => u.cap < min_cap,
            None => true,
        };
        if need_new {
            let trace = femto_env_flag("INF_FEMTO_GPU_UPLOAD_TRACE");
            if let Some(old) = guard.take() {
                let UploadScratch { slots, pool, .. } = old;
                unsafe {
                    let _ = self.vk.device.device_wait_idle();
                    for s in &slots {
                        self.vk.unmap(&s.staging);
                        self.vk.device.destroy_fence(s.fence, None);
                    }
                    self.vk.device.destroy_command_pool(pool, None);
                }
                for s in slots {
                    self.vk.destroy_buffer(s.staging);
                }
            }
            let pool = self.vk.create_command_pool(self.vk.transfer.family);
            let cmds = self.vk.allocate_command_buffers(pool, UPLOAD_SLOTS as u32);
            let mut slots = Vec::with_capacity(UPLOAD_SLOTS);
            for (i, cmd) in cmds.into_iter().enumerate() {
                let staging = self.vk.create_buffer(
                    min_cap as u64,
                    vk::BufferUsageFlags::TRANSFER_SRC,
                    vk::MemoryPropertyFlags::HOST_VISIBLE
                        | vk::MemoryPropertyFlags::HOST_COHERENT
                        | vk::MemoryPropertyFlags::HOST_CACHED,
                )?;
                let map = unsafe { self.vk.map_raw(&staging) as usize };
                let fence = self.vk.create_fence();
                let _ = i;
                slots.push(UploadSlot {
                    staging,
                    map,
                    cmd,
                    fence,
                    in_flight: false,
                });
            }
            *guard = Some(UploadScratch {
                slots: slots.try_into().map_err(|_| "upload slots".to_string())?,
                cap: min_cap,
                pool,
                trace,
            });
        }
        let u = guard.as_mut().unwrap();
        struct Unit {
            r: usize,
            foff: u64,
            doff: u64,
            soff: usize,
            len: usize,
        }
        let mut chunks: Vec<Vec<Unit>> = (0..n_chunks).map(|_| Vec::new()).collect();
        {
            let mut pos = 0u64;
            for (ri, (_, dst_off, foff, len)) in regions.iter().enumerate() {
                let mut so = 0usize;
                while so < *len {
                    let ci = (pos / chunk_bytes) as usize;
                    let in_chunk = (pos % chunk_bytes) as usize;
                    let room = (chunk_bytes as usize) - in_chunk;
                    let take = (*len - so).min(room);
                    chunks[ci].push(Unit {
                        r: ri,
                        foff: *foff + so as u64,
                        doff: *dst_off + so as u64,
                        soff: in_chunk,
                        len: take,
                    });
                    so += take;
                    pos += take as u64;
                }
            }
        }
        let mut t_copy = 0f64;
        let mut t_submit = 0f64;
        let mut t_wait = 0f64;
        for (ci, units) in chunks.iter().enumerate() {
            if units.is_empty() {
                continue;
            }
            let slot = ci % UPLOAD_SLOTS;
            let s = &mut u.slots[slot];
            if s.in_flight {
                let t = std::time::Instant::now();
                self.vk.wait_fence(s.fence);
                t_wait += t.elapsed().as_secs_f64() * 1000.0;
                s.in_flight = false;
            }
            let t = std::time::Instant::now();
            // Split the chunk's bytes into <= copy_threads balanced read tasks.
            let chunk_total: usize = units.iter().map(|u| u.len).sum();
            let nt = if chunk_total >= 256 * 1024 {
                copy_threads
            } else {
                1
            };
            let mut tasks: Vec<Vec<(u64, usize, usize)>> = (0..nt).map(|_| Vec::new()).collect();
            if nt > 1 {
                let target_b = (chunk_total + nt - 1) / nt;
                let mut ti = 0usize;
                let mut room = target_b;
                for unit in units {
                    let src0 = if unit.r < regions.len() { unit.r } else { 0 };
                    let _ = src0;
                    let mut foff = unit.foff;
                    let mut soff = unit.soff;
                    let mut rem = unit.len;
                    while rem > 0 {
                        if room == 0 {
                            if ti + 1 < nt {
                                ti += 1;
                            }
                            room = target_b;
                        }
                        let take = rem.min(room);
                        tasks[ti].push((foff, s.map + soff, take));
                        foff += take as u64;
                        soff += take;
                        rem -= take;
                        room -= take;
                    }
                }
            } else {
                for unit in units {
                    tasks[0].push((unit.foff, s.map + unit.soff, unit.len));
                }
            }
            let mut rerr: Vec<Result<(), String>> = Vec::new();
            std::thread::scope(|sc| {
                let handles: Vec<_> = tasks
                    .iter()
                    .filter(|t| !t.is_empty())
                    .map(|t| {
                        sc.spawn(move || -> Result<(), String> {
                            for &(foff, dst, len) in t {
                                let buf = unsafe {
                                    std::slice::from_raw_parts_mut(dst as *mut u8, len)
                                };
                                Self::pread_exact(file, buf, foff)?;
                            }
                            Ok(())
                        })
                    })
                    .collect();
                for h in handles {
                    rerr.push(h.join().unwrap_or_else(|_| Err("upload read thread panicked".into())));
                }
            });
            rerr.into_iter().collect::<Result<(), String>>()?;
            t_copy += t.elapsed().as_secs_f64() * 1000.0;
            let t = std::time::Instant::now();
            self.vk.reset_cmd(s.cmd);
            self.vk.begin_cmd(s.cmd);
            for unit in units {
                let (b, _, _, _) = regions[unit.r];
                unsafe {
                    self.vk.device.cmd_copy_buffer(
                        s.cmd,
                        s.staging.buffer,
                        b.buffer,
                        &[vk::BufferCopy {
                            src_offset: unit.soff as u64,
                            dst_offset: unit.doff,
                            size: unit.len as u64,
                        }],
                    );
                }
            }
            self.vk.end_cmd(s.cmd);
            self.vk.submit_async(self.vk.transfer.handle, s.cmd, s.fence);
            s.in_flight = true;
            t_submit += t.elapsed().as_secs_f64() * 1000.0;
        }
        for s in &mut u.slots {
            if s.in_flight {
                let t = std::time::Instant::now();
                self.vk.wait_fence(s.fence);
                t_wait += t.elapsed().as_secs_f64() * 1000.0;
                s.in_flight = false;
            }
        }
        if u.trace {
            let all = t_all.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[femto_gpu] upload: bytes={:.2}MB n_chunks={} copy={:.2} submit={:.2} wait={:.2} total={:.2} ms",
                total as f64 / 1e6,
                n_chunks,
                t_copy,
                t_submit,
                t_wait,
                all
            );
        }
        Ok(())
    }

    /// femto clip/normalize: one WG per head (`n_heads` WGs).
    #[allow(clippy::too_many_arguments)]
    pub fn rec_clip(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_heads: u32,
        dim: u32,
        mode: u32,
        t: f32,
        tau: f32,
        eps: f32,
        s_off: u32,
    ) {
        self.rec(
            &self.clip,
            cmd,
            set,
            &[dim, mode, t.to_bits(), tau.to_bits(), eps.to_bits(), s_off],
            [n_heads.max(1), 1, 1],
        );
    }

    /// femto shortconv for one channel range (`channels` channels).
    #[allow(clippy::too_many_arguments)]
    pub fn rec_shortconv(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        channels: u32,
        state_off: u32,
        head_dim: u32,
        use_dyn: bool,
        inv: f32,
        w_off: u32,
    ) {
        self.rec(
            &self.shortconv,
            cmd,
            set,
            &[
                channels,
                state_off,
                head_dim,
                use_dyn as u32,
                inv.to_bits(),
                w_off,
            ],
            [Self::cdiv(channels, 256), 1, 1],
        );
    }

    /// femto depth mix: `nq` queries, output into `O`.
    #[allow(clippy::too_many_arguments)]
    pub fn rec_mix(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_blocks: u32,
        hidden: u32,
        eps: f32,
        inv_sqrt: f32,
        q_off: u32,
        nq: u32,
    ) {
        self.rec(
            &self.mix,
            cmd,
            set,
            &[n_blocks, hidden, eps.to_bits(), inv_sqrt.to_bits(), q_off],
            [nq.max(1), 1, 1],
        );
    }

    /// femto GQA attention for one query token (one WG per query head).
    #[allow(clippy::too_many_arguments)]
    pub fn rec_attn(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_heads: u32,
        group: u32,
        n_rel: u32,
        extent: u32,
        first_key: u32,
        n_keys: u32,
        kv_dim: u32,
        scale: f32,
        k_off: u32,
        v_off: u32,
        rel_off: u32,
    ) {
        self.rec(
            &self.attn,
            cmd,
            set,
            &[
                n_heads,
                group,
                n_rel,
                extent,
                first_key,
                n_keys,
                kv_dim,
                scale.to_bits(),
                k_off,
                v_off,
                rel_off,
            ],
            [n_heads.max(1), 1, 1],
        );
    }

    /// femto SiTU activation over one expert's fused gate/up output.
    pub fn rec_situ(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n: u32,
        beta: f32,
        lb: f32,
    ) {
        self.rec(
            &self.situ,
            cmd,
            set,
            &[n, beta.to_bits(), lb.to_bits()],
            [Self::cdiv(n, 256), 1, 1],
        );
    }

    /// femto `O = alpha*X` (`init`) or `O += alpha*X`; offsets in elements.
    pub fn rec_axpy(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n: u32,
        alpha: f32,
        init: bool,
        x_off: u32,
        o_off: u32,
    ) {
        self.rec(
            &self.axpy,
            cmd,
            set,
            &[n, alpha.to_bits(), init as u32, x_off, o_off],
            [Self::cdiv(n, 256), 1, 1],
        );
    }

    /// femto attention output gate `O = A * sigmoid(G)`.
    pub fn rec_gate(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32) {
        self.rec(&self.gate, cmd, set, &[n], [Self::cdiv(n, 256), 1, 1]);
    }

    /// femto final logit softcap in place.
    pub fn rec_softcap(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n: u32,
        cap: f32,
    ) {
        self.rec(
            &self.softcap,
            cmd,
            set,
            &[n, cap.to_bits()],
            [Self::cdiv(n, 256), 1, 1],
        );
    }

    /// femto loop control gate application (in place on CUR; GAIN/FORGET are
    /// the GEMV output buffers, MSG is read at `m_off + i`).
    pub fn rec_ctrl_apply(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n: u32,
        m_off: u32,
    ) {
        self.rec(
            &self.ctrl_apply,
            cmd,
            set,
            &[n, m_off],
            [Self::cdiv(n, 256), 1, 1],
        );
    }

    /// femto sigmoid router top-k (one 128-thread WG; meta = 16 words).
    pub fn rec_router(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_experts: u32,
        k_used: u32,
        route_scale: f32,
        b_off: u32,
    ) {
        self.rec(
            &self.router,
            cmd,
            set,
            &[n_experts, k_used, route_scale.to_bits(), b_off],
            [1, 1, 1],
        );
    }

    /// Zero `n` f32 values (64-thread blocks).
    pub fn rec_zero(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32) {
        self.rec(&self.zero, cmd, set, &[n], [Self::cdiv(n, 64), 1, 1]);
    }

    /// In-place residual add `X += Y` (64-thread blocks).
    pub fn rec_add(&self, cmd: vk::CommandBuffer, set: vk::DescriptorSet, n: u32) {
        self.rec(&self.add, cmd, set, &[n], [Self::cdiv(n, 64), 1, 1]);
    }

    /// Q3_K GEMV: `O[row] = dot(dequant(W_row), X)`; 2-D grid for wide rows.
    pub fn rec_q3k_gemv(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w_byte_off: u32,
        in_dim: u32,
        out_dim: u32,
    ) {
        let gx = out_dim.min(65535).max(1);
        let gy = Self::cdiv(out_dim.max(1), gx);
        self.rec(
            &self.q3k_gemv,
            cmd,
            set,
            &[w_byte_off, in_dim, out_dim],
            [gx, gy, 1],
        );
    }

    /// Q3_K single-row dequant: one 256-thread WG (grid [1,1,1]).
    pub fn rec_q3k_row(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w_byte_off: u32,
        n_blocks: u32,
    ) {
        self.rec(&self.q3k_row, cmd, set, &[w_byte_off, n_blocks], [1, 1, 1]);
    }

    /// Weighted/unweighted RMSNorm over `count` vectors of length `n`; the
    /// weight vector is `W[w_off + idx % w_len]` (pass an all-ones vector with
    /// `w_len == n` for the unweighted variant).
    #[allow(clippy::too_many_arguments)]
    pub fn rec_rmsnorm(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n: u32,
        count: u32,
        w_len: u32,
        x_off: u32,
        w_off: u32,
        out_off: u32,
        eps: f32,
    ) {
        self.rec(
            &self.rmsnorm,
            cmd,
            set,
            &[n, count, w_len, x_off, w_off, out_off, eps.to_bits()],
            [count.max(1), 1, 1],
        );
    }

    /// F32 GEMV `O[row] = dot(W[w_off + row*in_dim ..], X[row])` (W offset in
    /// elements).
    pub fn rec_gemv_f32(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w_off: u32,
        in_dim: u32,
        out_dim: u32,
    ) {
        self.rec(
            &self.gemv_f32,
            cmd,
            set,
            &[w_off, in_dim, out_dim],
            [out_dim.max(1), 1, 1],
        );
    }

    /// BF16 GEMV: W offset in bytes.
    pub fn rec_gemv_bf16(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w_byte_off: u32,
        in_dim: u32,
        out_dim: u32,
    ) {
        self.rec(
            &self.gemv_bf16,
            cmd,
            set,
            &[w_byte_off, in_dim, out_dim],
            [out_dim.max(1), 1, 1],
        );
    }

    /// Round 136: `n_exp` PTQ1_0 GEMVs in one dispatch (grid [out_dim, n_exp]).
    /// `bases` = word offset of row 0 per expert; X expert stride in vec4;
    /// O expert stride in f32.
    #[allow(clippy::too_many_arguments)]
    pub fn rec_ptq8(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        bases: &[u32; 8],
        in_dim: u32,
        out_dim: u32,
        n_exp: u32,
        x_stride_v4: u32,
        o_stride: u32,
    ) {
        let mut words = Vec::with_capacity(13);
        words.extend_from_slice(bases);
        words.extend_from_slice(&[in_dim, out_dim, n_exp, x_stride_v4, o_stride]);
        self.rec(
            &self.gemv8,
            cmd,
            set,
            &words,
            [out_dim.max(1), n_exp.max(1), 1],
        );
    }

    /// Round 136: batched SiTU for `n_exp` experts (grid [cdiv(n_ff,256), n_exp]).
    pub fn rec_situ8(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        n_ff: u32,
        n_exp: u32,
        beta: f32,
        lb: f32,
    ) {
        self.rec(
            &self.situ8,
            cmd,
            set,
            &[n_ff, n_exp, beta.to_bits(), lb.to_bits()],
            [Self::cdiv(n_ff, 256), n_exp.max(1), 1],
        );
    }

    /// Round 136: weighted sum of `n_exp` expert outputs: o = sum w[t]*y[t*stride].
    #[allow(clippy::too_many_arguments)]
    pub fn rec_sum8(
        &self,
        cmd: vk::CommandBuffer,
        set: vk::DescriptorSet,
        w: &[f32; 8],
        n: u32,
        y_stride: u32,
        n_exp: u32,
    ) {
        let mut words = Vec::with_capacity(11);
        for v in w {
            words.push(v.to_bits());
        }
        words.extend_from_slice(&[n, y_stride, n_exp]);
        self.rec(
            &self.sum8,
            cmd,
            set,
            &words,
            [Self::cdiv(n, 256), 1, 1],
        );
    }
}

// ===========================================================================
// Round-130: full GPU forward prototype (`FemtoGpuForward::step`)
// ===========================================================================
// Host-orchestrated token-by-token forward for `inkling2_loop` (femto-mini):
// embedding (Q3_K row dequant + inverse FWHT + norm) -> prelude -> loop core
// (attention block + loop control MLPs + shortconv, 3 passes) -> postlude ->
// router/MoE experts (PTQ1_0 GEMV + SiTU + FWHT32 fold) -> depth mix ->
// output norm + Q3_K head + softcap. Every op runs on the GPU (no CPU math
// except the 16-word router readback and the per-expert slice upload); state
// (per-slot K/V history + 3-tap shortconv taps) lives in device buffers.
//
// Weights: all Q3_K (674.8 MB) / F32 (147.5 MB) / BF16 (3.8 MB) dense tensors
// are uploaded once into three shared buffers at open (offset-addressed, so
// one descriptor set per buffer combination suffices); the 5.35 GB PTQ1_0
// expert pool is streamed per layer visit: 8 routed experts x (gate_up 1.16 MB
// + down 0.58 MB) = 13.9 MB uploaded from the mmap into two scratch buffers,
// one transfer submission per visit. No expert cache yet.
//
// Limits (prototype): `ctx` (K/V buffer capacity) is fixed at open, so VRAM
// grows as 48*ctx*1024*4*2 bytes (e.g. 25 MB at ctx=64, 200 MB at ctx=512);
// full-attention layers require `pos + 1 <= 4096` (shared-memory weight tile);
// the object is `&self` per step and not thread-safe (single command buffer).
//
// Run the validation/bench:
//   cargo test --release -p inferdna2-engine femto_gpu::tests::gpu_femto_forward \
//       -- --ignored --nocapture

/// Max residual-bank blocks (`mix` state count): femto uses at most 4.
const FEMTO_MAX_BLOCKS: usize = 8;
/// Round 136: the expert pool is split at 2048 slices (~3.56 GiB) into two
/// storage buffers so each stays below Vulkan's 2^32-1 maxStorageBufferRange;
/// slice slots `0..2048` live in pool 0, the rest in pool 1.
const EXPERT_POOL_SPLIT: usize = 2048;
/// Full-attention shared weight tile limit in `femto_attn.comp`.
const FEMTO_MAX_KEYS: u32 = 4096;

#[derive(Clone, Copy, Default)]
struct FemtoLayerW {
    // Q3_K byte offsets in the shared q3k buffer
    q: u32,
    k: u32,
    v: u32,
    rel: u32,
    gate: u32,
    out: u32,
    // F32 element offsets in the shared f32 buffer
    attn_res_q: u32,
    ffn_res_q: u32,
    attn_norm: u32,
    q_inp_norm: u32,
    k_inp_norm: u32,
    v_inp_norm: u32,
    q_clip: u32,
    rel_clip: u32,
    rel_bias: u32,
    k_conv: u32,
    v_conv: u32,
    attn_post_conv: u32,
    ffn_post_conv: u32,
    ffn_norm: u32,
    exp_probs_b: u32,
    router: u32,
    loop_msg_q: u32,
    ctrl_down: [u32; 4],
    ctrl_gain: [u32; 4],
    ctrl_forget: [u32; 4],
    // BF16 byte offsets in the shared bf16 buffer
    sink: u32,
    k_conv_proj: u32,
    v_conv_proj: u32,
    // Round 136: absolute GGUF file offsets of the two PTQ1_0 expert tensors
    // (expert e slice at file_off + e * per-expert bytes) for the direct
    // file-read upload path.
    gu_file_off: u64,
    dn_file_off: u64,
}

#[derive(Clone, Copy, Default)]
struct FemtoWeightOff {
    token_embd: u32,
    output: u32,
    tok_norm: u32,
    out_norm: u32,
    out_q: u32,
}

struct FemtoArena {
    cur: Buffer,
    inp_sa: Buffer,
    sh: [Buffer; 3],
    mix_out: Buffer,
    in_norm: [Buffer; 3],
    fold: [Buffer; 3],
    qbuf: Buffer,
    kpre: Buffer,
    vpre: Buffer,
    kconv: Buffer,
    vconv: Buffer,
    rbuf: Buffer,
    kdyn: Buffer,
    vdyn: Buffer,
    sinks: Buffer,
    attn: Buffer,
    gate_w: Buffer,
    gated: Buffer,
    fold_gated: Buffer,
    aproj: Buffer,
    aconv: Buffer,
    blocks: Buffer,
    prelude_blocks: Buffer,
    prelude_out: Buffer,
    bank: Buffer,
    bank_out: Buffer,
    msg: Buffer,
    ffn_inp: Buffer,
    ffn_cur: Buffer,
    ffn_normed: Buffer,
    fold_moe: Buffer,
    rlogits: Buffer,
    meta: Buffer,
    gu_out: Buffer,
    h: Buffer,
    h_fold: Buffer,
    y_out: Buffer,
    acc: Buffer,
    ffn_post: Buffer,
    ctrl_z: Buffer,
    ctrl_d: Buffer,
    ctrl_g: Buffer,
    ctrl_f: Buffer,
    out_normed: Buffer,
    fold_out: Buffer,
    logits: Buffer,
    z_row: Buffer,
    z_inv: Buffer,
    ones: Buffer,
    conv: Buffer,
    kbig: Buffer,
    vbig: Buffer,
    signs1152: Buffer,
    signs2304: Buffer,
    signs3072: Buffer,
}

struct FemtoSets {
    q_q: vk::DescriptorSet,
    q_k: vk::DescriptorSet,
    q_v: vk::DescriptorSet,
    q_r: vk::DescriptorSet,
    q_gate: vk::DescriptorSet,
    q_out: vk::DescriptorSet,
    q_head: vk::DescriptorSet,
    q3k_row: vk::DescriptorSet,
    g_router: vk::DescriptorSet,
    g_down: vk::DescriptorSet,
    g_gain: vk::DescriptorSet,
    g_forget: vk::DescriptorSet,
    g_sink: vk::DescriptorSet,
    g_kdyn: vk::DescriptorSet,
    g_vdyn: vk::DescriptorSet,
    rms_emb: vk::DescriptorSet,
    rms_in0: vk::DescriptorSet,
    rms_in1: vk::DescriptorSet,
    rms_in2: vk::DescriptorSet,
    rms_ffn: vk::DescriptorSet,
    rms_out: vk::DescriptorSet,
    rms_c0: vk::DescriptorSet,
    rms_c1: vk::DescriptorSet,
    rms_c2: vk::DescriptorSet,
    rms_c3: vk::DescriptorSet,
    rms_cm: vk::DescriptorSet,
    fwht32_h: vk::DescriptorSet,
    fold0: vk::DescriptorSet,
    fold1: vk::DescriptorSet,
    fold2: vk::DescriptorSet,
    fold_g: vk::DescriptorSet,
    fold_moe: vk::DescriptorSet,
    fold_out: vk::DescriptorSet,
    embed_inv: vk::DescriptorSet,
    clip_q: vk::DescriptorSet,
    clip_k: vk::DescriptorSet,
    clip_v: vk::DescriptorSet,
    clip_r: vk::DescriptorSet,
    conv_k: vk::DescriptorSet,
    conv_v: vk::DescriptorSet,
    conv_a: vk::DescriptorSet,
    conv_f: vk::DescriptorSet,
    mix_cur: vk::DescriptorSet,
    mix_bank: vk::DescriptorSet,
    mix_msg: vk::DescriptorSet,
    attn: vk::DescriptorSet,
    gate: vk::DescriptorSet,
    cp_attn_cur: vk::DescriptorSet,
    cp_inp_cur: vk::DescriptorSet,
    cp_inp_blocks: vk::DescriptorSet,
    cp_cur_prelude_out: vk::DescriptorSet,
    cp_blocks_prelude_blocks: vk::DescriptorSet,
    cp_blocks_bank: vk::DescriptorSet,
    cp_cur_bank_out: vk::DescriptorSet,
    cp_prelude_out_cur: vk::DescriptorSet,
    cp_prelude_blocks_blocks: vk::DescriptorSet,
    cp_cur_ffn_inp: vk::DescriptorSet,
    cp_ffn_inp_cur: vk::DescriptorSet,
    axpy_y_acc: vk::DescriptorSet,
    cp_cur_inp_sa: vk::DescriptorSet,
    cp_mixout_sh0: vk::DescriptorSet,
    cp_mixout_sh1: vk::DescriptorSet,
    cp_mixout_sh2: vk::DescriptorSet,
    cp_mixout_ffn_cur: vk::DescriptorSet,
    cp_cur_sh0: vk::DescriptorSet,
    cp_cur_sh1: vk::DescriptorSet,
    cp_cur_sh2: vk::DescriptorSet,
    cp_kconv_kbig: vk::DescriptorSet,
    cp_vconv_vbig: vk::DescriptorSet,
    add_inp: vk::DescriptorSet,
    add_attn: vk::DescriptorSet,
    add_ffn: vk::DescriptorSet,
    zero_acc: vk::DescriptorSet,
    ctrl0: vk::DescriptorSet,
    ctrl1: vk::DescriptorSet,
    ctrl2: vk::DescriptorSet,
    ctrl3: vk::DescriptorSet,
    router: vk::DescriptorSet,
    situ8: vk::DescriptorSet,
    softcap: vk::DescriptorSet,
    ptq_gu8: vk::DescriptorSet,
    ptq_down8: vk::DescriptorSet,
    sum8: vk::DescriptorSet,
}

// ------------------------------------------------------------------ round 131: expert-slice cache

/// One cached expert slice key: physical layer + expert id (the loop core
/// revisits layers 6..17 three times, so the same `(phys, expert)` slice is
/// requested again in later passes and in later tokens).
type ExpertKey = (u32, u32);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct CacheStats {
    /// Expert slices served from VRAM (8 per layer visit).
    hits: u64,
    /// Expert slices that had to be uploaded from the mmap (8 per cold visit).
    misses: u64,
    evictions: u64,
    upload_slices: u64,
    upload_bytes: u64,
    visits: u64,
}

/// Plan for one layer visit (8 routed experts): the cache slot for each
/// requested key plus the misses that must be uploaded into their slots.
struct CachePlan {
    slots: Vec<usize>,
    misses: Vec<(usize, ExpertKey)>,
    hits: usize,
}

/// Pure-CPU LRU policy for the VRAM expert-slice pool (unit-testable without a
/// GPU). One slot holds one expert's `gate_up` + `down` PTQ1_0 slices.
struct ExpertCache {
    slots: usize,
    /// Slots `0..pin_slots` hold preloaded loop-layer slices with a static
    /// mapping (`slot = (phys - loop_start) * n_experts + expert`); they are
    /// never evicted and are not touched by LRU. Round 136 preload.
    pin_slots: usize,
    keys: Vec<Option<ExpertKey>>,
    last: Vec<u64>,
    map: HashMap<ExpertKey, usize>,
    stamp: u64,
    stats: CacheStats,
}

impl ExpertCache {
    fn new(slots: usize) -> Self {
        Self {
            slots: slots.max(1),
            pin_slots: 0,
            keys: vec![None; slots.max(1)],
            last: vec![0; slots.max(1)],
            map: HashMap::new(),
            stamp: 0,
            stats: CacheStats::default(),
        }
    }

    /// Register `n_layers * n_exp` preloaded keys (physical layers
    /// `phys_start..phys_start+n_layers`, all experts) in slots
    /// `0..n_layers*n_exp` with the static mapping
    /// `slot = (phys - phys_start) * n_exp + e`. Must be called before any
    /// plan(); pinned slots are never evicted nor LRU-touched.
    fn pin_static(&mut self, phys_start: usize, n_layers: usize, n_exp: usize) {
        let n = (n_layers * n_exp).min(self.slots);
        for li in 0..n_layers {
            for e in 0..n_exp {
                let slot = li * n_exp + e;
                if slot < self.slots {
                    let key = ((phys_start + li) as u32, e as u32);
                    self.keys[slot] = Some(key);
                    self.map.insert(key, slot);
                }
            }
        }
        self.pin_slots = n;
    }

    /// Plan one visit for `keys` (usually 8 routed experts). Hits are touched
    /// (most-recently-used); misses reuse an empty slot, else evict the LRU
    /// slot that is not already claimed by this visit. `keys.len()` must not
    /// exceed `slots` (the pool is always at least one visit's size).
    fn plan(&mut self, keys: &[ExpertKey]) -> CachePlan {
        self.stats.visits += 1;
        let n = keys.len();
        let mut chosen = vec![usize::MAX; n];
        let mut used = vec![false; self.slots];
        let mut miss_idx: Vec<usize> = Vec::new();
        let mut dup_of = vec![usize::MAX; n];
        for (i, &k) in keys.iter().enumerate() {
            if let Some(&s) = self.map.get(&k) {
                self.stats.hits += 1;
                if s >= self.pin_slots {
                    self.stamp += 1;
                    self.last[s] = self.stamp;
                }
                chosen[i] = s;
                used[s] = true;
            } else if let Some(j) = keys[..i].iter().position(|&kk| kk == k) {
                // Duplicate key in the same visit: reuse its slot once the
                // first occurrence has a slot (it may itself be a miss).
                dup_of[i] = j;
            } else {
                miss_idx.push(i);
            }
        }
        let hits = n - miss_idx.len();
        let mut misses = Vec::with_capacity(miss_idx.len());
        for i in miss_idx {
            let k = keys[i];
            let mut victim =
                (self.pin_slots..self.slots).find(|&s| self.keys[s].is_none() && !used[s]);
            if victim.is_none() {
                let mut best = usize::MAX;
                let mut best_t = u64::MAX;
                for s in self.pin_slots..self.slots {
                    if !used[s] && self.last[s] < best_t {
                        best_t = self.last[s];
                        best = s;
                    }
                }
                victim = if best == usize::MAX { None } else { Some(best) };
            }
            let s = victim.expect("expert cache plan: capacity smaller than one visit");
            if let Some(old) = self.keys[s].take() {
                self.map.remove(&old);
                self.stats.evictions += 1;
            }
            self.keys[s] = Some(k);
            self.map.insert(k, s);
            self.stamp += 1;
            self.last[s] = self.stamp;
            chosen[i] = s;
            used[s] = true;
            self.stats.misses += 1;
            misses.push((s, k));
        }
        for i in 0..n {
            if dup_of[i] != usize::MAX {
                let s = chosen[dup_of[i]];
                if s >= self.pin_slots {
                    self.stamp += 1;
                    self.last[s] = self.stamp;
                }
                chosen[i] = s;
                self.stats.hits += 1;
            }
        }
        CachePlan {
            slots: chosen,
            misses,
            hits,
        }
    }

    fn note_upload(&mut self, slices: usize, bytes: u64) {
        self.stats.upload_slices += slices as u64;
        self.stats.upload_bytes += bytes;
    }

    fn stats(&self) -> CacheStats {
        self.stats
    }
}

/// Parse an env var as a boolean-ish flag (`1/on/true/yes`; empty/`0`/off = false).
fn femto_env_flag(name: &str) -> bool {
    match std::env::var(name) {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "" | "0" | "off" | "false" | "no"
        ),
        Err(_) => false,
    }
}

/// GPU forward prototype for `femto-mini-1.0_26B` (`inkling2_loop`).
pub struct FemtoGpuForward {
    gpu: FemtoGpu,
    g: Gguf,
    cfg: ModelConfig,
    ik: Inkling2Config,
    layers: Vec<FemtoLayerW>,
    w: FemtoWeightOff,
    arena: FemtoArena,
    sets: FemtoSets,
    ctx: usize,
    pos: usize,
    last_logits: Vec<f32>,
    inv_sqrt_hidden: f32,
    emb_row_bytes: u32,
    gu_per: usize,
    dn_per: usize,
    /// Round-131 expert-slice pool: `slots` × `expert_stride` bytes; each slot
    /// holds one expert's `gate_up` slice at +0 and `down` slice at `dn_off`.
    expert_pool: Buffer,
    /// Round 136: second half of the expert pool (slots >= EXPERT_POOL_SPLIT).
    expert_pool2: Buffer,
    /// Round 136: second handle on the GGUF file for the pread upload path.
    src_file: std::fs::File,
    expert_stride: usize,
    expert_dn_off: usize,
    expert_cache: std::cell::RefCell<ExpertCache>,
    cache_trace: bool,
    /// Round-132 pipelining: `layer` leaves the phase-2 command buffer open and
    /// unsubmitted so the next `layer` call appends its phase-1 work to the same
    /// submission (phase2(i) + phase1(i+1) in one submit_wait). `forward`
    /// flushes it before any non-layer section (bank copies, output head).
    pending_phase2: std::cell::Cell<bool>,
    /// Pre-projected image embedding rows `(start_pos, [n][hidden] f32)` to
    /// inject after the entry `token_embd_norm` (text-only, so media bypasses
    /// that norm). Empty when no vision input is installed.
    image_ranges: Vec<(usize, Vec<f32>)>,
}

fn femto_expect(g: &Gguf, name: &str, ty: GgmlType, dims: &[u64]) -> Result<(), String> {
    let t = g
        .tensor(name)
        .ok_or_else(|| format!("femto_gpu: missing tensor {name}"))?;
    if t.ty != ty {
        return Err(format!(
            "femto_gpu: tensor {name} is {}, expected {}",
            t.ty.name(),
            ty.name()
        ));
    }
    if t.dims != dims {
        return Err(format!(
            "femto_gpu: tensor {name} dims {:?}, expected {dims:?}",
            t.dims
        ));
    }
    Ok(())
}

fn femto_mk_f32(gpu: &FemtoGpu, n: usize) -> Result<Buffer, String> {
    crate::alloc_f32(&gpu.vk, n.max(1) as u64, false)
}

/// Host-visible (+ coherent + cached) f32 storage buffer: shaders can write it
/// directly and the host reads it via `read_f32_host` without a staging copy or
/// an extra transfer submission (round-132 router-meta fast path).
fn femto_mk_f32_host(gpu: &FemtoGpu, n: usize) -> Result<Buffer, String> {
    crate::alloc_f32(&gpu.vk, n.max(1) as u64, true)
}

fn femto_mk_bytes(gpu: &FemtoGpu, n: usize) -> Result<Buffer, String> {
    crate::alloc_bytes(&gpu.vk, n.max(4) as u64)
}

impl FemtoGpuForward {
    /// Open `femto-mini-1.0_26B` for the GPU forward prototype. `ctx` is the
    /// K/V history capacity per slot (positions beyond it are rejected).
    pub fn open(g: Gguf, ctx: usize) -> Result<Self, String> {
        let cfg = ModelConfig::from_gguf(&g)?;
        let ik = cfg
            .inkling2
            .clone()
            .ok_or("FemtoGpuForward: not an inkling2 model")?;
        let prism = cfg
            .prism
            .clone()
            .ok_or("FemtoGpuForward: inkling2_loop requires prism.hadamard metadata")?;
        let hidden = cfg.hidden as u64;
        let head_dim = ik.head_dim as u64;
        let n_rel = ik.n_relative as u64;
        let extent = ik.n_relative_extent as u64;
        let nff = ik.ffn as u64;
        let n_exp = ik.n_experts as u64;
        let rank = ik.loop_gate_rank as u64;
        let n_conv = ik.n_shortconv as u64;
        let vocab_padded = ik.vocab_padded as u64;
        let n_phys = ik.n_phys_layers as usize;
        let n_slots = ik.n_slots as usize;
        let nch = ik.n_sconv_channels as usize;
        let mut ctx = ctx.max(1);

        // ---- structural validation of every tensor the prototype reads ----
        femto_expect(&g, "token_embd.weight", GgmlType::Q3_K, &[hidden, vocab_padded])?;
        femto_expect(&g, "token_embd_norm.weight", GgmlType::F32, &[hidden])?;
        femto_expect(&g, "output.weight", GgmlType::Q3_K, &[hidden, vocab_padded])?;
        femto_expect(&g, "output_norm.weight", GgmlType::F32, &[hidden])?;
        femto_expect(&g, "output_res_query.weight", GgmlType::F32, &[hidden])?;
        for i in 0..n_phys {
            let h = ik.n_heads[i] as u64;
            let kvh = ik.n_head_kv[i] as u64;
            let kv = kvh * head_dim;
            let qdim = h * head_dim;
            let swa = ik.is_swa[i];
            let pre = format!("blk.{i}.");
            let t = |n: &str| format!("{pre}{n}");
            for (name, ty, dims) in [
                (t("attn_q.weight"), GgmlType::Q3_K, vec![hidden, qdim]),
                (t("attn_k.weight"), GgmlType::Q3_K, vec![hidden, kv]),
                (t("attn_v.weight"), GgmlType::Q3_K, vec![hidden, kv]),
                (t("attn_output.weight"), GgmlType::Q3_K, vec![qdim, hidden]),
                (t("attn_gate.weight"), GgmlType::Q3_K, vec![hidden, qdim]),
                (t("attn_rel.weight"), GgmlType::Q3_K, vec![hidden, n_rel * h]),
                (t("attn_rel_bias.weight"), GgmlType::F32, vec![n_rel, extent]),
                (t("attn_rel_clip.weight"), GgmlType::F32, vec![n_rel, h]),
                (t("attn_q_clip.weight"), GgmlType::F32, vec![head_dim, h]),
                (t("attn_sink_proj.weight"), GgmlType::BF16, vec![hidden, h]),
                (t("attn_k_conv.weight"), GgmlType::F32, vec![n_conv, kv]),
                (t("attn_v_conv.weight"), GgmlType::F32, vec![n_conv, kv]),
                (t("attn_post_conv.weight"), GgmlType::F32, vec![n_conv, hidden]),
                (t("ffn_post_conv.weight"), GgmlType::F32, vec![n_conv, hidden]),
                (t("ffn_norm.weight"), GgmlType::F32, vec![hidden]),
                (t("ffn_gate_inp.weight"), GgmlType::F32, vec![hidden, n_exp]),
                (
                    t("ffn_gate_up_exps.weight"),
                    GgmlType::PTQ1_0,
                    vec![hidden, 2 * nff, n_exp],
                ),
                (
                    t("ffn_down_exps.weight"),
                    GgmlType::PTQ1_0,
                    vec![nff, hidden, n_exp],
                ),
                (t("ffn_res_query.weight"), GgmlType::F32, vec![hidden]),
                (t("exp_probs_b.bias"), GgmlType::F32, vec![n_exp]),
            ] {
                femto_expect(&g, &name, ty, &dims)?;
            }
            if i > 0 {
                let nq = if swa { 1u64 } else { 3 };
                let dims = if nq == 1 {
                    vec![hidden]
                } else {
                    vec![hidden, nq]
                };
                femto_expect(&g, &t("attn_res_query.weight"), GgmlType::F32, &dims)?;
            }
            if swa {
                femto_expect(&g, &t("attn_norm.weight"), GgmlType::F32, &[hidden])?;
            } else {
                for name in ["attn_q_inp_norm.weight", "attn_k_inp_norm.weight", "attn_v_inp_norm.weight"] {
                    femto_expect(&g, &t(name), GgmlType::F32, &[hidden])?;
                }
                for name in ["attn_k_conv_proj.weight", "attn_v_conv_proj.weight"] {
                    femto_expect(&g, &t(name), GgmlType::BF16, &[hidden, n_conv * kvh])?;
                }
            }
            if (i as u32) >= ik.loop_start && (i as u32) < ik.loop_end {
                femto_expect(&g, &t("loop_msg_query.weight"), GgmlType::F32, &[hidden, 4])?;
                for c in ["q", "k", "v", "ffn"] {
                    femto_expect(
                        &g,
                        &t(&format!("loop_{c}_ctrl_down.weight")),
                        GgmlType::F32,
                        &[2 * hidden, rank],
                    )?;
                    femto_expect(
                        &g,
                        &t(&format!("loop_{c}_ctrl_gain.weight")),
                        GgmlType::F32,
                        &[rank, hidden],
                    )?;
                    femto_expect(
                        &g,
                        &t(&format!("loop_{c}_ctrl_forget.weight")),
                        GgmlType::F32,
                        &[rank, hidden],
                    )?;
                }
            }
        }

        let gpu = FemtoGpu::new()?;
        let src_file = std::fs::File::open(&g.path)
            .map_err(|e| format!("femto_gpu: reopen {} for upload: {e}", g.path.display()))?;
        eprintln!(
            "[femto_gpu] forward device: {} (ctx cap {ctx} per slot)",
            gpu.device_name()
        );

        // ---- dense weights: 3 shared buffers, offset-addressed ----
        let mut q3k_off: HashMap<String, u32> = HashMap::new();
        let mut f32_off: HashMap<String, u32> = HashMap::new();
        let mut bf16_off: HashMap<String, u32> = HashMap::new();
        let mut q3k_bytes = 0u32;
        let mut f32_elems = 0u32;
        let mut bf16_bytes = 0u32;
        for t in &g.tensors {
            let n = g.tensor_bytes(&t.name).map(|d| d.len()).unwrap_or(0) as u32;
            match t.ty {
                GgmlType::Q3_K => {
                    q3k_off.insert(t.name.clone(), q3k_bytes);
                    q3k_bytes += n;
                }
                GgmlType::F32 => {
                    f32_off.insert(t.name.clone(), f32_elems);
                    f32_elems += n / 4;
                }
                GgmlType::BF16 => {
                    bf16_off.insert(t.name.clone(), bf16_bytes);
                    bf16_bytes += n;
                }
                _ => {}
            }
        }
        let q3 = |name: &str| -> Result<u32, String> {
            q3k_off
                .get(name)
                .copied()
                .ok_or_else(|| format!("femto_gpu: missing Q3_K tensor {name}"))
        };
        let f32o = |name: &str| -> Result<u32, String> {
            f32_off
                .get(name)
                .copied()
                .ok_or_else(|| format!("femto_gpu: missing F32 tensor {name}"))
        };
        let bf = |name: &str| -> Result<u32, String> {
            bf16_off
                .get(name)
                .copied()
                .ok_or_else(|| format!("femto_gpu: missing BF16 tensor {name}"))
        };
        let w = FemtoWeightOff {
            token_embd: q3("token_embd.weight")?,
            output: q3("output.weight")?,
            tok_norm: f32o("token_embd_norm.weight")?,
            out_norm: f32o("output_norm.weight")?,
            out_q: f32o("output_res_query.weight")?,
        };
        let mut layers: Vec<FemtoLayerW> = Vec::with_capacity(n_phys);
        for i in 0..n_phys {
            let pre = format!("blk.{i}.");
            let t = |n: &str| format!("{pre}{n}");
            let mut lw = FemtoLayerW::default();
            lw.q = q3(&t("attn_q.weight"))?;
            lw.k = q3(&t("attn_k.weight"))?;
            lw.v = q3(&t("attn_v.weight"))?;
            lw.rel = q3(&t("attn_rel.weight"))?;
            lw.gate = q3(&t("attn_gate.weight"))?;
            lw.out = q3(&t("attn_output.weight"))?;
            lw.attn_res_q = f32_off.get(&t("attn_res_query.weight")).copied().unwrap_or(0);
            lw.ffn_res_q = f32o(&t("ffn_res_query.weight"))?;
            lw.attn_norm = f32_off.get(&t("attn_norm.weight")).copied().unwrap_or(0);
            lw.q_inp_norm = f32_off.get(&t("attn_q_inp_norm.weight")).copied().unwrap_or(0);
            lw.k_inp_norm = f32_off.get(&t("attn_k_inp_norm.weight")).copied().unwrap_or(0);
            lw.v_inp_norm = f32_off.get(&t("attn_v_inp_norm.weight")).copied().unwrap_or(0);
            lw.q_clip = f32o(&t("attn_q_clip.weight"))?;
            lw.rel_clip = f32o(&t("attn_rel_clip.weight"))?;
            lw.rel_bias = f32o(&t("attn_rel_bias.weight"))?;
            lw.k_conv = f32o(&t("attn_k_conv.weight"))?;
            lw.v_conv = f32o(&t("attn_v_conv.weight"))?;
            lw.attn_post_conv = f32o(&t("attn_post_conv.weight"))?;
            lw.ffn_post_conv = f32o(&t("ffn_post_conv.weight"))?;
            lw.ffn_norm = f32o(&t("ffn_norm.weight"))?;
            lw.exp_probs_b = f32o(&t("exp_probs_b.bias"))?;
            lw.router = f32o(&t("ffn_gate_inp.weight"))?;
            lw.loop_msg_q = f32_off.get(&t("loop_msg_query.weight")).copied().unwrap_or(0);
            for (c, nm) in ["q", "k", "v", "ffn"].iter().enumerate() {
                lw.ctrl_down[c] = f32_off.get(&t(&format!("loop_{nm}_ctrl_down.weight"))).copied().unwrap_or(0);
                lw.ctrl_gain[c] = f32_off.get(&t(&format!("loop_{nm}_ctrl_gain.weight"))).copied().unwrap_or(0);
                lw.ctrl_forget[c] = f32_off.get(&t(&format!("loop_{nm}_ctrl_forget.weight"))).copied().unwrap_or(0);
            }
            lw.sink = bf(&t("attn_sink_proj.weight"))?;
            lw.k_conv_proj = bf16_off.get(&t("attn_k_conv_proj.weight")).copied().unwrap_or(0);
            lw.v_conv_proj = bf16_off.get(&t("attn_v_conv_proj.weight")).copied().unwrap_or(0);
            for (nm, slot) in [
                (t("ffn_gate_up_exps.weight"), 0usize),
                (t("ffn_down_exps.weight"), 1usize),
            ] {
                let fo = g
                    .tensor_index
                    .get(&nm)
                    .map(|&i| g.tensors[i].file_offset)
                    .unwrap_or(0);
                if slot == 0 {
                    lw.gu_file_off = fo;
                } else {
                    lw.dn_file_off = fo;
                }
            }
            layers.push(lw);
        }

        // Upload all dense weights in <= 16 MB batches (the reusable staging
        // buffer stays 16 MB; large tensors are split into 16 MB chunks).
        let q3k_buf = femto_mk_bytes(&gpu, ((q3k_bytes as usize) + 3) & !3)?;
        let f32_buf = femto_mk_f32(&gpu, f32_elems as usize)?;
        let bf16_buf = femto_mk_bytes(&gpu, ((bf16_bytes as usize) + 3) & !3)?;
        {
            let mut regions: Vec<(&Buffer, u64, &[u8])> = Vec::new();
            let mut batch = 0u64;
            const BATCH_MAX: u64 = 16 << 20;
            for t in &g.tensors {
                let data = g.tensor_bytes(&t.name).unwrap_or(&[]);
                let (buf, off): (&Buffer, u64) = match t.ty {
                    GgmlType::Q3_K => (&q3k_buf, *q3k_off.get(&t.name).unwrap() as u64),
                    GgmlType::F32 => (&f32_buf, *f32_off.get(&t.name).unwrap() as u64 * 4),
                    GgmlType::BF16 => (&bf16_buf, *bf16_off.get(&t.name).unwrap() as u64),
                    _ => continue,
                };
                let mut pos = 0usize;
                while pos < data.len() {
                    let chunk = (data.len() - pos).min(BATCH_MAX as usize);
                    if batch + chunk as u64 > BATCH_MAX && !regions.is_empty() {
                        gpu.upload_regions(&regions)?;
                        regions.clear();
                        batch = 0;
                    }
                    regions.push((buf, off + pos as u64, &data[pos..pos + chunk]));
                    batch += chunk as u64;
                    pos += chunk;
                    if regions.len() >= 256 {
                        gpu.upload_regions(&regions)?;
                        regions.clear();
                        batch = 0;
                    }
                }
            }
            if !regions.is_empty() {
                gpu.upload_regions(&regions)?;
            }
        }

        // ---- round 131: budget-aware K/V capacity ----
        // The default femto ctx is 4096 (K/V = ~1.6 GB at 48 slots); clamp it
        // so the dense weights + one expert-cache-sized pool + arena fit the
        // live device budget. With the cache disabled (`...EXPERT_MB=0`) the
        // requested ctx is kept if it fits.
        let kv_dim0 = (ik.n_head_kv[0] * ik.head_dim) as usize;
        let free_before_arena = gpu
            .vk
            .device_memory_budget()
            .map(|(b, u)| b.saturating_sub(u))
            .unwrap_or(0);
        let want_ctx = ctx;
        let mut ctx_eff = want_ctx;
        if free_before_arena > 0 {
            let cache_floor: u64 = 768 << 20;
            let arena_margin: u64 = 128 << 20;
            let head_margin: u64 = 256 << 20;
            loop {
                let kvb = (n_slots * ctx_eff * kv_dim0 * 2 * 4) as u64;
                if kvb + cache_floor + arena_margin + head_margin <= free_before_arena {
                    break;
                }
                if ctx_eff <= 64 {
                    break;
                }
                ctx_eff = (ctx_eff / 2).max(64);
            }
        } else if ctx_eff > 512 {
            ctx_eff = 512;
        }
        if ctx_eff != want_ctx {
            let kvb = (n_slots * ctx_eff * kv_dim0 * 2 * 4) as u64;
            eprintln!(
                "[femto_gpu] ctx {want_ctx} -> {ctx_eff} by VRAM budget (free {:.0} MiB before K/V; K/V {:.0} MiB at ctx {ctx_eff})",
                free_before_arena as f64 / 1048576.0,
                kvb as f64 / 1048576.0
            );
        }
        ctx = ctx_eff;

        // ---- activation/state arena ----
        let h = hidden as usize;
        let qdim = (ik.n_heads[0] * ik.head_dim) as usize;
        let kv = (ik.n_head_kv[0] * ik.head_dim) as usize;
        let n_heads = ik.n_heads[0] as usize;
        let nffs = nff as usize;
        let n_rel_s = n_rel as usize;
        let n_exp_s = n_exp as usize;
        let gu_per = (2 * nff) as usize * (h / 128 * 28);
        let dn_per = h * (nff as usize / 128 * 28);
        let a = FemtoArena {
            cur: femto_mk_f32(&gpu, h)?,
            inp_sa: femto_mk_f32(&gpu, h)?,
            sh: [femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?],
            mix_out: femto_mk_f32(&gpu, 3 * h)?,
            in_norm: [femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?],
            fold: [femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?, femto_mk_f32(&gpu, h)?],
            qbuf: femto_mk_f32(&gpu, qdim)?,
            kpre: femto_mk_f32(&gpu, kv)?,
            vpre: femto_mk_f32(&gpu, kv)?,
            kconv: femto_mk_f32(&gpu, kv)?,
            vconv: femto_mk_f32(&gpu, kv)?,
            rbuf: femto_mk_f32(&gpu, n_rel_s * n_heads)?,
            kdyn: femto_mk_f32(&gpu, 4 * ik.n_head_kv[0] as usize)?,
            vdyn: femto_mk_f32(&gpu, 4 * ik.n_head_kv[0] as usize)?,
            sinks: femto_mk_f32(&gpu, n_heads)?,
            attn: femto_mk_f32(&gpu, qdim)?,
            gate_w: femto_mk_f32(&gpu, qdim)?,
            gated: femto_mk_f32(&gpu, qdim)?,
            fold_gated: femto_mk_f32(&gpu, qdim)?,
            aproj: femto_mk_f32(&gpu, h)?,
            aconv: femto_mk_f32(&gpu, h)?,
            blocks: femto_mk_f32(&gpu, FEMTO_MAX_BLOCKS * h)?,
            prelude_blocks: femto_mk_f32(&gpu, FEMTO_MAX_BLOCKS * h)?,
            prelude_out: femto_mk_f32(&gpu, h)?,
            bank: femto_mk_f32(&gpu, FEMTO_MAX_BLOCKS * h)?,
            bank_out: femto_mk_f32(&gpu, h)?,
            msg: femto_mk_f32(&gpu, 4 * h)?,
            ffn_inp: femto_mk_f32(&gpu, h)?,
            ffn_cur: femto_mk_f32(&gpu, h)?,
            ffn_normed: femto_mk_f32(&gpu, h)?,
            fold_moe: femto_mk_f32(&gpu, h)?,
            rlogits: femto_mk_f32(&gpu, n_exp_s)?,
            // Round 132: router meta is read back every visit (48/token); keep
            // it host-visible/coherent/cached so the read is a direct map copy
            // instead of staging alloc + transfer submit_wait (~0.5 ms/visit in
            // r131 trace).
            meta: femto_mk_f32_host(&gpu, 16)?,
            // Round 136: per-expert batched buffers (8 experts).
            gu_out: femto_mk_f32(&gpu, 16 * nffs)?,
            h: femto_mk_f32(&gpu, 8 * nffs)?,
            h_fold: femto_mk_f32(&gpu, 8 * nffs)?,
            y_out: femto_mk_f32(&gpu, 8 * h)?,
            acc: femto_mk_f32(&gpu, h)?,
            ffn_post: femto_mk_f32(&gpu, h)?,
            ctrl_z: femto_mk_f32(&gpu, 2 * h)?,
            ctrl_d: femto_mk_f32(&gpu, rank as usize)?,
            ctrl_g: femto_mk_f32(&gpu, h)?,
            ctrl_f: femto_mk_f32(&gpu, h)?,
            out_normed: femto_mk_f32(&gpu, h)?,
            fold_out: femto_mk_f32(&gpu, h)?,
            // Round 136: logits live in host-visible/cached memory so the token
            // logits are read directly (no per-token staging alloc + transfer
            // submit; `read_f32`'s 800232-byte staging alloc was what failed at
            // large expert-pool sizes).
            logits: femto_mk_f32_host(&gpu, ik.vocab_unpadded as usize)?,
            z_row: femto_mk_f32(&gpu, h)?,
            z_inv: femto_mk_f32(&gpu, h)?,
            ones: femto_mk_f32(&gpu, h)?,
            conv: femto_mk_f32(&gpu, n_slots * nch * 3)?,
            kbig: femto_mk_f32(&gpu, n_slots * ctx * kv)?,
            vbig: femto_mk_f32(&gpu, n_slots * ctx * kv)?,
            signs1152: {
                // Round 136: signs repeated 8x so one fwht32 dispatch handles all
                // 8 experts' 1152-wide SiTU outputs (block 32, n_blocks = 8*36).
                let s = prism.signs_for_width(1152).ok_or("femto_gpu: no signs for width 1152")?;
                let mut v = Vec::with_capacity(8 * s.len());
                for _ in 0..8 {
                    v.extend_from_slice(s);
                }
                gpu.upload_f32(&v)?
            },
            signs2304: {
                let s = prism.signs_for_width(2304).ok_or("femto_gpu: no signs for width 2304")?;
                gpu.upload_f32(s)?
            },
            signs3072: {
                let s = prism.signs_for_width(3072).ok_or("femto_gpu: no signs for width 3072")?;
                gpu.upload_f32(s)?
            },
        };
        // ---- round-131 expert-slice pool: LRU cache of (phys layer, expert) ----
        // Round 136: two storage buffers (split at EXPERT_POOL_SPLIT slices) so
        // a >4 GiB resident pool works; static-mapped preload of the loop
        // layers (or all layers) is done below.
        let dn_off = (gu_per + 255) & !255;
        let expert_stride = (dn_off + dn_per + 255) & !255;
        let cache_trace = femto_env_flag("INF_FEMTO_GPU_CACHE_TRACE");
        let cache_env_mb = std::env::var("INF_FEMTO_GPU_EXPERT_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        // Preload mode: 0 = none, 1 = loop layers 6..17 only (1536 slices,
        // static slots 0..1536 + LRU for prelude/postlude), 2 = full resident
        // pool (all 24x128 = 3072 slices preloaded at open; static slots). Full
        // needs a 5120 MiB pool (3082 slots, two buffers), loop needs 4096 MiB.
        // Env `INF_FEMTO_GPU_PRELOAD`: 0/off | loop | 1/full | unset = auto
        // (full when ctx <= 128, else none).
        let preload_req: u8 = match std::env::var("INF_FEMTO_GPU_PRELOAD")
            .ok()
            .map(|v| v.trim().to_ascii_lowercase())
        {
            Some(v) if matches!(v.as_str(), "0" | "off" | "false" | "no" | "") => 0,
            Some(v) if v == "loop" => 1,
            Some(v) if matches!(v.as_str(), "1" | "on" | "true" | "yes" | "full") => 2,
            _ => {
                if ctx <= 128 {
                    2
                } else {
                    0
                }
            }
        };
        let free_after_arena = gpu
            .vk
            .device_memory_budget()
            .map(|(b, u)| b.saturating_sub(u))
            .unwrap_or(0);
        // Auto-guard: only preload when >= 1 GiB remains free after the pool
        // the preload needs (pool + 1 GiB); otherwise fall back to no preload
        // and the normal 3072 MiB cap (e.g. default ctx4096: free 5013 MiB).
        let full_guard = (5120u64 + 1024) << 20;
        let loop_guard = (4096u64 + 1024) << 20;
        let (preload_mode, auto_cap): (u8, u64) = match preload_req {
            2 => {
                if free_after_arena >= full_guard {
                    (2, 5120u64 << 20)
                } else if free_after_arena >= loop_guard {
                    (1, 4096u64 << 20)
                } else {
                    (0, 3072u64 << 20)
                }
            }
            1 => {
                if free_after_arena >= loop_guard {
                    (1, 4096u64 << 20)
                } else {
                    (0, 3072u64 << 20)
                }
            }
            _ => (0, 3072u64 << 20),
        };
        let min_slots = (ik.n_experts_used as usize).max(8);
        let target_bytes = match cache_env_mb {
            Some(0) => 0u64,
            // Two-pool addressing allows up to 5120 MiB (all 3072 slices).
            Some(mb) => (mb.min(5120)) << 20,
            None => {
                let auto = if free_after_arena > 0 {
                    free_after_arena.saturating_sub(384 << 20)
                } else {
                    1024 << 20
                };
                // Round 132: default cap 3072 MiB. Round 136: when preloading
                // the auto cap rises to 5120 (full) / 4096 (loop) MiB; the
                // guard above already checked the free headroom.
                auto.min(auto_cap)
            }
        };
        let mut cache_slots = if target_bytes == 0 {
            min_slots
        } else {
            ((target_bytes as usize) / expert_stride).max(min_slots)
        };
        let (expert_pool, expert_pool2) = loop {
            let n0 = cache_slots.min(EXPERT_POOL_SPLIT);
            let p0 = match femto_mk_bytes(&gpu, (n0 * expert_stride).max(4)) {
                Ok(b) => b,
                Err(e) => {
                    if cache_slots <= min_slots {
                        return Err(format!(
                            "femto_gpu: expert pool alloc failed at {cache_slots} slots: {e}"
                        ));
                    }
                    let next = (cache_slots / 2).max(min_slots);
                    eprintln!(
                        "[femto_gpu] expert pool alloc {} slots failed ({e}); retry {next} slots",
                        cache_slots
                    );
                    cache_slots = next;
                    continue;
                }
            };
            let n1 = cache_slots.saturating_sub(EXPERT_POOL_SPLIT);
            match femto_mk_bytes(&gpu, (n1 * expert_stride).max(4)) {
                Ok(p1) => break (p0, p1),
                Err(e) => {
                    gpu.vk.destroy_buffer(p0);
                    if cache_slots <= min_slots {
                        return Err(format!(
                            "femto_gpu: expert pool alloc failed at {cache_slots} slots: {e}"
                        ));
                    }
                    let next = (cache_slots / 2).max(min_slots);
                    eprintln!(
                        "[femto_gpu] expert pool alloc {} slots failed ({e}); retry {next} slots",
                        cache_slots
                    );
                    cache_slots = next;
                }
            }
        };
        eprintln!(
            "[femto_gpu] expert pool: {} slots x {} B = {} MiB in 2 buffers ({} + {}; gu {} B, down {} B; free before pool {:.0} MiB; target {} MiB{})",
            cache_slots,
            expert_stride,
            (cache_slots * expert_stride) >> 20,
            cache_slots.min(EXPERT_POOL_SPLIT),
            cache_slots.saturating_sub(EXPERT_POOL_SPLIT),
            gu_per,
            dn_per,
            free_after_arena as f64 / 1048576.0,
            target_bytes >> 20,
            if cache_env_mb.is_some() {
                " [INF_FEMTO_GPU_EXPERT_MB]"
            } else {
                ""
            }
        );
        // ---- round 136: preload expert slices into static slots ----
        // Static slot map: loop layer `phys` (loop_start..loop_end), expert e ->
        // slot (phys - loop_start) * n_experts + e (mode 1) or full resident
        // pool slot `phys * n_experts + e` (mode 2). All preloaded keys hit, so
        // their visits need no host upload. Remaining slots stay a normal LRU
        // (dynamic) for any non-preloaded layer/expert.
        let loop_layers = ik.loop_end.saturating_sub(ik.loop_start) as usize;
        let n_exp_total = ik.n_experts as usize;
        let n_phys_total = ik.n_phys_layers as usize;
        let loop_slices = loop_layers * n_exp_total;
        let all_slices = n_phys_total * n_exp_total;
        let pool_bytes = (cache_slots * expert_stride) as u64;
        let mut preloaded = 0usize;
        let mut preload_phys_start = 0usize;
        let mut preload_layers_n = 0usize;
        if preload_mode != 0 && free_after_arena >= pool_bytes + (1024u64 << 20) {
            let (want, phys_start, nlay, dyn_min): (usize, usize, usize, usize) =
                if preload_mode == 2 {
                    (all_slices, 0, n_phys_total, 8)
                } else {
                    (loop_slices, ik.loop_start as usize, loop_layers, 384)
                };
            if cache_slots >= want + dyn_min {
                let t_pre = std::time::Instant::now();
                let mut bytes = 0u64;
                for li in 0..nlay {
                    let phys = phys_start + li;
                    let lw = &layers[phys];
                    let mut regions: Vec<(&Buffer, u64, u64, usize)> =
                        Vec::with_capacity(2 * n_exp_total);
                    for e in 0..n_exp_total {
                        let slot = li * n_exp_total + e;
                        let (pool, local) = if slot < EXPERT_POOL_SPLIT {
                            (&expert_pool, slot)
                        } else {
                            (&expert_pool2, slot - EXPERT_POOL_SPLIT)
                        };
                        let base = (local * expert_stride) as u64;
                        regions.push((
                            pool,
                            base,
                            lw.gu_file_off + (e * gu_per) as u64,
                            gu_per,
                        ));
                        regions.push((
                            pool,
                            base + dn_off as u64,
                            lw.dn_file_off + (e * dn_per) as u64,
                            dn_per,
                        ));
                        bytes += (gu_per + dn_per) as u64;
                    }
                    gpu.upload_file_regions(&src_file, &regions)?;
                }
                let preload_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                preloaded = want;
                preload_phys_start = phys_start;
                preload_layers_n = nlay;
                eprintln!(
                    "[femto_gpu] preload: {} slices ({} layers x {} experts, mode {}) = {:.0} MiB in {:.0} ms; {} dynamic slots",
                    want,
                    nlay,
                    n_exp_total,
                    if preload_mode == 2 { "full" } else { "loop" },
                    bytes as f64 / 1048576.0,
                    preload_ms,
                    cache_slots.saturating_sub(want)
                );
            }
        }

        // ones vector for unweighted RMSNorm, and zeroed shortconv state.
        let ones_host = vec![1.0f32; h];
        gpu.upload_regions(&[(&a.ones, 0, unsafe {
            std::slice::from_raw_parts(ones_host.as_ptr() as *const u8, h * 4)
        })])?;
        {
            let zset = gpu.set(&gpu.zero, &[(&a.conv, 0)]);
            gpu.begin();
            gpu.rec_zero(gpu.cmd(), zset, (n_slots * nch * 3) as u32);
            gpu.submit();
        }

        // ---- descriptor sets (whole-buffer bindings; weight offsets go in push constants) ----
        macro_rules! sets3 {
            ($k:expr, $w:expr, $x:expr, $o:expr) => {
                gpu.set($k, &[($w, 0), ($x, 0), ($o, 0)])
            };
        }
        let sets = FemtoSets {
            q_q: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold[0], &a.qbuf),
            q_k: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold[1], &a.kpre),
            q_v: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold[2], &a.vpre),
            q_r: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold[0], &a.rbuf),
            q_gate: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold[0], &a.gate_w),
            q_out: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold_gated, &a.aproj),
            q_head: sets3!(&gpu.q3k_gemv, &q3k_buf, &a.fold_out, &a.logits),
            q3k_row: gpu.set(&gpu.q3k_row, &[(&q3k_buf, 0), (&a.z_row, 0)]),
            g_router: sets3!(&gpu.gemv_f32, &f32_buf, &a.ffn_normed, &a.rlogits),
            g_down: sets3!(&gpu.gemv_f32, &f32_buf, &a.ctrl_z, &a.ctrl_d),
            g_gain: sets3!(&gpu.gemv_f32, &f32_buf, &a.ctrl_d, &a.ctrl_g),
            g_forget: sets3!(&gpu.gemv_f32, &f32_buf, &a.ctrl_d, &a.ctrl_f),
            g_sink: sets3!(&gpu.gemv_bf16, &bf16_buf, &a.in_norm[0], &a.sinks),
            g_kdyn: sets3!(&gpu.gemv_bf16, &bf16_buf, &a.in_norm[1], &a.kdyn),
            g_vdyn: sets3!(&gpu.gemv_bf16, &bf16_buf, &a.in_norm[2], &a.vdyn),
            rms_emb: sets3!(&gpu.rmsnorm, &a.z_inv, &f32_buf, &a.cur),
            rms_in0: sets3!(&gpu.rmsnorm, &a.sh[0], &f32_buf, &a.in_norm[0]),
            rms_in1: sets3!(&gpu.rmsnorm, &a.sh[1], &f32_buf, &a.in_norm[1]),
            rms_in2: sets3!(&gpu.rmsnorm, &a.sh[2], &f32_buf, &a.in_norm[2]),
            rms_ffn: sets3!(&gpu.rmsnorm, &a.ffn_cur, &f32_buf, &a.ffn_normed),
            rms_out: sets3!(&gpu.rmsnorm, &a.mix_out, &f32_buf, &a.out_normed),
            rms_c0: sets3!(&gpu.rmsnorm, &a.sh[0], &a.ones, &a.ctrl_z),
            rms_c1: sets3!(&gpu.rmsnorm, &a.sh[1], &a.ones, &a.ctrl_z),
            rms_c2: sets3!(&gpu.rmsnorm, &a.sh[2], &a.ones, &a.ctrl_z),
            rms_c3: sets3!(&gpu.rmsnorm, &a.ffn_cur, &a.ones, &a.ctrl_z),
            rms_cm: sets3!(&gpu.rmsnorm, &a.msg, &a.ones, &a.ctrl_z),
            fwht32_h: sets3!(&gpu.fwht32, &a.h, &a.signs1152, &a.h_fold),
            fold0: sets3!(&gpu.fwht_block, &a.in_norm[0], &a.signs2304, &a.fold[0]),
            fold1: sets3!(&gpu.fwht_block, &a.in_norm[1], &a.signs2304, &a.fold[1]),
            fold2: sets3!(&gpu.fwht_block, &a.in_norm[2], &a.signs2304, &a.fold[2]),
            fold_g: sets3!(&gpu.fwht_block, &a.gated, &a.signs3072, &a.fold_gated),
            fold_moe: sets3!(&gpu.fwht_block, &a.ffn_normed, &a.signs2304, &a.fold_moe),
            fold_out: sets3!(&gpu.fwht_block, &a.out_normed, &a.signs2304, &a.fold_out),
            embed_inv: sets3!(&gpu.fwht_block, &a.z_row, &a.signs2304, &a.z_inv),
            clip_q: gpu.set(&gpu.clip, &[(&a.qbuf, 0), (&f32_buf, 0)]),
            clip_k: gpu.set(&gpu.clip, &[(&a.kconv, 0), (&f32_buf, 0)]),
            clip_v: gpu.set(&gpu.clip, &[(&a.vconv, 0), (&f32_buf, 0)]),
            clip_r: gpu.set(&gpu.clip, &[(&a.rbuf, 0), (&f32_buf, 0)]),
            conv_k: gpu.set(
                &gpu.shortconv,
                &[(&a.kpre, 0), (&f32_buf, 0), (&a.conv, 0), (&a.kdyn, 0), (&a.kconv, 0)],
            ),
            conv_v: gpu.set(
                &gpu.shortconv,
                &[(&a.vpre, 0), (&f32_buf, 0), (&a.conv, 0), (&a.vdyn, 0), (&a.vconv, 0)],
            ),
            conv_a: gpu.set(
                &gpu.shortconv,
                &[(&a.aproj, 0), (&f32_buf, 0), (&a.conv, 0), (&a.conv, 0), (&a.aconv, 0)],
            ),
            conv_f: gpu.set(
                &gpu.shortconv,
                &[(&a.acc, 0), (&f32_buf, 0), (&a.conv, 0), (&a.conv, 0), (&a.ffn_post, 0)],
            ),
            mix_cur: gpu.set(
                &gpu.mix,
                &[(&a.blocks, 0), (&a.cur, 0), (&f32_buf, 0), (&a.mix_out, 0)],
            ),
            mix_bank: gpu.set(
                &gpu.mix,
                &[(&a.bank, 0), (&a.bank_out, 0), (&f32_buf, 0), (&a.mix_out, 0)],
            ),
            mix_msg: gpu.set(
                &gpu.mix,
                &[(&a.bank, 0), (&a.bank_out, 0), (&f32_buf, 0), (&a.msg, 0)],
            ),
            attn: gpu.set(
                &gpu.attn,
                &[
                    (&a.qbuf, 0),
                    (&a.kbig, 0),
                    (&a.vbig, 0),
                    (&a.rbuf, 0),
                    (&a.sinks, 0),
                    (&f32_buf, 0),
                    (&a.attn, 0),
                ],
            ),
            gate: sets3!(&gpu.gate, &a.attn, &a.gate_w, &a.gated),
            cp_attn_cur: gpu.set(&gpu.axpy, &[(&a.aconv, 0), (&a.cur, 0)]),
            cp_inp_cur: gpu.set(&gpu.axpy, &[(&a.inp_sa, 0), (&a.cur, 0)]),
            cp_inp_blocks: gpu.set(&gpu.axpy, &[(&a.inp_sa, 0), (&a.blocks, 0)]),
            cp_cur_prelude_out: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.prelude_out, 0)]),
            cp_blocks_prelude_blocks: gpu.set(&gpu.axpy, &[(&a.blocks, 0), (&a.prelude_blocks, 0)]),
            cp_blocks_bank: gpu.set(&gpu.axpy, &[(&a.blocks, 0), (&a.bank, 0)]),
            cp_cur_bank_out: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.bank_out, 0)]),
            cp_prelude_out_cur: gpu.set(&gpu.axpy, &[(&a.prelude_out, 0), (&a.cur, 0)]),
            cp_prelude_blocks_blocks: gpu.set(&gpu.axpy, &[(&a.prelude_blocks, 0), (&a.blocks, 0)]),
            cp_cur_ffn_inp: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.ffn_inp, 0)]),
            cp_ffn_inp_cur: gpu.set(&gpu.axpy, &[(&a.ffn_inp, 0), (&a.cur, 0)]),
            axpy_y_acc: gpu.set(&gpu.axpy, &[(&a.y_out, 0), (&a.acc, 0)]),
            cp_cur_inp_sa: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.inp_sa, 0)]),
            cp_mixout_sh0: gpu.set(&gpu.axpy, &[(&a.mix_out, 0), (&a.sh[0], 0)]),
            cp_mixout_sh1: gpu.set(&gpu.axpy, &[(&a.mix_out, 0), (&a.sh[1], 0)]),
            cp_mixout_sh2: gpu.set(&gpu.axpy, &[(&a.mix_out, 0), (&a.sh[2], 0)]),
            cp_mixout_ffn_cur: gpu.set(&gpu.axpy, &[(&a.mix_out, 0), (&a.ffn_cur, 0)]),
            cp_cur_sh0: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.sh[0], 0)]),
            cp_cur_sh1: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.sh[1], 0)]),
            cp_cur_sh2: gpu.set(&gpu.axpy, &[(&a.cur, 0), (&a.sh[2], 0)]),
            cp_kconv_kbig: gpu.set(&gpu.axpy, &[(&a.kconv, 0), (&a.kbig, 0)]),
            cp_vconv_vbig: gpu.set(&gpu.axpy, &[(&a.vconv, 0), (&a.vbig, 0)]),
            add_inp: gpu.set(&gpu.add, &[(&a.cur, 0), (&a.inp_sa, 0)]),
            add_attn: gpu.set(&gpu.add, &[(&a.cur, 0), (&a.aconv, 0)]),
            add_ffn: gpu.set(&gpu.add, &[(&a.cur, 0), (&a.ffn_post, 0)]),
            zero_acc: gpu.set(&gpu.zero, &[(&a.acc, 0)]),
            ctrl0: gpu.set(
                &gpu.ctrl_apply,
                &[(&a.sh[0], 0), (&a.ctrl_g, 0), (&a.ctrl_f, 0), (&a.msg, 0)],
            ),
            ctrl1: gpu.set(
                &gpu.ctrl_apply,
                &[(&a.sh[1], 0), (&a.ctrl_g, 0), (&a.ctrl_f, 0), (&a.msg, 0)],
            ),
            ctrl2: gpu.set(
                &gpu.ctrl_apply,
                &[(&a.sh[2], 0), (&a.ctrl_g, 0), (&a.ctrl_f, 0), (&a.msg, 0)],
            ),
            ctrl3: gpu.set(
                &gpu.ctrl_apply,
                &[(&a.ffn_cur, 0), (&a.ctrl_g, 0), (&a.ctrl_f, 0), (&a.msg, 0)],
            ),
            router: gpu.set(&gpu.router, &[(&a.rlogits, 0), (&f32_buf, 0), (&a.meta, 0)]),
            situ8: gpu.set(&gpu.situ8, &[(&a.gu_out, 0), (&a.h, 0)]),
            softcap: gpu.set(&gpu.softcap, &[(&a.logits, 0)]),
            ptq_gu8: gpu.set(
                &gpu.gemv8,
                &[
                    (&expert_pool, 0),
                    (&expert_pool2, 0),
                    (&a.fold_moe, 0),
                    (&a.gu_out, 0),
                ],
            ),
            ptq_down8: gpu.set(
                &gpu.gemv8,
                &[
                    (&expert_pool, 0),
                    (&expert_pool2, 0),
                    (&a.h_fold, 0),
                    (&a.y_out, 0),
                ],
            ),
            sum8: gpu.set(&gpu.sum8, &[(&a.y_out, 0), (&a.acc, 0)]),
        };

        let inv_sqrt_hidden = 1.0f32 / (cfg.hidden as f32).sqrt();
        let emb_row_bytes = cfg.hidden / 256 * 110;
        Ok(Self {
            gpu,
            g,
            cfg,
            ik,
            layers,
            w,
            arena: a,
            sets,
            ctx,
            pos: 0,
            last_logits: Vec::new(),
            inv_sqrt_hidden,
            emb_row_bytes,
            gu_per,
            dn_per,
            expert_pool,
            expert_pool2,
            src_file,
            expert_stride,
            expert_dn_off: dn_off,
            expert_cache: std::cell::RefCell::new({
                let mut c = ExpertCache::new(cache_slots);
                if preloaded > 0 {
                    c.pin_static(preload_phys_start, preload_layers_n, n_exp_total);
                }
                c
            }),
            cache_trace,
            pending_phase2: std::cell::Cell::new(false),
            image_ranges: Vec::new(),
        })
    }

    /// Effective K/V capacity after the VRAM-budget clamp (<= requested ctx).
    pub fn ctx_cap(&self) -> u32 {
        self.ctx as u32
    }

    /// Install pre-projected image embedding rows at absolute positions
    /// (empty vec clears). Media rows bypass `token_embd_norm` (text-only).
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

    /// Number of expert slices the VRAM cache can hold.
    pub fn expert_cache_slots(&self) -> usize {
        self.expert_cache.borrow().slots
    }

    /// Cumulative expert-cache counters (round 131).
    pub fn cache_stats(&self) -> CacheStats {
        self.expert_cache.borrow().stats()
    }

    /// Run one token; returns the unpadded post-softcap logits.
    pub fn step(&mut self, token: u32) -> Result<Vec<f32>, String> {
        if self.pos >= self.ctx {
            return Err(format!(
                "femto GPU: context length {} exceeded at position {}",
                self.ctx, self.pos
            ));
        }
        let before = self.cache_stats();
        let logits = self.forward(token)?;
        self.pos += 1;
        self.last_logits = logits.clone();
        if self.cache_trace {
            let after = self.cache_stats();
            let slices = (after.hits - before.hits) + (after.misses - before.misses);
            eprintln!(
                "[femto_gpu] token {}: expert cache hits {}/{} ({:.1}%), upload {:.2} MB ({} slices), evictions {}",
                self.pos - 1,
                after.hits - before.hits,
                slices,
                if slices > 0 {
                    100.0 * (after.hits - before.hits) as f64 / slices as f64
                } else {
                    0.0
                },
                (after.upload_bytes - before.upload_bytes) as f64 / 1048576.0,
                after.upload_slices - before.upload_slices,
                after.evictions - before.evictions
            );
        }
        Ok(logits)
    }

    pub fn prefill(&mut self, ids: &[u32]) -> Result<(), String> {
        for &t in ids {
            self.step(t)?;
        }
        Ok(())
    }

    pub fn decode_token(&mut self, token: u32) -> Result<(), String> {
        self.step(token)?;
        Ok(())
    }

    pub fn logits(&self) -> Vec<f32> {
        self.last_logits.clone()
    }

    pub fn pos(&self) -> u32 {
        self.pos as u32
    }

    pub fn reset(&mut self) {
        self.pos = 0;
        self.last_logits.clear();
        let n_slots = self.ik.n_slots as usize;
        let nch = self.ik.n_sconv_channels as usize;
        let zset = self.gpu.set(&self.gpu.zero, &[(&self.arena.conv, 0)]);
        self.gpu.begin();
        self.gpu
            .rec_zero(self.gpu.cmd(), zset, (n_slots * nch * 3) as u32);
        self.gpu.submit();
    }

    /// Loop control MLP for control index `j` (0..3 = Q/K/V/FFN; 3 = FFN):
    /// two unweighted RMSNorms -> down (F32) -> gain/forget (F32) -> tanh gate
    /// apply in place on the control input (`sh[j]` or `ffn_cur`).
    fn record_ctrl(&self, cmd: vk::CommandBuffer, lw: &FemtoLayerW, j: usize) {
        let gpu = &self.gpu;
        let a = &self.arena;
        let s = &self.sets;
        let hidden = self.cfg.hidden;
        let rank = self.ik.loop_gate_rank;
        let eps = 1e-6f32;
        let set_a = match j {
            0 => s.rms_c0,
            1 => s.rms_c1,
            2 => s.rms_c2,
            _ => s.rms_c3,
        };
        gpu.rec_rmsnorm(cmd, set_a, hidden, 1, hidden, 0, 0, 0, eps);
        gpu.barrier();
        gpu.rec_rmsnorm(cmd, s.rms_cm, hidden, 1, hidden, j as u32 * hidden, 0, hidden, eps);
        gpu.barrier();
        gpu.rec_gemv_f32(cmd, s.g_down, lw.ctrl_down[j], 2 * hidden, rank);
        gpu.barrier();
        gpu.rec_gemv_f32(cmd, s.g_gain, lw.ctrl_gain[j], rank, hidden);
        gpu.barrier();
        gpu.rec_gemv_f32(cmd, s.g_forget, lw.ctrl_forget[j], rank, hidden);
        gpu.barrier();
        let set_c = match j {
            0 => s.ctrl0,
            1 => s.ctrl1,
            2 => s.ctrl2,
            _ => s.ctrl3,
        };
        gpu.rec_ctrl_apply(cmd, set_c, hidden, j as u32 * hidden);
        gpu.barrier();
        let _ = a;
    }

    /// Round 136: u32 word offset of a pool slot (+ `extra_bytes` inside the
    /// slice) in the gemv8 encoding: bit 31 selects pool 1 (`expert_pool2`),
    /// bits 0..30 are the word offset inside that buffer.
    fn slot_word_off(&self, slot: usize, extra_bytes: usize) -> u32 {
        if slot < EXPERT_POOL_SPLIT {
            ((slot * self.expert_stride + extra_bytes) / 4) as u32
        } else {
            0x8000_0000u32
                | ((((slot - EXPERT_POOL_SPLIT) * self.expert_stride + extra_bytes) / 4) as u32)
        }
    }

    /// One physical-layer visit in cache slot `il` at logical position `ip`.
    /// Records phase 1 (attention block + FFN input + router), submits, reads
    /// the 16-word router result, uploads the 8 routed expert slices, then
    /// records/submits phase 2 (MoE + FFN post-conv + residual). Expects the
    /// command buffer to be recording on entry; leaves it submitted.
    fn layer(
        &self,
        il: u32,
        ip: u32,
        block_count: &mut u32,
        messages: bool,
        msg_bank_blocks: u32,
    ) -> Result<(), String> {
        let gpu = &self.gpu;
        let a = &self.arena;
        let s = &self.sets;
        let cmd = gpu.cmd();
        let phys = self.ik.layer_phys(il);
        let li = phys as usize;
        let lw = &self.layers[li];
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_eps;
        let head_dim = self.ik.head_dim;
        let n_heads = self.ik.n_heads[li];
        let n_kv = self.ik.n_head_kv[li];
        let group = n_heads / n_kv;
        let qdim = n_heads * head_dim;
        let kv_dim = self.ik.kv_dim_phys(phys);
        let n_rel = self.ik.n_relative;
        let extent = self.ik.n_relative_extent;
        let is_swa = self.ik.is_swa[li];
        let nff = self.ik.ffn;
        let n_exp = self.ik.n_experts;
        let k_used = self.ik.n_experts_used;
        let slot = il as u32;
        let cap = self.ctx as u32;
        let pos = self.pos as u32;
        let nch = self.ik.n_sconv_channels;
        // `state_off` is a channel offset: the kernel forms (state_off + c)*3,
        // i.e. the flat [slot][channel][tap] index.
        let conv_base = slot * nch;
        let inv5 = 1.0f32 / 5.0f32.sqrt();
        let inv9 = 1.0f32 / 3.0f32;
        let tau = if is_swa {
            1.0f32
        } else {
            let floor = self.ik.n_log_scale_floor as f32;
            1.0 + self.ik.f_log_scale_alpha * (((pos + 1) as f32 / floor).max(1.0)).ln()
        };
        let attn_scale = 1.0f32 / (head_dim as f32).sqrt();
        let trace = std::env::var("INF_FEMTO_GPU_TRACE")
            .map(|v| v != "0")
            .unwrap_or(false);
        let t_start = std::time::Instant::now();

        // ================= phase 1: attention block + FFN input + router =================
        // snapshot the layer input for the block bank / residual
        gpu.rec_axpy(cmd, s.cp_cur_inp_sa, hidden, 1.0, true, 0, 0);
        gpu.barrier();
        // attention input depth mix (layers after 0 have attn_res_query)
        if phys > 0 {
            let nq = if is_swa { 1u32 } else { 3u32 };
            gpu.rec_mix(
                cmd,
                s.mix_cur,
                *block_count,
                hidden,
                1e-6,
                self.inv_sqrt_hidden,
                lw.attn_res_q,
                nq,
            );
            gpu.barrier();
            if is_swa {
                gpu.rec_axpy(cmd, s.cp_mixout_sh0, hidden, 1.0, true, 0, 0);
                gpu.rec_axpy(cmd, s.cp_mixout_sh1, hidden, 1.0, true, 0, 0);
                gpu.rec_axpy(cmd, s.cp_mixout_sh2, hidden, 1.0, true, 0, 0);
            } else {
                gpu.rec_axpy(cmd, s.cp_mixout_sh0, hidden, 1.0, true, 0, 0);
                gpu.rec_axpy(cmd, s.cp_mixout_sh1, hidden, 1.0, true, hidden, 0);
                gpu.rec_axpy(cmd, s.cp_mixout_sh2, hidden, 1.0, true, 2 * hidden, 0);
            }
        } else {
            gpu.rec_axpy(cmd, s.cp_cur_sh0, hidden, 1.0, true, 0, 0);
            gpu.rec_axpy(cmd, s.cp_cur_sh1, hidden, 1.0, true, 0, 0);
            gpu.rec_axpy(cmd, s.cp_cur_sh2, hidden, 1.0, true, 0, 0);
        }
        gpu.barrier();
        // cross-pass messages + loop control before each of the three attention inputs
        if messages {
            gpu.rec_mix(
                cmd,
                s.mix_msg,
                msg_bank_blocks,
                hidden,
                1e-6,
                self.inv_sqrt_hidden,
                lw.loop_msg_q,
                4,
            );
            gpu.barrier();
            for j in 0..3 {
                self.record_ctrl(cmd, lw, j);
            }
        }
        // input norms
        let (w0, w1, w2) = if is_swa {
            (lw.attn_norm, lw.attn_norm, lw.attn_norm)
        } else {
            (lw.q_inp_norm, lw.k_inp_norm, lw.v_inp_norm)
        };
        gpu.rec_rmsnorm(cmd, s.rms_in0, hidden, 1, hidden, 0, w0, 0, eps);
        gpu.barrier();
        gpu.rec_rmsnorm(cmd, s.rms_in1, hidden, 1, hidden, 0, w1, 0, eps);
        gpu.barrier();
        gpu.rec_rmsnorm(cmd, s.rms_in2, hidden, 1, hidden, 0, w2, 0, eps);
        gpu.barrier();
        // folded input transforms H(D x), prism block 256 on width 2304
        gpu.record_fwht_block(cmd, s.fold0, hidden / 256, 256, false);
        gpu.barrier();
        gpu.record_fwht_block(cmd, s.fold1, hidden / 256, 256, false);
        gpu.barrier();
        gpu.record_fwht_block(cmd, s.fold2, hidden / 256, 256, false);
        gpu.barrier();
        // Q, K, V, R projections (Q3_K, folded weights; R shares fold in0)
        gpu.rec_q3k_gemv(cmd, s.q_q, lw.q, hidden, qdim);
        gpu.barrier();
        gpu.rec_q3k_gemv(cmd, s.q_k, lw.k, hidden, kv_dim);
        gpu.barrier();
        gpu.rec_q3k_gemv(cmd, s.q_v, lw.v, hidden, kv_dim);
        gpu.barrier();
        gpu.rec_q3k_gemv(cmd, s.q_r, lw.rel, hidden, n_rel * n_heads);
        gpu.barrier();
        // dynamic K/V conv taps on full layers (BF16 projections of the normalized inputs)
        if !is_swa {
            gpu.rec_gemv_bf16(cmd, s.g_kdyn, lw.k_conv_proj, hidden, 4 * n_kv);
            gpu.barrier();
            gpu.rec_gemv_bf16(cmd, s.g_vdyn, lw.v_conv_proj, hidden, 4 * n_kv);
            gpu.barrier();
        }
        // K/V short convolutions (per-slot state)
        gpu.rec_shortconv(
            cmd,
            s.conv_k,
            kv_dim,
            conv_base,
            head_dim,
            !is_swa,
            if is_swa { inv5 } else { inv9 },
            lw.k_conv,
        );
        gpu.barrier();
        gpu.rec_shortconv(
            cmd,
            s.conv_v,
            kv_dim,
            conv_base + kv_dim,
            head_dim,
            !is_swa,
            if is_swa { inv5 } else { inv9 },
            lw.v_conv,
        );
        gpu.barrier();
        // clips / per-head V RMSNorm / full-layer tau scaling
        gpu.rec_clip(cmd, s.clip_q, n_heads, head_dim, 0, self.ik.f_qk_clip, tau, eps, lw.q_clip);
        gpu.barrier();
        gpu.rec_clip(cmd, s.clip_k, n_kv, head_dim, 1, self.ik.f_qk_clip, 1.0, eps, 0);
        gpu.barrier();
        gpu.rec_clip(cmd, s.clip_v, n_kv, head_dim, 2, 0.0, 1.0, eps, 0);
        gpu.barrier();
        gpu.rec_clip(
            cmd,
            s.clip_r,
            n_heads,
            n_rel,
            0,
            self.ik.f_relative_clip,
            tau,
            eps,
            lw.rel_clip,
        );
        gpu.barrier();
        // append this token's K/V rows to the slot history (device -> device copy)
        let row_off = (slot * cap + pos) * kv_dim;
        gpu.rec_axpy(cmd, s.cp_kconv_kbig, kv_dim, 1.0, true, 0, row_off);
        gpu.barrier();
        gpu.rec_axpy(cmd, s.cp_vconv_vbig, kv_dim, 1.0, true, 0, row_off);
        gpu.barrier();
        // attention sinks (BF16, not folded) + GQA attention with relative bias
        gpu.rec_gemv_bf16(cmd, s.g_sink, lw.sink, hidden, n_heads);
        gpu.barrier();
        let n_keys = pos + 1;
        if n_keys > FEMTO_MAX_KEYS {
            return Err(format!(
                "femto GPU: position {pos} needs {n_keys} keys > shared tile limit {FEMTO_MAX_KEYS}"
            ));
        }
        let window = self.ik.swa_window;
        let first_key = if is_swa && n_keys > window { n_keys - window } else { 0 };
        gpu.rec_attn(
            cmd,
            s.attn,
            n_heads,
            group,
            n_rel,
            extent,
            first_key,
            n_keys,
            kv_dim,
            attn_scale,
            slot * cap * kv_dim,
            slot * cap * kv_dim,
            lw.rel_bias,
        );
        gpu.barrier();
        // output gate: attn * sigmoid(attn_gate . in0)
        gpu.rec_q3k_gemv(cmd, s.q_gate, lw.gate, hidden, qdim);
        gpu.barrier();
        gpu.rec_gate(cmd, s.gate, qdim);
        gpu.barrier();
        // output projection: fold gated (block 1024 on width 3072) -> Q3_K -> attn post-conv
        gpu.record_fwht_block(cmd, s.fold_g, qdim / 1024, 1024, false);
        gpu.barrier();
        gpu.rec_q3k_gemv(cmd, s.q_out, lw.out, qdim, hidden);
        gpu.barrier();
        gpu.rec_shortconv(
            cmd,
            s.conv_a,
            hidden,
            conv_base + 2 * kv_dim,
            head_dim,
            false,
            inv5,
            lw.attn_post_conv,
        );
        gpu.barrier();
        // residual / block bank (block-start layers push inpSA and drop attn residual)
        let block_size = self.ik.attn_res_block_size;
        if ip % block_size == 0 {
            if (*block_count as usize) >= FEMTO_MAX_BLOCKS {
                return Err("femto GPU: residual block bank overflow".into());
            }
            gpu.rec_axpy(cmd, s.cp_inp_blocks, hidden, 1.0, true, 0, *block_count * hidden);
            gpu.barrier();
            *block_count += 1;
            gpu.rec_axpy(cmd, s.cp_attn_cur, hidden, 1.0, true, 0, 0);
            gpu.barrier();
        } else {
            gpu.rec_axpy(cmd, s.cp_inp_cur, hidden, 1.0, true, 0, 0);
            gpu.barrier();
            gpu.rec_add(cmd, s.add_attn, hidden);
            gpu.barrier();
        }
        // FFN: ffn_inp = cur; depth mix over the bank, optional loop control, norm
        gpu.rec_axpy(cmd, s.cp_cur_ffn_inp, hidden, 1.0, true, 0, 0);
        gpu.barrier();
        gpu.rec_mix(
            cmd,
            s.mix_cur,
            *block_count,
            hidden,
            1e-6,
            self.inv_sqrt_hidden,
            lw.ffn_res_q,
            1,
        );
        gpu.barrier();
        gpu.rec_axpy(cmd, s.cp_mixout_ffn_cur, hidden, 1.0, true, 0, 0);
        gpu.barrier();
        if messages {
            self.record_ctrl(cmd, lw, 3);
        }
        gpu.rec_rmsnorm(cmd, s.rms_ffn, hidden, 1, hidden, 0, lw.ffn_norm, 0, eps);
        gpu.barrier();
        // folded MoE input (block 256) + router projection + top-8 select
        gpu.record_fwht_block(cmd, s.fold_moe, hidden / 256, 256, false);
        gpu.barrier();
        gpu.rec_gemv_f32(cmd, s.g_router, lw.router, hidden, n_exp);
        gpu.barrier();
        gpu.rec_router(
            cmd,
            s.router,
            n_exp,
            k_used,
            self.ik.expert_weights_scale,
            lw.exp_probs_b,
        );
        gpu.barrier();
        // submit phase 1 and read the router result (8 ids + 8 weights)
        let t_rec1 = t_start.elapsed();
        gpu.submit();
        let t_sub1 = t_start.elapsed();
        // Round 132: direct map read of the host-visible meta buffer (no
        // staging copy / transfer submission).
        let meta = gpu.read_f32_host(&a.meta, 16)?;
        let t_meta = t_start.elapsed();
        let k = k_used as usize;
        let mut ids: Vec<usize> = Vec::with_capacity(k);
        let mut ws: Vec<f32> = Vec::with_capacity(k);
        for i in 0..k {
            ids.push(meta[i].to_bits() as usize);
            ws.push(meta[8 + i]);
        }
        // round 131: resolve the 8 routed experts through the VRAM slice cache;
        // only misses are streamed from the mmap into their cache slots.
        let gu_per = self.gu_per;
        let dn_per = self.dn_per;
        let keys: Vec<ExpertKey> = ids.iter().map(|&e| (phys, e as u32)).collect();
        let (plan_slots, misses, hit_count) = {
            let mut cache = self.expert_cache.borrow_mut();
            let p = cache.plan(&keys);
            (p.slots, p.misses, p.hits)
        };
        if !misses.is_empty() {
            // Round 136: pread the missed slices straight from the GGUF file
            // into the staging buffers (no mmap page faults / user copy).
            let mut regions: Vec<(&Buffer, u64, u64, usize)> = Vec::with_capacity(2 * misses.len());
            let mut bytes = 0u64;
            for &(cache_slot, (_, e)) in &misses {
                let e = e as usize;
                let (pool, local) = if cache_slot < EXPERT_POOL_SPLIT {
                    (&self.expert_pool, cache_slot)
                } else {
                    (&self.expert_pool2, cache_slot - EXPERT_POOL_SPLIT)
                };
                let base = (local * self.expert_stride) as u64;
                regions.push((
                    pool,
                    base,
                    lw.gu_file_off + (e * gu_per) as u64,
                    gu_per,
                ));
                regions.push((
                    pool,
                    base + self.expert_dn_off as u64,
                    lw.dn_file_off + (e * dn_per) as u64,
                    dn_per,
                ));
                bytes += (gu_per + dn_per) as u64;
            }
            gpu.upload_file_regions(&self.src_file, &regions)?;
            self.expert_cache.borrow_mut().note_upload(misses.len(), bytes);
        }
        let t_upload = t_start.elapsed();
        let _ = a;

        // ================= phase 2: MoE experts + FFN post-conv + residual =================
        // Round 136: stage-wise fused MoE — one dispatch per stage for all 8
        // experts (was 8 x 5 dispatches + 40 barriers):
        //   gu gemv8 -> situ8 -> fwht32 (8*nff) -> down gemv8 -> sum8.
        gpu.begin();
        {
            let k = k_used.min(8) as usize;
            let mut bases = [0u32; 8];
            let mut bases_dn = [0u32; 8];
            let mut w8 = [0.0f32; 8];
            for t in 0..k {
                bases[t] = self.slot_word_off(plan_slots[t], 0);
                bases_dn[t] = self.slot_word_off(plan_slots[t], self.expert_dn_off);
                w8[t] = ws[t];
            }
            gpu.rec_ptq8(cmd, s.ptq_gu8, &bases, hidden, 2 * nff, k as u32, 0, 2 * nff);
            gpu.barrier();
            gpu.rec_situ8(cmd, s.situ8, nff, k as u32, self.ik.situ_beta, self.ik.situ_linear_beta);
            gpu.barrier();
            gpu.record_fwht32(cmd, s.fwht32_h, k as u32 * (nff / 32), false);
            gpu.barrier();
            gpu.rec_ptq8(cmd, s.ptq_down8, &bases_dn, nff, hidden, k as u32, nff / 4, hidden);
            gpu.barrier();
            gpu.rec_sum8(cmd, s.sum8, &w8, hidden, hidden, k as u32);
            gpu.barrier();
        }
        // FFN post-conv (static) + residual: cur = ffn_inp + ffn_post
        gpu.rec_shortconv(
            cmd,
            s.conv_f,
            hidden,
            conv_base + 2 * kv_dim + hidden,
            head_dim,
            false,
            inv5,
            lw.ffn_post_conv,
        );
        gpu.barrier();
        gpu.rec_axpy(cmd, s.cp_ffn_inp_cur, hidden, 1.0, true, 0, 0);
        gpu.barrier();
        gpu.rec_add(cmd, s.add_ffn, hidden);
        gpu.barrier();
        // Round-132 pipelining: keep this phase-2 command buffer open and
        // unsubmitted. The next `layer()` call appends its phase-1 recording to
        // it and submits both together (`sub1` includes this phase-2 GPU time);
        // `forward` flushes it before bank copies / the output head.
        self.pending_phase2.set(true);
        if trace {
            let t_end = t_start.elapsed();
            eprintln!(
                "[femto_gpu] trace slot {slot:2} ip {ip:2}: rec1={:.1} sub1={:.1} meta={:.1} upload={:.1} rec2={:.1} host_total={:.1} ms (slice hit {hit_count}/{k})",
                t_rec1.as_secs_f64() * 1000.0,
                (t_sub1 - t_rec1).as_secs_f64() * 1000.0,
                (t_meta - t_sub1).as_secs_f64() * 1000.0,
                (t_upload - t_meta).as_secs_f64() * 1000.0,
                (t_end - t_upload).as_secs_f64() * 1000.0,
                t_end.as_secs_f64() * 1000.0
            );
        }
        Ok(())
    }

    /// Submit a phase-2 command buffer left open by the last `layer()` call.
    fn flush_phase2(&self) {
        if self.pending_phase2.get() {
            self.gpu.submit();
            self.pending_phase2.set(false);
        }
    }

    /// One full token forward (no state mutation; `step` advances `pos`).
    fn forward(&self, token: u32) -> Result<Vec<f32>, String> {
        let gpu = &self.gpu;
        let a = &self.arena;
        let s = &self.sets;
        let hidden = self.cfg.hidden;
        let eps = self.cfg.rms_eps;
        let n_phys = self.ik.n_phys_layers as usize;
        let start = self.ik.loop_start as usize;
        let end = self.ik.loop_end as usize;
        let passes = self.ik.loop_count.max(1) as usize;
        if token >= self.ik.vocab_padded {
            return Err(format!("femto GPU: token {token} >= padded vocab {}", self.ik.vocab_padded));
        }
        let t_tok = std::time::Instant::now();
        let tok_trace = std::env::var("INF_FEMTO_GPU_TRACE")
            .map(|v| v != "0")
            .unwrap_or(false);
        // ---- embedding: latent Q3_K row -> inverse FWHT D(H z) -> norm ----
        if let Some(row) = self.image_row(self.pos) {
            // Pre-projected vision row: bypass token embedding and its
            // text-only `token_embd_norm`, loading directly into `a.cur`.
            let bytes = unsafe {
                std::slice::from_raw_parts(row.as_ptr() as *const u8, row.len() * 4)
            };
            gpu.upload_regions(&[(&a.cur, 0, bytes)])?;
        } else {
            gpu.begin();
            let cmd = gpu.cmd();
            gpu.rec_q3k_row(
                cmd,
                s.q3k_row,
                self.w.token_embd + token * self.emb_row_bytes,
                hidden / 256,
            );
            gpu.barrier();
            gpu.record_fwht_block(cmd, s.embed_inv, hidden / 256, 256, true);
            gpu.barrier();
            gpu.rec_rmsnorm(cmd, s.rms_emb, hidden, 1, hidden, 0, self.w.tok_norm, 0, eps);
            gpu.barrier();
            gpu.submit();
        }
        let t_emb = t_tok.elapsed();
        self.pending_phase2.set(false);
        let mut block_count = 0u32;
        // ---- prelude layers 0..start ----
        // Round-132 pipelining: `layer` appends phase 1 to the currently open
        // command buffer and leaves its phase 2 open for the next layer, so one
        // submit covers phase2(i) + phase1(i+1).
        if start.min(n_phys) > 0 {
            gpu.begin();
            for il in 0..start.min(n_phys) {
                self.layer(il as u32, il as u32, &mut block_count, false, 0)?;
            }
        }
        let prelude_blocks_n = block_count;
        // save prelude output + bank for the loop passes
        self.flush_phase2();
        gpu.begin();
        let cmd2 = gpu.cmd();
        gpu.rec_axpy(cmd2, s.cp_cur_prelude_out, hidden, 1.0, true, 0, 0);
        gpu.barrier();
        if prelude_blocks_n > 0 {
            gpu.rec_axpy(
                cmd2,
                s.cp_blocks_prelude_blocks,
                prelude_blocks_n * hidden,
                1.0,
                true,
                0,
                0,
            );
            gpu.barrier();
        }
        gpu.submit();
        // ---- loop core: passes x [start, end) ----
        if end > start && passes > 0 {
            for pass in 0..passes {
                let mut msg_bank_blocks = 0u32;
                if pass > 0 {
                    // bank = blocks[prelude_blocks_n + 1 ..]; bank_out = previous pass output
                    let bank_n = block_count.saturating_sub(prelude_blocks_n + 1);
                    self.flush_phase2();
                    gpu.begin();
                    let cmd2 = gpu.cmd();
                    if bank_n > 0 {
                        gpu.rec_axpy(
                            cmd2,
                            s.cp_blocks_bank,
                            bank_n * hidden,
                            1.0,
                            true,
                            (prelude_blocks_n + 1) * hidden,
                            0,
                        );
                        gpu.barrier();
                    }
                    gpu.rec_axpy(cmd2, s.cp_cur_bank_out, hidden, 1.0, true, 0, 0);
                    gpu.barrier();
                    gpu.rec_axpy(cmd2, s.cp_prelude_out_cur, hidden, 1.0, true, 0, 0);
                    gpu.barrier();
                    if prelude_blocks_n > 0 {
                        gpu.rec_axpy(
                            cmd2,
                            s.cp_prelude_blocks_blocks,
                            prelude_blocks_n * hidden,
                            1.0,
                            true,
                            0,
                            0,
                        );
                        gpu.barrier();
                    }
                    gpu.submit();
                    block_count = prelude_blocks_n;
                    msg_bank_blocks = bank_n;
                }
                gpu.begin();
                for ip in start..end {
                    let slot = if pass == 0 {
                        ip
                    } else {
                        n_phys + (pass - 1) * (end - start) + (ip - start)
                    };
                    self.layer(
                        slot as u32,
                        ip as u32,
                        &mut block_count,
                        pass > 0,
                        msg_bank_blocks,
                    )?;
                }
            }
        }
        // ---- postlude ----
        let post_start = end.max(start);
        if post_start < n_phys {
            self.flush_phase2();
            gpu.begin();
            for il in post_start..n_phys {
                self.layer(il as u32, il as u32, &mut block_count, false, 0)?;
            }
        }
        // ---- output: depth mix -> norm -> folded head -> softcap ----
        let t_layers = t_tok.elapsed();
        self.flush_phase2();
        gpu.begin();
        let cmd3 = gpu.cmd();
        gpu.rec_mix(
            cmd3,
            s.mix_cur,
            block_count,
            hidden,
            1e-6,
            self.inv_sqrt_hidden,
            self.w.out_q,
            1,
        );
        gpu.barrier();
        gpu.rec_rmsnorm(cmd3, s.rms_out, hidden, 1, hidden, 0, self.w.out_norm, 0, eps);
        gpu.barrier();
        gpu.record_fwht_block(cmd3, s.fold_out, hidden / 256, 256, false);
        gpu.barrier();
        let voc = self.ik.vocab_unpadded;
        gpu.rec_q3k_gemv(cmd3, s.q_head, self.w.output, hidden, voc);
        gpu.barrier();
        let cap = self.ik.final_logit_softcap;
        if cap != 0.0 {
            gpu.rec_softcap(cmd3, s.softcap, voc, cap);
            gpu.barrier();
        }
        gpu.submit();
        let t_head = t_tok.elapsed();
        let logits = gpu.read_f32_host(&a.logits, voc as usize)?;
        if tok_trace {
            let t_read = t_tok.elapsed();
            eprintln!(
                "[femto_gpu] token trace: emb={:.2} layers={:.2} out+head={:.2} read={:.2} total={:.2} ms (pos {})",
                t_emb.as_secs_f64() * 1000.0,
                (t_layers - t_emb).as_secs_f64() * 1000.0,
                (t_head - t_layers).as_secs_f64() * 1000.0,
                (t_read - t_head).as_secs_f64() * 1000.0,
                t_read.as_secs_f64() * 1000.0,
                self.pos
            );
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::femto_prism::{HadamardFold, fwht_in_place};
    use inferdna2_gguf::{dequantize_row, f32_to_f16};
    use inferdna2_model::{ModelConfig, PrismConfig};
    use std::collections::HashMap;
    use std::time::Instant;

    /// Non-ignored, CPU-only unit test for the round-131 expert-slice LRU
    /// policy (the GPU tests below are `#[ignore]`).
    #[test]
    fn expert_cache_lru_policy() {
        let mut c = ExpertCache::new(8);
        let a: Vec<ExpertKey> = (0..8).map(|e| (6u32, e)).collect();
        // Cold visit: 8 misses, 8 distinct slots, 8 slices uploaded.
        let p = c.plan(&a);
        assert_eq!(p.hits, 0);
        assert_eq!(p.misses.len(), 8);
        let mut s = p.slots.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 8);
        c.note_upload(p.misses.len(), 8 * 1024);
        // Same visit again: all hits, no upload.
        let p = c.plan(&a);
        assert_eq!(p.hits, 8);
        assert!(p.misses.is_empty());
        assert_eq!(p.slots, (0..8).collect::<Vec<_>>());
        // Touch A0..A3 (MRU), then 4 new keys evict the 4 LRU A4..A7.
        let p = c.plan(&a[..4]);
        assert_eq!(p.hits, 4);
        let b: Vec<ExpertKey> = (0..4).map(|e| (7u32, e)).collect();
        let p = c.plan(&b);
        assert_eq!(p.hits, 0);
        assert_eq!(p.misses.len(), 4);
        c.note_upload(p.misses.len(), 0);
        // A: 4 hits (A0..A3 survived), 4 misses (A4..A7), evicting B.
        let p = c.plan(&a);
        assert_eq!(p.hits, 4);
        assert_eq!(p.misses.len(), 4);
        c.note_upload(p.misses.len(), 0);
        // Duplicate key inside one visit reuses its slot and counts as a hit.
        let d = vec![a[0], a[0], (9u32, 1)];
        let p = c.plan(&d);
        assert_eq!(p.slots[0], p.slots[1]);
        assert_eq!(p.hits, 2);
        assert_eq!(p.misses.len(), 1);
        c.note_upload(p.misses.len(), 0);
        let st = c.stats();
        assert_eq!(st.visits, 6);
        assert_eq!(st.upload_slices, 8 + 4 + 4 + 1);
        assert_eq!(st.upload_bytes, 8 * 1024);
        assert_eq!(st.hits + st.misses, 8 + 8 + 4 + 4 + 8 + 3);
        assert!(st.evictions >= 8, "evictions={}", st.evictions);
        // A full visit of 8 new keys always gets 8 distinct slots.
        let e: Vec<ExpertKey> = (0..8).map(|e| (10u32, e)).collect();
        let p = c.plan(&e);
        assert_eq!(p.hits, 0);
        let mut s = p.slots.clone();
        s.sort_unstable();
        s.dedup();
        assert_eq!(s.len(), 8);
        // Same keys on a 16-slot cache: no evictions after the cold fill.
        let mut big = ExpertCache::new(16);
        let x: Vec<ExpertKey> = (0..8).map(|e| (0u32, e)).collect();
        let y: Vec<ExpertKey> = (0..8).map(|e| (1u32, e)).collect();
        assert_eq!(big.plan(&x).misses.len(), 8);
        assert_eq!(big.plan(&y).misses.len(), 8);
        assert_eq!(big.plan(&x).hits, 8);
        assert_eq!(big.plan(&y).hits, 8);
        assert_eq!(big.stats().evictions, 0);
        assert_eq!(big.stats().hits, 16);
        assert_eq!(big.stats().misses, 16);
    }

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let v = ((*seed >> 33) as u32) as f32 / u32::MAX as f32;
        v * 2.0 - 1.0
    }

    fn next_trit(seed: &mut u64) -> i8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (((*seed >> 33) % 3) as i8) - 1
    }

    /// Reference PTQ1_0 packer mirroring `quantize_row_ptq1_0_ref` /
    /// `inferdna2_gguf`'s test packer. `trits[i]` in -1/0/+1, `d` = block amax.
    fn pack_ptq1_0(trits: &[i8; 128], d: f32) -> Vec<u8> {
        let mut b = vec![0u8; 28];
        let d_h = f32_to_f16(d);
        b[26..28].copy_from_slice(&d_h.to_le_bytes());
        let q = |vals: &[i8]| -> u8 {
            let mut acc = 0u32;
            for &v in vals {
                acc = acc * 3 + (v as i32 + 1) as u32;
            }
            ((acc * 256 + 242) / 243) as u8
        };
        for m in 0..16 {
            let vals: Vec<i8> = (0..5).map(|n| trits[m + n * 16]).collect();
            b[m] = q(&vals);
        }
        for m in 0..8 {
            let vals: Vec<i8> = (0..5).map(|n| trits[80 + m + n * 8]).collect();
            b[16 + m] = q(&vals);
        }
        for h in 0..2 {
            let mut acc = 0u32;
            for m in 0..4 {
                acc = acc * 3 + (trits[120 + h + 2 * m] as i32 + 1) as u32;
            }
            acc *= 3;
            b[24 + h] = ((acc * 256 + 242) / 243) as u8;
        }
        b
    }

    /// Random ternary matrix in PTQ1_0 layout; block scales cycle through
    /// `d_pool` (each value is exact in f16).
    fn pack_matrix(in_dim: usize, out_dim: usize, seed: u64, d_pool: &[f32]) -> Vec<u8> {
        assert_eq!(in_dim % 128, 0);
        let nblocks = in_dim / 128;
        let mut out = Vec::with_capacity(out_dim * nblocks * 28);
        let mut st = seed;
        for o in 0..out_dim {
            for b in 0..nblocks {
                let mut trits = [0i8; 128];
                for t in trits.iter_mut() {
                    *t = next_trit(&mut st);
                }
                let d = d_pool[(o * nblocks + b) % d_pool.len()];
                out.extend_from_slice(&pack_ptq1_0(&trits, d));
            }
        }
        out
    }

    /// CPU reference GEMV: dequantize each row with the gguf/`femto_cpu`
    /// `matvec_raw` path (`dequantize_row` + f32 dot), same element order.
    fn cpu_gemv_ptq1_0(w: &[u8], in_dim: usize, out_dim: usize, x: &[f32]) -> Vec<f32> {
        assert_eq!(in_dim % 128, 0);
        let row_bytes = in_dim / 128 * 28;
        assert!(w.len() >= out_dim * row_bytes);
        let mut scratch = vec![0f32; in_dim];
        let mut out = vec![0f32; out_dim];
        for o in 0..out_dim {
            let row = &w[o * row_bytes..(o + 1) * row_bytes];
            dequantize_row(GgmlType::PTQ1_0, row, &mut scratch).expect("dequantize_row");
            let mut s = 0f32;
            for i in 0..in_dim {
                s += scratch[i] * x[i];
            }
            out[o] = s;
        }
        out
    }

    /// `(max abs error, max abs error / max |ref|, max |ref|)`.
    fn errors(got: &[f32], want: &[f32]) -> (f32, f32, f32) {
        assert_eq!(got.len(), want.len());
        let mut ma = 0f32;
        let mut mm = 0f32;
        for (g, w) in got.iter().zip(want.iter()) {
            let d = (g - w).abs();
            ma = ma.max(d);
            mm = mm.max(w.abs());
        }
        (ma, ma / mm.max(1e-12), mm)
    }

    fn bits_eq(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b.iter())
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }

    /// Prism config with explicit +/-1 signs for every width and one folded
    /// weight block size (mirrors `femto_prism` test helper).
    fn make_prism(blocks: &[(&str, u32)], widths: &[u32], block: u32) -> PrismConfig {
        let mut signs = HashMap::new();
        for &width in widths {
            let v: Vec<f32> = (0..width as usize)
                .map(|i| if (i * 7 + 3) % 5 < 2 { -1.0 } else { 1.0 })
                .collect();
            signs.insert(width, v);
        }
        let mut weight_blocks = HashMap::new();
        for (name, b) in blocks {
            weight_blocks.insert(name.to_string(), *b);
        }
        PrismConfig {
            version: 1,
            tied_output: false,
            block_size: block,
            transform: "normalized-sylvester-walsh-hadamard".into(),
            axis: "input-last-dimension".into(),
            sign_mode: "explicit".into(),
            signs,
            weight_blocks,
            inverse_blocks: HashMap::new(),
        }
    }

    #[test]
    fn ptq1_0_row_bytes_rules() {
        assert_eq!(ptq1_0_row_bytes(128).unwrap(), 28);
        assert_eq!(ptq1_0_row_bytes(1152).unwrap(), 252);
        assert_eq!(ptq1_0_row_bytes(2304).unwrap(), 504);
        assert_eq!(ptq1_0_row_bytes(3072).unwrap(), 672);
        assert!(ptq1_0_row_bytes(0).is_err());
        assert!(ptq1_0_row_bytes(100).is_err());
        // 28 bytes = 7 u32 words: every block/row start is 4-byte aligned.
        assert_eq!(PTQ1_0_BLOCK_BYTES, PTQ1_0_BLOCK_WORDS * 4);
        // Row bytes are always word-aligned.
        for in_dim in [128u32, 256, 384, 1152, 2304, 4224] {
            assert_eq!(ptq1_0_row_bytes(in_dim).unwrap() % 4, 0);
        }
    }

    /// Synthetic PTQ1_0 GEMV vs CPU: bit-exact for integer x on f16-exact
    /// power-of-two block scales (all products/sums are exact in f32, so
    /// accumulation order cannot change the result), and within tight f32
    /// tolerance for random fractional x (asserted: max abs <= 2e-4 and
    /// max_abs/max|ref| <= 5e-6; measured <= 5.4e-5 / 6.6e-7). Shapes cover
    /// single-block, multiple blocks, the femto expert dims, and >32 blocks
    /// (lane stride loop).
    #[test]
    #[ignore]
    fn gpu_ptq1_0_gemv_synthetic() {
        let gpu = FemtoGpu::new().expect("Vulkan");
        eprintln!("[femto_gpu] device: {}", gpu.device_name());

        // (in_dim, out_dim): 1 block, 2 blocks, 9 blocks (ffn_down), 18 blocks
        // (ffn_gate_up), 33 blocks (exercises the b += 32 lane stride).
        let shapes = [
            (128usize, 1usize),
            (128, 7),
            (256, 5),
            (1152, 17),
            (2304, 24),
            (4224, 9),
        ];
        let d_exact = [0.125f32, 0.25, 0.375, 0.5, 1.0, 2.0];

        for (si, (in_dim, out_dim)) in shapes.into_iter().enumerate() {
            let w = pack_matrix(in_dim, out_dim, 0x9e37_79b9u64 + si as u64, &d_exact);
            // (a) integer x in {-1,0,1,2}: expect bit-exact equality.
            let x_int: Vec<f32> = (0..in_dim)
                .map(|i| ((i * 5 + 1) % 4) as f32 - 1.0)
                .collect();
            let want = cpu_gemv_ptq1_0(&w, in_dim, out_dim, &x_int);
            let got = gpu
                .gemv_full(&w, in_dim as u32, out_dim as u32, &x_int)
                .expect("gemv_full int");
            let (ma, _, mm) = errors(&got, &want);
            let exact = bits_eq(&got, &want);
            eprintln!(
                "[femto_gpu] gemv synthetic int {in_dim}x{out_dim}: exact={exact} max_abs={ma:.3e} max|ref|={mm:.3e}"
            );
            assert!(
                exact,
                "PTQ1_0 GEMV (integer x) {in_dim}x{out_dim} not bit-exact: max_abs={ma:.3e}"
            );

            // (b) random fractional x: f32 accumulation-order tolerance.
            let mut st = 0x1234_5678u64 + si as u64;
            let x: Vec<f32> = (0..in_dim).map(|_| lcg(&mut st)).collect();
            let want = cpu_gemv_ptq1_0(&w, in_dim, out_dim, &x);
            let got = gpu
                .gemv_full(&w, in_dim as u32, out_dim as u32, &x)
                .expect("gemv_full rand");
            let (ma, mr, mm) = errors(&got, &want);
            eprintln!(
                "[femto_gpu] gemv synthetic rand {in_dim}x{out_dim}: max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e}"
            );
            assert!(
                ma <= 2e-4 && mr <= 5e-6,
                "PTQ1_0 GEMV (random x) {in_dim}x{out_dim} error: max_abs={ma:.3e} max_rel={mr:.3e}"
            );
        }

        // Low-level path: non-zero word offset (prefix in W) and explicit
        // begin/record/submit/readback, matching a future expert-slice call
        // into a resident tensor buffer (`w_word_off = byte_off / 4`).
        let in_dim = 256usize;
        let out_dim = 2usize;
        let w = pack_matrix(in_dim, out_dim, 0xdead_beef, &[0.25, 0.5, 1.0]);
        let mut prefixed = vec![0u8; 3 * 4];
        prefixed.extend_from_slice(&w);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| ((i * 3 + 1) % 5) as f32 - 2.0)
            .collect();
        let want = cpu_gemv_ptq1_0(&w, in_dim, out_dim, &x);
        let wb = gpu.upload(&prefixed).expect("upload w");
        let xb = gpu.upload_f32(&x).expect("upload x");
        let ob = gpu.alloc_f32(out_dim).expect("alloc o");
        let set = gpu.gemv_set(&wb, &xb, &ob);
        gpu.begin();
        gpu.record_gemv(gpu.cmd(), set, 3, in_dim as u32, out_dim as u32);
        gpu.submit();
        let got = gpu.read_f32(&ob, out_dim).expect("read o");
        let exact = bits_eq(&got, &want);
        eprintln!("[femto_gpu] gemv word_offset=3: exact={exact}");
        assert!(
            exact,
            "PTQ1_0 GEMV with w_word_off=3 not bit-exact: {got:?} vs {want:?}"
        );
    }

    /// 32-wide FWHT (subgroup) and generic 32/256/1024 FWHT vs
    /// `HadamardFold::transform` / `inverse` for random vectors and random
    /// +/-1 signs: forward `H(D x)` and inverse `D(H z)`. Also checks the raw
    /// `fwht_in_place * 1/sqrt(block)` relation. Expected bit-exact (same
    /// butterfly order and same f32 scale bits as the CPU reference).
    #[test]
    #[ignore]
    fn gpu_fwht_matches_cpu() {
        let gpu = FemtoGpu::new().expect("Vulkan");
        eprintln!("[femto_gpu] device: {}", gpu.device_name());

        // (width, block): femto widths 1152 (ffn_down), 2304 (hidden), 3072
        // (attn_output input), plus 32/256/1024 exact block-width cases.
        let cases = [
            (32usize, 32u32),
            (1152, 32),
            (2304, 32),
            (256, 256),
            (2304, 256),
            (3072, 256),
            (1024, 1024),
            (3072, 1024),
        ];
        for (ci, (width, block)) in cases.into_iter().enumerate() {
            let prism = make_prism(&[("w", block)], &[width as u32], block);
            let fold = HadamardFold::for_weight(&prism, "w", width as u32)
                .expect("fold")
                .expect("folded");
            let signs = &fold.signs;

            let mut st = 0x0bad_f00du64 + ci as u64 * 17;
            let x: Vec<f32> = (0..width).map(|_| lcg(&mut st) * 3.0).collect();
            let z: Vec<f32> = (0..width).map(|_| lcg(&mut st) * 0.5).collect();
            // `inverse` input is independent random z (not H(D x)).
            let mut x_cpu = vec![0f32; width];
            fold.transform(&x, &mut x_cpu).expect("cpu transform");
            let mut z_cpu = vec![0f32; width];
            fold.inverse(&z, &mut z_cpu).expect("cpu inverse");

            let (xf, zi) = if block == 32 {
                // Fast subgroup kernel.
                let a = gpu.fwht32_full(&x, signs, false).expect("gpu fwht32 fwd");
                let b = gpu.fwht32_full(&z, signs, true).expect("gpu fwht32 inv");
                // Generic shared-memory kernel cross-check at block 32.
                let c = gpu
                    .fwht_block_full(&x, signs, 32, false)
                    .expect("gpu block32 fwd");
                let d = gpu
                    .fwht_block_full(&z, signs, 32, true)
                    .expect("gpu block32 inv");
                assert!(
                    bits_eq(&a, &c) && bits_eq(&b, &d),
                    "fwht32 vs fwht_block disagree at width {width}"
                );
                (a, b)
            } else {
                let a = gpu
                    .fwht_full(&x, signs, block, false)
                    .expect("gpu fwht fwd");
                let b = gpu.fwht_full(&z, signs, block, true).expect("gpu fwht inv");
                (a, b)
            };

            let (fma, fmr, _) = errors(&xf, &x_cpu);
            let (ima, imr, _) = errors(&zi, &z_cpu);
            let fexact = bits_eq(&xf, &x_cpu);
            let iexact = bits_eq(&zi, &z_cpu);
            eprintln!(
                "[femto_gpu] fwht32/block width={width} block={block}: fwd exact={fexact} max_abs={fma:.3e} max_rel={fmr:.3e}; inv exact={iexact} max_abs={ima:.3e} max_rel={imr:.3e}"
            );
            assert!(
                fexact,
                "FWHT forward width={width} block={block} not bit-exact: max_abs={fma:.3e}"
            );
            assert!(
                iexact,
                "FWHT inverse width={width} block={block} not bit-exact: max_abs={ima:.3e}"
            );

            // Raw `fwht_in_place` relation with all +1 signs.
            let ones = vec![1.0f32; width];
            let mut raw_cpu = x.clone();
            for chunk in raw_cpu.chunks_mut(block as usize) {
                fwht_in_place(chunk);
                let s = fwht_scale(block);
                for v in chunk.iter_mut() {
                    *v *= s;
                }
            }
            let raw_gpu = if block == 32 {
                gpu.fwht32_full(&x, &ones, false).expect("gpu raw fwht32")
            } else {
                gpu.fwht_full(&x, &ones, block, false)
                    .expect("gpu raw fwht")
            };
            let (rma, _, _) = errors(&raw_gpu, &raw_cpu);
            let rexact = bits_eq(&raw_gpu, &raw_cpu);
            eprintln!(
                "[femto_gpu] fwht_in_place relation width={width} block={block}: exact={rexact} max_abs={rma:.3e}"
            );
            assert!(
                rexact,
                "FWHT vs fwht_in_place width={width} block={block} not bit-exact: max_abs={rma:.3e}"
            );
        }
    }

    /// Real femto weights: `ffn_gate_up_exps` (in=2304, out=2304, prism block
    /// 256 on input) and `ffn_down_exps` (in=1152, out=2304, prism block 32 on
    /// input) for prelude layer 0, loop core layers 6/17 and postlude layer 23
    /// with experts 7/3/0/127 (incl. edge experts 0 and 127). Runs the exact
    /// phase-2 per-expert sequence `x' = H(D x)` on the GPU, then PTQ1_0 GEMV
    /// on the GPU, and compares to the CPU reference
    /// (`HadamardFold::transform` + `dequantize_row` dot). Uses the GGUF's own
    /// prism metadata (signs, per-weight block) and raw tensor bytes; no
    /// changes to femto_cpu. Asserted: GPU fold bit-exact vs CPU; GEMV
    /// max abs <= 2e-5 and max_abs/max|ref| <= 1e-5 (measured ~2e-6 / ~1e-6:
    /// pure f32 accumulation-order noise, since the fold is bit-exact).
    #[test]
    #[ignore]
    fn gpu_femto_real_weights() {
        let path = std::env::var("INF_FEMTO_GGUF")
            .unwrap_or_else(|_| r"S:\qwen4\femto-mini-1.0_26B.gguf".to_string());
        if !std::path::Path::new(&path).exists() {
            eprintln!("[femto_gpu] SKIP real-weights test: {path} not found");
            return;
        }
        let g = inferdna2_gguf::Gguf::open(&path).expect("open femto gguf");
        let cfg = ModelConfig::from_gguf(&g).expect("model config");
        let prism = cfg.prism.as_ref().expect("prism.hadamard metadata");
        let gpu = FemtoGpu::new().expect("Vulkan");
        eprintln!(
            "[femto_gpu] device: {} | model: {}",
            gpu.device_name(),
            g.get_str("general.architecture").unwrap_or("?")
        );

        // Prelude (0), loop core (6, 17) and postlude (23) layers; experts
        // 7, 3, 0 and 127 (edge indices included).
        let pairs: [(u32, usize); 4] = [(0, 7), (6, 3), (17, 0), (23, 127)];
        let mut worst_abs = 0f32;
        let mut worst_rel = 0f32;
        for (pi, (layer, expert)) in pairs.into_iter().enumerate() {
            for (ti, name) in ["ffn_gate_up_exps.weight", "ffn_down_exps.weight"]
                .into_iter()
                .enumerate()
            {
                let tname = format!("blk.{layer}.{name}");
                let t = g.tensor(&tname).expect("tensor");
                assert_eq!(t.dims.len(), 3, "{tname} dims {:?}", t.dims);
                assert_eq!(t.ty, GgmlType::PTQ1_0, "{tname} type {}", t.ty.name());
                let in_dim = t.dims[0] as usize;
                let out_dim = t.dims[1] as usize;
                let n_exp = t.dims[2] as usize;
                assert!(expert < n_exp, "{tname} has {n_exp} experts");
                let block = prism.weight_block(&tname).expect("weight block");
                assert_eq!(
                    block,
                    if name.starts_with("ffn_gate_up") {
                        256
                    } else {
                        32
                    },
                    "{tname} prism block"
                );

                let fold = HadamardFold::for_weight(prism, &tname, in_dim as u32)
                    .expect("fold")
                    .expect("folded weight");
                assert_eq!(fold.signs.len(), in_dim);

                // Realistic activation scale (RMS-normalized hidden ~ unit
                // variance), fresh per (layer, expert, tensor).
                let mut st =
                    0x5eed_0000u64 + pi as u64 * 0x10001 + ti as u64 * 0x101 + expert as u64;
                let x: Vec<f32> = (0..in_dim).map(|_| lcg(&mut st)).collect();
                let mut x_fold_cpu = vec![0f32; in_dim];
                fold.transform(&x, &mut x_fold_cpu).expect("cpu fold");

                let row_bytes = in_dim / 128 * 28;
                let per_expert = out_dim * row_bytes;
                let data = g.tensor_bytes(&tname).expect("tensor bytes");
                assert!(data.len() >= (expert + 1) * per_expert);
                let slice = &data[expert * per_expert..(expert + 1) * per_expert];
                assert_eq!(slice.len(), per_expert);

                // CPU reference: folded activation + dequantized f32 dot.
                let want = cpu_gemv_ptq1_0(slice, in_dim, out_dim, &x_fold_cpu);

                // GPU: input fold (FWHT) first, then PTQ1_0 GEMV reading the
                // GPU-folded activation buffer.
                let xb = gpu.upload_f32(&x).expect("upload x");
                let sb = gpu.upload_f32(&fold.signs).expect("upload signs");
                let xfb = gpu.alloc_f32(in_dim).expect("alloc x_fold");
                let fold_set = if block == 32 {
                    gpu.fwht32_set(&xb, &sb, &xfb)
                } else {
                    gpu.fwht_block_set(&xb, &sb, &xfb)
                };
                gpu.begin();
                if block == 32 {
                    gpu.record_fwht32(gpu.cmd(), fold_set, (in_dim / 32) as u32, false);
                } else {
                    gpu.record_fwht_block(
                        gpu.cmd(),
                        fold_set,
                        (in_dim / block as usize) as u32,
                        block,
                        false,
                    );
                }
                gpu.submit();
                let x_fold_gpu = gpu.read_f32(&xfb, in_dim).expect("read x_fold");
                let (fma, _, _) = errors(&x_fold_gpu, &x_fold_cpu);
                let fexact = bits_eq(&x_fold_gpu, &x_fold_cpu);
                assert!(
                    fexact,
                    "{tname} expert {expert} GPU fold not bit-exact vs CPU: max_abs={fma:.3e}"
                );

                let wb = gpu.upload(slice).expect("upload expert weights");
                let ob = gpu.alloc_f32(out_dim).expect("alloc out");
                let gemv_set = gpu.gemv_set(&wb, &xfb, &ob);
                gpu.gemv(gemv_set, 0, in_dim as u32, out_dim as u32)
                    .expect("gemv");
                let got = gpu.read_f32(&ob, out_dim).expect("read out");

                let (ma, mr, mm) = errors(&got, &want);
                // Isolate GEMV from fold: the fold is bit-exact, so the CPU
                // reference on the GPU-folded x must match to the same level.
                let want_gpu_fold = cpu_gemv_ptq1_0(slice, in_dim, out_dim, &x_fold_gpu);
                let (ga, gr, _) = errors(&got, &want_gpu_fold);
                worst_abs = worst_abs.max(ma);
                worst_rel = worst_rel.max(mr);
                eprintln!(
                    "[femto_gpu] {tname} expert {expert:3}: fold exact={fexact} | gemv vs CPU: max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e} | same-x max_abs={ga:.3e} max_rel={gr:.3e}"
                );
                // Same-x is the pure GEMV f32 accumulation-order error; the
                // full reference adds nothing because the fold is bit-exact.
                assert!(
                    ga <= 2e-5 && gr <= 1e-5,
                    "{tname} expert {expert} real-weight GEMV same-x error: max_abs={ga:.3e} max_rel={gr:.3e}"
                );
                assert!(
                    ma <= 2e-5 && mr <= 1e-5,
                    "{tname} expert {expert} real-weight GEMV vs CPU error: max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e}"
                );

                // Buffers are device-owned for the lifetime of the test; the
                // Vulkan device is destroyed when `gpu` drops at test end.
                let _ = (xb, sb, xfb, wb, ob);
            }
        }
        eprintln!(
            "[femto_gpu] real-weights validation done: {}/{} layer/expert pairs, worst max_abs={worst_abs:.3e} max_rel={worst_rel:.3e}",
            pairs.len(),
            2 * pairs.len()
        );
    }

    // ------------------------------------------------ femto forward op refs

    fn f32_tensor(g: &Gguf, name: &str) -> Vec<f32> {
        let d = g.tensor_bytes(name).expect("tensor bytes");
        d.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    fn cpu_rms_norm(x: &[f32], w: Option<&[f32]>, eps: f32) -> Vec<f32> {
        let n = x.len();
        let sum: f32 = x.iter().map(|v| v * v).sum();
        let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
        (0..n)
            .map(|i| x[i] * scale * w.map_or(1.0, |w| w[i]))
            .collect()
    }

    fn cpu_clip(x: &mut [f32], scale: Option<&[f32]>, heads: usize, dim: usize, t: f32) {
        for h in 0..heads {
            let base = h * dim;
            let mut norm2 = 0f32;
            for d in 0..dim {
                if let Some(s) = scale {
                    x[base + d] *= s[base + d];
                }
                norm2 += x[base + d] * x[base + d];
            }
            let norm = norm2.sqrt();
            if norm > t {
                let f = t / norm;
                for d in 0..dim {
                    x[base + d] *= f;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_convolve(
        cur: &[f32],
        weight: &[f32],
        state: &mut [f32],
        offset: usize,
        channels: usize,
        dynamic: &[f32],
        head_dim: usize,
    ) -> Vec<f32> {
        let ndyn = !dynamic.is_empty();
        let inv = 1.0f32 / (((if ndyn { 2 } else { 1 }) * 4 + 1) as f32).sqrt();
        let mut out = vec![0f32; channels];
        for c in 0..channels {
            let si = (offset + c) * 3;
            let (r0, r1, r2, r3) = (state[si], state[si + 1], state[si + 2], cur[c]);
            let w = &weight[c * 4..c * 4 + 4];
            let mut acc = cur[c] + w[0] * r0 + w[1] * r1 + w[2] * r2 + w[3] * r3;
            if ndyn {
                let h = c / head_dim;
                acc += dynamic[4 * h] * r3
                    + dynamic[4 * h + 1] * r2
                    + dynamic[4 * h + 2] * r1
                    + dynamic[4 * h + 3] * r0;
            }
            state[si] = r1;
            state[si + 1] = r2;
            state[si + 2] = r3;
            out[c] = acc * inv;
        }
        out
    }

    fn cpu_mix(
        blocks: &[Vec<f32>],
        cur: &[f32],
        queries: &[Vec<f32>],
        hidden: usize,
    ) -> Vec<Vec<f32>> {
        let mut states: Vec<Vec<f32>> = Vec::new();
        for b in blocks.iter().rev() {
            states.push(cpu_rms_norm(b, None, 1e-6));
        }
        states.push(cpu_rms_norm(cur, None, 1e-6));
        let inv_sqrt = 1.0f32 / (hidden as f32).sqrt();
        let mut out = Vec::new();
        for q in queries {
            let mut sc: Vec<f32> = states
                .iter()
                .map(|s| {
                    let d: f32 = s.iter().zip(q.iter()).map(|(a, b)| a * b).sum();
                    d * inv_sqrt
                })
                .collect();
            let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut den = 0f32;
            for s in sc.iter_mut() {
                *s = (*s - m).exp();
                den += *s;
            }
            let mut o = vec![0f32; hidden];
            for (s, &w) in states.iter().zip(sc.iter()) {
                let w = w / den;
                for i in 0..hidden {
                    o[i] += w * s[i];
                }
            }
            out.push(o);
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn cpu_attn(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        r: &[f32],
        sink: &[f32],
        relb: &[f32],
        n_heads: usize,
        n_kv: usize,
        n_rel: usize,
        extent: usize,
        pos: usize,
        first_key: usize,
    ) -> Vec<f32> {
        let head_dim = 128usize;
        let kv_dim = n_kv * head_dim;
        let group = n_heads / n_kv;
        let n_keys = pos + 1;
        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let mut out = vec![0f32; n_heads * head_dim];
        for h in 0..n_heads {
            let kh = h / group;
            let mut logits = Vec::new();
            for kpos in first_key..n_keys {
                let dist = pos - kpos;
                let idx = if dist < extent { dist } else { extent };
                let mut rel = 0f32;
                if idx < extent {
                    for rr in 0..n_rel {
                        rel += relb[idx * n_rel + rr] * r[h * n_rel + rr];
                    }
                }
                let kk = &k[kpos * kv_dim + kh * head_dim..kpos * kv_dim + (kh + 1) * head_dim];
                let qh = &q[h * head_dim..(h + 1) * head_dim];
                let dot: f32 = (0..head_dim).map(|d| qh[d] * kk[d]).sum();
                logits.push(dot * scale + rel - sink[h]);
            }
            let mut m = 0f32;
            for &l in &logits {
                m = m.max(l);
            }
            let mut den = (-m).exp();
            let mut exps = Vec::new();
            for &l in &logits {
                let e = (l - m).exp();
                den += e;
                exps.push(e);
            }
            let inv = 1.0 / den;
            for (j, kpos) in (first_key..n_keys).enumerate() {
                let w = exps[j] * inv;
                let vv = &v[kpos * kv_dim + kh * head_dim..kpos * kv_dim + (kh + 1) * head_dim];
                for d in 0..head_dim {
                    out[h * head_dim + d] += w * vv[d];
                }
            }
        }
        out
    }

    fn cpu_situ(g: f32, u: f32, beta: f32, lb: f32) -> f32 {
        let sig = if g >= 0.0 {
            1.0 / (1.0 + (-g).exp())
        } else {
            let e = g.exp();
            e / (1.0 + e)
        };
        let a = beta * (g / beta).tanh() * sig;
        let b = if lb > 0.0 { lb * (u / lb).tanh() } else { u };
        a * b
    }

    fn cpu_moe_select(
        logits: &[f32],
        bias: &[f32],
        k: usize,
        route_scale: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let probs: Vec<f32> = logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect();
        let mut sel: Vec<usize> = (0..probs.len()).collect();
        let score = |e: usize| probs[e] + bias.get(e).copied().unwrap_or(0.0);
        sel.sort_by(|&a, &b| {
            score(b)
                .partial_cmp(&score(a))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let top: Vec<usize> = sel.into_iter().take(k).collect();
        let mut ws: Vec<f32> = top.iter().map(|&e| probs[e]).collect();
        let sum: f32 = ws.iter().sum();
        for w in ws.iter_mut() {
            *w *= route_scale / (sum + 1e-20);
        }
        (top, ws)
    }

    fn cpu_q3k_matvec(data: &[u8], in_dim: usize, out_dim: usize, x: &[f32]) -> Vec<f32> {
        let row_bytes = in_dim / 256 * 110;
        let mut scratch = vec![0f32; in_dim];
        let mut out = vec![0f32; out_dim];
        for o in 0..out_dim {
            dequantize_row(
                GgmlType::Q3_K,
                &data[o * row_bytes..(o + 1) * row_bytes],
                &mut scratch,
            )
            .expect("dequant q3k");
            let mut s = 0f32;
            for i in 0..in_dim {
                s += scratch[i] * x[i];
            }
            out[o] = s;
        }
        out
    }

    fn report(name: &str, got: &[f32], want: &[f32], tol_abs: f32, tol_rel: f32) {
        let (ma, mr, mm) = errors(got, want);
        eprintln!(
            "[femto_gpu] op {name}: max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e} exact={}",
            bits_eq(got, want)
        );
        assert!(
            ma <= tol_abs && mr <= tol_rel,
            "{name}: max_abs={ma:.3e} (tol {tol_abs:.1e}) max_rel={mr:.3e} (tol {tol_rel:.1e})"
        );
    }

    /// Round-130 forward-op validation against CPU references on real femto
    /// weights: RMSNorm (weighted/unweighted), head clips (Q/K/V/R + tau),
    /// shortconv (static + dynamic, multi-step state), depth mix, GQA
    /// attention (relative bias, sink, SWA first_key, zero-row beyond extent),
    /// SiTU, sigmoid router top-8, F32/BF16 matvecs, Q3_K GEMV + row dequant
    /// (embedding latent + inverse FWHT), control MLP (2 norms + 3 F32 GEMVs +
    /// tanh gates), axpy/gate/softcap. Run with:
    /// `cargo test --release -p inferdna2-engine femto_gpu::tests::gpu_femto_ops -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_femto_ops_matches_cpu() {
        let path = std::env::var("INF_FEMTO_GGUF")
            .unwrap_or_else(|_| r"S:\qwen4\femto-mini-1.0_26B.gguf".to_string());
        if !std::path::Path::new(&path).exists() {
            eprintln!("[femto_gpu] SKIP ops test: {path} not found");
            return;
        }
        let g = Gguf::open(&path).expect("open femto gguf");
        let cfg = ModelConfig::from_gguf(&g).expect("model config");
        let ik = cfg.inkling2.clone().expect("inkling2");
        let prism = cfg.prism.clone().expect("prism");
        let gpu = FemtoGpu::new().expect("Vulkan");
        let hidden = 2304usize;
        let eps = cfg.rms_eps;
        let mut st = 0x130_0001u64;
        let rnd = |n: usize, st: &mut u64| -> Vec<f32> { (0..n).map(|_| lcg(st)).collect() };

        // ---- RMSNorm: weighted (real attn_q_inp_norm) + unweighted ----
        {
            let x = rnd(hidden, &mut st);
            let w = f32_tensor(&g, "blk.5.attn_q_inp_norm.weight");
            let xb = gpu.upload_f32(&x).unwrap();
            let wb = gpu.upload_f32(&w).unwrap();
            let ones = gpu.upload_f32(&vec![1.0f32; hidden]).unwrap();
            let ob = gpu.alloc_f32(hidden).unwrap();
            let set = gpu.set(&gpu.rmsnorm, &[(&xb, 0), (&wb, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_rmsnorm(gpu.cmd(), set, hidden as u32, 1, hidden as u32, 0, 0, 0, eps);
            gpu.submit();
            let got = gpu.read_f32(&ob, hidden).unwrap();
            let want = cpu_rms_norm(&x, Some(&w), eps);
            report("rmsnorm weighted 2304", &got, &want, 2e-5, 2e-5);
            let set1 = gpu.set(&gpu.rmsnorm, &[(&xb, 0), (&ones, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_rmsnorm(gpu.cmd(), set1, hidden as u32, 1, hidden as u32, 0, 0, 0, 1e-6);
            gpu.submit();
            let got = gpu.read_f32(&ob, hidden).unwrap();
            let want = cpu_rms_norm(&x, None, 1e-6);
            report("rmsnorm unweighted 2304", &got, &want, 2e-5, 2e-5);
        }

        // ---- clips: Q (scale+clip+tau), K (clip), V (rms), R (scale+clip+tau) ----
        {
            let q_clip = f32_tensor(&g, "blk.5.attn_q_clip.weight");
            let rel_clip = f32_tensor(&g, "blk.5.attn_rel_clip.weight");
            let qk = ik.f_qk_clip;
            let rc = ik.f_relative_clip;
            let tau = 1.0f32 + ik.f_log_scale_alpha * ((3000.0f32 / ik.n_log_scale_floor as f32).max(1.0)).ln();
            // Q: 24 heads x 128
            let mut q = rnd(24 * 128, &mut st);
            let qb = gpu.upload_f32(&q).unwrap();
            // prefix 5 floats to exercise the s_off push constant
            let mut qc_pref = vec![0f32; 5];
            qc_pref.extend_from_slice(&q_clip);
            let sb = gpu.upload_f32(&qc_pref).unwrap();
            let set = gpu.set(&gpu.clip, &[(&qb, 0), (&sb, 0)]);
            gpu.begin();
            gpu.rec_clip(gpu.cmd(), set, 24, 128, 0, qk, tau, eps, 5);
            gpu.submit();
            let got = gpu.read_f32(&qb, 24 * 128).unwrap();
            cpu_clip(&mut q, Some(&q_clip), 24, 128, qk);
            for v in q.iter_mut() {
                *v *= tau;
            }
            report("clip Q scale+clip+tau", &got, &q, 2e-5, 2e-5);
            // K: 8 heads x 128, no scale, tau=1
            let mut k = rnd(8 * 128, &mut st);
            let kb = gpu.upload_f32(&k).unwrap();
            let dummy = gpu.upload_f32(&[0f32; 4]).unwrap();
            let set = gpu.set(&gpu.clip, &[(&kb, 0), (&dummy, 0)]);
            gpu.begin();
            gpu.rec_clip(gpu.cmd(), set, 8, 128, 1, qk, 1.0, eps, 0);
            gpu.submit();
            let got = gpu.read_f32(&kb, 8 * 128).unwrap();
            cpu_clip(&mut k, None, 8, 128, qk);
            report("clip K no-scale", &got, &k, 2e-5, 2e-5);
            // V: 8 heads x 128 per-head RMSNorm
            let v = rnd(8 * 128, &mut st);
            let vb = gpu.upload_f32(&v).unwrap();
            let set = gpu.set(&gpu.clip, &[(&vb, 0), (&dummy, 0)]);
            gpu.begin();
            gpu.rec_clip(gpu.cmd(), set, 8, 128, 2, 0.0, 1.0, eps, 0);
            gpu.submit();
            let got = gpu.read_f32(&vb, 8 * 128).unwrap();
            let want: Vec<f32> = (0..8)
                .flat_map(|h| cpu_rms_norm(&v[h * 128..(h + 1) * 128], None, eps))
                .collect();
            report("clip V per-head rms", &got, &want, 2e-5, 2e-5);
            // R: 24 heads x 16, scale rel_clip, clip, tau
            let mut r = rnd(24 * 16, &mut st);
            let rb = gpu.upload_f32(&r).unwrap();
            let mut rc_pref = vec![0f32; 9];
            rc_pref.extend_from_slice(&rel_clip);
            let rcb = gpu.upload_f32(&rc_pref).unwrap();
            let set = gpu.set(&gpu.clip, &[(&rb, 0), (&rcb, 0)]);
            gpu.begin();
            gpu.rec_clip(gpu.cmd(), set, 24, 16, 0, rc, tau, eps, 9);
            gpu.submit();
            let got = gpu.read_f32(&rb, 24 * 16).unwrap();
            cpu_clip(&mut r, Some(&rel_clip), 24, 16, rc);
            for v in r.iter_mut() {
                *v *= tau;
            }
            report("clip R scale+clip+tau", &got, &r, 2e-5, 2e-5);
        }

        // ---- shortconv: static + dynamic, 5 steps with persistent state ----
        {
            let w = f32_tensor(&g, "blk.5.attn_k_conv.weight"); // [4, 1024]
            let nch = 1024usize;
            let heads = 8usize;
            let dynv = rnd(4 * heads, &mut st);
            // prefix 8 floats to exercise the w_off push constant
            let mut w_pref = vec![0f32; 8];
            w_pref.extend_from_slice(&w);
            let wb = gpu.upload_f32(&w_pref).unwrap();
            let dynb = gpu.upload_f32(&dynv).unwrap();
            let outb = gpu.alloc_f32(nch).unwrap();
            // state covers 3 channel ranges; put the target at offset 1024.
            let mut state_cpu = vec![0f32; 6656 * 3];
            let stateb = gpu.upload_f32(&state_cpu).unwrap();
            let curb = gpu.alloc_f32(nch).unwrap();
            let set = gpu.set(
                &gpu.shortconv,
                &[(&curb, 0), (&wb, 0), (&stateb, 0), (&dynb, 0), (&outb, 0)],
            );
            let mut worst = 0f32;
            for t in 0..5 {
                let cur: Vec<f32> = (0..nch).map(|i| ((t * 7 + i) as f32 * 0.001).sin()).collect();
                gpu.upload_regions(&[(&curb, 0, unsafe {
                    std::slice::from_raw_parts(cur.as_ptr() as *const u8, nch * 4)
                })])
                .unwrap();
                gpu.begin();
                gpu.rec_shortconv(gpu.cmd(), set, nch as u32, 1024, 128, true, 1.0 / 3.0, 8);
                gpu.submit();
                let got = gpu.read_f32(&outb, nch).unwrap();
                let want = cpu_convolve(&cur, &w, &mut state_cpu, 1024, nch, &dynv, 128);
                let (ma, _, _) = errors(&got, &want);
                worst = worst.max(ma);
            }
            let state_got = gpu.read_f32(&stateb, 6656 * 3).unwrap();
            let (sma, _, _) = errors(&state_got, &state_cpu);
            eprintln!("[femto_gpu] op shortconv dynamic 5 steps: worst out max_abs={worst:.3e}, state max_abs={sma:.3e}");
            assert!(worst <= 2e-5 && sma <= 1e-5, "shortconv dynamic: out {worst:.3e} state {sma:.3e}");
            // static: fresh state at offset 2048, 3 steps
            let mut state_cpu2 = vec![0f32; 6656 * 3];
            let stateb2 = gpu.upload_f32(&state_cpu2).unwrap();
            let set2 = gpu.set(
                &gpu.shortconv,
                &[(&curb, 0), (&wb, 0), (&stateb2, 0), (&dynb, 0), (&outb, 0)],
            );
            let mut worst2 = 0f32;
            for t in 0..3 {
                let cur: Vec<f32> = (0..nch).map(|i| ((t * 5 + i) as f32 * 0.003).cos()).collect();
                gpu.upload_regions(&[(&curb, 0, unsafe {
                    std::slice::from_raw_parts(cur.as_ptr() as *const u8, nch * 4)
                })])
                .unwrap();
                gpu.begin();
                gpu.rec_shortconv(gpu.cmd(), set2, nch as u32, 2048, 128, false, 1.0 / 5.0f32.sqrt(), 8);
                gpu.submit();
                let got = gpu.read_f32(&outb, nch).unwrap();
                let want = cpu_convolve(&cur, &w, &mut state_cpu2, 2048, nch, &[], 128);
                let (ma, _, _) = errors(&got, &want);
                worst2 = worst2.max(ma);
            }
            eprintln!("[femto_gpu] op shortconv static 3 steps: worst out max_abs={worst2:.3e}");
            assert!(worst2 <= 2e-5, "shortconv static: {worst2:.3e}");
        }

        // ---- depth mix: 3 blocks + cur, 3 queries (real attn_res_query) ----
        {
            let qw = f32_tensor(&g, "blk.5.attn_res_query.weight"); // [3, 2304]
            let n_blocks = 3usize;
            let nq = 3usize;
            let blocks: Vec<Vec<f32>> = (0..n_blocks).map(|_| rnd(hidden, &mut st)).collect();
            let cur = rnd(hidden, &mut st);
            let bflat: Vec<f32> = blocks.concat();
            let queries: Vec<Vec<f32>> = (0..nq).map(|j| qw[j * hidden..(j + 1) * hidden].to_vec()).collect();
            let bb = gpu.upload_f32(&bflat).unwrap();
            let cb = gpu.upload_f32(&cur).unwrap();
            // prefix 3 floats to exercise the q_off push constant
            let mut qw_pref = vec![0f32; 3];
            qw_pref.extend_from_slice(&qw);
            let qb = gpu.upload_f32(&qw_pref).unwrap();
            let ob = gpu.alloc_f32(nq * hidden).unwrap();
            let set = gpu.set(&gpu.mix, &[(&bb, 0), (&cb, 0), (&qb, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_mix(gpu.cmd(), set, n_blocks as u32, hidden as u32, 1e-6, 1.0 / (hidden as f32).sqrt(), 3, nq as u32);
            gpu.submit();
            let got = gpu.read_f32(&ob, nq * hidden).unwrap();
            let want: Vec<f32> = cpu_mix(&blocks, &cur, &queries, hidden).concat();
            report("depth mix 3 blocks x 3 queries", &got, &want, 2e-5, 2e-5);
            // empty blocks: single state, output = norm(cur)
            let set0 = gpu.set(&gpu.mix, &[(&bb, 0), (&cb, 0), (&qb, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_mix(gpu.cmd(), set0, 0, hidden as u32, 1e-6, 1.0 / (hidden as f32).sqrt(), 3, 1);
            gpu.submit();
            let got = gpu.read_f32(&ob, hidden).unwrap();
            let want = cpu_rms_norm(&cur, None, 1e-6);
            report("depth mix empty blocks", &got, &want, 2e-5, 2e-5);
        }

        // ---- attention: synthetic K/V history, relative bias + sink + SWA ----
        {
            let n_heads = 24usize;
            let n_kv = 8usize;
            let n_rel = 16usize;
            let pos = 6usize;
            let n_keys = pos + 1;
            let kv_dim = n_kv * 128;
            let q = rnd(n_heads * 128, &mut st);
            let k = rnd(n_keys * kv_dim, &mut st);
            let v = rnd(n_keys * kv_dim, &mut st);
            let r = rnd(n_heads * n_rel, &mut st);
            let sink = rnd(n_heads, &mut st);
            let extent = 4usize; // exercises the dist >= extent zero-row path
            let relb = rnd(n_rel * extent, &mut st);
            let qb = gpu.upload_f32(&q).unwrap();
            let kb = gpu.upload_f32(&k).unwrap();
            let vb = gpu.upload_f32(&v).unwrap();
            let rb = gpu.upload_f32(&r).unwrap();
            let sb = gpu.upload_f32(&sink).unwrap();
            let relbb = gpu.upload_f32(&relb).unwrap();
            let ob = gpu.alloc_f32(n_heads * 128).unwrap();
            let set = gpu.set(
                &gpu.attn,
                &[(&qb, 0), (&kb, 0), (&vb, 0), (&rb, 0), (&sb, 0), (&relbb, 0), (&ob, 0)],
            );
            for (label, first_key) in [("full first_key=0", 0usize), ("swa first_key=3", 3usize)] {
                gpu.begin();
                gpu.rec_attn(
                    gpu.cmd(), set, n_heads as u32, 3, n_rel as u32, extent as u32,
                    first_key as u32, n_keys as u32, kv_dim as u32,
                    1.0 / (128f32).sqrt(), 0, 0, 0,
                );
                gpu.submit();
                let got = gpu.read_f32(&ob, n_heads * 128).unwrap();
                let want = cpu_attn(&q, &k, &v, &r, &sink, &relb, n_heads, n_kv, n_rel, extent, pos, first_key);
                report(&format!("attention {label}"), &got, &want, 3e-5, 3e-5);
            }
        }

        // ---- SiTU, axpy, gate, softcap ----
        {
            let nff = 1152usize;
            let gu = rnd(2 * nff, &mut st);
            let gu_pos: Vec<f32> = gu.iter().map(|v| v.abs() * 0.7).collect();
            let gu_mix: Vec<f32> = gu.iter().map(|v| v * 8.0).collect();
            let beta = ik.situ_beta;
            let lb = ik.situ_linear_beta;
            let gub = gpu.upload_f32(&gu_mix).unwrap();
            let hb = gpu.alloc_f32(nff).unwrap();
            let set = gpu.set(&gpu.situ, &[(&gub, 0), (&hb, 0)]);
            gpu.begin();
            gpu.rec_situ(gpu.cmd(), set, nff as u32, beta, lb);
            gpu.submit();
            let got = gpu.read_f32(&hb, nff).unwrap();
            let want: Vec<f32> = (0..nff).map(|i| cpu_situ(gu_mix[i], gu_mix[nff + i], beta, lb)).collect();
            report("situ 1152", &got, &want, 2e-5, 2e-5);
            let _ = (gu, gu_pos);

            // axpy: init copy, accumulate, offsets in a larger buffer
            let a = rnd(100, &mut st);
            let b = rnd(100, &mut st);
            let ab = gpu.upload_f32(&a).unwrap();
            let bb = gpu.upload_f32(&b).unwrap();
            let set = gpu.set(&gpu.axpy, &[(&ab, 0), (&bb, 0)]);
            gpu.begin();
            gpu.rec_axpy(gpu.cmd(), set, 40, 1.0, true, 10, 20); // b[20..60] = a[10..50]
            gpu.barrier();
            gpu.rec_axpy(gpu.cmd(), set, 40, 0.5, false, 0, 20); // b[20..60] += 0.5*a[0..40]
            gpu.submit();
            let got = gpu.read_f32(&bb, 100).unwrap();
            let mut want = b.clone();
            for i in 0..40 {
                want[20 + i] = a[10 + i] + 0.5 * a[i];
            }
            report("axpy init+accumulate offsets", &got, &want, 1e-6, 1e-6);

            // gate: attn * sigmoid(gate)
            let att = rnd(3072, &mut st);
            let gw = rnd(3072, &mut st);
            let atb = gpu.upload_f32(&att).unwrap();
            let gwb = gpu.upload_f32(&gw).unwrap();
            let gob = gpu.alloc_f32(3072).unwrap();
            let set = gpu.set(&gpu.gate, &[(&atb, 0), (&gwb, 0), (&gob, 0)]);
            gpu.begin();
            gpu.rec_gate(gpu.cmd(), set, 3072);
            gpu.submit();
            let got = gpu.read_f32(&gob, 3072).unwrap();
            let want: Vec<f32> = (0..3072)
                .map(|i| att[i] / (1.0 + (-gw[i]).exp()))
                .collect();
            report("gate sigmoid 3072", &got, &want, 2e-6, 2e-6);

            // softcap
            let cap = ik.final_logit_softcap;
            let x = rnd(1000, &mut st);
            let xb = gpu.upload_f32(&x).unwrap();
            let set = gpu.set(&gpu.softcap, &[(&xb, 0)]);
            gpu.begin();
            gpu.rec_softcap(gpu.cmd(), set, 1000, cap);
            gpu.submit();
            let got = gpu.read_f32(&xb, 1000).unwrap();
            let want: Vec<f32> = x.iter().map(|&v| cap * (v / cap).tanh()).collect();
            report("softcap 1000", &got, &want, 2e-5, 2e-5);
        }

        // ---- router top-8 (real exp_probs_b) ----
        {
            let bias = f32_tensor(&g, "blk.0.exp_probs_b.bias");
            let logits: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.37).sin() * 3.0 + if i == 5 || i == 77 { 1.0 } else { 0.0 }).collect();
            let lb = gpu.upload_f32(&logits).unwrap();
            // prefix 7 floats to exercise the b_off push constant
            let mut bias_pref = vec![0f32; 7];
            bias_pref.extend_from_slice(&bias);
            let bb = gpu.upload_f32(&bias_pref).unwrap();
            let meta = gpu.alloc_f32(16).unwrap();
            let set = gpu.set(&gpu.router, &[(&lb, 0), (&bb, 0), (&meta, 0)]);
            gpu.begin();
            gpu.rec_router(gpu.cmd(), set, 128, 8, ik.expert_weights_scale, 7);
            gpu.submit();
            let got = gpu.read_f32(&meta, 16).unwrap();
            let ids: Vec<usize> = (0..8).map(|i| got[i].to_bits() as usize).collect();
            let ws: Vec<f32> = (0..8).map(|i| got[8 + i]).collect();
            let (wids, wws) = cpu_moe_select(&logits, &bias, 8, ik.expert_weights_scale);
            eprintln!("[femto_gpu] op router: ids={ids:?}");
            assert_eq!(ids, wids, "router top-8 ids differ");
            report("router weights", &ws, &wws, 2e-6, 2e-6);
        }

        // ---- F32 GEMV: real router projection [2304, 128] ----
        {
            let w = f32_tensor(&g, "blk.0.ffn_gate_inp.weight");
            let x = rnd(hidden, &mut st);
            let wb = gpu.upload_f32(&w).unwrap();
            let xb = gpu.upload_f32(&x).unwrap();
            let ob = gpu.alloc_f32(128).unwrap();
            let set = gpu.set(&gpu.gemv_f32, &[(&wb, 0), (&xb, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_gemv_f32(gpu.cmd(), set, 0, hidden as u32, 128);
            gpu.submit();
            let got = gpu.read_f32(&ob, 128).unwrap();
            let want: Vec<f32> = (0..128)
                .map(|o| (0..hidden).map(|i| w[o * hidden + i] * x[i]).sum())
                .collect();
            report("gemv_f32 router 2304x128", &got, &want, 2e-4, 5e-5);
        }

        // ---- BF16 GEMV: real attn_sink_proj [2304, 24] and attn_k_conv_proj [2304, 32] ----
        {
            let x = rnd(hidden, &mut st);
            for (name, out_dim) in [("blk.0.attn_sink_proj.weight", 24usize), ("blk.5.attn_k_conv_proj.weight", 32usize)] {
                let raw = g.tensor_bytes(name).unwrap();
                let w: Vec<f32> = raw
                    .chunks_exact(2)
                    .map(|c| f32::from_bits((u16::from_le_bytes([c[0], c[1]]) as u32) << 16))
                    .collect();
                let wb = gpu.upload(raw).unwrap();
                let xb = gpu.upload_f32(&x).unwrap();
                let ob = gpu.alloc_f32(out_dim).unwrap();
                let set = gpu.set(&gpu.gemv_bf16, &[(&wb, 0), (&xb, 0), (&ob, 0)]);
                gpu.begin();
                gpu.rec_gemv_bf16(gpu.cmd(), set, 0, hidden as u32, out_dim as u32);
                gpu.submit();
                let got = gpu.read_f32(&ob, out_dim).unwrap();
                let want: Vec<f32> = (0..out_dim)
                    .map(|o| (0..hidden).map(|i| w[o * hidden + i] * x[i]).sum())
                    .collect();
                report(&format!("gemv_bf16 {name} 2304x{out_dim}"), &got, &want, 2e-4, 5e-5);
            }
        }

        // ---- Q3_K GEMV: real attn_q [2304, 3072] and head tail rows ----
        {
            let raw = g.tensor_bytes("blk.0.attn_q.weight").unwrap();
            let x = rnd(hidden, &mut st);
            // 2-byte prefix: exercise a non-word-aligned w_byte_off
            let mut pref = vec![0u8; 2];
            pref.extend_from_slice(raw);
            let wb = gpu.upload(&pref).unwrap();
            let xb = gpu.upload_f32(&x).unwrap();
            let ob = gpu.alloc_f32(3072).unwrap();
            let set = gpu.set(&gpu.q3k_gemv, &[(&wb, 0), (&xb, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_q3k_gemv(gpu.cmd(), set, 2, hidden as u32, 3072);
            gpu.submit();
            let got = gpu.read_f32(&ob, 3072).unwrap();
            let want = cpu_q3k_matvec(raw, hidden, 3072, &x);
            report("q3k gemv attn_q 2304x3072", &got, &want, 2e-4, 5e-5);

            // head rows: first 16 and last 16 of output.weight (200058 rows of 990 B)
            let raw = g.tensor_bytes("output.weight").unwrap();
            let out_dim = ik.vocab_unpadded as usize;
            let row_bytes = hidden / 256 * 110;
            for (label, row0, nrows) in [("head first 16", 0usize, 16usize), ("head last 16", out_dim - 16, 16)] {
                let off = row0 * row_bytes;
                let wb = gpu.upload(&raw[off..off + nrows * row_bytes]).unwrap();
                let xb = gpu.upload_f32(&x).unwrap();
                let ob = gpu.alloc_f32(nrows).unwrap();
                let set = gpu.set(&gpu.q3k_gemv, &[(&wb, 0), (&xb, 0), (&ob, 0)]);
                gpu.begin();
                gpu.rec_q3k_gemv(gpu.cmd(), set, 0, hidden as u32, nrows as u32);
                gpu.submit();
                let got = gpu.read_f32(&ob, nrows).unwrap();
                let want = cpu_q3k_matvec(&raw[off..off + nrows * row_bytes], hidden, nrows, &x);
                report(&format!("q3k gemv {label}"), &got, &want, 2e-4, 5e-5);
            }
        }

        // ---- embedding: Q3_K row dequant + inverse FWHT + token_embd_norm ----
        {
            let raw = g.tensor_bytes("token_embd.weight").unwrap();
            let hidden = 2304usize;
            let row_bytes = hidden / 256 * 110;
            let token = 32269usize; // "Hello"
            let off = token * row_bytes;
            let wb = gpu.upload(raw).unwrap(); // whole table (199 MB) to check offsets
            let zb = gpu.alloc_f32(hidden).unwrap();
            let set = gpu.set(&gpu.q3k_row, &[(&wb, 0), (&zb, 0)]);
            gpu.begin();
            gpu.rec_q3k_row(gpu.cmd(), set, off as u32, (hidden / 256) as u32);
            gpu.submit();
            let got_z = gpu.read_f32(&zb, hidden).unwrap();
            let mut want_z = vec![0f32; hidden];
            dequantize_row(GgmlType::Q3_K, &raw[off..off + row_bytes], &mut want_z).unwrap();
            report("q3k row dequant token_embd[32269]", &got_z, &want_z, 1e-7, 1e-7);

            let inv = HadamardFold::for_inverse(&prism, "token_embd.weight", hidden as u32).unwrap().unwrap();
            let signs = gpu.upload_f32(&inv.signs).unwrap();
            let xib = gpu.alloc_f32(hidden).unwrap();
            let fset = gpu.set(&gpu.fwht_block, &[(&zb, 0), (&signs, 0), (&xib, 0)]);
            gpu.begin();
            gpu.record_fwht_block(gpu.cmd(), fset, (hidden / 256) as u32, 256, true);
            gpu.submit();
            let got_x = gpu.read_f32(&xib, hidden).unwrap();
            let mut want_x = vec![0f32; hidden];
            inv.inverse(&want_z, &mut want_x).unwrap();
            report("embedding inverse FWHT", &got_x, &want_x, 2e-6, 2e-6);
            // final embedding norm
            let tnorm = f32_tensor(&g, "token_embd_norm.weight");
            let wb2 = gpu.upload_f32(&tnorm).unwrap();
            let ob = gpu.alloc_f32(hidden).unwrap();
            let rset = gpu.set(&gpu.rmsnorm, &[(&xib, 0), (&wb2, 0), (&ob, 0)]);
            gpu.begin();
            gpu.rec_rmsnorm(gpu.cmd(), rset, hidden as u32, 1, hidden as u32, 0, 0, 0, eps);
            gpu.submit();
            let got = gpu.read_f32(&ob, hidden).unwrap();
            let want = cpu_rms_norm(&want_x, Some(&tnorm), eps);
            // max|ref| ~ 16.8: the shared rmsnorm kernel uses inversesqrt, so
            // the tolerance is relative (measured 2.3e-5 abs / 1.4e-6 rel).
            report("embedding norm", &got, &want, 5e-5, 2e-5);
        }

        // ---- control MLP: 2 unweighted norms + 3 F32 GEMVs + tanh gate apply ----
        {
            // real layer 6 (loop core) tensors, concatenated into one F32 weight buffer
            let dw = f32_tensor(&g, "blk.6.loop_q_ctrl_down.weight"); // [4608, 64]
            let gw = f32_tensor(&g, "blk.6.loop_q_ctrl_gain.weight"); // [64, 2304]
            let fw = f32_tensor(&g, "blk.6.loop_q_ctrl_forget.weight"); // [64, 2304]
            let down_off = 0usize;
            let gain_off = dw.len();
            let forget_off = gain_off + gw.len();
            let mut wbuf = Vec::new();
            wbuf.extend_from_slice(&dw);
            wbuf.extend_from_slice(&gw);
            wbuf.extend_from_slice(&fw);
            let wb = gpu.upload_f32(&wbuf).unwrap();
            let ones = gpu.upload_f32(&vec![1f32; hidden]).unwrap();
            let cur = rnd(hidden, &mut st);
            let msg = rnd(4 * hidden, &mut st);
            let j = 2usize; // msg row 2
            let curb = gpu.upload_f32(&cur).unwrap();
            let msgb = gpu.upload_f32(&msg).unwrap();
            let zb = gpu.alloc_f32(2 * hidden).unwrap();
            let db = gpu.alloc_f32(64).unwrap();
            let gb = gpu.alloc_f32(hidden).unwrap();
            let fb = gpu.alloc_f32(hidden).unwrap();
            let rms_a = gpu.set(&gpu.rmsnorm, &[(&curb, 0), (&ones, 0), (&zb, 0)]);
            let rms_b = gpu.set(&gpu.rmsnorm, &[(&msgb, 0), (&ones, 0), (&zb, 0)]);
            let g_down = gpu.set(&gpu.gemv_f32, &[(&wb, 0), (&zb, 0), (&db, 0)]);
            let g_gain = gpu.set(&gpu.gemv_f32, &[(&wb, 0), (&db, 0), (&gb, 0)]);
            let g_forget = gpu.set(&gpu.gemv_f32, &[(&wb, 0), (&db, 0), (&fb, 0)]);
            let cset = gpu.set(&gpu.ctrl_apply, &[(&curb, 0), (&gb, 0), (&fb, 0), (&msgb, 0)]);
            gpu.begin();
            gpu.rec_rmsnorm(gpu.cmd(), rms_a, hidden as u32, 1, hidden as u32, 0, 0, 0, 1e-6);
            gpu.barrier();
            gpu.rec_rmsnorm(gpu.cmd(), rms_b, hidden as u32, 1, hidden as u32, j as u32 * hidden as u32, 0, hidden as u32, 1e-6);
            gpu.barrier();
            gpu.rec_gemv_f32(gpu.cmd(), g_down, down_off as u32, 2 * hidden as u32, 64);
            gpu.barrier();
            gpu.rec_gemv_f32(gpu.cmd(), g_gain, gain_off as u32, 64, hidden as u32);
            gpu.barrier();
            gpu.rec_gemv_f32(gpu.cmd(), g_forget, forget_off as u32, 64, hidden as u32);
            gpu.barrier();
            gpu.rec_ctrl_apply(gpu.cmd(), cset, hidden as u32, j as u32 * hidden as u32);
            gpu.submit();
            let got = gpu.read_f32(&curb, hidden).unwrap();
            // CPU reference: femto_cpu::control
            let a = cpu_rms_norm(&cur, None, 1e-6);
            let b = cpu_rms_norm(&msg[j * hidden..(j + 1) * hidden], None, 1e-6);
            let mut z = Vec::new();
            z.extend_from_slice(&a);
            z.extend_from_slice(&b);
            let down: Vec<f32> = (0..64).map(|o| (0..2 * hidden).map(|i| dw[o * 2 * hidden + i] * z[i]).sum()).collect();
            let gain: Vec<f32> = (0..hidden).map(|o| (0..64).map(|i| gw[o * 64 + i] * down[i]).sum()).collect();
            let forget: Vec<f32> = (0..hidden).map(|o| (0..64).map(|i| fw[o * 64 + i] * down[i]).sum()).collect();
            let want: Vec<f32> = (0..hidden)
                .map(|i| cur[i] - forget[i].tanh() * cur[i] + gain[i].tanh() * msg[j * hidden + i])
                .collect();
            report("control MLP layer6 q (2 norms + 3 F32 GEMV + tanh gates)", &got, &want, 3e-4, 5e-5);
        }
    }

    /// Microbench: ms per PTQ1_0 GEMV (femto expert shapes + 2048x2048) and
    /// ms/us per FWHT (32/256/1024), plus the chained per-expert
    /// FOLD -> barrier -> GEMV unit. Reports both amortized-in-one-command-
    /// buffer and per-call submit+wait wall times. Warmup runs first; weights
    /// are synthetic PTQ1_0 at the real shapes (same bytes as real experts).
    #[test]
    #[ignore]
    fn gpu_femto_bench() {
        let gpu = FemtoGpu::new().expect("Vulkan");
        let f = gpu.features();
        eprintln!(
            "[femto_gpu] device: {} | int_dot={} f16={} int8={} cooperative_matrix={}",
            gpu.device_name(),
            f.shader_integer_dot_product,
            f.shader_float16,
            f.shader_int8,
            f.cooperative_matrix
        );

        // ---------------- PTQ1_0 GEMV ----------------
        for (label, in_dim, out_dim) in [
            ("gate_up(expert)", 2304u32, 2304u32),
            ("down(expert)   ", 1152, 2304),
            ("2048x2048      ", 2048, 2048),
        ] {
            let w = pack_matrix(in_dim as usize, out_dim as usize, 0xbbb1, &[0.25, 0.5, 1.0]);
            let mut st = 0x4242u64;
            let x: Vec<f32> = (0..in_dim as usize).map(|_| lcg(&mut st)).collect();
            let wb = gpu.upload(&w).expect("upload w");
            let xb = gpu.upload_f32(&x).expect("upload x");
            let ob = gpu.alloc_f32(out_dim as usize).expect("alloc o");
            let set = gpu.gemv_set(&wb, &xb, &ob);
            for _ in 0..5 {
                gpu.gemv(set, 0, in_dim, out_dim).expect("warmup");
            }
            let iters = 200u32;
            gpu.begin();
            for _ in 0..iters {
                gpu.record_gemv(gpu.cmd(), set, 0, in_dim, out_dim);
            }
            let t0 = Instant::now();
            gpu.submit();
            let batched_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let calls = 50u32;
            let t1 = Instant::now();
            for _ in 0..calls {
                gpu.gemv(set, 0, in_dim, out_dim).expect("call");
            }
            let call_ms = t1.elapsed().as_secs_f64() * 1000.0 / calls as f64;

            let bytes = out_dim as f64 * (in_dim as f64 / 128.0 * 28.0)
                + out_dim as f64 * 4.0
                + in_dim as f64 * 4.0;
            eprintln!(
                "[femto_gpu] gemv {label} in={in_dim} out={out_dim} ({:.2} MB): batched {:.4} ms/dispatch ({:.1} GB/s), per-call {:.4} ms",
                bytes / 1e6,
                batched_ms,
                bytes / (batched_ms * 1e-3) / 1e9,
                call_ms
            );
            assert!(batched_ms > 0.0 && call_ms > 0.0);
        }

        // ---------------- FWHT (32 subgroup, 32/256/1024 generic) ----------------
        for (block, n, inverse, generic) in [
            (32u32, 1152u32, false, false),
            (32, 2304, false, false),
            (32, 1152, true, false),
            (32, 1152, false, true),
            (256, 2304, false, true),
            (1024, 3072, false, true),
            (256, 2304, true, true),
        ] {
            let mut st = 0x7777u64 + block as u64;
            let x: Vec<f32> = (0..n as usize).map(|_| lcg(&mut st)).collect();
            let signs: Vec<f32> = (0..n as usize)
                .map(|i| if i % 3 == 1 { -1.0 } else { 1.0 })
                .collect();
            let xb = gpu.upload_f32(&x).expect("upload x");
            let sb = gpu.upload_f32(&signs).expect("upload s");
            let ob = gpu.alloc_f32(n as usize).expect("alloc o");
            let set = if generic {
                gpu.fwht_block_set(&xb, &sb, &ob)
            } else {
                gpu.fwht32_set(&xb, &sb, &ob)
            };
            let n_blocks = n / block;
            let run = || {
                if generic {
                    gpu.fwht_block(set, n_blocks, block, inverse)
                        .expect("fwht block")
                } else {
                    gpu.fwht32(set, n_blocks, inverse).expect("fwht32")
                }
            };
            for _ in 0..5 {
                run();
            }
            let iters = 2000u32;
            gpu.begin();
            for _ in 0..iters {
                if generic {
                    gpu.record_fwht_block(gpu.cmd(), set, n_blocks, block, inverse);
                } else {
                    gpu.record_fwht32(gpu.cmd(), set, n_blocks, inverse);
                }
            }
            let t0 = Instant::now();
            gpu.submit();
            let batched_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            let calls = 200u32;
            let t1 = Instant::now();
            for _ in 0..calls {
                run();
            }
            let call_us = t1.elapsed().as_secs_f64() * 1e6 / calls as f64;
            eprintln!(
                "[femto_gpu] fwht block={block} n={n} inverse={inverse} kernel={}: batched {:.2} us/dispatch, per-call {:.2} us",
                if generic { "generic" } else { "subgroup32" },
                batched_us,
                call_us
            );
            assert!(batched_us > 0.0 && call_us > 0.0);
        }

        // ---------------- chained per-expert FOLD -> GEMV ----------------
        for (label, in_dim, out_dim, block) in [
            ("gate_up fold256+gemv", 2304u32, 2304u32, 256u32),
            ("down fold32+gemv   ", 1152, 2304, 32),
        ] {
            let w = pack_matrix(in_dim as usize, out_dim as usize, 0xcccc, &[0.25, 0.5, 1.0]);
            let mut st = 0x9999u64;
            let x: Vec<f32> = (0..in_dim as usize).map(|_| lcg(&mut st)).collect();
            let signs: Vec<f32> = (0..in_dim as usize)
                .map(|i| if i % 3 == 1 { -1.0 } else { 1.0 })
                .collect();
            let wb = gpu.upload(&w).expect("upload w");
            let xb = gpu.upload_f32(&x).expect("upload x");
            let sb = gpu.upload_f32(&signs).expect("upload s");
            let xfb = gpu.alloc_f32(in_dim as usize).expect("alloc xf");
            let ob = gpu.alloc_f32(out_dim as usize).expect("alloc o");
            let fset = if block == 32 {
                gpu.fwht32_set(&xb, &sb, &xfb)
            } else {
                gpu.fwht_block_set(&xb, &sb, &xfb)
            };
            let gset = gpu.gemv_set(&wb, &xfb, &ob);
            let n_blocks = in_dim / block;
            let step = || {
                gpu.begin();
                if block == 32 {
                    gpu.record_fwht32(gpu.cmd(), fset, n_blocks, false);
                } else {
                    gpu.record_fwht_block(gpu.cmd(), fset, n_blocks, block, false);
                }
                gpu.barrier();
                gpu.record_gemv(gpu.cmd(), gset, 0, in_dim, out_dim);
                gpu.submit();
            };
            for _ in 0..5 {
                step();
            }
            let iters = 200u32;
            gpu.begin();
            for _ in 0..iters {
                if block == 32 {
                    gpu.record_fwht32(gpu.cmd(), fset, n_blocks, false);
                } else {
                    gpu.record_fwht_block(gpu.cmd(), fset, n_blocks, block, false);
                }
                gpu.barrier();
                gpu.record_gemv(gpu.cmd(), gset, 0, in_dim, out_dim);
            }
            let t0 = Instant::now();
            gpu.submit();
            let batched_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;

            let calls = 50u32;
            let t1 = Instant::now();
            for _ in 0..calls {
                step();
            }
            let call_ms = t1.elapsed().as_secs_f64() * 1000.0 / calls as f64;
            eprintln!(
                "[femto_gpu] chained {label} in={in_dim} out={out_dim} block={block}: batched {:.4} ms/expert, per-call {:.4} ms",
                batched_ms, call_ms
            );
            assert!(batched_ms > 0.0 && call_ms > 0.0);
        }
    }

    fn pearson(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len() as f64;
        let ma = a.iter().map(|&v| v as f64).sum::<f64>() / n;
        let mb = b.iter().map(|&v| v as f64).sum::<f64>() / n;
        let mut cov = 0f64;
        let mut va = 0f64;
        let mut vb = 0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let dx = x as f64 - ma;
            let dy = y as f64 - mb;
            cov += dx * dy;
            va += dx * dx;
            vb += dy * dy;
        }
        cov / (va.sqrt() * vb.sqrt()).max(1e-300)
    }

    fn argmax(v: &[f32]) -> usize {
        let mut bi = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &x) in v.iter().enumerate() {
            if x > bv {
                bv = x;
                bi = i;
            }
        }
        bi
    }

    /// Full GPU forward (`FemtoGpuForward`, all ops on the GPU with 8-expert
    /// slice streaming) vs the validated `FemtoCpu` reference on real weights:
    /// prompt "The capital of France is" (5 ids) + 3 greedy steps; compares
    /// the full 200058 post-softcap logits at every step (max_abs / Pearson r /
    /// argmax), checks the greedy ids against the oracle-validated CPU greedy
    /// (`[152717, 13, 68014]`), times CPU vs GPU per token, and checks that
    /// `reset()` reproduces the first token's logits. Run under the GPU lock:
    /// `cargo test --release -p inferdna2-engine femto_gpu::tests::gpu_femto_forward -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gpu_femto_forward_matches_cpu() {
        let path = std::env::var("INF_FEMTO_GGUF")
            .unwrap_or_else(|_| r"S:\qwen4\femto-mini-1.0_26B.gguf".to_string());
        if !std::path::Path::new(&path).exists() {
            eprintln!("[femto_gpu] SKIP forward test: {path} not found");
            return;
        }
        let mut cpu =
            crate::femto_cpu::FemtoCpu::open(Gguf::open(&path).expect("open cpu gguf"), 32)
                .expect("FemtoCpu::open");
        let mut gpu =
            FemtoGpuForward::open(Gguf::open(&path).expect("open gpu gguf"), 32)
                .expect("FemtoGpuForward::open");
        let ids = [371u32, 151451, 149879, 151194, 149884];
        let mut gpu_logits: Vec<Vec<f32>> = Vec::new();
        let mut cpu_ms = 0f64;
        let mut gpu_ms = 0f64;
        let mut worst_abs = 0f32;
        let mut worst_r = 1f64;
        let mut tokens = 0usize;
        // prompt prefill: compare full logits at every token
        for (i, &t) in ids.iter().enumerate() {
            let t0 = Instant::now();
            cpu.decode_token(t).expect("cpu step");
            let ct = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let gl = gpu.step(t).expect("gpu step");
            let gt = t1.elapsed().as_secs_f64() * 1000.0;
            cpu_ms += ct;
            gpu_ms += gt;
            tokens += 1;
            let cl = cpu.logits();
            let (ma, mr, mm) = errors(&gl, &cl);
            let r = pearson(&gl, &cl);
            let ac = argmax(&cl);
            let ag = argmax(&gl);
            eprintln!(
                "[femto_gpu] fwd prompt[{i}] tok {t}: cpu {ct:.0} ms gpu {gt:.0} ms | logits max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e} r={r:.8} argmax cpu={ac} gpu={ag}"
            );
            assert_eq!(ac, ag, "prompt step {i}: argmax cpu={ac} gpu={ag}");
            worst_abs = worst_abs.max(ma);
            worst_r = worst_r.min(r);
            gpu_logits.push(gl);
        }
        // greedy decode: feed the argmax both engines; they must keep agreeing
        let mut next = argmax(&cpu.logits());
        let mut gen_ids: Vec<usize> = Vec::new();
        for g in 0..3 {
            gen_ids.push(next);
            let t0 = Instant::now();
            cpu.decode_token(next as u32).expect("cpu step");
            let ct = t0.elapsed().as_secs_f64() * 1000.0;
            let t1 = Instant::now();
            let gl = gpu.step(next as u32).expect("gpu step");
            let gt = t1.elapsed().as_secs_f64() * 1000.0;
            cpu_ms += ct;
            gpu_ms += gt;
            tokens += 1;
            let cl = cpu.logits();
            let (ma, mr, mm) = errors(&gl, &cl);
            let r = pearson(&gl, &cl);
            let ac = argmax(&cl);
            let ag = argmax(&gl);
            eprintln!(
                "[femto_gpu] fwd gen[{g}] tok {next}: cpu {ct:.0} ms gpu {gt:.0} ms | logits max_abs={ma:.3e} max_rel={mr:.3e} max|ref|={mm:.3e} r={r:.8} argmax cpu={ac} gpu={ag}"
            );
            assert_eq!(ac, ag, "gen step {g}: argmax cpu={ac} gpu={ag}");
            worst_abs = worst_abs.max(ma);
            worst_r = worst_r.min(r);
            next = ac;
        }
        eprintln!(
            "[femto_gpu] fwd greedy ids: prompt {ids:?} -> generated {gen_ids:?}"
        );
        assert_eq!(
            gen_ids,
            vec![152717usize, 13, 68014],
            "greedy ids differ from the oracle-validated CPU greedy [152717, 13, 68014]"
        );
        eprintln!(
            "[femto_gpu] fwd summary: {tokens} tokens | worst logits max_abs={worst_abs:.3e} worst r={worst_r:.8} | cpu {:.1} ms/tok, gpu {:.1} ms/tok (incl. expert upload + readbacks)",
            cpu_ms / tokens as f64,
            gpu_ms / tokens as f64
        );
        // reset determinism: same first token must reproduce the same logits
        gpu.reset();
        let gl = gpu.step(ids[0]).expect("gpu step after reset");
        let (ma, _, _) = errors(&gl, &gpu_logits[0]);
        eprintln!("[femto_gpu] fwd reset: first-token logits max_abs vs original={ma:.3e}");
        assert!(ma <= 5e-4, "reset determinism failed: max_abs={ma:.3e}");
    }

    /// GPU forward microbench: ms/token for the 5 prompt tokens (no CPU
    /// reference); set `INF_FEMTO_GPU_TRACE=1` for the per-layer phase
    /// breakdown (rec1/submit1/meta/upload/phase2).
    #[test]
    #[ignore]
    fn gpu_femto_forward_bench() {
        let path = std::env::var("INF_FEMTO_GGUF")
            .unwrap_or_else(|_| r"S:\qwen4\femto-mini-1.0_26B.gguf".to_string());
        if !std::path::Path::new(&path).exists() {
            eprintln!("[femto_gpu] SKIP forward bench: {path} not found");
            return;
        }
        let mut gpu = FemtoGpuForward::open(Gguf::open(&path).expect("open gpu gguf"), 32)
            .expect("FemtoGpuForward::open");
        let ids = [371u32, 151451, 149879, 151194, 149884];
        let mut times = Vec::new();
        for (i, &tok) in ids.iter().enumerate() {
            let t0 = Instant::now();
            let l = gpu.step(tok).expect("gpu step");
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            times.push(ms);
            eprintln!(
                "[femto_gpu] bench token[{i}] {tok}: {ms:.1} ms (argmax {})",
                argmax(&l)
            );
        }
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        eprintln!(
            "[femto_gpu] bench mean {mean:.1} ms/token (5 prompt tokens, ctx 32)"
        );
        assert!(mean > 0.0);
    }
}
