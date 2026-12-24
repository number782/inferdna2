//! Standalone Vulkan prototype for femto-mini phase 2: PTQ1_0 GEMV + FWHT.
//!
//! This module is the first concrete phase-2 slice for `inkling2_loop`
//! (`femto-mini-1.0_26B`); it is **not** wired into `FemtoCpu`/`Runner`/serve.
//! It provides three kernels compiled from `shaders/`:
//!
//! - `ptq1_0_gemv.comp`: `out[row] = dot(dequant(W_row), x)` for ggml type 143
//!   PTQ1_0 (128 weights per 28-byte block: `qs[24] | qh[2] | f16 d`). Exact
//!   ggml ternary dequant (`q = (u8)(byte * 3^n)`, `xi = (q*3)>>8`,
//!   `value = (xi-1)*d`) validated against `inferdna2_gguf::dequantize_row` /
//!   `femto_cpu::matvec_raw` on synthetic blocks and on real femto expert
//!   weights (`ffn_gate_up_exps` 2304x2304 and `ffn_down_exps` 2304x1152 per
//!   expert).
//! - `fwht32.comp`: 32-wide normalized Sylvester-Walsh-Hadamard block
//!   transform matching `femto_prism::HadamardFold` (forward `H(D x)`, inverse
//!   `D(H z)`, scale `1/sqrt(32)`), for the `ffn_down_exps` block size 32 that
//!   no existing backend covers. One wave32 per 32-element block; the
//!   butterfly stage order matches `femto_prism::fwht_in_place` and the result
//!   is bit-exact against the CPU reference for random inputs.
//! - `fwht_block.comp`: generic shared-memory version for the other femto
//!   prism block sizes 256 (`ffn_gate_up_exps`, most weights) and 1024
//!   (`attn_output`), also used to cross-check the 32-wide kernel.
//!
//! Buffer conventions: weights/signs/x are plain device-local storage buffers;
//! the PTQ1_0 row start is word-aligned because 28 is a multiple of 4, and `x`
//! must be 16-byte aligned (cacheline-friendly `vec4` loads). GPU runs on the
//! RX 6600M (gfx1032) are serialized with
//! `python tools\ref\scan_work\gpu_lock.py 900 -- <command>`; tests are
//! `#[ignore]` because they need the Vulkan device and the real model file:
//!
//! ```text
//! cargo test --release -p inferdna2-engine femto_gpu -- --ignored --nocapture
//! ```
//!
//! The full phase-2 engine still needs: per-visit wiring into a Vulkan forward
//! (norms/attention/shortconv/control MLPs + fused FWHT+GEMV), a resident or
//! cached expert pool (the 5.35 GB PTQ1_0 pool does not fit 8 GB VRAM
//! alongside state; per-expert slice DMA or an LRU cache), and an
//! oracle/logits check (the CPU reference is f32, the oracle q8_0-activated,
//! so prompt1/Hello greedy ids are the end-to-end gate).
#![allow(dead_code)]

use ash::vk;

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
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
}

impl Drop for FemtoGpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.vk.device.device_wait_idle();
            self.vk.device.destroy_fence(self.fence, None);
            self.vk.device.destroy_command_pool(self.pool, None);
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
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        Ok(Self {
            vk,
            gemv,
            fwht32,
            fwht_block,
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
        let staging = self.vk.create_buffer(
            bytes,
            vk::BufferUsageFlags::TRANSFER_DST,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )?;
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
        self.vk.destroy_buffer(staging);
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::femto_prism::{HadamardFold, fwht_in_place};
    use inferdna2_gguf::{GgmlType, dequantize_row, f32_to_f16};
    use inferdna2_model::{ModelConfig, PrismConfig};
    use std::collections::HashMap;
    use std::time::Instant;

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
}
