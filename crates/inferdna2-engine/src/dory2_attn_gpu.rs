//! Dory 2.0 NoPE full-GQA attention GPU kernels: wrapper + CPU-mirror GPU test.
//!
//! Owned by `dory-gpu-attn`.  Two shaders implement the fork's `*` attention
//! branch (`llama.cpp/src/models/dory2.cpp` `build_attn(..., 1.0f/sqrtf(128),
//! cache_layer[il])`; `crates/inferdna2-engine/src/dory2_cpu.rs`
//! `attn_forward` is the authoritative math):
//!
//! * `shaders/dory2_kv_append.comp` -- append the current token's K/V row into
//!   the packed f16 KV slot (RNE f16 rounding, matching `f16_round` in
//!   `dory2_cpu.rs` bit-for-bit).
//! * `shaders/dory2_attn.comp` -- one causal query token over positions
//!   `0..=pos`: f16-rounded q, `score = dot_f32(q16, k16) * 1/sqrt(128)`, f32
//!   softmax, f16 V accumulation, f32 output.
//!
//! Geometry is fixed for Dory 2.0 4B: 24 query heads / 8 kv heads / head_dim
//! 128 (GQA ratio 3), q_dim 3072, kv_dim 1024.  The root owns KV slot selection
//! (`per_loop`: one slot per virtual `*` layer; `last_loop`: one slot per
//! physical recurrent layer) and passes one slot's K/V buffers per dispatch
//! (either per-slot buffers or one big buffer with a descriptor binding
//! offset); these kernels always see word index 0 as the slot base.
//!
//! # Kernel contract (stable; root builds sets with `crate::mk_set`)
//!
//! KV layout, identical for `KVC_K` and `KVC_V` (separate `uint[]` f16-packed
//! buffers, slot base at word 0):
//! ```text
//! word(pos, kvh, d) = ((pos * 8 + kvh) * 128 + d) / 2 = (pos * 8 + kvh) * 64 + d / 2
//! word              = packHalf2x16(vec2(x[d], x[d+1]))   (low half = d, high = d+1)
//! words per slot    = max_ctx * 8 * 64 = max_ctx * 512      (K and V each)
//! ```
//! The f16 bits are the round-to-nearest-even rounding of the f32 K/V values
//! (exactly `dory2_cpu.rs` `f32_to_f16_rn` / ggml `GGML_FP32_TO_FP16`).
//!
//! ## `dory2_kv_append.comp`
//! * local_size_x = 64; grid `[8, 1, 1]` (one workgroup per kv head).
//! * push 4 bytes: `pos: u32` (`kv_append_push(pos)`).
//! * bindings: 0 `KVC_K` (uint[], read-write), 1 `KVC_V` (uint[], read-write),
//!   2 `K` (f32[1024] = `[kvh*128 + d]`), 3 `V` (f32[1024]).
//! * thread `t` (0..63) rounds and packs `d = 2t, 2t+1` into word
//!   `(pos*8 + kvh)*64 + t` of both caches.
//! * Pass raw f32 K/V (not pre-rounded); the shader rounds to f16 once.
//! * The root appends the current token, then inserts one compute barrier
//!   (`crate::barrier`) before attention runs.
//!
//! ## `dory2_attn.comp`
//! * local_size_x = 32 (one wave32); grid `[24, 1, 1]` (one workgroup per
//!   query head); `kvh = hq / 3`; lane handles `d = lane, lane+32, lane+64,
//!   lane+96`.
//! * push 8 bytes: `pos: u32`, `max_ctx: u32` (`attend_push(pos, max_ctx)`).
//!   `pos` is the current token position; the kernel attends `0..=pos`
//!   inclusive (causal).  `pos == 0` is valid: the first token attends itself
//!   only and the output equals the f16-rounded V row.  `max_ctx` is the KV
//!   slot capacity in tokens; it is only a safety clamp (`last = min(pos,
//!   max_ctx - 1)`); pass 0 to disable, or the real `max_ctx`.  With a valid
//!   call (`pos < max_ctx`) the clamp is a no-op.  Root must pass `pos < max_ctx`
//!   (or 0 for `max_ctx`) for correct logits.
//! * bindings: 0 `Q` (f32[3072] = `[hq*128 + d]`), 1 `KVC_K` (uint[], readonly),
//!   2 `KVC_V` (uint[], readonly), 3 `O` (f32[3072] = `[hq*128 + d]`, writeonly).
//! * Q is rounded to f16 (RNE) inside the kernel; pass raw f32 Q (not
//!   pre-rounded).  K/V are read straight from the f16 cache.
//! * softmax: two passes over `p = 0..=pos` (max, then recomputed dot ->
//!   `exp(score - max)` -> weighted V sum); f32 denominator, one final
//!   division.  The CPU ref uses an f64 denominator and normalizes each
//!   probability before accumulating V; the difference is ~1e-6 rms.
//!
//! # Rounding note
//! GLSL's `packHalf2x16` rounding is implementation-defined (AMD/RADV lowers
//! it to `v_cvt_pkrtz`, round-toward-zero), while the CPU ref/ggml use RNE
//! (F16C `vcvtps2ph`).  Both shaders therefore carry an explicit bit-exact
//! RNE `f32 -> f16` helper (`f16_rn_bits`, a GLSL port of `f32_to_f16_rn`),
//! so GPU logits track the CPU ref instead of drifting by up to 1 f16 ulp per
//! q/k element.  The GPU test checks the packed KVC words against
//! `f32_to_f16_rn` bit-for-bit.
//!
//! # Test
//! `dory2_attn_gpu_check` (`#[ignore]`, needs the Vulkan device) compares the
//! kernels against a scalar CPU reference that mirrors `dory2_cpu.rs`
//! `attn_forward` (f16 q/K/V, `1/sqrt(128)`, f32 exp, f64 softmax denominator,
//! weighted V sum, 24 q / 8 kv heads): (a) pos=0 single token; (b) causal
//! sequence pos=0..5 appending K/V per step (plus a bit-exact KVC word check
//! and a direct check that the packed cache equals the CPU f16 bytes);
//! (c) pos=0..5 with per-tensor scales drawn ~N(0,1); (d) an extended
//! sequence pos=0..15.  It then checks long-context accuracy at pos=64/256/1024
//! against the CPU reference over a 1025-position cache, and times the
//! dispatches on device-local buffers.

#![allow(dead_code)]

use inferdna2_vulkan::{Kernel, Vulkan};

/// Dory 2.0 4B attention geometry (fixed).
pub const N_HEADS: u32 = 24;
pub const N_KV_HEADS: u32 = 8;
pub const HEAD_DIM: u32 = 128;
pub const GQA_RATIO: u32 = 3;
pub const Q_DIM: u32 = N_HEADS * HEAD_DIM; // 3072
pub const KV_DIM: u32 = N_KV_HEADS * HEAD_DIM; // 1024
/// Packed f16 words per token position in one KV slot: 8 kv heads * 64 words.
pub const KV_WORDS_PER_POS: u32 = N_KV_HEADS * (HEAD_DIM / 2); // 512
/// `1/sqrt(128)` rounded to f32 (`0x3db504f3`), identical to
/// `1.0f32 / (128f32).sqrt()` in `dory2_cpu.rs` and `1.0f/sqrtf(128)` in the fork.
pub const ATTN_SCALE: f32 = 0.0883883461356163;

/// `dory2_kv_append`: grid `[8, 1, 1]`, 4 bindings, 4-byte push.
pub const KV_APPEND_GRID: [u32; 3] = [8, 1, 1];
pub const KV_APPEND_BINDINGS: u32 = 4;
pub const KV_APPEND_PUSH_BYTES: u32 = 4;
/// `dory2_attn`: grid `[24, 1, 1]`, 4 bindings, 8-byte push.
pub const ATTN_GRID: [u32; 3] = [24, 1, 1];
pub const ATTN_BINDINGS: u32 = 4;
pub const ATTN_PUSH_BYTES: u32 = 8;

/// Words of one f16 K (or V) cache slot for `max_ctx` positions.
#[inline]
pub fn kv_slot_words(max_ctx: u32) -> u32 {
    max_ctx * KV_WORDS_PER_POS
}

/// Bytes of one f16 K (or V) cache slot for `max_ctx` positions.
#[inline]
pub fn kv_slot_bytes(max_ctx: u32) -> u64 {
    kv_slot_words(max_ctx) as u64 * 4
}

/// Push-constant bytes for `dory2_kv_append` (`pos` only, 4 bytes).
#[inline]
pub fn kv_append_push(pos: u32) -> Vec<u8> {
    inferdna2_vulkan::push_u32s(&[pos])
}

/// Push-constant bytes for `dory2_attn` (`pos`, `max_ctx`, 8 bytes).
/// Pass `max_ctx = 0` to disable the safety clamp, or the slot capacity.
#[inline]
pub fn attend_push(pos: u32, max_ctx: u32) -> Vec<u8> {
    inferdna2_vulkan::push_u32s(&[pos, max_ctx])
}

/// Dory 2.0 NoPE GQA attention kernels (created once against the engine's
/// `Vulkan` context; descriptor sets are created by the root with
/// `crate::mk_set`).
pub struct DoryAttnKernels {
    /// `shaders/dory2_kv_append.comp`: bindings `(KVC_K, KVC_V, K, V)`,
    /// push `(pos)`, grid `[8, 1, 1]`.
    pub kv_append: Kernel,
    /// `shaders/dory2_attn.comp`: bindings `(Q, KVC_K, KVC_V, O)`,
    /// push `(pos, max_ctx)`, grid `[24, 1, 1]`.
    pub attend: Kernel,
}

impl DoryAttnKernels {
    /// Compile both shaders.  `None` subgroup-size control is passed because
    /// each shader declares `local_size_x` (64 for append, 32 for attention;
    /// the attention kernel's `subgroupAdd` reduces over the one active wave).
    pub fn new(vk: &Vulkan) -> Result<Self, String> {
        let kv_append = vk
            .create_kernel(
                inferdna2_vulkan::shaders::DORY2_KV_APPEND,
                None,
                KV_APPEND_BINDINGS,
                KV_APPEND_PUSH_BYTES,
            )
            .map_err(|e| format!("dory2_kv_append kernel: {e}"))?;
        let attend = vk
            .create_kernel(
                inferdna2_vulkan::shaders::DORY2_ATTN,
                None,
                ATTN_BINDINGS,
                ATTN_PUSH_BYTES,
            )
            .map_err(|e| format!("dory2_attn kernel: {e}"))?;
        Ok(Self { kv_append, attend })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use inferdna2_gguf::f16_to_f32;
    use inferdna2_vulkan::Buffer;
    use std::time::Instant;

    /// KV slot capacity used by the host-visible correctness cases (pos 0..=15).
    const MAX_CTX: u32 = 16;

    // ------------------------------------------------------------------
    // f16 emulation helpers (mirror dory2_cpu.rs / ggml F16C round-to-nearest-even)
    // ------------------------------------------------------------------

    /// IEEE round-to-nearest-even f32 -> f16.  Copy of `dory2_cpu.rs
    /// f32_to_f16_rn` (private there; `inferdna2_gguf::f32_to_f16` truncates).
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
                return sign | (1 << 10);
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

    /// Two f32 values packed as RNE f16 `(low = a, high = b)` in one word.
    fn pack_half2(a: f32, b: f32) -> u32 {
        (f32_to_f16_rn(a) as u32) | ((f32_to_f16_rn(b) as u32) << 16)
    }

    // ------------------------------------------------------------------
    // CPU scalar reference: mirrors dory2_cpu.rs `attn_forward`
    // ------------------------------------------------------------------

    /// Copy of `dory2_cpu.rs dot_f32` (8 independent f32 accumulators) so the
    /// CPU reference reproduces the engine's logit accumulation order.
    fn dot_f32_ref(a: &[f32], b: &[f32]) -> f32 {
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

    /// CPU KV slot + attention, in the same f32/f64 mixed precision as
    /// `Dory2Cpu::attn_forward` with `emulate = true, emu_q = true, emu_kv = true`
    /// (the CPU-ref default): K/V stored as f16-rounded f32, q rounded to f16,
    /// scores in f32, softmax `exp` in f32 with the denominator accumulated in
    /// f64, `pr = probs * inv` and V accumulation in f32.
    struct CpuKv {
        k: Vec<f32>,
        v: Vec<f32>,
        max_ctx: usize,
    }

    impl CpuKv {
        fn new(max_ctx: usize) -> Self {
            Self {
                k: vec![0.0; max_ctx * KV_DIM as usize],
                v: vec![0.0; max_ctx * KV_DIM as usize],
                max_ctx,
            }
        }

        /// Append raw f32 K/V at `pos` (rounded to f16 once, like the GPU append).
        fn append(&mut self, pos: usize, k_raw: &[f32], v_raw: &[f32]) {
            assert!(pos < self.max_ctx, "pos {pos} >= max_ctx {}", self.max_ctx);
            let base = pos * KV_DIM as usize;
            for i in 0..KV_DIM as usize {
                self.k[base + i] = f16_round(k_raw[i]);
                self.v[base + i] = f16_round(v_raw[i]);
            }
        }

        /// Causal attention for the single query token at position `limit`.
        fn attend(&self, q_raw: &[f32], limit: usize) -> Vec<f32> {
            assert!(limit < self.max_ctx);
            let hd = HEAD_DIM as usize;
            let nq = N_HEADS as usize;
            let gqa = GQA_RATIO as usize;
            let qdim = Q_DIM as usize;
            let kvdim = KV_DIM as usize;
            let scale = 1.0f32 / (HEAD_DIM as f32).sqrt();
            let q16: Vec<f32> = q_raw.iter().map(|&x| f16_round(x)).collect();
            let mut out = vec![0f32; qdim];
            let mut scores = vec![0f32; limit + 1];
            let mut probs = vec![0f32; limit + 1];
            for hq in 0..nq {
                let hk = hq / gqa;
                let qv = &q16[hq * hd..(hq + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for pos in 0..=limit {
                    let kp = &self.k[pos * kvdim + hk * hd..pos * kvdim + (hk + 1) * hd];
                    let s = dot_f32_ref(qv, kp) * scale;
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
                let ov = &mut out[hq * hd..(hq + 1) * hd];
                for pos in 0..=limit {
                    let pr = probs[pos] * inv;
                    let vp = &self.v[pos * kvdim + hk * hd..pos * kvdim + (hk + 1) * hd];
                    for d in 0..hd {
                        ov[d] += pr * vp[d];
                    }
                }
            }
            out
        }
    }

    /// Unpack packed f16 KVC words (`[pos][kvh][d/2]`) into the CPU ref's
    /// f16-rounded f32 `[pos][kvh*128 + d]` layout (used to check the kernel
    /// against the CPU reference over a long cache without re-running append).
    fn unpack_kv_words(words: &[u32], ctx: usize) -> Vec<f32> {
        let per_pos = KV_WORDS_PER_POS as usize;
        let mut out = vec![0f32; ctx * KV_DIM as usize];
        for p in 0..ctx {
            for kvh in 0..N_KV_HEADS as usize {
                for t in 0..(HEAD_DIM as usize / 2) {
                    let w = words[p * per_pos + kvh * (HEAD_DIM as usize / 2) + t];
                    let d = kvh * HEAD_DIM as usize + 2 * t;
                    out[p * KV_DIM as usize + d] = f16_to_f32((w & 0xffff) as u16);
                    out[p * KV_DIM as usize + d + 1] = f16_to_f32((w >> 16) as u16);
                }
            }
        }
        out
    }

    // ------------------------------------------------------------------
    // Deterministic test data + error stats
    // ------------------------------------------------------------------

    /// Deterministic LCG + Box-Muller N(0,1) (test data only; no crates).
    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 32) as u32
        }
        fn uniform(&mut self) -> f32 {
            ((self.next_u32() as f64) + 0.5) as f32 / 4294967296.0
        }
        fn normal(&mut self) -> f32 {
            // Box-Muller; u1 in (0,1) clamped away from 0.
            let u1 = self.uniform().max(1e-7);
            let u2 = self.uniform();
            (-2.0f32 * u1.ln()).sqrt() * (2.0f32 * std::f32::consts::PI * u2).cos()
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.normal() * scale).collect()
        }
    }

    struct ErrStats {
        max_abs: f32,
        rms: f32,
        max_ref: f32,
    }

    fn err_stats(got: &[f32], want: &[f32]) -> ErrStats {
        assert_eq!(got.len(), want.len());
        let mut max_abs = 0f32;
        let mut sum_sq = 0f64;
        let mut max_ref = 0f32;
        for (&g, &w) in got.iter().zip(want) {
            let e = (g - w).abs();
            if e > max_abs {
                max_abs = e;
            }
            sum_sq += (e as f64) * (e as f64);
            let aw = w.abs();
            if aw > max_ref {
                max_ref = aw;
            }
        }
        ErrStats {
            max_abs,
            rms: (sum_sq / got.len() as f64).sqrt() as f32,
            max_ref,
        }
    }

    // ------------------------------------------------------------------
    // Vulkan test plumbing
    // ------------------------------------------------------------------

    /// Host-visible + host-coherent + host-cached storage buffer (test contract).
    fn host_storage(vk: &Vulkan, bytes: usize) -> Buffer {
        vk.create_buffer(
            bytes as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
        .expect("create host-visible coherent cached storage buffer")
    }

    fn upload_host(vk: &Vulkan, b: &Buffer, data: &[u8]) {
        assert!(
            data.len() <= b.size as usize,
            "upload {} bytes into {} byte buffer",
            data.len(),
            b.size
        );
        unsafe {
            let p = vk.map_raw(b);
            std::ptr::copy_nonoverlapping(data.as_ptr(), p, data.len());
            vk.unmap(b);
        }
    }

    fn read_host(vk: &Vulkan, b: &Buffer, n: usize) -> Vec<u8> {
        assert!(n <= b.size as usize, "read {n} bytes from {} byte buffer", b.size);
        let mut out = vec![0u8; n];
        unsafe {
            let p = vk.map_raw(b) as *const u8;
            std::ptr::copy_nonoverlapping(p, out.as_mut_ptr(), n);
            vk.unmap(b);
        }
        out
    }

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn u32_bytes(w: &[u32]) -> Vec<u8> {
        w.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn bytes_to_f32(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    fn bytes_to_u32(b: &[u8]) -> Vec<u32> {
        b.chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// One append -> barrier -> attend submit (exactly how the root drives a
    /// token) returning the attention output row `O` read back from the host.
    struct StepIo<'a> {
        vk: &'a Vulkan,
        kernels: &'a DoryAttnKernels,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        q_buf: &'a Buffer,
        k_buf: &'a Buffer,
        v_buf: &'a Buffer,
        o_buf: &'a Buffer,
        app_set: vk::DescriptorSet,
        att_set: vk::DescriptorSet,
        max_ctx: u32,
    }

    impl<'a> StepIo<'a> {
        fn step(&self, pos: u32, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
            upload_host(self.vk, self.q_buf, &f32_bytes(q));
            upload_host(self.vk, self.k_buf, &f32_bytes(k));
            upload_host(self.vk, self.v_buf, &f32_bytes(v));
            self.vk.reset_cmd(self.cmd);
            self.vk.begin_cmd(self.cmd);
            self.kernels.kv_append.dispatch(
                self.vk,
                self.cmd,
                self.app_set,
                &kv_append_push(pos),
                KV_APPEND_GRID,
            );
            // Root's contract: one barrier between append and attention.
            crate::barrier(self.vk, self.cmd);
            self.kernels.attend.dispatch(
                self.vk,
                self.cmd,
                self.att_set,
                &attend_push(pos, self.max_ctx),
                ATTN_GRID,
            );
            self.vk.end_cmd(self.cmd);
            self.vk.submit_wait(self.vk.compute.handle, self.cmd, self.fence);
            let raw = read_host(self.vk, self.o_buf, Q_DIM as usize * 4);
            bytes_to_f32(&raw)
        }
    }

    /// Time a dispatch closure on `cmd`/`fence`:
    /// returns `(single_dispatch_round_trip_us, amortized_in_cmd_us_per_dispatch)`.
    fn bench_us<F: Fn(&Vulkan, vk::CommandBuffer)>(
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        iters: u32,
        rec: F,
    ) -> (f64, f64) {
        // Warm-up: pipeline caches, clocks.
        for _ in 0..3 {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            rec(vk, cmd);
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        }
        // Single dispatch: record + submit + wait (includes launch overhead).
        let n_rt = 5u32;
        let t0 = Instant::now();
        for _ in 0..n_rt {
            vk.reset_cmd(cmd);
            vk.begin_cmd(cmd);
            rec(vk, cmd);
            vk.end_cmd(cmd);
            vk.submit_wait(vk.compute.handle, cmd, fence);
        }
        let round_trip = t0.elapsed().as_secs_f64() / n_rt as f64 * 1e6;
        // Amortized: `iters` dispatches back-to-back in one command buffer.
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        for _ in 0..iters {
            rec(vk, cmd);
        }
        vk.end_cmd(cmd);
        let t0 = Instant::now();
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let amortized = t0.elapsed().as_secs_f64() / iters as f64 * 1e6;
        (round_trip, amortized)
    }

    #[test]
    #[ignore]
    fn dory2_attn_gpu_check() {
        let vk = Vulkan::new().expect("Vulkan device");
        eprintln!(
            "[dory2_attn_gpu] device: {}",
            inferdna2_vulkan::cstr_array_to_string(&vk.props.device_name)
        );
        // The CPU ref's f32 scale must equal the shader/constant value.
        assert_eq!(
            1.0f32 / (HEAD_DIM as f32).sqrt(),
            ATTN_SCALE,
            "ATTN_SCALE drift vs CPU ref 1/sqrt(128)"
        );

        let kernels = DoryAttnKernels::new(&vk).expect("create dory2 attn kernels");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();

        let q_buf = host_storage(&vk, Q_DIM as usize * 4);
        let k_buf = host_storage(&vk, KV_DIM as usize * 4);
        let v_buf = host_storage(&vk, KV_DIM as usize * 4);
        let o_buf = host_storage(&vk, Q_DIM as usize * 4);
        let kvc_bytes = MAX_CTX as usize * KV_WORDS_PER_POS as usize * 4;
        let kvc_k = host_storage(&vk, kvc_bytes);
        let kvc_v = host_storage(&vk, kvc_bytes);
        upload_host(&vk, &kvc_k, &vec![0u8; kvc_bytes]);
        upload_host(&vk, &kvc_v, &vec![0u8; kvc_bytes]);

        let app_set = crate::mk_set(
            &vk,
            &kernels.kv_append,
            &[(&kvc_k, 0), (&kvc_v, 0), (&k_buf, 0), (&v_buf, 0)],
        );
        let att_set = crate::mk_set(
            &vk,
            &kernels.attend,
            &[(&q_buf, 0), (&kvc_k, 0), (&kvc_v, 0), (&o_buf, 0)],
        );

        let io = StepIo {
            vk: &vk,
            kernels: &kernels,
            cmd,
            fence,
            q_buf: &q_buf,
            k_buf: &k_buf,
            v_buf: &v_buf,
            o_buf: &o_buf,
            app_set,
            att_set,
            max_ctx: MAX_CTX,
        };

        let tol_max = 2e-3f32;
        let tol_rms = 2e-4f32;

        // ---- (a) pos = 0: single token, 24 heads, random N(0,1) Q/K/V ----
        {
            let mut rng = Rng::new(0xA11C_E001);
            let q = rng.vec(Q_DIM as usize, 1.0);
            let k = rng.vec(KV_DIM as usize, 1.0);
            let v = rng.vec(KV_DIM as usize, 1.0);
            let got = io.step(0, &q, &k, &v);
            let mut cpu = CpuKv::new(MAX_CTX as usize);
            cpu.append(0, &k, &v);
            let want = cpu.attend(&q, 0);
            let st = err_stats(&got, &want);
            eprintln!(
                "[dory2_attn_gpu] (a) pos=0, 24 heads, N(0,1): max_abs={:.3e} rms={:.3e} max|ref|={:.3e}",
                st.max_abs, st.rms, st.max_ref
            );
            assert!(
                st.max_abs <= tol_max && st.rms <= tol_rms,
                "(a) pos=0 mismatch: max_abs={:.3e} rms={:.3e}",
                st.max_abs,
                st.rms
            );
        }

        // ---- (b) causal sequence pos=0..5, appending K/V per step ----
        {
            let mut rng = Rng::new(0xA11C_E002);
            let mut cpu = CpuKv::new(MAX_CTX as usize);
            let mut expect_k = vec![0u32; kvc_bytes / 4];
            let mut expect_v = vec![0u32; kvc_bytes / 4];
            let mut worst_max = 0f32;
            let mut worst_rms = 0f32;
            for pos in 0..=5usize {
                let q = rng.vec(Q_DIM as usize, 1.0);
                let k = rng.vec(KV_DIM as usize, 1.0);
                let v = rng.vec(KV_DIM as usize, 1.0);
                let got = io.step(pos as u32, &q, &k, &v);
                cpu.append(pos, &k, &v);
                let want = cpu.attend(&q, pos);
                let st = err_stats(&got, &want);
                eprintln!(
                    "[dory2_attn_gpu] (b) pos={pos}: max_abs={:.3e} rms={:.3e} max|ref|={:.3e}",
                    st.max_abs, st.rms, st.max_ref
                );
                assert!(
                    st.max_abs <= tol_max && st.rms <= tol_rms,
                    "(b) pos={pos} mismatch: max_abs={:.3e} rms={:.3e}",
                    st.max_abs,
                    st.rms
                );
                worst_max = worst_max.max(st.max_abs);
                worst_rms = worst_rms.max(st.rms);
                for kvh in 0..N_KV_HEADS as usize {
                    for t in 0..(HEAD_DIM as usize / 2) {
                        let wi = (pos * N_KV_HEADS as usize + kvh) * (HEAD_DIM as usize / 2) + t;
                        let sd = kvh * HEAD_DIM as usize + 2 * t;
                        expect_k[wi] = pack_half2(k[sd], k[sd + 1]);
                        expect_v[wi] = pack_half2(v[sd], v[sd + 1]);
                    }
                }
            }
            // Bit-exact check: the packed f16 KVC words must equal the CPU RNE
            // rounding of the raw append input (this is the CPU ref's KV cache).
            let k_words = bytes_to_u32(&read_host(&vk, &kvc_k, kvc_bytes));
            let v_words = bytes_to_u32(&read_host(&vk, &kvc_v, kvc_bytes));
            let mut kv_mismatches = 0usize;
            for pos in 0..=5usize {
                for w in 0..KV_WORDS_PER_POS as usize {
                    let wi = pos * KV_WORDS_PER_POS as usize + w;
                    if k_words[wi] != expect_k[wi] {
                        kv_mismatches += 1;
                    }
                    if v_words[wi] != expect_v[wi] {
                        kv_mismatches += 1;
                    }
                }
            }
            eprintln!(
                "[dory2_attn_gpu] (b) KVC f16 words vs CPU f32_to_f16_rn, positions 0..=5: mismatches={kv_mismatches}"
            );
            assert_eq!(
                kv_mismatches, 0,
                "KV append f16 packing differs from CPU round-to-nearest-even"
            );
            eprintln!(
                "[dory2_attn_gpu] (b) PASS: 6 causal steps (pos 0..=5), KV bit-exact; worst max_abs={:.3e} rms={:.3e}",
                worst_max, worst_rms
            );
        }

        // ---- (c) pos=0..5 with per-tensor scales drawn ~N(0,1) ----
        {
            let mut rng = Rng::new(0xA11C_E003);
            let mut cpu = CpuKv::new(MAX_CTX as usize);
            // Scales ~ N(0,1), clamped to +-2.5 and away from 0 so the case is
            // neither degenerate nor overflowing exp().
            let draw_scale = |rng: &mut Rng| -> f32 {
                let s = rng.normal().clamp(-2.5, 2.5);
                if s.abs() < 0.3 {
                    if s < 0.0 { -0.3 } else { 0.3 }
                } else {
                    s
                }
            };
            let sq = draw_scale(&mut rng);
            let sk = draw_scale(&mut rng);
            let sv = draw_scale(&mut rng);
            let mut worst_max = 0f32;
            let mut worst_rms = 0f32;
            for pos in 0..=5usize {
                let q = rng.vec(Q_DIM as usize, sq);
                let k = rng.vec(KV_DIM as usize, sk);
                let v = rng.vec(KV_DIM as usize, sv);
                let got = io.step(pos as u32, &q, &k, &v);
                cpu.append(pos, &k, &v);
                let want = cpu.attend(&q, pos);
                let st = err_stats(&got, &want);
                eprintln!(
                    "[dory2_attn_gpu] (c) pos={pos} scales(q={sq:.3},k={sk:.3},v={sv:.3}): max_abs={:.3e} rms={:.3e} max|ref|={:.3e}",
                    st.max_abs, st.rms, st.max_ref
                );
                assert!(
                    st.max_abs <= tol_max && st.rms <= tol_rms,
                    "(c) pos={pos} mismatch: max_abs={:.3e} rms={:.3e}",
                    st.max_abs,
                    st.rms
                );
                worst_max = worst_max.max(st.max_abs);
                worst_rms = worst_rms.max(st.rms);
            }
            eprintln!(
                "[dory2_attn_gpu] (c) PASS: 6 causal steps, random N(0,1) scales q={sq:.3} k={sk:.3} v={sv:.3}; worst max_abs={:.3e} rms={:.3e}",
                worst_max, worst_rms
            );
        }

        // ---- (d) extended causal sequence pos=0..15 (N(0,1)) ----
        {
            let mut rng = Rng::new(0xA11C_E004);
            let mut cpu = CpuKv::new(MAX_CTX as usize);
            let mut worst_max = 0f32;
            let mut worst_rms = 0f32;
            for pos in 0..=15usize {
                let q = rng.vec(Q_DIM as usize, 1.0);
                let k = rng.vec(KV_DIM as usize, 1.0);
                let v = rng.vec(KV_DIM as usize, 1.0);
                let got = io.step(pos as u32, &q, &k, &v);
                cpu.append(pos, &k, &v);
                let want = cpu.attend(&q, pos);
                let st = err_stats(&got, &want);
                assert!(
                    st.max_abs <= tol_max && st.rms <= tol_rms,
                    "(d) pos={pos} mismatch: max_abs={:.3e} rms={:.3e}",
                    st.max_abs,
                    st.rms
                );
                worst_max = worst_max.max(st.max_abs);
                worst_rms = worst_rms.max(st.rms);
            }
            eprintln!(
                "[dory2_attn_gpu] (d) PASS: 16 causal steps (pos 0..=15, N(0,1)); worst max_abs={:.3e} rms={:.3e}",
                worst_max, worst_rms
            );
        }

        // ---- (e) timing on device-local buffers (the production configuration) ----
        {
            const BENCH_CTX: u32 = 1024; // bench positions 0..=1024
            const BENCH_MAX_CTX: u32 = BENCH_CTX + 1;
            let ctx = BENCH_MAX_CTX as usize;
            let words = ctx * KV_WORDS_PER_POS as usize;
            let mut rng = Rng::new(0xBEEF_0001);
            let mut k_words = vec![0u32; words];
            let mut v_words = vec![0u32; words];
            for p in 0..ctx {
                let k = rng.vec(KV_DIM as usize, 1.0);
                let v = rng.vec(KV_DIM as usize, 1.0);
                for kvh in 0..N_KV_HEADS as usize {
                    for t in 0..(HEAD_DIM as usize / 2) {
                        let wi = (p * N_KV_HEADS as usize + kvh) * (HEAD_DIM as usize / 2) + t;
                        let sd = kvh * HEAD_DIM as usize + 2 * t;
                        k_words[wi] = pack_half2(k[sd], k[sd + 1]);
                        v_words[wi] = pack_half2(v[sd], v[sd + 1]);
                    }
                }
            }
            let q_data = rng.vec(Q_DIM as usize, 1.0);
            let ks_data = rng.vec(KV_DIM as usize, 1.0);
            let vs_data = rng.vec(KV_DIM as usize, 1.0);
            let dev = |n: usize| -> Buffer {
                crate::alloc_f32(&vk, n as u64, false).expect("device-local buffer")
            };
            let q_dev = dev(Q_DIM as usize);
            let o_dev = dev(Q_DIM as usize);
            let kvc_k_dev = dev(words);
            let kvc_v_dev = dev(words);
            let ks_dev = dev(KV_DIM as usize);
            let vs_dev = dev(KV_DIM as usize);
            crate::upload_bytes_at(&vk, &q_dev, 0, &f32_bytes(&q_data)).expect("upload q");
            crate::upload_bytes_at(&vk, &kvc_k_dev, 0, &u32_bytes(&k_words)).expect("upload kvc k");
            crate::upload_bytes_at(&vk, &kvc_v_dev, 0, &u32_bytes(&v_words)).expect("upload kvc v");
            crate::upload_bytes_at(&vk, &ks_dev, 0, &f32_bytes(&ks_data)).expect("upload k src");
            crate::upload_bytes_at(&vk, &vs_dev, 0, &f32_bytes(&vs_data)).expect("upload v src");
            let set_att = crate::mk_set(
                &vk,
                &kernels.attend,
                &[(&q_dev, 0), (&kvc_k_dev, 0), (&kvc_v_dev, 0), (&o_dev, 0)],
            );
            let set_app = crate::mk_set(
                &vk,
                &kernels.kv_append,
                &[(&kvc_k_dev, 0), (&kvc_v_dev, 0), (&ks_dev, 0), (&vs_dev, 0)],
            );
            for pos in [0u32, 5, 64, 256, 1024] {
                let push = attend_push(pos, BENCH_MAX_CTX);
                let iters = match pos {
                    0 => 256,
                    5 => 128,
                    64 => 64,
                    256 => 32,
                    _ => 16,
                };
                let (rt, am) = bench_us(&vk, cmd, fence, iters, |vk, cmd| {
                    kernels.attend.dispatch(vk, cmd, set_att, &push, ATTN_GRID);
                });
                eprintln!(
                    "[dory2_attn_gpu] bench attend pos={pos} (device-local, {iters} iters): single round-trip={rt:.2} us, in-cmd amortized={am:.2} us/dispatch"
                );
            }
            let push = kv_append_push(0);
            let (rt, am) = bench_us(&vk, cmd, fence, 256, |vk, cmd| {
                kernels.kv_append.dispatch(vk, cmd, set_app, &push, KV_APPEND_GRID);
            });
            eprintln!(
                "[dory2_attn_gpu] bench kv_append pos=0 (device-local, 256 iters): single round-trip={rt:.2} us, in-cmd amortized={am:.2} us/dispatch"
            );

            // ---- (e) long-context CPU-reference check over the same cache ----
            // Host-visible Q/KVC/O so O can be read directly; the cache holds the
            // f16 words built above for positions 0..=1024.  Exercises long f32
            // softmax denominators / V sums plus the causal bound at pos=1024.
            let q_h = host_storage(&vk, Q_DIM as usize * 4);
            let o_h = host_storage(&vk, Q_DIM as usize * 4);
            let kvc_k_h = host_storage(&vk, words * 4);
            let kvc_v_h = host_storage(&vk, words * 4);
            upload_host(&vk, &q_h, &f32_bytes(&q_data));
            upload_host(&vk, &kvc_k_h, &u32_bytes(&k_words));
            upload_host(&vk, &kvc_v_h, &u32_bytes(&v_words));
            let set_long = crate::mk_set(
                &vk,
                &kernels.attend,
                &[(&q_h, 0), (&kvc_k_h, 0), (&kvc_v_h, 0), (&o_h, 0)],
            );
            // CPU ref built from the exact packed f16 cache words.
            let cpu_long = CpuKv {
                k: unpack_kv_words(&k_words, ctx),
                v: unpack_kv_words(&v_words, ctx),
                max_ctx: ctx,
            };
            for &pos in &[64usize, 256, 1024] {
                vk.reset_cmd(cmd);
                vk.begin_cmd(cmd);
                kernels.attend.dispatch(
                    &vk,
                    cmd,
                    set_long,
                    &attend_push(pos as u32, BENCH_MAX_CTX),
                    ATTN_GRID,
                );
                vk.end_cmd(cmd);
                vk.submit_wait(vk.compute.handle, cmd, fence);
                let got = bytes_to_f32(&read_host(&vk, &o_h, Q_DIM as usize * 4));
                let want = cpu_long.attend(&q_data, pos);
                let st = err_stats(&got, &want);
                eprintln!(
                    "[dory2_attn_gpu] (e) long-context pos={pos} ({ctx}-position cache): max_abs={:.3e} rms={:.3e} max|ref|={:.3e}",
                    st.max_abs, st.rms, st.max_ref
                );
                assert!(
                    st.max_abs <= tol_max && st.rms <= tol_rms,
                    "(e) pos={pos} mismatch: max_abs={:.3e} rms={:.3e}",
                    st.max_abs,
                    st.rms
                );
            }
            eprintln!("[dory2_attn_gpu] (e) PASS: long-context pos=64/256/1024 vs CPU ref");
        }

        eprintln!("[dory2_attn_gpu] ALL PASS");
    }
}
