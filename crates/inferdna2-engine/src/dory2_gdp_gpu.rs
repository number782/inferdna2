//! Dory 2.0 4B Gated DeltaProduct (GDP) GPU kernels.
//!
//! Geometry is fixed for Dory 2.0 4B: `n_embd = 3072`, `hv = 96`, `hk = 8`,
//! `sk = 64`, `sv = 32`, `m = 3`, `d_conv = 4`, `kd = 512`, `vd = 3072`,
//! `conv_dim = 11264`, `rms_eps = 1e-5`. The per-token conv input ("mixed")
//! layout is `[v (m*vd = 9216) | k (m*kd = 1536) | q (kd = 512)]`.
//!
//! The kernels mirror `gdp_forward` in [`crate::dory2_cpu`] (the authoritative
//! math, which itself matches `build_gdp` in the llama.cpp fork) exactly:
//! operation order, eps values, `1/sqrt(64) = 0.125` output scale, decay only
//! on substep `j = 0`, per-substep `beta = sigmoid(...)`, and the GGUF
//! `ssm_conv1d.weight` tap order. All kernels process **one token**; the caller
//! loops over tokens and carries the conv/state buffers across calls.
//!
//! # Kernel contracts (bindings are always relative to the bound buffer offset)
//!
//! ## `dory2_gdp_conv.comp` -- conv4 + SiLU, updates history
//! - `local_size_x = 256`, grid `[44, 1, 1]` (`ceil(11264 / 256)`), push 0 B.
//! - bindings: `0 MIX` f32[11264] (current token, read-only),
//!   `1 HIST` f32[3 * 11264] (per GDP slot, in/out, oldest first),
//!   `2 WCONV` f32[4 * 11264] (GGUF `ssm_conv1d.weight`: tap `j` of channel `c`
//!   is `w[c*4 + j]`, `j = 0` is the oldest tap),
//!   `3 OUT` f32[11264].
//! - thread `c`: `acc = h0*w[c*4] + h1*w[c*4+1] + h2*w[c*4+2] + mix[c]*w[c*4+3]`
//!   where `h0 = HIST[c]`, `h1 = HIST[11264+c]`, `h2 = HIST[2*11264+c]`;
//!   `OUT[c] = silu(acc)`; then `HIST = [h1, h2, mix]`.
//!
//! ## `dory2_gdp_delta.comp` -- GDP recurrence, one wave32 per value head
//! - `local_size_x = 32`, grid `[96, 1, 1]`, push 0 B.
//! - bindings: `0 CV` f32[11264] (conv output),
//!   `1 ALPHA` f32[96] (`ssm_alpha` projection out **without** `dt` bias),
//!   `2 DT` f32[96] (`ssm_dt.bias`), `3 SSMA` f32[96] (raw `ssm_a`),
//!   `4 BRAW` f32[288] (`ssm_beta` projection out, `braw[j*96 + h]`),
//!   `5 STATE` f32[96 * 64 * 32] (in/out, layout `STATE[(h*64 + sk)*32 + jv]`,
//!   i.e. `S_h[sk][jv]`), `6 OUT` f32[3072] (`OUT[h*32 + jv]`).
//! - head `h` = workgroup id, lane = `jv`; key head `kh = h / 12`.
//!   `q` <- `CV[10752 + kh*64 + i]`, `k_j` <- `CV[9216 + j*512 + kh*64 + i]`,
//!   both L2-normalized over `sk = 64` with `inversesqrt(sum(x^2) + 1e-6)`
//!   before the 12x value-head repeat (every workgroup recomputes the same
//!   norms). `v_j = CV[j*3072 + h*32 + jv]`.
//!   `g = exp(softplus(alpha[h] + dt[h]) * ssm_a[h])`,
//!   `beta_j = sigmoid(braw[j*96 + h])`.
//!   For `j = 0, 1, 2`: `s = S[sk,jv] * (j == 0 ? g : 1)`,
//!   `dot = sum_sk s * k_j[sk]`, `delta = (v_j - dot) * beta_j`,
//!   `S[sk,jv] = s + k_j[sk] * delta`.
//!   After `j = 2`: `OUT[h*32 + jv] = (sum_sk S[sk,jv] * q[sk]) * 0.125`.
//!
//! ## `dory2_gdp_gnorm.comp` -- SiLU gate + grouped RMSNorm (8 groups x 384)
//! - `local_size_x = 128`, grid `[8, 1, 1]`, push 0 B; `eps = 1e-5` is compiled
//!   into the shader (no push constant, no override).
//! - bindings: `0 Y` f32[3072] (delta OUT), `1 Z` f32[3072] (attn_gate
//!   projection = `z`), `2 NORM` f32[3072] (`ssm_norm.weight`),
//!   `3 OUT` f32[3072].
//! - `s[i] = Y[i] * silu(Z[i])` with `silu(x) = x / (1 + exp(-x))`;
//!   `rms = inversesqrt(mean_group(s^2) + 1e-5)`;
//!   `OUT[i] = s[i] * rms * NORM[i]`. The group sum of squares is f32 (the CPU
//!   reference uses an f64 sum; the relative difference is ~1e-6).
//!
//! # State layout (important)
//!
//! `STATE` uses the coalesced GPU layout `S[(h*64 + sk)*32 + jv]` (lane `jv`
//! owns column `jv`, so a warp reads/writes 32 contiguous floats per `sk`),
//! matching the transposed-state convention of the q35 GDN kernels. The
//! CPU/llama.cpp `GdpState.s` is `[hv][sv][sk]` (`(h*32 + jv)*64 + sk`), which
//! is the transpose within each head. Use [`state_cpu_to_gpu`] /
//! [`state_gpu_to_cpu`] when initializing or comparing against CPU state.
//! The conv history layout is identical on both sides (oldest first).
//!
//! # Usage
//!
//! ```ignore
//! let k = DoryGdpKernels::new(&vk)?;
//! // per token, in order:
//! let set = crate::mk_set(&vk, &k.conv, &[(&mix, 0), (&hist, 0), (&wconv, 0), (&conv_out, 0)]);
//! k.dispatch_conv(&vk, cmd, set);
//! let set = crate::mk_set(&vk, &k.delta, &[(&conv_out, 0), (&alpha, 0), (&dt, 0), (&ssma, 0), (&braw, 0), (&state, 0), (&delta_out, 0)]);
//! k.dispatch_delta(&vk, cmd, set);
//! let set = crate::mk_set(&vk, &k.gnorm, &[(&delta_out, 0), (&z, 0), (&ssm_norm, 0), (&gdp_out, 0)]);
//! k.dispatch_gnorm(&vk, cmd, set);
//! // ... then the ssm_out matmul.
//! ```
#![allow(dead_code)]

use ash::vk;
use inferdna2_vulkan::{Kernel, Vulkan};

/// `conv_dim = m * vd + (m + 1) * kd`.
pub const GDP_CONV_DIM: usize = 11264;
/// `m * vd` (start of the `k` section in the mixed layout).
pub const GDP_V_DIM: usize = 9216;
/// `m * kd`.
pub const GDP_K_DIM: usize = 1536;
/// `kd` (start of the `q` section in the mixed layout).
pub const GDP_Q_OFF: usize = 10752;
/// Number of value heads.
pub const GDP_HV: usize = 96;
/// Number of key heads.
pub const GDP_HK: usize = 8;
/// Value heads per key head (`hv / hk`).
pub const GDP_KEY_GROUP: usize = 12;
/// Key/state dimension `sk`.
pub const GDP_SK: usize = 64;
/// Value dimension per head `sv`.
pub const GDP_SV: usize = 32;
/// `m`, the number of Householder substeps.
pub const GDP_M: usize = 3;
/// `d_conv`, the conv kernel width.
pub const GDP_D_CONV: usize = 4;
/// `vd = hv * sv`.
pub const GDP_VD: usize = 3072;
/// `kd = hk * sk`.
pub const GDP_KD: usize = 512;
/// `3 * 11264` floats of conv history per GDP state slot.
pub const GDP_HIST_LEN: usize = (GDP_D_CONV - 1) * GDP_CONV_DIM;
/// `96 * 64 * 32` floats of delta state per GDP state slot.
pub const GDP_STATE_LEN: usize = GDP_HV * GDP_SK * GDP_SV;

/// Grid for `dory2_gdp_conv.comp` (`ceil(11264 / 256) = 44`).
pub const GDP_CONV_GRID: [u32; 3] = [44, 1, 1];
/// Grid for `dory2_gdp_delta.comp` (one workgroup per value head).
pub const GDP_DELTA_GRID: [u32; 3] = [96, 1, 1];
/// Grid for `dory2_gdp_gnorm.comp` (one workgroup per group of 384).
pub const GDP_GNORM_GRID: [u32; 3] = [8, 1, 1];

/// Pipelines for the three GDP kernels. Create once per [`Vulkan`] device.
pub struct DoryGdpKernels {
    pub conv: Kernel,
    pub delta: Kernel,
    pub gnorm: Kernel,
}

impl DoryGdpKernels {
    /// Create the three compute pipelines. No subgroup-size override is needed:
    /// `conv` and `gnorm` use shared-memory reductions and `delta` only uses
    /// shared memory (no subgroup operations).
    pub fn new(vk: &Vulkan) -> Result<Self, String> {
        let conv = vk
            .create_kernel(inferdna2_vulkan::shaders::DORY2_GDP_CONV, None, 4, 0)
            .map_err(|e| format!("dory2_gdp_conv pipeline: {e}"))?;
        let delta = vk
            .create_kernel(inferdna2_vulkan::shaders::DORY2_GDP_DELTA, None, 7, 0)
            .map_err(|e| format!("dory2_gdp_delta pipeline: {e}"))?;
        let gnorm = vk
            .create_kernel(inferdna2_vulkan::shaders::DORY2_GDP_GNORM, None, 4, 0)
            .map_err(|e| format!("dory2_gdp_gnorm pipeline: {e}"))?;
        Ok(Self { conv, delta, gnorm })
    }

    /// Dispatch `dory2_gdp_conv` with the fixed grid and no push constants.
    /// `set` must bind in order: MIX, HIST, WCONV, OUT.
    pub fn dispatch_conv(&self, vk: &Vulkan, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        self.conv.dispatch(vk, cmd, set, &[], GDP_CONV_GRID);
    }

    /// Dispatch `dory2_gdp_delta` with the fixed grid and no push constants.
    /// `set` must bind in order: CV, ALPHA, DT, SSMA, BRAW, STATE, OUT.
    pub fn dispatch_delta(&self, vk: &Vulkan, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        self.delta.dispatch(vk, cmd, set, &[], GDP_DELTA_GRID);
    }

    /// Dispatch `dory2_gdp_gnorm` with the fixed grid and no push constants.
    /// `set` must bind in order: Y, Z, NORM, OUT.
    pub fn dispatch_gnorm(&self, vk: &Vulkan, cmd: vk::CommandBuffer, set: vk::DescriptorSet) {
        self.gnorm.dispatch(vk, cmd, set, &[], GDP_GNORM_GRID);
    }
}

/// Convert CPU/llama.cpp GDP state `[hv][sv][sk]` (index `(h*32 + jv)*64 + sk`)
/// into the GPU kernel layout `[hv][sk][sv]` (index `(h*64 + sk)*32 + jv`).
pub fn state_cpu_to_gpu(cpu: &[f32], gpu: &mut [f32]) {
    assert_eq!(cpu.len(), GDP_STATE_LEN);
    assert_eq!(gpu.len(), GDP_STATE_LEN);
    for h in 0..GDP_HV {
        for jv in 0..GDP_SV {
            for sk in 0..GDP_SK {
                gpu[(h * GDP_SK + sk) * GDP_SV + jv] = cpu[(h * GDP_SV + jv) * GDP_SK + sk];
            }
        }
    }
}

/// Inverse of [`state_cpu_to_gpu`]: GPU layout `[hv][sk][sv]` -> CPU `[hv][sv][sk]`.
pub fn state_gpu_to_cpu(gpu: &[f32], cpu: &mut [f32]) {
    assert_eq!(gpu.len(), GDP_STATE_LEN);
    assert_eq!(cpu.len(), GDP_STATE_LEN);
    for h in 0..GDP_HV {
        for sk in 0..GDP_SK {
            for jv in 0..GDP_SV {
                cpu[(h * GDP_SV + jv) * GDP_SK + sk] = gpu[(h * GDP_SK + sk) * GDP_SV + jv];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferdna2_vulkan::Buffer;
    use std::path::PathBuf;

    /// Per the contract: max abs < 2e-3, rms < 2e-4. The measured errors are
    /// far smaller; the bounds leave room for driver exp/log/rsqrt differences.
    const MAX_TOL: f32 = 2e-3;
    const RMS_TOL: f32 = 2e-4;

    // ------------------------------------------------------------- utilities

    struct Rng(u64);

    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
        }
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            (x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 32) as u32
        }
        /// Uniform in [0, 1).
        fn uniform(&mut self) -> f32 {
            (self.next_u32() >> 8) as f32 / 16_777_216.0
        }
        fn normal(&mut self) -> f32 {
            let u1 = self.uniform().max(1e-7);
            let u2 = self.uniform();
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
        }
    }

    fn rand_vec(rng: &mut Rng, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| rng.normal() * scale).collect()
    }

    /// Conv-output-like random token: v / k / q segments with realistic scales.
    fn rand_conv_out(rng: &mut Rng) -> Vec<f32> {
        let mut cv = vec![0f32; GDP_CONV_DIM];
        for x in cv[..GDP_V_DIM].iter_mut() {
            *x = rng.normal() * 0.6;
        }
        for x in cv[GDP_V_DIM..GDP_Q_OFF].iter_mut() {
            *x = rng.normal() * 0.35;
        }
        for x in cv[GDP_Q_OFF..].iter_mut() {
            *x = rng.normal() * 0.35;
        }
        cv
    }

    fn host_f32(vk: &Vulkan, n: usize) -> Buffer {
        vk.create_buffer(
            (n * 4) as u64,
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::TRANSFER_DST
                | vk::BufferUsageFlags::TRANSFER_SRC,
            vk::MemoryPropertyFlags::HOST_VISIBLE
                | vk::MemoryPropertyFlags::HOST_COHERENT
                | vk::MemoryPropertyFlags::HOST_CACHED,
        )
        .expect("host-visible buffer")
    }

    fn write_f32(vk: &Vulkan, b: &Buffer, v: &[f32]) {
        unsafe {
            let p = vk.map_raw(b) as *mut f32;
            std::ptr::copy_nonoverlapping(v.as_ptr(), p, v.len());
            vk.unmap(b);
        }
    }

    fn read_f32(vk: &Vulkan, b: &Buffer, n: usize) -> Vec<f32> {
        unsafe {
            let p = vk.map_raw(b) as *const f32;
            let v: Vec<f32> = (0..n).map(|i| *p.add(i)).collect();
            vk.unmap(b);
            v
        }
    }

    fn err_stats(label: &str, gpu: &[f32], cpu: &[f32]) -> (f32, f32) {
        assert_eq!(gpu.len(), cpu.len(), "{label}: len mismatch");
        let mut mx = 0f32;
        let mut sq = 0f64;
        for (i, (&g, &c)) in gpu.iter().zip(cpu.iter()).enumerate() {
            assert!(g.is_finite(), "{label}: non-finite GPU value at {i}: {g}");
            assert!(c.is_finite(), "{label}: non-finite CPU value at {i}: {c}");
            let d = (g - c).abs();
            if d > mx {
                mx = d;
            }
            sq += (d as f64) * (d as f64);
        }
        (mx, (sq / gpu.len() as f64).sqrt() as f32)
    }

    fn run(
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        k: &Kernel,
        set: vk::DescriptorSet,
        push: &[u8],
        grid: [u32; 3],
    ) {
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        k.dispatch(vk, cmd, set, push, grid);
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
    }

    // ------------------------------------------------- scalar CPU reference
    // Mirrors dory2_cpu.rs (gdp_forward + silu/sigmoid/softplus/l2_norm_scale).

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn sigmoid(x: f32) -> f32 {
        1.0 / (1.0 + (-x).exp())
    }

    fn softplus(x: f32) -> f32 {
        if x > 20.0 { x } else { x.exp().ln_1p() }
    }

    fn cpu_l2_scale(v: &[f32]) -> f32 {
        let mut sum = 0f64;
        for &x in v {
            sum += (x as f64) * (x as f64);
        }
        (1.0f64 / (sum + 1e-6).sqrt()) as f32
    }

    /// (OUT, updated HIST) for one token; `hist_in` is oldest-first.
    fn cpu_conv(mix: &[f32], hist_in: &[f32], w: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let cd = GDP_CONV_DIM;
        let mut out = vec![0f32; cd];
        let mut hist = vec![0f32; 3 * cd];
        for c in 0..cd {
            let h0 = hist_in[c];
            let h1 = hist_in[cd + c];
            let h2 = hist_in[2 * cd + c];
            let acc = w[c * 4] * h0 + w[c * 4 + 1] * h1 + w[c * 4 + 2] * h2 + w[c * 4 + 3] * mix[c];
            out[c] = silu(acc);
            hist[c] = h1;
            hist[cd + c] = h2;
            hist[2 * cd + c] = mix[c];
        }
        (out, hist)
    }

    /// (OUT, updated state `[hv][sv][sk]`) for one token.
    fn cpu_delta(
        cv: &[f32],
        alpha: &[f32],
        dt: &[f32],
        ssma: &[f32],
        braw: &[f32],
        state_in: &[f32],
    ) -> (Vec<f32>, Vec<f32>) {
        let mut qn = vec![0f32; GDP_HK * GDP_SK];
        for kh in 0..GDP_HK {
            let base = GDP_Q_OFF + kh * GDP_SK;
            let src = &cv[base..base + GDP_SK];
            let sc = cpu_l2_scale(src);
            for i in 0..GDP_SK {
                qn[kh * GDP_SK + i] = src[i] * sc;
            }
        }
        let mut kn = vec![0f32; GDP_M * GDP_HK * GDP_SK];
        for j in 0..GDP_M {
            for kh in 0..GDP_HK {
                let base = GDP_V_DIM + j * GDP_KD + kh * GDP_SK;
                let src = &cv[base..base + GDP_SK];
                let sc = cpu_l2_scale(src);
                for i in 0..GDP_SK {
                    kn[(j * GDP_HK + kh) * GDP_SK + i] = src[i] * sc;
                }
            }
        }
        let mut s = state_in.to_vec();
        let mut out = vec![0f32; GDP_VD];
        for j in 0..GDP_M {
            for h in 0..GDP_HV {
                let kh = h / GDP_KEY_GROUP;
                let dec = if j == 0 {
                    (softplus(alpha[h] + dt[h]) * ssma[h]).exp()
                } else {
                    1.0
                };
                let b = sigmoid(braw[j * GDP_HV + h]);
                let sb = &mut s[h * GDP_SV * GDP_SK..(h + 1) * GDP_SV * GDP_SK];
                if dec != 1.0 {
                    for x in sb.iter_mut() {
                        *x *= dec;
                    }
                }
                for jv in 0..GDP_SV {
                    let row = &mut sb[jv * GDP_SK..(jv + 1) * GDP_SK];
                    let mut dot = 0f32;
                    for d in 0..GDP_SK {
                        dot += row[d] * kn[(j * GDP_HK + kh) * GDP_SK + d];
                    }
                    let delta = (cv[j * GDP_VD + h * GDP_SV + jv] - dot) * b;
                    for d in 0..GDP_SK {
                        row[d] += kn[(j * GDP_HK + kh) * GDP_SK + d] * delta;
                    }
                    if j == GDP_M - 1 {
                        let mut o = 0f32;
                        for d in 0..GDP_SK {
                            o += row[d] * qn[kh * GDP_SK + d];
                        }
                        out[h * GDP_SV + jv] = o * 0.125;
                    }
                }
            }
        }
        (out, s)
    }

    fn cpu_gnorm(y: &[f32], z: &[f32], norm: &[f32]) -> Vec<f32> {
        let group = GDP_VD / GDP_HK; // 384
        let mut s = vec![0f32; GDP_VD];
        for i in 0..GDP_VD {
            s[i] = y[i] * silu(z[i]);
        }
        let mut out = vec![0f32; GDP_VD];
        for grp in 0..GDP_HK {
            let base = grp * group;
            let mut sum = 0f64;
            for i in 0..group {
                let v = s[base + i] as f64;
                sum += v * v;
            }
            let mean = (sum / group as f64) as f32;
            let sc = 1.0f32 / (mean + 1e-5).sqrt();
            for i in 0..group {
                out[base + i] = s[base + i] * sc * norm[base + i];
            }
        }
        out
    }

    // --------------------------------------------------------- kernel checks

    fn check_conv(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, k: &DoryGdpKernels) {
        let cd = GDP_CONV_DIM;
        let mut rng = Rng::new(0xC0FF_EE01);
        let w = rand_vec(&mut rng, GDP_D_CONV * cd, 0.35);
        let mix0 = rand_vec(&mut rng, cd, 1.0);
        let hist0 = rand_vec(&mut rng, GDP_HIST_LEN, 0.8);
        let mix1 = rand_vec(&mut rng, cd, 1.0);

        let bmix = host_f32(vk, cd);
        let bhist = host_f32(vk, GDP_HIST_LEN);
        let bw = host_f32(vk, GDP_D_CONV * cd);
        let bout = host_f32(vk, cd);
        write_f32(vk, &bmix, &mix0);
        write_f32(vk, &bhist, &hist0);
        write_f32(vk, &bw, &w);
        write_f32(vk, &bout, &vec![0f32; cd]);
        let set = crate::mk_set(
            vk,
            &k.conv,
            &[(&bmix, 0), (&bhist, 0), (&bw, 0), (&bout, 0)],
        );

        // token 0
        run(vk, cmd, fence, &k.conv, set, &[], GDP_CONV_GRID);
        let g_out = read_f32(vk, &bout, cd);
        let g_hist = read_f32(vk, &bhist, GDP_HIST_LEN);
        let (c_out, c_hist) = cpu_conv(&mix0, &hist0, &w);
        let (m_out, r_out) = err_stats("conv out t0", &g_out, &c_out);
        let (m_hist, r_hist) = err_stats("conv hist t0", &g_hist, &c_hist);
        println!(
            "[conv] token0 out max={m_out:.3e} rms={r_out:.3e}; hist max={m_hist:.3e} rms={r_hist:.3e}"
        );
        assert!(
            m_out < MAX_TOL && r_out < RMS_TOL,
            "conv token0 OUT error too large: max={m_out} rms={r_out}"
        );
        assert_eq!(
            m_hist, 0.0,
            "conv history copy must be exact, max diff {m_hist}"
        );

        // token 1: history is carried in place by the kernel
        write_f32(vk, &bmix, &mix1);
        run(vk, cmd, fence, &k.conv, set, &[], GDP_CONV_GRID);
        let g_out1 = read_f32(vk, &bout, cd);
        let g_hist1 = read_f32(vk, &bhist, GDP_HIST_LEN);
        let (c_out1, c_hist1) = cpu_conv(&mix1, &c_hist, &w);
        let (m_out1, r_out1) = err_stats("conv out t1", &g_out1, &c_out1);
        let (m_hist1, r_hist1) = err_stats("conv hist t1", &g_hist1, &c_hist1);
        println!(
            "[conv] token1 out max={m_out1:.3e} rms={r_out1:.3e}; hist max={m_hist1:.3e} rms={r_hist1:.3e}"
        );
        assert!(
            m_out1 < MAX_TOL && r_out1 < RMS_TOL,
            "conv token1 OUT error too large: max={m_out1} rms={r_out1}"
        );
        assert_eq!(
            m_hist1, 0.0,
            "conv history copy (token1) must be exact, max diff {m_hist1}"
        );
    }

    /// Conv-output-like token with tiny q/k norms on some key heads, to exercise
    /// the L2-norm eps (1e-6) and the `h / 12` key-head mapping.
    fn rand_conv_out_edge(rng: &mut Rng) -> Vec<f32> {
        let mut cv = vec![0f32; GDP_CONV_DIM];
        for x in cv[..GDP_V_DIM].iter_mut() {
            *x = rng.normal() * 1.5;
        }
        for j in 0..GDP_M {
            for kh in 0..GDP_HK {
                let scale = match kh {
                    0 | 3 | 6 => 1e-3,
                    _ => 0.4,
                };
                let base = GDP_V_DIM + j * GDP_KD + kh * GDP_SK;
                for x in cv[base..base + GDP_SK].iter_mut() {
                    *x = rng.normal() * scale;
                }
            }
        }
        for kh in 0..GDP_HK {
            let scale = match kh {
                1 | 4 | 7 => 1e-3,
                _ => 0.4,
            };
            let base = GDP_Q_OFF + kh * GDP_SK;
            for x in cv[base..base + GDP_SK].iter_mut() {
                *x = rng.normal() * scale;
            }
        }
        cv
    }

    /// Run two tokens through the delta kernel and compare OUT and STATE against
    /// the scalar reference (state is carried in place between tokens).
    fn delta_case(
        label: &str,
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        k: &DoryGdpKernels,
        cv0: &[f32],
        cv1: &[f32],
        alpha: &[f32],
        dt: &[f32],
        ssma: &[f32],
        braw: &[f32],
        state0_cpu: &[f32],
    ) {
        let mut state0_gpu = vec![0f32; GDP_STATE_LEN];
        state_cpu_to_gpu(state0_cpu, &mut state0_gpu);
        // Converters must be exact inverses.
        let mut round = vec![0f32; GDP_STATE_LEN];
        state_gpu_to_cpu(&state0_gpu, &mut round);
        assert_eq!(
            round.as_slice(),
            state0_cpu,
            "state layout converters are not inverses"
        );

        let bcv = host_f32(vk, GDP_CONV_DIM);
        let balpha = host_f32(vk, GDP_HV);
        let bdt = host_f32(vk, GDP_HV);
        let bssma = host_f32(vk, GDP_HV);
        let bbraw = host_f32(vk, GDP_M * GDP_HV);
        let bstate = host_f32(vk, GDP_STATE_LEN);
        let bout = host_f32(vk, GDP_VD);
        write_f32(vk, &bcv, cv0);
        write_f32(vk, &balpha, alpha);
        write_f32(vk, &bdt, dt);
        write_f32(vk, &bssma, ssma);
        write_f32(vk, &bbraw, braw);
        write_f32(vk, &bstate, &state0_gpu);
        write_f32(vk, &bout, &vec![0f32; GDP_VD]);
        let set = crate::mk_set(
            vk,
            &k.delta,
            &[
                (&bcv, 0),
                (&balpha, 0),
                (&bdt, 0),
                (&bssma, 0),
                (&bbraw, 0),
                (&bstate, 0),
                (&bout, 0),
            ],
        );

        // token 0
        run(vk, cmd, fence, &k.delta, set, &[], GDP_DELTA_GRID);
        let g_out = read_f32(vk, &bout, GDP_VD);
        let g_state_gpu = read_f32(vk, &bstate, GDP_STATE_LEN);
        let mut g_state_cpu = vec![0f32; GDP_STATE_LEN];
        state_gpu_to_cpu(&g_state_gpu, &mut g_state_cpu);
        let (c_out, c_state) = cpu_delta(cv0, alpha, dt, ssma, braw, state0_cpu);
        let (m_out, r_out) = err_stats("delta out t0", &g_out, &c_out);
        let (m_st, r_st) = err_stats("delta state t0", &g_state_cpu, &c_state);
        println!(
            "[delta:{label}] token0 out max={m_out:.3e} rms={r_out:.3e}; state max={m_st:.3e} rms={r_st:.3e}"
        );
        assert!(
            m_out < MAX_TOL && r_out < RMS_TOL,
            "delta[{label}] token0 OUT error too large: max={m_out} rms={r_out}"
        );
        assert!(
            m_st < MAX_TOL && r_st < RMS_TOL,
            "delta[{label}] token0 STATE error too large: max={m_st} rms={r_st}"
        );

        // token 1: state continues in place from the GPU-updated buffer
        write_f32(vk, &bcv, cv1);
        run(vk, cmd, fence, &k.delta, set, &[], GDP_DELTA_GRID);
        let g_out1 = read_f32(vk, &bout, GDP_VD);
        let g_state1_gpu = read_f32(vk, &bstate, GDP_STATE_LEN);
        let mut g_state1_cpu = vec![0f32; GDP_STATE_LEN];
        state_gpu_to_cpu(&g_state1_gpu, &mut g_state1_cpu);
        let (c_out1, c_state1) = cpu_delta(cv1, alpha, dt, ssma, braw, &c_state);
        let (m_out1, r_out1) = err_stats("delta out t1", &g_out1, &c_out1);
        let (m_st1, r_st1) = err_stats("delta state t1", &g_state1_cpu, &c_state1);
        println!(
            "[delta:{label}] token1 out max={m_out1:.3e} rms={r_out1:.3e}; state max={m_st1:.3e} rms={r_st1:.3e}"
        );
        assert!(
            m_out1 < MAX_TOL && r_out1 < RMS_TOL,
            "delta[{label}] token1 OUT error too large: max={m_out1} rms={r_out1}"
        );
        assert!(
            m_st1 < MAX_TOL && r_st1 < RMS_TOL,
            "delta[{label}] token1 STATE error too large: max={m_st1} rms={r_st1}"
        );
    }

    /// Realistic scales: random state, negative ssm_a, moderate beta/alpha.
    fn check_delta(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, k: &DoryGdpKernels) {
        let mut rng = Rng::new(0xD3_17A5EED);
        let cv0 = rand_conv_out(&mut rng);
        let cv1 = rand_conv_out(&mut rng);
        let alpha = rand_vec(&mut rng, GDP_HV, 0.5);
        let dt = rand_vec(&mut rng, GDP_HV, 0.15);
        // ssm_a is negative in the real model: decay g = exp(softplus(a) * ssm_a) < 1.
        let ssma: Vec<f32> = (0..GDP_HV).map(|_| -0.2 - 1.8 * rng.uniform()).collect();
        let braw = rand_vec(&mut rng, GDP_M * GDP_HV, 1.5);
        let state0_cpu = rand_vec(&mut rng, GDP_STATE_LEN, 0.35);
        delta_case(
            "realistic",
            vk,
            cmd,
            fence,
            k,
            &cv0,
            &cv1,
            &alpha,
            &dt,
            &ssma,
            &braw,
            &state0_cpu,
        );
    }

    /// Edge scales: tiny q/k norms on some key heads (eps 1e-6 matters), decay
    /// exactly 1 and near 0, softplus saturation (alpha +-24), beta ~ 0/1, and a
    /// larger initial state.
    fn check_delta_edge(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, k: &DoryGdpKernels) {
        let mut rng = Rng::new(0xED6E_0001);
        let cv0 = rand_conv_out_edge(&mut rng);
        let cv1 = rand_conv_out_edge(&mut rng);
        let mut alpha = vec![0f32; GDP_HV];
        let mut ssma = vec![0f32; GDP_HV];
        for h in 0..GDP_HV {
            alpha[h] = match h % 10 {
                0 => 24.0 + rng.uniform() * 2.0,
                1 => -24.0 - rng.uniform() * 2.0,
                _ => rng.normal() * 0.5,
            };
            ssma[h] = match h % 8 {
                0 => 0.0,
                1 => -8.0,
                _ => -0.2 - 1.8 * rng.uniform(),
            };
        }
        let dt = rand_vec(&mut rng, GDP_HV, 0.15);
        let mut braw = vec![0f32; GDP_M * GDP_HV];
        for j in 0..GDP_M {
            for h in 0..GDP_HV {
                braw[j * GDP_HV + h] = match (h + j) % 9 {
                    0 => 12.0,
                    1 => -12.0,
                    _ => rng.normal() * 1.5,
                };
            }
        }
        let state0_cpu = rand_vec(&mut rng, GDP_STATE_LEN, 1.0);
        delta_case(
            "edge",
            vk,
            cmd,
            fence,
            k,
            &cv0,
            &cv1,
            &alpha,
            &dt,
            &ssma,
            &braw,
            &state0_cpu,
        );
    }

    fn check_gnorm(vk: &Vulkan, cmd: vk::CommandBuffer, fence: vk::Fence, k: &DoryGdpKernels) {
        for (case, yscale, zscale, wscale) in [
            (0usize, 0.7f32, 1.2f32, 0.2f32),
            (1, 3.0, 2.0, 0.5),
            (2, 30.0, 8.0, 0.3),
        ] {
            let mut rng = Rng::new(0x6_0A0_0000 + case as u64);
            let y = rand_vec(&mut rng, GDP_VD, yscale);
            let z = rand_vec(&mut rng, GDP_VD, zscale);
            let norm: Vec<f32> = (0..GDP_VD).map(|_| 1.0 + rng.normal() * wscale).collect();
            let bn = host_f32(vk, GDP_VD);
            let by = host_f32(vk, GDP_VD);
            let bz = host_f32(vk, GDP_VD);
            let bo = host_f32(vk, GDP_VD);
            write_f32(vk, &by, &y);
            write_f32(vk, &bz, &z);
            write_f32(vk, &bn, &norm);
            write_f32(vk, &bo, &vec![0f32; GDP_VD]);
            let set = crate::mk_set(vk, &k.gnorm, &[(&by, 0), (&bz, 0), (&bn, 0), (&bo, 0)]);
            run(vk, cmd, fence, &k.gnorm, set, &[], GDP_GNORM_GRID);
            let g_out = read_f32(vk, &bo, GDP_VD);
            let c_out = cpu_gnorm(&y, &z, &norm);
            let (m, r) = err_stats("gnorm", &g_out, &c_out);
            println!("[gnorm] case{case} out max={m:.3e} rms={r:.3e}");
            assert!(
                m < MAX_TOL && r < RMS_TOL,
                "gnorm case{case} error too large: max={m} rms={r}"
            );
        }
    }

    // Optional real-weight sanity: loads the real conv1d weight, ssm_a,
    // ssm_dt.bias and ssm_norm from the Dory 2.0 4B GGUF and runs each kernel
    // against the same scalar reference (activations are random).
    fn dory_gguf_path() -> Option<PathBuf> {
        if let Ok(p) = std::env::var("INF_DORY_GGUF") {
            let p = PathBuf::from(p);
            if p.exists() {
                return Some(p);
            }
        }
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()?
            .parent()?
            .to_path_buf();
        let p = root
            .join(r"tools\ref\scan_work\dory_scout\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf");
        if p.exists() { Some(p) } else { None }
    }

    fn gguf_f32(g: &inferdna2_gguf::Gguf, name: &str) -> Vec<f32> {
        let idx = *g
            .tensor_index
            .get(name)
            .unwrap_or_else(|| panic!("GGUF tensor '{name}' missing"));
        let t = &g.tensors[idx];
        let n: usize = t.dims.iter().map(|&d| d as usize).product();
        let mut v = vec![0f32; n];
        inferdna2_gguf::dequantize_row(t.ty, g.tensor_bytes_at(idx), &mut v)
            .unwrap_or_else(|e| panic!("dequant '{name}': {e}"));
        v
    }

    fn check_real_weights(
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        k: &DoryGdpKernels,
    ) {
        let Some(path) = dory_gguf_path() else {
            println!("[real] skipped: Dory GGUF not found (set INF_DORY_GGUF)");
            return;
        };
        let g = inferdna2_gguf::Gguf::open(&path).expect("open dory GGUF");
        // blk.0 is an input-stack physical layer with the recurrent GDP pattern.
        let wconv = gguf_f32(&g, "blk.0.ssm_conv1d.weight");
        let ssma = gguf_f32(&g, "blk.0.ssm_a");
        let dt = gguf_f32(&g, "blk.0.ssm_dt.bias");
        let norm = gguf_f32(&g, "blk.0.ssm_norm.weight");
        assert_eq!(wconv.len(), GDP_D_CONV * GDP_CONV_DIM);
        assert_eq!(ssma.len(), GDP_HV);
        assert_eq!(dt.len(), GDP_HV);
        assert_eq!(norm.len(), GDP_VD);
        let mut rng = Rng::new(0x5EED_0F_D02);

        // conv with the real taps
        {
            let mix = rand_vec(&mut rng, GDP_CONV_DIM, 1.0);
            let hist = rand_vec(&mut rng, GDP_HIST_LEN, 0.8);
            let bmix = host_f32(vk, GDP_CONV_DIM);
            let bhist = host_f32(vk, GDP_HIST_LEN);
            let bw = host_f32(vk, GDP_D_CONV * GDP_CONV_DIM);
            let bout = host_f32(vk, GDP_CONV_DIM);
            write_f32(vk, &bmix, &mix);
            write_f32(vk, &bhist, &hist);
            write_f32(vk, &bw, &wconv);
            write_f32(vk, &bout, &vec![0f32; GDP_CONV_DIM]);
            let set = crate::mk_set(
                vk,
                &k.conv,
                &[(&bmix, 0), (&bhist, 0), (&bw, 0), (&bout, 0)],
            );
            run(vk, cmd, fence, &k.conv, set, &[], GDP_CONV_GRID);
            let g_out = read_f32(vk, &bout, GDP_CONV_DIM);
            let g_hist = read_f32(vk, &bhist, GDP_HIST_LEN);
            let (c_out, c_hist) = cpu_conv(&mix, &hist, &wconv);
            let (m, r) = err_stats("real conv out", &g_out, &c_out);
            let (mh, _) = err_stats("real conv hist", &g_hist, &c_hist);
            println!("[real] conv (blk.0 taps) out max={m:.3e} rms={r:.3e}; hist max={mh:.3e}");
            assert!(
                m < MAX_TOL && r < RMS_TOL,
                "real conv error: max={m} rms={r}"
            );
            assert_eq!(mh, 0.0, "real conv history copy must be exact");
        }

        // gnorm with the real ssm_norm
        {
            let y = rand_vec(&mut rng, GDP_VD, 0.7);
            let z = rand_vec(&mut rng, GDP_VD, 1.5);
            let by = host_f32(vk, GDP_VD);
            let bz = host_f32(vk, GDP_VD);
            let bn = host_f32(vk, GDP_VD);
            let bo = host_f32(vk, GDP_VD);
            write_f32(vk, &by, &y);
            write_f32(vk, &bz, &z);
            write_f32(vk, &bn, &norm);
            write_f32(vk, &bo, &vec![0f32; GDP_VD]);
            let set = crate::mk_set(vk, &k.gnorm, &[(&by, 0), (&bz, 0), (&bn, 0), (&bo, 0)]);
            run(vk, cmd, fence, &k.gnorm, set, &[], GDP_GNORM_GRID);
            let g_out = read_f32(vk, &bo, GDP_VD);
            let c_out = cpu_gnorm(&y, &z, &norm);
            let (m, r) = err_stats("real gnorm out", &g_out, &c_out);
            println!("[real] gnorm (blk.0 ssm_norm) out max={m:.3e} rms={r:.3e}");
            assert!(
                m < MAX_TOL && r < RMS_TOL,
                "real gnorm error: max={m} rms={r}"
            );
        }

        // delta with the real ssm_a / ssm_dt; alpha/beta are projection outputs
        // we cannot produce without the projections, so use realistic randoms.
        {
            let cv = rand_conv_out(&mut rng);
            let alpha = rand_vec(&mut rng, GDP_HV, 0.5);
            let braw = rand_vec(&mut rng, GDP_M * GDP_HV, 1.5);
            let state0_cpu = rand_vec(&mut rng, GDP_STATE_LEN, 0.35);
            let mut state0_gpu = vec![0f32; GDP_STATE_LEN];
            state_cpu_to_gpu(&state0_cpu, &mut state0_gpu);
            let bcv = host_f32(vk, GDP_CONV_DIM);
            let balpha = host_f32(vk, GDP_HV);
            let bdt = host_f32(vk, GDP_HV);
            let bssma = host_f32(vk, GDP_HV);
            let bbraw = host_f32(vk, GDP_M * GDP_HV);
            let bstate = host_f32(vk, GDP_STATE_LEN);
            let bout = host_f32(vk, GDP_VD);
            write_f32(vk, &bcv, &cv);
            write_f32(vk, &balpha, &alpha);
            write_f32(vk, &bdt, &dt);
            write_f32(vk, &bssma, &ssma);
            write_f32(vk, &bbraw, &braw);
            write_f32(vk, &bstate, &state0_gpu);
            write_f32(vk, &bout, &vec![0f32; GDP_VD]);
            let set = crate::mk_set(
                vk,
                &k.delta,
                &[
                    (&bcv, 0),
                    (&balpha, 0),
                    (&bdt, 0),
                    (&bssma, 0),
                    (&bbraw, 0),
                    (&bstate, 0),
                    (&bout, 0),
                ],
            );
            run(vk, cmd, fence, &k.delta, set, &[], GDP_DELTA_GRID);
            let g_out = read_f32(vk, &bout, GDP_VD);
            let g_state_gpu = read_f32(vk, &bstate, GDP_STATE_LEN);
            let mut g_state_cpu = vec![0f32; GDP_STATE_LEN];
            state_gpu_to_cpu(&g_state_gpu, &mut g_state_cpu);
            let (c_out, c_state) = cpu_delta(&cv, &alpha, &dt, &ssma, &braw, &state0_cpu);
            let (m_out, r_out) = err_stats("real delta out", &g_out, &c_out);
            let (m_st, r_st) = err_stats("real delta state", &g_state_cpu, &c_state);
            println!(
                "[real] delta (blk.0 ssm_a/dt) out max={m_out:.3e} rms={r_out:.3e}; state max={m_st:.3e} rms={r_st:.3e}"
            );
            assert!(
                m_out < MAX_TOL && r_out < RMS_TOL,
                "real delta OUT error: max={m_out} rms={r_out}"
            );
            assert!(
                m_st < MAX_TOL && r_st < RMS_TOL,
                "real delta STATE error: max={m_st} rms={r_st}"
            );
        }
    }

    /// GPU vs scalar-reference check for all three GDP kernels (`dory2_gdp_conv`,
    /// `dory2_gdp_delta`, `dory2_gdp_gnorm`) including two-token state carry and,
    /// when the Dory 2.0 4B GGUF is present, a real-weight sanity pass.
    ///
    /// Run under the GPU lock:
    /// `python tools\ref\scan_work\gpu_lock.py 180 -- cargo test --release -p inferdna2-engine --lib dory2_gdp_gpu_check -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dory2_gdp_gpu_check() {
        let vk = Vulkan::new().expect("Vulkan device");
        let k = DoryGdpKernels::new(&vk).expect("GDP pipelines");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();

        check_conv(&vk, cmd, fence, &k);
        check_delta(&vk, cmd, fence, &k);
        check_delta_edge(&vk, cmd, fence, &k);
        check_gnorm(&vk, cmd, fence, &k);
        check_real_weights(&vk, cmd, fence, &k);

        unsafe {
            vk.device.destroy_fence(fence, None);
            vk.device.destroy_command_pool(pool, None);
        }
        println!("PASS: dory2_gdp_gpu_check (conv, delta, gnorm)");
    }

    /// `iters` back-to-back dispatches with a full compute barrier after each;
    /// returns microseconds per dispatch (includes barrier + amortized submit).
    fn bench_dispatch(
        vk: &Vulkan,
        cmd: vk::CommandBuffer,
        fence: vk::Fence,
        k: &Kernel,
        set: vk::DescriptorSet,
        grid: [u32; 3],
        iters: u32,
    ) -> f64 {
        let t0 = std::time::Instant::now();
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        for _ in 0..iters {
            k.dispatch(vk, cmd, set, &[], grid);
            crate::barrier(vk, cmd);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        t0.elapsed().as_secs_f64() * 1e6 / iters as f64
    }

    /// Device-local f32 buffer uploaded once via `crate::upload_bytes_at` (bench only).
    fn dev_f32(vk: &Vulkan, v: &[f32]) -> Buffer {
        let b = crate::alloc_bytes(vk, (v.len() * 4) as u64).expect("device buffer");
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        crate::upload_bytes_at(vk, &b, 0, &bytes).expect("upload");
        b
    }

    /// Rough per-kernel cost for one token with device-local storage (like the
    /// production engine), full compute barrier after each dispatch. Ignored;
    /// run under gpu_lock:
    /// `python tools\ref\scan_work\gpu_lock.py 180 -- cargo test --release -p inferdna2-engine --lib dory2_gdp_gpu_bench -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn dory2_gdp_gpu_bench() {
        let vk = Vulkan::new().expect("Vulkan device");
        let k = DoryGdpKernels::new(&vk).expect("GDP pipelines");
        let pool = vk.create_command_pool(vk.compute.family);
        let cmd = vk.allocate_command_buffers(pool, 1)[0];
        let fence = vk.create_fence();
        let mut rng = Rng::new(0xBE_C4_0001);

        // conv
        let bmix = dev_f32(&vk, &rand_vec(&mut rng, GDP_CONV_DIM, 1.0));
        let bhist = dev_f32(&vk, &vec![0f32; GDP_HIST_LEN]);
        let bw = dev_f32(&vk, &rand_vec(&mut rng, GDP_D_CONV * GDP_CONV_DIM, 0.35));
        let bconv_out = dev_f32(&vk, &rand_conv_out(&mut rng));
        let conv_set = crate::mk_set(
            &vk,
            &k.conv,
            &[(&bmix, 0), (&bhist, 0), (&bw, 0), (&bconv_out, 0)],
        );
        // delta
        let alpha = rand_vec(&mut rng, GDP_HV, 0.5);
        let dt = rand_vec(&mut rng, GDP_HV, 0.15);
        let ssma: Vec<f32> = (0..GDP_HV).map(|_| -0.2 - 1.8 * rng.uniform()).collect();
        let braw = rand_vec(&mut rng, GDP_M * GDP_HV, 1.5);
        let state_cpu = rand_vec(&mut rng, GDP_STATE_LEN, 0.35);
        let mut state_gpu = vec![0f32; GDP_STATE_LEN];
        state_cpu_to_gpu(&state_cpu, &mut state_gpu);
        let balpha = dev_f32(&vk, &alpha);
        let bdt = dev_f32(&vk, &dt);
        let bssma = dev_f32(&vk, &ssma);
        let bbraw = dev_f32(&vk, &braw);
        let bstate = dev_f32(&vk, &state_gpu);
        let bdelta_out = dev_f32(&vk, &rand_vec(&mut rng, GDP_VD, 0.5));
        let delta_set = crate::mk_set(
            &vk,
            &k.delta,
            &[
                (&bconv_out, 0),
                (&balpha, 0),
                (&bdt, 0),
                (&bssma, 0),
                (&bbraw, 0),
                (&bstate, 0),
                (&bdelta_out, 0),
            ],
        );
        // gnorm
        let bz = dev_f32(&vk, &rand_vec(&mut rng, GDP_VD, 1.5));
        let bnorm = dev_f32(
            &vk,
            &(0..GDP_VD)
                .map(|_| 1.0 + rng.normal() * 0.2)
                .collect::<Vec<f32>>(),
        );
        let bgnorm_out = crate::alloc_bytes(&vk, (GDP_VD * 4) as u64).expect("device buffer");
        let gnorm_set = crate::mk_set(
            &vk,
            &k.gnorm,
            &[(&bdelta_out, 0), (&bz, 0), (&bnorm, 0), (&bgnorm_out, 0)],
        );

        let iters = 200u32;
        let conv_us = bench_dispatch(&vk, cmd, fence, &k.conv, conv_set, GDP_CONV_GRID, iters);
        let delta_us = bench_dispatch(&vk, cmd, fence, &k.delta, delta_set, GDP_DELTA_GRID, iters);
        let gnorm_us = bench_dispatch(&vk, cmd, fence, &k.gnorm, gnorm_set, GDP_GNORM_GRID, iters);

        // Full conv -> delta -> gnorm chain for one GDP layer on one token.
        let t0 = std::time::Instant::now();
        vk.reset_cmd(cmd);
        vk.begin_cmd(cmd);
        for _ in 0..iters {
            k.conv.dispatch(&vk, cmd, conv_set, &[], GDP_CONV_GRID);
            crate::barrier(&vk, cmd);
            k.delta.dispatch(&vk, cmd, delta_set, &[], GDP_DELTA_GRID);
            crate::barrier(&vk, cmd);
            k.gnorm.dispatch(&vk, cmd, gnorm_set, &[], GDP_GNORM_GRID);
            crate::barrier(&vk, cmd);
        }
        vk.end_cmd(cmd);
        vk.submit_wait(vk.compute.handle, cmd, fence);
        let chain_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

        println!(
            "[bench] per dispatch (incl. barrier): conv={conv_us:.2} us, delta={delta_us:.2} us, gnorm={gnorm_us:.2} us; chain={chain_us:.2} us per GDP layer/token (x22 layers = {:.2} us/token)",
            chain_us * 22.0
        );

        unsafe {
            vk.device.destroy_fence(fence, None);
            vk.device.destroy_command_pool(pool, None);
        }
    }
}
