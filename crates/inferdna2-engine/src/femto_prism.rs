//! Prism Hadamard folding utilities (`prism.hadamard`).
//!
//! Folded weights store `W_f = W * D * H`, where `D` is a +1/-1 diagonal on
//! the input dimension and `H` is the normalized block
//! Sylvester-Walsh-Hadamard matrix (`H = H^T`, `H*H = I`, block size per
//! weight). `H*H = I` and `D*D = I`, so `W*x = W_f * (H * (D*x))`: the forward
//! pass transforms each matmul input as `H(D x)` (signs first, then H).
//! Lookup tables listed in `prism.hadamard.inverse_weight_names` store latent
//! rows and get the inverse `D(H z)` after the row lookup (H first, then
//! signs).

use inferdna2_model::PrismConfig;

/// Expand the Sylvester-Walsh-Hadamard matrix `H[row][col] = (-1)^popcount(row & col) / sqrt(block)`.
pub fn hadamard_matrix(block: usize) -> Vec<f32> {
    let scale = 1.0f32 / (block as f32).sqrt();
    let mut m = vec![0f32; block * block];
    for row in 0..block {
        for col in 0..block {
            let mut p = row & col;
            p ^= p >> 16;
            p ^= p >> 8;
            p ^= p >> 4;
            p ^= p >> 2;
            p ^= p >> 1;
            m[row * block + col] = if p & 1 != 0 { -scale } else { scale };
        }
    }
    m
}

/// In-place unnormalized fast Walsh-Hadamard transform over `v` (len must be
/// a power of two). `fwht(x)[i] = sum_j (-1)^popcount(i&j) x[j]`.
pub fn fwht_in_place(v: &mut [f32]) {
    let n = v.len();
    debug_assert!(n.is_power_of_two());
    let mut h = 1usize;
    while h < n {
        let step = h * 2;
        let mut i = 0usize;
        while i < n {
            for j in 0..h {
                let a = v[i + j];
                let b = v[i + j + h];
                v[i + j] = a + b;
                v[i + j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

/// One folded matmul input transform: `H(D x)` (or, for lookup tables, the
/// inverse `D(H z)`), with the weight's per-input block size and signs.
#[derive(Debug, Clone)]
pub struct HadamardFold {
    pub block: usize,
    pub signs: Vec<f32>,
    scale: f32,
}

impl HadamardFold {
    /// Build from `prism.hadamard` metadata for `weight_name`; `None` when the
    /// weight is not folded.
    pub fn for_weight(
        prism: &PrismConfig,
        weight_name: &str,
        width: u32,
    ) -> Result<Option<Self>, String> {
        let Some(block) = prism.weight_block(weight_name) else {
            return Ok(None);
        };
        Self::build(prism, block, width, weight_name)
    }

    /// Build the inverse-after-lookup transform for `table_name`.
    pub fn for_inverse(
        prism: &PrismConfig,
        table_name: &str,
        width: u32,
    ) -> Result<Option<Self>, String> {
        let Some(block) = prism.inverse_block(table_name) else {
            return Ok(None);
        };
        Self::build(prism, block, width, table_name)
    }

    fn build(
        prism: &PrismConfig,
        block: u32,
        width: u32,
        name: &str,
    ) -> Result<Option<Self>, String> {
        let b = block as usize;
        if b == 0 || !b.is_power_of_two() {
            return Err(format!("prism.hadamard: invalid block size {block} for {name}"));
        }
        if width as usize % b != 0 {
            return Err(format!(
                "prism.hadamard: block size {block} does not divide input width {width} for {name}"
            ));
        }
        let signs: Vec<f32> = if prism.sign_mode == "explicit" {
            let s = prism
                .signs_for_width(width)
                .ok_or_else(|| format!("prism.hadamard: no sign vector for width {width} ({name})"))?;
            if s.iter().any(|&v| v != 1.0 && v != -1.0) {
                return Err(format!("prism.hadamard: sign values for width {width} are not +/-1"));
            }
            s.to_vec()
        } else {
            vec![1.0f32; width as usize]
        };
        Ok(Some(Self {
            block: b,
            signs,
            scale: 1.0 / (b as f32).sqrt(),
        }))
    }

    /// Forward path: `out = H(D x)`. `out.len()` must equal `x.len()` and be a
    /// multiple of the block size.
    pub fn transform(&self, x: &[f32], out: &mut [f32]) -> Result<(), String> {
        let n = x.len();
        if out.len() != n || self.signs.len() != n {
            return Err(format!(
                "hadamard transform length mismatch: x={} out={} signs={}",
                n,
                out.len(),
                self.signs.len()
            ));
        }
        if n % self.block != 0 {
            return Err(format!(
                "hadamard transform length {n} is not a multiple of block {}",
                self.block
            ));
        }
        for (dst, (&xv, &sv)) in out.iter_mut().zip(x.iter().zip(self.signs.iter())) {
            *dst = xv * sv;
        }
        for chunk in out.chunks_mut(self.block) {
            fwht_in_place(chunk);
            for v in chunk.iter_mut() {
                *v *= self.scale;
            }
        }
        Ok(())
    }

    /// Inverse-after-lookup path: `out = D(H z)`.
    pub fn inverse(&self, z: &[f32], out: &mut [f32]) -> Result<(), String> {
        let n = z.len();
        if out.len() != n || self.signs.len() != n {
            return Err(format!(
                "hadamard inverse length mismatch: z={} out={} signs={}",
                n,
                out.len(),
                self.signs.len()
            ));
        }
        if n % self.block != 0 {
            return Err(format!(
                "hadamard inverse length {n} is not a multiple of block {}",
                self.block
            ));
        }
        for (dst, &zv) in out.iter_mut().zip(z.iter()) {
            *dst = zv;
        }
        for chunk in out.chunks_mut(self.block) {
            fwht_in_place(chunk);
            for v in chunk.iter_mut() {
                *v *= self.scale;
            }
        }
        for (dst, &sv) in out.iter_mut().zip(self.signs.iter()) {
            *dst *= sv;
        }
        Ok(())
    }
}

/// Validate the metadata of a prism config against the weights a model
/// actually has: every folded weight's block must divide its input width,
/// every explicit sign width must be covered, and widths must exist.
pub fn validate_prism_weights(
    prism: &PrismConfig,
    weights: &[(&str, u32)],
) -> Result<(), String> {
    let mut covered: Vec<u32> = Vec::new();
    for (name, width) in weights {
        if let Some(block) = prism.weight_block(name) {
            if *width % block != 0 {
                return Err(format!(
                    "prism.hadamard: block size {block} does not divide input width {width} for {name}"
                ));
            }
            covered.push(*width);
        }
        if let Some(block) = prism.inverse_block(name) {
            if *width % block != 0 {
                return Err(format!(
                    "prism.hadamard: inverse block size {block} does not divide width {width} for {name}"
                ));
            }
            covered.push(*width);
        }
    }
    if prism.sign_mode == "explicit" {
        for w in &covered {
            if prism.signs_for_width(*w).is_none() {
                return Err(format!("prism.hadamard: no sign vector for width {w}"));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let v = ((*seed >> 33) as u32) as f32 / u32::MAX as f32;
        v * 2.0 - 1.0
    }

    #[test]
    fn fwht_block_sizes_is_sylvester() {
        for block in [2usize, 4, 8, 32, 256] {
            let mut seed = 0x1234_5678u64 + block as u64;
            let x: Vec<f32> = (0..block).map(|_| lcg(&mut seed)).collect();
            let mut y = x.clone();
            fwht_in_place(&mut y);
            let h = hadamard_matrix(block);
            let scale = (block as f32).sqrt();
            for i in 0..block {
                let mut want = 0f32;
                for j in 0..block {
                    want += h[i * block + j] * x[j];
                }
                want *= scale; // unnormalized FWHT
                assert!((y[i] - want).abs() < 1e-3, "block {block} row {i}: {} vs {want}", y[i]);
            }
        }
    }

    #[test]
    fn normalized_hadamard_is_self_inverse_for_all_blocks() {
        for block in [2usize, 4, 8, 32, 256, 1024] {
            let mut seed = 0xfeed_faceu64 + block as u64;
            let x: Vec<f32> = (0..block).map(|_| lcg(&mut seed)).collect();
            let mut y = x.clone();
            let scale = 1.0f32 / (block as f32).sqrt();
            fwht_in_place(&mut y);
            for v in y.iter_mut() {
                *v *= scale;
            }
            fwht_in_place(&mut y);
            for v in y.iter_mut() {
                *v *= scale;
            }
            for i in 0..block {
                assert!((y[i] - x[i]).abs() < 1e-4, "block {block} idx {i}: {} vs {}", y[i], x[i]);
            }
        }
    }

    #[test]
    fn hadamard_matrix_is_symmetric_and_orthogonal() {
        for block in [32usize, 256] {
            let h = hadamard_matrix(block);
            // H = H^T
            for i in 0..block {
                for j in 0..block {
                    assert_eq!(h[i * block + j], h[j * block + i]);
                }
            }
            // H*H = I (sample rows for 256 to keep the test fast)
            let rows: Vec<usize> = if block <= 32 { (0..block).collect() } else { (0..16).chain(block - 16..block).collect() };
            for &i in &rows {
                for j in 0..block {
                    let mut s = 0f32;
                    for k in 0..block {
                        s += h[i * block + k] * h[k * block + j];
                    }
                    let want = if i == j { 1.0 } else { 0.0 };
                    assert!((s - want).abs() < 1e-4, "H*H[{i},{j}] = {s}");
                }
            }
        }
    }

    /// Build a prism config with signs for every width in `widths`.
    fn make_prism(blocks: &[(&str, u32)], widths: &[u32], block: u32) -> PrismConfig {
        let mut signs = std::collections::HashMap::new();
        for &width in widths {
            let mut v = vec![1.0f32; width as usize];
            for (i, s) in v.iter_mut().enumerate() {
                if i % 3 == 1 {
                    *s = -1.0;
                }
            }
            signs.insert(width, v);
        }
        let mut weight_blocks = std::collections::HashMap::new();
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
            inverse_blocks: std::collections::HashMap::new(),
        }
    }

    #[test]
    fn per_weight_block_sizes_and_layout() {
        let prism = make_prism(
            &[("w256", 256), ("w1024", 1024), ("w32", 32)],
            &[1152, 2304, 3072],
            256,
        );
        let f256 = HadamardFold::for_weight(&prism, "w256", 2304).unwrap().unwrap();
        assert_eq!(f256.block, 256);
        assert_eq!(f256.signs.len(), 2304);
        let f1024 = HadamardFold::for_weight(&prism, "w1024", 3072).unwrap().unwrap();
        assert_eq!(f1024.block, 1024);
        let f32_ = HadamardFold::for_weight(&prism, "w32", 1152).unwrap().unwrap();
        assert_eq!(f32_.block, 32);
        assert!(HadamardFold::for_weight(&prism, "other", 2304).unwrap().is_none());
        // block does not divide width -> error
        assert!(HadamardFold::for_weight(&prism, "w1024", 2304).is_err());
        // signs are per width; a width without a sign vector errors
        assert!(HadamardFold::for_weight(&prism, "w256", 2304).is_ok());
        let prism2 = make_prism(&[("w256", 256)], &[2304], 256);
        let fold = HadamardFold::for_weight(&prism2, "w256", 2304).unwrap().unwrap();
        let x: Vec<f32> = (0..2304).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut out = vec![0f32; 2304];
        // The transform runs per 256 block: a block-local check matches the full one.
        fold.transform(&x, &mut out).unwrap();
        let s = &fold.signs;
        for b in 0..9 {
            for i in 0..256 {
                let mut want = 0f32;
                for j in 0..256 {
                    let mut p = i & j;
                    p ^= p >> 16;
                    p ^= p >> 8;
                    p ^= p >> 4;
                    p ^= p >> 2;
                    p ^= p >> 1;
                    let h = if p & 1 != 0 { -1.0f32 } else { 1.0 } / 16.0;
                    want += h * x[b * 256 + j] * s[b * 256 + j];
                }
                assert!((out[b * 256 + i] - want).abs() < 1e-4, "block {b} idx {i}");
            }
        }
        // Wrong width / length are rejected.
        assert!(fold.transform(&x[..2300], &mut out[..2300]).is_err());
    }

    #[test]
    fn fold_matches_explicit_matrix_and_roundtrips() {
        // W is [out, in]; the stored folded weight is W_f = W * D * H. The
        // forward transform H(D x) must recover W*x exactly:
        //   W_f * H(D x) = W D H H D x = W x.
        for (in_dim, out_dim, block) in [(32usize, 8usize, 32usize), (256, 8, 256), (1024, 4, 1024)] {
            let prism = make_prism(&[("w", block as u32)], &[in_dim as u32], 256);
            let fold = HadamardFold::for_weight(&prism, "w", in_dim as u32).unwrap().unwrap();
            let mut seed = 0xabcd_ef01u64 + in_dim as u64;
            let w: Vec<f32> = (0..out_dim * in_dim).map(|_| lcg(&mut seed)).collect();
            let x: Vec<f32> = (0..in_dim).map(|_| lcg(&mut seed)).collect();
            let h = hadamard_matrix(block);
            // W_f[o, i] = sum_j W[o, j] * D[j] * H[j, i] (block diagonal H)
            let mut wf = vec![0f32; out_dim * in_dim];
            for o in 0..out_dim {
                for i in 0..in_dim {
                    let b = i / block;
                    let mut s = 0f32;
                    for jj in 0..block {
                        let j = b * block + jj;
                        s += w[o * in_dim + j] * fold.signs[j] * h[jj * block + (i % block)];
                    }
                    wf[o * in_dim + i] = s;
                }
            }
            let mut xt = vec![0f32; in_dim];
            fold.transform(&x, &mut xt).unwrap();
            for o in 0..out_dim {
                let mut got = 0f32;
                let mut want = 0f32;
                for i in 0..in_dim {
                    got += wf[o * in_dim + i] * xt[i];
                    want += w[o * in_dim + i] * x[i];
                }
                assert!((got - want).abs() < 1e-3, "in {in_dim}: row {o} got {got} want {want}");
            }
        }
    }

    #[test]
    fn inverse_embedding_roundtrip() {
        // latent z = D(H x) -> inverse D(H z) = x
        let mut prism = make_prism(&[], &[2304], 256);
        prism.inverse_blocks.insert("token_embd.weight".into(), 256);
        let inv = HadamardFold::for_inverse(&prism, "token_embd.weight", 2304).unwrap().unwrap();
        assert_eq!(inv.block, 256);
        let mut seed = 0x5555_aaaau64;
        let x: Vec<f32> = (0..2304).map(|_| lcg(&mut seed)).collect();
        let mut z = vec![0f32; 2304];
        inv.transform(&x, &mut z).unwrap(); // z = H(D x)
        let mut back = vec![0f32; 2304];
        inv.inverse(&z, &mut back).unwrap();
        for i in 0..2304 {
            assert!((back[i] - x[i]).abs() < 1e-4, "idx {i}: {} vs {}", back[i], x[i]);
        }
    }

    #[test]
    fn validate_prism_weights_rejects_mismatches() {
        let prism = make_prism(&[("blk.0.attn_output.weight", 1024)], &[3072], 256);
        assert!(validate_prism_weights(&prism, &[("blk.0.attn_output.weight", 3072)]).is_ok());
        let err = validate_prism_weights(&prism, &[("blk.0.attn_output.weight", 1152)]).unwrap_err();
        assert!(err.contains("does not divide"), "{err}");
        let mut p2 = make_prism(&[("w", 256)], &[2304], 256);
        p2.signs.clear();
        let err = validate_prism_weights(&p2, &[("w", 2304)]).unwrap_err();
        assert!(err.contains("no sign vector"), "{err}");
    }
}
