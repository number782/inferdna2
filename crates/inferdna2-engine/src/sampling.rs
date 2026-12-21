//! Token sampling: temperature, top-k, top-p, min-p, repetition / presence /
//! frequency penalties, deterministic seed (xorshift64*). Greedy is the fast path
//! (`temperature <= 0`), matching the M1â€“M3 CLI behaviour.
//!
//! `build_dist` exposes the exact filtered/normalized distribution used by
//! `Sampler::sample`; speculative decoding's draft-model rejection sampling
//! uses it for both the draft distribution `p` and the target distribution `q`
//! (plus `residual_dist` for the replacement token after a rejection).

use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    /// <= 0 selects greedy argmax (no sampling).
    pub temperature: f32,
    /// 0 = keep all candidates.
    pub top_k: u32,
    /// 1.0 = keep all probability mass.
    pub top_p: f32,
    /// 0.0 = disabled.
    pub min_p: f32,
    /// llama.cpp-style repetition penalty (applies to positive logits as l/p and to
    /// negative logits as l*p). 1.0 = off.
    pub repeat_penalty: f32,
    /// Subtracted once from the logit of every token present in the history.
    pub presence_penalty: f32,
    /// Subtracted `count * frequency_penalty` for tokens present in the history.
    pub frequency_penalty: f32,
    /// 0 = fixed default seed.
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repeat_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: 0,
        }
    }
}

impl SamplingParams {
    pub fn is_greedy(&self) -> bool {
        self.temperature <= 0.0
            && self.top_k == 0
            && self.top_p >= 1.0
            && self.min_p <= 0.0
            && self.repeat_penalty == 1.0
            && self.presence_penalty == 0.0
            && self.frequency_penalty == 0.0
    }
}

/// Build the exact sampling distribution for `logits` given `history` and `p`.
/// Returns `(token_ids, probs)` with probs summing to 1 (or a single argmax
/// token with probability 1 for greedy). The order is the order used to sample
/// (descending probability when top-p/min-p filtering applies).
pub fn build_dist(logits: &[f32], history: &[u32], p: &SamplingParams) -> (Vec<u32>, Vec<f32>) {
    let n = logits.len();
    if n == 0 {
        return (vec![0], vec![1.0]);
    }
    let mut l = logits.to_vec();
    // penalties (identical to the historical Sampler path)
    if (p.repeat_penalty != 1.0 || p.presence_penalty != 0.0 || p.frequency_penalty != 0.0)
        && !history.is_empty()
    {
        let mut counts: HashMap<u32, u32> = HashMap::new();
        for &t in history {
            if (t as usize) < n {
                *counts.entry(t).or_insert(0) += 1;
            }
        }
        let mut ids: Vec<(u32, u32)> = counts.into_iter().collect();
        ids.sort_unstable_by_key(|x| x.0);
        for (t, c) in ids {
            let i = t as usize;
            if p.repeat_penalty != 1.0 {
                let v = l[i];
                l[i] = if v > 0.0 {
                    v / p.repeat_penalty
                } else {
                    v * p.repeat_penalty
                };
            }
            if p.presence_penalty != 0.0 {
                l[i] -= p.presence_penalty;
            }
            if p.frequency_penalty != 0.0 {
                l[i] -= p.frequency_penalty * c as f32;
            }
        }
    }
    if p.is_greedy() || p.temperature <= 0.0 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in l.iter().enumerate() {
            if v > bv || (v == bv && i < best) {
                bv = v;
                best = i;
            }
        }
        return (vec![best as u32], vec![1.0]);
    }
    let temp = p.temperature.max(1e-6);
    // top-k
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if p.top_k > 0 && (p.top_k as usize) < n {
        let k = p.top_k as usize;
        idx.select_nth_unstable_by(k - 1, |&a, &b| {
            l[b as usize]
                .partial_cmp(&l[a as usize])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        idx.truncate(k);
    }
    // temperature-scaled logits over candidates
    let mut vals: Vec<f32> = idx.iter().map(|&i| l[i as usize] / temp).collect();
    let mut mx = f32::NEG_INFINITY;
    for &v in &vals {
        if v > mx {
            mx = v;
        }
    }
    let mut sum = 0.0f64;
    for v in &mut vals {
        *v = (*v - mx).exp();
        sum += *v as f64;
    }
    // top-p / min-p need descending probability order
    let mut keep: Vec<(u32, f32)> = Vec::with_capacity(idx.len());
    if p.top_p < 1.0 || p.min_p > 0.0 {
        let mut pairs: Vec<(u32, f32)> = idx
            .iter()
            .zip(vals.iter())
            .map(|(&i, &v)| (i, (v as f64 / sum) as f32))
            .collect();
        pairs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let top_pr = pairs.first().map(|x| x.1).unwrap_or(1.0);
        let mut cum = 0.0f64;
        for (i, pr) in pairs {
            if p.min_p > 0.0 && pr < p.min_p * top_pr {
                break;
            }
            cum += pr as f64;
            keep.push((i, pr));
            if p.top_p < 1.0 && cum >= p.top_p as f64 {
                break;
            }
        }
    } else {
        keep = idx
            .iter()
            .zip(vals.iter())
            .map(|(&i, &v)| (i, (v as f64 / sum) as f32))
            .collect();
    }
    let mut tot = 0.0f64;
    for &(_, pr) in &keep {
        tot += pr as f64;
    }
    let ids: Vec<u32> = keep.iter().map(|x| x.0).collect();
    let probs: Vec<f32> = keep
        .iter()
        .map(|(_, pr)| ((*pr as f64) / tot) as f32)
        .collect();
    (ids, probs)
}

/// Probability of `tok` in a sparse `(ids, probs)` distribution.
pub fn prob_of(dist: &(Vec<u32>, Vec<f32>), tok: u32) -> f32 {
    for (i, &id) in dist.0.iter().enumerate() {
        if id == tok {
            return dist.1[i];
        }
    }
    0.0
}

/// Residual distribution after a rejected draft: `max(0, q - p)` normalized to
/// sum 1. Falls back to `q` if the residual mass is zero.
pub fn residual_dist(
    q: &(Vec<u32>, Vec<f32>),
    p: &(Vec<u32>, Vec<f32>),
    vocab: usize,
) -> (Vec<u32>, Vec<f32>) {
    let mut r = vec![0f32; vocab];
    for (i, &id) in q.0.iter().enumerate() {
        if (id as usize) < vocab {
            r[id as usize] = q.1[i];
        }
    }
    for (i, &id) in p.0.iter().enumerate() {
        if (id as usize) < vocab {
            r[id as usize] -= p.1[i];
        }
    }
    let mut ids = Vec::new();
    let mut probs = Vec::new();
    let mut sum = 0.0f64;
    for (i, &v) in r.iter().enumerate() {
        if v > 0.0 {
            ids.push(i as u32);
            probs.push(v);
            sum += v as f64;
        }
    }
    if sum <= 0.0 {
        return (q.0.clone(), q.1.clone());
    }
    for pr in &mut probs {
        *pr = ((*pr as f64) / sum) as f32;
    }
    (ids, probs)
}

pub struct Sampler {
    rng: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        // splitmix64 mix so small/zero seeds are fine; xorshift state must be nonzero.
        let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^= z >> 31;
        Self {
            rng: if z == 0 { 0x9E3779B97F4A7C15 } else { z },
        }
    }

    fn next_u64(&mut self) -> u64 {
        // xorshift64*
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }

    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64)
    }

    /// Uniform draw in `[0, 1)` from this sampler's stream (used for draft
    /// acceptance tests in speculative decoding).
    pub fn next_uniform(&mut self) -> f64 {
        self.next_f64()
    }

    /// Sample one token from an explicit `(ids, probs)` distribution.
    pub fn sample_dist(&mut self, ids: &[u32], probs: &[f32]) -> u32 {
        if ids.is_empty() {
            return 0;
        }
        let r = self.next_f64();
        let mut acc = 0.0f64;
        for (i, &id) in ids.iter().enumerate() {
            acc += probs[i] as f64;
            if r < acc {
                return id;
            }
        }
        *ids.last().unwrap()
    }

    /// Sample the next token from `logits` given the full token `history` (prompt +
    /// generated so far). `logits` is not modified.
    pub fn sample(&mut self, logits: &[f32], history: &[u32], p: &SamplingParams) -> u32 {
        let (ids, probs) = build_dist(logits, history, p);
        if p.is_greedy() || p.temperature <= 0.0 {
            // Greedy must not consume RNG (matches the historical fast path).
            return ids.first().copied().unwrap_or(0);
        }
        self.sample_dist(&ids, &probs)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_and_penalties() {
        let mut s = Sampler::new(1);
        let logits = vec![0.1, 2.0, 1.5, -1.0];
        let p = SamplingParams::default();
        assert_eq!(s.sample(&logits, &[], &p), 1);
        // repetition penalty pushes token 1 below token 2
        let mut p2 = SamplingParams::default();
        p2.repeat_penalty = 4.0;
        assert_eq!(s.sample(&logits, &[1], &p2), 2);
        // presence penalty subtracts 0.4 -> token 1 (2.0-0.4=1.6) still beats token 2 (1.5)
        let mut p3 = SamplingParams::default();
        p3.presence_penalty = 0.4;
        assert_eq!(s.sample(&logits, &[1], &p3), 1);
        // subtract 1.0 -> token 1 becomes 1.0, token 2 (1.5) wins
        let mut p4 = SamplingParams::default();
        p4.presence_penalty = 1.0;
        assert_eq!(s.sample(&logits, &[1], &p4), 2);
    }

    #[test]
    fn seeded_sampling_is_deterministic() {
        let logits: Vec<f32> = (0..64).map(|i| (i as f32 * 0.17).sin()).collect();
        let mut p = SamplingParams::default();
        p.temperature = 0.8;
        p.top_p = 0.9;
        p.top_k = 32;
        p.seed = 42;
        let mut a = Sampler::new(p.seed);
        let mut b = Sampler::new(p.seed);
        let ra: Vec<u32> = (0..16).map(|_| a.sample(&logits, &[], &p)).collect();
        let rb: Vec<u32> = (0..16).map(|_| b.sample(&logits, &[], &p)).collect();
        assert_eq!(ra, rb);
        // all within top-32 of the logits
        let mut order: Vec<usize> = (0..64).collect();
        order.sort_by(|&x, &y| logits[y].partial_cmp(&logits[x]).unwrap());
        let top: std::collections::HashSet<u32> = order[..32].iter().map(|&i| i as u32).collect();
        assert!(ra.iter().all(|t| top.contains(t)));
    }

    #[test]
    fn distribution_and_residual() {
        let logits = vec![2.0, 1.0, -1.0, 0.5];
        let mut p = SamplingParams::default();
        p.temperature = 1.0;
        let (ids, probs) = build_dist(&logits, &[], &p);
        assert_eq!(ids.len(), 4);
        let s: f32 = probs.iter().sum();
        assert!((s - 1.0).abs() < 1e-5, "sum {s}");
        assert!((prob_of(&(ids.clone(), probs.clone()), 0) - 0.6094).abs() < 1e-3);
        // full rejection: q puts all mass on token 1, p on token 0 -> residual is {1:1}
        let q = (vec![1u32], vec![1.0f32]);
        let pp = (vec![0u32], vec![1.0f32]);
        let r = residual_dist(&q, &pp, 4);
        assert_eq!(r.0, vec![1u32]);
        assert!((r.1[0] - 1.0).abs() < 1e-6);
        // partial overlap: q={0:0.6,2:0.4}, p={0:0.5,3:0.5} -> residual {0:0.1,2:0.4} => {0.2,0.8}
        let q = (vec![0u32, 2u32], vec![0.6f32, 0.4]);
        let pp = (vec![0u32, 3u32], vec![0.5f32, 0.5]);
        let r = residual_dist(&q, &pp, 4);
        assert_eq!(r.0, vec![0u32, 2u32]);
        assert!((r.1[0] - 0.2).abs() < 1e-5);
        assert!((r.1[1] - 0.8).abs() < 1e-5);
        // top-p truncation + normalization
        let mut tp = SamplingParams::default();
        tp.temperature = 1.0;
        tp.top_p = 0.6;
        let (ids, probs) = build_dist(&logits, &[], &tp);
        let s: f32 = probs.iter().sum();
        assert!((s - 1.0).abs() < 1e-5);
        assert!(ids.len() < 4);
    }
}
