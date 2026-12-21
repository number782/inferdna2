//! SentencePiece-style tokenizer (`tokenizer.ggml.model = "llama"`, ERNIE-4.5).
//! Ports llama.cpp `llm_tokenizer_spm_session`: split into UTF-8 chars, repeatedly
//! merge the adjacent pair whose concatenation is a vocab token with the highest
//! score, then resegment (byte fallback via `<0xXX>` tokens).

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};

#[derive(Clone, Copy)]
struct Bigram {
    score: f32,
    left: usize,
    right: usize,
    size: usize,
}
impl PartialEq for Bigram {
    fn eq(&self, o: &Self) -> bool {
        self.score == o.score && self.left == o.left && self.right == o.right && self.size == o.size
    }
}
impl Eq for Bigram {}
impl PartialOrd for Bigram {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Bigram {
    fn cmp(&self, o: &Self) -> Ordering {
        // max-heap: higher score first; tie -> smaller left index first.
        self.score
            .partial_cmp(&o.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| o.left.cmp(&self.left))
            .then_with(|| o.right.cmp(&self.right))
    }
}

struct Sym {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

/// `s` must already be whitespace-escaped (spaces -> U+2581) and have any leading
/// space prefix applied.
pub fn tokenize_spm(
    s: &str,
    tok_to_id: &HashMap<String, u32>,
    scores: &[f32],
    byte_tokens: &[u32; 256],
) -> Result<Vec<u32>, String> {
    let mut syms: Vec<Sym> = Vec::new();
    for (i, c) in s.char_indices() {
        let len = c.len_utf8();
        let idx = syms.len();
        syms.push(Sym {
            start: i,
            len,
            prev: idx as isize - 1,
            next: if i + len == s.len() { -1 } else { idx as isize + 1 },
        });
    }
    let mut queue: BinaryHeap<Bigram> = BinaryHeap::new();
    let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();
    let try_add = |left: isize,
                   right: isize,
                   syms: &Vec<Sym>,
                   queue: &mut BinaryHeap<Bigram>,
                   rev_merge: &mut HashMap<String, (usize, usize)>| {
        if left < 0 || right < 0 {
            return;
        }
        let l = &syms[left as usize];
        let r = &syms[right as usize];
        let text = &s[l.start..l.start + l.len + r.len];
        if let Some(&id) = tok_to_id.get(text) {
            let score = scores.get(id as usize).copied().unwrap_or(0.0);
            queue.push(Bigram {
                score,
                left: left as usize,
                right: right as usize,
                size: text.len(),
            });
            rev_merge.insert(text.to_string(), (left as usize, right as usize));
        }
    };
    for i in 1..syms.len() {
        try_add(i as isize - 1, i as isize, &syms, &mut queue, &mut rev_merge);
    }
    while let Some(bg) = queue.pop() {
        if syms[bg.left].len == 0
            || syms[bg.right].len == 0
            || syms[bg.left].len + syms[bg.right].len != bg.size
        {
            continue;
        }
        syms[bg.left].len += syms[bg.right].len;
        syms[bg.right].len = 0;
        let rnext = syms[bg.right].next;
        syms[bg.left].next = rnext;
        if rnext >= 0 {
            syms[rnext as usize].prev = bg.left as isize;
        }
        let lprev = syms[bg.left].prev;
        let lnext = syms[bg.left].next;
        try_add(lprev, bg.left as isize, &syms, &mut queue, &mut rev_merge);
        try_add(bg.left as isize, lnext, &syms, &mut queue, &mut rev_merge);
    }
    let mut out: Vec<u32> = Vec::new();
    let mut cur: isize = if syms.is_empty() { -1 } else { 0 };
    while cur >= 0 {
        let sym = &syms[cur as usize];
        if sym.len > 0 {
            let mut todo: Vec<(usize, usize)> = vec![(sym.start, sym.len)];
            while let Some((st, len)) = todo.pop() {
                let text = &s[st..st + len];
                if let Some(&id) = tok_to_id.get(text) {
                    out.push(id);
                    continue;
                }
                if let Some(&(l, r)) = rev_merge.get(text) {
                    todo.push((syms[r].start, syms[r].len));
                    todo.push((syms[l].start, syms[l].len));
                    continue;
                }
                // Byte fallback (SPM byte tokens <0xXX>).
                for &b in text.as_bytes() {
                    out.push(byte_tokens[b as usize]);
                }
            }
        }
        cur = sym.next;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spm_merge_and_byte_fallback() {
        let mut tok = HashMap::new();
        for (i, s) in ["\u{2581}a", "b", "\u{2581}ab", "a", "\u{2581}", "x"].iter().enumerate() {
            tok.insert(s.to_string(), i as u32);
        }
        let mut scores = vec![0.0f32; 8];
        scores[2] = 1.0; // "▁ab" preferred merge
        scores[0] = 0.5;
        scores[5] = 0.2;
        let mut bytes = [0u32; 256];
        for b in 0..256 {
            bytes[b] = 7; // dummy fallback id
        }
        // "▁ab" -> single token 2
        let out = tokenize_spm("\u{2581}ab", &tok, &scores, &bytes).unwrap();
        assert_eq!(out, vec![2]);
        // "xz" -> "x" (id 5) + fallback for 'z'
        let out = tokenize_spm("xz", &tok, &scores, &bytes).unwrap();
        assert_eq!(out, vec![5, 7]);
        // "▁a" + "b" merges to id 2; without "▁ab" present it would split
        let mut tok2 = tok.clone();
        tok2.remove("\u{2581}ab");
        let out = tokenize_spm("\u{2581}ab", &tok2, &scores, &bytes).unwrap();
        assert_eq!(out, vec![0, 1]);
    }
}
