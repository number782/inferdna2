p=r'crates\inf-serve\src\session.rs'
t=open(p,encoding='utf-8').read()
a=t.index('    pub fn generate(')
b=t.index('\n}\n\n/// Parse a profile JSON file', a)
new = r'''    /// Reset target + draft KV and the prompt-prefix cache (error path).
    fn reset_state(&mut self) {
        self.runner.reset();
        self.kv_tokens.clear();
        if let Some(d) = self.draft.as_mut() {
            d.reset();
        }
    }

    pub fn generate(
        &mut self,
        prompt: &[u32],
        params: &GenParams,
        on_token: &mut dyn FnMut(u32, &str),
    ) -> Result<GenResult, String> {
        if prompt.is_empty() {
            return Err("prompt is empty".into());
        }
        if prompt.len() >= self.ctx as usize {
            return Err(format!(
                "prompt ({} tokens) does not fit in context {}; raise --ctx",
                prompt.len(),
                self.ctx
            ));
        }
        let tokz = self.tok.clone();
        let spec_active = params.sampling.is_greedy()
            && matches!(self.spec_mode, SpecMode::Prompt | SpecMode::Draft)
            && params.max_new > 0;
        // ---- prompt-prefix reuse ----
        // Resume from the longest common prefix with the token sequence currently in
        // the KV cache. Always leave at least the last prompt token to prefill so the
        // final prompt logits come from a fresh forward pass; positions after the
        // reused prefix are overwritten by the suffix prefill before they are read.
        let lcp = common_prefix_len(&self.kv_tokens, prompt);
        let reuse = if lcp >= prompt.len() {
            prompt.len().saturating_sub(1)
        } else {
            lcp
        };
        if reuse == 0 {
            self.runner.reset();
            self.kv_tokens.clear();
            if let Some(d) = self.draft.as_mut() {
                d.reset();
            }
        } else {
            self.runner.set_pos(reuse as u32);
            self.kv_tokens.truncate(reuse);
            if let Some(d) = self.draft.as_mut() {
                d.set_pos(reuse as u32);
            }
        }
        let prefill_ids = &prompt[reuse..];
        let t0 = Instant::now();
        if let Err(e) = self.runner.prefill(prefill_ids) {
            self.reset_state();
            return Err(e);
        }
        // Keep the draft model's KV in lockstep with the target (it is loaded only
        // when --spec draft/auto with --draft; all tokens share the target tokenizer).
        if let Some(d) = self.draft.as_mut() {
            if let Err(e) = d.prefill(prefill_ids) {
                self.reset_state();
                return Err(format!("draft prefill: {e}"));
            }
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let mut logits = self.runner.logits();
        let mut history: Vec<u32> = prompt.to_vec();
        let mut generated: Vec<u32> = Vec::new();
        // Exact token sequence currently in the KV cache (target + draft).
        let mut kv_tokens: Vec<u32> = prompt.to_vec();
        let mut sampler = Sampler::new(params.sampling.seed);
        let mut text = String::new();
        let mut finish_reason = "length".to_string();
        let mut spec_drafted = 0usize;
        let mut spec_accepted = 0usize;
        let t1 = Instant::now();

        if !spec_active {
            // ---- baseline loop (non-spec / non-greedy) ----
            for _ in 0..params.max_new {
                let tok = sampler.sample(&logits, &history, &params.sampling);
                if let EmitResult::Stop = emit_candidate(
                    tok,
                    params,
                    &tokz,
                    &mut history,
                    &mut generated,
                    &mut text,
                    on_token,
                ) {
                    finish_reason = "stop".into();
                    break;
                }
                if generated.len() >= params.max_new {
                    break;
                }
                if let Err(e) = self.runner.decode_token(tok) {
                    self.reset_state();
                    return Err(e);
                }
                kv_tokens.push(tok);
                if let Some(d) = self.draft.as_mut() {
                    if let Err(e) = d.decode_token(tok) {
                        self.reset_state();
                        return Err(format!("draft decode: {e}"));
                    }
                }
                logits = self.runner.logits();
            }
        } else {
            // ---- speculative loop (greedy only; target output is argmax-exact) ----
            while generated.len() < params.max_new {
                let remaining = params.max_new - generated.len();
                let k_eff = (self.spec_k as usize).min(remaining);
                let mut drafts: Vec<u32> = Vec::new();
                if remaining > 1 && k_eff > 0 {
                    match self.spec_mode {
                        SpecMode::Draft => {
                            if let Some(d) = self.draft.as_mut() {
                                let mut d_logits = d.logits();
                                for j in 0..k_eff {
                                    let t = argmax(&d_logits);
                                    drafts.push(t);
                                    if let Err(e) = d.decode_token(t) {
                                        self.reset_state();
                                        return Err(format!("draft decode: {e}"));
                                    }
                                    if j + 1 < k_eff {
                                        d_logits = d.logits();
                                    }
                                }
                            }
                        }
                        SpecMode::Prompt => {
                            drafts = prompt_lookup_draft(
                                &history,
                                self.spec_ngram as usize,
                                k_eff,
                            );
                        }
                        _ => {}
                    }
                }
                if drafts.is_empty() {
                    // Normal single-token greedy step (also keeps draft KV synced).
                    let tok = argmax(&logits);
                    if let EmitResult::Stop = emit_candidate(
                        tok,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        on_token,
                    ) {
                        finish_reason = "stop".into();
                        break;
                    }
                    if generated.len() >= params.max_new {
                        break;
                    }
                    if let Err(e) = self.runner.decode_token(tok) {
                        self.reset_state();
                        return Err(e);
                    }
                    kv_tokens.push(tok);
                    if let Some(d) = self.draft.as_mut() {
                        if let Err(e) = d.decode_token(tok) {
                            self.reset_state();
                            return Err(format!("draft decode: {e}"));
                        }
                    }
                    logits = self.runner.logits();
                    continue;
                }
                // Verify the draft block in one target forward pass.
                let base = kv_tokens.len() as u32;
                let lds = match self.runner.verify_drafts(&drafts) {
                    Ok(v) => v,
                    Err(e) => {
                        self.reset_state();
                        return Err(e);
                    }
                };
                let k = drafts.len();
                let mut r = k;
                let mut next = 0u32;
                for i in 0..k {
                    let pred = argmax(if i == 0 { &logits } else { &lds[i - 1] });
                    if pred != drafts[i] {
                        r = i;
                        next = pred;
                        break;
                    }
                }
                if r == k {
                    next = argmax(&lds[k - 1]);
                }
                spec_drafted += k;
                spec_accepted += r;
                // Emit accepted drafts then the target's own token (replacement at a
                // mismatch, or the bonus token when the whole block was accepted).
                let max_emit = params.max_new - generated.len();
                let mut emitted = 0usize;
                let mut stopped = false;
                for &t in drafts.iter().take(r) {
                    if emitted >= max_emit {
                        break;
                    }
                    match emit_candidate(
                        t,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        on_token,
                    ) {
                        EmitResult::Continue => emitted += 1,
                        EmitResult::Stop => {
                            stopped = true;
                            break;
                        }
                    }
                }
                if !stopped && emitted < max_emit {
                    match emit_candidate(
                        next,
                        params,
                        &tokz,
                        &mut history,
                        &mut generated,
                        &mut text,
                        on_token,
                    ) {
                        EmitResult::Continue => emitted += 1,
                        EmitResult::Stop => stopped = true,
                    }
                }
                if stopped {
                    finish_reason = "stop".into();
                }
                // Roll back target/draft KV past rejected drafts (and any un-emitted
                // accepted drafts when max_new cut the block short).
                let keep_drafts = emitted.min(r);
                let new_pos = base + keep_drafts as u32;
                self.runner.set_pos(new_pos);
                if let Some(d) = self.draft.as_mut() {
                    d.set_pos(new_pos);
                }
                kv_tokens.truncate(base as usize + keep_drafts);
                if stopped || generated.len() >= params.max_new {
                    break;
                }
                // Continuing: emitted == r + 1 and `next` is the last emitted token,
                // not yet in either KV cache. Feed it so both caches end at the full
                // generated prefix and the target logits predict the following token.
                if emitted <= r {
                    break;
                }
                if let Err(e) = self.runner.decode_token(next) {
                    self.reset_state();
                    return Err(e);
                }
                if let Some(d) = self.draft.as_mut() {
                    if let Err(e) = d.decode_token(next) {
                        self.reset_state();
                        return Err(format!("draft decode: {e}"));
                    }
                }
                kv_tokens.push(next);
                logits = self.runner.logits();
            }
        }
        let decode_ms = t1.elapsed().as_secs_f64() * 1000.0;
        // KV content after generation: prompt + every token fed through decode /
        // accepted-and-verified (the last emitted token on a stop/max_new boundary is
        // often not fed, matching the baseline bookkeeping).
        self.kv_tokens.clear();
        self.kv_tokens.extend_from_slice(&kv_tokens);
        let text_final = if finish_reason == "stop" {
            // Trim a trailing stop string if it was matched on the last token.
            match earliest_stop(&text, &params.stop_strings) {
                Some(p) => text[..p].to_string(),
                None => text,
            }
        } else {
            text
        };
        Ok(GenResult {
            tokens: generated,
            text: text_final,
            prompt_tokens: prompt.len(),
            cached_tokens: reuse,
            prefill_tokens: prefill_ids.len(),
            prefill_ms,
            decode_ms,
            finish_reason,
            spec_drafted,
            spec_accepted,
        })
    }'''
t=t[:a]+new+t[b:]
# add GenResult fields
old='''    pub decode_ms: f64,
    pub finish_reason: String,
}'''
new2='''    pub decode_ms: f64,
    pub finish_reason: String,
    /// Speculative decoding: draft tokens proposed (0 when spec is off).
    pub spec_drafted: usize,
    /// Speculative decoding: draft tokens accepted by target greedy verification.
    pub spec_accepted: usize,
}'''
assert old in t
t=t.replace(old,new2,1)
open(p,'w',encoding='utf-8',newline='\n').write(t)
print('generate rewritten, len',len(t))
