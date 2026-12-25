import io

p = 'crates/inferdna2-serve/src/server.rs'
s = open(p, encoding='utf-8').read()

# ---------------------------------------------------------------- helpers
old = '''fn parse_max_tokens(v: &Value, default_max: usize) -> usize {'''
new = '''/// OpenAI `n` (number of choices); absent/null => 1, integer 1..=8 else 400.
fn parse_n(v: &Value) -> Result<usize, String> {
    let Some(nv) = v.get("n") else { return Ok(1) };
    if nv.is_null() {
        return Ok(1);
    }
    let n = nv.as_u64().ok_or("n must be an integer between 1 and 8")? as usize;
    if !(1..=8).contains(&n) {
        return Err("n must be an integer between 1 and 8".into());
    }
    Ok(n)
}

/// Aggregate `usage` for `n` choices: prompt tokens counted once, completion
/// tokens summed across choices, cached tokens from the first choice.
fn usage_of_many(results: &[GenResult]) -> Value {
    let prompt = results.first().map(|r| r.prompt_tokens).unwrap_or(0);
    let cached = results.first().map(|r| r.cached_tokens).unwrap_or(0);
    let completion: usize = results.iter().map(|r| r.tokens.len()).sum();
    json!({
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached}
    })
}

fn parse_max_tokens(v: &Value, default_max: usize) -> usize {'''
assert old in s
s = s.replace(old, new, 1)

# ---------------------------------------------------------------- chat
start = s.index('    let rx = match submit(sh, prompt, params, image_ranges) {')
end_marker = '    // ---------- streaming ----------\n'
end = s.index(end_marker, start)
chat_new = '''    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    if stream_mode && n > 1 {
        return send_error(
            stream,
            400,
            "n>1 is not supported with stream=true (use non-streaming requests)",
        );
    }
    let mut nonstream_results: Vec<GenResult> = Vec::new();
    if !stream_mode {
        for i in 0..n {
            let mut pi = params.clone();
            if i > 0 && pi.sampling.temperature > 0.0 {
                pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
            }
            let rx = match submit(sh, prompt.clone(), pi, image_ranges.clone()) {
                Ok(rx) => rx,
                Err(e) => return send_error(stream, 500, &e),
            };
            let mut result: Option<GenResult> = None;
            let mut err: Option<String> = None;
            for ev in rx {
                match ev {
                    Event::Token { .. } => {}
                    Event::Done(r) => result = Some(r),
                    Event::Error(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = err {
                return send_error(stream, 500, &e);
            }
            let Some(r) = result else {
                return send_error(stream, 500, "generation ended without a result");
            };
            nonstream_results.push(r);
        }
    }
    let id = format!("chatcmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
        let stamp = unix_us();
        let usage = usage_of_many(&nonstream_results);
        let n_note = if n > 1 {
            format!(" [n={n}]")
        } else {
            String::new()
        };
        let mut choices = Vec::with_capacity(nonstream_results.len());
        for (i, mut r) in nonstream_results.into_iter().enumerate() {
            let parsed = if tools_on {
                parse_tool_response(&r.text)
            } else {
                None
            };
            let tool_note = match &parsed {
                Some(p) => format!(" [tool_calls={}]", p.calls.len()),
                None => String::new(),
            };
            if !sh.quiet {
                eprintln!(
                    "[serve] chat {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}{}{}",
                    id,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.prefill_tokens,
                    r.tokens.len(),
                    r.prefill_ms,
                    r.decode_ms,
                    r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                    if r.finish_reason == "length" { " [length]" } else { "" },
                    tool_note,
                    n_note
                );
            }
            let (message, finish_reason) = match &parsed {
                Some(p) => (
                    json!({
                        "role": "assistant",
                        "content": p.content.clone().map(Value::String).unwrap_or(Value::Null),
                        "tool_calls": tool_calls_json(&p.calls, stamp + i as u128),
                    }),
                    "tool_calls".to_string(),
                ),
                None => (
                    json!({"role": "assistant", "content": std::mem::take(&mut r.text)}),
                    r.finish_reason.clone(),
                ),
            };
            choices.push(json!({
                "index": i,
                "message": message,
                "logprobs": if want_logprobs { chat_logprobs(&r, &sh.tok) } else { Value::Null },
                "finish_reason": finish_reason
            }));
        }
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "chat.completion", "created": created, "model": model,
                "choices": choices,
                "usage": usage
            }),
        );
    }
    let rx = match submit(sh, prompt, params, image_ranges) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
'''
s = s[:start] + chat_new + s[end:]

# ---------------------------------------------------------------- completions
start = s.index('    let rx = match submit(sh, prompt_ids, params, Vec::new()) {')
end_marker = '    write_sse_head(stream)?;\n    let base = json!({"id": id, "object": "text_completion"'
end = s.index(end_marker, start)
comp_new = '''    let n = match parse_n(&v) {
        Ok(n) => n,
        Err(e) => return send_error(stream, 400, &e),
    };
    if stream_mode && n > 1 {
        return send_error(
            stream,
            400,
            "n>1 is not supported with stream=true (use non-streaming requests)",
        );
    }
    let mut nonstream_results: Vec<GenResult> = Vec::new();
    if !stream_mode {
        for i in 0..n {
            let mut pi = params.clone();
            if i > 0 && pi.sampling.temperature > 0.0 {
                pi.sampling.seed = pi.sampling.seed.wrapping_add(i as u64);
            }
            let rx = match submit(sh, prompt_ids.clone(), pi, Vec::new()) {
                Ok(rx) => rx,
                Err(e) => return send_error(stream, 500, &e),
            };
            let mut result: Option<GenResult> = None;
            let mut err: Option<String> = None;
            for ev in rx {
                match ev {
                    Event::Token { .. } => {}
                    Event::Done(r) => result = Some(r),
                    Event::Error(e) => {
                        err = Some(e);
                        break;
                    }
                }
            }
            if let Some(e) = err {
                return send_error(stream, 500, &e);
            }
            let Some(r) = result else {
                return send_error(stream, 500, "generation ended without a result");
            };
            nonstream_results.push(r);
        }
    }
    let id = format!("cmpl-{}", unix_us());
    let created = unix_now();
    let model = get_str(&v, "model").unwrap_or_else(|| sh.model_id.clone());
    if !stream_mode {
        let usage = usage_of_many(&nonstream_results);
        let n_note = if n > 1 {
            format!(" [n={n}]")
        } else {
            String::new()
        };
        let mut choices = Vec::with_capacity(nonstream_results.len());
        for (i, r) in nonstream_results.into_iter().enumerate() {
            if !sh.quiet {
                eprintln!(
                    "[serve] completion {}: {} prompt tok ({} cached, {} new), {} gen tok, {:.0} ms prompt, {:.0} ms gen ({:.1} tok/s){}",
                    id,
                    r.prompt_tokens,
                    r.cached_tokens,
                    r.prefill_tokens,
                    r.tokens.len(),
                    r.prefill_ms,
                    r.decode_ms,
                    r.tokens.len() as f64 / (r.decode_ms / 1000.0).max(1e-9),
                    n_note
                );
            }
            choices.push(json!({
                "text": r.text,
                "index": i,
                "logprobs": if want_logprobs { completion_logprobs(&r, &sh.tok) } else { Value::Null },
                "finish_reason": r.finish_reason
            }));
        }
        return send_json(
            stream,
            200,
            &json!({
                "id": id, "object": "text_completion", "created": created, "model": model,
                "choices": choices,
                "usage": usage
            }),
        );
    }
    let rx = match submit(sh, prompt_ids, params, Vec::new()) {
        Ok(rx) => rx,
        Err(e) => return send_error(stream, 500, &e),
    };
'''
s = s[:start] + comp_new + s[end:]

# ---------------------------------------------------------------- tests
old = '''    #[test]
    fn parse_logit_bias_accepts_and_validates() {'''
new = '''    #[test]
    fn parse_n_accepts_and_validates() {
        assert_eq!(parse_n(&json!({})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": null})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": 1})).unwrap(), 1);
        assert_eq!(parse_n(&json!({"n": 8})).unwrap(), 8);
        for bad in [
            json!({"n": 0}),
            json!({"n": 9}),
            json!({"n": -1}),
            json!({"n": 1.5}),
            json!({"n": "2"}),
            json!({"n": true}),
        ] {
            assert!(parse_n(&bad).is_err(), "should reject {bad}");
        }
    }

    #[test]
    fn parse_logit_bias_accepts_and_validates() {'''
assert old in s
s = s.replace(old, new, 1)

open(p, 'w', encoding='utf-8', newline='').write(s)
print('n patch applied')
