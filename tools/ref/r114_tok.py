# Round 114: generic Python-dict `.get()` rewrite for chat templates and
# reasoning_effort context helper + unit tests.
P = 'crates/inferdna2-tokenizer/src/lib.rs'
s = open(P, encoding='utf-8').read()


def rep(old, new, name=''):
    global s
    assert old in s, f'{name}: anchor not found: {old[:80]!r}'
    s = s.replace(old, new, 1)


# 1. Call rewrite_py_map_get after the explicit rewrites.
rep('''            .replace("tojson(separators=(\\",\\", \\":\\"))", "tojson");
        env.add_template("chat", &tmpl)
''', '''            .replace("tojson(separators=(\\",\\", \\":\\"))", "tojson");
        // Remaining Python-dict lookups (`message.get('role')`, `.get('key', default)`)
        // become minijinja item access / default filters (Qwen4's template uses
        // `message.get`, `call.get`, `tool_call.function.get`, ...).
        let tmpl = rewrite_py_map_get(&tmpl);
        env.add_template("chat", &tmpl)
''', 'call-map-get')

# 2. Replace the context! block with the helper call.
old_ctx = '''        // `reasoning_effort` is an Inkling-2 template variable (numeric effort
        // 0.9); other families validate it against their own string enums or
        // default it themselves, so only inject it for `pre == "inkling2"`.
        let ctx = if self.pre == "inkling2" {
            minijinja::context! {
                messages => msgs,
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                reasoning_effort => 0.9f64,
                tools => Vec::<String>::new(),
                bos_token => "",
                eos_token => "",
            }
        } else {
            minijinja::context! {
                messages => msgs,
                add_generation_prompt => true,
                enable_thinking => enable_thinking,
                tools => Vec::<String>::new(),
                bos_token => "",
                eos_token => "",
            }
        };
'''
assert old_ctx in s
s = s.replace(old_ctx, '''        // `reasoning_effort` is only injected for Inkling-2; see
        // `chat_template_context` (Muse's template validates a string enum and
        // defaults to `xhigh` when the variable is absent).
        let ctx = chat_template_context(&self.pre, msgs, enable_thinking);
''', 1)

# 3. Add helper + map-get rewriter before rewrite_py_str_methods.
anchor = '''/// Rewrite Python-style `ident.startswith(...)` / `ident.endswith(...)` calls in
/// GGUF chat templates into the minijinja functions registered by `render_chat`
'''
helper = '''/// Build the minijinja chat-template context. Only `pre == "inkling2"` gets
/// `reasoning_effort => 0.9` (the Inkling-2 template default); Muse and other
/// families validate their own string enums (`low|medium|high|xhigh`) or
/// default the variable themselves, so injecting a numeric 0.9 breaks them.
fn chat_template_context<M: serde::Serialize>(
    pre: &str,
    msgs: M,
    enable_thinking: bool,
) -> minijinja::Value {
    if pre == "inkling2" {
        minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
            reasoning_effort => 0.9f64,
            tools => Vec::<String>::new(),
            bos_token => "",
            eos_token => "",
        }
    } else {
        minijinja::context! {
            messages => msgs,
            add_generation_prompt => true,
            enable_thinking => enable_thinking,
            tools => Vec::<String>::new(),
            bos_token => "",
            eos_token => "",
        }
    }
}

/// Rewrite the remaining Python-dict lookups in a chat template into minijinja
/// item access: `.get('key')` -> `['key']`, `.get('key', default)` ->
/// `['key'] | default(default)`. Single-quoted literal keys only (as emitted by
/// the GGUF templates); values/defaults are passed through unchanged.
fn rewrite_py_map_get(tmpl: &str) -> String {
    let mut out = String::with_capacity(tmpl.len());
    let mut rest = tmpl;
    while let Some(pos) = rest.find(".get('") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos..];
        let key_start = 6; // ".get('"
        let Some(qrel) = after[key_start..].find('\\'') else {
            out.push_str(after);
            return out;
        };
        let key_end = key_start + qrel;
        let key = &after[key_start..key_end];
        let tail = &after[key_end + 1..];
        if let Some(t) = tail.strip_prefix(')') {
            out.push_str("['");
            out.push_str(key);
            out.push_str("']");
            rest = t;
        } else if let Some(t) = tail.strip_prefix(',') {
            let t = t.trim_start();
            match t.find(')') {
                Some(cend) => {
                    let default = t[..cend].trim_end();
                    out.push_str("['");
                    out.push_str(key);
                    out.push_str("'] | default(");
                    out.push_str(default);
                    out.push(')');
                    rest = &t[cend + 1..];
                }
                None => {
                    out.push_str(after);
                    return out;
                }
            }
        } else {
            // Not a literal-key get(); leave the text as-is and continue.
            out.push_str(&after[..key_end + 1]);
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

'''
assert anchor in s
s = s.replace(anchor, helper + anchor, 1)

# 4. Add unit tests.
old_tests = '''        let hms = strftime_now_format("%H:%M:%S");
        assert_eq!(hms.len(), 8, "{hms}");
        assert_eq!(hms.as_bytes()[2], b':');
        assert_eq!(hms.as_bytes()[5], b':');
    }
}
'''
new_tests = '''        let hms = strftime_now_format("%H:%M:%S");
        assert_eq!(hms.len(), 8, "{hms}");
        assert_eq!(hms.as_bytes()[2], b':');
        assert_eq!(hms.as_bytes()[5], b':');
    }

    #[test]
    fn reasoning_effort_only_injected_for_inkling2() {
        let mut env = minijinja::Environment::new();
        env.add_template("t", "{{ reasoning_effort | default('xhigh') }}")
            .unwrap();
        let tpl = env.get_template("t").unwrap();
        let msgs: Vec<(String, String)> = Vec::new();
        // Muse (and every non-inkling2 family): variable absent -> template default.
        let muse = tpl
            .render(chat_template_context("muse-glimmer", msgs.clone(), false))
            .unwrap();
        assert_eq!(muse, "xhigh");
        // Muse-like strict validation sees an allowed value, not numeric 0.9.
        let mut venv = minijinja::Environment::new();
        venv.add_template(
            "strict",
            "{% if reasoning_effort is defined and reasoning_effort not in ['low','medium','high','xhigh'] %}bad{% else %}{{ reasoning_effort | default('xhigh') }}{% endif %}",
        )
        .unwrap();
        let strict = venv.get_template("strict").unwrap();
        assert_eq!(
            strict
                .render(chat_template_context("muse-glimmer", msgs.clone(), false))
                .unwrap(),
            "xhigh"
        );
        // Inkling-2 still gets its numeric default 0.9.
        let ink = tpl
            .render(chat_template_context("inkling2", msgs, false))
            .unwrap();
        assert_eq!(ink, "0.9");
    }

    #[test]
    fn py_map_get_rewrite_handles_role_and_defaults() {
        assert_eq!(
            rewrite_py_map_get("message.get('role') == 'user'"),
            "message['role'] == 'user'"
        );
        assert_eq!(
            rewrite_py_map_get("item.get('text', '') | default('', true)"),
            "item['text'] | default('') | default('', true)"
        );
        assert_eq!(
            rewrite_py_map_get("tool_call.function.get('name', '')"),
            "tool_call.function['name'] | default('')"
        );
        // Non-literal keys are left untouched.
        assert_eq!(
            rewrite_py_map_get("message.get(key)"),
            "message.get(key)"
        );
    }
}
'''
assert old_tests in s
s = s.replace(old_tests, new_tests, 1)
open(P, 'w', encoding='utf-8', newline='').write(s)
print('tokenizer updated')
