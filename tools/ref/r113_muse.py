# Round 113: update Muse page / STATUS / ROUNDS after fixing the
# reasoning_effort injection (only inject 0.9 for pre == "inkling2").
p = 'docs/MODELS/muse.md'
s = open(p, encoding='utf-8').read()

old15 = '| Status | Built and validated through rounds 70–112: greedy parity vs llama, prompt-lookup + DFlash2, vision, snapshots/prefix reuse, serve; short 8-gen **233.7 ms/step** measured (230–250 typical); prompt ~1.2 s warm short / ~3.4 s p2 / ~9.6 s cold first request. **Current-tree regression:** non-`--raw` chat/serve (`/v1/chat/completions`) and `--image` fail at Muse chat-template render after the round-112 `reasoning_effort` injection (see Limitations); `--raw` text runs and `/v1/completions` still work |'
new15 = '| Status | Built and validated through rounds 70–112 (round-113 fix: `render_chat` injects `reasoning_effort` only for `inkling2`, so Muse chat/serve/vision template rendering works again — verified via `tok --chat`, 157 tokens): greedy parity vs llama, prompt-lookup + DFlash2, vision, snapshots/prefix reuse, serve; short 8-gen **233.7 ms/step** measured (230–250 typical); prompt ~1.2 s warm short / ~3.4 s p2 / ~9.6 s cold first request |'
assert old15 in s
s = s.replace(old15, new15, 1)

old53_start = '**Current chat-template regression (round 112).**'
i = s.index(old53_start)
j = s.index('\n', i)
new53 = '**Chat template (round-113 fix).** `Tokenizer::render_chat` injected the Inkling-2 default `reasoning_effort => 0.9` into every template in round 112, which made Muse\'s template reject the value (`Unsupported reasoning_effort: 0.9. Expected one of: low, medium, high, xhigh`). Round 113 injects `0.9` only for `pre == "inkling2"`; Muse\'s template now renders with its own default (`xhigh`). `tok --chat` on the local Muse GGUF renders 157 tokens, so non-`--raw` `run`, `chat`, `/v1/chat/completions` and `--image`/`image_url` are unblocked again. (Muse has no `enable_thinking`; its template defaults to `xhigh`.)'
s = s[:i] + new53 + s[j:]

old68 = 'Decode/prefill and `--raw` speculation numbers are current (the round-112 template regression fails before generation and does not change them); chat/serve/vision timings are from rounds 70–101 as labelled.'
new68 = 'Decode/prefill and speculation numbers are current; chat/serve/vision timings are from rounds 70–101 as labelled. The round-112 `reasoning_effort` template regression was fixed in round 113 (see above).'
assert old68 in s
s = s.replace(old68, new68, 1)

old84 = '- **Current-tree regression (verified this round):** `run` without `--raw` and `tok --chat` fail at Muse chat-template render with `Unsupported reasoning_effort: 0.9. Expected one of: low, medium, high, xhigh` (the tokenizer supplies `0.9` for Inkling-2 to every template; Muse\'s template validates a string). `run --raw` text generation still works; all parity results above are from `--raw` runs / pre-round-112 chat tests.'
new84 = '- **Round-112 template regression (fixed in round 113):** `run` without `--raw` and `tok --chat` used to fail at Muse chat-template render with `Unsupported reasoning_effort: 0.9. Expected one of: low, medium, high, xhigh` because the tokenizer supplied the Inkling-2 default `0.9` to every template. `reasoning_effort` is now injected only for `pre == "inkling2"`; Muse `tok --chat` renders (157 tokens) and chat/serve/vision work again. Parity results above are from `--raw` runs / pre-round-112 chat tests (the graph did not change).'
assert old84 in s
s = s.replace(old84, new84, 1)

old96_start = '1. **Current chat-template regression (round 112):**'
i = s.index(old96_start)
j = s.index('\n', i)
new96 = '1. **Chat-template effort is fixed/default:** Muse has no `enable_thinking`; its template defaults `reasoning_effort` to `xhigh`, and `render_chat` now injects the numeric `0.9` only for `inkling2` (round-113 fix; the round-112 injection broke Muse `Unsupported reasoning_effort: 0.9`). No CLI flag selects `low|medium|high|xhigh` yet.'
s = s[:i] + new96 + s[j:]

s = s.replace('`/v1/chat/completions` currently blocked by the regression.', '`/v1/chat/completions` works (template path).')
s = s.replace('`render_chat` injects `reasoning_effort => 0.9` — the current Muse render failure', '`render_chat` injects `reasoning_effort => 0.9` only for `pre == "inkling2"` (round-113 fix); Muse uses its template default `xhigh`')
open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'docs/STATUS.md'
s = open(p, encoding='utf-8').read()
old = '- **113 (goal 6):** docs restructured: README 1433→~130 lines, active docs vs\n  `docs/HISTORY/` archive, canonical STATUS/INDEX/OPERATIONS, per-model pages,\n  compact ADR table, round index; all active/archive links checked.'
new = '- **113 (goal 6):** docs restructured: README 1433→~130 lines, active docs vs\n  `docs/HISTORY/` archive, canonical STATUS/INDEX/OPERATIONS, per-model pages,\n  compact ADR table, round index; all active/archive links checked. Also fixed\n  a round-112 chat-template regression: `reasoning_effort => 0.9` is now\n  injected only for `inkling2`, so Muse chat/serve/vision templates render\n  again (verified `tok --chat`); Qwen4 startup log no longer claims no\n  prefix reuse. Build/tests green.'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)

p = 'docs/HISTORY/ROUNDS.md'
s = open(p, encoding='utf-8').read()
old = 'No code behaviour changed (one stale log line fixed:\nQwen4 startup no longer says "no prompt-prefix reuse yet").'
new = 'Also two small fixes found during the docs audit: `render_chat` now injects\n`reasoning_effort => 0.9` only for `pre == "inkling2"` (the round-112\ninjection into every template broke Muse chat/serve/vision with\n`Unsupported reasoning_effort: 0.9`; verified `tok --chat`), and the Qwen4\nstartup log no longer says "no prompt-prefix reuse yet".'
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('muse/status/rounds updated')
