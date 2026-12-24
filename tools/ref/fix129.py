p = 'tools/ref/r129_docs.py'
lines = open(p, encoding='utf-8').read().splitlines(True)
start = end = None
for i, l in enumerate(lines):
    if l.startswith("     '  (Qwen4/Qwen3.5 template) into `choices[0].message = {\"role\":\"assistant\","):
        start = i
        end = i + 1
        break
assert start is not None and end is not None, (start, end)
new = '''     \'\'\'  (Qwen4/Qwen3.5 template) into `choices[0].message = {"role":"assistant",
  "content":prose_or_null,"tool_calls":[{"id":"call_<hex>","type":"function",
  "function":{"name":…,"arguments":"<json string>"}}]}` with
  `finish_reason:"tool_calls"`. **Round 129 prose:** non-whitespace text
  outside `<tool_call>` blocks is preserved as `content` (trimmed pieces joined
  with `\\n`; pure markup => `content:null`; never raw markup in content);
  malformed block/no parsable block falls back to plain content. Qwen4 emits
  leading prose (`"I'll check the weather in Paris for you right away."`) before
  its XML call; live Qwen4 now returns `tool_calls` `get_weather`/`{"city":"Paris"}` + that prose; tool-result follow-up -> `"The weather in Paris is
  currently 15°C with cloudy conditions."` (192/53 prompt cached); buffered
  stream = role + prose content delta + `delta.tool_calls` + finish; no-tools
  chat `"The capital of France is **Paris**."`.\'\'\'),
'''
lines[start:end + 1] = [new]
open(p, 'w', encoding='utf-8', newline='').write(''.join(lines))
print('fixed lines', start + 1, end + 1)
