"""Compare the Rust tokenizer (`inf tok`) against the reference HF `tokenizer.json`.

Usage: python scripts/tok_parity.py [model.gguf] [tokenizer.json]
"""
import re
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from tokenizers import Tokenizer

MODEL = sys.argv[1] if len(sys.argv) > 1 else r"models\Qwen3-0.6B-Q4_K_M.gguf"
TOKJSON = sys.argv[2] if len(sys.argv) > 2 else r"models\ref\tokenizer.json"
INF = r"target\release\inf.exe"

CASES = [
    "Hello, world! The quick brown fox.",
    "What is 2+2?",
    "  leading and   multiple   spaces",
    "line one\nline two\n\nline three",
    "I'm sure we'll see they've can't won't",
    "def foo(x):\n    return x * 2  # comment\n",
    "numbers: 1234567890 3.14159 -42 1e-9",
    "punct!!! ??? ... -- ()[]{} <> /\\ | @#$%^&*",
    "CamelCase snake_case SCREAMING_SNAKE",
    "The year 2026 and the date 2026-12-17.",
    "tabs\tand\tnewlines\n",
    "a",
    "",
    "你好，世界！这是一个测试。",
    "日本語のテキストもテストします。",
    "Emoji: 🚀🔥✨ done",
    # ChatML with special tokens inline (added-token handling)
    "<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
]

# Optional extra cases read from a UTF-8 file (one per line, \n escapes expanded).
if len(sys.argv) > 3:
    with open(sys.argv[3], "r", encoding="utf-8") as f:
        for line in f:
            CASES.append(line.rstrip("\n").replace("\\n", "\n").replace("\\t", "\t"))

ref = Tokenizer.from_file(TOKJSON)
pat = re.compile(r"tokens \((\d+)\): \[(.*?)\]")
fails = 0
for i, text in enumerate(CASES):
    try:
        ref_ids = ref.encode(text, add_special_tokens=False).ids
    except Exception as e:
        print(f"[{i}] reference encode failed: {e}")
        continue
    p = subprocess.run([INF, "tok", MODEL, text], capture_output=True, text=True, encoding="utf-8")
    m = pat.search(p.stdout)
    if not m:
        print(f"[{i}] FAIL (no tokens line) text={text!r}\n{p.stdout}\n{p.stderr}")
        fails += 1
        continue
    got = [int(x.strip()) for x in m.group(2).split(",") if x.strip()]
    ok = got == ref_ids
    if not ok:
        fails += 1
        print(f"[{i}] MISMATCH text={text!r}")
        print(f"    ref ({len(ref_ids)}): {ref_ids}")
        print(f"    got ({len(got)}): {got}")
        # report first differing position with pieces
        for k in range(min(len(got), len(ref_ids))):
            if got[k] != ref_ids[k]:
                print(
                    f"    first diff at {k}: ref={ref_ids[k]} ({ref.id_to_token(ref_ids[k])!r})"
                    f" got={got[k]} ({ref.id_to_token(got[k])!r})"
                )
                break
    else:
        print(f"[{i}] ok ({len(got)} tokens) {text[:40]!r}")
print(f"\n{len(CASES)} cases, {fails} mismatches")
sys.exit(1 if fails else 0)
