import os

ROOT = r"S:\work\inf"
SW = os.path.join(ROOT, "tools", "ref", "scan_work")
REF = os.path.join(ROOT, "tools", "ref")
PAIRS = [
    ("r132_batch_report.md", "qwen4_batch_r132.md"),
    ("r132_femto_report.md", "femto_gpu_r132.md"),
    ("r132_muse_report.md", "muse_gpu_r132.md"),
    ("r132_cache_report.md", "qwen3_cache_r132.md"),
    ("r132_schema_report.md", "json_schema_r132.md"),
    ("r132_streamlogprobs_report.md", "streamlogprobs_r132.md"),
]
MAP = {
    "â†’": "→", "âˆ’": "−", "Ã—": "×", "â‰¥": "≥", "â‰¤": "≤",
    "â€“": "–", "â€”": "—", "â€™": "’", "â€œ": "“", "â€\x9d": "”",
    "â€¦": "…", "Ã©": "é", "â‚¬": "€", "â„¢": "™", "Â ": " ",
    "Â·": "·", "â‰ˆ": "≈", "Ã·": "÷", "Ã±": "ñ", "Ã¼": "ü",
    "Ã¶": "ö", "Ã¤": "ä", "ÃŸ": "ß", "ðŸš€": "🚀", "ðŸŒ": "🌍",
    "âœ¨": "✨", "âœ“": "✓", "âœ—": "✗", "â‰¡": "≡", "â‰ ": "≠",
    "âˆž": "∞", "â†‘": "↑", "â†“": "↓", "â‡’": "⇒", "âˆš": "√",
    "âˆ«": "∫", "âˆ‚": "∂", "âˆ†": "∆", "âˆ‡": "∇", "âˆ‘": "∑",
    "Ã": "À",  # fallback marker if any
}
for src, dst in PAIRS:
    s = open(os.path.join(SW, src), encoding="utf-8").read()
    out = []
    nfix = 0
    for l in s.splitlines(True):
        if any(m in l for m in ["â", "Ã", "Â", "ð"]):
            try:
                f = l.encode("cp1252").decode("utf-8")
                out.append(f)
                nfix += 1
                continue
            except Exception:
                pass
        out.append(l)
    t = "".join(out)
    for k, v in MAP.items():
        t = t.replace(k, v)
    open(os.path.join(REF, dst), "w", encoding="utf-8", newline="").write(t)
    rem = sum(t.count(k) for k in ["â€", "âˆ", "â†", "Ã—", "Ã©", "â‰", "ðŸ", "â€"])
    print(dst, "fixed_lines", nfix, "remaining_mojibake", rem, "bytes", len(t))
