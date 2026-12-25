import os

ROOT = r"S:\work\inf"
SW = os.path.join(ROOT, "tools", "ref", "scan_work")
REF = os.path.join(ROOT, "tools", "ref")
PAIRS = [
    ("r133_batch_report.md", "qwen4_batch_r133.md"),
    ("r133_femto_report.md", "femto_gpu_r133.md"),
    ("r133_muse_report.md", "muse_gpu_r133.md"),
    ("r133_q35mtp_report.md", "qwen35_mtp_r133.md"),
    ("r133_qwen3_report.md", "qwen3_cache_r133.md"),
    ("r133_schema_report.md", "json_schema_r133.md"),
    ("r133_serve_report.md", "serve_r133.md"),
]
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
    open(os.path.join(REF, dst), "w", encoding="utf-8", newline="").write(t)
    rem = sum(t.count(k) for k in ["â€", "âˆ", "â†", "Ã—", "Ã©", "â‰", "ðŸ", "â"])
    print(dst, "fixed", nfix, "remaining", rem, "bytes", len(t))
