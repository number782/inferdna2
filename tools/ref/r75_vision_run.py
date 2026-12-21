#!/usr/bin/env python3
"""Run a reference command, capture stdout/stderr raw + decoded UTF-8, time-boxed.

Usage: python tools/ref/r75_vision_run.py <name> <timeout_s> -- <exe> [args...]
Writes tools/ref/r75_vision_ref_<name>.out.txt / .err.txt (UTF-8, BOM stripped)
and prints a short summary (exit, duration, sizes, head/tail).
"""
import subprocess, sys, time, os, codecs

REF = os.path.dirname(os.path.abspath(__file__))

def decode(raw: bytes) -> str:
    if raw.startswith(codecs.BOM_UTF16_LE) or raw.startswith(codecs.BOM_UTF16_BE):
        return raw.decode("utf-16", errors="replace")
    # heuristic: UTF-16LE text without BOM has NUL in every odd byte
    if len(raw) >= 8 and raw.count(b"\x00") > len(raw) // 4:
        try:
            s = raw.decode("utf-16-le", errors="replace")
            return s
        except Exception:
            pass
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="replace")

def main():
    name = sys.argv[1]
    timeout = float(sys.argv[2])
    assert sys.argv[3] == "--"
    cmd = sys.argv[4:]
    t0 = time.time()
    ws_root = os.path.abspath(os.path.join(REF, "..", ".."))  # S:\work\inf
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=ws_root)
    timed_out = False
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        p.kill()
        try:
            out, err = p.communicate(timeout=20)
        except subprocess.TimeoutExpired:
            out, err = b"", b""
    dt = time.time() - t0
    out_s, err_s = decode(out), decode(err)
    op = os.path.join(REF, f"r75_vision_ref_{name}.out.txt")
    ep = os.path.join(REF, f"r75_vision_ref_{name}.err.txt")
    with open(op, "w", encoding="utf-8", newline="\n") as f:
        f.write(out_s)
    with open(ep, "w", encoding="utf-8", newline="\n") as f:
        f.write(err_s)
    with open(os.path.join(REF, f"r75_vision_ref_{name}.status.txt"), "w", encoding="utf-8") as f:
        f.write(f"exit={p.returncode} timed_out={timed_out} duration_s={dt:.2f}\ncmd={' '.join(cmd)}\n")
    print(f"[{name}] exit={p.returncode} timed_out={timed_out} duration={dt:.1f}s "
          f"out={len(out)}B->{len(out_s)}ch err={len(err)}B->{len(err_s)}ch")
    print(f"  out: {op}")
    print(f"  err: {ep}")
    for label, s in (("OUT", out_s), ("ERR", err_s)):
        lines = s.splitlines()
        print(f"  {label}: {len(lines)} lines; first 3: {lines[:3]}")
        print(f"  {label}: last 3: {lines[-3:]}")

if __name__ == "__main__":
    main()
