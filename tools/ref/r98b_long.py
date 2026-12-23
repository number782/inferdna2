import os, re, subprocess, time, sys

ROOT = r"S:\work\inf"
EXE = os.path.join(ROOT, "target", "release", "inferdna2.exe")
M = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"
P2 = open(os.path.join(ROOT, "tools", "ref", "bench_p2_trim.txt"), encoding="utf-8").read().strip()
LONG = (P2 + "\n") * 4
LONG = LONG.strip()
ONEK = ((P2 + "\n") * 18).strip()

def run(tag, prompt, env=None, extra=None):
    e = os.environ.copy(); e.update(env or {})
    cmd = [EXE, "run", M, "--prompt", prompt, "--raw", "--max-new", "4", "--temp", "0", "--ctx", "2048", "--token-ids"] + (extra or [])
    outpath = os.path.join(ROOT, "tools", "ref", f"r98b_{tag}.err")
    outp = os.path.join(ROOT, "tools", "ref", f"r98b_{tag}.out")
    t = time.time()
    with open(outpath, "w", encoding="utf-8") as ef, open(outp, "w", encoding="utf-8") as of:
        p = subprocess.run(cmd, stdout=of, stderr=ef, env=e, timeout=400)
    err = open(outpath, encoding="utf-8", errors="replace").read()
    out = open(outp, encoding="utf-8", errors="replace").read()
    ids = re.search(r"generated ids: (\[[^\]]*\])", out)
    gen = re.search(r"generated (\d+) tokens in ([0-9.]+) ms \(([0-9.]+) tok/s\); decode_step avg ([0-9.]+) ms", err)
    pr = re.search(r"prompt processed in ([0-9.]+) ms", err)
    gpu = re.search(r"GPU offload: ([^\n]+)", err)
    steps = re.findall(r"\[muse\] pos=(\d+) total=([0-9.]+)ms qkv=([0-9.]+) attn=([0-9.]+) ffn=([0-9.]+) head=([0-9.]+)", err)
    print(f"=== {tag} === wall={time.time()-t:.1f}s rc={p.returncode}")
    if gpu: print("  gpu:", gpu.group(1)[:110])
    if pr: print("  prompt:", pr.group(1), "ms")
    if gen: print("  decode:", gen.group(2), "ms for", gen.group(1), "tokens ->", gen.group(4), "ms/step (reported)")
    if ids: print("  ids:", ids.group(1))
    for s in steps:
        print(f"  pos={s[0]} total={s[1]} qkv={s[2]} attn={s[3]} ffn={s[4]} head={s[5]}")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "long"):
        run("hyb1k", ONEK, {"INF_MUSE_PROF": "1"})
    if which in ("all", "cpu1k"):
        run("cpu1k", ONEK, {"INF_MUSE_PROF": "1"}, ["--ngl", "0"])
    if which in ("all", "serial1k"):
        run("serial1k", ONEK, {"INF_MUSE_PROF": "1", "INF_MUSE_ATTN_PAR": "0"})
    if which in ("all", "220"):
        run("hyb220", LONG, {"INF_MUSE_PROF": "1"})
    if which in ("all", "cpu220"):
        run("cpu220", LONG, {"INF_MUSE_PROF": "1"}, ["--ngl", "0"])
