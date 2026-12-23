import os, re, subprocess, time, sys

ROOT = r"S:\work\inf"
EXE = os.path.join(ROOT, "target", "release", "inferdna2.exe")
M = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"
DRAFT = r"S:\qwen4\dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"
P2 = open(os.path.join(ROOT, "tools", "ref", "bench_p2_trim.txt"), encoding="utf-8").read().strip()

def run(tag, args, env=None, timeout=300):
    e = os.environ.copy()
    if env:
        e.update(env)
    t = time.time()
    p = subprocess.run([EXE, "run", M] + args, capture_output=True, text=True, timeout=timeout, env=e)
    out = p.stdout + p.stderr
    ids = re.search(r"generated ids: (\[[^\]]*\])", out)
    gen = re.search(r"generated (\d+) tokens in ([0-9.]+) ms \(([0-9.]+) tok/s\); decode_step avg ([0-9.]+) ms", out)
    spec = re.search(r"drafted (\d+) tokens, accepted (\d+)", out)
    gpu = re.search(r"GPU offload: ([^\n]+)", out)
    tps = re.search(r"prompt processed in ([0-9.]+) ms", out)
    if not ids or not gen:
        print(tag, "FAILED rc=", p.returncode, "\n", out[-800:])
        return
    print(f"{tag:24s} {gen.group(2):>7}ms decode  {gen.group(4):>6} ms/step  {gen.group(3):>5} tok/s  wall={time.time()-t:5.1f}s"
          + (f"  spec={spec.group(2)}/{spec.group(1)}" if spec else "")
          + (f"  prompt={tps.group(1)}ms" if tps else ""))
    print(f"  ids={ids.group(1)}")
    if gpu and tag.endswith("31"):
        print(f"  gpu={gpu.group(1)[:90]}")

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "short"):
        run("short16 default", ["--prompt", "The capital of France is", "--raw", "--max-new", "16", "--temp", "0", "--token-ids"])
        run("short16 cpu", ["--prompt", "The capital of France is", "--raw", "--max-new", "16", "--temp", "0", "--token-ids", "--ngl", "0"])
        run("24gen default", ["--prompt", "Explain why the sky is blue in one short paragraph.", "--raw", "--max-new", "24", "--temp", "0", "--token-ids"])
    if which in ("all", "p2"):
        run("p2 16 default", ["--prompt", P2, "--raw", "--max-new", "16", "--temp", "0", "--token-ids", "--ctx", "2048"])
        run("p2 lookup", ["--prompt", P2, "--raw", "--max-new", "16", "--temp", "0", "--token-ids", "--ctx", "2048", "--spec", "prompt"])
    if which in ("all", "dflash"):
        run("p2 dflash k14", ["--prompt", P2, "--raw", "--max-new", "16", "--temp", "0", "--token-ids", "--ctx", "2048", "--spec", "draft", "--draft", DRAFT, "--spec-k", "14"])
