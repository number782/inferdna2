import os, re, subprocess, sys, time, statistics

ROOT = r"S:\work\inf"
EXE = os.path.join(ROOT, "target", "release", "inferdna2.exe")
LLAMA = r"S:\qwen4\llama\llama-completion.exe"
MODEL = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"
PROMPT = "The capital of France is"

def run(cmd, env=None, timeout=240):
    e = os.environ.copy()
    if env:
        e.update(env)
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=e)
    return time.time() - t, p.stdout + p.stderr, p.returncode

def our(tag, env, extra):
    cmd = [EXE, "run", MODEL, "--prompt", PROMPT, "--raw", "--max-new", "8", "--temp", "0"] + extra
    dt, out, rc = run(cmd, env)
    m = re.search(r"generated 8 tokens in ([0-9.]+) ms \(([0-9.]+) tok/s\); decode_step avg ([0-9.]+) ms", out)
    if not m:
        print(tag, "NO MATCH rc=", rc, out[-400:], flush=True)
        return
    print(f"{tag:28s} wall={dt:5.1f}s decode={float(m.group(3)):6.1f} ms/step  prompt+gen={m.group(1)}ms", flush=True)

def llama(tag, ngl, threads, extra=None):
    env = {"GGML_VK_DISABLE_COOPMAT": "1"}
    cmd = [LLAMA, "-m", MODEL, "-ngl", str(ngl), "-t", str(threads), "-c", "2048", "-n", "8", "--temp", "0", "-no-cnv", "--no-warmup", "-p", PROMPT]
    dt, out, rc = run(cmd, env, timeout=300)
    m = re.search(r"eval time = +([0-9.]+) ms / +(\d+) runs? +\( +([0-9.]+) ms per token", out)
    pe = re.search(r"prompt eval time = +([0-9.]+) ms / +(\d+) tokens", out)
    if not m:
        print(tag, "NO MATCH rc=", rc, out[-500:], flush=True)
        return
    print(f"{tag:28s} wall={dt:5.1f}s decode={float(m.group(3)):6.1f} ms/step  prompt={pe.group(1) if pe else '?'}ms/{pe.group(2) if pe else '?'}tok", flush=True)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("all", "our"):
        for t in [6, 8, 12, 16]:
            our(f"our cpu t={t}", {"INF_MUSE_THREADS": str(t)}, ["--ngl", "0"])
        for t in [8, 16]:
            our(f"our hyb t={t}", {"INF_MUSE_THREADS": str(t)}, [])
    if which in ("all", "llama"):
        for t in [6, 8, 12, 16]:
            llama(f"llama ngl0 t={t}", 0, t)
        for t in [8, 16]:
            llama(f"llama ngl31 t={t}", 31, t)
