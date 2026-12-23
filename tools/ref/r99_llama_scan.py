import os, re, subprocess, sys, time
LLAMA = r"S:\qwen4\llama\llama-completion.exe"
MODEL = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"
PROMPT = "The capital of France is"
env = os.environ.copy(); env["GGML_VK_DISABLE_COOPMAT"] = "1"

def run(tag, args):
    cmd = [LLAMA, "-m", MODEL] + args + ["-n", "8", "--temp", "0", "-no-cnv", "--no-warmup", "-p", PROMPT]
    t = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300, env=env)
    out = p.stdout + p.stderr
    dt = time.time() - t
    m = re.search(r"eval time = +([0-9.]+) ms / +(\d+) runs? +\( +([0-9.]+) ms per token", out)
    pe = re.search(r"prompt eval time = +([0-9.]+) ms / +(\d+) tokens", out)
    ld = re.search(r"load time = +([0-9.]+) ms", out)
    off = re.findall(r"(offloaded|not offloaded|repeating|VRAM|buffer size)[^\n]{0,80}", out)
    if not m:
        print(tag, "NO MATCH rc=", p.returncode, out[-500:], flush=True)
        return
    print(f"{tag:30s} wall={dt:5.1f}s decode={float(m.group(3)):6.1f} ms/step prompt={pe.group(1) if pe else '?'}ms/{pe.group(2) if pe else '?'}tok load={ld.group(1) if ld else '?'}ms", flush=True)

for args in [
    ["-ngl", "31", "-c", "512", "-t", "8"],
    ["-ngl", "31", "-c", "2048", "-t", "8"],
    ["-ngl", "30", "-c", "2048", "-t", "8"],
    ["-ngl", "28", "-c", "2048", "-t", "8"],
    ["-ngl", "36", "-c", "2048", "-t", "8"],
    ["-ngl", "40", "-c", "2048", "-t", "8"],
]:
    run("llama " + " ".join(args), args)
