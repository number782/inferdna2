import os, re, subprocess

exe = r"target\release\inferdna2.exe"
model = r"S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf"
ref_s = "[13796, 26, 589, 7963, 323, 26049, 373, 30827]"
ref_24 = ("[200007, 200022, 140680, 328, 76976, 200023, 954, 21752, 14774, 10950, "
          "2895, 66519, 373, 62960, 618, 4495, 20614, 24, 341, 33386, 10950, 72179, 17276, 2639]")

def run(args, env_extra):
    env = dict(os.environ)
    env.update(env_extra)
    p = subprocess.run([exe, "run"] + args, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=300)
    ids = ""
    for line in p.stdout.splitlines():
        if line.startswith("generated ids:"):
            ids = line[len("generated ids:"):].strip()
    off = ""
    for line in p.stderr.splitlines():
        if "GPU offload:" in line:
            off = line.split("GPU offload:", 1)[1].strip()
    return ids, off

for q in ["1", "0"]:
    for n in [30, 31, 32, 36, 52]:
        env = {"INF_MUSE_Q8K": q}
        s, off = run([model, "--prompt", "The capital of France is", "--raw", "--max-new", "8",
                      "--temp", "0", "--token-ids", "--ngl", str(n)], env)
        i, _ = run([model, "--prompt", "Explain why the sky is blue in one short paragraph.",
                    "--raw", "--max-new", "24", "--temp", "0", "--token-ids", "--ngl", str(n)], env)
        print(f"q8k={q} req={n} -> {off[:48]} | short={'OK' if s==ref_s else 'DIFF'} 24={'OK' if i==ref_24 else 'DIFF'}")
        if s != ref_s:
            print("   S:", s)
        if i != ref_24:
            print("   24:", i)
