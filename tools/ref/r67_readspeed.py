import mmap, time, random, os
p = r"S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf"
f = open(p, "rb")
m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
sz = os.path.getsize(p)
rnd = random.Random(1)
# 256 random 1 MiB slices (256 MiB)
offs = [rnd.randrange(0, sz - (1<<20)) for _ in range(256)]
t = time.time()
tot = 0
for o in offs:
    b = m[o:o+(1<<20)]
    tot += b[0]
print(f"random 256MiB from {sz/2**30:.1f}GiB: {time.time()-t:.3f}s = {256/(time.time()-t):.0f} MiB/s (sum {tot})")
# second pass (should be cached / warm)
t = time.time(); tot=0
for o in offs:
    b = m[o:o+(1<<20)]
    tot += b[0]
print(f"second random 256MiB: {time.time()-t:.3f}s = {256/(time.time()-t):.0f} MiB/s")
# sequential 512 MiB
t = time.time(); tot=0
for o in range(0, 512<<20, 1<<20):
    b = m[o:o+(1<<20)]
    tot += b[0]
print(f"sequential 512MiB: {time.time()-t:.3f}s = {512/(time.time()-t):.0f} MiB/s")
