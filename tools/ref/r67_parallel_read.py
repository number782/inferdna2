import os, time, random, concurrent.futures, mmap, threading
p = r"S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf"
sz = os.path.getsize(p)
rnd = random.Random(7)
offs = [rnd.randrange(0, sz - (1<<20)) for _ in range(512)]  # 512 MiB
tl = threading.local()
def read_chunk(o):
    f = getattr(tl, 'f', None)
    if f is None:
        f = tl.f = open(p, 'rb', buffering=0)
    f.seek(o)
    return f.read(1<<20)[0]
for nth in (1, 2, 4, 8):
    t = time.time(); tot = 0
    if nth == 1:
        for o in offs: tot += read_chunk(o)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=nth) as ex:
            for v in ex.map(read_chunk, offs): tot += v
    dt = time.time()-t
    print(f"file read {nth} threads: 512MiB in {dt:.3f}s = {512/dt:.0f} MiB/s")
f = open(p,'rb'); m = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def mm_chunk(o):
    b = m[o:o+(1<<20)]
    return b[0]
for nth in (1, 4, 8):
    t=time.time(); tot=0
    if nth == 1:
        for o in offs: tot += mm_chunk(o)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=nth) as ex:
            for v in ex.map(mm_chunk, offs): tot += v
    dt=time.time()-t
    print(f"mmap {nth} threads: 512MiB in {dt:.3f}s = {512/dt:.0f} MiB/s")
