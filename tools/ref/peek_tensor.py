import struct
p=r'S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf'
f=open(p,'rb'); f.read(4); ver,nt,nkv=struct.unpack('<IQQ',f.read(20))
def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rstr():
    n=rd('Q'); return f.read(n).decode('utf-8','replace')
def rval(t):
    if t in (0,1,7): return rd('B')
    if t==2: return rd('H')
    if t==3: return rd('h')
    if t==4: return rd('I')
    if t==5: return rd('i')
    if t==6: return rd('f')
    if t==8: return rstr()
    if t==9:
        et=rd('I'); n=rd('Q'); return [rval(et) for _ in range(n)]
    if t==10: return rd('Q')
    if t==11: return rd('q')
    if t==12: return rd('d')
    raise Exception(t)
meta={}
for i in range(nkv):
    k=rstr(); t=rd('I'); meta[k]=rval(t)
align=meta.get('general.alignment',32)
infos=[]
for i in range(nt):
    name=rstr(); nd=rd('I'); dims=[rd('Q') for _ in range(nd)]; ty=rd('I'); off=rd('Q')
    infos.append((name,dims,ty,off))
data_start=f.tell(); data_start=(data_start+align-1)//align*align
# size map
sz={0:4,1:2,6:4,8:1,9:1,10:1,11:1,12:1,14:1,15:1,16:1,17:1,18:1,19:1,20:1,21:1,22:1,23:1}
# just locate names we want; sizes from known block sizes
bs={12:144,13:176,14:210,8:34,0:4,1:2,6:4,10:84,11:110,18:98,19:50,20:18,21:110,22:82,23:136,16:66,17:74,29:56,34:54,35:66}
def nbytes(dims,ty):
    ne=1
    for d in dims: ne*=d
    if ty in (0,6): return ne*4
    if ty in (1,): return ne*2
    if ty in (8,): return ne//32*34
    b=bs.get(ty)
    return None
for name,dims,ty,off in infos:
    if name in ('blk.0.ssm_a','blk.0.ssm_dt.bias','blk.0.ssm_conv1d.weight','blk.0.ssm_norm.weight'):
        n=nbytes(dims,ty); f.seek(data_start+off); raw=f.read(min(n,64*4) if n else 64)
        if ty==0:
            vals=struct.unpack('<%df'%(len(raw)//4),raw)
            print(name,dims,'ty',ty,'vals',vals[:32])
        else:
            print(name,dims,'ty',ty,'raw',raw[:16].hex())
