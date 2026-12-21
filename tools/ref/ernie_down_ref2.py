import struct,re,numpy as np
src=open(r'crates\inf-gguf\src\iq_tables.rs',encoding='utf-8').read()
kv=np.array([int(x) for x in re.findall(r'-?\d+',re.sub(r'//.*','',re.search(r'pub const KVALUES_IQ4NL: \[i8; 16\] = \[(.*?)\];',src,re.S).group(1)))],dtype=np.float32)
path=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(path,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t==8: rstr()
    elif t in (4,5,6,7): rd({4:4,5:4,6:4,7:1}[t])
    elif t in (0,1): rd(1)
    elif t in (2,3): rd(2)
    elif t in (10,11,12): rd(8)
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8: [rstr() for _ in range(n)]
        elif et in (0,1,7): rd(n)
        elif et in (2,3): rd(2*n)
        elif et in (4,5,6): rd(4*n)
        elif et in (10,11,12): rd(8*n)
tensors={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8)); tensors[name]=(dims,ty,off)
data_start=(f.tell()+31)//32*32
def read_expert(name, e, expert_bytes):
    dims,ty,off=tensors[name]
    f.seek(data_start+off+e*expert_bytes); return f.read(expert_bytes)
def deq_iq4xs(data, out_dim, in_dim):
    nb=in_dim//256; rb=nb*136
    assert len(data)==out_dim*rb
    b=np.frombuffer(data,dtype=np.uint8).reshape(out_dim,nb,136)
    d=b[:,:,0:2].copy().view('<f2').astype(np.float32).reshape(out_dim,nb,1)
    sh=b[:,:,2:4].copy().view('<u2').astype(np.uint32).reshape(out_dim,nb,1)
    sl=b[:,:,4:8]  # [out,nb,4]
    qs=b[:,:,8:136].reshape(out_dim,nb,8,16)  # [out, nb, ib, j]
    ib=np.arange(8,dtype=np.uint32)
    ls=((sl[:,:,:,None] >> (4*(np.arange(8)%2)).astype(np.uint32)) & 0xf) # wrong shape; do proper
    # proper: scales_l[ib/2] nibble
    slv=sl[:,:, (np.arange(8)//2)]  # [out,nb,8]
    ls=((slv >> (4*(np.arange(8)%2)).astype(np.uint32)) & 0xf) | (((sh >> (2*ib).reshape(1,1,8)) & 3)<<4)
    dl=d*(ls.astype(np.float32)-32.0)  # [out,nb,8]
    lo=kv[(qs & 0xf).astype(np.int64)]  # [out,nb,8,16]
    hi=kv[(qs >> 4).astype(np.int64)]
    y=np.empty((out_dim,nb,8,32),dtype=np.float32)
    y[...,:16]=dl[:,:,:,None]*lo
    y[...,16:]=dl[:,:,:,None]*hi
    return y.reshape(out_dim,in_dim)
h=np.fromfile(r'tools\ref\dbg_L1_moe_h.bin',dtype=np.float32)[:1536]
engp=np.fromfile(r'tools\ref\dbg_L1_moe_part.bin',dtype=np.float32)
eid=5
dbytes=read_expert('blk.1.ffn_down_exps.weight',eid,2560*6*136)
Wd=deq_iq4xs(dbytes,2560,1536)
p=Wd@h
print('Wd row0[:8]',Wd[0,:8])
print('ref p[:4]',p[:4],'ref p max',np.abs(p).max())
print('eng part0[:4]',engp[:4])
w=0.51396513
print('ref*w [:4]',(p*w)[:4])
# also compare with engine h for all 6 slots against p[tid] using W[eid[tid]]
ids=[5,56,32,46,20,43]
for tid,e2 in enumerate(ids):
    hh=h if tid==0 else np.fromfile(r'tools\ref\dbg_L1_moe_h.bin',dtype=np.float32)[tid*1536:(tid+1)*1536]
    db=read_expert('blk.1.ffn_down_exps.weight',e2,2560*6*136)
    W=deq_iq4xs(db,2560,1536)
    pp=W@hh
    ep=engp[tid*2560:(tid+1)*2560]
    print('slot',tid,'eid',e2,'ref[:2]',pp[:2],'eng[:2]',ep[:2],'corr',np.corrcoef(pp,ep)[0,1] if np.std(ep)>0 else 0)
