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
def read_expert(name,e,eb):
    f.seek(data_start+tensors[name][2]+e*eb); return f.read(eb)
def deq_iq4xs(data,out_dim,in_dim):
    nb=in_dim//256; rb=nb*136
    b=np.frombuffer(data,dtype=np.uint8).reshape(out_dim,nb,136)
    d=b[:,:,0:2].copy().view('<f2').astype(np.float32).reshape(out_dim,nb,1)
    sh=b[:,:,2:4].copy().view('<u2').astype(np.uint32).reshape(out_dim,nb,1)
    sl=b[:,:,4:8]
    ib=np.arange(8,dtype=np.uint32)
    slv=sl[:,:,(ib//2)]
    ls=((slv >> (4*(ib%2)).astype(np.uint32)) & 0xf) | (((sh >> (2*ib).reshape(1,1,8)) & 3)<<4)
    dl=d*(ls.astype(np.float32)-32.0)
    qs=b[:,:,8:136].reshape(out_dim,nb,8,16)
    lo=kv[(qs&0xf).astype(np.int64)]; hi=kv[(qs>>4).astype(np.int64)]
    y=np.empty((out_dim,nb,8,32),dtype=np.float32)
    y[...,:16]=dl[:,:,:,None]*lo; y[...,16:]=dl[:,:,:,None]*hi
    return y.reshape(out_dim,in_dim)
H=np.fromfile(r'tools\ref\dbg_L1_moe_h.bin',dtype=np.float32).reshape(6,1536)
ids=[5,56,32,46,20,43]; ws=[0.51396513,0.37506664,0.032318432,0.030439273,0.027031925,0.021178674]
tot=np.zeros(2560,dtype=np.float32)
for t in range(6):
    db=read_expert('blk.1.ffn_down_exps.weight',ids[t],2560*6*136)
    W=deq_iq4xs(db,2560,1536)
    pp=W@H[t]
    tot+=ws[t]*pp
    print('slot',t,'ref weighted first2',(ws[t]*pp)[:2],'max',np.abs(pp*ws[t]).max())
print('SUM first4',tot[:4],'max',np.abs(tot).max())
