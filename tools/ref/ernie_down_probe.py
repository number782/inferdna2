import struct,re,numpy as np
src=open(r'crates\inf-gguf\src\iq_tables.rs',encoding='utf-8').read()
m=re.search(r'pub const KVALUES_IQ4NL: \[i8; 16\] = \[(.*?)\];',src,re.S)
kv=[int(x) for x in re.findall(r'-?\d+',re.sub(r'//.*','',m.group(1)))]
print('kv',kv)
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
def f16(b): return struct.unpack('<e',b)[0]
h=np.fromfile(r'tools\ref\dbg_L1_moe_h.bin',dtype=np.float32)
engp=np.fromfile(r'tools\ref\dbg_L1_moe_part.bin',dtype=np.float32)
print('eng p0 first4',engp[:4])
def deq_row(dn_name, e, row, indim):
    dims,ty,off=tensors[dn_name]; rb=(indim//256)*136
    f.seek(data_start+off+e*2560*rb+row*rb)
    data=f.read(rb)
    y=np.empty(indim,dtype=np.float32)
    for i in range(indim//256):
        b=data[i*136:(i+1)*136]; d=f16(b[0:2]); sh=int.from_bytes(b[2:4],'little')
        for ib in range(8):
            ls=((b[4+ib//2]>>(4*(ib%2)))&15)|(((sh>>(2*ib))&3)<<4)
            dl=d*(ls-32)
            for j in range(16):
                qb=b[8+16*ib+j]; y[i*256+ib*32+j]=dl*kv[qb&15]; y[i*256+ib*32+16+j]=dl*kv[qb>>4]
    return y
for tid,eid in enumerate([5,56,32,46,20,43]):
    wsum=0.0
    for row in range(4):
        w=deq_row('blk.1.ffn_down_exps.weight', eid, row, 1536)
        # h for expert slot tid? try each slot's h
        for hsrc in range(2):
            hh=h[hsrc*1536:(hsrc+1)*1536]
            dot=float(np.dot(w,hh))
            if hsrc==0:
                print(f'eid={eid} tid={tid} row{row}: W[eid]@{hh[:4]}={dot:.5f}')
