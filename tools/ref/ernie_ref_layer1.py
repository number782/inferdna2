import re,struct,math
import numpy as np
# tables
src=open(r'crates\inf-gguf\src\iq_tables.rs',encoding='utf-8').read()
def arr(name,typ):
    m=re.search(r'pub const %s: \[[^\]]+\] = \[(.*?)\];'%name,src,re.S)
    if not m: raise Exception('no '+name)
    body=re.sub(r'//.*','',m.group(1))
    return [int(x,0) for x in re.findall(r'0x[0-9a-fA-F]+|\d+',body)]
iq3s=arr('IQ3S_GRID','u32'); iq3x=arr('IQ3XXS_GRID','u32'); kv=arr('KVALUES_IQ4NL','i8')
print('tables',len(iq3s),len(iq3x),len(kv))
# gguf parse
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
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
    tensors[name]=(dims,ty,off)
align=32
data_start=(f.tell()+align-1)//align*align
def tensor_bytes(name, extra_off=0, size=None):
    dims,ty,off=tensors[name]
    nb=block_layout(ty,dims[0])*dims[1]*(dims[2] if len(dims)>2 else 1)
    f.seek(data_start+off+extra_off)
    return f.read(nb if size is None else size)
def block_layout(ty,ne0):
    if ty==21: b=110
    elif ty==23: b=136
    elif ty==18: b=98
    else: raise Exception('ty %d'%ty)
    return (ne0//256)*b
def f16(b):
    return struct.unpack('<e',b)[0]
def deq_iq3s_row(data, nrow):
    out=np.empty((nrow,2560),dtype=np.float32)
    for r in range(nrow):
        row=np.frombuffer(data,dtype=np.uint8,count=1100,offset=r*1100)
        y=np.empty(2560,dtype=np.float32)
        for ib in range(8):
            pos=0
        # block-level loop
        for i in range(10):
            b=row[i*110:(i+1)*110]
            d=f16(b[0:2]); o=i*256
            for ib in range(8):
                sc=int(b[106+ib//2]); db=d*(1+2*(sc&15 if ib%2==0 else sc>>4))
                qh=int(b[66+ib])
                for l in range(4):
                    k1=int(b[2+8*ib+2*l]); k2=int(b[2+8*ib+2*l+1])
                    i1=k1|((qh<<(8-2*l))&256); i2=k2|((qh<<(7-2*l))&256)
                    signs=int(b[74+4*ib+l]); g1=iq3s[i1]; g2=iq3s[i2]
                    for j in range(4):
                        y[o+ib*32+l*8+j]=db*((g1>>(8*j))&255)*( -1.0 if (signs>>j)&1 else 1.0)
                        y[o+ib*32+l*8+4+j]=db*((g2>>(8*j))&255)*( -1.0 if (signs>>(4+j))&1 else 1.0)
        out[r]=y
    return out
def deq_iq4xs_row(data,nrow,indim):
    nblocks=indim//256
    out=np.empty((nrow,indim),dtype=np.float32)
    for r in range(nrow):
        y=np.empty(indim,dtype=np.float32)
        for i in range(nblocks):
            b=data[r*nblocks*136+i*136:r*nblocks*136+(i+1)*136]
            d=f16(b[0:2]); sh=int.from_bytes(b[2:4],'little'); o=i*256
            for ib in range(8):
                ls=((b[4+ib//2]>>(4*(ib%2)))&15)|(((sh>>(2*ib))&3)<<4)
                dl=d*(ls-32)
                for j in range(16):
                    qb=b[8+16*ib+j]
                    y[o+ib*32+j]=dl*kv[qb&15]
                    y[o+ib*32+16+j]=dl*kv[qb>>4]
        out[r]=y
    return out
# expert 5 (first selected)
e=5; gate_name='blk.1.ffn_gate_exps.weight'; up_name='blk.1.ffn_up_exps.weight'; dn_name='blk.1.ffn_down_exps.weight'
gbytes=tensor_bytes(gate_name,e*1536*1100,1536*1100)
ubytes=tensor_bytes(up_name,e*1536*1100,1536*1100)
dbytes=tensor_bytes(dn_name,e*2560*816,2560*816)
xn=np.fromfile(r'tools\ref\dbg_L1_xn.bin',dtype=np.float32)
print('xn max',np.abs(xn).max())
Wg=deq_iq3s_row(gbytes,1536); Wu=deq_iq3s_row(ubytes,1536)
g=Wg@xn; u=Wu@xn
h=g/(1+np.exp(-g))*u
print('ref gate max',np.abs(g).max(),'up max',np.abs(u).max(),'h max',np.abs(h).max(),'h first4',h[:4])
eng=np.fromfile(r'tools\ref\dbg_L1_moe_h.bin',dtype=np.float32)[:1536]
print('eng h first4',eng[:4],'max',np.abs(eng).max(),'diff',np.abs(eng-h).max())
Wd=deq_iq4xs_row(dbytes,2560,1536)
p=Wd@h
w=[0.51396513,0.37506664,0.032318432,0.030439273,0.027031925,0.021178674]
print('ref down e0 first4', (p*w[0])[:4], 'max',np.abs(p).max())
engp=np.fromfile(r'tools\ref\dbg_L1_moe_part.bin',dtype=np.float32)
print('eng part0 first4',engp[:4],'max',np.abs(engp).max())
