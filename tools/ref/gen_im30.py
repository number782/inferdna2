import struct,re
# ---- parse 30B tensor table ----
def read_tensors(path):
    f=open(path,'rb'); rd=f.read
    magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
    def rstr():
        n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
    def skip_val(t):
        if t in (0,1,7): rd(1)
        elif t in (2,3): rd(2)
        elif t in (4,5,6): rd(4)
        elif t==8: rstr()
        elif t in (10,11,12): rd(8)
        elif t==9:
            et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
            if et==8:
                for _ in range(n): rstr()
            elif et in (0,1,7): rd(n)
            elif et in (2,3): rd(2*n)
            elif et in (4,5,6): rd(4*n)
            elif et in (10,11,12): rd(8*n)
            else: raise Exception('arr type %d'%et)
        else: raise Exception('kv type %d'%t)
    for _ in range(nkv):
        k=rstr(); t,=struct.unpack('<I',rd(4)); skip_val(t)
    out=[]
    for _ in range(nt):
        name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8)); out.append((name,list(dims),ty))
    return out
tensors=read_tensors(r'models\Qwen3-30B-A3B-Q4_K_M.gguf')
entries=[]
for name,dims,ty in tensors:
    if len(dims)<2: continue
    if not (name.startswith('blk.') or name in ('token_embd.weight','output.weight')): continue
    in_dim=dims[0]; n_exp=dims[2] if len(dims)>=3 else 1
    entries.append((name,in_dim,n_exp))
print('entries',len(entries),'example',entries[:2],entries[-2:])
# ---- GGUF writer ----
def gs(s):
    b=s.encode('utf8'); return struct.pack('<Q',len(b))+b
def kv_str(k,v): return gs(k)+struct.pack('<I',8)+gs(v)
def kv_u32(k,v): return gs(k)+struct.pack('<I',4)+struct.pack('<I',v)
def kv_arr_str(k,vals): return gs(k)+struct.pack('<I',9)+struct.pack('<I',8)+struct.pack('<Q',len(vals))+b''.join(gs(v) for v in vals)
meta=[('general.type','imatrix'),('imatrix.datasets',['tools\\ref\\calib.txt']),('imatrix.chunk_count',8),('imatrix.chunk_size',512),('imatrix.stats_schema',['sum_sq','mean','elements','std_deviation','skewness','kurtosis','gain','h_norm','l2_dist','cossim','pearson','covariance'])]
# tensors: for each entry 4 tensors
tlist=[]
for (name,in_dim,n_exp) in entries:
    tlist.append((name+'.in_sum2',[in_dim,n_exp],[1.0]*(in_dim*n_exp)))
    tlist.append((name+'.counts',[1,n_exp],[1.0]*n_exp))
    tlist.append((name+'.in_sum',[in_dim,n_exp],[0.0]*(in_dim*n_exp)))
    tlist.append((name+'.stats',[12],[0.0]*12))
# build header
hdr=bytearray()
hdr+=struct.pack('<4sIQQ',b'GGUF',3,len(tlist),len(meta))
for k,v in meta:
    if isinstance(v,str): hdr+=kv_str(k,v)
    elif isinstance(v,int): hdr+=kv_u32(k,v)
    elif isinstance(v,list): hdr+=kv_arr_str(k,v)
# tensor infos; compute offsets after data start
ALIGN=32
infos=bytearray()
data=bytearray()
# first pass sizes to know data offset (header size depends on infos, which is fixed per tensor since offsets varint? offset u64 fixed) -> compute header len by building infos with placeholder offsets, then fill
names_off=[]
for idx,(name,dims,vals) in enumerate(tlist):
    infos+=gs(name)+struct.pack('<I',len(dims))+struct.pack('<%dQ'%len(dims),*dims)+struct.pack('<I',0) # F32
    off_pos=len(infos); infos+=struct.pack('<Q',0); names_off.append(off_pos)
header_len=len(hdr)+len(infos)
data_off=(header_len+ALIGN-1)//ALIGN*ALIGN
# data layout
offs=[]; cur=0
raw=[]
for name,dims,vals in tlist:
    b=struct.pack('<%df'%len(vals),*vals)
    offs.append(cur); raw.append(b)
    cur+=len(b)
    cur=(cur+ALIGN-1)//ALIGN*ALIGN
# patch offsets
ia=bytearray(infos)
for pos,off in zip(names_off,offs): ia[pos:pos+8]=struct.pack('<Q',off)
with open(r'tools\ref\im30.gguf','wb') as f:
    f.write(hdr); f.write(ia)
    pad=data_off-(len(hdr)+len(ia)); f.write(b'\0'*pad)
    for b in raw:
        f.write(b); f.write(b'\0'*(((len(b)+ALIGN-1)//ALIGN*ALIGN)-len(b)))
print('im30 tensors',len(tlist),'size MB',round((data_off+cur)/1048576,1))


