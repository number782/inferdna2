import struct,collections,re
p=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
def rval(t):
    if t==8: return rstr()
    if t in (0,1,7): return rd(1)[0]
    if t in (2,3): return struct.unpack('<H',rd(2))[0]
    if t in (4,5): return struct.unpack('<I',rd(4))[0]
    if t==6: return struct.unpack('<f',rd(4))[0]
    if t in (10,11,12): return struct.unpack('<Q',rd(8))[0]
    if t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8: return [rstr() for _ in range(n)]
        if et in (0,1,7): return list(rd(n))
        if et in (2,3): return list(struct.unpack('<%dH'%n,rd(2*n)))
        if et in (4,5): return list(struct.unpack('<%dI'%n,rd(4*n)))
        if et in (10,11,12): return list(struct.unpack('<%dQ'%n,rd(8*n)))
        if et==6: return list(struct.unpack('<%df'%n,rd(4*n)))
    raise Exception('t %d'%t)
meta={}
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4)); meta[k]=rval(t)
tensors={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8)); tensors[name]=(dims,ty,off)
data_start=(f.tell()+31)//32*32
print('data_start',data_start,'file_end?',len(f.read(0)))
# sizes
bsz={0:4,12:144,13:176,18:98,21:110}
def tbytes(dims,ty):
    ne0=dims[0]; n=1
    for d in dims[1:]: n*=d
    return (ne0//256)*bsz[ty]*n
tot=0; byrole=collections.Counter()
for name,(dims,ty,off) in tensors.items():
    b=tbytes(dims,ty); tot+=b
    role=re.sub(r'blk\.\d+\.','blk.N.',name); byrole[(role,ty)]+=b
print('sum tensor bytes',tot, 'file size', __import__('os').path.getsize(p))
for (role,ty),b in sorted(byrole.items(), key=lambda kv:-kv[1]):
    print('%-32s ty%-3d %8.2f MB'%(role,ty,b/1e6))
# q_norm/k_norm values
def read_vec(name,n=4):
    dims,ty,off=tensors[name]
    f.seek(data_start+off)
    b=f.read(4*n)
    return struct.unpack('<%df'%n,b)
for layer in [0,1,2,3]:
    print('L%d q_norm'%layer, read_vec('blk.%d.attn_q_norm.weight'%layer))
    print('L%d k_norm'%layer, read_vec('blk.%d.attn_k_norm.weight'%layer))
for layer in [0]:
    for nm in ['attn_norm','post_attention_norm','ffn_norm','post_ffw_norm']:
        print('L%d %s'%(layer,nm), [round(x,4) for x in read_vec('blk.%d.%s.weight'%(layer,nm),4)])
print('output_norm', [round(x,4) for x in read_vec('output_norm.weight',4)])
# tokenizer special tokens
toks=meta['tokenizer.ggml.tokens']; types=meta['tokenizer.ggml.token_type']
print('n tokens',len(toks),'types',collections.Counter(types))
special=[(i,ascii(toks[i]),types[i]) for i in range(len(toks)) if types[i] not in (1,6) or (toks[i].startswith('<|') and len(toks[i])<40)]
print('special-ish count',len(special))
for x in special[:80]: print(x)
print('ids 200000..200030:', [(i,ascii(toks[i]),types[i]) for i in range(200000,200031)])
