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
toks=meta['tokenizer.ggml.tokens']; types=meta['tokenizer.ggml.token_type']
nonres=[(i,toks[i],types[i]) for i in range(200000,202048) if not toks[i].startswith('<|reserved')]
print('NON-RESERVED SPECIALS:')
for x in nonres: print(x)
print('special count',sum(1 for i in range(200000,202048) if not toks[i].startswith('<|reserved')))
# template lines with special tokens
t=open(r'tools/ref/muse_chat_template.j2',encoding='utf-8').read()
print('specials in template:', sorted(set(re.findall(r'<\|[a-z_0-9]+\|>', t))))
# show user/system parts around line 180-230
lines=t.split('\n')
for i in range(170,235):
    if i<len(lines): print('%3d: %s'%(i+1, lines[i].strip()[:170]))
