import struct,collections
p=r'models\Qwen3-30B-A3B-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t in (0,1,7): rd(1)
    elif t in (2,3): rd(2)
    elif t in (4,5,6): rd(4)
    elif t in (8,): rstr()
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        for _ in range(n):
            if et in (0,1,7): rd(1)
            elif et in (2,3): rd(2)
            elif et in (4,5,6): rd(4)
            elif et==8: rstr()
            elif et in (10,11,12): rd(8)
    elif t in (10,11,12): rd(8)
    else: raise Exception('kvtype %d'%t)
names={0:'F32',1:'F16',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K',18:'IQ3_XXS',21:'IQ3_S',22:'IQ2_S',20:'IQ4_NL',23:'IQ4_XS'}
tc=collections.Counter(); samples={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
    tc[ty]+=1; samples.setdefault(ty,[]).append((name,dims))
print('type histogram:')
for ty,c in tc.most_common(): print(' ',names.get(ty,ty),c,samples[ty][:3])

