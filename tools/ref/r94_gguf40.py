import struct,sys
p=r'S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
f=open(p,'rb')
def u32(): return struct.unpack('<I',f.read(4))[0]
def u64(): return struct.unpack('<Q',f.read(8))[0]
def s():
    n=u64(); b=f.read(n); return b.decode('utf-8','replace')
magic=f.read(4); ver=u32(); nt=u64(); nkv=u64()
def skip(t):
    if t in (0,1): f.read(1)
    elif t in (2,3): f.read(2)
    elif t in (4,5,6): f.read(4)
    elif t==7: f.read(1)
    elif t==8: n=u64(); f.read(n)
    elif t==9:
        et=u32(); n=u64()
        for _ in range(n): skip(et)
    elif t in (10,11,12): f.read(8)
    else: raise Exception('bad kv type %d'%t)
for _ in range(nkv):
    k=s(); t=u32(); skip(t)
types={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
rows=[]
for _ in range(nt):
    name=s(); nd=u32(); dims=[u64() for _ in range(nd)]; ty=u32(); off=u64()
    rows.append((name,types.get(ty,str(ty)),dims))
print('tensors',nt)
for name,ty,dims in rows:
    if name.startswith('blk.40.') or name.startswith('nextn') or 'nextn' in name:
        print(name,ty,dims)
