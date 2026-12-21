import struct,glob,os
p=r'S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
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
for i in range(nkv):
    k=rstr(); t=rd('I'); v=rval(t)
    if k.startswith('qwen4exp.') or k.startswith('qwen4.') or k in ('general.architecture','general.name','split.count','split.no'):
        s=str(v); print(k,'=',s[:130])
from collections import Counter
tymap={0:'F32',1:'F16',6:'Q5_0',8:'Q8_0',12:'Q4_K',13:'Q5_K',14:'Q6_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',29:'IQ1_M',30:'BF16'}
cnt=Counter(); names=[]
for i in range(nt):
    name=rstr(); nd=rd('I'); dims=[rd('Q') for _ in range(nd)]; ty=rd('I'); off=rd('Q')
    cnt[tymap.get(ty,ty)]+=1
    names.append((name,dims,tymap.get(ty,ty)))
print('tensor types:',dict(cnt))
print('tensor count',len(names))
for n in names[:45]: print(n)
