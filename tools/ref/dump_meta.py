import struct,sys
p=r'S:\qwen4\Qwen3.5-4B-UD-Q5_K_XL.gguf'
f=open(p,'rb'); magic=f.read(4); ver,nt,nkv=struct.unpack('<IQQ',f.read(20))
print(magic,ver,nt,nkv)
def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rstr():
    n=rd('Q'); return f.read(n).decode('utf-8','replace')
def rval(t):
    if t==0: return rd('B')
    if t==1: return rd('b')
    if t==2: return rd('H')
    if t==3: return rd('h')
    if t==4: return rd('I')
    if t==5: return rd('i')
    if t==6: return rd('f')
    if t==7: return bool(rd('B'))
    if t==8: return rstr()
    if t==9:
        et=rd('I'); n=rd('Q'); return [rval(et) for _ in range(n)]
    if t==10: return rd('Q')
    if t==11: return rd('q')
    if t==12: return rd('d')
    raise Exception('type %d'%t)
for i in range(nkv):
    k=rstr(); t=rd('I'); v=rval(t)
    if 'rope' in k or 'ssm' in k or k.endswith('.arch') or 'expert' in k or 'full_attention' in k or 'nextn' in k or 'hyper' in k or 'indexer' in k or k.startswith('qwen35.') or k.startswith('qwen35moe.'):
        s=str(v); print(k,'=',s[:160])
