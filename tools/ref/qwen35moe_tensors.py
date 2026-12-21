import struct
p=r'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf'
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
keys={}
for i in range(nkv):
    k=rstr(); t=rd('I'); v=rval(t); keys[k]=v
for k,v in keys.items():
    if k.startswith('qwen35moe.') or k in ('general.architecture',):
        s=str(v); print(k,'=',s[:120])
tn=['IQ2_S','IQ2_XS','IQ3_XXS','IQ3_S','IQ4_XS','Q4_K','Q5_K','Q6_K','Q8_0','F32','F16','BF16']
tymap={0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',16:'IQ2_XXS',17:'IQ2_XS',18:'IQ3_XXS',19:'IQ1_S',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',24:'I8',25:'I16',26:'I32',27:'I64',28:'F64',29:'IQ1_M',30:'BF16'}
for i in range(nt):
    name=rstr(); nd=rd('I'); dims=[rd('Q') for _ in range(nd)]; ty=rd('I'); off=rd('Q')
    if name.startswith(('blk.0.','blk.3.','blk.40.','token_embd','output','output_norm')) and not name.endswith('weight') is False:
        if name.startswith('blk.0.') or name.startswith('blk.3.') or name.startswith('blk.40.') or name in ('token_embd.weight','output.weight','output_norm.weight'):
            if name.startswith('blk.0.') and ('exps' in name or 'shexp' in name or 'gate_inp' in name or 'nextn' in name):
                print(name, dims, tymap.get(ty,ty))
            elif name.startswith('blk.3.') and ('exps' in name or 'shexp' in name or 'gate_inp' in name or 'attn_' in name or 'nextn' in name):
                print(name, dims, tymap.get(ty,ty))
            elif name.startswith('blk.40.'):
                print(name, dims, tymap.get(ty,ty))
            elif name in ('token_embd.weight','output.weight','output_norm.weight'):
                print(name, dims, tymap.get(ty,ty))
