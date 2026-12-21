import struct
p=r'S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
f=open(p,'rb'); f.read(4); ver,nt,nkv=struct.unpack('<IQQ',f.read(20))
def rd(fmt): return struct.unpack('<'+fmt,f.read(struct.calcsize('<'+fmt)))[0]
def rstr():
    n=rd('Q'); return f.read(n).decode('utf-8','replace')
tn={0:'U8',1:'I8',2:'U16',3:'I16',4:'U32',5:'I32',6:'F32',7:'Bool',8:'Str',9:'Arr',10:'U64',11:'I64',12:'F64'}
def rval(t):
    if t in (0,1,7): return rd('B')
    if t==2: return rd('H')
    if t==3: return rd('h')
    if t==4: return rd('I')
    if t==5: return rd('i')
    if t==6: return rd('f')
    if t==10: return rd('Q')
    if t==11: return rd('q')
    if t==12: return rd('d')
    if t==8: return rstr()
    if t==9:
        et=rd('I'); n=rd('Q')
        vals=[rval(et) for _ in range(n)]
        return (tn[et], vals)
    raise Exception(t)
for i in range(nkv):
    k=rstr(); t=rd('I'); v=rval(t)
    if any(s in k for s in ('ple.layer_multipliers','ple.head_offsets','ple.head_vocab_sizes','ple.layers','recurrent_layers','compress_ratios')):
        if isinstance(v,tuple): print(k, tn[t], 'elem',v[0], 'len',len(v[1]), 'first', v[1][:8])
        else: print(k, tn[t], v)
