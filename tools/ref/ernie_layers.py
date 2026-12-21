import struct,re
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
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
names={12:'Q4_K',13:'Q5_K',14:'Q6_K',18:'IQ3_XXS',20:'IQ4_NL',21:'IQ3_S',22:'IQ2_S',23:'IQ4_XS',8:'Q8_0',0:'F32'}
info={}
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); rd(8)
    info[name]=(ty,names.get(ty,ty))
for l in range(0,7):
    keys=['attn_q','attn_k','attn_v','attn_output','ffn_gate_exps','ffn_up_exps','ffn_down_exps','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp','ffn_gate','ffn_up','ffn_down']
    print('L%d:'%l, {k:info.get('blk.%d.%s.weight'%(l,k),(None,None))[1] for k in keys if 'blk.%d.%s.weight'%(l,k) in info})
