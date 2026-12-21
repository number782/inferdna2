import struct
p=r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
toks=None; types=None; scores=None
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    if t==8: v=rstr()
    elif t in (4,5,6,7): rd({4:4,5:4,6:4,7:1}[t])
    elif t in (0,1): rd(1)
    elif t in (2,3): rd(2)
    elif t in (10,11,12): rd(8)
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8:
            arr=[rstr() for _ in range(n)]
            if k=='tokenizer.ggml.tokens': toks=arr
        elif et in (0,1,7): rd(n)
        elif et in (2,3): rd(2*n)
        elif et in (4,5,6):
            if k=='tokenizer.ggml.token_type': types=struct.unpack('<%di'%n,rd(4*n))
            elif k=='tokenizer.ggml.scores': scores=struct.unpack('<%df'%n,rd(4*n)); 
            else: rd(4*n)
        elif et in (10,11,12): rd(8*n)
print('first 16:',[(i,ascii(toks[i]),types[i]) for i in range(16)])
print('type counts:',{v:types.count(v) for v in set(types)})
print('type4 ids:',[i for i in range(len(types)) if types[i]==4][:20], 'count',sum(1 for x in types if x==4))
print('type3 ids:',[i for i in range(len(types)) if types[i]==3][:20], 'count',sum(1 for x in types if x==3))
print('type6 ids count',sum(1 for x in types if x==6), 'first',[i for i in range(len(types)) if types[i]==6][:3])
print('scores sample:',[(ascii(toks[i]),round(scores[i],3)) for i in (1,2,23,269,274,526,700,9689,93939)])
