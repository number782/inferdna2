import struct
p=r'S:\qwen4\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf'
f=open(p,'rb'); magic=f.read(4); ver=struct.unpack('<I',f.read(4))[0]; nt=struct.unpack('<Q',f.read(8))[0]; nkv=struct.unpack('<Q',f.read(8))[0]
def rstr():
    n=struct.unpack('<Q',f.read(8))[0]; return f.read(n).decode('utf-8','replace')
def rval(t):
    if t==0: return struct.unpack('<B',f.read(1))[0]
    if t==1: return struct.unpack('<b',f.read(1))[0]
    if t==2: return struct.unpack('<H',f.read(2))[0]
    if t==3: return struct.unpack('<h',f.read(2))[0]
    if t==4: return struct.unpack('<I',f.read(4))[0]
    if t==5: return struct.unpack('<i',f.read(4))[0]
    if t==6: return struct.unpack('<f',f.read(4))[0]
    if t==7: return struct.unpack('<B',f.read(1))[0]
    if t==8: return rstr()
    if t==9:
        et=struct.unpack('<I',f.read(4))[0]; n=struct.unpack('<Q',f.read(8))[0]; return [rval(et) for _ in range(n)]
    if t==10: return struct.unpack('<Q',f.read(8))[0]
    if t==11: return struct.unpack('<q',f.read(8))[0]
    if t==12: return struct.unpack('<d',f.read(8))[0]
    raise Exception(t)
kv={}
for _ in range(nkv):
    k=rstr(); t=struct.unpack('<I',f.read(4))[0]; v=rval(t); kv[k]=v
tpl=kv.get('tokenizer.chat_template','')
print('template len',len(tpl),'has generation', 'generation' in tpl)
open(r'tools/ref/r87_qwen4_chat_template.txt','w',encoding='utf-8',newline='').write(tpl)
print(tpl[:300])
