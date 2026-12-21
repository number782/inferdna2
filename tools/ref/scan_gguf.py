import struct,sys,collections
def scan(path):
    f=open(path,'rb'); rd=f.read
    magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
    def rstr():
        n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
    kvs={}
    for _ in range(nkv):
        k=rstr(); t,=struct.unpack('<I',rd(4))
        if t==0: v=rd(1)[0]
        elif t==1: v=struct.unpack('<b',rd(1))[0]
        elif t==2: v=struct.unpack('<H',rd(2))[0]
        elif t==3: v=struct.unpack('<h',rd(2))[0]
        elif t==4: v=struct.unpack('<I',rd(4))[0]
        elif t==5: v=struct.unpack('<i',rd(4))[0]
        elif t==6: v=struct.unpack('<f',rd(4))[0]
        elif t==7: v=rd(1)[0]
        elif t==8: v=rstr()
        elif t==9:
            et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
            for _ in range(n):
                if et in (0,1,7,): rd(1)
                elif et in (2,3): rd(2)
                elif et in (4,5,6): rd(4)
                elif et==8: rstr()
                elif et==10: rd(8)
                elif et==11: rd(8)
                elif et==12: rd(8)
            v='<array>'
        elif t==10: v=struct.unpack('<Q',rd(8))[0]
        elif t==11: v=struct.unpack('<q',rd(8))[0]
        elif t==12: v=struct.unpack('<d',rd(8))[0]
        else: raise Exception('bad kv type %d'%t)
        if len(kvs)<40: kvs[k]=v
    tens=[]
    for _ in range(nt):
        name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8)); tens.append((name,dims,ty,off))
    print('==',path); print('version',ver,'tensors',nt,'kv',nkv)
    for k in ('general.architecture','general.name','general.basename','qwen3.expert_count','qwen3.expert_used_count','qwen3.block_count','qwen3.embedding_length','qwen3.attention.head_count','qwen3.attention.head_count_kv','qwen3.feed_forward_length','qwen3.context_length','general.file_type','split.count','split.no','split.tensors.count'):
        if k in kvs: print(' ',k,'=',kvs[k])
    tc=collections.Counter(t[2] for t in tens); print(' type counts:',dict(tc))
    # per type: size estimate from sorted offsets (excluding last)
    for ty,c in tc.items():
        cand=[t for t in tens if t[2]==ty]
        # bytes/block guess from consecutive offset gaps where next tensor is different type or same
        gaps=[]
        s=sorted(tens,key=lambda x:x[3])
        byoff={t[3]:t for t in s}
        for i,t in enumerate(s):
            if t[2]==ty and i+1<len(s):
                ne=1
                for d in t[1]: ne*=d
                g=s[i+1][3]-t[3]
                if g>0 and ne>0: gaps.append((g,ne,t[0]))
        if gaps:
            g,ne,nm=gaps[0]; print(' ',nm,'dims',t[1],'gap',g,'elems',ne,'ne/256',ne/256,'bytes/block?',g/(ne/256) if ne else 0)
    print(' sample tensor names:',[t[0] for t in tens[:6]])
    print(' last offset', max(t[3] for t in tens))
for p in [r'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf', r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf']:
    try: scan(p)
    except Exception as e: print('ERR',p,e)
