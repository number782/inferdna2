import struct,sys,collections,re
def scan(path):
    f=open(path,'rb'); rd=f.read
    magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
    def rstr():
        n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
    kvs={}
    for _ in range(nkv):
        k=rstr(); t,=struct.unpack('<I',rd(4))
        if t==8: v=rstr()
        elif t in (4,5,6): v=struct.unpack('<I' if t==4 else ('<i' if t==5 else '<f'),rd(4))[0]
        elif t in (0,1,7): rd(1); v=None
        elif t in (2,3): rd(2); v=None
        elif t in (10,11,12): rd(8); v=None
        elif t==9:
            et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
            if et==8:
                v=[rstr() for _ in range(min(n,5))]
                for _ in range(n-min(n,5)): rstr()
            elif et in (0,1,7): rd(n); v=None
            elif et in (2,3): rd(2*n); v=None
            elif et in (4,5,6): rd(4*n); v=None
            elif et in (10,11,12): rd(8*n); v=None
            else: v=None
        if k in ('general.architecture','general.name','general.basename') or k.endswith('.block_count') or k.endswith('.embedding_length') or k.endswith('.expert_count') or k.endswith('.expert_used_count'): kvs[k]=v
    kinds=collections.Counter(); examples={}
    for _ in range(nt):
        name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
        n=re.sub(r'blk\.\d+\.','blk.N.',name)
        n=re.sub(r'blk\.N\.\d+\.','blk.N.X.',n)
        kinds[n]+=1; examples.setdefault(n,(dims,ty))
    print('==',path.split('\\')[-1][:60])
    print(' meta:',kvs)
    print(' tensor kinds (%d):'%len(kinds))
    for k,c in sorted(kinds.items()): print('   %-48s x%-3d %s ty=%d'%(k,c,examples[k][0],examples[k][1]))
scan(r'S:\qwen4\Cyber-Tiel-Coder-35B-A3B-MTP-UD-IQ3_XXS.gguf')
scan(r'S:\qwen4\ERNIE-4.5-21B-A3B-Thinking-UD-IQ3_XXS.gguf')
