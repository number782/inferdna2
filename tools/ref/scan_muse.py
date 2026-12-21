import struct,collections,re,json
p=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
magic,ver,nt,nkv=struct.unpack('<4sIQQ',rd(24))
print('magic',magic,'ver',ver,'ntensors',nt,'nkv',nkv)
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
types={0:'U8',1:'I8',2:'U16',3:'I16',4:'U32',5:'I32',6:'F32',7:'BOOL',8:'STRING',9:'ARRAY',10:'U64',11:'I64',12:'F64'}
meta={}
def rval(t):
    if t==8: return rstr()
    if t in (0,1): return rd(1)[0] if False else struct.unpack('<B',rd(1))[0]
    if t in (2,3): return struct.unpack('<H',rd(2))[0]
    if t in (4,5): return struct.unpack('<I',rd(4))[0]
    if t==6: return struct.unpack('<f',rd(4))[0]
    if t==7: return bool(struct.unpack('<B',rd(1))[0])
    if t in (10,11,12): return struct.unpack('<Q',rd(8))[0]
    if t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8))
        if et==8: return [rstr() for _ in range(n)]
        if et in (0,1,7): return list(rd(n))
        if et in (2,3): return list(struct.unpack('<%dH'%n,rd(2*n)))
        if et in (4,5): return list(struct.unpack('<%dI'%n,rd(4*n)))
        if et in (10,11,12): return list(struct.unpack('<%dQ'%n,rd(8*n)))
        if et==6: return list(struct.unpack('<%df'%n,rd(4*n)))
        if et==12: return list(struct.unpack('<%dd'%n,rd(8*n)))
        if et==9:
            return [rval(9) for _ in range(n)]
    raise Exception('type %d'%t)
for _ in range(nkv):
    k=rstr(); t,=struct.unpack('<I',rd(4)); v=rval(t); meta[k]=v
# print metadata compactly
for k,v in meta.items():
    if isinstance(v,str):
        if len(v)>160: print('KEY',k,'STR len',len(v),ascii(v[:120]),'...')
        else: print('KEY',k,'=',ascii(v))
    elif isinstance(v,list):
        if k.startswith('tokenizer.ggml.') or len(v)>20: print('KEY',k,'ARRAY len',len(v),'head',ascii(v[:8]))
        else: print('KEY',k,'=',v)
    else:
        print('KEY',k,'=',v)
if 'tokenizer.chat_template' in meta:
    open(r'tools/ref/muse_chat_template.j2','w',encoding='utf-8',newline='\n').write(meta['tokenizer.chat_template'])
# tensors
names=['blk.%d'%i for i in range(300)]
roles=collections.defaultdict(lambda: collections.Counter())
examples={}
layers=collections.defaultdict(list)
total=collections.Counter()
tn=[]
for _ in range(nt):
    name=rstr(); nd,=struct.unpack('<I',rd(4)); dims=struct.unpack('<%dQ'%nd,rd(8*nd)); ty,=struct.unpack('<I',rd(4)); off,=struct.unpack('<Q',rd(8))
    tn.append((name,dims,ty,off))
    m=re.match(r'blk\.(\d+)\.(.*)',name)
    if m:
        role='blk.N.'+m.group(2); layer=int(m.group(1))
        layers[layer].append((m.group(2),ty,dims))
    else:
        role=name; layer=-1
    roles[role][ty]+=1; examples[(role,ty)]=(layer,dims)
print('\n=== roles ===')
for role,c in sorted(roles.items()):
    print(role, dict(c), 'dims', examples[(role,next(iter(c)))])
print('\n=== layer count ===', len(layers), 'min',min(layers),'max',max(layers))
if 0 in layers:
    print('=== layer 0 tensors ===')
    for r,ty,d in layers[0]: print(' ',r,ty,d)
if 1 in layers:
    print('=== layer 1 tensors ===')
    for r,ty,d in layers[1]: print(' ',r,ty,d)
print('\n=== per-layer type variation (blk.N roles) ===')
byrole=collections.defaultdict(lambda: collections.defaultdict(list))
for l,items in layers.items():
    for r,ty,d in items: byrole[r][ty].append(l)
for r in sorted(byrole):
    print(r, {ty:(len(ls), (min(ls),max(ls)) if len(ls)<10 else '...') for ty,ls in byrole[r].items()})
