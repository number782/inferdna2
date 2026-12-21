import struct
p=r'S:\qwen4\Muse-Glimmer-1.5-30B-KLDQ-v4-MCKP-IQ3_XXS.gguf'
f=open(p,'rb'); rd=f.read
f.seek(24)
def rstr():
    n,=struct.unpack('<Q',rd(8)); return rd(n).decode('utf8','replace')
for i in range(42):
    k=rstr(); t,=struct.unpack('<I',rd(4))
    print(i,'key',k,'type',t,'at',f.tell())
    if t==8: v=rstr(); print('  str len',len(v))
    elif t in (0,1): print('  u8',rd(1)[0])
    elif t in (2,3): print('  u16',struct.unpack('<H',rd(2))[0])
    elif t in (4,5): print('  u32',struct.unpack('<I',rd(4))[0])
    elif t==6: print('  f32',struct.unpack('<f',rd(4))[0])
    elif t==7: print('  bool',rd(1)[0])
    elif t in (10,11,12): print('  u64',struct.unpack('<Q',rd(8))[0])
    elif t==9:
        et,=struct.unpack('<I',rd(4)); n,=struct.unpack('<Q',rd(8)); print('  array et',et,'n',n)
        if et==8:
            for j in range(n):
                s=rstr()
                if j<2: print('   ',repr(s[:80]))
        elif et in (0,1): rd(n)
        elif et in (2,3): rd(2*n)
        elif et in (4,5): rd(4*n)
        elif et in (10,11,12): rd(8*n)
        elif et==6: rd(4*n)
        else:
            print('  UNKNOWN ELEMENT TYPE',et); break
    else:
        print('UNKNOWN TYPE',t); break
