import struct, sys

p = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None
f = open(p, 'rb')
f.read(4)
ver, nt, nkv = struct.unpack('<IQQ', f.read(20))


def rd(fmt):
    return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]


def rstr():
    n = rd('Q')
    return f.read(n).decode('utf-8', 'replace')


def rval(t):
    if t in (0, 1, 7):
        return rd('B')
    if t == 2:
        return rd('H')
    if t == 3:
        return rd('h')
    if t == 4:
        return rd('I')
    if t == 5:
        return rd('i')
    if t == 6:
        return rd('f')
    if t == 8:
        return rstr()
    if t == 9:
        et = rd('I')
        n = rd('Q')
        return [rval(et) for _ in range(n)]
    if t == 10:
        return rd('Q')
    if t == 11:
        return rd('q')
    if t == 12:
        return rd('d')
    raise Exception('type %d' % t)


for _ in range(nkv):
    k = rstr()
    t = rd('I')
    v = rval(t)
    if k == 'tokenizer.chat_template':
        if out:
            open(out, 'w', encoding='utf-8', newline='').write(v)
            print('len', len(v), '->', out)
        else:
            print(v)
