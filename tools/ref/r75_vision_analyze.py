#!/usr/bin/env python3
"""Analyze mtmd-debug encode log: list dumped nodes, spans, and inspect key tensors."""
import re, sys, json

p = 'tools/ref/r75_vision_ref_encode_gray_896.out.txt'
if len(sys.argv) > 1 and not sys.argv[1].startswith('--'):
    p = sys.argv[1]
lines = open(p, encoding='utf-8').read().splitlines()
idx = [i for i, l in enumerate(lines) if l.startswith('common_debug_cb_eval')]
print('headers', len(idx), 'total lines', len(lines))

def summarize():
    out = []
    for k, i in enumerate(idx):
        end = idx[k + 1] if k + 1 < len(idx) else len(lines)
        hdr = lines[i]
        m = re.match(r'common_debug_cb_eval:\s+(.*?)\s+= \((.*?)\)\s+(.*?)\s+=\s+(\{.*\})', hdr)
        if m:
            name, typ, op, shape = m.groups()
            out.append((name, typ, op, shape, end - i))
        else:
            out.append((hdr[:120], '?', '?', '?', end - i))
    return out

if '--list' in sys.argv:
    for name, typ, op, shape, n in summarize():
        print(f'{n:5d} {name:40s} {typ:5s} {op[:40]:40s} {shape}')
    sys.exit(0)

if '--grep' in sys.argv:
    pat = sys.argv[sys.argv.index('--grep') + 1]
    for name, typ, op, shape, n in summarize():
        if re.search(pat, name):
            print(f'{n:5d} {name:40s} {typ:5s} {op[:60]:60s} {shape}')
    sys.exit(0)

if '--dump' in sys.argv:
    pat = sys.argv[sys.argv.index('--dump') + 1]
    maxlines = int(sys.argv[sys.argv.index('--dump') + 2]) if len(sys.argv) > sys.argv.index('--dump') + 2 else 60
    for k, i in enumerate(idx):
        if re.search(pat, lines[i]):
            end = idx[k + 1] if k + 1 < len(idx) else len(lines)
            print(f'### {k} lines {i}..{end} ({end-i} lines)')
            for j in range(i, min(i + maxlines, end)):
                print(lines[j][:220])
            if end - i > maxlines:
                print(f'... ({end-i-maxlines} more lines; last 3:)')
                for j in range(max(i + maxlines, end - 3), end):
                    print(lines[j][:220])
    sys.exit(0)

if '--range' in sys.argv:
    a = int(sys.argv[sys.argv.index('--range') + 1])
    b = int(sys.argv[sys.argv.index('--range') + 2])
    for k in range(a, min(b, len(idx))):
        i = idx[k]
        end = idx[k + 1] if k + 1 < len(idx) else len(lines)
        print(f'### {k} lines {i}..{end} ({end-i}): {lines[i][:200]}')
    sys.exit(0)

if '--unique' in sys.argv:
    import collections
    cnt = collections.Counter()
    spans = collections.defaultdict(int)
    for name, typ, op, shape, n in summarize():
        base = re.sub(r'-\d+$', '-N', name)
        base = re.sub(r'node_\d+', 'node_N', base)
        cnt[base] += 1
        spans[base] = max(spans[base], n)
    for base, c in sorted(cnt.items()):
        print(f'{c:4d} x {spans[base]:5d} lines  {base}')
    sys.exit(0)

if '--largest' in sys.argv:
    rows = sorted(summarize(), key=lambda r: -r[4])[:25]
    for name, typ, op, shape, n in rows:
        print(f'{n:6d} {name:45s} {shape}')
    sys.exit(0)

if '--inputs' in sys.argv:
    for name, typ, op, shape, n in summarize():
        if any(s in name for s in ['muse_glimmer', 'sp_mask', 'inp_raw', 'node_0', 'mask', 'pos_w', 'pos_h', 'perm']):
            print(f'{n:5d} {name:50s} {typ:5s} {op[:50]:50s} {shape}')
    sys.exit(0)

for name, typ, op, shape, n in summarize():
    print(f'{n:5d} {name:40s} {typ:5s} {op[:40]:40s} {shape}')
