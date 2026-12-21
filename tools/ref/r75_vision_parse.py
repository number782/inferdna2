#!/usr/bin/env python3
"""Parse mtmd-debug common_debug_cb_eval dump: header + corner samples + sum.

The callback prints for each graph node:
  header line: common_debug_cb_eval: <name> = (<type>) <op>(<src0>{...}, <src1>{...}) = {ne0, ne1, ne2, ne3}
  for each i3 slice (ALL slices, ne3 not truncated):
    [
        [                       <- i2 selected: first 3 and last 3 if ne2 > 6, else all
            [ v, v, ..., v ],   <- i1 selected similarly; values: i0 first 3 / last 3 if ne0 > 6
            ...
        ],
    ]
    sum = <float>               <- sum over the WHOLE tensor (repeated per i3 slice)

So for ne3 == 1 we only get a 6x6x6 corner sample; when ne3 > 1 (e.g. conv output
{64, 64, 1, 1536}) we get every i3 slice but still only the 6x6 spatial corner.
This module turns the log into a list of nodes with sparse value dicts.
"""
import re, sys, json

HDR = re.compile(r'^common_debug_cb_eval:\s+(.*?)\s+= \((\w+)\)\s+(\w+)\((.*)\)\s+=\s+\{([\d, ]+)\}\s*$')

def sel(ne, n=3):
    return list(range(ne)) if ne <= 2 * n else [0, 1, 2, ne - 3, ne - 2, ne - 1]

def parse(path):
    lines = open(path, encoding='utf-8').read().splitlines()
    nodes = []
    i = 0
    N = len(lines)
    while i < N:
        m = HDR.match(lines[i])
        if not m:
            i += 1
            continue
        name, typ, op, srcs, shape_s = m.groups()
        ne = [int(x) for x in shape_s.split(',')]
        # find header index
        hidx = i
        i += 1
        vals = {}
        sums = []
        i3 = 0
        while i < N and not lines[i].startswith('common_debug_cb_eval'):
            s = lines[i].strip()
            if s.startswith('sum = '):
                sums.append(float(s.split('=')[1]))
                i3 += 1
                i += 1
                continue
            if s == '[':
                # start of i3 slice: parse i2 groups
                i += 1
                i2_groups = []
                while i < N and lines[i].strip() != ']' and not lines[i].startswith('common_debug_cb_eval'):
                    t = lines[i].strip()
                    if t == '[':
                        i += 1
                        rows = []
                        while i < N and lines[i].strip() != '],':
                            r = lines[i].strip()
                            if r.startswith('['):
                                body = r[1:].rstrip(',').strip()
                                if body.endswith(']'):
                                    body = body[:-1]
                                parts = [p.strip() for p in body.split(',') if p.strip()]
                                if '...' in parts:
                                    idx = parts.index('...')
                                    vals_str = parts[:idx] + parts[idx + 1:]
                                else:
                                    vals_str = parts
                                rows.append([float(p) for p in vals_str])
                            i += 1
                        i2_groups.append(rows)
                        i += 1  # skip '],'
                    elif t.startswith('...'):
                        i += 1
                    else:
                        i += 1
                i += 1  # skip ']'
                s0, s1, s2 = sel(ne[0]), sel(ne[1]), sel(ne[2])
                if len(i2_groups) != len(s2):
                    raise RuntimeError(f'node {name}: i2 groups {len(i2_groups)} != {len(s2)} at line {i}')
                for g, i2 in enumerate(s2):
                    rows = i2_groups[g]
                    if len(rows) != len(s1):
                        raise RuntimeError(f'node {name}: rows {len(rows)} != {len(s1)}')
                    for rr, i1 in enumerate(s1):
                        row = rows[rr]
                        if len(row) != len(s0):
                            raise RuntimeError(f'node {name}: vals {len(row)} != {len(s0)} at i3={i3}')
                        for cc, i0 in enumerate(s0):
                            vals[(i0, i1, i2, i3)] = row[cc]
                continue
            i += 1
        nodes.append(dict(idx=len(nodes), line=hidx, name=name, type=typ, op=op, srcs=srcs,
                          ne=ne, vals=vals, sums=sums))
    return nodes

if __name__ == '__main__':
    path = sys.argv[1]
    nodes = parse(path)
    print(f'parsed {len(nodes)} nodes from {path}')
    if '--json' in sys.argv:
        out = sys.argv[sys.argv.index('--json') + 1]
        with open(out, 'w') as f:
            json.dump([{**n, 'vals': {f'{k[0]},{k[1]},{k[2]},{k[3]}': v for k, v in n['vals'].items()}} for n in nodes], f)
        print('wrote', out)
    for n in nodes[:5]:
        print(n['idx'], n['name'], n['ne'], n['op'], 'vals', len(n['vals']), 'sums', n['sums'][:2])
