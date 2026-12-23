p = 'tools/ref/r117_docs2.py'
s = open(p, encoding='utf-8').read()
old = "    ('[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md`.',\n     '[PRIOR_ART.md](PRIOR_ART.md) §6 + `tools/ref/engine_list_scan.md` + round-117 `tools/ref/scan_*.md`.'),"
new = "    ('see [PRIOR_ART.md](PRIOR_ART.md) §6.',\n     'see [PRIOR_ART.md](PRIOR_ART.md) §6 + round-117 `tools/ref/scan_*.md`.'),"
assert old in s
s = s.replace(old, new, 1)
open(p, 'w', encoding='utf-8', newline='').write(s)
print('patched r117_docs2 anchor')
