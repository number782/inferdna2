import sys
for tag in ('ours','llama'):
    d=open(r'tools\ref\ernie_det2_%d_%s.out'%(int(sys.argv[1]),tag),'rb').read()
    t=d.decode('utf-16') if d[:2]==b'\xff\xfe' else d.decode('utf-8','replace')
    print(tag+':',ascii(t[:160]))
