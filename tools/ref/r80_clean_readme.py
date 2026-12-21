p=r'README.md'
s=open(p,encoding='utf-8').read()
m={'Ã—':'×','Â§':'§','Â·':'·','Î£':'Σ','Ã©':'é','â€“':'–','â€”':'—','â€¦':'…','â‰¥':'≥','â‰¤':'≤','â†’':'→','â‰ˆ':'≈','â€œ':'“','â€':'”','â€˜':'‘','â€™':'’','Ã¢':'â','â‚¬':'€'}
cnt={k:s.count(k) for k in m if s.count(k)}
for k,v in m.items(): s=s.replace(k,v)
open(p,'w',encoding='utf-8',newline='').write(s)
print('replaced',cnt)
import re
bad=[x for x in ['Ã','Â','â€','Î£','â'] if x in s]
print('remaining suspicious',bad)
