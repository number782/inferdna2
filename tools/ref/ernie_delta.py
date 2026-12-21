import numpy as np
x=np.fromfile(r'tools\ref\dbg_L1_x.bin',dtype=np.float32)
xf=np.fromfile(r'tools\ref\dbg_L1_ffn_x.bin',dtype=np.float32)
print('x max',np.abs(x).max(),'xf max',np.abs(xf).max(),'delta max',np.abs(xf-x).max())
print('delta first4',(xf-x)[:4])
