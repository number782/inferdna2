import os
for c in ['model','tokenizer','vulkan','kernels','engine','serve','cli','gguf']:
    old=r'S:\work\inf\crates\inf-'+c; new=r'S:\work\inf\crates\inferdna2-'+c
    try:
        os.rename(old,new); print('ok',c)
    except Exception as e:
        print('FAIL',c,repr(e))
