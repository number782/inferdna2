import os
try:
    os.rename(r'S:\work\inf\crates\inf-gguf', r'S:\work\inf\crates\inferdna2-gguf')
    print('renamed ok')
except Exception as e:
    print('still failed:', repr(e))
