import os
os.mkdir(r'S:\work\inf\crates\zzz_test')
try:
    os.rename(r'S:\work\inf\crates\zzz_test', r'S:\work\inf\crates\yyy_test')
    print('rename ok')
except Exception as e:
    print('rename err', repr(e))
print(os.path.exists(r'S:\work\inf\crates\zzz_test'), os.path.exists(r'S:\work\inf\crates\yyy_test'))
if os.path.exists(r'S:\work\inf\crates\yyy_test'):
    os.rmdir(r'S:\work\inf\crates\yyy_test')
if os.path.exists(r'S:\work\inf\crates\zzz_test'):
    os.rmdir(r'S:\work\inf\crates\zzz_test')
