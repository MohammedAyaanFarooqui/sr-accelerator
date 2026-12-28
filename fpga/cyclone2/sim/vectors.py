import sys
sys.path.insert(0,'.')
from send import *
p=load_params('int8_qat_params.npz')
m=packet(b'M',model_bytes(p))
t=packet(b'T',pattern().tobytes())
r=upscale_int(p,pattern()).tobytes()
def write(name,data):
    Path('sim/'+name+'.mem').write_text(''.join('%02x\n'%x for x in data))
write('request',m+t)
write('answer',b'\x06'+r+crc(r))
