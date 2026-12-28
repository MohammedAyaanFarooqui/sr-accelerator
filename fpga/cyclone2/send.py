"""PC side of the TinySR UART link. Run python send.py --help."""
import argparse, binascii, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from golden import load_params, upscale_int
from tiling import stitch, tile_origins

ROOT = Path(__file__).resolve().parent

def model_bytes(p):
    out = bytearray()
    for i, shape, scale in [(1,(16,1,5,5),(17387,23)),(2,(16,16,3,3),(29711,22)),(3,(4,16,3,3),(24729,22))]:
        w = p[f'w{i}']
        if (int(p[f'm0_{i}']), int(p[f'shift_{i}'])) != scale:
            raise ValueError('Scale mismatch with rtl/params.vh')
        if w.shape != shape or w.min() < -128 or w.max() > 127:
            raise ValueError('Invalid weight tensor')
        out.extend(w.astype('i1').tobytes())
    for i,n in enumerate((16,16,4),1):
        b = p[f'b{i}'].reshape(-1)
        if len(b)!=n or b.min() < -524288 or b.max() > 524287:
            raise ValueError('Invalid bias tensor')
        for v in b:
            out.extend(int(v).to_bytes(3,'little',signed=True))
    return bytes(out)

def crc(data):
    return binascii.crc_hqx(data,65535).to_bytes(2,'big')

def packet(cmd,data):
    body = cmd+data
    return b'\xa5'+body+crc(body)

def exchange(port,cmd,data):
    for attempt in range(3):
        port.write(packet(cmd,data))
        ack = port.read(1)
        if ack == b'\x06':
            if cmd == b'M':
                return
            reply = port.read(1026)
            if len(reply)==1026 and crc(reply[:1024])==reply[-2:]:
                return np.frombuffer(reply[:1024],dtype='u1').reshape(32,32)
        if attempt<2:
            print('Serial timeout, NAK or CRC error. Retrying...')
            time.sleep(1.5)
            port.reset_input_buffer()
    raise IOError('UART failed. Check loaded project, 3.3 V TX/RX, ground, COM port and baud rate.')

def pattern():
    return np.random.default_rng(45).integers(0,256,(16,16),dtype=np.uint8)

def process(img, transfer):
    y,cb,cr = img.convert('YCbCr').split()
    if img.mode=='L':
        y=img
    if min(img.size)<16:
        raise ValueError('Both dimensions must be at least 16 pixels')
    out,count=stitch(np.asarray(y),16,transfer)
    if not count.all():
        raise RuntimeError('Incomplete coverage')
    lum=Image.fromarray(out.astype('u1'))
    if img.mode=='L':
        return lum
    return Image.merge('YCbCr',(lum,cb.resize(lum.size,Image.Resampling.BICUBIC),
                                cr.resize(lum.size,Image.Resampling.BICUBIC))).convert('RGB')

def main():
    import serial
    ap=argparse.ArgumentParser()
    ap.add_argument('port',help='e.g. COM5')
    ap.add_argument('image',nargs='?',type=Path,help='Omit for 16x16 self-test')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--verify',action='store_true',help='Compare every returned tile with Python')
    ap.add_argument('--baud', type=int, default=1000000)
    args=ap.parse_args()
    p=load_params(ROOT/'int8_qat_params.npz')
    img=ImageOps.exif_transpose(Image.open(args.image)) if args.image else Image.fromarray(pattern())
    if min(img.size)<16:
        ap.error('Minimum input is 16x16')
    path=args.out or (args.image.with_name(args.image.stem+'_fpga_x2.png') if args.image else Path('selftest_32.png'))
    if args.image and path.resolve()==args.image.resolve():
        ap.error('Choose a different output filename')
    total=len(tile_origins(img.width,16))*len(tile_origins(img.height,16))
    with serial.Serial(args.port,args.baud,timeout=3,write_timeout=4) as port:
        time.sleep(0.15)
        port.reset_input_buffer()
        exchange(port,b'M',model_bytes(p))
        print('Model acknowledged. Tiles:',total)
        t=time.monotonic()
        num=0
        def transfer(tile):
            nonlocal num
            res=exchange(port,b'T',tile.tobytes())
            num+=1
            if args.verify or not args.image:
                bad=np.count_nonzero(res!=upscale_int(p,tile))
                if bad:
                    raise RuntimeError(f'Tile {num}: {bad} mismatched pixels')
            if num%50==0 or num==total:
                print(f'{num}/{total} tiles, elapsed {time.monotonic()-t:.1f} s',flush=True)
            return res
        result=process(img,transfer)
    result.save(path,format='PNG')
    if args.verify or not args.image:
        print(f'PASS: {num*1024} returned pixel values matched Python')
    print('Saved',path,result.size)
if __name__=='__main__':
    main()
