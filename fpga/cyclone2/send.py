"""PC side of the TinySR UART link. Run python send.py --help."""
import argparse, binascii, time
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from golden import load_params, upscale_int
from tiling import place, stitch, tile_jobs, tile_origins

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
            side = 16 if cmd==b'C' else 32
            n=side*side
            reply = port.read(n+2)
            if len(reply)==n+2 and crc(reply[:n])==reply[-2:]:
                return np.frombuffer(reply[:n],dtype='u1').reshape(side,side)
        if attempt<2:
            print('Serial timeout, NAK or CRC error. Retrying...')
            time.sleep(1.5)
            port.reset_input_buffer()
    raise IOError('UART failed. Check loaded project, 3.3 V TX/RX, ground, COM port and baud rate.')

def pattern():
    return np.random.default_rng(45).integers(0,256,(16,16),dtype=np.uint8)

def stitch_compact(lr, transfer):
    """Request only the valid center for interior tiles and full replies at edges."""
    h, w = lr.shape
    out = np.empty((2*h, 2*w), dtype=np.uint8)
    count = np.zeros_like(out, dtype=np.uint8)
    for job in tile_jobs(h, w, 16):
        oy, ox, y0, y1, x0, x1 = job
        # A C reply is exactly pixels [8:24, 8:24] of the full output.
        interior = (y0-oy, y1-oy, x0-ox, x1-ox) == (4, 12, 4, 12)
        reply = transfer(lr[oy:oy+16, ox:ox+16], interior)
        if interior:
            out[2*y0:2*y1, 2*x0:2*x1] = reply
            count[2*y0:2*y1, 2*x0:2*x1] += 1
        else:
            place(out, count, reply, job)
    return out, count


def process(img, transfer, *, compact=False):
    """Keep the one-argument transfer(tile) interface for bench_set5.py."""
    y,cb,cr = img.convert('YCbCr').split()
    if img.mode=='L':
        y=img
    if min(img.size)<16:
        raise ValueError('Both dimensions must be at least 16 pixels')
    if compact:
        out, count = stitch_compact(np.asarray(y), transfer)
    else:
        out, count = stitch(np.asarray(y), 16, transfer)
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
    ap.add_argument('image',nargs='?',type=Path,help='Omit for 32x32 mixed-tile self-test')
    ap.add_argument('--out',type=Path)
    ap.add_argument('--verify',action='store_true',help='Compare every returned tile with Python')
    ap.add_argument('--profile', choices=['Original','Detail','Smooth'], default='Original',
                    help='Original uses bundled weights. Other profiles require <profile>/int8_qat_params.npz.')
    ap.add_argument('--baud',type=int,default=1500000)
    ap.add_argument('--full',action='store_true',help='Use only legacy full replies for comparison')
    args=ap.parse_args()
    weights = ROOT / args.profile / 'int8_qat_params.npz'
    if args.profile == 'Original' and not weights.is_file():
        # The existing GitHub project stores its original weights next to send.py.
        weights = ROOT / 'int8_qat_params.npz'
    if not weights.is_file():
        ap.error(f'Missing {args.profile} weights: {weights}. '
                 'Use the Original profile or supply the selected profile file.')
    p = load_params(weights)
    img=ImageOps.exif_transpose(Image.open(args.image)) if args.image else Image.fromarray(np.random.default_rng(45).integers(0,256,(32,32),dtype=np.uint8))
    if min(img.size)<16:
        ap.error('Minimum input is 16x16')
    path=args.out or (args.image.with_name(args.image.stem+'_'+args.profile+'_x2.png') if args.image else Path('selftest_'+args.profile+'_64.png'))
    if args.image and path.resolve()==args.image.resolve():
        ap.error('Choose a different output filename')
    if path.exists():
        if args.out:
            ap.error('Output file already exists. Choose a new filename.')
        first=path
        i=1
        while path.exists():
            path=first.with_name(first.stem+'_'+str(i)+first.suffix)
            i+=1
    print('Profile',args.profile,'at',args.baud,'baud')
    total=len(tile_origins(img.width,16))*len(tile_origins(img.height,16))
    with serial.Serial(args.port,args.baud,timeout=3,write_timeout=4) as port:
        time.sleep(0.15)
        port.reset_input_buffer()
        exchange(port,b'M',model_bytes(p))
        print('Model acknowledged. Tiles:',total)
        t=time.monotonic()
        num=0
        compact=0
        def transfer(tile, interior=False):
            nonlocal num,compact
            crop=interior and not args.full
            res=exchange(port,b'C' if crop else b'T',tile.tobytes())
            compact+=int(crop)
            num+=1
            if args.verify or not args.image:
                expected=upscale_int(p,tile)
                bad=np.count_nonzero(res!=(expected[8:24,8:24] if crop else expected))
                if bad:
                    raise RuntimeError(f'Tile {num}: {bad} mismatched pixels')
            if num%50==0 or num==total:
                print(f'{num}/{total} tiles, elapsed {time.monotonic()-t:.1f} s',flush=True)
            return res
        result = process(img, transfer, compact=not args.full)
    elapsed=time.monotonic()-t
    print(f'{compact} compact, {num-compact} full, {num/elapsed:.2f} tiles/s')
    if not args.image and not np.array_equal(np.asarray(result),upscale_int(p,np.asarray(img))):
        raise RuntimeError('Stitched output mismatch')
    result.save(path,format='PNG')
    if args.verify or not args.image:
        print(f'PASS: {num*1024-compact*768} returned pixel values matched Python')
    print('Saved',path,result.size)
if __name__=='__main__':
    main()
