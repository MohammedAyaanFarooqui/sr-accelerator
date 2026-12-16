import sys
from pathlib import Path

import numpy as np

from model.golden import load_params

OUT = Path("tb/vectors_c2")


def pack_weights(w, lanes):
    """Pack int8 weights [cout][cin][k][k] into wide words, one 8-bit weight per lane.
    Word address = group * taps + tap. Lane l of group g holds output channel g*lanes + l."""
    cout = w.shape[0]
    assert cout % lanes == 0, "lanes must divide the number of output channels"
    flat = w.reshape(cout, -1).astype(np.int64)
    taps = flat.shape[1]
    words = []
    for g in range(cout // lanes):
        for t in range(taps):
            word = 0
            for lane in range(lanes):
                word |= (int(flat[g * lanes + lane, t]) & 0xFF) << (8 * lane)
            words.append(word)
    return words


def check(words, w, lanes):
    """Unpack every word again and compare with the original weights."""
    flat = w.reshape(w.shape[0], -1)
    taps = flat.shape[1]
    for g in range(w.shape[0] // lanes):
        for t in range(taps):
            word = words[g * taps + t]
            for lane in range(lanes):
                byte = (word >> (8 * lane)) & 0xFF
                value = byte - 256 if byte >= 128 else byte
                assert value == flat[g * lanes + lane, t], (g, t, lane)


def main():
    lanes_per_layer = [int(a) for a in sys.argv[1:4]] if len(sys.argv) >= 4 else [4, 4, 4]
    params = load_params("model/int8_qat_params.npz")
    OUT.mkdir(parents=True, exist_ok=True)
    for layer, lanes in zip((1, 2, 3), lanes_per_layer):
        w = params[f"w{layer}"]
        words = pack_weights(w, lanes)
        check(words, w, lanes)
        digits = 2 * lanes
        (OUT / f"w{layer}_p{lanes}.hex").write_text("\n".join(f"{x:0{digits}x}" for x in words) + "\n")
        bits = len(words) * 8 * lanes
        print(f"layer {layer}: {len(words)} words of {8 * lanes} bits, about {-(-bits // 4096)} memory blocks")


if __name__ == "__main__":
    main()