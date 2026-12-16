import sys

import numpy as np

# Limits of the RTL in rtl/ (mac.v, requant.v, conv_layer.v)
ACCW = 20            # signed accumulator bits
M0_MAX = (1 << 15) - 1   # m0 is a 15-bit unsigned port
SHIFT_MAX = 31           # shift is a 5-bit port
PW = ACCW + 15 + 1       # requantize product width
SHAPES = {1: (16, 1, 5, 5), 2: (16, 16, 3, 3), 3: (4, 16, 3, 3)}


def check(path):
    d = np.load(path)
    problems = []
    expected = {f"{k}{i}" for k in ("w", "b") for i in (1, 2, 3)} | {f"{k}_{i}" for k in ("m0", "shift") for i in (1, 2, 3)}
    if set(d.files) != expected:
        problems.append(f"unexpected arrays: missing {sorted(expected - set(d.files))}, extra {sorted(set(d.files) - expected)}")
        return problems
    print(f"{path}")
    print(f"{'layer':<6}{'acc min':>10}{'acc max':>10}{'bits':>6}{'margin':>10}{'m0':>8}{'shift':>7}{'product bits':>14}")
    for i in (1, 2, 3):
        w = d[f"w{i}"].astype(np.int64)
        b = d[f"b{i}"].astype(np.int64)
        m0, sh = int(d[f"m0_{i}"]), int(d[f"shift_{i}"])
        if w.shape != SHAPES[i]:
            problems.append(f"layer {i}: weight shape {w.shape}, expected {SHAPES[i]}")
        if w.min() < -127 or w.max() > 127:
            problems.append(f"layer {i}: weights outside -127..127 ({w.min()}..{w.max()})")
        flat = w.reshape(w.shape[0], -1)
        acc_max = int((255 * np.where(flat > 0, flat, 0).sum(1) + b).max())
        acc_min = int((255 * np.where(flat < 0, flat, 0).sum(1) + b).min())
        worst = max(abs(acc_max), abs(acc_min))
        bits = worst.bit_length() + 1
        margin = (1 << (ACCW - 1)) - 1 - worst
        prod_bits = (worst * m0 + (1 << (sh - 1))).bit_length() + 1 if sh >= 1 else 99
        print(f"{i:<6}{acc_min:>10}{acc_max:>10}{bits:>6}{margin:>10}{m0:>8}{sh:>7}{prod_bits:>14}")
        if acc_min < -(1 << (ACCW - 1)) or acc_max > (1 << (ACCW - 1)) - 1:
            problems.append(f"layer {i}: accumulator needs {bits} bits, hardware has {ACCW}")
        if not 1 <= m0 <= M0_MAX:
            problems.append(f"layer {i}: m0 = {m0} does not fit the 15-bit port")
        if not 1 <= sh <= SHIFT_MAX:
            problems.append(f"layer {i}: shift = {sh} does not fit the 5-bit port (1..31)")
        if prod_bits > PW:
            problems.append(f"layer {i}: requantize product needs {prod_bits} bits, hardware has {PW}")
        if b.min() < -(1 << (ACCW - 1)) or b.max() > (1 << (ACCW - 1)) - 1:
            problems.append(f"layer {i}: a bias does not fit {ACCW} bits")
    return problems


if __name__ == "__main__":
    bad = []
    for p in sys.argv[1:]:
        bad += check(p)
    print()
    if bad:
        print("FAIL")
        for line in bad:
            print("  -", line)
        sys.exit(1)
    print("PASS: every value fits the current RTL widths (20-bit accumulator, 15-bit m0, 5-bit shift, 36-bit product)")