import numpy as np

from model.golden import load_params

params = load_params("model/int8_qat_params.npz")

for i in (1, 2, 3):
    w = params[f"w{i}"].astype(np.int64)      # (Cout, Cin, K, K)
    b = params[f"b{i}"].astype(np.int64)      # (Cout,)
    m0 = int(params[f"m0_{i}"])

    flat = w.reshape(w.shape[0], -1)          # one row per output channel
    pos = np.where(flat > 0, flat, 0).sum(axis=1)
    neg = np.where(flat < 0, flat, 0).sum(axis=1)

    acc_max = (255 * pos + b).max()           # inputs all 255 where weight > 0, all 0 elsewhere
    acc_min = (255 * neg + b).min()           # inputs all 255 where weight < 0, all 0 elsewhere
    worst = max(abs(int(acc_max)), abs(int(acc_min)))

    acc_bits = worst.bit_length() + 1         # +1 for the sign bit
    prod_bits = (worst * m0).bit_length() + 1
    print(f"layer {i}: acc range [{acc_min}, {acc_max}] -> {acc_bits} bits; "
          f"acc*m0 up to {worst * m0} -> {prod_bits} bits")