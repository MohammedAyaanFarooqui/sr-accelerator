import numpy as np
import torch
import sys

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.evaluate import score, upscale_float
from model.golden import load_params, upscale_int
from model.net import TinySR


def main():
    model = TinySR()
    model.load_state_dict(torch.load("model/float_model.pt"))
    model.eval()
    params = load_params(sys.argv[1]) if len(sys.argv) > 1 else load_params()
    stats = {}

    for name in ("set5", "set14"):
        print(f"\n== {name} ==")
        print(f"{'image':<18}{'float':>8}{'int8':>8}{'delta':>8}{'same %':>9}{'max diff':>10}")
        f_all, q_all = [], []
        for path in list_images(f"data/{name}"):
            hr = crop_to_even(load_y(path))
            lr = downscale(hr)
            sr_f = upscale_float(model, lr)
            sr_q = upscale_int(params, lr, stats)

            pf, pq = score(hr, sr_f)[0], score(hr, sr_q)[0]
            diff = np.abs(sr_f.astype(int) - sr_q.astype(int))
            same = 100.0 * np.mean(diff == 0)
            print(f"{path.name:<18}{pf:>8.2f}{pq:>8.2f}{pq - pf:>8.2f}{same:>9.1f}{diff.max():>10d}")
            f_all.append(pf)
            q_all.append(pq)
        print(f"{'MEAN':<18}{np.mean(f_all):>8.2f}{np.mean(q_all):>8.2f}"
              f"{np.mean(q_all) - np.mean(f_all):>8.2f}")

    print("\naccumulator sizes:")
    for i in (1, 2, 3):
        bits = stats[i].bit_length() + 1       # +1 for the sign bit
        print(f"  layer {i}: max |acc| = {stats[i]}  -> needs {bits} bits")


if __name__ == "__main__":
    main()