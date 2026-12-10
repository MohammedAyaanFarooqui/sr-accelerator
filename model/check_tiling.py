import numpy as np

from model.data_utils import crop_to_even, downscale, list_images, load_y
from model.golden import load_params, upscale_int
from model.tiling import stitch

TILE = 32


def main():
    params = load_params("model/int8_qat_params.npz")
    for path in list_images("data/set5"):
        lr = downscale(crop_to_even(load_y(path)))
        whole = upscale_int(params, lr).astype(np.int64)
        tiled, count = stitch(lr, TILE, lambda t: upscale_int(params, t))
        ok = bool(np.all(count >= 1)) and np.array_equal(tiled, whole)
        print(f"{path.name:<14} low-res {lr.shape}: covered={bool(np.all(count >= 1))}  "
              f"tiled == whole image: {np.array_equal(tiled, whole)}")
        assert ok


if __name__ == "__main__":
    main()