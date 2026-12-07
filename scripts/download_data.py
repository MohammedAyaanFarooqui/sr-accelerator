import shutil
import tarfile
import zipfile
from pathlib import Path

from huggingface_hub import snapshot_download

RAW = Path("data/raw")
IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def fetch_test_set(repo_id, name, expected_count):
    """Download a test set from Hugging Face and keep only the HR images."""
    raw_dir = RAW / name
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=raw_dir)

    # The repo ships images inside .tar.gz archives. Unpack only the HR ones.
    for archive in raw_dir.rglob("*.tar.gz"):
        if "HR" not in archive.name:
            continue
        dest = archive.parent / archive.name.replace(".tar.gz", "")
        with tarfile.open(archive) as tf:
            try:
                tf.extractall(dest, filter="data")
            except TypeError:          # older Python without the filter option
                tf.extractall(dest)

    out_dir = Path("data") / name
    out_dir.mkdir(parents=True, exist_ok=True)
    found = 0
    for p in raw_dir.rglob("*"):
        rel = str(p.relative_to(raw_dir))
        if ".cache" in rel:
            continue
        if p.suffix.lower() in IMG_EXTS and "HR" in rel and "LR" not in rel:
            shutil.copy(p, out_dir / p.name)
            found += 1

    print(f"{name}: copied {found} HR images (expected {expected_count})")
    if found != expected_count:
        print("Unexpected count. Here is what was downloaded:")
        for p in sorted(raw_dir.rglob("*")):
            if ".cache" not in str(p):
                print("  ", p.relative_to(raw_dir))


def extract_div2k(zip_path, n_train=200, n_val=10):
    """Pull the first n_train images into data/train and the next n_val into data/val."""
    with zipfile.ZipFile(zip_path) as zf:
        names = sorted(n for n in zf.namelist() if n.lower().endswith(".png"))
        for i, name in enumerate(names[: n_train + n_val]):
            dest = Path("data/train") if i < n_train else Path("data/val")
            dest.mkdir(parents=True, exist_ok=True)
            with zf.open(name) as src, open(dest / Path(name).name, "wb") as out:
                shutil.copyfileobj(src, out)
    print(f"extracted {n_train} train and {n_val} val images")


if __name__ == "__main__":
    fetch_test_set("eugenesiow/Set5", "set5", 5)
    fetch_test_set("eugenesiow/Set14", "set14", 14)

    div2k_zip = RAW / "DIV2K_train_HR.zip"
    if Path("data/train").exists() and any(Path("data/train").iterdir()):
        print("data/train already filled, skipping DIV2K extraction")
    elif div2k_zip.exists():
        extract_div2k(div2k_zip)
    else:
        print("Download DIV2K_train_HR.zip manually and put it in data/raw/.")