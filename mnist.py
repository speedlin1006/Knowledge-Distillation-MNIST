"""MNIST IDX, verified before use. Sample ids always refer to the original split."""
import gzip
import hashlib
import struct
import urllib.request

from common import ROOT, LOGS, dump, sha, torch
import numpy as np

FILES = [
    ("train-images-idx3-ubyte.gz", "f68b3c2dcbeaaa9fbdd348bbdeb94873", (60000, 28, 28)),
    ("train-labels-idx1-ubyte.gz", "d53e105ee54ea40749a09fcbcd1e9432", (60000,)),
    ("t10k-images-idx3-ubyte.gz", "9fb629c4189551a2d022fa330f9573f3", (10000, 28, 28)),
    ("t10k-labels-idx1-ubyte.gz", "ec29112dd5afa0611ce80d1b7f02629c", (10000,)),
]
MIRRORS = ("https://ossci-datasets.s3.amazonaws.com/mnist/",
           "https://storage.googleapis.com/cvdf-datasets/mnist/")


def fetch(name, checksum, shape):
    folder = ROOT / "data" / "MNIST" / "raw"
    folder.mkdir(exist_ok=True, parents=True)
    path = folder / name
    if not path.exists():
        errors = []
        for base in MIRRORS:
            try:
                with urllib.request.urlopen(base + name, timeout=45) as res:
                    data = res.read()
                if hashlib.md5(data).hexdigest() != checksum:
                    raise ValueError("MNIST checksum failed")
                path.write_bytes(data)
                path.with_suffix(".url.txt").write_text(base + name, encoding="utf-8")
                break
            except (OSError, ValueError) as exc:
                errors.append(str(exc))
        else:
            raise RuntimeError(f"{name}: {errors}")
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != checksum:
        raise ValueError(f"請保留並移開校驗失敗的檔案後重試 {path}")
    raw = gzip.decompress(data)
    header = struct.pack(">I" + "I"*len(shape), 2048+len(shape), *shape)
    if not raw.startswith(header) or len(raw) != len(header) + np.prod(shape):
        raise ValueError(f"{name} IDX header/length mismatch")
    arr = np.frombuffer(raw, offset=len(header), dtype=np.uint8).reshape(shape).copy()
    return torch.from_numpy(arr), sha(data)


def subset(y, exp):
    ids = torch.arange(len(y))
    if exp == "EXP05":
        return ids[y != 3]
    if exp == "EXP06":
        return ids[(y == 7) | (y == 8)]
    return ids


class MNIST:
    def __init__(self, smoke=False):
        self.smoke = smoke
        files = [fetch(*item) for item in FILES]
        (x, y, tx, ty) = [a for a, _ in files]
        self.hashes = {item[0]: f[1] for item, f in zip(FILES, files)}
        self.info = dict(sha256=self.hashes, train_shape=list(x.shape), test_shape=list(tx.shape),
                         train_counts=y.long().bincount().tolist(), test_counts=ty.long().bincount().tolist(),
                         no3=len(subset(y, "EXP05")), only78=len(subset(y, "EXP06")))
        if (any(sorted(a.unique().tolist()) != list(range(10)) for a in (y, ty))
                or self.info["no3"] != 53869 or self.info["only78"] != 12116
                or self.info["test_counts"][3] != 1010):
            raise ValueError("MNIST label/split mismatch")
        # The smoke hold-out also comes from training, so the official test is never used to debug.
        if smoke:
            x, y, tx, ty = x[:1024], y[:1024], x[1024:1280], y[1024:1280]
        self.x = x.flatten(1).float().div_(255)
        self.y = y.long()
        self.tx = tx.flatten(1).float().div_(255)
        self.ty = ty.long()

    def cuda(self):
        self.x, self.tx = self.x.cuda(), self.tx.cuda()
        self.labels = self.y.cuda()
        return self


if __name__ == "__main__":
    data = MNIST()
    dump(LOGS / "mnist.json", data.info)
    print(data.info)
