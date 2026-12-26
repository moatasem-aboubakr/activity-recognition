"""Download UCI HAPT and window full recordings after assigning users."""
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np

URL = ("https://archive.ics.uci.edu/static/public/341/smartphone+based+"
       "recognition+of+human+activities+and+postural+transitions.zip")
DIGEST = "4ac4ae064227c07045a99551876b54d204837e995e298b6488559e209b3deb09"
DATA = Path("data")
ARCHIVE = DATA / "hapt.zip"
LABELS = ["walking", "upstairs", "downstairs", "sitting", "standing", "lying"]
USERS = {
    "train": [1, 6, 7, 8, 9, 11, 12, 13, 14, 16, 17, 18, 19, 21, 22, 24, 25, 26, 28, 29, 30],
    "val": [3, 4, 5, 10],
    "test": [2, 15, 20, 23, 27],
}
LENGTH, STRIDE = 128, 64


def download():
    DATA.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        urlretrieve(URL, ARCHIVE.with_suffix(".part"))
        ARCHIVE.with_suffix(".part").replace(ARCHIVE)
    if sha256(ARCHIVE.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive checksum")


def prepare(split):
    users = USERS[split]
    windows, labels, ids = [], [], []
    steps = 0
    with ZipFile(ARCHIVE) as z:
        spans = {}
        for line in z.read("RawData/labels.txt").splitlines():
            exp, user, activity, start, end = map(int, line.split())
            if user in users and 1 <= activity <= 6:
                spans.setdefault((exp, user), []).append((start, end, activity))
        for (exp, user), intervals in sorted(spans.items()):
            signals = []
            for sensor in ("acc", "gyro"):
                with z.open(f"RawData/{sensor}_exp{exp:02}_user{user:02}.txt") as f:
                    signals.append(np.loadtxt(f, dtype=np.float32))
            x = np.column_stack(signals)
            assert x.shape[1] == 6 and np.isfinite(x).all()
            steps += len(x)
            for start, end, activity in sorted(intervals):
                # Stay inside the annotated interval under either index origin.
                stop = min(end - 1, len(x))
                for i in range(start, stop - LENGTH + 1, STRIDE):
                    windows.append(x[i:i + LENGTH])
                    labels.append(activity - 1)
                    ids.append((user, exp, i))
    x, y, ids = map(np.asarray, (windows, labels, ids))
    assert set(ids[:, 0]) == set(users) and len(set(map(tuple, ids))) == len(y)
    assert len(np.unique(y)) == len(LABELS)
    np.savez(DATA / f"{split}.npz", x=x, y=y, ids=ids)
    stats = dict(users=users, steps=steps, windows=len(y), counts=np.bincount(y).tolist())
    print(split, stats)
    return stats


def load(split):
    with np.load(DATA / f"{split}.npz") as f:
        return f["x"], f["y"], f["ids"]


if __name__ == "__main__":
    assert sorted(sum(USERS.values(), [])) == list(range(1, 31))
    download()
    stats = {part: prepare(part) for part in ("train", "val")}
    (DATA / "development.json").write_text(json.dumps(stats, indent=2))
