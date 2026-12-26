"""Independent checks on saved splits, training histories and final predictions."""
import csv
import json
from hashlib import sha256
from zipfile import ZipFile

import numpy as np

from models import MODELS, parameter_count
from predict import restore
from prepare import ARCHIVE, DATA, USERS, download, load, prepare
from train import OUT, GRID, SEEDS


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def check_runs(variant):
    folder = OUT / variant
    runs = read(folder / "runs.csv")
    curves = read(folder / "curves.csv")
    selection = json.loads((folder / "selection.json").read_text())
    assert len(runs) == 90
    for name in MODELS:
        trials = [r for r in runs if r["name"] == name]
        settings = selection["models"][name]
        config = settings["config"]
        grid = []
        for i in range(len(GRID)):
            group = [r for r in trials if int(r["config"]) == i and
                     r["length"] == "128" and r["spread"] == "True" and r["jitter"] == "False"]
            assert sorted(int(r["seed"]) for r in group) == list(SEEDS)
            grid.append(np.mean([float(r["val_f1"]) for r in group]))
        assert config == np.argmax(grid) and np.isclose(max(grid), settings["clean"])
        noisy = [float(r["val_f1"]) for r in trials if r["jitter"] == "True"]
        assert np.isclose(np.mean(noisy), settings["noise"])
        assert settings["jitter"] == (settings["noise"] > settings["clean"])
        for seed in SEEDS:
            subset = [r for r in trials if int(r["seed"]) == seed and int(r["config"]) == config]
            assert sorted(int(r["length"]) for r in subset) == [64, 96, 128, 128, 128]
            assert sum(r["spread"] == "False" for r in subset) == 1
            assert sum(r["jitter"] == "True" for r in subset) == 1
        for r in trials:
            trace = [h for h in curves if h["id"] == r["id"]]
            best = max(trace, key=lambda h: float(h["f1"]))
            assert len(trace) == int(r["epochs"]) and best["epoch"] == r["best_epoch"]
            assert float(best["f1"]) == float(r["val_f1"])


def check_splits():
    download()
    with ZipFile(ARCHIVE) as archive:
        spans = np.loadtxt(archive.open("RawData/labels.txt"), dtype=int)
    hashes, recordings = set(), set()
    assert sorted(sum(USERS.values(), [])) == list(range(1, 31))
    for part, users in USERS.items():
        if not (DATA / f"{part}.npz").exists():
            prepare(part)
        x, y, ids = load(part)
        assert set(ids[:, 0]) == set(users)
        assert recordings.isdisjoint(ids[:, 1])
        recordings.update(ids[:, 1])
        for (user, log, start), label in zip(ids, y):
            matches = spans[(spans[:, 0] == log) & (spans[:, 1] == user)
                            & (spans[:, 3] <= start) & (spans[:, 4] >= start + 128)]
            assert len(matches) == 1 and matches[0, 2] == label + 1
        assert x.shape == (len(y), 128, 6) and np.isfinite(x).all()
        windows = {sha256(a.tobytes()).digest() for a in x}
        assert hashes.isdisjoint(windows)
        hashes.update(windows)


def main():
    test = json.loads((OUT / "test.json").read_text())
    for variant in ("standard", "motion"):
        check_runs(variant)
    check_splits()
    x, _, _ = load("train")
    expected_mean = x.mean((0, 1), dtype=np.float64)
    expected_std = x.std((0, 1), dtype=np.float64)
    _, y, ids = load("test")
    rows = read(OUT / "predictions.csv")
    assert set(test) == {"LR", *MODELS}
    np.testing.assert_array_equal(y, [int(r["truth"]) for r in rows])
    np.testing.assert_array_equal(ids, [[int(r[k]) for k in ("user", "experiment", "start")]
                                        for r in rows])
    counts = []
    for name, values in test.items():
        for r in values:
            seed = r["seed"]
            pred = [int(row[f"{name}_{seed}"]) for row in rows]
            pred = np.asarray(pred)
            per_class = []
            for k in range(6):
                actual, guessed = y == k, pred == k
                hits = (actual & guessed).sum()
                per_class.append([hits / max(1, guessed.sum()), hits / actual.sum(),
                                  2 * hits / (actual.sum() + guessed.sum())])
            np.testing.assert_allclose([(pred == y).mean(), *np.mean(per_class, axis=0)],
                                       [r[k] for k in ("accuracy", "precision", "recall", "f1")])
            if name in MODELS:
                model, mu, sd = restore(name, seed)
                counts.append(parameter_count(model))
                np.testing.assert_allclose(mu, expected_mean)
                np.testing.assert_allclose(sd, expected_std)
    assert len(counts) == 9 and max(counts) <= min(2_000_000, min(counts) * 1.1)
    print("Passed: budgets, best epochs, user splits, window hashes, scaling, counts and metrics.")


if __name__ == "__main__":
    main()
