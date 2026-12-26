"""Run development diagnostics, then score locked models on held-out users."""
import json
from time import perf_counter

import numpy as np
import torch

from train import DEVICE, OUT, SEEDS, scores, sync, write_csv
from models import MODELS
from predict import restore
from prepare import DATA, download, load, prepare


def summaries(x):
    return torch.cat((x.mean(1), x.std(1), x.diff(dim=1).std(1)), dim=1)


def logistic(x, y):
    features = summaries(x)
    mean, std = features.mean(0), features.std(0)
    z = (features - mean) / std
    layer = torch.nn.Linear(18, 6, device=DEVICE)
    torch.nn.init.zeros_(layer.weight)
    torch.nn.init.zeros_(layer.bias)
    opt = torch.optim.LBFGS(layer.parameters(), max_iter=250, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(layer(z), y)
        loss = loss + layer.weight.square().sum() / (2 * len(y))
        loss.backward()
        return loss

    opt.step(closure)

    @torch.no_grad()
    def predict(batch):
        return layer((summaries(batch) - mean) / std).softmax(1)

    return predict


def latency(fn):
    with torch.inference_mode():
        for _ in range(20):
            fn()
        sync()
        times = []
        for _ in range(200):
            start = perf_counter()
            fn()
            sync()
            times.append(1000 * (perf_counter() - start))
    return float(np.median(times))


@torch.no_grad()
def classify(net, x):
    return torch.cat([net(b) for b in x.split(256)]).softmax(1).cpu().numpy()


def diagnostics():
    x, y, _ = load("val")
    rng = np.random.default_rng(308)
    shuffled = rng.permuted(np.broadcast_to(np.arange(128), x.shape[:2]), axis=1)
    rows, gradients = [], []
    for name in MODELS:
        for seed in SEEDS:
            net, mu, sd = restore(name, seed, DEVICE)
            v = (torch.tensor(x, device=DEVICE) - mu) / sd
            pred = classify(net, v).argmax(1)
            scrambled = v[np.arange(len(x))[:, None], shuffled]
            val = scores(y, pred)["f1"]
            shuffled_f1 = scores(y, classify(net, scrambled).argmax(1))["f1"]
            # In eval mode cuDNN recurrence has no backward pass.
            with torch.backends.cudnn.flags(enabled=False):
                norms = []
                for batch in v.split(128):
                    batch.requires_grad_()
                    z = net(batch)
                    g, = torch.autograd.grad(z.max(1).values.sum(), batch)
                    norms.append(g.norm(dim=2).detach())
            profile = torch.cat(norms).mean(0).cpu().tolist()
            gradients.extend(dict(name=name, seed=seed, step=t, norm=g)
                             for t, g in enumerate(profile))
            ms = latency(lambda: net(v[:1]))
            rows.append(dict(name=name, seed=seed, val_f1=val,
                             shuffled_f1=shuffled_f1, latency_ms=ms))
    write_csv(OUT / "diagnostics.csv", rows)
    write_csv(OUT / "sensitivity.csv", gradients)
    return rows


def main():
    torch.backends.cudnn.deterministic = True
    if (OUT / "test.json").exists():
        raise FileExistsError("Final results already exist. Use a fresh copy to reproduce.")
    selection = json.loads((OUT / "selection.json").read_text())
    diag = diagnostics()
    for name in MODELS:
        chosen = selection["models"][name]
        score = np.mean([r["val_f1"] for r in diag if r["name"] == name])
        assert abs(score - max(chosen["clean"], chosen["noise"])) < 1e-6
    x, y, _ = load("train")
    x = torch.tensor(x, device=DEVICE)
    y = torch.tensor(y, device=DEVICE, dtype=torch.long)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync()
    start = perf_counter()
    baseline = logistic(x, y)
    sync()
    fit_time = perf_counter() - start
    peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None
    ms = latency(lambda: baseline(x[:1]))
    print("Validation verified. Running final evaluation.")
    download()
    stats = json.loads((DATA / "development.json").read_text())
    stats["test"] = prepare("test")
    (OUT / "splits.json").write_text(json.dumps(stats, indent=2))
    test, truth, ids = load("test")
    rows = [dict(user=int(u), experiment=int(e), start=int(i), truth=int(t))
            for (u, e, i), t in zip(ids, truth)]
    metrics = {}
    for name in ("LR", *MODELS):
        metrics[name] = []
        for seed in ((0,) if name == "LR" else SEEDS):
            if name == "LR":
                probs = baseline(torch.tensor(test, device=DEVICE)).cpu().numpy()
            else:
                net, mu, sd = restore(name, seed, DEVICE)
                probs = classify(net, (torch.tensor(test, device=DEVICE) - mu) / sd)
            pred = probs.argmax(1)
            key = f"{name}_{seed}"
            for row, label, prob in zip(rows, pred, probs.max(1)):
                row[key] = int(label)
                row[key + "_p"] = round(float(prob), 6)
            result = dict(seed=seed, **scores(truth, pred))
            if name == "LR":
                result.update(fit_seconds=fit_time, latency_ms=ms, peak_mib=peak)
            print(name, result)
            metrics[name].append(result)
    write_csv(OUT / "predictions.csv", rows)
    (OUT / "test.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
