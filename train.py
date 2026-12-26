"""Equal validation searches, length and pooling studies. No test data here."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import csv
from itertools import product
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from models import ActivityModel, MODELS, parameter_count
from prepare import load

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEEDS = (17, 42, 73)
GRID = list(product((0.001, 0.003, 0.006), (0.15, 0.4)))
BATCH, EPOCHS, PATIENCE = 256, 40, 8
OUT = Path("results")
CKPT = Path("checkpoints")


def scores(y, pred):
    cm = np.bincount(6 * y + pred, minlength=36).reshape(6, 6)
    tp = cm.diagonal()
    precision = tp / cm.sum(0).clip(min=1)
    recall = tp / cm.sum(1).clip(min=1)
    f1 = 2 * tp / (cm.sum(0) + cm.sum(1)).clip(min=1)
    return dict(accuracy=tp.sum() / cm.sum(), precision=precision.mean(),
                recall=recall.mean(), f1=f1.mean())


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def tensors(x, y):
    return (torch.tensor(x, device=DEVICE, dtype=torch.float32),
            torch.tensor(y, device=DEVICE, dtype=torch.long))


def fit(name, config, seed, train, val, length=128, spread=True, jitter=False, motion=False):
    lr, dropout = GRID[config]
    torch.manual_seed(seed)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    net = ActivityModel(name, dropout, spread, motion).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    x, y = train
    vx, vy = val
    truth = vy.cpu().numpy()
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
    history = []
    best = -1
    for epoch in range(1, EPOCHS + 1):
        net.train()
        sync()
        start = perf_counter()
        losses, norms = [], []
        order = torch.randperm(len(x), generator=rng, device=DEVICE)
        for idx in order.split(BATCH):
            batch = x[idx, -length:]
            if jitter:
                batch = batch + 0.03 * torch.randn_like(batch)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(batch), y[idx])
            loss.backward()
            norms.append(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
            opt.step()
            losses.append(loss.detach() * len(idx))
        sync()
        seconds = perf_counter() - start
        net.eval()
        with torch.no_grad():
            logits = torch.cat([net(b) for b in vx[:, -length:].split(BATCH)])
            val_loss = F.cross_entropy(logits, vy).item()
            metrics = scores(truth, logits.argmax(1).cpu().numpy())
        row = dict(epoch=epoch, train_loss=torch.stack(losses).sum().item() / len(x),
                   val_loss=val_loss, grad=torch.stack(norms).mean().item(),
                   seconds=seconds, **metrics)
        if not np.isfinite(list(row.values())).all():
            raise ArithmeticError(row)
        history.append(row)
        if row["f1"] > best:
            best, best_epoch = row["f1"], epoch
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if epoch - best_epoch >= PATIENCE:
            break
    peak = torch.cuda.max_memory_allocated() / 2**20 if DEVICE == "cuda" else None
    run = dict(name=name, config=config, lr=lr, dropout=dropout, seed=seed,
               length=length, spread=spread, jitter=jitter, params=parameter_count(net),
               best_epoch=best_epoch, epochs=epoch, val_f1=best, peak_mib=peak,
               seconds=mean(r["seconds"] for r in history))
    return run, history, state


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def run_studies(motion):
    if (OUT / "test.json").exists():
        raise FileExistsError("Use a clean output directory for a new study")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    OUT.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    x, y, _ = load("train")
    v, w, _ = load("val")
    mu = x.mean((0, 1), dtype=np.float64).astype("f")
    sd = x.std((0, 1), dtype=np.float64).astype("f")
    train, val = tensors((x - mu) / sd, y), tensors((v - mu) / sd, w)
    counts = [parameter_count(ActivityModel(n, motion=motion)) for n in MODELS]
    assert max(counts) <= min(2_000_000, 1.1 * min(counts))
    hardware = torch.cuda.get_device_name() if DEVICE == "cuda" else DEVICE
    print(hardware, counts)
    selected = dict(device=hardware, torch=str(torch.__version__), models={})
    folder = OUT / ("motion" if motion else "standard")
    folder.mkdir(exist_ok=True)
    runs, curves = [], []

    def group(name, config, **options):
        states, values = [], []
        for seed in SEEDS:
            run, history, state = fit(name, config, seed, train, val, motion=motion, **options)
            runs.append(dict(id=len(runs), **run))
            curves.extend(dict(id=len(runs) - 1, **r) for r in history)
            values.append(run["val_f1"])
            states.append(state)
            print(len(runs), name, config, seed, options, run["epochs"],
                  round(values[-1], 4), round(run["seconds"], 3), flush=True)
        write_csv(folder / "runs.csv", runs)
        write_csv(folder / "curves.csv", curves)
        return mean(values), states

    for name in MODELS:
        best = -1
        for config in range(len(GRID)):
            score, states = group(name, config)
            if score > best:
                best, chosen, weights = score, config, states
        for length in (64, 96):
            group(name, chosen, length=length)
        group(name, chosen, spread=False)
        noisy, candidates = group(name, chosen, jitter=True)
        use_noise = bool(noisy > best)
        selected["models"][name] = dict(config=chosen, clean=best, noise=noisy,
                                         jitter=use_noise)
        for seed, state in zip(SEEDS, candidates if use_noise else weights):
            torch.save(dict(name=name, state=state, mean=torch.from_numpy(mu),
                            std=torch.from_numpy(sd), dropout=GRID[chosen][1], seed=seed),
                       folder / f"{name}_{seed}.pt")
    selected["deployment"] = max(MODELS, key=lambda n: max(
        selected["models"][n][key] for key in ("clean", "noise")))
    (folder / "selection.json").write_text(json.dumps(selected, indent=2))


def select():
    # Freeze one input representation for all three architectures.
    values = {}
    for variant in ("standard", "motion"):
        models = json.loads((OUT / variant / "selection.json").read_text())["models"]
        values[variant] = mean(max(m["clean"], m["noise"]) for m in models.values())
    variant = max(values, key=values.get)
    chosen = json.loads((OUT / variant / "selection.json").read_text())
    chosen.update(variant=variant, validation_means=values)
    for path in (OUT / variant).glob("*.pt"):
        checkpoint = torch.load(path, weights_only=True)
        checkpoint["motion"] = variant == "motion"
        torch.save(checkpoint, CKPT / path.name)
    (OUT / "selection.json").write_text(json.dumps(chosen, indent=2))


if __name__ == "__main__":
    run_studies(False)
    run_studies(True)
    select()
