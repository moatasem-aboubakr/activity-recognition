"""Classify a single raw 50 Hz window using frozen weights."""
import argparse
from pathlib import Path

import numpy as np
import torch

from models import ActivityModel, MODELS
from prepare import LABELS


def restore(name, seed=17, device="cpu"):
    ck = torch.load(Path("checkpoints") / f"{name}_{seed}.pt",
                    map_location=device, weights_only=True)
    assert ck["name"] == name and ck["seed"] == seed
    model = ActivityModel(name, ck["dropout"], motion=ck["motion"]).to(device)
    model.load_state_dict(ck["state"])
    return model.eval(), ck["mean"], ck["std"]


def predict(x, name, seed=17):
    if x.shape != (128, 6) or not np.isfinite(x).all():
        raise ValueError("Expected 128 finite rows of ax,ay,az,gx,gy,gz")
    net, mu, sd = restore(name, seed)
    with torch.inference_mode():
        logits = net((torch.as_tensor(x, dtype=torch.float32)[None] - mu) / sd)
        prob, label = logits.softmax(1).max(1)
    return LABELS[label.item()], prob.item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="128 rows, six columns, no header")
    parser.add_argument("--model", choices=MODELS, help="Default runs all three")
    parser.add_argument("--seed", type=int, default=17, choices=[17, 42, 73])
    args = parser.parse_args()
    torch.set_num_threads(1)
    x = np.loadtxt(args.csv, delimiter=",", dtype="f")
    for name in [args.model] if args.model else MODELS:
        label, confidence = predict(x, name, args.seed)
        print(f"{name:5}  {label:12}  softmax {confidence:.3f}")
