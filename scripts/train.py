#!/usr/bin/env python3
"""
Train the full CNN2D + Transformer (128,874 parameters) from scratch.

Training data: devices D31..D40 on channels B, B_antenna, B_walk, 150 packets per device
per channel, 75 % train / 25 % held-out (best epoch chosen on the held-out part).
At the end it reports accuracy on the five unseen test channels.

    python scripts/train.py --data data/channel_problem --out models/float.pth
"""
import argparse
import os

import _path  # noqa: F401
import numpy as np
import torch

from rffi.model import CNN2DTransformer, count_parameters
from rffi.train_utils import fit, load_eval_data, pick_device, scenario_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=_path.DEFAULT_DATA, help="folder with the channel_problem .h5 files")
    ap.add_argument("--out", default=os.path.join(_path.MODELS, "float.pth"))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--n-test", type=int, default=200, help="test packets per device per channel")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick_device()
    X, y, tr, ho, scen = load_eval_data(a.data, a.n_test)
    model = CNN2DTransformer(n_classes=int(y.max()) + 1)
    print(f"Model: {count_parameters(model)[0]:,} parameters, training on {dev}, "
          f"{len(tr)} train / {len(ho)} held-out, image {X.shape[1]} x {X.shape[2]}")
    model, _ = fit(model, X[tr], y[tr], X[ho], y[ho], a.epochs, a.lr, a.batch, device=dev)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print(f"Saved {a.out}")
    scenario_table({"float": model}, scen, dev)


if __name__ == "__main__":
    main()
