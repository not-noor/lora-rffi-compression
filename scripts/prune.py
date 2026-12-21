#!/usr/bin/env python3
"""
Structured pruning of the trained full model, then fine-tuning with the masks fixed.

Every attention head, FFN unit and classifier unit is scored by how much it adds to the
next layer's input on training images; the weakest are zeroed. The default targets give
the project's compressed structure:
    heads per layer 4, 3, 3   FFN units 80 per layer   classifier hidden 40
    -> 28,664 of 128,874 parameters removed (22.2 %), 100,210 left

The output keeps the full shape with zeros in it (the "masked" model). Run
scripts/compact.py on it to remove the zeros physically.

    python scripts/prune.py --model models/float.pth --out models/masked.pth
"""
import argparse
import os

import _path  # noqa: F401
import numpy as np
import torch

from rffi.compress import apply_masks, build_masks, importance_scores
from rffi.model import count_parameters, load_model
from rffi.train_utils import accuracy, fit, load_eval_data, pick_device, scenario_table


def int_list(s, n):
    v = [int(x) for x in s.split(",")]
    return v * n if len(v) == 1 else v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="trained full model (.pth)")
    ap.add_argument("--data", default=_path.DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(_path.MODELS, "masked.pth"))
    ap.add_argument("--heads", default="4,3,3", help="heads to keep per layer (of 4)")
    ap.add_argument("--ffn", default="80", help="FFN units to keep per layer (of 128)")
    ap.add_argument("--hidden", type=int, default=40, help="classifier units to keep (of 64)")
    ap.add_argument("--calib", type=int, default=600, help="training images used for scoring")
    ap.add_argument("--epochs", type=int, default=40, help="fine-tuning epochs")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    dev = pick_device()
    model = load_model(a.model, dev)
    reference = load_model(a.model, dev)
    n_layers = len(model.layers)
    keep_h, keep_f = int_list(a.heads, n_layers), int_list(a.ffn, n_layers)

    X, y, tr, ho, scen = load_eval_data(a.data, a.n_test)
    rng = np.random.default_rng(a.seed)
    calib = X[rng.choice(tr, size=min(a.calib, len(tr)), replace=False)]
    scores = importance_scores(model, calib, device=dev)
    for l in range(n_layers):
        print(f"  layer {l} head scores: " + " ".join(f"{s:.3f}" for s in scores["heads"][l].tolist()))
    masks = build_masks(model, scores, keep_h, keep_f, a.hidden)
    apply_masks(model, masks)
    total, zeros = count_parameters(model)
    print(f"Pruned to heads {keep_h}, FFN {keep_f}, classifier {a.hidden}: "
          f"{zeros:,} of {total:,} parameters zero ({100 * zeros / total:.1f} %)")
    print(f"Held-out accuracy right after pruning: {accuracy(model, X[ho], y[ho], dev):.1f} %")

    print(f"\nFine-tuning {a.epochs} epochs with the masks fixed ...")
    model, _ = fit(model, X[tr], y[tr], X[ho], y[ho], a.epochs, a.lr, a.batch, device=dev, masks=masks)
    kept = all(bool((p[masks[n].to(p.device) == 0] == 0).all())
               for n, p in model.named_parameters() if n in masks)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save(model.state_dict(), a.out)
    print(f"Saved {a.out}  (pruned positions still zero: {'yes' if kept else 'NO'})")
    scenario_table({"float": reference, "pruned": model}, scen, dev)


if __name__ == "__main__":
    main()
