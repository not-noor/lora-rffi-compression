#!/usr/bin/env python3
"""
Turn a masked (pruned, full-shape) model into the compact model, and prove they agree.

Zeroed heads, FFN units and classifier units are cut out; any constant they still emit
is folded into the next bias (attn_bias, ffn_bias, head.3.bias). The check runs both
models on the same images and reports the largest logit difference and how often the
predicted device differs (it should be 0 %).

    python scripts/compact.py --masked models/masked.pth --out models/compact.pth
    python scripts/compact.py --masked models/masked.pth --reference models/compact.pth
        (compares with an existing compact checkpoint; saves nothing unless --out is given)
    add --data data/channel_problem to check on real spectrograms instead of random images
"""
import argparse
import os

import _path  # noqa: F401
import numpy as np
import torch

from rffi.compress import compact
from rffi.model import CompactCNN2DTransformer, count_parameters, load_model


@torch.no_grad()
def compare(a, b, X):
    x = torch.as_tensor(X, dtype=torch.float32).unsqueeze(1)
    la, lb = a(x), b(x)
    return float((la - lb).abs().max()), 100.0 * float((la.argmax(1) != lb.argmax(1)).float().mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--masked", required=True)
    ap.add_argument("--out", default=None,
                    help="where to save (default models/compact.pth; with --reference nothing is saved unless --out is given)")
    ap.add_argument("--reference", default=None, help="existing compact .pth to compare with")
    ap.add_argument("--data", default=None, help="check on real images from this folder")
    ap.add_argument("--n", type=int, default=256, help="images for the check")
    a = ap.parse_args()

    for f in [a.masked] + ([a.reference] if a.reference else []):
        if not os.path.exists(f):
            raise SystemExit(f"Not found: {f}")
    if a.out is None and not a.reference:
        a.out = os.path.join(_path.MODELS, "compact.pth")
    if a.out and any(os.path.abspath(a.out) == os.path.abspath(f) for f in [a.masked, a.reference] if f):
        raise SystemExit(f"--out {a.out} would overwrite an input file; choose another name")
    masked = load_model(a.masked)
    total, zeros = count_parameters(masked)
    small = compact(masked)
    s = CompactCNN2DTransformer.structure_from_state_dict(small.state_dict())
    print(f"Masked : {total:,} parameters, {zeros:,} zero")
    print(f"Compact: {count_parameters(small)[0]:,} parameters  heads {s['heads']}  "
          f"FFN {s['ffn']}  classifier {s['hidden']}")

    if a.data:
        from rffi.data import TRAIN_CHANNELS, load_subset, spectrograms
        sig, _ = load_subset(os.path.join(a.data, TRAIN_CHANNELS[0]), n_per_device=max(1, a.n // 10), seed=7)
        X = spectrograms(sig)
        what = "real spectrograms"
    else:
        X = np.random.default_rng(0).random((a.n, 103, 64), dtype=np.float32)
        what = "random images"
    d, p = compare(masked, small, X)
    print(f"Check on {len(X)} {what}: max logit difference {d:.2e}, prediction differs on {p:.1f} %")
    if a.reference:
        ref = load_model(a.reference)
        d, p = compare(ref, small, X)
        print(f"Against {a.reference}: max logit difference {d:.2e}, prediction differs on {p:.1f} %")

    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        torch.save(small.state_dict(), a.out)
        print(f"Saved {a.out}")


if __name__ == "__main__":
    main()
