#!/usr/bin/env python3
"""
Export the compact model to a float32 .npz for rffi/model_np.py (PyTorch-free inference
on an ARM board) and check that NumPy and PyTorch give the same logits.

    python scripts/export_numpy.py --model models/compact.pth --out models/compact_np.npz
"""
import argparse
import os

import _path  # noqa: F401
import numpy as np
import torch

from rffi.model import load_model
from rffi.model_np import CompactModelNP


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="compact .pth")
    ap.add_argument("--out", default=os.path.join(_path.MODELS, "compact_np.npz"))
    ap.add_argument("--n", type=int, default=16, help="random images for the check")
    a = ap.parse_args()
    model = load_model(a.model)
    if not any(k.endswith("attn_bias") for k in model.state_dict()):
        raise SystemExit("Not a compact model: run scripts/compact.py first.")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    sd = {k: v.cpu().numpy().astype(np.float32) for k, v in model.state_dict().items()
          if v.dtype.is_floating_point}
    sd["pos.pe"] = sd["pos.pe"][:, :128]          # a 103 x 64 image uses 96 positions
    np.savez(a.out, **sd)
    npm = CompactModelNP(a.out)
    X = np.random.default_rng(0).random((a.n, 103, 64), dtype=np.float32)
    with torch.no_grad():
        ref = model(torch.as_tensor(X).unsqueeze(1)).numpy()
    diff = max(float(np.abs(npm.forward(x) - r).max()) for x, r in zip(X, ref))
    print(f"Saved {a.out}  ({os.path.getsize(a.out) / 1024:.1f} KB); NumPy vs PyTorch max logit difference {diff:.2e}")


if __name__ == "__main__":
    main()
