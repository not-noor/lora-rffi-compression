#!/usr/bin/env python3
"""
INT8 post-training quantization of the compact model, with an accuracy check.

  * BatchNorm folded into the convs
  * every Conv2d / Linear weight -> int8, one scale per output channel (symmetric)
  * --act8: activations into every Conv2d / Linear also int8 (scale per tensor,
    calibrated on training images), i.e. a fully integer datapath

Writes an .npz (int8 weights + scales, read by rffi/model_np.py) and, with --header,
a C header with the same int8 arrays for HLS.

    python scripts/quantize_int8.py --model models/compact.pth --act8 \\
        --out models/compact_int8.npz --header models/weights_int8.h
"""
import argparse
import os

import _path  # noqa: F401
import numpy as np
import torch

from rffi.model import count_parameters, load_model
from rffi.quant import add_activation_quant, export_c_header, export_npz, quantize_weights
from rffi.train_utils import load_eval_data, scenario_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="compact (or masked) .pth")
    ap.add_argument("--data", default=_path.DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(_path.MODELS, "compact_int8.npz"))
    ap.add_argument("--header", default=None, help="also write the int8 weights as a C header")
    ap.add_argument("--act8", action="store_true", help="int8 activations too (W8A8)")
    ap.add_argument("--calib", type=int, default=500, help="training images for activation ranges")
    ap.add_argument("--n-test", type=int, default=200)
    ap.add_argument("--no-eval", action="store_true", help="skip the accuracy check (no dataset needed)")
    a = ap.parse_args()

    model = load_model(a.model)
    qmodel, table = quantize_weights(model)
    n_w = sum(q.numel() for q, _ in table.values())
    n_all = count_parameters(model)[0]
    print(f"Quantized {len(table)} weight tensors: {n_w:,} int8 weights "
          f"({n_all - n_w:,} biases / norm parameters stay float32)")
    print(f"Weight memory: float32 {4 * n_all / 1024:.1f} KB -> "
          f"int8 {(n_w + 4 * (n_all - n_w) + 4 * sum(s.numel() for _, s in table.values())) / 1024:.1f} KB")

    act_scales = None
    if not a.no_eval:
        X, y, tr, ho, scen = load_eval_data(a.data, a.n_test)
        if a.act8:
            rng = np.random.default_rng(0)
            act_scales = add_activation_quant(qmodel, X[rng.choice(tr, size=min(a.calib, len(tr)), replace=False)])
        scenario_table({"float32": model, "int8 W8A8" if a.act8 else "int8 W8A32": qmodel}, scen)
    elif a.act8:
        print("--act8 needs calibration data; drop --no-eval to use it.")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    export_npz(a.out, qmodel, table, act_scales)
    print(f"\nSaved {a.out}  ({os.path.getsize(a.out) / 1024:.1f} KB)")
    if a.header:
        export_c_header(a.header, table)
        print(f"Saved {a.header}")


if __name__ == "__main__":
    main()
