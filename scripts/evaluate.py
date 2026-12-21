#!/usr/bin/env python3
"""
Accuracy of one or more models on the held-out split and the five unseen channels.

    python scripts/evaluate.py models/float.pth models/masked.pth models/compact.pth
"""
import argparse
import os

import _path  # noqa: F401

from rffi.model import count_parameters, load_model
from rffi.train_utils import load_eval_data, pick_device, scenario_table


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help=".pth files")
    ap.add_argument("--data", default=_path.DEFAULT_DATA)
    ap.add_argument("--n-test", type=int, default=200)
    a = ap.parse_args()
    dev = pick_device()
    models = {}
    for p in a.models:
        m = load_model(p, dev)
        total, zeros = count_parameters(m)
        print(f"{p}: {total:,} parameters, {total - zeros:,} non-zero")
        models[os.path.splitext(os.path.basename(p))[0][:12]] = m
    _, _, _, _, scen = load_eval_data(a.data, a.n_test)
    scenario_table(models, scen, dev)


if __name__ == "__main__":
    main()
