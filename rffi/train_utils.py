"""Shared training / evaluation helpers."""
import math

import numpy as np
import torch
import torch.nn as nn


def pick_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def predict(model, X, device="cpu", batch=128):
    model.eval()
    Xt = torch.as_tensor(X, dtype=torch.float32).unsqueeze(1)
    out = [model(Xt[i:i + batch].to(device)).argmax(1).cpu().numpy() for i in range(0, len(Xt), batch)]
    return np.concatenate(out)


def accuracy(model, X, y, device="cpu"):
    return 100.0 * float(np.mean(predict(model, X, device) == y))


def fit(model, Xtr, ytr, Xval, yval, epochs, lr, batch=48, warmup=4, device="cpu",
        masks=None, log=print):
    """AdamW + warmup/cosine schedule. Keeps the epoch with the best validation accuracy.
    masks: {param name: 0/1 tensor}; re-applied after every step so pruned weights stay zero."""
    from .compress import apply_masks
    model.to(device)
    if masks:
        masks = {k: v.to(device) for k, v in masks.items()}
        apply_masks(model, masks)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        p = (ep - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + math.cos(math.pi * p))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss()
    ds = torch.utils.data.TensorDataset(torch.as_tensor(Xtr, dtype=torch.float32).unsqueeze(1),
                                        torch.as_tensor(ytr, dtype=torch.long))
    loader = torch.utils.data.DataLoader(ds, batch_size=batch, shuffle=True)
    best, best_ep, best_state = -1.0, 0, None
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if masks:
                apply_masks(model, masks)
            tot += loss.item() * len(yb)
            n += len(yb)
        sched.step()
        acc = accuracy(model, Xval, yval, device)
        mark = ""
        if acc > best:
            best, best_ep = acc, ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            mark = "  *"
        log(f"  epoch {ep:3d}  loss {tot / n:.4f}  val {acc:5.1f} %{mark}")
    model.load_state_dict(best_state)
    log(f"  best val {best:.1f} % at epoch {best_ep}")
    return model.eval(), best


def load_eval_data(data_dir, n_test=200, log=print):
    """Held-out split of the training channels plus the five unseen test channels."""
    from .data import test_sets, train_heldout_split, training_set
    log("Loading data and computing spectrograms ...")
    X, y = training_set(data_dir)
    tr, ho = train_heldout_split(y)
    scen = [("Held-out (B, B_antenna, B_walk)", X[ho], y[ho])]
    scen += test_sets(data_dir, n_test)
    return X, y, tr, ho, scen


def scenario_table(models, scenarios, device="cpu", log=print):
    """models: {column name: model}. Prints accuracy per scenario and the mean."""
    names = list(models)
    log(f"\n{'Scenario':34s} {'packets':>7s} " + " ".join(f"{n:>12s}" for n in names))
    rows = []
    for sname, X, y in scenarios:
        accs = [accuracy(models[n], X, y, device) for n in names]
        rows.append(accs)
        log(f"{sname:34s} {len(y):7d} " + " ".join(f"{a:11.1f}%" for a in accs))
    mean = np.mean(rows, axis=0)
    log(f"{'Mean':34s} {'':7s} " + " ".join(f"{a:11.1f}%" for a in mean))
    return np.array(rows)
