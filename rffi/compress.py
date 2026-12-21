"""
Structured pruning and compaction.

Pruning works on whole structures, so the result can be made physically smaller:
  * attention heads   (16 rows each of q, k and v in `qkv`, 16 columns of `out`)
  * FFN units         (one row of `l1`, one column of `l2`)
  * classifier units  (one row of `head.1`, one column of `head.3`)

Step 1, prune  : score every structure on real data, zero the weakest ones (masks), and
                 fine-tune with the masks re-applied after every step. The model keeps
                 its original shape with zeros in it ("masked" model).
Step 2, compact: cut the zeroed structures out. A removed structure can still emit a
                 constant (for example a head whose value weights are zero still outputs
                 its value bias), so that constant is folded into the next bias. The
                 compact model therefore gives the same outputs as the masked one.
"""
import copy

import torch
import torch.nn.functional as F

from .model import HEAD_DIM, CompactCNN2DTransformer


# ---------------------------------------------------------------------------
# Masks
# ---------------------------------------------------------------------------
def make_masks(model):
    """1 where a parameter is non-zero, 0 where pruning removed it. In a trained model an
    exact zero only comes from pruning, so this recovers the masks of a masked checkpoint."""
    return {n: (p != 0).float() for n, p in model.named_parameters() if (p == 0).any()}


@torch.no_grad()
def apply_masks(model, masks):
    for n, p in model.named_parameters():
        if n in masks:
            p.mul_(masks[n])


def _head_rows(h, inner):
    """Row indices of head h inside qkv (its q, k and v blocks)."""
    r = torch.arange(h * HEAD_DIM, (h + 1) * HEAD_DIM)
    return torch.cat([r, r + inner, r + 2 * inner])


# ---------------------------------------------------------------------------
# Importance scores (data driven)
# ---------------------------------------------------------------------------
@torch.no_grad()
def importance_scores(model, images, batch=64, device="cpu"):
    """Average size of each structure's contribution to the next layer's input.
    images: float array (N, F, T). Returns dict with per-layer head and FFN scores and
    classifier-unit scores (higher = more important)."""
    model.eval()
    n_layers = len(model.layers)
    acc_heads = [0.0] * n_layers
    acc_ffn = [0.0] * n_layers
    acc_hid = 0.0
    store = {}
    hooks = []
    for l, layer in enumerate(model.layers):
        hooks.append(layer.out.register_forward_hook(
            lambda m, i, o, l=l: store.__setitem__(("a", l), i[0])))
        hooks.append(layer.l2.register_forward_hook(
            lambda m, i, o, l=l: store.__setitem__(("f", l), i[0])))
    hooks.append(model.head[3].register_forward_hook(
        lambda m, i, o: store.__setitem__("h", i[0])))

    X = torch.as_tensor(images, dtype=torch.float32).unsqueeze(1)
    n = 0
    for s in range(0, len(X), batch):
        xb = X[s:s + batch].to(device)
        model(xb)
        n += len(xb)
        for l, layer in enumerate(model.layers):
            a = store[("a", l)]                                  # (B, L, H*16)
            W = layer.out.weight                                 # (64, H*16)
            H = layer.n_heads
            contrib = torch.stack([
                (a[..., h * HEAD_DIM:(h + 1) * HEAD_DIM] @ W[:, h * HEAD_DIM:(h + 1) * HEAD_DIM].T)
                .norm(dim=-1).mean(dim=1).sum() for h in range(H)])
            acc_heads[l] = acc_heads[l] + contrib
            f = store[("f", l)]                                  # (B, L, ffn)
            acc_ffn[l] = acc_ffn[l] + f.abs().mean(dim=1).sum(0) * layer.l2.weight.norm(dim=0)
        hid = store["h"]                                         # (B, hidden)
        acc_hid = acc_hid + hid.abs().sum(0) * model.head[3].weight.norm(dim=0)
    for h in hooks:
        h.remove()
    return dict(heads=[(t / n).cpu() for t in acc_heads],
                ffn=[(t / n).cpu() for t in acc_ffn],
                hidden=(acc_hid / n).cpu())


def build_masks(model, scores, keep_heads, keep_ffn, keep_hidden):
    """Masks that keep the top-scoring structures. keep_heads / keep_ffn: one count per layer."""
    masks = {n: torch.ones_like(p) for n, p in model.named_parameters()}
    for l, layer in enumerate(model.layers):
        pre = f"layers.{l}."
        H = layer.n_heads
        inner = H * HEAD_DIM
        drop_h = torch.argsort(scores["heads"][l], descending=True)[keep_heads[l]:]
        for h in drop_h.tolist():
            rows = _head_rows(h, inner)
            masks[pre + "qkv.weight"][rows] = 0
            masks[pre + "qkv.bias"][rows] = 0
            masks[pre + "out.weight"][:, h * HEAD_DIM:(h + 1) * HEAD_DIM] = 0
        drop_f = torch.argsort(scores["ffn"][l], descending=True)[keep_ffn[l]:]
        masks[pre + "l1.weight"][drop_f] = 0
        masks[pre + "l1.bias"][drop_f] = 0
        masks[pre + "l2.weight"][:, drop_f] = 0
    drop_c = torch.argsort(scores["hidden"], descending=True)[keep_hidden:]
    masks["head.1.weight"][drop_c] = 0
    masks["head.1.bias"][drop_c] = 0
    masks["head.3.weight"][:, drop_c] = 0
    return {n: m for n, m in masks.items() if (m == 0).any()}


# ---------------------------------------------------------------------------
# Compaction: masked full-size model -> CompactCNN2DTransformer
# ---------------------------------------------------------------------------
@torch.no_grad()
def compact(masked):
    """Remove every zeroed head / FFN unit / classifier unit. Exact: the returned model
    gives the same outputs as `masked` (up to float rounding)."""
    m = copy.deepcopy(masked).cpu().eval()
    sd = m.state_dict()
    new = {k: v.clone() for k, v in sd.items()
           if k.startswith("cnn.") or k == "pos.pe" or ".n1." in k or ".n2." in k
           or k.startswith("head.0.")}
    heads, ffns = [], []
    for l, layer in enumerate(m.layers):
        pre = f"layers.{l}."
        H = layer.n_heads
        inner = H * HEAD_DIM
        Wqkv, bqkv = layer.qkv.weight, layer.qkv.bias
        Wo, bo = layer.out.weight, layer.out.bias
        attn_bias = bo.clone()
        keep = []
        for h in range(H):
            cols = slice(h * HEAD_DIM, (h + 1) * HEAD_DIM)
            v_rows = torch.arange(h * HEAD_DIM, (h + 1) * HEAD_DIM) + 2 * inner
            if (Wo[:, cols] == 0).all():
                continue                                       # contributes nothing
            if (Wqkv[v_rows] == 0).all():
                # softmax rows sum to 1, so the head outputs its value bias, a constant
                attn_bias += Wo[:, cols] @ bqkv[v_rows]
                continue
            keep.append(h)
        if not keep:
            raise ValueError(f"layer {l}: every head is pruned; keep at least one")
        rows = torch.cat([torch.arange(h * HEAD_DIM, (h + 1) * HEAD_DIM) + o * inner
                          for o in range(3) for h in keep])
        cols = torch.cat([torch.arange(h * HEAD_DIM, (h + 1) * HEAD_DIM) for h in keep])
        new[pre + "qkv.weight"] = Wqkv[rows].clone()
        new[pre + "qkv.bias"] = bqkv[rows].clone()
        new[pre + "out.weight"] = Wo[:, cols].clone()
        new[pre + "attn_bias"] = attn_bias

        W1, b1, W2, b2 = layer.l1.weight, layer.l1.bias, layer.l2.weight, layer.l2.bias
        ffn_bias = b2.clone()
        dead_in = (W1 == 0).all(dim=1)                          # unit outputs gelu(b1)
        dead_out = (W2 == 0).all(dim=0)
        ffn_bias += W2[:, dead_in & ~dead_out] @ F.gelu(b1[dead_in & ~dead_out])
        alive = ~(dead_in | dead_out)
        new[pre + "l1.weight"] = W1[alive].clone()
        new[pre + "l1.bias"] = b1[alive].clone()
        new[pre + "l2.weight"] = W2[:, alive].clone()
        new[pre + "ffn_bias"] = ffn_bias
        heads.append(len(keep))
        ffns.append(int(alive.sum()))

    W1, b1 = m.head[1].weight, m.head[1].bias
    W2, b2 = m.head[3].weight, m.head[3].bias
    dead_in, dead_out = (W1 == 0).all(dim=1), (W2 == 0).all(dim=0)
    b2 = b2 + W2[:, dead_in & ~dead_out] @ F.gelu(b1[dead_in & ~dead_out])
    alive = ~(dead_in | dead_out)
    new["head.1.weight"], new["head.1.bias"] = W1[alive].clone(), b1[alive].clone()
    new["head.3.weight"], new["head.3.bias"] = W2[:, alive].clone(), b2

    out = CompactCNN2DTransformer(heads=heads, ffn=ffns, hidden=int(alive.sum()),
                                  n_classes=W2.shape[0])
    out.load_state_dict(new, strict=True)
    return out.eval()
