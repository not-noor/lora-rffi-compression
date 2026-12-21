"""
CNN2D + Transformer for LoRa RF fingerprint identification, in PyTorch.

Two classes share the same layer names, so checkpoints map one to one:

  CNN2DTransformer         the full model, 128,874 parameters
                           (3 conv blocks 16/32/64, 3 post-norm transformer layers with
                           d_model 64, 4 heads of size 16, FFN 128, classifier hidden 64)
  CompactCNN2DTransformer  the same network after structured pruning, with the removed
                           heads and units physically taken out. The number of heads per
                           layer, the FFN width per layer and the classifier width are
                           read from the checkpoint, so any compaction result loads.

The architecture follows the MIT-licensed CNN2DTransformer of the repository credited in
README.md; the layer names here are kept identical so its checkpoints load directly.

Input: a channel-independent spectrogram, shape (batch, 1, F, T), values in 0..1.
Output: one logit per device.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MODEL = 64
HEAD_DIM = 16


class PositionalEncoding(nn.Module):
    """Sinusoidal positions, stored as the buffer `pe` of shape (1, max_len, d_model)."""

    def __init__(self, d_model=D_MODEL, max_len=512):
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, :x.shape[1]]


def _conv_stack():
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
    )


class EncoderLayer(nn.Module):
    """Post-norm transformer layer: x = LN(x + MHA(x)); x = LN(x + FFN(x)).

    compact=False: standard biases out.bias and l2.bias.
    compact=True : attn_bias and ffn_bias replace them. They also hold the constant
                   output of the heads / FFN units that compaction removed, which keeps
                   the compact model numerically equal to the pruned one.
    """

    def __init__(self, n_heads=4, ffn=128, dropout=0.1, compact=False):
        super().__init__()
        self.n_heads = n_heads
        self.compact = compact
        inner = n_heads * HEAD_DIM
        self.qkv = nn.Linear(D_MODEL, 3 * inner)
        self.out = nn.Linear(inner, D_MODEL, bias=not compact)
        self.n1 = nn.LayerNorm(D_MODEL)
        self.l1 = nn.Linear(D_MODEL, ffn)
        self.l2 = nn.Linear(ffn, D_MODEL, bias=not compact)
        self.n2 = nn.LayerNorm(D_MODEL)
        if compact:
            self.attn_bias = nn.Parameter(torch.zeros(D_MODEL))
            self.ffn_bias = nn.Parameter(torch.zeros(D_MODEL))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                                       # x: (B, L, 64)
        B, L, _ = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q, k, v = (t.reshape(B, L, self.n_heads, HEAD_DIM).transpose(1, 2) for t in (q, k, v))
        s = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(HEAD_DIM), dim=-1)
        a = (self.drop(s) @ v).transpose(1, 2).reshape(B, L, self.n_heads * HEAD_DIM)
        sa = self.out(a)
        if self.compact:
            sa = sa + self.attn_bias
        x = self.n1(x + self.drop(sa))
        ff = self.l2(self.drop(F.gelu(self.l1(x))))
        if self.compact:
            ff = ff + self.ffn_bias
        return self.n2(x + self.drop(ff))


class _Base(nn.Module):
    def forward(self, x):                                       # (B, 1, F, T)
        x = self.cnn(x)                                         # (B, 64, F/8, T/8)
        x = x.flatten(2).transpose(1, 2)                        # (B, tokens, 64)
        x = self.pos(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x.mean(dim=1))

    def load_state_dict(self, state_dict, strict=True, assign=False):
        # The checkpoint's positional table wins (its length may differ from ours).
        if "pos.pe" in state_dict:
            self.pos.pe = state_dict["pos.pe"].detach().clone().to(self.pos.pe.device)
        return super().load_state_dict(state_dict, strict=strict, assign=assign)


class CNN2DTransformer(_Base):
    def __init__(self, n_classes=10, n_layers=3, n_heads=4, ffn=128, hidden=64, dropout=0.1):
        super().__init__()
        self.cnn = _conv_stack()
        self.pos = PositionalEncoding()
        self.layers = nn.ModuleList(EncoderLayer(n_heads, ffn, dropout) for _ in range(n_layers))
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, hidden), nn.GELU(),
                                  nn.Linear(hidden, n_classes))


class CompactCNN2DTransformer(_Base):
    def __init__(self, heads=(4, 3, 3), ffn=(80, 80, 80), hidden=40, n_classes=10, dropout=0.1):
        super().__init__()
        self.cnn = _conv_stack()
        self.pos = PositionalEncoding()
        self.layers = nn.ModuleList(EncoderLayer(h, f, dropout, compact=True)
                                    for h, f in zip(heads, ffn))
        self.head = nn.Sequential(nn.LayerNorm(D_MODEL), nn.Linear(D_MODEL, hidden), nn.GELU(),
                                  nn.Linear(hidden, n_classes))

    @staticmethod
    def structure_from_state_dict(sd):
        n_layers = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("layers."))
        heads = [sd[f"layers.{l}.qkv.weight"].shape[0] // (3 * HEAD_DIM) for l in range(n_layers)]
        ffn = [sd[f"layers.{l}.l1.weight"].shape[0] for l in range(n_layers)]
        return dict(heads=heads, ffn=ffn, hidden=sd["head.1.weight"].shape[0],
                    n_classes=sd["head.3.weight"].shape[0])


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    zeros = sum(int((p == 0).sum()) for p in model.parameters())
    return total, zeros


# ---------------------------------------------------------------------------
# Loading: plain state_dict, checkpoint dict, whole pickled model, or
# torch.nn.utils.prune output (weight_orig + weight_mask)
# ---------------------------------------------------------------------------
def _state_dict_from(obj):
    if isinstance(obj, nn.Module):
        return obj.state_dict()
    sd = obj
    for k in ("state_dict", "model_state_dict", "model", "net"):
        if isinstance(obj, dict) and isinstance(obj.get(k), dict):
            sd = obj[k]
            break
    sd = {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}
    for k in [k for k in sd if k.endswith("_orig")]:
        base = k[:-5]
        mask = sd.pop(base + "_mask", None)
        w = sd.pop(k)
        sd[base] = w * mask if mask is not None else w
    return sd


_TORCH_LAYER_NAMES = {
    "self_attn.in_proj_weight": "qkv.weight",
    "self_attn.in_proj_bias": "qkv.bias",
    "self_attn.out_proj.weight": "out.weight",
    "self_attn.out_proj.bias": "out.bias",
    "linear1.weight": "l1.weight", "linear1.bias": "l1.bias",
    "linear2.weight": "l2.weight", "linear2.bias": "l2.bias",
    "norm1.weight": "n1.weight", "norm1.bias": "n1.bias",
    "norm2.weight": "n2.weight", "norm2.bias": "n2.bias",
}


def normalize_state_dict(sd):
    """Accept the original repository's checkpoint layout as well as this one.

    Original full model: nn.TransformerEncoder (post-norm, GELU) under `transformer.layers.N.*`
    and a classifier LayerNorm, Linear, GELU, Dropout, Linear (last layer `head.4`).
    Original compact model: also stores out.bias and l2.bias, which attn_bias and ffn_bias
    already contain, so they are dropped.
    """
    out = {}
    for k, v in sd.items():
        if k.startswith("transformer.layers."):
            parts = k.split(".")
            rest = ".".join(parts[3:])
            if rest not in _TORCH_LAYER_NAMES:
                raise RuntimeError(f"unknown transformer key {k}")
            k = f"layers.{parts[2]}.{_TORCH_LAYER_NAMES[rest]}"
        out[k] = v
    if "head.4.weight" in out and "head.3.weight" not in out:
        out["head.3.weight"] = out.pop("head.4.weight")
        out["head.3.bias"] = out.pop("head.4.bias")
    if any(k.endswith("attn_bias") for k in out):
        out = {k: v for k, v in out.items()
               if not (k.startswith("layers.") and (k.endswith(".out.bias") or k.endswith(".l2.bias")))}
    return out


def load_model(path, device="cpu"):
    """Load either model kind; compact checkpoints are recognised by `attn_bias`."""
    sd = normalize_state_dict(_state_dict_from(torch.load(path, map_location=device, weights_only=False)))
    if any(k.endswith("attn_bias") for k in sd):
        model = CompactCNN2DTransformer(**CompactCNN2DTransformer.structure_from_state_dict(sd))
    else:
        n_classes = sd["head.3.weight"].shape[0]
        model = CNN2DTransformer(n_classes=n_classes)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"{path}: checkpoint is missing {missing}")
    if unexpected:
        print(f"[load_model] ignored keys in {path}: {unexpected}")
    return model.to(device).eval()
