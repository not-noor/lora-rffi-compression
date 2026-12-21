"""
The compact CNN2D + Transformer in pure NumPy, for an ARM board without PyTorch
(for example the Zynq-7035's Cortex-A9 under armhf Linux, where PyTorch has no wheels).

    from rffi.model_np import CompactModelNP
    m = CompactModelNP("models/compact_np.npz")       # float32 export
    m = CompactModelNP("models/compact_int8.npz")     # int8 export (dequantized on load)
    logits = m.forward(img)                            # img: (103, 64) float32, 0..1

Both exports come from scripts/export_numpy.py and scripts/quantize_int8.py.
"""
import numpy as np


def _erf(x):
    # Abramowitz & Stegun 7.1.26, |error| < 1.5e-7 (enough for GELU)
    s = np.sign(x)
    a = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * a)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
                - 0.284496736) * t + 0.254829592) * t * np.exp(-a * a)
    return s * y


def gelu(x):
    return 0.5 * x * (1.0 + _erf(x / np.sqrt(2.0)))


def layer_norm(x, w, b, eps=1e-5):
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps) * w + b


def conv3x3(x, w, b):
    """x: (C, H, W), w: (O, C, 3, 3), padding 1, stride 1 -> (O, H, W)."""
    C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)))
    cols = np.empty((C, 3, 3, H, W), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            cols[:, i, j] = xp[:, i:i + H, j:j + W]
    out = w.reshape(w.shape[0], -1) @ cols.reshape(C * 9, H * W)
    return out.reshape(-1, H, W) + b[:, None, None]


def maxpool2(x):
    C, H, W = x.shape
    H2, W2 = H // 2, W // 2
    return x[:, :H2 * 2, :W2 * 2].reshape(C, H2, 2, W2, 2).max(axis=(2, 4))


class CompactModelNP:
    HEAD_DIM = 16

    def __init__(self, path):
        z = np.load(path)
        p = {}
        for k in z.files:
            if k.endswith(".scale") or k.endswith(".act_scale"):
                continue
            v = z[k]
            if v.dtype == np.int8:                      # int8 weight: q * per-channel scale
                s = z[k + ".scale"].astype(np.float32)
                v = v.astype(np.float32) * s.reshape(-1, *[1] * (v.ndim - 1))
            p[k] = v.astype(np.float32)
        self.p = p
        self.n_layers = 1 + max(int(k.split(".")[1]) for k in p if k.startswith("layers."))
        self.has_bn = "cnn.1.weight" in p               # False after BN folding (int8 export)

    def _bn(self, x, i):
        if not self.has_bn:
            return x
        p = self.p
        w, b = p[f"cnn.{i}.weight"], p[f"cnn.{i}.bias"]
        m, v = p[f"cnn.{i}.running_mean"], p[f"cnn.{i}.running_var"]
        return ((x - m[:, None, None]) / np.sqrt(v[:, None, None] + 1e-5)) * w[:, None, None] + b[:, None, None]

    def _layer(self, x, l):
        p = self.p
        pre = f"layers.{l}."
        hd = self.HEAD_DIM
        qkv = x @ p[pre + "qkv.weight"].T + p[pre + "qkv.bias"]
        nh = qkv.shape[1] // (3 * hd)
        q, k, v = np.split(qkv, 3, axis=1)
        q = q.reshape(-1, nh, hd).transpose(1, 0, 2)
        k = k.reshape(-1, nh, hd).transpose(1, 0, 2)
        v = v.reshape(-1, nh, hd).transpose(1, 0, 2)
        s = q @ k.transpose(0, 2, 1) / np.sqrt(hd)
        s = np.exp(s - s.max(-1, keepdims=True))
        s /= s.sum(-1, keepdims=True)
        a = (s @ v).transpose(1, 0, 2).reshape(-1, nh * hd)
        sa = a @ p[pre + "out.weight"].T + p[pre + "attn_bias"]
        x = layer_norm(x + sa, p[pre + "n1.weight"], p[pre + "n1.bias"])
        ff = gelu(x @ p[pre + "l1.weight"].T + p[pre + "l1.bias"]) @ p[pre + "l2.weight"].T \
            + p[pre + "ffn_bias"]
        return layer_norm(x + ff, p[pre + "n2.weight"], p[pre + "n2.bias"])

    def forward(self, img):
        p = self.p
        x = np.asarray(img, dtype=np.float32)[None]                         # (1, F, T)
        for conv, bn in ((0, 1), (4, 5), (8, 9)):
            x = conv3x3(x, p[f"cnn.{conv}.weight"], p[f"cnn.{conv}.bias"])
            x = maxpool2(np.maximum(self._bn(x, bn), 0))
        x = x.reshape(x.shape[0], -1).T                                     # (tokens, 64)
        x = x + p["pos.pe"][0, :x.shape[0]]
        for l in range(self.n_layers):
            x = self._layer(x, l)
        x = x.mean(0)
        x = layer_norm(x, p["head.0.weight"], p["head.0.bias"])
        x = gelu(x @ p["head.1.weight"].T + p["head.1.bias"])
        return x @ p["head.3.weight"].T + p["head.3.bias"]                  # (n_classes,)
