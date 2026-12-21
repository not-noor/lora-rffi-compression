"""
INT8 post-training quantization for the (compact) CNN2D + Transformer.

  1. Fold each BatchNorm into the conv before it (inference only), so the FPGA has no BN.
  2. Weights of every Conv2d / Linear -> int8, symmetric, one scale per output channel:
         scale = max|w| / 127,   q = round(w / scale) in [-127, 127]
     Biases, LayerNorm parameters and the positional table stay float32 (they are tiny).
  3. Optional (--act8): activations entering every Conv2d / Linear are also rounded to
     int8 with one scale per tensor, set from the largest value seen on calibration data.
     This simulates a fully integer datapath (W8A8); without it the result is W8A32.

The quantized model is a normal PyTorch model whose weights hold the dequantized values
(q * scale), so the accuracy it gives is the accuracy of the int8 weights.
"""
import copy

import numpy as np
import torch
import torch.nn as nn

QMAX = 127


@torch.no_grad()
def fold_batchnorm(model):
    """Return a copy with each BatchNorm2d folded into the preceding Conv2d (and replaced by Identity)."""
    m = copy.deepcopy(model).cpu().eval()
    seq = m.cnn
    for i in range(len(seq) - 1):
        conv, bn = seq[i], seq[i + 1]
        if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
            g = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            conv.weight.mul_(g[:, None, None, None])
            b = conv.bias if conv.bias is not None else torch.zeros_like(bn.bias)
            conv.bias = nn.Parameter((b - bn.running_mean) * g + bn.bias)
            seq[i + 1] = nn.Identity()
    return m


def quantize_tensor(w):
    """Per-output-channel symmetric int8. Returns (int8 tensor, float32 scales)."""
    flat = w.reshape(w.shape[0], -1)
    scale = flat.abs().max(dim=1).values / QMAX
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    q = torch.round(flat / scale[:, None]).clamp(-QMAX, QMAX).to(torch.int8)
    return q.reshape(w.shape), scale.float()


def _weight_layers(model):
    return [(n, mod) for n, mod in model.named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]


@torch.no_grad()
def quantize_weights(model):
    """Fold BN, then int8 weights. Returns (fake-quant model, {name: (int8, scale)})."""
    m = fold_batchnorm(model)
    table = {}
    for name, mod in _weight_layers(m):
        q, s = quantize_tensor(mod.weight)
        table[name + ".weight"] = (q, s)
        mod.weight.copy_(q.float() * s.reshape(-1, *[1] * (q.dim() - 1)))
    return m.eval(), table


class _ActQuant:
    """Forward pre-hook: record max |x| while calibrating, then fake-quantize x to int8."""

    def __init__(self):
        self.amax = 0.0
        self.calibrating = True

    def __call__(self, module, inputs):
        x = inputs[0]
        if self.calibrating:
            self.amax = max(self.amax, float(x.detach().abs().max()))
            return None
        s = self.amax / QMAX if self.amax > 0 else 1.0
        return (torch.round(x / s).clamp(-QMAX, QMAX) * s,)


@torch.no_grad()
def add_activation_quant(model, calib_images, batch=64):
    """Attach int8 activation fake-quant to every Conv2d / Linear input, calibrated on
    calib_images (N, F, T). Returns {layer name: activation scale}."""
    model.eval()
    hooks = {}
    for name, mod in _weight_layers(model):
        hk = _ActQuant()
        mod.register_forward_pre_hook(hk)
        hooks[name] = hk
    X = torch.as_tensor(calib_images, dtype=torch.float32).unsqueeze(1)
    for s in range(0, len(X), batch):
        model(X[s:s + batch])
    for hk in hooks.values():
        hk.calibrating = False
    return {n: hk.amax / QMAX for n, hk in hooks.items()}


def export_npz(path, qmodel, table, act_scales=None, max_tokens=128):
    """Weights as int8 + per-channel scale; everything else float32. Read by rffi/model_np.py.
    The positional table is cut to max_tokens rows (a 103 x 64 image uses 96)."""
    out = {}
    for k, v in qmodel.state_dict().items():
        if k == "pos.pe":
            v = v[:, :max_tokens]
        if k.endswith(".weight") and k in table:
            q, s = table[k]
            out[k] = q.numpy().astype(np.int8)
            out[k + ".scale"] = s.numpy().astype(np.float32)
        elif v.dtype.is_floating_point:
            out[k] = v.numpy().astype(np.float32)
    if act_scales:
        for n, s in act_scales.items():
            out[n + ".act_scale"] = np.float32(s)
    np.savez(path, **out)
    return out


def export_c_header(path, table, guard="RFFI_WEIGHTS_INT8_H"):
    """int8 weights and their scales as C arrays, for an HLS testbench or ROM init."""
    lines = [f"#ifndef {guard}", f"#define {guard}", "#include <stdint.h>", ""]
    for name, (q, s) in table.items():
        c = name.replace(".", "_")
        qv = q.numpy().ravel()
        lines.append(f"/* {name}: shape {tuple(q.shape)} */")
        lines.append(f"static const int8_t {c}[{qv.size}] = {{")
        for i in range(0, qv.size, 24):
            lines.append("  " + ", ".join(str(int(v)) for v in qv[i:i + 24]) + ",")
        lines.append("};")
        sv = s.numpy()
        lines.append(f"static const float {c}_scale[{sv.size}] = {{")
        for i in range(0, sv.size, 8):
            lines.append("  " + ", ".join(f"{float(v):.9e}f" for v in sv[i:i + 8]) + ",")
        lines.append("};")
        lines.append("")
    lines.append(f"#endif /* {guard} */")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
