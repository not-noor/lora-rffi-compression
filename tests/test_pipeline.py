"""
Checks that need no dataset. Run:  python -m pytest tests   (or  python tests/test_pipeline.py)
"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rffi.compress import apply_masks, build_masks, compact, importance_scores  # noqa: E402
from rffi.data import spectrogram  # noqa: E402
from rffi.model import CNN2DTransformer, CompactCNN2DTransformer, count_parameters  # noqa: E402
from rffi.model_np import CompactModelNP  # noqa: E402
from rffi.quant import add_activation_quant, export_npz, fold_batchnorm, quantize_weights  # noqa: E402
from rffi.spec_np import spectrogram as spectrogram_np  # noqa: E402

RNG = np.random.default_rng(0)
X = RNG.random((32, 103, 64), dtype=np.float32)


def _trained_like_model():
    """Random model with non-trivial BatchNorm statistics and no exact zeros."""
    torch.manual_seed(0)
    m = CNN2DTransformer().eval()
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.02 * torch.randn_like(p))
        for mod in m.modules():
            if isinstance(mod, torch.nn.BatchNorm2d):
                mod.running_mean.uniform_(-0.2, 0.2)
                mod.running_var.uniform_(0.5, 2.0)
    return m


def _pruned():
    m = _trained_like_model()
    apply_masks(m, build_masks(m, importance_scores(m, X), [4, 3, 3], [80] * 3, 40))
    return m


def _x(n=8):
    return torch.as_tensor(X[:n]).unsqueeze(1)


def test_parameter_counts():
    assert count_parameters(CNN2DTransformer())[0] == 128_874
    assert count_parameters(CompactCNN2DTransformer())[0] == 100_210
    m = _pruned()
    total, zeros = count_parameters(m)
    assert total - zeros == 100_210              # 28,664 removed


def test_compaction_is_exact():
    m = _pruned()
    c = compact(m)
    assert CompactCNN2DTransformer.structure_from_state_dict(c.state_dict()) == \
        dict(heads=[4, 3, 3], ffn=[80, 80, 80], hidden=40, n_classes=10)
    with torch.no_grad():
        assert (m(_x()) - c(_x())).abs().max() < 1e-5


def test_compaction_folds_constant_outputs():
    """Only the value weights of a head (not its bias) are zero: the head still outputs a
    constant, which must end up in attn_bias."""
    m = _trained_like_model()
    with torch.no_grad():
        m.layers[0].qkv.weight[2 * 64:2 * 64 + 16] = 0     # V rows of head 0, layer 0
        m.layers[1].l1.weight[7] = 0                      # FFN unit 7, layer 1 (bias kept)
        m.head[1].weight[3] = 0                           # classifier unit 3 (bias kept)
    c = compact(m)
    s = CompactCNN2DTransformer.structure_from_state_dict(c.state_dict())
    assert s["heads"] == [3, 4, 4] and s["ffn"] == [128, 127, 128] and s["hidden"] == 63
    with torch.no_grad():
        assert (m(_x()) - c(_x())).abs().max() < 1e-5


def test_numpy_matches_pytorch(tmp_path="/tmp"):
    c = compact(_pruned())
    path = os.path.join(tmp_path, "rffi_test_np.npz")
    np.savez(path, **{k: v.numpy() for k, v in c.state_dict().items()})
    npm = CompactModelNP(path)
    with torch.no_grad():
        ref = c(_x()).numpy()
    assert max(np.abs(npm.forward(X[i]) - ref[i]).max() for i in range(8)) < 1e-4


def test_batchnorm_folding_is_exact():
    c = compact(_pruned())
    with torch.no_grad():
        assert (fold_batchnorm(c)(_x()) - c(_x())).abs().max() < 1e-5


def test_int8_export_and_error(tmp_path="/tmp"):
    c = compact(_pruned())
    q, table = quantize_weights(c)
    for qw, _ in table.values():
        assert qw.dtype == torch.int8 and int(qw.abs().max()) <= 127
    with torch.no_grad():
        ref, out = c(_x()), q(_x())
    assert (out - ref).abs().max() < 0.05 * ref.abs().max()       # small relative error
    path = os.path.join(tmp_path, "rffi_test_int8.npz")
    export_npz(path, q, table)
    npm = CompactModelNP(path)
    assert not npm.has_bn
    assert max(np.abs(npm.forward(X[i]) - out[i].numpy()).max() for i in range(8)) < 1e-4
    add_activation_quant(q, X)                                    # W8A8 runs
    with torch.no_grad():
        assert torch.isfinite(q(_x())).all()


def test_numpy_spectrogram_matches_scipy():
    t = np.arange(8192)
    sig = np.exp(1j * 0.001 * t ** 1.5) + 0.05 * (RNG.standard_normal(8192) + 1j * RNG.standard_normal(8192))
    a, b = spectrogram(sig), spectrogram_np(sig)
    assert a.shape == (103, 64) and np.abs(a - b).max() < 1e-5


def test_loads_original_repo_layout(tmp_path="/tmp"):
    """A model built from PyTorch's own nn.TransformerEncoder, saved with the original key
    names (as masked.pth is), must load and give the same logits."""
    import torch.nn as nn
    from rffi.model import load_model

    class Original(nn.Module):
        def __init__(self):
            super().__init__()
            self.cnn = CNN2DTransformer().cnn
            self.pos = CNN2DTransformer().pos
            layer = nn.TransformerEncoderLayer(64, 4, 128, dropout=0.1, activation="gelu",
                                               batch_first=True)
            self.transformer = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
            self.head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 64), nn.GELU(),
                                      nn.Dropout(0.1), nn.Linear(64, 10))

        def forward(self, x):
            x = self.cnn(x).flatten(2).transpose(1, 2)
            x = self.transformer(self.pos(x))
            return self.head(x.mean(1))

    torch.manual_seed(1)
    orig = Original().eval()
    with torch.no_grad():
        for p in orig.parameters():
            p.add_(0.05 * torch.randn_like(p))
    path = os.path.join(tmp_path, "rffi_orig_layout.pth")
    torch.save(orig.state_dict(), path)
    mine = load_model(path)
    with torch.no_grad():
        assert (orig(_x()) - mine(_x())).abs().max() < 1e-5

    # compact checkpoint with the extra out.bias / l2.bias the original compact.pth carries
    c = compact(_pruned())
    sd = dict(c.state_dict())
    for l in range(3):
        sd[f"layers.{l}.out.bias"] = torch.randn(64)
        sd[f"layers.{l}.l2.bias"] = torch.randn(64)
    path = os.path.join(tmp_path, "rffi_orig_compact.pth")
    torch.save(sd, path)
    with torch.no_grad():
        assert (load_model(path)(_x()) - c(_x())).abs().max() < 1e-5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
