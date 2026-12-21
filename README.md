# LoRa RF Fingerprinting: model compression for FPGA

Structured pruning, compaction and INT8 quantization of a small CNN2D + Transformer that
identifies LoRa transmitters from their radio frequency fingerprint (RFFI). The compressed
model is meant for the programmable logic of a Zynq-7035 (ADRV9361-Z7035 SDR), and also
runs in plain NumPy on the board's ARM cores.

This repository is the model compression part of the final year project *Hardware
Acceleration of Radio Frequency Fingerprinting Neural Networks on FPGA* (Dept. of
Electrical Engineering, SEECS, NUST, with the NUST Chip Design Centre).

## Pipeline

```
LoRa preamble (8192 I/Q samples)
  -> channel-independent spectrogram, 103 x 64            rffi/data.py, rffi/spec_np.py
  -> CNN2D + Transformer, 128,874 parameters               scripts/train.py
  -> structured pruning + fine-tuning (masked model)       scripts/prune.py
  -> compaction: zeros removed, 100,210 parameters         scripts/compact.py
  -> INT8 weights (+ optional INT8 activations)            scripts/quantize_int8.py
  -> .npz for NumPy on ARM, C header for HLS               scripts/export_numpy.py
```

## The model

| Part | Full model | Compressed |
| --- | --- | --- |
| Conv blocks (conv 3x3, BN, ReLU, max-pool 2) | 16 / 32 / 64 channels | unchanged |
| Transformer layers (post-norm, d_model 64, head size 16) | 3 layers, 4 heads each | heads 4 / 3 / 3 |
| FFN width per layer | 128 | 80 |
| Classifier (LayerNorm, Linear, GELU, Linear) | 64 hidden | 40 hidden |
| Parameters | 128,874 | 100,210 (-22.2 %) |

Pruning removes whole structures (attention heads, FFN units, classifier units), scored by
how much each one adds to the next layer's input on training data. Removing whole
structures, not single weights, is what lets the model become physically smaller, which
matters on an FPGA where every multiplier and BRAM is spent per structure.

Compaction is exact. A removed structure can still emit a constant (a head whose value
weights are zero still outputs its value bias, an FFN unit with zero input weights still
outputs GELU of its bias). That constant is folded into the next bias (`attn_bias`,
`ffn_bias`, `head.3.bias`), so the compact model gives the same logits as the masked one.
`scripts/compact.py` checks this every time it runs.

INT8 quantization is post-training: BatchNorm is folded into the convs, then every conv and
linear weight becomes int8 with one scale per output channel. `--act8` also rounds the
activations entering every conv and linear layer to int8 (one scale per tensor, calibrated
on training images), which simulates a fully integer datapath.

## Results

Shen test channels never seen in training, devices D31 to D40, 200 packets per device per
channel, 103 x 64 spectrogram:

| Scenario | float32 (`compact.pth`) | INT8 W8A8 |
| --- | --- | --- |
| F (unseen channel) | 95.5 % | 95.8 % |
| F + antenna (unseen) | 68.1 % | 65.8 % |
| F + walking (unseen) | 89.8 % | 88.5 % |
| Office with motion | 88.4 % | 89.6 % |
| Meeting room with motion | 77.3 % | 74.0 % |
| Mean | 83.8 % | 82.7 % |

INT8 with int8 activations as well as weights costs 1.1 points on average, and the weights
shrink from 391.4 KB (float32) to 109.8 KB. `masked.pth` gives the same results as
`compact.pth` (largest logit difference 2.9e-6 on real spectrograms). On the held-out
part of the training channels, the float32 model scores 94.2 %.

The NumPy version (`rffi/spec_np.py` + `rffi/model_np.py`) gives the same prediction as
PyTorch on 100 % of 2,500 test packets. On the board's ARM (Linux), the compressed model
cuts the model's time per packet from 559 ms to 441 ms (-21 %).

The "Held-out" row that the scripts print uses this repository's own train / held-out
split, so it is a true held-out score only for models trained with `scripts/train.py`.

## Quick start

```
git clone <this repository>
cd lora-rffi-compression
pip install -r requirements.txt
python -m pytest tests          # 8 checks, no dataset needed
```

Put the dataset in `data/channel_problem` (see Dataset below) and the weights
`masked.pth` and `compact.pth` in `models/`. Then:

```
# check the weights: compaction of masked.pth must equal compact.pth (saves nothing)
python scripts/compact.py --masked models/masked.pth --reference models/compact.pth --data data/channel_problem

# accuracy of any set of models
python scripts/evaluate.py models/masked.pth models/compact.pth

# INT8: weights only, or weights and activations
python scripts/quantize_int8.py --model models/compact.pth
python scripts/quantize_int8.py --model models/compact.pth --act8 --header models/weights_int8.h

# float32 export for NumPy inference on the board
python scripts/export_numpy.py --model models/compact.pth
```

Full pipeline from scratch:

```
python scripts/train.py   --out models/float.pth
python scripts/prune.py   --model models/float.pth --out models/my_masked.pth
python scripts/compact.py --masked models/my_masked.pth --out models/my_compact.pth
python scripts/quantize_int8.py --model models/my_compact.pth --act8
```

Other targets: `--heads 4,2,2 --ffn 64 --hidden 32` and so on. Every script has `--help`.
A GPU is used when available; on a CPU, training takes a while but works.

## Dataset

The LoRa_RFFI dataset of Shen et al. (IEEE DataPort) is not included because of its size.
Download `LoRa_RFFI.zip`, unzip it, and copy the folder `Dataset/Test/channel_problem` to
`data/channel_problem`, so that it holds `B.h5`, `B_antenna.h5`, `B_walk.h5`, `F.h5`,
`F_antenna.h5`, `F_walk.h5`, `moving_office.h5` and `moving_meeting_room.h5`. Any other
location works too: pass `--data <folder>` to the scripts.

Devices D31 to D40 are used. B, B_antenna and B_walk are the training channels; the other
five are only used for testing.

## Model files

| File | What it is | Parameters |
| --- | --- | --- |
| `models/masked.pth` | Pruned model, full shape, removed structures set to zero | 128,874 (28,664 zero) |
| `models/compact.pth` | The same model with the zeros cut out | 100,210 |
| `models/compact_int8.npz` | INT8 weights with per-channel scales, BatchNorm folded (`quantize_int8.py`) | 100,210 |
| `models/compact_np.npz` | float32 NumPy arrays for `rffi/model_np.py` (`export_numpy.py`) | 100,210 |
| `models/weights_int8.h` | INT8 weights as C arrays for HLS (`quantize_int8.py --header`) | |

Every `.pth` file loads with `rffi.model.load_model(path)`, which picks the right class.

## Inference without PyTorch

```python
from rffi.spec_np import spectrogram          # NumPy only, no SciPy
from rffi.model_np import CompactModelNP

model = CompactModelNP("models/compact_int8.npz")   # or compact_np.npz
device = int(model.forward(spectrogram(iq_8192_samples)).argmax())
```

## Repository layout

```
rffi/
  model.py        CNN2DTransformer, CompactCNN2DTransformer, load_model
  data.py         dataset loading and the channel-independent spectrogram
  compress.py     importance scores, masks, exact compaction
  quant.py        BN folding, INT8 weights / activations, .npz and C header export
  model_np.py     compact model in NumPy (float32 or int8 .npz)
  spec_np.py      spectrogram in NumPy, equal to the SciPy version
  train_utils.py  training loop, accuracy tables
scripts/          train, prune, compact, quantize_int8, evaluate, export_numpy
tests/            unit checks (no dataset needed)
models/           weights and exports
data/             dataset location (not in the repository)
```

## Credits

- Model architecture: the CNN2D + Transformer of Hanene Rouabeh's
  [Lora_rffi_robuste_pytorch](https://github.com/HaneneRBH/Lora_rffi_robuste_pytorch)
  repository (MIT licence). The layer names in `rffi/model.py` are kept compatible, so
  checkpoints of that model load directly.
- Dataset and spectrogram: G. Shen, J. Zhang, A. Marshall, J. Cavallaro, "Towards Scalable
  and Channel-Robust Radio Frequency Fingerprint Identification for LoRa," IEEE Transactions
  on Information Forensics and Security, vol. 17, pp. 774-787, 2022. Dataset:
  LoRa_RFFI_dataset, IEEE DataPort.