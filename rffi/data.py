"""
Data: Shen et al. LoRa_RFFI dataset (IEEE DataPort) and the channel-independent spectrogram.

Each .h5 file holds `data` (packets x 2N: I samples, then Q samples) and `label`
(1-based device numbers). The model uses devices D31..D40 of the channel_problem set:
trained on B, B_antenna, B_walk and tested on five channels it never saw.
"""
import os

import h5py
import numpy as np
from scipy import signal as sp_signal

DEVICE_IDS = list(range(30, 40))            # 0-based ids of D31..D40
DEVICE_NAMES = [f"D{d + 1}" for d in DEVICE_IDS]
TRAIN_CHANNELS = ["B.h5", "B_antenna.h5", "B_walk.h5"]
N_PER_TRAIN = 150                           # packets per device per training channel
SEED = 42
TEST_CHANNELS = [
    ("F (unseen channel)",       "F.h5"),
    ("F + antenna (unseen)",     "F_antenna.h5"),
    ("F + walking (unseen)",     "F_walk.h5"),
    ("Office with motion",       "moving_office.h5"),
    ("Meeting room with motion", "moving_meeting_room.h5"),
]


def load_subset(path, device_ids=DEVICE_IDS, n_per_device=150, seed=0):
    """Pick n random packets per device. Returns (complex64 I/Q (N, samples), labels 0..K-1)."""
    rng = np.random.default_rng(seed)
    with h5py.File(path, "r") as f:
        labels = np.asarray(f["label"][:]).ravel().astype(int) - 1
        idx, y = [], []
        for cls, dev in enumerate(device_ids):
            where = np.flatnonzero(labels == dev)
            if len(where) == 0:
                raise ValueError(f"{os.path.basename(path)}: no packets for device D{dev + 1}")
            take = rng.choice(where, size=min(n_per_device, len(where)), replace=False)
            idx.append(take)
            y.append(np.full(len(take), cls))
        idx, y = np.concatenate(idx), np.concatenate(y)
        order = np.argsort(idx)                         # h5py wants increasing indices
        raw = f["data"][idx[order]]
    half = raw.shape[1] // 2
    sig = np.empty((len(idx), half), dtype=np.complex64)
    sig[order] = raw[:, :half] + 1j * raw[:, half:]
    return sig, y


def spectrogram(sig, nperseg=256, noverlap=128, band_lo=0.3, band_hi=0.7):
    """Channel-independent spectrogram of one packet: STFT, ratio of neighbouring frames
    (cancels the channel), log power, middle 40 % of the band, min-max to 0..1.
    8192 samples give a 103 x 64 image."""
    _, _, spec = sp_signal.stft(sig, nperseg=nperseg, noverlap=noverlap,
                                window="boxcar", return_onesided=False)
    spec = np.fft.fftshift(spec, axes=0)
    dspec = spec[:, 1:] / (spec[:, :-1] + 1e-12)
    img = np.log10(np.abs(dspec) ** 2 + 1e-12)
    r0, r1 = int(band_lo * img.shape[0]), int(band_hi * img.shape[0])
    img = img[r0:r1]
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = (img - mn) / (mx - mn)
    return img.astype(np.float32)


def spectrograms(sigs):
    return np.stack([spectrogram(s) for s in sigs])


def training_set(data_dir, channels=TRAIN_CHANNELS, n_per_device=N_PER_TRAIN):
    """Images and labels from the training channels (seeded, so every script sees the same packets)."""
    X, Y = [], []
    for i, f in enumerate(channels):
        s, y = load_subset(os.path.join(data_dir, f), DEVICE_IDS, n_per_device, seed=1 + i)
        X.append(spectrograms(s))
        Y.append(y)
    return np.concatenate(X), np.concatenate(Y)


def train_heldout_split(y, seed=SEED):
    from sklearn.model_selection import train_test_split
    return train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)


def test_sets(data_dir, n_per_device=200):
    """[(name, images, labels)] for the five unseen channels."""
    out = []
    for name, f in TEST_CHANNELS:
        s, y = load_subset(os.path.join(data_dir, f), DEVICE_IDS, n_per_device, seed=99)
        out.append((name, spectrograms(s), y))
    return out
