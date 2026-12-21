"""
The channel-independent spectrogram of rffi/data.py in pure NumPy (no SciPy), for the board.
Matches scipy.signal.stft with boxcar 256, overlap 128, two-sided, boundary='zeros',
padded=True, scaling='spectrum'. Output (103, 64) float32 for an 8192-sample packet.
"""
import numpy as np

NPERSEG, HOP = 256, 128


def stft_like_scipy(x):
    x = np.asarray(x, dtype=np.complex128).ravel()
    x = np.concatenate([np.zeros(NPERSEG // 2), x, np.zeros(NPERSEG // 2)])   # boundary='zeros'
    extra = (-(len(x) - NPERSEG) % HOP) % HOP                                  # padded=True
    if extra:
        x = np.concatenate([x, np.zeros(extra)])
    n = (len(x) - NPERSEG) // HOP + 1
    idx = np.arange(NPERSEG)[None, :] + HOP * np.arange(n)[:, None]
    return (np.fft.fft(x[idx], axis=1) / NPERSEG).T                            # scaling='spectrum'


def spectrogram(sig, band_lo=0.3, band_hi=0.7):
    spec = np.fft.fftshift(stft_like_scipy(sig), axes=0)
    dspec = spec[:, 1:] / (spec[:, :-1] + 1e-12)
    img = np.log10(np.abs(dspec) ** 2 + 1e-12)
    r0, r1 = int(band_lo * img.shape[0]), int(band_hi * img.shape[0])
    img = img[r0:r1, :]
    mn, mx = img.min(), img.max()
    if mx > mn:
        img = (img - mn) / (mx - mn)
    return img.astype(np.float32)
