"""Model input, computed exactly like audiocheck's spectrogram (src/analyze.ts).

FFT 8192, periodic Hann, float64, power re^2+im^2, 0 dB = full-scale sine ((n/4)^2), +1e-20,
max over channels. Differences from audiocheck's display image, on purpose: fixed hop 4096,
32 frames per patch, and 4096 bins mean-pooled by 8 into 512 rows (max-pooling hides codec holes).
Value = (dB + 130) / 110 * 255, rounded half up and clamped to uint8, like SPEC_DB.
"""
import numpy as np

N = 8192
HOP = 4096
FRAMES = 32
POOL = 8
ROWS = N // 2 // POOL  # 512
CHUNK = N + (FRAMES - 1) * HOP  # 135168 samples per patch
STRIDE = FRAMES * HOP  # patches tile the track: patch c starts at c * STRIDE
RATES = (44100, 48000)
DB_LO, DB_HI = -130.0, -20.0
FULL = (N / 4) ** 2
BAND_HZ = 50
WINDOW = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N) / N)


def n_chunks(length):
    return 0 if length < CHUNK else (length - CHUNK) // STRIDE + 1


def pick(ids, k):
    """Up to k evenly spaced entries of ids (same rule as the JS module)."""
    ids = list(ids)
    if len(ids) <= k:
        return ids
    if k == 1:
        return [ids[len(ids) // 2]]
    # floor(x + 0.5) = JS Math.round; Python's round() would round halves to even
    return [ids[i] for i in sorted({int(np.floor(i * (len(ids) - 1) / (k - 1) + 0.5)) for i in range(k)})]


def pick_chunks(length, k):
    return pick(range(n_chunks(length)), k)


SILENT_DB = -60.0


def loud_chunks(channels, k):
    """Inference rule: skip chunks under -60 dBFS (training never saw silence or fades), then pick k evenly."""
    ids = []
    for c in range(n_chunks(len(channels[0]))):
        s = c * STRIDE
        ms = np.mean([np.mean(np.asarray(x[s:s + CHUNK], np.float64) ** 2) for x in channels])
        if 10 * np.log10(ms + 1e-24) > SILENT_DB:
            ids.append(c)
    return pick(ids, k)


def chunk_power(channels, c):
    """Per-channel power [C, 32, 4096] for chunk c. channels: float32 arrays (as Web Audio gives)."""
    s = c * STRIDE
    out = []
    for x in channels:
        seg = np.asarray(x[s:s + CHUNK], dtype=np.float64)
        fr = np.lib.stride_tricks.sliding_window_view(seg, N)[::HOP][:FRAMES]
        spec = np.fft.rfft(fr * WINDOW, axis=1)[:, : N // 2]
        out.append(spec.real ** 2 + spec.imag ** 2)
    return np.stack(out)


def to_u8(power):
    db = 10 * np.log10(power / FULL + 1e-20)
    return np.clip(np.floor((db - DB_LO) / (DB_HI - DB_LO) * 255 + 0.5), 0, 255).astype(np.uint8)


def patch_from_power(p):
    """[C, 32, 4096] power -> uint8 [512, 32], row 0 = lowest frequency."""
    m = p.max(axis=0)  # max over channels, per frame and bin
    pooled = m.reshape(FRAMES, ROWS, POOL).mean(axis=2)
    return to_u8(pooled.T)


def patches(channels, chunk_ids):
    """uint8 [len(chunk_ids), 512, 32] plus the mean power per bin [len, 4096] (for bands)."""
    ps, means = [], []
    for c in chunk_ids:
        p = chunk_power(channels, c)
        ps.append(patch_from_power(p))
        means.append(p.mean(axis=(0, 1)))
    return np.stack(ps), np.stack(means)


def bands(mean_power, sr):
    """audiocheck's 50 Hz bands (dB) from mean power per bin."""
    bin_hz = sr / N
    out = np.empty(int(sr / 2 // BAND_HZ), dtype=np.float32)
    for b in range(len(out)):
        k0 = int(np.ceil(b * BAND_HZ / bin_hz))
        k1 = max(k0 + 1, int(np.ceil((b + 1) * BAND_HZ / bin_hz)))
        out[b] = 10 * np.log10(mean_power[k0:min(k1, N // 2)].sum() / (k1 - k0) / FULL + 1e-20)
    return out


def _median(a, lo, hi):
    s = np.sort(a[max(0, lo):hi])
    return s[len(s) >> 1] if len(s) else -np.inf


def find_cutoff(b):
    """Port of audiocheck findCutoff (after fakeflac, MIT). Returns cutoff Hz or None."""
    after, gap, before, khz = 300 // BAND_HZ, 600 // BAND_HZ, 500 // BAND_HZ, 1000 // BAND_HZ
    span = khz // 2
    i = len(b) - after
    while i >= 5000 // BAND_HZ and i >= gap + before:
        above = _median(b, i, i + after)
        below = _median(b, i - gap - before, i - gap)
        if below - above >= 20 and _median(b, i, len(b)) <= below - 15:
            tilt = 0 if i < 9 * khz else (_median(b, i - 6 * khz, i - 5 * khz) - _median(b, i - 9 * khz, i - 8 * khz)) / (3 * khz)
            top = i - gap
            while top > 2 * span and _median(b, top - 2 * span, top - span) - _median(b, top - span, top) > 1 - tilt * span:
                top -= 1
            plateau = _median(b, top - 2 * span, top - span)
            j = top - span
            while j < i and b[j] >= plateau + tilt * (j - (top - 1.5 * span)) - 6:
                j += 1
            return j * BAND_HZ
        i -= 1
    return None


def baseline_lossy(cutoff_hz, sr, limit=21000):
    """audiocheck judge() for a lossless container: cutoff under 21 kHz ('Possibly lossy') or 19.5 kHz ('Suspicious')."""
    return cutoff_hz is not None and cutoff_hz < limit * min(sr / 2, 22050) / 22050


if __name__ == "__main__":  # self-check
    rng = np.random.default_rng(0)
    sr = 44100
    x = (rng.standard_normal(CHUNK * 3) * 0.1).astype(np.float32)
    f = np.fft.rfft(x)
    f[int(16000 / sr * len(x)):] = 0
    lp = np.fft.irfft(f, len(x)).astype(np.float32)
    for sig, want in ((x, None), (lp, 16000)):
        ids = pick_chunks(len(sig), 8)
        p, m = patches([sig, sig], ids)
        assert p.shape == (3, ROWS, FRAMES) and p.dtype == np.uint8, p.shape
        cut = find_cutoff(bands(m.mean(0), sr))
        assert (cut is None) if want is None else abs(cut - want) < 300, cut
    # full-scale sine -> 0 dB -> (130/110)*255 clipped to 255 at its bin
    t = np.arange(CHUNK) / sr
    sine = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    p, _ = patches([sine], [0])
    assert p.max() == 255
    assert pick_chunks(CHUNK + 10 * STRIDE, 8) == [0, 1, 3, 4, 6, 7, 9, 10], pick_chunks(CHUNK + 10 * STRIDE, 8)
    quiet = np.concatenate([np.zeros(2 * STRIDE, np.float32), x[: CHUNK + 2 * STRIDE]])
    assert loud_chunks([quiet], 8) == [1, 2, 3, 4], loud_chunks([quiet], 8)  # chunk 1 is partly loud
    print("features ok")
