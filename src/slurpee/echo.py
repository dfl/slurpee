"""Discrete echo (slapback / delay) detection via real cepstrum, removal via inverse comb."""

import numpy as np


def real_cepstrum(x):
    n = 1 << int(np.ceil(np.log2(len(x))))
    spec = np.abs(np.fft.rfft(x, n=n))
    return np.fft.irfft(np.log(spec + 1e-12), n=n)


def detect_echo(x, sr, min_delay=0.02, max_delay=1.0, threshold=10.0, min_gain=0.1):
    """Return (delay_samples, gain) of the strongest discrete echo, or None.

    An echo x = s + a*s[n-d] adds a peak of height a/2 at quefrency d in the real cepstrum.
    """
    c = real_cepstrum(np.asarray(x, dtype=np.float64))
    lo, hi = int(min_delay * sr), min(int(max_delay * sr), len(x) // 2)
    region = c[lo:hi]
    k = int(np.argmax(region))
    floor = np.median(np.abs(region - np.median(region))) * 1.4826
    gain = float(2.0 * region[k])
    at_edge = k < 2 or k > len(region) - 3
    if at_edge or gain < min_gain or region[k] < threshold * floor:
        return None
    return lo + k, gain


def remove_echo(x, delay, gain):
    """Invert x = s + gain*s[n-delay] with y[n] = x[n] - gain*y[n-delay], in O(N) blocks."""
    x = np.asarray(x, dtype=np.float64)
    y = np.empty_like(x)
    y[:delay] = x[:delay]
    for start in range(delay, len(x), delay):
        end = min(start + delay, len(x))
        y[start:end] = x[start:end] - gain * y[start - delay : end - delay]
    return y
