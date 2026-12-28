from scipy.signal import butter, sosfiltfilt


def highpass(x, sr, hz, order=4):
    """Zero-phase Butterworth high-pass along axis 0."""
    return sosfiltfilt(butter(order, hz, "high", fs=sr, output="sos"), x, axis=0)
