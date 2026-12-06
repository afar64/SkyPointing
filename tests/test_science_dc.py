import numpy as np

from dsp import compute_hann_psd
from rsp1_native_integration import NativeSpectrumAverager


def test_hann_dc_rejection_keeps_an_offset_signal_in_python_and_cpp():
    n, fs = 1024, 2_000_000
    rng = np.random.default_rng(6)
    angle = 2 * np.pi * 170 * (np.arange(n) / n)
    i = np.rint(7000 + 500*np.cos(angle) + rng.normal(0, 80, n)).astype(np.int16)
    q = np.rint(-4500 + 500*np.sin(angle) + rng.normal(0, 80, n)).astype(np.int16)
    iq = (i + 1j*q).astype(np.complex64) / 32768
    raw = compute_hann_psd(iq, fs, amplitude_scale=1.)
    py = compute_hann_psd(iq, fs, amplitude_scale=1., remove_dc=True)
    # Submit an incomplete chunk, then complete the same FFT.
    native = NativeSpectrumAverager(n, 1, fs, remove_dc=True)
    try:
        assert not list(native.feed(i[:231], q[:231]))
        cpp, _ = next(native.feed(i[231:], q[231:]))
    finally:
        native.close()
    use = np.abs(np.arange(n) - n//2) > 8
    np.testing.assert_allclose(cpp[use], py[use], atol=.015)
    for spectrum in (py, cpp):
        assert raw[n//2] - spectrum[n//2] > 40
        assert abs(raw[n//2+170] - spectrum[n//2+170]) < .005
