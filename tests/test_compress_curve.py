import unittest

import numpy as np

from integration import compress_curve_for_display


def _reference(x, y, target, reducer):
    """The original per-segment loop, kept as the behavioural reference."""
    edges = np.linspace(0, x.size, target + 1, dtype=np.int64)
    out = np.empty(target, dtype=y.dtype)
    for index, (start, end) in enumerate(zip(edges[:-1], edges[1:])):
        segment = y[start:end]
        finite = segment[np.isfinite(segment)]
        if finite.size == 0:
            out[index] = np.nan
        elif reducer == "mean":
            out[index] = np.mean(finite)
        elif reducer == "absmax":
            out[index] = finite[int(np.argmax(np.abs(finite)))]
        else:
            out[index] = np.max(finite)
    return out


class CompressCurveTests(unittest.TestCase):
    def test_matches_reference_loop_with_gaps_and_ties(self) -> None:
        rng = np.random.default_rng(5)
        for size, target in ((65536, 4096), (10007, 333), (50, 7)):
            x = np.linspace(1419.0, 1421.0, size)
            for dtype in (np.float32, np.float64):
                y = rng.normal(-70, 4, size).astype(dtype)
                y[rng.integers(0, size, size // 20)] = np.nan
                y[rng.integers(0, size, 5)] = np.inf
                y[: size // target * 2] = np.nan  # fully invalid segments
                y[size // 2] = 3.0
                y[size // 2 + 1] = -3.0  # equal magnitudes: first one wins
                for reducer in ("max", "mean", "absmax"):
                    _, got = compress_curve_for_display(x, y, target, reducer=reducer)
                    want = _reference(x, y, target, reducer)
                    self.assertEqual(got.dtype, y.dtype)
                    np.testing.assert_allclose(got, want, rtol=1e-6, equal_nan=True,
                                               err_msg=f"{reducer} {dtype} {size}")

    def test_short_curve_is_returned_unchanged(self) -> None:
        x = np.arange(5.0)
        y = np.arange(5.0)
        out_x, out_y = compress_curve_for_display(x, y, 10)
        self.assertIs(out_x, x)
        self.assertIs(out_y, y)


if __name__ == "__main__":
    unittest.main()
