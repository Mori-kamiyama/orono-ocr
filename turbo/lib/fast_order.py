"""Output-preserving speed-ups for the PointerOrder / KoruriNet (OrderReader) order stage.

* ``corridor_counts``  exact C replacement for order_features._corridor_intervening_counts, the O(N^3)
                       numpy part of chiral_quad_features (≈85% of CPU feature time at N≥100).
* ``install()``        patches order_features to use it (chiral_quad_features looks it up at call time).
* ``predict_modes``    OrderReader.predict for several ``filter_noise_threshold`` values from ONE
                       model forward (the forward does not depend on the threshold).
* ``cache_visual_maps`` memoises UmeVisualSampler.embed_maps per ume_ctx (two conv necks over the
                       263-channel stride-4 map), reused while the same ume_ctx is passed again.

See test_fast_order.py; all outputs are identical to the originals.
"""

import ctypes

from pathlib import Path

import numpy as np

import order_features

_LIB = None

_ORIGINAL = order_features._corridor_intervening_counts

def _lib():
    global _LIB
    if _LIB is None:
        path = Path(__file__).with_name('fast_order_native.so')
        if not path.exists():
            raise FileNotFoundError(
                f'{path} missing: c++ -O3 -ffp-contract=off -shared -fPIC turbo/native/fast_order_native.cpp -o {path}')
        _LIB = ctypes.CDLL(str(path))
        _LIB.corridor_counts.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_double,
                                         ctypes.c_void_p]
    return _LIB

def corridor_counts(centers, thicknesses, median_thick):
    """Same (n, n) float32 array as order_features._corridor_intervening_counts."""
    c = np.ascontiguousarray(centers, dtype=np.float64)
    t = np.ascontiguousarray(thicknesses, dtype=np.float64)
    n = len(c)
    out = np.zeros((n, n), dtype=np.float32)
    if n <= 2:
        return out
    _lib().corridor_counts(c.ctypes.data, t.ctypes.data, n, float(median_thick), out.ctypes.data)
    return out

def install():
    """Route order_features's corridor counts to the C version. Returns an ``uninstall`` callable."""
    _lib()
    order_features._corridor_intervening_counts = corridor_counts

    def uninstall():
        order_features._corridor_intervening_counts = _ORIGINAL
    return uninstall
