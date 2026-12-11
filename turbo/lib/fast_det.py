"""Faster, output-preserving pieces of the mini-detector (Koume) inference path.

Everything here is a drop-in for a piece of ``eval_six_vjroda.detect_mini``:

* ``expand_fast``      == ``kaede_data.expand`` (bit-identical polygons, scores and order).
* ``expand_masks``     the same, starting from GPU-thresholded masks (``gpu_masks``).
* ``letterbox_gpu``    == ``orono_pages.letterbox`` + ``normalize`` + the cv2 valid mask, on the GPU.
* ``fuse_detector``    Conv+BN / RepViT re-parameterisation of a ``detector_from_config`` model.
* ``detect_mini_fast`` the whole ``detect_mini`` with the pieces above.

See test_fast_det.py for the equivalence tests.
"""

import ctypes

from pathlib import Path

import cv2

import numpy as np

from orono_pages import normalize

_LIB = None

_FULL = None

def _lib():
    global _LIB
    if _LIB is None:
        _LIB = ctypes.CDLL(str(Path(__file__).with_name('kaede_pse.so')))
        _LIB.pse.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    return _LIB

def _full():
    """fast_pse.so (area filter + PSE + boxes in one C pass) or False when it is not built."""
    global _FULL
    if _FULL is None:
        path = Path(__file__).with_name('fast_pse.so')
        if path.exists():
            _FULL = ctypes.CDLL(str(path))
            _FULL.pse_full.argtypes = [ctypes.c_void_p, ctypes.c_void_p] + [ctypes.c_int] * 5 + [ctypes.c_void_p]
        else:
            _FULL = False
    return _FULL

def _extent(mask0):
    """(rows, cols) of the top-left anchored box holding every non-zero pixel of mask0."""
    rows = np.flatnonzero(mask0.any(1))
    if not len(rows):
        return 0, 0
    cols = np.flatnonzero(mask0.any(0))
    return int(rows[-1]) + 1, int(cols[-1]) + 1

def _instances_numpy(maps, min_area):
    lib = _lib()
    n, labels, stats, _ = cv2.connectedComponentsWithStats(maps[-1], connectivity=4)
    small = stats[:, cv2.CC_STAT_AREA] < min_area
    small[0] = False
    if small.any():
        lut = np.arange(n, dtype=np.int32)
        lut[small] = 0
        labels = lut[labels]
    labels = np.ascontiguousarray(labels, dtype=np.int32)
    lib.pse(maps.ctypes.data, labels.ctypes.data, *maps.shape)
    from scipy.ndimage import find_objects
    return labels, [(i, sl) for i, sl in enumerate(find_objects(labels), 1) if sl is not None]

def _instances_c(lib, maps, min_area):
    n, labels = cv2.connectedComponents(maps[-1], connectivity=4, ltype=cv2.CV_32S)
    labels = np.ascontiguousarray(labels, dtype=np.int32)
    boxes = np.empty((n, 4), np.int32)
    lib.pse_full(maps.ctypes.data, labels.ctypes.data, *maps.shape, n, min_area, boxes.ctypes.data)
    return labels, [(i, (slice(int(b[0]), int(b[1])), slice(int(b[2]), int(b[3]))))
                    for i, b in enumerate(boxes) if i > 0 and b[0] >= 0]

def expand_masks(maps, prob0, score_threshold=.5, min_area=8, crop=True, backend='auto'):
    """``kaede_data.expand`` after its threshold/nesting step.

    maps:  (k, H, W) uint8 0/1 kernels, already nested (maps[k] <= maps[k-1]).
    prob0: (H, W) float32 text probability (only read inside maps[0]).
    backend: 'c' (fast_pse.so), 'numpy' (kaede_pse.so + LUT + find_objects), 'auto' (c if built).

    Differences to the original, all output-preserving:
    * small components are removed with one look-up table instead of one full-image
      ``labels == i`` scan per small component (the dominant cost on speckled pages);
    * label values are kept (no relabelling), so the instance order (find_objects order) is unchanged;
    * the 'c' backend labels without cv2 statistics (4x cheaper), counts areas, runs the same
      PSE and computes the find_objects boxes in one C pass;
    * with ``crop`` the work is restricted to ``[:rows, :cols]``, the top-left anchored box of
      all kernel pixels (letterboxed pages are content-at-top-left). Outside it every kernel
      is zero, so labelling (same raster order from the same origin), PSE growth and all
      per-instance slices are unchanged.
    """
    if crop:
        rows, cols = _extent(maps[0])
        if rows == 0:
            return []
        maps = np.ascontiguousarray(maps[:, :rows, :cols])
        prob0 = prob0[:rows, :cols]
    else:
        maps = np.ascontiguousarray(maps, dtype=np.uint8)
    lib = _full() if backend in ('auto', 'c') else False
    if backend == 'c' and not lib:
        raise FileNotFoundError('fast_pse.so is not built')
    labels, instances = _instances_c(lib, maps, min_area) if lib else _instances_numpy(maps, min_area)
    results = []
    for i, sl in instances:
        region = labels[sl] == i
        score = float(prob0[sl][region].mean())
        if score < score_threshold:
            continue
        local = region.view(np.uint8)
        contours, _ = cv2.findContours(local, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        points = max(contours, key=cv2.contourArea).reshape(-1, 2)
        if len(points) < 3:
            continue
        points = points + np.array([sl[1].start, sl[0].start])
        epsilon = .002 * cv2.arcLength(points.astype(np.float32), True)
        polygon = cv2.approxPolyDP(points.astype(np.float32), epsilon, True).reshape(-1, 2)
        if len(polygon) >= 3:
            results.append((polygon, score))
    return results

def letterbox_geometry(h, w, size):
    """Same numbers as orono_pages.letterbox (matrix, inverse, nh, nw)."""
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    matrix = np.diag([nw / w, nh / h, 1.]).astype(np.float32)
    return matrix, np.linalg.inv(matrix), nh, nw

def _normalize_lut():
    # Exactly orono_pages.normalize applied to every uint8 value: lut[c, v] is RGB channel c of a
    # BGR pixel whose (2 - c)-th channel is v.
    values = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, 2)
    return normalize(values)[:, 0, :]          # (3, 256) float32

def _valid_vectors(h, w, size, matrix):
    """Separable form of cv2.warpAffine(ones(h, w), matrix, (size, size), INTER_NEAREST).

    For a diagonal matrix cv2's fixed-point source x depends only on the destination column and
    source y only on the destination row, so the mask is the outer AND of two 1-D warps made with
    the same matrix (same inverse). test_fast_det checks this against the full warp.
    """
    m = matrix[:2]
    vx = cv2.warpAffine(np.ones((1, w), np.uint8), m, (size, 1), flags=cv2.INTER_NEAREST)[0]
    vy = cv2.warpAffine(np.ones((h, 1), np.uint8), m, (1, size), flags=cv2.INTER_NEAREST)[:, 0]
    return vy.astype(bool), vx.astype(bool)
