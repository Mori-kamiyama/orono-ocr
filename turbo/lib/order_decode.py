"""BOS/line -> line/EOS pointer contract and native next-edge max-regret.

This is NOT Hakucho's pairwise-precedence minimax decoder. Scores here mean
immediate successor, never generic precedence. No implicit native build/fallback.
"""

import ctypes

from pathlib import Path

import sys

import numpy as np

def _matrix(values):
    # C-contiguous does not imply aligned (e.g. an ndarray at byte offset 1).
    # Rust's from_raw_parts requires alignment even on CPUs tolerating it.
    values = np.require(values, dtype=np.float64, requirements=['C', 'A'])
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not len(values):
        raise ValueError("expected (N+1, N+1) matrix, including BOS/EOS")
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError("scores must be finite or -inf")
    return values

def edge_scores(next_logits, prev_logits=None):
    """next rows=[lines,BOS], cols=[lines,EOS]; prev is the transpose layout.

    Each pointer normalizes over its candidates independently. Return
    log P(next=j|i) + log P(prev=i|j), masking self edges and early BOS->EOS.
    """
    forward = _matrix(next_logits).copy()
    n = len(forward) - 1
    if n:
        np.fill_diagonal(forward, -np.inf)

    def log_softmax(x):
        maximum = x.max(axis=1, keepdims=True)
        if not np.isfinite(maximum).all():
            raise ValueError("pointer row has no valid candidate")
        with np.errstate(over='raise', invalid='raise', under='ignore'):
            try:
                x = x - maximum
                return x - np.log(np.exp(x).sum(axis=1, keepdims=True))
            except FloatingPointError as error:
                raise ValueError('pointer logits exceed float64 range') from error

    result = log_softmax(forward)
    if prev_logits is not None:
        backward = _matrix(prev_logits).copy()
        if backward.shape != forward.shape:
            raise ValueError("next/prev shapes differ")
        if n:
            np.fill_diagonal(backward, -np.inf)
        with np.errstate(over='raise', invalid='raise'):
            try:
                result += log_softmax(backward).T
            except FloatingPointError as error:
                raise ValueError('combined pointer scores exceed float64 range') from error
    return result

class RustMaxRegret:
    def __init__(self, library=None):
        suffix = "dylib" if sys.platform == "darwin" else "so"
        library = library or (Path(__file__).resolve().parents[2] /
                              f"native/order_decode/target/release/liborder_decode.{suffix}")
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        index = np.ctypeslib.ndpointer(dtype=np.uintp, flags=('C_CONTIGUOUS', 'ALIGNED'))
        score = np.ctypeslib.ndpointer(dtype=np.float64, flags=('C_CONTIGUOUS', 'ALIGNED'))
        self.fn = self.library.order_decode
        self.fn.argtypes = [ctypes.c_size_t, score, index, index, index, score]
        self.fn.restype = ctypes.c_int

    def decode(self, scores):
        scores = _matrix(scores)
        n = len(scores) - 1
        order = np.empty(n, dtype=np.uintp)
        sources = np.empty(n + 1, dtype=np.uintp)
        targets = np.empty(n + 1, dtype=np.uintp)
        regrets = np.empty(n + 1, dtype=np.float64)
        status = self.fn(n, scores, order, sources, targets, regrets)
        if status:
            raise ValueError(f"Rust decoder failed (status={status}); no fallback applied")
        return order.astype(np.int64), dict(sources=sources, targets=targets, regrets=regrets,
                                           forced=np.isposinf(regrets))

    def order(self, box_ids, next_logits, prev_logits=None):
        """Preserve caller box IDs; the matrix order must match box_ids."""
        if len(set(box_ids)) != len(box_ids):
            raise ValueError("box IDs must be unique")
        scores = edge_scores(next_logits, prev_logits)
        if len(scores) != len(box_ids) + 1:
            raise ValueError("box IDs and pointer matrix disagree")
        indices, trace = self.decode(scores)
        return [box_ids[i] for i in indices], trace
