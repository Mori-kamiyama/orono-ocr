"""CPU work of Orono turbo beyond gpu_pipeline_workers (spawn-pool safe, no CUDA).

``order_ndl``: the orono-ocr runtime's NDL block XY-cut adapter on detector lines (integer boxes =
floor/ceil of each quad clipped to the page, the pinned NDLOCR-Lite solver).
``decoder``: the reading-order max-regret decoder, native (turbo/native/order_decode, Rust) when it is
built, otherwise the exact pure-Python port of the same algorithm.
"""

import logging

from pathlib import Path

import numpy as np

from gpu_pipeline_workers import _timed

_LOGGER = logging.getLogger('orono_turbo.ndl')

_STATE = {}

def ndl_order(lines, width, height):
    """Line ids in NDL block XY-cut order (ids sort like detection order)."""
    from orono_ndl_block_xy_cut import solve
    if not lines:
        return []
    ordered = sorted(lines, key=lambda line: line.line_id)
    quads = np.asarray([line.quad for line in ordered], dtype=np.float32).reshape(-1, 4, 2)
    lo = np.maximum(np.floor(quads.min(axis=1)), 0).astype(np.int64)
    hi = np.minimum(np.ceil(quads.max(axis=1)), (width, height)).astype(np.int64)
    boxes = np.concatenate((lo, np.maximum(lo + 1, hi)), axis=1)
    ranks = solve(boxes, logger=_LOGGER)
    if sorted(ranks) != list(range(len(ordered))):
        raise ValueError('NDL block XY-cut returned invalid line ranks')
    return [ordered[i].line_id for i in np.argsort(ranks, kind='stable')]

@_timed
def order_ndl(lines, width, height):
    return ndl_order(lines, width, height)

class PythonMaxRegret:
    """Same interface as order_decode.RustMaxRegret.order, pure Python (slower on long pages)."""

    def order(self, box_ids, next_logits, prev_logits=None):
        from order_decode import edge_scores
        from orono_order_decode_py import max_regret_decode
        if len(set(box_ids)) != len(box_ids):
            raise ValueError('box IDs must be unique')
        scores = edge_scores(next_logits, prev_logits)
        if len(scores) != len(box_ids) + 1:
            raise ValueError('box IDs and pointer matrix disagree')
        return [box_ids[i] for i in max_regret_decode(scores)], None

def decoder():
    if 'decoder' not in _STATE:
        from order_decode import RustMaxRegret
        native = Path(__file__).resolve().parents[1] / 'native/order_decode/target/release'
        libs = [p for p in native.glob('liborder_decode.*') if p.suffix in ('.so', '.dylib')] if native.is_dir() else []
        _STATE['decoder'] = RustMaxRegret(libs[0]) if libs else PythonMaxRegret()
    return _STATE['decoder']
