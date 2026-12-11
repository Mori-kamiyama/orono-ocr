"""Adapt the pinned NDLOCR-Lite block XY-cut to Orono's line ID contract."""

import logging

import numpy as np

from ._ndl_block_xy_cut import solve

UPSTREAM_REVISION = "d001dad2013ceabb5736ff8d637474e443eb73c2"
UPSTREAM_SHA256 = "5c5790d0a85beff5c1a1246e0369daa9a15a12f50e312f1e9b0e332d74b34f94"
_LOGGER = logging.getLogger(__name__)


class NdlXYCut:
    model = {
        "name": "NDLOCR-Lite block XY-cut",
        "version": UPSTREAM_REVISION,
        "backend": "rule",
        "source_sha256": UPSTREAM_SHA256,
    }

    def order(self, image, lines, texts, context):
        if not lines:
            return []
        ordered_lines = sorted(lines, key=lambda line: line.line_id)
        quads = np.asarray([line.quad for line in ordered_lines], dtype=np.float32)
        lo = np.maximum(np.floor(quads.min(axis=1)), 0).astype(np.int64)
        hi = np.minimum(np.ceil(quads.max(axis=1)), image.size).astype(np.int64)
        boxes = np.concatenate((lo, np.maximum(lo + 1, hi)), axis=1)
        ranks = solve(boxes, logger=_LOGGER)
        if sorted(ranks) != list(range(len(ordered_lines))):
            raise ValueError("NDL block XY-cut returned invalid line ranks")
        return [ordered_lines[index].line_id for index in np.argsort(ranks, kind="stable")]
