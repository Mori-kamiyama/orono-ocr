"""Koruri Gold5 learned reading order for the Python distribution runtime.

This CPU ONNX stage is a port of the research geometry/text
preprocessing and deterministic max-regret decoder. It consumes the Koume
visual context exposed by the fused detector ONNX graph.
"""

from __future__ import annotations

import heapq
import math
import re
import unicodedata
import zlib

import cv2
import numpy as np
import onnxruntime as ort

LINE_GEO_DIM = 36
PAIR_GEO_DIM = 24
TEXT_META_DIM = 12
CHAR_BUCKETS = 4096
CHAR_CLASSES = 12
BOUNDARY_CHARS = 8
PAGE_TOKENS = 8
RETAIN_CLASSES = 3

_OPEN_BRACKETS = frozenset('（「『【〔［｛〈《“‘([<{')
_CLOSE_BRACKETS = frozenset('）」』】〕］｝〉》”’)]>}')
_END_PUNCT = frozenset('。．.！!？?')
_MID_PUNCT = frozenset('、，,・：:；;ー〜~―‐-…')
_CJK_NUMERALS = frozenset('〇一二三四五六七八九十百千万億兆壱弐参')
_RE_ARABIC_HEAD = re.compile(r'^[(\[（【〔]?[0-9０-９]{1,4}([.)）】〕・\s]|$)')
_RE_CJK_HEAD = re.compile(r'^[(\[（【〔]?[〇一二三四五六七八九十百]{1,4}([.)）】〕、・\s]|$)')
_RE_CIRCLED_HEAD = re.compile(r'^[①-⑳㉑-㉟㊱-㊿]')
_RE_SECTION_HEAD = re.compile(r'^(問|設問|第|[0-9０-９]+-[0-9０-９]+|[A-Za-zＡ-Ｚ][.)）])')


def _as_quads(boxes_or_quads: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes_or_quads, dtype=np.float64)
    if arr.size == 0:
        return np.empty((0, 4, 2), dtype=np.float64)
    if arr.ndim == 2 and arr.shape[1] == 4:
        x0, y0, x1, y1 = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
        return np.stack([
            np.stack([x0, y0], axis=-1),
            np.stack([x1, y0], axis=-1),
            np.stack([x1, y1], axis=-1),
            np.stack([x0, y1], axis=-1),
        ], axis=1)
    if arr.ndim == 3 and arr.shape[1:] == (4, 2):
        return arr
    raise ValueError('expected quads of shape (N, 4, 2) or boxes of shape (N, 4)')

def canonical_frames(quads: np.ndarray, orientations: list[str] | None = None) -> dict[str, np.ndarray]:
    """Convert arbitrary-vertex-order 4-point quads into chiral oriented frames.

    For every line i:
    - u_i: unit vector along reading flow (downward for vertical, rightward for horizontal).
    - n_i = (-u_i.y, u_i.x): +90 deg clockwise rotation in screen coords, pointing
      LEFT for vertical lines and DOWN for horizontal lines (natural next-line direction!).
    """
    q = _as_quads(quads)
    n = len(q)
    if n == 0:
        return dict(
            centers=np.empty((0, 2), np.float64),
            starts=np.empty((0, 2), np.float64),
            ends=np.empty((0, 2), np.float64),
            u=np.empty((0, 2), np.float64),
            normal=np.empty((0, 2), np.float64),
            length=np.empty((0,), np.float64),
            thickness=np.empty((0,), np.float64),
            is_vertical=np.empty((0,), np.float64),
        )
    if not np.isfinite(q).all():
        raise ValueError('finite quad coordinates required')

    centers = np.empty((n, 2), dtype=np.float64)
    starts = np.empty((n, 2), dtype=np.float64)
    ends = np.empty((n, 2), dtype=np.float64)
    u_axes = np.empty((n, 2), dtype=np.float64)
    n_axes = np.empty((n, 2), dtype=np.float64)
    lengths = np.empty((n,), dtype=np.float64)
    thicknesses = np.empty((n,), dtype=np.float64)
    is_vert = np.empty((n,), dtype=np.float64)

    for i in range(n):
        pts = q[i]
        # Principal edge candidates from adjacent quad edges, fallback to minAreaRect.
        e0 = pts[1] - pts[0]
        e1 = pts[2] - pts[1]
        n0 = float(np.hypot(e0[0], e0[1]))
        n1 = float(np.hypot(e1[0], e1[1]))
        if n0 > 1e-4 and n1 > 1e-4 and abs(np.dot(e0, e1)) / (n0 * n1) < 0.25:
            a0 = e0 / n0
            a1 = np.array([-a0[1], a0[0]], dtype=np.float64)
        else:
            rect = cv2.minAreaRect(pts.astype(np.float32))
            ang = math.radians(rect[2])
            a0 = np.array([math.cos(ang), math.sin(ang)], dtype=np.float64)
            a1 = np.array([-a0[1], a0[0]], dtype=np.float64)

        p0 = pts @ a0
        p1 = pts @ a1
        span0 = max(float(p0.max() - p0.min()), 1e-3)
        span1 = max(float(p1.max() - p1.min()), 1e-3)

        ori = orientations[i] if orientations is not None else None
        if ori not in ('vertical', 'horizontal'):
            # Infer from longer span, breaking near-square ties by page axis.
            axis_long = a0 if span0 >= span1 else a1
            ori = 'vertical' if abs(axis_long[1]) >= abs(axis_long[0]) else 'horizontal'

        if ori == 'vertical':
            # Pick the axis closer to vertical (0, +1) unless clearly elongated along the other.
            if span0 > 1.35 * span1:
                u = a0
            elif span1 > 1.35 * span0:
                u = a1
            else:
                u = a0 if abs(a0[1]) >= abs(a1[1]) else a1
            if u[1] < 0 or (abs(u[1]) < 1e-6 and u[0] < 0):
                u = -u
            is_vert[i] = 1.0
        else:
            if span0 > 1.35 * span1:
                u = a0
            elif span1 > 1.35 * span0:
                u = a1
            else:
                u = a0 if abs(a0[0]) >= abs(a1[0]) else a1
            if u[0] < 0 or (abs(u[0]) < 1e-6 and u[1] < 0):
                u = -u
            is_vert[i] = 0.0

        normal = np.array([-u[1], u[0]], dtype=np.float64)
        pu = pts @ u
        pn = pts @ normal
        u_lo, u_hi = float(pu.min()), float(pu.max())
        n_lo, n_hi = float(pn.min()), float(pn.max())
        u_mid = 0.5 * (u_lo + u_hi)
        n_mid = 0.5 * (n_lo + n_hi)
        center = u_mid * u + n_mid * normal
        length = max(u_hi - u_lo, 1.0)
        thick = max(n_hi - n_lo, 1.0)

        centers[i] = center
        starts[i] = (u_mid - 0.5 * length) * u + n_mid * normal
        ends[i] = (u_mid + 0.5 * length) * u + n_mid * normal
        u_axes[i] = u
        n_axes[i] = normal
        lengths[i] = length
        thicknesses[i] = thick

    return dict(
        centers=centers,
        starts=starts,
        ends=ends,
        u=u_axes,
        normal=n_axes,
        length=lengths,
        thickness=thicknesses,
        is_vertical=is_vert,
    )

def _corridor_intervening_counts(centers: np.ndarray, thicknesses: np.ndarray,
                                 median_thick: float) -> np.ndarray:
    """Count lines k strictly between centers i and j within the connecting corridor.

    Chunked in blocks of 64 rows so peak memory stays tiny even at N=400, while
    remaining 100% invariant to rigid 2D rotation.
    """
    n = len(centers)
    out = np.zeros((n, n), dtype=np.float32)
    if n <= 2:
        return out
    radii = np.maximum(np.maximum(thicknesses[:, None], thicknesses[None, :]), median_thick)
    idx_all = np.arange(n)
    step = 64
    for s in range(0, n, step):
        e = min(n, s + step)
        b = e - s
        ci = centers[s:e, None, :]  # (b, 1, 2)
        seg = centers[None, :, :] - ci  # (b, n, 2)
        dist2 = np.sum(seg * seg, axis=-1)  # (b, n)
        dist = np.sqrt(np.maximum(dist2, 1e-9))
        unit = seg / dist[..., None]  # (b, n, 2)
        # Project all k against origin ci: rel has shape (b, 1, n, 2)
        rel = centers[None, None, :, :] - ci[:, :, None, :]
        proj = np.sum(rel * unit[:, :, None, :], axis=-1)  # (b, n, n)
        perp = np.abs(rel[..., 0] * (-unit[:, :, None, 1]) + rel[..., 1] * unit[:, :, None, 0])
        margin = 0.5 * thicknesses[None, None, :]
        inside = (
            (dist[:, :, None] > 1.5 * median_thick) &
            (proj > np.maximum(0.08 * dist[:, :, None], margin)) &
            (proj < dist[:, :, None] - np.maximum(0.08 * dist[:, :, None], margin)) &
            (perp < radii[s:e, :, None])
        )
        # Exclude endpoints k == i and k == j.
        rows = np.arange(s, e)[:, None, None]
        cols = idx_all[None, :, None]
        ks = idx_all[None, None, :]
        inside &= (ks != rows) & (ks != cols)
        out[s:e] = inside.sum(axis=-1, dtype=np.float32)
    return out

def chiral_quad_features(
    quads: np.ndarray,
    width: float,
    height: float,
    orientations: list[str] | None = None,
    scores: np.ndarray | None = None,
    top_k: int = 24,
) -> dict[str, np.ndarray]:
    """Compute rotation-covariant chiral node/pair features and top-K neighbor indices."""
    if not np.isfinite([width, height]).all() or min(width, height) <= 0:
        raise ValueError('positive finite page dimensions required')
    q = _as_quads(quads)
    n = len(q)
    if n == 0:
        return dict(
            line_geo=np.empty((0, LINE_GEO_DIM), np.float32),
            pair_geo=np.empty((0, 0, PAIR_GEO_DIM), np.float32),
            n_mid=np.empty((0, 0), np.float32),
            cand_idx=np.empty((0, 0), np.int64),
            frames=canonical_frames(q),
        )

    frames = canonical_frames(q, orientations)
    centers = frames['centers']
    starts = frames['starts']
    ends = frames['ends']
    u = frames['u']
    normal = frames['normal']
    length = frames['length']
    thickness = frames['thickness']
    is_vert = frames['is_vertical']
    det_scores = (np.ones((n,), dtype=np.float64) if scores is None
                  else np.clip(np.asarray(scores, dtype=np.float64), 0.0, 1.0))

    median = max(float(np.median(thickness)), 1.0)
    scale_wh = np.array([width, height], dtype=np.float64)
    c_norm = np.clip(centers / scale_wh, -0.5, 1.5)
    s_norm = np.clip(starts / scale_wh, -0.5, 1.5)
    e_norm = np.clip(ends / scale_wh, -0.5, 1.5)
    pos6 = np.concatenate([c_norm, s_norm, e_norm], axis=1)
    cs4 = np.concatenate([c_norm, s_norm], axis=1)
    fourier = np.concatenate([f(cs4 * (2.0 * math.pi * k)) for k in (1, 2) for f in (np.sin, np.cos)], axis=1)

    ranks = np.stack([
        np.searchsorted(np.sort(centers[:, ax]), centers[:, ax], side='left') / max(n - 1, 1)
        for ax in (0, 1)
    ], axis=1)
    stats = np.tile(
        [math.log1p(n), math.log(width / height), median / width, median / height],
        (n, 1),
    )
    line_geo = np.column_stack([
        pos6,
        fourier,
        u,
        is_vert,
        np.log(length / median),
        np.log(thickness / median),
        np.log(length / thickness),
        (length < 2.0 * median).astype(np.float64),
        det_scores,
        ranks,
        stats,
    ]).astype(np.float32)

    # Pairwise displacements projected into source i's chiral frame (u_i, normal_i).
    dc = centers[None, :, :] - centers[:, None, :]  # (N, N, 2)
    du = np.einsum('ijd,id->ij', dc, u) / median
    dn = np.einsum('ijd,id->ij', dc, normal) / median
    du_clip = np.clip(du, -40.0, 40.0)
    dn_clip = np.clip(dn, -40.0, 40.0)

    ds = starts[None, :, :] - starts[:, None, :]
    dsu = np.arcsinh(np.einsum('ijd,id->ij', ds, u) / median)
    dsn = np.arcsinh(np.einsum('ijd,id->ij', ds, normal) / median)

    des = starts[None, :, :] - ends[:, None, :]
    des_u = np.arcsinh(np.einsum('ijd,id->ij', des, u) / median)
    des_n = np.arcsinh(np.einsum('ijd,id->ij', des, normal) / median)
    des_dist = np.log1p(np.hypot(des[..., 0], des[..., 1]) / median)

    dee = ends[None, :, :] - ends[:, None, :]
    dee_u = np.arcsinh(np.einsum('ijd,id->ij', dee, u) / median)
    dee_n = np.arcsinh(np.einsum('ijd,id->ij', dee, normal) / median)

    ang = np.arctan2(dn, du)
    u_dot_u = np.clip(u @ u.T, -1.0, 1.0)
    n_dot_u = np.clip(normal @ u.T, -1.0, 1.0)

    # Rotation-invariant local-frame projection overlap and gap.
    # Project target j's 4 quad vertices into source i's (u_i, normal_i) frame.
    rel_q = q[None, :, :, :] - centers[:, None, None, :]  # (N, N, 4, 2)
    q_u = np.einsum('ijkd,id->ijk', rel_q, u)  # (N, N, 4)
    q_n = np.einsum('ijkd,id->ijk', rel_q, normal)
    ju_lo, ju_hi = q_u.min(axis=-1), q_u.max(axis=-1)
    jn_lo, jn_hi = q_n.min(axis=-1), q_n.max(axis=-1)
    iu_lo, iu_hi = -0.5 * length[:, None], 0.5 * length[:, None]
    in_lo, in_hi = -0.5 * thickness[:, None], 0.5 * thickness[:, None]

    ov_u = np.minimum(iu_hi, ju_hi) - np.maximum(iu_lo, ju_lo)
    ov_n = np.minimum(in_hi, jn_hi) - np.maximum(in_lo, jn_lo)
    denom_u = np.maximum(np.minimum(length[:, None], np.maximum(ju_hi - ju_lo, 1.0)), 1.0)
    denom_n = np.maximum(np.minimum(thickness[:, None], np.maximum(jn_hi - jn_lo, 1.0)), 1.0)
    ov_u_ratio = np.clip(np.maximum(ov_u, 0.0) / denom_u, 0.0, 1.0)
    ov_n_ratio = np.clip(np.maximum(ov_n, 0.0) / denom_n, 0.0, 1.0)
    gap_u = np.arcsinh(np.maximum(-ov_u, 0.0) / median)
    gap_n = np.arcsinh(np.maximum(-ov_n, 0.0) / median)

    log_len_ratio = np.log(length[None, :] / length[:, None])
    log_thick_ratio = np.log(thickness[None, :] / thickness[:, None])

    n_mid = _corridor_intervening_counts(centers, thickness, median)
    log_n_mid = np.log1p(n_mid)

    # Directional proximity ranks in +normal (next line) and +u (split continuation).
    INF = 1e9
    dist_norm = np.hypot(du, dn)
    next_col_cost = np.where(dn > 0.25, np.hypot(dn, 0.35 * dsu), INF)
    cont_line_cost = np.where((du > 0.25) & (np.abs(dn) < 1.5), dist_norm, INF)
    np.fill_diagonal(next_col_cost, INF)
    np.fill_diagonal(cont_line_cost, INF)

    def _row_rank_feature(cost: np.ndarray) -> np.ndarray:
        sorted_vals = np.sort(cost, axis=1)
        ranks_idx = np.stack([
            np.searchsorted(sorted_vals[i], cost[i], side='left') for i in range(n)
        ], axis=0)
        return np.where(cost < INF * 0.5, 1.0 / (1.0 + ranks_idx), 0.0)

    rank_next_n = _row_rank_feature(next_col_cost)
    rank_cont_u = _row_rank_feature(cont_line_cost)

    pair_geo = np.stack([
        du_clip / 10.0,
        dn_clip / 10.0,
        np.arcsinh(du),
        np.arcsinh(dn),
        dsu,
        dsn,
        des_u,
        des_n,
        des_dist,
        dee_u,
        dee_n,
        np.sin(ang),
        np.cos(ang),
        u_dot_u,
        n_dot_u,
        ov_u_ratio,
        ov_n_ratio,
        gap_u,
        gap_n,
        log_len_ratio,
        log_thick_ratio,
        log_n_mid,
        rank_next_n,
        rank_cont_u,
    ], axis=-1).astype(np.float32)

    # Top-K plausible spatial candidates per line for sparse visual bridge probing.
    k = min(max(int(top_k), 1), n)
    # Combine center distance, end->start distance, and next-line progression bonus.
    cand_cost = np.minimum(dist_norm, np.hypot(des[..., 0], des[..., 1]) / median) - 0.5 * rank_next_n
    np.fill_diagonal(cand_cost, INF if n > 1 else 0.0)
    # Break ties deterministically by center distance + rank, never arbitrary input index.
    tie_safe_key = np.round(cand_cost, 6) + 1e-7 * ranks[:, 0][None, :] + 1e-9 * ranks[:, 1][None, :]
    cand_idx = np.argsort(tie_safe_key, axis=1, kind='mergesort')[:, :k].astype(np.int64)

    return dict(
        line_geo=line_geo,
        pair_geo=pair_geo,
        n_mid=n_mid,
        cand_idx=cand_idx,
        frames=frames,
    )

def _char_class(ch: str) -> int:
    if not ch:
        return 0
    if ch in _OPEN_BRACKETS:
        return 7
    if ch in _CLOSE_BRACKETS:
        return 8
    if ch in _END_PUNCT:
        return 9
    if ch in _MID_PUNCT:
        return 10
    if ch in _CJK_NUMERALS:
        return 5
    code = ord(ch)
    if 0x3040 <= code <= 0x309F:
        return 2  # Hiragana
    if 0x30A0 <= code <= 0x30FF or 0xFF65 <= code <= 0xFF9F:
        return 3  # Katakana
    if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0xF900 <= code <= 0xFAFF:
        return 1  # Kanji
    if ch.isdigit():
        return 4
    if ('A' <= ch <= 'Z') or ('a' <= ch <= 'z') or ('Ａ' <= ch <= 'Ｚ') or ('ａ' <= ch <= 'ｚ'):
        return 6
    return 11

def _char_bucket(ch: str) -> int:
    return 1 + (zlib.crc32(ch.encode('utf-8')) % (CHAR_BUCKETS - 2))

def encode_texts(texts: list[str] | None, n_lines: int,
                 rec_scores: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Encode head-8 / tail-8 boundary characters and structural enumerator cues."""
    head_ids = np.zeros((n_lines, BOUNDARY_CHARS), dtype=np.int64)
    tail_ids = np.zeros((n_lines, BOUNDARY_CHARS), dtype=np.int64)
    head_cls = np.zeros((n_lines, BOUNDARY_CHARS), dtype=np.int64)
    tail_cls = np.zeros((n_lines, BOUNDARY_CHARS), dtype=np.int64)
    meta = np.zeros((n_lines, TEXT_META_DIM), dtype=np.float32)

    if texts is None or n_lines == 0:
        meta[:, 1] = 1.0  # empty/unavailable indicator
        return dict(head_ids=head_ids, tail_ids=tail_ids, head_cls=head_cls, tail_cls=tail_cls, meta=meta)

    if len(texts) != n_lines:
        raise ValueError(f'expected {n_lines} line texts, got {len(texts)}')
    confs = (np.ones((n_lines,), dtype=np.float32) if rec_scores is None
             else np.clip(np.asarray(rec_scores, dtype=np.float32), 0.0, 1.0))

    for i, raw in enumerate(texts):
        s = unicodedata.normalize('NFKC', raw or '').strip()
        compact = re.sub(r'\s+', '', s)
        L = len(compact)
        if L == 0:
            meta[i, 1] = 1.0
            meta[i, 11] = confs[i]
            continue
        h_chars = compact[:BOUNDARY_CHARS]
        t_chars = compact[-BOUNDARY_CHARS:]
        for k, ch in enumerate(h_chars):
            head_ids[i, k] = _char_bucket(ch)
            head_cls[i, k] = _char_class(ch)
        # Right-align tail characters so position -1 is always the final char of line i.
        offset = BOUNDARY_CHARS - len(t_chars)
        for k, ch in enumerate(t_chars):
            tail_ids[i, offset + k] = _char_bucket(ch)
            tail_cls[i, offset + k] = _char_class(ch)

        digits = sum(1 for ch in compact if ch.isdigit() or ch in _CJK_NUMERALS)
        meta[i] = [
            math.log1p(L),
            0.0,
            float(bool(_RE_ARABIC_HEAD.search(s))),
            float(bool(_RE_CJK_HEAD.search(s))),
            float(bool(_RE_CIRCLED_HEAD.search(s))),
            float(bool(_RE_SECTION_HEAD.search(s))),
            float(compact[0] in _OPEN_BRACKETS or compact[0] in '・●○■□◆◇▲△※'),
            float(compact[-1] in _END_PUNCT),
            float(compact[-1] in '、，,'),
            float(compact[-1] in _CLOSE_BRACKETS),
            digits / L,
            confs[i],
        ]
    return dict(head_ids=head_ids, tail_ids=tail_ids, head_cls=head_cls, tail_cls=tail_cls, meta=meta)

def _matrix(values):
    values = np.require(values, dtype=np.float64, requirements=['C', 'A'])
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not len(values):
        raise ValueError('expected a square pointer matrix')
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError('scores must be finite or -inf')
    return values


def edge_scores(next_logits, prev_logits):
    """Combine next/previous pointer log-softmaxes as in the research decoder."""
    forward = _matrix(next_logits).copy()
    n = len(forward) - 1
    if len(forward) != n + 1 or len(prev_logits) != len(forward):
        raise ValueError('next/prev shapes differ')
    if n:
        np.fill_diagonal(forward, -np.inf)

    def log_softmax(x):
        maximum = x.max(axis=1, keepdims=True)
        if not np.isfinite(maximum).all():
            raise ValueError('pointer row has no valid candidate')
        x = x - maximum
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    backward = _matrix(prev_logits).copy()
    if backward.shape != forward.shape:
        raise ValueError('next/prev shapes differ')
    if n:
        np.fill_diagonal(backward, -np.inf)
    return log_softmax(forward) + log_softmax(backward).T


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n

    def root(self, x):
        parent = self.parent[x]
        if parent != x:
            self.parent[x] = self.root(parent)
        return self.parent[x]

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def _allowed(source, target, n, incoming, uf):
    return (not incoming[target] and source != target
            and uf.root(source) != uf.root(n + 1 if target == n else target))


def max_regret_decode(scores):
    """Exact Python port of native/order_decode's deterministic heuristic.

    Rows are [lines, BOS]; columns are [lines, EOS]. This is a heuristic, not an
    exact maximum-weight Hamiltonian path solver, and intentionally has no
    fallback for instances where its greedy choices close the path early.
    """
    scores = _matrix(scores)
    m = len(scores)
    n = m - 1
    if n == 0:
        if not np.isfinite(scores[0, 0]):
            raise ValueError('no path')
        return []
    uf = _UnionFind(n + 2)
    uf.join(n, n + 1)  # virtual EOS -> BOS edge
    ranked = []
    for source in range(m):
        row = [target for target in range(m)
               if np.isfinite(scores[source, target]) and not (source == target and source < n)]
        row.sort(key=lambda target: (-scores[source, target], target))
        ranked.append(row)

    positions = [0] * m
    top = [None] * m
    versions = [0] * m
    outgoing = [None] * m
    incoming = [False] * m
    heap = []

    for step in range(m):
        if step == n:
            missing_sources = [i for i, target in enumerate(outgoing) if target is None]
            missing_targets = [i for i, used in enumerate(incoming) if not used]
            if len(missing_sources) != 1 or len(missing_targets) != 1:
                raise ValueError('no path')
            source, target = missing_sources[0], missing_targets[0]
            if (source == target and source < n) or not np.isfinite(scores[source, target]):
                raise ValueError('no path')
            outgoing[source] = target
            break

        for source in range(m):
            if outgoing[source] is not None:
                continue
            cached = top[source]
            if cached is not None:
                best_cached, second_cached = cached
                if (_allowed(source, best_cached, n, incoming, uf)
                        and (second_cached is None or _allowed(source, second_cached, n, incoming, uf))):
                    continue
            best = None
            if cached is not None and _allowed(source, cached[0], n, incoming, uf):
                best = cached[0]
            second = None
            pos = positions[source]
            row = ranked[source]
            while pos < len(row):
                target = row[pos]
                if _allowed(source, target, n, incoming, uf):
                    if best is None:
                        best = target
                    else:
                        second = target
                        break
                pos += 1
            positions[source] = pos
            versions[source] += 1
            top[source] = (best, second) if best is not None else None
            if best is not None:
                score = float(scores[source, best])
                regret = (math.inf if second is None else
                          min(score - float(scores[source, second]), np.finfo(np.float64).max))
                heapq.heappush(heap, (-regret, -score, source, best, versions[source]))

        while heap:
            negative_regret, negative_score, source, target, version = heapq.heappop(heap)
            if outgoing[source] is None and versions[source] == version:
                break
        else:
            raise ValueError('no path')
        outgoing[source] = target
        incoming[target] = True
        uf.join(source, n + 1 if target == n else target)

    order = []
    current = outgoing[n]
    if current is None:
        raise ValueError('missing BOS')
    for _ in range(n):
        if current == n:
            raise ValueError('early EOS')
        order.append(current)
        current = outgoing[current]
        if current is None:
            raise ValueError('missing edge')
    if current != n:
        raise ValueError('missing EOS')
    return order


def _map_quad(points, matrix):
    points = np.asarray(points, dtype=np.float32)
    return np.c_[points, np.ones(len(points))].dot(matrix.T)[:, :2].astype(np.float32)


class KoruriGold5:
    """Koruri Gold5 reading-order stage backed by the dynamic-N ONNX export."""

    def __init__(self, path, sha, tuning):
        options = tuning.onnx_session_options(intra_threads=tuning.det_threads)
        self.session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])
        self.model = dict(name='Koruri', version=sha, backend='onnx_fp32', onnx_sha256=sha)
        for actual, expected in (
            (self.session.get_outputs(), {"next_logits", "prev_logits"}),
            (self.session.get_inputs(), {
                "line_geo", "pair_geo", "cand_idx", "head_ids", "tail_ids", "head_cls", "tail_cls",
                "text_meta", "centers", "starts", "ends", "u", "normal", "length", "thickness",
                "page_wh", "lem", "pse_prob", "img_prob", "page_tokens",
            }),
        ):
            missing = expected - {item.name for item in actual}
            if missing:
                raise ValueError(f"Koruri Gold5 ONNX is missing required tensors: {', '.join(sorted(missing))}")

    def order(self, image, lines, texts, context):
        if len(lines) <= 1:
            return [line.line_id for line in lines]
        if context is None or 'lem' not in context:
            raise ValueError('Koruri Gold5 requires Koume visual context')
        n = len(lines)
        matrix = context.get('matrix')
        if matrix is None:
            raise ValueError('Koruri Gold5 requires the letterbox canvas transform')
        quads_original = np.asarray([line.quad for line in lines], dtype=np.float32)
        quads = np.stack([_map_quad(quad, matrix) for quad in quads_original])
        orientations = [line.direction for line in lines]
        scores = np.asarray([line.score for line in lines], dtype=np.float32)
        text_list = [texts.get(line.line_id, '') for line in lines]

        geo = chiral_quad_features(quads, 1024.0, 1024.0, orientations=orientations,
                                   scores=scores, top_k=24)
        txt = encode_texts(text_list, n)
        frames = geo['frames']
        feed = {
            'line_geo': geo['line_geo'].astype(np.float32),
            'pair_geo': geo['pair_geo'].astype(np.float32),
            'cand_idx': geo['cand_idx'].astype(np.int64),
            'head_ids': txt['head_ids'].astype(np.int64),
            'tail_ids': txt['tail_ids'].astype(np.int64),
            'head_cls': txt['head_cls'].astype(np.int64),
            'tail_cls': txt['tail_cls'].astype(np.int64),
            'text_meta': txt['meta'].astype(np.float32),
            'centers': frames['centers'].astype(np.float32),
            'starts': frames['starts'].astype(np.float32),
            'ends': frames['ends'].astype(np.float32),
            'u': frames['u'].astype(np.float32),
            'normal': frames['normal'].astype(np.float32),
            'length': frames['length'].astype(np.float32),
            'thickness': frames['thickness'].astype(np.float32),
            'page_wh': np.asarray([1024.0, 1024.0], dtype=np.float32),
            'lem': context['lem'].astype(np.float32),
            'pse_prob': context['pse_prob'].astype(np.float32),
            'img_prob': context['img_prob'].astype(np.float32),
            'page_tokens': context['page_tokens'].astype(np.float32),
        }
        try:
            next_logits, prev_logits = self.session.run(['next_logits', 'prev_logits'], feed)
        except (ort.capi.onnxruntime_pybind11_state.InvalidArgument,
                ort.capi.onnxruntime_pybind11_state.RuntimeException) as exc:
            raise ValueError(f"Koruri Gold5 ONNX inference failed: {exc}") from exc
        if next_logits.shape != (n + 1, n + 1) or prev_logits.shape != next_logits.shape:
            raise ValueError("Koruri Gold5 ONNX returned an invalid pointer matrix shape")
        indices = max_regret_decode(edge_scores(next_logits, prev_logits))
        return [lines[index].line_id for index in indices]
