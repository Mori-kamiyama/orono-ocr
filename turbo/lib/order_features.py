"""PointerOrderNet: Koume-visual + chiral 4-point polygon + boundary-text reading-order model.

Combines four complementary signals in one O(N^2) Pair-Transformer:
1. Rotation-covariant chiral 4-point quad geometry (unifies vertical top->bottom /
   right->left progression and horizontal left->right / top->bottom progression
   via n_i = (-u_i.y, u_i.x)), plus intervening-element corridor counts n_mid.
2. Zero-backbone reuse of frozen Koume representations: stride-4 LEM spatial map
   (256ch), 8 global layout projection tokens Z_page (8x256), 6-kernel PSE
   probabilities, and independent 1-ch image-region probability, sampled via
   3-zone oriented RoIs and sparse top-K line-segment bridge probes.
3. Lightweight self-contained character boundary encoder (head-8 + tail-8 chars,
   Unicode script/punctuation classes, enumerator flags, InfoNCE continuity head).
4. Row/column competition-margin Pair-Transformer layers with Next/Prev pointers,
   noise/header Retention head, and Rust cycle-free max-regret decoding.
"""

from __future__ import annotations

from dataclasses import dataclass

import math

import re

import unicodedata

import zlib

import cv2

import numpy as np

import torch

from torch import nn

from torch.nn import functional as F

LINE_GEO_DIM = 36

PAIR_GEO_DIM = 24

TEXT_META_DIM = 12

CHAR_BUCKETS = 4096  # 0=PAD, 1..4094=hashed chars, 4095=MASK

CHAR_CLASSES = 12

BOUNDARY_CHARS = 8

PAGE_TOKENS = 8

RETAIN_CLASSES = 3  # 0=main_stream, 1=running_header_folio, 2=noise_fp

_OPEN_BRACKETS = frozenset('（「『【〔［｛〈《“‘([<{')

_CLOSE_BRACKETS = frozenset('）」』】〕］｝〉》”’)]>}')

_END_PUNCT = frozenset('。．.！!？?')

_MID_PUNCT = frozenset('、，,・：:；;ー〜~―‐-…')

_CJK_NUMERALS = frozenset('〇一二三四五六七八九十百千万億兆壱弐参')

_RE_ARABIC_HEAD = re.compile(r'^[(\[（【〔]?[0-9０-９]{1,4}([.)）】〕・\s]|$)')

_RE_CJK_HEAD = re.compile(r'^[(\[（【〔]?[〇一二三四五六七八九十百]{1,4}([.)）】〕、・\s]|$)')

_RE_CIRCLED_HEAD = re.compile(r'^[\u2460-\u2473\u3251-\u325f\u32b1-\u32bf]')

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

@dataclass
class PointerOrderNetConfig:
    width: int = 256
    heads: int = 8
    layers: int = 6
    pair_width: int = 48
    top_k_vis: int = 24
    vis_node_ch: int = 64
    vis_edge_ch: int = 24
    text_dim: int = 128
    ume_channels: int = 256  # LEM width of the frozen visual-context detector (Koume 256, Koume 64)

class ConvGLU1D(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.conv = nn.Conv1d(dim, 2 * dim, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (N, L, D)
        h = self.conv(self.norm(x).transpose(1, 2)).transpose(1, 2)
        a, b = h.chunk(2, dim=-1)
        return x + a * torch.sigmoid(b)

class CharBoundaryNet(nn.Module):
    """Self-contained head-8 / tail-8 character encoder + contrastive continuity head."""

    def __init__(self, cfg: PointerOrderNetConfig):
        super().__init__()
        td = cfg.text_dim
        self.bucket_emb = nn.Embedding(CHAR_BUCKETS, td - 32, padding_idx=0)
        self.class_emb = nn.Embedding(CHAR_CLASSES, 32, padding_idx=0)
        self.pos_emb = nn.Parameter(torch.randn(2, BOUNDARY_CHARS, td) * 0.02)
        self.head_enc = nn.Sequential(ConvGLU1D(td), ConvGLU1D(td), nn.LayerNorm(td))
        self.tail_enc = nn.Sequential(ConvGLU1D(td), ConvGLU1D(td), nn.LayerNorm(td))
        self.head_pool = nn.Linear(td, 1)
        self.tail_pool = nn.Linear(td, 1)
        self.meta_mlp = nn.Sequential(nn.Linear(TEXT_META_DIM, 64), nn.GELU(), nn.Linear(64, 64))
        self.node_proj = nn.Sequential(
            nn.Linear(2 * td + 64, cfg.width),
            nn.LayerNorm(cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, cfg.width),
        )
        # Pairwise transition representation + auxiliary InfoNCE logit head.
        self.tail_pair = nn.Linear(td + 32, cfg.pair_width)
        self.head_pair = nn.Linear(td + 32, cfg.pair_width)
        self.pair_out = nn.Sequential(nn.LayerNorm(cfg.pair_width), nn.GELU(), nn.Linear(cfg.pair_width, cfg.pair_width))
        self.nce_tail = nn.Linear(td, td, bias=False)
        self.nce_head = nn.Linear(td, td, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.null_node = nn.Parameter(torch.zeros(cfg.width))
        self.null_pair = nn.Parameter(torch.zeros(cfg.pair_width))

    def _pool(self, seq: torch.Tensor, ids: torch.Tensor, scorer: nn.Linear) -> torch.Tensor:
        mask = ids != 0
        has_any = mask.any(dim=1, keepdim=True)
        logits = scorer(seq).squeeze(-1).float().masked_fill(~mask, -1e4)
        weights = (torch.softmax(logits, dim=-1) * mask.float()).to(dtype=seq.dtype)
        pooled = torch.einsum('nl,nld->nd', weights, seq)
        return torch.where(has_any, pooled, torch.zeros_like(pooled))

    def forward(
        self,
        head_ids: torch.Tensor,
        tail_ids: torch.Tensor,
        head_cls: torch.Tensor,
        tail_cls: torch.Tensor,
        meta: torch.Tensor,
        drop_text: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        n = head_ids.shape[0]
        if n == 0:
            dev = head_ids.device
            return (
                torch.empty((0, self.null_node.shape[0]), device=dev),
                torch.empty((0, 0, self.null_pair.shape[0]), device=dev),
                torch.empty((0, 0), device=dev),
            )
        if drop_text:
            return (
                self.null_node[None].expand(n, -1),
                self.null_pair[None, None].expand(n, n, -1),
                torch.empty((0, 0), device=head_ids.device, dtype=torch.float32),
            )

        h_in = torch.cat([self.bucket_emb(head_ids), self.class_emb(head_cls)], dim=-1) + self.pos_emb[0]
        t_in = torch.cat([self.bucket_emb(tail_ids), self.class_emb(tail_cls)], dim=-1) + self.pos_emb[1]
        h_seq = self.head_enc(h_in)
        t_seq = self.tail_enc(t_in)
        # Combine attention pool with exact first/last token anchor.
        h_vec = 0.5 * (self._pool(h_seq, head_ids, self.head_pool) + h_seq[:, 0])
        t_vec = 0.5 * (self._pool(t_seq, tail_ids, self.tail_pool) + t_seq[:, -1])
        m_vec = self.meta_mlp(meta)

        node_txt = self.node_proj(torch.cat([h_vec, t_vec, m_vec], dim=-1))
        m_half = m_vec[:, :32]
        t_proj = self.tail_pair(torch.cat([t_vec, m_half], dim=-1))
        h_proj = self.head_pair(torch.cat([h_vec, m_half], dim=-1))
        pair_txt = self.pair_out(t_proj[:, None, :] * h_proj[None, :, :] + t_proj[:, None, :] + h_proj[None, :, :])

        scale = self.logit_scale.exp().clamp(max=50.0)
        q_t = F.normalize(self.nce_tail(t_vec.float()), dim=-1)
        k_h = F.normalize(self.nce_head(h_vec.float()), dim=-1)
        txt_logits = scale * (q_t @ k_h.T)

        empty = meta[:, 1] > 0.5
        if empty.all():
            return (
                self.null_node.to(dtype=node_txt.dtype)[None].expand(n, -1),
                self.null_pair.to(dtype=pair_txt.dtype)[None, None].expand(n, n, -1),
                txt_logits,
            )
        if empty.any():
            node_txt = torch.where(empty[:, None], self.null_node.to(dtype=node_txt.dtype)[None], node_txt)
            pair_mask = empty[:, None] | empty[None, :]
            pair_txt = torch.where(pair_mask[:, :, None], self.null_pair.to(dtype=pair_txt.dtype)[None, None], pair_txt)
        return node_txt, pair_txt, txt_logits

class _SpatialVisualNeck(nn.Module):
    """Lightweight parallel spatial visual-embedding head on frozen Koume features.

    Aggregates local layout context (gutters, black ruling lines, figure borders,
    paragraph indent whitespace) over a 3x3 stride-4 neighborhood (12x12 canvas px)
    without modifying any Koume backbone/LEM/PSE/image_head parameter.
    """

    def __init__(self, in_ch: int, out_ch: int, groups: int):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
        )
        self.dw_res = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, groups=out_ch, bias=False),
            nn.GroupNorm(groups, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=1, bias=False),
            nn.GroupNorm(groups, out_ch),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        return self.act(h + self.dw_res(h))

class UmeVisualSampler(nn.Module):
    """Parallel Koume visual-embedding head + 3-zone line RoIs + sparse K-NN bridges."""

    def __init__(self, cfg: PointerOrderNetConfig, ume_channels: int = 256):
        super().__init__()
        self.cfg = cfg
        in_ch = ume_channels + 7  # 256 LEM + 6 PSE + 1 Image
        nc, ec = cfg.vis_node_ch, cfg.vis_edge_ch
        self.node_conv = _SpatialVisualNeck(in_ch, nc, groups=8)
        self.edge_conv = _SpatialVisualNeck(in_ch, ec, groups=4)
        # 3 zones (start+margin, body, end+margin) * nc + 10 explicit PSE/Image summary stats
        self.node_proj = nn.Sequential(
            nn.Linear(3 * nc + 10, cfg.width),
            nn.LayerNorm(cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, cfg.width),
        )
        # Segment bridge: mean/max/min over center->center (3*ec) + end->start (3*ec) + 6 prob barrier stats
        self.edge_proj = nn.Sequential(
            nn.Linear(6 * ec + 6, cfg.pair_width),
            nn.LayerNorm(cfg.pair_width),
            nn.GELU(),
            nn.Linear(cfg.pair_width, cfg.pair_width),
        )
        self.page_proj = nn.Sequential(
            nn.LayerNorm(ume_channels),
            nn.Linear(ume_channels, cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, cfg.width),
        )
        # Parallel visual-transition compatibility head (trained via InfoNCE on verified edges)
        # so Koume visual embeddings actively learn layout continuity & barrier avoidance.
        self.vis_nce_tail = nn.Linear(nc + 5, nc, bias=False)
        self.vis_nce_head = nn.Linear(nc + 5, nc, bias=False)
        self.vis_edge_score = nn.Linear(cfg.pair_width, 1)
        self.vis_logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.null_node = nn.Parameter(torch.zeros(cfg.width))
        self.null_edge = nn.Parameter(torch.zeros(cfg.pair_width))
        self.null_page = nn.Parameter(torch.randn(PAGE_TOKENS, cfg.width) * 0.02)

    @staticmethod
    def _to_grid_coords(pts: torch.Tensor, width: float, height: float) -> torch.Tensor:
        # pts: (..., 2) in [0, width] x [0, height] -> align_corners=False normalized [-1, 1]
        gx = (pts[..., 0] / width) * 2.0 - 1.0
        gy = (pts[..., 1] / height) * 2.0 - 1.0
        return torch.stack([gx, gy], dim=-1).clamp(-1.25, 1.25)

    def embed_maps(self, ume_ctx: dict[str, torch.Tensor],
                   device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the parallel Koume order-visual embedding head on frozen Koume features."""
        lem = ume_ctx['lem'].to(device=device, dtype=torch.float32)
        pse = ume_ctx['pse_prob'].to(device=device, dtype=torch.float32)
        img = ume_ctx['img_prob'].to(device=device, dtype=torch.float32)
        z_page = ume_ctx['page_tokens'].to(device=device, dtype=torch.float32)
        if lem.ndim == 3:
            lem, pse, img, z_page = lem[None], pse[None], img[None], z_page[None]
        vis_in = torch.cat([lem, pse, img], dim=1)  # (B, 263, Hf, Wf)
        probs_map = torch.cat([pse, img], dim=1)  # (B, 7, Hf, Wf)
        return self.node_conv(vis_in), self.edge_conv(vis_in), probs_map, self.page_proj(z_page)

    def forward(
        self,
        ume_ctx: dict[str, torch.Tensor] | None,
        frames: dict[str, np.ndarray],
        cand_idx: torch.Tensor,
        width: float,
        height: float,
        device: torch.device,
        drop_vis: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = len(frames['centers'])
        if n == 0:
            return (
                torch.empty((0, self.cfg.width), device=device),
                torch.empty((0, 0, self.cfg.pair_width), device=device),
                self.null_page,
                torch.empty((0, 0), device=device),
            )
        if ume_ctx is None or drop_vis:
            return (
                self.null_node[None].expand(n, -1),
                self.null_edge[None, None].expand(n, n, -1),
                self.null_page,
                torch.empty((0, 0), device=device),
            )

        node_map, edge_map, probs_map, page_vis_batch = self.embed_maps(ume_ctx, device)
        page_vis = page_vis_batch[0]  # (8, width)

        centers = torch.as_tensor(frames['centers'], device=device, dtype=torch.float32)
        starts = torch.as_tensor(frames['starts'], device=device, dtype=torch.float32)
        ends = torch.as_tensor(frames['ends'], device=device, dtype=torch.float32)
        u = torch.as_tensor(frames['u'], device=device, dtype=torch.float32)
        normal = torch.as_tensor(frames['normal'], device=device, dtype=torch.float32)
        L = torch.as_tensor(frames['length'], device=device, dtype=torch.float32)
        T = torch.as_tensor(frames['thickness'], device=device, dtype=torch.float32)

        # 6 along-positions: [-0.60(outer start), -0.36(start), -0.10, +0.10(body), +0.36(end), +0.60(outer end)]
        # x 2 across-positions: [-0.22, +0.22] -> 12 oriented sample points per line.
        along_t = torch.tensor([-0.60, -0.36, -0.10, 0.10, 0.36, 0.60], device=device)
        across_t = torch.tensor([-0.22, +0.22], device=device)
        pts_node = (
            centers[:, None, None, :]
            + (L[:, None, None] * along_t[None, :, None])[..., None] * u[:, None, None, :]
            + (T[:, None, None] * across_t[None, None, :])[..., None] * normal[:, None, None, :]
        ).reshape(1, n, 12, 2)
        grid_node = self._to_grid_coords(pts_node, width, height)

        sampled_node = F.grid_sample(
            node_map, grid_node.to(dtype=node_map.dtype),
            mode='bilinear', padding_mode='zeros', align_corners=False,
        )
        # sampled_node: (1, nc, N, 12) -> (N, 12, nc) -> (N, 6, 2, nc)
        sn = sampled_node[0].permute(1, 2, 0).reshape(n, 6, 2, -1).mean(dim=2)
        z_start = 0.5 * (sn[:, 0] + sn[:, 1])
        z_body = 0.5 * (sn[:, 2] + sn[:, 3])
        z_end = 0.5 * (sn[:, 4] + sn[:, 5])

        sampled_probs = F.grid_sample(
            probs_map, grid_node.to(dtype=probs_map.dtype),
            mode='bilinear', padding_mode='zeros', align_corners=False,
        )
        sp = sampled_probs[0].permute(1, 2, 0).reshape(n, 6, 2, 7)
        interior = sp[:, 1:5].reshape(n, 8, 7)  # strictly inside box [start..end]
        pse_mean = interior[:, :, :6].mean(dim=1)  # (N, 6)
        core_ratio = (pse_mean[:, 5] / pse_mean[:, 0].clamp(min=1e-4)).clamp(0.0, 2.0)[:, None]
        outer_bridge = sp[:, [0, 5], :, 0].mean(dim=2)  # (N, 2): ink spillover before start / after end
        img_stats = torch.stack([interior[:, :, 6].mean(dim=1), interior[:, :, 6].amax(dim=1)], dim=-1)
        prob_stats = torch.cat([
            pse_mean[:, [0, 2, 5]],
            core_ratio,
            outer_bridge,
            img_stats,
            sp[:, 1, :, 0].mean(dim=-1, keepdim=True),
            sp[:, 4, :, 0].mean(dim=-1, keepdim=True),
        ], dim=-1)
        node_vis = self.node_proj(torch.cat([z_start, z_body, z_end, prob_stats], dim=-1))

        # Sparse top-K segment bridge probes: 6 points center->center + 6 points end->start.
        k = cand_idx.shape[1]
        steps = torch.linspace(0.12, 0.88, 6, device=device)[None, None, :, None]
        ci = centers[:, None, None, :]
        cj = centers[cand_idx][:, :, None, :]
        ei = ends[:, None, None, :]
        sj = starts[cand_idx][:, :, None, :]
        seg_cc = ci + steps * (cj - ci)  # (N, K, 6, 2)
        seg_es = ei + steps * (sj - ei)  # (N, K, 6, 2)
        seg_pts = torch.cat([seg_cc, seg_es], dim=2).reshape(1, n * k, 12, 2)
        grid_edge = self._to_grid_coords(seg_pts, width, height)

        se = F.grid_sample(
            edge_map, grid_edge.to(dtype=edge_map.dtype),
            mode='bilinear', padding_mode='zeros', align_corners=False,
        )
        se = se[0].permute(1, 2, 0).reshape(n, k, 12, -1)
        se_cc, se_es = se[:, :, :6], se[:, :, 6:]

        barrier_map = probs_map[:, [0, 6]]  # text full kernel + image prob
        sb = F.grid_sample(
            barrier_map, grid_edge.to(dtype=barrier_map.dtype),
            mode='bilinear', padding_mode='zeros', align_corners=False,
        )
        sb = sb[0].permute(1, 2, 0).reshape(n, k, 12, 2)
        sb_cc, sb_es = sb[:, :, :6], sb[:, :, 6:]
        barrier_stats = torch.cat([
            sb_cc.mean(dim=2),
            sb_cc.amax(dim=2),
            sb_es.amax(dim=2),
        ], dim=-1)  # (N, K, 6)

        edge_feat = torch.cat([
            se_cc.mean(dim=2), se_cc.amax(dim=2), se_cc.amin(dim=2),
            se_es.mean(dim=2), se_es.amax(dim=2), se_es.amin(dim=2),
            barrier_stats,
        ], dim=-1)
        cand_vis = self.edge_proj(edge_feat)  # (N, K, pair_width)

        edge_vis = self.null_edge.to(dtype=cand_vis.dtype)[None, None].expand(n, n, -1).clone()
        rows = torch.arange(n, device=device)[:, None].expand(n, k)
        edge_vis[rows, cand_idx] = cand_vis

        # Standalone visual transition logits: line-end/start appearance + segment barrier score.
        v_scale = self.vis_logit_scale.float().exp().clamp(max=50.0)
        end_desc = torch.cat([z_end, prob_stats[:, [0, 3, 5, 6, 9]].to(z_end.dtype)], dim=-1)
        start_desc = torch.cat([z_start, prob_stats[:, [0, 3, 4, 6, 8]].to(z_start.dtype)], dim=-1)
        vq = F.normalize(self.vis_nce_tail(end_desc).float(), dim=-1)
        vk = F.normalize(self.vis_nce_head(start_desc).float(), dim=-1)
        vis_logits = v_scale * (vq @ vk.T) + self.vis_edge_score(edge_vis).squeeze(-1).float()
        return node_vis, edge_vis, page_vis, vis_logits

class PointerPairLayer(nn.Module):
    """Pair-aware Transformer layer with page-memory cross-context and row/col competition."""

    def __init__(self, cfg: PointerOrderNetConfig):
        super().__init__()
        d, p = cfg.width, cfg.pair_width
        self.heads = cfg.heads
        self.head_dim = d // cfg.heads
        self.norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.bias = nn.Linear(p, cfg.heads)
        self.pair_value = nn.Linear(p, self.head_dim, bias=False)
        self.page_bias = nn.Parameter(torch.zeros(cfg.heads, 1, PAGE_TOKENS))
        self.out = nn.Linear(d, d)
        mlp_dim = int(round(2.75 * d))
        self.ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, d))
        self.page_ffn = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, d))

        self.left = nn.Linear(d, p)
        self.right = nn.Linear(d, p)
        self.pair_norm = nn.LayerNorm(p)
        self.pair_linear = nn.Linear(p, p)
        self.comp_logit = nn.Linear(p, 1)
        self.comp_proj = nn.Linear(4, p)
        self.update = nn.Sequential(nn.GELU(), nn.Linear(p, 2 * p), nn.GELU(), nn.Linear(2 * p, p))

    @staticmethod
    def _competition_margins(scores: torch.Tensor) -> torch.Tensor:
        """Compute O(M^2) row/col log-softmax and top-2 margins without O(M^3) intermediates."""
        m = scores.shape[0]
        eye = torch.eye(m, device=scores.device, dtype=torch.bool)
        masked = scores.float().masked_fill(eye, -1e4)
        row_lse = masked - torch.logsumexp(masked, dim=1, keepdim=True)
        col_lse = masked - torch.logsumexp(masked, dim=0, keepdim=True)
        if m >= 3:
            top2_r = torch.topk(masked, k=2, dim=1).values
            best_other_r = torch.where(masked == top2_r[:, :1], top2_r[:, 1:2], top2_r[:, :1])
            row_margin = (masked - best_other_r).clamp(-20.0, 20.0) / 10.0

            top2_c = torch.topk(masked, k=2, dim=0).values
            best_other_c = torch.where(masked == top2_c[:1, :], top2_c[1:2, :], top2_c[:1, :])
            col_margin = (masked - best_other_c).clamp(-20.0, 20.0) / 10.0
        else:
            row_margin = torch.zeros_like(masked)
            col_margin = torch.zeros_like(masked)
        feats = torch.stack([
            row_lse.clamp(-20.0, 0.0) / 10.0,
            col_lse.clamp(-20.0, 0.0) / 10.0,
            row_margin,
            col_margin,
        ], dim=-1)
        return feats.masked_fill(eye[:, :, None], 0.0).to(scores.dtype)

    def forward(self, h: torch.Tensor, p: torch.Tensor, page_mem: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # h: (M, D) where M = N + 2 ([lines, BOS, EOS]); page_mem: (8, D); p: (M, M, P)
        m = h.shape[0]
        full = torch.cat([h, page_mem], dim=0)  # (M + 8, D)
        normed = self.norm(full)
        qkv = self.qkv(normed).reshape(m + PAGE_TOKENS, 3, self.heads, self.head_dim).permute(1, 2, 0, 3)
        q_all, k_all, v_all = qkv.unbind(0)
        q = q_all[:, :m]  # (H, M, Dh)

        logits = (q @ k_all.transpose(-1, -2)) / math.sqrt(self.head_dim)  # (H, M, M + 8)
        pair_b = self.bias(p).permute(2, 0, 1)  # (H, M, M)
        page_b = self.page_bias.to(dtype=pair_b.dtype).expand(-1, m, -1)  # (H, M, 8)
        attn = torch.softmax((logits + torch.cat([pair_b, page_b], dim=-1)).float(), dim=-1)

        attn_pair = attn[:, :, :m].to(dtype=p.dtype)
        value = attn.to(dtype=v_all.dtype) @ v_all + self.pair_value(torch.einsum('hij,ijp->hip', attn_pair, p))
        h = h + self.out(value.transpose(0, 1).reshape(m, -1))
        h = h + self.ffn(h)
        page_mem = page_mem + self.page_ffn(page_mem)

        pn = self.pair_norm(p)
        comp = self._competition_margins(self.comp_logit(pn).squeeze(-1))
        p = p + self.update(self.left(h)[:, None] + self.right(h)[None, :] + self.pair_linear(pn) + self.comp_proj(comp))
        return h, p, page_mem

class PointerHead(nn.Module):
    def __init__(self, d: int, p: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.pair = nn.Linear(p, 1)

    def forward(self, h: torch.Tensor, pair: torch.Tensor, *, reverse: bool = False) -> torch.Tensor:
        hn = self.norm(h)
        bias = self.pair(pair).squeeze(-1)
        lines_bos = hn[:-1]
        lines_eos = torch.cat([hn[:-2], hn[-1:]], dim=0)
        if reverse:
            source, target = lines_eos, lines_bos
            bias = torch.cat([bias[:-2, :-1], bias[-1:, :-1]], dim=0)
        else:
            source, target = lines_bos, lines_eos
            bias = torch.cat([bias[:-1, :-2], bias[:-1, -1:]], dim=1)
        return (self.q(source) @ self.k(target).T) / math.sqrt(source.shape[-1]) + bias

class PointerOrderNet(nn.Module):
    """Unified Koume-visual + chiral-quad + boundary-text reading order & retention model."""

    CHECKPOINT_FORMAT = 'order-v1'

    def __init__(self, config: PointerOrderNetConfig | None = None):
        super().__init__()
        self.config = config or PointerOrderNetConfig()
        cfg = self.config
        if min(cfg.width, cfg.heads, cfg.layers, cfg.pair_width) <= 0 or cfg.width % cfg.heads:
            raise ValueError('positive dimensions and width divisible by heads required')

        self.geo_node = nn.Sequential(
            nn.Linear(LINE_GEO_DIM, cfg.width),
            nn.LayerNorm(cfg.width),
            nn.GELU(),
            nn.Linear(cfg.width, cfg.width),
        )
        self.geo_pair = nn.Sequential(
            nn.Linear(PAIR_GEO_DIM, cfg.pair_width),
            nn.LayerNorm(cfg.pair_width),
            nn.GELU(),
            nn.Linear(cfg.pair_width, cfg.pair_width),
        )
        self.visual = UmeVisualSampler(cfg, cfg.ume_channels)
        self.text = CharBoundaryNet(cfg)

        # Bottlenecked gated multimodal fusion over geo + visual + text.
        self.node_gate = nn.Sequential(
            nn.Linear(3 * cfg.width, cfg.width // 2),
            nn.GELU(),
            nn.Linear(cfg.width // 2, 3 * cfg.width),
            nn.Sigmoid(),
        )
        self.node_fuse = nn.Sequential(
            nn.Linear(3 * cfg.width, cfg.width),
            nn.LayerNorm(cfg.width),
        )
        self.pair_fuse = nn.Sequential(
            nn.Linear(3 * cfg.pair_width, cfg.pair_width),
            nn.LayerNorm(cfg.pair_width),
        )

        self.special = nn.Parameter(torch.randn(2, cfg.width) * 0.02)  # BOS, EOS
        self.special_pair = nn.Embedding(9, cfg.pair_width)
        self.layers = nn.ModuleList([PointerPairLayer(cfg) for _ in range(cfg.layers)])

        self.next_head = PointerHead(cfg.width, cfg.pair_width)
        self.prev_head = PointerHead(cfg.width, cfg.pair_width)
        self.retain_head = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, cfg.width // 2),
            nn.GELU(),
            nn.Linear(cfg.width // 2, RETAIN_CLASSES),
        )
        self.jump_head = nn.Sequential(
            nn.LayerNorm(cfg.pair_width),
            nn.Linear(cfg.pair_width, cfg.pair_width),
            nn.GELU(),
            nn.Linear(cfg.pair_width, 1),
        )

    def _empty_outputs(self, device: torch.device) -> dict[str, torch.Tensor]:
        z1 = self.special[:1, :1] * 0.0  # preserve autograd graph cleanly on empty page
        return dict(
            next_logits=z1.reshape(1, 1),
            prev_logits=z1.reshape(1, 1),
            retain_logits=torch.empty((0, RETAIN_CLASSES), device=device),
            jump_logits=torch.empty((0, 0), device=device),
            text_logits=torch.empty((0, 0), device=device),
            vis_logits=torch.empty((0, 0), device=device),
        )

    def forward(
        self,
        page_inputs: dict[str, torch.Tensor | dict | float],
        ume_ctx: dict[str, torch.Tensor] | None = None,
        *,
        drop_vis: bool = False,
        drop_text: bool = False,
    ) -> dict[str, torch.Tensor]:
        enc = self.encode(page_inputs, ume_ctx=ume_ctx, drop_vis=drop_vis, drop_text=drop_text)
        if enc is None:
            return self._empty_outputs(page_inputs['line_geo'].device)
        h, p = enc['h'], enc['p']
        next_logits = self.next_head(h, p, reverse=False)
        prev_logits = self.prev_head(h, p, reverse=True)
        retain_logits = self.retain_head(h[:-2])
        jump_logits = self.jump_head(p[:-2, :-2]).squeeze(-1)
        return dict(
            next_logits=next_logits,
            prev_logits=prev_logits,
            retain_logits=retain_logits,
            jump_logits=jump_logits,
            text_logits=enc['text_logits'],
            vis_logits=enc['vis_logits'],
        )

    def encode(
        self,
        page_inputs: dict[str, torch.Tensor | dict | float],
        ume_ctx: dict[str, torch.Tensor] | None = None,
        *,
        drop_vis: bool = False,
        drop_text: bool = False,
    ) -> dict[str, torch.Tensor] | None:
        """Shared trunk: fused line/pair features through the pair transformer.

        Returns None on an empty page, else h (N+2, D) = [lines, BOS, EOS] and
        p (N+2, N+2, P) plus auxiliary text/visual InfoNCE logits.
        """
        line_geo = page_inputs['line_geo']
        pair_geo = page_inputs['pair_geo']
        device = line_geo.device
        n = line_geo.shape[0]
        if n == 0:
            return None

        h_geo = self.geo_node(line_geo)
        p_geo = self.geo_pair(pair_geo)

        h_vis, p_vis, page_mem, vis_logits = self.visual(
            ume_ctx=ume_ctx,
            frames=page_inputs['frames'],
            cand_idx=page_inputs['cand_idx'],
            width=float(page_inputs['width']),
            height=float(page_inputs['height']),
            device=device,
            drop_vis=drop_vis,
        )
        h_txt, p_txt, txt_logits = self.text(
            head_ids=page_inputs['head_ids'],
            tail_ids=page_inputs['tail_ids'],
            head_cls=page_inputs['head_cls'],
            tail_cls=page_inputs['tail_cls'],
            meta=page_inputs['text_meta'],
            drop_text=drop_text,
        )

        cat_node = torch.cat([h_geo, h_vis.to(dtype=h_geo.dtype), h_txt.to(dtype=h_geo.dtype)], dim=-1)
        h_lines = self.node_fuse(cat_node * self.node_gate(cat_node))
        p_lines = self.pair_fuse(torch.cat([p_geo, p_vis.to(dtype=p_geo.dtype), p_txt.to(dtype=p_geo.dtype)], dim=-1))

        h = torch.cat([h_lines, self.special.to(dtype=h_lines.dtype)], dim=0)  # (N + 2, D)
        page_mem = page_mem.to(dtype=h.dtype)
        p = F.pad(p_lines, (0, 0, 0, 2, 0, 2))
        kinds = torch.cat([
            torch.zeros(n, dtype=torch.long, device=device),
            torch.tensor([1, 2], dtype=torch.long, device=device),
        ])
        pair_kinds = kinds[:, None] * 3 + kinds[None, :]
        sp_emb = self.special_pair(pair_kinds).to(dtype=p.dtype)
        p = p + torch.where(pair_kinds[:, :, None] > 0, sp_emb, torch.zeros(1, device=device, dtype=p.dtype))

        for layer in self.layers:
            h, p, page_mem = layer(h, p, page_mem)
        return dict(h=h, p=p, text_logits=txt_logits, vis_logits=vis_logits)

def prepare_order_inputs(
    quads: np.ndarray,
    width: float,
    height: float,
    orientations: list[str] | None = None,
    scores: np.ndarray | None = None,
    texts: list[str] | None = None,
    rec_scores: np.ndarray | None = None,
    top_k: int = 24,
    device: torch.device | str = 'cpu',
) -> dict:
    """Pack numpy/python page primitives into device tensors ready for PointerOrderNet.forward."""
    geo = chiral_quad_features(quads, width, height, orientations=orientations, scores=scores, top_k=top_k)
    n = len(geo['line_geo'])
    txt = encode_texts(texts, n, rec_scores=rec_scores)
    dev = torch.device(device)
    return dict(
        line_geo=torch.as_tensor(geo['line_geo'], device=dev, dtype=torch.float32),
        pair_geo=torch.as_tensor(geo['pair_geo'], device=dev, dtype=torch.float32),
        n_mid=torch.as_tensor(geo['n_mid'], device=dev, dtype=torch.float32),
        cand_idx=torch.as_tensor(geo['cand_idx'], device=dev, dtype=torch.long),
        head_ids=torch.as_tensor(txt['head_ids'], device=dev, dtype=torch.long),
        tail_ids=torch.as_tensor(txt['tail_ids'], device=dev, dtype=torch.long),
        head_cls=torch.as_tensor(txt['head_cls'], device=dev, dtype=torch.long),
        tail_cls=torch.as_tensor(txt['tail_cls'], device=dev, dtype=torch.long),
        text_meta=torch.as_tensor(txt['meta'], device=dev, dtype=torch.float32),
        frames=geo['frames'],
        width=float(width),
        height=float(height),
    )

ORDER_FORCE_LOGIT = 30.0

ORDER_MASK = -1e4

@dataclass
class PointerOrderConfig(PointerOrderNetConfig):
    gate_prior: float = 0.08
    same_block_init: float = -8.0

def _masked_pointer(logits: torch.Tensor) -> torch.Tensor:
    m = logits.shape[0]
    eye = torch.eye(m, dtype=torch.bool, device=logits.device)
    return logits.float().masked_fill(eye, ORDER_MASK) if m > 1 else logits.float()

class PointerOrder(PointerOrderNet):
    """PointerOrderNet trunk + jump gate + soft-block far pointer (block -> entry line)."""

    CHECKPOINT_FORMAT = 'pointer_order-v1'

    def __init__(self, config: PointerOrderConfig | None = None):
        config = config or PointerOrderConfig()
        super().__init__(config)
        d, p = config.width, config.pair_width
        self.far_next_head = PointerHead(d, p)
        self.far_prev_head = PointerHead(d, p)
        self.next_gate = nn.Sequential(nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.prev_gate = nn.Sequential(nn.Linear(d + 2, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        self.gate_norm = nn.LayerNorm(d)
        self.same_block_head = nn.Sequential(
            nn.LayerNorm(p), nn.Linear(p, p), nn.GELU(), nn.Linear(p, 1),
        )
        self.boundary_head = nn.Sequential(
            nn.LayerNorm(d), nn.Linear(d, d // 2), nn.GELU(), nn.Linear(d // 2, 2),
        )  # [:, 0] block-entry logit, [:, 1] block-exit logit
        prior = min(max(float(config.gate_prior), 1e-4), 1 - 1e-4)
        with torch.no_grad():
            for gate in (self.next_gate, self.prev_gate):
                gate[-1].weight.zero_()
                gate[-1].bias.fill_(math.log(prior / (1 - prior)))
            self.same_block_head[-1].weight.zero_()
            self.same_block_head[-1].bias.fill_(float(config.same_block_init))
            self.boundary_head[-1].weight.zero_()
            self.boundary_head[-1].bias.zero_()
        self.copy_far_from_local()
        self.ablation: str | None = None  # inference only: 'local_only' | 'far_only' | 'no_blocks'

    @torch.no_grad()
    def copy_far_from_local(self) -> None:
        self.far_next_head.load_state_dict(self.next_head.state_dict())
        self.far_prev_head.load_state_dict(self.prev_head.state_dict())

    @classmethod
    def from_order_state(cls, state_dict: dict, config: PointerOrderConfig) -> 'PointerOrder':
        """Warm-start from a PointerOrderNet checkpoint: trunk + local heads load, far heads copy local."""
        model = cls(config)
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        new_prefixes = ('far_next_head.', 'far_prev_head.', 'next_gate.', 'prev_gate.',
                        'gate_norm.', 'same_block_head.', 'boundary_head.')
        bad_missing = [k for k in missing if not k.startswith(new_prefixes)]
        if bad_missing or unexpected:
            raise ValueError(f'PointerOrderNet->PointerOrder warm start mismatch: missing={bad_missing} unexpected={list(unexpected)}')
        model.copy_far_from_local()
        return model

    def _gate_logits(self, gate: nn.Module, h_src: torch.Tensor, local: torch.Tensor) -> torch.Tensor:
        lp = torch.log_softmax(_masked_pointer(local), dim=-1)
        top = lp.max(dim=-1).values
        entropy = -(lp.exp() * lp).sum(dim=-1) / math.log(max(lp.shape[-1], 2))
        feats = torch.cat([self.gate_norm(h_src).float(), top[:, None] / 10.0, entropy[:, None]], dim=-1)
        g = gate(feats.to(h_src.dtype)).squeeze(-1).float()
        forced = torch.zeros_like(g)
        forced[-1] = ORDER_FORCE_LOGIT  # BOS (next) / EOS (prev) always enters a block
        keep = torch.ones_like(g)
        keep[-1] = 0.0
        return g * keep + forced

    @staticmethod
    def _far_logits(full: torch.Tensor, weights: torch.Tensor, inner: torch.Tensor, s_log: torch.Tensor) -> torch.Tensor:
        """full: (n+1, n+1) pointer logits whose first n columns are lines.

        Block score of line j = sum_m W_jm full[:, m] (soft block average);
        entry term = inner_j - logsumexp_m(log S_jm + inner_m).
        """
        n = weights.shape[0]
        lines = full[:, :n].float() @ weights.T
        inner_norm = inner - torch.logsumexp(s_log + inner[None, :], dim=1)
        return torch.cat([lines + inner_norm[None, :], full[:, n:].float()], dim=1)

    @staticmethod
    def _mix(local: torch.Tensor, far: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        lp_l = torch.log_softmax(_masked_pointer(local), dim=-1)
        lp_f = torch.log_softmax(_masked_pointer(far), dim=-1)
        return torch.logaddexp(F.logsigmoid(-gate)[:, None] + lp_l, F.logsigmoid(gate)[:, None] + lp_f)

    def forward(
        self,
        page_inputs: dict[str, torch.Tensor | dict | float],
        ume_ctx: dict[str, torch.Tensor] | None = None,
        *,
        drop_vis: bool = False,
        drop_text: bool = False,
        block_override: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc = self.encode(page_inputs, ume_ctx=ume_ctx, drop_vis=drop_vis, drop_text=drop_text)
        if enc is None:
            return self._empty_outputs(page_inputs['line_geo'].device)
        h, p = enc['h'], enc['p']
        n = h.shape[0] - 2
        device = h.device

        local_next = self.next_head(h, p, reverse=False)
        local_prev = self.prev_head(h, p, reverse=True)
        far_next_full = self.far_next_head(h, p, reverse=False)
        far_prev_full = self.far_prev_head(h, p, reverse=True)

        same = self.same_block_head(p[:n, :n]).squeeze(-1).float()
        same = 0.5 * (same + same.T)
        eye = torch.eye(n, device=device, dtype=torch.bool)
        if block_override is not None:
            s_mat = block_override.to(device=device, dtype=torch.float32)
            s_mat = torch.where(eye, torch.ones_like(s_mat), s_mat)
        elif self.ablation == 'no_blocks':
            s_mat = eye.float()  # every line its own block: far = plain line pointer, no entry term
        else:
            s_mat = torch.where(eye, torch.ones_like(same), torch.sigmoid(same))
        weights = s_mat / s_mat.sum(dim=1, keepdim=True)
        s_log = torch.log(s_mat.clamp_min(1e-12))
        boundary = self.boundary_head(h[:n]).float()
        far_next = self._far_logits(far_next_full, weights, boundary[:, 0], s_log)
        far_prev = self._far_logits(far_prev_full, weights, boundary[:, 1], s_log)

        src_next = h[:-1]                                  # lines + BOS
        src_prev = torch.cat([h[:-2], h[-1:]], dim=0)      # lines + EOS
        gate_next = self._gate_logits(self.next_gate, src_next, local_next)
        gate_prev = self._gate_logits(self.prev_gate, src_prev, local_prev)
        next_mixed = self._mix(local_next, far_next, gate_next)
        prev_mixed = self._mix(local_prev, far_prev, gate_prev)
        if self.ablation == 'local_only':   # one-stage pointer: local heads only, gate ignored
            next_mixed = torch.log_softmax(_masked_pointer(local_next), dim=-1)
            prev_mixed = torch.log_softmax(_masked_pointer(local_prev), dim=-1)
        elif self.ablation == 'far_only':   # always choose block -> entry line
            next_mixed = torch.log_softmax(_masked_pointer(far_next), dim=-1)
            prev_mixed = torch.log_softmax(_masked_pointer(far_prev), dim=-1)

        return dict(
            next_logits=next_mixed,
            prev_logits=prev_mixed,
            retain_logits=self.retain_head(h[:-2]),
            jump_logits=self.jump_head(p[:-2, :-2]).squeeze(-1),
            text_logits=enc['text_logits'],
            vis_logits=enc['vis_logits'],
            local_next_logits=local_next,
            local_prev_logits=local_prev,
            far_next_logits=far_next,
            far_prev_logits=far_prev,
            next_gate_logits=gate_next,
            prev_gate_logits=gate_prev,
            same_block_logits=same,
            entry_logits=boundary[:, 0],
            exit_logits=boundary[:, 1],
        )
