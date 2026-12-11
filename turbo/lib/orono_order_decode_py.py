"""Koruri Gold5 learned reading order for the Python distribution runtime.

This CPU ONNX stage is a port of the research geometry/text
preprocessing and deterministic max-regret decoder. It consumes the Koume
visual context exposed by the fused detector ONNX graph.
"""

from __future__ import annotations

import heapq

import math

import numpy as np

def _matrix(values):
    values = np.require(values, dtype=np.float64, requirements=['C', 'A'])
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not len(values):
        raise ValueError('expected a square pointer matrix')
    if np.isnan(values).any() or np.isposinf(values).any():
        raise ValueError('scores must be finite or -inf')
    return values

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
