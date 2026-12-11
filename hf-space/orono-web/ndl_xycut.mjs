// Copyright (c) 2023, National Diet Library, Japan
// Licensed under CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
// JavaScript adaptation of NDLOCR-Lite block_xy_cut.py (see NOTICE).
// Uses a summed-area table for the same binary occupancy projections.

export const READING_ORDER = Object.freeze({
  name: "NDLOCR-Lite block XY-cut",
  version: "d001dad2013ceabb5736ff8d637474e443eb73c2",
  backend: "rule",
  source_sha256: "5c5790d0a85beff5c1a1246e0369daa9a15a12f50e312f1e9b0e332d74b34f94",
});

function normalize(boxes) {
  let xMin = Infinity, yMin = Infinity, xMax = 0, yMax = 0;
  for (const [x0, y0, x1, y1] of boxes) {
    xMin = Math.min(xMin, x0);
    yMin = Math.min(yMin, y0);
    xMax = Math.max(xMax, x1);
    yMax = Math.max(yMax, y1);
  }
  const width = xMax - xMin;
  const height = yMax - yMin;
  const grid = 100 * Math.sqrt(boxes.length);
  const xGrid = width < height ? grid : grid * (width / height);
  const yGrid = height < width ? grid : grid * (height / width);
  const x = (value) => Math.floor((value - xMin) * xGrid / width);
  const y = (value) => Math.floor((value - yMin) * yGrid / height);
  return boxes.map(([x0, y0, x1, y1]) => [x(x0), y(y0), x(x1), y(y1)]);
}

function makeOccupancy(boxes, width, height) {
  const stride = width + 1;
  const table = new Uint32Array(stride * (height + 1));
  for (const [x0, y0, x1, y1] of boxes) {
    for (let y = y0; y < y1; y++) {
      const row = (y + 1) * stride + 1;
      table.fill(1, row + x0, row + x1);
    }
  }
  for (let y = 1; y <= height; y++) {
    const row = y * stride;
    let sum = 0;
    for (let x = 1; x <= width; x++) {
      sum += table[row + x];
      table[row + x] = sum + table[row + x - stride];
    }
  }
  return (x0, y0, x1, y1) =>
    table[y1 * stride + x1] - table[y1 * stride + x0]
    - table[y0 * stride + x1] + table[y0 * stride + x0];
}

function minSpan(from, to, projection) {
  if (to - from === 1) return { start: from, end: to, value: projection(from) };
  let min = Infinity, max = 0;
  let start = from, end = from, runStart = from;
  for (let i = from; i < to; i++) {
    const count = projection(i);
    max = Math.max(max, count);
    if (count < min) {
      min = count;
      start = end = runStart = i;
    }
    if (count !== min) {
      runStart = i + 1;
    } else if (i + 1 - runStart > end - start) {
      start = runStart;
      end = i + 1;
    }
  }
  return { start, end, value: max ? -min / max : 0 };
}

function partition(coords, area, leaves) {
  const node = { coords, children: [], indices: [] };
  const [x0, y0, x1, y1] = coords;
  const x = minSpan(x0, x1, (i) => area(i, y0, i + 1, y1));
  const y = minSpan(y0, y1, (i) => area(x0, i, x1, i + 1));
  if (x.end - x.start !== x1 - x0 || y.end - y.start !== y1 - y0) {
    const splitX = y.value < x.value ||
      (x.value === y.value && x.end - x.start >= y.end - y.start);
    const { start, end } = splitX ? x : y;
    const [from, to] = splitX ? [x0, x1] : [y0, y1];
    for (const [lo, hi] of [[from, start], [start, end], [end, to]]) {
      if (lo < hi && hi - lo < to - from) {
        const child = splitX ? [lo, y0, hi, y1] : [x0, lo, x1, hi];
        node.children.push(partition(child, area, leaves));
      }
    }
  }
  if (!node.children.length) leaves.push(node);
  return node;
}

function assignmentScore([x0, y0, x1, y1], [lx0, ly0, lx1, ly1]) {
  const intersection = Math.max(0, Math.min(x1, lx1) - Math.max(x0, lx0) + 1) *
    Math.max(0, Math.min(y1, ly1) - Math.max(y0, ly0) + 1);
  // Preserve upstream's two cross-box area terms and inclusive pixel convention.
  const denom = (x1 - lx0 + 1) * (y1 - ly0 + 1) +
    (lx1 - x0 + 1) * (ly1 - y0 + 1) - intersection;
  return intersection / denom;
}

function sortNodes(node, boxes) {
  let count = node.indices.length;
  let vertical = 0;
  if (count) {
    for (const index of node.indices) {
      const [x0, y0, x1, y1] = boxes[index];
      vertical += Number(x1 - x0 < y1 - y0);
    }
    node.indices.sort((a, b) => {
      const [ax, ay] = boxes[a], [bx, by] = boxes[b];
      // The pinned Python leaf comparator uses the truthy is_vertical method object.
      return bx - ax || ay - by;
    });
  } else {
    for (const child of node.children) {
      const [childCount, childVertical] = sortNodes(child, boxes);
      count += childCount;
      vertical += childVertical;
    }
    const [, top, , bottom] = node.coords;
    if (count < vertical * 2 && node.children.every(({ coords }) => coords[1] === top && coords[3] === bottom)) {
      node.children.reverse();
    }
  }
  return [count, vertical];
}

function readIds(node, sortedLines, ids) {
  for (const index of node.indices) ids.push(sortedLines[index].id);
  for (const child of node.children) readIds(child, sortedLines, ids);
}

/** Return line IDs in NDLOCR-Lite order, using Orono's float32 quad-to-box adapter. */
export function sortNdlReadingOrder(lines, width, height) {
  if (lines.length <= 1) return lines.map(({ id }) => id);
  const sorted = [...lines].sort((a, b) => (a.id < b.id ? -1 : Number(a.id > b.id)));
  const boxes = normalize(sorted.map(({ quad }) => {
    const xs = quad.map(([x]) => Math.fround(x));
    const ys = quad.map(([, y]) => Math.fround(y));
    const x0 = Math.max(0, Math.floor(Math.min(...xs)));
    const y0 = Math.max(0, Math.floor(Math.min(...ys)));
    const x1 = Math.max(x0 + 1, Math.min(width, Math.ceil(Math.max(...xs))));
    const y1 = Math.max(y0 + 1, Math.min(height, Math.ceil(Math.max(...ys))));
    return [x0, y0, x1, y1];
  }));
  let meshWidth = 0, meshHeight = 0;
  for (const [, , x1, y1] of boxes) {
    meshWidth = Math.max(meshWidth, x1 + 1);
    meshHeight = Math.max(meshHeight, y1 + 1);
  }
  const leaves = [];
  const root = partition([0, 0, meshWidth, meshHeight], makeOccupancy(boxes, meshWidth, meshHeight), leaves);
  for (const [index, box] of boxes.entries()) {
    let best = leaves[0], bestScore = -Infinity;
    for (const leaf of leaves) {
      const score = assignmentScore(box, leaf.coords);
      if (score > bestScore) {
        best = leaf;
        bestScore = score;
      }
    }
    best.indices.push(index);
  }
  sortNodes(root, boxes);
  const ids = [];
  readIds(root, sorted, ids);
  return ids;
}
