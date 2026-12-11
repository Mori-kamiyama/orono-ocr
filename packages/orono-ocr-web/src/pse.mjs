// Progressive scale expansion with the standalone Python detector's FIFO rules.
import { approximateContour, contourForLabel } from "./contour.mjs";

function coreLabels(full, core, width, height, threshold, minArea) {
  const labels = new Int32Array(full.length);
  const queue = new Int32Array(full.length);
  const seeded = new Uint8Array(full.length);
  let count = 0;
  for (let i = 0; i < full.length; i++) {
    if (seeded[i] || !(core[i] > threshold && full[i] > threshold)) continue;
    seeded[i] = 1;
    queue[0] = i;
    let tail = 1;
    for (let head = 0; head < tail; head++) {
      const p = queue[head];
      for (const q of neighbors(p, width, height)) {
        if (seeded[q] || !(core[q] > threshold && full[q] > threshold)) continue;
        seeded[q] = 1;
        queue[tail++] = q;
      }
    }
    if (tail >= minArea) {
      count++;
      for (let j = 0; j < tail; j++) labels[queue[j]] = count;
    }
  }
  return { labels, count, queue };
}

function* neighbors(p, width, height) {
  const column = p % width;
  if (p >= width) yield p - width;
  if (p < width * (height - 1)) yield p + width;
  if (column > 0) yield p - 1;
  if (column + 1 < width) yield p + 1;
}

export function expandLabels(full, core, width, height, { threshold = 0.5, minArea = 8 } = {}) {
  const { labels, count, queue } = coreLabels(full, core, width, height, threshold, minArea);
  let lastX = -1, lastY = -1, tail = 0;
  for (let p = 0; p < full.length; p++) {
    if (full[p] > threshold) {
      lastX = Math.max(lastX, p % width);
      lastY = Math.floor(p / width);
    }
    // Python enqueues only boundary seeds. Including the others in the initial
    // raster scan gives the same traversal since these seeds cannot claim pixels.
    if (labels[p]) queue[tail++] = p;
  }

  for (let head = 0; head < tail; head++) {
    const p = queue[head];
    const x = p % width;
    // The Python implementation trims empty right and bottom margins first.
    if (p >= width && !labels[p - width] && full[p - width] > threshold) {
      labels[p - width] = labels[p]; queue[tail++] = p - width;
    }
    if (p < lastY * width && !labels[p + width] && full[p + width] > threshold) {
      labels[p + width] = labels[p]; queue[tail++] = p + width;
    }
    if (x > 0 && !labels[p - 1] && full[p - 1] > threshold) {
      labels[p - 1] = labels[p]; queue[tail++] = p - 1;
    }
    if (x < lastX && !labels[p + 1] && full[p + 1] > threshold) {
      labels[p + 1] = labels[p]; queue[tail++] = p + 1;
    }
  }
  return { labels, count };
}

export function expandPse(fullProb, coreProb, width, height, opts = {}) {
  const regions = expandLabels(fullProb, coreProb, width, height, opts);
  return traceRegions(regions, fullProb, width, height, opts.scoreThreshold ?? 0.85);
}

export function expandDetectorLogits(logits, valid, width, height, scoreThreshold) {
  const size = width * height;
  const full = new Uint8Array(size), core = new Uint8Array(size);
  const probabilities = new Float32Array(size);
  const f = Math.fround;
  for (let i = 0; i < size; i++) {
    if (!valid[i] || !(logits[i] > 0)) continue;
    full[i] = 1;
    core[i] = Number(logits[i + size] > 0);
    probabilities[i] = f(1 / f(1 + f(Math.exp(-logits[i]))));
  }
  return traceRegions(expandLabels(full, core, width, height), probabilities, width, height, scoreThreshold);
}

function traceRegions({ labels, count }, fullProb, width, height, scoreThreshold) {
  const sizes = new Int32Array(count + 1);
  const first = new Int32Array(count + 1);
  const scoreSums = new Float64Array(count + 1);

  for (let p = 0; p < labels.length; p++) {
    const id = labels[p];
    if (!id) continue;
    if (sizes[id]++ === 0) first[id] = p;
    scoreSums[id] += fullProb[p];
  }

  const out = [];
  for (let id = 1; id <= count; id++) {
    const score = Math.fround(scoreSums[id] / sizes[id]);
    if (score < scoreThreshold) continue;
    const points = contourForLabel(labels, width, height, id, first[id]);
    if (points.length < 3) continue;
    const polygon = approximateContour(points);
    if (polygon.length < 3) continue;
    let x0 = width, y0 = height, x1 = -1, y1 = -1;
    for (const [x, y] of polygon) {
      x0 = Math.min(x0, x);
      y0 = Math.min(y0, y);
      x1 = Math.max(x1, x);
      y1 = Math.max(y1, y);
    }
    if (Math.min(x1 - x0, y1 - y0) < 2) continue;
    const orientation = y1 - y0 >= x1 - x0 ? "vertical" : "horizontal";
    out.push({ id, x0, y0, x1, y1, polygon, area: sizes[id], score, orientation });
  }
  return out;
}
