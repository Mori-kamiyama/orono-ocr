// Rotating calipers and float32 corner reconstruction following OpenCV 4.11
// minAreaRect and RotatedRect::points (see OpenCV attribution in NOTICE).

const f = Math.fround;
const mul = (a, b) => f(a * b);
const sum = (a, b) => f(a + b);
const sub = (a, b) => f(a - b);
const edge = (a, b) => [sub(b[0], a[0]), sub(b[1], a[1])];
// OpenCV's float32 caliper arithmetic contracts the leading product on ARM.
const dot = (a, b) => f(a[0] * b[0] + mul(a[1], b[1]));
const differenceOfProducts = (a, b, c, d) => f(a * b - mul(c, d));
const norm = ([x, y]) => f(Math.sqrt(sum(mul(x, x), mul(y, y))));
const cross = ([ax, ay], [bx, by]) => ax * by - ay * bx;

function hull(points) {
  const indices = points.map((_, i) => i).sort((a, b) =>
    points[a][0] - points[b][0] || points[a][1] - points[b][1] || a - b);
  const side = (order) => {
    const boundary = [];
    for (const i of order) {
      while (boundary.length >= 2) {
        const a = points[boundary.at(-2)], b = points[boundary.at(-1)];
        if (cross(edge(a, b), edge(a, points[i])) > 0) break;
        boundary.pop();
      }
      boundary.push(i);
    }
    boundary.pop();
    return boundary;
  };
  const ascending = side(indices);
  const descending = side(indices.reverse());
  if (ascending.length + descending.length < 3) return [points[indices[0]], points[indices.at(-1)]];
  const order = descending.concat(ascending);

  // cv::convexHull rotates a contour-ordered hull if its indices can be made monotone.
  let increasing = 0, first = 0, last = 0;
  for (let i = 0; i < order.length; i++) {
    increasing += Number(order[i] < order[(i + 1) % order.length]);
    if (order[i] < order[first]) first = i;
    if (order[i] > order[last]) last = i;
  }
  const start = increasing === order.length - 1 ? first : increasing === 1 ? last : 0;
  return order.slice(start).concat(order.slice(0, start)).map((i) => points[i]);
}

function rotateForSide([x, y], side) {
  switch (side) {
    case 1: return [y, -x];
    case 2: return [-x, -y];
    case 3: return [-y, x];
    default: return [x, y];
  }
}

function minAreaFrame(points) {
  const n = points.length;
  const vectors = points.map((p, i) => edge(p, points[(i + 1) % n]));
  const inverseLengths = vectors.map(([x, y]) => f(1 / Math.sqrt(x * x + y * y)));
  const sides = [0, 0, 0, 0];
  for (let i = 1; i < n; i++) {
    const [x, y] = points[i];
    if (y < points[sides[0]][1]) sides[0] = i;
    if (x > points[sides[1]][0]) sides[1] = i;
    if (y > points[sides[2]][1]) sides[2] = i;
    if (x < points[sides[3]][0]) sides[3] = i;
  }
  let best;
  for (let step = 0; step < n; step++) {
    const rotated = sides.map((i, side) => rotateForSide(vectors[i], side));
    let side = 0;
    for (let i = 1; i < 4; i++) {
      if (dot(rotateForSide(rotated[i], 1), rotated[side]) < 0) side = i;
    }
    const i = sides[side];
    const horizontal = rotated[side].map((d) => mul(d, inverseLengths[i]));
    const vertical = [-horizontal[1], horizontal[0]];
    sides[side] = (i + 1) % n;
    const width = dot(edge(points[sides[3]], points[sides[1]]), horizontal);
    const height = dot(edge(points[sides[0]], points[sides[2]]), vertical);
    const area = mul(width, height);
    if (best === undefined || area <= best.area) {
      best = { horizontal, vertical, width, height, area, left: points[sides[3]], bottom: points[sides[0]] };
    }
  }
  const { horizontal: [a, b], vertical: [c, d], width, height, left, bottom } = best;
  const p = dot([a, b], left), q = dot([c, d], bottom);
  const inverse = f(1 / differenceOfProducts(a, d, c, b));
  const cx = mul(differenceOfProducts(p, d, q, b), inverse);
  const cy = mul(differenceOfProducts(a, q, c, p), inverse);
  const u = [mul(a, width), mul(b, width)], v = [mul(c, height), mul(d, height)];
  const center = [sum(cx, mul(sum(u[0], v[0]), 0.5)), sum(cy, mul(sum(u[1], v[1]), 0.5))];
  const w = f(Math.sqrt(u[0] ** 2 + u[1] ** 2));
  const h = f(Math.sqrt(v[0] ** 2 + v[1] ** 2));
  const angle = f(mul(f(Math.atan2(u[1], u[0])), 180) / Math.PI) * Math.PI / 180;
  return { center, w, h, angle };
}

function boxPoints({ center: [x, y], w, h, angle }) {
  const a = mul(f(Math.sin(angle)), 0.5), b = mul(f(Math.cos(angle)), 0.5);
  const p = [f(f(x - a * h) - b * w), f(f(y + b * h) - a * w)];
  const q = [f(f(x + a * h) - b * w), f(f(y - b * h) - a * w)];
  return [p, q, [sub(mul(2, x), p[0]), sub(mul(2, y), p[1])],
    [sub(mul(2, x), q[0]), sub(mul(2, y), q[1])]];
}

export function canvasQuad({ polygon, x0, y0, x1, y1 }) {
  const boundary = hull(polygon);
  const frame = boundary.length > 2 ? minAreaFrame(boundary) : null;
  if (!frame || Math.min(frame.w, frame.h) <= 0) return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]];

  const quad = boxPoints(frame);
  const center = [0, 1].map((axis) => mul(quad.reduce((v, p) => sum(v, p[axis]), 0), 0.25));
  const angle = ([x, y]) => Math.atan2(sub(y, center[1]), sub(x, center[0]));
  quad.sort((a, b) => angle(a) - angle(b));

  let start = 0, rightness = -Infinity;
  for (let i = 0; i < 4; i++) {
    const vector = edge(quad[i], quad[(i + 1) % 4]);
    const score = f(vector[0] / Math.max(norm(vector), 1e-8));
    if (score > rightness) {
      rightness = score;
      start = i;
    }
  }
  return quad.slice(start).concat(quad.slice(0, start));
}

export function pageDetection(box, { scaleX, scaleY }, width, height) {
  const canvas = canvasQuad(box);
  const horizontal = norm(edge(canvas[0], canvas[3])) < norm(edge(canvas[0], canvas[1]));
  const invX = f(1 / f(scaleX)), invY = f(1 / f(scaleY));
  const quad = canvas.map(([x, y]) => [
    f(Math.min(width - 1, Math.max(0, f(x * invX)))),
    f(Math.min(height - 1, Math.max(0, f(y * invY)))),
  ]);
  let doubleArea = 0;
  for (let i = 0; i < 4; i++) doubleArea += cross(quad[i], quad[(i + 1) % 4]);
  if (Math.abs(doubleArea) < 2) return null;
  return { quad, orientation: horizontal ? "horizontal" : "vertical" };
}
