// Pixel-center border tracing and closed-contour simplification. The simplification
// follows OpenCV 4.11 approxPolyDP (see OpenCV attribution in NOTICE).

// Starting with the west neighbor makes the first exterior walk head south.
const DIRECTIONS = [[-1, 0], [-1, 1], [0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1]];

export function contourForLabel(labels, width, height, id, start) {
  let x = start % width;
  let y = Math.floor(start / width);
  let back = 0;
  let firstNext = -1;
  const chain = [];
  for (;;) {
    let found = false;
    for (let step = 0; step < 8; step++) {
      const direction = (back + step) % 8;
      const [dx, dy] = DIRECTIONS[direction];
      const nx = x + dx, ny = y + dy;
      if (nx < 0 || nx >= width || ny < 0 || ny >= height || labels[ny * width + nx] !== id) continue;
      const next = ny * width + nx;
      if (chain.length === 0) firstNext = next;
      else if (y * width + x === start && next === firstNext) return compressChain(chain);
      chain.push([x, y, direction]);
      // The preceding scanned site becomes the backtrack neighbor at the new position.
      const [px, py] = DIRECTIONS[(direction + 7) % 8];
      back = DIRECTIONS.findIndex(([bx, by]) => bx === px - dx && by === py - dy);
      x = nx;
      y = ny;
      found = true;
      break;
    }
    if (!found) return [[x, y]];
  }
}

function compressChain(chain) {
  return chain.filter(([, , direction], i) => direction !== chain[(i + chain.length - 1) % chain.length][2])
    .map(([x, y]) => [x, y]);
}

const f = Math.fround;

export function approximateContour(points) {
  const n = points.length;
  let perimeter = 0;
  for (let i = 0; i < n; i++) {
    const [x, y] = points[i], [nx, ny] = points[(i + 1) % n];
    perimeter += f(Math.sqrt((nx - x) ** 2 + (ny - y) ** 2));
  }
  const epsilon2 = (0.002 * perimeter) ** 2;

  let start = 0, farthest = 0, distance2 = 0;
  for (let attempt = 0; attempt < 3; attempt++) {
    start = farthest;
    distance2 = 0;
    for (let step = 1; step < n; step++) {
      const index = (start + step) % n;
      const dx = points[index][0] - points[start][0], dy = points[index][1] - points[start][1];
      const d = dx * dx + dy * dy;
      if (d > distance2) {
        farthest = index;
        distance2 = d;
      }
    }
  }
  if (distance2 <= epsilon2) return [points[start]];

  const stack = [[farthest, start], [start, farthest]];
  const result = [];
  while (stack.length) {
    const [begin, end] = stack.pop();
    const [x0, y0] = points[begin];
    const dx = points[end][0] - x0, dy = points[end][1] - y0;
    let max = 0, split = begin;
    for (let i = (begin + 1) % n; i !== end; i = (i + 1) % n) {
      const [x, y] = points[i];
      const cross = Math.abs((y - y0) * dx - (x - x0) * dy);
      if (cross > max) {
        max = cross;
        split = i;
      }
    }
    if (max * max <= epsilon2 * (dx * dx + dy * dy)) result.push(points[begin]);
    else stack.push([split, end], [begin, split]);
  }

  // The final pass removes vertices on nearly straight diagonals.
  const count = result.length;
  let write = 0, pos = 1, length = count;
  let [ax, ay] = result[count - 1], [bx, by] = result[0];
  for (let i = 0; i < count && length > 2; i++) {
    const [cx, cy] = result[pos];
    pos = (pos + 1) % count;
    const dx = cx - ax, dy = cy - ay;
    const cross = (bx - ax) * dy - (by - ay) * dx;
    const dot = (bx - ax) * (cx - bx) + (by - ay) * (cy - by);
    if (cross * cross <= 0.5 * epsilon2 * (dx * dx + dy * dy) && dx && dy && dot >= 0) {
      result[write] = [ax, ay] = [cx, cy];
      [bx, by] = result[pos];
      pos = (pos + 1) % count;
      length--;
      i++;
    } else {
      result[write] = [ax, ay] = [bx, by];
      [bx, by] = [cx, cy];
    }
    write = (write + 1) % count;
  }
  return result.slice(0, length);
}
