/** 8-bit perspective rectification, frame padding, and CTC decoding. */
export const SHORT_SIDE = 64;
export const FRAME = 16;

/** Python 3 round(): half to even. */
function pyRound(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

/**
 * Decode CTC logits (row-major Float32Array [T, V]) with blank index 0.
 * @param {Float32Array} logits
 * @param {number} timeSteps
 * @param {number} vocabSize
 * @param {string[]} vocab  Length vocabSize (index 0 = CTC blank)
 */
export function ctcGreedyDecode(logits, timeSteps, vocabSize, vocab) {
  let prev = 0;
  let out = "";
  for (let t = 0; t < timeSteps; t++) {
    const base = t * vocabSize;
    let bestIdx = 0;
    let bestVal = logits[base];
    for (let v = 1; v < vocabSize; v++) {
      const val = logits[base + v];
      if (val > bestVal) {
        bestVal = val;
        bestIdx = v;
      }
    }
    if (bestIdx !== 0 && bestIdx !== prev) {
      const ch = vocab[bestIdx];
      if (ch !== undefined) out += ch;
    }
    prev = bestIdx;
  }
  return out;
}

/** cv2.cvtColor(BGR2GRAY) on RGBA ImageData -> Uint8Array [h*w] (15-bit BT.601 coefficients). */
export function toGray(rgba, width, height) {
  const gray = new Uint8Array(width * height);
  for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
    gray[i] = (9798 * rgba[p] + 19235 * rgba[p + 1] + 3735 * rgba[p + 2] + 16384) >> 15;
  }
  return gray;
}

const f = Math.fround;
const INTER_TAB = 32;

function length(a, b) {
  const x = f(b[0] - a[0]), y = f(b[1] - a[1]);
  return f(Math.sqrt(f(f(x * x) + f(y * y))));
}

// A compensated product plus sum gives the single rounding used by OpenCV's
// fused multiply-add. The inputs here are bounded image coordinates or homographies.
function mulAdd(a, b, c) {
  const product = a * b;
  const sum = product + c;
  const carry = sum - product;
  const sumError = (product - (sum - carry)) + (c - carry);
  const splitA = a * 134217729, splitB = b * 134217729;
  const highA = splitA - (splitA - a), highB = splitB - (splitB - b);
  const lowA = a - highA, lowB = b - highB;
  const productError = (((highA * highB - product) + highA * lowB) + lowA * highB) + lowA * lowB;
  return sum + (sumError + productError);
}

function solve(matrix, rhs) {
  for (let i = 0; i < rhs.length; i++) {
    let pivot = i;
    for (let j = i + 1; j < rhs.length; j++) {
      if (Math.abs(matrix[j][i]) > Math.abs(matrix[pivot][i])) pivot = j;
    }
    if (Math.abs(matrix[pivot][i]) < Number.EPSILON * 100) return null;
    [matrix[i], matrix[pivot]] = [matrix[pivot], matrix[i]];
    [rhs[i], rhs[pivot]] = [rhs[pivot], rhs[i]];
    const inverse = -1 / matrix[i][i];
    for (let j = i + 1; j < rhs.length; j++) {
      const alpha = matrix[j][i] * inverse;
      for (let k = i + 1; k < rhs.length; k++) matrix[j][k] = mulAdd(alpha, matrix[i][k], matrix[j][k]);
      rhs[j] = mulAdd(alpha, rhs[i], rhs[j]);
    }
  }
  for (let i = rhs.length - 1; i >= 0; i--) {
    for (let k = i + 1; k < rhs.length; k++) rhs[i] = mulAdd(-matrix[i][k], rhs[k], rhs[i]);
    rhs[i] /= matrix[i][i];
  }
  return rhs;
}

function projectiveMap(quad, width, height) {
  // OpenCV first solves the forward map. Point2f products in its
  // system are rounded to float32 before promotion to the double matrix.
  const us = [0, width - 1, width - 1, 0], vs = [0, 0, height - 1, height - 1];
  const horizontal = quad.map(([x, y], i) => [x, y, 1, 0, 0, 0, f(-x * us[i]), f(-y * us[i])]);
  const vertical = quad.map(([x, y], i) => [0, 0, 0, x, y, 1, f(-x * vs[i]), f(-y * vs[i])]);
  const forward = solve(horizontal.concat(vertical), us.concat(vs));
  if (forward === null) return Array(9).fill(0);

  const [a, b, c, d, e, f0, g, h] = forward;
  const cofactors = [
    mulAdd(-f0, h, e), mulAdd(c, h, -b), mulAdd(b, f0, -c * e),
    mulAdd(f0, g, -d), mulAdd(-c, g, a), mulAdd(c, d, -a * f0),
    mulAdd(d, h, -e * g), mulAdd(b, g, -a * h), mulAdd(a, e, -b * d),
  ];
  const determinant = mulAdd(c, cofactors[6], mulAdd(a, cofactors[0], b * cofactors[3]));
  const inverseDeterminant = determinant ? 1 / determinant : 0;
  return cofactors.map((value) => value * inverseDeterminant);
}

function bilinearFixed(gray, width, height, sx, sy) {
  const fx = sx & 31, fy = sy & 31;
  const x = Math.floor(sx / 32), y = Math.floor(sy / 32);
  const read = (xx, yy) => xx < 0 || xx >= width || yy < 0 || yy >= height ? 255 : gray[yy * width + xx];
  const dx = 32 - fx, dy = 32 - fy;
  return (read(x, y) * dx * dy + read(x + 1, y) * fx * dy +
    read(x, y + 1) * dx * fy + read(x + 1, y + 1) * fx * fy + 512) >> 10;
}

/** Warp and pad one grayscale crop to the recognizer's directional, 16-pixel bucket. */
export function rectifyLineTensor(gray, width, height, quad, orientation) {
  const [a, b, c, d] = quad;
  const w = f(f(length(a, b) + length(d, c)) / 2);
  const h = f(f(length(a, d) + length(b, c)) / 2);
  const vertical = orientation === "vertical";
  const scale = f(SHORT_SIDE / Math.max(1e-6, vertical ? w : h));
  const cw = Math.max(2, pyRound(f(w * scale)));
  const ch = Math.max(2, pyRound(f(h * scale)));
  const frames = Math.ceil((vertical ? ch : cw) / FRAME);
  const dstW = vertical ? SHORT_SIDE : frames * FRAME;
  const dstH = vertical ? frames * FRAME : SHORT_SIDE;
  const data = new Float32Array(dstH * dstW);

  const [ax, bx, cx, ay, by, cy, gx, gy, gz] = projectiveMap(quad, cw, ch);
  // OpenCV's perspective warp computes a new origin per 1,024-pixel tile.
  const tileWidth = Math.min(Math.floor(1024 / Math.min(16, ch)), cw);
  const nearTie = (v) => Math.abs(v - Math.floor(v) - 0.5) < 1e-8;
  for (let y = 0; y < Math.min(ch, dstH); y++) {
    for (let origin = 0; origin < Math.min(cw, dstW); origin += tileWidth) {
      const baseX = mulAdd(ax, origin, bx * y) + cx;
      const baseY = mulAdd(ay, origin, by * y) + cy;
      const baseW = mulAdd(gx, origin, gy * y) + gz;
      const limit = Math.min(tileWidth, Math.min(cw, dstW) - origin);
      for (let x = 0; x < limit; x++) {
        const denominator = gx * x + baseW;
        const wInv = denominator ? INTER_TAB / denominator : 0;
        let xx = (ax * x + baseX) * wInv, yy = (ay * x + baseY) * wInv;
        if (nearTie(xx) || nearTie(yy)) {
          const w = mulAdd(gx, x, baseW);
          const factor = w ? INTER_TAB / w : 0;
          xx = mulAdd(ax, x, baseX) * factor;
          yy = mulAdd(ay, x, baseY) * factor;
        }
        const pixel = bilinearFixed(gray, width, height, pyRound(xx), pyRound(yy));
        data[y * dstW + origin + x] = 1 - f(pixel / 255);
      }
    }
  }
  return { data, dims: [1, 1, dstH, dstW], frames };
}

/**
 * Backward-compatible helper: treat the whole RGBA crop as the line (its corners are the quad).
 * @param {Uint8ClampedArray} rgba
 * @param {number} srcW
 * @param {number} srcH
 * @param {'vertical'|'horizontal'} orientation
 */
export function prepareLineTensor(rgba, srcW, srcH, orientation) {
  const gray = toGray(rgba, srcW, srcH);
  const quad = [[0, 0], [srcW - 1, 0], [srcW - 1, srcH - 1], [0, srcH - 1]];
  const { data, dims } = rectifyLineTensor(gray, srcW, srcH, quad, orientation);
  return { data, dims };
}
