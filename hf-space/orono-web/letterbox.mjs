/**
 * Detector input: 1024px letterbox + ImageNet normalization + validity mask, matching the Python reference
 * (`orono_pages.letterbox/normalize`, `fast_det.GpuLetterbox`, `fast_det.letterbox_geometry`):
 *   - scale = size / max(h, w), (nw, nh) = round(w*scale), round(h*scale) (Python round: half to even)
 *   - resize with cv2.INTER_AREA, content at the top-left
 *   - padding is white (255) *before* normalization, so padded pixels become (1 - mean) / std
 *   - validity uses a nearest-neighbor affine warp (bool, [1, size, size])
 */

export const IMAGENET_MEAN = [0.485, 0.456, 0.406];
export const IMAGENET_STD = [0.229, 0.224, 0.225];

/** Python 3 round(): half to even. */
export function pyRound(v) {
  const f = Math.floor(v);
  const d = v - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function letterboxGeometry(height, width, size) {
  const scale = size / Math.max(height, width);
  const nh = Math.max(1, pyRound(height * scale));
  const nw = Math.max(1, pyRound(width * scale));
  return { nh, nw, scaleX: nw / width, scaleY: nh / height };
}

/**
 * Per-destination coverage taps for OpenCV's area downsampling. */
function axisTaps(srcSize, dstSize) {
  const scale = 1 / (dstSize / srcSize);
  const taps = [];
  for (let d = 0; d < dstSize; d++) {
    const fs1 = d * scale;
    const fs2 = fs1 + scale;
    const cell = Math.min(scale, srcSize - fs1);
    let s1 = Math.ceil(fs1);
    let s2 = Math.floor(fs2);
    s2 = Math.min(s2, srcSize - 1);
    s1 = Math.min(s1, s2);
    const t = [];
    if (s1 - fs1 > 1e-3) t.push([s1 - 1, (s1 - fs1) / cell]);
    for (let s = s1; s < s2; s++) t.push([s, 1 / cell]);
    if (fs2 - s2 > 1e-3) t.push([s2, Math.min(Math.min(fs2 - s2, 1), cell) / cell]);
    taps.push(t);
  }
  return taps;
}

function resizeIntegerArea(rgba, width, nw, nh, sx, sy) {
  const out = new Uint8Array(nw * nh * 3);
  for (let y = 0; y < nh; y++) {
    for (let x = 0; x < nw; x++) {
      for (let c = 0; c < 3; c++) {
        let sum = 0;
        for (let dy = 0; dy < sy; dy++) {
          for (let dx = 0; dx < sx; dx++) {
            sum += rgba[((y * sy + dy) * width + x * sx + dx) * 4 + c];
          }
        }
        // The 2x2 RGB specialization rounds half up.
        out[(y * nw + x) * 3 + c] = sx === 2 && sy === 2 ? (sum + 2) >> 2 : pyRound(Math.fround(sum * Math.fround(1 / (sx * sy))));
      }
    }
  }
  return out;
}

function linearAreaTaps(source, target) {
  const inv = target / source;
  return Array.from({ length: target }, (_, d) => {
    const s = Math.min(source - 1, Math.floor(d * (1 / inv)));
    let f = Math.fround(d + 1 - (s + 1) * inv);
    f = f > 0 && s + 1 < source ? f - Math.floor(f) : 0;
    return [s, Math.min(source - 1, s + 1), pyRound(Math.fround(1 - f) * 2048), pyRound(f * 2048)];
  });
}

function resizeLinearArea(rgba, width, height, nw, nh) {
  const tx = linearAreaTaps(width, nw);
  const ty = linearAreaTaps(height, nh);
  const out = new Uint8Array(nw * nh * 3);
  for (let y = 0; y < nh; y++) {
    const [y0, y1, wy0, wy1] = ty[y];
    for (let x = 0; x < nw; x++) {
      const [x0, x1, wx0, wx1] = tx[x];
      for (let c = 0; c < 3; c++) {
        const a = rgba[(y0 * width + x0) * 4 + c] * wx0 + rgba[(y0 * width + x1) * 4 + c] * wx1;
        const b = rgba[(y1 * width + x0) * 4 + c] * wx0 + rgba[(y1 * width + x1) * 4 + c] * wx1;
        out[(y * nw + x) * 3 + c] = (((wy0 * (a >> 4)) >> 16) + ((wy1 * (b >> 4)) >> 16) + 2) >> 2;
      }
    }
  }
  return out;
}

/** RGBA ImageData to RGB with the 8-bit cv2.INTER_AREA branches. */
export function resizeAreaRGB(rgba, width, height, nw, nh) {
  if (nw > width || nh > height) return resizeLinearArea(rgba, width, height, nw, nh);
  if (width % nw === 0 && height % nh === 0) return resizeIntegerArea(rgba, width, nw, nh, width / nw, height / nh);
  const tx = axisTaps(width, nw);
  const ty = axisTaps(height, nh);
  const stride = nw * 3;
  const horiz = new Float32Array(height * stride);
  const f = Math.fround;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < nw; x++) {
      const offset = y * stride + x * 3;
      for (const [sx, weight] of tx[x]) {
        const a = (y * width + sx) * 4;
        const w = f(weight);
        horiz[offset] += rgba[a] * w;
        horiz[offset + 1] += rgba[a + 1] * w;
        horiz[offset + 2] += rgba[a + 2] * w;
      }
    }
  }
  const out = new Uint8Array(nh * stride);
  const row = new Float32Array(stride);
  for (let y = 0; y < nh; y++) {
    row.fill(0);
    for (const [sy, weight] of ty[y]) {
      const w = f(weight), offset = sy * stride;
      for (let x = 0; x < stride; x++) row[x] += f(horiz[offset + x] * w);
    }
    for (let x = 0; x < stride; x++) out[y * stride + x] = pyRound(row[x]);
  }
  return out;
}

/** The uint8 RGB letterbox canvas (white padding) and its geometry. */
export function letterboxCanvas(imageData, size = 1024) {
  const { width, height, data } = imageData;
  const g = letterboxGeometry(height, width, size);
  const small = resizeAreaRGB(data, width, height, g.nw, g.nh);
  const canvas = new Uint8Array(size * size * 3).fill(255);
  for (let y = 0; y < g.nh; y++) {
    canvas.set(small.subarray(y * g.nw * 3, (y + 1) * g.nw * 3), y * size * 3);
  }
  return { canvas, ...g };
}

/**
 * Detector tensors: x = float32 [1,3,size,size] (RGB, ImageNet-normalized, CHW), valid = uint8 [1,size,size]
 * (use as an ort `bool` tensor).
 */
export function buildDetectorInputs(imageData, size = 1024) {
  const { canvas, nh, nw, scaleX, scaleY } = letterboxCanvas(imageData, size);
  const f = Math.fround;
  const table = IMAGENET_MEAN.map((mean, c) => Float32Array.from({ length: 256 }, (_, v) =>
    f(f(f(v / 255) - f(mean)) / f(IMAGENET_STD[c]))));
  const plane = size * size;
  const x = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i++) {
    for (let c = 0; c < 3; c++) {
      x[c * plane + i] = table[c][canvas[i * 3 + c]];
    }
  }
  const valid = new Uint8Array(plane);
  // warpAffine INTER_NEAREST rounds the inverse coordinate at 10-bit precision.
  const inverseX = 1 / f(scaleX), inverseY = 1 / f(scaleY);
  const inside = (p, inverse, length) => ((pyRound(p * inverse * 1024) + 512) >> 10) < length;
  let validWidth = 0, validHeight = 0;
  while (validWidth < size && inside(validWidth, inverseX, imageData.width)) validWidth++;
  while (validHeight < size && inside(validHeight, inverseY, imageData.height)) validHeight++;
  for (let y = 0; y < validHeight; y++) valid.fill(1, y * size, y * size + validWidth);
  return { x, valid, size, nh, nw, scaleX, scaleY };
}
