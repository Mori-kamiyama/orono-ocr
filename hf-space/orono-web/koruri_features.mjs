/**
 * Pure JS port of Shigi (order_kamome.py + order_isuka_decode.py) feature extraction
 * and max-regret decoding for browser WASM inference.
 */

export const LINE_GEO_DIM = 36;
export const PAIR_GEO_DIM = 24;
export const TEXT_META_DIM = 12;
export const CHAR_BUCKETS = 4096;
export const BOUNDARY_CHARS = 8;

const OPEN_BRACKETS = new Set('（「『【〔［｛〈《“‘([<{');
const CLOSE_BRACKETS = new Set('）」』】〕］｝〉》”’)]>}');
const END_PUNCT = new Set('。．.！!？?');
const MID_PUNCT = new Set('、，,・：:；;ー〜~―‐-…');
const CJK_NUMERALS = new Set('〇一二三四五六七八九十百千万億兆壱弐参');
const BULLET_CHARS = new Set('・●○■□◆◇▲△※');
const COMMA_CHARS = new Set('、，,');

const RE_ARABIC_HEAD = /^[(\[（【〔]?[0-9０-９]{1,4}([.)）】〕・\s]|$)/;
const RE_CJK_HEAD = /^[(\[（【〔]?[〇一二三四五六七八九十百]{1,4}([.)）】〕、・\s]|$)/;
const RE_CIRCLED_HEAD = /^[\u2460-\u2473\u3251-\u325f\u32b1-\u32bf]/;
const RE_SECTION_HEAD = /^(問|設問|第|[0-9０-９]+-[0-9０-９]+|[A-Za-zＡ-Ｚ][.)）])/;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let i = 0; i < 256; i++) {
    let c = i;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) ? (0xedb88320 ^ (c >>> 1)) : (c >>> 1);
    }
    table[i] = c >>> 0;
  }
  return table;
})();

const TEXT_ENCODER = new TextEncoder();

function crc32Utf8(str) {
  const bytes = TEXT_ENCODER.encode(str);
  let crc = 0xffffffff;
  for (let i = 0; i < bytes.length; i++) {
    crc = CRC_TABLE[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function charBucket(ch) {
  return 1 + (crc32Utf8(ch) % (CHAR_BUCKETS - 2));
}

function charClass(ch) {
  if (!ch) return 0;
  if (OPEN_BRACKETS.has(ch)) return 7;
  if (CLOSE_BRACKETS.has(ch)) return 8;
  if (END_PUNCT.has(ch)) return 9;
  if (MID_PUNCT.has(ch)) return 10;
  if (CJK_NUMERALS.has(ch)) return 5;
  const code = ch.codePointAt(0);
  if (code >= 0x3040 && code <= 0x309f) return 2;
  if ((code >= 0x30a0 && code <= 0x30ff) || (code >= 0xff65 && code <= 0xff9f)) return 3;
  if ((code >= 0x4e00 && code <= 0x9fff) || (code >= 0x3400 && code <= 0x4dbf) || (code >= 0xf900 && code <= 0xfaff)) {
    return 1;
  }
  if (code >= 0x30 && code <= 0x39) return 4;
  if ((ch >= 'A' && ch <= 'Z') || (ch >= 'a' && ch <= 'z') || (ch >= 'Ａ' && ch <= 'Ｚ') || (ch >= 'ａ' && ch <= 'ｚ')) {
    return 6;
  }
  return 11;
}

function clip(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function medianOf(arr) {
  const s = [...arr].sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

function searchSortedLeft(sorted, val) {
  let lo = 0;
  let hi = sorted.length;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (sorted[mid] < val) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * Compute canonical chiral frames matching order_kamome.canonical_frames.
 */
export function canonicalFrames(quads, orientations = null) {
  const n = quads.length;
  const centers = new Float32Array(n * 2);
  const starts = new Float32Array(n * 2);
  const ends = new Float32Array(n * 2);
  const uAxes = new Float32Array(n * 2);
  const nAxes = new Float32Array(n * 2);
  const lengths = new Float32Array(n);
  const thicknesses = new Float32Array(n);
  const isVertical = new Float32Array(n);

  for (let i = 0; i < n; i++) {
    const pts = quads[i];
    const e0x = pts[1][0] - pts[0][0];
    const e0y = pts[1][1] - pts[0][1];
    const e1x = pts[2][0] - pts[1][0];
    const e1y = pts[2][1] - pts[1][1];
    const n0 = Math.hypot(e0x, e0y);
    const n1 = Math.hypot(e1x, e1y);

    let a0x = 1, a0y = 0;
    if (n0 > 1e-4 && n1 > 1e-4 && Math.abs(e0x * e1x + e0y * e1y) / (n0 * n1) < 0.25) {
      a0x = e0x / n0;
      a0y = e0y / n0;
    } else if (n0 > 1e-4) {
      a0x = e0x / n0;
      a0y = e0y / n0;
    }
    const a1x = -a0y;
    const a1y = a0x;

    let p0Min = Infinity, p0Max = -Infinity, p1Min = Infinity, p1Max = -Infinity;
    for (let k = 0; k < 4; k++) {
      const p0 = pts[k][0] * a0x + pts[k][1] * a0y;
      const p1 = pts[k][0] * a1x + pts[k][1] * a1y;
      if (p0 < p0Min) p0Min = p0;
      if (p0 > p0Max) p0Max = p0;
      if (p1 < p1Min) p1Min = p1;
      if (p1 > p1Max) p1Max = p1;
    }
    const span0 = Math.max(p0Max - p0Min, 1e-3);
    const span1 = Math.max(p1Max - p1Min, 1e-3);

    let ori = orientations ? orientations[i] : null;
    if (ori !== 'vertical' && ori !== 'horizontal') {
      const longX = span0 >= span1 ? a0x : a1x;
      const longY = span0 >= span1 ? a0y : a1y;
      ori = Math.abs(longY) >= Math.abs(longX) ? 'vertical' : 'horizontal';
    }

    let ux, uy;
    if (ori === 'vertical') {
      if (span0 > 1.35 * span1) { ux = a0x; uy = a0y; }
      else if (span1 > 1.35 * span0) { ux = a1x; uy = a1y; }
      else if (Math.abs(a0y) >= Math.abs(a1y)) { ux = a0x; uy = a0y; }
      else { ux = a1x; uy = a1y; }
      if (uy < 0 || (Math.abs(uy) < 1e-6 && ux < 0)) { ux = -ux; uy = -uy; }
      isVertical[i] = 1.0;
    } else {
      if (span0 > 1.35 * span1) { ux = a0x; uy = a0y; }
      else if (span1 > 1.35 * span0) { ux = a1x; uy = a1y; }
      else if (Math.abs(a0x) >= Math.abs(a1x)) { ux = a0x; uy = a0y; }
      else { ux = a1x; uy = a1y; }
      if (ux < 0 || (Math.abs(ux) < 1e-6 && uy < 0)) { ux = -ux; uy = -uy; }
      isVertical[i] = 0.0;
    }

    const nx = -uy;
    const ny = ux;
    let uLo = Infinity, uHi = -Infinity, nLo = Infinity, nHi = -Infinity;
    for (let k = 0; k < 4; k++) {
      const pu = pts[k][0] * ux + pts[k][1] * uy;
      const pn = pts[k][0] * nx + pts[k][1] * ny;
      if (pu < uLo) uLo = pu;
      if (pu > uHi) uHi = pu;
      if (pn < nLo) nLo = pn;
      if (pn > nHi) nHi = pn;
    }
    const uMid = 0.5 * (uLo + uHi);
    const nMid = 0.5 * (nLo + nHi);
    const len = Math.max(uHi - uLo, 1.0);
    const thick = Math.max(nHi - nLo, 1.0);

    centers[2 * i] = uMid * ux + nMid * nx;
    centers[2 * i + 1] = uMid * uy + nMid * ny;
    starts[2 * i] = (uMid - 0.5 * len) * ux + nMid * nx;
    starts[2 * i + 1] = (uMid - 0.5 * len) * uy + nMid * ny;
    ends[2 * i] = (uMid + 0.5 * len) * ux + nMid * nx;
    ends[2 * i + 1] = (uMid + 0.5 * len) * uy + nMid * ny;
    uAxes[2 * i] = ux;
    uAxes[2 * i + 1] = uy;
    nAxes[2 * i] = nx;
    nAxes[2 * i + 1] = ny;
    lengths[i] = len;
    thicknesses[i] = thick;
  }

  return { centers, starts, ends, u: uAxes, normal: nAxes, length: lengths, thickness: thicknesses, isVertical };
}

function corridorInterveningCounts(centers, thicknesses, medianThick) {
  const n = thicknesses.length;
  const out = new Float32Array(n * n);
  if (n <= 2) return out;
  for (let i = 0; i < n; i++) {
    const cix = centers[2 * i];
    const ciy = centers[2 * i + 1];
    for (let j = 0; j < n; j++) {
      if (i === j) continue;
      const sx = centers[2 * j] - cix;
      const sy = centers[2 * j + 1] - ciy;
      const dist = Math.sqrt(Math.max(sx * sx + sy * sy, 1e-9));
      if (dist <= 1.5 * medianThick) continue;
      const ux = sx / dist;
      const uy = sy / dist;
      const rad = Math.max(thicknesses[i], thicknesses[j], medianThick);
      let cnt = 0;
      for (let k = 0; k < n; k++) {
        if (k === i || k === j) continue;
        const rx = centers[2 * k] - cix;
        const ry = centers[2 * k + 1] - ciy;
        const proj = rx * ux + ry * uy;
        const margin = Math.max(0.08 * dist, 0.5 * thicknesses[k]);
        if (proj <= margin || proj >= dist - margin) continue;
        const perp = Math.abs(rx * (-uy) + ry * ux);
        if (perp < rad) cnt++;
      }
      out[i * n + j] = cnt;
    }
  }
  return out;
}

export function encodeTexts(texts, nLines, recScores = null) {
  const headIds = new BigInt64Array(nLines * BOUNDARY_CHARS);
  const tailIds = new BigInt64Array(nLines * BOUNDARY_CHARS);
  const headCls = new BigInt64Array(nLines * BOUNDARY_CHARS);
  const tailCls = new BigInt64Array(nLines * BOUNDARY_CHARS);
  const meta = new Float32Array(nLines * TEXT_META_DIM);

  if (!texts || nLines === 0) {
    for (let i = 0; i < nLines; i++) meta[i * TEXT_META_DIM + 1] = 1.0;
    return { headIds, tailIds, headCls, tailCls, meta };
  }

  for (let i = 0; i < nLines; i++) {
    const conf = recScores && recScores[i] != null ? clip(recScores[i], 0, 1) : 1.0;
    const s = (texts[i] || '').normalize('NFKC').trim();
    const compact = s.replace(/\s+/g, '');
    const chars = Array.from(compact);
    const L = chars.length;
    const mBase = i * TEXT_META_DIM;
    if (L === 0) {
      meta[mBase + 1] = 1.0;
      meta[mBase + 11] = conf;
      continue;
    }
    const hChars = chars.slice(0, BOUNDARY_CHARS);
    const tChars = chars.slice(-BOUNDARY_CHARS);
    for (let k = 0; k < hChars.length; k++) {
      headIds[i * BOUNDARY_CHARS + k] = BigInt(charBucket(hChars[k]));
      headCls[i * BOUNDARY_CHARS + k] = BigInt(charClass(hChars[k]));
    }
    const offset = BOUNDARY_CHARS - tChars.length;
    for (let k = 0; k < tChars.length; k++) {
      tailIds[i * BOUNDARY_CHARS + offset + k] = BigInt(charBucket(tChars[k]));
      tailCls[i * BOUNDARY_CHARS + offset + k] = BigInt(charClass(tChars[k]));
    }
    let digits = 0;
    for (const ch of chars) {
      if ((ch >= '0' && ch <= '9') || CJK_NUMERALS.has(ch)) digits++;
    }
    meta[mBase + 0] = Math.log1p(L);
    meta[mBase + 1] = 0.0;
    meta[mBase + 2] = RE_ARABIC_HEAD.test(s) ? 1.0 : 0.0;
    meta[mBase + 3] = RE_CJK_HEAD.test(s) ? 1.0 : 0.0;
    meta[mBase + 4] = RE_CIRCLED_HEAD.test(s) ? 1.0 : 0.0;
    meta[mBase + 5] = RE_SECTION_HEAD.test(s) ? 1.0 : 0.0;
    meta[mBase + 6] = OPEN_BRACKETS.has(chars[0]) || BULLET_CHARS.has(chars[0]) ? 1.0 : 0.0;
    meta[mBase + 7] = END_PUNCT.has(chars[L - 1]) ? 1.0 : 0.0;
    meta[mBase + 8] = COMMA_CHARS.has(chars[L - 1]) ? 1.0 : 0.0;
    meta[mBase + 9] = CLOSE_BRACKETS.has(chars[L - 1]) ? 1.0 : 0.0;
    meta[mBase + 10] = digits / L;
    meta[mBase + 11] = conf;
  }

  return { headIds, tailIds, headCls, tailCls, meta };
}

export function chiralQuadFeatures(quads, width, height, orientations = null, scores = null, topK = 24) {
  const n = quads.length;
  const frames = canonicalFrames(quads, orientations);
  const { centers, starts, ends, u, normal, length, thickness, isVertical } = frames;
  const median = Math.max(medianOf(thickness), 1.0);

  const cxArr = Array.from({ length: n }, (_, i) => centers[2 * i]).sort((a, b) => a - b);
  const cyArr = Array.from({ length: n }, (_, i) => centers[2 * i + 1]).sort((a, b) => a - b);
  const rankDenom = Math.max(n - 1, 1);
  const ranks = new Float64Array(n * 2);

  const lineGeo = new Float32Array(n * LINE_GEO_DIM);
  for (let i = 0; i < n; i++) {
    const cxN = clip(centers[2 * i] / width, -0.5, 1.5);
    const cyN = clip(centers[2 * i + 1] / height, -0.5, 1.5);
    const sxN = clip(starts[2 * i] / width, -0.5, 1.5);
    const syN = clip(starts[2 * i + 1] / height, -0.5, 1.5);
    const exN = clip(ends[2 * i] / width, -0.5, 1.5);
    const eyN = clip(ends[2 * i + 1] / height, -0.5, 1.5);

    const rx = searchSortedLeft(cxArr, centers[2 * i]) / rankDenom;
    const ry = searchSortedLeft(cyArr, centers[2 * i + 1]) / rankDenom;
    ranks[2 * i] = rx;
    ranks[2 * i + 1] = ry;

    const cs4 = [cxN, cyN, sxN, syN];
    const base = i * LINE_GEO_DIM;
    let p = 0;
    lineGeo[base + p++] = cxN;
    lineGeo[base + p++] = cyN;
    lineGeo[base + p++] = sxN;
    lineGeo[base + p++] = syN;
    lineGeo[base + p++] = exN;
    lineGeo[base + p++] = eyN;
    for (const k of [1, 2]) {
      const f = 2 * Math.PI * k;
      for (const v of cs4) lineGeo[base + p++] = Math.sin(v * f);
      for (const v of cs4) lineGeo[base + p++] = Math.cos(v * f);
    }
    lineGeo[base + p++] = u[2 * i];
    lineGeo[base + p++] = u[2 * i + 1];
    lineGeo[base + p++] = isVertical[i];
    lineGeo[base + p++] = Math.log(length[i] / median);
    lineGeo[base + p++] = Math.log(thickness[i] / median);
    lineGeo[base + p++] = Math.log(length[i] / thickness[i]);
    lineGeo[base + p++] = length[i] < 2.0 * median ? 1.0 : 0.0;
    lineGeo[base + p++] = scores && scores[i] != null ? clip(scores[i], 0, 1) : 1.0;
    lineGeo[base + p++] = rx;
    lineGeo[base + p++] = ry;
    lineGeo[base + p++] = Math.log1p(n);
    lineGeo[base + p++] = Math.log(width / height);
    lineGeo[base + p++] = median / width;
    lineGeo[base + p++] = median / height;
  }

  const nMid = corridorInterveningCounts(centers, thickness, median);
  const INF = 1e9;
  const nextColCost = new Float64Array(n * n);
  const contLineCost = new Float64Array(n * n);
  const distNormArr = new Float64Array(n * n);
  const desDistRaw = new Float64Array(n * n);

  const pairGeo = new Float32Array(n * n * PAIR_GEO_DIM);
  for (let i = 0; i < n; i++) {
    const ux = u[2 * i], uy = u[2 * i + 1];
    const nx = normal[2 * i], ny = normal[2 * i + 1];
    const cix = centers[2 * i], ciy = centers[2 * i + 1];
    const six = starts[2 * i], siy = starts[2 * i + 1];
    const eix = ends[2 * i], eiy = ends[2 * i + 1];
    const iuLo = -0.5 * length[i], iuHi = 0.5 * length[i];
    const inLo = -0.5 * thickness[i], inHi = 0.5 * thickness[i];

    for (let j = 0; j < n; j++) {
      const idx = i * n + j;
      const dcx = centers[2 * j] - cix;
      const dcy = centers[2 * j + 1] - ciy;
      const du = (dcx * ux + dcy * uy) / median;
      const dn = (dcx * nx + dcy * ny) / median;

      const dsx = starts[2 * j] - six;
      const dsy = starts[2 * j + 1] - siy;
      const dsu = Math.asinh((dsx * ux + dsy * uy) / median);
      const dsn = Math.asinh((dsx * nx + dsy * ny) / median);

      const desx = starts[2 * j] - eix;
      const desy = starts[2 * j + 1] - eiy;
      const desU = Math.asinh((desx * ux + desy * uy) / median);
      const desN = Math.asinh((desx * nx + desy * ny) / median);
      const desH = Math.hypot(desx, desy) / median;
      desDistRaw[idx] = desH;
      const desDist = Math.log1p(desH);

      const deex = ends[2 * j] - eix;
      const deey = ends[2 * j + 1] - eiy;
      const deeU = Math.asinh((deex * ux + deey * uy) / median);
      const deeN = Math.asinh((deex * nx + deey * ny) / median);

      const ang = Math.atan2(dn, du);
      const uDotU = clip(ux * u[2 * j] + uy * u[2 * j + 1], -1, 1);
      const nDotU = clip(nx * u[2 * j] + ny * u[2 * j + 1], -1, 1);

      let juLo = Infinity, juHi = -Infinity, jnLo = Infinity, jnHi = -Infinity;
      for (let v = 0; v < 4; v++) {
        const rx = quads[j][v][0] - cix;
        const ry = quads[j][v][1] - ciy;
        const qu = rx * ux + ry * uy;
        const qn = rx * nx + ry * ny;
        if (qu < juLo) juLo = qu;
        if (qu > juHi) juHi = qu;
        if (qn < jnLo) jnLo = qn;
        if (qn > jnHi) jnHi = qn;
      }
      const ovU = Math.min(iuHi, juHi) - Math.max(iuLo, juLo);
      const ovN = Math.min(inHi, jnHi) - Math.max(inLo, jnLo);
      const denomU = Math.max(Math.min(length[i], Math.max(juHi - juLo, 1.0)), 1.0);
      const denomN = Math.max(Math.min(thickness[i], Math.max(jnHi - jnLo, 1.0)), 1.0);
      const ovURatio = clip(Math.max(ovU, 0) / denomU, 0, 1);
      const ovNRatio = clip(Math.max(ovN, 0) / denomN, 0, 1);
      const gapU = Math.asinh(Math.max(-ovU, 0) / median);
      const gapN = Math.asinh(Math.max(-ovN, 0) / median);

      const distNorm = Math.hypot(du, dn);
      distNormArr[idx] = distNorm;
      nextColCost[idx] = i !== j && dn > 0.25 ? Math.hypot(dn, 0.35 * dsu) : INF;
      contLineCost[idx] = i !== j && du > 0.25 && Math.abs(dn) < 1.5 ? distNorm : INF;

      const base = idx * PAIR_GEO_DIM;
      pairGeo[base + 0] = clip(du, -40, 40) / 10.0;
      pairGeo[base + 1] = clip(dn, -40, 40) / 10.0;
      pairGeo[base + 2] = Math.asinh(du);
      pairGeo[base + 3] = Math.asinh(dn);
      pairGeo[base + 4] = dsu;
      pairGeo[base + 5] = dsn;
      pairGeo[base + 6] = desU;
      pairGeo[base + 7] = desN;
      pairGeo[base + 8] = desDist;
      pairGeo[base + 9] = deeU;
      pairGeo[base + 10] = deeN;
      pairGeo[base + 11] = Math.sin(ang);
      pairGeo[base + 12] = Math.cos(ang);
      pairGeo[base + 13] = uDotU;
      pairGeo[base + 14] = nDotU;
      pairGeo[base + 15] = ovURatio;
      pairGeo[base + 16] = ovNRatio;
      pairGeo[base + 17] = gapU;
      pairGeo[base + 18] = gapN;
      pairGeo[base + 19] = Math.log(length[j] / length[i]);
      pairGeo[base + 20] = Math.log(thickness[j] / thickness[i]);
      pairGeo[base + 21] = Math.log1p(nMid[idx]);
    }
  }

  const K = Math.min(Math.max(topK, 1), n);
  const candIdx = new BigInt64Array(n * K);
  for (let i = 0; i < n; i++) {
    const rowNext = Array.from({ length: n }, (_, j) => nextColCost[i * n + j]).sort((a, b) => a - b);
    const rowCont = Array.from({ length: n }, (_, j) => contLineCost[i * n + j]).sort((a, b) => a - b);
    const keys = [];
    for (let j = 0; j < n; j++) {
      const idx = i * n + j;
      const nc = nextColCost[idx];
      const cc = contLineCost[idx];
      const rNext = nc < INF * 0.5 ? 1.0 / (1.0 + searchSortedLeft(rowNext, nc)) : 0.0;
      const rCont = cc < INF * 0.5 ? 1.0 / (1.0 + searchSortedLeft(rowCont, cc)) : 0.0;
      pairGeo[idx * PAIR_GEO_DIM + 22] = rNext;
      pairGeo[idx * PAIR_GEO_DIM + 23] = rCont;

      const candCost = i === j
        ? (n > 1 ? INF : 0.0)
        : Math.min(distNormArr[idx], desDistRaw[idx]) - 0.5 * rNext;
      const key = Math.round(candCost * 1e6) / 1e6 + 1e-7 * ranks[2 * j] + 1e-9 * ranks[2 * j + 1];
      keys.push({ j, key });
    }
    keys.sort((a, b) => a.key - b.key || a.j - b.j);
    for (let k = 0; k < K; k++) {
      candIdx[i * K + k] = BigInt(keys[k].j);
    }
  }

  return { lineGeo, pairGeo, candIdx, K, frames };
}

/**
 * Exact JS port of order_isuka_decode.edge_scores + reference_decode (max-regret).
 * The cycle check below mirrors the Python oracle, including virtual EOS -> BOS.
 */
export function maxRegretDecode(nextLogits, prevLogits, n) {
  if (n === 0) return [];
  const m = n + 1;
  const logSoftmaxRows = (src, transpose) => {
    const out = new Float64Array(m * m);
    for (let r = 0; r < m; r++) {
      let maxVal = -Infinity;
      for (let c = 0; c < m; c++) {
        const v = r === c ? -Infinity : src[r * m + c];
        if (v > maxVal) maxVal = v;
      }
      if (!Number.isFinite(maxVal)) throw new Error("pointer row has no valid candidate");
      let sumExp = 0;
      for (let c = 0; c < m; c++) {
        if (r === c) continue;
        sumExp += Math.exp(src[r * m + c] - maxVal);
      }
      const lse = maxVal + Math.log(sumExp);
      for (let c = 0; c < m; c++) {
        const val = r === c ? -Infinity : src[r * m + c] - lse;
        if (transpose) out[c * m + r] = val;
        else out[r * m + c] = val;
      }
    }
    return out;
  };

  const scores = logSoftmaxRows(nextLogits, false);
  if (prevLogits) {
    const prevT = logSoftmaxRows(prevLogits, true);
    for (let i = 0; i < m * m; i++) scores[i] += prevT[i];
  }

  const outgoing = new Int32Array(m).fill(-1);
  const incoming = new Uint8Array(m);

  for (let step = 0; step < m; step++) {
    let bestRegret = -Infinity;
    let bestScore = -Infinity;
    let bestSrc = -1;
    let bestDst = -1;

    for (let src = 0; src < m; src++) {
      if (outgoing[src] !== -1) continue;
      let top1Val = -Infinity, top1Dst = -1;
      let top2Val = -Infinity;
      for (let dst = 0; dst < m; dst++) {
        if (incoming[dst]) continue;
        const sc = scores[src * m + dst];
        if (!Number.isFinite(sc)) continue;
        if ((src === dst && src < n)) continue;

        // Follow the prospective edge, with virtual EOS(n) -> BOS identity n+1,
        // exactly as order_isuka_decode.reference_decode does.
        let cursor = dst;
        const seen = new Set([src]);
        let cyclic = false;
        while (true) {
          if (cursor === n) cursor = n + 1;
          if (seen.has(cursor)) {
            cyclic = true;
            break;
          }
          seen.add(cursor);
          if (cursor === n + 1) {
            if (src === n) {
              cyclic = true;
              break;
            }
            cursor = outgoing[n];
          } else {
            cursor = outgoing[cursor];
          }
          if (cursor === -1) break;
        }
        if (cyclic && step < n) continue;

        if (sc > top1Val) {
          top2Val = top1Val;
          top1Val = sc;
          top1Dst = dst;
        } else if (sc > top2Val) {
          top2Val = sc;
        }
      }

      if (top1Dst === -1) continue;
      const regret = top2Val === -Infinity ? Infinity : Math.min(top1Val - top2Val, Number.MAX_VALUE);
      if (
        regret > bestRegret ||
        (regret === bestRegret && (
          top1Val > bestScore ||
          (top1Val === bestScore && (bestSrc === -1 || src < bestSrc || (src === bestSrc && top1Dst < bestDst)))
        ))
      ) {
        bestRegret = regret;
        bestScore = top1Val;
        bestSrc = src;
        bestDst = top1Dst;
      }
    }

    if (bestSrc === -1) throw new Error('no path');
    outgoing[bestSrc] = bestDst;
    incoming[bestDst] = 1;
  }

  const order = [];
  let cursor = outgoing[n];
  while (cursor !== -1 && cursor !== n && order.length < n) {
    order.push(cursor);
    cursor = outgoing[cursor];
  }
  if (order.length !== n || cursor !== n || new Set(order).size !== n) {
    throw new Error('invalid path');
  }
  return order;
}
