import { chiralQuadFeatures, encodeTexts, maxRegretDecode } from "./koruri_features.mjs";

export const KOUME_CONTEXT_OUTPUTS = Object.freeze(["lem", "page_tokens", "image_logits"]);
export const POINTER_OUTPUTS = Object.freeze(["next_logits", "prev_logits"]);
export const GOLD5_INPUTS = Object.freeze([
  "line_geo", "pair_geo", "cand_idx", "head_ids", "tail_ids", "head_cls", "tail_cls",
  "text_meta", "centers", "starts", "ends", "u", "normal", "length", "thickness",
  "page_wh", "lem", "pse_prob", "img_prob", "page_tokens",
]);

/** Match Koume's context tail from the fused graph's four outputs. */
function contextMaps(textLogits, imageLogits, valid, size) {
  const side = size / 4;
  const plane = side * side;
  const canvasPlane = size * size;
  const pseProb = new Float32Array(6 * plane);
  const imageProb = new Float32Array(plane);
  const sigmoid = (x) => 1 / (1 + Math.exp(-x));
  for (let y = 0; y < side; y++) {
    for (let x = 0; x < side; x++) {
      const base = 4 * y * size + 4 * x;
      if (!valid[base]) continue;
      const index = y * side + x;
      let text = 0;
      let kernel = 0;
      for (let dy = 0; dy < 4; dy++) {
        for (let dx = 0; dx < 4; dx++) {
          const offset = base + dy * size + dx;
          text += sigmoid(textLogits[offset]);
          kernel += sigmoid(textLogits[canvasPlane + offset]);
        }
      }
      pseProb[index] = pseProb[plane + index] = text / 16;
      for (let c = 2; c < 6; c++) pseProb[c * plane + index] = kernel / 16;
      imageProb[index] = sigmoid(imageLogits[index]);
    }
  }
  return { pseProb, imageProb, side };
}

export async function sortKoruriReadingOrder(ort, session, lines, inputs, detector) {
  const n = lines.length;
  if (n < 2) return lines.map(({ id }) => id);
  const { size, scaleX, scaleY, valid } = inputs;
  const quads = lines.map(({ quad }) => quad.map(([x, y]) =>
    [Math.fround(x * Math.fround(scaleX)), Math.fround(y * Math.fround(scaleY))]));
  const { lineGeo, pairGeo, candIdx, K, frames } = chiralQuadFeatures(
    quads, size, size, lines.map((line) => line.orientation),
    lines.map((line) => Math.fround(line.detection_score)), 24,
  );
  const txt = encodeTexts(lines.map((line) => line.text), n);
  const { text_logits, lem, image_logits, page_tokens } = detector;
  const sideLength = size / 4;
  for (const [tensor, shape, name] of [
    [text_logits, [1, 2, size, size], "text_logits"],
    [lem, [1, 64, sideLength, sideLength], "lem"],
    [image_logits, [1, 1, sideLength, sideLength], "image_logits"],
    [page_tokens, [1, 8, 64], "page_tokens"],
  ]) {
    if (tensor.type !== "float32" || String(tensor.dims) !== String(shape)) {
      throw new Error(`unexpected Koume ${name} tensor for Koruri Gold5`);
    }
  }
  const { pseProb, imageProb, side } = contextMaps(text_logits.data, image_logits.data, valid, size);
  const floats = (data, dims) => new ort.Tensor("float32", data, dims);
  const ints = (data, dims) => new ort.Tensor("int64", data, dims);
  const feeds = {
    line_geo: floats(lineGeo, [n, 36]),
    pair_geo: floats(pairGeo, [n, n, 24]),
    cand_idx: ints(candIdx, [n, K]),
    head_ids: ints(txt.headIds, [n, 8]),
    tail_ids: ints(txt.tailIds, [n, 8]),
    head_cls: ints(txt.headCls, [n, 8]),
    tail_cls: ints(txt.tailCls, [n, 8]),
    text_meta: floats(txt.meta, [n, 12]),
    centers: floats(frames.centers, [n, 2]),
    starts: floats(frames.starts, [n, 2]),
    ends: floats(frames.ends, [n, 2]),
    u: floats(frames.u, [n, 2]),
    normal: floats(frames.normal, [n, 2]),
    length: floats(frames.length, [n]),
    thickness: floats(frames.thickness, [n]),
    page_wh: floats(new Float32Array([size, size]), [2]),
    lem,
    pse_prob: floats(pseProb, [1, 6, side, side]),
    img_prob: floats(imageProb, [1, 1, side, side]),
    page_tokens,
  };
  const { next_logits, prev_logits } = await session.run(feeds, [...POINTER_OUTPUTS]);
  for (const tensor of [next_logits, prev_logits]) {
    if (tensor.type !== "float32" || String(tensor.dims) !== `${n + 1},${n + 1}` ||
        tensor.data.some((v) => Number.isNaN(v) || v === Infinity)) {
      throw new Error("Koruri Gold5 ONNX returned invalid pointer logits");
    }
  }
  return maxRegretDecode(next_logits.data, prev_logits.data, n).map((i) => lines[i].id);
}
