import test from "node:test";
import { createHash } from "node:crypto";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { ctcGreedyDecode, expandPse, prepareLineTensor, rectifyLineTensor, sortNdlReadingOrder, sortReadingOrder } from "../src/index.mjs";
import { canvasQuad } from "../src/rotated_quad.mjs";

test("expandPse separates two adjacent vertical line cores", () => {
  const W = 20, H = 20;
  const full = new Float32Array(W * H);
  const core = new Float32Array(W * H);
  for (let y = 2; y < 18; y++) {
    for (let x = 2; x <= 4; x++) full[y * W + x] = 0.95;
    core[y * W + 3] = 0.95;
    for (let x = 10; x <= 12; x++) full[y * W + x] = 0.95;
    core[y * W + 11] = 0.95;
  }
  const boxes = expandPse(full, core, W, H, { threshold: 0.5, scoreThreshold: 0.85, minArea: 8 });
  assert.equal(boxes.length, 2);
  assert.equal(boxes[0].orientation, "vertical");
  assert.equal(boxes[1].orientation, "vertical");
});

test("ctcGreedyDecode collapses repeats and blanks", () => {
  const vocab = ["<blank>", "縦", "書", "き"];
  // T=5, V=4 -> [1, 1, 0, 2, 3] => "縦書き"
  const logits = new Float32Array([
    0, 9, 0, 0,
    0, 8, 0, 0,
    9, 0, 0, 0,
    0, 0, 9, 0,
    0, 0, 0, 9,
  ]);
  assert.equal(ctcGreedyDecode(logits, 5, 4, vocab), "縦書き");
});

test("sortReadingOrder orders two-tier Japanese vertical columns top-to-bottom, right-to-left", () => {
  const lines = [
    { id: "bottom-left", orientation: "vertical", quad: [[10, 220], [30, 220], [30, 380], [10, 380]] },
    { id: "top-left", orientation: "vertical", quad: [[10, 10], [30, 10], [30, 170], [10, 170]] },
    { id: "bottom-right", orientation: "vertical", quad: [[100, 220], [120, 220], [120, 380], [100, 380]] },
    { id: "top-right", orientation: "vertical", quad: [[100, 10], [120, 10], [120, 170], [100, 170]] },
  ];
  assert.deepEqual(sortReadingOrder(lines), ["top-right", "top-left", "bottom-right", "bottom-left"]);
});

test("prepareLineTensor pads long side to multiple of 16 with short side 64", () => {
  const rgba = new Uint8ClampedArray(32 * 100 * 4).fill(255);
  const { data, dims } = prepareLineTensor(rgba, 32, 100, "vertical");
  assert.equal(dims[2] % 16, 0);
  assert.equal(dims[3], 64);
  assert.equal(data.length, dims[2] * dims[3]);
});

test("default NDL order matches the Python-canonical stored line boxes", () => {
  const rows = JSON.parse(readFileSync(new URL("fixtures/ndl-order.json", import.meta.url), "utf8"));
  for (const { id, width, height, quads, expected } of rows) {
    const lines = quads.map((quad, index) => ({ id: String(index).padStart(4, "0"), quad }));
    assert.deepEqual(sortNdlReadingOrder(lines, width, height).map(Number), expected, id);
  }
});

test("NDL order matches all optional VJRODa61 saved line boxes", {
  skip: !process.env.ORONO_NDL_JSONL,
}, () => {
  const docs = readFileSync(process.env.ORONO_NDL_JSONL, "utf8").trim().split("\n").map((row) => JSON.parse(row));
  assert.equal(docs.length, 61);
  for (const { doc_id, pages: [{ width, height }], lines } of docs) {
    assert.deepEqual(sortNdlReadingOrder(lines, width, height), [...lines].sort((a, b) => a.order - b.order).map(({ id }) => id), doc_id);
  }
});

test("PSE rejects an undersized core even when it could expand into a large region", () => {
  const width = 24, height = 16;
  const full = new Float32Array(width * height);
  const core = new Float32Array(width * height);
  for (let y = 2; y < 14; y++) {
    full.fill(1, y * width + 2, y * width + 6);
    full.fill(1, y * width + 17, y * width + 21);
  }
  for (let y = 3; y < 10; y++) core[y * width + 3] = 1;
  for (let y = 3; y < 11; y++) core[y * width + 18] = 1;
  const boxes = expandPse(full, core, width, height);
  assert.equal(boxes.length, 1);
  assert.deepEqual([boxes[0].x0, boxes[0].y0, boxes[0].x1, boxes[0].y1], [17, 2, 20, 13]);
});

const rotated = JSON.parse(readFileSync(new URL("fixtures/rotated-tiny.json", import.meta.url)));

test("minimum-area tie resolves to the standalone detector's quad", () => {
  const quad = canvasQuad({ polygon: rotated.polygon, x0: 874, y0: 88, x1: 887, y1: 655 });
  assert.deepEqual(quad, rotated.canvasQuad);
});

test("minimum-area rectangle preserves OpenCV's float32 radians-to-degrees rounding", () => {
  const { polygon, canvas } = rotated.degreeRounding;
  assert.deepEqual(canvasQuad({ polygon }), canvas);
});

test("perspective rectification is byte-exact on clipped horizontal and vertical quads", () => {
  const [height, width] = rotated.grayShape;
  const gray = Uint8Array.from({ length: width * height }, (_, i) => {
    const x = i % width, y = Math.floor(i / width);
    return (x * 7 + y * 13 + (x * y % 17) * 3) % 256;
  });
  for (const { quad, orientation, shape: [rows, cols], sha256 } of rotated.rectify) {
    const { data, dims, frames } = rectifyLineTensor(gray, width, height, quad, orientation);
    assert.deepEqual(dims, orientation === "vertical" ? [1, 1, frames * 16, 64] : [1, 1, 64, frames * 16]);
    const crop = new Uint8Array(rows * cols);
    for (let y = 0; y < rows; y++) {
      for (let x = 0; x < cols; x++) crop[y * cols + x] = Math.round((1 - data[y * dims[3] + x]) * 255);
    }
    assert.equal(createHash("sha256").update(crop).digest("hex"), sha256, orientation);
  }
});
