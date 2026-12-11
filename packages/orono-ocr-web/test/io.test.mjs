import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { DET_IO, OronoWeb, REC_IO, rectifyLineTensor, buildDetectorInputs } from "../src/index.mjs";
import { letterboxCanvas, letterboxGeometry, pyRound } from "../src/letterbox.mjs";
import { PACKAGE_VERSION, READING_ORDER } from "../src/version.mjs";
import { FakeTensor, makeSessions, pattern, vocab } from "./helpers.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const load = (p) => JSON.parse(readFileSync(join(here, p), "utf8"));
const contract = load("fixtures/onnx-io-contract.json");
const golden = load("fixtures/golden.json");

test("ONNX contract fixture matches the names the library feeds and reads", () => {
  for (const key of ["koume_int8_light", "koume_fp32"]) {
    const g = contract[key];
    assert.deepEqual(g.inputs.map((i) => i.name), [DET_IO.inputs.image, DET_IO.inputs.valid], key);
    assert.deepEqual(g.inputs[0].shape, [1, 3, DET_IO.size, DET_IO.size]);
    assert.equal(g.inputs[0].type, "tensor(float)");
    assert.deepEqual(g.inputs[1].shape, [1, DET_IO.size, DET_IO.size]);
    assert.equal(g.inputs[1].type, "tensor(bool)");
    const text = g.outputs.find((o) => o.name === DET_IO.outputs.textLogits);
    assert.deepEqual(text.shape, [1, 2, DET_IO.size, DET_IO.size]);
  }
  for (const key of Object.keys(contract).filter((k) => k.startsWith("kibinago"))) {
    const g = contract[key];
    assert.equal(g.inputs.length, 1);
    assert.equal(g.inputs[0].name, REC_IO.input);
    assert.equal(g.outputs[0].name, REC_IO.output);
    assert.equal(g.outputs[0].shape[2], REC_IO.vocabSize);
    // vertical graphs take [batch,1,length,64], horizontal graphs [batch,1,64,length]
    const shape = g.inputs[0].shape;
    if (key.includes("vertical")) assert.equal(shape[3], 64); else assert.equal(shape[2], 64);
  }
});

test("vocab.json has 8708 entries with the CTC blank at index 0", () => {
  assert.equal(vocab.length, REC_IO.vocabSize);
  assert.equal(vocab[0], "");
  assert.ok(vocab.slice(1).every((c) => typeof c === "string" && c.length >= 1));
  assert.equal(new Set(vocab.slice(1)).size, vocab.length - 1, "characters must be unique");
  assert.ok(["縦", "書", "日", "本", "語"].every((c) => vocab.includes(c)));
});

test("letterbox canvas equals cv2.INTER_AREA reference (within 1 level, area and bilinear cases)", () => {
  for (const g of golden.letterbox) {
    const { canvas, scaleX, scaleY } = letterboxCanvas(pattern(g.width, g.height), g.size);
    assert.equal(canvas.length, g.canvas.length);
    let maxDiff = 0;
    let exact = 0;
    for (let i = 0; i < canvas.length; i++) {
      const d = Math.abs(canvas[i] - g.canvas[i]);
      if (d > maxDiff) maxDiff = d;
      if (d === 0) exact++;
    }
    assert.ok(maxDiff <= 1, `${g.width}x${g.height}: max diff ${maxDiff}`);
    assert.ok(exact / canvas.length > 0.97, `${g.width}x${g.height}: exact fraction ${exact / canvas.length}`);
    assert.ok(Math.abs(scaleX - g.matrix[0]) < 1e-6 && Math.abs(scaleY - g.matrix[1]) < 1e-6);
  }
});

test("detector inputs: white padding normalizes to (1-mean)/std and valid marks the content box", () => {
  const img = pattern(200, 100);
  const { x, valid, nh, nw } = buildDetectorInputs(img, 64);
  const g = letterboxGeometry(100, 200, 64);
  assert.equal(nw, g.nw);
  assert.equal(nh, g.nh);
  const plane = 64 * 64;
  const white = [(1 - 0.485) / 0.229, (1 - 0.456) / 0.224, (1 - 0.406) / 0.225];
  const padIdx = (64 - 1) * 64 + 5; // bottom row, below the content
  for (let c = 0; c < 3; c++) assert.ok(Math.abs(x[c * plane + padIdx] - white[c]) < 1e-5);
  assert.equal(valid.length, plane);
  assert.equal(valid.reduce((a, b) => a + b, 0), nh * nw);
  assert.equal(valid[0], 1);
  assert.equal(valid[padIdx], 0);
  assert.equal(pyRound(0.5), 0);
  assert.equal(pyRound(1.5), 2);
  assert.equal(pyRound(2.5), 2);
});

test("rectifyLineTensor reproduces orono_contract.rectify + Engine.recognize layout", () => {
  const gray = Uint8Array.from(golden.gray.data);
  for (const r of golden.rectify) {
    const t = rectifyLineTensor(gray, golden.gray.width, golden.gray.height, r.quad, r.direction);
    const [ch, cw] = r.shape;
    const length = r.direction === "vertical" ? ch : cw;
    const frames = Math.ceil(length / 16);
    assert.equal(t.frames, frames);
    assert.deepEqual(t.dims, r.direction === "vertical" ? [1, 1, frames * 16, 64] : [1, 1, 64, frames * 16]);
    const dstW = t.dims[3];
    // cv2.warpPerspective samples on a 1/32-pixel grid with fixed-point weights; on this steep synthetic pattern
    // (7-13 levels per pixel) that gives <= 4 levels at the worst pixel and ~0.26 on average.
    let maxDiff = 0;
    let sum = 0;
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const v = Math.round((1 - t.data[y * dstW + x]) * 255);
        const d = Math.abs(v - r.crop[y * cw + x]);
        maxDiff = Math.max(maxDiff, d);
        sum += d;
      }
    }
    assert.ok(maxDiff <= 5, `${r.direction}: max diff ${maxDiff}`);
    assert.ok(sum / (ch * cw) < 0.5, `${r.direction}: mean diff ${sum / (ch * cw)}`);
    // padding beyond the crop is ink 0 (white)
    if (r.direction === "horizontal" && dstW > cw) assert.equal(t.data[cw], 0);
  }
});

test("readImageData feeds x + valid(bool), reads text_logits, and returns the line", async () => {
  const feeds = {};
  const ocr = new OronoWeb({ ort: { Tensor: FakeTensor }, ...makeSessions(feeds), vocab });
  const doc = await ocr.readImageData(pattern(200, 100), { docId: "t" });
  assert.deepEqual(Object.keys(feeds.det).sort(), ["valid", "x"]);
  assert.equal(feeds.det.x.type, "float32");
  assert.deepEqual(feeds.det.x.dims, [1, 3, 1024, 1024]);
  assert.equal(feeds.det.valid.type, "bool");
  assert.deepEqual(feeds.det.valid.dims, [1, 1024, 1024]);
  assert.equal(doc.orono_version, "1.0");
  assert.equal(doc.lines.length, 1);
  const line = doc.lines[0];
  assert.equal(line.orientation, "vertical");
  assert.equal(line.text, vocab[5] + vocab[6]);
  // canvas box x 100..129, y 50..399 on a 200x100 page (scale 5.12): page px = canvas / scale, clipped to w-1/h-1
  assert.ok(Math.abs(line.quad[0][0] - 100 / 5.12) < 1e-6);
  assert.ok(Math.abs(line.quad[1][0] - 129 / 5.12) < 1e-6);
  assert.ok(Math.abs(line.quad[2][1] - Math.min(99, 399 / 5.12)) < 1e-6);
  assert.equal(feeds.v.x.dims[1], 1);
  assert.equal(feeds.v.x.dims[3], 64);
  assert.equal(feeds.v.x.dims[2] % 16, 0);
  assert.equal(feeds.h, undefined);
});

test("validateSessions rejects graphs that do not match the contract", () => {
  const feeds = {};
  const s = makeSessions(feeds);
  assert.throws(() => new OronoWeb({ ort: {}, ...s, detSession: { ...s.detSession, inputNames: ["x"] }, vocab }), /missing valid/);
  assert.throws(() => new OronoWeb({ ort: {}, ...s, detSession: { ...s.detSession, outputNames: ["lem"] }, vocab }), /text_logits/);
  assert.throws(() => new OronoWeb({ ort: {}, ...s, recVerticalSession: { inputNames: ["input"], outputNames: ["logits"] }, vocab }), /missing x/);
  assert.throws(() => new OronoWeb({ ort: {}, ...s, vocab: vocab.slice(1) }), /vocab must be/);
});

const HEX = /^[0-9a-f]{64}$/;

test("recognize() returns a complete Orono 1.0 document with model names and versions", async () => {
  const feeds = {};
  const modelVersions = { detector: "sha256:" + "a".repeat(64), recognizer: "vertical=sha256:" + "b".repeat(64) + ";horizontal=sha256:" + "c".repeat(64) };
  const ocr = new OronoWeb({ ort: { Tensor: FakeTensor }, ...makeSessions(feeds), vocab, modelVersions });
  const doc = await ocr.recognize(pattern(200, 100), { docId: "doc-1" });
  assert.deepEqual(Object.keys(doc).sort(), ["blocks", "doc_id", "lines", "models", "orono_version", "pages", "relations", "schema_version"]);
  assert.equal(doc.schema_version, "0.1");
  assert.equal(doc.orono_version, "1.0");
  assert.equal(doc.doc_id, "doc-1");
  assert.deepEqual(doc.pages, [{ page: 0, width: 200, height: 100 }]);
  for (const stage of ["detector", "recognizer", "reading_order"]) {
    assert.equal(typeof doc.models[stage].name, "string");
    assert.ok(doc.models[stage].name.length > 0);
    assert.equal(typeof doc.models[stage].version, "string");
    assert.ok(doc.models[stage].version.trim().length > 0, `${stage} needs a version`);
  }
  assert.equal(doc.models.detector.version, modelVersions.detector);
  assert.equal(doc.models.recognizer.version, modelVersions.recognizer);
  assert.deepEqual(doc.models.reading_order, { ...READING_ORDER });
  assert.equal(doc.lines.length, 1);
  const line = doc.lines[0];
  assert.equal(line.id, "0:line:0000");
  assert.equal(line.page, 0);
  assert.equal(line.order, 0);
  assert.equal(line.confidence, null);
  assert.ok(line.detection_score > 0.85 && line.detection_score <= 1);
  assert.equal(line.quad.length, 4);
  assert.deepEqual(doc.blocks, [{ id: "b0", type: "text", line_ids: ["0:line:0000"], reading_order: 0 }]);
  assert.deepEqual(doc.relations, []);
});

test("a directly constructed instance records 'unverified' instead of inventing a model version", async () => {
  const ocr = new OronoWeb({ ort: { Tensor: FakeTensor }, ...makeSessions({}), vocab });
  const doc = await ocr.recognize(pattern(200, 100));
  assert.equal(doc.models.detector.version, "unverified");
  assert.equal(doc.models.recognizer.version, "unverified");
});

test("create() records SHA-256 digests of the fetched graph bytes as the model versions", async () => {
  const bytes = { "det.onnx": new Uint8Array([1, 2, 3]), "v.onnx": new Uint8Array([4, 5]), "h.onnx": new Uint8Array([6]) };
  const created = [];
  const sessions = makeSessions({});
  const ort = {
    Tensor: FakeTensor,
    InferenceSession: {
      async create(buf) {
        created.push(buf);
        return buf === bytes["det.onnx"] || buf.length === 3 ? sessions.detSession : sessions.recVerticalSession;
      },
    },
  };
  const realFetch = globalThis.fetch;
  globalThis.fetch = async (url) => {
    if (url === "vocab.json") return { ok: true, json: async () => vocab };
    const b = bytes[url];
    return { ok: true, arrayBuffer: async () => b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength) };
  };
  try {
    const ocr = await OronoWeb.create({ ort, detUrl: "det.onnx", recVerticalUrl: "v.onnx", recHorizontalUrl: "h.onnx", vocabUrl: "vocab.json", executionProviders: ["wasm"] });
    assert.ok(created.every((b) => b instanceof Uint8Array), "graphs are passed to ort as bytes");
    const { createHash } = await import("node:crypto");
    const sha = (u8) => createHash("sha256").update(u8).digest("hex");
    assert.equal(ocr.modelVersions.detector, `sha256:${sha(bytes["det.onnx"])}`);
    assert.equal(ocr.modelVersions.recognizer, `vertical=sha256:${sha(bytes["v.onnx"])};horizontal=sha256:${sha(bytes["h.onnx"])}`);
    assert.match(ocr.modelVersions.detector.slice(7), HEX);
  } finally {
    globalThis.fetch = realFetch;
  }
});

test("PACKAGE_VERSION equals package.json", () => {
  assert.equal(JSON.parse(readFileSync(join(here, "../package.json"), "utf8")).version, PACKAGE_VERSION);
  assert.equal(READING_ORDER.version, "d001dad2013ceabb5736ff8d637474e443eb73c2");
});
