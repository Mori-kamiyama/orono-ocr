import { test } from "node:test";
import assert from "node:assert/strict";
import { maxRegretDecode } from "../src/koruri_features.mjs";
import { parseManifest } from "../src/model_manifest.mjs";
import { OronoWeb } from "../src/index.mjs";

test("max-regret decoder handles one line and stable ties without premature cycles", () => {
  assert.deepEqual(maxRegretDecode([0], [0], 0), []);
  assert.deepEqual(maxRegretDecode([0, 1, 1, 0], [0, 1, 1, 0], 1), [0]);
  const tied = new Float32Array(9);
  assert.deepEqual(maxRegretDecode(tied, tied, 2), [0, 1]);
  const next = [0, 12, -2, 5, 10, 0, -2, 3, -2, -2, 0, 9, 5, 1, 4, 0];
  const prev = [0, 10, -2, 5, 12, 0, -2, 1, -2, -2, 0, 4, 5, 3, 9, 0];
  assert.deepEqual(maxRegretDecode(next, prev, 3), [0, 1, 2]);
});

test("manifest rejects duplicate optional roles even in NDL mode", () => {
  const entries = ["detector", "recognizer_vertical", "recognizer_horizontal", "vocab", "order_koruri"]
    .map((role) => ({ role, path: role, sha256: "a".repeat(64) }));
  assert.equal(parseManifest(JSON.stringify(entries)).length, 4);
  assert.equal(parseManifest(JSON.stringify(entries), "koruri").length, 5);
  assert.throws(() => parseManifest(JSON.stringify([...entries, { ...entries.at(-1), path: "other" }])), /duplicate asset/);
});

test("browser Gold5 requires a verified manifest", async () => {
  await assert.rejects(OronoWeb.create({ order: "koruri" }), /requires manifestUrl/);
});

test("OronoWeb reading_order metadata uses neutral Koruri name for Gold107+O7 and Gold5 SHAs, keeping NDL default", async () => {
  const detOutputs = {
    text_logits: { dims: [1, 2, 1024, 1024], data: new Float32Array(2 * 1024 * 1024).fill(-5) },
    image_logits: { dims: [1, 1, 256, 256], data: new Float32Array(256 * 256) },
    lem: { dims: [1, 64, 256, 256], data: new Float32Array(64 * 256 * 256) },
    page_tokens: { dims: [1, 8, 64], data: new Float32Array(8 * 64) },
  };
  const fakeOrt = {
    Tensor: class { constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; } },
  };
  const detSession = {
    inputNames: ["x", "valid"],
    outputNames: ["lem", "page_tokens", "text_logits", "image_logits"],
    run: async () => detOutputs,
  };
  const recSession = { inputNames: ["x"], outputNames: ["logits"], run: async () => ({ logits: { dims: [1, 1, 8708], data: new Float32Array(8708) } }) };
  const orderSession = {
    inputNames: [
      "line_geo", "pair_geo", "cand_idx", "head_ids", "tail_ids", "head_cls", "tail_cls",
      "text_meta", "centers", "starts", "ends", "u", "normal", "length", "thickness",
      "page_wh", "lem", "pse_prob", "img_prob", "page_tokens",
    ],
    outputNames: ["next_logits", "prev_logits"],
    run: async () => ({ next_logits: { data: new Float32Array([0]) }, prev_logits: { data: new Float32Array([0]) } }),
  };
  const vocab = ["", ...Array.from({ length: 8707 }, (_, i) => String.fromCharCode(0x4e00 + (i % 100)))];
  const blank = { width: 64, height: 64, data: new Uint8ClampedArray(64 * 64 * 4).fill(255) };

  const ndlOcr = new OronoWeb({ ort: fakeOrt, detSession, recVerticalSession: recSession, recHorizontalSession: recSession, vocab });
  const ndlDoc = await ndlOcr.readImageData(blank, { docId: "blank.png" });
  assert.equal(ndlDoc.models.reading_order.name, "NDLOCR-Lite block XY-cut");

  for (const sha of [
    "sha256:43fda8878016c4644df337a7f1f71ce2cb74b92b3fb7e9e471f4d8965efc59ce",
    "sha256:4831fce543b8fe15ef1f3601f921844a6c4df50e6845a30f228b5e554c01ad9b",
  ]) {
    const koruriOcr = new OronoWeb({
      ort: fakeOrt, detSession, recVerticalSession: recSession, recHorizontalSession: recSession,
      vocab, order: "koruri", orderSession, modelVersions: { readingOrder: sha },
    });
    const doc = await koruriOcr.readImageData(blank, { docId: "blank.png" });
    assert.equal(doc.models.reading_order.name, "Koruri");
    assert.equal(doc.models.reading_order.version, sha);
    assert.doesNotMatch(doc.models.reading_order.name, /Gold5/);
  }
});
