// Optional smoke test against the real cached ONNX graphs with onnxruntime-web (WASM, Node).
// Skipped unless both are set:
//   ORONO_ORT_WEB   path to an onnxruntime-web install (its package directory)
//   ORONO_ONNX_DIR  ~/.cache/orono-cpu-bench/cache/onnx
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync, existsSync } from "node:fs";
import { createRequire } from "node:module";
import { join } from "node:path";
import { DET_IO, OronoWeb, REC_IO } from "../src/index.mjs";

const ortDir = process.env.ORONO_ORT_WEB;
const onnxDir = process.env.ORONO_ONNX_DIR;
const enabled = Boolean(ortDir && onnxDir && existsSync(ortDir) && existsSync(onnxDir));
const vocab = JSON.parse(readFileSync(new URL("../assets/vocab.json", import.meta.url), "utf8"));

test("real graphs: names, dtypes and shapes through onnxruntime-web match the contract", { skip: !enabled }, async () => {
  const ort = createRequire(join(ortDir, "package.json"))(ortDir);
  ort.env.wasm.numThreads = 1;
  const opts = { executionProviders: ["wasm"] };
  const det = await ort.InferenceSession.create(join(onnxDir, "koume_mixed/koume_fused.int8_light.fdaf1e2ff0.onnx"), opts);
  const recV = await ort.InferenceSession.create(join(onnxDir, "kibinago.vertical.conv_linear.onnx"), opts);
  const recH = await ort.InferenceSession.create(join(onnxDir, "kibinago.horizontal.conv_linear.onnx"), opts);
  OronoWeb.validateSessions({ detSession: det, recVerticalSession: recV, recHorizontalSession: recH, vocab });

  // a blank white page must run end to end through the real graphs and yield no lines
  const ocr = new OronoWeb({ ort, detSession: det, recVerticalSession: recV, recHorizontalSession: recH, vocab });
  const width = 300, height = 200;
  const data = new Uint8ClampedArray(width * height * 4).fill(255);
  const doc = await ocr.readImageData({ width, height, data }, { docId: "blank" });
  assert.equal(doc.lines.length, 0);

  // recognizer output length is frames = length / 16 for both orientations
  const x = new ort.Tensor("float32", new Float32Array(64 * 160), [1, 1, 64, 160]);
  const h = (await recH.run({ [REC_IO.input]: x }))[REC_IO.output];
  assert.deepEqual(h.dims, [1, 10, REC_IO.vocabSize]);
  const xv = new ort.Tensor("float32", new Float32Array(160 * 64), [1, 1, 160, 64]);
  const v = (await recV.run({ [REC_IO.input]: xv }))[REC_IO.output];
  assert.deepEqual(v.dims, [1, 10, REC_IO.vocabSize]);

  // the detector rejects a feed without `valid` (what the pre-fix code did) and accepts the contract feed
  const size = DET_IO.size;
  const feed = {
    [DET_IO.inputs.image]: new ort.Tensor("float32", new Float32Array(3 * size * size), [1, 3, size, size]),
  };
  await assert.rejects(det.run(feed));
  feed[DET_IO.inputs.valid] = new ort.Tensor("bool", new Uint8Array(size * size), [1, size, size]);
  const out = await det.run(feed);
  assert.deepEqual(out[DET_IO.outputs.textLogits].dims, [1, 2, size, size]);
  assert.deepEqual(out.lem.dims, [1, 64, 256, 256]);
});
