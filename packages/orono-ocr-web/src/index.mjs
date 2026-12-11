/**
 * @orono-ocr/web — Client-side Japanese vertical & horizontal page OCR via ONNX Runtime Web.
 *
 * ONNX contract (verified against the cached models with `scripts/dump_onnx_io.py`, see
 * `test/fixtures/onnx-io-contract.json`):
 *   detector (Koume, FP32 `koume_fused.fp32.onnx` / INT8 light):
 *     inputs  x [1,3,1024,1024] float32, valid [1,1024,1024] bool
 *     outputs lem, page_tokens, text_logits [1,2,1024,1024], image_logits   (text_logits is the one used here)
 *   recognizer (Kibinago / Maguro / Shirauo, vertical and horizontal graphs):
 *     input  x [batch,1,length,64] (vertical) or [batch,1,64,length] (horizontal), length = frames*16
 *     output logits [batch,frames,8708]  (index 0 = CTC blank)
 */

import { ctcGreedyDecode, prepareLineTensor, rectifyLineTensor, toGray } from "./ctc.mjs";
import { buildDetectorInputs, letterboxGeometry } from "./letterbox.mjs";
import { expandDetectorLogits, expandPse } from "./pse.mjs";
import { pageDetection } from "./rotated_quad.mjs";
import { sortReadingOrder } from "./xycut.mjs";
import { PACKAGE_VERSION, READING_ORDER } from "./version.mjs";
import { sortNdlReadingOrder } from "./ndl_xycut.mjs";
import { BASE_ROLES, GOLD5_ROLE, parseManifest, validateOrder } from "./model_manifest.mjs";
import { GOLD5_INPUTS, KOUME_CONTEXT_OUTPUTS, POINTER_OUTPUTS, sortKoruriReadingOrder } from "./order_koruri.mjs";

export { PACKAGE_VERSION, READING_ORDER, buildDetectorInputs, ctcGreedyDecode, expandPse, letterboxGeometry, prepareLineTensor, rectifyLineTensor, sortNdlReadingOrder, sortReadingOrder, toGray };

export const DET_IO = Object.freeze({
  size: 1024,
  inputs: Object.freeze({ image: "x", valid: "valid" }),
  outputs: Object.freeze({ textLogits: "text_logits" }),
});
export const REC_IO = Object.freeze({ input: "x", output: "logits", vocabSize: 8708 });

/** Hex SHA-256 of bytes (WebCrypto, available in browsers and Node >= 19). */
export async function sha256Hex(bytes) {
  const digest = await globalThis.crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

function requireNames(kind, actual, wanted) {
  const missing = wanted.filter((n) => !actual.includes(n));
  if (missing.length) {
    throw new Error(`${kind} ONNX graph does not match the Orono contract: missing ${missing.join(", ")} (has ${actual.join(", ")})`);
  }
}

export class OronoWeb {
  /**
   * `modelVersions` ({detector, recognizer}) are the version strings recorded in `models` of every document;
   * `create()` fills them with SHA-256 digests of the loaded graph files. A directly constructed instance without
   * them records "unverified" instead of inventing a version.
   */
  constructor({
    ort, detSession, recVerticalSession, recHorizontalSession, vocab,
    order = "ndl-xycut", orderSession, modelVersions = {},
  }) {
    validateOrder(order);
    OronoWeb.validateSessions({ detSession, recVerticalSession, recHorizontalSession, vocab });
    this.detectorOutputs = [DET_IO.outputs.textLogits];
    if (order === "koruri") {
      if (!orderSession) throw new Error("koruri requires a Gold5 ONNX session");
      this.detectorOutputs.push(...KOUME_CONTEXT_OUTPUTS);
      requireNames("Koume detector output for Koruri Gold5", detSession.outputNames, this.detectorOutputs);
      requireNames("Koruri Gold5 input", orderSession.inputNames, GOLD5_INPUTS);
      requireNames("Koruri Gold5 output", orderSession.outputNames, POINTER_OUTPUTS);
    }
    this.order = order;
    this.orderSession = orderSession;
    this.modelVersions = {
      detector: modelVersions.detector ?? "unverified",
      recognizer: modelVersions.recognizer ?? "unverified",
      readingOrder: modelVersions.readingOrder ?? "unverified",
    };
    this.ort = ort;
    this.detSession = detSession;
    this.recVerticalSession = recVerticalSession;
    this.recHorizontalSession = recHorizontalSession;
    this.vocab = vocab;
  }

  /** Check input/output names and the vocabulary length before running anything. */
  static validateSessions({ detSession, recVerticalSession, recHorizontalSession, vocab }) {
    requireNames("detector input", detSession.inputNames, [DET_IO.inputs.image, DET_IO.inputs.valid]);
    requireNames("detector output", detSession.outputNames, [DET_IO.outputs.textLogits]);
    for (const [kind, s] of [["vertical recognizer", recVerticalSession], ["horizontal recognizer", recHorizontalSession]]) {
      requireNames(`${kind} input`, s.inputNames, [REC_IO.input]);
      requireNames(`${kind} output`, s.outputNames, [REC_IO.output]);
    }
    if (!Array.isArray(vocab) || vocab.length !== REC_IO.vocabSize || vocab[0] !== "" ||
        vocab.slice(1).some((char) => typeof char !== "string" || !char)) {
      throw new Error(`vocab must be an array of ${REC_IO.vocabSize} entries with vocab[0] = "" (CTC blank); got ${Array.isArray(vocab) ? vocab.length : typeof vocab}`);
    }
  }

  /**
   * Load a verified model bundle from manifestUrl. Existing direct asset URLs
   * are supported for NDL XY-cut. Koruri requires a manifest and runs on WASM.
   */
  static async create({
    ort, manifestUrl, detUrl, recVerticalUrl, recHorizontalUrl, vocabUrl,
    order = "ndl-xycut", executionProviders = ["webgpu", "wasm"],
  }) {
    validateOrder(order);
    const fetchAsset = async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error(`Failed to fetch model asset (HTTP ${response.status})`);
      return response;
    };
    let entries;
    if (manifestUrl !== undefined) {
      if ([detUrl, recVerticalUrl, recHorizontalUrl, vocabUrl].some((url) => url !== undefined)) {
        throw new Error("use either manifestUrl or individual model URLs");
      }
      const response = await fetchAsset(manifestUrl);
      entries = parseManifest(await response.text(), order).map(({ role, path, sha256 }) =>
        ({ role, url: new URL(path, response.url), sha256 }));
    } else {
      if (order === "koruri") throw new Error("koruri requires manifestUrl with an order_koruri asset");
      entries = BASE_ROLES.map((role, i) => ({ role, url: [detUrl, recVerticalUrl, recHorizontalUrl, vocabUrl][i] }));
      if (entries.some(({ url }) => !url)) throw new Error("provide manifestUrl or all four model URLs");
    }
    let vocab;
    const assets = new Map(await Promise.all(entries.filter(({ role }) => role !== "vocab").map(async ({ role, url, sha256 }) => {
      const bytes = new Uint8Array(await (await fetchAsset(url)).arrayBuffer());
      const digest = await sha256Hex(bytes);
      if (sha256 && digest !== sha256) throw new Error(`SHA-256 mismatch for ${role}`);
      return [role, { bytes, version: `sha256:${digest}` }];
    })));

    const vocabEntry = entries.find(({ role }) => role === "vocab");
    const vocabResponse = await fetchAsset(vocabEntry.url);
    if (vocabEntry.sha256) {
      const bytes = await vocabResponse.arrayBuffer();
      if (await sha256Hex(bytes) !== vocabEntry.sha256) throw new Error("SHA-256 mismatch for vocab");
      vocab = JSON.parse(new TextDecoder().decode(bytes));
    } else {
      vocab = await vocabResponse.json();
    }
    const sessions = [];
    const createSession = async (role, providers) => {
      const session = await ort.InferenceSession.create(assets.get(role).bytes, { executionProviders: providers });
      sessions.push(session);
      return session;
    };
    try {
      const detSession = await createSession("detector", executionProviders);
      const recVerticalSession = await createSession("recognizer_vertical", executionProviders);
      const recHorizontalSession = await createSession("recognizer_horizontal", executionProviders);
      const orderSession = order === "koruri" ? await createSession(GOLD5_ROLE, ["wasm"]) : undefined;
      return new OronoWeb({
        ort, detSession, recVerticalSession, recHorizontalSession, vocab, order, orderSession,
        modelVersions: {
          detector: assets.get("detector").version,
          recognizer: `vertical=${assets.get("recognizer_vertical").version};horizontal=${assets.get("recognizer_horizontal").version}`,
          readingOrder: assets.get(GOLD5_ROLE)?.version,
        },
      });
    } catch (err) {
      await Promise.allSettled(sessions.map((session) => session.release()));
      throw err;
    }
  }

  /**
   * Run end-to-end detection -> recognition -> reading order on a browser ImageData.
   * Returns an Orono v1 canonical JSON document (`orono_version: "1.0"`).
   * Fits the tiny pipeline's rotated quads and recognizes lines in directional length buckets.
   */
  /** Alias of `readImageData` (the name the Python `orono_ocr` API uses). */
  async recognize(imageData, options) {
    return this.readImageData(imageData, options);
  }

  async readImageData(imageData, { docId = "browser-image", detScore = 0.85 } = {}) {
    const page = await this.preparePage(imageData, detScore);
    await this.recognizePreparedPages([page]);
    return this.finishPage(page, docId);
  }

  async preparePage(imageData, detScore = 0.85, timing = () => {}) {
    const start = performance.now();
    const { width, height, data } = imageData;
    const size = DET_IO.size;
    const inputs = buildDetectorInputs(imageData, size);

    timing("detector_pre", performance.now() - start);
    const inferStart = performance.now();
    const detOut = await this.detSession.run({
      [DET_IO.inputs.image]: new this.ort.Tensor("float32", inputs.x, [1, 3, size, size]),
      [DET_IO.inputs.valid]: new this.ort.Tensor("bool", inputs.valid, [1, size, size]),
    }, this.detectorOutputs);
    timing("detector_onnx", performance.now() - inferStart);
    const postStart = performance.now();
    const logits = detOut[DET_IO.outputs.textLogits];
    const [, channels, mapH, mapW] = logits.dims;
    if (channels < 2) throw new Error(`text_logits must have 2 channels, got ${channels}`);
    const boxes = expandDetectorLogits(logits.data, inputs.valid, mapW, mapH, detScore);
    const gray = toGray(data, width, height);
    const rawLines = [];

    const groups = new Map();
    for (const b of boxes) {
      const detection = pageDetection(b, inputs, width, height);
      if (!detection) continue;
      const { quad, orientation } = detection;
      const tensor = rectifyLineTensor(gray, width, height, quad, orientation);
      const line = {
        id: `0:line:${String(rawLines.length).padStart(4, "0")}`,
        quad,
        orientation,
        text: "",
        page: 0,
        confidence: null,
        detection_score: b.score,
      };
      rawLines.push(line);
      const key = `${orientation}:${tensor.frames}`;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push({ line, tensor });
    }

    timing("detector_post_and_crop", performance.now() - postStart);
    const page = { width, height, rawLines, groups };
    if (this.order === "koruri") {
      const { valid, scaleX, scaleY } = inputs;
      page.inputs = { size, valid, scaleX, scaleY };
      page.detOut = detOut;
    }
    return page;
  }

  async recognizePreparedPages(pages, timing = () => {}) {
    const groups = new Map();
    if (pages.length > 1) {
      // Keep each crop at its native tensor width. Only equal shapes share a batch.
      for (const page of pages) {
        for (const [key, group] of page.groups) {
          if (!groups.has(key)) groups.set(key, []);
          for (const line of group) groups.get(key).push(line);
        }
      }
    }
    const batches = pages.length === 1 ? pages[0].groups : groups;
    for (const group of batches.values()) {
      const session = group[0].line.orientation === "vertical" ? this.recVerticalSession : this.recHorizontalSession;
      for (let offset = 0; offset < group.length; offset += 32) {
        const batch = group.slice(offset, offset + 32);
        const { dims, frames, data } = batch[0].tensor;
        const packed = new Float32Array(batch.length * data.length);
        batch.forEach(({ tensor }, i) => packed.set(tensor.data, i * data.length));
        const inferStart = performance.now();
        const outputs = await session.run({ [REC_IO.input]: new this.ort.Tensor("float32", packed, [batch.length, ...dims.slice(1)]) });
        timing("recognizer_onnx", performance.now() - inferStart);
        const decodeStart = performance.now();
        const logits = outputs[REC_IO.output];
        const [, T, V] = logits.dims;
        if (V !== this.vocab.length) throw new Error(`recognizer output has ${V} classes but vocab has ${this.vocab.length}`);
        batch.forEach(({ line }, i) => {
          const row = logits.data.subarray(i * T * V, (i + 1) * T * V);
          line.text = ctcGreedyDecode(row, Math.min(T, frames), V, this.vocab);
        });
        timing("recognizer_decode", performance.now() - decodeStart);
      }
    }
  }

  async finishPage({ width, height, rawLines, inputs, detOut }, docId) {
    const orderedIds = this.order === "koruri"
      ? await sortKoruriReadingOrder(this.ort, this.orderSession, rawLines, inputs, detOut)
      : sortNdlReadingOrder(rawLines, width, height);
    const byId = new Map(rawLines.map((ln) => [ln.id, ln]));
    const lines = orderedIds.map((id, idx) => ({ ...byId.get(id), order: idx }));

    return {
      schema_version: "0.1",
      orono_version: "1.0",
      doc_id: docId,
      models: {
        detector: { name: "Koume", version: this.modelVersions.detector, backend: "onnxruntime-web", frame: "rotated" },
        recognizer: { name: "Kibinago", version: this.modelVersions.recognizer, backend: "onnxruntime-web" },
        reading_order: this.order === "koruri"
          ? { name: "Koruri", version: this.modelVersions.readingOrder, backend: "onnxruntime-web" }
          : { ...READING_ORDER },
      },
      pages: [{ page: 0, width, height }],
      lines,
      blocks: lines.map((ln, idx) => ({ id: `b${idx}`, type: "text", line_ids: [ln.id], reading_order: idx })),
      relations: [],
    };
  }
}
