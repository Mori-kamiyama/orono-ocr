import { readFile } from "node:fs/promises";
import { basename } from "node:path";
import { OronoWeb } from "@orono-ocr/web";
import * as ort from "onnxruntime-node";
import sharp from "sharp";

const PDF_ERROR = "PDF is not supported in the Node CLI yet; use the Python package (orono-ocr)";

export async function decodeImage(path) {
  const image = await readFile(path);
  if (image.subarray(0, 5).toString() === "%PDF-") throw new Error(PDF_ERROR);
  const { data, info } = await sharp(image).autoOrient()
    .flatten({ background: "#ffffff" }).toColourspace("srgb").ensureAlpha().raw()
    .toBuffer({ resolveWithObject: true });
  return { width: info.width, height: info.height, data };
}

export async function recognizePaths(paths, assets, threads, order = "ndl-xycut", {
  device = "cpu", batchSize, timing: profile, mergePageLines = device === "cpu",
} = {}) {
  if (device === "cuda" && !ort.listSupportedBackends().some(({ name }) => name === "cuda")) {
    throw new Error("CUDA EP unavailable. Install onnxruntime-node with ONNXRUNTIME_NODE_INSTALL=cuda12 on Linux x64.");
  }
  const timing = profile ?? (() => {});
  const loadStart = performance.now();
  const options = {
    executionProviders: device === "cuda" ? ["cuda"] : ["cpu"],
    intraOpNumThreads: threads,
    interOpNumThreads: 1,
    extra: { session: { intra_op: { allow_spinning: "0" }, inter_op: { allow_spinning: "0" } } },
  };
  const sessions = [];
  try {
    const vocab = JSON.parse(await readFile(assets.vocab.path, "utf8"));
    for (const role of ["detector", "recognizer_vertical", "recognizer_horizontal"]) {
      sessions.push(await ort.InferenceSession.create(assets[role].path, options));
    }
    if (order === "koruri") {
      sessions.push(await ort.InferenceSession.create(assets.order_koruri.path, options));
    }
    const [detSession, recVerticalSession, recHorizontalSession, orderSession] = sessions;
    const graphVersion = (role) => `sha256:${assets[role].sha256}`;
    const ocr = new OronoWeb({
      ort, detSession, recVerticalSession, recHorizontalSession, vocab, order, orderSession,
      modelVersions: {
        detector: graphVersion("detector"),
        readingOrder: orderSession ? graphVersion("order_koruri") : undefined,
        recognizer: `vertical=${graphVersion("recognizer_vertical")};horizontal=${graphVersion("recognizer_horizontal")}`,
      },
    });
    timing("session_init", performance.now() - loadStart);
    const documents = [];
    const decode = async (path) => {
      const start = performance.now();
      try {
        return { image: await decodeImage(path) };
      } catch (error) {
        return { error };
      } finally {
        timing("decode_request_to_callback", performance.now() - start);
      }
    };
    const finish = (document) => {
      document.models.detector.backend = "onnxruntime-node";
      document.models.recognizer.backend = "onnxruntime-node";
      if (orderSession) document.models.reading_order.backend = "onnxruntime-node";
      documents.push(document);
    };
    const loadAhead = new Map();
    const prefetch = (index) => {
      for (let i = index; i < Math.min(index + 3, paths.length); ++i) {
        if (!loadAhead.has(i)) loadAhead.set(i, decode(paths[i]));
      }
    };
    const pending = [];
    for (const [index, path] of paths.entries()) {
      try {
        const docId = basename(path);
        if (batchSize !== undefined) prefetch(index);
        const decodeWait = performance.now();
        const { image, error } = await (loadAhead.get(index) ?? decode(path));
        timing("decode_await", performance.now() - decodeWait);
        loadAhead.delete(index);
        if (error) throw error;
        if (batchSize === undefined && device === "cpu" && !profile) {
          finish(await ocr.readImageData(image, { docId }));
          continue;
        }
        pending.push({ docId, page: await ocr.preparePage(image, 0.85, timing) });
        if (pending.length === (batchSize ?? 1) || index === paths.length - 1) {
          if (mergePageLines) {
            await ocr.recognizePreparedPages(pending.map(({ page }) => page), timing);
          }
          for (const item of pending) {
            if (!mergePageLines) await ocr.recognizePreparedPages([item.page], timing);
            const start = performance.now();
            finish(await ocr.finishPage(item.page, item.docId));
            timing("reading_order", performance.now() - start);
          }
          pending.length = 0;
        }
      } catch (err) {
        throw new Error(`${path}: ${err.message}`, { cause: err });
      }
    }
    return documents;
  } finally {
    const start = performance.now();
    await Promise.all(sessions.map((session) => session.release()));
    timing("session_release", performance.now() - start);
  }
}
