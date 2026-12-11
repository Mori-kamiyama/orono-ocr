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

export async function recognizePaths(paths, assets, threads, order = "ndl-xycut") {
  const options = {
    executionProviders: ["cpu"],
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
    const documents = [];
    for (const path of paths) {
      try {
        const docId = basename(path);
        const document = await ocr.readImageData(await decodeImage(path), { docId });
        document.models.detector.backend = "onnxruntime-node";
        document.models.recognizer.backend = "onnxruntime-node";
        if (orderSession) document.models.reading_order.backend = "onnxruntime-node";
        documents.push(document);
      } catch (err) {
        throw new Error(`${path}: ${err.message}`, { cause: err });
      }
    }
    return documents;
  } finally {
    await Promise.all(sessions.map((session) => session.release()));
  }
}
