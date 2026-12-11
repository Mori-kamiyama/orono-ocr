// Prints the document produced through stub ONNX sessions (no models needed) for the Python canonical check.
import { OronoWeb } from "../src/index.mjs";
import { FakeTensor, makeSessions, pattern, vocab } from "./helpers.mjs";

const modelVersions = { detector: "sha256:" + "a".repeat(64), recognizer: "vertical=sha256:" + "b".repeat(64) + ";horizontal=sha256:" + "c".repeat(64) };
const ocr = new OronoWeb({ ort: { Tensor: FakeTensor }, ...makeSessions({}), vocab, modelVersions });
console.log(JSON.stringify(await ocr.recognize(pattern(200, 100), { docId: "web-mock" })));
