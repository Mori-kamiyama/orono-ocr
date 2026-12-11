#!/usr/bin/env node
// Run both CLIs on the same initial prefix of the fixed VJRODa61 page list.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs, isDeepStrictEqual } from "node:util";

const { values } = parseArgs({ options: {
  dataset: { type: "string", default: join(process.env.CPU_BENCH_ROOT ?? join(homedir(), ".cache", "orono-cpu-bench"), "vjroda-v1") },
  reference: { type: "string", default: join(homedir(), ".local/share/openresearch/files/ocr-ai-sota/orono-release-eval/tiny-light-order61/ndl.jsonl") },
  count: { type: "string", default: "10" },
  "models-dir": { type: "string" },
  "python-models-dir": { type: "string" },
  "python-json": { type: "string" },
  threads: { type: "string", default: "1" },
} });
const count = Number(values.count);
if (!Number.isInteger(count) || count < 10 || count > 61) throw new Error("--count must be an integer from 10 to 61");

const jsonl = (path) => readFileSync(path, "utf8").trim().split("\n").map((row) => JSON.parse(row));
const selection = jsonl(values.reference);
const pageIds = selection.map(({ doc_id }) => doc_id).slice(0, count);
if (pageIds.length !== count || new Set(pageIds).size !== count) throw new Error("reference did not provide the requested distinct pages");
const dataset = resolve(values.dataset);
const manifest = new Map(JSON.parse(readFileSync(join(dataset, "manifest.json"), "utf8")).pages.map((page) => [page.id, page]));
const images = pageIds.map((id) => {
  const path = join(dataset, "images", `${id}.jpg`);
  if (createHash("sha256").update(readFileSync(path)).digest("hex") !== manifest.get(id)?.image_sha256) {
    throw new Error(`dataset image SHA-256 mismatch: ${id}`);
  }
  return path;
});
const truth = new Map(jsonl(join(dataset, "rw_data_texts.jsonl")).map(({ id, text }) => [id, text.replace(/<\/?(?:header|footer|caption)>/g, "")]));
const pythonProject = fileURLToPath(new URL("../../orono-ocr/", import.meta.url));
const nodeCli = fileURLToPath(new URL("../bin/orono.mjs", import.meta.url));

function validateDocs(docs) {
  if (!Array.isArray(docs) || !isDeepStrictEqual(docs.map(({ doc_id }) => doc_id), images.map((image) => basename(image)))) {
    throw new Error("OCR documents have unexpected page IDs or order");
  }
  return docs;
}

function run(command, args) {
  const start = performance.now();
  const out = execFileSync(command, args, {
    encoding: "utf8",
    stdio: ["ignore", "pipe", "inherit"],
    maxBuffer: 128 * 1024 * 1024,
    env: { ...process.env, ORT_DISABLE_TELEMETRY: "1" },
  });
  return { docs: validateDocs(JSON.parse(out)), seconds: (performance.now() - start) / 1000 };
}

const nodeArgs = ["--threads", values.threads];
if (values["models-dir"] !== undefined) nodeArgs.push("--models-dir", values["models-dir"]);
const js = run(process.execPath, [nodeCli, ...nodeArgs, "--", ...images]);
const pythonModels = values["python-models-dir"] ?? values["models-dir"];
const pythonArgs = pythonModels === undefined ? [] : ["--models-dir", pythonModels];
const py = values["python-json"]
  ? { docs: validateDocs(JSON.parse(readFileSync(values["python-json"], "utf8")).slice(0, count)) }
  : run("uv", ["run", "--project", pythonProject, "--locked", "--no-dev", "orono-ocr",
    "--size", "tiny", "--order", "ndl-xycut", "--det-threads", "1", "--rec-threads", "1", ...pythonArgs, "--", ...images]);

function bbox({ quad }) {
  const xs = quad.map(([x]) => x);
  const ys = quad.map(([, y]) => y);
  return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
}

function iou([x0, y0, x1, y1], [a0, b0, a1, b1]) {
  const overlap = Math.max(0, Math.min(x1, a1) - Math.max(x0, a0))
    * Math.max(0, Math.min(y1, b1) - Math.max(y0, b0));
  return overlap / ((x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap);
}

function match(left, right) {
  const candidates = [];
  for (const [i, a] of left.map(bbox).entries()) {
    for (const [j, b] of right.map(bbox).entries()) {
      const score = iou(a, b);
      if (score >= 0.5) candidates.push({ i, j, score });
    }
  }
  const paired = new Map();
  const used = new Set();
  for (const { i, j } of candidates.sort((a, b) => b.score - a.score)) {
    if (paired.has(i) || used.has(j)) continue;
    paired.set(i, j);
    used.add(j);
  }
  return paired;
}

// Python's scorer normalizes Unicode to NFKC and drops characters matched by re's \s.
const normalizedChars = (text) => [...text.normalize("NFKC").replace(/[\p{White_Space}\u001c-\u001f]/gu, "")];

function edits(a, b) {
  let prev = Uint32Array.from({ length: b.length + 1 }, (_, i) => i);
  let next = new Uint32Array(b.length + 1);
  for (let i = 0; i < a.length; i++) {
    next[0] = i + 1;
    for (let j = 0; j < b.length; j++) {
      next[j + 1] = Math.min(next[j] + 1, prev[j + 1] + 1, prev[j] + Number(a[i] !== b[j]));
    }
    [prev, next] = [next, prev];
  }
  return prev[b.length];
}

const pct = (errors, chars, digits = 2) => chars ? (100 * errors / chars).toFixed(digits) + "%" : "n/a";
const totals = { gold: 0, python: 0, jsEdits: 0, pyEdits: 0, difference: 0,
  nodeLines: 0, pythonLines: 0, equalCount: 0, equalText: 0, equalOrder: 0, exactQuads: 0, matched: 0, maxDiff: 0 };
console.log("| VJRODa page | Node/Python lines | Matched | Text identical | Order identical | Max coordinate Δ px | Node CER | Python CER |");
console.log("| --- | ---: | ---: | --- | --- | ---: | ---: | ---: |");
for (const [index, id] of pageIds.entries()) {
  const left = [...js.docs[index].lines].sort((a, b) => a.order - b.order);
  const right = [...py.docs[index].lines].sort((a, b) => a.order - b.order);
  const leftText = left.map(({ text }) => text).join("");
  const rightText = right.map(({ text }) => text).join("");
  const paired = match(left, right);
  let maxDiff = 0;
  for (const [i, j] of paired) {
    let lineDiff = 0;
    for (let p = 0; p < 4; p++) {
      for (let axis = 0; axis < 2; axis++) {
        lineDiff = Math.max(lineDiff, Math.abs(left[i].quad[p][axis] - right[j].quad[p][axis]));
      }
    }
    totals.exactQuads += Number(lineDiff === 0);
    maxDiff = Math.max(maxDiff, lineDiff);
  }
  totals.matched += paired.size;
  const order = paired.size === left.length && paired.size === right.length &&
    left.every((_, i) => paired.get(i) === i);
  const gold = normalizedChars(truth.get(id));
  const node = normalizedChars(leftText);
  const python = normalizedChars(rightText);
  const jsEdits = edits(gold, node);
  const pyEdits = edits(gold, python);
  totals.nodeLines += left.length;
  totals.pythonLines += right.length;
  totals.equalCount += Number(left.length === right.length);
  totals.equalText += Number(leftText === rightText);
  totals.equalOrder += Number(order);
  totals.maxDiff = Math.max(totals.maxDiff, maxDiff);
  totals.gold += gold.length;
  totals.python += python.length;
  totals.jsEdits += jsEdits;
  totals.pyEdits += pyEdits;
  totals.difference += edits(python, node);
  console.log(`| ${id} | ${left.length}/${right.length} | ${paired.size} | ${leftText === rightText ? "yes" : "no"} | ${order ? "yes" : "no"} | ${paired.size ? maxDiff.toFixed(5) : "n/a"} | ${pct(jsEdits, gold.length)} | ${pct(pyEdits, gold.length)} |`);
}
const { detector, recognizer } = py.docs[0].models;
const expected = [detector.onnx_sha256, recognizer.vertical_onnx_sha256, recognizer.horizontal_onnx_sha256];
const actual = [js.docs[0].models.detector, js.docs[0].models.recognizer].flatMap(({ version }) =>
  [...version.matchAll(/sha256:([a-f0-9]{64})/g)].map((match) => match[1]));
console.log(`\nDetector and recognizer ONNX SHA-256 match Python: ${isDeepStrictEqual(actual, expected) ? "yes" : "no"}`);
console.log(`Line counts Node/Python: ${totals.nodeLines}/${totals.pythonLines}. Equal line counts ${totals.equalCount}/${count}, equal text ${totals.equalText}/${count}, equal order ${totals.equalOrder}/${count}. Exact matched quads ${totals.exactQuads}/${totals.matched}. Maximum matched corner difference ${totals.maxDiff} px.`);
console.log(`Micro CER vs ground truth (${totals.gold} chars): Node ${pct(totals.jsEdits, totals.gold)} (${totals.jsEdits} edits), Python ${pct(totals.pyEdits, totals.gold)} (${totals.pyEdits} edits)`);
console.log(`Node vs Python micro CER (${totals.python} Python chars): ${pct(totals.difference, totals.python, 5)} (${totals.difference} edits)`);
console.log(`Node CLI wall time including session initialization: ${js.seconds.toFixed(3)} s, ${(count / js.seconds).toFixed(3)} pages/s (${values.threads} thread(s))`);
if (py.seconds !== undefined) console.log(`Python CLI wall time including initialization: ${py.seconds.toFixed(3)} s, ${(count / py.seconds).toFixed(3)} pages/s (1 thread)`);
