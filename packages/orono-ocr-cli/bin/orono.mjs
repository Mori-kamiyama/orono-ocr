#!/usr/bin/env node
import { readFile, writeFile } from "node:fs/promises";
import { extname } from "node:path";
import { parseArgs } from "node:util";
import { validateOrder } from "@orono-ocr/web/model-manifest";
import { resolveModels } from "../src/models.mjs";

const usage = `Usage: orono-ocr [options] IMAGE [IMAGE ...]

Japanese vertical and horizontal page OCR (Node.js 20.9+).
  --size tiny          Model size (default: tiny)
  --models-dir DIR     Local ONNX and vocabulary directory
  --order ORDER       ndl-xycut (default) or koruri
  --format FORMAT      json, text, or markdown (default: json)
  -o, --output FILE    Write to a file (default: stdout)
  --device DEVICE      cpu (default) or cuda
  --batch-size N       Prefetch pages and group line inference (1–64)
  --threads N          CPU threads per ONNX session (default: 1)
  -h, --help           Show this help
  --version            Show package version
`;

function parse(argv) {
  return parseArgs({
    args: argv, allowPositionals: true,
    options: {
      size: { type: "string", default: "tiny" },
      "models-dir": { type: "string" },
      order: { type: "string", default: "ndl-xycut" },
      format: { type: "string", default: "json" },
      output: { type: "string", short: "o" },
      device: { type: "string", default: "cpu" },
      "batch-size": { type: "string" },
      threads: { type: "string", default: "1" },
      help: { type: "boolean", short: "h" },
      version: { type: "boolean" },
    },
  });
}

function render(documents, format) {
  if (format === "json") return JSON.stringify(documents.length === 1 ? documents[0] : documents);
  const separator = format === "markdown" ? "\n\n" : "\n";
  const pageBreak = format === "markdown" ? "\n\n---\n\n" : "\n\f\n";
  return documents.map(({ lines }) => lines.map(({ text }) => text).join(separator)).join(pageBreak);
}

async function main() {
  const { values, positionals } = parse(process.argv.slice(2));
  if (values.help) {
    process.stdout.write(usage);
    return;
  }
  if (values.version) {
    const { version } = JSON.parse(await readFile(new URL("../package.json", import.meta.url), "utf8"));
    console.log(version);
    return;
  }
  if (positionals.length === 0) throw new Error("provide at least one image (see --help)");
  if (values.size !== "tiny") throw new Error("--size must be tiny");
  validateOrder(values.order);
  if (!["json", "text", "markdown"].includes(values.format)) throw new Error("--format must be json, text, or markdown");
  const threads = Number(values.threads);
  if (!/^[0-9]+$/.test(values.threads) || threads < 1 || threads > 2 ** 31 - 1) {
    throw new Error("--threads must be a positive integer");
  }
  if (!["cpu", "cuda"].includes(values.device)) throw new Error("--device must be cpu or cuda");
  const rawBatchSize = values["batch-size"];
  const batchSize = rawBatchSize === undefined ? undefined : Number(rawBatchSize);
  if (rawBatchSize !== undefined && (!/^[0-9]+$/.test(rawBatchSize) || batchSize < 1 || batchSize > 64)) {
    throw new Error("--batch-size must be an integer from 1 to 64");
  }
  const pdf = positionals.find((path) => extname(path).toLowerCase() === ".pdf");
  if (pdf !== undefined) throw new Error(`${pdf}: PDF is not supported in the Node CLI yet; use the Python package (orono-ocr)`);

  const assets = await resolveModels(values["models-dir"], { order: values.order });
  // Native ONNX Runtime reads this when it initializes.
  process.env.ORT_DISABLE_TELEMETRY = "1";
  const { recognizePaths } = await import("../src/ocr.mjs");
  const payload = render(await recognizePaths(positionals, assets, threads, values.order, { device: values.device, batchSize }), values.format) + "\n";
  if (values.output === undefined) process.stdout.write(payload);
  else await writeFile(values.output, payload, "utf8");
}

try {
  await main();
} catch (err) {
  process.stderr.write(`orono-ocr: ${err.message}\n`);
  process.exitCode = 1;
}
