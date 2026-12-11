import { readFile, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import * as ort from "onnxruntime-node";
import { resolveModels } from "../src/models.mjs";
import { recognizePaths } from "../src/ocr.mjs";

const [root, output, device, batch, order, route, layout] = process.argv.slice(2);
const manifest = JSON.parse(await readFile(resolve(root, "bench/manifest.json"), "utf8"));
const paths = manifest.pages.map(({ id }) => resolve(root, "bench/images", id + ".jpg"));
const start = performance.now();
const assets = await resolveModels(resolve(root, route === "int8" ? "bundle" : "bundle_fp32"), { order });
const bundleMs = performance.now() - start;
const totals = {};
const inferenceStart = performance.now();
const documents = await recognizePaths(paths, assets, 3, order, {
  device,
  mergePageLines: layout === "grouped",
  batchSize: batch === "seq" ? undefined : Number(batch),
  timing(name, ms) {
    totals[name] = (totals[name] ?? 0) + ms;
  },
});
const totalMs = performance.now() - inferenceStart;
await writeFile(output, JSON.stringify({
  version: ort.env.versions.node,
  providers: ort.listSupportedBackends().map(({ name }) => name),
  stage_seconds: Object.fromEntries(Object.entries(totals).map(([name, ms]) => [name, ms / 1000])),
  startup_seconds: (bundleMs + totals.session_init) / 1000,
  inference_seconds: (totalMs - totals.session_init - totals.session_release) / 1000,
  documents,
}));
