import { createHash, randomUUID } from "node:crypto";
import { createReadStream, createWriteStream } from "node:fs";
import { mkdir, readFile, rename, rm, stat, writeFile } from "node:fs/promises";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { Transform } from "node:stream";
import { pipeline } from "node:stream/promises";
import { parseManifest, validateOrder } from "@orono-ocr/web/model-manifest";

const MODEL_URL = "https://huggingface.co/Mori-kamiyama/orono-tiny/resolve/main/";
const FILENAMES = {
  detector: "koume_int8_light.onnx",
  recognizer_vertical: "kibinago_v_int8.onnx",
  recognizer_horizontal: "kibinago_h_int8.onnx",
  vocab: "vocab.json",
};
export { parseManifest };

async function readManifest(directory) {
  return readFile(join(directory, "manifest.json"), "utf8").catch((err) => {
    if (err.code !== "ENOENT") throw err;
    return null;
  });
}

async function fileHash(path) {
  const hash = createHash("sha256");
  for await (const bytes of createReadStream(path)) hash.update(bytes);
  return hash.digest("hex");
}

async function loadLocal(directory, entries, missingAllowed = false) {
  const assets = {};
  for (const { role, path, sha256 } of entries) {
    const full = join(directory, path);
    const digest = await fileHash(full).catch((err) => {
      if (err.code !== "ENOENT") throw err;
      return null;
    });
    if (digest === null) {
      if (missingAllowed) return null;
      throw new Error(`missing ${role} at ${full}; see MANIFEST_FORMAT.md for model layout`);
    }
    if (sha256 && digest !== sha256) throw new Error(`SHA-256 mismatch for ${full}`);
    assets[role] = { path: full, sha256: digest };
  }
  return assets;
}

const flat = Object.entries(FILENAMES).map(([role, path]) => ({ role, path }));
const legacyGraphs = [
  { role: "detector", path: "cache/onnx/koume_mixed/koume_fused.int8_light.fdaf1e2ff0.onnx" },
  { role: "recognizer_vertical", path: "cache/onnx/kibinago.vertical.conv_linear.onnx" },
  { role: "recognizer_horizontal", path: "cache/onnx/kibinago.horizontal.conv_linear.onnx" },
];

async function isFile(path) {
  return (await stat(path).catch((err) => {
    if (err.code !== "ENOENT") throw err;
    return null;
  }))?.isFile();
}

async function fetchAsset(path, token, fetcher) {
  const url = new URL(path, MODEL_URL);
  const response = await fetcher(url, {
    headers: token ? { Authorization: `Bearer ${token}` } : {},
    signal: AbortSignal.timeout(5 * 60 * 1000),
  }).catch((err) => {
    throw new Error(`could not download ${path} from Hugging Face: ${err.message}`);
  });
  if ([401, 403, 404].includes(response.status)) {
    throw new Error(`cannot access Mori-kamiyama/orono-tiny/${path} (HTTP ${response.status}); supply a Hugging Face token with access via HF_TOKEN or use --models-dir`);
  }
  if (!response.ok) throw new Error(`Hugging Face download failed for ${path} (HTTP ${response.status})`);
  return response;
}

async function writeAtomic(destination, write) {
  await mkdir(dirname(destination), { recursive: true });
  const temp = `${destination}.${randomUUID()}.tmp`;
  try {
    await write(temp);
    await rename(temp, destination);
  } finally {
    await rm(temp, { force: true });
  }
}

async function downloadFile(entry, destination, token, fetcher) {
  const existing = await fileHash(destination).catch((err) => {
    if (err.code !== "ENOENT") throw err;
    return null;
  });
  if (existing === entry.sha256) return;
  const response = await fetchAsset(entry.path, token, fetcher);
  await writeAtomic(destination, async (temp) => {
    const hash = createHash("sha256");
    const check = new Transform({
      transform(chunk, _encoding, callback) {
        hash.update(chunk);
        callback(null, chunk);
      },
    });
    await pipeline(response.body, check, createWriteStream(temp, { flags: "wx", mode: 0o600 }));
    if (hash.digest("hex") !== entry.sha256) throw new Error(`SHA-256 mismatch for downloaded ${entry.path}`);
  });
}

function snapshot(cache, manifest) {
  return join(cache, "snapshots", createHash("sha256").update(manifest).digest("hex"));
}

async function loadRemote(cache, token, fetcher, order) {
  const cached = await readManifest(cache);
  if (cached !== null) {
    const assets = await Promise.resolve().then(() =>
      loadLocal(snapshot(cache, cached), parseManifest(cached, order), true)).catch((err) => {
      if (!err.message.startsWith("SHA-256 mismatch") && err.message !== "manifest.json has no order_koruri asset") throw err;
      return null;
    });
    if (assets) return assets;
  }

  const manifest = await (await fetchAsset("manifest.json", token, fetcher)).text();
  const entries = parseManifest(manifest, order);
  const directory = snapshot(cache, manifest);
  const assets = {};
  for (const entry of entries) {
    const path = join(directory, entry.path);
    await downloadFile(entry, path, token, fetcher);
    assets[entry.role] = { path, sha256: entry.sha256 };
  }
  await writeAtomic(join(cache, "manifest.json"), (temp) => writeFile(temp, manifest, { flag: "wx", mode: 0o600 }));
  return assets;
}

export async function resolveModels(modelsDir, { home = homedir(), env = process.env, fetcher = fetch, order = "ndl-xycut" } = {}) {
  validateOrder(order);
  const configured = modelsDir ?? env.ORONO_MODELS_DIR;
  const bench = join(home, ".cache", "orono-cpu-bench");
  const directory = configured === undefined || configured === ""
    ? join(bench, "models")
    : resolve(configured.replace(/^~(?=\/|$)/, home));
  const manifest = await readManifest(directory);
  if (manifest !== null) return loadLocal(directory, parseManifest(manifest, order));
  if (order === "koruri") {
    if (configured || await isFile(join(directory, FILENAMES.detector))) {
      throw new Error("koruri requires manifest.json with an order_koruri asset");
    }
    return loadRemote(join(home, ".cache", "orono-ocr", "tiny"), env.HF_TOKEN, fetcher, order);
  }

  if (await isFile(join(directory, FILENAMES.detector))) return loadLocal(directory, flat);
  if (directory === join(bench, "models") && await isFile(join(directory, "vocab.json")) &&
      await isFile(join(bench, legacyGraphs[0].path))) {
    return loadLocal(bench, [...legacyGraphs, { role: "vocab", path: "models/vocab.json" }]);
  }
  if (configured) return loadLocal(directory, flat);
  return loadRemote(join(home, ".cache", "orono-ocr", "tiny"), env.HF_TOKEN, fetcher, order);
}
