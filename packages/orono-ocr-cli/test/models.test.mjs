import test from "node:test";
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseManifest, resolveModels } from "../src/models.mjs";

const entries = ["detector", "recognizer_vertical", "recognizer_horizontal", "vocab"].map((role) => ({
  path: `assets/${role}.bin`,
  sha256: createHash("sha256").update(role).digest("hex"),
  role,
}));
const manifest = JSON.stringify(entries);

async function temporaryHome(t) {
  const home = await mkdtemp(join(tmpdir(), "orono-models-"));
  t.after(() => rm(home, { recursive: true, force: true }));
  return home;
}

test("manifest selects four required roles and rejects unsafe paths and duplicate roles", () => {
  assert.deepEqual(parseManifest(manifest), entries);
  assert.deepEqual(parseManifest(JSON.stringify([...entries, { ...entries[0], path: "extra", role: "python" }])), entries);
  for (const path of ["../detector", "/detector", "assets/%2e%2e/file", "assets\\file"]) {
    assert.throws(() => parseManifest(JSON.stringify([{ ...entries[0], path }, ...entries.slice(1)])), /invalid path/);
  }
  assert.throws(() => parseManifest(JSON.stringify(entries.slice(1))), /no detector/);
  assert.throws(() => parseManifest(JSON.stringify([...entries, { ...entries[0], path: "extra" }])), /duplicate asset/);
});

test("explicit directory wins over ORONO_MODELS_DIR and local manifests are verified", async (t) => {
  const home = await temporaryHome(t);
  const root = join(home, "chosen");
  await mkdir(join(root, "assets"), { recursive: true });
  await writeFile(join(root, "manifest.json"), manifest);
  for (const { path, role } of entries) await writeFile(join(root, path), role);
  const fetcher = () => assert.fail("should stay offline");
  const assets = await resolveModels(root, { home, env: { ORONO_MODELS_DIR: "/missing/models" }, fetcher });
  assert.equal(assets.detector.path, join(root, entries[0].path));
  assert.deepEqual(await resolveModels(undefined, { home, env: { ORONO_MODELS_DIR: root }, fetcher }), assets);
  await writeFile(assets.detector.path, "corrupt");
  await assert.rejects(resolveModels(root, { home, env: {}, fetcher }), /SHA-256 mismatch/);
});

test("authenticated remote download populates only verified cache entries and reuses them offline", async (t) => {
  const home = await temporaryHome(t);
  let bad = true;
  let downloads = 0;
  const fetcher = async (url, opts) => {
    assert.equal(url.origin, "https://huggingface.co");
    assert.equal(opts.headers.Authorization, "Bearer test-token");
    if (url.pathname.endsWith("/manifest.json")) return new Response(manifest);
    const entry = entries.find(({ path }) => url.pathname.endsWith("/" + path));
    downloads++;
    return new Response(bad ? "corrupt" : entry.role);
  };
  const setup = { home, env: { HF_TOKEN: "test-token" }, fetcher };
  await assert.rejects(resolveModels(undefined, setup), /SHA-256 mismatch for downloaded/);
  await assert.rejects(readFile(join(home, ".cache/orono-ocr/tiny/manifest.json")), { code: "ENOENT" });
  bad = false;
  const assets = await resolveModels(undefined, setup);
  assert.equal(downloads, 5);
  assert.equal(await readFile(assets.vocab.path, "utf8"), "vocab");
  const noNetwork = () => assert.fail("cache hit should stay offline");
  assert.deepEqual(await resolveModels(undefined, { home, env: {}, fetcher: noNetwork }), assets);
  await writeFile(assets.vocab.path, "corrupt");
  assert.deepEqual(await resolveModels(undefined, setup), assets);
  assert.equal(downloads, 6);
});

test("private repository errors identify the access needed", async (t) => {
  const home = await temporaryHome(t);
  await assert.rejects(resolveModels(undefined, {
    home, env: {}, fetcher: async () => new Response(null, { status: 401 }),
  }), /Mori-kamiyama\/orono-tiny.+HF_TOKEN or use --models-dir/);
});

test("Gold5 verifies its optional asset only when selected", async (t) => {
  const root = await temporaryHome(t);
  await mkdir(join(root, "assets"), { recursive: true });
  const role = "order_koruri";
  const gold5 = { path: "assets/order.onnx", role, sha256: createHash("sha256").update(role).digest("hex") };
  const options = { order: "koruri" };
  for (const entry of entries) await writeFile(join(root, entry.path), entry.role);
  await writeFile(join(root, "manifest.json"), manifest);
  await assert.rejects(resolveModels(root, options), /no order_koruri asset/);
  await writeFile(join(root, "manifest.json"), JSON.stringify([...entries, gold5]));
  await writeFile(join(root, gold5.path), "corrupt");
  assert.equal((await resolveModels(root)).order_koruri, undefined);
  await assert.rejects(resolveModels(root, options), /SHA-256 mismatch/);
  await writeFile(join(root, gold5.path), role);
  assert.equal((await resolveModels(root, options)).order_koruri.sha256, gold5.sha256);
});
