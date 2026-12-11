import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { decodeImage } from "../src/ocr.mjs";

const cli = fileURLToPath(new URL("../bin/orono.mjs", import.meta.url));
const run = (...args) => spawnSync(process.execPath, [cli, ...args], { encoding: "utf8" });

test("help, invalid flags and PDF errors are available before model discovery", async () => {
  assert.match(run("--help").stdout, /Usage: orono-ocr/);
  const { version } = JSON.parse(await readFile(new URL("../package.json", import.meta.url), "utf8"));
  assert.equal(run("--version").stdout.trim(), version);
  assert.match(run("--help").stdout, /koruri/);
  for (const [args, message] of [
    [["--threads", "1e2", "page.png"], /positive integer/],
    [["--size", "large", "page.png"], /--size must be tiny/],
    [["--order", "unknown", "page.png"], /reading order must be/],
    [["--format", "hocr", "page.png"], /--format must be/],
    [["first.jpg", "second.PDF"], /use the Python package/],
  ]) {
    const { status, stdout, stderr } = run(...args);
    assert.equal(status, 1);
    assert.equal(stdout, "");
    assert.match(stderr, message);
  }
});

test("decode applies EXIF orientation and composites transparency over white", async (t) => {
  const dir = await mkdtemp(join(tmpdir(), "orono-decode-"));
  t.after(() => rm(dir, { recursive: true, force: true }));
  const png = join(dir, "transparent.png");
  const jpeg = join(dir, "oriented.jpg");
  await sharp(Buffer.from([255, 0, 0, 0, 0, 0, 0, 255]), { raw: { width: 2, height: 1, channels: 4 } }).png().toFile(png);
  const { data, width, height } = await decodeImage(png);
  assert.equal(width, 2);
  assert.equal(height, 1);
  assert.deepEqual([...data], [255, 255, 255, 255, 0, 0, 0, 255]);

  await sharp({ create: { width: 3, height: 2, channels: 3, background: "red" } })
    .jpeg().withMetadata({ orientation: 6 }).toFile(jpeg);
  const rotated = await decodeImage(jpeg);
  assert.equal(rotated.width, 2);
  assert.equal(rotated.height, 3);

  await writeFile(join(dir, "pdf.png"), "%PDF-");
  await assert.rejects(decodeImage(join(dir, "pdf.png")), /use the Python package/);
});
