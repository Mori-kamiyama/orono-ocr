import { readFileSync } from "node:fs";
import { DET_IO, REC_IO } from "../src/index.mjs";

export const vocab = JSON.parse(readFileSync(new URL("../assets/vocab.json", import.meta.url), "utf8"));

/** Same closed-form pattern as scripts/gen_golden.py (`pattern`). */
export function pattern(width, height) {
  const data = new Uint8ClampedArray(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const o = (y * width + x) * 4;
      for (let c = 0; c < 3; c++) data[o + c] = (x * 7 + y * 13 + c * 50 + ((x * y) % 17) * 3) % 256;
      data[o + 3] = 255;
    }
  }
  return { width, height, data };
}

export class FakeTensor {
  constructor(type, data, dims) { this.type = type; this.data = data; this.dims = dims; }
}

export function makeSessions(feeds) {
  const mapSize = DET_IO.size * DET_IO.size;
  const detSession = {
    inputNames: ["x", "valid"],
    outputNames: ["lem", "page_tokens", "text_logits", "image_logits"],
    async run(feed) {
      feeds.det = feed;
      const data = new Float32Array(2 * mapSize).fill(-9);
      for (let y = 50; y < 400; y++) {
        for (let x = 100; x < 130; x++) data[y * DET_IO.size + x] = 9;
        for (let x = 112; x < 118; x++) data[mapSize + y * DET_IO.size + x] = 9;
      }
      return { text_logits: new FakeTensor("float32", data, [1, 2, DET_IO.size, DET_IO.size]) };
    },
  };
  const rec = (name) => ({
    inputNames: ["x"],
    outputNames: ["logits"],
    async run(feed) {
      feeds[name] = feed;
      const [, , h, w] = feed.x.dims;
      const T = (name === "v" ? h : w) / 16;
      const data = new Float32Array(T * REC_IO.vocabSize);
      for (let t = 0; t < T; t++) data[t * REC_IO.vocabSize] = 5; // blank everywhere
      data[0 * REC_IO.vocabSize + 5] = 9;
      data[0 * REC_IO.vocabSize] = 0;
      data[2 * REC_IO.vocabSize + 6] = 9;
      data[2 * REC_IO.vocabSize] = 0;
      return { logits: new FakeTensor("float32", data, [1, T, REC_IO.vocabSize]) };
    },
  });
  return { detSession, recVerticalSession: rec("v"), recHorizontalSession: rec("h") };
}
