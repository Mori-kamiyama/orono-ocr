import assert from "node:assert/strict";
import * as ort from "onnxruntime-node";

assert.equal(ort.env.versions.node, "1.31.1");
const session = await ort.InferenceSession.create(process.argv[2], {
  executionProviders: ["cuda"],
  extra: { session: { disable_cpu_ep_fallback: "1" } },
});
try {
  const x = new ort.Tensor("float32", Float32Array.from([1, 2, 3, 4]), [1, 1, 2, 2]);
  const { y } = await session.run({ x });
  assert.deepEqual(Array.from(y.data), [2, 4, 6, 8]);
  console.log("CUDA_PREFLIGHT Node", ort.env.versions.node, "cuda");
} finally {
  await session.release();
}
