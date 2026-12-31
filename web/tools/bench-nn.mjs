// CPU（WASM）でのニューラルネットワークの速さを測る（node tools/bench-nn.mjs）
import * as ort from 'onnxruntime-web';
import { readFileSync } from 'node:fs';
ort.env.wasm.numThreads = +(process.argv[2] ?? 1);
const sess = await ort.InferenceSession.create(readFileSync(new URL('../model.onnx', import.meta.url)), { executionProviders: ['wasm'] });
for (const b of [1, 4, 8, 16]) {
  const x = new ort.Tensor('float32', new Float32Array(b * 119 * 81), [b, 119, 9, 9]);
  await sess.run({ x });
  const t = performance.now(); const n = 5;
  for (let i = 0; i < n; i++) await sess.run({ x });
  const ms = (performance.now() - t) / n;
  console.log(`threads=${ort.env.wasm.numThreads} batch=${b}: ${ms.toFixed(1)} ms/回  ${(b * 1000 / ms).toFixed(0)} 局面/秒`);
}
