// ニューラルネットワークの計算（onnxruntime-web）。ブラウザの Worker と Node のテストの両方で使う。
import { N_PLANES } from './shogi.js';

/**
 * ort: onnxruntime-web のモジュール、model: model.onnx の中身（ArrayBuffer / Uint8Array）。
 * providers の順に試し、最初に動いたものを使う。返り値 {backend, batch, evaluate(入力, 局面数) → {policy, winrate}}
 */
export async function createNet(ort, model, providers = ['wasm']) {
  let session = null, backend = null, error = null;
  for (const ep of providers) {
    try {
      session = await ort.InferenceSession.create(model, { executionProviders: [ep], graphOptimizationLevel: 'all' });
      backend = ep;
      break;
    } catch (e) { error = e; }
  }
  if (!session) throw error ?? new Error('ニューラルネットワークを読み込めません');
  // 同じ session を同時に 2 つ動かすと WebGPU では止まってしまうので、1 つずつ順に計算する
  let queue = Promise.resolve();
  const run = async (x, n) => {
    const out = await session.run({ x });
    net.evals += n;
    const v = out.value.data, winrate = new Float32Array(n);
    for (let i = 0; i < n; i++) winrate[i] = 1 / (1 + Math.exp(-v[i]));
    return { policy: out.policy.data, winrate };
  };
  const net = {
    backend,
    batch: backend === 'webgpu' ? 16 : 2, // GPU はまとめて計算するほど速い。CPU はまとめても速くならない
    evals: 0,
    evaluate(planes, n) {
      const x = new ort.Tensor('float32', planes.slice(0, n * N_PLANES * 81), [n, N_PLANES, 9, 9]); // 待つ間に入力が書き換わらないよう写しを取る
      const job = queue.then(() => run(x, n));
      queue = job.catch(() => {});
      return job;
    },
  };
  return net;
}
