// AI の思考を受け持つ Worker。画面と別に動くので、考えている間も操作が止まらない。
// ニューラルネットワークは onnxruntime-web で計算する（WebGPU が使えれば GPU、なければ CPU）。
import { Position } from './shogi.js';
import { think, analyze } from './ai.js';
import { createNet } from './net.js';

export const ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/'; // sw.js と同じ版にする

let netPromise = null;
async function loadNet() {
  let gpu = false;
  try { gpu = !!(await navigator.gpu?.requestAdapter()); } catch { /* WebGPU なし */ }
  const ort = await import(ORT + (gpu ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'));
  ort.env.wasm.wasmPaths = ORT;
  ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
  ort.env.logLevel = 'error';
  const res = await fetch('model.onnx');
  if (!res.ok) throw new Error(`model.onnx を読み込めません (${res.status})`);
  const net = await createNet(ort, new Uint8Array(await res.arrayBuffer()), gpu ? ['webgpu', 'wasm'] : ['wasm']);
  // 読み込んだ AI のファイル。最初に開いたときは Service Worker を通らないので、画面から残すよう頼んでもらう
  const files = performance.getEntriesByType('resource').map((e) => e.name).filter((u) => u.startsWith(ORT) || u.endsWith('/model.onnx'));
  postMessage({ type: 'ready', backend: net.backend, files });
  return net;
}
const getNet = () => (netPromise ??= loadNet().catch((e) => { netPromise = null; throw e; }));

let current = null; // 実行中の仕事 {id, signal}
onmessage = async ({ data }) => {
  if (data.type === 'stop') { if (current) current.signal.stop = true; return; }
  const job = { id: data.id, signal: { stop: false } };
  if (current) current.signal.stop = true; // 新しい仕事が来たら前の仕事はやめる
  current = job;
  try {
    const pos = new Position();
    for (const u of data.moves) {
      const m = pos.parseUsi(u);
      if (!m) throw new Error(`指せない手です: ${u}`);
      pos.push(m);
    }
    const needNet = data.type === 'analyze' || data.level >= 3;
    const net = needNet ? await getNet() : null;
    if (job.signal.stop) return;
    const onInfo = (info) => postMessage({ type: 'info', id: job.id, info });
    const result = data.type === 'analyze'
      ? await analyze(pos, net, { timeMs: data.timeMs, signal: job.signal })
      : await think(pos, data.level, net, { timeMs: data.timeMs, onInfo, signal: job.signal });
    if (!job.signal.stop) postMessage({ type: 'done', id: job.id, result });
  } catch (e) {
    postMessage({ type: 'error', id: job.id, message: String(e?.message ?? e) });
  } finally {
    if (current === job) current = null;
  }
};
