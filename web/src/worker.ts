/// <reference lib="webworker" />
/** 推論 Worker: モデル読み込み・特徴量抽出・推論・境界検出を UI スレッド外で行う。 */
import { Backend, createBackendFromSpec } from './infer/backend';
import { analyze, ModelMeta } from './pipeline';
import type { BoundaryParams } from './segment/boundary';
import type { DecisionParams } from './segment/decision';

export type WorkerRequest =
  | { type: 'init'; modelBase: string; assetBase: string; backend: string }
  | { type: 'analyze'; id: number; wave: Float32Array; params: BoundaryParams; decision?: DecisionParams };

let backend: Backend | null = null;
let meta: ModelMeta | null = null;

async function fetchBuf(url: string): Promise<ArrayBuffer> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.arrayBuffer();
}

self.onmessage = async (ev: MessageEvent<WorkerRequest>) => {
  const msg = ev.data;
  try {
    if (msg.type === 'init') {
      const t0 = performance.now();
      performance.clearResourceTimings();
      const base = msg.modelBase.endsWith('/') ? msg.modelBase : msg.modelBase + '/';
      const [features, labels, rep] = await Promise.all([
        fetch(base + 'features.json').then((r) => r.json()),
        fetch(base + 'labels.json').then((r) => r.json()),
        fetch(base + 'export_report.json').then((r) => r.json()),
      ]);
      meta = { name: base, labels, features, frames: rep.frames };
      const made = await createBackendFromSpec(base, msg.backend, new URL('ort/', msg.assetBase).href);
      backend = made.backend;
      const fetchMs = made.fetchMs;
      const initMs = made.initMs;
      // ウォームアップ 1 回（初回推論のコンパイル時間を分けて計測）
      const tw = performance.now();
      await backend.classify(new Float32Array(features.n_mels * rep.frames), 1, features.n_mels, rep.frames);
      const warmupMs = performance.now() - tw;
      postMessage({
        type: 'ready',
        labels,
        frames: rep.frames,
        modelBytes: backend.modelBytes,
        file: made.file,
        spec: made.spec,
        fetchMs,
        initMs,
        warmupMs,
        totalMs: performance.now() - t0,
        // Worker 内で取得したリソースの転送量（ランタイム JS/WASM とモデル）
        runtimeBytes: (performance.getEntriesByType('resource') as PerformanceResourceTiming[])
          .filter((e) => /ort|\.wasm/.test(e.name))
          .reduce((a, e) => a + (e.encodedBodySize || e.transferSize), 0),
        exportReport: rep,
      });
    } else if (msg.type === 'analyze') {
      if (!backend || !meta) throw new Error('model not initialized');
      const { result, timings, decisions } = await analyze(msg.wave, meta, backend, msg.params, undefined, msg.decision);
      const windows = result.windows.map((w) => ({ start: w.start, probs: w.probs ? Array.from(w.probs) : null, speech: w.speech }));
      postMessage({ type: 'result', id: msg.id, result: { ...result, windows, speech: undefined }, speech: result.speech, timings, decisions });
    }
  } catch (e) {
    postMessage({ type: 'error', error: String((e as Error)?.stack ?? e) });
  }
};
