/**
 * ブラウザ実行方式ベンチマーク（メインスレッドで計測。UI 用の Worker と同じ処理系）。
 * 計測項目: 取得バイト数・初期化・初回推論・単一窓推論・バッチ推論・特徴量抽出・音声全体の処理時間・メモリ。
 * WebGPU は ORT の出力を GPU に置いたまま取得して転送時間を分ける（取得できる範囲）。
 */
import { Backend, createBackendFromSpec } from './infer/backend';
import { LogMelExtractor, FeatureConfig, sliceFrames } from './dsp/features';
import { analyze, ModelMeta } from './pipeline';
import { DEFAULT_PARAMS } from './segment/boundary';

const log = (s: string) => {
  (document.getElementById('log') as HTMLPreElement).textContent += s + '\n';
};
const params = new URLSearchParams(location.search);
const median = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];

async function memory(): Promise<number | null> {
  // crossOriginIsolated の場合のみ利用可能（vite の COOP/COEP 設定）。ページ全体（JS ヒープ + WASM メモリ等）
  const p = performance as unknown as { measureUserAgentSpecificMemory?: () => Promise<{ bytes: number }> };
  if (typeof p.measureUserAgentSpecificMemory === 'function' && crossOriginIsolated) {
    try {
      return (await p.measureUserAgentSpecificMemory()).bytes;
    } catch {
      return null;
    }
  }
  const m = (performance as unknown as { memory?: { usedJSHeapSize: number } }).memory;
  return m ? m.usedJSHeapSize : null;
}

function resourceBytes(re: RegExp): number {
  let s = 0;
  for (const e of performance.getEntriesByType('resource') as PerformanceResourceTiming[]) {
    if (re.test(e.name)) s += e.encodedBodySize || e.transferSize;
  }
  return s;
}

async function loadSample(): Promise<Float32Array> {
  const b = await fetch('bench/sample.f32').then((r) => r.arrayBuffer());
  return new Float32Array(b);
}

type Rec = Partial<Record<string, Partial<typeof DEFAULT_PARAMS>>>;

async function benchOne(model: string, backendSpec: string, sample: Float32Array, recommended: Rec) {
  const base = `models/${model}/`;
  const [features, labels, rep]: [FeatureConfig, string[], { frames: number }] = await Promise.all([
    fetch(base + 'features.json').then((r) => r.json()),
    fetch(base + 'labels.json').then((r) => r.json()),
    fetch(base + 'export_report.json').then((r) => r.json()),
  ]);
  const memBefore = await memory();
  performance.clearResourceTimings();
  const t0 = performance.now();
  const made = await createBackendFromSpec(base, backendSpec, new URL('ort/', location.href).href);
  const be: Backend = made.backend;
  const file = made.file;
  const threads = made.threads;
  const initMs = performance.now() - t0;
  const M = features.n_mels;
  const W = rep.frames;
  const one = new Float32Array(M * W).map(() => Math.random() - 0.5);
  let t = performance.now();
  await be.classify(one, 1, M, W);
  const warmupMs = performance.now() - t;
  const single: number[] = [];
  const details: Record<string, number>[] = [];
  for (let i = 0; i < 30; i++) {
    t = performance.now();
    await be.classify(one, 1, M, W);
    single.push(performance.now() - t);
    if (be.lastDetail) details.push(be.lastDetail());
  }
  const batch: Record<string, number> = {};
  for (const B of [8, 32]) {
    const x = new Float32Array(B * M * W).map(() => Math.random() - 0.5);
    await be.classify(x, B, M, W);
    const ts: number[] = [];
    for (let i = 0; i < 5; i++) {
      t = performance.now();
      await be.classify(x, B, M, W);
      ts.push(performance.now() - t);
    }
    batch[`b${B}_ms_per_window`] = median(ts) / B;
  }
  // 特徴量抽出（音声全体）と音声全体の処理（オーバーラップ窓 hop 0.5 秒 / 共有畳み込み hop 0.24 秒）
  const fx = new LogMelExtractor(features);
  t = performance.now();
  const f = fx.compute(sample);
  const featureMs = performance.now() - t;
  void sliceFrames(f, 0, Math.min(W, f.frames));
  const meta: ModelMeta = { name: model, labels, features, frames: W };
  // 各方式とも dev で調整した推奨パラメータ（index.json）で実行する
  const pOverlap = { ...DEFAULT_PARAMS, hop_sec: 0.5, ...(recommended.overlap ?? {}), method: 'overlap' as const };
  await analyze(sample, meta, be, pOverlap);
  const { timings, result } = await analyze(sample, meta, be, pOverlap);
  let stream: Record<string, number> | null = null;
  if (be.trunkModel) {
    const p = { ...DEFAULT_PARAMS, hop_sec: 0.24, ...(recommended.stream ?? {}), method: 'stream' as const };
    await analyze(sample, meta, be, p);
    const r = await analyze(sample, meta, be, p);
    stream = { ...r.timings, n_inferences: r.result.nInferences };
  }
  const memAfter = await memory();
  const res = {
    model,
    backend: backendSpec,
    threads,
    file,
    model_bytes: be.modelBytes,
    fetched_bytes: { model: resourceBytes(/model\./), runtime_wasm: resourceBytes(/\.wasm/), runtime_js: resourceBytes(/ort.*\.m?js/) },
    init_ms: initMs,
    fetch_ms: made.fetchMs,
    backend_init_ms: made.initMs,
    warmup_ms: warmupMs,
    single_window_ms: median(single),
    single_detail_median: details.length ? Object.fromEntries(Object.keys(details[0]).map((k) => [k, median(details.map((d) => d[k]))])) : null,
    ...batch,
    feature_ms_per_audio_sec: featureMs / (sample.length / 16000),
    pipeline: { ...timings, n_inferences: result.nInferences, params: pOverlap },
    pipeline_stream: stream,
    memory_bytes: { before: memBefore, after: memAfter },
  };
  log(JSON.stringify(res));
  return res;
}

async function run() {
  const models = (params.get('models') ?? '').split(',').filter(Boolean);
  const index: { name: string; recommended?: Rec }[] = await fetch('models/index.json').then((r) => r.json());
  const list = models.length ? models : index.map((m) => m.name);
  const backends = (params.get('backends') ?? 'wasmsimd-int8,wasm-int8,lidw-int8,ort-wasm-int8,ort-wasm-fp32,ort-webgpu-fp32').split(',');
  const sample = await loadSample();
  const env = {
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency,
    crossOriginIsolated,
    webgpu: 'gpu' in navigator ? await (async () => {
      const a = await (navigator as unknown as { gpu: { requestAdapter(): Promise<{ info?: Record<string, string>; isFallbackAdapter?: boolean } | null> } }).gpu.requestAdapter();
      return a ? { ...(a.info ? { vendor: a.info.vendor, architecture: a.info.architecture, description: a.info.description } : {}), fallback: a.isFallbackAdapter ?? null } : null;
    })() : null,
    sample_sec: sample.length / 16000,
  };
  log(JSON.stringify(env));
  const results: unknown[] = [];
  for (const m of list) {
    for (const b of backends) {
      try {
        results.push(await benchOne(m, b, sample, index.find((x) => x.name === m)?.recommended ?? {}));
      } catch (e) {
        log(`ERROR ${m} ${b}: ${e}`);
        results.push({ model: m, backend: b, error: String(e) });
      }
    }
  }
  const out = { env, results };
  (window as unknown as { __benchResult: unknown }).__benchResult = out;
  const a = document.getElementById('dl') as HTMLAnchorElement;
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], { type: 'application/json' }));
  a.style.display = '';
  log('done');
}

document.getElementById('run')!.onclick = run;
if (params.get('auto')) run();
