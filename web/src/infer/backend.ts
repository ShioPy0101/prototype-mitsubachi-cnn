/**
 * 推論バックエンド:
 *  - lidw     : TypeScript 直接推論（ランタイム不要。重み int8 / fp16 / fp32）
 *  - wasm / wasm-simd : 自作 WASM カーネル（約 1 KB）で conv を実行（重みは lidw）
 *  - ort-wasm : ONNX Runtime Web の WASM (SIMD) バックエンド
 *  - ort-webgpu: ONNX Runtime Web の WebGPU バックエンド（非対応環境では初期化に失敗する）
 */
import { LidwModel, softmax } from './lidw';
import { WasmLidwModel } from './wasm';
import { TrunkModel } from './stream';

export type BackendKind = 'lidw' | 'wasm' | 'wasm-simd' | 'ort-wasm' | 'ort-webgpu';

export interface Backend {
  kind: BackendKind;
  modelBytes: number;
  /** x: (B, n_mels, frames) を連結した配列。戻り値は B 個の確率ベクトル。 */
  classify(x: Float32Array, batch: number, nMels: number, frames: number): Promise<Float32Array[]>;
  /** 直近の classify の内訳（WebGPU の転送時間など、取得できる場合のみ） */
  lastDetail?: () => Record<string, number>;
  /** 共有畳み込み推論（method=stream）に使う畳み込み部。lidw / 自作 WASM のみ対応 */
  trunkModel?: TrunkModel;
}

export async function createLidwBackend(buf: ArrayBuffer): Promise<Backend> {
  const model = new LidwModel(buf);
  return {
    kind: 'lidw',
    modelBytes: buf.byteLength,
    trunkModel: model,
    async classify(x, batch, nMels, frames) {
      const per = nMels * frames;
      const out: Float32Array[] = [];
      for (let b = 0; b < batch; b++) out.push(softmax(model.forward(x.subarray(b * per, (b + 1) * per), nMels, frames)));
      return out;
    },
  };
}

export async function createWasmBackend(buf: ArrayBuffer, kernel: ArrayBuffer, simd: boolean): Promise<Backend> {
  const model = await WasmLidwModel.create(buf, kernel);
  return {
    kind: simd ? 'wasm-simd' : 'wasm',
    modelBytes: buf.byteLength,
    trunkModel: { ops: model.model.ops, trunk: (x, m, l) => model.trunk(x, m, l) },
    async classify(x, batch, nMels, frames) {
      const per = nMels * frames;
      const out: Float32Array[] = [];
      for (let b = 0; b < batch; b++) out.push(softmax(model.forward(x.subarray(b * per, (b + 1) * per), nMels, frames)));
      return out;
    },
    lastDetail: () => ({ wasmMemoryBytes: model.memoryBytes }),
  };
}

type Ort = typeof import('onnxruntime-web');

export async function createOrtBackend(
  buf: ArrayBuffer,
  opts: { wasmPaths?: string; ort?: Ort; ep?: 'wasm' | 'webgpu'; threads?: number } = {},
): Promise<Backend> {
  const ep = opts.ep ?? 'wasm';
  const ort: Ort = opts.ort ?? (ep === 'webgpu' ? await import('onnxruntime-web/webgpu') : await import('onnxruntime-web/wasm'));
  ort.env.wasm.numThreads = opts.threads ?? 1;
  if (opts.wasmPaths) ort.env.wasm.wasmPaths = opts.wasmPaths;
  const session = await ort.InferenceSession.create(new Uint8Array(buf), {
    executionProviders: [ep],
    graphOptimizationLevel: 'all',
  });
  const input = session.inputNames[0];
  const output = session.outputNames[0];
  let detail: Record<string, number> = {};
  return {
    kind: ep === 'webgpu' ? 'ort-webgpu' : 'ort-wasm',
    modelBytes: buf.byteLength,
    lastDetail: () => detail,
    async classify(x, batch, nMels, frames) {
      const t0 = performance.now();
      const t = new ort.Tensor('float32', x, [batch, 1, nMels, frames]);
      const res = await session.run({ [input]: t });
      const t1 = performance.now();
      const out0 = res[output];
      const logits = (out0.location === 'gpu-buffer' ? await out0.getData() : out0.data) as Float32Array;
      detail = { runMs: t1 - t0, downloadMs: performance.now() - t1 };
      const k = logits.length / batch;
      const out: Float32Array[] = [];
      for (let b = 0; b < batch; b++) out.push(softmax(logits.subarray(b * k, (b + 1) * k)));
      return out;
    },
  };
}

/**
 * 実行方式の指定文字列からバックエンドを作る。
 *   lidw-<int8|fp16|fp32>                 TS 直接推論
 *   wasm-<int8|fp16|fp32>, wasmsimd-<...>  自作 WASM カーネル（非 SIMD / SIMD）
 *   ort-<wasm|webgpu>-<int8|fp16|fp32>[-threads]  ONNX Runtime Web
 */
/**
 * spec=auto（本番の既定）: 自作 WASM SIMD → 非 SIMD WASM → TS 直接推論 の順に、実行環境で使えるものを選ぶ。
 * WebAssembly.validate でカーネルを検証するので、SIMD 非対応のブラウザでも CPU で推論できる。
 */
async function resolveAuto(wasmPaths: string): Promise<string> {
  if (typeof WebAssembly === 'object') {
    for (const [file, spec] of [['lid-kernel.simd.wasm', 'wasmsimd-int8'], ['lid-kernel.wasm', 'wasm-int8']]) {
      try {
        const r = await fetch(new URL(`../kernel/${file}`, wasmPaths).href);
        if (r.ok && WebAssembly.validate(new Uint8Array(await r.arrayBuffer()))) return spec;
      } catch {
        // 次の候補へ
      }
    }
  }
  return 'lidw-int8';
}

export async function createBackendFromSpec(
  modelBase: string,
  spec: string,
  wasmPaths: string,
): Promise<{ backend: Backend; file: string; fetchMs: number; initMs: number; threads: number; spec: string }> {
  if (spec === 'auto') spec = await resolveAuto(wasmPaths);
  const [kind, ...rest] = spec.split('-');
  let file: string;
  if (kind === 'lidw' || kind === 'wasm' || kind === 'wasmsimd') {
    const wd = rest[0] ?? 'int8';
    file = wd === 'int8' ? 'model.lidw' : `model.${wd}.lidw`;
  } else {
    file = `model.${rest[1] ?? 'int8'}.onnx`;
  }
  const t0 = performance.now();
  const r = await fetch(modelBase + file);
  if (!r.ok) throw new Error(`${modelBase + file}: ${r.status}`);
  const buf = await r.arrayBuffer();
  const t1 = performance.now();
  const threads = kind.startsWith('ort') ? Number(rest[2] ?? 1) : 1;
  let backend: Backend;
  if (kind === 'lidw') backend = await createLidwBackend(buf);
  else if (kind === 'wasm' || kind === 'wasmsimd') {
    const kurl = new URL(`../kernel/lid-kernel${kind === 'wasmsimd' ? '.simd' : ''}.wasm`, wasmPaths).href;
    const kr = await fetch(kurl);
    if (!kr.ok) throw new Error(`${kurl}: ${kr.status}`);
    backend = await createWasmBackend(buf, await kr.arrayBuffer(), kind === 'wasmsimd');
  } else backend = await createOrtBackend(buf, { ep: rest[0] as 'wasm' | 'webgpu', threads, wasmPaths });
  return { backend, file, fetchMs: t1 - t0, initMs: performance.now() - t1, threads, spec };
}
