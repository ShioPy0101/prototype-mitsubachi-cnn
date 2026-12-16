/**
 * Python ↔ TypeScript パリティテスト。フィクスチャは `python -m lid.fixtures` で生成する。
 *  - 特徴量（正規化済み log-mel）とフレームエネルギーの一致
 *  - ONNX Runtime Web (WASM) と TS 直接推論のロジットが Python の結果と一致
 *  - 境界検出（3 方式）の結果が一致
 */
import { readFileSync, existsSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import * as ort from 'onnxruntime-web';
import { LogMelExtractor, frameEnergyDb, sliceFrames } from '../src/dsp/features';
import { createLidwBackend, createOrtBackend } from '../src/infer/backend';
import { StreamRunner } from '../src/infer/stream';
import { LidwModel } from '../src/infer/lidw';
import { WasmLidwModel } from '../src/infer/wasm';
import { analyze } from '../src/pipeline';
import { BoundaryParams } from '../src/segment/boundary';

const FIX = join(__dirname, 'fixtures');
const manifest = JSON.parse(readFileSync(join(FIX, 'manifest.json'), 'utf8'));
const modelDir = join(__dirname, '..', '..', manifest.model);

const f32 = (p: string) => {
  const b = readFileSync(p);
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
const toAB = (p: string) => {
  const b = readFileSync(p);
  return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength);
};
const maxAbsDiff = (a: ArrayLike<number>, b: ArrayLike<number>) => {
  let m = 0;
  for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
  return m;
};
const argmax = (a: ArrayLike<number>) => {
  let k = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[k]) k = i;
  return k;
};

describe.each(Object.keys(manifest.cases))('parity: %s', (name) => {
  const c = manifest.cases[name];
  const wave = f32(join(FIX, `${name}.f32`));
  const features = JSON.parse(readFileSync(join(modelDir, 'features.json'), 'utf8'));
  const meta = { name: 'fixture', labels: manifest.labels, features, frames: manifest.frames };
  const extractor = new LogMelExtractor(features);
  const feats = extractor.compute(wave);

  it('log-mel 特徴量が一致する', () => {
    const ref = f32(join(FIX, `${name}.feats.f32`));
    expect(feats.frames).toBe(c.frames);
    expect(feats.data.length).toBe(ref.length);
    const d = maxAbsDiff(feats.data, ref);
    console.log(`[${name}] feature max|diff| = ${d.toExponential(3)}`);
    expect(d).toBeLessThan(1e-3);
  });

  it('フレームエネルギーが一致する', () => {
    const ref = f32(join(FIX, `${name}.db.f32`));
    const db = frameEnergyDb(wave);
    expect(db.length).toBe(ref.length);
    expect(maxAbsDiff(db, ref)).toBeLessThan(1e-3);
  });

  const win = manifest.frames;
  const M = feats.nMels;
  const batch = () => {
    const x = new Float32Array(c.window_starts.length * M * win);
    c.window_starts.forEach((s: number, j: number) => sliceFrames(feats, s, win, x.subarray(j * M * win, (j + 1) * M * win)));
    return x;
  };

  it('ONNX Runtime Web (INT8) のロジットが Python と一致する', async () => {
    ort.env.wasm.numThreads = 1;
    const sess = await ort.InferenceSession.create(join(modelDir, 'model.int8.onnx'));
    const t = new ort.Tensor('float32', batch(), [c.window_starts.length, 1, M, win]);
    const out = (await sess.run({ [sess.inputNames[0]]: t }))[sess.outputNames[0]].data as Float32Array;
    const ref: number[][] = c.logits.int8;
    const K = ref[0].length;
    let d = 0;
    ref.forEach((r, i) => {
      d = Math.max(d, maxAbsDiff(out.subarray(i * K, (i + 1) * K), r));
      expect(argmax(out.subarray(i * K, (i + 1) * K))).toBe(argmax(r));
    });
    console.log(`[${name}] ORT int8 logits max|diff| = ${d.toExponential(3)}`);
    // 許容差 0.2: 入力の INT8 量子化で特徴量の微小差（< 1e-3）が増幅されるため（Python と同じ特徴量を入れると speech は差 0）。
    // 合成信号では ORT Web と ORT（Python）の INT8 カーネルの違いで最大 0.14 の差が出る（spk_final_s0 で実測）。
    // 判定（argmax）は全窓で一致を必須とする。配布に使う自作カーネル（lidw int8）の検証は下のテストで行う。
    expect(d).toBeLessThan(0.2);
  });

  it.each([
    ['int8', 'model.lidw'],
    ['fp16', 'model.fp16.lidw'],
    ['fp32', 'model.fp32.lidw'],
  ])('TS 直接推論 (lidw %s) のロジットが Python 参照実装と一致する', async (wd, file) => {
    const ref: number[][] | undefined = c.logits[`lidw_${wd}`];
    expect(ref).toBeDefined();
    const model = new LidwModel(toAB(join(modelDir, file)));
    const x = batch();
    let d = 0;
    ref!.forEach((r, i) => {
      const lg = model.forward(x.subarray(i * M * win, (i + 1) * M * win), M, win);
      d = Math.max(d, maxAbsDiff(lg, r));
      expect(argmax(lg)).toBe(argmax(r));
    });
    console.log(`[${name}] lidw ${wd} logits max|diff| = ${d.toExponential(3)}`);
    expect(d).toBeLessThan(1e-3);
  });

  it.each([
    ['simd', 'lid-kernel.simd.wasm'],
    ['scalar', 'lid-kernel.wasm'],
  ])('WASM カーネル (%s) のロジットが Python 参照実装と一致する', async (kind, kfile) => {
    const ref: number[][] = c.logits.lidw_int8;
    const model = await WasmLidwModel.create(toAB(join(modelDir, 'model.lidw')), toAB(join(__dirname, '..', 'public', 'kernel', kfile)));
    const x = batch();
    let d = 0;
    ref.forEach((r, i) => {
      const lg = model.forward(x.subarray(i * M * win, (i + 1) * M * win), M, win);
      d = Math.max(d, maxAbsDiff(lg, r));
      expect(argmax(lg)).toBe(argmax(r));
    });
    console.log(`[${name}] wasm ${kind} logits max|diff| = ${d.toExponential(3)}`);
    expect(d).toBeLessThan(1e-3);
  });

  it.each(['ts', 'wasm-simd'])('共有畳み込み推論 stream (%s) のロジットが Python と一致する', async (kind) => {
    const ref: number[][] = c.logits.stream_int8;
    const trunk =
      kind === 'ts'
        ? new LidwModel(toAB(join(modelDir, 'model.lidw')))
        : await (async () => {
            const m = await WasmLidwModel.create(toAB(join(modelDir, 'model.lidw')), toAB(join(__dirname, '..', 'public', 'kernel', 'lid-kernel.simd.wasm')));
            return { ops: m.model.ops, trunk: (x: Float32Array, a: number, b: number) => m.trunk(x, a, b) };
          })();
    const runner = new StreamRunner(trunk, win);
    const out = runner.windowLogits(runner.frameFeatures(feats, 97), c.stream_starts);
    let d = 0;
    let agree = 0;
    out.forEach((lg, i) => {
      d = Math.max(d, maxAbsDiff(lg, ref[i]));
      agree += Number(argmax(lg) === argmax(ref[i]));
    });
    console.log(`[${name}] stream ${kind} logits max|diff| = ${d.toExponential(3)} (${out.length} 窓)`);
    expect(d).toBeLessThan(1e-3);
    expect(agree).toBe(out.length);
  });

  it.each(['fixed', 'overlap', 'twostage', 'stream', 'stream_win2', 'overlap_win2'])('境界検出 (%s) が Python と一致する', async (method) => {
    const ref = c.segment[method];
    const be =
      method.startsWith('stream')
        ? await createLidwBackend(toAB(join(modelDir, 'model.lidw')))
        : await createOrtBackend(toAB(join(modelDir, 'model.int8.onnx')), { ort: ort as never });
    const { result } = await analyze(wave, meta, be, ref.params as BoundaryParams);
    expect(result.nInferences).toBe(ref.n_inferences);
    expect(result.segments.map((s) => [s.start, s.end, s.label])).toEqual(
      ref.segments.map((s: { start: number; end: number; label: number }) => [s.start, s.end, s.label]),
    );
    expect(result.boundaries.length).toBe(ref.boundaries.length);
    result.boundaries.forEach((b, i) => {
      expect(Math.abs(b.frame - ref.boundaries[i].frame)).toBeLessThanOrEqual(1);
      expect([b.from, b.to]).toEqual([ref.boundaries[i].from, ref.boundaries[i].to]);
    });
  });
});

it('フィクスチャのモデルが存在する', () => {
  expect(existsSync(join(modelDir, 'model.lidw'))).toBe(true);
});

describe('decision parity (lid/decision.py)', () => {
  const d = manifest.decision;
  it.runIf(!!d)('aggregation and abstention match Python', async () => {
    const { decide } = await import('../src/segment/decision');
    for (const c of d.cases) {
      const r = decide(c.probs, c.speech, manifest.labels.length, d.unknown, c.params);
      expect(r.label).toBe(c.label);
      expect(r.top).toBe(c.top);
      expect(r.nWindows).toBe(c.n_windows);
      if (c.top >= 0) {
        expect(Math.abs(r.conf - c.conf)).toBeLessThan(1e-9);
        expect(Math.abs(r.agree - c.agree)).toBeLessThan(1e-9);
      }
    }
  });
});

describe('fillByContext (lid/decision.py の fill_by_context と同じケース)', () => {
  // U = unknown(4), null = 発話なし
  const cases: [(number | null)[], (number | null)[]][] = [
    [[0, 4, 0], [0, 0, 0]],
    [[0, 4, 1], [0, 4, 1]],
    [[4, 0, 4], [4, 0, 4]],
    [[0, 4, 4, 0], [0, 4, 4, 0]],
    [[0, null, 4, null, 0], [0, null, 0, null, 0]],
    [[0, 4, null], [0, 4, null]],
  ];
  it('前後が同じ言語の unknown だけを補完する', async () => {
    const { fillByContext } = await import('../src/segment/decision');
    for (const [src, want] of cases) {
      const ds = src.map((x) => ({
        label: x ?? 4,
        decided: x !== null && x !== 4,
        top: x ?? -1,
        conf: 0.9,
        agree: 1,
        nWindows: x === null ? 0 : 3,
        reason: (x === null ? 'no_speech' : x === 4 ? 'low_confidence' : 'ok') as 'ok' | 'no_speech' | 'low_confidence',
      }));
      const got = fillByContext(ds, 4);
      expect(got.map((d) => (d.reason === 'no_speech' ? null : d.label))).toEqual(want);
      got.forEach((d, i) => expect(d.reason === 'context').toBe(src[i] === 4 && want[i] !== 4));
    }
  });
});
