/**
 * 共有畳み込み推論（stream）。Python の lid/stream.py と同じ計算。
 * 音声全体に畳み込み部を 1 回だけ（チャンク単位・受容野ぶんの重なり付き）適用し、
 * 窓ごとには統計プーリング + 全結合だけを行う。推論コストは窓数ではなく音声長に比例する。
 * CMN は窓内平均ではなく、各フレームの前後 radius フレームの移動平均を引く。
 */
import { LogMel } from '../dsp/features';
import { Op, Tensor } from './lidw';

export interface TrunkModel {
  ops: Op[];
  trunk(x: Float32Array, nMels: number, frames: number): Tensor;
}

export interface FrameFeatures {
  h: Float32Array; // (C, n) 行優先
  C: number;
  n: number;
}

export function slidingCmn(f: LogMel, radius: number): Float32Array {
  const { nMels: M, frames: T, data } = f;
  const out = new Float32Array(M * T);
  const c = new Float64Array(T + 1);
  for (let m = 0; m < M; m++) {
    const row = m * T;
    for (let t = 0; t < T; t++) c[t + 1] = c[t] + data[row + t];
    for (let t = 0; t < T; t++) {
      const lo = Math.max(0, t - radius);
      const hi = Math.min(T, t + radius + 1);
      out[row + t] = data[row + t] - (c[hi] - c[lo]) / (hi - lo);
    }
  }
  return out;
}

export class StreamRunner {
  readonly stride: number;
  readonly margin: number;
  readonly radius: number;
  private head: Op[];
  private stats: boolean;

  constructor(private model: TrunkModel, readonly win: number, radius?: number) {
    const ops = model.ops;
    if (ops[0].op !== 'cmn' || ops[0].mode === 'cmvn') throw new Error('stream 推論は CMN（平均のみ）のモデルに限る');
    this.radius = radius ?? Math.floor(win / 2);
    let S = 1;
    let rf = 1;
    for (const o of ops) {
      if (o.op !== 'conv') continue;
      rf += (o.kernel![1] - 1) * o.dilation![1] * S;
      S *= o.stride![1];
    }
    this.stride = S;
    this.margin = Math.ceil(rf / S) * S;
    this.head = ops.filter((o) => o.op === 'linear');
    this.stats = ops.find((o) => o.op === 'pool')!.mode === 'stats';
  }

  frameFeatures(f: LogMel, chunkOut = 1024): FrameFeatures {
    const x = slidingCmn(f, this.radius);
    const { nMels: M, frames: T } = f;
    const S = this.stride;
    const Mg = this.margin;
    const n = Math.ceil(T / S);
    let h: Float32Array | null = null;
    let C = 0;
    for (let j0 = 0; j0 < n; j0 += chunkOut) {
      const j1 = Math.min(n, j0 + chunkOut);
      const a0 = Math.max(0, j0 * S - Mg);
      const a1 = Math.min(T, j1 * S + Mg);
      const L = a1 - a0;
      const xs = new Float32Array(M * L);
      for (let m = 0; m < M; m++) xs.set(x.subarray(m * T + a0, m * T + a1), m * L);
      const t = this.model.trunk(xs, M, L);
      if (!h) {
        C = t.C;
        h = new Float32Array(C * n);
      }
      const off = j0 - a0 / S;
      for (let c = 0; c < C; c++) h.set(t.d.subarray(c * t.W + off, c * t.W + off + (j1 - j0)), c * n + j0);
    }
    return { h: h!, C, n };
  }

  windowLogits(ff: FrameFeatures, starts: number[]): Float32Array[] {
    const S = this.stride;
    const len = Math.ceil(this.win / S);
    return this.pooledLogits(ff, starts.map((s) => [Math.floor(s / S), Math.floor(s / S) + len]));
  }

  /** フレーム区間 [a, b) のロジット（境界の再推定用。lid/stream.py の frame_range と同じ対応） */
  rangeLogits(ff: FrameFeatures, ranges: [number, number][]): Float32Array[] {
    const S = this.stride;
    return this.pooledLogits(ff, ranges.map(([a, b]) => {
      const j0 = Math.floor(a / S);
      return [j0, Math.max(j0 + 1, Math.ceil(b / S))];
    }));
  }

  private pooledLogits(ff: FrameFeatures, ranges: number[][]): Float32Array[] {
    const { h, C, n } = ff;
    return ranges.map(([j0, jEnd]) => {
      const j1 = Math.min(jEnd, n);
      const cnt = j1 - j0;
      let v: Float64Array = new Float64Array(this.stats ? 2 * C : C);
      for (let c = 0; c < C; c++) {
        const row = c * n;
        let sum = 0;
        for (let j = j0; j < j1; j++) sum += h[row + j];
        const mu = sum / cnt;
        v[c] = mu;
        if (this.stats) {
          let q = 0;
          for (let j = j0; j < j1; j++) q += (h[row + j] - mu) ** 2;
          v[C + c] = Math.sqrt(q / cnt + 1e-5);
        }
      }
      for (const o of this.head) {
        const out = new Float64Array(o.cout!);
        const per = o.cin!;
        for (let k = 0; k < o.cout!; k++) {
          let acc = o.b![k];
          for (let i = 0; i < per; i++) acc += o.w![k * per + i] * v[i];
          out[k] = o.relu && acc < 0 ? 0 : acc;
        }
        v = out;
      }
      return Float32Array.from(v);
    });
  }
}
