/**
 * TypeScript 直接推論（ONNX Runtime を使わない）。lid/export.py の write_lidw（v2）形式を読む。
 * 演算列: cmn / to1d / conv（1D は高さ 1 の 2D として扱う）/ pool(avg|stats) / linear。
 * 重みは int8（チャネル別スケール）・fp16・fp32 のいずれかで保存され、読み込み時に FP32 へ展開する。演算は FP32。
 * Python 参照実装は lid/export.py の run_ops（パリティテストあり）。
 */

type WDType = 'int8' | 'fp16' | 'fp32';

interface OpHeader {
  op: 'cmn' | 'to1d' | 'conv' | 'pool' | 'linear';
  mode?: boolean | 'cmvn' | 'avg' | 'stats';
  kernel?: [number, number];
  stride?: [number, number];
  dilation?: [number, number];
  pad?: [number, number];
  groups?: number;
  cin?: number;
  cout?: number;
  relu?: boolean;
  offset?: number;
}

export interface Op extends OpHeader {
  w?: Float32Array;
  b?: Float32Array;
}

export interface Tensor {
  d: Float32Array;
  C: number;
  H: number;
  W: number;
}

function halfToFloat(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

export class LidwModel {
  readonly ops: Op[];
  readonly wdtype: WDType;
  readonly numClasses: number;
  readonly bytes: number;
  readonly params: number;

  constructor(buf: ArrayBuffer) {
    const dv = new DataView(buf);
    const magic = String.fromCharCode(...new Uint8Array(buf, 0, 4));
    if (magic !== 'LIDW') throw new Error('not a LIDW file');
    const version = dv.getUint32(4, true);
    if (version !== 2) throw new Error(`unsupported LIDW version ${version}`);
    const hlen = dv.getUint32(8, true);
    const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 12, hlen))) as { wdtype: WDType; ops: OpHeader[] };
    const base = 12 + hlen;
    this.wdtype = header.wdtype;
    this.bytes = buf.byteLength;
    let params = 0;
    this.ops = header.ops.map((h) => {
      if (h.offset === undefined) return { ...h };
      const cout = h.cout!;
      const per = h.op === 'conv' ? (h.cin! / h.groups!) * h.kernel![0] * h.kernel![1] : h.cin!;
      const n = cout * per;
      const off = base + h.offset;
      const w = new Float32Array(n);
      let b: Float32Array;
      if (this.wdtype === 'int8') {
        const scale = new Float32Array(buf.slice(off, off + 4 * cout));
        b = new Float32Array(buf.slice(off + 4 * cout, off + 8 * cout));
        const q = new Int8Array(buf, off + 8 * cout, n);
        for (let o = 0; o < cout; o++) for (let i = 0; i < per; i++) w[o * per + i] = q[o * per + i] * scale[o];
      } else if (this.wdtype === 'fp16') {
        b = new Float32Array(buf.slice(off, off + 4 * cout));
        for (let i = 0; i < n; i++) w[i] = halfToFloat(dv.getUint16(off + 4 * cout + 2 * i, true));
      } else {
        b = new Float32Array(buf.slice(off, off + 4 * cout));
        w.set(new Float32Array(buf.slice(off + 4 * cout, off + 4 * cout + 4 * n)));
      }
      params += n + cout;
      return { ...h, w, b };
    });
    this.params = params;
    const last = this.ops[this.ops.length - 1];
    this.numClasses = last.cout!;
  }

  /** x: (n_mels, frames) 行優先。戻り値はロジット。 */
  forward(x: Float32Array, nMels: number, frames: number): Float32Array {
    return this.run(x, nMels, frames, false) as Float32Array;
  }

  /** stream 推論用: CMN 済みの x に畳み込み部だけを適用し、周波数方向を平均した (C, W') を返す。 */
  trunk(x: Float32Array, nMels: number, frames: number): Tensor {
    return this.run(x, nMels, frames, true) as Tensor;
  }

  private run(x: Float32Array, nMels: number, frames: number, trunkOnly: boolean): Float32Array | Tensor {
    let t: Tensor = { d: new Float32Array(x), C: 1, H: nMels, W: frames };
    let vec: Float32Array | null = null;
    for (const op of this.ops) {
      if (trunkOnly && op.op === 'cmn') continue;
      if (trunkOnly && op.op === 'pool') return meanOverH(t);
      switch (op.op) {
        case 'cmn':
          cmn(t, op.mode === 'cmvn');
          break;
        case 'to1d':
          t = { d: t.d, C: t.C * t.H, H: 1, W: t.W };
          break;
        case 'conv':
          t = conv(t, op);
          break;
        case 'pool':
          vec = pool(t, op.mode === 'stats');
          break;
        case 'linear':
          vec = linear(vec!, op);
          break;
      }
    }
    return vec!;
  }
}

/** (C, H, W) → 周波数方向の平均 (C, 1, W) */
export function meanOverH(t: Tensor): Tensor {
  if (t.H === 1) return { d: new Float32Array(t.d.subarray(0, t.C * t.W)), C: t.C, H: 1, W: t.W };
  const d = new Float32Array(t.C * t.W);
  for (let c = 0; c < t.C; c++) {
    for (let w = 0; w < t.W; w++) {
      let s = 0;
      for (let h = 0; h < t.H; h++) s += t.d[(c * t.H + h) * t.W + w];
      d[c * t.W + w] = s / t.H;
    }
  }
  return { d, C: t.C, H: 1, W: t.W };
}

export function cmn(t: Tensor, cmvn: boolean) {
  const { d, W } = t;
  const rows = t.C * t.H;
  for (let r = 0; r < rows; r++) {
    const o = r * W;
    let s = 0;
    for (let i = 0; i < W; i++) s += d[o + i];
    const mean = s / W;
    let v = 0;
    for (let i = 0; i < W; i++) {
      const y = d[o + i] - mean;
      d[o + i] = y;
      v += y * y;
    }
    if (cmvn) {
      const inv = 1 / Math.sqrt(v / W + 1e-5);
      for (let i = 0; i < W; i++) d[o + i] *= inv;
    }
  }
}

function conv(t: Tensor, op: Op): Tensor {
  const [kh, kw] = op.kernel!;
  const [sh, sw] = op.stride!;
  const [dh, dw] = op.dilation!;
  const [ph, pw] = op.pad!;
  const G = op.groups!;
  const Cin = t.C;
  const Cout = op.cout!;
  const { H, W, d: x } = t;
  const Ho = Math.floor((H + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
  const Wo = Math.floor((W + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
  const y = new Float32Array(Cout * Ho * Wo);
  const w = op.w!;
  const b = op.b!;
  const relu = op.relu!;
  const hw = Ho * Wo;
  if (kh === 1 && kw === 1 && sh === 1 && sw === 1 && G === 1 && ph === 0 && pw === 0) {
    // pointwise: y[o] = b[o] + Σ_c w[o, c] x[c]
    for (let o = 0; o < Cout; o++) {
      const yo = y.subarray(o * hw, (o + 1) * hw);
      yo.fill(b[o]);
      const wo = o * Cin;
      for (let c = 0; c < Cin; c++) {
        const wv = w[wo + c];
        if (wv === 0) continue;
        const xo = c * hw;
        for (let i = 0; i < hw; i++) yo[i] += wv * x[xo + i];
      }
      if (relu) for (let i = 0; i < hw; i++) if (yo[i] < 0) yo[i] = 0;
    }
    return { d: y, C: Cout, H: Ho, W: Wo };
  }
  const cinPerG = Cin / G;
  const coutPerG = Cout / G;
  const ksz = kh * kw;
  for (let o = 0; o < Cout; o++) {
    const g = (o / coutPerG) | 0;
    const yo = o * hw;
    for (let i = 0; i < hw; i++) y[yo + i] = b[o];
    for (let ci = 0; ci < cinPerG; ci++) {
      const c = g * cinPerG + ci;
      const xc = c * H * W;
      const wb = (o * cinPerG + ci) * ksz;
      for (let a = 0; a < kh; a++) {
        const hOff = a * dh - ph;
        for (let e = 0; e < kw; e++) {
          const wv = w[wb + a * kw + e];
          if (wv === 0) continue;
          const wOff = e * dw - pw;
          // 有効な出力列の範囲: 0 <= ow*sw + wOff < W
          const owLo = Math.max(0, Math.ceil(-wOff / sw));
          const owHi = Math.min(Wo, Math.floor((W - 1 - wOff) / sw) + 1);
          for (let oh = 0; oh < Ho; oh++) {
            const ih = oh * sh + hOff;
            if (ih < 0 || ih >= H) continue;
            const xr = xc + ih * W + wOff;
            const yr = yo + oh * Wo;
            if (sw === 1) for (let ow = owLo; ow < owHi; ow++) y[yr + ow] += wv * x[xr + ow];
            else for (let ow = owLo; ow < owHi; ow++) y[yr + ow] += wv * x[xr + ow * sw];
          }
        }
      }
    }
    if (relu) for (let i = 0; i < hw; i++) if (y[yo + i] < 0) y[yo + i] = 0;
  }
  return { d: y, C: Cout, H: Ho, W: Wo };
}

export function pool(t: Tensor, stats: boolean): Float32Array {
  const { C, H, W, d } = t;
  const out = new Float32Array(stats ? 2 * C : C);
  const row = new Float64Array(W);
  for (let c = 0; c < C; c++) {
    row.fill(0);
    for (let h = 0; h < H; h++) {
      const o = (c * H + h) * W;
      for (let i = 0; i < W; i++) row[i] += d[o + i];
    }
    let s = 0;
    for (let i = 0; i < W; i++) {
      row[i] /= H;
      s += row[i];
    }
    const mu = s / W;
    out[c] = mu;
    if (stats) {
      let v = 0;
      for (let i = 0; i < W; i++) v += (row[i] - mu) * (row[i] - mu);
      out[C + c] = Math.sqrt(v / W + 1e-5);
    }
  }
  return out;
}

export function linear(x: Float32Array, op: Op): Float32Array {
  const cin = op.cin!;
  const cout = op.cout!;
  const w = op.w!;
  const out = new Float32Array(cout);
  for (let o = 0; o < cout; o++) {
    let s = op.b![o];
    for (let c = 0; c < cin; c++) s += w[o * cin + c] * x[c];
    out[o] = op.relu && s < 0 ? 0 : s;
  }
  return out;
}

export function softmax(x: ArrayLike<number>): Float32Array {
  let mx = -Infinity;
  for (let i = 0; i < x.length; i++) mx = Math.max(mx, x[i]);
  const out = new Float32Array(x.length);
  let s = 0;
  for (let i = 0; i < x.length; i++) s += out[i] = Math.exp(x[i] - mx);
  for (let i = 0; i < x.length; i++) out[i] /= s;
  return out;
}
