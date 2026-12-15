/**
 * Log-Mel 特徴量。lid/features.py の logmel_np と同一定義（パリティテストあり）。
 * 出力は (n_mels, frames) を行優先で格納した Float32Array（index = m * frames + t）。
 */
import { RealFFT } from './fft';

export interface FeatureConfig {
  sample_rate: number;
  n_fft: number;
  win_length: number;
  hop_length: number;
  n_mels: number;
  fmin: number;
  fmax: number;
  log_eps: number;
  feature_version: number;
  mean: number[];
  std: number[];
}

export interface LogMel {
  data: Float32Array;
  nMels: number;
  frames: number;
}

const hzToMel = (f: number) => 2595 * Math.log10(1 + f / 700);
const melToHz = (m: number) => 700 * (10 ** (m / 2595) - 1);

export function numFrames(cfg: FeatureConfig, numSamples: number): number {
  return numSamples < cfg.win_length ? 0 : Math.floor((numSamples - cfg.win_length) / cfg.hop_length) + 1;
}

export function melFilterbank(cfg: FeatureConfig): Float32Array[] {
  const nBins = cfg.n_fft / 2 + 1;
  const lo = hzToMel(cfg.fmin);
  const hi = hzToMel(cfg.fmax);
  const pts: number[] = [];
  for (let i = 0; i < cfg.n_mels + 2; i++) pts.push(melToHz(lo + ((hi - lo) * i) / (cfg.n_mels + 1)));
  const fb: Float32Array[] = [];
  for (let m = 0; m < cfg.n_mels; m++) {
    const row = new Float32Array(nBins);
    const [l, c, h] = [pts[m], pts[m + 1], pts[m + 2]];
    for (let k = 0; k < nBins; k++) {
      const f = (k * cfg.sample_rate) / cfg.n_fft;
      row[k] = Math.max(0, Math.min((f - l) / (c - l), (h - f) / (h - c)));
    }
    fb.push(row);
  }
  return fb;
}

export class LogMelExtractor {
  readonly cfg: FeatureConfig;
  private readonly fft: RealFFT;
  private readonly window: Float32Array;
  private readonly fb: Float32Array[];
  private readonly fbRange: [number, number][];
  private readonly frame: Float64Array;
  private readonly power: Float32Array;

  constructor(cfg: FeatureConfig) {
    this.cfg = cfg;
    this.fft = new RealFFT(cfg.n_fft);
    this.window = new Float32Array(cfg.win_length);
    for (let i = 0; i < cfg.win_length; i++) {
      this.window[i] = Math.fround(0.5 - 0.5 * Math.cos((2 * Math.PI * i) / cfg.win_length));
    }
    this.fb = melFilterbank(cfg);
    // 非ゼロ範囲だけを積和する
    this.fbRange = this.fb.map((row) => {
      let a = 0;
      while (a < row.length && row[a] === 0) a++;
      let b = row.length;
      while (b > a && row[b - 1] === 0) b--;
      return [a, b];
    });
    this.frame = new Float64Array(cfg.win_length);
    this.power = new Float32Array(cfg.n_fft / 2 + 1);
  }

  compute(wave: Float32Array, normalize = true): LogMel {
    const c = this.cfg;
    const T = numFrames(c, wave.length);
    const M = c.n_mels;
    const out = new Float32Array(M * T);
    const { frame, power, window } = this;
    for (let t = 0; t < T; t++) {
      const off = t * c.hop_length;
      for (let i = 0; i < c.win_length; i++) frame[i] = Math.fround(wave[off + i] * window[i]);
      this.fft.power(frame, c.win_length, power);
      for (let m = 0; m < M; m++) {
        const row = this.fb[m];
        const [a, b] = this.fbRange[m];
        let s = 0;
        for (let k = a; k < b; k++) s += power[k] * row[k];
        let v = Math.log(s + c.log_eps);
        if (normalize && c.mean.length) v = (v - c.mean[m]) / c.std[m];
        out[m * T + t] = v;
      }
    }
    return { data: out, nMels: M, frames: T };
  }
}

/** フレームエネルギー (dB)。lid/boundary.py の frame_energy_db と同一。 */
export function frameEnergyDb(wave: Float32Array, win = 400, hop = 160): Float32Array {
  const n = wave.length < win ? 0 : Math.floor((wave.length - win) / hop) + 1;
  const out = new Float32Array(n);
  for (let t = 0; t < n; t++) {
    let s = 0;
    const off = t * hop;
    for (let i = 0; i < win; i++) s += wave[off + i] * wave[off + i];
    out[t] = 10 * Math.log10(s / win + 1e-12);
  }
  return out;
}

/** (M, T) 特徴量から窓 [start, start+len) を切り出す。 */
export function sliceFrames(f: LogMel, start: number, len: number, out?: Float32Array): Float32Array {
  const o = out ?? new Float32Array(f.nMels * len);
  for (let m = 0; m < f.nMels; m++) {
    o.set(f.data.subarray(m * f.frames + start, m * f.frames + start + len), m * len);
  }
  return o;
}
