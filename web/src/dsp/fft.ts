/** 反復 radix-2 複素 FFT（Float64、サイズは 2 のべき乗）。 */
export class FFT {
  readonly n: number;
  private readonly rev: Uint32Array;
  private readonly cos: Float64Array;
  private readonly sin: Float64Array;

  constructor(n: number) {
    if (n & (n - 1)) throw new Error(`FFT size must be a power of two: ${n}`);
    this.n = n;
    const bits = Math.log2(n);
    this.rev = new Uint32Array(n);
    for (let i = 0; i < n; i++) {
      let r = 0;
      for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b);
      this.rev[i] = r;
    }
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) {
      this.cos[i] = Math.cos((-2 * Math.PI * i) / n);
      this.sin[i] = Math.sin((-2 * Math.PI * i) / n);
    }
  }

  /** re/im を in-place で変換する。 */
  transform(re: Float64Array, im: Float64Array): void {
    const n = this.n;
    const rev = this.rev;
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) {
        let t = re[i]; re[i] = re[j]; re[j] = t;
        t = im[i]; im[i] = im[j]; im[j] = t;
      }
    }
    // size=2 と 4 は回転因子が自明なので専用ループ
    for (let a = 0; a < n; a += 2) {
      const xr = re[a + 1], xi = im[a + 1];
      re[a + 1] = re[a] - xr; im[a + 1] = im[a] - xi;
      re[a] += xr; im[a] += xi;
    }
    if (n >= 4) {
      for (let a = 0; a < n; a += 4) {
        let xr = re[a + 2], xi = im[a + 2];
        re[a + 2] = re[a] - xr; im[a + 2] = im[a] - xi;
        re[a] += xr; im[a] += xi;
        // w = -i
        xr = im[a + 3]; xi = -re[a + 3];
        re[a + 3] = re[a + 1] - xr; im[a + 3] = im[a + 1] - xi;
        re[a + 1] += xr; im[a + 1] += xi;
      }
    }
    const cos = this.cos, sin = this.sin;
    for (let size = 8; size <= n; size <<= 1) {
      const half = size >> 1;
      const step = n / size;
      for (let k = 0; k < half; k++) {
        const wr = cos[k * step];
        const wi = sin[k * step];
        for (let a = k; a < n; a += size) {
          const b = a + half;
          const xr = re[b] * wr - im[b] * wi;
          const xi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - xr; im[b] = im[a] - xi;
          re[a] += xr; im[a] += xi;
        }
      }
    }
  }
}

/** 実数入力 FFT（N 点を N/2 点の複素 FFT で計算）。power[k] = |X[k]|^2 (k = 0..N/2) を返す。 */
export class RealFFT {
  readonly n: number;
  private readonly half: FFT;
  private readonly re: Float64Array;
  private readonly im: Float64Array;
  private readonly wr: Float64Array;
  private readonly wi: Float64Array;

  constructor(n: number) {
    this.n = n;
    this.half = new FFT(n / 2);
    this.re = new Float64Array(n / 2);
    this.im = new Float64Array(n / 2);
    this.wr = new Float64Array(n / 2 + 1);
    this.wi = new Float64Array(n / 2 + 1);
    for (let k = 0; k <= n / 2; k++) {
      this.wr[k] = Math.cos((-2 * Math.PI * k) / n);
      this.wi[k] = Math.sin((-2 * Math.PI * k) / n);
    }
  }

  /** x: 長さ len (<= n) の実数列（残りは 0 とみなす）。out: 長さ n/2+1 */
  power(x: Float64Array, len: number, out: Float32Array): void {
    const h = this.n / 2;
    const { re, im, wr, wi } = this;
    const full = len >> 1;
    for (let i = 0; i < full; i++) {
      re[i] = x[2 * i];
      im[i] = x[2 * i + 1];
    }
    for (let i = full; i < h; i++) {
      const a = 2 * i;
      re[i] = a < len ? x[a] : 0;
      im[i] = 0;
    }
    this.half.transform(re, im);
    for (let k = 0; k <= h; k++) {
      const k1 = k === h ? 0 : k;
      const k2 = k === 0 ? 0 : h - k;
      const zr = re[k1], zi = im[k1];
      const cr = re[k2], ci = -im[k2]; // conj(Z[h-k])
      const er = 0.5 * (zr + cr), ei = 0.5 * (zi + ci); // 偶数部
      const orr = 0.5 * (zi - ci), oi = -0.5 * (zr - cr); // 奇数部 (Z - conj)/(2i)
      const xr = er + wr[k] * orr - wi[k] * oi;
      const xi = ei + wr[k] * oi + wi[k] * orr;
      out[k] = xr * xr + xi * xi;
    }
  }
}
