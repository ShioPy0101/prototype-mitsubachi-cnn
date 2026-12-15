// Mitsubachi LID 推論カーネル（AssemblyScript → WebAssembly）。
// conv（2D、1D は高さ 1）を WASM 内で実行する。SIMD 版と非 SIMD 版を同じソースからビルドする（ASC_FEATURE_SIMD）。
// メモリは JS 側が alloc で確保する（解放なし。モデル読み込み時と窓長ごとに 1 回だけ確保）。

export function alloc(bytes: i32): usize {
  return heap.alloc(<usize>((bytes + 15) & ~15));
}

@inline function axpy(y: usize, x: usize, n: i32, a: f32): void {
  let i = 0;
  if (ASC_FEATURE_SIMD) {
    const av = f32x4.splat(a);
    for (; i + 4 <= n; i += 4) {
      const off = <usize>(i << 2);
      v128.store(y + off, f32x4.add(v128.load(y + off), f32x4.mul(v128.load(x + off), av)));
    }
  }
  for (; i < n; i++) {
    const off = <usize>(i << 2);
    store<f32>(y + off, load<f32>(y + off) + load<f32>(x + off) * a);
  }
}

@inline function fill(y: usize, n: i32, v: f32): void {
  let i = 0;
  if (ASC_FEATURE_SIMD) {
    const vv = f32x4.splat(v);
    for (; i + 4 <= n; i += 4) v128.store(y + <usize>(i << 2), vv);
  }
  for (; i < n; i++) store<f32>(y + <usize>(i << 2), v);
}

@inline function relu(y: usize, n: i32): void {
  let i = 0;
  if (ASC_FEATURE_SIMD) {
    const z = f32x4.splat(0);
    for (; i + 4 <= n; i += 4) {
      const off = <usize>(i << 2);
      v128.store(y + off, f32x4.max(v128.load(y + off), z));
    }
  }
  for (; i < n; i++) {
    const off = <usize>(i << 2);
    const v = load<f32>(y + off);
    if (v < 0) store<f32>(y + off, 0);
  }
}

@inline function ldx(x: usize, C: i32, W: i32, c: i32, xi: i32): f32 {
  return xi >= 0 && xi < W ? load<f32>(x + <usize>((c * W + xi) << 2)) : 0;
}

/**
 * 密な 1D 畳み込み（groups=1, 高さ 1, stride 1）を 4 出力チャネル × 4 時刻のレジスタブロッキングで計算する。
 * Pointwise（k=1）と 1D の stem 畳み込みがこれに当たり、DS-CNN の積和の大半を占める。
 * y[o, t] = b[o] + Σ_c Σ_e w[o, c, e] · x[c, t + e·dw − pw]
 */
export function dense1d(x: usize, C: i32, W: i32, w: usize, b: usize, Cout: i32, kw: i32, dw: i32, pw: i32,
                        doRelu: i32, y: usize, Wo: i32): void {
  const wstride = C * kw;
  for (let o0 = 0; o0 < Cout; o0 += 4) {
    const nb = min(4, Cout - o0);
    let t0 = 0;
    if (ASC_FEATURE_SIMD && nb == 4) {
      // 4 出力 × 8 時刻（v128 × 2）のブロック: 入力 2 ベクトルの読み込みと重み 4 個のブロードキャストで 32 積和
      for (; t0 + 8 <= Wo; t0 += 8) {
        const b0 = f32x4.splat(load<f32>(b + <usize>(o0 << 2)));
        const b1 = f32x4.splat(load<f32>(b + <usize>((o0 + 1) << 2)));
        const b2 = f32x4.splat(load<f32>(b + <usize>((o0 + 2) << 2)));
        const b3 = f32x4.splat(load<f32>(b + <usize>((o0 + 3) << 2)));
        let a0 = b0, a1 = b1, a2 = b2, a3 = b3;
        let c0 = b0, c1 = b1, c2 = b2, c3 = b3;
        const w0 = w + <usize>((o0 * wstride) << 2);
        const w1 = w0 + <usize>(wstride << 2);
        const w2 = w1 + <usize>(wstride << 2);
        const w3 = w2 + <usize>(wstride << 2);
        for (let c = 0; c < C; c++) {
          for (let e = 0; e < kw; e++) {
            const xi = t0 + e * dw - pw;
            let xv: v128, xu: v128;
            if (xi >= 0 && xi + 8 <= W) {
              const xp = x + <usize>((c * W + xi) << 2);
              xv = v128.load(xp);
              xu = v128.load(xp, 16);
            } else {
              xv = f32x4.splat(0);
              xv = f32x4.replace_lane(xv, 0, ldx(x, C, W, c, xi));
              xv = f32x4.replace_lane(xv, 1, ldx(x, C, W, c, xi + 1));
              xv = f32x4.replace_lane(xv, 2, ldx(x, C, W, c, xi + 2));
              xv = f32x4.replace_lane(xv, 3, ldx(x, C, W, c, xi + 3));
              xu = f32x4.splat(0);
              xu = f32x4.replace_lane(xu, 0, ldx(x, C, W, c, xi + 4));
              xu = f32x4.replace_lane(xu, 1, ldx(x, C, W, c, xi + 5));
              xu = f32x4.replace_lane(xu, 2, ldx(x, C, W, c, xi + 6));
              xu = f32x4.replace_lane(xu, 3, ldx(x, C, W, c, xi + 7));
            }
            const wo = <usize>((c * kw + e) << 2);
            const v0 = f32x4.splat(load<f32>(w0 + wo));
            const v1 = f32x4.splat(load<f32>(w1 + wo));
            const v2 = f32x4.splat(load<f32>(w2 + wo));
            const v3 = f32x4.splat(load<f32>(w3 + wo));
            a0 = f32x4.add(a0, f32x4.mul(xv, v0)); c0 = f32x4.add(c0, f32x4.mul(xu, v0));
            a1 = f32x4.add(a1, f32x4.mul(xv, v1)); c1 = f32x4.add(c1, f32x4.mul(xu, v1));
            a2 = f32x4.add(a2, f32x4.mul(xv, v2)); c2 = f32x4.add(c2, f32x4.mul(xu, v2));
            a3 = f32x4.add(a3, f32x4.mul(xv, v3)); c3 = f32x4.add(c3, f32x4.mul(xu, v3));
          }
        }
        if (doRelu) {
          const z = f32x4.splat(0);
          a0 = f32x4.max(a0, z); a1 = f32x4.max(a1, z); a2 = f32x4.max(a2, z); a3 = f32x4.max(a3, z);
          c0 = f32x4.max(c0, z); c1 = f32x4.max(c1, z); c2 = f32x4.max(c2, z); c3 = f32x4.max(c3, z);
        }
        const y0 = y + <usize>((o0 * Wo + t0) << 2);
        const ys = <usize>(Wo << 2);
        v128.store(y0, a0); v128.store(y0, c0, 16);
        v128.store(y0 + ys, a1); v128.store(y0 + ys, c1, 16);
        v128.store(y0 + 2 * ys, a2); v128.store(y0 + 2 * ys, c2, 16);
        v128.store(y0 + 3 * ys, a3); v128.store(y0 + 3 * ys, c3, 16);
      }
    }
    // 残り（SIMD なし・端数）: スカラーで同じ計算
    for (let k = 0; k < nb; k++) {
      const o = o0 + k;
      const wr = w + <usize>((o * wstride) << 2);
      const bv = load<f32>(b + <usize>(o << 2));
      for (let t = t0; t < Wo; t++) {
        let acc = bv;
        for (let c = 0; c < C; c++) {
          for (let e = 0; e < kw; e++) acc += load<f32>(wr + <usize>((c * kw + e) << 2)) * ldx(x, C, W, c, t + e * dw - pw);
        }
        store<f32>(y + <usize>((o * Wo + t) << 2), doRelu && acc < 0 ? 0 : acc);
      }
    }
  }
}

/** y = relu?(conv2d(x, w) + b)。x: (C, H, W), w: (Cout, C/G, kh, kw), y: (Cout, Ho, Wo) */
export function conv(
  x: usize, C: i32, H: i32, W: i32,
  w: usize, b: usize, Cout: i32,
  kh: i32, kw: i32, sh: i32, sw: i32, dh: i32, dw: i32, ph: i32, pw: i32, G: i32, doRelu: i32,
  y: usize, Ho: i32, Wo: i32,
): void {
  const hw = Ho * Wo;
  const cinPerG = C / G;
  const coutPerG = Cout / G;
  const ksz = kh * kw;
  const pointwise = kh == 1 && kw == 1 && sh == 1 && sw == 1 && ph == 0 && pw == 0;
  for (let o = 0; o < Cout; o++) {
    const g = o / coutPerG;
    const yo = y + <usize>((o * hw) << 2);
    fill(yo, hw, load<f32>(b + <usize>(o << 2)));
    for (let ci = 0; ci < cinPerG; ci++) {
      const c = g * cinPerG + ci;
      const xc = x + <usize>((c * H * W) << 2);
      const wb = w + <usize>(((o * cinPerG + ci) * ksz) << 2);
      if (pointwise) {
        const wv = load<f32>(wb);
        if (wv != 0) axpy(yo, xc, hw, wv);
        continue;
      }
      for (let a = 0; a < kh; a++) {
        const hOff = a * dh - ph;
        for (let e = 0; e < kw; e++) {
          const wv = load<f32>(wb + <usize>((a * kw + e) << 2));
          if (wv == 0) continue;
          const wOff = e * dw - pw;
          let owLo = 0;
          if (wOff < 0) owLo = (-wOff + sw - 1) / sw;
          let owHi = (W - 1 - wOff) / sw + 1;
          if (W - 1 - wOff < 0) owHi = 0;
          if (owHi > Wo) owHi = Wo;
          if (owHi <= owLo) continue;
          for (let oh = 0; oh < Ho; oh++) {
            const ih = oh * sh + hOff;
            if (ih < 0 || ih >= H) continue;
            const yr = yo + <usize>((oh * Wo) << 2);
            if (sw == 1) {
              axpy(yr + <usize>(owLo << 2), xc + <usize>((ih * W + wOff + owLo) << 2), owHi - owLo, wv);
            } else {
              for (let ow = owLo; ow < owHi; ow++) {
                const yp = yr + <usize>(ow << 2);
                store<f32>(yp, load<f32>(yp) + wv * load<f32>(xc + <usize>((ih * W + ow * sw + wOff) << 2)));
              }
            }
          }
        }
      }
    }
    if (doRelu) relu(yo, hw);
  }
}
