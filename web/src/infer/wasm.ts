/**
 * WASM カーネル推論: lidw の演算列のうち conv を自作 WASM（AssemblyScript, SIMD / 非 SIMD）で実行する。
 * cmn・pool・linear は計算量が小さいため JS で行う。重みは初期化時に WASM メモリへ 1 回だけ転送する。
 */
import { LidwModel, Tensor, cmn, linear, meanOverH, pool } from './lidw';

interface KernelExports {
  memory: WebAssembly.Memory;
  alloc(bytes: number): number;
  conv(
    x: number, C: number, H: number, W: number, w: number, b: number, Cout: number,
    kh: number, kw: number, sh: number, sw: number, dh: number, dw: number, ph: number, pw: number, G: number, relu: number,
    y: number, Ho: number, Wo: number,
  ): void;
  dense1d(x: number, C: number, W: number, w: number, b: number, Cout: number, kw: number, dw: number, pw: number,
    relu: number, y: number, Wo: number): void;
}

interface Plan {
  frames: number;
  nMels: number;
  bufA: number;
  bufB: number;
  bytes: number;
}

export class WasmLidwModel {
  readonly model: LidwModel;
  private k: KernelExports;
  private wptr: number[] = [];
  private bptr: number[] = [];
  private plan: Plan | null = null;

  private constructor(model: LidwModel, k: KernelExports) {
    this.model = model;
    this.k = k;
    for (const op of model.ops) {
      if (op.op !== 'conv') {
        this.wptr.push(0);
        this.bptr.push(0);
        continue;
      }
      const wp = k.alloc(op.w!.length * 4);
      const bp = k.alloc(op.b!.length * 4);
      new Float32Array(k.memory.buffer, wp, op.w!.length).set(op.w!);
      new Float32Array(k.memory.buffer, bp, op.b!.length).set(op.b!);
      this.wptr.push(wp);
      this.bptr.push(bp);
    }
  }

  static async create(modelBuf: ArrayBuffer, kernelBuf: ArrayBuffer): Promise<WasmLidwModel> {
    const { instance } = await WebAssembly.instantiate(kernelBuf, {});
    return new WasmLidwModel(new LidwModel(modelBuf), instance.exports as unknown as KernelExports);
  }

  /** 窓長ごとに活性バッファ（ピンポン 2 本）を確保する。 */
  private ensurePlan(nMels: number, frames: number): Plan {
    if (this.plan && this.plan.frames === frames && this.plan.nMels === nMels) return this.plan;
    let C = 1;
    let H = nMels;
    let W = frames;
    let mx = C * H * W;
    for (const op of this.model.ops) {
      if (op.op === 'to1d') {
        C = C * H;
        H = 1;
      } else if (op.op === 'conv') {
        const [kh, kw] = op.kernel!;
        H = Math.floor((H + 2 * op.pad![0] - op.dilation![0] * (kh - 1) - 1) / op.stride![0]) + 1;
        W = Math.floor((W + 2 * op.pad![1] - op.dilation![1] * (kw - 1) - 1) / op.stride![1]) + 1;
        C = op.cout!;
        mx = Math.max(mx, C * H * W);
      }
    }
    // 既存プランのバッファが十分なら再利用（メモリは解放しないため）
    if (this.plan && this.plan.bytes >= mx * 4) {
      this.plan = { ...this.plan, frames, nMels };
      return this.plan;
    }
    const bufA = this.k.alloc(mx * 4);
    const bufB = this.k.alloc(mx * 4);
    this.plan = { frames, nMels, bufA, bufB, bytes: mx * 4 };
    return this.plan;
  }

  /** WASM 線形メモリの総量（バイト） */
  get memoryBytes(): number {
    return this.k.memory.buffer.byteLength;
  }

  forward(x: Float32Array, nMels: number, frames: number): Float32Array {
    return this.run(x, nMels, frames, false) as Float32Array;
  }

  /** stream 推論用: CMN 済みの x に畳み込み部だけを適用し、周波数方向を平均した (C, W') を返す。 */
  trunk(x: Float32Array, nMels: number, frames: number): Tensor {
    return this.run(x, nMels, frames, true) as Tensor;
  }

  private run(x: Float32Array, nMels: number, frames: number, trunkOnly: boolean): Float32Array | Tensor {
    const plan = this.ensurePlan(nMels, frames);
    const k = this.k;
    let C = 1;
    let H = nMels;
    let W = frames;
    let cur = plan.bufA;
    let nxt = plan.bufB;
    new Float32Array(k.memory.buffer, cur, x.length).set(x);
    let vec: Float32Array | null = null;
    for (let i = 0; i < this.model.ops.length; i++) {
      const op = this.model.ops[i];
      if (trunkOnly && op.op === 'cmn') continue;
      if (trunkOnly && op.op === 'pool') return meanOverH({ d: new Float32Array(k.memory.buffer, cur, C * H * W), C, H, W });
      if (op.op === 'cmn') {
        cmn({ d: new Float32Array(k.memory.buffer, cur, C * H * W), C, H, W }, op.mode === 'cmvn');
      } else if (op.op === 'to1d') {
        C = C * H;
        H = 1;
      } else if (op.op === 'conv') {
        const [kh, kw] = op.kernel!;
        const [sh, sw] = op.stride!;
        const [dh, dw] = op.dilation!;
        const [ph, pw] = op.pad!;
        const Ho = Math.floor((H + 2 * ph - dh * (kh - 1) - 1) / sh) + 1;
        const Wo = Math.floor((W + 2 * pw - dw * (kw - 1) - 1) / sw) + 1;
        const pointwise = kh === 1 && kw === 1 && sh === 1 && sw === 1 && ph === 0 && pw === 0;
        if (op.groups === 1 && pointwise) {
          // 2D の pointwise も (C, H·W) の 1D として扱える
          k.dense1d(cur, C, H * W, this.wptr[i], this.bptr[i], op.cout!, 1, 1, 0, op.relu ? 1 : 0, nxt, H * W);
        } else if (op.groups === 1 && H === 1 && kh === 1 && sw === 1) {
          k.dense1d(cur, C, W, this.wptr[i], this.bptr[i], op.cout!, kw, dw, pw, op.relu ? 1 : 0, nxt, Wo);
        } else {
          k.conv(cur, C, H, W, this.wptr[i], this.bptr[i], op.cout!, kh, kw, sh, sw, dh, dw, ph, pw, op.groups!, op.relu ? 1 : 0, nxt, Ho, Wo);
        }
        [cur, nxt] = [nxt, cur];
        C = op.cout!;
        H = Ho;
        W = Wo;
      } else if (op.op === 'pool') {
        vec = pool({ d: new Float32Array(k.memory.buffer, cur, C * H * W), C, H, W }, op.mode === 'stats');
      } else if (op.op === 'linear') {
        vec = linear(vec!, op);
      }
    }
    return vec!;
  }
}
