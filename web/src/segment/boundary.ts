/**
 * 言語境界検出。lid/boundary.py と同一アルゴリズム（説明は Python 側の docstring を参照）。
 * Python の round()（偶数丸め）・np.argmax（最初の最大値）・np.percentile(method="lower") に合わせている。
 */

export const HOP_SEC = 0.01;

export type Method = 'fixed' | 'overlap' | 'twostage' | 'stream';

export interface BoundaryParams {
  method: Method;
  hop_sec: number;
  min_speech_ratio: number;
  conf_threshold: number;
  switch_penalty: number;
  min_segment_sec: number;
  snap_radius_sec: number;
  min_gap_sec: number;
  fine_step_sec: number;
  /** 推論窓の長さ（秒, 0 = 学習時の窓長）。stream では CMN の移動平均幅も窓長に合わせる */
  win_sec: number;
  /** stream: 境界候補の前後この範囲で左右区間を別々にプーリングして切替位置を再推定（0 で無効） */
  refine_sec: number;
  vad_rel_db: number;
  vad_abs_db: number;
  vad_percentile: number;
}

export const DEFAULT_PARAMS: BoundaryParams = {
  method: 'overlap',
  hop_sec: 0.5,
  min_speech_ratio: 0.5,
  conf_threshold: 0.5,
  switch_penalty: 3.0,
  min_segment_sec: 3.0,
  snap_radius_sec: 0.6,
  min_gap_sec: 0.15,
  fine_step_sec: 0.1,
  win_sec: 0,
  refine_sec: 0,
  vad_rel_db: 35.0,
  vad_abs_db: -55.0,
  vad_percentile: 99.0,
};

/** label: クラス番号、-1 = 無音、-2 = 低信頼度 */
export interface Segment {
  start: number;
  end: number;
  label: number;
  conf: number;
  evidence: number;
}

export interface Boundary {
  frame: number;
  from: number;
  to: number;
  snapped?: boolean;
}

export interface WindowResult {
  start: number;
  probs: Float32Array | null;
  speech: number;
}

export interface SegmentResult {
  segments: Segment[];
  boundaries: Boundary[];
  windows: WindowResult[];
  nInferences: number;
  nFrames: number;
  speech: Uint8Array;
}

/** (starts) → 各窓の事後確率。特徴量の切り出しと推論は呼び出し側が行う。 */
export type ClassifyBatch = (starts: number[]) => Promise<Float32Array[]>;

/** sec 秒の音声の特徴量フレーム数（lid/boundary.py の frames_for_sec と同じ） */
export function framesForSec(sec: number, sr = 16000, win = 400, hop = 160): number {
  return Math.floor((roundHalfEven(sec * sr) - win) / hop) + 1;
}

export function roundHalfEven(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (d > 0.5) return f + 1;
  if (d < 0.5) return f;
  return f % 2 === 0 ? f : f + 1;
}

export function vadFrames(db: Float32Array, p: BoundaryParams): Uint8Array {
  const out = new Uint8Array(db.length);
  if (!db.length) return out;
  const sorted = Float32Array.from(db).sort();
  const ref = sorted[Math.floor((p.vad_percentile / 100) * (db.length - 1))];
  const thr = Math.max(ref - p.vad_rel_db, p.vad_abs_db);
  for (let i = 0; i < db.length; i++) out[i] = db[i] > thr ? 1 : 0;
  return out;
}

export function silenceRuns(speech: Uint8Array, minFrames: number): [number, number][] {
  const runs: [number, number][] = [];
  let i = 0;
  const n = speech.length;
  while (i < n) {
    if (!speech[i]) {
      let j = i;
      while (j < n && !speech[j]) j++;
      if (j - i >= minFrames) runs.push([i, j]);
      i = j;
    } else i++;
  }
  return runs;
}

export function windowStarts(nFrames: number, win: number, hop: number): number[] {
  if (nFrames < win) return nFrames > 0 ? [0] : [];
  const starts: number[] = [];
  for (let s = 0; s <= nFrames - win; s += hop) starts.push(s);
  if (starts[starts.length - 1] !== nFrames - win) starts.push(nFrames - win);
  return starts;
}

class WindowClassifier {
  cache = new Map<number, { probs: Float32Array | null; speech: number }>();
  nInferences = 0;
  private prefix: Float64Array;

  constructor(
    speech: Uint8Array,
    private win: number,
    private fn: ClassifyBatch,
    private p: BoundaryParams,
  ) {
    this.prefix = new Float64Array(speech.length + 1);
    for (let i = 0; i < speech.length; i++) this.prefix[i + 1] = this.prefix[i] + speech[i];
  }

  private ratio(s: number): number {
    const e = Math.min(this.prefix.length - 1, s + this.win);
    const n = e - s;
    return n > 0 ? (this.prefix[e] - this.prefix[s]) / n : 0;
  }

  async get(starts: number[]) {
    const todo: number[] = [];
    for (const s of starts) {
      if (this.cache.has(s) || todo.includes(s)) continue;
      const r = this.ratio(s);
      if (r < this.p.min_speech_ratio) this.cache.set(s, { probs: null, speech: r });
      else todo.push(s);
    }
    if (todo.length) {
      const probs = await this.fn(todo);
      this.nInferences += todo.length;
      todo.forEach((s, i) => this.cache.set(s, { probs: probs[i], speech: this.ratio(s) }));
    }
    return starts.map((s) => this.cache.get(s)!);
  }
}

function argmax(a: ArrayLike<number>): number {
  let b = 0;
  for (let i = 1; i < a.length; i++) if (a[i] > a[b]) b = i;
  return b;
}

export function viterbi(emis: Float64Array[], penalty: number): Int32Array {
  const n = emis.length;
  const path = new Int32Array(n);
  if (!n) return path;
  const k = emis[0].length;
  let score = Float64Array.from(emis[0]);
  const back: Int32Array[] = [new Int32Array(k)];
  for (let i = 1; i < n; i++) {
    const best = argmax(score);
    const sw = score[best] - penalty;
    const bk = new Int32Array(k);
    const next = new Float64Array(k);
    for (let j = 0; j < k; j++) {
      if (score[j] >= sw) {
        bk[j] = j;
        next[j] = score[j] + emis[i][j];
      } else {
        bk[j] = best;
        next[j] = sw + emis[i][j];
      }
    }
    back.push(bk);
    score = next;
  }
  path[n - 1] = argmax(score);
  for (let i = n - 1; i > 0; i--) path[i - 1] = back[i][path[i]];
  return path;
}

interface WorkSeg {
  start: number;
  end: number;
  label: number;
  idx: number[];
}

export function decodeWindows(
  starts: number[],
  results: { probs: Float32Array | null }[],
  win: number,
  nFrames: number,
  nClasses: number,
  p: BoundaryParams,
): Segment[] {
  const n = starts.length;
  if (!n) return [];
  const centers = starts.map((s) => s + win / 2);
  const edges: number[] = [0];
  for (let i = 1; i < n; i++) edges.push(roundHalfEven((centers[i] + centers[i - 1]) / 2));
  edges.push(nFrames);
  const state = new Int32Array(n);
  const emis: Float64Array[] = [];
  for (let i = 0; i < n; i++) {
    const e = new Float64Array(nClasses);
    const pr = results[i].probs;
    if (!pr) state[i] = -1;
    else if (Math.max(...pr) < p.conf_threshold) state[i] = -2;
    else {
      const scale = (edges[i + 1] - edges[i]) / win;
      for (let k = 0; k < nClasses; k++) e[k] = Math.log(Math.max(pr[k], 1e-4)) * scale;
    }
    emis.push(e);
  }
  const path = viterbi(emis, p.switch_penalty);
  let segs: WorkSeg[] = [];
  for (let i = 0; i < n; i++) {
    const lab = path[i];
    const last = segs[segs.length - 1];
    if (last && last.label === lab) {
      last.end = edges[i + 1];
      last.idx.push(i);
    } else segs.push({ start: edges[i], end: edges[i + 1], label: lab, idx: [i] });
  }
  const meanProb = (seg: WorkSeg, lab: number) => {
    let s = 0;
    let c = 0;
    for (const i of seg.idx) if (state[i] === 0) { s += results[i].probs![lab]; c++; }
    return c ? s / c : 0;
  };
  const coalesce = (list: WorkSeg[]) => {
    const out: WorkSeg[] = [];
    for (const s of list) {
      const last = out[out.length - 1];
      if (last && last.label === s.label) {
        last.end = s.end;
        last.idx = last.idx.concat(s.idx);
      } else out.push(s);
    }
    return out;
  };
  const minLen = p.min_segment_sec / HOP_SEC;
  while (segs.length > 1) {
    const lens = segs.map((s) => s.end - s.start);
    const k = argmax(lens.map((v) => -v));
    if (lens[k] >= minLen) break;
    const cand = [k - 1, k + 1].filter((j) => j >= 0 && j < segs.length);
    let tgt = cand[0];
    for (const j of cand.slice(1)) if (meanProb(segs[k], segs[j].label) > meanProb(segs[k], segs[tgt].label)) tgt = j;
    const [a, b] = k < tgt ? [k, tgt] : [tgt, k];
    const merged: WorkSeg = {
      start: segs[a].start,
      end: segs[b].end,
      label: segs[tgt].label,
      idx: segs[a].idx.concat(segs[b].idx),
    };
    segs.splice(a, b - a + 1, merged);
    segs = coalesce(segs);
  }
  const result: Segment[] = [];
  for (const s of segs) {
    const ev = s.idx.filter((i) => state[i] === 0);
    let lab: number;
    let conf = 0;
    if (ev.length) {
      lab = s.label;
      conf = Math.round(meanProb(s, s.label) * 1e6) / 1e6;
    } else lab = s.idx.every((i) => state[i] === -1) ? -1 : -2;
    const last = result[result.length - 1];
    if (last && last.label === lab) {
      last.end = s.end;
      last.evidence += ev.length;
    } else result.push({ start: s.start, end: s.end, label: lab, conf, evidence: ev.length });
  }
  return result;
}

export function languageBoundaries(segs: Segment[]): Boundary[] {
  const out: Boundary[] = [];
  let last: Segment | null = null;
  let gapStart: number | null = null;
  for (const s of segs) {
    if (s.label < 0) {
      if (last && gapStart === null) gapStart = s.start;
      continue;
    }
    if (last && s.label !== last.label) {
      const t = gapStart !== null ? (gapStart + s.start) / 2 : s.start;
      out.push({ frame: t, from: last.label, to: s.label });
    }
    last = s;
    gapStart = null;
  }
  return out;
}

export function snap(bounds: Boundary[], speech: Uint8Array, p: BoundaryParams): Boundary[] {
  const runs = silenceRuns(speech, roundHalfEven(p.min_gap_sec / HOP_SEC));
  if (!runs.length) return bounds;
  const mids = runs.map(([a, b]) => (a + b) / 2);
  return bounds.map((b) => {
    const d = mids.map((m) => Math.abs(m - b.frame));
    const j = argmax(d.map((v) => -v));
    return d[j] <= p.snap_radius_sec / HOP_SEC ? { ...b, frame: mids[j], snapped: true } : b;
  });
}

/** 任意のフレーム区間 [a, b) をプーリングした事後確率（stream のみ） */
export type RangeProbs = (ranges: [number, number][]) => Promise<Float32Array[]>;

/** lid/boundary.py の refine_stream と同じ。 */
export async function refineStream(
  bounds: Boundary[], rangeProbs: RangeProbs, nFrames: number, win: number, p: BoundaryParams,
): Promise<Boundary[]> {
  const step = Math.max(1, roundHalfEven(p.fine_step_sec / HOP_SEC));
  const radius = roundHalfEven(p.refine_sec / HOP_SEC);
  const minLen = roundHalfEven(1.0 / HOP_SEC);
  const edges = [0, ...bounds.map((b) => roundHalfEven(b.frame)), nFrames];
  const out: Boundary[] = [];
  for (let i = 0; i < bounds.length; i++) {
    const b = bounds[i];
    const [lb, t0, rb] = [edges[i], edges[i + 1], edges[i + 2]];
    const lo = Math.max(t0 - radius, lb + minLen);
    const hi = Math.min(t0 + radius, rb - minLen);
    const cands: number[] = [];
    if (lo <= hi) for (let t = t0 - Math.floor((t0 - lo) / step) * step; t <= hi; t += step) cands.push(t);
    if (!cands.length) {
      out.push(b);
      continue;
    }
    const ranges: [number, number][] = [
      ...cands.map((t) => [Math.max(lb, t - win), t] as [number, number]),
      ...cands.map((t) => [t, Math.min(rb, t + win)] as [number, number]),
    ];
    const pr = await rangeProbs(ranges);
    const n = cands.length;
    let best = -Infinity;
    let bestT = b.frame;
    for (let k = 0; k < n; k++) {
      const sc = Math.log(Math.max(pr[k][b.from], 1e-4)) + Math.log(Math.max(pr[n + k][b.to], 1e-4));
      if (sc > best) {
        best = sc;
        bestT = cands[k];
      }
    }
    out.push({ ...b, frame: bestT });
  }
  return out;
}

export async function segmentAudio(
  db: Float32Array,
  nFrames: number,
  win: number,
  nClasses: number,
  classify: ClassifyBatch,
  p: BoundaryParams,
  rangeProbs?: RangeProbs,
): Promise<SegmentResult> {
  const speech = vadFrames(db, p);
  const wc = new WindowClassifier(speech, win, classify, p);
  const hop = p.method === 'overlap' || p.method === 'stream' ? Math.max(1, roundHalfEven(p.hop_sec / HOP_SEC)) : win;
  const starts = windowStarts(nFrames, win, hop);
  const results = await wc.get(starts);
  const segs = decodeWindows(starts, results, win, nFrames, nClasses, p);
  let bounds = languageBoundaries(segs);
  if (p.method === 'twostage') {
    const step = Math.max(1, roundHalfEven(p.fine_step_sec / HOP_SEC));
    const refined: Boundary[] = [];
    for (const b of bounds) {
      const t0 = roundHalfEven(b.frame);
      const lo = Math.max(win, t0 - win);
      const hi = Math.min(nFrames - win, t0 + win);
      const cands: number[] = [];
      for (let t = lo; t <= hi; t += step) cands.push(t);
      if (!cands.length) {
        refined.push(b);
        continue;
      }
      const left = await wc.get(cands.map((t) => t - win));
      const right = await wc.get(cands);
      let best = -Infinity;
      let bestT = b.frame;
      cands.forEach((t, i) => {
        const pl = left[i].probs;
        const pr = right[i].probs;
        const sl = pl ? Math.log(Math.max(pl[b.from], 1e-4)) : Math.log(1 / nClasses);
        const sr = pr ? Math.log(Math.max(pr[b.to], 1e-4)) : Math.log(1 / nClasses);
        if (sl + sr > best) {
          best = sl + sr;
          bestT = t;
        }
      });
      refined.push({ ...b, frame: bestT });
    }
    bounds = refined;
  }
  if (p.method === 'stream' && p.refine_sec > 0 && bounds.length && rangeProbs) {
    bounds = await refineStream(bounds, rangeProbs, nFrames, win, p);
  }
  bounds = snap(bounds, speech, p);
  const windows = starts.map((s, i) => ({ start: s, probs: results[i].probs, speech: results[i].speech }));
  return { segments: segs, boundaries: bounds, windows, nInferences: wc.nInferences, nFrames, speech };
}
