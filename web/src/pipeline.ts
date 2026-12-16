/** 特徴量抽出 → 窓推論 → 境界検出。Worker とテストの両方から使う。 */
import { Backend } from './infer/backend';
import { FeatureConfig, LogMelExtractor, frameEnergyDb, sliceFrames } from './dsp/features';
import { BoundaryParams, SegmentResult, framesForSec, segmentAudio } from './segment/boundary';
import { StreamRunner } from './infer/stream';
import { softmax } from './infer/lidw';
import { DEFAULT_DECISION, Decision, DecisionParams, decideRange, fillByContext } from './segment/decision';

export interface ModelMeta {
  name: string;
  labels: string[];
  features: FeatureConfig;
  frames: number; // 窓のフレーム数（学習時の入力長）
}

/** 音声全体と各区間の言語判定（unknown = 判定保留・対象外の言語） */
export interface Decisions {
  audio: Decision;
  segments: Decision[];
}

export interface Timings {
  featureMs: number;
  inferMs: number;
  segmentMs: number;
  totalMs: number;
  audioSec: number;
  rtf: number;
}

export async function analyze(
  wave: Float32Array,
  meta: ModelMeta,
  backend: Backend,
  params: BoundaryParams,
  now: () => number = () => performance.now(),
  decision: DecisionParams = DEFAULT_DECISION,
): Promise<{ result: SegmentResult; timings: Timings; decisions: Decisions }> {
  const t0 = now();
  const minSamples = (meta.frames - 1) * meta.features.hop_length + meta.features.win_length;
  if (wave.length < minSamples) {
    const padded = new Float32Array(minSamples); // 窓長より短い音声は末尾を無音で埋める（Python 側と同じ）
    padded.set(wave);
    wave = padded;
  }
  const feats = new LogMelExtractor(meta.features).compute(wave);
  const db = frameEnergyDb(wave, meta.features.win_length, meta.features.hop_length);
  const t1 = now();
  let inferMs = 0;
  // 推論窓: 既定は学習時の窓長。win_sec 指定時はその長さ（学習より短い窓で境界の時間分解能を上げる）
  const win = params.win_sec > 0 ? Math.min(framesForSec(params.win_sec), feats.frames) : meta.frames;
  const M = feats.nMels;
  let classify = async (starts: number[]) => {
    const out: Float32Array[] = [];
    const B = 32;
    for (let i = 0; i < starts.length; i += B) {
      const chunk = starts.slice(i, i + B);
      const x = new Float32Array(chunk.length * M * win);
      chunk.forEach((s, j) => sliceFrames(feats, s, win, x.subarray(j * M * win, (j + 1) * M * win)));
      const ts = now();
      out.push(...(await backend.classify(x, chunk.length, M, win)));
      inferMs += now() - ts;
    }
    return out;
  };
  let rangeProbs: ((r: [number, number][]) => Promise<Float32Array[]>) | undefined;
  if (params.method === 'stream') {
    if (!backend.trunkModel) throw new Error('共有畳み込み（stream）は TypeScript / 自作 WASM の推論方式でのみ使えます');
    const runner = new StreamRunner(backend.trunkModel, win);
    const ts = now();
    const ff = runner.frameFeatures(feats); // 音声全体の畳み込みを 1 回だけ計算
    inferMs += now() - ts;
    classify = async (starts: number[]) => {
      const t = now();
      const out = runner.windowLogits(ff, starts).map((l) => softmax(l));
      inferMs += now() - t;
      return out;
    };
    rangeProbs = async (ranges) => {
      const t = now();
      const out = runner.rangeLogits(ff, ranges).map((l) => softmax(l));
      inferMs += now() - t;
      return out;
    };
  }
  const result = await segmentAudio(db, feats.frames, win, meta.labels.length, classify, params, rangeProbs);
  // 音声区間の言語判定: 音声全体と、検出した区間ごとに窓を集約する（確定できなければ unknown）
  const K = meta.labels.length;
  const unk = meta.labels.indexOf('unknown');
  const decisions: Decisions = {
    audio: decideRange(result.windows, win, 0, feats.frames, K, unk, decision),
    segments: fillByContext(
      result.segments.map((sg) => decideRange(result.windows, win, sg.start, sg.end, K, unk, decision)),
      unk,
    ),
  };
  const t2 = now();
  const audioSec = wave.length / meta.features.sample_rate;
  const totalMs = t2 - t0;
  return {
    result,
    decisions,
    timings: {
      featureMs: t1 - t0,
      inferMs,
      segmentMs: t2 - t1 - inferMs,
      totalMs,
      audioSec,
      rtf: totalMs / 1000 / Math.max(audioSec, 1e-9),
    },
  };
}
