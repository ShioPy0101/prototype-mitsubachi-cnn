/**
 * 音声区間全体の言語判定（複数の推論窓の集約と判定保留）。lid/decision.py と同じ定義。
 *
 * 目的は Gemini の文字起こしに渡す言語ヒント。判定できない区間は無理に確定せず unknown（判定保留）を返す。
 *  1. 発話の少ない窓（speech < min_speech）と、確率の無い窓（無音で推論しなかった窓）は投票から除外
 *  2. 集約: majority（最尤クラスの得票率）/ weighted（最大確率で重み付けした得票率）/ mean（確率の平均）
 *  3. 有効な窓が min_windows 未満・最上位が unknown クラス・信頼度 < しきい値・窓間の一致率 < min_agree なら unknown
 *     しきい値は tiers があれば有効窓数に応じて変える（窓が少ない短い区間ほど高い）。既定値は dev で決めたもの
 *     （reports/speaker/decision_policy_targets_only_r1.json: 対象 4 言語の区間で誤確定 ≤ 1%, 3 秒窓・1 秒ホップ前提。
     入力は対象言語だけと想定し、学習にない言語の受理は考慮しない）
 4. fillByContext: unknown の区間の前後が同じ言語なら、その言語で補完する（任意。区間の並びがある場合）
 * 日本語へのフォールバック等はここでは行わない（unknown の扱いはアプリケーション側で決める）。
 */
import { WindowResult } from './boundary';

export type AggMethod = 'majority' | 'weighted' | 'mean';

export interface DecisionParams {
  method: AggMethod;
  threshold: number;
  min_agree: number;
  min_windows: number;
  min_speech: number;
  /** [最小窓数, しきい値] の組。最小窓数が有効窓数以下の行のうち最小窓数が最大の行を使う。空なら threshold */
  tiers?: [number, number][];
}

export function thresholdFor(p: DecisionParams, n: number): number {
  let t = p.threshold;
  for (const [m, th] of [...(p.tiers ?? [])].sort((a, b) => a[0] - b[0])) if (n >= m) t = th;
  return t;
}

export const DEFAULT_DECISION: DecisionParams = {
  method: 'mean',
  threshold: 0.64,
  min_agree: 0,
  min_windows: 1,
  min_speech: 0.5,
  tiers: [
    [1, 0.64],
    [4, 0.6],
    [15, 0.4],
  ],
};

export interface Decision {
  /** 確定した言語のクラス番号。判定保留・対象外は unknownIdx */
  label: number;
  /** 判定を確定したか（false = unknown を返した） */
  decided: boolean;
  /** 集約後の最上位クラス（判定保留の理由の確認用）, -1 = 有効な窓なし */
  top: number;
  conf: number;
  agree: number;
  nWindows: number;
  reason: 'ok' | 'context' | 'no_speech' | 'too_few_windows' | 'unknown_class' | 'low_confidence' | 'disagreement';
}

export function aggregate(probs: ArrayLike<number>[], method: AggMethod, nClasses: number): Float64Array {
  const s = new Float64Array(nClasses);
  if (!probs.length) return s;
  if (method === 'mean') {
    for (const p of probs) for (let k = 0; k < nClasses; k++) s[k] += p[k];
    for (let k = 0; k < nClasses; k++) s[k] /= probs.length;
    return s;
  }
  let tot = 0;
  for (const p of probs) {
    const c = argmax(p, nClasses);
    const w = method === 'majority' ? 1 : p[c];
    s[c] += w;
    tot += w;
  }
  for (let k = 0; k < nClasses; k++) s[k] /= Math.max(tot, 1e-12);
  return s;
}

function argmax(p: ArrayLike<number>, n: number): number {
  let b = 0;
  for (let k = 1; k < n; k++) if (p[k] > p[b]) b = k;
  return b;
}

/** probs と speech（窓ごとの発話フレームの割合）から区間の判定を返す。 */
export function decide(
  probs: (ArrayLike<number> | null)[],
  speech: ArrayLike<number>,
  nClasses: number,
  unknownIdx: number,
  p: DecisionParams = DEFAULT_DECISION,
): Decision {
  const keep: ArrayLike<number>[] = [];
  probs.forEach((x, i) => {
    if (x && speech[i] >= p.min_speech) keep.push(x);
  });
  if (!keep.length) return { label: unknownIdx, decided: false, top: -1, conf: 0, agree: 0, nWindows: 0, reason: 'no_speech' };
  const sc = aggregate(keep, p.method, nClasses);
  const c = argmax(sc, nClasses);
  const agree = keep.filter((x) => argmax(x, nClasses) === c).length / keep.length;
  const base = { top: c, conf: sc[c], agree, nWindows: keep.length };
  let reason: Decision['reason'] = 'ok';
  if (keep.length < p.min_windows) reason = 'too_few_windows';
  else if (c === unknownIdx) reason = 'unknown_class';
  else if (sc[c] < thresholdFor(p, keep.length)) reason = 'low_confidence';
  else if (agree < p.min_agree) reason = 'disagreement';
  return reason === 'ok' ? { label: c, decided: true, reason, ...base } : { label: unknownIdx, decided: false, reason, ...base };
}

/** 窓の範囲 [startFrame, endFrame) に中心が入る窓だけで判定する（音声全体または検出した言語区間ごとの判定に使う）。 */
export function decideRange(
  windows: WindowResult[],
  win: number,
  startFrame: number,
  endFrame: number,
  nClasses: number,
  unknownIdx: number,
  p: DecisionParams = DEFAULT_DECISION,
): Decision {
  const sel = windows.filter((w) => {
    const c = w.start + win / 2;
    return c >= startFrame && c < endFrame;
  });
  return decide(
    sel.map((w) => w.probs),
    sel.map((w) => w.speech),
    nClasses,
    unknownIdx,
    p,
  );
}

/**
 * 文脈による簡単な補完。unknown の区間について、前後の区間（発話のない区間は飛ばす）が同じ言語に確定していれば、
 * その言語で確定する（reason = 'context'）。補完に使うのは元の判定だけで、補完結果を連鎖させない。lid/decision.py の fill_by_context と同じ定義。
 */
export function fillByContext(ds: Decision[], unknownIdx: number): Decision[] {
  const valid = ds.map((d) => d.reason !== 'no_speech');
  return ds.map((d, i) => {
    if (d.decided || !valid[i]) return d;
    let prev: Decision | undefined;
    for (let j = i - 1; j >= 0; j--) if (valid[j]) { prev = ds[j]; break; }
    let next: Decision | undefined;
    for (let j = i + 1; j < ds.length; j++) if (valid[j]) { next = ds[j]; break; }
    if (prev?.decided && next?.decided && prev.label === next.label && prev.label !== unknownIdx)
      return { ...d, label: prev.label, decided: true, reason: 'context' };
    return d;
  });
}
