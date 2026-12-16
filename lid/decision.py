"""音声区間全体の言語判定（複数の推論窓の集約と判定保留）。

目的: Gemini の文字起こしに渡す言語ヒントを事前に得ること。すべての区間に言語を返すことより、
判定できる区間に信頼できる結果を返すことを優先する。判定できない区間は unknown（判定保留）を返す。

手順:
  1. 区間を推論窓（例: 3 秒窓・1 秒ホップ）に分け、各窓の 5 クラス確率を得る。
  2. 発話の少ない窓（VAD による発話フレームの割合が min_speech 未満）は投票から除外する。
  3. 集約方式ごとに各クラスの得点を計算し、最上位クラス c とその得点（信頼度）を得る。
       majority : 各窓の最尤クラスの得票率
       weighted : 各窓の最尤クラスに、その窓の最大確率で重み付けした得票率
       mean     : 窓の確率の平均
  4. 次のいずれかなら unknown を返す:
       - 有効な窓が min_windows 未満（無音・短すぎる）
       - c が unknown クラス（対象外の言語と判定）
       - 信頼度 < threshold（tiers があれば有効窓数に応じたしきい値。窓が少ない短い区間ほど高いしきい値にする）
       - 窓間の一致率（c を最尤とした窓の割合）< min_agree
ブラウザ実装（web/src/segment/decision.ts）と同じ定義。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

METHODS = ("majority", "weighted", "mean")


@dataclass
class DecisionParams:
    method: str = "mean"
    threshold: float = 0.6
    min_agree: float = 0.0
    min_windows: int = 1
    min_speech: float = 0.5
    # 有効窓数に応じたしきい値: [(最小窓数, しきい値), ...]。最小窓数が n 以下の行のうち最小窓数が最大の行を使う。空なら threshold
    tiers: tuple = ()

    def threshold_for(self, n: int) -> float:
        t = self.threshold
        for m, th in sorted(self.tiers):
            if n >= m:
                t = th
        return t


def aggregate(probs: np.ndarray, method: str) -> np.ndarray:
    """probs: (N, K) 有効な窓の確率 → (K,) クラス得点（合計 1）。"""
    K = probs.shape[1]
    if method == "mean":
        return probs.mean(0)
    top = probs.argmax(1)
    w = np.ones(len(probs)) if method == "majority" else probs.max(1)
    s = np.bincount(top, weights=w, minlength=K)
    return s / max(s.sum(), 1e-12)


def segment_scores(probs: np.ndarray, speech_frac: np.ndarray, method: str, min_speech: float = 0.5):
    """判定に必要な量を返す: (クラス, 信頼度, 一致率, 有効窓数)。有効窓が無ければクラス -1。"""
    keep = speech_frac >= min_speech
    if not keep.any():
        return -1, 0.0, 0.0, 0
    p = probs[keep]
    sc = aggregate(p, method)
    c = int(sc.argmax())
    agree = float((p.argmax(1) == c).mean())
    return c, float(sc[c]), agree, int(keep.sum())


def decide(c: int, conf: float, agree: float, n: int, unknown_idx: int, p: DecisionParams) -> int:
    """最終判定（クラス番号, unknown_idx = 判定保留/対象外）。"""
    if c < 0 or n < p.min_windows or c == unknown_idx or conf < p.threshold_for(n) or agree < p.min_agree:
        return unknown_idx
    return c


def fill_by_context(labels, unknown_idx: int, valid=None) -> list:
    """文脈による簡単な補完: unknown の区間の前後（発話のない区間は飛ばす）が同じ言語に確定していれば、その言語にする。
    補完に使うのは元の判定だけ（補完した結果を連鎖させない）。valid=False の区間（発話なし）は補完しない。
    web/src/segment/decision.ts の fillByContext と同じ定義。"""
    labels = [int(x) for x in labels]
    valid = [True] * len(labels) if valid is None else [bool(v) for v in valid]
    out = list(labels)
    for i, lab in enumerate(labels):
        if lab != unknown_idx or not valid[i]:
            continue
        prev = next((labels[j] for j in range(i - 1, -1, -1) if valid[j]), None)
        nxt = next((labels[j] for j in range(i + 1, len(labels)) if valid[j]), None)
        if prev is not None and prev == nxt and prev != unknown_idx:
            out[i] = prev
    return out
