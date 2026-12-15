"""連続音声の言語境界検出。web/src/segment/boundary.ts と同一のアルゴリズム（パリティテストあり）。

時間軸はすべて 10 ms フレーム（特徴量のフレームと同じ: 開始サンプル = 160 * i, 長さ 400）。
特徴量は音声全体で一度だけ計算し、窓はフレーム列のスライスとして切り出す（窓ごとの計算と同値）。

方式:
  fixed    : 非重複の固定長窓（hop = 窓長）
  overlap  : 重複窓（hop < 窓長）
  twostage : 粗探索（非重複窓）で境界候補を出し、候補の前後 ±窓長 を fine_step 刻みで
             「左窓が言語 A・右窓が言語 B」となる尤度が最大の位置を探す

共通の後処理:
  - 無音（窓内の発話フレーム率 < min_speech_ratio）と低信頼度（最大事後確率 < conf_threshold）の窓は
    一様分布として扱い、言語を無理に決めない
  - Viterbi 平滑化（言語切替に switch_penalty を課す。窓の重なりに依存しないよう対数尤度を hop/窓長 でスケール）
  - min_segment_sec 未満の言語区間を前後に吸収（短い外国語の混入による過剰分割の抑制）
  - 根拠となる窓が無い区間は silence / uncertain とし、境界は前後の言語が異なるときのみ置く
  - 境界から snap_radius_sec 以内に無音区間があれば、その中央へ移動
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Callable

import numpy as np

HOP_SEC = 0.01  # 1 フレーム = 10 ms


@dataclass
class BoundaryParams:
    method: str = "overlap"  # fixed | overlap | twostage | stream
    hop_sec: float = 0.5  # overlap の窓シフト
    min_speech_ratio: float = 0.5
    conf_threshold: float = 0.5
    switch_penalty: float = 3.0
    min_segment_sec: float = 3.0
    snap_radius_sec: float = 0.6
    min_gap_sec: float = 0.15  # 無音として扱う最短の非発話区間
    fine_step_sec: float = 0.1
    win_sec: float = 0.0  # 推論窓の長さ（0 = 学習時の窓長）。stream では CMN の移動平均幅も窓長に合わせる
    refine_sec: float = 0.0  # stream: 境界候補の前後この範囲で、左右区間を別々にプーリングして切替位置を再推定（0 で無効）
    vad_rel_db: float = 35.0
    vad_abs_db: float = -55.0
    vad_percentile: float = 99.0

    def to_dict(self):
        return asdict(self)


def frame_energy_db(wave: np.ndarray, win: int = 400, hop: int = 160) -> np.ndarray:
    n = 0 if len(wave) < win else (len(wave) - win) // hop + 1
    if n == 0:
        return np.zeros(0, np.float32)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    ms = np.mean(wave[idx].astype(np.float64) ** 2, axis=1)
    return (10 * np.log10(ms + 1e-12)).astype(np.float32)


def vad_frames(db: np.ndarray, p: BoundaryParams) -> np.ndarray:
    if len(db) == 0:
        return np.zeros(0, bool)
    ref = float(np.percentile(db, p.vad_percentile, method="lower"))
    return db > max(ref - p.vad_rel_db, p.vad_abs_db)


def silence_runs(speech: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    """非発話フレームの連続区間 [start, end)（min_frames 以上）。"""
    runs = []
    i, n = 0, len(speech)
    while i < n:
        if not speech[i]:
            j = i
            while j < n and not speech[j]:
                j += 1
            if j - i >= min_frames:
                runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


class WindowClassifier:
    """窓開始フレーム → 事後確率（キャッシュ付き）。classify_batch は (B, M, win_frames) → (B, K) の確率。"""

    def __init__(self, feats: np.ndarray, speech: np.ndarray, win_frames: int,
                 classify_batch: Callable[[np.ndarray], np.ndarray], p: BoundaryParams,
                 prob_cache: dict[int, np.ndarray] | None = None):
        self.feats, self.speech, self.win, self.fn, self.p = feats, speech, win_frames, classify_batch, p
        self.cache: dict[int, tuple[np.ndarray | None, float]] = {}
        self.prob_cache = prob_cache  # 評価時のみ: 開始フレーム → 事後確率（パラメータ探索間で再利用）
        self.n_inferences = 0

    def get(self, starts: list[int]) -> list[tuple[np.ndarray | None, float]]:
        todo = []
        for s in starts:
            if s in self.cache:
                continue
            ratio = float(self.speech[s : s + self.win].mean()) if self.win else 0.0
            if ratio < self.p.min_speech_ratio:
                self.cache[s] = (None, ratio)
            else:
                todo.append(s)
        if todo:
            self.n_inferences += len(todo)
            pc = self.prob_cache if self.prob_cache is not None else {}
            need = [s for s in todo if s not in pc]
            if need:
                if getattr(self.fn, "by_starts", False):  # stream: 共有特徴から窓開始位置で直接求める
                    probs_need = self.fn(need)
                else:
                    probs_need = self.fn(np.stack([self.feats[:, s : s + self.win] for s in need]))
                for s, pr in zip(need, probs_need):
                    pc[s] = pr
            probs = [pc[s] for s in todo]
            for s, pr in zip(todo, probs):
                self.cache[s] = (np.asarray(pr, np.float64), float(self.speech[s : s + self.win].mean()))
        return [self.cache[s] for s in starts]


def window_starts(n_frames: int, win: int, hop: int) -> list[int]:
    if n_frames < win:
        return [0] if n_frames > 0 else []
    starts = list(range(0, n_frames - win + 1, hop))
    if starts[-1] != n_frames - win:
        starts.append(n_frames - win)  # 末尾を必ず覆う
    return starts


def viterbi(emis: np.ndarray, penalty: float) -> np.ndarray:
    n, k = emis.shape
    if n == 0:
        return np.zeros(0, int)
    score = emis[0].copy()
    back = np.zeros((n, k), int)
    for i in range(1, n):
        best = int(np.argmax(score))
        stay = score
        switch = score[best] - penalty
        back[i] = np.where(stay >= switch, np.arange(k), best)
        score = np.maximum(stay, switch) + emis[i]
    path = np.zeros(n, int)
    path[-1] = int(np.argmax(score))
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def decode_windows(starts: list[int], results, win: int, n_frames: int, n_classes: int, p: BoundaryParams):
    """窓列 → 区間列 [{start, end, label, conf, evidence}]（フレーム単位, label は class index / -1=silence / -2=uncertain）。"""
    n = len(starts)
    if n == 0:
        return []
    centers = np.array([s + win / 2 for s in starts])
    # 窓 i の担当区間: 隣接中心の中点で区切る
    edges = np.concatenate([[0.0], (centers[1:] + centers[:-1]) / 2, [float(n_frames)]])
    edges = np.round(edges).astype(int)
    hop_eff = np.diff(edges).astype(float)
    emis = np.zeros((n, n_classes))
    state = np.zeros(n, int)  # 0=言語の根拠あり, -1=無音, -2=低信頼度
    for i, (pr, _ratio) in enumerate(results):
        if pr is None:
            state[i] = -1
            continue
        if pr.max() < p.conf_threshold:
            state[i] = -2
            continue
        emis[i] = np.log(np.maximum(pr, 1e-4)) * (hop_eff[i] / win)
    path = viterbi(emis, p.switch_penalty)
    segs = []
    for i in range(n):
        lab = int(path[i])
        if segs and segs[-1]["label"] == lab:
            segs[-1]["end"] = int(edges[i + 1])
            segs[-1]["idx"].append(i)
        else:
            segs.append({"start": int(edges[i]), "end": int(edges[i + 1]), "label": lab, "idx": [i]})
    probs = [r[0] for r in results]

    def mean_prob(seg, lab):
        v = [probs[i][lab] for i in seg["idx"] if state[i] == 0]
        return float(np.mean(v)) if v else 0.0

    # 短い言語区間を前後に吸収
    min_len = p.min_segment_sec / HOP_SEC
    while len(segs) > 1:
        lens = [s["end"] - s["start"] for s in segs]
        k = int(np.argmin(lens))
        if lens[k] >= min_len:
            break
        cand = [j for j in (k - 1, k + 1) if 0 <= j < len(segs)]
        tgt = max(cand, key=lambda j: (mean_prob(segs[k], segs[j]["label"]), -abs(j - k)))
        a, b = sorted((k, tgt))
        merged = {"start": segs[a]["start"], "end": segs[b]["end"], "label": segs[tgt]["label"],
                  "idx": segs[a]["idx"] + segs[b]["idx"]}
        segs[a : b + 1] = [merged]
        # 吸収後に同一ラベルが隣接したら結合
        out = []
        for s in segs:
            if out and out[-1]["label"] == s["label"]:
                out[-1]["end"] = s["end"]
                out[-1]["idx"] += s["idx"]
            else:
                out.append(s)
        segs = out
    result = []
    for s in segs:
        ev = [i for i in s["idx"] if state[i] == 0]
        if ev:
            lab, conf = s["label"], mean_prob(s, s["label"])
        else:
            lab = -1 if all(state[i] == -1 for i in s["idx"]) else -2
            conf = 0.0
        result.append({"start": s["start"], "end": s["end"], "label": lab, "conf": round(conf, 6),
                       "evidence": len(ev)})
    # 根拠なし区間に分けられた同一言語を結合
    out = []
    for s in result:
        if out and out[-1]["label"] == s["label"]:
            out[-1]["end"] = s["end"]
            out[-1]["evidence"] += s["evidence"]
        else:
            out.append(s)
    return out


def language_boundaries(segs: list[dict]) -> list[dict]:
    """言語区間の切り替わり位置（フレーム）。間に無音/低信頼度区間があればその中央。"""
    out = []
    last = None
    gap_start = None
    for s in segs:
        if s["label"] < 0:
            if last is not None and gap_start is None:
                gap_start = s["start"]
            continue
        if last is not None and s["label"] != last["label"]:
            t = (gap_start + s["start"]) / 2 if gap_start is not None else s["start"]
            out.append({"frame": float(t), "from": last["label"], "to": s["label"]})
        last = s
        gap_start = None
    return out


def snap(boundaries: list[dict], speech: np.ndarray, p: BoundaryParams) -> list[dict]:
    runs = silence_runs(speech, int(round(p.min_gap_sec / HOP_SEC)))
    if not runs:
        return boundaries
    mids = np.array([(a + b) / 2 for a, b in runs])
    out = []
    for b in boundaries:
        d = np.abs(mids - b["frame"])
        j = int(np.argmin(d))
        if d[j] <= p.snap_radius_sec / HOP_SEC:
            b = {**b, "frame": float(mids[j]), "snapped": True}
        out.append(b)
    return out


def refine_stream(bounds: list[dict], clf, n_frames: int, win_frames: int, p: BoundaryParams) -> list[dict]:
    """共有特徴 h 上で、切替位置 t の左 [max(前の境界, t-win), t) と右 [t, min(次の境界, t+win)) を別々に
    プーリングし、log p(from | 左) + log p(to | 右) が最大の t を選ぶ（候補は fine_step 刻み、左右とも 1 秒以上）。"""
    step = max(1, int(round(p.fine_step_sec / HOP_SEC)))
    radius = int(round(p.refine_sec / HOP_SEC))
    min_len = int(round(1.0 / HOP_SEC))
    edges = [0] + [int(round(b["frame"])) for b in bounds] + [n_frames]
    out = []
    for i, b in enumerate(bounds):
        t0, lb, rb = edges[i + 1], edges[i], edges[i + 2]
        lo, hi = max(t0 - radius, lb + min_len), min(t0 + radius, rb - min_len)
        cands = list(range(t0 - ((t0 - lo) // step) * step, hi + 1, step)) if lo <= hi else []
        if not cands:
            out.append(b)
            continue
        ranges = [(max(lb, t - win_frames), t) for t in cands] + [(t, min(rb, t + win_frames)) for t in cands]
        pr = clf.ranges(ranges)
        n = len(cands)
        score = np.log(np.maximum(pr[:n, b["from"]], 1e-4)) + np.log(np.maximum(pr[n:, b["to"]], 1e-4))
        out.append({**b, "frame": float(cands[int(np.argmax(score))])})
    return out


def frames_for_sec(sec: float, sr: int = 16000, win: int = 400, hop: int = 160) -> int:
    """sec 秒の音声の特徴量フレーム数（学習時のクロップと同じ数え方）"""
    return (int(round(sec * sr)) - win) // hop + 1


def segment(feats: np.ndarray, db: np.ndarray, win_frames: int, classify_batch, n_classes: int,
            p: BoundaryParams, prob_cache: dict | None = None) -> dict:
    """feats: (M, F) 正規化済み log-mel、db: (F,) フレームエネルギー。"""
    n_frames = feats.shape[1]
    speech = vad_frames(db, p)
    if p.win_sec > 0:
        win_frames = min(frames_for_sec(p.win_sec), n_frames)
    if p.method == "stream":
        classify_batch = classify_batch.bind(feats, win_frames)  # 音声全体の畳み込みを 1 回だけ計算
    wc = WindowClassifier(feats, speech, win_frames, classify_batch, p, prob_cache)
    if p.method in ("overlap", "stream"):
        hop = max(1, int(round(p.hop_sec / HOP_SEC)))
    else:
        hop = win_frames
    starts = window_starts(n_frames, win_frames, hop)
    results = wc.get(starts)
    segs = decode_windows(starts, results, win_frames, n_frames, n_classes, p)
    bounds = language_boundaries(segs)
    if p.method == "twostage":
        step = max(1, int(round(p.fine_step_sec / HOP_SEC)))
        refined = []
        for b in bounds:
            t0 = int(round(b["frame"]))
            lo = max(win_frames, t0 - win_frames)
            hi = min(n_frames - win_frames, t0 + win_frames)
            cands = list(range(lo, hi + 1, step))
            if not cands:
                refined.append(b)
                continue
            left = wc.get([t - win_frames for t in cands])
            right = wc.get(cands)
            best, best_t = -np.inf, b["frame"]
            for t, (pl, _), (pr, _) in zip(cands, left, right):
                sl = np.log(max(pl[b["from"]], 1e-4)) if pl is not None else np.log(1.0 / n_classes)
                sr = np.log(max(pr[b["to"]], 1e-4)) if pr is not None else np.log(1.0 / n_classes)
                if sl + sr > best:
                    best, best_t = sl + sr, float(t)
            refined.append({**b, "frame": best_t})
        bounds = refined
    if p.method == "stream" and p.refine_sec > 0 and bounds:
        bounds = refine_stream(bounds, classify_batch, n_frames, win_frames, p)
    bounds = snap(bounds, speech, p)
    windows = [{"start": s, "probs": None if r[0] is None else [round(float(v), 6) for v in r[0]],
                "speech": round(r[1], 4)} for s, r in zip(starts, results)]
    return {"segments": segs, "boundaries": bounds, "windows": windows, "n_inferences": wc.n_inferences,
            "n_frames": n_frames, "speech": speech}
