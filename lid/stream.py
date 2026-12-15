"""共有畳み込み推論（stream）: 音声全体に畳み込み層を 1 回だけ適用し、窓ごとには統計プーリングと全結合だけを行う。

窓ごとに独立して推論すると、重複窓（ホップ 0.5 秒・窓 3 秒）では同じフレームを 6 回畳み込む。
DS-CNN はプーリングの手前まで時間方向に畳み込むだけなので、
  1. CMN を「窓内平均」から「各フレームの前後 radius フレームの移動平均」に置き換え、
  2. 畳み込み部をチャンク単位（受容野ぶんの重なり付き）で全体に適用して時系列特徴 h (C, T/S) を得て、
  3. 各窓は h の該当区間を統計プーリング → 全結合、
とすれば、推論コストは窓数ではなく音声長に比例する（ホップを細かくしてもほぼ増えない）。
同じ学習済みモデルをそのまま使う（再学習不要）。ブラウザ実装は web/src/infer/stream.ts。
"""

from __future__ import annotations

import numpy as np
import torch


def sliding_cmn(feats: np.ndarray, radius: int) -> np.ndarray:
    """feats (M, T) の各フレームから前後 radius フレーム（端は存在する範囲）の平均を引く。"""
    T = feats.shape[1]
    c = np.concatenate([np.zeros((feats.shape[0], 1)), np.cumsum(feats, axis=1, dtype=np.float64)], axis=1)
    idx = np.arange(T)
    lo = np.clip(idx - radius, 0, T)
    hi = np.clip(idx + radius + 1, 0, T)
    return (feats - (c[:, hi] - c[:, lo]) / (hi - lo)).astype(np.float32)


class StreamNet:
    """fused ops（lid.export.fused_ops / read_lidw）から共有畳み込み推論を行う参照実装。"""

    def __init__(self, ops: list[dict], win_frames: int, radius: int | None = None):
        if ops[0]["op"] != "cmn" or ops[0].get("mode") == "cmvn":
            raise ValueError("stream 推論は CMN（平均のみ）のモデルに限る")
        self.ops = ops
        self.trunk = [o for o in ops if o["op"] in ("to1d", "conv")]
        self.pool = next(o for o in ops if o["op"] == "pool")
        self.head = [o for o in ops if o["op"] == "linear"]
        self.win = win_frames
        self.radius = win_frames // 2 if radius is None else radius
        self.stride = int(np.prod([o["stride"][1] for o in self.trunk if o["op"] == "conv"]))
        rf, jump = 1, 1
        for o in self.trunk:
            if o["op"] == "conv":
                rf += (o["kernel"][1] - 1) * o["dilation"][1] * jump
                jump *= o["stride"][1]
        S = self.stride
        self.margin = -(-rf // S) * S  # 受容野以上・ストライドの倍数（チャンク境界で結果が一致する余白）

    def _trunk(self, x: np.ndarray) -> np.ndarray:
        """x (M, L) -> (C, L') 畳み込み部（周波数方向は平均）。"""
        t = torch.from_numpy(np.ascontiguousarray(x))[None, None]
        with torch.no_grad():
            for o in self.trunk:
                if o["op"] == "to1d":
                    t = t.reshape(1, -1, 1, t.shape[3])
                else:
                    t = torch.nn.functional.conv2d(t, torch.from_numpy(o["w"]), torch.from_numpy(o["b"]), stride=o["stride"],
                                                   padding=o["pad"], dilation=o["dilation"], groups=o["groups"])
                    t = torch.relu(t) if o["relu"] else t
        return t[0].mean(dim=1).numpy()

    def frame_features(self, feats: np.ndarray, chunk_out: int = 1024) -> np.ndarray:
        """feats (M, T) 正規化済み log-mel -> h (C, ceil(T/S))。チャンク処理で活性メモリを抑える。"""
        x = sliding_cmn(feats, self.radius)
        T, S, Mg = x.shape[1], self.stride, self.margin
        n_out = -(-T // S)
        parts = []
        for j0 in range(0, n_out, chunk_out):
            j1 = min(n_out, j0 + chunk_out)
            a0 = max(0, j0 * S - Mg)
            a1 = min(T, j1 * S + Mg)
            h = self._trunk(x[:, a0:a1])
            parts.append(h[:, j0 - a0 // S : j1 - a0 // S])
        return np.concatenate(parts, axis=1)

    def window_range(self, start: int) -> tuple[int, int]:
        j0 = start // self.stride
        return j0, j0 + -(-self.win // self.stride)

    def window_logits(self, h: np.ndarray, starts: list[int]) -> np.ndarray:
        return self.range_logits(h, [self.window_range(s) for s in starts])

    def frame_range(self, a: int, b: int) -> tuple[int, int]:
        """フレーム区間 [a, b) → h の区間（少なくとも 1 要素）"""
        j0 = a // self.stride
        return j0, max(j0 + 1, -(-b // self.stride))

    def range_logits(self, h: np.ndarray, ranges: list[tuple[int, int]]) -> np.ndarray:
        out = []
        for j0, j1 in ranges:
            seg = h[:, j0 : min(j1, h.shape[1])].astype(np.float64)
            mu = seg.mean(axis=1)
            if self.pool["mode"] == "stats":
                v = np.concatenate([mu, np.sqrt(((seg - mu[:, None]) ** 2).mean(axis=1) + 1e-5)])
            else:
                v = mu
            for o in self.head:
                v = v @ o["w"].T.astype(np.float64) + o["b"]
                v = np.maximum(v, 0) if o["relu"] else v
            out.append(v)
        return np.asarray(out, np.float32)


class StreamClassifier:
    """boundary.segment に渡す分類器。bind(feats) で音声全体の時系列特徴を 1 回計算する。"""

    by_starts = True

    def __init__(self, net: StreamNet, softmax_fn):
        self.net, self.softmax = net, softmax_fn
        self.h: np.ndarray | None = None

    def bind(self, feats: np.ndarray, win_frames: int | None = None) -> "StreamClassifier":
        """win_frames: 推論窓（プーリング長）。学習時と異なってよい。CMN の移動平均幅は窓長の半分。"""
        net = self.net if win_frames in (None, self.net.win) else StreamNet(self.net.ops, win_frames)
        c = StreamClassifier(net, self.softmax)
        c.h = net.frame_features(feats)
        return c

    def __call__(self, starts: list[int]) -> np.ndarray:
        return self.softmax(self.net.window_logits(self.h, starts))

    def ranges(self, ranges: list[tuple[int, int]]) -> np.ndarray:
        """任意のフレーム区間 [a, b) をプーリングした事後確率（境界の再推定用）"""
        return self.softmax(self.net.range_logits(self.h, [self.net.frame_range(a, b) for a, b in ranges]))
