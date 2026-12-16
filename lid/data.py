"""学習・評価用データセット（data/prepared/<name>/ の int16 連結配列を memmap で読む）。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .augment import Augmenter, AugConfig

SR = 16000


class Prepared:
    def __init__(self, root: str | Path, split: str):
        self.root = Path(root)
        self.split = split
        self.index: list[dict] = json.loads((self.root / f"{split}.json").read_text())
        self.data = np.memmap(self.root / f"{split}.bin", dtype=np.int16, mode="r")
        self.labels: list[str] = json.loads((self.root / "labels.json").read_text())

    def wave(self, i: int, start: int = 0, length: int | None = None) -> np.ndarray:
        e = self.index[i]
        length = e["length"] - start if length is None else length
        s = e["offset"] + start
        end = min(e["offset"] + e["length"], s + length)
        return self.data[s:end].astype(np.float32) / 32767.0


class TrainCrops(Dataset):
    """ランダムクロップ + 波形データ拡張。1 エポック = 各発話 × crops_per_utt。"""

    def __init__(self, prep: Prepared, crop_sec: float, aug: AugConfig, crops_per_utt: int = 2,
                 seed: int = 0, noise_dir: str | None = None, teacher_npz: str | None = None, fill: str = "pad",
                 speakers: list | None = None):
        self.prep = prep
        self.items = [i for i, e in enumerate(prep.index) if e["label"] >= 0]
        # 話者 ID（エントリの speaker、無ければ擬似話者）。話者単位の均等化と話者敵対的学習に使う
        self.speakers = speakers if speakers is not None else [e.get("speaker") for e in prep.index]
        names = sorted({str(self.speakers[i]) for i in self.items if self.speakers[i] is not None})
        self.spk_index = {s: k for k, s in enumerate(names)}
        # fill=concat: 発話がクロップより短いとき、同じクラスの別発話を短い無音を挟んで連結する（放送の連続発話に近い）
        self.fill = fill
        self.by_label: dict[int, list[int]] = {}
        for i in self.items:
            self.by_label.setdefault(prep.index[i]["label"], []).append(i)
        self.crop = int(crop_sec * SR)
        self.crops_per_utt = crops_per_utt
        self.seed = seed
        self.epoch = 0
        self.aug = Augmenter(aug, noise_dir=noise_dir, babble_source=self._babble)
        # 事前計算した教師（Whisper 等）の窓ごとの対数事後確率。クロップ中心を含む窓の平均を教師分布とする
        self.teacher = None
        if teacher_npz:
            z = np.load(teacher_npz)
            order = np.argsort(z["utt"], kind="stable")
            utt, start, length, logp = z["utt"][order], z["start"][order], z["length"][order], z["logp"][order]
            bounds = np.searchsorted(utt, np.arange(len(prep.index) + 1))
            self.teacher = (bounds, start, length, np.exp(logp).astype(np.float32))

    def sample_weights(self, mode: str) -> np.ndarray:
        """mode=lang_gender: (言語, 性別) ごとの合計重みを均等にし、さらにクラス間も均等にする。
        FLEURS は言語ごとに話者の性別比が大きく偏る（例: ja_jp train は女性 84%、dev/test は男性 89%）ため、
        性別が言語の手がかりにならないようにする。
        mode=speaker: クラス間・クラス内の言語間を均等にし、言語内では話者ごとの合計重みを均等にする（発話の多い話者に偏らない）。
        mode=speaker_sqrt: 言語内の話者の重みを発話数の平方根に比例させる（均等化と発話数の中間）。
        mode=lang: クラス間・言語間のみ均等（発話単位）。"""
        idx = [self.prep.index[i] for i in self.items]
        if mode == "none":
            w = np.ones(len(idx))
        elif mode in ("speaker", "speaker_sqrt", "lang"):
            spk = [str(self.speakers[i]) if self.speakers[i] is not None else f"utt{i}" for i in self.items]
            n_spk: dict[str, int] = {}
            for s in spk:
                n_spk[s] = n_spk.get(s, 0) + 1
            if mode == "speaker":
                w0 = np.array([1.0 / n_spk[s] for s in spk])
            elif mode == "speaker_sqrt":
                w0 = np.array([1.0 / np.sqrt(n_spk[s]) for s in spk])
            else:
                w0 = np.ones(len(idx))
            lang_tot: dict[str, float] = {}
            for e, x in zip(idx, w0):
                lang_tot[e["lang"]] = lang_tot.get(e["lang"], 0.0) + x
            langs_per_class: dict[int, set] = {}
            for e in idx:
                langs_per_class.setdefault(e["label"], set()).add(e["lang"])
            w = np.array([x / lang_tot[e["lang"]] / len(langs_per_class[e["label"]]) for e, x in zip(idx, w0)])
        else:
            groups: dict[tuple, int] = {}
            for e in idx:
                key = (e["lang"], e.get("gender"))
                groups[key] = groups.get(key, 0) + 1
            per_class: dict[int, set] = {}
            for e in idx:
                per_class.setdefault(e["label"], set()).add((e["lang"], e.get("gender")))
            w = np.array([1.0 / groups[(e["lang"], e.get("gender"))] / len(per_class[e["label"]]) for e in idx])
        return np.tile(w / w.sum(), self.crops_per_utt)

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return len(self.items) * self.crops_per_utt

    def _random_crop(self, i: int, rng: np.random.Generator, n: int, with_start: bool = False):
        e = self.prep.index[i]
        s = 0 if e["length"] <= n else int(rng.integers(0, e["length"] - n + 1))
        w = self.prep.wave(i, s, n) if e["length"] > n else self.prep.wave(i)
        return (w, s) if with_start else w

    def _teacher_target(self, i: int, center: int) -> np.ndarray:
        bounds, start, length, prob = self.teacher
        a, b = bounds[i], bounds[i + 1]
        if a == b:  # 教師の窓が無いエントリ（後から追加した学習データ）は正解ラベルを 0.9 とした分布で代用する
            p = np.full(prob.shape[1], 0.1 / (prob.shape[1] - 1), np.float32)
            p[self.prep.index[i]["label"]] = 0.9
            return np.log(p)
        st, ln = start[a:b], length[a:b]
        hit = (st <= center) & (center < st + ln)
        if not hit.any():
            hit = np.abs(st + ln / 2 - center) == np.abs(st + ln / 2 - center).min()
        p = prob[a:b][hit].mean(0)
        return np.log(np.clip(p / p.sum(), 1e-6, None)).astype(np.float32)

    def _babble(self, rng: np.random.Generator, n: int) -> np.ndarray:
        out = np.zeros(n, dtype=np.float32)
        for _ in range(int(rng.integers(3, 7))):
            w = self._random_crop(self.items[int(rng.integers(len(self.items)))], rng, n)
            w = w / (np.sqrt(np.mean(w**2)) + 1e-9)
            out[: len(w)] += w
        return out / (np.sqrt(np.mean(out**2)) + 1e-9)

    def __getitem__(self, k: int):
        # 重複抽出（復元抽出）でも同じクロップにならないよう、ワーカーの torch 乱数（シード固定）も混ぜる
        rng = np.random.default_rng((self.seed, self.epoch, k, int(torch.randint(0, 2**31 - 1, (1,)).item())))
        i = self.items[k % len(self.items)]
        a = self.aug.cfg
        stretch = max(a.speed_range[1] if a.p_speed > 0 else 1.0, a.tempo_range[1] if a.p_tempo > 0 else 1.0)
        n = int(self.crop * max(1.12, stretch + 0.03))  # 速度変化の余裕分を長めに切る
        x, s = self._random_crop(i, rng, n, with_start=True)
        tgt = self._teacher_target(i, s + min(n, len(x)) // 2) if self.teacher is not None else np.zeros(0, np.float32)
        if self.fill == "concat" and len(x) < n:
            same = self.by_label[self.prep.index[i]["label"]]
            parts, total = [x], len(x)
            while total < n:
                gap = np.zeros(int(rng.uniform(0.1, 0.6) * SR), np.float32)
                w = self._random_crop(same[int(rng.integers(len(same)))], rng, n - total)
                parts += [gap, w]
                total += len(gap) + len(w)
            x = np.concatenate(parts)[:n]
        x = self.aug(x, rng, self.crop)
        s = self.speakers[i]
        return torch.from_numpy(x), self.prep.index[i]["label"], torch.from_numpy(tgt), (self.spk_index[str(s)] if s is not None else -1)


def fixed_crops(prep: Prepared, crop_sec: float, n_crops: int = 3, include_unlabeled: bool = False, indices=None):
    """評価用の決定的クロップ（発話内で等間隔に n_crops 箇所）。戻り値: waves (K, N), labels, utt_ids
    indices: 対象エントリの番号（None なら全エントリ）"""
    n = int(crop_sec * SR)
    waves, labels, utts = [], [], []
    for i in (range(len(prep.index)) if indices is None else indices):
        e = prep.index[i]
        if e["label"] < 0 and not include_unlabeled:
            continue
        L = e["length"]
        if L <= n:
            starts = [0]
        else:
            starts = sorted({int(round(s)) for s in np.linspace(0, L - n, n_crops + 2)[1:-1]}) if n_crops > 1 else [(L - n) // 2]
        for s in starts:
            w = prep.wave(i, s, n)
            if len(w) < n:
                w = np.pad(w, (0, n - len(w)))
            waves.append(w)
            labels.append(e["label"])
            utts.append(i)
    return np.stack(waves), np.asarray(labels), np.asarray(utts)
