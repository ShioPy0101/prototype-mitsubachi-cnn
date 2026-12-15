"""鉄道・公共交通機関の放送素材を想定した波形データ拡張 (numpy, DataLoader ワーカー内で実行)。

実音声・既存サービス内の音声は使わない。環境音は以下から生成する:
  - 手続き的に合成したノイズ（有色雑音、走行音風の低域ランブル、レール継ぎ目の周期的インパルス、
    チャイム風の正弦波、空調風の帯域雑音）
  - 学習データ内の他発話を重ねたバブル雑音（学習分割のみ）
  - --noise-dir で明示的に指定した、利用許諾済みの wav（任意）

SpecAugment は学習ループ内 (GPU, lid/train.py) で特徴量に適用する。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16000


@dataclass
class AugConfig:
    enabled: bool = True
    p_speed: float = 0.5
    speed_range: tuple[float, float] = (0.9, 1.1)
    p_reverb: float = 0.4
    rt60_range: tuple[float, float] = (0.2, 1.2)
    p_filter: float = 0.4
    p_noise: float = 0.7
    snr_range: tuple[float, float] = (0.0, 25.0)
    p_babble: float = 0.15  # ノイズ源のうちバブル雑音を選ぶ確率
    p_gain: float = 0.8
    gain_db_range: tuple[float, float] = (-25.0, 6.0)
    p_clip: float = 0.15
    # 周波数軸の伸縮（VTLP 相当。話者の声道長の違いを模擬。train.py で特徴量に適用）
    p_freq_warp: float = 0.0
    warp_range: tuple[float, float] = (0.88, 1.12)
    # SpecAugment（train.py で使用）
    spec_time_masks: int = 2
    spec_time_width: int = 20
    spec_freq_masks: int = 2
    spec_freq_width: int = 6

    @classmethod
    def from_dict(cls, d: dict | None) -> "AugConfig":
        d = dict(d or {})
        for k, v in list(d.items()):
            if isinstance(v, list):
                d[k] = tuple(v)
        return cls(**d)


def _rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12))


def colored_noise(n: int, rng: np.random.Generator, exponent: float) -> np.ndarray:
    """1/f^exponent 雑音 (0=白, 1=ピンク, 2=ブラウン)。"""
    spec = rng.standard_normal(n // 2 + 1) + 1j * rng.standard_normal(n // 2 + 1)
    f = np.arange(n // 2 + 1, dtype=np.float64)
    f[0] = 1.0
    spec /= f ** (exponent / 2)
    x = np.fft.irfft(spec, n=n)
    return (x / (_rms(x) + 1e-12)).astype(np.float32)


def transit_noise(n: int, rng: np.random.Generator) -> np.ndarray:
    """走行音・駅構内を模した合成環境音（RMS=1 に正規化）。"""
    t = np.arange(n) / SR
    kind = rng.integers(0, 5)
    if kind == 0:  # 有色雑音
        x = colored_noise(n, rng, rng.uniform(0.0, 2.0))
    elif kind == 1:  # 走行ランブル: 低域ブラウン雑音 + 緩い振幅変調
        x = colored_noise(n, rng, 2.0)
        sos = butter(4, rng.uniform(150, 600), "lowpass", fs=SR, output="sos")
        x = sosfilt(sos, x) * (1 + 0.5 * np.sin(2 * np.pi * rng.uniform(0.1, 1.0) * t + rng.uniform(0, 6.3)))
        x += 0.2 * colored_noise(n, rng, 1.0)
    elif kind == 2:  # レール継ぎ目: 周期的な二連インパルスを帯域通過
        x = 0.3 * colored_noise(n, rng, 1.5)
        period = rng.uniform(0.4, 1.5)
        gap = rng.uniform(0.08, 0.2)
        imp = np.zeros(n)
        for s in np.arange(rng.uniform(0, period), t[-1] if n else 0, period):
            for o in (0.0, gap):
                i = int((s + o) * SR)
                if i < n:
                    imp[i] += rng.uniform(5, 15)
        sos = butter(2, [rng.uniform(80, 200), rng.uniform(1500, 4000)], "bandpass", fs=SR, output="sos")
        x = x + sosfilt(sos, fftconvolve(imp, np.exp(-np.arange(int(0.03 * SR)) / (0.006 * SR)))[:n])
    elif kind == 3:  # チャイム・発車メロディ風の正弦波列 + 雑音
        x = 0.3 * colored_noise(n, rng, 1.0)
        note_len = rng.uniform(0.2, 0.6)
        for s in np.arange(0, t[-1] if n else 0, note_len):
            i0, i1 = int(s * SR), min(n, int((s + note_len) * SR))
            f0 = 440 * 2 ** (rng.integers(-12, 13) / 12)
            tt = np.arange(i1 - i0) / SR
            x[i0:i1] += (np.sin(2 * np.pi * f0 * tt) + 0.3 * np.sin(4 * np.pi * f0 * tt)) * np.exp(-tt * 4)
    else:  # 空調・換気: 帯域制限雑音
        x = colored_noise(n, rng, 0.5)
        lo = rng.uniform(100, 800)
        sos = butter(2, [lo, lo * rng.uniform(2, 6)], "bandpass", fs=SR, output="sos")
        x = sosfilt(sos, x)
    x = np.asarray(x, dtype=np.float32)
    return x / (_rms(x) + 1e-12)


def synthetic_rir(rng: np.random.Generator, rt60: float) -> np.ndarray:
    n = int(SR * min(rt60 * 1.2, 1.5))
    t = np.arange(n) / SR
    rir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)  # -60 dB at rt60
    rir[: int(0.002 * SR)] *= 0.1
    rir[0] = rng.uniform(1.0, 3.0)  # 直接音
    return (rir / np.sqrt(np.sum(rir**2))).astype(np.float32)


def change_speed(x: np.ndarray, factor: float) -> np.ndarray:
    """再生速度変化（ピッチも変化する。線形補間による再標本化）。"""
    n_out = int(len(x) / factor)
    pos = np.arange(n_out) * factor
    return np.interp(pos, np.arange(len(x)), x).astype(np.float32)


class Augmenter:
    """bank=True の場合、環境音・RIR・フィルタ係数をワーカーごとに事前生成して再利用する（学習の高速化）。"""

    BANK_NOISE, BANK_NOISE_SEC, BANK_RIR, BANK_FILTER = 192, 8.0, 96, 64

    def __init__(self, cfg: AugConfig, noise_dir: str | None = None, babble_source=None, bank: bool = True):
        self.cfg = cfg
        self.babble_source = babble_source  # callable(rng, n) -> np.ndarray（学習データのみ）
        self.noise_files = sorted(Path(noise_dir).glob("**/*.wav")) if noise_dir else []
        self.bank = bank
        self._banks = None

    def _get_banks(self, rng: np.random.Generator):
        if self._banks is None:
            brng = np.random.default_rng(int(rng.integers(1 << 31)))
            n = int(self.BANK_NOISE_SEC * SR)
            noise = [transit_noise(n, brng) for _ in range(self.BANK_NOISE)]
            rirs = [synthetic_rir(brng, brng.uniform(*self.cfg.rt60_range)) for _ in range(self.BANK_RIR)]
            filters = []
            for _ in range(self.BANK_FILTER):
                k = brng.integers(0, 3)
                if k == 0:
                    filters.append(butter(4, brng.uniform(2500, 7000), "lowpass", fs=SR, output="sos"))
                elif k == 1:
                    filters.append(butter(4, brng.uniform(100, 500), "highpass", fs=SR, output="sos"))
                else:
                    filters.append(butter(4, [brng.uniform(200, 400), brng.uniform(3000, 4500)], "bandpass", fs=SR, output="sos"))
            self._banks = (noise, rirs, filters)
        return self._banks

    def _bank_noise(self, rng: np.random.Generator, n: int) -> np.ndarray:
        noise = self._get_banks(rng)[0][int(rng.integers(self.BANK_NOISE))]
        if n > len(noise):
            noise = np.tile(noise, n // len(noise) + 1)
        s = int(rng.integers(0, len(noise) - n + 1))
        x = noise[s : s + n] * (1.0 if rng.random() < 0.5 else -1.0)
        return x / (_rms(x) + 1e-12)

    def add_noise(self, x: np.ndarray, rng: np.random.Generator, snr_db: float) -> np.ndarray:
        n = len(x)
        r = rng.random()
        if self.babble_source is not None and r < self.cfg.p_babble:
            noise = self.babble_source(rng, n)
        elif self.noise_files and r < 0.5:
            from .audio import load_audio

            nz = load_audio(self.noise_files[rng.integers(len(self.noise_files))])
            if len(nz) < n:
                nz = np.tile(nz, n // max(1, len(nz)) + 1)
            s = rng.integers(0, len(nz) - n + 1)
            noise = nz[s : s + n] / (_rms(nz[s : s + n]) + 1e-12)
        elif self.bank:
            noise = self._bank_noise(rng, n)
        else:
            noise = transit_noise(n, rng)
        return (x + noise * (_rms(x) / 10 ** (snr_db / 20))).astype(np.float32)

    def __call__(self, x: np.ndarray, rng: np.random.Generator, out_len: int) -> np.ndarray:
        """x は out_len より長め（速度変化の余裕分）に切り出した波形。"""
        c = self.cfg
        if c.enabled and rng.random() < c.p_speed:
            x = change_speed(x, rng.uniform(*c.speed_range))
        if len(x) < out_len:
            x = np.pad(x, (0, out_len - len(x)))
        s = rng.integers(0, len(x) - out_len + 1)
        x = x[s : s + out_len].astype(np.float32)
        if not c.enabled:
            return x
        if rng.random() < c.p_reverb:
            if self.bank:
                rirs = self._get_banks(rng)[1]
                rir = rirs[int(rng.integers(len(rirs)))]
            else:
                rir = synthetic_rir(rng, rng.uniform(*c.rt60_range))
            x = fftconvolve(x, rir)[:out_len].astype(np.float32)
        use_filter = rng.random() < c.p_filter
        if use_filter and self.bank:
            fl = self._get_banks(rng)[2]
            x = sosfilt(fl[int(rng.integers(len(fl)))], x).astype(np.float32)
        elif use_filter:
            k = rng.integers(0, 3)
            if k == 0:
                sos = butter(4, rng.uniform(2500, 7000), "lowpass", fs=SR, output="sos")
            elif k == 1:
                sos = butter(4, rng.uniform(100, 500), "highpass", fs=SR, output="sos")
            else:  # 構内放送スピーカー風の帯域制限
                sos = butter(4, [rng.uniform(200, 400), rng.uniform(3000, 4500)], "bandpass", fs=SR, output="sos")
            x = sosfilt(sos, x).astype(np.float32)
        if rng.random() < c.p_noise:
            x = self.add_noise(x, rng, rng.uniform(*c.snr_range))
        if rng.random() < c.p_gain:
            x = x * 10 ** (rng.uniform(*c.gain_db_range) / 20)
        if rng.random() < c.p_clip:
            peak = np.abs(x).max() + 1e-9
            thr = peak * rng.uniform(0.1, 0.5)
            x = np.clip(x, -thr, thr)
        return np.clip(x, -1.0, 1.0).astype(np.float32)
