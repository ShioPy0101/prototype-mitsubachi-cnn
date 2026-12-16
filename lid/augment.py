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
    # 話者性の変換（話者汎化実験で追加。既定は無効）
    p_pitch: float = 0.0          # ピッチシフト（フォルマント保持）。±pitch_semitones 半音の一様分布
    pitch_semitones: float = 3.0
    p_formant: float = 0.0        # フォルマント変換（ピッチ保持）。スペクトル包絡を周波数方向に formant_range 倍
    formant_range: tuple[float, float] = (0.88, 1.12)
    p_tempo: float = 0.0          # 発話速度の変更（ピッチ・フォルマント保持, 位相ボコーダ）
    tempo_range: tuple[float, float] = (0.85, 1.15)
    p_eq: float = 0.0             # 周波数特性の変化（滑らかなランダム EQ: ±eq_db の山谷 4 個 + 傾き）
    eq_db: float = 9.0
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


_WIN_CACHE: dict = {}


def _win(n: int) -> np.ndarray:
    if n not in _WIN_CACHE:
        _WIN_CACHE[n] = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)).astype(np.float32)
    return _WIN_CACHE[n]


def stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """(T, F) の複素スペクトログラム（周期 Hann, 両端 n_fft/2 反射パディング）。"""
    xp = np.pad(x, (n_fft // 2, n_fft // 2 + hop), mode="reflect" if len(x) > n_fft else "constant")
    fr = np.lib.stride_tricks.sliding_window_view(xp, n_fft)[::hop] * _win(n_fft)
    return np.fft.rfft(fr, axis=1)


def istft(S: np.ndarray, n_fft: int, hop: int, length: int) -> np.ndarray:
    fr = np.fft.irfft(S, n_fft, axis=1).astype(np.float32) * _win(n_fft)
    T = fr.shape[0]
    R = n_fft // hop  # n_fft は hop の整数倍（重畳加算を R 本のずらした足し算で行う）
    n = (T + R - 1) * hop
    y = np.zeros(n, np.float32)
    wsum = np.zeros(n, np.float32)
    w2 = (_win(n_fft) ** 2).reshape(R, hop)
    for r in range(R):
        y[r * hop : r * hop + T * hop] += fr[:, r * hop : (r + 1) * hop].reshape(-1)
        wsum[r * hop : r * hop + T * hop] += np.tile(w2[r], T)
    y = y / np.maximum(wsum, 1e-3)
    y = y[n_fft // 2 : n_fft // 2 + length]
    return np.pad(y, (0, max(0, length - len(y)))).astype(np.float32)


def time_stretch(x: np.ndarray, rate: float, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """位相ボコーダによる伸縮（rate>1 で速く・短く）。ピッチとフォルマントは変えない。"""
    S = stft(x, n_fft, hop)
    S = np.vstack([S, np.zeros((1, S.shape[1]), S.dtype)])
    t = np.arange(0, S.shape[0] - 1, rate)
    t0 = np.floor(t).astype(int)
    frac = (t - t0)[:, None]
    mag = (1 - frac) * np.abs(S[t0]) + frac * np.abs(S[t0 + 1])
    omega = 2 * np.pi * hop * np.arange(S.shape[1]) / n_fft
    dphi = np.angle(S[t0 + 1]) - np.angle(S[t0]) - omega
    dphi = dphi - 2 * np.pi * np.round(dphi / (2 * np.pi))
    phase = np.angle(S[0]) + np.vstack([np.zeros((1, S.shape[1])), np.cumsum(omega + dphi, axis=0)[:-1]])
    y = istft(mag * np.exp(1j * phase), n_fft, hop, int(round(len(x) / rate)))
    return (y * (_rms(x) / (_rms(y) + 1e-9))).astype(np.float32)


def formant_shift(x: np.ndarray, alpha: float, n_fft: int = 1024, hop: int = 256, lifter: int = 30,
                  max_gain: float = 2.5) -> np.ndarray:
    """スペクトル包絡（ケプストラム平滑化）を周波数方向に alpha 倍に伸縮する（alpha>1 でフォルマントが上がる）。
    微細構造（ピッチ）と位相はそのまま。包絡の比を時間変化するフィルタとして掛ける。"""
    S = stft(x, n_fft, hop)
    logm = np.log(np.abs(S) + 1e-6)
    c = np.fft.irfft(logm, n_fft, axis=1)
    c[:, lifter:-lifter] = 0
    env = np.fft.rfft(c, axis=1).real
    F = env.shape[1]
    src = np.clip(np.arange(F) / alpha, 0, F - 1)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, F - 1)
    w = src - i0
    envw = env[:, i0] * (1 - w) + env[:, i1] * w
    gain = np.exp(np.clip(envw - env, -max_gain, max_gain))
    y = istft(S * gain, n_fft, hop, len(x))
    return (y * (_rms(x) / (_rms(y) + 1e-9))).astype(np.float32)


def pitch_shift(x: np.ndarray, semitones: float) -> np.ndarray:
    """フォルマントを保ったピッチシフト: 伸縮（1/r 倍速）→ 再標本化（ピッチ・フォルマント r 倍, 長さを戻す）→ フォルマントを 1/r 倍に戻す。"""
    r = 2.0 ** (semitones / 12.0)
    y = time_stretch(x, 1.0 / r)
    pos = np.arange(len(x)) * (len(y) / len(x))
    y = np.interp(pos, np.arange(len(y)), y).astype(np.float32)
    return formant_shift(y, 1.0 / r)


def random_eq(x: np.ndarray, rng: np.random.Generator, max_db: float) -> np.ndarray:
    """滑らかなランダム周波数特性（対数周波数上のガウス型の山谷 4 個 + 全体の傾き）を FFT 領域で掛ける。"""
    n = len(x)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / SR)
    lf = np.log2(np.maximum(f, 50.0))
    g_db = rng.uniform(-max_db / 2, max_db / 2) * (lf - lf.mean()) / (lf.max() - lf.min())
    for _ in range(4):
        c = rng.uniform(np.log2(100), np.log2(7000))
        g_db += rng.uniform(-max_db, max_db) * np.exp(-0.5 * ((lf - c) / rng.uniform(0.3, 1.2)) ** 2)
    y = np.fft.irfft(X * 10 ** (g_db / 20), n).astype(np.float32)
    return (y * (_rms(x) / (_rms(y) + 1e-9))).astype(np.float32)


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
        if c.enabled and rng.random() < c.p_tempo:
            x = time_stretch(x, rng.uniform(*c.tempo_range))
        if c.enabled and rng.random() < c.p_pitch:
            x = pitch_shift(x, rng.uniform(-c.pitch_semitones, c.pitch_semitones))
        if c.enabled and rng.random() < c.p_formant:
            x = formant_shift(x, rng.uniform(*c.formant_range))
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
        if rng.random() < c.p_eq:
            x = random_eq(x, rng, c.eq_db)
        if rng.random() < c.p_noise:
            x = self.add_noise(x, rng, rng.uniform(*c.snr_range))
        if rng.random() < c.p_gain:
            x = x * 10 ** (rng.uniform(*c.gain_db_range) / 20)
        if rng.random() < c.p_clip:
            peak = np.abs(x).max() + 1e-9
            thr = peak * rng.uniform(0.1, 0.5)
            x = np.clip(x, -thr, thr)
        return np.clip(x, -1.0, 1.0).astype(np.float32)
