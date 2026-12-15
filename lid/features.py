"""Log-Mel 特徴量。ブラウザ (web/src/dsp/features.ts) と同一の定義を保つこと。

定義 (feature_version 1):
  - 入力: 16 kHz モノラル float32, 振幅 [-1, 1]
  - フレーム: 長さ win_length=400, シフト hop_length=160, center なし
    フレーム数 = floor((N - 400) / 160) + 1
  - 窓: periodic Hann (w[n] = 0.5 - 0.5 cos(2πn/400))、512 点バッファ先頭に配置し残りは 0
  - パワースペクトル: |rfft_512|^2 (257 bins)
  - Mel: HTK 式 (2595 log10(1 + f/700))、fmin=20, fmax=8000、40 個の三角フィルタ (正規化なし)
  - 対数: ln(mel + 1e-6)
  - 正規化: (x - mean[m]) / std[m]。mean/std は学習データから計算し JSON で保存
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

FEATURE_VERSION = 1


@dataclass
class FeatureConfig:
    sample_rate: int = 16000
    n_fft: int = 512
    win_length: int = 400
    hop_length: int = 160
    n_mels: int = 40
    fmin: float = 20.0
    fmax: float = 8000.0
    log_eps: float = 1e-6
    feature_version: int = FEATURE_VERSION
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)

    def num_frames(self, num_samples: int) -> int:
        if num_samples < self.win_length:
            return 0
        return (num_samples - self.win_length) // self.hop_length + 1

    def samples_for_frames(self, frames: int) -> int:
        return (frames - 1) * self.hop_length + self.win_length

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> "FeatureConfig":
        return cls(**json.loads(Path(path).read_text()))


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def mel_filterbank(cfg: FeatureConfig) -> np.ndarray:
    """(n_mels, n_fft//2+1) の三角フィルタ。float64 で計算し float32 で返す。"""
    n_bins = cfg.n_fft // 2 + 1
    bin_hz = np.arange(n_bins, dtype=np.float64) * cfg.sample_rate / cfg.n_fft
    pts = mel_to_hz(np.linspace(hz_to_mel(cfg.fmin), hz_to_mel(cfg.fmax), cfg.n_mels + 2))
    fb = np.zeros((cfg.n_mels, n_bins), dtype=np.float64)
    for m in range(cfg.n_mels):
        lo, ce, hi = pts[m], pts[m + 1], pts[m + 2]
        up = (bin_hz - lo) / (ce - lo)
        down = (hi - bin_hz) / (hi - ce)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb.astype(np.float32)


def hann_periodic(n: int) -> np.ndarray:
    return (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)).astype(np.float32)


def logmel_np(wave: np.ndarray, cfg: FeatureConfig, normalize: bool = True) -> np.ndarray:
    """参照実装 (numpy)。戻り値 (n_mels, frames) float32。"""
    wave = np.asarray(wave, dtype=np.float32)
    t = cfg.num_frames(len(wave))
    if t <= 0:
        return np.zeros((cfg.n_mels, 0), dtype=np.float32)
    idx = np.arange(cfg.win_length)[None, :] + cfg.hop_length * np.arange(t)[:, None]
    frames = wave[idx] * hann_periodic(cfg.win_length)[None, :]
    spec = np.fft.rfft(frames, n=cfg.n_fft, axis=1)
    power = (spec.real**2 + spec.imag**2).astype(np.float32)
    mel = power @ mel_filterbank(cfg).T
    out = np.log(mel + cfg.log_eps).T.astype(np.float32)
    if normalize and cfg.mean:
        out = (out - np.asarray(cfg.mean, np.float32)[:, None]) / np.asarray(cfg.std, np.float32)[:, None]
    return out


class TorchLogMel:
    """学習用の GPU 実装。logmel_np と同一の計算 (許容誤差内) を行う。"""

    def __init__(self, cfg: FeatureConfig, device="cpu"):
        import torch

        self.cfg = cfg
        self.torch = torch
        self.window = torch.tensor(hann_periodic(cfg.win_length), device=device)
        self.fb = torch.tensor(mel_filterbank(cfg), device=device)  # (M, F)
        self.mean = torch.tensor(cfg.mean, device=device)[:, None] if cfg.mean else None
        self.std = torch.tensor(cfg.std, device=device)[:, None] if cfg.std else None

    def __call__(self, wave, normalize: bool = True):
        """wave: (B, N) -> (B, 1, n_mels, frames)"""
        torch = self.torch
        c = self.cfg
        frames = wave.unfold(-1, c.win_length, c.hop_length) * self.window  # (B, T, W)
        spec = torch.fft.rfft(frames, n=c.n_fft, dim=-1)
        power = spec.real.square() + spec.imag.square()
        mel = torch.matmul(power, self.fb.T)  # (B, T, M)
        out = torch.log(mel + c.log_eps).transpose(1, 2)
        if normalize and self.mean is not None:
            out = (out - self.mean) / self.std
        return out.unsqueeze(1)


def feature_config_from(cfg_features, data_root) -> "FeatureConfig":
    """学習設定の features から FeatureConfig を作る。
    - 文字列: data_root 内の JSON（mean/std 込み）
    - dict: {n_mels, fmin, fmax, ...}。正規化パラメータは学習データから計算し data_root/stats/ にキャッシュ"""
    import hashlib

    root = Path(data_root)
    if isinstance(cfg_features, str):
        return FeatureConfig.load(root / cfg_features)
    fc = FeatureConfig(**{k: v for k, v in (cfg_features or {}).items() if k not in ("mean", "std")})
    key = hashlib.sha1(json.dumps({k: v for k, v in asdict(fc).items() if k not in ("mean", "std")},
                                  sort_keys=True).encode()).hexdigest()[:10]
    cache = root / "stats" / f"features_{key}.json"
    if cache.exists():
        return FeatureConfig.load(cache)
    compute_stats(root, fc)
    cache.parent.mkdir(exist_ok=True)
    fc.save(cache)
    return fc


def compute_stats(data_root, fc: "FeatureConfig", n_utts: int = 2000, seed: int = 0) -> None:
    """学習データ（拡張なし）から Mel 帯域ごとの平均・標準偏差を計算して fc に設定する。"""
    root = Path(data_root)
    idx = json.loads((root / "train.json").read_text())
    data = np.memmap(root / "train.bin", dtype=np.int16, mode="r")
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(idx), size=min(n_utts, len(idx)), replace=False)
    s = np.zeros(fc.n_mels)
    s2 = np.zeros(fc.n_mels)
    n = 0
    for i in pick:
        e = idx[i]
        w = data[e["offset"] : e["offset"] + e["length"]].astype(np.float32) / 32767.0
        m = logmel_np(w, fc, normalize=False).astype(np.float64)
        s += m.sum(1)
        s2 += (m**2).sum(1)
        n += m.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean**2, 1e-8))
    fc.mean = [round(float(x), 6) for x in mean]
    fc.std = [round(float(x), 6) for x in std]
