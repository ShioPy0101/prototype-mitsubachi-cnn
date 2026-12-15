"""音声読み込み・16 kHz モノラル化・無音区間の圧縮。

無音判定はブラウザ側 (web/src/dsp/vad.ts) と同一の定義:
  - 25 ms 窓 / 10 ms シフトのフレーム RMS (dBFS)
  - 閾値 = max(ピーク - rel_db, abs_db)
  - 発話フレームを前後 pad_ms だけ膨張させたものを「発話」とする
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

SR = 16000


def load_audio(path, sr: int = SR) -> np.ndarray:
    wave, file_sr = sf.read(str(path), dtype="float32", always_2d=True)
    wave = wave.mean(axis=1)  # モノラル化
    if file_sr != sr:
        g = gcd(int(file_sr), sr)
        wave = resample_poly(wave, sr // g, int(file_sr) // g).astype(np.float32)
    return np.ascontiguousarray(wave, dtype=np.float32)


@dataclass
class VadConfig:
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    rel_db: float = 35.0
    abs_db: float = -55.0
    pad_ms: float = 50.0


def frame_db(wave: np.ndarray, sr: int = SR, cfg: VadConfig = VadConfig()) -> np.ndarray:
    win = int(sr * cfg.frame_ms / 1000)
    hop = int(sr * cfg.hop_ms / 1000)
    if len(wave) < win:
        return np.full(1, -120.0, dtype=np.float32)
    n = (len(wave) - win) // hop + 1
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    rms = np.sqrt(np.mean(wave[idx].astype(np.float64) ** 2, axis=1) + 1e-12)
    return (20 * np.log10(rms)).astype(np.float32)


def speech_mask(wave: np.ndarray, sr: int = SR, cfg: VadConfig = VadConfig()) -> np.ndarray:
    """サンプル単位の発話マスク (bool)。"""
    db = frame_db(wave, sr, cfg)
    thr = max(float(db.max()) - cfg.rel_db, cfg.abs_db)
    hop = int(sr * cfg.hop_ms / 1000)
    win = int(sr * cfg.frame_ms / 1000)
    pad = int(sr * cfg.pad_ms / 1000)
    on = np.flatnonzero(db > thr) * hop
    diff = np.zeros(len(wave) + 1, dtype=np.int32)
    np.add.at(diff, np.clip(on - pad, 0, len(wave)), 1)
    np.add.at(diff, np.clip(on + win + pad, 0, len(wave)), -1)
    return np.cumsum(diff[:-1]) > 0


def compress_silence(wave: np.ndarray, sr: int = SR, cfg: VadConfig = VadConfig()) -> np.ndarray:
    """発話外のサンプルを除去する（無音は前後 pad_ms ずつ = 最大 2*pad_ms に圧縮される）。"""
    mask = speech_mask(wave, sr, cfg)
    if not mask.any():
        return wave[:0]
    return wave[mask]
