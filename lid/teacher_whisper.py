"""Whisper（OpenAI, MIT License）を知識蒸留の教師として使うため、学習データの窓ごとの言語事後確率を事前計算する。

教師は学習時にローカル GPU/CPU で動かすだけで、ブラウザには配布しない。外部 API は使わない。
Whisper の言語トークン（99 言語）の確率を、対象 4 言語と unknown（それ以外の合計）の 5 クラスに集約する。

窓: 前処理済み（無音圧縮後）の発話波形上の win_sec 秒窓を hop_sec 刻み（末尾窓を必ず含む。短い発話は 1 窓）。
出力: data/prepared/<name>/teacher_<model>_<split>.npz  {utt, start, length, logp (N, 5)}

使い方:
    python -m lid.teacher_whisper --model openai/whisper-base --split train
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from .data import Prepared

WHISPER_CODES = {"ja_jp": "ja", "en_us": "en", "cmn_hans_cn": "zh", "ko_kr": "ko"}


class WhisperLID:
    def __init__(self, name: str, device: str = "cuda", pad_sec: float = 30.0):
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        from transformers.models.whisper.tokenization_whisper import LANGUAGES

        self.proc = WhisperProcessor.from_pretrained(name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = WhisperForConditionalGeneration.from_pretrained(name, dtype=dtype).to(device).eval()
        self.device, self.dtype = device, dtype
        tok = self.proc.tokenizer
        self.codes = list(LANGUAGES)
        self.lang_ids = torch.tensor([tok.convert_tokens_to_ids(f"<|{c}|>") for c in self.codes], device=device)
        self.sot = tok.convert_tokens_to_ids("<|startoftranscript|>")
        # pad_sec < 30: 30 秒パディングの代わりに pad_sec 秒へゼロ埋めし、エンコーダを短く実行する（高速化）
        self.truncate = pad_sec < 30.0
        self.pad_samples = int(pad_sec * 16000)

    def _encode_truncated(self, feats):
        """30 秒パディングせず、入力長ぶんだけエンコードする（位置埋め込みを先頭から切り出す）。"""
        enc = self.model.model.encoder
        x = torch.nn.functional.gelu(enc.conv1(feats))
        x = torch.nn.functional.gelu(enc.conv2(x)).permute(0, 2, 1)
        x = x + enc.embed_positions.weight[: x.shape[1]]
        for layer in enc.layers:
            y = layer(x, attention_mask=None)
            x = y[0] if isinstance(y, tuple) else y
        return enc.layer_norm(x)

    @torch.no_grad()
    def lang_probs(self, waves: list[np.ndarray]) -> np.ndarray:
        # 30 秒へゼロ埋めし、log-mel は GPU で計算する（CPU の特徴量抽出がボトルネックになるため）
        fe = self.proc.feature_extractor
        n = fe.n_samples if not self.truncate else max(self.pad_samples, max(len(w) for w in waves))
        n = n + (-n) % 320  # conv2 の stride 2 × hop 160
        batch = np.zeros((len(waves), n), np.float32)
        for k, w in enumerate(waves):
            batch[k, : min(len(w), n)] = w[:n]
        feats = fe._torch_extract_fbank_features(batch, device=self.device)
        feats = torch.as_tensor(feats, device=self.device).to(self.dtype)
        if self.truncate:
            enc = self._encode_truncated(feats)
        else:
            enc = self.model.model.encoder(feats).last_hidden_state
        dec = self.model(encoder_outputs=(enc,), decoder_input_ids=torch.full((len(waves), 1), self.sot, device=self.device))
        return torch.softmax(dec.logits[:, -1].float()[:, self.lang_ids], -1).cpu().numpy()

    def five_class(self, probs: np.ndarray, labels: list[str]) -> np.ndarray:
        cols = []
        for lab in labels:
            if lab == "unknown":
                continue
            cols.append(probs[:, self.codes.index(WHISPER_CODES[lab])])
        p = np.stack(cols, 1)
        unk = np.clip(1.0 - p.sum(1, keepdims=True), 1e-6, None)
        p = np.concatenate([p, unk], 1)
        return np.log(np.clip(p / p.sum(1, keepdims=True), 1e-6, None)).astype(np.float32)


def window_plan(prep: Prepared, win: int, hop: int):
    plan = []
    for i, e in enumerate(prep.index):
        L = e["length"]
        if L <= win:
            plan.append((i, 0, L))
            continue
        starts = list(range(0, L - win + 1, hop))
        if starts[-1] != L - win:
            starts.append(L - win)
        plan.extend((i, s, win) for s in starts)
    return plan


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="openai/whisper-base")
    ap.add_argument("--data", default="data/prepared/full")
    ap.add_argument("--split", default="train")
    ap.add_argument("--win-sec", type=float, default=3.0)
    ap.add_argument("--hop-sec", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--pad-sec", type=float, default=30.0, help="Whisper 入力のゼロ埋め長（30=標準）")
    args = ap.parse_args(argv)
    prep = Prepared(args.data, args.split)
    lid = WhisperLID(args.model, "cuda" if torch.cuda.is_available() else "cpu", pad_sec=args.pad_sec)
    plan = window_plan(prep, int(args.win_sec * 16000), int(args.hop_sec * 16000))
    out = np.zeros((len(plan), len(prep.labels)), np.float32)
    t0 = time.time()
    for b in range(0, len(plan), args.batch):
        chunk = plan[b : b + args.batch]
        waves = [prep.wave(i, s, n) for i, s, n in chunk]
        out[b : b + len(chunk)] = lid.five_class(lid.lang_probs(waves), prep.labels)
        if (b // args.batch) % 100 == 0:
            print(f"{b}/{len(plan)} {time.time() - t0:.0f}s", flush=True)
    arr = np.asarray(plan, dtype=np.int64)
    path = Path(args.data) / f"teacher_{args.model.split('/')[-1]}_{args.split}.npz"
    np.savez_compressed(path, utt=arr[:, 0], start=arr[:, 1], length=arr[:, 2], logp=out,
                        win_sec=args.win_sec, hop_sec=args.hop_sec, model=args.model)
    # 教師自身の精度（窓単位、ラベル付きのみ）
    y = np.array([prep.index[i]["label"] for i, _, _ in plan])
    k = y >= 0
    print(f"saved {path}: {len(plan)} windows, teacher acc={float((out[k].argmax(1) == y[k]).mean()):.4f}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
