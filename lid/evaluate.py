"""モデル評価。

  - Accuracy / Macro F1 / 言語別 P・R・F1 / 混同行列（クロップ単位と発話単位）
  - 入力音声長（1/2/3 秒）による精度差
  - クリーン音声と合成ノイズ混入音声（SNR 10/5/0 dB、残響あり）の精度差
  - 学習に使っていない対象外言語（unknown_heldout）の誤分類率
  - 最大事後確率による低信頼度棄却の棄却率と、受理されたものの精度

既定は --split dev。--split test はモデル・パラメータを確定した後の最終報告にのみ使うこと。

使い方:
    python -m lid.evaluate --run runs/tiny_2s --split dev
    python -m lid.evaluate --run runs/tiny_2s --split test --onnx artifacts/tiny_2s/model.int8.onnx
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import fftconvolve

from .augment import synthetic_rir, transit_noise
from .data import Prepared, fixed_crops
from .features import FeatureConfig, TorchLogMel
from .metrics import classification_report, softmax
from .models import build_model

THRESHOLDS = [0.0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


class Backend:
    def __init__(self, run: Path, onnx_path: str | None, device: str):
        self.fcfg = FeatureConfig.load(run / "features.json")
        self.labels = json.loads((run / "labels.json").read_text())
        self.device = torch.device(device)
        self.featurizer = TorchLogMel(self.fcfg, self.device)
        self.onnx = None
        if onnx_path:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = 4
            self.onnx = ort.InferenceSession(onnx_path, so, providers=["CPUExecutionProvider"])
            self.name = Path(onnx_path).name
        else:
            ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
            self.model = build_model(ck["cfg"], len(self.labels), self.fcfg.n_mels)
            self.model.load_state_dict(ck["model"])
            self.model.to(self.device).eval()
            self.name = "best.pt"

    @torch.no_grad()
    def logits(self, waves: np.ndarray, batch: int = 256) -> np.ndarray:
        out = []
        for i in range(0, len(waves), batch):
            x = torch.from_numpy(np.ascontiguousarray(waves[i : i + batch])).to(self.device)
            f = self.featurizer(x)
            if self.onnx is not None:
                f = f.cpu().numpy()
                out.append(self.onnx.run(None, {self.onnx.get_inputs()[0].name: f})[0])
            else:
                out.append(self.model(f).float().cpu().numpy())
        return np.concatenate(out)


_EVAL_BANK: dict = {}


def _eval_bank(n: int):
    """評価用の環境音・RIR バンク（固定シード 7919。学習時の乱数系列とは独立）。"""
    if n not in _EVAL_BANK:
        rng = np.random.default_rng(7919)
        noises = [transit_noise(n, rng) for _ in range(64)]
        rirs = [synthetic_rir(rng, rng.uniform(0.3, 1.0)) for _ in range(32)]
        _EVAL_BANK[n] = (noises, rirs)
    return _EVAL_BANK[n]


def add_eval_noise(waves: np.ndarray, snr_db: float, seed: int) -> np.ndarray:
    """評価用ノイズ（固定シード）。半数に残響も付加する。"""
    noises, rirs = _eval_bank(waves.shape[1])
    out = np.empty_like(waves)
    for k, w in enumerate(waves):
        rng = np.random.default_rng((seed, 7919, k))
        x = w
        if rng.random() < 0.5:
            x = fftconvolve(x, rirs[int(rng.integers(len(rirs)))])[: len(w)].astype(np.float32)
        noise = noises[int(rng.integers(len(noises)))]
        rms = np.sqrt(np.mean(x.astype(np.float64) ** 2) + 1e-12)
        out[k] = np.clip(x + noise * (rms / 10 ** (snr_db / 20)), -1, 1)
    return out


def utterance_level(logits: np.ndarray, labels: np.ndarray, utts: np.ndarray):
    uniq = np.unique(utts)
    ul = np.stack([logits[utts == u].mean(0) for u in uniq])
    uy = np.asarray([labels[utts == u][0] for u in uniq])
    return ul, uy


def rejection_table(probs: np.ndarray, y: np.ndarray) -> list[dict]:
    rows = []
    conf = probs.max(1)
    pred = probs.argmax(1)
    for t in THRESHOLDS:
        acc_mask = conf >= t
        rows.append({"threshold": t, "reject_rate": round(float(1 - acc_mask.mean()), 4),
                     "accepted_accuracy": round(float((pred[acc_mask] == y[acc_mask]).mean()) if acc_mask.any() else 0.0, 4)})
    return rows


def heldout_table(probs: np.ndarray, unknown_idx: int | None) -> list[dict]:
    """未知言語の音声が「対象言語」として受理された割合（= 誤分類率）。"""
    rows = []
    conf = probs.max(1)
    pred = probs.argmax(1)
    is_target = pred != unknown_idx if unknown_idx is not None else np.ones(len(pred), bool)
    for t in THRESHOLDS:
        rows.append({"threshold": t, "misclassified_as_target": round(float((is_target & (conf >= t)).mean()), 4)})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--onnx", default=None)
    ap.add_argument("--lengths", default="1,2,3")
    ap.add_argument("--snrs", default="10,5,0")
    ap.add_argument("--data", default=None, help="省略時は学習設定の data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)
    run = Path(args.run)
    import yaml

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    be = Backend(run, args.onnx, "cpu" if args.onnx else args.device)
    prep = Prepared(args.data or cfg["data"], args.split)
    labels = be.labels
    unk = labels.index("unknown") if "unknown" in labels else None
    train_len = float(cfg["crop_sec"])
    res = {"run": run.name, "backend": be.name, "split": args.split, "train_crop_sec": train_len, "lengths": {}}
    t0 = time.time()
    lengths = sorted({float(x) for x in args.lengths.split(",")} | {train_len})  # 学習時の窓長は必ず評価する
    for L in lengths:
        waves, y, utts = fixed_crops(prep, L, n_crops=3, include_unlabeled=True)
        known = y >= 0
        lg = be.logits(waves)
        probs = softmax(lg)
        ul, uy = utterance_level(lg[known], y[known], utts[known])
        entry = {
            "crop": classification_report(y[known], lg[known].argmax(1), labels),
            "utterance": classification_report(uy, ul.argmax(1), labels),
            "rejection": rejection_table(probs[known], y[known]),
            "heldout": heldout_table(probs[~known], unk) if (~known).any() else None,
            "heldout_n": int((~known).sum()),
            "noisy": {},
        }
        if L == train_len:
            for snr in [float(s) for s in args.snrs.split(",") if s]:
                nw = add_eval_noise(waves[known], snr, seed=int(snr * 10) + 1)
                nl = be.logits(nw)
                r = classification_report(y[known], nl.argmax(1), labels)
                entry["noisy"][f"snr{int(snr)}"] = {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"],
                                                    "rejection": rejection_table(softmax(nl), y[known])}
        # 言語×性別ごとの正解率（FLEURS の性別偏りの影響を可視化）
        pred = lg.argmax(1)
        by_lg: dict[str, dict] = {}
        for k in np.flatnonzero(known):
            e = prep.index[utts[k]]
            d = by_lg.setdefault(f"{e['lang']}/{e.get('gender')}", {"n": 0, "ok": 0})
            d["n"] += 1
            d["ok"] += int(pred[k] == y[k])
        entry["by_lang_gender"] = {k: {"n": v["n"], "accuracy": round(v["ok"] / v["n"], 4)} for k, v in sorted(by_lg.items())}
        res["lengths"][f"{L:g}s"] = entry
        print(f"{run.name} [{be.name}] {args.split} L={L:g}s acc={entry['crop']['accuracy']} "
              f"F1={entry['crop']['macro_f1']} utt_acc={entry['utterance']['accuracy']} "
              + " ".join(f"{k}:F1={v['macro_f1']}" for k, v in entry["noisy"].items()))
    res["eval_sec"] = round(time.time() - t0, 1)
    out = Path(args.out) if args.out else run / f"eval_{args.split}_{be.name.replace('.', '_')}.json"
    out.write_text(json.dumps(res, indent=1))
    print("saved", out)


if __name__ == "__main__":
    main()
