"""話者単位の評価（話者汎化実験の評価指標）。

指標（窓長 3 秒・8 秒）:
  - 窓単位の Accuracy / Macro F1（5 クラス）
  - 話者別正解率（対象言語の話者のみ。話者の全窓の正解率）、話者平均、下位 10% の話者の平均正解率、最悪話者
  - 言語別・男女別・データ源別（窓単位の正解率と話者平均）
  - ノイズ環境下（SNR 10/5/0 dB, 半数に残響。lid.evaluate と同じ固定シード）の Macro F1 と話者平均・下位 10%
  - 学習に使っていない未知言語を対象言語と誤る率
話者 ID: エントリの speaker。無い場合（FLEURS）は pseudo_speakers.json の擬似話者（WavLM 埋め込みのクラスタ）。

使い方:
    python -m lid.eval_speaker --run runs/s_base --data data/prepared/spk --split dev
    python -m lid.eval_speaker --run runs/f_ds1d_s_mel24_8s --data data/prepared/spk --split dev --lidw web/public/models/.../model.lidw
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .data import Prepared

SR = 16000
from .evaluate import Backend, add_eval_noise
from .metrics import classification_report, softmax


def speaker_ids(prep: Prepared, data_root: str | Path, split: str) -> list[str | None]:
    ids = [e.get("speaker") for e in prep.index]
    ps = Path(data_root) / "pseudo_speakers.json"
    if any(s is None for s in ids) and ps.exists():
        lab = json.loads(ps.read_text())["labels"].get(split)
        if lab:
            ids = [s if s is not None else lab[i] for i, s in enumerate(ids)]
    return ids


def dense_crops(prep: Prepared, sec: float, hop_frac: float = 0.25, max_per_entry: int = 16, include_unlabeled: bool = True):
    """話者別の正解率を細かく見るための密な窓（ホップ = 窓長 × hop_frac）。短いエントリは 1 窓（無音埋め）。"""
    n = int(sec * SR)
    hop = max(1, int(n * hop_frac))
    waves, labels, utts = [], [], []
    for i, e in enumerate(prep.index):
        if e["label"] < 0 and not include_unlabeled:
            continue
        L = e["length"]
        starts = list(range(0, max(1, L - n + 1), hop)) if L > n else [0]
        if len(starts) > max_per_entry:
            starts = [starts[int(round(k))] for k in np.linspace(0, len(starts) - 1, max_per_entry)]
        for s0 in starts:
            w = prep.wave(i, s0, n)
            waves.append(np.pad(w, (0, n - len(w))) if len(w) < n else w)
            labels.append(e["label"])
            utts.append(i)
    return np.stack(waves), np.asarray(labels), np.asarray(utts)


MIN_WINDOWS = 3  # 話者別正解率の集計に含める最小窓数（窓が 1〜2 個だと正解率が 0/1 に張り付くため）


def speaker_table(correct: np.ndarray, spk: np.ndarray, meta: dict) -> dict:
    """correct: 窓ごとの正誤, spk: 窓ごとの話者 ID。meta: speaker -> {lang, gender, source}
    窓数が MIN_WINDOWS 未満の話者は集計から除き、その人数を n_excluded に記録する。"""
    accs, excluded = {}, 0
    for s in np.unique(spk):
        m = spk == s
        if m.sum() < MIN_WINDOWS:
            excluded += 1
            continue
        accs[s] = (float(correct[m].mean()), int(m.sum()))
    vals = np.array([a for a, _ in accs.values()])
    order = np.sort(vals)
    k = max(1, int(np.ceil(0.1 * len(order))))
    groups: dict[str, list] = {}
    for s, (a, _) in accs.items():
        mt = meta[s]
        for key in (f"lang:{mt['lang']}", f"gender:{mt['gender']}", f"lang_gender:{mt['lang']}/{mt['gender']}", f"source:{mt['source']}"):
            groups.setdefault(key, []).append(a)
    return {
        "n_speakers": len(vals),
        "n_excluded_few_windows": excluded,
        "mean": round(float(vals.mean()), 4),
        "median": round(float(np.median(vals)), 4),
        "bottom10_mean": round(float(order[:k].mean()), 4),
        "worst": round(float(order[0]), 4),
        "frac_below_50": round(float((vals < 0.5).mean()), 4),
        "groups": {g: {"n_speakers": len(v), "mean": round(float(np.mean(v)), 4),
                       "bottom10_mean": round(float(np.sort(v)[: max(1, int(np.ceil(0.1 * len(v))))].mean()), 4)}
                   for g, v in sorted(groups.items())},
        "per_speaker": {s: {"acc": round(a, 4), "n": n, **meta[s]} for s, (a, n) in sorted(accs.items(), key=lambda x: x[1][0])},
    }


def window_groups(y: np.ndarray, correct: np.ndarray, meta_rows: list[dict]) -> dict:
    out: dict[str, list] = {}
    for k, mt in enumerate(meta_rows):
        for key in (f"lang_gender:{mt['lang']}/{mt['gender']}", f"source:{mt['source']}"):
            out.setdefault(key, []).append(correct[k])
    return {g: {"n": len(v), "accuracy": round(float(np.mean(v)), 4)} for g, v in sorted(out.items())}


def evaluate_split(predict, prep: Prepared, data_root, split: str, labels: list[str], lengths=(3.0, 8.0),
                   snrs=(10.0, 5.0, 0.0), noisy_lengths=(8.0,), keep_logits: bool = False) -> dict:
    """predict(waves) -> logits。"""
    spk_ids = speaker_ids(prep, data_root, split)
    unk = labels.index("unknown") if "unknown" in labels else None
    res = {}
    for L in lengths:
        waves, y, utts = dense_crops(prep, L)
        known = y >= 0
        lg = predict(waves)
        pred = lg.argmax(1)
        correct = pred == y
        rows = [{"lang": prep.index[u]["lang"], "gender": prep.index[u].get("gender"), "source": prep.index[u].get("source", "fleurs")}
                for u in utts]
        tgt = known & (y != unk) if unk is not None else known
        spk = np.array([str(spk_ids[u]) for u in utts])
        meta = {spk[k]: rows[k] for k in np.flatnonzero(tgt)}
        e = {
            "crop": classification_report(y[known], pred[known], labels),
            "speakers": speaker_table(correct[tgt], spk[tgt], meta),
            "windows_by_group": window_groups(y[known], correct[known], [rows[k] for k in np.flatnonzero(known)]),
            "heldout_misclassified_as_target": round(float((pred[~known] != unk).mean()), 4) if (~known).any() and unk is not None else None,
            "noisy": {},
        }
        if L in noisy_lengths:
            for snr in snrs:
                nl = predict(add_eval_noise(waves[known], snr, seed=int(snr * 10) + 1))
                npred = nl.argmax(1)
                r = classification_report(y[known], npred, labels)
                kk = np.flatnonzero(known)
                tsel = tgt[kk]
                st = speaker_table((npred == y[known])[tsel], spk[kk][tsel], meta)
                e["noisy"][f"snr{int(snr)}"] = {"macro_f1": r["macro_f1"], "accuracy": r["accuracy"],
                                                "speaker_mean": st["mean"], "speaker_bottom10": st["bottom10_mean"]}
        if keep_logits:
            e["_logits"], e["_y"], e["_utts"] = lg, y, utts
        res[f"{L:g}s"] = e
    return res


def headline(res: dict) -> dict:
    """選定に使う要約値。"""
    h = {}
    for L, e in res.items():
        h[f"f1_{L}"] = e["crop"]["macro_f1"]
        h[f"spk_mean_{L}"] = e["speakers"]["mean"]
        h[f"spk_bottom10_{L}"] = e["speakers"]["bottom10_mean"]
        for k, v in e["noisy"].items():
            h[f"f1_{L}_{k}"] = v["macro_f1"]
            h[f"spk_bottom10_{L}_{k}"] = v["speaker_bottom10"]
        if e["heldout_misclassified_as_target"] is not None:
            h[f"heldout_fa_{L}"] = e["heldout_misclassified_as_target"]
    return h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="data/prepared/spk")
    ap.add_argument("--split", default="dev", choices=["train", "dev", "test"])
    ap.add_argument("--lidw", default=None, help="lidw（int8 等）で評価する場合のパス")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--final", action="store_true", help="test の評価を許可する（構成確定後のみ）")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("新 test は最終構成の確定後にのみ評価する（--final を付ける）")
    run = Path(args.run)
    path = Path(args.out) if args.out else run / f"spk_{Path(args.data).name}_{args.split}_{(Path(args.lidw).name if args.lidw else 'best.pt').replace('.', '_')}.json"
    if path.exists() and not args.force:
        print("[skip]", path)
        return
    be = Backend(run, None, args.device)
    name = "best.pt"
    predict = be.logits
    if args.lidw:
        from .export import read_lidw, run_ops

        ops = read_lidw(Path(args.lidw))

        def predict(waves, batch=256):  # 配布形式（lidw, 重み int8 → FP32 展開）の参照実装で推論
            import torch

            out = []
            for i in range(0, len(waves), batch):
                f = be.featurizer(torch.from_numpy(np.ascontiguousarray(waves[i : i + batch])).to(be.device)).cpu().numpy()
                out.append(run_ops(ops, f))
            return np.concatenate(out)

        name = Path(args.lidw).name
    prep = Prepared(args.data, args.split)
    t0 = time.time()
    res = evaluate_split(predict, prep, args.data, args.split, be.labels)
    out = {"run": run.name, "backend": name, "data": args.data, "split": args.split, "headline": headline(res),
           "lengths": res, "eval_sec": round(time.time() - t0, 1)}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(run.name, name, args.split, json.dumps(out["headline"]))


if __name__ == "__main__":
    main()
