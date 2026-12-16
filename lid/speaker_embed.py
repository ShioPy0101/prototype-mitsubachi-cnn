"""話者埋め込み（分析専用。配布物・推論には使わない）と、話者 ID のない FLEURS の擬似話者クラスタリング。

埋め込み: microsoft/wavlm-base-plus-sv（WavLM, MIT License）の x-vector（512 次元）。
クラスタリング閾値は、話者 ID が分かる Common Voice（新 train の話者）で同一話者判定の精度が最大になる値に合わせる。

使い方:
    python -m lid.speaker_embed embed --data data/prepared/full --splits train,dev,test
    python -m lid.speaker_embed embed --data data/prepared/spk --splits train --crops 2
    python -m lid.speaker_embed cluster   # FLEURS の擬似話者 → data/prepared/full/pseudo_speakers.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Prepared

SR = 16000
MODEL = "microsoft/wavlm-base-plus-sv"


def crops_of(e: dict, sec: float, n: int) -> list[int]:
    L = int(sec * SR)
    if e["length"] <= L or n == 1:
        return [0]
    k = min(n, e["length"] // L)
    return [int(i * L) for i in range(k)]  # 重ならない先頭からの窓


@torch.no_grad()
def embed(data: str, split: str, sec: float, n_crops: int, max_spk: int = 0, batch: int = 16, groups=("targets", "unknown_train")):
    from transformers import AutoFeatureExtractor, WavLMForXVector

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fe = AutoFeatureExtractor.from_pretrained(MODEL)
    m = WavLMForXVector.from_pretrained(MODEL).to(dev).eval()
    prep = Prepared(data, split)
    keep = range(len(prep.index))
    if max_spk:  # 較正用: データ源 cv の対象言語から言語ごとに max_spk 人（話者 ID の昇順）
        by: dict[str, dict] = {}
        for i, e in enumerate(prep.index):
            if e.get("source") == "cv" and e["group"] == "targets":
                by.setdefault(e["lang"], {}).setdefault(e["speaker"], []).append(i)
        keep = sorted(i for d in by.values() for s_ in sorted(d)[:max_spk] for i in d[s_])
    items = [(i, s) for i in keep if prep.index[i]["group"] in groups for s in crops_of(prep.index[i], sec, n_crops)]
    L = int(sec * SR)
    embs = np.zeros((len(items), 512), np.float32)
    order = sorted(range(len(items)), key=lambda k: -min(L, prep.index[items[k][0]]["length"] - items[k][1]))
    for b in range(0, len(order), batch):
        ks = order[b : b + batch]
        waves = [prep.wave(items[k][0], items[k][1], L) for k in ks]
        waves = [np.pad(w, (0, max(0, SR - len(w)))) for w in waves]  # 極端に短い発話は 1 秒まで無音で埋める
        inp = fe(waves, sampling_rate=SR, return_tensors="pt", padding=True)
        with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            e = m(**{k: v.to(dev) for k, v in inp.items()}).embeddings
        if b % (batch * 50) == 0:
            print(f"{split}: {b}/{len(order)}", flush=True)
        embs[ks] = torch.nn.functional.normalize(e, dim=-1).float().cpu().numpy()
    out = Path(data) / f"spk_emb_{split}.npz"
    np.savez(out, utt=np.array([i for i, _ in items]), start=np.array([s for _, s in items]), emb=embs.astype(np.float16))
    print("saved", out, embs.shape)


def load_emb(data: str, split: str, center=True):
    """埋め込みを読み、データセット全体の平均を引いて再正規化する（x-vector は全体に共通の成分が大きく、
    そのままのコサイン距離では話者間の差が小さすぎるため）。"""
    z = np.load(Path(data) / f"spk_emb_{split}.npz")
    e = z["emb"].astype(np.float32)
    if center is not False:
        mu = e.mean(0, keepdims=True) if center is True else center  # 配列を渡すとその平均で中心化（分割間で共通にする）
        e = e - mu
        e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    return z["utt"], z["start"], e


def agglomerative(emb: np.ndarray, thr: float) -> np.ndarray:
    """平均連結の階層クラスタリング（コサイン距離）で閾値 thr で切る。"""
    from scipy.cluster.hierarchy import fcluster, linkage

    if len(emb) == 1:
        return np.zeros(1, int)
    z = linkage(emb, method="average", metric="cosine")
    return fcluster(z, t=thr, criterion="distance") - 1


def bcubed_f1(pred: np.ndarray, true: np.ndarray) -> tuple[float, float, float]:
    p, r = [], []
    for i in range(len(pred)):
        same_p = pred == pred[i]
        same_t = true == true[i]
        both = (same_p & same_t).sum()
        p.append(both / same_p.sum())
        r.append(both / same_t.sum())
    P, R = float(np.mean(p)), float(np.mean(r))
    return P, R, 2 * P * R / (P + R + 1e-12)


def calibrate(data_spk: str, langs: list[str], max_spk: int = 120) -> dict:
    """CV の既知話者で閾値ごとの B-cubed F1 を求める（言語ごとに話者 max_spk 人, 1 エントリ 1〜2 窓）。"""
    utt, start, emb = load_emb(data_spk, "train")
    prep = Prepared(data_spk, "train")
    res = {}
    for lang in langs:
        sel = [k for k in range(len(utt)) if prep.index[utt[k]]["lang"] == lang and prep.index[utt[k]]["source"] == "cv"]
        spks = sorted({prep.index[utt[k]]["speaker"] for k in sel})
        multi = [s for s in spks if sum(prep.index[utt[k]]["speaker"] == s for k in sel) >= 2][:max_spk]
        sel = [k for k in sel if prep.index[utt[k]]["speaker"] in set(multi)]
        true = np.array([multi.index(prep.index[utt[k]]["speaker"]) for k in sel])
        rows = []
        for thr in np.arange(0.1, 1.2, 0.05):
            pred = agglomerative(emb[sel], thr)
            P, R, F = bcubed_f1(pred, true)
            rows.append({"thr": round(float(thr), 2), "P": round(P, 3), "R": round(R, 3), "F1": round(F, 3),
                         "n_clusters": int(pred.max() + 1)})
        res[lang] = {"n_windows": len(sel), "n_speakers": len(multi), "rows": rows}
        print(lang, len(sel), len(multi), max(rows, key=lambda r: r["F1"]))
    return res


def cluster_fleurs(data_full: str, thr: float) -> dict:
    """FLEURS の (言語, 性別) ごとに train/dev/test をまとめてクラスタリングし、擬似話者 ID を付ける。"""
    out: dict[str, list] = {}
    per_split = {}
    mu = load_emb(data_full, "train", center=False)[2].mean(0, keepdims=True)
    for split in ("train", "dev", "test"):
        utt, _, emb = load_emb(data_full, split, center=mu)
        per_split[split] = (Prepared(data_full, split), utt, emb)
        out[split] = [None] * len(per_split[split][0].index)
    keys = sorted({(e["lang"], e.get("gender")) for p, u, _ in per_split.values() for e in (p.index[i] for i in u)}, key=str)
    for lang, g in keys:
        items, embs = [], []
        for split, (p, u, emb) in per_split.items():
            for k, i in enumerate(u):
                if p.index[i]["lang"] == lang and p.index[i].get("gender") == g:
                    items.append((split, int(i)))
                    embs.append(emb[k])
        lab = agglomerative(np.stack(embs), thr)
        for (split, i), c in zip(items, lab):
            out[split][i] = f"fleurs:{lang}:{str(g)[0]}{c}"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("embed")
    a.add_argument("--data", required=True)
    a.add_argument("--splits", default="train,dev,test")
    a.add_argument("--sec", type=float, default=8.0)
    a.add_argument("--crops", type=int, default=1)
    a.add_argument("--max-spk", type=int, default=0)
    c = sub.add_parser("cluster")
    c.add_argument("--full", default="data/prepared/full")
    c.add_argument("--spk", default="data/prepared/spk")
    c.add_argument("--thr", type=float, default=None, help="省略時は CV で較正した閾値（対象 4 言語の B-cubed F1 平均が最大）")
    c.add_argument("--out", default="reports/speaker/clustering.json")
    args = ap.parse_args(argv)
    if args.cmd == "embed":
        for s in args.splits.split(","):
            embed(args.data, s, args.sec, args.crops, args.max_spk)
        return
    cal = calibrate(args.spk, ["ja_jp", "en_us", "cmn_hans_cn", "ko_kr"])
    thrs = [r["thr"] for r in next(iter(cal.values()))["rows"]]
    mean_f1 = {t: float(np.mean([next(r["F1"] for r in v["rows"] if r["thr"] == t) for v in cal.values()])) for t in thrs}
    thr = args.thr if args.thr is not None else max(mean_f1, key=mean_f1.get)
    print("threshold", thr, "mean B-cubed F1", round(mean_f1.get(thr, float("nan")), 3))
    labels = cluster_fleurs(args.full, thr)
    (Path(args.full) / "pseudo_speakers.json").write_text(json.dumps({"threshold": thr, "model": MODEL, "labels": labels}))
    # 新 train に入れた FLEURS（train/dev）のエントリにも同じ擬似話者を付ける
    lookup = {}
    for split in ("train", "dev"):
        for e, lab in zip(Prepared(args.full, split).index, labels[split]):
            lookup[(split, e["file"])] = lab
    sp_train = Prepared(args.spk, "train")
    mapped = [lookup.get((e["id"].split(":")[1], e["file"])) if e.get("source") == "fleurs" else None for e in sp_train.index]
    (Path(args.spk) / "pseudo_speakers.json").write_text(json.dumps({"threshold": thr, "model": MODEL, "labels": {"train": mapped}}))
    print("fleurs entries in spk/train with pseudo speaker:", sum(m is not None for m in mapped))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"model": MODEL, "threshold": thr, "calibration": cal,
                                          "mean_f1_by_thr": {str(k): round(v, 4) for k, v in mean_f1.items()}}, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()
