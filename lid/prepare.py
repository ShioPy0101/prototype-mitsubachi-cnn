"""前処理: 16 kHz モノラル化 → 無音圧縮 → int16 連結配列に保存。正規化パラメータも学習データから計算する。

出力 (data/prepared/<name>/):
  {split}.bin   int16 の連結波形
  {split}.json  発話インデックス [{offset, length, label, lang, group, id, file}]
  labels.json   ラベル名（モデル出力順）
  features.json FeatureConfig（mean/std 込み、学習データのみから計算）

使い方:
    python -m lid.prepare --config configs/data.yaml --name full
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .audio import compress_silence, load_audio
from .features import FeatureConfig, logmel_np

SPLITS = ("train", "dev", "test")
UNKNOWN = "unknown"


def _proc(path: str) -> np.ndarray:
    w = compress_silence(load_audio(path))
    return (np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16)


def build_entries(cfg: dict, raw: Path, split: str) -> list[dict]:
    entries = []
    labels = cfg["targets"] + [UNKNOWN]
    for group in ("targets", "unknown_train", "unknown_heldout"):
        limit = cfg["max_per_split"][group].get(split)
        if limit == 0:
            continue
        for lang in cfg.get(group, []) or []:
            man = raw / lang / f"{split}.jsonl"
            if not man.exists():
                raise FileNotFoundError(f"{man} がありません。先に python -m lid.fetch を実行してください")
            rows = [json.loads(x) for x in man.read_text().splitlines() if x.strip()]
            if limit is not None:
                rows = rows[:limit]
            if group == "targets":
                label = labels.index(lang)
            elif group == "unknown_train":
                label = labels.index(UNKNOWN)
            else:
                label = -1  # 学習に使わない未知言語
            for r in rows:
                entries.append({"lang": lang, "group": group, "label": label, "id": r["id"],
                                "file": r["file"], "gender": r.get("gender"), "path": str(raw / r["path"])})
    return entries


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--raw", default="data/raw/fleurs")
    ap.add_argument("--name", default="full")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stats-only", action="store_true", help="正規化パラメータのみ再計算する")
    ap.add_argument("--fmin", type=float, default=20.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--features-name", default="features.json")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    raw, out = Path(args.raw), Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    labels = cfg["targets"] + [UNKNOWN]
    summary = {"config": args.config, "revision": cfg["revision"], "labels": labels, "splits": {}}
    if not args.stats_only:
        (out / "labels.json").write_text(json.dumps(labels))
    for split in ([] if args.stats_only else SPLITS):
        entries = build_entries(cfg, raw, split)
        with ProcessPoolExecutor(args.workers) as ex:
            waves = list(ex.map(_proc, [e["path"] for e in entries], chunksize=8))
        offset = 0
        index = []
        with (out / f"{split}.bin").open("wb") as f:
            for e, w in zip(entries, waves):
                if len(w) < 1600:  # 発話がほぼ無いもの (<0.1s) は除外
                    continue
                f.write(w.tobytes())
                e = {k: v for k, v in e.items() if k != "path"}
                index.append({**e, "offset": offset, "length": int(len(w))})
                offset += len(w)
        (out / f"{split}.json").write_text(json.dumps(index))
        per_lang: dict[str, dict] = {}
        for e in index:
            d = per_lang.setdefault(e["lang"], {"n": 0, "sec": 0.0})
            d["n"] += 1
            d["sec"] += e["length"] / 16000
        summary["splits"][split] = {k: {"n": v["n"], "hours": round(v["sec"] / 3600, 3)} for k, v in per_lang.items()}
        print(split, json.dumps(summary["splits"][split]))

    # 正規化パラメータ（学習データのみ・拡張なし）
    fcfg = FeatureConfig(fmin=args.fmin, fmax=args.fmax)
    train_idx = json.loads((out / "train.json").read_text())
    data = np.memmap(out / "train.bin", dtype=np.int16, mode="r")
    rng = np.random.default_rng(0)
    pick = rng.choice(len(train_idx), size=min(2000, len(train_idx)), replace=False)
    s = np.zeros(fcfg.n_mels)
    s2 = np.zeros(fcfg.n_mels)
    n = 0
    for i in pick:
        e = train_idx[i]
        w = data[e["offset"] : e["offset"] + e["length"]].astype(np.float32) / 32767.0
        m = logmel_np(w, fcfg, normalize=False).astype(np.float64)
        s += m.sum(1)
        s2 += (m**2).sum(1)
        n += m.shape[1]
    mean = s / n
    std = np.sqrt(np.maximum(s2 / n - mean**2, 1e-8))
    fcfg.mean = [round(float(x), 6) for x in mean]
    fcfg.std = [round(float(x), 6) for x in std]
    fcfg.save(out / args.features_name)
    if not args.stats_only:
        (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
