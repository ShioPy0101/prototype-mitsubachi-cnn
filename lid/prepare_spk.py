"""話者を完全に分離した train / dev / test の構築（話者汎化実験用, configs/data_spk.yaml）。

方針:
  - 話者 ID が分かるデータ（Common Voice の client_id, Zeroth の speaker_id）は、話者 ID のハッシュで
    train / dev / test に割り当てる。同じ話者は必ず 1 つの分割にだけ入る。
  - FLEURS は話者 ID が配布されていないため、dev / test には入れない。FLEURS train+dev は新 train に入れる
    （学習データの話者が dev/test に漏れないことは CV/Zeroth 側の分割で保証される。FLEURS の話者と CV/Zeroth の話者は
    収録の経緯が別で重複しない前提）。FLEURS test は既に結果を確認済みのため新しい分割には使わない
    （従来モデルとの比較用の参考値としてのみ data/prepared/full の test を使う）。
  - CV・Zeroth の発話は短い（3〜6 秒）ため、同じ話者の発話を連結した「話者セッション」（最大 session_sec 秒）を 1 エントリとする。
    放送で 1 人の話者が続けて話す状況に近く、8 秒窓の学習・評価で無音埋めが大半を占めることを避ける。
  - 話者ごとの上限（秒）を設け、話者数を増やすことを優先する（特定の話者が大量に入るのを防ぐ）。

出力 (data/prepared/<name>/): {split}.bin / {split}.json（エントリに source / speaker / gender を含む）/ labels.json / features.json / summary.json

使い方:
    python -m lid.prepare_spk --config configs/data_spk.yaml --name spk
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from .audio import compress_silence, load_audio
from .data import Prepared
from .features import FeatureConfig, compute_stats

csv.field_size_limit(sys.maxsize)
SR = 16000
UNKNOWN = "unknown"
GENDER = {"male_masculine": "MALE", "female_feminine": "FEMALE", "male": "MALE", "female": "FEMALE"}


def speaker_split(source: str, speaker: str, group: str, fr: dict) -> str:
    h = int(hashlib.sha1(f"{source}:{speaker}".encode()).hexdigest()[:12], 16) / float(1 << 48)
    if group == "unknown_heldout":
        return "test" if h < 0.5 else "dev"
    if h < fr["test"]:
        return "test"
    if h < fr["test"] + fr["dev"]:
        return "dev"
    return "train"


def cv_clips(root: Path, lang: str, splits: list[str]) -> list[dict]:
    rows, seen = [], set()
    for sp in splits:
        tsv = root / lang / f"{sp}.tsv"
        with tsv.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
                p = root / lang / "clips" / r["path"]
                if r["path"] in seen or not p.exists():
                    continue
                seen.add(r["path"])
                rows.append({"speaker": r["client_id"], "gender": GENDER.get(r.get("gender", "")), "path": str(p),
                             "file": r["path"]})
    return rows


def zeroth_clips(root: Path) -> list[dict]:
    rows = []
    for p in sorted(root.glob("*/*/*.flac")):
        rows.append({"speaker": p.parent.name, "gender": None, "path": str(p), "file": p.name})
    return rows


def _proc(path: str) -> np.ndarray:
    try:
        w = compress_silence(load_audio(path))
    except Exception as e:  # noqa: BLE001 壊れたファイルは除外
        print(f"skip {path}: {e}", file=sys.stderr)
        return np.zeros(0, np.int16)
    return (np.clip(w, -1.0, 1.0) * 32767.0).astype(np.int16)


def build_sessions(job: dict) -> list[dict]:
    """1 話者分のクリップを決定的な順序で読み、session_sec ごとの連結エントリにする（話者ごとの上限 cap_sec）。"""
    clips = sorted(job["clips"], key=lambda c: hashlib.sha1(c["file"].encode()).hexdigest())
    sess, out, total = [], [], 0
    cur = 0
    for c in clips:
        if total >= job["cap"]:
            break
        w = _proc(c["path"])
        if len(w) < 0.5 * SR:  # 発話がほとんど無いクリップは除外
            continue
        sess.append(w)
        cur += len(w)
        total += len(w)
        if cur >= job["session"]:
            out.append(np.concatenate(sess))
            sess, cur = [], 0
    if sess and (cur >= job["min_last"] or not out):
        out.append(np.concatenate(sess))
    return [{"wave": w, "n_clips": None} for w in out if len(w) >= job["min_total"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_spk.yaml")
    ap.add_argument("--name", default="spk")
    ap.add_argument("--out", default="data/prepared")
    ap.add_argument("--workers", type=int, default=14)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    out = Path(args.out) / args.name
    out.mkdir(parents=True, exist_ok=True)
    labels = cfg["targets"] + [UNKNOWN]
    (out / "labels.json").write_text(json.dumps(labels))
    groups = {lang: g for g in ("targets", "unknown_train", "unknown_heldout") for lang in cfg[g]}

    def label_of(lang):
        g = groups[lang]
        return labels.index(lang) if g == "targets" else (labels.index(UNKNOWN) if g == "unknown_train" else -1)

    # 1) 話者ごとのジョブ（CV / Zeroth）
    jobs = []
    lim = cfg["limits"]
    for lang, spec in cfg["common_voice"]["langs"].items():
        if lang in (cfg.get("unknown_extra") or []):
            continue  # 学習専用の追加言語は後で train の末尾に追加する
        g = groups[lang]
        by_spk: dict[str, list] = {}
        for c in cv_clips(Path(cfg["common_voice"]["root"]), lang, spec["splits"]):
            by_spk.setdefault(c["speaker"], []).append(c)
        for spk, clips in by_spk.items():
            split = speaker_split("cv", spk, g, cfg["split_fraction"])
            if split == "train" and g == "unknown_heldout":
                continue
            jobs.append({"source": "cv", "lang": lang, "group": g, "speaker": spk, "split": split, "clips": clips,
                         "gender": next((c["gender"] for c in clips if c["gender"]), None)})
    zcfg = cfg.get("zeroth")
    if zcfg:
        by_spk = {}
        for c in zeroth_clips(Path(zcfg["root"])):
            by_spk.setdefault(c["speaker"], []).append(c)
        for spk, clips in by_spk.items():
            jobs.append({"source": "zeroth", "lang": zcfg["lang"], "group": "targets", "speaker": spk,
                         "split": speaker_split("zeroth", spk, "targets", cfg["split_fraction"]), "clips": clips,
                         "gender": None})
    # CV の client_id は言語をまたいで同じ人を指す。heldout（未知言語）は train の割り当てが無いため、
    # 別の言語で train に入っている話者の heldout エントリは除外し、dev/test の話者は heldout でも同じ分割に揃える（話者の完全分離）
    main_split = {(j["source"], j["speaker"]): j["split"] for j in jobs if j["group"] != "unknown_heldout"}
    n0 = len(jobs)
    kept_jobs = []
    for j in jobs:
        ms = main_split.get((j["source"], j["speaker"]))
        if j["group"] == "unknown_heldout" and ms is not None:
            if ms == "train":
                continue
            j["split"] = ms
        kept_jobs.append(j)
    jobs = kept_jobs
    print(f"dropped {n0 - len(jobs)} heldout jobs whose speaker is in train (other language)")
    # 言語・分割ごとの話者数上限（決定的にハッシュ順で選ぶ）
    rng_key = lambda j: hashlib.sha1(f"{j['source']}:{j['speaker']}".encode()).hexdigest()  # noqa: E731
    kept = []
    for (lang, split, source) in sorted({(j["lang"], j["split"], j["source"]) for j in jobs}):
        js = sorted([j for j in jobs if (j["lang"], j["split"], j["source"]) == (lang, split, source)], key=rng_key)
        cap_n = lim["max_speakers"][split].get(groups[lang])
        kept += js if cap_n is None else js[:cap_n]
    for j in kept:
        L = lim["train"] if j["split"] == "train" else lim["eval"]
        j.update(session=int(L["session_sec"] * SR), cap=int(L["cap_sec"] * SR), min_last=int(L["min_last_sec"] * SR),
                 min_total=int(L["min_total_sec"] * SR))
    print(f"speakers: {len(kept)} (of {len(jobs)})")

    # 2) 処理して分割ごとに書き出す
    writers = {s: (out / f"{s}.bin").open("wb") for s in ("train", "dev", "test")}
    index = {s: [] for s in writers}
    offsets = {s: 0 for s in writers}

    def put(split, e, w):
        writers[split].write(w.tobytes())
        index[split].append({**e, "offset": offsets[split], "length": int(len(w))})
        offsets[split] += len(w)

    # FLEURS train + dev → 新 train（既存の前処理済み波形を再利用）
    fl = cfg["fleurs"]
    for sp in fl["splits"]:
        prep = Prepared(fl["prepared"], sp)
        for i, e in enumerate(prep.index):
            if e["lang"] not in groups or groups[e["lang"]] == "unknown_heldout":
                continue
            w = prep.data[e["offset"] : e["offset"] + e["length"]]
            put("train", {"lang": e["lang"], "group": groups[e["lang"]], "label": label_of(e["lang"]), "id": f"fleurs:{sp}:{e['id']}",
                          "file": e["file"], "gender": e.get("gender"), "source": "fleurs", "speaker": None}, np.asarray(w))
    with ProcessPoolExecutor(args.workers) as ex:
        for j, sess in zip(kept, ex.map(build_sessions, kept, chunksize=4)):
            for k, s in enumerate(sess):
                put(j["split"], {"lang": j["lang"], "group": j["group"], "label": label_of(j["lang"]),
                                 "id": f"{j['source']}:{j['speaker'][:16]}:{k}", "file": j["clips"][0]["file"],
                                 "gender": j["gender"], "source": j["source"], "speaker": f"{j['source']}:{j['speaker'][:16]}"},
                    s["wave"])
        # unknown クラス強化用の追加言語（unknown_extra）: 学習のみ。dev/test のどの言語にもいる話者は除外する。
        # 既存のエントリの順序（= 教師の事前計算・擬似話者の対応）を変えないよう train の末尾に追加する
        extra = cfg.get("unknown_extra") or []
        if extra:
            eval_spk = {(j["source"], j["speaker"]) for j in kept if j["split"] != "train"}
            ejobs = []
            for lang in extra:
                by_spk = {}
                for c in cv_clips(Path(cfg["common_voice"]["root"]), lang, cfg["common_voice"]["langs"][lang]["splits"]):
                    by_spk.setdefault(c["speaker"], []).append(c)
                names = sorted((s_ for s_ in by_spk if ("cv", s_) not in eval_spk),
                               key=lambda s_: hashlib.sha1(f"cv:{s_}".encode()).hexdigest())[: lim["extra"]["max_speakers"]]
                L = lim["extra"]
                for s_ in names:
                    ejobs.append({"source": "cv", "lang": lang, "group": "unknown_train", "speaker": s_, "split": "train",
                                  "clips": by_spk[s_], "gender": None, "session": int(L["session_sec"] * SR),
                                  "cap": int(L["cap_sec"] * SR), "min_last": int(L["min_last_sec"] * SR),
                                  "min_total": int(L["min_total_sec"] * SR)})
            print(f"unknown_extra: {len(ejobs)} speakers")
            for j, sess in zip(ejobs, ex.map(build_sessions, ejobs, chunksize=4)):
                for k, s in enumerate(sess):
                    put("train", {"lang": j["lang"], "group": "unknown_train", "label": labels.index(UNKNOWN),
                                  "id": f"cv:{j['speaker'][:16]}:{k}", "file": j["clips"][0]["file"], "gender": None,
                                  "source": "cv", "speaker": f"cv:{j['speaker'][:16]}"}, s["wave"])
    for f in writers.values():
        f.close()
    summary = {"config": args.config, "labels": labels, "splits": {}}
    for s, idx in index.items():
        (out / f"{s}.json").write_text(json.dumps(idx))
        per: dict[str, dict] = {}
        for e in idx:
            d = per.setdefault(f"{e['lang']}/{e['source']}", {"entries": 0, "sec": 0.0, "speakers": set(), "gender": {}})
            d["entries"] += 1
            d["sec"] += e["length"] / SR
            if e["speaker"]:
                d["speakers"].add(e["speaker"])
                d["gender"][str(e["gender"])] = d["gender"].get(str(e["gender"]), set()) | {e["speaker"]}
        summary["splits"][s] = {k: {"entries": v["entries"], "hours": round(v["sec"] / 3600, 3),
                                    "speakers": len(v["speakers"]) if v["speakers"] else None,
                                    "speakers_by_gender": {g: len(x) for g, x in v["gender"].items()}}
                                for k, v in sorted(per.items())}
        print(s, json.dumps(summary["splits"][s], ensure_ascii=False))
    # 話者の分離を検証（同じ話者が複数の分割に入っていないこと）
    spk_sets = {s: {e["speaker"] for e in idx if e["speaker"]} for s, idx in index.items()}
    overlap = {f"{a}-{b}": len(spk_sets[a] & spk_sets[b]) for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))}
    assert not any(overlap.values()), overlap
    summary["speaker_overlap"] = overlap

    # 正規化パラメータ（新 train のみ・拡張なし）
    fcfg = FeatureConfig()
    compute_stats(out, fcfg, n_utts=3000)
    fcfg.save(out / "features.json")
    (out / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print("saved", out)


if __name__ == "__main__":
    main()
