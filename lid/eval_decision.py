"""音声区間全体の言語判定の評価（lid.decision）。目的は「判定した区間で誤った言語を返さないこと」。

区間: 前処理済み分割（data/prepared/spk の dev / test）の各エントリ（同一話者・同一言語）を D 秒ごとに切った区間。
  - 正解: 対象言語はその言語。unknown_train の言語と学習に使っていない未知言語（heldout）は unknown。
  - seg10s_snr10: 10 秒区間全体に評価用の環境音（SNR 10 dB, 固定シード, 半数は残響付き）を加えた版（3 秒窓）。
  - gapped: 区間内に 0.5〜2 秒の無音（-55 dBFS の白色雑音）を 2〜4 箇所挿入した版。無音窓の除外（VAD）の効果を見る。
推論窓: W 秒窓・H 秒ホップ（区間が W 未満なら無音埋めで 1 窓）。

指標（閾値ごと。対象言語の区間 = T、対象外の言語の区間 = U）:
  coverage           T のうち言語を確定した割合（= 1 − unknown 率）
  accuracy_decided   T のうち確定したものの正解率
  ja_to_other        日本語の区間を他の対象言語と確定した割合（unknown は誤りに含めない）
  other_to_ja        日本語以外の区間（他の対象言語と U）を日本語と確定した割合
  unseen_accept      U を対象言語のいずれかと確定した割合（未学習言語の誤受理）
  risk               誤った確定（T の誤り + U の受理）/ 全確定
  macro_f1_forced    判定保留なし（確率平均の最尤, 5 クラス）の区間単位 Macro F1（従来指標）
選定用の要約: risk ≤ 1% / 2% / 5% を満たす閾値のうち coverage が最大の点（coverage@risk）。閾値は dev で決める。

使い方:
    python -m lid.eval_decision --run runs/s2_noaug [--split dev] [--lidw path]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .audio import speech_mask
from .data import Prepared
from .decision import METHODS, DecisionParams, decide, segment_scores
from .eval_speaker import speaker_ids
from .evaluate import Backend, add_eval_noise
from .metrics import classification_report, softmax

SR = 16000
THRESHOLDS = [round(float(x), 2) for x in np.arange(0.30, 0.995, 0.01)]  # 0.01 刻み（粗い刻みだと coverage@risk が階段状に飛ぶ）
AGREES = [0.0, 0.5, 0.7]
RISKS = [0.01, 0.02, 0.05]


def build_segments(prep: Prepared, dur: float, gapped: bool, seed: int = 0, max_per_entry: int = 2):
    """[(wave, truth_label, entry_index)]。truth は対象言語ならラベル番号、それ以外は unknown。"""
    labels = prep.labels
    unk = labels.index("unknown")
    n = int(dur * SR)
    out = []
    rng = np.random.default_rng(seed)
    for i, e in enumerate(prep.index):
        L = e["length"]
        if L < n:
            continue
        truth = e["label"] if (e["label"] >= 0 and e["label"] != unk) else unk
        for k in range(min(max_per_entry, L // n)):
            w = prep.wave(i, k * n, n)
            if gapped:
                pieces, cuts = [], np.sort(rng.choice(np.arange(SR, n - SR), size=int(rng.integers(2, 5)), replace=False))
                prev = 0
                for c in cuts:
                    pieces += [w[prev:c], (rng.standard_normal(int(rng.uniform(0.5, 2.0) * SR)) * 10 ** (-55 / 20)).astype(np.float32)]
                    prev = c
                pieces.append(w[prev:])
                w = np.concatenate(pieces)
            out.append((w, truth, i))
    return out


def windows_of(w: np.ndarray, win: float, hop: float):
    n, h = int(win * SR), int(hop * SR)
    starts = list(range(0, len(w) - n + 1, h)) if len(w) >= n else [0]
    m = speech_mask(w)
    wins, sp = [], []
    for s in starts:
        x = w[s : s + n]
        sp.append(float(m[s : s + n].mean()) if len(x) else 0.0)
        wins.append(np.pad(x, (0, n - len(x))) if len(x) < n else x)
    return wins, sp


def metrics_at(dec: np.ndarray, truth: np.ndarray, labels: list[str]) -> dict:
    unk = labels.index("unknown")
    ja = labels.index("ja_jp") if "ja_jp" in labels else None
    T = truth != unk
    U = ~T
    decided_T = T & (dec != unk)
    correct = decided_T & (dec == truth)
    wrong_T = decided_T & (dec != truth)
    acc_U = U & (dec != unk)
    n_dec = decided_T.sum() + acc_U.sum()
    r = {
        "coverage": float(decided_T.sum() / max(1, T.sum())),
        "accuracy_decided": float(correct.sum() / max(1, decided_T.sum())),
        "unknown_rate": float(1 - decided_T.sum() / max(1, T.sum())),
        "unseen_accept": float(acc_U.sum() / max(1, U.sum())),
        "risk": float((wrong_T.sum() + acc_U.sum()) / max(1, n_dec)),
        "wrong_decided_per_target": float(wrong_T.sum() / max(1, T.sum())),
    }
    if ja is not None:
        isj = truth == ja
        r["ja_to_other"] = float((isj & (dec != unk) & (dec != ja)).sum() / max(1, isj.sum()))
        r["other_to_ja"] = float((~isj & (dec == ja)).sum() / max(1, (~isj).sum()))
    return {k: round(v, 4) for k, v in r.items()}


def sweep(scores: np.ndarray, truth: np.ndarray, labels: list[str]) -> list[dict]:
    """scores: (S, 4) = (class, conf, agree, n_windows)。閾値 × 一致率の全組み合わせ。"""
    unk = labels.index("unknown")
    c, conf, agree, nw = scores.T
    rows = []
    for a in AGREES:
        for t in THRESHOLDS:
            dec = np.where((c < 0) | (nw < 1) | (c == unk) | (conf < t) | (agree < a), unk, c).astype(int)
            rows.append({"threshold": t, "min_agree": a, **metrics_at(dec, truth, labels)})
    return rows


def coverage_at_risk(rows: list[dict]) -> dict:
    out = {}
    for r in RISKS:
        ok = [x for x in rows if x["risk"] <= r]
        best = max(ok, key=lambda x: (x["coverage"], -x["risk"])) if ok else None
        out[f"risk{int(r * 100)}"] = best
    return out


def speaker_stats(dec: np.ndarray, segs, spk, unk: int) -> dict:
    """話者ごと: 誤った確定をした話者の割合と、話者別 coverage（平均・下位 10%）。対象言語の区間のみ。"""
    by: dict[str, list] = {}
    for k, (_, t, ei) in enumerate(segs):
        if t != unk:
            by.setdefault(str(spk[ei]), []).append((dec[k] != unk, dec[k] != unk and dec[k] != t))
    covs = np.sort([np.mean([a for a, _ in v]) for v in by.values()])
    return {"n_speakers": len(by),
            "speakers_with_wrong_decision": round(float(np.mean([any(b for _, b in v) for v in by.values()])), 4),
            "coverage_bottom10": round(float(covs[: max(1, int(np.ceil(0.1 * len(covs))))].mean()), 4),
            "coverage_mean": round(float(covs.mean()), 4)}


def apply_policy(sc: np.ndarray, unk: int, policy: DecisionParams) -> np.ndarray:
    return np.array([decide(int(c), conf, agree, int(n), unk, policy) for c, conf, agree, n in sc], dtype=int)


def evaluate(predict, prep: Prepared, data_root, split: str, labels, durs=(5.0, 10.0, 20.0), wins=((3.0, 1.0), (8.0, 2.0)),
             gapped_dur: float = 10.0, noisy: tuple = ((10.0, 10.0),), only_noisy: bool = False,
             policy: DecisionParams | None = None, raw: dict | None = None) -> dict:
    """noisy: (区間長, SNR dB) の組。区間全体に評価用ノイズ（固定シード, 半数は残響付き）を加え、3 秒窓で評価する。"""
    spk = speaker_ids(prep, data_root, split)
    res = {}
    conds = [] if only_noisy else [(d, False, None) for d in durs] + [(gapped_dur, True, None)]
    conds += [(d, False, snr) for d, snr in noisy]
    for d, gapped, snr in conds:
        segs = build_segments(prep, d, gapped)
        if snr is not None:
            noisy_w = add_eval_noise(np.stack([w for w, _, _ in segs]), snr, seed=int(snr * 10) + 3)
            segs = [(noisy_w[k], t, ei) for k, (_, t, ei) in enumerate(segs)]
        truth = np.array([t for _, t, _ in segs])
        for win, hop in (wins if snr is None else wins[:1]):
            allw, sp, owner = [], [], []
            for k, (w, _, _) in enumerate(segs):
                ws, s = windows_of(w, win, hop)
                allw += ws
                sp += s
                owner += [k] * len(ws)
            probs = softmax(predict(np.stack(allw)))
            sp, owner = np.array(sp), np.array(owner)
            key = f"{'gapped' if gapped else 'seg'}{d:g}s{'' if snr is None else f'_snr{snr:g}'}_win{win:g}s"
            entry = {"n_segments": len(segs), "n_target": int((truth != labels.index("unknown")).sum()),
                     "windows_per_segment": round(len(allw) / max(1, len(segs)), 2), "methods": {}}
            for vad in ([True, False] if gapped else [True]):
                for m in METHODS:
                    sc = np.array([segment_scores(probs[owner == k], sp[owner == k] if vad else np.ones((owner == k).sum()), m)
                                   for k in range(len(segs))], dtype=np.float64)
                    rows = sweep(sc, truth, labels)
                    forced = np.where(sc[:, 0] < 0, labels.index("unknown"), sc[:, 0]).astype(int)
                    car = coverage_at_risk(rows)
                    # 話者ごと: risk 2% の動作点で誤った確定をした話者の割合と、話者別 coverage の下位 10%
                    per_spk = {}
                    op = car["risk2"]
                    if op:
                        unk = labels.index("unknown")
                        dec = np.where((sc[:, 0] < 0) | (sc[:, 0] == unk) | (sc[:, 1] < op["threshold"]) | (sc[:, 2] < op["min_agree"]),
                                       unk, sc[:, 0]).astype(int)
                        per_spk = speaker_stats(dec, segs, spk, unk)
                    if vad and raw is not None and m == "mean":
                        raw[key] = {"sc": sc, "truth": truth, "speaker": np.array([str(spk[ei]) for _, _, ei in segs]),
                                    "lang": np.array([prep.index[ei]["lang"] for _, _, ei in segs])}
                    if vad and policy is not None and m == policy.method:
                        pdec = apply_policy(sc, labels.index("unknown"), policy)
                        entry["policy"] = {**metrics_at(pdec, truth, labels),
                                           **speaker_stats(pdec, segs, spk, labels.index("unknown"))}
                    entry["methods"][f"{m}{'' if vad else '_novad'}"] = {
                        "macro_f1_forced": classification_report(truth, forced, labels)["macro_f1"],
                        "coverage_at_risk": car, "per_speaker_at_risk2": per_spk, "curve": rows}
            res[key] = entry
            best = max(entry["methods"].items(), key=lambda kv: (kv[1]["coverage_at_risk"]["risk2"] or {"coverage": 0})["coverage"])
            print(key, {m: (v["coverage_at_risk"]["risk2"] or {}).get("coverage") for m, v in entry["methods"].items()}, flush=True)
    return res


def headline(res: dict, key: str = "seg10s_win3s", method: str = "mean") -> dict:
    e = res[key]["methods"][method]
    h = {"macro_f1_forced": e["macro_f1_forced"]}
    for r, op in e["coverage_at_risk"].items():
        h[f"coverage@{r}"] = op["coverage"] if op else 0.0
        if r == "risk2" and op:
            h.update({f"{k}@risk2": op[k] for k in ("threshold", "min_agree", "accuracy_decided", "ja_to_other", "other_to_ja", "unseen_accept")})
    h.update({f"spk_{k}@risk2": v for k, v in e["per_speaker_at_risk2"].items() if k != "n_speakers"})
    nk = "seg10s_snr10_win3s"
    if nk in res:
        op = res[nk]["methods"][method]["coverage_at_risk"]["risk2"]
        h["coverage@risk2_snr10"] = op["coverage"] if op else 0.0
    return h


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--data", default="data/prepared/spk")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--lidw", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--add-noisy", action="store_true", help="既存の結果に雑音条件だけを追加する")
    ap.add_argument("--policy", default=None, help="判定パラメータ JSON（dev で決めたもの）を固定して評価する")
    ap.add_argument("--save-raw", action="store_true", help="区間ごとの得点を npz に保存する（dev: 判定パラメータの調整用 / test: 誤りの内訳分析のみ）")
    ap.add_argument("--final", action="store_true", help="test の評価を許可する（構成確定後のみ）")
    args = ap.parse_args(argv)
    if args.split == "test" and not args.final:
        raise SystemExit("新 test は最終構成の確定後にのみ評価する（--final を付ける）")
    run = Path(args.run)
    name = Path(args.lidw).name if args.lidw else "best.pt"
    path = run / f"dec_{Path(args.data).name}_{args.split}_{name.replace('.', '_')}.json"
    prev = json.loads(path.read_text()) if path.exists() else None
    if prev and args.add_noisy and "seg10s_snr10_win3s" in prev["conditions"]:
        print("[skip]", path)
        return
    if prev and not args.force and not args.add_noisy:
        print("[skip]", path)
        return
    be = Backend(run, None, args.device)
    predict = be.logits
    if args.lidw:
        import torch

        from .export import read_lidw, run_ops

        ops = read_lidw(Path(args.lidw))

        def predict(waves, batch=256):
            out = []
            for i in range(0, len(waves), batch):
                f = be.featurizer(torch.from_numpy(np.ascontiguousarray(waves[i : i + batch])).to(be.device)).cpu().numpy()
                out.append(run_ops(ops, f))
            return np.concatenate(out)

    prep = Prepared(args.data, args.split)
    t0 = time.time()
    if prev and args.add_noisy:
        res = {**prev["conditions"], **evaluate(predict, prep, args.data, args.split, be.labels, only_noisy=True)}
    else:
        policy = None
        if args.policy:
            pj = json.loads(Path(args.policy).read_text())
            policy = DecisionParams(**{**pj["params"], "tiers": tuple(tuple(t) for t in pj["params"].get("tiers", ()))})
        raw = {} if args.save_raw else None
        if args.save_raw and args.split != "dev" and not args.final:
            raise SystemExit("--save-raw は dev のみ（test は --final で誤りの内訳分析のみ。パラメータ調整に使わない）")
        res = evaluate(predict, prep, args.data, args.split, be.labels, policy=policy, raw=raw)
        if raw:
            np.savez_compressed(path.with_suffix(".raw.npz"), **{f"{k}__{f}": v[f] for k, v in raw.items() for f in v})
    out = {"run": run.name, "backend": name, "split": args.split, "headline": headline(res), "conditions": res,
           "eval_sec": round(time.time() - t0, 1)}
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(run.name, json.dumps(out["headline"]))


if __name__ == "__main__":
    main()
