"""音声区間の言語判定パラメータ（有効窓数に応じた段階的しきい値）を dev で決める。

dev の区間ごとの得点（eval_decision --save-raw）から、次を満たす組み合わせのうち確定率の平均が最大のものを選ぶ:
  - 各段（有効窓数の範囲）に入る区間について、条件ごとの誤確定の割合 ≤ target
  - 各条件（5 / 10 / 20 秒、無音を挟む 10 秒、雑音 SNR 10 dB の 10 秒）の誤確定の割合 ≤ target
誤確定 = 誤った対象言語の確定 + 未知言語（対象外）の受理。窓は 3 秒・1 秒ホップ、集約は確率の平均。
--targets-only: 入力は対象 4 言語のみと想定し、未知言語の区間を除いて誤確定を数える（運用上、対象外の言語はほぼ来ない場合）。
--apply <policy.json>: 決めたパラメータを別の raw（例: test）にそのまま適用して結果だけを出す（調整はしない）。

    python -m lid.tune_decision --raw runs/<run>/dec_spk_dev_model_lidw.raw.npz --out reports/speaker/decision_policy.json
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from .decision import DecisionParams, decide, fill_by_context

CONDS = ["seg5s_win3s", "seg10s_win3s", "seg20s_win3s", "gapped10s_win3s", "seg10s_snr10_win3s"]
THS = [round(float(x), 2) for x in np.arange(0.40, 0.995, 0.01)]


def load(path: Path, targets_only: bool = False, unk: int = -1) -> dict:
    z = np.load(path)
    out = {}
    for c in CONDS:
        sc, tr = z[f"{c}__sc"], z[f"{c}__truth"]
        if targets_only:
            m = tr != unk
            sc, tr = sc[m], tr[m]
        out[c] = {"sc": sc, "truth": tr, "speaker": z[f"{c}__speaker"][m] if targets_only else z[f"{c}__speaker"]}
    return out


def stats(dec: np.ndarray, truth: np.ndarray, unk: int) -> dict:
    d = dec != unk
    wrong = d & (dec != truth)
    tgt = truth != unk
    return {"coverage": float((d & tgt).sum() / max(1, tgt.sum())), "risk": float(wrong.sum() / max(1, d.sum())),
            "n_decided": int(d.sum()), "n_wrong": int(wrong.sum())}


def run_policy(data: dict, p: DecisionParams, unk: int, context_fill: bool = False) -> dict:
    out = {}
    for c, v in data.items():
        dec = np.array([decide(int(a), b, g, int(n), unk, p) for a, b, g, n in v["sc"]])
        if context_fill:  # 同じ話者の連続した区間（評価データでは同じ話者 = 同じ言語。言語の切り替わりは含まない）
            spk = v["speaker"]
            for s_ in np.unique(spk):
                idx = np.flatnonzero(spk == s_)
                dec[idx] = fill_by_context(dec[idx], unk, valid=v["sc"][idx, 0] >= 0)
        out[c] = stats(dec, v["truth"], unk)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--labels", default=None, help="labels.json（既定: raw と同じ run の labels.json）")
    ap.add_argument("--target", type=float, default=0.02)
    ap.add_argument("--targets-only", action="store_true", help="未知言語の区間を除いて誤確定を数える")
    ap.add_argument("--apply", default=None, help="このパラメータ（policy json）を raw に適用するだけ")
    ap.add_argument("--context-fill", action="store_true", help="--apply 時に前後の区間による補完を適用する")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    raw = Path(args.raw)
    labels = json.loads(Path(args.labels or raw.parent / "labels.json").read_text())
    unk = labels.index("unknown")
    data = load(raw, args.targets_only, unk)
    if args.apply:
        pol = json.loads(Path(args.apply).read_text())
        pp = pol["params"]
        p = DecisionParams(method=pp["method"], threshold=pp["threshold"], min_agree=pp["min_agree"],
                           min_windows=pp["min_windows"], min_speech=pp["min_speech"], tiers=tuple(tuple(t) for t in pp["tiers"]))
        res = run_policy(data, p, unk, args.context_fill)
        out = {"source": str(raw), "policy": args.apply, "targets_only": args.targets_only, "context_fill": args.context_fill, "params": pp,
               "mean_coverage": round(float(np.mean([r["coverage"] for r in res.values()])), 4), "conditions": res}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
        print(json.dumps(out, indent=1, ensure_ascii=False))
        return
    print("有効窓数の分布:", {c: np.percentile(v["sc"][:, 3], [10, 50, 90]).tolist() for c, v in data.items()})

    def tier_threshold(lo: int, hi: int) -> float | None:
        """有効窓数 [lo, hi) の区間について、各条件の誤確定 ≤ target となる最小のしきい値。"""
        subs = []
        for v in data.values():
            m = (v["sc"][:, 3] >= lo) & (v["sc"][:, 3] < hi)
            if m.any():
                subs.append((v["sc"][m], v["truth"][m]))
        if not subs:
            return None
        for t in THS:
            p = DecisionParams(threshold=t)
            if all(stats(np.array([decide(int(a), b, g, int(n), unk, p) for a, b, g, n in sc]), tr, unk)["risk"] <= args.target
                   for sc, tr in subs):
                return t
        return 1.01  # どのしきい値でも満たさない: その段は常に判定保留

    best = None
    for b1, b2 in itertools.product([3, 4, 5, 6, 7], [8, 10, 12, 15, 18]):
        if b2 <= b1:
            continue
        tiers = []
        for lo, hi in ((1, b1), (b1, b2), (b2, 10**6)):
            t = tier_threshold(lo, hi)
            if t is not None:
                tiers.append((lo, t))
        p = DecisionParams(method="mean", threshold=tiers[0][1], tiers=tuple(tiers))
        res = run_policy(data, p, unk)
        ok = all(r["risk"] <= args.target for r in res.values())
        cov = float(np.mean([r["coverage"] for r in res.values()]))
        if ok and (best is None or cov > best[0]):
            best = (cov, p, res)
    # 比較: しきい値 1 つ（全条件で誤確定 ≤ target となる最小値）
    single = None
    for t in THS:
        r = run_policy(data, DecisionParams(threshold=t), unk)
        if all(x["risk"] <= args.target for x in r.values()):
            single = (t, float(np.mean([x["coverage"] for x in r.values()])), r)
            break
    cov, p, res = best
    out = {"source": str(raw), "target_risk": args.target, "targets_only": args.targets_only, "window": {"win_sec": 3.0, "hop_sec": 1.0},
           "params": {"method": p.method, "threshold": p.threshold, "min_agree": p.min_agree, "min_windows": p.min_windows,
                      "min_speech": p.min_speech, "tiers": [list(t) for t in p.tiers]},
           "dev": {"mean_coverage": round(cov, 4), "conditions": res},
           "single_threshold": None if single is None else {"threshold": single[0], "mean_coverage": round(single[1], 4),
                                                            "conditions": single[2]}}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
