"""話者汎化実験の集計（新 dev のみ）→ reports/speaker/experiments.md / .json

目的（Gemini 文字起こしの言語ヒント）に合わせた選定指標（事前に固定）:
  主指標: 音声区間（10 秒, 3 秒窓, 確率平均）の言語判定で、誤った確定の割合 ≤ 2% を満たす閾値での Coverage（cov@risk2）
  採用条件: 下位 10% 話者の正解率（3 秒・8 秒窓）が比較対象より 0.02 以上悪化しない、
            risk 2% の動作点で誤った確定をした話者の割合が比較対象より 0.01 以上増えない、
            言語×性別グループ（話者 8 人以上）の話者平均が 0.03 以上悪化しない。
参考: 窓単位の score = mean(Macro F1 3 秒, Macro F1 8 秒, 話者平均正解率 8 秒, 下位 10% 話者の正解率 8 秒)（Stage 1 の選定に使用）

使い方:
    python -m lid.spk_report [--prefix s] [--ref s1_all]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

MIN_GROUP = 8
DKEYS = ["coverage@risk1", "coverage@risk2", "coverage@risk5", "coverage@risk2_snr10", "ja_to_other@risk2", "other_to_ja@risk2", "unseen_accept@risk2",
         "spk_speakers_with_wrong_decision@risk2", "spk_coverage_bottom10@risk2", "macro_f1_forced"]
KEYS = ["f1_3s", "f1_8s", "spk_mean_3s", "spk_mean_8s", "spk_bottom10_3s", "spk_bottom10_8s", "f1_8s_snr5", "spk_bottom10_8s_snr5",
        "heldout_fa_8s"]


def score(h: dict) -> float:
    return round((h["f1_3s"] + h["f1_8s"] + h["spk_mean_8s"] + h["spk_bottom10_8s"]) / 4, 4)


def groups(res: dict, L: str = "8s") -> dict:
    """言語×性別グループの話者平均（話者 MIN_GROUP 人以上のグループのみ。少数グループは 1〜2 人の結果で大きく振れるため）"""
    return {k.split(":", 1)[1]: v["mean"] for k, v in res["lengths"][L]["speakers"]["groups"].items()
            if k.startswith("lang_gender:") and v["n_speakers"] >= MIN_GROUP}


def check(res: dict, ref: dict) -> list[str]:
    """採用条件の違反を返す。"""
    bad = []
    for L in ("3s", "8s"):
        d = res["headline"][f"spk_bottom10_{L}"] - ref["headline"][f"spk_bottom10_{L}"]
        if d < -0.02:
            bad.append(f"下位10%({L}) {d:+.3f}")
    dw, rw = res["decision"].get("spk_speakers_with_wrong_decision@risk2"), ref["decision"].get("spk_speakers_with_wrong_decision@risk2")
    if dw is not None and rw is not None and dw - rw > 0.01:
        bad.append(f"誤確定した話者 {dw - rw:+.3f}")
    g, gr = groups(res), groups(ref)
    for k in g:
        if k in gr and g[k] - gr[k] < -0.03:
            bad.append(f"{k} {g[k] - gr[k]:+.3f}")
    return bad


def load(run: Path, split: str = "dev", backend: str = "best_pt") -> dict | None:
    p = run / f"spk_spk_{split}_{backend}.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text())
    d = run / f"dec_spk_{split}_{backend}.json"
    r["decision"] = json.loads(d.read_text())["headline"] if d.exists() else {}
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--prefix", default="s")
    ap.add_argument("--extra", default="f_ds1d_s_mel24_8s", help="比較に含める既存 run（カンマ区切り）")
    ap.add_argument("--ref", default=None, help="採用条件の比較対象 run（省略時は各ステージの記載に従い表示のみ）")
    ap.add_argument("--out", default="reports/speaker/experiments")
    args = ap.parse_args(argv)
    runs = sorted(p for p in Path(args.runs).iterdir() if p.is_dir() and (p.name.startswith(args.prefix) and "_" in p.name))
    runs = [Path(args.runs) / x for x in args.extra.split(",") if x] + [r for r in runs if r.name not in args.extra.split(",")]
    ref = load(Path(args.runs) / args.ref) if args.ref else None
    rows = []
    for r in runs:
        res = load(r)
        if res is None:
            continue
        cfg = yaml.safe_load((r / "config.yaml").read_text()) if (r / "config.yaml").exists() else {}
        h = res["headline"]
        g = groups(res)
        worst_g = min(g, key=g.get) if g else None
        ts = json.loads((r / "train_summary.json").read_text()) if (r / "train_summary.json").exists() else {}
        dec = res["decision"]
        rows.append({"run": r.name, "note": cfg.get("note", ""), **{k: h.get(k) for k in KEYS}, "score": score(h),
                     **{k: dec.get(k) for k in DKEYS},
                     "worst_group": f"{worst_g} {g[worst_g]:.3f}" if worst_g else "", "params": ts.get("params"),
                     "violations": check(res, ref) if ref and r.name != args.ref else []})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out + ".json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    head = ["run", "cov@risk1", "cov@risk2", "cov@risk5", "cov@risk2 雑音 SNR10", "ja→他@risk2", "他→ja@risk2", "未知言語受理@risk2", "誤確定した話者",
            "区間F1(強制)", "score(窓)", "F1 3s", "F1 8s", "話者平均 8s", "下位10% 3s", "下位10% 8s", "F1 8s SNR5",
            "最悪の言語×性別（話者平均 8s）", "条件違反" + (f"（対 {args.ref}）" if args.ref else ""), "内容"]
    lines = ["# 話者汎化実験（新 dev のみ・自動生成: python -m lid.spk_report）", "",
             "cov@riskX: 10 秒区間・3 秒窓・確率平均で、誤った確定の割合 ≤ X% となる閾値での判定確定率（主指標は cov@risk2）。",
             "ja→他 / 他→ja / 未知言語受理: その動作点での誤確定の割合。誤確定した話者: その動作点で 1 回でも誤った言語を確定した話者の割合。",
             "score(窓) = mean(Macro F1 3 秒, Macro F1 8 秒, 話者平均正解率 8 秒, 下位 10% 話者の正解率 8 秒)。", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for x in rows:
        f = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        lines.append("| " + " | ".join([x["run"], f(x["coverage@risk1"]), f(x["coverage@risk2"]), f(x["coverage@risk5"]), f(x["coverage@risk2_snr10"]),
                                         f(x["ja_to_other@risk2"]), f(x["other_to_ja@risk2"]), f(x["unseen_accept@risk2"]),
                                         f(x["spk_speakers_with_wrong_decision@risk2"]), f(x["macro_f1_forced"]), f(x["score"]),
                                         f(x["f1_3s"]), f(x["f1_8s"]), f(x["spk_mean_8s"]), f(x["spk_bottom10_3s"]), f(x["spk_bottom10_8s"]),
                                         f(x["f1_8s_snr5"]), x["worst_group"], "; ".join(x["violations"]) or "-", x["note"]]) + " |")
    Path(args.out + ".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
