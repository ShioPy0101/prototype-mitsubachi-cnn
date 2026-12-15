"""実測結果の集計とパレートフロンティアの算出（reports/ に Markdown と JSON を出力）。

入力（存在するものだけ使う）:
  runs/<name>/train_summary.json           学習結果（dev のみ）
  artifacts/<name>/export_report.json      形式別の容量・dev 精度
  runs/<name>/eval_dev_*.json              dev 評価（入力長・ノイズ別）
  reports/browser/bench_*.json             ブラウザ実測
  reports/boundary/tune_<name>_dev.json    境界検出（dev 合成データ）

パレート判定（dev のみ）: 精度 = dev Macro F1（大きいほど良い）に対し、
  コスト = (パラメータ数, 音声 1 秒あたり MACs) → 他の候補に精度・両コストで劣る候補を除外する。
  共有畳み込み推論（stream）では推論コストが窓数ではなく音声長に比例するため、コストは「1 窓の MACs / 窓秒数」で比較する
  （窓が長いモデルほど 1 窓の MACs は大きいが、音声 1 秒あたりは同じ）。

使い方:
    python -m lid.report [--prefix a_,b_,c_]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def pareto(rows: list[dict], acc: str, costs: list[str]) -> set[str]:
    front = set()
    for r in rows:
        if r.get(acc) is None:
            continue
        dominated = False
        for o in rows:
            if o is r or o.get(acc) is None:
                continue
            if o[acc] >= r[acc] and all(o[c] <= r[c] for c in costs) and (o[acc] > r[acc] or any(o[c] < r[c] for c in costs)):
                dominated = True
                break
        if not dominated:
            front.add(r["name"])
    return front


def describe(mc: dict) -> str:
    if not mc:
        return "-"
    blocks = mc.get("blocks", [])
    chans = [b[0] for b in blocks]
    dil = [b[2] if len(b) > 2 else 1 for b in blocks]
    s = f"{mc['arch']} stem{mc['stem']['ch']} k{mc.get('kernel', 3)} ch{min(chans)}-{max(chans)} x{len(blocks)}"
    if max(dil) > 1:
        s += f" dil{max(dil)}"
    s += f" {mc.get('pool', 'avg')}"
    if mc.get("head_hidden"):
        s += f" h{mc['head_hidden']}"
    return s


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="a_,b_,c_,d_,f_")
    ap.add_argument("--out", default="reports")
    args = ap.parse_args(argv)
    prefixes = tuple(args.prefix.split(","))
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    rows = []
    for d in sorted(Path("runs").iterdir()):
        if not d.is_dir() or not d.name.startswith(prefixes):
            continue
        ts = load(d / "train_summary.json")
        if not ts:
            continue
        r = {"name": d.name, "arch": describe(ts.get("model_cfg")), "crop_sec": ts["crop_sec"], "n_mels": ts.get("n_mels", 40),
             "params": ts["params"], "macs": ts["macs"], "macs_per_sec": round(ts["macs"] / ts["crop_sec"]), "peak_act_kb": round(ts.get("peak_activation_bytes", 0) / 1024, 1),
             "rf_frames": ts.get("receptive_field_frames"), "teacher": ts.get("teacher"), "aug": ts.get("aug"),
             "dev_f1": ts["val"]["macro_f1"], "dev_acc": ts["val"]["accuracy"], "best_epoch": ts["best_epoch"]}
        ex = load(Path("artifacts") / d.name / "export_report.json")
        if ex:
            f = ex["formats"]
            r["lidw_int8_bytes"] = f["lidw_int8"]["bytes"]
            r["lidw_int8_dev_f1"] = f["lidw_int8"]["dev"]["macro_f1"]
            r["onnx_int8_bytes"] = f["onnx_int8"]["bytes"]
            r["onnx_int8_dev_f1"] = f["onnx_int8"]["dev"]["macro_f1"]
            r["onnx_fp32_bytes"] = f["onnx_fp32"]["bytes"]
        ev = load(d / "eval_dev_best_pt.json")
        if ev:
            L = ev["lengths"].get(f"{ts['crop_sec']:g}s")
            if L:
                r["dev_utt_acc"] = L["utterance"]["accuracy"]
            if "3s" in ev["lengths"]:
                r["dev_f1_3s"] = ev["lengths"]["3s"]["crop"]["macro_f1"]
                for k, v in L.get("noisy", {}).items():
                    r[f"dev_{k}_f1"] = v["macro_f1"]
                if L.get("heldout"):
                    r["heldout_as_target@0.5"] = next(x["misclassified_as_target"] for x in L["heldout"] if x["threshold"] == 0.5)
        bt = load(Path("reports/boundary") / f"tune_{d.name}_dev.json")
        if bt:
            for m, v in bt["methods"].items():
                r[f"boundary_{m}_f1_1s"] = v["best"]["f1_1s_mean"]
                r[f"boundary_{m}_f1_2s"] = v["best"].get("f1_2s_mean")
                r[f"boundary_{m}_obj"] = v["best"].get("objective")
        rows.append(r)
    front = pareto(rows, "dev_f1", ["params", "macs_per_sec"])
    front_b = pareto([r for r in rows if r.get("boundary_stream_obj") is not None], "boundary_stream_obj",
                     ["params", "macs_per_sec"])
    for r in rows:
        r["pareto"] = r["name"] in front
        r["pareto_boundary"] = r["name"] in front_b
    (out / "experiments.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))

    cols = [("name", "run"), ("arch", "構成"), ("crop_sec", "入力秒"), ("n_mels", "Mel"), ("params", "params"),
            ("macs", "MACs/窓"), ("macs_per_sec", "MACs/音声秒"), ("peak_act_kb", "活性KB"), ("rf_frames", "受容野"),
            ("dev_f1", "dev F1"), ("dev_f1_3s", "dev F1(3秒窓)"), ("dev_utt_acc", "dev 発話Acc"), ("dev_snr5_f1", "dev F1@SNR5"),
            ("heldout_as_target@0.5", "未学習言語→対象言語誤り"), ("lidw_int8_bytes", "lidw int8 B"),
            ("lidw_int8_dev_f1", "int8 dev F1"), ("boundary_overlap_f1_1s", "境界F1@1s 重複窓"),
            ("boundary_stream_f1_1s", "境界F1@1s 共有畳み込み"), ("boundary_stream_f1_2s", "境界F1@2s 共有畳み込み"), ("pareto", "パレート(F1)"), ("pareto_boundary", "パレート(境界)")]
    lines = ["# 比較実験（dev のみ。test は未使用）", "",
             "自動生成: `python -m lid.report`。MACs は Conv/Linear の積和数、活性KB はバッチ 1・FP32 の隣接層入出力の最大。",
             "dev F1 は学習時の窓長での dev クロップの Macro F1（5 クラス）。境界 F1 は dev 合成連続音声（クリーン・ノイズ平均、許容 1 秒）で",
             "パラメータを調整した最良値。学習は各 15 エポック・単一シード（同条件の差 ±0.01〜0.02 程度は誤差の範囲）。",
             "パレート(F1) = dev F1 に対しパラメータ数・音声 1 秒あたり MACs の両方で他候補に支配されないもの。"
             "パレート(境界) は境界検出の調整目的関数（F1@1s と F1@2s の平均, 共有畳み込み）について同様。", "",
             "| " + " | ".join(c[1] for c in cols) + " |", "|" + "---|" * len(cols)]
    for r in sorted(rows, key=lambda r: r["macs_per_sec"]):
        vals = []
        for k, _ in cols:
            v = r.get(k)
            if k in ("macs", "macs_per_sec"):
                v = f"{v / 1e6:.2f}M"
            elif k in ("pareto", "pareto_boundary"):
                v = "★" if v else ""
            elif v is None:
                v = "-"
            elif isinstance(v, float):
                v = f"{v:.4g}"
            elif isinstance(v, int) and k == "params":
                v = f"{v:,}"
            vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    (out / "experiments.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
