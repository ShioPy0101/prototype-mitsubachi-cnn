"""言語境界検出の評価（合成連続音声）。

  - 分割位置の平均絶対誤差（許容 1 秒以内で対応付いたもの）
  - 許容誤差 0.25 / 0.5 / 1 / 2 秒ごとの Precision / Recall / F1
  - 過剰分割数（対応のない予測境界）・検出漏れ数（対応のない正解境界）
  - 短い他言語混入位置での誤分割数
  - 発話区間の言語ラベル正解率（フレーム単位）
  - 音声 1 秒あたりの推論回数

--tune: dev 合成データでパラメータをグリッド探索し、F1@1s が最大の設定を保存する
既定は dev。test 合成データは --params で確定済みパラメータを渡して最終報告にのみ使う。

使い方:
    python -m lid.eval_boundary --model artifacts/tiny_2s --split dev --tune
    python -m lid.eval_boundary --model artifacts/tiny_2s --split test --params reports/boundary/params_tiny_2s.json
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import load_audio
from .boundary import HOP_SEC, BoundaryParams, frame_energy_db, segment
from .features import FeatureConfig, logmel_np
from .export import read_lidw
from .metrics import softmax
from .stream import StreamClassifier, StreamNet

TOLS = [0.25, 0.5, 1.0, 2.0]


class OnnxClassifier:
    def __init__(self, model_dir: Path, fmt: str = "int8"):
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        self.sess = ort.InferenceSession(str(model_dir / f"model.{fmt}.onnx"), so, providers=["CPUExecutionProvider"])
        self.labels = json.loads((model_dir / "labels.json").read_text())
        self.fcfg = FeatureConfig.load(model_dir / "features.json")
        rep = json.loads((model_dir / "export_report.json").read_text())
        self.win_frames = rep["frames"]
        self.model_dir = model_dir
        self._stream: StreamClassifier | None = None
        self._stream_memo: dict = {}

    def bind(self, feats: np.ndarray, win_frames: int | None = None):
        """method=stream 用: 音声全体の畳み込みを 1 回計算した分類器（重みはブラウザ既定と同じ lidw int8）。"""
        key = (id(feats), win_frames)
        if key not in self._stream_memo:
            if self._stream is None:
                self._stream = StreamClassifier(StreamNet(read_lidw(self.model_dir / "model.lidw"), self.win_frames), softmax)
            self._stream_memo[key] = (feats, self._stream.bind(feats, win_frames))  # feats を保持して id の再利用を防ぐ
        return self._stream_memo[key][1]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = [self.sess.run(None, {"features": x[i : i + 256, None].astype(np.float32)})[0]
               for i in range(0, len(x), 256)]
        return softmax(np.concatenate(out))


def match(pred: list[float], gt: list[float], tol: float) -> list[tuple[int, int, float]]:
    pairs = sorted((abs(p - g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt) if abs(p - g) <= tol)
    used_p, used_g, out = set(), set(), []
    for d, i, j in pairs:
        if i not in used_p and j not in used_g:
            used_p.add(i)
            used_g.add(j)
            out.append((i, j, d))
    return out


def score_item(res: dict, item: dict, labels: list[str]) -> dict:
    pred = [b["frame"] * HOP_SEC for b in res["boundaries"]]
    gt = [b["time"] for b in item["boundaries"]]
    out = {"n_pred": len(pred), "n_gt": len(gt), "matched": {}}
    for tol in TOLS:
        out["matched"][tol] = len(match(pred, gt, tol))
    m1 = match(pred, gt, 1.0)
    out["abs_err"] = [d for _, _, d in m1]
    out["over"] = len(pred) - len(m1)
    out["miss"] = len(gt) - len(m1)
    out["insertion_splits"] = sum(any(ins["start"] - 0.5 <= p <= ins["end"] + 0.5 for p in pred) for ins in item["insertions"])
    # フレーム単位の言語ラベル正解率（ブロック内のみ）
    lab = np.full(res["n_frames"], -3)
    for s in res["segments"]:
        lab[s["start"] : s["end"]] = s["label"]
    ok = tot = 0
    for b in item["blocks"]:
        a, e = int(b["start"] / HOP_SEC), min(res["n_frames"], int(b["end"] / HOP_SEC))
        ok += int((lab[a:e] == labels.index(b["lang"])).sum())
        tot += max(0, e - a)
    out["frame_ok"], out["frame_tot"] = ok, tot
    return out


def aggregate(scores: list[dict], dur: float, n_inf: int) -> dict:
    n_pred = sum(s["n_pred"] for s in scores)
    n_gt = sum(s["n_gt"] for s in scores)
    res = {"n_files": len(scores), "n_gt": n_gt, "n_pred": n_pred, "by_tol": {}}
    for tol in TOLS:
        m = sum(s["matched"][tol] for s in scores)
        p = m / n_pred if n_pred else 0.0
        r = m / n_gt if n_gt else 0.0
        res["by_tol"][f"{tol:g}s"] = {"precision": round(p, 4), "recall": round(r, 4),
                                      "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0}
    errs = [e for s in scores for e in s["abs_err"]]
    res["mae_sec"] = round(float(np.mean(errs)), 4) if errs else None
    res["over_splits"] = sum(s["over"] for s in scores)
    res["misses"] = sum(s["miss"] for s in scores)
    res["insertion_splits"] = sum(s["insertion_splits"] for s in scores)
    res["frame_label_accuracy"] = round(sum(s["frame_ok"] for s in scores) / max(1, sum(s["frame_tot"] for s in scores)), 4)
    res["inferences_per_audio_sec"] = round(n_inf / dur, 3)
    return res


def pad_to_window(w: np.ndarray, fcfg: FeatureConfig, win_frames: int) -> np.ndarray:
    """窓長より短い音声は末尾を無音で埋める（web/src/pipeline.ts と同じ）。"""
    n = fcfg.samples_for_frames(win_frames)
    return np.pad(w, (0, n - len(w))) if len(w) < n else w


def prepare_inputs(split_dir: Path, items: list[dict], cond: str, fcfg: FeatureConfig, win_frames: int = 0):
    data = []
    for it in items:
        w = pad_to_window(load_audio(split_dir / f"{it['id']}_{cond}.wav"), fcfg, win_frames)
        data.append((logmel_np(w, fcfg), frame_energy_db(w), it))
    return data


def run(data, clf: OnnxClassifier, p: BoundaryParams, cache: dict | None = None):
    scores, n_inf, dur = [], 0, 0.0
    t0 = time.time()
    for feats, db, it in data:
        # 同じ窓の推論結果を探索間で再利用（stream は確率の定義が異なるので別キー）
        pc = cache.setdefault((it["id"], p.method == "stream", p.win_sec), {}) if cache is not None else None
        res = segment(feats, db, clf.win_frames, clf, len(clf.labels), p, prob_cache=pc)
        scores.append(score_item(res, it, clf.labels))
        n_inf += res["n_inferences"]
        dur += it["duration"]
    agg = aggregate(scores, dur, n_inf)
    agg["wall_sec"] = round(time.time() - t0, 2)
    return agg


GRID = {
    "fixed": {"win_sec": [4.0, 0.0], "switch_penalty": [0.0, 1.0, 2.0, 4.0], "min_segment_sec": [2.0, 4.0],
              "conf_threshold": [0.0, 0.5], "min_speech_ratio": [0.2]},
    "overlap": {"win_sec": [4.0, 0.0], "switch_penalty": [1.0, 2.0, 4.0], "min_segment_sec": [2.0, 4.0],
                "conf_threshold": [0.0, 0.5], "min_speech_ratio": [0.2], "hop_sec": [0.5, 1.0]},
    "stream": {"win_sec": [2.0, 3.0, 4.0, 0.0], "switch_penalty": [1.0, 2.0, 4.0, 6.0], "min_segment_sec": [2.0, 4.0],
               "conf_threshold": [0.0, 0.5], "min_speech_ratio": [0.2], "hop_sec": [0.24]},
    "twostage": {"win_sec": [4.0, 0.0], "switch_penalty": [0.0, 1.0, 2.0, 4.0], "min_segment_sec": [2.0, 4.0],
                 "conf_threshold": [0.0, 0.5], "min_speech_ratio": [0.2]},
}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="artifacts/<run> ディレクトリ")
    ap.add_argument("--format", default="int8", choices=["int8", "fp32"])
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--synth", default="data/synth")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--params", default=None, help="--tune で保存したパラメータ JSON")
    ap.add_argument("--out", default="reports/boundary")
    ap.add_argument("--methods", default=None, help="--tune で調整する方式（カンマ区切り。既存の params に追記）")
    args = ap.parse_args(argv)
    if args.split == "test" and args.tune:
        raise SystemExit("test 合成データでのパラメータ調整は禁止です（dev を使ってください）")
    model_dir = Path(args.model)
    clf = OnnxClassifier(model_dir, args.format)
    split_dir = Path(args.synth) / args.split
    items = json.loads((split_dir / "labels.json").read_text())["items"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = model_dir.name
    report = {"model": name, "format": args.format, "split": args.split, "methods": {}}
    if args.tune:
        data = prepare_inputs(split_dir, items, "clean", clf.fcfg, clf.win_frames)
        noisy = prepare_inputs(split_dir, items, "noisy", clf.fcfg, clf.win_frames)
        pf, tf = out / f"params_{name}.json", out / f"tune_{name}_dev.json"
        methods = args.methods.split(",") if args.methods else list(GRID)
        best_params = json.loads(pf.read_text()) if args.methods and pf.exists() else {}
        if args.methods and tf.exists():
            report = json.loads(tf.read_text())
        caches = ({}, {})
        for method in methods:
            grid = GRID[method]
            keys = list(grid)
            trials = []
            for vals in itertools.product(*grid.values()):
                p = BoundaryParams(method=method, **dict(zip(keys, vals)))
                a = run(data, clf, p, caches[0])
                b = run(noisy, clf, p, caches[1])
                # 調整の目的関数: 許容 1 秒と 2 秒の F1 の平均（クリーン・ノイズ平均）。1 秒だけだと位置の細かさに偏る
                f1 = (a["by_tol"]["1s"]["f1"] + b["by_tol"]["1s"]["f1"]) / 2
                f2 = (a["by_tol"]["2s"]["f1"] + b["by_tol"]["2s"]["f1"]) / 2
                trials.append({"params": dict(zip(keys, vals)), "objective": round((f1 + f2) / 2, 4), "f1_1s_mean": round(f1, 4),
                               "f1_2s_mean": round(f2, 4), "clean_f1_1s": a["by_tol"]["1s"]["f1"], "noisy_f1_1s": b["by_tol"]["1s"]["f1"],
                               "frame_acc_mean": round((a["frame_label_accuracy"] + b["frame_label_accuracy"]) / 2, 4)})
            trials.sort(key=lambda t: -t["objective"])
            best_params[method] = trials[0]["params"]
            report["methods"][method] = {"best": trials[0], "top5": trials[:5]}
            print(method, json.dumps(trials[0]))
        pf.write_text(json.dumps(best_params, indent=1))
        tf.write_text(json.dumps(report, indent=1))
        return
    params = json.loads(Path(args.params).read_text()) if args.params else {m: {} for m in GRID}
    for cond in ("clean", "noisy"):
        data = prepare_inputs(split_dir, items, cond, clf.fcfg, clf.win_frames)
        # 方式1 の平滑化なしベースライン
        variants = [("fixed_raw", BoundaryParams(method="fixed", switch_penalty=0.0, min_segment_sec=0.0, conf_threshold=0.0,
                                                 snap_radius_sec=0.0))]
        variants += [(m, BoundaryParams(method=m, **kw)) for m, kw in params.items()]
        for vname, p in variants:
            a = run(data, clf, p)
            a["params"] = p.to_dict()
            report["methods"].setdefault(vname, {})[cond] = a
            print(f"{name} {args.split} {cond} {vname}: F1@1s={a['by_tol']['1s']['f1']} MAE={a['mae_sec']} "
                  f"over={a['over_splits']} miss={a['misses']} ins={a['insertion_splits']} "
                  f"frameacc={a['frame_label_accuracy']} inf/s={a['inferences_per_audio_sec']}")
    (out / f"eval_{name}_{args.split}.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
