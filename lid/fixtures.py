"""Python ↔ TypeScript パリティテスト用フィクスチャを生成する（web/test/fixtures/）。

同じ音声（float32 生データ）について Python 側で以下を計算して保存し、web/test/parity.test.ts が
TypeScript 実装の結果と比較する。
  - 正規化済み log-mel 特徴量・フレームエネルギー
  - 固定窓ごとの ONNX INT8 ロジット、lidw 参照実装のロジット
  - 共有畳み込み推論（stream）の窓ロジット（lidw int8 重み）
  - 境界検出の結果（fixed / overlap / twostage / stream）

音声は FLEURS dev（CC-BY 4.0）の発話を連結したもの（学習データではない）と、合成信号。

使い方:
    python -m lid.fixtures --model web/public/models/<name>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .audio import load_audio
from .boundary import BoundaryParams, frame_energy_db, segment
from .eval_boundary import pad_to_window
from .export import read_lidw, run_ops
from .features import FeatureConfig, logmel_np
from .metrics import softmax
from .stream import StreamClassifier, StreamNet


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--synth", default="data/synth/dev")
    ap.add_argument("--out", default="web/test/fixtures")
    args = ap.parse_args(argv)
    model = Path(args.model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fcfg = FeatureConfig.load(model / "features.json")
    labels = json.loads((model / "labels.json").read_text())
    rep = json.loads((model / "export_report.json").read_text())
    win = rep["frames"]
    sess = {f: ort.InferenceSession(str(model / f"model.{f}.onnx"), providers=["CPUExecutionProvider"]) for f in ("int8",)}
    lidw_ops = {wd: read_lidw(model / f) for wd, f in (("int8", "model.lidw"), ("fp16", "model.fp16.lidw"), ("fp32", "model.fp32.lidw")) if (model / f).exists()}

    rng = np.random.default_rng(0)
    t = np.arange(16000 * 5) / 16000
    synthetic = (0.3 * np.sin(2 * np.pi * (200 + 300 * t) * t) + 0.05 * rng.standard_normal(len(t))).astype(np.float32)
    synthetic[16000:24000] = 0.0  # 無音区間
    items = json.loads((Path(args.synth) / "labels.json").read_text())["items"]
    speech = load_audio(Path(args.synth) / f"{items[0]['id']}_clean.wav")[: 16000 * 40]
    cases = {"synthetic": synthetic, "speech": speech}
    params = {
        "fixed": BoundaryParams(method="fixed", switch_penalty=1.0, min_segment_sec=2.0, conf_threshold=0.4),
        "overlap": BoundaryParams(method="overlap", hop_sec=0.5, switch_penalty=2.0, min_segment_sec=2.0, conf_threshold=0.4),
        "twostage": BoundaryParams(method="twostage", switch_penalty=1.0, min_segment_sec=2.0, conf_threshold=0.4),
        "stream": BoundaryParams(method="stream", hop_sec=0.24, switch_penalty=2.0, min_segment_sec=2.0, conf_threshold=0.4,
                                 refine_sec=3.0),
        "stream_win2": BoundaryParams(method="stream", hop_sec=0.24, switch_penalty=2.0, min_segment_sec=2.0, conf_threshold=0.4,
                                      win_sec=2.0),
        "overlap_win2": BoundaryParams(method="overlap", hop_sec=0.5, switch_penalty=2.0, min_segment_sec=2.0, conf_threshold=0.4,
                                       win_sec=2.0),
    }
    stream_net = StreamNet(lidw_ops["int8"], win)
    manifest = {"model": str(model), "labels": labels, "frames": win, "cases": {}}
    for name, wave in cases.items():
        wave = pad_to_window(wave.astype(np.float32), fcfg, win)
        wave.astype("<f4").tofile(out / f"{name}.f32")
        feats = logmel_np(wave, fcfg)
        db = frame_energy_db(wave)
        feats.astype("<f4").tofile(out / f"{name}.feats.f32")
        db.astype("<f4").tofile(out / f"{name}.db.f32")
        starts = list(range(0, feats.shape[1] - win + 1, win))
        x = np.stack([feats[:, s : s + win] for s in starts])[:, None]
        logits = {f: s.run(None, {"features": x})[0].tolist() for f, s in sess.items()}
        for wd, o in lidw_ops.items():
            logits[f"lidw_{wd}"] = run_ops(o, x).tolist()
        stream_starts = list(range(0, feats.shape[1] - win + 1, 24))
        logits["stream_int8"] = stream_net.window_logits(stream_net.frame_features(feats), stream_starts).tolist()
        seg = {}
        for pname, p in params.items():
            if p.method == "stream":
                fn = StreamClassifier(stream_net, softmax)
            else:
                fn = lambda xb: softmax(sess["int8"].run(None, {"features": xb[:, None].astype(np.float32)})[0])  # noqa: E731
            r = segment(feats, db, win, fn, len(labels), p)
            seg[pname] = {"params": p.to_dict(), "segments": r["segments"], "boundaries": r["boundaries"],
                          "n_inferences": r["n_inferences"]}
        manifest["cases"][name] = {"samples": len(wave), "mels": feats.shape[0], "frames": feats.shape[1],
                                   "window_starts": starts, "stream_starts": stream_starts, "logits": logits, "segment": seg}
    # 音声区間の言語判定（lid.decision）: ランダムな窓確率・発話割合とパラメータの組み合わせ
    from .decision import DecisionParams, decide, segment_scores

    rng = np.random.default_rng(5)
    unk = labels.index("unknown")
    dcases = []
    for k in range(60):
        n = int(rng.integers(1, 12))
        pr = rng.dirichlet(np.full(len(labels), float(rng.choice([0.3, 1.0, 3.0]))), size=n)
        sp = rng.uniform(0, 1, size=n).round(3)
        dp = DecisionParams(method=["majority", "weighted", "mean"][k % 3], threshold=float(rng.choice([0.0, 0.5, 0.7])),
                            min_agree=float(rng.choice([0.0, 0.6])), min_windows=int(rng.choice([1, 2])), min_speech=0.5,
                            tiers=((1, 0.9), (4, 0.6), (8, 0.4)) if k % 4 == 0 else ())
        c, conf, agree, nw = segment_scores(pr, sp, dp.method, dp.min_speech)
        dcases.append({"probs": pr.tolist(), "speech": sp.tolist(), "params": {**dp.__dict__, "tiers": [list(t) for t in dp.tiers]}, "label": decide(c, conf, agree, nw, unk, dp),
                       "top": c, "conf": conf, "agree": agree, "n_windows": nw})
    manifest["decision"] = {"unknown": unk, "cases": dcases}
    (out / "manifest.json").write_text(json.dumps(manifest))
    # ブラウザベンチマーク用の音声（dev 合成音声 1 本の全体, float32）
    bench = Path("web/public/bench")
    bench.mkdir(parents=True, exist_ok=True)
    load_audio(Path(args.synth) / f"{items[0]['id']}_clean.wav").astype("<f4").tofile(bench / "sample.f32")
    (out / "README.md").write_text(
        "# パリティテスト用フィクスチャ\n\n`python -m lid.fixtures` で生成。`speech.f32` は Google FLEURS "
        "(CC-BY 4.0, https://huggingface.co/datasets/google/fleurs) の dev 分割の発話を連結した合成音声の一部。\n")
    print("saved", out)


if __name__ == "__main__":
    main()
