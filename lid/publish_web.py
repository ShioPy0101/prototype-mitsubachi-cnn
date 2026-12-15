"""学習済みモデルを検証用 Web アプリ (web/public/models/) に配置し、index.json を更新する。

使い方:
    python -m lid.publish_web artifacts/tiny_2s [artifacts/small_3s ...] [--label "Tiny 2s"]
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

FILES = ["features.json", "labels.json", "export_report.json", "model.int8.onnx", "model.fp16.onnx", "model.fp32.onnx",
         "model.lidw", "model.fp16.lidw", "model.fp32.lidw"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+")
    ap.add_argument("--dest", default="web/public/models")
    ap.add_argument("--params-dir", default="reports/boundary")
    ap.add_argument("--replace", action="store_true", help="index.json を作り直す")
    args = ap.parse_args(argv)
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    idx_path = dest / "index.json"
    index = [] if args.replace or not idx_path.exists() else json.loads(idx_path.read_text())
    for m in map(Path, args.models):
        out = dest / m.name
        out.mkdir(exist_ok=True)
        for f in FILES:
            shutil.copy(m / f, out / f)
        rep = json.loads((m / "export_report.json").read_text())
        entry = {"name": m.name,
                 "label": f"{m.name}（{rep['params']:,} params, {rep['macs'] / 1e6:.1f}M MACs, "
                          f"{rep['crop_sec']:g}秒窓, {rep['formats']['lidw_int8']['bytes'] / 1024:.0f} KB）"}
        pfile = Path(args.params_dir) / f"params_{m.name}.json"
        if pfile.exists():
            entry["recommended"] = json.loads(pfile.read_text())
        index = [e for e in index if e["name"] != m.name] + [entry]
    idx_path.write_text(json.dumps(index, indent=1, ensure_ascii=False))
    print(json.dumps(index, ensure_ascii=False))


if __name__ == "__main__":
    main()
