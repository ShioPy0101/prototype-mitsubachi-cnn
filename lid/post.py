"""学習済み run の後処理を一括実行する: ONNX/lidw 変換 → dev 評価（入力長・ノイズ・未知言語）。

    python -m lid.post runs/a_ds1d_s [runs/...]   （完了済みはスキップ）
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def main(argv=None):
    for r in map(Path, argv if argv is not None else sys.argv[1:]):
        if not (r / "train_summary.json").exists():
            print(f"[skip: 学習未完了] {r}")
            continue
        if not (Path("artifacts") / r.name / "export_report.json").exists():
            subprocess.run([sys.executable, "-m", "lid.export", "--run", str(r)], check=True, stdout=subprocess.DEVNULL,
                           stderr=subprocess.DEVNULL)
        if not (r / "eval_dev_best_pt.json").exists():
            # 学習と GPU を取り合うと WSL では共有メモリへ溢れて双方が極端に遅くなるため、評価は CPU で行う
            subprocess.run([sys.executable, "-m", "lid.evaluate", "--run", str(r), "--split", "dev", "--device", "cpu"], check=True)
        print(f"[done] {r}")


if __name__ == "__main__":
    main()
