"""話者汎化実験の各 run の後処理: 話者単位の評価（lid.eval_speaker）と音声区間の言語判定の評価（lid.eval_decision）。dev のみ。

    python -m lid.post_spk --run runs/<name>
"""

from __future__ import annotations

import argparse
import subprocess
import sys


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    args = ap.parse_args(argv)
    for mod in ("lid.eval_speaker", "lid.eval_decision"):
        subprocess.run([sys.executable, "-u", "-m", mod, "--run", args.run], check=False)


if __name__ == "__main__":
    main()
