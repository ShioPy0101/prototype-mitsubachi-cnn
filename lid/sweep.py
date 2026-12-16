"""設定ファイルに列挙した学習を順に実行する（完了済みは飛ばす）。

    python -m lid.sweep configs/sweep/stage_a.yaml [--only name1,name2] [--dry]

runs の値で model に別 run 名を書くと、その run の model 定義を参照する。
"""

from __future__ import annotations

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml

from .models import build_model, count_params, profile
from .train import apply_overrides


def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else copy.deepcopy(v)
    return out


def expand(sweep: dict, base: dict) -> dict[str, dict]:
    runs = {}
    raw = sweep["runs"]
    for name, diff in raw.items():
        diff = copy.deepcopy(diff)
        m = diff.get("model")
        if isinstance(m, str) and m in raw:
            diff["model"] = copy.deepcopy(raw[m]["model"])
        common = {k: v for k, v in sweep.get("common", {}).items() if not k.startswith("ds")}  # YAML アンカー定義用キーを除外
        runs[name] = deep_merge(deep_merge(base, common), diff)
    return runs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("sweep")
    ap.add_argument("--base", default="configs/train/base.yaml")
    ap.add_argument("--only", default=None)
    ap.add_argument("--dry", action="store_true", help="パラメータ数・MACs を表示するだけ")
    ap.add_argument("--post", default=None, help="各 run の学習後に実行するモジュール（例: lid.eval_speaker。引数 --run runs/<name>）")
    args = ap.parse_args(argv)
    base = yaml.safe_load(Path(args.base).read_text())
    sweep = yaml.safe_load(Path(args.sweep).read_text())
    runs = expand(sweep, base)
    only = set(args.only.split(",")) if args.only else None
    for name, cfg in runs.items():
        if only and name not in only:
            continue
        if args.dry:
            n_mels = (cfg.get("features") or {}).get("n_mels", 40) if isinstance(cfg.get("features"), dict) else 40
            frames = int(cfg["crop_sec"] * 100) - 2
            m = build_model(cfg, 5, n_mels)
            p = profile(m, (1, n_mels, frames))
            print(f"{name:22s} params={count_params(m):7d} MACs={p['macs'] / 1e6:7.2f}M "
                  f"peak_act={p['peak_activation_bytes'] / 1024:7.1f}KB RF={p['receptive_field_frames']}")
            continue
        run = Path("runs") / name
        if (run / "train_summary.json").exists():
            print(f"[skip] {name}")
            if args.post:
                subprocess.run([sys.executable, "-u", "-m", args.post, "--run", str(run)], check=False)
            continue
        cfg_path = Path("runs") / f"_{name}.yaml"
        cfg_path.parent.mkdir(exist_ok=True)
        cfg_path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
        cmd = [sys.executable, "-u", "-m", "lid.train", "--config", str(cfg_path), "--name", name]
        if (run / "last.pt").exists():
            cmd = [sys.executable, "-u", "-m", "lid.train", "--name", name, "--resume"]
        with open(Path("runs") / f"{name}.log", "a") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        cfg_path.unlink(missing_ok=True)
        if args.post and (run / "train_summary.json").exists():
            with open(Path("runs") / f"{name}.log", "a") as log:
                subprocess.run([sys.executable, "-u", "-m", args.post, "--run", str(run)], stdout=log, stderr=subprocess.STDOUT, check=False)


if __name__ == "__main__":
    main()
