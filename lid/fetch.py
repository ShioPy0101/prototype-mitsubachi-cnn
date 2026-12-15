"""Google FLEURS の取得スクリプト。

- リビジョンは configs/data.yaml の `revision` で固定する。
- FLEURS 既存の train / dev / test 分割をそのまま使う（dev = validation）。
- 音声 tar.gz を HTTP ストリーミングで読み、必要な件数だけ wav を展開する。
  展開済み wav とマニフェストがキャッシュとなり、再実行時は不足分のみ取得する。

使い方:
    python -m lid.fetch --config configs/data.yaml [--langs ja_jp,en_us] [--splits train,dev]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import yaml

HF_BASE = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/data/{lang}/{path}"
SPLITS = ("train", "dev", "test")
csv.field_size_limit(sys.maxsize)


def lang_plan(cfg: dict) -> dict[str, dict[str, int | None]]:
    """言語ごとに {split: max_count} を返す。0 は取得しない。"""
    plan: dict[str, dict[str, int | None]] = {}
    for group in ("targets", "unknown_train", "unknown_heldout"):
        limits = cfg["max_per_split"][group]
        for lang in cfg.get(group, []) or []:
            plan[lang] = {s: limits.get(s) for s in SPLITS}
    return plan


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "mitsubachi-lid-fetch/0.1"})
    return urllib.request.urlopen(req, timeout=60)


def read_tsv(cfg: dict, lang: str, split: str, root: Path) -> list[dict]:
    path = root / lang / f"{split}.tsv"
    if not path.exists():
        url = HF_BASE.format(dataset=cfg["dataset"], revision=cfg["revision"], lang=lang, path=f"{split}.tsv")
        path.parent.mkdir(parents=True, exist_ok=True)
        with _open(url) as r:
            data = r.read()
        path.write_bytes(data)
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        for rec in csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE):
            if len(rec) < 7:
                continue
            rows.append({"id": rec[0], "file": rec[1], "num_samples": int(rec[5]), "gender": rec[6]})
    return rows


def fetch_split(cfg: dict, lang: str, split: str, limit: int | None, root: Path, retries: int = 5) -> int:
    if limit == 0:
        return 0
    rows = read_tsv(cfg, lang, split, root)
    by_file = {r["file"]: r for r in rows}
    want = len(by_file) if limit is None else min(limit, len(by_file))
    manifest = root / lang / f"{split}.jsonl"
    wav_dir = root / lang / split
    if manifest.exists():
        existing = [json.loads(line) for line in manifest.read_text().splitlines() if line.strip()]
        if len(existing) >= want:  # 件数の絞り込みは前処理側で行う（選択は tar 順で決定的）
            print(f"[cache] {lang}/{split}: {want} files")
            return want
    wav_dir.mkdir(parents=True, exist_ok=True)
    url = HF_BASE.format(dataset=cfg["dataset"], revision=cfg["revision"], lang=lang, path=f"audio/{split}.tar.gz")
    for attempt in range(retries):
        selected: list[dict] = []
        try:
            t0 = time.time()
            with _open(url) as resp, tarfile.open(fileobj=resp, mode="r|gz") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    name = Path(member.name).name
                    if name not in by_file:
                        continue
                    out = wav_dir / name
                    if out.exists() and out.stat().st_size == member.size:
                        pass  # キャッシュ済み（tar は順次読みなので読み飛ばすだけ）
                    else:
                        data = tar.extractfile(member).read()  # type: ignore[union-attr]
                        tmp = out.with_suffix(".part")
                        tmp.write_bytes(data)
                        tmp.replace(out)
                    selected.append({**by_file[name], "path": str(out.relative_to(root))})
                    if len(selected) >= want:
                        break
            break
        except Exception as e:  # noqa: BLE001 ネットワーク断は再試行
            print(f"[retry {attempt + 1}/{retries}] {lang}/{split}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    else:
        raise RuntimeError(f"failed to fetch {lang}/{split}")
    manifest.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
    print(f"[fetch] {lang}/{split}: {len(selected)} files ({time.time() - t0:.0f}s)")
    return len(selected)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--root", default="data/raw/fleurs")
    ap.add_argument("--langs", default=None, help="カンマ区切り。省略時は設定ファイルの全言語")
    ap.add_argument("--splits", default=",".join(SPLITS))
    ap.add_argument("--max-per-split", type=int, default=None, help="設定ファイルの件数を上書き")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    root = Path(args.root)
    plan = lang_plan(cfg)
    langs = args.langs.split(",") if args.langs else list(plan)
    meta = {"dataset": cfg["dataset"], "revision": cfg["revision"], "license": "CC-BY-4.0"}
    root.mkdir(parents=True, exist_ok=True)
    (root / "SOURCE.json").write_text(json.dumps(meta, indent=2))
    for lang in langs:
        for split in args.splits.split(","):
            limit = plan.get(lang, {}).get(split)
            if args.max_per_split is not None and limit != 0:
                limit = args.max_per_split if limit is None else min(limit, args.max_per_split)
            fetch_split(cfg, lang, split, limit, root)


if __name__ == "__main__":
    main()
