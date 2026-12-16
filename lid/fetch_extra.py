"""話者汎化用の追加データの取得（configs/data_extra.yaml）。

- Common Voice 17.0（CC0）: 言語・分割ごとの mp3 tar と TSV をリビジョン固定で取得し展開する。
  data/raw/cv17/<lang>/<cv split>.tsv と data/raw/cv17/<lang>/clips/*.mp3
- Zeroth-Korean（CC BY 4.0）: OpenSLR の tar.gz（10 GB）はこの環境から 0.2 MB/s と遅いため、同じデータの HF Parquet 版
  （kresnik/zeroth_korean, 16 kHz, speaker_id 付き）をリビジョン固定で取得する。性別の情報は含まれない。
  data/raw/zeroth/{train,test}/<speaker>/*.flac

再実行すると取得済みのファイルは読み飛ばす。

使い方:
    python -m lid.fetch_extra [--only cv|zeroth] [--langs ja_jp,ko_kr]
"""

from __future__ import annotations

import argparse
import json
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

import yaml

CV_BASE = "https://huggingface.co/datasets/{dataset}/resolve/{revision}/{path}"
CV_TREE = "https://huggingface.co/api/datasets/{dataset}/tree/{revision}/{path}"


def _open(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "lid-fetch/0.1"})
    return urllib.request.urlopen(req, timeout=120)


def _retry(fn, what: str, retries: int = 5):
    for attempt in range(retries):
        try:
            return fn()
        except Exception as e:  # noqa: BLE001 ネットワーク断は再試行
            print(f"[retry {attempt + 1}/{retries}] {what}: {e}", file=sys.stderr)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed: {what}")


def fetch_cv(cfg: dict, root: Path, langs: list[str] | None):
    cv = cfg["common_voice"]
    root.mkdir(parents=True, exist_ok=True)
    (root / "SOURCE.json").write_text(json.dumps({k: cv[k] for k in ("dataset", "revision", "license")}, indent=2))
    for lang, spec in cv["langs"].items():
        if langs and lang not in langs:
            continue
        code = spec["cv"]
        d = root / lang
        clips = d / "clips"
        clips.mkdir(parents=True, exist_ok=True)
        for split in spec["splits"]:
            tsv = d / f"{split}.tsv"
            if not tsv.exists():
                url = CV_BASE.format(dataset=cv["dataset"], revision=cv["revision"], path=f"transcript/{code}/{split}.tsv")
                tsv.write_bytes(_retry(lambda: _open(url).read(), url))
            done = d / f".{split}.done"
            if done.exists():
                print(f"[cache] cv {lang}/{split}")
                continue
            tree = CV_TREE.format(dataset=cv["dataset"], revision=cv["revision"], path=f"audio/{code}/{split}")
            shards = [x["path"] for x in json.loads(_retry(lambda: _open(tree).read(), tree))]
            for shard in shards:
                url = CV_BASE.format(dataset=cv["dataset"], revision=cv["revision"], path=shard)

                def run():
                    t0, n = time.time(), 0
                    with _open(url) as resp, tarfile.open(fileobj=resp, mode="r|*") as tar:
                        for m in tar:
                            if not m.isfile() or not m.name.endswith(".mp3"):
                                continue
                            out = clips / Path(m.name).name
                            if not (out.exists() and out.stat().st_size == m.size):
                                tmp = out.with_suffix(".part")
                                tmp.write_bytes(tar.extractfile(m).read())  # type: ignore[union-attr]
                                tmp.replace(out)
                            n += 1
                    print(f"[fetch] cv {lang}/{split} {Path(shard).name}: {n} clips ({time.time() - t0:.0f}s)")

                _retry(run, url)
            done.touch()


def fetch_zeroth(cfg: dict, root: Path):
    """HF の Parquet 版（音声 16 kHz flac 埋め込み, speaker_id 付き）を取得し、話者ごとの flac に展開する。"""
    import pyarrow.parquet as pq

    z = cfg["zeroth"]
    root.mkdir(parents=True, exist_ok=True)
    if (root / ".done").exists():
        print("[cache] zeroth")
        return
    (root / "SOURCE.json").write_text(json.dumps({k: z[k] for k in ("dataset", "revision", "license", "origin")}, indent=2))
    tree = CV_TREE.format(dataset=z["dataset"], revision=z["revision"], path="data")
    files = [x["path"] for x in json.loads(_retry(lambda: _open(tree).read(), tree)) if x["path"].endswith(".parquet")]
    pq_dir = root / "parquet"
    pq_dir.mkdir(exist_ok=True)
    n = 0
    for f in files:
        local = pq_dir / Path(f).name
        if not local.exists():
            url = CV_BASE.format(dataset=z["dataset"], revision=z["revision"], path=f)

            def dl():
                tmp = local.with_suffix(".part")
                with _open(url) as r, tmp.open("wb") as w:
                    while chunk := r.read(1 << 22):
                        w.write(chunk)
                tmp.replace(local)

            _retry(dl, url)
        split = "test" if Path(f).name.startswith("test") else "train"
        t = pq.read_table(local, columns=["id", "speaker_id", "audio"])
        for uid, spk, audio in zip(t["id"].to_pylist(), t["speaker_id"].to_pylist(), t["audio"].to_pylist()):
            out = root / split / str(spk) / f"{uid}.flac"
            out.parent.mkdir(parents=True, exist_ok=True)
            if not out.exists():
                out.write_bytes(audio["bytes"])
            n += 1
        print(f"[fetch] zeroth {f}: total {n}")
    (root / ".done").touch()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data_extra.yaml")
    ap.add_argument("--only", choices=["cv", "zeroth"], default=None)
    ap.add_argument("--langs", default=None)
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    if args.only in (None, "cv"):
        fetch_cv(cfg, Path("data/raw/cv17"), args.langs.split(",") if args.langs else None)
    if args.only in (None, "zeroth"):
        fetch_zeroth(cfg, Path("data/raw/zeroth"))


if __name__ == "__main__":
    main()
