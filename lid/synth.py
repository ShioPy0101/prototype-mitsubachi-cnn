"""言語境界が既知の合成連続音声を生成する（評価用分割 dev / test の音声のみ使用）。

構成: 3〜5 個の言語ブロック（隣接ブロックは異なる言語）。各ブロックは同一言語の発話 1〜2 個。
  - ブロック内の発話間に 0.2〜0.8 秒の無音（同一言語内の無音で分割しないことを確認）
  - ブロック間は 0.3〜1.2 秒の無音（10% は無音なしで直結）
  - 30% のブロックに 0.5〜1.5 秒の他言語の短い混入（正解では境界にしない）
  - clean（-60 dBFS の白色雑音のみ）と noisy（合成環境音 SNR 10 dB を全体に付加）の 2 種類

dev から生成したものは境界検出パラメータの調整に、test から生成したものは最終報告のみに使う。

使い方:
    python -m lid.synth --split dev --n 120 --seed 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import yaml

from .audio import SR, load_audio, speech_mask
from .augment import transit_noise


def trim(w: np.ndarray) -> np.ndarray:
    m = speech_mask(w)
    if not m.any():
        return w[:0]
    idx = np.flatnonzero(m)
    return w[idx[0] : idx[-1] + 1]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--raw", default="data/raw/fleurs")
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="data/synth")
    ap.add_argument("--prepared", default=None, help="話者分離データ（例: data/prepared/spk）の dev/test から作る")
    args = ap.parse_args(argv)
    cfg = yaml.safe_load(Path(args.config).read_text())
    langs = cfg["targets"]
    raw = Path(args.raw)
    pool = {}
    prep = None
    if args.prepared:  # 話者分離した前処理済みデータ（data/prepared/spk）の dev / test の話者セッションから切り出す
        from .data import Prepared

        prep = Prepared(args.prepared, args.split)
        for lang in langs:
            pool[lang] = [i for i, e in enumerate(prep.index) if e["lang"] == lang]
    else:
        for lang in langs:
            rows = [json.loads(x) for x in (raw / lang / f"{args.split}.jsonl").read_text().splitlines() if x.strip()]
            pool[lang] = [raw / r["path"] for r in rows]
    rng = np.random.default_rng((args.seed, 0 if args.split == "dev" else 1))
    out = Path(args.out) / args.split
    out.mkdir(parents=True, exist_ok=True)
    cache: dict[Path, np.ndarray] = {}

    def utt(lang: str) -> np.ndarray:
        if prep is not None:  # 話者セッション（最大 24 秒）から 4〜12 秒の連続区間を切り出す
            i = pool[lang][int(rng.integers(len(pool[lang])))]
            L = prep.index[i]["length"]
            n = min(L, int(rng.uniform(4.0, 12.0) * SR))
            return prep.wave(i, int(rng.integers(0, L - n + 1)), n)
        while True:
            p = pool[lang][int(rng.integers(len(pool[lang])))]
            if p not in cache:
                cache[p] = trim(load_audio(p))
            if len(cache[p]) > SR:
                return cache[p]

    meta = []
    for k in range(args.n):
        n_blocks = int(rng.integers(3, 6))
        order = [langs[int(rng.integers(len(langs)))]]
        while len(order) < n_blocks:
            c = langs[int(rng.integers(len(langs)))]
            if c != order[-1]:
                order.append(c)
        pieces: list[np.ndarray] = []
        t = 0.0
        blocks, boundaries, insertions = [], [], []

        def add(x):
            nonlocal t
            pieces.append(x.astype(np.float32))
            t += len(x) / SR

        def silence(sec):
            add(np.zeros(int(sec * SR), np.float32))

        silence(rng.uniform(0.3, 1.0))
        for bi, lang in enumerate(order):
            if bi > 0:
                gap = 0.0 if rng.random() < 0.1 else rng.uniform(0.3, 1.2)
                g0 = t
                silence(gap)
                boundaries.append({"time": round((g0 + t) / 2, 3), "gap": [round(g0, 3), round(t, 3)],
                                   "from": order[bi - 1], "to": lang})
            b0 = t
            insert = rng.random() < 0.3
            n_utt = 2 if insert else int(rng.integers(1, 3))
            for ui in range(n_utt):
                if ui > 0:
                    silence(rng.uniform(0.2, 0.8))
                    if insert and ui == 1:
                        other = [x for x in langs if x != lang]
                        ol = other[int(rng.integers(len(other)))]
                        src = utt(ol)
                        dur = rng.uniform(0.5, 1.5)
                        n = min(len(src), int(dur * SR))
                        s = int(rng.integers(0, len(src) - n + 1))
                        i0 = t
                        add(src[s : s + n])
                        insertions.append({"start": round(i0, 3), "end": round(t, 3), "lang": ol, "in": lang})
                        silence(rng.uniform(0.2, 0.5))
                add(utt(lang))
            blocks.append({"lang": lang, "start": round(b0, 3), "end": round(t, 3)})
        silence(rng.uniform(0.3, 1.0))
        wave = np.concatenate(pieces)
        clean = wave + rng.standard_normal(len(wave)).astype(np.float32) * 10 ** (-60 / 20)
        rms = np.sqrt(np.mean(wave[np.abs(wave) > 1e-4] ** 2) + 1e-12)
        noisy = wave + transit_noise(len(wave), rng) * rms / 10 ** (10 / 20)
        sf.write(out / f"{k:04d}_clean.wav", np.clip(clean, -1, 1), SR, subtype="PCM_16")
        sf.write(out / f"{k:04d}_noisy.wav", np.clip(noisy, -1, 1), SR, subtype="PCM_16")
        meta.append({"id": f"{k:04d}", "duration": round(len(wave) / SR, 3), "blocks": blocks,
                     "boundaries": boundaries, "insertions": insertions})
    (out / "labels.json").write_text(json.dumps({"split": args.split, "seed": args.seed, "langs": langs,
                                                 "items": meta}, indent=1, ensure_ascii=False))
    total = sum(m["duration"] for m in meta)
    print(f"{args.split}: {len(meta)} files, {total / 60:.1f} min, "
          f"{sum(len(m['boundaries']) for m in meta)} boundaries, {sum(len(m['insertions']) for m in meta)} insertions")


if __name__ == "__main__":
    main()
