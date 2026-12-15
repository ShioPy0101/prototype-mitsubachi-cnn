"""ブラウザ計測結果（web/scripts/bench.mjs の JSON）を Markdown 表にする。

    python -m lid.bench_report reports/browser/bench_cpu.json [reports/browser/bench_webgpu_swiftshader.json]
    → reports/browser/README.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def fmt(v, nd=2):
    return "-" if v is None else f"{v:.{nd}f}"


def kb(v):
    return "-" if v is None else f"{v / 1024:.1f}"


def table(res: dict) -> list[str]:
    env = res["env"]
    lines = [f"環境: {env.get('userAgent')} / hardwareConcurrency={env.get('hardwareConcurrency')} / "
             f"crossOriginIsolated={env.get('crossOriginIsolated')} / WebGPU アダプタ={env.get('webgpu')} / "
             f"音声 {env.get('sample_sec', 0):.1f} 秒（dev 合成音声 0000）", "",
             "| モデル | 推論方式 | 初期化 ms | 初回推論 ms | 単一窓 ms | バッチ32 ms/窓 | 特徴量 ms/音声秒 | "
             "全体(重複窓) ms | 全体(共有畳み込み) ms | 推論 ms（共有畳み込み、非対応は重複窓） | RTF(最良) | モデル KB | ランタイム KB | メモリ増加 MB |",
             "|" + "---|" * 14]
    for x in res["results"]:
        if "error" in x:
            lines.append(f"| {x['model']} | {x['backend']} | 失敗: {x['error'][:80]} |" + " |" * 11)
            continue
        p = x["pipeline"]
        s = x.get("pipeline_stream") or {}
        fb = x["fetched_bytes"]
        mem = x["memory_bytes"]
        dmem = (mem["after"] - mem["before"]) / 2**20 if mem.get("after") and mem.get("before") else None
        best = min(v for v in (p["totalMs"], s.get("totalMs")) if v)
        lines.append(
            f"| {x['model']} | {x['backend']} | {fmt(x['init_ms'], 0)} | {fmt(x['warmup_ms'], 1)} | {fmt(x['single_window_ms'])} | "
            f"{fmt(x.get('b32_ms_per_window'))} | {fmt(x['feature_ms_per_audio_sec'])} | {fmt(p['totalMs'], 0)} | "
            f"{fmt(s.get('totalMs'), 0)} | {fmt(s.get('inferMs') if s else p['inferMs'], 0)} | "
            f"{best / 1000 / env['sample_sec']:.4f} | {kb(fb.get('model'))} | {kb((fb.get('runtime_wasm') or 0) + (fb.get('runtime_js') or 0))} | "
            f"{fmt(dmem, 1)} |")
    return lines


def main(argv=None):
    paths = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    out = ["# ブラウザ実測（自動生成: `python -m lid.bench_report`）", "",
           "- 計測: `web/scripts/bench.mjs`（ヘッドレス Chromium）。モデル×方式ごとに新しいブラウザコンテキスト（キャッシュなし）",
           "- 初期化 = モデル・ランタイムの取得 + セッション/WASM 初期化。単一窓 = 学習時の窓長（8 秒）1 窓の推論（中央値）",
           "- 全体 = 特徴量抽出 + 推論 + 境界探索（dev で調整した推奨パラメータ）。共有畳み込みは TS/自作 WASM のみ対応",
           "- メモリ増加 = `performance.measureUserAgentSpecificMemory()` の計測前後差（ページ全体、目安）",
           "- 転送量はローカル配信のため非圧縮のバイト数（HTTP 圧縮なし）", ""]
    for p in paths:
        out += [f"## {p.name}", ""] + table(json.loads(p.read_text())) + [""]
    dst = paths[0].parent / "README.md"
    dst.write_text("\n".join(out))
    print("\n".join(out))


if __name__ == "__main__":
    main()
