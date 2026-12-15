# Mitsubachi LID（軽量音声言語識別）研究プロトタイプ

Mitsubachi の音声素材整理で、無音・発話区間検出だけでは分けられない **多言語の連続放送を言語の切り替わりで分割する** ための、
文字起こしを行わない軽量な音声言語識別（LID）モデルと、ブラウザ内で完結する推論・境界検出の検証実装。

- 対象言語: 日本語 (ja_jp)・英語 (en_us)・中国語普通話 (cmn_hans_cn)・韓国語 (ko_kr) + unknown（その他の言語）
- 推論はブラウザ内で完結（GPU・クラウド AI・外部 API は不要。WebGPU は任意）
- 既存の Mitsubachi 本体（Ruby/Go/Front/Gateway/DevKit/Infra）には変更を加えていない

> **結果の要約・選定構成・残存課題は [reports/SUMMARY.md](reports/SUMMARY.md)** を参照。
> 目標値と実測値は区別して記載しており、未計測の項目は「未計測」と書いている。引き継ぎは [HANDOFF.md](HANDOFF.md)。

### 結果の要点（実測）
- 選定モデル `f_ds1d_s_mel24_8s`: 1D DS-CNN、**44,549 パラメータ、配布 51 KB（int8）**、音声 1 秒あたり 1.6M MACs
- 言語識別 test Macro F1 **0.855**（8 秒窓）/ 0.736（3 秒窓）、SNR 5 dB で 0.725。ただし特定話者で大きく劣化（話者汎化が課題）
- 言語境界 test F1（許容 1 秒 / 2 秒）: クリーン 0.46 / 0.62、ノイズ 0.38 / 0.56（合成連続音声）
- ブラウザ（Chromium, 自作 WASM SIMD + 共有畳み込み）: 65 秒の音声を **81 ms**（RTF 0.0012）、初期化 11 ms、ランタイム 1.2 KB
- WebGPU は実 GPU で**未計測**（WSL 環境に実 GPU アダプタなし）

## ディレクトリ構成

```
configs/            データ・学習・比較実験（sweep）の設定
lid/                Python（データ取得〜学習〜評価〜変換）
  fetch.py          FLEURS 取得（リビジョン固定・件数指定・取得済み再利用）
  prepare.py        16kHz モノラル化・無音圧縮・int16 連結保存
  features.py       Log-Mel（ブラウザと同一定義）・正規化パラメータ
  augment.py        環境音・残響・音量・速度・フィルタ・クリッピング（SpecAugment/VTLP は train.py）
  models.py         構成可能な DS-CNN（2D / 1D・dilation・Statistics Pooling）、MACs・活性メモリ・受容野
  train.py          AdamW + CrossEntropy + Early Stopping、チェックポイント再開、知識蒸留
  teacher_whisper.py Whisper を教師とした事後確率の事前計算（学習データのみ、ローカル計算）
  evaluate.py       Accuracy / Macro F1 / 言語別 P・R・F1 / 混同行列 / 入力長 / ノイズ / 未知言語 / 棄却
  export.py         ONNX (FP32/FP16/INT8 静的量子化) と lidw（ブラウザ直接推論形式, int8/fp16/fp32）
  boundary.py       言語境界検出（固定窓・重複窓・二段階探索 + 平滑化）
  synth.py          境界既知の合成連続音声（dev/test の音声のみ）
  eval_boundary.py  境界検出の評価・パラメータ調整（dev のみで調整）
  sweep.py / post.py / report.py  比較実験の一括実行・後処理・集計（パレート判定）
web/                Vite + TypeScript 検証アプリ
  src/dsp/          FFT・Log-Mel（Python と一致）
  src/infer/        TS 直接推論 (lidw.ts)・自作 WASM カーネル (wasm.ts)・ONNX Runtime Web (backend.ts)
  src/segment/      境界検出（Python と一致）
  src/worker.ts     Web Worker（UI スレッドを塞がない）
  wasm/kernel.ts    AssemblyScript の推論カーネル（SIMD 版 / 非 SIMD 版を同一ソースからビルド）
  bench.html        実行方式ベンチマーク（WASM / WASM SIMD / ORT WASM / ORT WebGPU / TS）
  test/parity.test.ts  Python ↔ TypeScript パリティテスト
reports/            実測結果（自動生成ファイルと考察）
tests/              Python テスト
```

`data/`, `runs/`, `artifacts/` は Git 管理外（再生成可能）。

## データセットと出典

- **Google FLEURS** — https://huggingface.co/datasets/google/fleurs
  - ライセンス: **CC BY 4.0**
  - リビジョン固定: `70bb2e84b976b7e960aa89f1c648e09c59f894dd`（`configs/data.yaml`）
  - 出典: Conneau et al., "FLEURS: Few-shot Learning Evaluation of Universal Representations of Speech", IEEE SLT 2022.
  - 既存の train / dev(validation) / test 分割をそのまま使用。
  - unknown クラス: 学習用 6 言語（es_419, fr_fr, de_de, ru_ru, vi_vn, th_th, 各 train 最大 600 発話）と、
    **学習に一切使わない** 評価用 5 言語（yue_hant_hk, it_it, id_id, hi_in, ar_eg）。
  - 一部の発話は無音（振幅 ~3.5e-5）で、前処理で自動除外される（例: es_419 train の 60 件中 9 件）。
- **知識蒸留の教師: OpenAI Whisper (base)** — https://huggingface.co/openai/whisper-base, **MIT License**
  - 学習時にローカル GPU で FLEURS train の窓ごとの言語確率を計算するのみ。ブラウザには配布しない。
- 検討して使わなかったデータ: VoxLingua107（多話者だが配布元に接続できず、著者の Hugging Face 版のライセンス表記が CC BY-NC 4.0）、
  Common Voice（CC0 だが Hugging Face で利用規約への同意が必要）。話者汎化の改善には有望（reports/SUMMARY.md §6）。
- 環境音: 実録音は使わず、手続き的に合成（走行音・レール継ぎ目・チャイム・空調・有色雑音）と学習データ内のバブル雑音。
  実際のユーザー音声・Mitsubachi 内の音声は使用していない。

## 再現手順

前提: Linux/WSL2、Python 3.11+、[uv](https://github.com/astral-sh/uv)、Node.js 20+、ffmpeg 不要。GPU は任意（CUDA があれば自動使用）。
WSL2 では `LD_LIBRARY_PATH=/usr/lib/wsl/lib` が必要（Makefile で設定済み）。

```bash
make check            # GPU・ディスク・ネットワーク確認
make setup            # Python 依存関係
make smoke            # 少量データでパイプライン疎通（約 1 分）

make data             # FLEURS 取得（約 9 GB, 約 15 分。中断しても再実行で続きから）
make prepare          # 前処理（約 1 分）
make synth            # 境界評価用の合成連続音声
make teacher          # Whisper 教師の事後確率（約 11 分, GPU）
make experiments      # 比較実験（Stage A〜D, Final の約 45 構成, RTX 3050 で計 約 8 時間）。各 run は runs/<name>/
make post report      # 変換・dev 評価・集計 → reports/experiments.md
make tune-boundary             # 境界検出パラメータを dev 合成データで調整（RUN 既定: f_ds1d_s_mel24_8s）
make eval-test                 # 確定後のみ: test 評価
make eval-boundary             # 確定後のみ: test 合成データで境界評価

make web-install      # npm ci・WASM カーネルのビルド・ORT WASM 配置
make web-models       # 学習済みモデルを web/public/models へ（推奨パラメータ付き index.json）
make fixtures web-test   # Python ↔ TS パリティテスト（33 件）＋型検査
make test             # Python テスト（13 件）
make web-bench        # ヘッドレス Chromium で実行方式ベンチマーク → reports/browser/README.md
make web-dev          # 検証 UI: http://localhost:5173/ , ベンチマーク: /bench.html
```

学習の再開: `make resume RUN=<name>`（`runs/<name>/last.pt` から）。比較実験 `lid.sweep` は完了済みの run を飛ばし、途中のものは再開する。
評価（`lid.post`）は CPU で行う（WSL では学習と GPU を共有すると GPU メモリが共有メモリへ溢れ、双方が数十倍遅くなるため）。

### 検証 UI の使い方
`make web-dev` → http://localhost:5173/ で音声ファイル（任意形式。ブラウザでデコードし 16 kHz に変換）を選ぶと、
波形・言語タイムライン・確信度・境界候補（境界から再生）・区間・各処理時間が表示される。
推論方式・境界探索・判定パラメータは検証用で、既定値（自動選択・共有畳み込み・dev で調整した推奨値）のままでよい。

### テストデータの扱い
- モデル選定・Early Stopping・ハイパーパラメータ・境界検出パラメータの調整は **dev のみ** で行う。
- test（FLEURS test と test 由来の合成連続音声）は、構成を確定した後の最終報告にのみ使用する。
- 量子化のキャリブレーションは学習データのみ。

## 特徴量（Python とブラウザで同一）
16 kHz モノラル → 窓 400（25 ms, periodic Hann, 512 点ゼロ埋め）・シフト 160（10 ms）・center なし →
|rfft|² → HTK Mel 三角フィルタ（fmin 20 Hz, fmax 8 kHz, 正規化なし）→ ln(x + 1e-6) → 学習データの帯域ごとの mean/std で正規化。
Mel 次元数はモデルごとに設定（24/40/64 を比較）。正規化パラメータは `features.json` としてモデルと一緒に配布。
モデル内部で窓ごとの CMN（帯域ごとの時間平均の減算）を行う。共有畳み込み推論では、窓内平均の代わりに各フレームの前後（推論窓長の半分）の移動平均を引く。

## ライセンス上の注意
- 学習済みモデルは CC BY 4.0 の FLEURS と MIT の Whisper（教師）から作られている。配布時は FLEURS の出典表示が必要。
- `web/test/fixtures/speech.f32` は FLEURS dev 音声由来（CC BY 4.0）。
