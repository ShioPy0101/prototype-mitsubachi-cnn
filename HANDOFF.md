# 引き継ぎ: Mitsubachi LID

最終更新: 2026-12-16。研究プロトタイプ。Mitsubachi 本体（Ruby/Go/Front/Gateway/DevKit/Infra）は未変更。
Git: `ShioPy0101/prototype-mitsubachi-cnn`。PR #1（ベースライン, `feature/lid-baseline`）、PR #2（話者汎化, `feature/speaker-generalization`, base は #1）。

数値の要約・選定構成は [reports/SUMMARY.md](reports/SUMMARY.md)（§0 が話者汎化版）、手順は [README.md](README.md)、
話者汎化の実験記録は [reports/speaker/DECISIONS.md](reports/speaker/DECISIONS.md)。

## 1. 実装したもの

| 領域 | 内容 | 主なファイル |
|---|---|---|
| データ | FLEURS（CC BY 4.0, リビジョン固定）を HTTP ストリームで必要な wav だけ取得。train/dev/test 分割を維持。unknown は学習用 6 言語 + 学習に使わない評価用 5 言語 | `lid/fetch.py`, `configs/data.yaml` |
| 前処理 | 16 kHz モノラル、エネルギー VAD で 0.3 秒超の無音を圧縮、無音ファイル除外、int16 連結保存 | `lid/prepare.py`, `lid/audio.py` |
| 特徴量 | Log-Mel（HTK, periodic Hann, 512 点 FFT, ln）＋学習データの帯域別 mean/std。モデル内で CMN | `lid/features.py`, `web/src/dsp/` |
| 拡張 | 環境音（走行音・レール継ぎ目・チャイム・空調・有色雑音・バブル）、合成残響、音量、速度、LPF/HPF/帯域制限、クリッピング、SpecAugment、周波数伸縮（VTLP） | `lid/augment.py`, `lid/train.py` |
| モデル | 構成可能な DS-CNN（2D / 1D、dilation、Statistics Pooling）。BN 融合後のパラメータ数・MACs・活性メモリ・受容野を計算 | `lid/models.py` |
| 学習 | AdamW + CE + warmup/cosine + Early Stopping、言語×性別バランス抽出、チェックポイント再開、Whisper-base からの知識蒸留（事前計算した事後確率） | `lid/train.py`, `lid/teacher_whisper.py` |
| 比較実験 | sweep 設定から一括学習 → 変換 → dev 評価 → パレート集計 | `lid/sweep.py`, `lid/post.py`, `lid/report.py`, `configs/sweep/` |
| 評価 | Accuracy, Macro F1, 言語別 P/R/F1, 混同行列, 入力長 1/2/3 秒＋学習長, ノイズ・残響 SNR 10/5/0, 未学習言語の誤分類, 確信度による棄却, 言語×性別 | `lid/evaluate.py` |
| 変換 | ONNX FP32 / FP16 / INT8（QDQ 静的量子化, 学習データでキャリブレーション）, 独自形式 lidw（int8/fp16/fp32 重み） | `lid/export.py` |
| 境界検出 | 固定窓 / 重複窓 / 二段階探索 / **共有畳み込み（stream）**。VAD、低確信度・無音の判定保留、Viterbi 平滑化（切替ペナルティ）、短区間の統合、無音位置へのスナップ | `lid/boundary.py`, `lid/stream.py`, `web/src/segment/`, `web/src/infer/stream.ts` |
| 境界評価 | dev/test の発話から作った合成連続音声（クリーン/ノイズ）。MAE、許容誤差 0.25/0.5/1/2 秒の P/R/F1、過分割、見逃し、短い挿入での誤分割 | `lid/synth.py`, `lid/eval_boundary.py` |
| ブラウザ | Vite + TS。特徴量・推論・境界検出を Web Worker 内で実行。推論方式: TS 直接 / 自作 WASM（SIMD・非 SIMD, 約 1〜2 KB）/ ORT Web WASM / ORT WebGPU | `web/` |
| 検証 UI | 波形、言語タイムライン、確信度、境界一覧（境界から再生）、区間一覧、モデル容量、初期化・特徴量・推論・境界探索時間、RTF。モデル・方式・パラメータ切替 | `web/index.html`, `web/src/main.ts` |
| 計測 | ヘッドレス Chromium で方式別に初期化・単一/バッチ推論・特徴量・全体処理・メモリ・転送量を計測 | `web/bench.html`, `web/src/bench.ts`, `web/scripts/bench.mjs` |
| テスト | Python ↔ TS パリティ（特徴量・ロジット 4 方式・共有畳み込み・境界検出 6 条件・区間判定 60 ケース）34 件、Python 13 件 | `web/test/parity.test.ts`, `tests/` |
| 話者分離データ（2026-12-16） | Common Voice 17.0（CC0, ミラー）・Zeroth-Korean（CC BY 4.0）の取得、話者 ID のハッシュで train/dev/test（重複 0 を検証）、同一話者の発話を連結したセッション | `lid/fetch_extra.py`, `lid/prepare_spk.py`, `configs/data_extra.yaml`, `configs/data_spk.yaml` |
| 話者分析（2026-12-16） | WavLM 話者埋め込みによる FLEURS の擬似話者（分析・均等化のみ）、話者別正解率・F0・音響特徴・線形プローブ | `lid/speaker_embed.py`, `lid/analyze_speakers.py`, `reports/speaker/ANALYSIS.md` |
| 話者汎化の学習（2026-12-16） | 話者均等化サンプリング、ピッチ・フォルマント・テンポ・EQ の拡張、話者敵対的学習（GRL, 不採用）、学習量の統一 | `lid/augment.py`, `lid/data.py`, `lid/train.py`, `configs/sweep/spk_*.yaml` |
| 区間判定（2026-12-16） | 窓の集約（多数決 / 重み付き / 確率平均）、無音窓の除外、有効窓数に応じたしきい値で `unknown`（判定保留）。評価は確定率・誤確定・ja→他・他→ja・未知言語の受理・話者別 | `lid/decision.py`, `lid/eval_decision.py`, `lid/tune_decision.py`, `web/src/segment/decision.ts` |
| 話者単位の評価（2026-12-16） | 話者平均・下位 10%・言語×性別・雑音下。test は `--final` 必須 | `lid/eval_speaker.py`, `lid/spk_report.py` |

## 1.5 現在の状態（2026-12-16）

- 推奨モデル `spk_final_s0`（構造は従来と同じ 44,549 パラメータ, lidw int8 52 KB）。新 dev で選定・調整後、新 test を 1 回評価済み（reports/SUMMARY.md §0）
- Web に配置済みのモデル: `spk_final_s0`（既定）, `f_ds1d_s_mel24_8s`（ベースライン）, `f_ds1d_t_8s`, `f_ds1d_s_8s`
- 検証 UI: 音声全体の言語（判定保留の理由付き）と区間ごとの判定を表示。区間判定のしきい値は空欄 = 推奨（有効窓数に応じて自動）
- `data/`（約 69 GB）, `runs/`, `artifacts/` は Git 管理外。最終モデルは `artifacts/spk_final_s0` と `web/public/models/`
- 実行中のプロセスなし

## 2. 方針判断の記録

- **入力長・構造・パラメータ数は固定せず**、Stage A〜D の比較実験（dev のみ）から選定した（`reports/experiments.md`）。
- **2D DS-CNN → 1D DS-CNN**: Mel 帯域をチャネルとして時間方向だけ畳み込む構成（TC-ResNet 系）が、同程度のパラメータ数で
  dev F1 が大幅に高く、活性メモリも小さかった。
- **CMN（窓内の帯域平均除去）**: 話者・収録系への過学習対策として最も効いた（予備実験 `reports/preliminary.md`）。CMVN は悪化。
- **CNN 教師ではなく Whisper-base を教師に**: FLEURS は言語ごとの話者が少なく、同じデータで学習した大型 CNN は同じ過学習をする。
  多話者で学習済みの Whisper（MIT）の言語事後確率を学習データ上で事前計算して蒸留した（ブラウザには配布しない）。
- **入力長 8 秒で学習、3 秒窓で推論**: 分類精度は学習窓が長いほど高い（3 秒 0.69 → 8 秒 0.85）が、境界の時間分解能は
  推論窓が短いほど良い。共有畳み込みでは推論窓を学習窓と独立に選べるため、両方を取れる（dev で推論窓 2/3/4/8 秒を比較）。
- **共有畳み込み（stream）**: 重複窓は同じフレームを何度も畳み込む。CMN を移動平均（±窓長/2）に置き換え、畳み込み部を音声全体に
  1 回だけ適用して窓ごとには統計プーリング＋全結合のみとした。再学習不要で、境界 F1 が重複窓より高く（test clean 0.46 vs 0.42）、
  推論コストはホップを細かくしても増えない。ORT Web は演算グラフが固定のため対象外（TS / 自作 WASM のみ）。
- **試して採用しなかったもの**: 2D DS-CNN、CMVN、Mel 下限 250 Hz、Mel 64、深い構成（8 段）、stem ストライド 2、
  短い発話の別発話連結、境界の再推定、ONNX INT8（自作 int8 より精度低下が大きい）、FP16 重み（容量 1.8 倍で精度同等）、
  CNN 教師（Whisper 教師に置き換え）。結果は reports/SUMMARY.md・experiments.md・preliminary.md。
- **自作 WASM カーネル**: ORT Web の WASM 本体は 14.8 MB（gzip 3.8 MB）で、このモデル（51 KB）よりはるかに大きい。
  畳み込みだけを AssemblyScript で実装（SIMD 版 2.7 KB, gzip 1.2 KB）。1 窓の推論は ORT FP32 の方が速い（1.26 vs 2.09 ms）が、
  共有畳み込みと組み合わせた全体処理は自作 WASM が最速（81 ms vs 82〜126 ms）で、初期化 11 ms vs 508 ms、メモリ 7.6 vs 30 MB。
- **WebGPU**: ORT WebGPU で動作するが、このモデル規模（数 M MACs / 窓）ではカーネル起動と転送のオーバーヘッドが支配的になる見込み。
  WSL のヘッドレス Chromium には実 GPU アダプタがなく（SwiftShader のみ）、**実 GPU での計測は未実施**。
  Windows / macOS の Chrome で `bench.html` を開けば計測できる（結果は JSON で保存可能）。
- **使わなかったデータ**: VoxLingua107 は話者数が多く有望だが、配布元に到達できず、著者の HF 版のライセンスが CC BY-NC 4.0 のため不採用。

### 話者汎化版（2026-12-16）の判断
- **原因は女性の声ではなく、学習話者の少なさと偏り**: 未知話者では日本語の男性（0.43）が女性（0.70）より低く、誤りは F0 では説明できず、
  録音帯域・有声区間の量と関係していた（reports/speaker/ANALYSIS.md）。→ 多話者データの追加と声質・帯域の拡張で対処。
- **評価を作り直した**: 旧 FLEURS test は確認済み・話者 ID なしのため、話者 ID のある Common Voice / Zeroth で話者を完全に分離した。
- **目的に合わせて指標を変えた**: Gemini への言語ヒントには「すべてに答える」より「答えた結果が正しい」ことが重要なため、
  主指標を「誤確定 2% 以下での確定率」にした。窓単位の精度は副指標。
- **ノイズ拡張は必須**: 雑音のない評価だけでは損に見えるが、ないと雑音下で確定率が 0.07〜0.16 まで落ちる。
- **蒸留・話者敵対的学習は不採用**: 下位の話者を悪化させた（平均の改善と引き換えにしない方針）。モデルの大型化もしていない。
- **しきい値は有効窓数に応じて変える**: 短い区間（窓が少ない）ほど誤りやすく、1 つのしきい値では長い区間の確定率が大きく下がる。
- **日本語へのフォールバックはモデル・ライブラリに入れない**: `unknown` の扱いはアプリが決める。
- **対象外の言語は考慮しない・厳密さより実用**（ユーザー判断）: 目的は文字起こしの言語指定の補助。判定しきい値は対象言語の区間だけで決め、
  文脈による簡単な補完（前後が同じ言語）だけを加えた。追加のモデル改善・複雑な平滑化はしない。

## 3. Mitsubachi への統合設計（案・未実装）

1. **配置**: `mitsubachi-front` の素材整理画面に、Web Worker として本実装（`web/src/{dsp,infer,segment,pipeline.ts,worker.ts}`）を移植。
   配布物はモデル（lidw int8, 数十 KB）＋ `features.json` ＋ 自作 WASM カーネル（約 2 KB）。ORT Web は不要。
   リポジトリ間のコードコピーは禁止なので、移植時は npm パッケージ化（例: `@mitsubachi/lid`）か front 側での再実装とする。
2. **処理の流れ**: ブラウザで音声をデコード（`AudioContext.decodeAudioData` → 16 kHz にリサンプル）→ Worker で特徴量 → stream 推論 →
   境界候補。サーバー送信は境界の時刻・言語・確信度（JSON）だけで、音声や推論のためのサーバー通信は不要。
3. **既存の分割との関係**: 既存の無音・発話区間分割（Go ワーカー）は変えず、言語境界を「追加の分割候補」として扱う。
   無音位置へのスナップ済みなので既存の区間境界と一致しやすい。確信度の低い区間は「判定保留」として分割しない。
4. **ユーザーに見せる設定**: なし。モデル・推論方式・パラメータはモデルの `index.json` の推奨値（dev で調整）で固定し、
   検証 UI のパラメータ欄は開発者用。一般ユーザー向け UI にモデル名・内部用語は出さない（AGENTS.md の方針）。
5. **推論方式の選択**: 既定は自作 WASM SIMD。`WebAssembly.validate` で SIMD 非対応なら非 SIMD 版、WASM 不可なら TS 直接推論に
   自動フォールバック。WebGPU は実 GPU 計測で有利と確認できた場合のみ追加を検討。
6. **Gateway / 利用枠**: 外部 AI を呼ばないため、Gateway の利用枠台帳・Go の再試行判断とは無関係。
7. **言語ヒント（2026-12-16 追加）**: 文字起こし対象の区間ごとに `decideRange`（`web/src/segment/decision.ts`）で言語を判定し、
   確定した場合だけ Gemini に言語ヒントとして渡す。`unknown`（判定保留・対象外の言語）のときの扱い（ヒントなし・日本語を既定にする等）は
   アプリ側で決める。文字起こし区間の並びがあれば `fillByContext` で前後が同じ言語の `unknown` を補完する。
   入力は対象 4 言語だけと想定（対象外の言語の受理は考慮しない）。10 秒区間で確定率 0.91・誤確定 0.2%、5 秒で 0.86・1.8%。
   誤ったヒントが文字起こしに与える影響は未評価のため、統合前に確認が必要。

## 4. 残存課題

`reports/SUMMARY.md` §0.6（話者汎化版）と §6（ベースライン）を参照。要点:
1. 学習にない言語（広東語・ヒンディー語・インドネシア語など）を対象言語と確定することがある。運用では来ない前提で考慮しない（要件）
2. 既定のしきい値は「対象言語の区間で誤確定 ≤ 1%」で dev から決めたもの（`lid.tune_decision --targets-only --target 0.01`）
3. 韓国語の評価データが少ない（30〜40 人）。ko 男性で下位話者が悪化
4. 放送・会話・実環境の雑音での評価は未実施（利用許諾のあるデータが必要）
5. WebGPU・GPU メモリ・モバイル端末は未計測。数時間の音声はチャンク単位の逐次処理への変更が必要

## 5. 次に作業する人へ

- 再現・追加実験: README.md の「再現手順」。比較実験は `configs/sweep/*.yaml` に run を追加して `python -m lid.sweep <yaml>`
- 新しいモデルを Web に出す: `make export RUN=x && make tune-boundary RUN=x && make web-models WEB_RUNS="x ..." && make fixtures RUN=x && make web-test`
  （話者汎化版の手順は README「話者汎化版の再現」。区間判定のしきい値は `lid.tune_decision` で dev から決め、`web/src/segment/decision.ts` の既定値に反映）
- 区間判定の定義を変えたら Python（lid/decision.py）と TS（web/src/segment/decision.ts）の両方を直し、`make fixtures web-test` で一致を確認
- 話者汎化の実験は `configs/sweep/spk_*.yaml` に run を追加して `python -m lid.sweep <yaml> --post lid.post_spk`、集計は `python -m lid.spk_report`
- 境界検出パラメータを変えたら Python（lid/boundary.py）と TS（web/src/segment/boundary.ts）の両方を直し、`make fixtures web-test` で一致を確認
- WSL での注意: CUDA は `LD_LIBRARY_PATH=/usr/lib/wsl/lib` が必要。学習中に GPU で評価を走らせない（GPU メモリが溢れて極端に遅くなる）
