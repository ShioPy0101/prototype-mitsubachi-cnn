# Mitsubachi LID: データ取得 → 前処理 → 教師計算 → 比較実験 → 評価 → 変換 → ブラウザ計測 の再現手順
# 全体: make check setup data prepare synth teacher experiments post report tune-boundary eval-test eval-boundary \
#            web-install web-models fixtures web-test web-bench
SHELL := /bin/bash
export LD_LIBRARY_PATH := /usr/lib/wsl/lib:$(LD_LIBRARY_PATH)
PY := uv run python -u
DATA_CONFIG ?= configs/data.yaml
TRAIN_CONFIG ?= configs/train/base.yaml
RUN ?= f_ds1d_s_mel24_8s
SET ?=
WEB_RUNS ?= f_ds1d_s_mel24_8s f_ds1d_t_8s f_ds1d_s_8s
CHROME ?= $(lastword $(wildcard $(HOME)/.cache/ms-playwright/chromium-*/chrome-linux64/chrome))

.PHONY: help check setup data data-smoke prepare prepare-smoke smoke teacher train resume experiments post report \
        eval-dev eval-test export synth tune-boundary eval-boundary web-install web-kernel web-models fixtures \
        web-test web-build web-bench web-dev test

help:
	@grep -E '^[a-z-]+:.*?##' $(MAKEFILE_LIST) | sed 's/:.*##/\t/'

check: ## GPU・ディスク・ネットワークの事前確認
	@nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>/dev/null || echo "GPU: なし（CPU で小規模学習）"
	@$(PY) -c "import torch;print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
	@df -h . | tail -1
	@curl -s -o /dev/null -w 'huggingface.co: HTTP %{http_code}\n' https://huggingface.co/api/datasets/google/fleurs

setup: ## Python 依存関係
	uv sync --group dev

test: ## Python テスト
	uv run --group dev pytest -q

data-smoke: ## 少量データ取得（スモークテスト用）
	$(PY) -m lid.fetch --config configs/smoke_data.yaml

data: ## FLEURS 取得（configs/data.yaml の件数。取得済みは再利用）
	$(PY) -m lid.fetch --config $(DATA_CONFIG)

prepare-smoke:
	$(PY) -m lid.prepare --config configs/smoke_data.yaml --name smoke

prepare: ## 16kHz モノラル化・無音圧縮・正規化パラメータ計算
	$(PY) -m lid.prepare --config $(DATA_CONFIG) --name full

smoke: data-smoke prepare-smoke ## 少量データでパイプライン全体を疎通確認
	rm -rf runs/smoke artifacts/smoke
	$(PY) -m lid.train --name smoke --set data=data/prepared/smoke epochs=2 batch_size=64
	$(PY) -m lid.evaluate --run runs/smoke --split dev --data data/prepared/smoke
	$(PY) -m lid.export --run runs/smoke

teacher: ## 知識蒸留用 Whisper 教師の事後確率（学習データのみ、ローカル計算）
	$(PY) -m lid.teacher_whisper --split train --pad-sec 10

train: ## 学習（RUN=名前 SET="crop_sec=3.0 ..."）
	$(PY) -m lid.train --config $(TRAIN_CONFIG) --name $(RUN) --set $(SET)

resume: ## 中断した学習の再開
	$(PY) -m lid.train --name $(RUN) --resume

experiments: ## 比較実験（Stage A: 構造・特徴量・入力長, Stage B: 知識蒸留, Final: 選定構成の本学習）
	$(PY) -m lid.sweep configs/sweep/stage_a.yaml
	$(PY) -m lid.sweep configs/sweep/stage_b.yaml
	$(PY) -m lid.sweep configs/sweep/stage_c.yaml
	$(PY) -m lid.sweep configs/sweep/stage_d.yaml
	$(PY) -m lid.sweep configs/sweep/final.yaml

post: ## 全 run の ONNX/lidw 変換と dev 評価
	$(PY) -m lid.post $$(ls -d runs/[abcdf]_*/ | sed 's#/$$##')

report: ## reports/experiments.md（dev のみ・パレート判定）
	$(PY) -m lid.report

eval-dev: ## dev 評価（モデル選定用）
	$(PY) -m lid.evaluate --run runs/$(RUN) --split dev

eval-test: ## test 評価（最終報告のみ。選定には使わない）
	$(PY) -m lid.evaluate --run runs/$(RUN) --split test --device cpu

export: ## ONNX FP32/FP16/INT8 と lidw int8/fp16/fp32 の変換・比較
	$(PY) -m lid.export --run runs/$(RUN)

synth: ## 境界評価用の合成連続音声（dev/test の音声のみ）
	$(PY) -m lid.synth --split dev --n 120 --seed 1
	$(PY) -m lid.synth --split test --n 200 --seed 2

tune-boundary: ## 境界検出パラメータを dev 合成データで調整（4 方式）
	$(PY) -m lid.eval_boundary --model artifacts/$(RUN) --split dev --tune --methods stream,overlap,fixed,twostage

eval-boundary: ## 境界検出を test 合成データで評価（dev で調整済みのパラメータ）
	$(PY) -m lid.eval_boundary --model artifacts/$(RUN) --split test --params reports/boundary/params_$(RUN).json

web-install: web-kernel ## Web 依存関係・ORT の WASM 配置
	cd web && npm ci
	mkdir -p web/public/ort && cp web/node_modules/onnxruntime-web/dist/ort-wasm-simd-threaded*.{mjs,wasm} web/public/ort/

web-kernel: ## 自作 WASM カーネル（SIMD / 非 SIMD）のビルド
	cd web && npx asc wasm/kernel.ts --config wasm/asconfig.json --target simd && npx asc wasm/kernel.ts --config wasm/asconfig.json --target scalar

web-models: ## 学習済みモデルを Web アプリへ配置（WEB_RUNS="a b c"）
	$(PY) -m lid.publish_web $(addprefix artifacts/,$(WEB_RUNS)) --replace

fixtures: ## Python 側のパリティ用フィクスチャとベンチマーク用音声の生成
	$(PY) -m lid.fixtures --model web/public/models/$(RUN)

web-test: ## Python ↔ TypeScript パリティテスト + 型検査
	cd web && npx vitest run && npx tsc -b

web-build:
	cd web && npx vite build

web-bench: web-build ## ヘッドレス Chromium で実行方式ベンチマーク → reports/browser/（学習など重い処理を止めてから）
	cd web && CHROME=$(CHROME) node scripts/bench.mjs --out ../reports/browser/bench_cpu.json \
	  --backends wasmsimd-int8,wasm-int8,lidw-int8,ort-wasm-int8,ort-wasm-fp32,ort-wasm-fp32-4
	cd web && CHROME=$(CHROME) node scripts/bench.mjs --out ../reports/browser/bench_webgpu_swiftshader.json \
	  --models $(RUN) --backends ort-webgpu-fp32,ort-webgpu-fp16 --webgpu swiftshader
	$(PY) -m lid.bench_report reports/browser/bench_cpu.json reports/browser/bench_webgpu_swiftshader.json

web-dev: ## 検証用 UI を起動（http://localhost:5173 , ベンチマークは /bench.html）
	cd web && npx vite
