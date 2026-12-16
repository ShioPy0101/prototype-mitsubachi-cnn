#!/bin/bash
# 話者汎化: 新 test の 1 回だけの最終評価（構成・しきい値・境界パラメータはすべて dev で確定済み）
set -e
cd "$(dirname "$0")/.."
export LD_LIBRARY_PATH=/usr/lib/wsl/lib
PY=.venv/bin/python
for r in spk_final_s0 f_ds1d_s_mel24_8s; do
  pol=reports/speaker/decision_policy.json
  [ "$r" = f_ds1d_s_mel24_8s ] && pol=reports/speaker/decision_policy_f_ds1d_s_mel24_8s.json
  $PY -u -m lid.eval_speaker --run runs/$r --split test --final --lidw artifacts/$r/model.lidw
  $PY -u -m lid.eval_decision --run runs/$r --split test --final --lidw artifacts/$r/model.lidw --policy $pol
  $PY -u -m lid.eval_boundary --model artifacts/$r --split test --synth data/synth_spk --params reports/boundary_spk/params_$r.json --out reports/boundary_spk
done
# 参考: 旧 FLEURS test（従来モデルの選定過程で確認済みのため独立した評価ではない）
$PY -u -m lid.evaluate --run runs/spk_final_s0 --split test --data data/prepared/full --device cpu
echo FINAL_TEST_DONE
