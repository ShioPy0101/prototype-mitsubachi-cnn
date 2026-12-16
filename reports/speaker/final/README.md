# 最終モデルの評価結果（生データ）

- `spk_final_s0__*`: 採用モデル、`f_ds1d_s_mel24_8s__*`: ベースライン（比較用）。いずれも lidw int8（配布形式）での評価。
- `*_dev_*`: 新 dev（選定・調整に使用）、`*_test_*`: 新 test（構成確定後に 1 回のみ）。
- `dec_spk_*`: 音声区間の言語判定（`lid.eval_decision`。しきい値ごとの曲線は容量のため削除。`policy` が dev で決めた判定パラメータでの結果）
- `spk_spk_*`: 窓単位・話者単位（`lid.eval_speaker`）
- `eval_test_best_pt.json`: 旧 FLEURS test（参考。独立した評価ではない）
- 判定パラメータ: `../decision_policy.json`（採用モデル）、`../decision_policy_f_ds1d_s_mel24_8s.json`（ベースライン）
