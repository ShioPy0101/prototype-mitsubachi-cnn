"""Python 側の基本テスト: 特徴量の numpy/torch 一致、lidw 形式の往復、境界検出の基本動作。"""

from pathlib import Path

import numpy as np
import pytest
import torch

from lid.boundary import BoundaryParams, segment, viterbi
from lid.export import fused_ops, read_lidw, run_ops, write_lidw
from lid.features import FeatureConfig, TorchLogMel, logmel_np
from lid.models import PRESETS, LidNet


def test_logmel_numpy_torch_match():
    rng = np.random.default_rng(0)
    w = (rng.standard_normal(16000 * 2) * 0.1).astype(np.float32)
    cfg = FeatureConfig(mean=[0.0] * 40, std=[1.0] * 40)
    a = logmel_np(w, cfg)
    b = TorchLogMel(cfg)(torch.from_numpy(w)[None])[0, 0].numpy()
    assert a.shape == (40, cfg.num_frames(len(w))) == b.shape
    assert np.abs(a - b).max() < 1e-3


MODELS = [
    PRESETS["tiny"] | {"cmn": True, "dropout": 0.0, "pool": "avg", "head_hidden": 0},
    {"arch": "ds1d", "stem": {"ch": 16, "k": 3, "stride": 1}, "kernel": 5, "pool": "stats", "head_hidden": 8,
     "blocks": [[16, 2, 1], [24, 1, 2], [24, [1], 4]], "cmn": "cmvn", "dropout": 0.0},
    {"arch": "ds2d", "stem": {"ch": 8, "k": 3, "stride": [2, 1]}, "kernel": 3, "pool": "stats", "head_hidden": 0,
     "blocks": [[12, [2, 1], 2], [16, 2, 1]], "cmn": True, "dropout": 0.0},
]


@pytest.mark.parametrize("mcfg", MODELS)
@pytest.mark.parametrize("wd,tol", [("fp32", 1e-4), ("fp16", 5e-2), ("int8", 0.3)])
def test_lidw_roundtrip(tmp_path: Path, mcfg, wd, tol):
    torch.manual_seed(0)
    if isinstance(mcfg["blocks"][-1][1], list):
        mcfg = {**mcfg, "blocks": [b if not isinstance(b[1], list) else [b[0], 1, b[2]] for b in mcfg["blocks"]]}
    m = LidNet(mcfg, 40, 5)
    # BN の統計をランダム化して畳み込みの検証にする
    for mod in m.modules():
        if isinstance(mod, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)):
            mod.running_mean.uniform_(-0.5, 0.5)
            mod.running_var.uniform_(0.5, 1.5)
    m.eval()
    x = torch.randn(3, 1, 40, 150)
    with torch.no_grad():
        ref = m(x).numpy()
    p = tmp_path / "m.lidw"
    write_lidw(fused_ops(m), p, wd)
    out = run_ops(read_lidw(p), x.numpy())
    assert np.abs(out - ref).max() < tol


def test_viterbi_penalty_suppresses_short_switch():
    emis = np.log(np.array([[0.9, 0.1]] * 5 + [[0.4, 0.6]] + [[0.9, 0.1]] * 5))
    assert viterbi(emis, 0.0)[5] == 1
    assert (viterbi(emis, 2.0) == 0).all()


def test_segment_detects_single_boundary():
    n_frames, win = 2000, 198
    feats = np.zeros((40, n_frames), np.float32)
    feats[0, 1000:] = 1.0  # 後半を言語 1 にする目印
    db = np.full(n_frames, -20.0, np.float32)

    def clf(x):
        frac = x[:, 0, :].mean(1)
        return np.stack([1 - frac * 0.98 - 0.01, frac * 0.98 + 0.01, np.zeros_like(frac), np.zeros_like(frac),
                         np.zeros_like(frac)], 1) + 1e-6

    for method in ("fixed", "overlap", "twostage"):
        r = segment(feats, db, win, clf, 5, BoundaryParams(method=method, min_segment_sec=2.0, conf_threshold=0.0))
        assert len(r["boundaries"]) == 1, method
        assert abs(r["boundaries"][0]["frame"] - 1000) <= (win if method == "fixed" else 60), method


def test_stream_chunking_is_exact():
    from lid.stream import StreamNet

    torch.manual_seed(0)
    m = LidNet(MODELS[1] | {"cmn": True, "blocks": [[16, 2, 1], [24, 1, 2], [24, 2, 4]]}, 40, 5).eval()
    ops = fused_ops(m)
    net = StreamNet(ops, win_frames=150)
    feats = np.random.default_rng(1).standard_normal((40, 1000)).astype(np.float32)
    full = net.frame_features(feats, chunk_out=10_000)
    chunked = net.frame_features(feats, chunk_out=37)
    assert full.shape == chunked.shape == (24, 250)
    assert np.abs(full - chunked).max() < 1e-4
    # 窓が音声全体と一致し移動平均が窓全体を覆う場合、窓ごと推論と一致する
    net_all = StreamNet(ops, win_frames=1000, radius=1000)
    ref = run_ops(ops, feats[None, None])
    assert np.abs(net_all.window_logits(net_all.frame_features(feats), [0]) - ref).max() < 1e-3


# U = unknown(4), None = 発話なし。web/test/parity.test.ts の fillByContext と同じケース
FILL_CASES = [
    ([0, 4, 0], [0, 0, 0]),
    ([0, 4, 1], [0, 4, 1]),
    ([4, 0, 4], [4, 0, 4]),
    ([0, 4, 4, 0], [0, 4, 4, 0]),  # 補完結果を連鎖させない
    ([0, None, 4, None, 0], [0, None, 0, None, 0]),  # 発話なしの区間は飛ばす
    ([0, 4, None], [0, 4, None]),
]


def test_fill_by_context():
    from lid.decision import fill_by_context

    for src, want in FILL_CASES:
        labels = [4 if x is None else x for x in src]
        got = fill_by_context(labels, 4, valid=[x is not None for x in src])
        assert got == [4 if x is None else x for x in want], src
