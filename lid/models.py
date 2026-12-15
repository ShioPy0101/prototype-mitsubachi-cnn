"""軽量言語識別モデル（構成は設定ファイルで自由に指定する）。

arch:
  ds2d : log-mel を 1ch 画像として扱う 2D Depthwise Separable CNN
         stem Conv2D → [Depthwise kxk (stride, 時間方向 dilation) → BN → ReLU → Pointwise 1x1 → BN → ReLU] × N
  ds1d : Mel 帯域をチャネルとして扱う 1D (時間方向) Depthwise Separable CNN（TC-ResNet / MatchboxNet 系、残差なし）
         stem Conv1D(n_mels → C, k) → [Depthwise k (stride, dilation) → BN → ReLU → Pointwise → BN → ReLU] × N
共通:
  cmn  : 窓内で Mel 帯域ごとの時間平均を引く（true）/ さらに標準偏差で割る（"cmvn"）/ なし（false）
  pool : avg（Global Average Pooling）| stats（時間方向の平均と標準偏差を連結する Statistics Pooling）
  head_hidden : 0 なら Linear 1 層、>0 なら Linear → ReLU → Linear
入力: (B, 1, n_mels, frames)。frames は可変。

設定例（configs/train/*.yaml の model）:
  model: {arch: ds1d, stem: {ch: 64, k: 3, stride: 1}, kernel: 5,
          blocks: [[64, 2, 1], [64, 1, 2], [96, 2, 1], [96, 1, 4]], pool: stats, head_hidden: 0, cmn: true}
"""

from __future__ import annotations

import copy

import torch
from torch import nn

# 予備実験で使った初期候補（文字列で指定可能）
PRESETS: dict[str, dict] = {
    "nano": {"arch": "ds2d", "stem": {"ch": 16, "k": 3, "stride": 2}, "kernel": 3,
             "blocks": [[24, 2, 1], [32, 2, 1], [48, 2, 1]], "pool": "avg"},
    "tiny": {"arch": "ds2d", "stem": {"ch": 24, "k": 3, "stride": 2}, "kernel": 3,
             "blocks": [[32, 1, 1], [48, 2, 1], [64, 2, 1], [64, 1, 1], [96, 2, 1]], "pool": "avg"},
    "small": {"arch": "ds2d", "stem": {"ch": 32, "k": 3, "stride": 2}, "kernel": 3,
              "blocks": [[48, 1, 1], [64, 2, 1], [96, 2, 1], [96, 1, 1], [128, 2, 1], [128, 1, 1]], "pool": "avg"},
}


def resolve_model_cfg(cfg: dict) -> dict:
    """学習設定から model 定義（dict）を得る。文字列ならプリセット。cmn/dropout は旧形式（トップレベル）も許可。"""
    m = cfg["model"]
    m = copy.deepcopy(PRESETS[m] if isinstance(m, str) else m)
    m.setdefault("cmn", cfg.get("cmn", True))
    m.setdefault("dropout", cfg.get("dropout", 0.2))
    m.setdefault("pool", "avg")
    m.setdefault("head_hidden", 0)
    m.setdefault("kernel", 3)
    return m


def _pair(v):
    return tuple(v) if isinstance(v, (list, tuple)) else (v, v)


class DS2DBlock(nn.Module):
    def __init__(self, cin, cout, k, stride, dilation):
        super().__init__()
        s = _pair(stride)
        d = (1, dilation)  # dilation は時間方向のみ
        self.dw = nn.Conv2d(cin, cin, k, stride=s, padding=(k // 2, (k // 2) * dilation), dilation=d, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm2d(cin)
        self.pw = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)

    def forward(self, x):
        return torch.relu(self.bn2(self.pw(torch.relu(self.bn1(self.dw(x))))))


class DS1DBlock(nn.Module):
    def __init__(self, cin, cout, k, stride, dilation):
        super().__init__()
        self.dw = nn.Conv1d(cin, cin, k, stride=stride, padding=(k // 2) * dilation, dilation=dilation, groups=cin, bias=False)
        self.bn1 = nn.BatchNorm1d(cin)
        self.pw = nn.Conv1d(cin, cout, 1, bias=False)
        self.bn2 = nn.BatchNorm1d(cout)

    def forward(self, x):
        return torch.relu(self.bn2(self.pw(torch.relu(self.bn1(self.dw(x))))))


class LidNet(nn.Module):
    def __init__(self, mcfg: dict, n_mels: int, num_classes: int):
        super().__init__()
        self.mcfg = mcfg
        self.arch = mcfg["arch"]
        self.cmn = "cmvn" if mcfg["cmn"] == "cmvn" else bool(mcfg["cmn"])
        self.pool_mode = mcfg["pool"]
        st = mcfg["stem"]
        k = int(mcfg["kernel"])
        if self.arch == "ds2d":
            self.stem = nn.Conv2d(1, st["ch"], st["k"], stride=_pair(st["stride"]), padding=st["k"] // 2, bias=False)
            self.stem_bn = nn.BatchNorm2d(st["ch"])
            block = DS2DBlock
        elif self.arch == "ds1d":
            self.stem = nn.Conv1d(n_mels, st["ch"], st["k"], stride=st["stride"], padding=st["k"] // 2, bias=False)
            self.stem_bn = nn.BatchNorm1d(st["ch"])
            block = DS1DBlock
        else:
            raise ValueError(self.arch)
        layers, cin = [], st["ch"]
        for b in mcfg["blocks"]:
            cout, stride, dil = b[0], b[1], (b[2] if len(b) > 2 else 1)
            layers.append(block(cin, cout, k, stride, dil))
            cin = cout
        self.blocks = nn.Sequential(*layers)
        feat = cin * (2 if self.pool_mode == "stats" else 1)
        self.drop = nn.Dropout(float(mcfg["dropout"]))
        hid = int(mcfg["head_hidden"])
        self.hidden = nn.Linear(feat, hid) if hid else None
        self.fc = nn.Linear(hid or feat, num_classes)

    def pool(self, x):
        if self.arch == "ds2d":
            x = x.mean(dim=2)  # (B, C, T)
        if self.pool_mode == "stats":
            mu = x.mean(dim=2)
            sd = torch.sqrt((x - mu[:, :, None]).square().mean(dim=2) + 1e-5)
            return torch.cat([mu, sd], dim=1)
        return x.mean(dim=2)

    def embed(self, x):
        """プーリング後の発話表現（分類層の直前）。話者敵対的学習のヘッドはこれを入力にする（推論・配布物には含めない）。"""
        if self.cmn:
            x = x - x.mean(dim=3, keepdim=True)
            if self.cmn == "cmvn":
                x = x / torch.sqrt(x.square().mean(dim=3, keepdim=True) + 1e-5)
        if self.arch == "ds1d":
            x = x.squeeze(1)
        x = torch.relu(self.stem_bn(self.stem(x)))
        return self.pool(self.blocks(x))

    def forward(self, x):
        x = self.drop(self.embed(x))
        if self.hidden is not None:
            x = torch.relu(self.hidden(x))
        return self.fc(x)


def build_model(cfg: dict, num_classes: int, n_mels: int = 40) -> LidNet:
    return LidNet(resolve_model_cfg(cfg), n_mels, num_classes)


def count_params(model: nn.Module) -> int:
    """推論時のパラメータ数（BN は Conv に畳み込まれるため除外し、畳み込み後のバイアスを加える）。"""
    n = 0
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            n += m.weight.numel() + m.out_channels
        elif isinstance(m, nn.Linear):
            n += m.weight.numel() + m.out_features
    return n


def profile(model: nn.Module, input_shape: tuple[int, ...]) -> dict:
    """MACs（Conv/Linear の積和）、ピーク活性メモリ（バッチ 1・FP32・隣接層の入出力の和の最大）、時間方向の受容野。"""
    macs = 0
    acts: list[int] = [int(torch.Size(input_shape).numel())]

    def hook(m, _inp, out):
        nonlocal macs
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            ksz = 1
            for k in m.kernel_size:
                ksz *= k
            macs += out.numel() // out.shape[0] * (m.in_channels // m.groups) * ksz
            acts.append(out.numel() // out.shape[0])
        elif isinstance(m, nn.Linear):
            macs += m.in_features * m.out_features
            acts.append(m.out_features)

    hooks = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (nn.Conv1d, nn.Conv2d, nn.Linear))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, *input_shape))
    model.train(was)
    for h in hooks:
        h.remove()
    peak = max(a + b for a, b in zip(acts[:-1], acts[1:])) if len(acts) > 1 else acts[0]
    return {"macs": int(macs), "peak_activation_bytes": int(peak * 4), "receptive_field_frames": receptive_field(model)}


def count_macs(model: nn.Module, input_shape: tuple[int, ...]) -> int:
    return profile(model, input_shape)["macs"]


def receptive_field(model: nn.Module) -> int:
    """時間方向の受容野（フレーム数、プーリング前）。"""
    rf, jump = 1, 1
    for m in model.modules():
        if isinstance(m, (nn.Conv1d, nn.Conv2d)):
            rf += (m.kernel_size[-1] - 1) * m.dilation[-1] * jump
            jump *= m.stride[-1]
    return int(rf)
