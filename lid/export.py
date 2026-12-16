"""ONNX エクスポート・INT8 静的量子化・ブラウザ直接推論用の重みファイル生成と比較。

出力 (artifacts/<run>/):
  model.fp32.onnx   FP32（BN は Conv に畳み込み済み）
  model.int8.onnx   INT8 静的量子化（QDQ, 重みはチャネル別）。キャリブレーションは学習データのみ
  model.lidw        TypeScript 直接推論用: BN 畳み込み済み重みをチャネル別 int8 量子化した独自形式
  features.json, labels.json
  export_report.json  容量・精度 (dev)・推論速度

使い方:
    python -m lid.export --run runs/tiny_2s
"""

from __future__ import annotations

import argparse
import gzip
import json
import shutil
import struct
import time
from pathlib import Path

import numpy as np
import onnx
import torch
import yaml
from torch import nn

from .data import Prepared, fixed_crops
from .features import FeatureConfig, TorchLogMel
from .metrics import classification_report
from .models import LidNet, build_model, count_params, profile

LIDW_MAGIC = b"LIDW"
LIDW_VERSION = 2
WDTYPES = ("int8", "fp16", "fp32")


def load_model(run: Path) -> tuple[LidNet, dict, list[str]]:
    ck = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    labels = ck["labels"]
    fcfg = FeatureConfig.load(run / "features.json")
    m = build_model(ck["cfg"], len(labels), fcfg.n_mels)
    m.load_state_dict(ck["model"])
    return m.eval(), ck["cfg"], labels


def fuse_conv_bn(conv, bn) -> tuple[np.ndarray, np.ndarray]:
    w = conv.weight.detach().double()
    scale = bn.weight.detach().double() / torch.sqrt(bn.running_var.double() + bn.eps)
    b = bn.bias.detach().double() - bn.running_mean.double() * scale
    if conv.bias is not None:
        b = b + conv.bias.detach().double() * scale
    shape = (-1,) + (1,) * (w.dim() - 1)
    return (w * scale.view(shape)).float().numpy(), b.float().numpy()


def _conv_op(conv, bn) -> dict:
    """Conv1d/Conv2d + BN を 2D 畳み込み（1D は高さ 1）の演算記述に変換する。"""
    w, b = fuse_conv_bn(conv, bn)
    if isinstance(conv, nn.Conv1d):
        w = w[:, :, None, :]
        k, s, d, p = (1, conv.kernel_size[0]), (1, conv.stride[0]), (1, conv.dilation[0]), (0, conv.padding[0])
    else:
        k, s, d, p = conv.kernel_size, conv.stride, conv.dilation, conv.padding
    return {"op": "conv", "kernel": list(k), "stride": list(s), "dilation": list(d), "pad": list(p),
            "groups": conv.groups, "cin": conv.in_channels, "cout": conv.out_channels, "relu": True, "w": w, "b": b}


def fused_ops(m: LidNet) -> list[dict]:
    """推論グラフを演算列に変換する（TS 直接推論 web/src/infer/lidw.ts と同じ意味）。"""
    ops: list[dict] = []
    if m.cmn:
        ops.append({"op": "cmn", "mode": m.cmn})
    if m.arch == "ds1d":
        ops.append({"op": "to1d"})  # (C, F, T) -> (C*F, 1, T)
    ops.append(_conv_op(m.stem, m.stem_bn))
    for blk in m.blocks:
        ops.append(_conv_op(blk.dw, blk.bn1))
        ops.append(_conv_op(blk.pw, blk.bn2))
    ops.append({"op": "pool", "mode": m.pool_mode})
    if m.hidden is not None:
        ops.append({"op": "linear", "cin": m.hidden.in_features, "cout": m.hidden.out_features, "relu": True,
                    "w": m.hidden.weight.detach().numpy(), "b": m.hidden.bias.detach().numpy()})
    ops.append({"op": "linear", "cin": m.fc.in_features, "cout": m.fc.out_features, "relu": False,
                "w": m.fc.weight.detach().numpy(), "b": m.fc.bias.detach().numpy()})
    return ops


def quantize_per_channel(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = w.reshape(w.shape[0], -1)
    scale = np.maximum(np.abs(flat).max(1), 1e-12) / 127.0
    q = np.clip(np.round(flat / scale[:, None]), -127, 127).astype(np.int8)
    return q.reshape(w.shape), scale.astype(np.float32)


def stored_weight(w: np.ndarray, wdtype: str) -> np.ndarray:
    """保存形式で丸めた重み（FP32 に戻した値）。"""
    if wdtype == "int8":
        q, s = quantize_per_channel(w)
        return (q.reshape(q.shape[0], -1).astype(np.float32) * s[:, None]).reshape(w.shape)
    if wdtype == "fp16":
        return w.astype(np.float16).astype(np.float32)
    return w.astype(np.float32)


def write_lidw(ops: list[dict], path: Path, wdtype: str = "int8") -> None:
    """形式 v2: 'LIDW' | u32 version | u32 header_len | header JSON | payload（4 byte 境界）。
    header = {"wdtype", "ops": [...]}。重みを持つ演算は payload の offset に
      int8: [scale f32 × cout][bias f32 × cout][weight int8 × numel]
      fp16: [bias f32 × cout][weight f16 × numel]
      fp32: [bias f32 × cout][weight f32 × numel]"""
    header: dict = {"wdtype": wdtype, "ops": []}
    payload = bytearray()
    for op in ops:
        ent = {k: v for k, v in op.items() if k not in ("w", "b")}
        if "w" in op:
            while len(payload) % 4:
                payload.append(0)
            ent["offset"] = len(payload)
            b = op["b"].astype("<f4").tobytes()
            if wdtype == "int8":
                q, s = quantize_per_channel(op["w"])
                payload += s.astype("<f4").tobytes() + b + q.tobytes()
            elif wdtype == "fp16":
                payload += b + op["w"].astype("<f2").tobytes()
            else:
                payload += b + op["w"].astype("<f4").tobytes()
        header["ops"].append(ent)
    hj = json.dumps(header, separators=(",", ":")).encode()
    hj += b" " * ((4 - (12 + len(hj)) % 4) % 4)
    path.write_bytes(LIDW_MAGIC + struct.pack("<II", LIDW_VERSION, len(hj)) + hj + bytes(payload))


def read_lidw(path: Path) -> list[dict]:
    """lidw を読み、重みを FP32 に展開した演算列を返す。"""
    buf = path.read_bytes()
    assert buf[:4] == LIDW_MAGIC, "not a LIDW file"
    ver, hlen = struct.unpack("<II", buf[4:12])
    assert ver == LIDW_VERSION, ver
    header = json.loads(buf[12 : 12 + hlen])
    base = 12 + hlen
    wd = header["wdtype"]
    ops = []
    for h in header["ops"]:
        op = dict(h)
        if "offset" in h:
            cout = h["cout"]
            if h["op"] == "conv":
                shape = (cout, h["cin"] // h["groups"], h["kernel"][0], h["kernel"][1])
            else:
                shape = (cout, h["cin"])
            n = int(np.prod(shape))
            off = base + h["offset"]
            if wd == "int8":
                s = np.frombuffer(buf, "<f4", cout, off)
                op["b"] = np.frombuffer(buf, "<f4", cout, off + 4 * cout).copy()
                q = np.frombuffer(buf, np.int8, n, off + 8 * cout).reshape(cout, -1)
                op["w"] = (q.astype(np.float32) * s[:, None]).reshape(shape)
            else:
                op["b"] = np.frombuffer(buf, "<f4", cout, off).copy()
                dt = "<f2" if wd == "fp16" else "<f4"
                op["w"] = np.frombuffer(buf, dt, n, off + 4 * cout).astype(np.float32).reshape(shape)
        ops.append(op)
    return ops


def run_ops(ops: list[dict], x: np.ndarray) -> np.ndarray:
    """演算列の参照実装（バッチ対応）。x: (B, 1, M, T) -> (B, K)"""
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    with torch.no_grad():
        for op in ops:
            k = op["op"]
            if k == "cmn":
                t = t - t.mean(dim=3, keepdim=True)
                if op["mode"] == "cmvn":
                    t = t / torch.sqrt(t.square().mean(dim=3, keepdim=True) + 1e-5)
            elif k == "to1d":
                t = t.reshape(t.shape[0], t.shape[1] * t.shape[2], 1, t.shape[3])
            elif k == "conv":
                t = torch.nn.functional.conv2d(t, torch.from_numpy(op["w"]), torch.from_numpy(op["b"]), stride=op["stride"],
                                               padding=op["pad"], dilation=op["dilation"], groups=op["groups"])
                t = torch.relu(t) if op["relu"] else t
            elif k == "pool":
                t = t.mean(dim=2)
                if op["mode"] == "stats":
                    mu = t.mean(dim=2)
                    t = torch.cat([mu, torch.sqrt((t - mu[:, :, None]).square().mean(dim=2) + 1e-5)], dim=1)
                else:
                    t = t.mean(dim=2)
            elif k == "linear":
                t = t @ torch.from_numpy(op["w"]).T + torch.from_numpy(op["b"])
                t = torch.relu(t) if op["relu"] else t
    return t.numpy()


def export_onnx(m: LidNet, path: Path, n_mels: int, frames: int) -> None:
    dummy = torch.zeros(1, 1, n_mels, frames)
    torch.onnx.export(m, dummy, str(path), input_names=["features"], output_names=["logits"],
                      dynamic_axes={"features": {0: "batch", 3: "frames"}, "logits": {0: "batch"}},
                      opset_version=17, do_constant_folding=True, dynamo=False)
    onnx.checker.check_model(onnx.load(str(path)))


def quantize_int8(fp32: Path, out: Path, calib: np.ndarray) -> None:
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter(calib[i : i + 1] for i in range(len(calib)))

        def get_next(self):
            x = next(self.it, None)
            return None if x is None else {"features": x}

    pre = out.with_suffix(".pre.onnx")
    quant_pre_process(str(fp32), str(pre), skip_symbolic_shape=True)
    quantize_static(str(pre), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
    pre.unlink()


def bench_ort(path: Path, x: np.ndarray, runs: int = 200) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    t0 = time.perf_counter()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    init_ms = (time.perf_counter() - t0) * 1000
    for _ in range(10):
        sess.run(None, {"features": x})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"features": x})
    return {"init_ms": round(init_ms, 2), "infer_ms": round((time.perf_counter() - t0) * 1000 / runs, 4)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--calib", type=int, default=512, help="キャリブレーション用クロップ数（学習データのみ）")
    args = ap.parse_args(argv)
    run = Path(args.run)
    out = Path(args.out) / run.name
    out.mkdir(parents=True, exist_ok=True)
    m, cfg, labels = load_model(run)
    fcfg = FeatureConfig.load(run / "features.json")
    crop = float(cfg["crop_sec"])
    frames = fcfg.num_frames(int(crop * 16000))
    feat = TorchLogMel(fcfg, "cpu")
    shutil.copy(run / "features.json", out / "features.json")
    (out / "labels.json").write_text(json.dumps(labels))

    fp32, int8, lidw = out / "model.fp32.onnx", out / "model.int8.onnx", out / "model.lidw"
    export_onnx(m, fp32, fcfg.n_mels, frames)

    # キャリブレーション: 学習データのクロップ（拡張なし）のみ
    train = Prepared(cfg["data"], "train")
    rng = np.random.default_rng(0)
    # 学習データからエントリを無作為に選んでから切り出す（学習データ全体を切り出すとメモリに載らない）
    labeled = [i for i, e in enumerate(train.index) if e["label"] >= 0]
    pick = sorted(rng.choice(len(labeled), size=min(args.calib, len(labeled)), replace=False))
    tw, _, _ = fixed_crops(train, crop, n_crops=1, indices=[labeled[k] for k in pick])
    with torch.no_grad():
        calib = feat(torch.from_numpy(tw)).numpy()
    quantize_int8(fp32, int8, calib)
    fp16 = out / "model.fp16.onnx"
    from onnxruntime.transformers.float16 import convert_float_to_float16

    onnx.save(convert_float_to_float16(onnx.load(str(fp32)), keep_io_types=True), str(fp16))
    ops = fused_ops(m)
    lidw_paths = {}
    for wd in WDTYPES:
        p = out / ("model.lidw" if wd == "int8" else f"model.{wd}.lidw")
        write_lidw(ops, p, wd)
        lidw_paths[wd] = p

    # 比較（dev のみ。test は最終報告の evaluate で使う）
    dev = Prepared(cfg["data"], "dev")
    vw, vy, _ = fixed_crops(dev, crop, n_crops=3)
    with torch.no_grad():
        vf = feat(torch.from_numpy(vw)).numpy()
    import onnxruntime as ort

    prof = profile(m, (1, fcfg.n_mels, frames))
    rep: dict = {"run": run.name, "model_cfg": m.mcfg, "crop_sec": crop, "frames": frames, "n_mels": fcfg.n_mels,
                 "params": count_params(m), **prof, "formats": {}}
    with torch.no_grad():
        pt_logits = m(torch.from_numpy(vf)).numpy()
    r = classification_report(vy, pt_logits.argmax(1), labels)
    rep["formats"]["pytorch_fp32"] = {"dev": {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]}}
    for name, path in (("onnx_fp32", fp32), ("onnx_fp16", fp16), ("onnx_int8", int8)):
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        lg = np.concatenate([sess.run(None, {"features": vf[i : i + 256]})[0] for i in range(0, len(vf), 256)])
        r = classification_report(vy, lg.argmax(1), labels)
        rep["formats"][name] = {
            "bytes": path.stat().st_size, "gzip_bytes": len(gzip.compress(path.read_bytes(), 9)),
            "dev": {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]},
            "agreement_with_pytorch": round(float((lg.argmax(1) == pt_logits.argmax(1)).mean()), 4),
            "max_abs_logit_diff": round(float(np.abs(lg - pt_logits).max()), 5),
            "ort_python_cpu_1thread": bench_ort(path, vf[:1]),
        }
    for wd, path in lidw_paths.items():
        ops_r = read_lidw(path)
        lg = np.concatenate([run_ops(ops_r, vf[i : i + 512]) for i in range(0, len(vf), 512)])
        r = classification_report(vy, lg.argmax(1), labels)
        rep["formats"][f"lidw_{wd}"] = {
            "bytes": path.stat().st_size, "gzip_bytes": len(gzip.compress(path.read_bytes(), 9)),
            "dev": {"accuracy": r["accuracy"], "macro_f1": r["macro_f1"]},
            "agreement_with_pytorch": round(float((lg.argmax(1) == pt_logits.argmax(1)).mean()), 4),
            "max_abs_logit_diff": round(float(np.abs(lg - pt_logits).max()), 5),
        }
    (out / "export_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: v for k, v in rep.items() if k != "model_cfg"}, indent=1))


if __name__ == "__main__":
    main()
