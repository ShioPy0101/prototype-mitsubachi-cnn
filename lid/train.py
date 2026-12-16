"""学習スクリプト。AdamW + CrossEntropyLoss + Early Stopping（検証データの Macro F1）。

テストデータは一切読まない。モデル選定・早期終了は dev (validation) のみで行う。

使い方:
    python -m lid.train --config configs/train/base.yaml --name tiny_2s [--set model=nano crop_sec=1.0 aug.enabled=false]
    python -m lid.train --name tiny_2s --resume   # runs/tiny_2s/last.pt から再開
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader

from .augment import AugConfig
from .data import Prepared, TrainCrops, fixed_crops
from .features import FeatureConfig, TorchLogMel, feature_config_from
from .metrics import classification_report
from .models import build_model, count_params, profile, resolve_model_cfg


def apply_overrides(cfg: dict, sets: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for s in sets:
        key, val = s.split("=", 1)
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            d = d.setdefault(p, {})
        d[parts[-1]] = yaml.safe_load(val)
    return cfg


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class SpeakerAdversary(nn.Module):
    """話者敵対的学習のヘッド（Gradient Reversal Layer + 話者分類 MLP）。学習時のみ使い、best.pt のモデル本体には含めない。"""

    def __init__(self, dim: int, n_speakers: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, n_speakers))

    def forward(self, emb, lam: float):
        return self.net(GradReverse.apply(emb, lam))


def spec_augment(x: torch.Tensor, aug: AugConfig) -> torch.Tensor:
    """SpecAugment（時間・周波数マスク）。x: (B, 1, M, T)。マスク値は 0（正規化後の平均）。"""
    B, _, M, T = x.shape
    dev = x.device
    mask = torch.ones(B, 1, M, T, device=dev)
    for _ in range(aug.spec_freq_masks):
        w = torch.randint(0, aug.spec_freq_width + 1, (B,), device=dev)
        s = (torch.rand(B, device=dev) * (M - w).clamp(min=1)).long()
        ar = torch.arange(M, device=dev)[None, :]
        mask *= ~((ar >= s[:, None]) & (ar < (s + w)[:, None]))[:, None, :, None]
    for _ in range(aug.spec_time_masks):
        w = torch.randint(0, aug.spec_time_width + 1, (B,), device=dev)
        s = (torch.rand(B, device=dev) * (T - w).clamp(min=1)).long()
        ar = torch.arange(T, device=dev)[None, :]
        mask *= ~((ar >= s[:, None]) & (ar < (s + w)[:, None]))[:, None, None, :]
    return x * mask


def freq_warp(x: torch.Tensor, aug: AugConfig) -> torch.Tensor:
    """Mel 軸を係数 α で線形に伸縮する（端はクランプ）。x: (B, 1, M, T)"""
    B, _, M, _ = x.shape
    dev = x.device
    lo, hi = aug.warp_range
    alpha = torch.empty(B, device=dev).uniform_(lo, hi)
    alpha = torch.where(torch.rand(B, device=dev) < aug.p_freq_warp, alpha, torch.ones_like(alpha))
    src = (torch.arange(M, device=dev)[None, :] * alpha[:, None]).clamp(0, M - 1)  # (B, M)
    i0 = src.floor().long()
    i1 = (i0 + 1).clamp(max=M - 1)
    w = (src - i0)[:, None, :, None]
    g0 = torch.gather(x, 2, i0[:, None, :, None].expand(-1, 1, -1, x.shape[3]))
    g1 = torch.gather(x, 2, i1[:, None, :, None].expand(-1, 1, -1, x.shape[3]))
    return g0 * (1 - w) + g1 * w


@torch.no_grad()
def predict_waves(model, featurizer, waves: np.ndarray, device, batch: int = 512) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(waves), batch):
        x = torch.from_numpy(waves[i : i + batch]).to(device)
        out.append(model(featurizer(x)).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train/base.yaml")
    ap.add_argument("--name", required=True)
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args(argv)

    run = Path(args.runs) / args.name
    if args.resume:
        cfg = yaml.safe_load((run / "config.yaml").read_text())
    else:
        cfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
        if (run / "last.pt").exists():
            raise SystemExit(f"{run} は既に存在します。--resume を使うか別名にしてください")
        run.mkdir(parents=True, exist_ok=True)
        (run / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_root = Path(cfg["data"])
    fcfg = feature_config_from(cfg.get("features", "features.json"), data_root)
    fcfg.save(run / "features.json")
    train = Prepared(data_root, "train")
    dev = Prepared(data_root, "dev")
    labels = train.labels
    (run / "labels.json").write_text(json.dumps(labels))
    aug = AugConfig.from_dict(cfg.get("aug"))
    crop_sec = float(cfg["crop_sec"])
    teacher_spec = cfg.get("teacher")
    teacher_npz = None
    if teacher_spec and str(teacher_spec).startswith("npz:"):
        teacher_npz = str(data_root / str(teacher_spec)[4:])
    from .eval_speaker import speaker_ids

    ds = TrainCrops(train, crop_sec, aug, crops_per_utt=int(cfg.get("crops_per_utt", 2)), seed=seed,
                    noise_dir=cfg.get("noise_dir"), teacher_npz=teacher_npz, fill=cfg.get("crop_fill", "pad"),
                    speakers=speaker_ids(train, data_root, "train"))
    if cfg.get("train_sources"):  # 学習に使うデータ源の限定（データ追加の効果を切り分ける比較用）
        src = set(cfg["train_sources"])
        ds.items = [i for i in ds.items if train.index[i].get("source", "fleurs") in src]
    balance = cfg.get("balance", "lang_gender")
    # samples_per_epoch: 1 エポックのクロップ数（データ量が違う設定間で学習時間を揃える）。省略時は発話数 × crops_per_utt
    n_samples = int(cfg.get("samples_per_epoch") or len(ds))
    w = ds.sample_weights(balance)
    w = np.tile(w[: len(ds.items)] / w[: len(ds.items)].sum(), len(ds) // len(ds.items))
    sampler = torch.utils.data.WeightedRandomSampler(torch.as_tensor(w / w.sum()), num_samples=n_samples,
                                                     replacement=True, generator=torch.Generator().manual_seed(seed))
    dl = DataLoader(ds, batch_size=int(cfg["batch_size"]), sampler=sampler, num_workers=int(cfg.get("num_workers", 8)),
                    drop_last=True, persistent_workers=False, pin_memory=True)
    vw, vy, _ = fixed_crops(dev, crop_sec, n_crops=int(cfg.get("val_crops", 3)))

    model = build_model(cfg, len(labels), fcfg.n_mels).to(device)
    featurizer = TorchLogMel(fcfg, device)
    frames = fcfg.num_frames(int(crop_sec * 16000))
    info = {"params": count_params(model), **profile(model.cpu(), (1, fcfg.n_mels, frames)), "frames": frames,
            "n_mels": fcfg.n_mels, "model_cfg": resolve_model_cfg(cfg)}
    model.to(device)
    print(f"[{args.name}] params={info['params']} MACs={info['macs']} RF={info['receptive_field_frames']} "
          f"train={len(ds)} val_crops={len(vw)}")

    # Knowledge Distillation: 教師モデル（推論時には使わない）のソフトラベルを併用
    teacher = None
    kd_alpha = float(cfg.get("kd_alpha", 0.7))
    kd_temp = float(cfg.get("kd_temp", 2.0))
    if teacher_npz:
        print(f"teacher (precomputed)={teacher_npz} alpha={kd_alpha} T={kd_temp}")
    elif teacher_spec:
        trun = Path(cfg["teacher"])
        tck = torch.load(trun / "best.pt", map_location="cpu", weights_only=False)
        tf = FeatureConfig.load(trun / "features.json")
        teacher = build_model(tck["cfg"], len(labels), tf.n_mels)
        teacher.load_state_dict(tck["model"])
        teacher.to(device).eval()
        t_feat = TorchLogMel(tf, device)
        print(f"teacher={trun} alpha={kd_alpha} T={kd_temp}")

    # 話者敵対的学習（GRL）: grl: {weight, lambda, min_entries}。λ は DANN と同じく 0 → lambda へ漸増
    grl_cfg = cfg.get("grl") or {}
    adversary = None
    if grl_cfg.get("weight", 0) > 0:
        min_e = int(grl_cfg.get("min_entries", 2))
        cnt: dict[int, int] = {}
        for i in ds.items:
            s_ = ds.speakers[i]
            if s_ is not None:
                cnt[ds.spk_index[str(s_)]] = cnt.get(ds.spk_index[str(s_)], 0) + 1
        keep = sorted(k for k, c in cnt.items() if c >= min_e)
        spk_map = torch.full((len(ds.spk_index) + 1,), -1, dtype=torch.long)
        spk_map[torch.tensor(keep, dtype=torch.long)] = torch.arange(len(keep))
        spk_map = spk_map.to(device)
        with torch.no_grad():
            dim = model.embed(torch.zeros(1, 1, fcfg.n_mels, frames, device=device)).shape[1]
        adversary = SpeakerAdversary(dim, len(keep), int(grl_cfg.get("hidden", 256))).to(device)
        print(f"GRL: speakers={len(keep)} weight={grl_cfg['weight']} lambda={grl_cfg.get('lambda', 1.0)}")
    params = list(model.parameters()) + (list(adversary.parameters()) if adversary is not None else [])
    opt = torch.optim.AdamW(params, lr=float(cfg["lr"]), weight_decay=float(cfg.get("weight_decay", 0.01)))
    epochs = int(cfg["epochs"])
    steps_per_epoch = len(dl)
    warmup = int(cfg.get("warmup_epochs", 1)) * steps_per_epoch

    def lr_lambda(step):
        if step < warmup:
            return (step + 1) / warmup
        p = (step - warmup) / max(1, epochs * steps_per_epoch - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    crit = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))
    state = {"epoch": 0, "best": -1.0, "best_epoch": -1, "bad": 0, "history": []}
    if args.resume:
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if adversary is not None and "adversary" in ck:
            adversary.load_state_dict(ck["adversary"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        state = ck["state"]
        torch.set_rng_state(ck["torch_rng"])
        print(f"resumed from epoch {state['epoch']}")

    patience = int(cfg.get("patience", 8))
    for epoch in range(state["epoch"], epochs):
        t0 = time.time()
        ds.set_epoch(epoch)
        model.train()
        tot, n = 0.0, 0
        adv_tot, adv_ok, adv_n = 0.0, 0, 0
        for step_i, (x, y, tlogp, spk) in enumerate(dl):
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with torch.no_grad():
                f = featurizer(x)
                if aug.enabled:
                    if aug.p_freq_warp > 0:
                        f = freq_warp(f, aug)
                    f = spec_augment(f, aug)
            if adversary is not None:
                emb = model.embed(f)
                out = model.fc(model.drop(emb)) if model.hidden is None else model.fc(torch.relu(model.hidden(model.drop(emb))))
            else:
                out = model(f)
            loss = crit(out, y)
            tl = None
            if teacher is not None:
                with torch.no_grad():
                    tl = teacher(t_feat(x))  # 教師は拡張後の同じ波形を見る（SpecAugment なし）
            elif teacher_npz:
                tl = tlogp.to(device, non_blocking=True)  # 教師はクリーン音声（拡張前）の窓で計算済み
            if tl is not None:
                kd = nn.functional.kl_div(nn.functional.log_softmax(out / kd_temp, 1), nn.functional.softmax(tl / kd_temp, 1),
                                          reduction="batchmean") * kd_temp**2
                loss = (1 - kd_alpha) * loss + kd_alpha * kd
            if adversary is not None:
                p_ = (epoch + step_i / steps_per_epoch) / epochs
                lam = float(grl_cfg.get("lambda", 1.0)) * (2.0 / (1.0 + math.exp(-10 * p_)) - 1.0)
                tgt_spk = spk_map[spk.to(device).clamp(min=0)]
                tgt_spk = torch.where(spk.to(device) >= 0, tgt_spk, torch.full_like(tgt_spk, -1))
                valid = tgt_spk >= 0
                if valid.any():
                    sl = adversary(emb[valid], lam)
                    adv = nn.functional.cross_entropy(sl, tgt_spk[valid])
                    loss = loss + float(grl_cfg["weight"]) * adv
                    adv_tot += adv.item() * int(valid.sum())
                    adv_ok += int((sl.argmax(1) == tgt_spk[valid]).sum())
                    adv_n += int(valid.sum())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(y)
            n += len(y)
        logits = predict_waves(model, featurizer, vw, device)
        rep = classification_report(vy, logits.argmax(1), labels)
        state["epoch"] = epoch + 1
        rec = {"epoch": epoch + 1, "loss": round(tot / max(1, n), 4), "val_acc": rep["accuracy"],
               "val_macro_f1": rep["macro_f1"], "lr": opt.param_groups[0]["lr"], "sec": round(time.time() - t0, 1)}
        if adversary is not None and adv_n:
            rec.update(adv_loss=round(adv_tot / adv_n, 4), adv_acc=round(adv_ok / adv_n, 4))
        state["history"].append(rec)
        improved = rep["macro_f1"] > state["best"]
        if improved:
            state["best"], state["best_epoch"], state["bad"] = rep["macro_f1"], epoch + 1, 0
            torch.save({"model": model.state_dict(), "cfg": cfg, "labels": labels, "epoch": epoch + 1,
                        "val": rep}, run / "best.pt")
        else:
            state["bad"] += 1
        ck_last = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                   "state": state, "torch_rng": torch.get_rng_state()}
        if adversary is not None:
            ck_last["adversary"] = adversary.state_dict()
        torch.save(ck_last, run / "last.pt")
        print(json.dumps(rec), "*" if improved else "")
        if state["bad"] >= patience:
            print(f"early stop at epoch {epoch + 1} (best {state['best_epoch']})")
            break

    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    summary = {"name": args.name, "crop_sec": crop_sec, "aug": aug.enabled, "teacher": cfg.get("teacher"), **info,
               "best_epoch": state["best_epoch"], "epochs_run": state["epoch"],
               "val": {k: best["val"][k] for k in ("accuracy", "macro_f1", "per_class")}, "history": state["history"]}
    (run / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[{args.name}] best val macro_f1={state['best']:.4f} @ {state['best_epoch']}")


if __name__ == "__main__":
    main()
