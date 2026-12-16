"""従来モデル（ベースライン）が何に依存して言語を識別しているかの分析。

  A. 言語ごとの学習話者数・発話時間（FLEURS は WavLM 埋め込みの擬似話者）、学習・評価間の話者の重複
  B. 話者別正解率・混同行列（FLEURS dev/test の擬似話者、新 train の CV/Zeroth 話者 = ベースラインにとって未知の話者）
  C. 基本周波数・スペクトル特性と誤判定の関係
  D. 中間特徴表現から話者・性別を識別できるか（層ごとの線形プローブ。学習済み vs 未学習の同構造）
  E. 未知の男性話者でも同様の性能低下が起きるか（B の性別別の分布）

新 dev / test は使わない（構成選択と最終評価に取っておく）。

使い方:
    python -m lid.analyze_speakers --run runs/f_ds1d_s_mel24_8s --out reports/speaker/baseline_analysis.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import Prepared, fixed_crops
from .eval_speaker import evaluate_split, speaker_ids
from .evaluate import Backend
from .features import FeatureConfig, logmel_np
from .speaker_embed import load_emb

SR = 16000
TARGETS = ["ja_jp", "en_us", "cmn_hans_cn", "ko_kr"]


class Subset(Prepared):
    """Prepared の一部エントリだけを見せる（評価の計算量を抑えるため、言語ごとに話者を上限まで抽出）。"""

    def __init__(self, base: Prepared, keep: list[int]):
        self.root, self.split, self.data, self.labels = base.root, base.split, base.data, base.labels
        self.index = [base.index[i] for i in keep]


def sample_speakers(prep: Prepared, per_lang: int, sources=("cv", "zeroth"), groups=("targets",), sessions: int = 1, seed: int = 0):
    rng = np.random.default_rng(seed)
    by: dict[tuple, dict] = {}
    for i, e in enumerate(prep.index):
        if e.get("source") in sources and e["group"] in groups:
            by.setdefault((e["lang"], e["source"]), {}).setdefault(e["speaker"], []).append(i)
    keep = []
    for (_lang, _src), spk in sorted(by.items()):
        names = sorted(spk)
        rng.shuffle(names)
        for s in names[:per_lang]:
            keep += spk[s][:sessions]
    return sorted(keep)


# ---------------- A. データ ----------------
def data_stats(full: str, spk: str) -> dict:
    ps = json.loads((Path(full) / "pseudo_speakers.json").read_text())
    out = {"pseudo_speaker_threshold": ps["threshold"], "fleurs": {}, "cross_split": {}}
    sets = {}
    for split in ("train", "dev", "test"):
        prep = Prepared(full, split)
        lab = ps["labels"][split]
        for i, e in enumerate(prep.index):
            if e["lang"] not in TARGETS or lab[i] is None:
                continue
            d = out["fleurs"].setdefault(e["lang"], {}).setdefault(split, {"utts": 0, "hours": 0.0, "speakers": set(), "by_gender": {}})
            d["utts"] += 1
            d["hours"] += e["length"] / SR / 3600
            d["speakers"].add(lab[i])
            g = d["by_gender"].setdefault(str(e.get("gender")), {"utts": 0, "speakers": set()})
            g["utts"] += 1
            g["speakers"].add(lab[i])
            sets.setdefault((e["lang"], split), set()).add(lab[i])
    for lang in TARGETS:
        tr = sets.get((lang, "train"), set())
        out["cross_split"][lang] = {f"train&{s}": len(tr & sets.get((lang, s), set())) for s in ("dev", "test")}
        out["cross_split"][lang].update({f"{s}_speakers": len(sets.get((lang, s), set())) for s in ("dev", "test")})
        # 評価側の発話のうち、学習側と同じクラスタに属するものの割合
        for s in ("dev", "test"):
            prep = Prepared(full, s)
            lab = ps["labels"][s]
            idx = [i for i, e in enumerate(prep.index) if e["lang"] == lang and lab[i] is not None]
            out["cross_split"][lang][f"{s}_utts_in_train_clusters"] = round(float(np.mean([lab[i] in tr for i in idx])), 3)
    for lang, v in out["fleurs"].items():
        for split, d in v.items():
            d["hours"] = round(d["hours"], 2)
            d["speakers"] = len(d["speakers"])
            d["by_gender"] = {g: {"utts": x["utts"], "speakers": len(x["speakers"])} for g, x in d["by_gender"].items()}
    out["new_split_summary"] = json.loads((Path(spk) / "summary.json").read_text())["splits"]
    out["nearest_neighbor"] = nn_similarity(full)
    return out


def nn_similarity(full: str) -> dict:
    """FLEURS dev/test の各発話について、同じ言語の train 発話との最大コサイン類似度の分布。
    同一話者の閾値（擬似話者の閾値）を超える割合 = 学習側に同じ話者がいる可能性が高い発話の割合。"""
    thr = 1 - json.loads((Path(full) / "pseudo_speakers.json").read_text())["threshold"]
    mu = load_emb(full, "train", center=False)[2].mean(0, keepdims=True)
    tu, _, te = load_emb(full, "train", center=mu)
    tr = Prepared(full, "train")
    out = {"same_speaker_similarity_threshold": round(thr, 3)}
    for split in ("dev", "test"):
        u, _, e = load_emb(full, split, center=mu)
        prep = Prepared(full, split)
        for lang in TARGETS:
            a = np.array([tr.index[i]["lang"] == lang for i in tu])
            b = np.array([prep.index[i]["lang"] == lang for i in u])
            sims = (e[b] @ te[a].T).max(1)
            out[f"{split}/{lang}"] = {"median_max_sim": round(float(np.median(sims)), 3),
                                      "frac_above_same_speaker_thr": round(float((sims > thr).mean()), 3)}
    return out


# ---------------- C. 音響特徴 ----------------
def f0_track(w: np.ndarray, fmin=60.0, fmax=400.0, frame=800, hop=320, thr=0.2) -> np.ndarray:
    """YIN（累積平均正規化差分関数）による F0 推定。有声フレームの F0（Hz）だけを返す。"""
    if len(w) < frame * 2:
        return np.zeros(0)
    n = (len(w) - frame) // hop + 1
    x = w[np.arange(frame)[None, :] + hop * np.arange(n)[:, None]].astype(np.float64)
    x = x - x.mean(1, keepdims=True)
    db = 10 * np.log10((x**2).sum(1) + 1e-12)
    W = frame // 2  # 差分の積分窓（YIN の W）
    spec = np.fft.rfft(x, 2 * frame, axis=1)
    hi = int(SR / fmin)
    lo = int(SR / fmax)
    # d(τ) = Σ_{j<W} (x_j - x_{j+τ})² = e0 + eτ - 2 r(τ)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x**2, axis=1)], axis=1)
    taus = np.arange(hi + 1)
    e0 = cs[:, W][:, None]
    et = cs[:, taus + W] - cs[:, taus]
    xa = np.fft.rfft(np.where(np.arange(frame)[None, :] < W, x, 0.0), 2 * frame, axis=1)
    r = np.fft.irfft(np.conj(xa) * spec, axis=1)[:, : hi + 1]
    d = np.maximum(e0 + et - 2 * r, 0)
    d[:, 0] = 0
    cm = d[:, 1:] * np.arange(1, hi + 1)[None, :] / np.maximum(np.cumsum(d[:, 1:], axis=1), 1e-12)
    cm = np.concatenate([np.ones((n, 1)), cm], axis=1)
    seg = cm[:, lo : hi + 1]
    below = seg < thr
    first = np.where(below.any(1), below.argmax(1), seg.argmin(1))
    # 閾値を下回った最初の谷の底まで進める
    for _ in range(8):
        nxt = np.minimum(first + 1, seg.shape[1] - 1)
        mv = seg[np.arange(n), nxt] < seg[np.arange(n), first]
        first = np.where(mv, nxt, first)
    val = seg[np.arange(n), first]
    voiced = (val < 0.35) & (db > db.max() - 30)
    return SR / (lo + first[voiced])


def acoustic_features(w: np.ndarray, fcfg: FeatureConfig) -> dict:
    f0 = f0_track(w)
    m = logmel_np(w, fcfg, normalize=False)  # (40, T) ln
    e = m.max(0)
    sp = e > e.max() - 6  # 発話フレーム（大まかに）
    mm = m[:, sp] if sp.sum() > 5 else m
    prof = mm.mean(1)
    bands = np.arange(len(prof))
    tilt = float(np.polyfit(bands, prof, 1)[0])
    pw = np.exp(prof)
    cent = float((pw * bands).sum() / pw.sum())
    hf = float(np.log(pw[-10:].sum() / pw.sum()))
    rms = np.sqrt(np.mean(w**2) + 1e-12)
    env = np.convolve(np.exp(m).sum(0), np.ones(5) / 5, mode="same")
    envl = np.log(env + 1e-9)
    peaks = ((envl[1:-1] > envl[:-2]) & (envl[1:-1] >= envl[2:]) & (envl[1:-1] > np.median(envl))).sum()
    return {"f0_median": float(np.median(f0)) if len(f0) >= 10 else np.nan,
            "f0_iqr": float(np.subtract(*np.percentile(f0, [75, 25]))) if len(f0) >= 10 else np.nan,
            "voiced_frac": float(len(f0) / max(1, (len(w) - 640) // 320 + 1)),
            "spectral_tilt": tilt, "spectral_centroid": cent, "hf_energy": hf,
            "level_db": float(20 * np.log10(rms)), "rate_peaks_per_sec": float(peaks / (len(w) / SR))}


def logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-3, steps: int = 300) -> np.ndarray:
    Xt = torch.from_numpy(np.c_[X, np.ones(len(X))]).float()
    yt = torch.from_numpy(y.astype(np.float32))
    w = torch.zeros(Xt.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=steps)

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(Xt @ w, yt) + l2 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy()


def acoustic_analysis(windows: list[tuple[np.ndarray, int, str, dict]], fcfg: FeatureConfig) -> dict:
    """windows: (wave, correct, speaker, meta)。誤り ~ 標準化した音響特徴 + 言語（固定効果）のロジスティック回帰と、
    F0 五分位ごとの正解率（性別内）、話者間の正解率のばらつきが二項分布の想定を超えるか。"""
    feats = [acoustic_features(w, fcfg) for w, *_ in windows]
    names = list(feats[0])
    F = np.array([[f[k] for k in names] for f in feats], dtype=np.float64)
    err = np.array([1 - c for _, c, _, _ in windows], dtype=np.float64)
    meta = [m for *_, m in windows]
    spk = np.array([s for _, _, s, _ in windows])
    ok = ~np.isnan(F).any(1)
    Fz = (F[ok] - F[ok].mean(0)) / (F[ok].std(0) + 1e-9)
    langs = sorted({m["lang"] for m in meta})
    L = np.array([[m["lang"] == lg for lg in langs[1:]] for m in meta], dtype=np.float64)[ok]
    G = np.array([[m.get("gender") == "FEMALE"] for m in meta], dtype=np.float64)[ok]
    out = {"n_windows": int(ok.sum()), "features": names}
    w_all = logistic(np.c_[Fz, L], err[ok])
    out["logit_coef_error"] = {k: round(float(v), 3) for k, v in zip(names, w_all[: len(names)])}
    w_g = logistic(np.c_[Fz, L, G], err[ok])
    out["logit_coef_error_with_gender"] = {k: round(float(v), 3) for k, v in zip(names + ["female"], list(w_g[: len(names)]) + [w_g[len(names) + len(langs) - 1]])}
    # F0 五分位（性別内）
    f0 = F[:, names.index("f0_median")]
    out["acc_by_f0_quintile"] = {}
    for g in ("MALE", "FEMALE"):
        sel = np.array([m.get("gender") == g for m in meta]) & ~np.isnan(f0)
        if sel.sum() < 50:
            continue
        q = np.quantile(f0[sel], [0.2, 0.4, 0.6, 0.8])
        b = np.digitize(f0[sel], q)
        out["acc_by_f0_quintile"][g] = [{"f0_range": [round(float(f0[sel][b == k].min()), 1), round(float(f0[sel][b == k].max()), 1)],
                                          "n": int((b == k).sum()), "acc": round(float(1 - err[sel][b == k].mean()), 4)} for k in range(5)]
    # 単変量の相関（言語内で平均を引いた後の点双列相関）
    out["within_lang_corr_with_error"] = {}
    for j, k in enumerate(names):
        xs, es = [], []
        for lg in langs:
            s = np.array([m["lang"] == lg for m in meta]) & ~np.isnan(F[:, j])
            if s.sum() > 10:
                xs.append(F[s, j] - F[s, j].mean())
                es.append(err[s] - err[s].mean())
        x, e = np.concatenate(xs), np.concatenate(es)
        out["within_lang_corr_with_error"][k] = round(float(np.corrcoef(x, e)[0, 1]), 3)
    # 話者間のばらつき: 観測された話者別誤り率の分散 vs 誤りが話者と独立な場合（二項分布）の期待分散
    out["speaker_dependence"] = {}
    for lg in langs:
        s = np.array([m["lang"] == lg for m in meta])
        spks = np.unique(spk[s])
        acc = np.array([1 - err[s & (spk == x)].mean() for x in spks])
        n = np.array([(s & (spk == x)).sum() for x in spks])
        p = 1 - err[s].mean()
        exp_var = float(np.mean(p * (1 - p) / n))
        # 話者平均 F0 で説明できる割合（話者別正解率を話者平均 F0 と性別で線形回帰した R²）
        mf0 = np.array([np.nanmean(f0[s & (spk == x)]) if (~np.isnan(f0[s & (spk == x)])).any() else np.nan for x in spks])
        gf = np.array([float(meta[np.flatnonzero(s & (spk == x))[0]].get("gender") == "FEMALE") for x in spks])
        okk = ~np.isnan(mf0)
        r2 = None
        if okk.sum() > 10:
            A = np.c_[mf0[okk], gf[okk], np.ones(okk.sum())]
            coef, *_ = np.linalg.lstsq(A, acc[okk], rcond=None)
            r2 = 1 - ((acc[okk] - A @ coef) ** 2).sum() / (((acc[okk] - acc[okk].mean()) ** 2).sum() + 1e-12)
        out["speaker_dependence"][lg] = {"n_speakers": len(spks), "windows_per_speaker": round(float(n.mean()), 1),
                                        "acc": round(float(p), 4), "observed_var": round(float(acc.var()), 4),
                                        "binomial_expected_var": round(exp_var, 4),
                                        "r2_speaker_acc_by_f0_gender": None if r2 is None else round(float(r2), 3)}
    return out


# ---------------- D. プローブ ----------------
def layer_embeddings(model, featurizer, waves: np.ndarray, device, batch=256) -> dict[str, np.ndarray]:
    """入力（CMN 後の log-Mel）と stem・各ブロック出力の時間方向の平均と標準偏差。"""
    outs: dict[str, list] = {}
    model.eval()
    with torch.no_grad():
        for i in range(0, len(waves), batch):
            x = featurizer(torch.from_numpy(waves[i : i + batch]).to(device))
            x = x - x.mean(dim=3, keepdim=True)
            x = x.squeeze(1)
            reps = {"input_logmel": x}
            h = torch.relu(model.stem_bn(model.stem(x)))
            reps["stem"] = h
            for k, b in enumerate(model.blocks):
                h = b(h)
                reps[f"block{k + 1}"] = h
            for name, r in reps.items():
                st = torch.cat([r.mean(2), r.std(2)], 1)
                outs.setdefault(name, []).append(st.cpu().numpy())
    return {k: np.concatenate(v) for k, v in outs.items()}


def linear_probe(Xtr, ytr, Xte, yte, n_cls, epochs=300, wd=1e-3) -> float:
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    lin = torch.nn.Linear(Xtr.shape[1], n_cls)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=wd)
    xt, yt = torch.from_numpy(Xtr).float(), torch.from_numpy(ytr).long()
    for _ in range(epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(lin(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        return float((lin(torch.from_numpy(Xte).float()).argmax(1).numpy() == yte).mean())


def probe_analysis(be: Backend, prep: Prepared, per_lang: int = 60, win: float = 3.0) -> dict:
    """新 train の CV 話者（2 セッション以上）で、セッション 1 の窓で学習・セッション 2 の窓で評価する話者識別プローブ。
    発話内容が異なる窓で同じ話者を当てられるか = 表現に話者情報が残っているか。"""
    from .models import LidNet

    by: dict[tuple, dict] = {}
    for i, e in enumerate(prep.index):
        if e.get("source") == "cv" and e["group"] == "targets":
            by.setdefault(e["lang"], {}).setdefault(e["speaker"], []).append(i)
    rng = np.random.default_rng(0)
    L = int(win * SR)
    items = []  # (wave, lang, speaker, session, gender)
    for lang, spk in sorted(by.items()):
        names = [s for s in sorted(spk) if len(spk[s]) >= 2 and all(prep.index[i]["length"] >= 2 * L for i in spk[s][:2])]
        rng.shuffle(names)
        for s in names[:per_lang]:
            for sess, i in enumerate(spk[s][:2]):
                e = prep.index[i]
                for k in range(min(4, e["length"] // L)):
                    items.append((prep.wave(i, k * L, L), lang, s, sess, e.get("gender")))
    waves = np.stack([w for w, *_ in items])
    meta = items
    torch.manual_seed(0)
    rand = LidNet(be.model.mcfg, be.fcfg.n_mels, len(be.labels)).to(be.device)
    reps = {"trained": layer_embeddings(be.model, be.featurizer, waves, be.device),
            "random_init": layer_embeddings(rand, be.featurizer, waves, be.device)}
    out = {"window_sec": win, "n_windows": len(items), "per_lang_speakers": {}, "speaker_id": {}, "gender": {}, "language": {}}
    langs = sorted({m[1] for m in meta})
    for lang in langs:
        sel = np.array([m[1] == lang for m in meta])
        spks = sorted({m[2] for m in np.array(meta, dtype=object)[sel]})
        out["per_lang_speakers"][lang] = len(spks)
    sess = np.array([m[3] for m in meta])
    for kind, R in reps.items():
        for layer, X in R.items():
            if kind == "random_init" and layer == "input_logmel":
                continue
            accs = []
            for lang in langs:
                sel = np.array([m[1] == lang for m in meta])
                spks = sorted({m[2] for m, s in zip(meta, sel) if s})
                y = np.array([spks.index(m[2]) if s else -1 for m, s in zip(meta, sel)])
                tr, te = sel & (sess == 0), sel & (sess == 1)
                accs.append(linear_probe(X[tr], y[tr], X[te], y[te], len(spks)))
            out["speaker_id"][f"{kind}/{layer}"] = round(float(np.mean(accs)), 4)
            g = np.array([{"MALE": 0, "FEMALE": 1}.get(m[4], -1) for m in meta])
            gs = g >= 0
            out["gender"][f"{kind}/{layer}"] = round(linear_probe(X[gs & (sess == 0)], g[gs & (sess == 0)], X[gs & (sess == 1)], g[gs & (sess == 1)], 2), 4)
            ly = np.array([langs.index(m[1]) for m in meta])
            out["language"][f"{kind}/{layer}"] = round(linear_probe(X[sess == 0], ly[sess == 0], X[sess == 1], ly[sess == 1], len(langs)), 4)
    out["chance_speaker_id"] = round(float(np.mean([1 / n for n in out["per_lang_speakers"].values()])), 4)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/f_ds1d_s_mel24_8s")
    ap.add_argument("--full", default="data/prepared/full")
    ap.add_argument("--spk", default="data/prepared/spk")
    ap.add_argument("--per-lang", type=int, default=300)
    ap.add_argument("--out", default="reports/speaker/baseline_analysis.json")
    ap.add_argument("--only", default="A,B,C,D")
    args = ap.parse_args(argv)
    be = Backend(Path(args.run), None, "cuda" if torch.cuda.is_available() else "cpu")
    outp = Path(args.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    res = json.loads(outp.read_text()) if outp.exists() else {}
    res["run"] = Path(args.run).name
    only = set(args.only.split(","))
    if "A" in only:
        res["A_data"] = data_stats(args.full, args.spk)
        print("A done")
    unseen = Subset(Prepared(args.spk, "train"), sample_speakers(Prepared(args.spk, "train"), args.per_lang))
    if "B" in only:
        res["B_per_speaker"] = {}
        for name, prep, root, split in (("fleurs_dev", Prepared(args.full, "dev"), args.full, "dev"),
                                        ("fleurs_test_seen", Prepared(args.full, "test"), args.full, "test"),
                                        ("cv_zeroth_unseen_speakers", unseen, args.spk, "train")):
            r = evaluate_split(be.logits, prep, root, split, be.labels, lengths=(3.0, 8.0), snrs=(), keep_logits=True)
            for L, e in r.items():
                # 下位 10% の話者と残りの話者の混同行列（対象言語のみ）
                spk_ids = speaker_ids(prep, root, split)
                tbl = e["speakers"]["per_speaker"]
                worst = set(list(tbl)[: max(1, int(np.ceil(0.1 * len(tbl))))])
                lg, y, utts = e.pop("_logits"), e.pop("_y"), e.pop("_utts")
                cm = {"worst10": np.zeros((5, 5), int), "rest": np.zeros((5, 5), int)}
                for k in range(len(y)):
                    if y[k] < 0 or be.labels[y[k]] == "unknown":
                        continue
                    key = "worst10" if str(spk_ids[utts[k]]) in worst else "rest"
                    cm[key][y[k], lg[k].argmax()] += 1
                e["confusion_worst10_vs_rest"] = {k: v.tolist() for k, v in cm.items()}
            res["B_per_speaker"][name] = r
            print("B", name, {L: (e["crop"]["macro_f1"], e["speakers"]["mean"], e["speakers"]["bottom10_mean"]) for L, e in r.items()})
    if "C" in only:
        fc40 = FeatureConfig()
        res["C_acoustic"] = {}
        for name, prep, root, split in (("cv_zeroth_unseen_speakers", unseen, args.spk, "train"),
                                        ("fleurs_test_seen", Prepared(args.full, "test"), args.full, "test")):
            waves, y, utts = fixed_crops(prep, 8.0, n_crops=3)
            spk_ids = speaker_ids(prep, root, split)
            pred = be.logits(waves).argmax(1)
            sel = [k for k in range(len(y)) if prep.labels[y[k]] != "unknown"]
            wins = [(waves[k], int(pred[k] == y[k]), str(spk_ids[utts[k]]), prep.index[utts[k]]) for k in sel]
            res["C_acoustic"][name] = acoustic_analysis(wins, fc40)
            print("C", name, res["C_acoustic"][name]["logit_coef_error"])
    if "D" in only:
        res["D_probe"] = probe_analysis(be, Prepared(args.spk, "train"))
        print("D", res["D_probe"]["speaker_id"])
    outp.write_text(json.dumps(res, indent=1, ensure_ascii=False, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("saved", outp)


if __name__ == "__main__":
    main()
