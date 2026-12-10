"""階段 2：時序深度學習 baseline（1D-CNN、LSTM、時間序列 ViT），以 LOSO 評估跌倒前兆偵測。

功能：
    讀 make_windows.py 的 X_seq（每個窗口重新取樣到 20 Hz 的 12 個特徵），網路結構見 nets.py。
    評估方式和 baseline_ml.py 完全相同（LOSO 共 17 輪、evaluate.py 的指標），兩邊的數字可以直接比較：
    - 標準化：每個特徵的平均和標準差只用訓練 fold 計算；標準化之後缺值（NaN）填 0，也就是「填平均值」。
    - 類別不平衡：BCE loss 的 pos_weight = 負樣本數 ÷ 正樣本數。
    - 訓練固定 EPOCHS 輪，不用驗證集挑「最好的那一輪」：LOSO 沒有多的受試者當驗證集，
      用測試受試者挑就等於偷看答案。
    - 固定亂數種子。訓練裝置依實測速度選：卷積在 Mac 的 CPU 上很慢，CNN 用 Apple GPU（MPS），
      其餘用 CPU。推論（detector.py）一律用 CPU，一次一個窗口只要不到 1 ms。

用法：
    uv run baseline_dl.py                          # win 1.0，cnn + vit
    uv run baseline_dl.py --models cnn lstm vit --win 0.5 1.0 1.5

輸出：
    outputs/baseline_dl/results.csv、trials_{model}_{win}s.csv   格式同 baseline_ml.py
    cache/oof/{model}_{win}s.npz                                   每個窗口的 out-of-fold 機率
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import LeaveOneGroupOut
from torch import nn

from baseline_ml import OOF_DIR, per_fold_window_metrics, print_table, save_results
from evaluate import N_CONSEC, THR, alarm_metrics, window_metrics
from make_windows import load_windows
from nets import build_net

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "baseline_dl"
SEED = 0
EPOCHS = 15
BATCH = 512
LR = 1e-3
NET_KWARGS = {"cnn": {}, "lstm": {}, "vit": {"patch": 2}}
_MPS = torch.backends.mps.is_available()
DEVICE = {"cnn": "mps" if _MPS else "cpu", "lstm": "cpu", "vit": "cpu"}   # 實測：CNN 在 MPS 快 3 倍，ViT 在 CPU 較快


def standardize_params(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每個特徵（最後一維）在所有窗口、所有取樣點上的平均與標準差，忽略 NaN。"""
    flat = X.reshape(-1, X.shape[-1]).astype(np.float64)
    ok = np.isfinite(flat)
    cnt = ok.sum(0)
    mean = np.where(ok, flat, 0).sum(0) / cnt
    std = np.sqrt(np.where(ok, (flat - mean) ** 2, 0).sum(0) / cnt)
    return mean.astype(np.float32), np.maximum(std, 1e-6).astype(np.float32)


def transform(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return np.nan_to_num((X - mean) / std, nan=0.0).astype(np.float32)


def fit(name: str, X: np.ndarray, y: np.ndarray, n_steps: int, n_feat: int) -> nn.Module:
    torch.manual_seed(SEED)
    dev = DEVICE[name]
    net = build_net(name, n_feat=n_feat, n_steps=n_steps, **NET_KWARGS[name]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=1e-4)
    pos_weight = torch.tensor((y == 0).sum() / max((y == 1).sum(), 1), dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    Xt, yt = torch.from_numpy(X).to(dev), torch.from_numpy(y.astype(np.float32)).to(dev)
    gen = torch.Generator().manual_seed(SEED)
    net.train()
    for _ in range(EPOCHS):
        for b in torch.randperm(len(Xt), generator=gen).split(BATCH):
            b = b.to(dev)
            opt.zero_grad()
            loss_fn(net(Xt[b]), yt[b]).backward()
            opt.step()
    net.eval()
    return net.cpu()


@torch.no_grad()
def predict(net: nn.Module, X: np.ndarray) -> np.ndarray:
    """在 CPU 上預測（和 detector.py 一樣）。"""
    return torch.sigmoid(net.cpu()(torch.from_numpy(X))).numpy().astype(float)


def loso(X: np.ndarray, y: np.ndarray, groups: np.ndarray, name: str) -> np.ndarray:
    prob = np.full(len(y), np.nan)
    _, n_steps, n_feat = X.shape
    for k, (tr, te) in enumerate(LeaveOneGroupOut().split(X, y, groups), 1):
        mean, std = standardize_params(X[tr])          # 只用訓練 fold
        net = fit(name, transform(X[tr], mean, std), y[tr], n_steps, n_feat)
        prob[te] = predict(net, transform(X[te], mean, std))
        print(f"\r  {name}: fold {k}/17（受試者 {groups[te][0]}）", end="", flush=True)
    print()
    assert np.isfinite(prob).all()
    return prob


def run(win: float, name: str, thr: float, n_consec: int) -> dict:
    d = load_windows(win)
    X, meta, trials = d["X_seq"], d["meta"], d["trials"]
    y, groups = meta.label.to_numpy(), meta.subject.to_numpy()
    t0 = time.time()
    prob = loso(X, y, groups, name)
    elapsed = time.time() - t0
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(OOF_DIR / f"{name}_{win}s.npz", prob=prob.astype(np.float32), fold=groups)

    pooled = window_metrics(y, prob, thr)
    folds = per_fold_window_metrics(meta, prob, thr)
    alarm, per_trial = alarm_metrics(meta, trials, prob, thr, n_consec)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    per_trial.to_csv(OUT_DIR / f"trials_{name}_{win}s.csv", index=False)
    return {
        "model": name, "win": win, "thr": thr, "n_consec": n_consec,
        "n_windows": len(y), "n_pos": int(y.sum()),
        "macro_f1_mean": folds.macro_f1.mean(), "macro_f1_std": folds.macro_f1.std(),
        "pre_recall_mean": folds.pre_recall.mean(), "pre_recall_std": folds.pre_recall.std(),
        "pre_precision_pooled": pooled["pre_precision"], "pr_auc_pooled": pooled["pr_auc"],
        "roc_auc_pooled": pooled["roc_auc"],
        **alarm, "train_s": elapsed,
    }


def train_final(name: str, d: dict, out: Path) -> tuple[Path, dict]:
    """export_model.py 用：以全部受試者訓練，存權重，回傳要寫進 config.json 的資訊。"""
    X, y = d["X_seq"], d["meta"].label.to_numpy()
    _, n_steps, n_feat = X.shape
    mean, std = standardize_params(X)
    net = fit(name, transform(X, mean, std), y, n_steps, n_feat)
    path = out / "model.pt"
    torch.save(net.state_dict(), path)
    extra = {
        "net": {"name": name, "kwargs": {"n_feat": n_feat, "n_steps": n_steps, **NET_KWARGS[name]}},
        "standardize": {"mean": mean.tolist(), "std": std.tolist(), "note": "標準化之後缺值填 0"},
        "train": {"epochs": EPOCHS, "batch": BATCH, "lr": LR, "seed": SEED,
                  "n_params": sum(p.numel() for p in net.parameters())},
    }
    return path, extra


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--win", type=float, nargs="+", default=[1.0])
    ap.add_argument("--models", nargs="+", default=["cnn", "vit"], choices=list(NET_KWARGS))
    ap.add_argument("--thr", type=float, default=THR)
    ap.add_argument("--n-consec", type=int, default=N_CONSEC)
    args = ap.parse_args()

    rows = []
    for win in args.win:
        for name in args.models:
            print(f"[win {win}s] {name}")
            rows.append(run(win, name, args.thr, args.n_consec))
    df = save_results(rows, OUT_DIR / "results.csv")
    ml = ROOT / "outputs" / "baseline_ml" / "results.csv"
    both = pd.concat([pd.read_csv(ml), df]) if ml.exists() else df
    both = both[both.win.isin(args.win)].sort_values(["win", "model"])
    print(f"\n門檻 {args.thr}、連續 {args.n_consec} 個窗口才警報；macro-F1 和 recall 是 17 位受試者的平均 ± 標準差\n")
    print_table(both)
    print(f"\n完整結果 → {OUT_DIR / 'results.csv'}")
