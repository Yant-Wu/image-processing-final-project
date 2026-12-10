"""把模型用全部 17 位受試者重新訓練，打包成即時系統（detector.py）可以直接讀的資料夾。

功能：
    LOSO（baseline_ml.py / baseline_dl.py）是用來「評估」的；真正交付的模型要用全部資料重新訓練一次，
    它的預期表現就是 LOSO 的數字。打包的資料夾包含模型檔和 config.json，config.json 記錄即時系統需要的一切：
    窗口長度、取樣率、特徵順序、標準化參數（DL）、警報門檻、訓練時的 git commit、LOSO 結果、檔案的 SHA-256。
    少了任何一項，即時系統的輸入就可能和訓練時不一樣。
    警報門檻的來源（依優先順序）：
        1. 命令列的 --thr / --n-consec（整合測試用，config.json 會註明是手動指定）
        2. tune_threshold.py 用巢狀 LOSO 挑的 outputs/tune_threshold/deploy_{model}_{win}s.json（正式）
        3. 都沒有時用暫定值 THR / N_CONSEC（看過測試結果挑的，不能寫進報告）

用法：
    uv run export_model.py --model xgb                    # → models/fall_xgb_1.0s/，門檻讀 deploy_xgb_1.0s.json
    uv run export_model.py --model xgb rf cnn vit
    uv run export_model.py --model xgb --thr 0.9 --n-consec 3   # 手動指定門檻
    uv run export_model.py --model xgb --out models/test  # 自訂輸出位置

輸出：
    models/fall_{model}_{win}s/config.json
    models/fall_{model}_{win}s/model.ubj（XGBoost）、model.joblib（RF）、model.pt（CNN / ViT 的權重）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import alarm_metrics, window_metrics
from make_windows import load_windows

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
THR = 0.9        # 暫定門檻：看過 LOSO 測試結果挑的，只在還沒跑 tune_threshold.py 的模型上使用
N_CONSEC = 3
NOTE_PROVISIONAL = "暫定值：看過 LOSO 測試結果挑的，只供整合測試，不能寫進報告；請先跑 tune_threshold.py"
NOTE_MANUAL = "手動指定（export_model.py --thr / --n-consec），不是巢狀 LOSO 挑的，不能寫進報告"
NOTE_NESTED = ("巢狀 LOSO 的規則（sensitivity ≥ {sens_min}、lead≥200ms ≥ {lead_min} 的前提下誤報最少）"
               "套在 17 人 LOSO 機率上挑的；報告的成績請用 nested_loso，不要用 loso 裡這組設定的數字（偏樂觀）")
ML_MODELS = ("xgb", "rf")
DL_MODELS = ("cnn", "lstm", "vit")


def _git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "--short", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _loso_summary(model: str, win: float, thr: float, n_consec: int, d: dict) -> dict:
    """LOSO 的結果：baseline 的固定門檻 0.5 / 3，以及這次交付用的門檻（若不同）。"""
    oof = ROOT / "cache" / "oof" / f"{model}_{win}s.npz"
    if not oof.exists():
        return {"note": f"找不到 {oof.name}，請先跑 baseline_ml.py / baseline_dl.py"}
    prob = np.load(oof)["prob"].astype(float)
    out = {}
    for t, n in {(0.5, 3), (thr, n_consec)}:
        am, _ = alarm_metrics(d["meta"], d["trials"], prob, t, n)
        wm = window_metrics(d["meta"].label, prob, t)
        out[f"thr{t}_n{n}"] = {k: (None if pd.isna(v) else round(float(v), 4))
                               for k, v in {**wm, **am}.items()}
    return out


def resolve_threshold(model: str, win: float, thr: float | None, n_consec: int | None) -> dict:
    """決定交付用的門檻，回傳要寫進 config.json 的欄位（thr、n_consec、thr_source、thr_note，正式的另含 nested_loso）。"""
    if thr is not None or n_consec is not None:
        return {"thr": THR if thr is None else thr, "n_consec": N_CONSEC if n_consec is None else n_consec,
                "thr_source": "manual", "thr_note": NOTE_MANUAL}
    from tune_threshold import deploy_path
    p = deploy_path(model, win)
    if not p.exists():
        return {"thr": THR, "n_consec": N_CONSEC, "thr_source": "provisional", "thr_note": NOTE_PROVISIONAL}
    dep = json.loads(p.read_text())
    return {"thr": dep["thr"], "n_consec": dep["n_consec"], "thr_source": f"tune_threshold ({p.name})",
            "thr_note": NOTE_NESTED.format(**dep["rule"]), "nested_loso": dep["nested_loso"]}


def export(model: str, win: float, thr: float | None = None, n_consec: int | None = None,
           out: Path | None = None) -> Path:
    th = resolve_threshold(model, win, thr, n_consec)
    thr, n_consec = th["thr"], th["n_consec"]
    d = load_windows(win)
    meta, cfg = d["meta"], d["cfg"]
    y = meta.label.to_numpy()
    out = out or MODEL_DIR / f"fall_{model}_{win}s"
    out.mkdir(parents=True, exist_ok=True)
    conf = {
        "model": model,
        "input": "stat" if model in ML_MODELS else "seq",
        "win": cfg["win"], "hz": int(cfg["hz"]), "min_valid": cfg["min_valid"], "min_span": cfg["min_span"],
        "lag_s": cfg["lag_s"],
        "feature_names": d["feat_names"], "stat_names": d["stat_names"],
        **{k: v for k, v in th.items() if k != "nested_loso"},
        "trained_on": {"subjects": sorted(int(s) for s in meta.subject.unique()), "n_windows": int(len(y)),
                       "n_pos": int(y.sum()), "date": datetime.now().isoformat(timespec="seconds"),
                       "git": _git_info()},
    }

    if model in ML_MODELS:
        from baseline_ml import make_model
        m = make_model(model, y)
        m.fit(d["X_stat"], y)
        if model == "xgb":
            path = out / "model.ubj"
            m.save_model(path)
        else:
            import joblib
            m[-1].set_params(n_jobs=1)   # 即時系統一次只預測一個窗口，平行化的額外開銷比計算本身還大
            path = out / "model.joblib"
            joblib.dump(m, path, compress=3)
    elif model in DL_MODELS:
        from baseline_dl import train_final
        path, extra = train_final(model, d, out)
        conf.update(extra)
    else:
        raise ValueError(model)

    conf["loso"] = _loso_summary(model, win, thr, n_consec, d)
    if "nested_loso" in th:
        conf["nested_loso"] = th["nested_loso"]   # 連門檻都沒看過測試資料的成績，報告用這個
    conf["files"] = {path.name: _sha256(path)}
    (out / "config.json").write_text(json.dumps(conf, ensure_ascii=False, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", nargs="+", required=True, choices=ML_MODELS + DL_MODELS)
    ap.add_argument("--win", type=float, default=1.0)
    ap.add_argument("--thr", type=float, help="手動指定門檻；不給就讀 tune_threshold.py 的結果")
    ap.add_argument("--n-consec", type=int, help="手動指定連續窗口數；不給就讀 tune_threshold.py 的結果")
    ap.add_argument("--out", type=Path, help="只匯出一個模型時可以指定輸出資料夾")
    args = ap.parse_args()
    for name in args.model:
        o = export(name, args.win, args.thr, args.n_consec, args.out if len(args.model) == 1 else None)
        size = sum(f.stat().st_size for f in o.iterdir()) / 2**20
        c = json.loads((o / "config.json").read_text())
        print(f"{name}: → {o}（{size:.1f} MB），門檻 {c['thr']}、連續 {c['n_consec']}（{c['thr_source']}）")
