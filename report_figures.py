"""報告用的圖和表：把各步驟存在 outputs/ 和 cache/ 的結果整理成圖檔和一份 markdown 表格，不重新訓練任何模型。

功能：
    缺哪一步的結果，就跳過那張圖或那張表，並在終端機列出來。所有數字都直接讀結果檔，報告和程式不會對不上。
    圖（outputs/report/）：
        fig_tradeoff.png       門檻的取捨：每小時誤報 vs 跌倒 sensitivity（17 人 LOSO 機率上掃門檻，只是示意），
                               標出固定 0.5 / 3、交付設定，以及巢狀 LOSO 的正式成績
        fig_lead_time.png      巢狀 LOSO 下每個跌倒試次的 lead time 分布，標出 200 ms 目標
        fig_traces.png         兩個例子（跌倒、撿東西）的逐窗口前兆機率，用巢狀 LOSO 的外層機率（受試者沒被訓練過）
        fig_ablation.png       消融：PR-AUC、交付規則下的每小時誤報（兩張子圖，各自一個軸）
        fig_activity_confusion.png  活動辨識的混淆矩陣（win 2.0）
        fig_onset.png          官方「開始跌倒」標註 vs 骨架 / IMU 估的動作開始
    表：outputs/report/tables.md（baseline、正式門檻、specificity、活動辨識、消融、標註檢查、URFD）

用法：
    uv run report_figures.py

輸出：
    outputs/report/*.png、outputs/report/tables.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs" / "report"
# 配色：分類色依固定順序使用；門檻 / 警報用 critical 紅；文字用中性灰，不用資料色
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
CRITICAL = "#dc3c3d"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
CJK_FONTS = ["PingFang TC", "Heiti TC", "Microsoft JhengHei", "Noto Sans CJK TC", "Arial Unicode MS", "DejaVu Sans"]
ADL_MIN = 6   # UP-Fall 活動編號 6–11 是日常活動
# specificity 表要列的 baseline：(模型, 結果所在的資料夾)
SPEC_BASELINES = (("rf", "baseline_ml"), ("xgb", "baseline_ml"), ("cnn", "baseline_dl"),
                  ("lstm", "baseline_dl"), ("vit", "baseline_dl"))
VARIANT_NAMES = {"full": "完整", "no_smoothing": "拿掉平滑", "no_cleaning": "拿掉清洗", "no_scale_norm": "拿掉尺度正規化",
                 "no_hip_vx": "拿掉 hip_vx_abs", "posture_only": "只用姿勢特徵", "motion_only": "只用速度特徵"}


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.sans-serif": CJK_FONTS, "axes.unicode_minus": False, "font.size": 9,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "axes.titlesize": 10, "axes.titlecolor": INK, "savefig.dpi": 150, "savefig.bbox": "tight",
    })
    return plt


def _read(path: Path) -> pd.DataFrame | None:
    return pd.read_csv(path) if path.exists() else None


# ---------------------------------------------------------------- 圖
def fig_tradeoff(plt, skipped: list) -> None:
    oof = ROOT / "cache" / "oof" / "xgb_1.0s.npz"
    dep = ROOT / "outputs" / "tune_threshold" / "deploy_xgb_1.0s.json"
    if not (oof.exists() and dep.exists()):
        skipped.append("fig_tradeoff（缺 cache/oof/xgb_1.0s.npz 或 deploy_xgb_1.0s.json）")
        return
    from evaluate import AlarmScanner
    from make_windows import load_windows
    d = load_windows(1.0)
    sc = AlarmScanner(d["meta"], d["trials"])
    prob = np.load(oof)["prob"].astype(float)
    dj = json.loads(dep.read_text())
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for nc, color, label in [(1, BLUE, "連續 1 個窗口"), (3, ORANGE, "連續 3 個窗口")]:
        pts = [sc.scan(prob, thr, nc) for thr in np.r_[np.linspace(0.3, 0.99, 30), 0.993, 0.995, 0.997, 0.998, 0.999]]
        ax.plot([p["fa_per_hour"] for p in pts], [p["sensitivity"] for p in pts], color=color, lw=2, label=label)
    base = sc.scan(prob, 0.5, 3)
    ax.plot(base["fa_per_hour"], base["sensitivity"], "o", ms=8, color=ORANGE, mec="white", mew=2)
    ax.annotate("固定 0.5 / 3", (base["fa_per_hour"], base["sensitivity"]), xytext=(6, -12),
                textcoords="offset points", color=INK2)
    n = dj["nested_loso"]
    ax.plot(n["fa_per_hour"], n["sensitivity"], "D", ms=8, color=CRITICAL, mec="white", mew=2)
    ax.annotate(f"巢狀 LOSO 正式成績\n（門檻 {dj['thr']}、連續 {dj['n_consec']}）", (n["fa_per_hour"], n["sensitivity"]),
                xytext=(10, -26), textcoords="offset points", color=INK)
    ax.axhline(0.95, color=AXIS, lw=1, ls="--")
    ax.text(ax.get_xlim()[1], 0.951, "目標 0.95", ha="right", va="bottom", color=INK2)
    ax.set_xlabel("日常活動每小時誤報（次）")
    ax.set_ylabel("跌倒 sensitivity")
    ax.set_title("門檻的取捨（XGBoost，17 人 LOSO 機率上掃描，僅示意）", loc="left")
    ax.legend(loc="lower right")
    fig.savefig(OUT_DIR / "fig_tradeoff.png")
    plt.close(fig)


def fig_lead_time(plt, skipped: list) -> None:
    per = _read(ROOT / "outputs" / "tune_threshold" / "trials_xgb_1.0s.csv")
    if per is None:
        skipped.append("fig_lead_time（缺 tune_threshold 的 trials_xgb_1.0s.csv）")
        return
    fall = per[per.activity <= 5]
    lead = fall.lead_s.dropna() * 1000
    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    ax.hist(lead, bins=np.arange(0, lead.max() + 100, 50), color=BLUE, edgecolor="white", linewidth=1)
    ax.axvline(200, color=CRITICAL, lw=1.5)
    ax.text(205, ax.get_ylim()[1] * 0.95, "目標 200 ms", color=INK, va="top")
    ax.set_xlabel("lead time = 撞地 − 第一次警報（ms）")
    ax.set_ylabel("跌倒試次數")
    ax.set_title(f"巢狀 LOSO 的 lead time（{len(lead)}/{len(fall)} 個跌倒有偵測到，中位數 {lead.median():.0f} ms）",
                 loc="left")
    fig.savefig(OUT_DIR / "fig_lead_time.png")
    plt.close(fig)


def fig_traces(plt, skipped: list, names=("S2A1T1C1", "S2A9T1C1")) -> None:
    nest = ROOT / "cache" / "nested" / "xgb_1.0s.npz"
    ch = _read(ROOT / "outputs" / "tune_threshold" / "choices_xgb_1.0s.csv")
    if not nest.exists() or ch is None:
        skipped.append("fig_traces（缺巢狀 LOSO 的機率）")
        return
    from make_windows import load_windows
    d = load_windows(1.0)
    meta, trials = d["meta"], d["trials"].set_index("name")
    outer = np.load(nest)["outer"]
    thr_by = dict(zip(ch.subject, ch.thr))
    fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 2.8), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        m = (meta.name == name).to_numpy()
        te, p = meta.t_end.to_numpy()[m], outer[m]
        o = np.argsort(te)
        ax.plot(te[o], p[o], color=BLUE, lw=2)
        thr = thr_by[int(meta.subject[m].iloc[0])]
        ax.axhline(thr, color=CRITICAL, lw=1, ls="--")
        tr = trials.loc[name]
        if np.isfinite(tr.t_fall_start):
            ax.axvline(tr.t_fall_start, color=ORANGE, lw=1.5)
            ax.axvline(tr.t_impact, color=INK2, lw=1.5)
            ax.text(tr.t_fall_start, 0.5, " 開始跌倒", color=INK2, rotation=90, va="center", ha="right")
            ax.text(tr.t_impact, 0.5, " 撞地", color=INK2, rotation=90, va="center", ha="right")
        ax.text(ax.get_xlim()[0], thr - 0.02, f" 門檻 {thr}", color=INK2, ha="left", va="top")   # 放左邊，避開撞地線
        ax.set_title(f"{name}（{'跌倒' if np.isfinite(tr.t_fall_start) else '撿東西'}）", loc="left")
        ax.set_xlabel("窗口結束時間（秒）")
    np.atleast_1d(axes)[0].set_ylabel("前兆機率")
    fig.savefig(OUT_DIR / "fig_traces.png")
    plt.close(fig)


def fig_ablation(plt, skipped: list) -> None:
    df = _read(ROOT / "outputs" / "ablation" / "results.csv")
    if df is None:
        skipped.append("fig_ablation（缺 outputs/ablation/results.csv）")
        return
    labels = [VARIANT_NAMES.get(v, v) for v in df.variant]
    y = np.arange(len(df))[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, col, title, fmt in [(axes[0], "pr_auc", "PR-AUC（和門檻無關）", "{:.3f}"),
                                (axes[1], "fa_h_dep", "每小時誤報（交付規則，偏樂觀）", "{:.1f}")]:
        colors = [BLUE if v == "full" else "#84b9f3" for v in df.variant]
        ax.barh(y, df[col], color=colors, height=0.6, edgecolor="white", linewidth=2)
        for yi, v in zip(y, df[col]):
            ax.text(v, yi, " " + fmt.format(v), va="center", color=INK)
        ax.set_title(title, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_xlim(0.85, 1.0)
    axes[0].set_yticks(y, labels)
    fig.suptitle("消融實驗（XGBoost、1 秒窗口、LOSO）", x=0.01, y=1.04, ha="left", color=INK, fontsize=10)
    fig.savefig(OUT_DIR / "fig_ablation.png")
    plt.close(fig)


def fig_activity_confusion(plt, skipped: list, win: float = 2.0) -> None:
    cm = _read(ROOT / "outputs" / "activity" / f"confusion_{win}s.csv")
    if cm is None:
        skipped.append(f"fig_activity_confusion（缺 confusion_{win}s.csv）")
        return
    cm = cm.set_index(cm.columns[0])
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.imshow(cm.to_numpy(), cmap="Blues", vmin=0, vmax=1)
    ax.grid(False)
    ax.set_xticks(range(len(cm)), cm.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(cm)), cm.index)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = cm.iat[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7, color="white" if v > 0.5 else INK)
    ax.set_xlabel("預測")
    ax.set_ylabel("真實（逐幀官方標籤）")
    ax.set_title(f"活動辨識混淆矩陣（{win:g} 秒窗口、LOSO，每列加總 = 1）", loc="left")
    fig.savefig(OUT_DIR / "fig_activity_confusion.png")
    plt.close(fig)


def fig_onset(plt, skipped: list) -> None:
    df = _read(ROOT / "outputs" / "check_labels" / "onsets.csv")
    if df is None:
        skipped.append("fig_onset（缺 outputs/check_labels/onsets.csv）")
        return
    bins = np.arange(-1.5, 1.51, 0.1)
    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    ax.hist(df.motion_minus_official.dropna(), bins=bins, histtype="step", lw=2, color=BLUE, label="骨架估的動作開始")
    ax.hist(df.imu_minus_official.dropna(), bins=bins, histtype="step", lw=2, color=ORANGE, label="腰帶 IMU 估的動作開始")
    ax.axvline(0, color=INK2, lw=1, ls="--")
    ax.text(0.02, ax.get_ylim()[1] * 0.95, "官方開始跌倒", color=INK2, va="top")
    ax.set_xlabel("估計的動作開始 − 官方開始跌倒（秒）；< 0 代表官方標得比較晚")
    ax.set_ylabel("跌倒試次數")
    ax.set_title("官方「開始跌倒」標註的時間點", loc="left")
    ax.legend(loc="upper left")   # 左上角分布最低，不會蓋到長條和「官方開始跌倒」
    fig.savefig(OUT_DIR / "fig_onset.png")
    plt.close(fig)


# ---------------------------------------------------------------- 表
def _md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(lines)


def specificity_table(win: float = 1.0) -> pd.DataFrame | None:
    """提案寫要和文獻比 sensitivity、specificity，這裡用已存的 LOSO 機率算，不重新訓練。

    窗口層次：每個窗口單獨判斷（機率 ≥ 門檻），不看連續窗口數，文獻多半這樣算。
    日常活動試次：整段都沒有觸發警報的比例，警報規則（含連續窗口數）和各自的結果檔相同。
    巢狀 LOSO 每一輪的門檻不同，每個窗口用它所屬那一輪挑到的門檻。
    """
    from make_windows import load_windows
    try:
        meta = load_windows(win)["meta"]
    except FileNotFoundError:
        return None
    y, subject = meta.label.to_numpy(), meta.subject.to_numpy()
    rows = []

    def add(model: str, setting: str, prob: np.ndarray, thr, trials_csv: Path) -> None:
        pred = prob >= thr
        t = _read(trials_csv)
        adl = None if t is None else t[(t.activity >= ADL_MIN) & (t.n_win > 0)]   # 沒有任何窗口的試次無法判斷
        rows.append({"模型": model, "門檻": setting,
                     "窗口 sensitivity": f"{pred[y == 1].mean():.3f}",
                     "窗口 specificity": f"{(~pred[y == 0]).mean():.4f}",   # 差異在小數第 3 位以後
                     "日常活動試次 specificity": "—" if adl is None else
                     f"{(adl.false_alarms == 0).sum()}/{len(adl)}（{(adl.false_alarms == 0).mean():.3f}）"})

    for model, folder in SPEC_BASELINES:
        f = ROOT / "cache" / "oof" / f"{model}_{win}s.npz"
        if f.exists():
            add(model, "0.5（固定）", np.load(f)["prob"], 0.5, ROOT / "outputs" / folder / f"trials_{model}_{win}s.csv")
    for model in ("xgb", "rf"):
        f = ROOT / "cache" / "nested" / f"{model}_{win}s.npz"
        c = _read(ROOT / "outputs" / "tune_threshold" / f"choices_{model}_{win}s.csv")
        if f.exists() and c is not None:
            thr = c.set_index("subject").thr.reindex(subject).to_numpy()
            add(model, "巢狀 LOSO", np.load(f)["outer"], thr,
                ROOT / "outputs" / "tune_threshold" / f"trials_{model}_{win}s.csv")
    return pd.DataFrame(rows) if rows else None


def tables(skipped: list) -> str:
    out = ["# 報告用表格（由 report_figures.py 從結果檔產生）", ""]
    base = [x for x in (_read(ROOT / "outputs" / "baseline_ml" / "results.csv"),
                        _read(ROOT / "outputs" / "baseline_dl" / "results.csv")) if x is not None]
    if base:
        b = pd.concat(base)
        b = b[b.win == 1.0]
        out += ["## Baseline（LOSO、1 秒窗口、固定門檻 0.5、連續 3 個窗口）", "", _md(pd.DataFrame({
            "模型": b.model, "macro-F1（前兆/正常）": [f"{m:.3f} ± {s:.3f}" for m, s in zip(b.macro_f1_mean, b.macro_f1_std)],
            "PR-AUC": b.pr_auc_pooled.round(3), "跌倒 sensitivity": b.sensitivity.round(3),
            "lead 中位數 (ms)": (b.lead_median_s * 1000).round(0).astype(int), "lead ≥ 200 ms": b.lead_ge_200ms.round(3),
            "誤報/小時": b.fa_per_hour.round(1)})), ""]
    else:
        skipped.append("Baseline 表")
    t = _read(ROOT / "outputs" / "tune_threshold" / "results.csv")
    if t is not None:
        out += ["## 正式門檻（巢狀 LOSO）", "", _md(pd.DataFrame({
            "模型": t.model, "跌倒 sensitivity": t.sensitivity.round(3),
            "lead 中位數 (ms)": (t.lead_median_s * 1000).round(0).astype(int), "lead ≥ 200 ms": t.lead_ge_200ms.round(3),
            "誤報/小時（95% CI）": [f"{f:.1f}（{a:.1f}–{b:.1f}）" for f, a, b in zip(t.fa_per_hour, t.fa_ci95_low, t.fa_ci95_high)],
            "誤報次數": t.adl_false_alarms, "交付門檻 / 連續": [f"{a} / {b}" for a, b in zip(t.deploy_thr, t.deploy_n_consec)]})), ""]
    else:
        skipped.append("正式門檻表")
    sp = specificity_table()
    if sp is not None:
        out += ["## Specificity（1 秒窗口，和文獻比較用）", "",
                "- 窗口層次：每個窗口單獨判斷（機率 ≥ 門檻），不看連續窗口數，文獻多半這樣算。",
                "- 日常活動試次：整段都沒有觸發警報的比例，警報規則和上面兩張表相同；分母不含完全沒有窗口的試次。",
                "- 巢狀 LOSO 每一輪的門檻不同，每個窗口用它所屬那一輪挑到的門檻。", "", _md(sp), ""]
    else:
        skipped.append("specificity 表")
    a = _read(ROOT / "outputs" / "activity" / "results.csv")
    pc = _read(ROOT / "outputs" / "activity" / "per_class_2.0s.csv")
    if a is not None:
        out += ["## 活動辨識（LOSO，主要結果為 2 秒窗口）", "", _md(pd.DataFrame({
            "窗口 (s)": a.win, "11 類 macro-F1": a.macro_f1_11.round(3),
            "受試者平均": [f"{m:.3f} ± {s:.3f}" for m, s in zip(a.macro_f1_11_subject_mean, a.macro_f1_11_subject_std)],
            "11 類 accuracy": a.accuracy_11.round(3), "7 類 macro-F1（跌倒合併）": a.macro_f1_7.round(3)})), ""]
        if pc is not None:
            out += ["各類別（2 秒窗口）：", "", _md(pc.assign(precision=pc.precision.round(3), recall=pc.recall.round(3),
                                                            f1=pc.f1.round(3))), ""]
    else:
        skipped.append("活動辨識表")
    ab = _read(ROOT / "outputs" / "ablation" / "results.csv")
    if ab is not None:
        out += ["## 消融實驗（XGBoost、1 秒窗口、LOSO）", "", "交付規則的誤報是在同一份 LOSO 機率上挑門檻，偏樂觀，只用來比較變體。", "",
                _md(pd.DataFrame({
                    "變體": [VARIANT_NAMES.get(v, v) for v in ab.variant], "特徵數": ab.n_feat, "PR-AUC": ab.pr_auc.round(3),
                    "macro-F1": ab.macro_f1.round(3), "誤報/小時（0.5/3）": ab.fa_h_05.round(1),
                    "sensitivity（交付規則）": ab.sens_dep.round(3), "lead 中位數（交付）": ab.lead_med_ms_dep.round(0).astype(int),
                    "誤報/小時（交付）": ab.fa_h_dep.round(1)})), ""]
    else:
        skipped.append("消融表")
    on = _read(ROOT / "outputs" / "check_labels" / "onsets.csv")
    if on is not None:
        d = on.motion_minus_official.dropna()
        early = on[on.t_alarm < on.t_fall_start]
        out += ["## 官方「開始跌倒」標註的檢查", "",
                f"- 骨架估得到動作開始的跌倒試次：{len(d)}/{len(on)}",
                f"- 骨架動作開始 − 官方起點：中位數 {d.median():+.2f} 秒（四分位 {d.quantile(.25):+.2f} ~ {d.quantile(.75):+.2f}）；"
                f"官方偏晚超過 0.1 秒 {(d < -0.1).mean():.0%}、官方偏早 {(d > 0).mean():.0%}",
                f"- 巢狀 LOSO 中比官方起點早的第一次警報：{len(early)} 次，其中 "
                f"{int((early.alarm_minus_motion >= 0).sum())} 次發生在骨架動作開始之後", ""]
    else:
        skipped.append("標註檢查")
    u = _read(ROOT / "outputs" / "urfd" / "results.csv")
    if u is not None:
        out += ["## 跨資料集：URFD（UP-Fall 訓練，門檻不變）", "", _md(pd.DataFrame({
            "模型": u.model, "門檻 / 連續": [f"{a} / {b}" for a, b in zip(u.thr, u.n_consec)],
            "跌倒 sensitivity": u.sensitivity.round(3), "lead 中位數 (ms)": (u.lead_median_s * 1000).round(0),
            "跌倒前警報": u.early_alarms, "誤報/小時": u.fa_per_hour.round(1), "誤報次數": u.adl_false_alarms,
            "日常活動 (分)": u.adl_minutes.round(1), "PR-AUC": u.pr_auc.round(3), "ROC-AUC": u.roc_auc.round(3)})), ""]
        for name in ("fall_xgb_1.0s", "no_scale_norm_xgb"):
            sw = _read(ROOT / "outputs" / "urfd" / f"threshold_sweep_{name}.csv")
            if sw is not None:
                out += [f"門檻敏感度：{name}（同一份機率換門檻，只用來說明分布變化，不能拿來在 URFD 上挑門檻）", "",
                        _md(pd.DataFrame({"門檻": sw.thr, "連續": sw.n_consec, "跌倒 sensitivity": sw.sensitivity.round(3),
                                          "日常活動誤報次數": sw.adl_false_alarms})), ""]
    else:
        skipped.append("URFD 表")
    return "\n".join(out)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt = _plt()
    skipped: list[str] = []
    for f in (fig_tradeoff, fig_lead_time, fig_traces, fig_ablation, fig_activity_confusion, fig_onset):
        f(plt, skipped)
    (OUT_DIR / "tables.md").write_text(tables(skipped))
    print(f"圖和表 → {OUT_DIR}")
    if skipped:
        print("跳過（缺結果檔）：" + "；".join(skipped))
