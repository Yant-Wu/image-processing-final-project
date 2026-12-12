"""即時偵測介面：MediaPipe 的 33 個點 → 跌倒前兆機率與警報。即時系統只需要呼叫這一支。

功能：
    每一幀依序做：StreamingPreprocessor → StreamingFeatures → StreamingWindow → 模型 → 警報邏輯。
    每一步都和訓練時的離線程式完全相同（已逐幀驗證），所以模型在即時系統上看到的輸入就是訓練時的輸入。
    模型從 export_model.py 打包的資料夾讀取（config.json + 模型檔），可以切換 XGBoost、RF、CNN、LSTM、ViT。
    雙輸出：模型資料夾旁邊如果有 activity.py 匯出的活動辨識模型（預設 models/activity_xgb_2.0s/），
    同一套特徵會再切一個長窗口，給出「現在在做什麼」。沒有這個資料夾時 det.activity 一律是 None，其他照常運作。

用法：
    from detector import FallDetector
    det = FallDetector("models/fall_xgb_1.0s", frame_size=(640, 480))   # frame_size = 鏡頭的 (寬, 高)
    prob, alarm = det.step(landmarks, t)
        landmarks  (33, 4) 的 [x, y, z, visibility]（MediaPipe pose_landmarks[0]）；沒偵測到人時傳全部是 NaN 的陣列，
                   不要跳過這一幀
        t          秒。鏡頭用 time.monotonic()；UP-Fall 測試影片用 timestamps.csv 的真實時間
    det.activity   目前的活動名稱（例如 'walking'），長窗口資料不夠時是 None
    det.reset()    換影片、或鏡頭中斷很久之後，從頭開始

    uv run detector.py --bundle models/fall_xgb_1.0s              # 驗證：每個試次逐幀跑，和離線結果比對
    uv run detector.py --bundle models/fall_cnn_1.0s --subjects 1 2

回傳值：
    prob   這一幀為結束點的窗口是前兆的機率（0–1）。以下情況是 NaN：
           - 剛開始（或 reset 後）資料還不到 0.5 秒
           - 窗口內能用的幀 < 80%（例如追蹤不到人、人走出畫面）
    alarm  連續 n_consec 個窗口的機率 ≥ thr 時為 True。prob 是 NaN 時一律 False，而且連續計數歸零
    det.last  最近一幀的細節：features (12,)、valid、streak（目前連續幾個窗口超過門檻）、
              activity_probs（11 類的機率，沒有活動模型或資料不夠時是 None）
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from features import StreamingFeatures
from make_windows import StreamingWindow
from preprocess import Config, StreamingPreprocessor

DEFAULT_ACTIVITY = "activity_xgb_2.0s"   # activity="auto" 時，到前兆模型資料夾的旁邊找這個資料夾


class _Model:
    """依 config.json 載入模型；predict() 接收一個或一批窗口，回傳前兆機率。"""

    def __init__(self, bundle: Path, conf: dict):
        self.kind, self.input = conf["model"], conf["input"]
        if self.kind == "xgb":
            from xgboost import XGBClassifier   # Mac 需要 OpenMP：brew install libomp
            self.m = XGBClassifier()
            self.m.load_model(bundle / "model.ubj")
        elif self.kind == "rf":
            import joblib
            self.m = joblib.load(bundle / "model.joblib")   # pickle 格式：只載入自己訓練的檔案
        else:
            import torch
            from nets import build_net
            torch.set_num_threads(1)   # 一次只算一個窗口，多執行緒反而變慢
            self.torch = torch
            self.m = build_net(conf["net"]["name"], **conf["net"]["kwargs"])
            self.m.load_state_dict(torch.load(bundle / "model.pt", map_location="cpu", weights_only=True))
            self.m.eval()
            self.mean = np.asarray(conf["standardize"]["mean"], np.float32)
            self.std = np.asarray(conf["standardize"]["std"], np.float32)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """x：(N, F×6) 的 X_stat 或 (N, T, F) 的 X_seq，float32。"""
        x = np.asarray(x, np.float32)
        if self.kind in ("xgb", "rf"):
            return self.m.predict_proba(x)[:, 1]
        z = np.nan_to_num((x - self.mean) / self.std, nan=0.0)   # 和訓練時一樣：標準化後缺值填 0
        with self.torch.no_grad():
            return self.torch.sigmoid(self.m(self.torch.from_numpy(z))).numpy().astype(float)


class _ActivityModel:
    """activity.py 匯出的活動辨識模型（XGBoost 多類別）；predict() 回傳 (N, 類別數) 的機率。"""

    def __init__(self, bundle: Path):
        from xgboost import XGBClassifier
        self.conf = json.loads((bundle / "config.json").read_text())
        self.names = self.conf["class_names"]
        self.m = XGBClassifier()
        self.m.load_model(bundle / "model.ubj")

    def predict(self, x: np.ndarray) -> np.ndarray:
        return self.m.predict_proba(np.asarray(x, np.float32))   # 訓練時的窗口存成 float32，這裡一樣


class FallDetector:
    def __init__(self, bundle: str | Path = "models/fall_xgb_1.0s", frame_size: tuple[int, int] = (640, 480),
                 thr: float | None = None, n_consec: int | None = None, activity: str | Path | None = "auto"):
        """activity：活動辨識模型的資料夾。"auto" = 前兆模型資料夾旁邊的 DEFAULT_ACTIVITY，找不到就不開；None = 不開。"""
        self.bundle = Path(bundle)
        self.conf = json.loads((self.bundle / "config.json").read_text())
        self.thr = self.conf["thr"] if thr is None else thr
        self.n_consec = self.conf["n_consec"] if n_consec is None else n_consec
        self.aspect = frame_size[0] / frame_size[1]
        self.model = _Model(self.bundle, self.conf)
        if activity == "auto":
            activity = self.bundle.parent / DEFAULT_ACTIVITY
            activity = activity if (activity / "config.json").exists() else None
        self.act = _ActivityModel(Path(activity)) if activity is not None else None
        self.reset()

    def reset(self) -> None:
        c = self.conf
        self.sp = StreamingPreprocessor(Config(aspect=self.aspect))
        self.sf = StreamingFeatures(lag_s=c["lag_s"])
        self.sw = StreamingWindow(c["win"], c["hz"], c["min_valid"], c["min_span"])
        if self.act is not None:
            a = self.act.conf
            self.sw_act = StreamingWindow(a["win"], a["hz"], a["min_valid"], a["min_span"])
        self.streak = 0
        self.activity: str | None = None
        self.last: dict = {}

    def step(self, landmarks: np.ndarray, t: float) -> tuple[float, bool]:
        fr = self.sp.step(np.asarray(landmarks, float), t)
        feats = self.sf.step(fr, t)
        w = self.sw.step(feats, fr["valid"], t)
        if w is None:
            prob = float("nan")
            self.streak = 0                      # 沒有窗口的幀不能算進「連續」，和 evaluate.py 一致
        else:
            x = w["X_stat"] if self.model.input == "stat" else w["X_seq"]
            prob = float(self.model.predict(x[None])[0])
            self.streak = self.streak + 1 if prob >= self.thr else 0
        alarm = self.streak >= self.n_consec

        # 第二個輸出：長窗口活動辨識（同一份特徵，另一個窗口長度）
        act_probs = None
        if self.act is not None:
            wa = self.sw_act.step(feats, fr["valid"], t)
            if wa is not None:
                act_probs = self.act.predict(wa["X_stat"][None])[0]
        self.activity = None if act_probs is None else self.act.names[int(np.argmax(act_probs))]
        self.last = {"features": feats, "valid": fr["valid"], "streak": self.streak, "activity_probs": act_probs}
        return prob, alarm


# ---------------------------------------------------------------- 檢查用
def verify(bundle: Path, subjects=None, activity: str | Path | None = "auto") -> None:
    """每個試次從原始骨架逐幀跑 FallDetector，和「離線窗口 → 同一個模型」的結果比對，並量每幀耗時（不含 MediaPipe）。
    有活動辨識模型時，也比對每一幀的 11 類機率是否和 activity.py 的離線窗口完全相同。"""
    from data_loader import load_all
    from evaluate import _alarm_states
    from make_windows import load_windows

    det = FallDetector(bundle, activity=activity)
    c = det.conf
    d = load_windows(c["win"])
    meta = d["meta"]
    X = d["X_stat"] if det.model.input == "stat" else d["X_seq"]
    off_prob = det.model.predict(X)
    exact = det.model.kind in ("xgb", "rf")       # 神經網路一次算一批和一次算一個，浮點數最後幾位可能不同
    idx_by_name = meta.groupby("name").indices
    if det.act is not None:
        from activity import load_activity_windows
        da = load_activity_windows(det.act.conf["win"])
        act_off = det.act.predict(da["X_stat"])
        act_idx = da["meta"].groupby("name").indices
        act_ef = da["meta"].end_frame.to_numpy()
        n_act_ok, act_diff = 0, 0.0
    n_ok, max_diff, times = 0, 0.0, []
    trials = load_all(subjects=subjects)
    for x in trials:
        det.reset()
        probs, alarms = np.full(len(x.t), np.nan), np.zeros(len(x.t), bool)
        act_live = [None] * len(x.t)
        for i in range(len(x.t)):
            t0 = time.perf_counter()
            probs[i], alarms[i] = det.step(x.skel[i], x.t[i])
            times.append(time.perf_counter() - t0)
            act_live[i] = det.last["activity_probs"]
        if det.act is not None:
            # 離線版只存有官方標籤的窗口（tag 20 除外），所以只比那些幀：即時版在這些幀都要有輸出，而且機率相同
            ai = act_idx.get(x.name, np.array([], int))
            same = all(act_live[e] is not None for e in act_ef[ai])
            if same and len(ai):
                diff = float(np.abs(np.array([act_live[e] for e in act_ef[ai]]) - act_off[ai]).max())
                act_diff = max(act_diff, diff)
                same = diff == 0
            n_act_ok += bool(same)
            if not same:
                print(f"  活動辨識不同：{x.name}")
        idx = idx_by_name.get(x.name, np.array([], int))
        ef = meta.end_frame.to_numpy()[idx]
        stop = x.impact if x.is_fall else len(x.t)    # 撞地之後離線版沒有窗口
        has = np.zeros(len(x.t), bool)
        has[ef] = True
        same_where = np.array_equal(np.isfinite(probs[:stop]), has[:stop])
        diff = np.abs(probs[ef] - off_prob[idx]).max() if len(idx) else 0.0
        max_diff = max(max_diff, diff)
        same_prob = (diff == 0) if exact else (diff < 1e-5)
        on, _, _ = _alarm_states(ef, off_prob[idx], det.thr, det.n_consec)
        same_alarm = np.array_equal(alarms[ef], on)
        if same_where and same_prob and same_alarm:
            n_ok += 1
        else:
            print(f"  不同：{x.name}（窗口位置 {same_where}、機率 {same_prob}、警報 {same_alarm}）")
    ms = np.array(times) * 1000
    print(f"{bundle.name}：{n_ok}/{len(trials)} 個試次逐幀結果和離線一致（機率最大差 {max_diff:.2e}）")
    if det.act is not None:
        print(f"活動辨識：{n_act_ok}/{len(trials)} 個試次逐幀結果和離線一致（機率最大差 {act_diff:.2e}）")
    else:
        print("活動辨識：沒有找到活動辨識模型，沒有驗證")
    print(f"每幀耗時（不含 MediaPipe）：平均 {ms.mean():.2f} ms，95% 在 {np.quantile(ms, .95):.2f} ms 以內")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", type=Path, required=True, help="export_model.py 產生的資料夾")
    ap.add_argument("--subjects", type=int, nargs="*", help="只驗證這些受試者（預設全部）")
    ap.add_argument("--activity", default="auto",
                    help="活動辨識模型的資料夾；auto = 前兆模型旁邊的 activity_xgb_2.0s，none = 不驗證")
    args = ap.parse_args()
    verify(args.bundle, args.subjects, None if args.activity == "none" else args.activity)
