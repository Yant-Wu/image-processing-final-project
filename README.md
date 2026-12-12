# 非接觸式長者跌倒前兆預警系統

用一般攝影機拍到的人體骨架，在**身體撞到地面之前**判斷出「這個人正在跌倒」，再透過 LINE Bot 發出警報。

問題定義參考 PreFallKD（ICASSP 2023）：在「開始跌倒」到「撞地」之間發出警報，並用 lead time 評估能提早多久。原論文用穿戴式感測器（IMU）和知識蒸餾；這裡改成用 MediaPipe 從影像抓出的 33 個骨架點。蒸餾沒有做：時序模型（1D-CNN、LSTM、ViT）都沒有比 XGBoost 好，沒有值得蒸餾的老師模型（見步驟 7）。

## 整體流程

```
UP-Fall 原始影像
   │  步驟 2  extract_skeletons.py   MediaPipe 抓出每一幀的 33 個骨架點
   ▼
skeletons/*.csv
   │  步驟 3  data_loader.py         對上官方標籤，找出「開始跌倒」和「撞到地面」是哪一幀
   ▼
Trial（骨架 + 標籤）
   │  步驟 4  preprocess.py          補缺值、去雜訊、統一座標和大小
   ▼
乾淨的骨架序列
   │  步驟 5  features.py            每幀算 12 個特徵（傾角、下墜速度、膝角…）
   ▼
逐幀特徵 (T, 12)
   │  步驟 6  make_windows.py        切滑動窗口、標註前兆
   ▼
cache/windows_{win}s.npz
   │  步驟 7  baseline_ml.py / baseline_dl.py   RF、XGBoost、1D-CNN、LSTM、ViT，用 LOSO 評估
   ▼
評估結果
   │  步驟 7b tune_threshold.py      巢狀 LOSO 挑警報門檻和連續窗口數
   ▼
交付用的門檻 outputs/tune_threshold/deploy_*.json
   │  步驟 8  export_model.py        用全部受試者重新訓練，打包成 models/fall_{模型}_{win}s/
   │  步驟 9  activity.py            第二個輸出：2 秒窗口辨識 11 種活動 → models/activity_xgb_2.0s/
   ▼
detector.py（FallDetector）→ 即時系統 → LINE Bot
   ▼
跌倒前兆警報 + 目前的活動
```

步驟 10 的實驗（標註檢查、消融、URFD 跨資料集）和報告圖表不在主流程上，是用來分析和寫報告的。

**所有步驟共通的三個原則**

- **只用過去的幀**：第 i 幀的結果只用到第 0..i 幀，所以算出來的預警時間不會因為偷看未來而被高估。
- **時間一律用時間戳**：UP-Fall 每位受試者的幀率不同（15.3–21.2 fps），幀間隔也不固定，所以參數都以「秒」為單位，換成 30 fps 的鏡頭效果也一樣。
- **離線和即時共用同一份程式**：步驟 4–6 都有一次處理一幀的版本，`detector.py` 把它們和模型串在一起，結果和離線版完全相同，見[即時系統怎麼串](#即時系統怎麼串)。

## 步驟 0：安裝環境

先裝好 [uv](https://docs.astral.sh/uv/)，再執行：

```bash
uv sync
```

會依照 `pyproject.toml` 和 `uv.lock` 建好 `.venv/`（Python 3.12），每個人的環境都一樣。之後所有程式都用 `uv run xxx.py` 執行。

- 套件裡有 PyTorch，第一次 `uv sync` 會下載好幾百 MB。
- Mac 上 XGBoost 需要 OpenMP，要先執行 `brew install libomp`；沒裝的話，載入 XGBoost 時會出現 `libomp.dylib` 找不到的錯誤。

## 步驟 1：下載標籤檔

```bash
uv run extract_skeletons.py --dataset-csv
```

下載 UP-Fall 的 `CompleteDataSet.csv`（約 80 MB）到 `rawdata_upfall/`，裡面有每一幀的官方標籤，以及用來判斷撞地時間的腰帶加速度。

## 步驟 2：萃取骨架

先跑受試者 1 的 11 個試次，確認流程沒問題，再跑全部：

```bash
uv run extract_skeletons.py --priority 1
```

```bash
uv run extract_skeletons.py --priority 2 3
```

每個試次會「下載影像壓縮檔 → 解壓縮 → MediaPipe 抓骨架 → 刪掉影像」，所以硬碟上同時只會有一個試次的影像。

MediaPipe 模型第一次執行時會自動下載到 `models/pose_landmarker_full.task`。但自動下載的是 Google 的**最新版**，之後可能和訓練時用的版本不同；**即時系統請用組內共用的檔案**，SHA-256 開頭是 `4eaa5eb7`。只要 `models/` 裡已經有這個檔案，程式就不會再下載。

| 優先順序 | 內容 | 數量 |
|---|---|---|
| 1 | 受試者 1 的全部 11 種活動 | 11 個 |
| 2 | 全部受試者的 5 種跌倒，加上撿東西 | 300 個 |
| 3 | 全部受試者的走路、站、坐、跳、躺 | 80 個 |

- 中斷後重跑同一行指令，會自動跳過已經完成的試次。
- 兩個人分工跑：分別加 `--subjects 1-9`、`--subjects 10-17`。
- 加 `--dry-run` 只列出要處理的檔案，不會下載。
- 全部跑完約 3–4 小時。Mac 上在指令前面加 `caffeinate -i`，避免電腦睡眠。

| 產出 | 內容 |
|---|---|
| `skeletons/S{受試者}A{活動}T{試次}C1.csv` | 每幀一列：時間戳、有沒有偵測到人、33 個點的 x / y / z / 信心度 |
| `previews/*.mp4` | 跌倒和撿東西的低解析度影片，用來人工檢查標註 |
| `outputs/extract_log.csv` | 每個試次成功或失敗、偵測率、花了幾秒 |

## 步驟 3：載入資料並檢查

```bash
uv run data_loader.py
```

把骨架 CSV 和官方標籤逐幀對齊，印出每個試次的摘要：

| 欄位 | 意思 |
|---|---|
| `det` | 整段影片有偵測到人的比例 |
| `fall_start` | 官方標註的「開始跌倒」是第幾幀 |
| `impact` | 第一次撞到地面是第幾幀（腰帶加速度第一次出現尖峰） |
| `fall_s` | 從開始跌倒到撞地花了幾秒，也就是預警最多能提早多久 |
| `det_pre` | 撞地之前有偵測到人的比例。比 `det` 重要，因為只需要撞地前的資料 |

```python
from data_loader import load_all
trials = load_all(subjects=[1, 2])   # list[Trial]；不給 subjects 就讀全部已萃取的試次
```

第一次讀取會建立快取 `cache/trials.pkl`，之後幾秒內就能讀完；重新萃取過的試次會自動更新快取。

## 步驟 4：前處理

```bash
uv run preprocess.py
```

對幾個代表性的試次畫出處理前後的比對圖，存到 `outputs/*_preprocess.png`。

| 處理 | 做什麼 | 為什麼 |
|---|---|---|
| 去掉不可靠的點 | 信心度太低、或移動速度不合理的點當作缺值 | MediaPipe 偶爾會抓錯或亂跳 |
| 補缺值 | 沿用前一個值，最多 0.25 秒 | 短暫被遮住時骨架不會斷掉 |
| 平滑 | 只用過去的幀做 EMA | 去雜訊，又不會偷看未來 |
| 正規化 | 以髖部中心為原點，再除以軀幹長度 | 不管人離鏡頭遠近、站在哪裡，數值都在同一個尺度 |

```python
from preprocess import preprocess
out = preprocess(trial.skel, trial.t)
out["pose"]          # (T,33,3) 以髖部中心為原點、除以軀幹長度；y 向下
out["com"]           # (T,2)    髖部中心在畫面上的位置 ÷ 軀幹長度
out["tilt"]          # (T,)     軀幹傾斜角度：0 = 直立，90 = 躺平
out["torso_ratio"]   # (T,)     軀幹看起來變短多少（往鏡頭方向倒時會變小）
out["valid"]         # (T,)     肩、髖都有值，這一幀才能用
```

## 步驟 5：特徵萃取

```bash
uv run features.py
```

對 `S1A1T1C1`（向前跌倒）和 `S1A6T1C1`（走路）畫出所有特徵的時間序列，存到 `outputs/*_features.png`；並檢查所有已萃取的試次，確認一次處理一幀的版本和離線版結果完全相同。

| 特徵 | 單位 | 意思 |
|---|---|---|
| `tilt` | 度 | 軀幹與垂直方向的夾角，往任何方向倒都會變大 |
| `tilt_rate` | 度/秒 | 傾角變化率，正值 = 正在倒下 |
| `hip_vy` | 軀幹長/秒 | 髖部垂直速度，正值 = 往下掉 |
| `hip_ay` | 軀幹長/秒² | 髖部垂直加速度，失去支撐時會變大 |
| `hip_vx_abs` | 軀幹長/秒 | 髖部水平速度的絕對值（往左或右倒都一樣） |
| `torso_ratio` | 比值 | 軀幹看起來變短多少，往鏡頭方向倒時變小 |
| `head_h` | 軀幹長 | 鼻子比髖部高多少，站立約 1.3，倒地後接近 0 |
| `head_vy` | 軀幹長/秒 | 頭部垂直速度，向前倒時比髖部掉得快 |
| `bbox_aspect` | 比值 | 骨架外框寬 ÷ 高，站立約 0.2，倒地後 > 1 |
| `knee_min`、`knee_max` | 度 | 比較彎、比較直的那一膝的角度（180 = 打直）；不分左右，因為哪隻腳靠近鏡頭取決於人的朝向 |
| `hip_ankle_dy` | 軀幹長 | 腳踝在髖部下方多遠，站立約 1.2，坐、躺時接近 0 |

- 速度、加速度都是「目前幀 − 約 0.1 秒前的幀」再除以實際時間差，不用中央差分。
- 缺值（沒偵測到人、膝蓋被擋住、剛開始還沒有 0.1 秒前的幀）輸出 NaN，不補 0；補值留給模型訓練時決定。

```python
from features import compute_features
feats, names = compute_features(out, trial.t)   # (T, 12)、特徵名稱
```

## 步驟 6：切窗口並標註前兆

```bash
uv run make_windows.py --win 1.0
```

以每一幀當窗口的結束點（每次滑 1 幀），取它之前 `--win` 秒的特徵當一個樣本。之後會比較 0.5 / 1.0 / 1.5 秒三種窗口長度。

| 窗口結束時間落在 | 標註 |
|---|---|
| 日常活動試次（6–11，包含撿東西） | 0（正常） |
| 跌倒試次，開始跌倒之前 | 0（正常） |
| 跌倒試次，開始跌倒到撞地之間 | 1（前兆） |
| 跌倒試次，撞地之後 | 丟掉 |

另外丟掉兩種窗口：

- 窗口內能用的幀少於 80% 的（`--min-valid`）。
- 試次一開始資料還不到 0.5 秒的（`--min-span`）。不要求滿一個窗口長度，是因為官方「開始跌倒」的中位數只在影片第 0.97 秒，要求滿 1.5 秒的話會少掉一半以上的前兆窗口。不滿一個窗口長度的窗口，缺的部分是 NaN。

產出 `cache/windows_{win}s.npz`，用 `load_windows` 讀回：

```python
from make_windows import load_windows
d = load_windows(1.0)
d["X_stat"]   # (N, 72)      每個特徵在窗口內的 mean、std、min、max、最後減最初、最大絕對值，給 RF / XGBoost
d["X_seq"]    # (N, 20, 12)  窗口重新取樣到 20 Hz（取每個時間點之前最近的一幀），給 1D-CNN / LSTM
d["meta"]     # 每個窗口一列：subject、activity、name、end_frame、t_end、label、t_to_impact（撞地前幾秒）…
d["trials"]   # 每個試次一列：時長、開始跌倒和撞地的時間；算每小時誤報次數要用
```

執行時會印出每位受試者的前兆窗口數和正常窗口數，並確認沒有窗口跨過撞地時間。之後評估模型一律用 `meta.subject` 做 LOSO（每次留一位受試者測試），補值和標準化都只能用訓練資料計算。

一次處理一幀的版本是 `StreamingWindow`。執行 `uv run make_windows.py --check-streaming` 可以驗證：它和快取裡的窗口在 391 個試次上完全相同。

## 步驟 7：Baseline 模型（LOSO 評估）

```bash
uv run baseline_ml.py --win 1.0
```

```bash
uv run baseline_dl.py --win 1.0
```

- `baseline_ml.py`：Random Forest、XGBoost，用 `X_stat`。
- `baseline_dl.py`：1D-CNN、時間序列 ViT，用 `X_seq`；LSTM 要另外加 `--models lstm`（約 7 分鐘）。網路結構在 `nets.py`。

兩支都用一樣的評估方式，數字可以直接比較：

- **LOSO 共 17 輪**：每次留一位受試者測試。不用隨機切分，因為同一個人的相鄰窗口幾乎一樣，隨機切會嚴重高估。
- **補值和標準化只用訓練資料計算**。類別不平衡（前兆 : 正常 ≈ 1 : 20）用類別權重處理。
- **警報門檻事先固定**為 0.5、連續 3 個窗口，沒有用測試資料挑。這只是用來比較模型的共同基準，正式的門檻在[步驟 7b](#步驟-7b在訓練資料內挑警報門檻巢狀-loso) 挑。

| 指標（`evaluate.py`） | 意思 |
|---|---|
| macro-F1 | 「前兆 / 正常」兩類 F1 的平均，每位受試者算一次再平均。**不是**提案裡的「活動辨識 macro-F1」 |
| 跌倒 sensitivity | 從開始跌倒到撞地之間有發出警報的跌倒試次比例，分母是全部 255 個 |
| lead time | 撞地時間 − 第一次警報的時間 |
| 每小時誤報 | 日常活動中警報「從關到開」的次數 ÷ 有窗口的時間（沒偵測到人的時段不算） |

結果（win 1.0）：

| 模型 | macro-F1 | 跌倒 sensitivity | lead time 中位數 | lead ≥ 200 ms | 誤報 / 小時 |
|---|---|---|---|---|---|
| RF | 0.934 ± 0.026 | 98.8% | 712 ms | 97.6% | 13.7 |
| XGBoost | 0.935 ± 0.028 | 99.2% | 728 ms | 98.0% | 16.9 |
| 1D-CNN | 0.910 ± 0.053 | 98.8% | 795 ms | 97.6% | 38.6 |
| LSTM | 0.888 ± 0.073 | 99.2% | 804 ms | 98.0% | 90.2 |
| ViT | 0.904 ± 0.059 | 99.2% | 781 ms | 97.6% | 41.1 |

- **窗口長度影響不大**：RF / XGBoost 在 0.5 / 1.0 / 1.5 秒之間的差異都在 ±0.01 以內。
- **時序模型沒有比較好**：CNN / LSTM / ViT 比較早觸發，lead time 較長、recall 較高，但誤報也比較多，LSTM 最多。PR-AUC 不受門檻影響：XGBoost 0.953、RF 0.945、LSTM 0.945、CNN 0.939、ViT 0.933。
- **誤報大多來自「撿東西」**，每個模型都一樣。門檻 0.5 太低，改用步驟 7b 挑的門檻後，XGBoost 降到每小時 1.6 次。

| 產出 | 內容 |
|---|---|
| `outputs/baseline_ml/`、`outputs/baseline_dl/` | `results.csv` 結果表、`trials_*.csv` 每個試次的偵測結果、`importance_*.csv` 特徵重要度 |
| `cache/oof/{模型}_{win}s.npz` | 每個窗口在 LOSO 中的預測機率 |

## 步驟 7b：在訓練資料內挑警報門檻（巢狀 LOSO）

```bash
uv run tune_threshold.py --check
```

```bash
uv run tune_threshold.py --model xgb rf
```

警報門檻 `thr` 和連續窗口數 `n_consec` 是超參數。如果看測試受試者的結果來挑，誤報率會被低估，所以用巢狀 LOSO：

- **外層 17 輪**：每輪留一位受試者測試，用其他 16 人訓練模型。
- **內層**：只在那 16 人裡再做一次 LOSO，在他們的預測機率上挑 `thr`、`n_consec`，再套到測試受試者身上。17 輪合起來的成績連挑門檻這一步都沒看過測試資料，可以寫進報告。
- **挑選規則事先固定**：在「跌倒 sensitivity ≥ 0.95」且「95% 以上的跌倒 lead ≥ 200 ms」的組合中，選日常活動誤報最少的。門檻從 0.5 掃到 0.999，連續窗口數從 1 到 12。
- **交付用的設定**：同一套規則，套在 17 人的 LOSO 機率上挑一次，存成 `deploy_*.json`，`export_model.py` 會讀這個檔案。這組設定在 17 人上的成績是挑出來的，會偏樂觀，**報告請用巢狀 LOSO 的成績**。
- **`--check`**：確認向量化的警報計算（`evaluate.AlarmScanner`）和 `alarm_metrics` 的結果完全一致。
- **耗時**：每個模型要訓練 17 × 17 次。兩個模型同時跑時，XGBoost 約 18 分鐘、RF 約 25 分鐘。改了挑選規則時，加 `--select-only` 就不用重新訓練。

結果（win 1.0）：

| 模型 | 跌倒 sensitivity | lead time 中位數 | lead ≥ 200 ms | 誤報 / 小時（95% 信賴區間） | 交付用的設定 |
|---|---|---|---|---|---|
| XGBoost | 98.8% | 534 ms | 96.1% | **1.6**（0.2–5.8），共 2 次 | 門檻 0.998、連續 1 個窗口 |
| RF | 98.8% | 606 ms | 96.5% | 8.9（4.4–15.8），共 11 次 | 門檻 0.7、連續 3 個窗口 |

- **XGBoost 的誤報從每小時 16.9 次降到 1.6 次**。代價是 lead time 中位數從 728 ms 降到 534 ms，仍然遠高於 200 ms 的目標。17 輪挑到的門檻都在 0.997–0.999，連續窗口數 1–2，各輪很一致。
- **剩下的誤報都是撿東西**：彎腰剛開始時軀幹快速前傾，看起來很像跌倒剛開始。
- **還不能確定有沒有達到「每小時 ≤ 1 次」**：日常活動只有 1.24 小時，2 次誤報的 95% 信賴區間是每小時 0.2–5.8 次。
- **RF 的誤報降不下來**：它的機率是 300 棵樹投票的比例，刻度比較粗，門檻一調高 sensitivity 就低於 0.95。
- **比官方「開始跌倒」還早的警報**（XGBoost 有 12 次）不算誤報。步驟 10 檢查後，其中 10 次發生在骨架動作開始之後，是官方標註偏晚。
- **CNN、ViT 還沒做巢狀 LOSO**：每輪要訓練 17 × 17 次神經網路，匯出時先沿用暫定門檻。

| 產出 | 內容 |
|---|---|
| `outputs/tune_threshold/results.csv` | 巢狀 LOSO 的成績，每個模型一列 |
| `outputs/tune_threshold/choices_*.csv` | 每一輪挑到的門檻、連續窗口數，以及它在內層的成績 |
| `outputs/tune_threshold/trials_*.csv` | 每個試次的偵測結果，格式同步驟 7 |
| `outputs/tune_threshold/deploy_*.json` | 交付用的門檻和巢狀 LOSO 的成績，`export_model.py` 讀這個 |
| `cache/nested/{模型}_{win}s.npz` | 外層和內層的預測機率 |

## 步驟 8：匯出模型並驗證即時版

```bash
uv run export_model.py --model xgb rf cnn vit
```

```bash
uv run detector.py --bundle models/fall_xgb_1.0s
```

- **`export_model.py`**：用全部 17 位受試者重新訓練，打包成 `models/fall_{模型}_{win}s/`，預期表現就是步驟 7b 的巢狀 LOSO 成績。
  - 每個資料夾有模型檔和 `config.json`。
  - `config.json` 記錄窗口長度、特徵順序、標準化參數、警報門檻和它的來源（`thr_source`）、訓練時的 git commit、LOSO 結果、巢狀 LOSO 結果（`nested_loso`）和檔案的 SHA-256。
- **`detector.py`**：每個試次從原始骨架逐幀跑，和「離線窗口 → 同一個模型」的結果比對，並量每幀耗時。旁邊有活動辨識模型（步驟 9）時，也逐幀比對它的 11 類機率；加 `--activity none` 只驗證前兆模型。
- **警報門檻的來源**，依優先順序：
  1. 命令列的 `--thr`、`--n-consec`：手動指定，只供測試，不能寫進報告。
  2. 步驟 7b 的 `deploy_*.json`：正式的門檻。XGBoost 是 0.998、連續 1 個窗口；RF 是 0.7、連續 3 個窗口。
  3. 都沒有時，用暫定的 0.9、連續 3 個窗口：看過測試結果挑的，不能寫進報告。CNN、ViT 目前是這種。
- **`deploy_*.json` 不在 git 裡**：clone 下來之後要先跑步驟 7、7b，匯出的模型才會用正式門檻。

| 模型資料夾 | 大小 | 每幀耗時（不含 MediaPipe） | 逐幀 vs 離線 |
|---|---|---|---|
| `fall_xgb_1.0s`（預設） | 0.9 MB | 0.24 ms | 391 個試次完全相同（門檻 0.9 / 3 和 0.998 / 1 都驗證過） |
| `fall_xgb_1.0s` + `activity_xgb_2.0s` | 0.9 + 8.4 MB | 0.61 ms（兩個合計） | 391 個試次，前兆和活動辨識的輸出都完全相同 |
| `fall_rf_1.0s` | 5.6 MB | 4.7 ms | 69 個試次完全相同（受試者 1–3） |
| `fall_cnn_1.0s` | 0.1 MB | 0.16 ms | 69 個試次一致，機率差 < 1e-6（受試者 1–3） |
| `fall_vit_1.0s` | 0.1 MB | 0.22 ms | 69 個試次一致，機率差 < 1e-6（受試者 1–3） |

神經網路一次算一批和一次算一個時，浮點數的最後幾位可能不同，所以只比到 1e-5。

## 步驟 9：活動辨識（雙輸出）

```bash
uv run activity.py
```

```bash
uv run activity.py --export
```

前兆模型只回答「是不是正在跌倒」；這一步用比較長的窗口回答「現在在做什麼」（UP-Fall 的 11 種活動），對應提案的雙輸出。

- **特徵和窗口**：和前兆模型同一套 12 個特徵、同一套窗口統計量，窗口長度事先固定為 2 秒，所以即時版可以共用前處理和特徵。
- **標籤用逐幀的官方標籤，不是試次的活動編號**：跌倒試次開始跌倒之前是站著、撞地之後是躺著，用試次編號會把這些都標成「跌倒」。未定義的標籤 20 不納入。
- **模型和評估**：XGBoost（參數同前兆模型）、類別權重平衡、LOSO 17 輪。

| 窗口 | 11 類 macro-F1 | 受試者平均 | accuracy | 7 類 macro-F1（5 種跌倒合併） |
|---|---|---|---|---|
| 1 秒 | 0.826 | 0.817 ± 0.045 | 0.928 | 0.924 |
| **2 秒（正式）** | **0.835** | 0.825 ± 0.039 | 0.931 | 0.926 |
| 3 秒 | 0.827 | 0.814 ± 0.047 | 0.926 | 0.923 |

- **日常活動 0.88–0.99，5 種跌倒 0.61–0.80**：跌倒類別彼此混淆，也常被判成躺著或站著，因為 2 秒窗口會跨過跌倒前後。提案目標 macro-F1 ≥ 0.85 還差一點。
- **`--export`**：用全部受試者訓練，存到 `models/activity_xgb_2.0s/`。`FallDetector` 會自動讀它，見[即時系統怎麼串](#即時系統怎麼串)。
- 加 `--win 1.0 3.0` 做窗口長度的敏感度分析。

| 產出 | 內容 |
|---|---|
| `cache/activity_windows_{win}s.npz` | 窗口和標籤 |
| `cache/oof/activity_xgb_{win}s.npz` | 每個窗口在 LOSO 中的 11 類機率 |
| `outputs/activity/` | `results.csv`、`per_class_*.csv`、`confusion_*.csv` / `.png` |

## 步驟 10：實驗與分析

需要的前置步驟：標註檢查要先跑步驟 7b；消融只需要步驟 6 的窗口；URFD 要先有步驟 8 匯出的模型。

### 官方「開始跌倒」標註的檢查

```bash
uv run check_labels.py --sheets 8
```

- **用和模型無關的方式估「動作開始」**：從撞地往回找最後一段靜止。
  - 骨架：傾角變化率、髖部垂直速度都低於站立試次的第 99 百分位數。
  - 腰帶 IMU：加速度大小在 1 ± 0.15 g 以內。
- **官方標註因受試者而不一致**：骨架動作開始 − 官方起點的中位數是 −0.11 秒（188/255 個試次估得到）。51% 的試次官方標得比動作晚 0.1 秒以上，33% 標得比動作早。
- **比官方起點早的 12 次警報，有 10 次發生在骨架動作開始之後**，預覽影片也確認當時人已經在跌。如果把起點改成「官方和動作開始取早的」，sensitivity 0.988 → 0.992，這類警報 12 → 2 次。正式成績仍然用官方標註。
- 產出 `outputs/check_labels/`：`onsets.csv`、`onset_hist.png`、`sheet_*.jpg`（預覽截圖）。

### 消融實驗

```bash
uv run ablation.py
```

變體事先固定。每個變體都跑 XGBoost、1 秒窗口的 LOSO：

| 變體 | PR-AUC | 誤報/小時（0.5 / 3） | 誤報/小時（交付規則） |
|---|---|---|---|
| 完整 | 0.953 | 16.9 | 2.4 |
| 拿掉平滑 | 0.952 | 14.5 | 3.2 |
| 拿掉清洗 | 0.952 | 18.6 | 0.8 |
| 拿掉尺度正規化 | 0.958 | 7.2 | 1.6 |
| 拿掉 `hip_vx_abs` | 0.935 | 29.8 | 10.5 |
| 只用姿勢特徵 | 0.906 | 47.5 | 20.1 |
| 只用速度特徵 | 0.939 | 38.6 | 4.0 |

- **特徵的影響很明顯**：速度特徵比姿勢特徵重要；拿掉 `hip_vx_abs` 後誤報變成 4 倍，代表模型很依賴側面看得到的水平移動。
- **前處理三項在 UP-Fall 上差異都在雜訊內**：UP-Fall 只有一支固定鏡頭。尺度正規化的重要性要到 URFD 上才看得出來（下一節）。
- 「交付規則」欄是在同一份 LOSO 機率上挑門檻，偏樂觀，只用來比較變體之間的差異。
- 產出 `cache/ablation/`（前處理變體的窗口）、`outputs/ablation/results.csv`。

### 跨資料集：URFD

```bash
uv run urfd.py --download
```

```bash
uv run urfd.py --bundle models/fall_xgb_1.0s models/fall_rf_1.0s --compare-norm
```

- **URFD**：Kwolek & Kepski 2014，CC BY-NC-SA 4.0（只限非商業的學術用途）。30 段跌倒、40 段日常活動（共 3.5 分鐘），用 Kinect RGB 鏡頭 0（平行地面）。
- **`--download`**：約 4.3 GB。每段「下載 → 解壓 → MediaPipe 萃取骨架 → 刪掉影像」，中斷後重跑會跳過已完成的。
- **模型和門檻都不重新訓練、不改**，對 URFD 是完全獨立的測試。

| 模型 | 門檻 / 連續 | 跌倒 sensitivity | 日常活動誤報 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| XGBoost | 0.998 / 1 | 0.433 | 0 次 | 0.886 | 0.671 |
| RF | 0.7 / 3 | 0.400 | 1 次 | 0.882 | 0.627 |
| XGBoost，拿掉尺度正規化 | 0.98 / 2 | 0.633 | 21 次 | 0.803 | 0.469 |

- **0.998 在新資料上太嚴**：模型還分得出跌倒，但機率沒有 UP-Fall 那麼極端。同一份機率換門檻（只用來說明，不能拿來在 URFD 上挑門檻）：0.9 時 sensitivity 0.83、誤報 11 次；0.99 時 0.60、1 次。部署到新環境前，要用新環境的資料重新挑門檻。
- **尺度正規化對跨環境是必要的**：拿掉之後，不管門檻設多少，誤報都在 6–38 次。
- URFD 的「正在跌倒」每一段都固定標 30 幀（約 1 秒），所以 lead time 只能當參考。
- 產出 `rawdata/urfd/`（官方標註和時間戳）、`cache/urfd/skeletons/`、`outputs/urfd/`（`results.csv`、`trials_*.csv`、`threshold_sweep_*.csv`）。

## 報告圖表與 demo 影片

```bash
uv run report_figures.py
```

```bash
uv run demo.py --name S2A1T1C1 S2A9T1C1
```

- **`report_figures.py`**：從各步驟存的結果檔產生 6 張圖和一份 `tables.md`，不重新訓練。缺哪一步的結果就跳過那張圖或表。
  - `tables.md` 另外有一張 specificity 表，和文獻比較用：窗口層次（每個窗口單獨判斷），以及日常活動試次整段沒有警報的比例。
- **`demo.py`**：在預覽影片上疊加骨架、前兆機率曲線、警報和目前的活動。
  - 預設**排除該受試者**重新訓練前兆和活動辨識模型，畫面上是模型沒看過這個人時的表現。
  - 加 `--no-holdout` 就直接用 `models/` 裡的模型。
- 產出 `outputs/report/`（`fig_*.png`、`tables.md`）、`outputs/demo/*.mp4`。

## 即時系統怎麼串

即時系統只需要 `detector.py`：

```python
from detector import FallDetector

det = FallDetector("models/fall_xgb_1.0s", frame_size=(640, 480))   # 鏡頭的 (寬, 高)
prob, alarm = det.step(landmarks, t)                                 # 每拿到一幀呼叫一次
```

| 參數 / 回傳值 | 說明 |
|---|---|
| `landmarks` | MediaPipe `pose_landmarks[0]` 轉成的 (33, 4) 陣列 `[x, y, z, visibility]`。沒偵測到人時傳全部是 NaN 的陣列，**不要跳過這一幀** |
| `t` | 秒。鏡頭用 `time.monotonic()`；自己錄的影片用 `cap.get(cv2.CAP_PROP_POS_MSEC) / 1000`；**UP-Fall 測試影片要用 `timestamps.csv` 的真實時間**，影片時間和真實時間最多差 2.45 秒 |
| `frame_size` | 實際送進 MediaPipe 的畫面寬和高，有裁切就填裁切後的大小；用來換算 x 的比例。16:9 的鏡頭如果沿用 640×480，傾角會少算一半 |
| `prob` | 前兆機率（0–1）。剛開始資料不到 0.5 秒、或窗口內能用的幀少於 80% 時是 NaN |
| `alarm` | 連續 `n_consec` 個窗口的機率 ≥ `thr` 時為 True。`prob` 是 NaN 時一律 False，連續計數也歸零。`thr`、`n_consec` 讀模型資料夾的 `config.json`，XGBoost 是 0.998、連續 1 個窗口（見步驟 7b） |
| `det.activity` | 第二個輸出：目前的活動名稱，例如 `'walking'`、`'picking_up'`（見步驟 9）。2 秒窗口的資料還不夠時是 `None`；11 類的機率在 `det.last["activity_probs"]` |

- **活動辨識模型是自動找的**：預設 `activity="auto"`，會讀前兆模型資料夾旁邊的 `models/activity_xgb_2.0s/`；找不到就不開，`det.activity` 一律是 `None`，其他照常運作。要指定別的資料夾就傳 `activity="路徑"`，不要活動辨識就傳 `activity=None`。`step()` 的回傳值不變。
- **MediaPipe 設定要和訓練時一樣**：`pose_landmarker_full`（組內共用的檔案）、VIDEO 模式、`num_poses=1`。
- **換模型只要換資料夾**，例如 `models/fall_cnn_1.0s`。
- **門檻可以在建構時覆蓋**：`FallDetector(..., thr=0.8, n_consec=5)`。但改了之後就不是步驟 7b 評估過的設定，誤報率和 lead time 都會變。
- **換拍攝環境時，0.998 可能太嚴**：在 URFD 上，同一個模型的機率沒有 UP-Fall 那麼極端，sensitivity 從 0.988 掉到 0.433（見步驟 10）。webcam 實測如果發現跌倒常常沒警報，要回報，用新環境的資料重新挑門檻，不要自己隨意調。
- **模型資料夾不在 git 裡**，從雲端硬碟取得後放在 `models/` 底下。
- 換影片，或鏡頭中斷很久之後，呼叫 `det.reset()`。
- `FallDetector` 內部依序是 `StreamingPreprocessor` → `StreamingFeatures` → `StreamingWindow` → 模型；需要中間結果時，看 `det.last`。

### 攝影機、影片與 LINE 警報

在專案根目錄執行 `uv sync`。要收通知，先用手機將官方帳號加為好友，再依 `.env.example` 的欄位建立本機 `.env`。將 Messaging API 的 Channel access token 填入 `LINE_CHANNEL_ACCESS_TOKEN`，同一個 channel 的收件者 User ID 填入 `LINE_USER_ID`。

```bash
uv run app/webcam.py --camera 0 --line
uv run app/webcam.py --video videos/S2A1T1C1.mp4 --line
```

省略 `--line` 即只做本機偵測。影片可加 `--headless` 關閉預覽，有預覽時按 Q 或 Esc 結束。UP-Fall 影片使用 `videos/timestamps.csv`，終端機顯示第一次警報的幀號（從 0 起算）與來源秒數。影片推播會標明「影片測試」。

每次警報開始時才嘗試推播，兩次嘗試至少間隔 30 秒，以實際經過的時間計算。等待 LINE 回應時，影像偵測持續執行。

## 檔案說明

| 檔案 | 功能 |
|---|---|
| `extract_skeletons.py` | 步驟 1、2：下載 UP-Fall 並萃取骨架 |
| `data_loader.py` | 步驟 3：讀骨架、對齊標籤、找出跌倒時間點 |
| `preprocess.py` | 步驟 4：清洗與正規化 |
| `features.py` | 步驟 5：逐幀特徵 |
| `make_windows.py` | 步驟 6：切窗口、標註前兆；`StreamingWindow` 是一次處理一幀的版本 |
| `evaluate.py` | 步驟 7：共用的評估指標（窗口層次、試次層次）；`AlarmScanner` 是給步驟 7b 掃門檻用的向量化版本 |
| `baseline_ml.py` | 步驟 7：RF、XGBoost 的 LOSO 評估 |
| `baseline_dl.py` | 步驟 7：1D-CNN、LSTM、ViT 的 LOSO 評估 |
| `nets.py` | 步驟 7、8：神經網路結構，訓練和推論共用 |
| `tune_threshold.py` | 步驟 7b：巢狀 LOSO 挑警報門檻和連續窗口數 |
| `export_model.py` | 步驟 8：用全部受試者訓練並打包模型，門檻讀步驟 7b 的結果 |
| `detector.py` | 步驟 8、9：即時偵測介面 `FallDetector`（前兆警報 + 活動辨識） |
| `activity.py` | 步驟 9：活動辨識的窗口、LOSO 評估、匯出 |
| `check_labels.py` | 步驟 10：檢查官方「開始跌倒」標註的時間點 |
| `ablation.py` | 步驟 10：消融實驗 |
| `urfd.py` | 步驟 10：URFD 跨資料集測試（下載、萃取骨架、評估） |
| `report_figures.py` | 報告用的圖和表 |
| `demo.py` | 離線 demo 影片 |
| `app/webcam.py` | 讀取攝影機或影片，逐幀擷取骨架並呼叫 `FallDetector`，顯示骨架與警報狀態 |
| `app/line_alert.py` | 在背景透過 LINE Messaging API 推播跌倒前兆警報，兩次推播嘗試至少間隔 30 秒 |
| `day1_inspect.py` | 早期檢查 Koffi et al. 的 3D 骨架資料（見[資料與參考](#資料與參考)）格式用，目前的流程沒有用到 |
| `upfall_download_list.csv` | 要下載的 391 個試次和優先順序 |
| `upfall_links_all.csv` | UP-Fall 全部檔案的下載連結 |

**沒有放進 git 的資料夾**（太大，或可以重新產生）：

| 資料夾 | 內容 | 怎麼產生 |
|---|---|---|
| `rawdata_upfall/` | `CompleteDataSet.csv` | 步驟 1 |
| `rawdata/urfd/` | URFD 的官方標註和各段時間戳 | 步驟 10 |
| `skeletons/` | 骨架 CSV（另外用雲端硬碟分享） | 步驟 2 |
| `previews/` | 預覽影片 | 步驟 2 |
| `models/` | MediaPipe 模型、匯出的模型資料夾（`fall_*`、`activity_xgb_2.0s`） | 共用檔案；步驟 8、9 |
| `videos/` | 測試影片、`labels.csv`、`timestamps.csv` | 雲端硬碟 |
| `cache/` | `trials.pkl`、`windows_*.npz`、`oof/`、`nested/`、`activity_windows_*.npz`、`ablation/`、`urfd/` | 步驟 3、6、7、7b、9、10 |
| `outputs/` | 檢查用的圖、萃取紀錄、各步驟的結果表（含交付用的門檻 `tune_threshold/deploy_*.json`）、`report/`、`demo/` | 各步驟 |

## UP-Fall 活動編號

| 編號 | 活動 | 編號 | 活動 |
|---|---|---|---|
| 1 | 向前跌倒（手撐地） | 7 | 站立 |
| 2 | 向前跌倒（膝蓋著地） | 8 | 坐下 |
| 3 | 向後跌倒 | 9 | 撿東西 |
| 4 | 側向跌倒 | 10 | 跳 |
| 5 | 跌坐在地 | 11 | 躺著 |
| 6 | 走路 | | |

檔名 `S3A2T1C1` = 受試者 3、活動 2、第 1 次試驗、鏡頭 1。

## 進度

- [x] 萃取骨架（UP-Fall 鏡頭 1，17 位受試者，共 391 個試次）
- [x] 載入資料、對齊標籤
- [x] 前處理：清洗、正規化
- [x] 特徵萃取 `features.py`
- [x] 切窗口並標註前兆 `make_windows.py`
- [x] 即時偵測介面：一次處理一幀的窗口、`detector.py`、模型匯出
- [x] Baseline：RF / XGBoost
- [x] Baseline：1D-CNN / LSTM / ViT
- [x] specificity（和文獻比較用，見 `outputs/report/tables.md`）
- [x] 在訓練資料內挑門檻（巢狀 LOSO）：XGBoost 誤報從每小時 16.9 次降到 1.6 次（目標 ≤ 1，資料量不足以確認）
- [x] 雙輸出：長窗口活動辨識，11 類 macro-F1 0.835（目標 0.85）
- [x] 確認官方「開始跌倒」的標註：因受試者而不一致
- [x] 消融實驗
- [x] URFD 跨資料集測試
- [x] 報告圖表、demo 影片
- [ ] 即時系統與 LINE Bot 整合

## 資料與參考

- **UP-Fall Detection Dataset**：Martínez-Villaseñor et al., *UP-Fall Detection Dataset: A Multimodal Approach*, Sensors 2019。https://sites.google.com/up.edu.mx/har-up/
- **PreFallKD**：Chi et al., *PreFallKD: Pre-Impact Fall Detection via CNN-ViT Knowledge Distillation*, ICASSP 2023。https://arxiv.org/abs/2303.03634
  - 用 KFall 的穿戴式 IMU 做撞地前偵測：ViT 當老師、輕量 CNN 當學生做知識蒸餾，F1 92.66%、lead time 551.3 ms。
  - 程式碼在 https://github.com/brianchi0607/PREFALLKD-PRE-IMPACT-FALL-DETECTION-VIA-CNN-VIT-KNOWLEDGE-DISTILLATION ，**沒有授權條款**，所以本專案只參考它的方法，沒有複製它的程式碼。
- **Improved 3D Skeletons UP-Fall Dataset**：Koffi et al., *An Improved 3D Skeletons UP-Fall Dataset: Enhancing Data Quality for Efficient Impact Fall Detection*, ICMV 2024。https://arxiv.org/abs/2502.19048
  - 也用 MediaPipe 從 UP-Fall 萃取 33 點骨架，但目標是偵測「撞地」，不是撞地前的預警。
  - 資料在 Zenodo（CC BY 4.0）：https://zenodo.org/records/12773013 ；程式在 https://github.com/Tresor-Koffi/3D_skeletons-UP-Fall-Dataset 。
  - 公開的資料只有受試者 1–5。本專案只用 `day1_inspect.py` 看過它的格式；訓練用的骨架是自己從 17 位受試者的原始影像萃取的，這樣訓練和即時系統用的是同一套 MediaPipe 設定。
- **kd-fall-detection**：*Comparing Teacher Models for Knowledge Distillation-Based Lightweight Fall Detection*，https://github.com/mgsong009/kd-fall-detection （MIT 授權）。
  - 延伸 PreFallKD：在 KFall 上比較 CNN、LSTM、Transformer 當老師時，對輕量 CNN 學生的影響。用受試者分組的 5-fold 評估。
  - 本專案沒有做知識蒸餾，也沒有用它的程式碼，只列為相關研究。
- **MediaPipe Pose Landmarker**：Google，Apache 2.0 授權。
- **UR Fall Detection Dataset（URFD）**：Kwolek & Kepski, *Human fall detection on embedded platform using depth maps and wireless accelerometer*, Computer Methods and Programs in Biomedicine 117(3), 2014。CC BY-NC-SA 4.0，只用於非商業的學術用途。http://fenix.ur.edu.pl/~mkepski/ds/uf.html
