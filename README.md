# 非接觸式長者跌倒前兆預警系統

用一般攝影機拍到的人體骨架，在**身體撞到地面之前**判斷出「這個人正在跌倒」，再透過 LINE Bot 發出警報。

方法參考 PreFallKD（ICASSP 2023）：原論文用穿戴式感測器（IMU），這裡改成用 MediaPipe 從影像抓出的 33 個骨架點。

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
   │  （之後）模型 → LINE Bot
   ▼
跌倒前兆警報
```

**所有步驟共通的三個原則**

- **只用過去的幀**：第 i 幀的結果只用到第 0..i 幀，所以算出來的預警時間不會因為偷看未來而被高估。
- **時間一律用時間戳**：UP-Fall 每位受試者的幀率不同（15.6–20.9 fps），幀間隔也不固定，所以參數都以「秒」為單位，換成 30 fps 的鏡頭效果也一樣。
- **離線和即時共用同一份程式**：步驟 4、5 都有一次處理一幀的版本，結果和離線版完全相同，見[即時系統怎麼串](#即時系統怎麼串)。

## 步驟 0：安裝環境

先裝好 [uv](https://docs.astral.sh/uv/)，再執行：

```bash
uv sync
```

會依照 `pyproject.toml` 和 `uv.lock` 建好 `.venv/`（Python 3.12），每個人的環境都一樣。之後所有程式都用 `uv run xxx.py` 執行。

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

每個試次會「下載影像壓縮檔 → 解壓縮 → MediaPipe 抓骨架 → 刪掉影像」，所以硬碟上同時只會有一個試次的影像。MediaPipe 模型第一次執行時會自動下載到 `models/`。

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

## 即時系統怎麼串

即時系統一次只會拿到一幀，每一幀依序呼叫：

```python
from preprocess import StreamingPreprocessor
from features import StreamingFeatures

sp, sf = StreamingPreprocessor(), StreamingFeatures()
# 每拿到一幀：landmarks 是 MediaPipe 的 (33, 4) 陣列（x, y, z, visibility），t 是秒
f = sf.step(sp.step(landmarks, t), t)   # (12,)，和離線版算出來的完全相同
```

- 沒偵測到人時，`landmarks` 傳全部是 NaN 的 (33, 4) 陣列，不要跳過這一幀。
- 模型的輸入是窗口（步驟 6），**一次處理一幀的窗口版本還沒寫**，接上模型之前要補。

## 檔案說明

| 檔案 | 功能 |
|---|---|
| `extract_skeletons.py` | 步驟 1、2：下載 UP-Fall 並萃取骨架 |
| `data_loader.py` | 步驟 3：讀骨架、對齊標籤、找出跌倒時間點 |
| `preprocess.py` | 步驟 4：清洗與正規化 |
| `features.py` | 步驟 5：逐幀特徵 |
| `make_windows.py` | 步驟 6：切窗口、標註前兆 |
| `day1_inspect.py` | 早期檢查 Zenodo 版 3D Skeletons 資料格式用，目前的流程沒有用到 |
| `upfall_download_list.csv` | 要下載的 391 個試次和優先順序 |
| `upfall_links_all.csv` | UP-Fall 全部檔案的下載連結 |

**沒有放進 git 的資料夾**（太大，或可以重新產生）：

| 資料夾 | 內容 | 怎麼產生 |
|---|---|---|
| `rawdata_upfall/` | `CompleteDataSet.csv` | 步驟 1 |
| `skeletons/` | 骨架 CSV（另外用雲端硬碟分享） | 步驟 2 |
| `previews/` | 預覽影片 | 步驟 2 |
| `models/` | MediaPipe 模型 | 步驟 2 自動下載 |
| `cache/` | `trials.pkl`、`windows_*.npz` | 步驟 3、6 |
| `outputs/` | 檢查用的圖、萃取紀錄 | 各步驟 |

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

- [ ] 萃取骨架（UP-Fall 鏡頭 1，17 位受試者，共 391 個試次）：進行中
- [x] 載入資料、對齊標籤
- [x] 前處理：清洗、正規化
- [x] 特徵萃取 `features.py`
- [x] 切窗口並標註前兆 `make_windows.py`
- [ ] 即時版的窗口（給即時系統用）
- [ ] Baseline 模型：RF / XGBoost、1D-CNN / LSTM，用 LOSO 評估
- [ ] 前兆模型與預警時間（lead time）評估
- [ ] 即時系統與 LINE Bot 整合

## 資料與參考

- **UP-Fall Detection Dataset**：Martínez-Villaseñor et al., *UP-Fall Detection Dataset: A Multimodal Approach*, Sensors 2019。https://sites.google.com/up.edu.mx/har-up/
- **PreFallKD**：Chi et al., *PreFallKD: Pre-Impact Fall Detection via CNN-ViT Knowledge Distillation*, ICASSP 2023。本專案只參考它的方法，沒有複製它的程式碼。
- **MediaPipe Pose Landmarker**：Google，Apache 2.0 授權。
