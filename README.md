# 非接觸式長者跌倒前兆預警系統

用一般攝影機拍到的人體骨架，在**身體撞到地面之前**就判斷出「這個人正在跌倒」，再透過 LINE Bot 發出警報。

方法參考 PreFallKD（ICASSP 2023）：原論文用穿戴式感測器（IMU），這裡改成用 MediaPipe 從影像抓出的 33 個骨架點。

## 整體流程

```
UP-Fall 原始影像
   │  步驟 2  extract_skeletons.py   用 MediaPipe 抓出每一幀的 33 個骨架點
   ▼
skeletons/*.csv
   │  步驟 3  data_loader.py         對上官方標籤，找出「開始跌倒」和「撞到地面」是哪一幀
   ▼
Trial 物件（骨架 + 標籤）
   │  步驟 4  preprocess.py          補缺值、去雜訊、統一座標和大小
   ▼
乾淨的骨架序列
   │  （進行中）features.py → make_windows.py → 模型 → LINE Bot
   ▼
跌倒前兆警報
```

## 步驟 0：安裝環境

需要先裝好 [uv](https://docs.astral.sh/uv/)（Python 套件管理工具）。

```bash
uv sync
```

這一步會依照 `pyproject.toml` 和 `uv.lock` 建好 `.venv/`，Python 版本固定為 3.12，所以每個人的環境都一樣。

## 步驟 1：下載標籤檔

```bash
uv run extract_skeletons.py --dataset-csv
```

這一步會下載 UP-Fall 的 `CompleteDataSet.csv`（約 80 MB），存到 `rawdata_upfall/`。裡面有兩樣東西：

- 每一幀的官方標籤：目前在做哪個動作、是不是正在跌倒
- 腰帶加速度計的數值：用來判斷身體撞到地面的時間點

## 步驟 2：萃取骨架

先跑受試者 1 的 11 個試次，確認流程沒問題：

```bash
uv run extract_skeletons.py --priority 1
```

沒問題就跑全部：

```bash
uv run extract_skeletons.py --priority 2 3
```

每個試次會依序經過這 4 步：

1. 從 Google Drive 下載影像壓縮檔
2. 解壓縮
3. 用 MediaPipe 抓骨架
4. 刪掉影像

所以硬碟上同時只會有一個試次的影像。

| 優先順序 | 內容 | 數量 |
|---|---|---|
| 1 | 受試者 1 的全部 11 種活動 | 11 個 |
| 2 | 全部受試者的 5 種跌倒，加上「撿東西」 | 300 個 |
| 3 | 全部受試者的日常活動：走路、站、坐、跳、躺 | 80 個 |

**小技巧**
- 跑到一半中斷也沒關係，重跑同一行指令會自動跳過已經完成的試次。
- 兩個人可以分工跑，例如一個人加 `--subjects 1-9`，另一個人加 `--subjects 10-17`。
- 加 `--dry-run` 只會列出要處理的檔案，不會真的下載。
- Mac 跑長時間的話，在指令前面加 `caffeinate -i`，避免電腦睡眠。
- 跌倒試次一個約 20 秒，日常活動一個約 75 秒。全部跑完約 3–4 小時。

**產出**

| 位置 | 內容 |
|---|---|
| `skeletons/S{受試者}A{活動}T{試次}C1.csv` | 每幀一列：時間戳、有沒有偵測到人、33 個點的 x / y / z / 信心度 |
| `previews/*.mp4` | 跌倒和撿東西的低解析度影片，用來人工檢查 |
| `outputs/extract_log.csv` | 每個試次成功或失敗、偵測率、花了幾秒 |

## 步驟 3：載入資料並檢查

```bash
uv run data_loader.py
```

這一步把骨架 CSV 和步驟 1 的官方標籤逐幀對齊，再印出每個試次的摘要。

| 欄位 | 意思 |
|---|---|
| `det` | 整段影片有偵測到人的比例 |
| `fall_start` | 官方標註的「開始跌倒」是第幾幀 |
| `impact` | 第一次撞到地面是第幾幀（腰帶加速度第一次出現尖峰） |
| `fall_s` | 從開始跌倒到撞地花了幾秒，也就是預警最多能提早多久 |
| `det_pre` | 撞地之前有偵測到人的比例。這個比 `det` 重要，因為我們只需要撞地前的資料 |

在其他程式裡這樣用：

```python
from data_loader import load_all
trials = load_all(subjects=[1, 2])   # 只讀受試者 1、2
```

第一次讀取會建立快取 `cache/trials.pkl`，之後幾秒內就能讀完。重新萃取過的試次會自動更新快取。

## 步驟 4：前處理

```bash
uv run preprocess.py
```

這一步會對幾個代表性的試次畫出「處理前 vs 處理後」的比對圖，存在 `outputs/*_preprocess.png`。

前處理依序做這 4 件事：

| 處理 | 做什麼 | 為什麼 |
|---|---|---|
| 去掉不可靠的點 | 信心度太低、或一幀內移動太遠的點，當作缺值 | MediaPipe 偶爾會抓錯或亂跳 |
| 補缺值 | 缺值時沿用前一個值，最多 0.25 秒 | 短暫被遮住時骨架不會斷掉 |
| 平滑 | 只用過去的幀做平滑（EMA） | 去雜訊，又不會偷看未來，所以預警時間不會被高估 |
| 正規化 | 以髖部中心為原點，再除以軀幹長度 | 不管人離鏡頭遠近、站在畫面哪裡，數值都在同一個尺度 |

在其他程式裡這樣用：

```python
from preprocess import preprocess
out = preprocess(trial.skel, trial.t)
out["pose"]          # 正規化後的 33 個點
out["com"]           # 髖部中心的位置（用來算下墜速度）
out["tilt"]          # 軀幹傾斜角度：0 = 直立，90 = 躺平
out["torso_ratio"]   # 軀幹看起來變短多少（往鏡頭方向倒時會變小）
out["valid"]         # 這一幀能不能用
```

即時系統一次只會拿到一幀，要用 `StreamingPreprocessor`，它算出來的結果和 `preprocess()` 完全相同：

```python
from preprocess import StreamingPreprocessor
sp = StreamingPreprocessor()
out = sp.step(landmarks, t)   # landmarks: (33, 4)，t: 秒
```

## 檔案說明

| 檔案 | 功能 |
|---|---|
| `extract_skeletons.py` | 步驟 1、2：下載 UP-Fall 並萃取骨架 |
| `data_loader.py` | 步驟 3：讀骨架、對齊標籤、找出跌倒時間點 |
| `preprocess.py` | 步驟 4：清洗與正規化（離線和即時共用） |
| `day1_inspect.py` | 早期用來檢查 Zenodo 版 3D Skeletons UP-Fall 資料格式的工具，目前的流程沒有用到 |
| `upfall_download_list.csv` | 要下載的 391 個試次和優先順序 |
| `upfall_links_all.csv` | UP-Fall 全部檔案的下載連結 |

**沒有放進 git 的資料夾**（太大，或可以重新產生）：`rawdata_upfall/`、`skeletons/`、`previews/`、`models/`、`cache/`、`outputs/`。骨架 CSV 會另外用雲端硬碟分享。

## UP-Fall 活動編號

| 編號 | 活動 | 編號 | 活動 |
|---|---|---|---|
| 1 | 向前跌倒（手撐地） | 7 | 站立 |
| 2 | 向前跌倒（膝蓋著地） | 8 | 坐下 |
| 3 | 向後跌倒 | 9 | 撿東西 |
| 4 | 側向跌倒 | 10 | 跳 |
| 5 | 跌坐在地 | 11 | 躺著 |
| 6 | 走路 | | |

檔名 `S3A2T1C1` 的意思是：受試者 3、活動 2、第 1 次試驗、鏡頭 1。

## 進度

- [x] 萃取骨架（UP-Fall 鏡頭 1，17 位受試者）
- [x] 載入資料、對齊標籤
- [x] 前處理：清洗、正規化
- [ ] 特徵萃取 `features.py`
- [ ] 切窗口並標註前兆 `make_windows.py`
- [ ] Baseline 模型：RF / XGBoost、1D-CNN / LSTM，用 LOSO（每次留一位受試者測試）評估
- [ ] 前兆模型與預警時間（lead time）評估
- [ ] 即時系統與 LINE Bot 整合

## 資料與參考

- **UP-Fall Detection Dataset**：Martínez-Villaseñor et al., *UP-Fall Detection Dataset: A Multimodal Approach*, Sensors 2019。https://sites.google.com/up.edu.mx/har-up/
- **PreFallKD**：Chi et al., *PreFallKD: Pre-Impact Fall Detection via CNN-ViT Knowledge Distillation*, ICASSP 2023。本專案只參考它的方法，並沒有複製它的程式碼。
- **MediaPipe Pose Landmarker**：Google，Apache 2.0 授權。
