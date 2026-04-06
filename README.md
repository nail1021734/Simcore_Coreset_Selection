# SimCore — Coreset Selection Pipeline

基於 [SimCore 論文](https://arxiv.org/abs/2303.15214) 實作的 Coreset Selection 工具，從大規模 pretraining 資料集中自動挑選出與下游任務最相關的子集，用以提升遷移學習效率。

## 核心概念

SimCore 的核心思想是：**不需要用整個 pretraining 資料集來訓練模型，只要選出與目標下游任務最「相關」的子集即可。** 這能大幅降低訓練成本，同時維持甚至提升下游任務的表現。

### 演算法流程

```
下游任務圖片                    Pretraining 圖片
     │                              │
     ▼                              ▼
 ┌──────────┐                  ┌──────────┐
 │  DINOv2  │  Step 1          │  DINOv2  │  Step 3
 │ Embedding│                  │ Embedding│
 └────┬─────┘                  └────┬─────┘
      │                             │
      ▼                             │
 ┌──────────┐                      │
 │ K-means  │  Step 2              │
 │ Centers  │                      │
 └────┬─────┘                      │
      │         ┌──────────┐       │
      └────────►│ Coreset  │◄──────┘
                │ Selection│  Step 4
                └────┬─────┘
                     │
                     ▼
               ┌──────────┐
               │  Export   │  Step 5
               │  Subset   │
               └──────────┘
```

1. **Step 1** — 用 DINOv2 將下游任務圖片轉為 1024 維 embedding 向量
2. **Step 2** — 對下游任務 embedding 做 K-means 聚類，取得 k 個代表性中心
3. **Step 3** — 用 DINOv2 將 pretraining 資料集圖片轉為 embedding（分片儲存）
4. **Step 4** — 迭代選擇：每輪對 k 個中心，各找出 pretraining 中 cosine similarity 最大的樣本，重複直到達到目標比例 τ
5. **Step 5** — 將選出的子集圖片匯出到獨立目錄

---

## 專案結構

```
Simcore/
├── config.yaml                 # 全域設定檔（路徑、超參數）
├── requirements.txt            # Python 依賴
├── README.md                   # 本文件
├── TASKS.md                    # 任務規劃文件
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py       # ImageNet / flat 格式資料集讀取
│   ├── embedding_extractor.py  # DINOv2 embedding 提取器
│   ├── kmeans_centers.py       # K-means 聚類
│   ├── pretraining_embedder.py # Pretraining 分片 embedding（shard）
│   ├── coreset_selector.py     # 迭代式 Coreset 選擇核心演算法
│   └── utils.py                # 共用工具（config、logging、路徑）
├── scripts/
│   ├── run_pipeline.py                         # 一鍵執行完整 pipeline
│   ├── step1_extract_downstream_embeddings.py  # Step 1
│   ├── step2_compute_kmeans_centers.py         # Step 2
│   ├── step3_extract_pretraining_embeddings.py # Step 3
│   ├── step4_run_coreset_selection.py          # Step 4
│   └── step5_export_subset.py                  # Step 5
└── outputs/                    # 所有輸出（自動建立）
    ├── downstream_embeddings/
    ├── pretraining_embeddings/
    ├── kmeans_centers/
    └── subset/
```

---

## 安裝

### 1. 建立 Python 環境

```bash
# 建立虛擬環境（建議 Python 3.10+）
python -m venv .venv

# 啟用（Windows PowerShell）
.venv\Scripts\Activate.ps1

# 啟用（Linux / macOS）
source .venv/bin/activate
```

### 2. 安裝依賴

```bash
pip install -r requirements.txt
```

#### GPU 加速（選用）

Embedding 提取（Step 1、3）是最耗時的步驟，有 GPU 可大幅加速。安裝對應 CUDA 版本的 PyTorch：

```bash
# CUDA 12.4（RTX 30/40 系列）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# CUDA 12.8（RTX 50 系列，需 PyTorch 2.7+）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

> ⚠️ **注意：** 如果你的 GPU 架構不被當前 PyTorch 版本支援（例如 RTX 5070 Ti 的 sm_120 需要 PyTorch ≥ 2.7），程式會自動 fallback 到 CPU。你會在 log 中看到警告訊息。

### 3. 驗證安裝

```bash
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA: {torch.cuda.is_available()}')"
```

---

## 設定檔說明（config.yaml）

`config.yaml` 是唯一需要修改的檔案，所有步驟共用同一份設定。

### 完整設定範例

```yaml
# =============================================================
# SimCore Coreset Selection - 設定檔
# =============================================================

# ── 下游任務資料集 ──────────────────────────────────────────
# 格式：ImageNet 結構（root/class_name/image.jpg）
# 可設定多個下游任務，embedding 會合併後一起做 K-means
downstream_datasets:
  - name: "cifar10"           # 自訂名稱，用於輸出檔名
    path: "D:/datasets/cifar10/train"
  - name: "flowers102"
    path: "D:/datasets/flowers102/train"

# ── Pretraining 資料集 ─────────────────────────────────────
# 支援兩種格式，程式會自動偵測：
#   1. ImageNet 格式：root/class_name/image.jpg
#   2. Flat 格式：root/image.jpg（所有圖片直接放在同一資料夾）
pretraining_dataset:
  path: "D:/datasets/imagenet/train"

# ── DINOv2 Embedding 設定 ──────────────────────────────────
embedding:
  model_name: "facebook/dinov2-large"  # HuggingFace 模型名稱
  batch_size: 64                       # 每批處理的圖片數
  device: "cuda"                       # "cuda" 或 "cpu"

# ── K-means 聚類設定 ───────────────────────────────────────
kmeans:
  n_clusters: 100    # 聚類中心數量

# ── Coreset Selection 設定 ─────────────────────────────────
coreset:
  tau: 0.1           # 子集比例（0 < tau ≤ 1）

# ── 輸出目錄 ───────────────────────────────────────────────
output_dir: "outputs"
```

### 各參數詳細說明

#### `downstream_datasets`（下游任務資料集）

```yaml
downstream_datasets:
  - name: "my_task"
    path: "path/to/dataset"
```

- **name**：自訂名稱，決定輸出檔名（如 `my_task.npy`、`my_task.csv`）
- **path**：ImageNet 格式目錄，結構必須為：
  ```
  path/to/dataset/
  ├── class_a/
  │   ├── img001.jpg
  │   └── img002.jpg
  ├── class_b/
  │   └── img003.jpg
  └── ...
  ```
- 可以設定多個下游任務，它們的 embedding 會在 Step 2 合併後一起聚類
- 支援的圖片格式：`.jpg`、`.jpeg`、`.png`、`.JPEG`

#### `pretraining_dataset`（Pretraining 資料集）

```yaml
pretraining_dataset:
  path: "path/to/pretraining"
```

- **path**：圖片目錄路徑，支援兩種格式：
  - **ImageNet 格式**（有子資料夾）：`root/class_name/image.jpg`
  - **Flat 格式**（無子資料夾）：`root/image.jpg` — 所有圖片直接放同一層
- 程式會自動偵測並處理，不需要指定格式

#### `embedding`（Embedding 提取設定）

| 欄位 | 型別 | 預設 | 說明 |
|---|---|---|---|
| `model_name` | string | `"facebook/dinov2-large"` | HuggingFace 模型名稱，首次使用會自動下載並快取 |
| `batch_size` | int | `64` | 每批同時處理的圖片數。GPU 記憶體不足時調小（如 16 或 32） |
| `device` | string | `"cuda"` | 運算裝置：`"cuda"` 用 GPU 加速，`"cpu"` 用 CPU（較慢但無需 GPU） |

**可用的 DINOv2 模型：**

| 模型 | 維度 | 參數量 | 速度 | 品質 |
|---|---|---|---|---|
| `facebook/dinov2-small` | 384 | 21M | ★★★★★ | ★★ |
| `facebook/dinov2-base` | 768 | 86M | ★★★★ | ★★★ |
| `facebook/dinov2-large` | 1024 | 300M | ★★★ | ★★★★ |
| `facebook/dinov2-giant` | 1536 | 1.1B | ★ | ★★★★★ |

> 💡 **建議：** 一般使用 `dinov2-large` 即可。若 GPU 記憶體有限可用 `dinov2-base`。

#### `kmeans`（K-means 聚類設定）

| 欄位 | 型別 | 預設 | 說明 |
|---|---|---|---|
| `n_clusters` | int | `100` | 聚類中心數 k。影響每輪 iteration 能選出的最大樣本數 |

- **建議值：** 設為下游任務總類別數的 1–5 倍（如 10 類 → 設 50–100）
- 若 `n_clusters` 大於 downstream embedding 總數，會自動降為樣本數
- k 越大，選出的子集越多樣；k 越小，越集中在最相似的樣本

#### `coreset.tau`（子集比例）

| 欄位 | 型別 | 範圍 | 說明 |
|---|---|---|---|
| `tau` | float | `(0, 1]` | 從 pretraining 中選出的比例。0.1 = 選 10% |

- `tau = 0.1` → pretraining 有 100 萬張，選出 10 萬張
- `tau = 0.5` → 選出一半
- `tau = 1.0` → 全選（等同不做篩選）
- **選出的數量 = `int(N × tau)`**，其中 N 為 pretraining 總圖片數

#### `output_dir`（輸出目錄）

- 所有步驟的輸出都放在此目錄下
- 子目錄會自動建立，無需手動建
- 可用相對路徑（相對於執行目錄）或絕對路徑

---

## 執行方式

### 方式一：一鍵執行完整 Pipeline

最簡單的方式，按順序執行 Step 1 → 5：

```bash
python scripts/run_pipeline.py
```

#### run_pipeline.py 參數

| 參數 | 預設值 | 說明 |
|---|---|---|
| `--config` | `config.yaml` | 設定檔路徑 |
| `--start-step` | `1` | 從第幾步開始執行（1–5） |
| `--export-mode` | `copy` | Step 5 匯出方式：`copy`（複製）或 `symlink`（符號連結） |

#### 常用範例

```bash
# 使用預設設定，從頭跑完
python scripts/run_pipeline.py

# 指定設定檔
python scripts/run_pipeline.py --config my_config.yaml

# 中斷恢復：上次跑到 Step 2 掛了，從 Step 3 繼續
python scripts/run_pipeline.py --start-step 3

# 匯出用 symlink 節省磁碟空間（Linux/macOS 建議）
python scripts/run_pipeline.py --export-mode symlink
```

> 💡 **斷點續傳：** 即使不用 `--start-step`，每個步驟內部也有斷點續傳機制。
> 例如 Step 1 提取了 3 個 dataset 中的 2 個就中斷了，重跑時會自動跳過前 2 個。

### 方式二：逐步單獨執行

適合需要在中間步驟檢查結果或調整參數的場景。

#### Step 1：提取下游任務 Embedding

```bash
python scripts/step1_extract_downstream_embeddings.py --config config.yaml
```

- **輸入：** `config.yaml` 中 `downstream_datasets` 列出的每個資料集
- **輸出：** 每個資料集產生 `outputs/downstream_embeddings/{name}.npy` + `.csv`
- **耗時參考：** 1000 張圖片 ≈ 30 秒（GPU）/ 5 分鐘（CPU）
- **斷點續傳：** 若 `.npy` 已存在，自動跳過該資料集

#### Step 2：計算 K-means 中心

```bash
python scripts/step2_compute_kmeans_centers.py --config config.yaml
```

- **輸入：** Step 1 產生的所有 `.npy` 檔案（自動合併多個 downstream dataset）
- **輸出：** `outputs/kmeans_centers/centers.npy` + `centers.csv`
- **耗時參考：** 通常數秒即可完成
- **注意：** 若 `n_clusters` > 下游 embedding 總數，會自動降低並在 log 中顯示警告

#### Step 3：提取 Pretraining Embedding

```bash
python scripts/step3_extract_pretraining_embeddings.py --config config.yaml
```

- **輸入：** `config.yaml` 中 `pretraining_dataset.path` 指向的資料集
- **輸出：** `outputs/pretraining_embeddings/shard_0.npy`、`shard_1.npy`... + `metadata.json`
- **耗時參考：** 這是最耗時的步驟。10 萬張 ≈ 50 分鐘（GPU）/ 8 小時（CPU）
- **分片儲存：** 每 50000 張圖片存一個 shard，避免記憶體溢出
- **斷點續傳：** 自動跳過已完成的 shard

| 額外參數 | 預設值 | 說明 |
|---|---|---|
| `--shard-size` | `50000` | 每個 shard 的圖片數量。記憶體不足時可調小 |

```bash
# 記憶體較小的機器，改用每 10000 張一個 shard
python scripts/step3_extract_pretraining_embeddings.py --shard-size 10000
```

#### Step 4：執行 Coreset Selection

```bash
python scripts/step4_run_coreset_selection.py --config config.yaml
```

- **輸入：** Step 2 的 `centers.npy` + Step 3 的所有 shard
- **輸出：** `outputs/subset/selected_paths.txt` + `selection_stats.json`
- **耗時參考：** 通常數秒至數分鐘（視資料規模）
- **記憶體注意：** 會建立 k × N 的相似度矩陣。若超過 2GB 會自動分批計算

#### Step 5：匯出子集圖片

```bash
python scripts/step5_export_subset.py --config config.yaml --mode copy
```

- **輸入：** Step 4 的 `selected_paths.txt`
- **輸出：** `outputs/subset/images/`（匯出的圖片）+ `subset_summary.csv`
- **目錄結構：**
  - ImageNet 格式的 pretraining → 匯出保持 `images/class_name/image.jpg` 結構
  - Flat 格式的 pretraining → 匯出直接放在 `images/image.jpg`

| 額外參數 | 預設值 | 說明 |
|---|---|---|
| `--mode` | `copy` | `copy`：複製圖片（佔額外空間但獨立）；`symlink`：建立符號連結（省空間） |

> ⚠️ **Windows 注意：** `symlink` 模式在 Windows 上需要管理員權限。若建立失敗會自動改用 `copy`。

---

## 輸出檔案說明

執行完整 pipeline 後，`outputs/` 目錄結構如下：

```
outputs/
├── downstream_embeddings/
│   ├── {name}.npy              # Embedding 矩陣 (N, 1024)，L2 normalized
│   ├── {name}_paths.npy        # 路徑對應表 [(path, class_name), ...]
│   └── {name}.csv              # 完整 CSV：image_path, class_name, embedding_0..1023
│
├── kmeans_centers/
│   ├── centers.npy             # 聚類中心 (k, 1024)，L2 normalized
│   └── centers.csv             # 聚類中心 CSV 格式
│
├── pretraining_embeddings/
│   ├── shard_0.npy             # 第 0 個分片的 embedding
│   ├── shard_0_paths.csv       # 第 0 個分片的路徑
│   ├── shard_1.npy             # （大資料集才會有多個 shard）
│   ├── shard_1_paths.csv
│   └── metadata.json           # 元資訊：shard 數量、每片大小、總圖片數
│
└── subset/
    ├── selected_paths.txt      # 選出的原始圖片路徑（每行一個）
    ├── selection_stats.json    # 選擇統計（總數、選出數、tau、k、迭代次數）
    ├── subset_summary.csv      # 匯出圖片清單
    └── images/                 # 匯出的圖片檔案
```

### selection_stats.json 範例

```json
{
  "total_pretraining": 1281167,
  "selected_count": 128116,
  "tau": 0.1,
  "k": 100,
  "target_size": 128116,
  "iteration_count": 1282,
  "elapsed_seconds": 15.32
}
```

---

## 技術細節

### Embedding 提取
- **模型：** DINOv2（Vision Transformer），使用 HuggingFace transformers 載入
- **表示方式：** 取 last_hidden_state 的 **[CLS] token** 作為圖片的全域表示
- **後處理：** 所有 embedding 做 **L2 normalize**，使得內積 = cosine similarity

### Coreset Selection 演算法
- **相似度矩陣：** `sim = centers @ pretraining_embeddings.T`，shape (k, N)
- **選擇策略：** 每個 iteration，對 k 個中心各取 argmax（已選過的用 mask 排除）
- **效能優化：**
  - 用 numpy bool mask array 標記已選樣本，設為 `-inf` 避免重選
  - `np.argmax` 向量化操作取代 Python for loop
  - 相似度矩陣 > 2GB 時自動切換分批計算

### 斷點續傳機制
- **Step 1：** 已存在的 `.npy` 檔案 → 跳過該資料集
- **Step 3：** 已存在的 shard `.npy` → 從下一個 shard 繼續
- **Pipeline：** 使用 `--start-step` 從指定步驟恢復

### 資料格式支援
- **下游任務：** 必須是 ImageNet 格式（`root/class_name/image.jpg`）
- **Pretraining：** 自動偵測 ImageNet 格式或 flat 格式（`root/image.jpg`）
- **圖片格式：** `.jpg`、`.jpeg`、`.png`、`.JPEG`

---

## 常見問題

### Q: GPU 記憶體不足怎麼辦？
調小 `embedding.batch_size`（如改為 16 或 32），或改用 `dinov2-base` 模型。

### Q: Step 3 跑太久了
- 確認 `device` 設為 `"cuda"` 且 GPU 正常運作
- 可用 `--shard-size` 調小分片大小，方便中斷後續傳
- Pretraining 越大越耗時，100 萬張約需數小時（GPU）

### Q: n_clusters 該設多少？
建議為下游任務總類別數的 1–5 倍。例如 10 類設 50–100，100 類設 200–500。

### Q: tau 該設多少？
- 0.05–0.1：非常精簡的子集，訓練快但可能損失多樣性
- 0.1–0.3：通常的甜蜜點
- 0.3–0.5：保留較多資料，訓練慢但更安全

### Q: 想重跑某個步驟怎麼辦？
刪除該步驟的輸出檔案，再重新執行即可。例如想重跑 Step 2：
```bash
rm outputs/kmeans_centers/*
python scripts/step2_compute_kmeans_centers.py
```

---

## License

MIT
