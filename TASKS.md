# SimCore Coreset Selection - 任務拆解計畫

## 專案概述
基於 SimCore 論文實作 Coreset Selection，從 pretraining 資料集中挑選出與下游任務最相關的子集。

## 專案結構（最終目標）
```
Simcore/
├── TASKS.md                    # 本檔案：任務計畫
├── config.yaml                 # 全域設定檔（路徑、超參數等）
├── src/
│   ├── __init__.py
│   ├── dataset_loader.py       # 任務1：ImageNet 格式資料集讀取
│   ├── embedding_extractor.py  # 任務2：DINOv2 embedding 提取
│   ├── kmeans_centers.py       # 任務3：K-means 聚類取中心
│   ├── pretraining_embedder.py # 任務4：Pretraining 資料集 embedding
│   ├── coreset_selector.py     # 任務5：迭代式 Coreset 選擇
│   └── utils.py                # 共用工具函式
├── scripts/
│   ├── step1_extract_downstream_embeddings.py
│   ├── step2_compute_kmeans_centers.py
│   ├── step3_extract_pretraining_embeddings.py
│   ├── step4_run_coreset_selection.py
│   └── step5_export_subset.py
├── outputs/
│   ├── downstream_embeddings/  # 下游任務 embedding CSV
│   ├── pretraining_embeddings/ # Pretraining embedding CSV
│   ├── kmeans_centers/         # K-means 中心檔案
│   └── subset/                 # 最終子集結果
└── requirements.txt
```

---

## 任務 1：專案初始化 + ImageNet 格式資料集讀取器

### 目標
建立專案基礎架構，並實作能讀取 ImageNet 資料夾結構的資料集載入器。

### 詳細需求
- 建立 `config.yaml`，定義所有路徑和超參數
- 建立 `src/dataset_loader.py`，能掃描 ImageNet 格式目錄（root/class_name/image.jpg）
- 支援多個下游任務資料集的合併讀取
- 回傳圖片路徑列表和對應標籤
- 包含基本的錯誤處理和日誌

### Copilot 命令
```
請幫我完成 SimCore 專案的任務1：
1. 建立 requirements.txt，包含：torch, torchvision, transformers, numpy, pandas, scikit-learn, Pillow, PyYAML, tqdm
2. 建立 config.yaml，包含以下設定：
   - downstream_datasets: 一個列表，每個元素有 name 和 path（ImageNet 格式路徑）
   - pretraining_dataset: path 欄位
   - embedding: model_name (預設 "facebook/dinov2-large"), batch_size (預設 64), device (預設 "cuda")
   - kmeans: n_clusters (預設 100)
   - coreset: tau (預設 0.1，代表子集比例)
   - output_dir: 輸出根目錄
3. 建立 src/__init__.py（空檔案）
4. 建立 src/dataset_loader.py，實作 ImageNetDatasetLoader 類別：
   - __init__(self, root_dir: str) 接收 ImageNet 格式的根目錄
   - scan() 方法：掃描 root_dir 下所有子資料夾（類別），收集所有圖片檔案路徑（支援 .jpg, .jpeg, .png, .JPEG）
   - 回傳 List[Tuple[str, str]]，每個 tuple 是 (image_path, class_name)
   - load_multiple_datasets(dataset_configs: List[dict]) 靜態方法：接收多個資料集設定，合併所有圖片路徑
   - 加入 logging 和 tqdm 進度條
5. 建立 src/utils.py，包含：
   - load_config(config_path: str) 讀取 YAML 設定檔
   - ensure_dir(path: str) 確保目錄存在
   - setup_logging() 設定基本日誌格式

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 任務 2：DINOv2 Embedding 提取器（下游任務）

### 目標
使用 DINOv2 模型將下游任務資料集的圖片轉換為 embedding 向量，並保存為 CSV。

### 詳細需求
- 使用 HuggingFace transformers 載入 DINOv2 模型
- 批次處理圖片，提取 [CLS] token 作為 embedding
- 儲存為 CSV：欄位包含 image_path, class_name, embedding（embedding 用逗號分隔的數值字串）
- 支援斷點續傳（如果 CSV 已存在部分結果，可以跳過已處理的圖片）
- GPU 加速

### Copilot 命令
```
請幫我完成 SimCore 專案的任務2：
1. 建立 src/embedding_extractor.py，實作 DINOv2EmbeddingExtractor 類別：
   - __init__(self, model_name: str, device: str, batch_size: int)
     - 使用 transformers 的 AutoModel 和 AutoImageProcessor 載入 DINOv2 模型
     - 模型設為 eval 模式，移到指定 device
   - preprocess(self, image_paths: List[str]) -> DataLoader：
     - 建立一個自訂 Dataset，讀取圖片並用 AutoImageProcessor 預處理
     - 回傳 DataLoader（使用 self.batch_size）
   - extract(self, image_paths: List[str]) -> np.ndarray：
     - 批次推論，取 last_hidden_state 的 [CLS] token（index 0）作為 embedding
     - 使用 torch.no_grad() 節省記憶體
     - 用 tqdm 顯示進度
     - 回傳 shape 為 (N, embedding_dim) 的 numpy array
   - L2 normalize 每個 embedding 向量

2. 建立 scripts/step1_extract_downstream_embeddings.py：
   - 讀取 config.yaml
   - 用 ImageNetDatasetLoader 讀取所有下游任務資料集
   - 用 DINOv2EmbeddingExtractor 提取 embedding
   - 每個下游任務資料集分別儲存為 CSV 到 outputs/downstream_embeddings/{dataset_name}.csv
   - CSV 欄位：image_path, class_name, embedding_0, embedding_1, ..., embedding_d
   - 另外將 embedding 以 numpy .npy 格式儲存（方便後續快速載入）
   - 支援斷點續傳：如果 .npy 檔案已存在，直接跳過該資料集
   - 加入 logging 記錄處理進度和耗時

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 任務 3：K-means 聚類取得下游任務中心 Embedding

### 目標
對下游任務的 embedding 執行 K-means，取得 k 個聚類中心作為代表性 embedding。

### 詳細需求
- 載入任務2產生的 embedding numpy 檔案
- 合併多個下游任務的 embedding（如果有多個）
- 執行 K-means 聚類
- 儲存 k 個中心 embedding

### Copilot 命令
```
請幫我完成 SimCore 專案的任務3：
1. 建立 src/kmeans_centers.py，實作：
   - load_embeddings(embedding_dir: str, dataset_names: List[str]) -> np.ndarray：
     - 從 outputs/downstream_embeddings/ 載入指定資料集的 .npy 檔案
     - 合併所有 embedding 為一個大的 numpy array
   - compute_kmeans_centers(embeddings: np.ndarray, n_clusters: int, random_state: int = 42) -> np.ndarray：
     - 使用 sklearn.cluster.KMeans 進行聚類
     - 回傳 shape 為 (n_clusters, embedding_dim) 的中心 embedding
     - 對中心 embedding 做 L2 normalize
     - 用 logging 記錄聚類的 inertia 和迭代次數

2. 建立 scripts/step2_compute_kmeans_centers.py：
   - 讀取 config.yaml
   - 載入所有下游任務的 embedding
   - 計算 K-means 中心
   - 儲存中心 embedding 到 outputs/kmeans_centers/centers.npy
   - 同時儲存一份 CSV（centers.csv），方便檢視
   - 加入 logging

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 任務 4：Pretraining 資料集 Embedding 提取

### 目標
將 pretraining 資料集的圖片轉為 embedding，支援大規模資料集。

### 詳細需求
- 複用任務2的 DINOv2EmbeddingExtractor
- 因為 pretraining 資料集可能很大，需要分批處理並保存
- 支援分片儲存（每 N 張圖片存一個 .npy shard）
- 同時維護一個完整的 image_path 對應索引

### Copilot 命令
```
請幫我完成 SimCore 專案的任務4：
1. 建立 src/pretraining_embedder.py，實作：
   - extract_pretraining_embeddings(
       extractor: DINOv2EmbeddingExtractor,
       image_paths: List[Tuple[str, str]],
       output_dir: str,
       shard_size: int = 50000
     )：
     - 將 pretraining 資料集的圖片分批（每 shard_size 張）提取 embedding
     - 每一批儲存為 outputs/pretraining_embeddings/shard_{i}.npy
     - 同時儲存 outputs/pretraining_embeddings/shard_{i}_paths.csv，包含每張圖片的 image_path 和 class_name
     - 儲存 outputs/pretraining_embeddings/metadata.json，記錄總共多少 shard、每個 shard 的數量、總圖片數
     - 支援斷點續傳：檢查已存在的 shard，從下一個 shard 開始
   
   - load_pretraining_embeddings(output_dir: str) -> Tuple[np.ndarray, List[str]]：
     - 讀取所有 shard，合併為一個大的 embedding array
     - 同時合併所有 image_path
     - 回傳 (embeddings, image_paths)

2. 建立 scripts/step3_extract_pretraining_embeddings.py：
   - 讀取 config.yaml
   - 用 ImageNetDatasetLoader 讀取 pretraining 資料集
   - 用 DINOv2EmbeddingExtractor 提取 embedding（分 shard 儲存）
   - 加入 logging 記錄每個 shard 的處理進度和總耗時
   - 加入記憶體使用量的監控 log

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 任務 5：迭代式 Coreset Selection 核心演算法

### 目標
實作 SimCore 的核心迭代選擇演算法，從 pretraining 資料中選出最相關的子集。

### 詳細需求
- 載入 K-means 中心 embedding 和 pretraining embedding
- 迭代選擇：每次對 k 個中心，各找出 pretraining 中內積最大的樣本
- 已選過的樣本在後續 iteration 中不再被選
- 持續到子集大小達到 tau 比例
- 最終匯出子集的圖片路徑列表

### Copilot 命令
```
請幫我完成 SimCore 專案的任務5：
1. 建立 src/coreset_selector.py，實作 CoresetSelector 類別：
   - __init__(self, centers: np.ndarray, pretraining_embeddings: np.ndarray, 
              pretraining_paths: List[str], tau: float)：
     - centers: shape (k, d) 的 K-means 中心 embedding（已 L2 normalized）
     - pretraining_embeddings: shape (N, d) 的 pretraining embedding（已 L2 normalized）
     - pretraining_paths: 對應的圖片路徑列表
     - tau: 目標子集比例（0 < tau <= 1）
     - 計算 target_size = int(N * tau)
   
   - select(self) -> List[str]：
     - 核心迭代選擇演算法：
       a. 初始化 selected_indices = set()，subset_paths = []
       b. 計算 similarity_matrix = centers @ pretraining_embeddings.T，shape (k, N)
       c. 開始迭代迴圈，每個 iteration：
          - 對每個中心 embedding (共 k 個)：
            - 在 similarity_matrix 的對應 row 中，排除已選過的 indices
            - 找出內積最大的 pretraining 樣本 index
            - 將該 index 加入 selected_indices
            - 將對應的 image_path 加入 subset_paths
          - 一個 iteration 最多選出 k 筆資料（可能因為去重而少於 k）
          - 如果 len(selected_indices) >= target_size，停止
       d. 如果超過 target_size，截斷到 target_size
       e. 回傳 subset_paths
     - 用 tqdm 顯示 iteration 進度
     - 每 10 個 iteration 用 logging 記錄當前已選數量和進度百分比
   
   - 注意效能優化：
     - similarity_matrix 可能很大（k x N），如果記憶體不足，改用分批計算
     - 已選過的 index 用 mask array 標記，避免每次遍歷 set
     - 使用 numpy 向量化操作而非 Python for loop 來找最大值

2. 建立 scripts/step4_run_coreset_selection.py：
   - 讀取 config.yaml
   - 載入 K-means 中心 embedding
   - 載入 pretraining embedding 和路徑
   - 建立 CoresetSelector 並執行 select()
   - 儲存結果到 outputs/subset/selected_paths.txt（每行一個路徑）
   - 儲存統計資訊到 outputs/subset/selection_stats.json：
     - 總 pretraining 數量、選出數量、tau、k、iteration 次數
   - 加入 logging

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 任務 6：子集匯出 + 完整 Pipeline 腳本

### 目標
將選出的子集複製/連結到新目錄，並建立一鍵執行的完整 pipeline。

### Copilot 命令
```
請幫我完成 SimCore 專案的任務6：
1. 建立 scripts/step5_export_subset.py：
   - 讀取 outputs/subset/selected_paths.txt
   - 將選中的圖片複製（或建立 symlink）到 outputs/subset/images/ 目錄
   - 保持 ImageNet 目錄結構（outputs/subset/images/class_name/image.jpg）
   - 產生 outputs/subset/subset_summary.csv：包含 image_path, class_name
   - 顯示統計：每個 class 被選中多少張、總數量、佔比等
   - 加上 --mode copy|symlink 參數選擇複製方式

2. 建立 scripts/run_pipeline.py：
   - 按順序執行所有步驟的完整 pipeline 腳本
   - 每個步驟前後加入計時
   - 支援 --start-step 參數，可以從指定步驟開始（方便中斷後恢復）
   - 支援 --config 參數指定設定檔路徑

3. 更新 README.md：
   - 專案簡介（SimCore 論文摘要）
   - 安裝步驟
   - 設定檔說明
   - 使用方式（完整 pipeline 和單步執行）
   - 輸出檔案說明

所有程式碼請加上完整的 type hints 和 docstring。
```

---

## 執行順序與注意事項

### 建議執行順序
1. **任務 1** → 測試資料集讀取是否正確
2. **任務 2** → 用小資料集測試 embedding 提取
3. **任務 3** → 測試 K-means 是否正常
4. **任務 4** → 提取 pretraining embedding（最耗時）
5. **任務 5** → 執行核心選擇演算法
6. **任務 6** → 匯出結果並建立完整 pipeline

### 每個任務完成後的測試建議
- 任務 1：準備一個小型的 ImageNet 格式資料夾，測試讀取
- 任務 2：用 10 張圖片測試 embedding 提取和 CSV 儲存
- 任務 3：用任務 2 的結果測試 K-means（k=3）
- 任務 4：用小型 pretraining 資料集測試分片儲存
- 任務 5：用小數據測試迭代選擇邏輯
- 任務 6：測試匯出和 pipeline

### 設定檔範例（config.yaml）
```yaml
downstream_datasets:
  - name: "cifar10"
    path: "D:/datasets/cifar10/train"
  - name: "flowers102"
    path: "D:/datasets/flowers102/train"

pretraining_dataset:
  path: "D:/datasets/imagenet/train"

embedding:
  model_name: "facebook/dinov2-large"
  batch_size: 64
  device: "cuda"

kmeans:
  n_clusters: 100

coreset:
  tau: 0.1

output_dir: "outputs"
```
