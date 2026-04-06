"""
Step 1：提取下游任務資料集的 DINOv2 embedding。

對 config.yaml 中列出的每個下游任務資料集：
1. 用 ImageNetDatasetLoader 讀取圖片
2. 用 DINOv2EmbeddingExtractor 提取 embedding
3. 儲存為 .npy（embedding 矩陣）和 .csv（含路徑、類別、embedding）
4. 支援斷點續傳（若 .npy 已存在則跳過）
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset_loader import ImageNetDatasetLoader
from src.embedding_extractor import DINOv2EmbeddingExtractor
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger(__name__)


def save_embeddings_csv(
    image_paths: list[str],
    class_names: list[str],
    embeddings: np.ndarray,
    csv_path: str,
) -> None:
    """
    將 embedding 連同圖片路徑、類別儲存為 CSV。

    CSV 欄位：image_path, class_name, embedding_0, embedding_1, ..., embedding_d

    Args:
        image_paths: 圖片路徑列表。
        class_names: 對應的類別名稱列表。
        embeddings: shape (N, D) 的 embedding 矩陣。
        csv_path: 輸出 CSV 檔案路徑。
    """
    embedding_dim = embeddings.shape[1]
    emb_columns = [f"embedding_{i}" for i in range(embedding_dim)]

    df = pd.DataFrame(embeddings, columns=emb_columns)
    df.insert(0, "image_path", image_paths)
    df.insert(1, "class_name", class_names)

    df.to_csv(csv_path, index=False)
    logger.info("CSV 已儲存: %s (%d 筆, %d 維)", csv_path, len(df), embedding_dim)


def process_dataset(
    name: str,
    loader: ImageNetDatasetLoader,
    extractor: DINOv2EmbeddingExtractor,
    output_dir: Path,
) -> None:
    """
    處理單一下游任務資料集：提取 embedding 並儲存。

    Args:
        name: 資料集名稱。
        loader: 已初始化的 ImageNetDatasetLoader。
        extractor: DINOv2EmbeddingExtractor 實例。
        output_dir: 輸出目錄（outputs/downstream_embeddings/）。
    """
    npy_path = output_dir / f"{name}.npy"
    csv_path = output_dir / f"{name}.csv"
    paths_npy_path = output_dir / f"{name}_paths.npy"

    # 斷點續傳：若 .npy 已存在則跳過
    if npy_path.exists():
        logger.info("⏭️  跳過 '%s'（%s 已存在）", name, npy_path)
        return

    start_time = time.time()
    logger.info("🔄 處理資料集: %s", name)

    # 取得圖片路徑和類別資訊
    scan_results = loader.scan()  # List[Tuple[str, str]]
    image_paths = [path for path, _ in scan_results]
    class_names = [cls for _, cls in scan_results]

    logger.info("  圖片數量: %d", len(image_paths))

    # 提取 embedding
    embeddings = extractor.extract(image_paths)

    # 儲存 .npy（embedding 矩陣，方便後續快速載入）
    np.save(str(npy_path), embeddings)
    logger.info("  NPY 已儲存: %s (shape=%s)", npy_path, embeddings.shape)

    # 儲存路徑資訊（用 numpy 字串陣列）
    np.save(str(paths_npy_path), np.array(scan_results, dtype=object))
    logger.info("  路徑 NPY 已儲存: %s", paths_npy_path)

    # 儲存 CSV
    save_embeddings_csv(image_paths, class_names, embeddings, str(csv_path))

    elapsed = time.time() - start_time
    logger.info(
        "✅ '%s' 處理完成: %d 張, %.1f 秒 (%.2f 張/秒)",
        name,
        len(image_paths),
        elapsed,
        len(image_paths) / elapsed if elapsed > 0 else 0,
    )


def main() -> None:
    """主程式：讀取設定、載入資料集、提取並儲存 embedding。"""
    parser = argparse.ArgumentParser(
        description="Step 1: 提取下游任務資料集的 DINOv2 embedding"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="設定檔路徑 (預設: config.yaml)",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    # 建立輸出目錄
    output_dir = ensure_dir(
        Path(config["output_dir"]) / "downstream_embeddings"
    )

    # 初始化 extractor
    emb_cfg = config["embedding"]
    extractor = DINOv2EmbeddingExtractor(
        model_name=emb_cfg["model_name"],
        device=emb_cfg["device"],
        batch_size=emb_cfg["batch_size"],
    )

    # 載入並處理每個下游任務資料集
    total_start = time.time()
    dataset_configs = config["downstream_datasets"]

    loaders = ImageNetDatasetLoader.load_multiple_datasets(dataset_configs)

    for name, loader in loaders.items():
        process_dataset(name, loader, extractor, output_dir)

    total_elapsed = time.time() - total_start
    logger.info(
        "🎉 全部完成！共處理 %d 個資料集，總耗時 %.1f 秒",
        len(loaders),
        total_elapsed,
    )


if __name__ == "__main__":
    main()
