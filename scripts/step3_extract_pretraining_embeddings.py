"""
Step 3：提取 Pretraining 資料集的 DINOv2 embedding（分片儲存）。

流程：
1. 用 ImageNetDatasetLoader 讀取 pretraining 資料集（flat 格式）
2. 用 DINOv2EmbeddingExtractor 提取 embedding
3. 以 shard 方式儲存 .npy + .csv + metadata.json
4. 支援斷點續傳
"""

import argparse
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset_loader import ImageNetDatasetLoader
from src.embedding_extractor import DINOv2EmbeddingExtractor
from src.pretraining_embedder import (
    extract_pretraining_embeddings,
    load_pretraining_embeddings,
)
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """主程式：讀取設定、載入 pretraining 資料集、提取並儲存 embedding。"""
    parser = argparse.ArgumentParser(
        description="Step 3: 提取 Pretraining 資料集的 DINOv2 embedding"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="設定檔路徑 (預設: config.yaml)",
    )
    parser.add_argument(
        "--shard-size",
        type=int,
        default=50000,
        help="每個 shard 的圖片數量 (預設: 50000)",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    # --- 載入 pretraining 資料集 ---
    pretrain_cfg = config["pretraining_dataset"]
    pretrain_path = pretrain_cfg["path"]

    logger.info("📂 載入 Pretraining 資料集: %s", pretrain_path)
    loader = ImageNetDatasetLoader(pretrain_path)
    image_paths = loader.scan()  # List[Tuple[str, str]]
    logger.info("  圖片數量: %d", len(image_paths))

    # --- 建立輸出目錄 ---
    output_dir = ensure_dir(
        Path(config["output_dir"]) / "pretraining_embeddings"
    )

    # --- 初始化 extractor ---
    emb_cfg = config["embedding"]
    extractor = DINOv2EmbeddingExtractor(
        model_name=emb_cfg["model_name"],
        device=emb_cfg["device"],
        batch_size=emb_cfg["batch_size"],
    )

    # --- 提取 embedding（分片） ---
    total_start = time.time()

    extract_pretraining_embeddings(
        extractor=extractor,
        image_paths=image_paths,
        output_dir=str(output_dir),
        shard_size=args.shard_size,
    )

    total_elapsed = time.time() - total_start
    logger.info("提取完成，總耗時 %.1f 秒", total_elapsed)

    # --- 驗證：載入合併後的 embedding ---
    logger.info("📋 驗證：載入並合併所有 shard ...")
    embeddings, paths = load_pretraining_embeddings(str(output_dir))

    logger.info("  合併後 shape: %s", embeddings.shape)
    logger.info("  路徑數量: %d", len(paths))

    # L2 norm 檢查
    import numpy as np

    norms = np.linalg.norm(embeddings, axis=1)
    logger.info(
        "  L2 norms: min=%.6f, max=%.6f, mean=%.6f",
        norms.min(),
        norms.max(),
        norms.mean(),
    )

    logger.info("🎉 Step 3 完成！")


if __name__ == "__main__":
    main()
