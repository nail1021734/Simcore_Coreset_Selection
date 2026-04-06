"""
Step 2：計算下游任務 embedding 的 K-means 聚類中心。

載入 Step 1 產生的所有下游任務 embedding，合併後執行 K-means，
儲存聚類中心為 .npy 和 .csv。
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.kmeans_centers import compute_kmeans_centers, load_embeddings
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """主程式：載入 embedding、計算 K-means 中心、儲存結果。"""
    parser = argparse.ArgumentParser(
        description="Step 2: 計算下游任務 embedding 的 K-means 聚類中心"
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

    # 路徑設定
    output_base = Path(config["output_dir"])
    embedding_dir = output_base / "downstream_embeddings"
    centers_dir = ensure_dir(output_base / "kmeans_centers")

    npy_path = centers_dir / "centers.npy"
    csv_path = centers_dir / "centers.csv"

    # 取得所有下游任務名稱
    dataset_names = [ds["name"] for ds in config["downstream_datasets"]]
    n_clusters = config["kmeans"]["n_clusters"]

    logger.info("下游任務: %s", dataset_names)
    logger.info("目標聚類數: %d", n_clusters)

    # 載入 embedding
    start_time = time.time()
    embeddings = load_embeddings(str(embedding_dir), dataset_names)

    # 計算 K-means 中心
    centers = compute_kmeans_centers(
        embeddings,
        n_clusters=n_clusters,
    )

    # 儲存 .npy
    np.save(str(npy_path), centers)
    logger.info("聚類中心 NPY 已儲存: %s (shape=%s)", npy_path, centers.shape)

    # 儲存 .csv
    embedding_dim = centers.shape[1]
    columns = [f"dim_{i}" for i in range(embedding_dim)]
    df = pd.DataFrame(centers, columns=columns)
    df.insert(0, "center_id", range(len(centers)))
    df.to_csv(str(csv_path), index=False)
    logger.info("聚類中心 CSV 已儲存: %s", csv_path)

    elapsed = time.time() - start_time
    logger.info(
        "🎉 Step 2 完成！%d 個中心, 耗時 %.1f 秒",
        centers.shape[0],
        elapsed,
    )


if __name__ == "__main__":
    main()
