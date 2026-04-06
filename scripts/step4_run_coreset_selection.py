"""
Step 4：執行迭代式 Coreset Selection。

流程：
1. 載入 K-means 中心 embedding（outputs/kmeans_centers/centers.npy）
2. 載入 pretraining embedding 和路徑（outputs/pretraining_embeddings/）
3. 用 CoresetSelector 執行迭代選擇
4. 儲存結果到 outputs/subset/selected_paths.txt + selection_stats.json
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.coreset_selector import CoresetSelector
from src.pretraining_embedder import load_pretraining_embeddings
from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger(__name__)


def main() -> None:
    """主程式：載入資料、執行 Coreset Selection、儲存結果。"""
    parser = argparse.ArgumentParser(
        description="Step 4: 迭代式 Coreset Selection"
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

    output_root = Path(config["output_dir"])

    # --- 1. 載入 K-means 中心 ---
    centers_path = output_root / "kmeans_centers" / "centers.npy"
    if not centers_path.exists():
        logger.error("找不到 K-means 中心: %s", centers_path)
        logger.error("請先執行 step2_compute_kmeans_centers.py")
        sys.exit(1)

    centers = np.load(str(centers_path))
    logger.info("📂 載入 K-means 中心: shape=%s", centers.shape)

    # --- 2. 載入 Pretraining embedding ---
    pretrain_emb_dir = str(output_root / "pretraining_embeddings")
    logger.info("📂 載入 Pretraining embedding...")

    try:
        pretraining_embeddings, pretraining_paths = load_pretraining_embeddings(
            pretrain_emb_dir
        )
    except FileNotFoundError as e:
        logger.error("載入 pretraining embedding 失敗: %s", e)
        logger.error("請先執行 step3_extract_pretraining_embeddings.py")
        sys.exit(1)

    logger.info(
        "  Pretraining: shape=%s, %d 條路徑",
        pretraining_embeddings.shape,
        len(pretraining_paths),
    )

    # --- 3. 執行 Coreset Selection ---
    tau = config["coreset"]["tau"]

    selector = CoresetSelector(
        centers=centers,
        pretraining_embeddings=pretraining_embeddings,
        pretraining_paths=pretraining_paths,
        tau=tau,
    )

    total_start = time.time()
    selected_paths = selector.select()
    total_elapsed = time.time() - total_start

    logger.info("選擇完成，耗時 %.2f 秒", total_elapsed)

    # --- 4. 儲存結果 ---
    subset_dir = ensure_dir(output_root / "subset")

    # 4a. selected_paths.txt（每行一個路徑）
    txt_path = subset_dir / "selected_paths.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        for path in selected_paths:
            f.write(path + "\n")
    logger.info("✅ 已儲存選取路徑: %s (%d 筆)", txt_path, len(selected_paths))

    # 4b. selection_stats.json
    stats = {
        "total_pretraining": selector.n_pretraining,
        "selected_count": len(selected_paths),
        "tau": tau,
        "k": selector.k,
        "target_size": selector.target_size,
        "iteration_count": selector.iteration_count,
        "elapsed_seconds": round(total_elapsed, 2),
    }

    stats_path = subset_dir / "selection_stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
    logger.info("✅ 已儲存統計資訊: %s", stats_path)

    # --- 5. 列印摘要 ---
    logger.info("=" * 60)
    logger.info("Coreset Selection 摘要")
    logger.info("=" * 60)
    logger.info("  Pretraining 總數: %d", stats["total_pretraining"])
    logger.info("  選出數量:         %d", stats["selected_count"])
    logger.info("  目標比例 (tau):   %.4f", stats["tau"])
    logger.info("  K-means 中心數:   %d", stats["k"])
    logger.info("  迭代次數:         %d", stats["iteration_count"])
    logger.info("  總耗時:           %.2f 秒", stats["elapsed_seconds"])
    logger.info("=" * 60)
    logger.info("🎉 Step 4 完成！")


if __name__ == "__main__":
    main()
