"""
Pretraining 資料集 Embedding 提取模組。

支援大規模資料集的分片（shard）處理：
- 每 shard_size 張圖片存一個 .npy + 路徑 .csv
- 支援斷點續傳（自動跳過已完成的 shard）
- 提供合併載入所有 shard 的函式
"""

import json
import logging
import math
import os
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _get_memory_usage_mb() -> float:
    """
    取得當前 Python 程序的記憶體使用量（MB）。

    Returns:
        記憶體使用量，單位 MB。若無法取得則回傳 -1。
    """
    try:
        import psutil
        process = psutil.Process(os.getpid())
        return process.memory_info().rss / (1024 * 1024)
    except ImportError:
        # psutil 未安裝，改用簡易方式
        try:
            import resource  # Unix only
            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        except ImportError:
            return -1.0


def extract_pretraining_embeddings(
    extractor: "DINOv2EmbeddingExtractor",
    image_paths: List[Tuple[str, str]],
    output_dir: str,
    shard_size: int = 50000,
) -> None:
    """
    分片提取 pretraining 資料集的 embedding。

    將資料集拆分為多個 shard，每個 shard 獨立儲存 .npy 和 .csv，
    支援斷點續傳。

    Args:
        extractor: 已初始化的 DINOv2EmbeddingExtractor 實例。
        image_paths: 圖片資訊列表，每個元素為 (image_path, class_name)。
        output_dir: 輸出目錄路徑（例如 outputs/pretraining_embeddings/）。
        shard_size: 每個 shard 的圖片數量，預設 50000。
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    total_images = len(image_paths)
    n_shards = math.ceil(total_images / shard_size)

    logger.info(
        "Pretraining embedding 提取: %d 張圖片, %d 個 shard (每 shard %d 張)",
        total_images,
        n_shards,
        shard_size,
    )

    # 檢查斷點續傳：找出已完成的 shard
    start_shard = 0
    for i in range(n_shards):
        npy_path = output_dir / f"shard_{i}.npy"
        csv_path = output_dir / f"shard_{i}_paths.csv"
        if npy_path.exists() and csv_path.exists():
            start_shard = i + 1
        else:
            break

    if start_shard > 0:
        logger.info(
            "⏭️  斷點續傳: 跳過前 %d 個已完成的 shard", start_shard
        )

    total_start = time.time()

    # 逐 shard 處理
    for shard_idx in range(start_shard, n_shards):
        shard_start = shard_idx * shard_size
        shard_end = min(shard_start + shard_size, total_images)
        shard_data = image_paths[shard_start:shard_end]
        shard_count = len(shard_data)

        logger.info(
            "🔄 Shard %d/%d: 圖片 [%d, %d) (%d 張)",
            shard_idx + 1,
            n_shards,
            shard_start,
            shard_end,
            shard_count,
        )

        mem_mb = _get_memory_usage_mb()
        if mem_mb > 0:
            logger.info("  記憶體使用量: %.1f MB", mem_mb)

        # 提取路徑和類別
        paths = [p for p, _ in shard_data]
        class_names = [c for _, c in shard_data]

        # 提取 embedding
        shard_start_time = time.time()
        embeddings = extractor.extract(paths)
        shard_elapsed = time.time() - shard_start_time

        # 儲存 .npy
        npy_path = output_dir / f"shard_{shard_idx}.npy"
        np.save(str(npy_path), embeddings)

        # 儲存路徑 .csv
        csv_path = output_dir / f"shard_{shard_idx}_paths.csv"
        df = pd.DataFrame({"image_path": paths, "class_name": class_names})
        df.to_csv(str(csv_path), index=False)

        logger.info(
            "  ✅ Shard %d 完成: shape=%s, %.1f 秒 (%.2f 張/秒)",
            shard_idx,
            embeddings.shape,
            shard_elapsed,
            shard_count / shard_elapsed if shard_elapsed > 0 else 0,
        )

    # 儲存 metadata
    metadata = {
        "total_images": total_images,
        "n_shards": n_shards,
        "shard_size": shard_size,
        "embedding_dim": extractor.embedding_dim,
        "shard_counts": [],
    }
    for i in range(n_shards):
        s = i * shard_size
        e = min(s + shard_size, total_images)
        metadata["shard_counts"].append(e - s)

    metadata_path = output_dir / "metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    total_elapsed = time.time() - total_start
    logger.info(
        "🎉 全部 shard 完成！%d 張, %d 個 shard, 總耗時 %.1f 秒",
        total_images,
        n_shards,
        total_elapsed,
    )


def load_pretraining_embeddings(
    output_dir: str,
) -> Tuple[np.ndarray, List[str]]:
    """
    載入所有 shard 的 embedding 並合併。

    讀取 metadata.json 取得 shard 數量，依序載入並合併。

    Args:
        output_dir: 包含 shard .npy 和 .csv 的目錄路徑。

    Returns:
        Tuple of:
        - embeddings: shape (N_total, D) 的合併 embedding 矩陣。
        - image_paths: 對應的圖片路徑列表（長度 N_total）。

    Raises:
        FileNotFoundError: metadata.json 或 shard 檔案不存在時拋出。
    """
    output_dir = Path(output_dir)
    metadata_path = output_dir / "metadata.json"

    if not metadata_path.exists():
        raise FileNotFoundError(f"找不到 metadata: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    n_shards = metadata["n_shards"]
    total_images = metadata["total_images"]

    logger.info(
        "載入 pretraining embeddings: %d 個 shard, %d 張圖片",
        n_shards,
        total_images,
    )

    all_embeddings: List[np.ndarray] = []
    all_paths: List[str] = []

    for i in range(n_shards):
        npy_path = output_dir / f"shard_{i}.npy"
        csv_path = output_dir / f"shard_{i}_paths.csv"

        if not npy_path.exists():
            raise FileNotFoundError(f"找不到 shard: {npy_path}")
        if not csv_path.exists():
            raise FileNotFoundError(f"找不到路徑檔: {csv_path}")

        emb = np.load(str(npy_path))
        df = pd.read_csv(str(csv_path))

        all_embeddings.append(emb)
        all_paths.extend(df["image_path"].tolist())

        logger.debug("  Shard %d: shape=%s", i, emb.shape)

    embeddings = np.concatenate(all_embeddings, axis=0)

    logger.info(
        "載入完成: shape=%s, %d 條路徑",
        embeddings.shape,
        len(all_paths),
    )

    return embeddings, all_paths
