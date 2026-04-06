"""
K-means 聚類模組。

載入下游任務的 embedding，執行 K-means 聚類，
取得 k 個聚類中心作為下游任務的代表性 embedding。
"""

import logging
from pathlib import Path
from typing import List

import numpy as np
from sklearn.cluster import KMeans

logger = logging.getLogger(__name__)


def load_embeddings(
    embedding_dir: str,
    dataset_names: List[str],
) -> np.ndarray:
    """
    從指定目錄載入多個資料集的 embedding 並合併。

    Args:
        embedding_dir: embedding .npy 檔案所在的目錄路徑。
        dataset_names: 要載入的資料集名稱列表。
                       每個名稱對應 {embedding_dir}/{name}.npy 檔案。

    Returns:
        合併後的 embedding 陣列，shape (N_total, embedding_dim)。

    Raises:
        FileNotFoundError: 找不到指定的 .npy 檔案時拋出。
    """
    embedding_dir = Path(embedding_dir)
    all_embeddings: List[np.ndarray] = []

    for name in dataset_names:
        npy_path = embedding_dir / f"{name}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(
                f"找不到 embedding 檔案: {npy_path}"
            )

        emb = np.load(str(npy_path))
        all_embeddings.append(emb)
        logger.info(
            "載入 '%s': shape=%s", name, emb.shape
        )

    merged = np.concatenate(all_embeddings, axis=0)
    logger.info(
        "合併完成: %d 個資料集 → shape=%s",
        len(dataset_names),
        merged.shape,
    )
    return merged


def compute_kmeans_centers(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
) -> np.ndarray:
    """
    對 embedding 執行 K-means 聚類，回傳 L2-normalized 的聚類中心。

    Args:
        embeddings: shape (N, D) 的 embedding 矩陣。
        n_clusters: 聚類數量 k。若 n_clusters > N 則自動降為 N。
        random_state: 隨機種子，預設 42。

    Returns:
        L2-normalized 的聚類中心，shape (n_clusters, D)。
    """
    n_samples = embeddings.shape[0]

    # 若樣本數不足，自動降低 k
    if n_clusters > n_samples:
        logger.warning(
            "n_clusters (%d) > 樣本數 (%d)，自動降為 %d",
            n_clusters,
            n_samples,
            n_samples,
        )
        n_clusters = n_samples

    logger.info(
        "開始 K-means 聚類: n_clusters=%d, n_samples=%d, dim=%d",
        n_clusters,
        n_samples,
        embeddings.shape[1],
    )

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
        max_iter=300,
        verbose=0,
    )
    kmeans.fit(embeddings)

    centers = kmeans.cluster_centers_  # shape (k, D)

    logger.info(
        "K-means 完成: inertia=%.4f, n_iter=%d",
        kmeans.inertia_,
        kmeans.n_iter_,
    )

    # L2 normalize
    norms = np.linalg.norm(centers, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    centers = centers / norms

    logger.info(
        "聚類中心已 L2 normalize: shape=%s", centers.shape
    )

    return centers
