"""
迭代式 Coreset Selection 核心模組。

實作 SimCore 論文的核心選擇演算法：
基於 K-means 聚類中心與 pretraining embedding 的內積相似度，
迭代地從 pretraining 資料集中選出與下游任務最相關的子集。

演算法流程：
1. 計算 similarity_matrix = centers @ pretraining_embeddings.T
2. 每個 iteration，對每個中心找出未選過的最相似 pretraining 樣本
3. 重複直到選出 target_size = int(N * tau) 個樣本
"""

import logging
import time
from typing import List

import numpy as np
from tqdm import tqdm

logger = logging.getLogger(__name__)


class CoresetSelector:
    """
    SimCore 迭代式 Coreset 選擇器。

    基於 K-means 中心 embedding 與 pretraining embedding 之間的
    cosine similarity（內積），迭代地選出最相關的子集。

    Attributes:
        centers: shape (k, d) 的聚類中心 embedding（已 L2 normalized）。
        pretraining_embeddings: shape (N, d) 的 pretraining embedding（已 L2 normalized）。
        pretraining_paths: 長度為 N 的圖片路徑列表。
        tau: 目標子集比例（0 < tau <= 1）。
        target_size: 目標選出的樣本數量 = int(N * tau)。
        k: 聚類中心數量。
        n_pretraining: pretraining 資料集大小 N。
        embedding_dim: embedding 維度 d。
    """

    def __init__(
        self,
        centers: np.ndarray,
        pretraining_embeddings: np.ndarray,
        pretraining_paths: List[str],
        tau: float,
    ) -> None:
        """
        初始化 CoresetSelector。

        Args:
            centers: shape (k, d) 的 K-means 中心 embedding（已 L2 normalized）。
            pretraining_embeddings: shape (N, d) 的 pretraining embedding（已 L2 normalized）。
            pretraining_paths: 對應的圖片路徑列表，長度必須為 N。
            tau: 目標子集比例（0 < tau <= 1）。

        Raises:
            ValueError: 當 tau 不在 (0, 1] 範圍，或路徑數量與 embedding 不一致時拋出。
        """
        if not (0 < tau <= 1):
            raise ValueError(f"tau 必須在 (0, 1] 範圍內，收到: {tau}")

        if len(pretraining_paths) != pretraining_embeddings.shape[0]:
            raise ValueError(
                f"路徑數量 ({len(pretraining_paths)}) 與 embedding 數量 "
                f"({pretraining_embeddings.shape[0]}) 不一致"
            )

        if centers.shape[1] != pretraining_embeddings.shape[1]:
            raise ValueError(
                f"centers 維度 ({centers.shape[1]}) 與 pretraining embedding "
                f"維度 ({pretraining_embeddings.shape[1]}) 不一致"
            )

        self.centers = centers
        self.pretraining_embeddings = pretraining_embeddings
        self.pretraining_paths = pretraining_paths
        self.tau = tau

        self.k = centers.shape[0]
        self.n_pretraining = pretraining_embeddings.shape[0]
        self.embedding_dim = centers.shape[1]
        self.target_size = int(self.n_pretraining * tau)

        # 確保至少選 1 個
        if self.target_size < 1:
            self.target_size = 1

        logger.info(
            "CoresetSelector 初始化: k=%d, N=%d, d=%d, tau=%.4f, target_size=%d",
            self.k,
            self.n_pretraining,
            self.embedding_dim,
            self.tau,
            self.target_size,
        )

    def _compute_similarity_matrix(self) -> np.ndarray:
        """
        計算 centers 與 pretraining embeddings 之間的相似度矩陣。

        若矩陣過大（超過 2GB），則分批計算以避免 OOM。

        Returns:
            shape (k, N) 的相似度矩陣，值為內積（cosine similarity）。
        """
        # 估算記憶體需求：k * N * 8 bytes (float64)
        estimated_bytes = self.k * self.n_pretraining * 8
        estimated_gb = estimated_bytes / (1024**3)

        logger.info(
            "計算相似度矩陣: shape=(%d, %d), 預估 %.2f GB",
            self.k,
            self.n_pretraining,
            estimated_gb,
        )

        if estimated_gb > 2.0:
            # 分批計算以節省記憶體
            logger.warning(
                "相似度矩陣過大 (%.2f GB)，改用分批計算", estimated_gb
            )
            return self._compute_similarity_matrix_chunked()

        # 直接矩陣乘法：(k, d) @ (d, N) → (k, N)
        similarity_matrix = self.centers @ self.pretraining_embeddings.T
        logger.info("相似度矩陣計算完成: shape=%s", similarity_matrix.shape)
        return similarity_matrix

    def _compute_similarity_matrix_chunked(
        self, chunk_size: int = 10000
    ) -> np.ndarray:
        """
        分批計算相似度矩陣，避免記憶體不足。

        將 pretraining embeddings 按 chunk_size 分塊，
        逐塊計算內積後拼接。

        Args:
            chunk_size: 每次處理的 pretraining 樣本數，預設 10000。

        Returns:
            shape (k, N) 的完整相似度矩陣。
        """
        similarity_matrix = np.empty(
            (self.k, self.n_pretraining), dtype=np.float32
        )

        n_chunks = (self.n_pretraining + chunk_size - 1) // chunk_size
        logger.info("分批計算: %d 個 chunk (每 chunk %d 筆)", n_chunks, chunk_size)

        for i in range(n_chunks):
            start = i * chunk_size
            end = min(start + chunk_size, self.n_pretraining)
            chunk_emb = self.pretraining_embeddings[start:end]  # (chunk, d)
            similarity_matrix[:, start:end] = self.centers @ chunk_emb.T

        return similarity_matrix

    def select(self) -> List[str]:
        """
        執行核心迭代式 Coreset 選擇演算法。

        演算法：
        1. 計算 similarity_matrix = centers @ pretraining_embeddings.T
        2. 初始化 mask array 標記已選樣本
        3. 每個 iteration：
           - 將已選樣本的相似度設為 -inf
           - 對每個中心，用 argmax 找出最相似的未選樣本
           - 加入已選集合
        4. 重複直到達到 target_size

        Returns:
            選出的圖片路徑列表，長度為 target_size。
        """
        start_time = time.time()

        logger.info(
            "🚀 開始 Coreset Selection: 目標選出 %d / %d 筆 (tau=%.4f)",
            self.target_size,
            self.n_pretraining,
            self.tau,
        )

        # Step 1: 計算相似度矩陣
        similarity_matrix = self._compute_similarity_matrix()

        # Step 2: 初始化
        # 用 bool mask 標記已選過的 index（True = 已選）
        selected_mask = np.zeros(self.n_pretraining, dtype=bool)
        selected_indices: List[int] = []
        subset_paths: List[str] = []

        # 估算需要的 iteration 數（每次最多選 k 個）
        max_iterations = (self.target_size + self.k - 1) // self.k
        iteration_count = 0

        # Step 3: 迭代選擇
        pbar = tqdm(
            total=self.target_size,
            desc="Coreset Selection",
            unit="samples",
        )

        while len(selected_indices) < self.target_size:
            iteration_count += 1

            # 建立 masked similarity：已選的位置設為 -inf
            # 每個 iteration 開始時更新 mask
            masked_sim = similarity_matrix.copy()  # (k, N)
            masked_sim[:, selected_mask] = -np.inf

            # 對每個中心找最相似的未選樣本
            # argmax 沿 axis=1 → 每個中心對應的最佳 index
            best_indices = np.argmax(masked_sim, axis=1)  # shape (k,)

            # 去重：同一個 iteration 內可能多個中心指向同一個樣本
            new_indices_this_iter: List[int] = []
            for idx in best_indices:
                idx = int(idx)
                if not selected_mask[idx]:
                    selected_mask[idx] = True
                    new_indices_this_iter.append(idx)
                    selected_indices.append(idx)
                    subset_paths.append(self.pretraining_paths[idx])

                    # 如果已達目標，提前結束
                    if len(selected_indices) >= self.target_size:
                        break

            # 更新進度條
            pbar.update(len(new_indices_this_iter))

            # 每 10 個 iteration 記錄進度
            if iteration_count % 10 == 0:
                progress = len(selected_indices) / self.target_size * 100
                logger.info(
                    "  Iteration %d: 已選 %d / %d (%.1f%%)",
                    iteration_count,
                    len(selected_indices),
                    self.target_size,
                    progress,
                )

            # 安全檢查：如果一個 iteration 沒有新增任何樣本，代表所有樣本都已被選
            if len(new_indices_this_iter) == 0:
                logger.warning(
                    "⚠️  Iteration %d: 無新樣本可選，提前結束 "
                    "(已選 %d / %d)",
                    iteration_count,
                    len(selected_indices),
                    self.target_size,
                )
                break

        pbar.close()

        # Step 4: 截斷到 target_size
        if len(subset_paths) > self.target_size:
            subset_paths = subset_paths[: self.target_size]
            selected_indices = selected_indices[: self.target_size]

        elapsed = time.time() - start_time

        logger.info(
            "🎉 Coreset Selection 完成: 選出 %d 筆, %d 次 iteration, "
            "耗時 %.2f 秒",
            len(subset_paths),
            iteration_count,
            elapsed,
        )

        # 儲存 iteration 次數供外部使用
        self.iteration_count = iteration_count

        return subset_paths
