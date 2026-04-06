"""
DINOv2 Embedding 提取器。

使用 HuggingFace transformers 載入 DINOv2 模型，
將圖片批次轉換為 L2-normalized embedding 向量。

提供兩種使用方式：
1. extract(image_paths) — 傳入圖片路徑列表，回傳 numpy embedding 陣列
2. extract_from_dataset(dataset) — 傳入 torchvision Dataset 物件，直接批次推論
"""

import logging
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

logger = logging.getLogger(__name__)


class ImagePathDataset(Dataset):
    """
    從圖片路徑列表建立的 Dataset，搭配 HuggingFace image processor 預處理。

    Attributes:
        image_paths: 圖片檔案的絕對路徑列表。
        processor: HuggingFace AutoImageProcessor 實例。
    """

    def __init__(
        self,
        image_paths: List[str],
        processor: AutoImageProcessor,
    ) -> None:
        """
        初始化 ImagePathDataset。

        Args:
            image_paths: 圖片路徑列表。
            processor: HuggingFace image processor。
        """
        self.image_paths = image_paths
        self.processor = processor

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int) -> torch.Tensor:
        """
        讀取並預處理第 index 張圖片。

        Args:
            index: 樣本索引。

        Returns:
            預處理後的 pixel_values tensor，shape (C, H, W)。
        """
        img = Image.open(self.image_paths[index]).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        # processor 回傳 shape (1, C, H, W)，squeeze 掉 batch dim
        return inputs["pixel_values"].squeeze(0)


class TransformDatasetWrapper(Dataset):
    """
    包裝 torchvision Dataset（如 ImageFolder），
    用 HuggingFace image processor 取代原始 transform。

    同時記錄每個樣本的 (image_path, class_name) 資訊。

    Attributes:
        dataset: 原始 torchvision Dataset（需有 .samples 屬性）。
        processor: HuggingFace AutoImageProcessor 實例。
        idx_to_class: class_index → class_name 的映射。
    """

    def __init__(
        self,
        dataset: Dataset,
        processor: AutoImageProcessor,
    ) -> None:
        """
        初始化 TransformDatasetWrapper。

        Args:
            dataset: 帶有 .samples 和 .class_to_idx 的 Dataset
                     （ImageFolder 或 FlatImageDataset）。
            processor: HuggingFace image processor。
        """
        self.dataset = dataset
        self.processor = processor
        self.idx_to_class = {v: k for k, v in dataset.class_to_idx.items()}

    def __len__(self) -> int:
        return len(self.dataset.samples)

    def __getitem__(self, index: int) -> torch.Tensor:
        """
        讀取第 index 個樣本，使用 processor 預處理。

        Args:
            index: 樣本索引。

        Returns:
            預處理後的 pixel_values tensor，shape (C, H, W)。
        """
        img_path, _ = self.dataset.samples[index]
        img = Image.open(img_path).convert("RGB")
        inputs = self.processor(images=img, return_tensors="pt")
        return inputs["pixel_values"].squeeze(0)

    def get_sample_info(self, index: int) -> tuple[str, str]:
        """
        取得第 index 個樣本的路徑和類別名稱。

        Args:
            index: 樣本索引。

        Returns:
            (image_path, class_name) tuple。
        """
        img_path, class_idx = self.dataset.samples[index]
        class_name = self.idx_to_class[class_idx]
        return str(Path(img_path).resolve()), class_name


class DINOv2EmbeddingExtractor:
    """
    使用 DINOv2 模型提取圖片 embedding。

    從 [CLS] token 取得 embedding 向量，並做 L2 normalize。
    支援 GPU 加速和批次處理。

    Attributes:
        model_name: HuggingFace 模型名稱。
        device: 運算裝置 ("cuda" 或 "cpu")。
        batch_size: 批次大小。
        model: DINOv2 模型實例。
        processor: 圖片預處理器。
        embedding_dim: 模型輸出的 embedding 維度。
    """

    def __init__(
        self,
        model_name: str = "facebook/dinov2-large",
        device: str = "cuda",
        batch_size: int = 64,
    ) -> None:
        """
        初始化 DINOv2EmbeddingExtractor。

        Args:
            model_name: HuggingFace 模型名稱，預設 "facebook/dinov2-large"。
            device: 運算裝置，預設 "cuda"。若 CUDA 不可用會自動降為 "cpu"。
            batch_size: 批次大小，預設 64。
        """
        self.model_name = model_name
        self.batch_size = batch_size

        # 自動偵測裝置
        if device == "cuda":
            if not torch.cuda.is_available():
                logger.warning("CUDA 不可用，自動切換到 CPU")
                device = "cpu"
            else:
                # 檢查 GPU 架構是否被當前 PyTorch 版本支援
                try:
                    torch.zeros(1, device="cuda")
                except RuntimeError as e:
                    logger.warning(
                        "CUDA 裝置不相容（%s），自動切換到 CPU", e
                    )
                    device = "cpu"
        self.device = torch.device(device)

        logger.info("載入模型: %s (device=%s)", model_name, self.device)

        # 載入 processor 和 model
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.model.eval()
        self.model.to(self.device)

        # 取得 embedding 維度
        self.embedding_dim: int = self.model.config.hidden_size

        logger.info(
            "模型載入完成: embedding_dim=%d, batch_size=%d",
            self.embedding_dim,
            self.batch_size,
        )

    def _create_dataloader(
        self,
        dataset: Dataset,
        num_workers: int = 0,
    ) -> DataLoader:
        """
        建立 DataLoader。

        Args:
            dataset: 已預處理的 Dataset。
            num_workers: DataLoader worker 數量，Windows 預設 0。

        Returns:
            DataLoader 實例。
        """
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=(self.device.type == "cuda"),
        )

    @torch.no_grad()
    def _extract_from_dataloader(
        self,
        dataloader: DataLoader,
        total_samples: int,
    ) -> np.ndarray:
        """
        從 DataLoader 批次提取 embedding。

        Args:
            dataloader: 提供 pixel_values batch 的 DataLoader。
            total_samples: 總樣本數（用於 tqdm 進度條）。

        Returns:
            L2-normalized embedding 陣列，shape (N, embedding_dim)。
        """
        all_embeddings: List[np.ndarray] = []

        pbar = tqdm(
            dataloader,
            desc="提取 embedding",
            unit="batch",
            total=len(dataloader),
        )

        for batch_pixels in pbar:
            # batch_pixels shape: (B, C, H, W)
            batch_pixels = batch_pixels.to(self.device)
            outputs = self.model(pixel_values=batch_pixels)

            # 取 [CLS] token embedding（last_hidden_state[:, 0, :]）
            cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (B, D)
            all_embeddings.append(cls_embeddings.cpu().numpy())

            # 更新進度條
            processed = sum(e.shape[0] for e in all_embeddings)
            pbar.set_postfix({"processed": f"{processed}/{total_samples}"})

        # 合併所有 batch
        embeddings = np.concatenate(all_embeddings, axis=0)  # (N, D)

        # L2 normalize
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)  # 避免除以零
        embeddings = embeddings / norms

        logger.info(
            "Embedding 提取完成: shape=%s, L2-normalized",
            embeddings.shape,
        )
        return embeddings

    def extract(
        self,
        image_paths: List[str],
        num_workers: int = 0,
    ) -> np.ndarray:
        """
        從圖片路徑列表提取 embedding。

        Args:
            image_paths: 圖片絕對路徑列表。
            num_workers: DataLoader worker 數量，預設 0。

        Returns:
            L2-normalized embedding 陣列，shape (N, embedding_dim)。
        """
        logger.info("開始提取 %d 張圖片的 embedding...", len(image_paths))

        dataset = ImagePathDataset(image_paths, self.processor)
        dataloader = self._create_dataloader(dataset, num_workers)

        return self._extract_from_dataloader(dataloader, len(image_paths))

    def extract_from_dataset(
        self,
        dataset: Dataset,
        num_workers: int = 0,
    ) -> np.ndarray:
        """
        從 torchvision Dataset（ImageFolder / FlatImageDataset）提取 embedding。

        會自動用 HuggingFace processor 包裝 Dataset，取代原始 transform。

        Args:
            dataset: 帶有 .samples 和 .class_to_idx 的 Dataset。
            num_workers: DataLoader worker 數量，預設 0。

        Returns:
            L2-normalized embedding 陣列，shape (N, embedding_dim)。
        """
        logger.info("開始提取 Dataset (%d 張) 的 embedding...", len(dataset))

        wrapped = TransformDatasetWrapper(dataset, self.processor)
        dataloader = self._create_dataloader(wrapped, num_workers)

        return self._extract_from_dataloader(dataloader, len(dataset))
