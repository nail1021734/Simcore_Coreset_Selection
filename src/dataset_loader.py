"""
ImageNet 格式資料集讀取器。

基於 torchvision.datasets.ImageFolder 實作，支援兩種目錄結構：
1. ImageNet 格式（分類）：root/class_name/image.jpg → 使用 ImageFolder
2. Flat 格式（無分類）：root/image.jpg → 使用自訂 FlatImageDataset

可同時讀取多個下游任務資料集並合併。
後續任務可直接取得 Dataset 物件搭配 DataLoader 使用。
"""

import logging
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from PIL import Image
from torch.utils.data import Dataset
from torchvision.datasets import ImageFolder

logger = logging.getLogger(__name__)


class FlatImageDataset(Dataset):
    """
    讀取 Flat 目錄結構的圖片資料集（所有圖片在同一個資料夾下）。

    與 ImageFolder 有相同的介面（samples, imgs, targets, classes, class_to_idx），
    方便後續統一處理。

    Attributes:
        root: 資料集根目錄路徑。
        samples: List[Tuple[str, int]]，每個 tuple 為 (image_path, class_index)。
        targets: List[int]，所有樣本的 class_index。
        classes: List[str]，類別名稱列表。
        class_to_idx: Dict[str, int]，類別名稱到 index 的映射。
        transform: 可選的圖片轉換函式。
    """

    IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(
        self,
        root: str,
        transform: Optional[object] = None,
    ) -> None:
        """
        初始化 FlatImageDataset。

        Args:
            root: 圖片所在的目錄路徑。
            transform: 可選的圖片轉換（與 torchvision transform 相容）。

        Raises:
            FileNotFoundError: 目錄不存在時拋出。
        """
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"目錄不存在: {self.root}")

        self.transform = transform
        self.classes = ["unknown"]
        self.class_to_idx = {"unknown": 0}

        # 掃描所有圖片
        self.samples: List[Tuple[str, int]] = []
        for f in sorted(self.root.iterdir()):
            if f.is_file() and f.suffix.lower() in self.IMG_EXTENSIONS:
                self.samples.append((str(f.resolve()), 0))

        self.imgs = self.samples  # 與 ImageFolder 相容
        self.targets = [s[1] for s in self.samples]

        logger.info(
            "FlatImageDataset: %s → %d 張圖片", self.root, len(self.samples)
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> Tuple:
        """
        取得第 index 個樣本。

        Args:
            index: 樣本索引。

        Returns:
            (image, target) tuple。image 為 PIL Image 或經 transform 後的結果。
        """
        path, target = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, target


class ImageNetDatasetLoader:
    """
    資料集載入器，基於 torchvision.datasets.ImageFolder。

    支援 ImageNet 格式（root/class_name/image.jpg）和
    Flat 格式（root/image.jpg）。
    回傳的 Dataset 物件可直接搭配 DataLoader 使用。

    Attributes:
        root_dir: 資料集根目錄的 Path 物件。
        dataset: ImageFolder 或 FlatImageDataset 實例。
    """

    def __init__(self, root_dir: str) -> None:
        """
        初始化 ImageNetDatasetLoader。

        自動偵測目錄結構：
        - 若根目錄下有子資料夾 → 使用 ImageFolder
        - 若根目錄下只有圖片檔 → 使用 FlatImageDataset

        Args:
            root_dir: 資料集的根目錄路徑。

        Raises:
            FileNotFoundError: 根目錄不存在時拋出。
        """
        self.root_dir = Path(root_dir)
        if not self.root_dir.exists():
            raise FileNotFoundError(f"資料集根目錄不存在: {self.root_dir}")
        if not self.root_dir.is_dir():
            raise NotADirectoryError(f"路徑不是目錄: {self.root_dir}")

        # 偵測目錄結構
        has_subdirs = any(d.is_dir() for d in self.root_dir.iterdir())

        if has_subdirs:
            self.dataset: ImageFolder | FlatImageDataset = ImageFolder(
                str(self.root_dir)
            )
            self._mode = "imagenet"
            logger.info(
                "ImageFolder 模式: %s → %d 類別, %d 張圖片",
                self.root_dir,
                len(self.dataset.classes),
                len(self.dataset),
            )
        else:
            self.dataset = FlatImageDataset(str(self.root_dir))
            self._mode = "flat"
            logger.info(
                "Flat 模式: %s → %d 張圖片",
                self.root_dir,
                len(self.dataset),
            )

    @property
    def classes(self) -> List[str]:
        """取得類別名稱列表。"""
        return self.dataset.classes

    def scan(self) -> List[Tuple[str, str]]:
        """
        掃描資料集，回傳所有圖片路徑和對應的類別名稱。

        Returns:
            List[Tuple[str, str]]，每個 tuple 為 (image_path, class_name)。
            image_path 為絕對路徑字串。
        """
        results: List[Tuple[str, str]] = []
        idx_to_class = {v: k for k, v in self.dataset.class_to_idx.items()}

        for img_path, class_idx in self.dataset.samples:
            class_name = idx_to_class[class_idx]
            abs_path = str(Path(img_path).resolve())
            results.append((abs_path, class_name))

        logger.info(
            "掃描完成: %s → %d 張圖片", self.root_dir, len(results)
        )
        return results

    def get_dataset(
        self, transform: Optional[object] = None
    ) -> ImageFolder | FlatImageDataset:
        """
        取得可搭配 DataLoader 使用的 Dataset 物件。

        若需要自訂 transform（例如 DINOv2 預處理），可透過此方法
        重新建立帶有 transform 的 Dataset。

        Args:
            transform: 可選的圖片轉換函式。若為 None 則回傳無 transform 的原始 Dataset。

        Returns:
            ImageFolder 或 FlatImageDataset 實例。
        """
        if transform is None:
            return self.dataset

        if self._mode == "imagenet":
            return ImageFolder(str(self.root_dir), transform=transform)
        else:
            return FlatImageDataset(str(self.root_dir), transform=transform)

    def get_class_distribution(self) -> Dict[str, int]:
        """
        取得資料集的類別分佈統計。

        Returns:
            Dict[str, int]，key 為類別名稱，value 為該類別的圖片數量。
        """
        idx_to_class = {v: k for k, v in self.dataset.class_to_idx.items()}
        return dict(
            Counter(idx_to_class[t] for t in self.dataset.targets)
        )

    @staticmethod
    def load_multiple_datasets(
        dataset_configs: List[Dict[str, str]],
    ) -> Dict[str, "ImageNetDatasetLoader"]:
        """
        批次載入多個資料集，回傳以資料集名稱為 key 的字典。

        Args:
            dataset_configs: 資料集設定列表，每個元素為字典，
                             必須包含 "name" 和 "path" 兩個欄位。
                             例如：[{"name": "cifar10", "path": "/data/cifar10"}]

        Returns:
            Dict[str, ImageNetDatasetLoader]，
            key 為資料集名稱，value 為對應的 Loader 實例。

        Raises:
            KeyError: 設定中缺少必要欄位時拋出。
        """
        all_loaders: Dict[str, ImageNetDatasetLoader] = {}

        logger.info("開始載入 %d 個資料集...", len(dataset_configs))

        for config in dataset_configs:
            name = config["name"]
            path = config["path"]
            logger.info("載入資料集: %s (%s)", name, path)

            loader = ImageNetDatasetLoader(path)
            all_loaders[name] = loader

            logger.info(
                "  資料集 '%s': %d 類別, %d 張圖片",
                name,
                len(loader.classes),
                len(loader.dataset),
            )

        total = sum(len(l.dataset) for l in all_loaders.values())
        logger.info(
            "全部載入完成，共 %d 個資料集，%d 張圖片",
            len(all_loaders),
            total,
        )

        return all_loaders

    @staticmethod
    def merge_scan_results(
        loaders: Dict[str, "ImageNetDatasetLoader"],
    ) -> List[Tuple[str, str]]:
        """
        將多個 Loader 的 scan 結果合併為單一列表。

        Args:
            loaders: load_multiple_datasets() 的回傳結果。

        Returns:
            合併後的 (image_path, class_name) 列表。
        """
        merged: List[Tuple[str, str]] = []
        for name, loader in loaders.items():
            data = loader.scan()
            merged.extend(data)
            logger.debug("合併資料集 '%s': %d 張", name, len(data))

        logger.info("合併完成，共 %d 張圖片", len(merged))
        return merged
