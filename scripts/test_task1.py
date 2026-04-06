"""任務 1 驗證腳本：測試 dataset_loader 和 utils 的所有功能。"""

import sys
import shutil

sys.path.insert(0, ".")

from src.utils import load_config, setup_logging, ensure_dir, resolve_path
from src.dataset_loader import ImageNetDatasetLoader


def main() -> None:
    # 1. 設定日誌
    setup_logging()
    print()

    # 2. 測試 load_config
    config = load_config("config.yaml")
    print("\n=== 設定檔內容 ===")
    for key, val in config.items():
        print(f"  {key}: {val}")

    # 3. 測試 resolve_path
    p = resolve_path(config["pretraining_dataset"]["path"])
    print(f"\n=== resolve_path 測試 ===")
    print(f"  相對路徑 -> 絕對路徑: {p}")
    print(f"  路徑存在: {p.exists()}")

    # 4. 測試 ensure_dir
    test_out = ensure_dir("outputs/test_dir")
    print(f"\n=== ensure_dir 測試 ===")
    print(f"  建立目錄: {test_out} (存在: {test_out.exists()})")

    # 5. 測試 ImageNet 格式讀取 (downstream_task_1) — 使用 ImageFolder
    print("\n=== 下游任務資料集讀取（ImageFolder 模式）===")
    loader1 = ImageNetDatasetLoader("test_data/downstream/downstream_task_1")
    print(f"  類別: {loader1.classes}")
    data1 = loader1.scan()
    print(f"  共 {len(data1)} 張圖片")
    print(f"  前 3 筆:")
    for path, cls in data1[:3]:
        print(f"    {cls}: {path}")
    print(f"  類別分佈: {loader1.get_class_distribution()}")

    # 5b. 測試 get_dataset（可搭配 DataLoader）
    ds1 = loader1.get_dataset()
    img, label = ds1[0]
    print(f"  Dataset[0]: label={label}, image_size={img.size}")

    # 6. 測試 Flat 格式讀取 (pretraining) — 使用 FlatImageDataset
    print("\n=== Pretraining 資料集讀取（Flat 模式）===")
    loader2 = ImageNetDatasetLoader("test_data/pretraining")
    data2 = loader2.scan()
    print(f"  共 {len(data2)} 張圖片")
    print(f"  前 3 筆:")
    for path, cls in data2[:3]:
        print(f"    {cls}: {path}")

    # 6b. 測試 get_dataset
    ds2 = loader2.get_dataset()
    img2, label2 = ds2[0]
    print(f"  Dataset[0]: label={label2}, image_size={img2.size}")

    # 7. 測試 load_multiple_datasets（回傳 Loader 物件）
    print("\n=== 批次載入多個下游任務資料集 ===")
    loaders = ImageNetDatasetLoader.load_multiple_datasets(
        config["downstream_datasets"]
    )
    for name, ldr in loaders.items():
        print(f"  {name}: {len(ldr.dataset)} 張, 類別={ldr.classes}")

    # 8. 測試 merge_scan_results
    merged = ImageNetDatasetLoader.merge_scan_results(loaders)
    print(f"  合併後總計: {len(merged)} 張圖片")

    # 清理
    shutil.rmtree("outputs/test_dir", ignore_errors=True)

    print("\n" + "=" * 50)
    print("✅ 任務 1 所有功能測試通過！")
    print("=" * 50)


if __name__ == "__main__":
    main()
