"""
Step 5：匯出 Coreset 子集圖片。

流程：
1. 讀取 outputs/subset/selected_paths.txt
2. 根據原始目錄結構推斷 class_name
3. 將圖片複製（或建立 symlink）到 outputs/subset/images/class_name/ 目錄
4. 產生 subset_summary.csv 和統計資訊
"""

import argparse
import csv
import logging
import os
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import ensure_dir, load_config, setup_logging

logger = logging.getLogger(__name__)


def load_selected_paths(txt_path: str) -> List[str]:
    """
    讀取 selected_paths.txt，回傳路徑列表。

    Args:
        txt_path: selected_paths.txt 的路徑。

    Returns:
        圖片絕對路徑列表（已過濾空行）。

    Raises:
        FileNotFoundError: 檔案不存在時拋出。
    """
    txt_path = Path(txt_path)
    if not txt_path.exists():
        raise FileNotFoundError(f"找不到選取路徑檔: {txt_path}")

    paths: List[str] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                paths.append(line)

    logger.info("載入 %d 條選取路徑: %s", len(paths), txt_path)
    return paths


def infer_class_name(image_path: str, pretraining_root: str) -> str | None:
    """
    從圖片路徑推斷 class_name。

    對於 ImageNet 格式（root/class_name/image.jpg），取父目錄名稱。
    對於 flat 格式（root/image.jpg），回傳 None 表示無類別。

    Args:
        image_path: 圖片的絕對路徑。
        pretraining_root: pretraining 資料集根目錄的絕對路徑。

    Returns:
        class_name 字串，若為 flat 格式則回傳 None。
    """
    img = Path(image_path).resolve()
    root = Path(pretraining_root).resolve()

    # 圖片的父目錄
    parent = img.parent

    # 如果父目錄就是 pretraining root → flat 模式，無類別
    if parent == root:
        return None

    # ImageNet 格式：parent 是 class_name 資料夾
    return parent.name


def export_images(
    selected_paths: List[str],
    output_images_dir: Path,
    pretraining_root: str,
    mode: str = "copy",
) -> List[Tuple[str, str | None]]:
    """
    將選中的圖片匯出到目標目錄。

    有類別的圖片（ImageNet 格式）會放到 class_name/ 子目錄；
    無類別的圖片（flat 格式）直接放在 images/ 根目錄。

    Args:
        selected_paths: 選中的圖片絕對路徑列表。
        output_images_dir: 匯出目標目錄（例如 outputs/subset/images/）。
        pretraining_root: pretraining 資料集根目錄路徑。
        mode: 匯出方式，"copy" 或 "symlink"。

    Returns:
        (image_path, class_name) 的列表。class_name 為 None 表示無類別。

    Raises:
        ValueError: mode 不是 "copy" 或 "symlink" 時拋出。
    """
    if mode not in ("copy", "symlink"):
        raise ValueError(f"mode 必須是 'copy' 或 'symlink'，收到: {mode}")

    results: List[Tuple[str, str | None]] = []
    copied_count = 0
    skipped_count = 0

    for src_path in selected_paths:
        src = Path(src_path)
        if not src.exists():
            logger.warning("⚠️  來源檔案不存在，跳過: %s", src_path)
            skipped_count += 1
            continue

        class_name = infer_class_name(src_path, pretraining_root)

        # 有類別 → 放到 class_name/ 子目錄；無類別 → 直接放 images/
        if class_name is not None:
            dst_dir = output_images_dir / class_name
            dst_dir.mkdir(parents=True, exist_ok=True)
        else:
            dst_dir = output_images_dir

        dst = dst_dir / src.name

        # 如果目標已存在，跳過
        if dst.exists():
            results.append((str(dst), class_name))
            skipped_count += 1
            continue

        if mode == "copy":
            shutil.copy2(str(src), str(dst))
        else:  # symlink
            try:
                dst.symlink_to(src.resolve())
            except OSError as e:
                # Windows 上建立 symlink 可能需要管理員權限
                logger.warning(
                    "⚠️  建立 symlink 失敗 (%s)，改用 copy: %s",
                    e,
                    src.name,
                )
                shutil.copy2(str(src), str(dst))

        results.append((str(dst), class_name))
        copied_count += 1

    logger.info(
        "匯出完成: %d 張複製/連結, %d 張跳過 (mode=%s)",
        copied_count,
        skipped_count,
        mode,
    )
    return results


def save_summary_csv(
    results: List[Tuple[str, str | None]],
    csv_path: Path,
) -> None:
    """
    儲存子集摘要 CSV。

    CSV 欄位：image_path（必備）、class_name（僅有類別時才寫入）。

    Args:
        results: (image_path, class_name) 的列表。class_name 可為 None。
        csv_path: 輸出 CSV 路徑。
    """
    has_classes = any(cls is not None for _, cls in results)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if has_classes:
            writer.writerow(["image_path", "class_name"])
            for img_path, cls_name in results:
                writer.writerow([img_path, cls_name or ""])
        else:
            writer.writerow(["image_path"])
            for img_path, _ in results:
                writer.writerow([img_path])

    logger.info("✅ 摘要 CSV 已儲存: %s (%d 筆)", csv_path, len(results))


def print_statistics(
    results: List[Tuple[str, str | None]],
    total_pretraining: int,
) -> None:
    """
    列印子集統計資訊。

    若資料有類別，顯示每個 class 的選中數量和佔比；
    若為無類別的 pretraining 資料，僅顯示總量統計。

    Args:
        results: (image_path, class_name) 的列表。class_name 可為 None。
        total_pretraining: pretraining 資料集總數量。
    """
    total_selected = len(results)
    has_classes = any(cls is not None for _, cls in results)

    logger.info("=" * 60)
    logger.info("子集匯出統計")
    logger.info("=" * 60)
    logger.info("  Pretraining 總數: %d", total_pretraining)
    logger.info("  選出數量:         %d", total_selected)
    logger.info(
        "  選出佔比:         %.2f%%",
        total_selected / total_pretraining * 100 if total_pretraining > 0 else 0,
    )

    if has_classes:
        class_counts = Counter(cls for _, cls in results if cls is not None)
        logger.info("  類別數量:         %d", len(class_counts))
        logger.info("-" * 60)
        logger.info("  %-30s %s", "Class Name", "Count")
        logger.info("-" * 60)

        for cls_name, count in sorted(
            class_counts.items(), key=lambda x: x[1], reverse=True
        ):
            pct = count / total_selected * 100 if total_selected > 0 else 0
            logger.info("  %-30s %d (%.1f%%)", cls_name, count, pct)

    logger.info("=" * 60)


def main() -> None:
    """主程式：讀取選取路徑、匯出圖片、產生摘要。"""
    parser = argparse.ArgumentParser(
        description="Step 5: 匯出 Coreset 子集圖片"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="設定檔路徑 (預設: config.yaml)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["copy", "symlink"],
        default="copy",
        help="匯出方式: copy（複製）或 symlink（符號連結）(預設: copy)",
    )
    args = parser.parse_args()

    setup_logging()
    config = load_config(args.config)

    output_root = Path(config["output_dir"])
    subset_dir = output_root / "subset"

    # --- 1. 載入選取路徑 ---
    txt_path = subset_dir / "selected_paths.txt"
    selected_paths = load_selected_paths(str(txt_path))

    if not selected_paths:
        logger.warning("沒有選取的路徑，結束。")
        return

    # --- 2. 解析 pretraining root ---
    pretraining_root = str(
        Path(config["pretraining_dataset"]["path"]).resolve()
    )
    logger.info("📂 Pretraining root: %s", pretraining_root)

    # --- 3. 匯出圖片 ---
    output_images_dir = ensure_dir(subset_dir / "images")
    logger.info("📂 匯出目錄: %s (mode=%s)", output_images_dir, args.mode)

    start_time = time.time()
    results = export_images(
        selected_paths=selected_paths,
        output_images_dir=output_images_dir,
        pretraining_root=pretraining_root,
        mode=args.mode,
    )
    elapsed = time.time() - start_time

    # --- 4. 儲存摘要 CSV ---
    csv_path = subset_dir / "subset_summary.csv"
    save_summary_csv(results, csv_path)

    # --- 5. 統計資訊 ---
    # 嘗試從 selection_stats.json 取得 pretraining 總數
    stats_path = subset_dir / "selection_stats.json"
    total_pretraining = len(selected_paths)  # fallback
    if stats_path.exists():
        import json

        with open(stats_path, "r", encoding="utf-8") as f:
            stats = json.load(f)
        total_pretraining = stats.get("total_pretraining", total_pretraining)

    print_statistics(results, total_pretraining)

    logger.info("匯出耗時: %.2f 秒", elapsed)
    logger.info("🎉 Step 5 完成！")


if __name__ == "__main__":
    main()
