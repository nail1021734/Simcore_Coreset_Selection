"""
SimCore 完整 Pipeline 腳本。

按順序執行所有步驟：
1. 提取下游任務 embedding
2. 計算 K-means 中心
3. 提取 pretraining embedding
4. 執行 Coreset Selection
5. 匯出子集圖片

支援從指定步驟開始（--start-step），方便中斷後恢復。
"""

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path
from typing import List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils import setup_logging

logger = logging.getLogger(__name__)

# Pipeline 步驟定義：(步驟編號, 名稱, 腳本檔名, 額外參數函式)
PIPELINE_STEPS: List[Tuple[int, str, str]] = [
    (1, "提取下游任務 embedding", "step1_extract_downstream_embeddings.py"),
    (2, "計算 K-means 中心", "step2_compute_kmeans_centers.py"),
    (3, "提取 Pretraining embedding", "step3_extract_pretraining_embeddings.py"),
    (4, "執行 Coreset Selection", "step4_run_coreset_selection.py"),
    (5, "匯出子集圖片", "step5_export_subset.py"),
]


def run_step(
    step_num: int,
    step_name: str,
    script_name: str,
    config_path: str,
    extra_args: List[str] | None = None,
) -> bool:
    """
    執行單一 pipeline 步驟。

    Args:
        step_num: 步驟編號。
        step_name: 步驟名稱（用於日誌顯示）。
        script_name: 腳本檔名（位於 scripts/ 目錄下）。
        config_path: 設定檔路徑。
        extra_args: 額外的命令列參數。

    Returns:
        True 表示執行成功，False 表示失敗。
    """
    scripts_dir = Path(__file__).resolve().parent
    script_path = scripts_dir / script_name

    if not script_path.exists():
        logger.error("❌ 找不到腳本: %s", script_path)
        return False

    logger.info("=" * 60)
    logger.info(
        "📋 Step %d/%d: %s",
        step_num,
        len(PIPELINE_STEPS),
        step_name,
    )
    logger.info("  腳本: %s", script_name)
    logger.info("=" * 60)

    # 組裝命令
    cmd = [
        sys.executable,
        str(script_path),
        "--config",
        config_path,
    ]
    if extra_args:
        cmd.extend(extra_args)

    start_time = time.time()

    try:
        result = subprocess.run(
            cmd,
            check=True,
            cwd=str(Path(__file__).resolve().parent.parent),
        )
        elapsed = time.time() - start_time
        logger.info(
            "✅ Step %d 完成: %s (%.1f 秒)",
            step_num,
            step_name,
            elapsed,
        )
        return True

    except subprocess.CalledProcessError as e:
        elapsed = time.time() - start_time
        logger.error(
            "❌ Step %d 失敗: %s (%.1f 秒, exit code=%d)",
            step_num,
            step_name,
            elapsed,
            e.returncode,
        )
        return False

    except Exception as e:
        elapsed = time.time() - start_time
        logger.error(
            "❌ Step %d 異常: %s — %s (%.1f 秒)",
            step_num,
            step_name,
            e,
            elapsed,
        )
        return False


def main() -> None:
    """主程式：按順序執行所有 pipeline 步驟。"""
    parser = argparse.ArgumentParser(
        description="SimCore 完整 Pipeline — 一鍵執行所有步驟"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="設定檔路徑 (預設: config.yaml)",
    )
    parser.add_argument(
        "--start-step",
        type=int,
        default=1,
        choices=range(1, len(PIPELINE_STEPS) + 1),
        help="從第幾步開始執行 (預設: 1，支援 1-%d)" % len(PIPELINE_STEPS),
    )
    parser.add_argument(
        "--export-mode",
        type=str,
        choices=["copy", "symlink"],
        default="copy",
        help="Step 5 匯出方式: copy 或 symlink (預設: copy)",
    )
    args = parser.parse_args()

    setup_logging()

    config_path = str(Path(args.config).resolve())

    logger.info("🚀 SimCore Pipeline 開始")
    logger.info("  設定檔: %s", config_path)
    logger.info("  起始步驟: %d", args.start_step)
    logger.info("  匯出方式: %s", args.export_mode)
    logger.info("")

    pipeline_start = time.time()
    steps_run = 0
    steps_success = 0

    for step_num, step_name, script_name in PIPELINE_STEPS:
        # 跳過指定起始步驟之前的步驟
        if step_num < args.start_step:
            logger.info("⏭️  跳過 Step %d: %s", step_num, step_name)
            continue

        # Step 5 需要額外的 --mode 參數
        extra_args: List[str] | None = None
        if step_num == 5:
            extra_args = ["--mode", args.export_mode]

        steps_run += 1
        success = run_step(
            step_num=step_num,
            step_name=step_name,
            script_name=script_name,
            config_path=config_path,
            extra_args=extra_args,
        )

        if success:
            steps_success += 1
        else:
            logger.error(
                "💥 Pipeline 在 Step %d 中斷。"
                "修復後可用 --start-step %d 從此步驟恢復。",
                step_num,
                step_num,
            )
            break

    pipeline_elapsed = time.time() - pipeline_start

    logger.info("")
    logger.info("=" * 60)
    logger.info("SimCore Pipeline 執行摘要")
    logger.info("=" * 60)
    logger.info("  執行步驟: %d / %d", steps_run, len(PIPELINE_STEPS))
    logger.info("  成功步驟: %d / %d", steps_success, steps_run)
    logger.info("  總耗時:   %.1f 秒", pipeline_elapsed)
    logger.info("=" * 60)

    if steps_success == steps_run:
        logger.info("🎉 Pipeline 全部完成！")
    else:
        logger.warning("⚠️  Pipeline 未完全成功，請檢查上方錯誤訊息。")
        sys.exit(1)


if __name__ == "__main__":
    main()
