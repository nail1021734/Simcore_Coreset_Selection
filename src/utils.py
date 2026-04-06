"""
SimCore 共用工具函式。

提供設定檔讀取、目錄管理、日誌設定等基礎功能。
"""

import logging
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str) -> Dict[str, Any]:
    """
    讀取 YAML 設定檔並回傳字典。

    Args:
        config_path: YAML 設定檔的路徑。

    Returns:
        設定檔內容的字典。

    Raises:
        FileNotFoundError: 設定檔不存在時拋出。
        yaml.YAMLError: YAML 格式錯誤時拋出。
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"設定檔不存在: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    logging.info("已載入設定檔: %s", config_path)
    return config


def ensure_dir(path: str) -> Path:
    """
    確保目錄存在，若不存在則自動建立。

    Args:
        path: 目錄路徑。

    Returns:
        建立後的 Path 物件。
    """
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def setup_logging(level: int = logging.INFO) -> None:
    """
    設定全域日誌格式。

    格式：[時間] [等級] [模組名稱] 訊息

    Args:
        level: 日誌等級，預設為 logging.INFO。
    """
    logging.basicConfig(
        level=level,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    logging.info("日誌系統已初始化 (level=%s)", logging.getLevelName(level))


def resolve_path(path: str, base_dir: str | None = None) -> Path:
    """
    解析路徑，支援相對路徑和絕對路徑。

    若 path 為相對路徑，則以 base_dir 為基底解析；
    若 base_dir 未指定，則以當前工作目錄為基底。

    Args:
        path: 要解析的路徑。
        base_dir: 基底目錄，預設為 None（使用當前工作目錄）。

    Returns:
        解析後的絕對路徑 Path 物件。
    """
    p = Path(path)
    if p.is_absolute():
        return p
    if base_dir is not None:
        return Path(base_dir) / p
    return Path.cwd() / p
