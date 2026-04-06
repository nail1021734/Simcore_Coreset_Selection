"""
產生測試用的合成圖片資料集。

包含：
1. 下游任務資料集（ImageNet 格式：root/class_name/image.jpg）
   - downstream_task_1 (例如：模擬 CIFAR-like 任務，3 個類別)
   - downstream_task_2 (例如：模擬 Flowers-like 任務，3 個類別)
2. Pretraining 資料集（所有圖片放在同一個資料夾下）

每張圖片都是 224x224 的小型合成圖片，使用不同顏色和簡單幾何圖形區分。
"""

import os
import random
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ============================================================
# 設定
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent / "test_data"

DOWNSTREAM_CONFIGS = [
    {
        "name": "downstream_task_1",
        "classes": {
            "cat": {"color": (255, 180, 100), "shape": "ellipse", "count": 5},
            "dog": {"color": (100, 200, 255), "shape": "rectangle", "count": 5},
            "bird": {"color": (180, 255, 100), "shape": "triangle", "count": 5},
        },
    },
    {
        "name": "downstream_task_2",
        "classes": {
            "rose": {"color": (255, 80, 80), "shape": "ellipse", "count": 5},
            "sunflower": {"color": (255, 220, 50), "shape": "rectangle", "count": 5},
            "tulip": {"color": (200, 100, 255), "shape": "triangle", "count": 5},
        },
    },
]

PRETRAINING_CONFIG = {
    "name": "pretraining",
    "count": 50,  # 50 張混合圖片
}

IMG_SIZE = (224, 224)

# ============================================================
# 圖片產生函式
# ============================================================

def draw_shape(draw: ImageDraw.ImageDraw, shape: str, bbox: tuple, fill: tuple) -> None:
    """在圖片上繪製指定形狀。"""
    if shape == "ellipse":
        draw.ellipse(bbox, fill=fill, outline=(0, 0, 0), width=2)
    elif shape == "rectangle":
        draw.rectangle(bbox, fill=fill, outline=(0, 0, 0), width=2)
    elif shape == "triangle":
        x0, y0, x1, y1 = bbox
        cx = (x0 + x1) / 2
        points = [(cx, y0), (x0, y1), (x1, y1)]
        draw.polygon(points, fill=fill, outline=(0, 0, 0), width=2)


def generate_image(
    bg_color: tuple,
    shape: str,
    shape_color: tuple,
    seed: int,
) -> Image.Image:
    """
    產生一張 224x224 的合成圖片。
    
    Args:
        bg_color: 背景顏色 (R, G, B)
        shape: 形狀類型 ("ellipse", "rectangle", "triangle")
        shape_color: 形狀顏色 (R, G, B)
        seed: 隨機種子（控制形狀位置和大小的變化）
    
    Returns:
        PIL Image 物件
    """
    rng = random.Random(seed)

    # 背景加上輕微的顏色變化
    bg = tuple(max(0, min(255, c + rng.randint(-30, 30))) for c in bg_color)
    img = Image.new("RGB", IMG_SIZE, bg)
    draw = ImageDraw.Draw(img)

    # 繪製 1~3 個隨機形狀
    n_shapes = rng.randint(1, 3)
    for _ in range(n_shapes):
        size = rng.randint(40, 100)
        x0 = rng.randint(10, IMG_SIZE[0] - size - 10)
        y0 = rng.randint(10, IMG_SIZE[1] - size - 10)
        bbox = (x0, y0, x0 + size, y0 + size)
        sc = tuple(max(0, min(255, c + rng.randint(-40, 40))) for c in shape_color)
        draw_shape(draw, shape, bbox, sc)

    # 加入一些噪點讓圖片更有變化
    for _ in range(200):
        px = rng.randint(0, IMG_SIZE[0] - 1)
        py = rng.randint(0, IMG_SIZE[1] - 1)
        noise_color = tuple(rng.randint(0, 255) for _ in range(3))
        draw.point((px, py), fill=noise_color)

    return img


# ============================================================
# 資料集產生
# ============================================================

def generate_downstream_datasets() -> None:
    """產生下游任務資料集（ImageNet 格式）。"""
    for ds_config in DOWNSTREAM_CONFIGS:
        ds_name = ds_config["name"]
        print(f"\n📂 產生下游任務資料集: {ds_name}")

        for class_name, class_cfg in ds_config["classes"].items():
            class_dir = BASE_DIR / "downstream" / ds_name / class_name
            class_dir.mkdir(parents=True, exist_ok=True)

            color = class_cfg["color"]
            shape = class_cfg["shape"]
            count = class_cfg["count"]

            for i in range(count):
                seed = hash(f"{ds_name}_{class_name}_{i}") % (2**31)
                img = generate_image(
                    bg_color=color,
                    shape=shape,
                    shape_color=tuple(255 - c for c in color),  # 互補色形狀
                    seed=seed,
                )
                img_path = class_dir / f"{class_name}_{i:04d}.jpg"
                img.save(img_path, "JPEG", quality=95)

            print(f"  ✅ {class_name}: {count} 張圖片 -> {class_dir}")


def generate_pretraining_dataset() -> None:
    """產生 pretraining 資料集（所有圖片在同一個資料夾）。"""
    print(f"\n📂 產生 pretraining 資料集")
    
    pretrain_dir = BASE_DIR / "pretraining"
    pretrain_dir.mkdir(parents=True, exist_ok=True)

    # 使用多種顏色和形狀的混合
    shapes = ["ellipse", "rectangle", "triangle"]
    base_colors = [
        (255, 100, 100),  # 紅
        (100, 255, 100),  # 綠
        (100, 100, 255),  # 藍
        (255, 255, 100),  # 黃
        (255, 100, 255),  # 紫
        (100, 255, 255),  # 青
        (200, 200, 200),  # 灰
        (255, 180, 120),  # 橙
    ]

    count = PRETRAINING_CONFIG["count"]
    rng = random.Random(42)

    for i in range(count):
        bg_color = rng.choice(base_colors)
        shape = rng.choice(shapes)
        shape_color = rng.choice(base_colors)
        seed = hash(f"pretrain_{i}") % (2**31)

        img = generate_image(
            bg_color=bg_color,
            shape=shape,
            shape_color=shape_color,
            seed=seed,
        )
        img_path = pretrain_dir / f"pretrain_{i:05d}.jpg"
        img.save(img_path, "JPEG", quality=95)

    print(f"  ✅ pretraining: {count} 張圖片 -> {pretrain_dir}")


# ============================================================
# 主程式
# ============================================================

def main() -> None:
    print("=" * 60)
    print("🖼️  SimCore 測試資料集產生器")
    print("=" * 60)
    print(f"輸出目錄: {BASE_DIR}")

    generate_downstream_datasets()
    generate_pretraining_dataset()

    # 列出結果摘要
    print("\n" + "=" * 60)
    print("📊 資料集摘要")
    print("=" * 60)

    total = 0
    for ds_config in DOWNSTREAM_CONFIGS:
        ds_name = ds_config["name"]
        ds_dir = BASE_DIR / "downstream" / ds_name
        n_images = sum(1 for _ in ds_dir.rglob("*.jpg"))
        n_classes = sum(1 for d in ds_dir.iterdir() if d.is_dir())
        print(f"  📁 {ds_name}: {n_classes} 類別, {n_images} 張圖片")
        total += n_images

    pretrain_dir = BASE_DIR / "pretraining"
    n_pretrain = sum(1 for _ in pretrain_dir.glob("*.jpg"))
    print(f"  📁 pretraining: {n_pretrain} 張圖片")
    total += n_pretrain

    print(f"\n  🔢 總計: {total} 張圖片")
    print(f"\n目錄結構:")
    print(f"  {BASE_DIR}/")
    print(f"  ├── downstream/")
    for ds_config in DOWNSTREAM_CONFIGS:
        ds_name = ds_config["name"]
        classes = list(ds_config["classes"].keys())
        print(f"  │   ├── {ds_name}/")
        for j, cls in enumerate(classes):
            prefix = "│" if j < len(classes) - 1 else " "
            print(f"  │   │   {'├' if j < len(classes) - 1 else '└'}── {cls}/  (5 張)")
    print(f"  └── pretraining/  ({n_pretrain} 張)")

    print("\n✅ 測試資料集產生完成！")


if __name__ == "__main__":
    main()
