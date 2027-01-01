"""Generate a small synthetic plant-leaf dataset for the live demo app."""

from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = ROOT / "dataset"
CLASSES = ["Healthy", "Leaf_Rust", "Powdery_Mildew"]
IMG_SIZE = (224, 224)


def draw_leaf(draw, width, height, base_color, vein_color):
    leaf = [
        (width * 0.28, height * 0.12),
        (width * 0.72, height * 0.12),
        (width * 0.87, height * 0.45),
        (width * 0.76, height * 0.90),
        (width * 0.32, height * 0.90),
        (width * 0.12, height * 0.45),
    ]
    draw.polygon(leaf, fill=base_color)
    draw.line((width * 0.5, height * 0.18, width * 0.5, height * 0.82), fill=vein_color, width=3)
    for offset in (-18, -9, 9, 18):
        draw.line(
            (width * 0.5 + offset, height * 0.24, width * 0.5 + offset * 0.75, height * 0.78),
            fill=vein_color,
            width=2,
        )


def add_healthy_features(draw, width, height):
    for _ in range(35):
        x = random.randint(0, width)
        y = random.randint(0, height)
        radius = random.randint(2, 6)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=(255, 255, 255, 80))


def add_rust_features(draw, width, height):
    for _ in range(80):
        cx = random.randint(int(width * 0.18), int(width * 0.82))
        cy = random.randint(int(height * 0.18), int(height * 0.82))
        rx = random.randint(7, 16)
        ry = random.randint(7, 16)
        draw.ellipse((cx - rx, cy - ry, cx + rx, cy + ry), fill=(220, 108, 32))


def add_powdery_features(draw, width, height):
    for _ in range(120):
        x = random.randint(int(width * 0.18), int(width * 0.82))
        y = random.randint(int(height * 0.18), int(height * 0.82))
        size = random.randint(4, 10)
        draw.ellipse((x - size, y - size, x + size, y + size), fill=(245, 245, 245, 180))


def generate_sample(class_name: str, idx: int):
    width, height = IMG_SIZE
    img = Image.new("RGB", IMG_SIZE, color=(220, 240, 220))
    draw = ImageDraw.Draw(img)

    if class_name == "Healthy":
        base_color = (70, 180, 75)
        vein_color = (30, 120, 50)
        draw_leaf(draw, width, height, base_color, vein_color)
        add_healthy_features(draw, width, height)
    elif class_name == "Leaf_Rust":
        base_color = (92, 176, 84)
        vein_color = (40, 120, 55)
        draw_leaf(draw, width, height, base_color, vein_color)
        add_rust_features(draw, width, height)
    elif class_name == "Powdery_Mildew":
        base_color = (88, 168, 82)
        vein_color = (35, 115, 52)
        draw_leaf(draw, width, height, base_color, vein_color)
        add_powdery_features(draw, width, height)
    else:
        raise ValueError(f"Unsupported class: {class_name}")

    img = img.filter(ImageFilter.GaussianBlur(0.2))
    return img


def main():
    for split in ["train", "validation", "test"]:
        for class_name in CLASSES:
            dir_path = DATASET_ROOT / split / class_name
            dir_path.mkdir(parents=True, exist_ok=True)

    counts = {"train": 80, "validation": 25, "test": 20}
    for class_name in CLASSES:
        for split, count in counts.items():
            for i in range(count):
                img = generate_sample(class_name, i)
                save_path = DATASET_ROOT / split / class_name / f"{class_name.lower()}_{i}.png"
                img.save(save_path)

    print("Generated synthetic plant disease dataset under:", DATASET_ROOT)
    print("Classes:", CLASSES)


if __name__ == "__main__":
    random.seed(42)
    main()
