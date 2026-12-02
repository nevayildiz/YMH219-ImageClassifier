"""
Geometrik şekil veri setini üretir (daire / kare / ucgen).

Her görüntü 128x128 PNG; şeklin rengi, boyutu, konumu ve dönüşü, arka plan tonu
rastgeledir, üstüne hafif gürültü eklenir. Sabit tohum (seed) ile her çalıştırmada
aynı veri seti oluşur.

Kullanım:  python3 tools/generate_dataset.py
Çıktı:     dataset/train/<etiket>/*.png   (eğitim)
           dataset/test/<etiket>/*.png    (eğitimde kullanılmayan deneme görüntüleri)
"""
import math
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

SIZE = 128
TRAIN_PER_CLASS = 80
TEST_PER_CLASS = 15
LABELS = ["daire", "kare", "ucgen"]
ROOT = Path(__file__).resolve().parent.parent / "dataset"


def rand_color(rng, dark):
    if dark:
        return tuple(rng.randint(20, 150) for _ in range(3))
    return tuple(rng.randint(190, 255) for _ in range(3))


def polygon(cx, cy, r, sides, angle):
    return [
        (cx + r * math.cos(angle + 2 * math.pi * i / sides),
         cy + r * math.sin(angle + 2 * math.pi * i / sides))
        for i in range(sides)
    ]


def make_image(label, rng):
    dark_bg = rng.random() < 0.3
    img = Image.new("RGB", (SIZE, SIZE), rand_color(rng, dark=dark_bg))
    draw = ImageDraw.Draw(img)
    fill = rand_color(rng, dark=not dark_bg)

    r = rng.uniform(SIZE * 0.22, SIZE * 0.40)
    margin = r + 4
    cx = rng.uniform(margin, SIZE - margin)
    cy = rng.uniform(margin, SIZE - margin)
    angle = rng.uniform(0, 2 * math.pi)

    if label == "daire":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill)
    elif label == "kare":
        draw.polygon(polygon(cx, cy, r * 1.05, 4, angle), fill=fill)
    else:
        draw.polygon(polygon(cx, cy, r * 1.1, 3, angle), fill=fill)

    # Hafif bulanıklık + gürültü: görüntüler "fazla temiz" olmasın.
    img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0, 1.2)))
    px = img.load()
    for _ in range(SIZE * SIZE // 12):
        x, y = rng.randrange(SIZE), rng.randrange(SIZE)
        n = rng.randint(-35, 35)
        p = px[x, y]
        px[x, y] = tuple(max(0, min(255, c + n)) for c in p)
    return img


def main():
    rng = random.Random(219)
    for split, count in (("train", TRAIN_PER_CLASS), ("test", TEST_PER_CLASS)):
        for label in LABELS:
            folder = ROOT / split / label
            folder.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                make_image(label, rng).save(folder / f"{label}_{i + 1:03d}.png", optimize=True)
    print(f"Veri seti oluşturuldu: {ROOT}")


if __name__ == "__main__":
    main()
