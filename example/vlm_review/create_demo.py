"""Generate a small, independent train/val/test set to exercise the review UI."""
import argparse
from pathlib import Path
import random

from PIL import Image, ImageDraw


def make(root):
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise ValueError("비어 있는 폴더를 선택하세요.")
    for split, count, seed in [("train", 4, 710), ("val", 2, 811), ("test", 2, 912)]:
        rng = random.Random(seed)
        for name in ("정상", "칩 크랙", "트레이 파손"):
            dest = root / split / name
            dest.mkdir(parents=True, exist_ok=True)
            for i in range(count):
                x, y = rng.randint(32, 46), rng.randint(32, 46)
                img = Image.new("RGB", (256, 256), (36, 39, rng.randint(42, 60)))
                draw = ImageDraw.Draw(img)
                draw.rounded_rectangle((x-13, y-13, x+183, y+183), radius=7,
                                       fill=(83, 88, 87), outline=(151, 149, 143), width=3)
                draw.rectangle((x, y, x+170, y+170), fill=(108, 111, rng.randint(108, 123)),
                               outline=(171, 169, 163), width=2)
                if name == "칩 크랙":
                    start = rng.randint(15, 85)
                    points = [(x+start+j*12, y+30+j*10+rng.randint(-8, 8)) for j in range(8)]
                    draw.line(points, fill=(34, 34, 35), width=rng.randint(2, 4))
                elif name == "트레이 파손":
                    left = x+rng.randint(5, 110)
                    draw.polygon([(left, y-15), (left+14, y-2), (left+23, y-7), (left+32, y-15)],
                                 fill=img.getpixel((0, 0)))
                img.save(dest / f"chip-{i+1}.png")
    print(root.resolve())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    make(p.parse_args().output)
