"""Generate synthetic receipt images with ground-truth labels for OCR evaluation.

The images are rendered with a monospace font and then degraded (rotation, noise,
blur, uneven lighting) to mimic phone photos. They are NOT a substitute for real
receipts: results on synthetic data are an upper bound. Put your own photos in
the same folder and add them to labels.json to evaluate on real data.

Usage:
    python -m eval.make_synthetic_receipts --out eval/receipts --count 60 --seed 7
"""
from __future__ import annotations

import argparse
import json
import random
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

MERCHANTS = [
    "CAFE ROMA", "GREEN MARKET", "FUEL STOP 24", "TECH HUB", "CITY PHARMACY",
    "BLUE BAKERY", "METRO DINER", "URBAN BOOKS", "SUNRISE GROCERY", "PIZZA PALACE",
]
ITEMS = [
    ("Latte", 4.50), ("Croissant", 3.25), ("Milk 1L", 1.80), ("Bread", 2.40),
    ("USB cable", 9.99), ("Notebook", 5.75), ("Sandwich", 6.20), ("Orange juice", 3.10),
    ("Aspirin", 7.45), ("Pasta", 2.15), ("Coffee beans", 12.90), ("Water 6pk", 4.30),
]
FONT_CANDIDATES = [
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "C:/Windows/Fonts/consola.ttf",
    "C:/Windows/Fonts/cour.ttf",
    "/Library/Fonts/Courier New.ttf",
]
CONDITIONS = ["clean", "rotated", "noisy", "low_light"]
DATE_FORMATS = ["%m/%d/%Y", "%Y-%m-%d", "%d %b %Y", "%B %d, %Y"]


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def _money(value: float) -> Decimal:
    return Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def _render(merchant: str, day: date, date_fmt: str, items: list[tuple[str, float]]) -> tuple[np.ndarray, Decimal]:
    subtotal = sum((_money(p) for _, p in items), Decimal("0"))
    tax = (subtotal * Decimal("0.08")).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    total = subtotal + tax

    width_chars = 30
    row = lambda label, amount: f"{label:<{width_chars - 8}}{amount:>8}"
    lines = [merchant.center(width_chars), "123 Main Street".center(width_chars),
             day.strftime(date_fmt).center(width_chars), "-" * width_chars]
    lines += [row(name, f"{_money(price)}") for name, price in items]
    lines += ["-" * width_chars, row("Subtotal", f"{subtotal}"), row("Tax 8%", f"{tax}"),
              row("TOTAL", f"{total}"), "", "Thank you!".center(width_chars)]

    font = _load_font(30)
    line_height, margin = 44, 50
    image = Image.new("L", (width_chars * 19 + 2 * margin, line_height * len(lines) + 2 * margin), 255)
    draw = ImageDraw.Draw(image)
    for i, text in enumerate(lines):
        draw.text((margin, margin + i * line_height), text, font=font, fill=20)
    return np.array(image), total


def _degrade(gray: np.ndarray, condition: str, rng: random.Random) -> np.ndarray:
    h, w = gray.shape
    out = gray.copy()
    if condition == "rotated":
        angle = rng.choice([-1, 1]) * rng.uniform(2.0, 6.0)
        matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        out = cv2.warpAffine(out, matrix, (w, h), flags=cv2.INTER_CUBIC, borderValue=255)
    elif condition == "noisy":
        noise = np.random.default_rng(rng.randrange(10**6)).normal(0, 18, out.shape)
        out = np.clip(cv2.GaussianBlur(out, (3, 3), 0).astype(float) + noise, 0, 255).astype(np.uint8)
    elif condition == "low_light":
        gradient = np.tile(np.linspace(1.0, rng.uniform(0.45, 0.65), w), (h, 1))  # shadow across the page
        out = np.clip(out.astype(float) * gradient * 0.85, 0, 255).astype(np.uint8)
    return out


def generate(out_dir: Path, count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels = []
    for i in range(count):
        merchant = rng.choice(MERCHANTS)
        day = date(2025, 1, 1) + timedelta(days=rng.randrange(0, 330))
        date_fmt = DATE_FORMATS[i % len(DATE_FORMATS)]
        if "%m/%d" in date_fmt and day.day <= 12:
            day = day.replace(day=rng.randint(13, 28))  # keep numeric dates unambiguous
        items = rng.sample(ITEMS, k=rng.randint(2, 5))
        gray, total = _render(merchant, day, date_fmt, items)
        condition = CONDITIONS[i % len(CONDITIONS)]
        cv2.imwrite(str(images_dir / f"receipt_{i:03d}.png"), _degrade(gray, condition, rng))
        labels.append({"file": f"images/receipt_{i:03d}.png", "merchant": merchant,
                       "date": day.isoformat(), "total": str(total), "condition": condition})
    (out_dir / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
    return labels


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="eval/receipts")
    ap.add_argument("--count", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    labels = generate(Path(args.out), args.count, args.seed)
    print(f"Wrote {len(labels)} receipts to {args.out}")
