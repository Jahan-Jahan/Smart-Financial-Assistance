"""Generate a synthetic labeled transaction-description dataset.

Merchant names come in three flavours so the evaluation is not trivial:
  * descriptive names ("Blue Door Cafe") - a model can learn from the words,
  * pure brand names ("Zorvex")          - impossible unless the brand is known,
  * well-known brands ("Netflix")        - covered by the keyword rules.
Every merchant belongs to exactly one category and appears in several noisy
description variants. `merchant` is written to the CSV so the evaluation can
hold out whole merchants (unseen-merchant generalisation).

This is synthetic data: real bank descriptions are messier. Replace
eval/data/transactions.csv with your own labeled export for real numbers.

Usage:  python -m eval.make_synthetic_transactions --out eval/data/transactions.csv
"""
from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path

PREFIXES = ["Blue", "Sunrise", "Oak", "Delta", "Metro", "Golden", "Nova", "Maple", "Silver",
            "Harbor", "Pine", "Cedar", "Atlas", "Summit", "Willow", "Crimson", "Lakeside"]
CATEGORY_WORDS = {
    "Food": ["Cafe", "Bakery", "Diner", "Grill", "Kitchen", "Market", "Pizza", "Bistro", "Deli"],
    "Tech": ["Software", "Cloud", "Electronics", "Digital", "Systems", "Apps"],
    "Utilities": ["Power", "Water Co", "Electric", "Telecom", "Broadband"],
    "Transport": ["Taxi", "Fuel", "Parking", "Transit", "Rail", "Airlines"],
    "Entertainment": ["Cinema", "Games", "Theater", "Streaming", "Music", "Club"],
    "Health": ["Pharmacy", "Clinic", "Dental", "Fitness", "Hospital", "Wellness"],
    "Housing": ["Property", "Rental", "Mortgage", "Furniture", "Realty"],
    "Savings": ["Investments", "Brokerage", "Savings", "Capital"],
}
KNOWN_BRANDS = {
    "Food": ["Starbucks", "McDonalds", "DoorDash"],
    "Tech": ["GitHub", "Adobe", "Steam"],
    "Utilities": [],
    "Transport": ["Uber", "Lyft"],
    "Entertainment": ["Netflix", "Spotify", "Hulu"],
    "Health": [],
    "Housing": [],
    "Savings": [],
}
SYLLABLES = ["zor", "vex", "kal", "mia", "quen", "ta", "lor", "bix", "nu", "dra", "fel", "mon", "pry", "sol", "tar", "wen", "yar", "cal"]
CITIES = ["SEATTLE", "AUSTIN", "DENVER", "BOSTON", "MIAMI", "PORTLAND"]
TEMPLATES = [
    "{m}", "{m} #{n}", "POS PURCHASE {m} {city}", "{m} {city} {n}", "SQ *{m}",
    "{m} payment", "{m} online order {n}", "CARD {n} {m}", "{m} {city} CA",
]


def _brand(rng: random.Random) -> str:
    return "".join(rng.choice(SYLLABLES) for _ in range(rng.randint(2, 3))).capitalize()


def _merchants(category: str, rng: random.Random, n: int) -> list[str]:
    names: set[str] = set(KNOWN_BRANDS[category])
    while len(names) < n:
        roll = rng.random()
        if roll < 0.65:
            names.add(f"{rng.choice(PREFIXES)} {rng.choice(CATEGORY_WORDS[category])}")
        else:
            names.add(_brand(rng))
    return sorted(names)


def _noisy(text: str, rng: random.Random) -> str:
    style = rng.random()
    text = text.upper() if style < 0.4 else text.lower() if style < 0.6 else text
    if rng.random() < 0.08 and len(text) > 5:  # occasional dropped character (typo)
        i = rng.randrange(1, len(text) - 1)
        text = text[:i] + text[i + 1:]
    return text


def generate(path: Path, merchants_per_category: int, variants: int, seed: int) -> int:
    rng = random.Random(seed)
    rows = []
    for category in CATEGORY_WORDS:
        for merchant in _merchants(category, rng, merchants_per_category):
            for template in rng.sample(TEMPLATES, k=variants):
                description = template.format(m=merchant, n=rng.randint(100, 9999), city=rng.choice(CITIES))
                rows.append({"description": _noisy(description, rng), "category": category, "merchant": merchant})
    rng.shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["description", "category", "merchant"])
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="eval/data/transactions.csv")
    ap.add_argument("--merchants", type=int, default=30, help="merchants per category")
    ap.add_argument("--variants", type=int, default=6, help="description variants per merchant")
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    print(f"Wrote {generate(Path(args.out), args.merchants, args.variants, args.seed)} rows to {args.out}")
