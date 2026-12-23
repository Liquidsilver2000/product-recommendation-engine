"""Generate fictional products and timestamped customer-product events."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["Audio", "Home", "Outdoors", "Fitness", "Learning", "Games"]
PRODUCT_NAMES = {
    "Audio": [
        "Pulse Earbuds",
        "Tempo Speaker",
        "Echo Studio",
        "Wave Headphones",
        "Sound Dock",
        "Beat Mini",
        "Air Audio",
        "Bass Pro",
        "Tune Buds",
        "Sonic Max",
    ],
    "Home": [
        "Nest Lamp",
        "Cozy Throw",
        "Brew Kettle",
        "Aura Diffuser",
        "Chef Scale",
        "Cloud Pillow",
        "Luma Clock",
        "Pure Humidifier",
        "Hearth Mug",
        "Domo Sensor",
    ],
    "Outdoors": [
        "Trail Pack",
        "Summit Tent",
        "Ridge Bottle",
        "Trek Poles",
        "Camp Stove",
        "Alpine Mat",
        "Vista Chair",
        "Canyon Light",
        "Rover Blanket",
        "Field Binoculars",
    ],
    "Fitness": [
        "Core Band",
        "Flex Roller",
        "Pace Watch",
        "Power Dumbbells",
        "Stride Mat",
        "Vitality Scale",
        "Form Straps",
        "Endure Bottle",
        "Motion Rope",
        "Recovery Ball",
    ],
    "Learning": [
        "Mind Maps",
        "Code Notebook",
        "Logic Puzzles",
        "Science Kit",
        "Language Cards",
        "Math Games",
        "History Atlas",
        "Art Course",
        "Data Handbook",
        "Story Cubes",
    ],
    "Games": [
        "Orbit Chess",
        "Pixel Quest",
        "Galaxy Deck",
        "Maze Runner",
        "Robot Rally",
        "Mystery Manor",
        "Space Settlers",
        "Puzzle Realm",
        "Dragon Dice",
        "Neon Racers",
    ],
}


def generate_products(seed: int = 42) -> pd.DataFrame:
    """Create 60 stable fictional products across six categories."""
    rng = np.random.default_rng(seed + 9_901)
    rows = []
    product_number = 1
    for category in CATEGORIES:
        for name in PRODUCT_NAMES[category]:
            rows.append(
                {
                    "product_id": f"P{product_number:03d}",
                    "product_name": name,
                    "category": category,
                    "price_usd": round(float(rng.uniform(15, 250)), 2),
                    "base_popularity": round(float(rng.uniform(0.5, 2.0)), 6),
                }
            )
            product_number += 1
    return pd.DataFrame(rows)


def generate_users(n_users: int = 1_500, seed: int = 42) -> pd.DataFrame:
    """Return users with preferences; the final user has no event history."""
    if not 100 <= n_users <= 10_000:
        raise ValueError("n_users must be between 100 and 10,000")
    rng = np.random.default_rng(seed + 17)
    rows = []
    for index in range(1, n_users + 1):
        preferences = sorted(rng.choice(CATEGORIES, size=2, replace=False).tolist())
        rows.append(
            {
                "user_id": f"U{index:05d}",
                "preferred_categories": ", ".join(preferences),
                "customer_since": pd.Timestamp("2024-01-01")
                + pd.to_timedelta(int(rng.integers(0, 300)), unit="D"),
            }
        )
    return pd.DataFrame(rows)


def generate_events(seed: int = 42, n_users: int = 1_500) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate repeated interactions and force first-acquisition holdout targets."""
    if not 1 <= seed <= 999_999:
        raise ValueError("seed must be between 1 and 999,999")
    products = generate_products(seed)
    users = generate_users(n_users, seed)
    rng = np.random.default_rng(seed)
    product_by_id = products.set_index("product_id")
    records = []
    event_number = 1

    for user in users.itertuples(index=False):
        if user.user_id == users.iloc[-1]["user_id"]:
            continue  # Dedicated no-history user for cold-start demonstration.
        preferences = user.preferred_categories.split(", ")
        n_events = int(rng.integers(1, 22))
        owned: list[str] = []
        repeat_flags: list[bool] = []
        for _ in range(n_events):
            repeat = bool(owned and rng.random() < 0.24)
            if repeat:
                product_id = str(rng.choice(owned))
            else:
                category = (
                    str(rng.choice(preferences)) if rng.random() < 0.82 else str(rng.choice(CATEGORIES))
                )
                candidates = products.loc[products["category"] == category]
                weights = candidates["base_popularity"].to_numpy()
                weights /= weights.sum()
                product_id = str(rng.choice(candidates["product_id"], p=weights))
            owned.append(product_id)
            repeat_flags.append(repeat and product_id in owned[:-1])

        # Last-event holdout is always a first-time acquisition for eligible users.
        if len(owned) >= 2 and owned[-1] in owned[:-1]:
            previous = set(owned[:-1])
            candidates = products.loc[~products["product_id"].isin(previous)]
            preferred = candidates.loc[candidates["category"].isin(preferences)]
            pool = preferred if not preferred.empty else candidates
            weights = pool["base_popularity"].to_numpy()
            weights /= weights.sum()
            owned[-1] = str(rng.choice(pool["product_id"], p=weights))
            repeat_flags[-1] = False

        elapsed_days = float(rng.integers(0, 45))
        for product_id, was_repeat in zip(owned, repeat_flags, strict=True):
            elapsed_days += float(rng.integers(3, 19))
            records.append(
                {
                    "event_id": f"EV-{event_number:07d}",
                    "user_id": user.user_id,
                    "product_id": product_id,
                    "timestamp": pd.Timestamp("2024-02-01") + pd.to_timedelta(elapsed_days, unit="D"),
                    "event_type": "purchase",
                    "is_repeat": bool(was_repeat),
                    "category": product_by_id.loc[product_id, "category"],
                }
            )
            event_number += 1

    events = pd.DataFrame(records).sort_values(["user_id", "timestamp", "event_id"], ignore_index=True)
    return products, users, events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--users", type=int, default=1_500)
    parser.add_argument("--output", type=Path, default=Path("data/customer_product_events.csv"))
    args = parser.parse_args()
    _, _, events = generate_events(args.seed, args.users)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    events.to_csv(args.output, index=False)
    print(f"Wrote {len(events):,} timestamped events to {args.output}")


if __name__ == "__main__":
    main()
