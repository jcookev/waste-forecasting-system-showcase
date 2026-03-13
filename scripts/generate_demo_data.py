"""
Create deterministic demo data for the waste forecasting repository.

The generated file is intentionally synthetic and safe to publish.
"""

from __future__ import annotations

from pathlib import Path
import argparse
import numpy as np
import pandas as pd


DEFAULT_OUTPUT = Path("data/demo_daily_metrics.csv")


def generate_demo_dataset(months: int = 30, seed: int = 42) -> pd.DataFrame:
    """Build a synthetic monthly dataset with realistic seasonal behavior."""
    rng = np.random.default_rng(seed)
    month_index = pd.date_range("2023-01-01", periods=months, freq="MS")

    ler_profiles = {
        "150106": {"base": 18000, "trend": 140, "season_amp": 3200, "noise": 850},
        "170405": {"base": 11000, "trend": 90, "season_amp": 2100, "noise": 700},
        "200138": {"base": 14500, "trend": 120, "season_amp": 1800, "noise": 780},
        "200301": {"base": 1200, "trend": 10, "season_amp": 450, "noise": 250},
    }

    rows = []
    for ler_code, params in ler_profiles.items():
        for idx, month in enumerate(month_index):
            season = params["season_amp"] * np.sin((2 * np.pi * month.month) / 12.0)
            trend = params["trend"] * idx
            noise = rng.normal(0, params["noise"])
            total_kg = max(0, params["base"] + season + trend + noise)

            rows.append(
                {
                    "ler_code": ler_code,
                    "month": month.strftime("%Y-%m-%d"),
                    "total_kg": round(float(total_kg), 2),
                    "event_count": int(max(0, rng.normal(85, 12))),
                }
            )

    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic demo dataset")
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Output CSV path (default: data/demo_daily_metrics.csv)",
    )
    parser.add_argument(
        "--months",
        type=int,
        default=30,
        help="Number of monthly periods to generate per LER",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_demo_dataset(months=args.months, seed=args.seed)
    df.to_csv(out_path, index=False)

    print(f"Wrote {len(df)} rows to {out_path}")
    print(f"Months: {df['month'].min()} -> {df['month'].max()}")
    print(f"LERs: {sorted(df['ler_code'].unique())}")


if __name__ == "__main__":
    main()
