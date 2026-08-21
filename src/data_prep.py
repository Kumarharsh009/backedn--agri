from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def load_clean_daily(crop: str = "onion") -> pd.DataFrame:
    """
    Load the cleaned data for the given crop + Maharashtra and aggregate
    to one row per date with average modal price.
    """
    csv_path = DATA_DIR / f"{crop.lower()}_maharashtra_cleaned.csv"
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Required data file not found: {csv_path}\n"
            f"Run scripts/convert_kaggle_to_processed.py first, "
            f"or check the crop name is one of: onion, tomato, potato, wheat, rice"
        )
    df = pd.read_csv(csv_path)

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"])
    df = df.sort_values("Date")

    daily = (
        df.groupby("Date", as_index=False)
        .agg(
            Avg_Modal_Price=("Modal_Price", "mean"),
            Min_Price=("Min_Price", "mean"),
            Max_Price=("Max_Price", "mean"),
            Num_Markets=("Market", "nunique"),
        )
        .sort_values("Date")
    )

    return daily