"""
Convert the Kaggle multi-crop dataset into per-crop processed CSVs
under data/processed/, one file per crop: <crop>_maharashtra_cleaned.csv
Matches the row-level shape src/data_prep.py's load_clean_daily() expects:
Date, Market, Min_Price, Max_Price, Modal_Price

Usage:
    python scripts/convert_kaggle_to_processed.py
"""

from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[1]
RAW_PATH = BASE_DIR / "raw_data" / "onion_kaggle.csv"
OUT_DIR = BASE_DIR / "data" / "processed"

STATE = "Maharashtra"
CROPS = ["Onion", "Tomato", "Potato", "Wheat", "Rice"]


def convert_crop(df: pd.DataFrame, crop: str) -> int:
    crop_df = df[(df["Commodity"] == crop) & (df["STATE"] == STATE)].copy()
    if crop_df.empty:
        print(f"  Skipping {crop}: no rows found for STATE={STATE!r}")
        return 0

    crop_df["Date"] = pd.to_datetime(crop_df["Price Date"], format="%m/%d/%Y", errors="coerce")
    crop_df = crop_df.dropna(subset=["Date"])

    for col in ["Min_Price", "Max_Price", "Modal_Price"]:
        crop_df[col] = pd.to_numeric(crop_df[col], errors="coerce")
    crop_df = crop_df.dropna(subset=["Min_Price", "Max_Price", "Modal_Price"])

    out = crop_df[["Date", "Market Name", "Min_Price", "Max_Price", "Modal_Price"]].rename(
        columns={"Market Name": "Market"}
    )
    out = out.sort_values("Date")

    out_path = OUT_DIR / f"{crop.lower()}_maharashtra_cleaned.csv"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print(f"  {crop}: wrote {len(out)} rows -> {out_path.name} "
          f"({out['Date'].min().date()} to {out['Date'].max().date()}, "
          f"{out['Market'].nunique()} markets)")
    return len(out)


def main():
    if not RAW_PATH.exists():
        raise FileNotFoundError(f"Raw file not found: {RAW_PATH}")

    df = pd.read_csv(RAW_PATH)
    print(f"Loaded raw file: {len(df)} total rows across all crops/states")
    print(f"Available commodities: {sorted(df['Commodity'].dropna().unique())}")

    for crop in CROPS:
        convert_crop(df, crop)


if __name__ == "__main__":
    main()