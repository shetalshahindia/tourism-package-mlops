"""
Data registration.

Validates that the tourism dataset has the columns the rest of the pipeline expects,
then prints a summary of what was registered. Runs as the first job in the workflow,
so a bad dataset stops the pipeline before any time is spent on training.
"""

import os
import sys
import pandas as pd

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"

# every column the pipeline relies on further downstream
EXPECTED_COLUMNS = [
    "CustomerID", "ProdTaken", "Age", "TypeofContact", "CityTier",
    "DurationOfPitch", "Occupation", "Gender", "NumberOfPersonVisiting",
    "NumberOfFollowups", "ProductPitched", "PreferredPropertyStar",
    "MaritalStatus", "NumberOfTrips", "Passport", "PitchSatisfactionScore",
    "OwnCar", "NumberOfChildrenVisiting", "Designation", "MonthlyIncome",
]


def main():
    print("=" * 60)
    print("DATA REGISTRATION")
    print("=" * 60)

    # does the file even exist
    if not os.path.exists(DATA_PATH):
        print(f"FAILED: {DATA_PATH} not found")
        sys.exit(1)

    df = pd.read_csv(DATA_PATH)
    print(f"loaded {DATA_PATH}")
    print(f"shape: {df.shape[0]} rows, {df.shape[1]} columns")

    # check nothing we need is missing
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        print(f"FAILED: expected columns missing -> {missing}")
        sys.exit(1)
    print(f"all {len(EXPECTED_COLUMNS)} expected columns present")

    # anything extra is worth flagging but is not a failure
    extra = [c for c in df.columns if c not in EXPECTED_COLUMNS]
    if extra:
        print(f"note: extra columns found and will be dropped in prep -> {extra}")

    # summary of what was registered
    print("-" * 60)
    print("SUMMARY")
    print("-" * 60)
    print(f"rows: {len(df)}")
    print(f"columns: {len(df.columns)}")
    print(f"duplicate rows: {df.duplicated().sum()}")

    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if len(nulls):
        print("missing values:")
        for col, n in nulls.items():
            print(f"   {col}: {n} ({n / len(df) * 100:.1f}%)")
    else:
        print("missing values: none")

    counts = df[TARGET].value_counts().sort_index()
    print(f"target '{TARGET}' distribution:")
    for val, n in counts.items():
        print(f"   {val}: {n} ({n / len(df) * 100:.1f}%)")

    print("-" * 60)
    print("DATA REGISTRATION PASSED")


if __name__ == "__main__":
    main()
