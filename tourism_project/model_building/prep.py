"""
Data preparation.

Loads the registered dataset from the repository, removes columns that carry no
predictive information, splits into stratified train and test sets, and writes the
four files the training job consumes as a workflow artifact.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"
TARGET = "ProdTaken"
TEST_SIZE = 0.2
RANDOM_STATE = 42

# identifiers and index leftovers: unique per row, so nothing to learn from them
DROP_COLUMNS = ["Unnamed: 0", "CustomerID"]


def main():
    print("=" * 60)
    print("DATA PREPARATION")
    print("=" * 60)

    df = pd.read_csv(DATA_PATH)
    print(f"loaded: {df.shape[0]} rows, {df.shape[1]} columns")

    # drop the columns that cannot help a model
    to_drop = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=to_drop)
    print(f"dropped {to_drop}")

    # a duplicate customer would leak across the split, so remove any
    before = len(df)
    df = df.drop_duplicates()
    print(f"duplicates removed: {before - len(df)}")

    # tidy a known typo in Gender before it becomes a spurious third category
    if "Gender" in df.columns:
        df["Gender"] = df["Gender"].replace("Fe Male", "Female")
        print(f"gender categories: {sorted(df['Gender'].unique())}")

    print(f"shape after cleaning: {df.shape[0]} rows, {df.shape[1]} columns")

    # missing values are left for the model pipeline to impute, so that the
    # imputation is fitted on training data only and never sees the test set
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    print(f"columns still carrying missing values: {list(nulls.index)}")
    print("these are imputed inside the model pipeline to avoid leakage")

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # stratified so both sides keep the same buyer rate
    Xtrain, Xtest, ytrain, ytest = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    print("-" * 60)
    print(f"train: {Xtrain.shape[0]} rows   buyer rate {ytrain.mean():.3f}")
    print(f"test:  {Xtest.shape[0]} rows   buyer rate {ytest.mean():.3f}")

    # write them out for the next job to collect
    Xtrain.to_csv("Xtrain.csv", index=False)
    Xtest.to_csv("Xtest.csv", index=False)
    ytrain.to_csv("ytrain.csv", index=False)
    ytest.to_csv("ytest.csv", index=False)

    print("saved Xtrain.csv, Xtest.csv, ytrain.csv, ytest.csv")
    print("DATA PREPARATION COMPLETE")


if __name__ == "__main__":
    main()
