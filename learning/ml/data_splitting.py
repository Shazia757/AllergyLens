import pandas as pd
import math
from sklearn.model_selection import train_test_split

def split_dataset(
    df,
    target_column,
    train_ratio=0.7,
    validation_ratio=0.15,
    test_ratio=0.15,
    random_state=42
):
    if not isinstance(df,pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    if not isinstance(target_column, str):
        raise TypeError("Target column must be a string")
    if target_column not in df.columns:
        raise ValueError("Target column does not exist")
    if df.empty:
        raise ValueError("Dataset cannot be empty")

    if df[target_column].isna().any():
        raise ValueError("Target column contains missing labels")
    ratios = [train_ratio, validation_ratio, test_ratio]

    for ratio in ratios:
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise TypeError("Split ratios must be numeric")

        if not math.isfinite(ratio):
            raise ValueError("Split ratios must be finite")

        if ratio <= 0:
            raise ValueError("Split ratios must be positive")

    if not math.isclose(sum(ratios), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Split ratios must sum to 1")

    if len(df) < 3:
        raise ValueError("At least 3 records are required")

    train_df, temporary_df = train_test_split(
        df.copy(deep=True),
        test_size=validation_ratio + test_ratio,
        random_state=random_state
    )

    validation_proportion = (
        validation_ratio / (validation_ratio + test_ratio)
    )

    validation_df, test_df = train_test_split(
        temporary_df,
        test_size=1 - validation_proportion,
        random_state=random_state
    )

    if train_df.empty or validation_df.empty or test_df.empty:
        raise ValueError("One or more dataset splits are empty")

    return train_df, validation_df, test_df
    


