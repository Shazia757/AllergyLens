
import pytest
import pandas as pd

from learning.ml.data_splitting import split_dataset


@pytest.fixture
def sample_df():
    return pd.DataFrame({
        "ingredient": [
            "Milk", "Whey", "Casein", "Turmeric",
            "Pepper", "Rice", "Wheat", "Oats",
            "Soy", "Almond"
        ],
        "category": [
            "Dairy", "Dairy", "Dairy", "Spice",
            "Spice", "Grain", "Grain", "Grain",
            "Legume", "Nut"
        ]
    })

def test_split_dataset_returns_three_dataframes(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    assert isinstance(train, pd.DataFrame)
    assert isinstance(validation, pd.DataFrame)
    assert isinstance(test, pd.DataFrame)


def test_split_dataset_returns_non_empty_splits(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    assert not train.empty
    assert not validation.empty
    assert not test.empty


def test_split_dataset_preserves_all_records(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    assert len(train) + len(validation) + len(test) == len(sample_df)


def test_split_dataset_preserves_columns(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    assert list(train.columns) == list(sample_df.columns)
    assert list(validation.columns) == list(sample_df.columns)
    assert list(test.columns) == list(sample_df.columns)


def test_split_dataset_has_no_overlapping_records(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    train_indices = set(train.index)
    validation_indices = set(validation.index)
    test_indices = set(test.index)

    assert train_indices.isdisjoint(validation_indices)
    assert train_indices.isdisjoint(test_indices)
    assert validation_indices.isdisjoint(test_indices)

def test_split_dataset_respects_approximate_ratios(sample_df):
    train, validation, test = split_dataset(
        sample_df,
        "category",
        train_ratio=0.6,
        validation_ratio=0.2,
        test_ratio=0.2
    )

    assert len(train) / len(sample_df) == pytest.approx(0.6, abs=0.1)
    assert len(validation) / len(sample_df) == pytest.approx(0.2, abs=0.1)
    assert len(test) / len(sample_df) == pytest.approx(0.2, abs=0.1)


def test_split_dataset_rejects_ratios_not_summing_to_one(sample_df):
    with pytest.raises(ValueError, match="sum to 1"):
        split_dataset(
            sample_df,
            "category",
            train_ratio=0.5,
            validation_ratio=0.2,
            test_ratio=0.2
        )


@pytest.mark.parametrize(
    "ratios",
    [
        (0, 0.5, 0.5),
        (0.7, 0, 0.3),
        (0.7, 0.3, 0),
        (-0.1, 0.5, 0.6),
        (0.7, -0.1, 0.4),
        (0.7, 0.4, -0.1)
    ]
)
def test_split_dataset_rejects_non_positive_ratios(sample_df, ratios):
    with pytest.raises(ValueError):
        split_dataset(
            sample_df,
            "category",
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2]
        )


@pytest.mark.parametrize(
    "ratios",
    [
        ("0.7", 0.15, 0.15),
        (0.7, None, 0.3),
        (True, 0.0, 0.0),
        (0.7, 0.15, False)
    ]
)
def test_split_dataset_rejects_non_numeric_ratios(sample_df, ratios):
    with pytest.raises((TypeError, ValueError)):
        split_dataset(
            sample_df,
            "category",
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2]
        )


@pytest.mark.parametrize(
    "ratios",
    [
        (float("nan"), 0.5, 0.5),
        (float("inf"), 0.0, 0.0),
        (0.5, float("-inf"), 0.5)
    ]
)
def test_split_dataset_rejects_non_finite_ratios(sample_df, ratios):
    with pytest.raises(ValueError):
        split_dataset(
            sample_df,
            "category",
            train_ratio=ratios[0],
            validation_ratio=ratios[1],
            test_ratio=ratios[2]
        )

@pytest.mark.parametrize(
    "invalid_input",
    [
        None,
        [],
        {},
        "not a dataframe",
        123
    ]
)
def test_split_dataset_rejects_non_dataframe(invalid_input):
    with pytest.raises(TypeError):
        split_dataset(invalid_input, "category")


def test_split_dataset_rejects_missing_target_column(sample_df):
    with pytest.raises(ValueError, match="Target column"):
        split_dataset(sample_df, "missing_column")


@pytest.mark.parametrize(
    "invalid_target",
    [
        None,
        123,
        [],
        {}
    ]
)
def test_split_dataset_rejects_invalid_target_column_type(
    sample_df, invalid_target
):
    with pytest.raises(TypeError):
        split_dataset(sample_df, invalid_target)


def test_split_dataset_rejects_empty_dataframe():
    df = pd.DataFrame(columns=["ingredient", "category"])

    with pytest.raises(ValueError, match="empty"):
        split_dataset(df, "category")


def test_split_dataset_rejects_missing_target_labels(sample_df):
    sample_df.loc[0, "category"] = None

    with pytest.raises(ValueError, match="missing"):
        split_dataset(sample_df, "category")


def test_split_dataset_rejects_too_few_records():
    df = pd.DataFrame({
        "ingredient": ["Milk", "Whey"],
        "category": ["Dairy", "Dairy"]
    })

    with pytest.raises(ValueError, match="At least 3"):
        split_dataset(df, "category")

def test_split_dataset_is_reproducible(sample_df):
    train1, validation1, test1 = split_dataset(
        sample_df, "category", random_state=42
    )

    train2, validation2, test2 = split_dataset(
        sample_df, "category", random_state=42
    )

    pd.testing.assert_frame_equal(train1, train2)
    pd.testing.assert_frame_equal(validation1, validation2)
    pd.testing.assert_frame_equal(test1, test2)


def test_split_dataset_different_random_states_can_change_splits(sample_df):
    train1, validation1, test1 = split_dataset(
        sample_df, "category", random_state=42
    )

    train2, validation2, test2 = split_dataset(
        sample_df, "category", random_state=99
    )

    same_splits = (
        train1.index.equals(train2.index)
        and validation1.index.equals(validation2.index)
        and test1.index.equals(test2.index)
    )

    assert not same_splits

def test_split_dataset_does_not_modify_original_dataframe(sample_df):
    original = sample_df.copy(deep=True)

    split_dataset(sample_df, "category")

    pd.testing.assert_frame_equal(sample_df, original)


def test_split_dataset_preserves_original_index(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    combined_indices = (
        list(train.index)
        + list(validation.index)
        + list(test.index)
    )

    assert sorted(combined_indices) == sorted(sample_df.index.tolist())


def test_split_dataset_preserves_original_values(sample_df):
    train, validation, test = split_dataset(
        sample_df, "category"
    )

    combined = pd.concat([train, validation, test])

    expected = sample_df.sort_index()
    actual = combined.sort_index()

    pd.testing.assert_frame_equal(actual, expected)
