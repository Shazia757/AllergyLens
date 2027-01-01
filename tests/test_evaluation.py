import pytest
import numpy as np
from learning.ml.evaluation import evaluate_classifier,find_false_negatives,generate_false_negative_report

def test_valid_evaluation():
    y_true = ["Dairy", "Grain", "Spice", "Dairy"]
    y_pred = ["Dairy", "Grain", "Dairy", "Dairy"]

    result = evaluate_classifier(y_true, y_pred)
    assert result["accuracy"] == 0.75
    assert set(result.keys()) == {
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "support",
        "confusion_matrix"
    }
    assert result["confusion_matrix"].shape == (3, 3)

@pytest.mark.parametrize("y_true,y_pred", [
    (None, ["Dairy"]),
    (["Dairy"], None),
    ([], []),
    (["Dairy"], []),
    ([], ["Dairy"]),
    (["Dairy", None], ["Dairy", "Grain"]),
    (["Dairy", "Grain"], ["Dairy", None]),
    (["Dairy", "   "], ["Dairy", "Grain"]),
    (["Dairy", "Grain"], ["Dairy", "   "]),
    (["Dairy", "Grain"],["Dairy"])
])
def test_different_inputs(y_true, y_pred):
 with pytest.raises(ValueError):
        evaluate_classifier(y_true, y_pred)

def test_find_false_negatives():
    y_true = ["Dairy", "Grain", "Dairy", "Spice"]
    y_pred = ["Dairy", "Dairy", "Grain", "Spice"]

    result = find_false_negatives(y_true, y_pred, "Dairy")

    assert result == [2]

def test_no_false_negatives():
    y_true = ["Dairy", "Grain", "Spice"]
    y_pred = ["Dairy", "Grain", "Spice"]

    result = find_false_negatives(y_true, y_pred, "Dairy")

    assert result == []

def test_multiple_false_negatives():
    y_true = ["Dairy", "Grain", "Dairy", "Dairy"]
    y_pred = ["Grain", "Grain", "Spice", "Grain"]

    result = find_false_negatives(y_true, y_pred, "Dairy")

    assert result == [0, 2, 3]

@pytest.mark.parametrize("y_true,y_pred", [
    (None, ["Dairy"]),
    (["Dairy"], None),
    ([], []),
    (["Dairy", "Grain"], ["Dairy"]),
])
def test_invalid_false_negative_inputs(y_true, y_pred):
    with pytest.raises(ValueError):
        find_false_negatives(y_true, y_pred, "Dairy")

@pytest.mark.parametrize("target_label", [None, "   "])
def test_invalid_target_label(target_label):
    with pytest.raises(ValueError):
        find_false_negatives(
            ["Dairy", "Grain"],
            ["Dairy", "Grain"],
            target_label
        )

def test_numpy_array_inputs():
    y_true = np.array(["Dairy", "Grain", "Spice"])
    y_pred = np.array(["Dairy", "Grain", "Dairy"])

    result = evaluate_classifier(y_true, y_pred)

    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["confusion_matrix"].shape == (3, 3)

@pytest.mark.parametrize("y_true,y_pred", [
    (123, ["Dairy"]),
    (["Dairy"], 123),
])
def test_reject_non_sequence_inputs(y_true, y_pred):
    with pytest.raises(TypeError):
        evaluate_classifier(y_true, y_pred)

def test_reject_string_as_label_sequence():
    with pytest.raises(TypeError):
        evaluate_classifier("Dairy", "Dairy")

@pytest.mark.parametrize("y_true,y_pred", [
    (123, ["Dairy"]),
    (["Dairy"], 123),
    ("Dairy", ["Dairy"]),
])
def test_false_negative_rejects_invalid_sequences(y_true, y_pred):
    with pytest.raises(TypeError):
        find_false_negatives(y_true, y_pred, "Dairy")

def test_generate_false_negative_report():
    ingredient_names = ["Milk", "Rice", "Turmeric"]
    y_true = ["Dairy", "Grain", "Spice"]
    y_pred = ["Grain", "Grain", "Spice"]

    result = generate_false_negative_report(
        ingredient_names, y_true, y_pred, "Dairy"
    )

    assert result == [
        {
            "index": 0,
            "ingredient": "Milk",
            "actual": "Dairy",
            "predicted": "Grain"
        }
    ]

def test_multiple_false_negative_report():
    ingredient_names = ["Milk", "Whey", "Rice", "Casein"]
    y_true = ["Dairy", "Dairy", "Grain", "Dairy"]
    y_pred = ["Grain", "Spice", "Grain", "Grain"]

    result = generate_false_negative_report(
        ingredient_names, y_true, y_pred, "Dairy"
    )

    assert [item["index"] for item in result] == [0, 1, 3]
    assert [item["ingredient"] for item in result] == [
        "Milk", "Whey", "Casein"
    ]

def test_no_false_negative_report():
    ingredient_names = ["Milk", "Rice"]
    y_true = ["Dairy", "Grain"]
    y_pred = ["Dairy", "Grain"]

    result = generate_false_negative_report(
        ingredient_names, y_true, y_pred, "Dairy"
    )

    assert result == []

def test_false_negative_report_unequal_lengths():
    with pytest.raises(ValueError):
        generate_false_negative_report(
            ["Milk", "Rice"],
            ["Dairy"],
            ["Dairy"],
            "Dairy"
        )

@pytest.mark.parametrize("ingredient_names", [
    [],
    ["Milk", ""],
    ["Milk", "   "]
])
def test_false_negative_report_invalid_ingredient_names(ingredient_names):
    with pytest.raises(ValueError):
        generate_false_negative_report(
            ingredient_names,
            ["Dairy"] * len(ingredient_names),
            ["Grain"] * len(ingredient_names),
            "Dairy"
        )

@pytest.mark.parametrize("ingredient_names", [
    None,
    "Milk",
    123
])
def test_false_negative_report_invalid_input_types(ingredient_names):
    with pytest.raises((TypeError, ValueError)):
        generate_false_negative_report(
            ingredient_names,
            ["Dairy"],
            ["Grain"],
            "Dairy"
        )

def test_false_negative_report_numpy_arrays():
    ingredient_names = np.array(["Milk", "Rice"])
    y_true = np.array(["Dairy", "Grain"])
    y_pred = np.array(["Grain", "Grain"])

    result = generate_false_negative_report(
        ingredient_names, y_true, y_pred, "Dairy"
    )

    assert result[0]["ingredient"] == "Milk"
    assert result[0]["actual"] == "Dairy"
    assert result[0]["predicted"] == "Grain"