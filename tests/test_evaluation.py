import pytest
import numpy as np
from learning.ml.evaluation import evaluate_classifier,find_false_negatives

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