from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
import numpy as np

def evaluate_classifier(y_true, y_pred, labels=None):
    if y_true is None or y_pred is None:
        raise ValueError("Actual and predicted labels cannot be None")

    validate_label_sequence(y_true, "Actual labels")
    validate_label_sequence(y_pred, "Predicted labels")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Actual and predicted labels cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths")

    if any(value is None or (isinstance(value, str) and not value.strip()) for value in y_true):
        raise ValueError("Invalid actual labels")

    if any(value is None or (isinstance(value, str) and not value.strip()) for value in y_pred):
        raise ValueError("Invalid predicted labels")

    accuracy = accuracy_score(y_true=y_true, y_pred=y_pred)

    precision, recall, fscore, support = precision_recall_fscore_support(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels,
        average=None,
        zero_division="warn"
    )

    matrix = confusion_matrix(
        y_true=y_true,
        y_pred=y_pred,
        labels=labels
    )

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": fscore,
        "support": support,
        "confusion_matrix": matrix
    }

def generate_false_negative_report(
    ingredient_names,
    y_true,
    y_pred,
    target_label
):
    validate_label_sequence(ingredient_names, "Ingredient names")
    validate_label_sequence(y_true, "Actual labels")
    validate_label_sequence(y_pred, "Predicted labels")

    if len(ingredient_names) == 0:
        raise ValueError("Ingredient names cannot be empty")

    if len(ingredient_names) != len(y_true) or len(y_true) != len(y_pred):
        raise ValueError("All input sequences must have equal lengths")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in ingredient_names
    ):
        raise ValueError("Ingredient names must be non-empty strings")

    false_negative_indices = find_false_negatives(
        y_true, y_pred, target_label
    )

    return [
        {
            "index": index,
            "ingredient": ingredient_names[index],
            "actual": y_true[index],
            "predicted": y_pred[index]
        }
        for index in false_negative_indices
    ]

def validate_label_sequence(values, name):
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of labels, not a string")

    if not isinstance(values, (list, tuple, np.ndarray)):
        raise TypeError(f"{name} must be a list, tuple, or NumPy array")

def find_false_negatives(y_true, y_pred, target_label):
    if y_true is None or y_pred is None:
        raise ValueError("Actual and predicted labels cannot be None")

    validate_label_sequence(y_true, "Actual labels")
    validate_label_sequence(y_pred, "Predicted labels")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Labels cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths")

    if target_label is None or (
        isinstance(target_label, str) and target_label.strip() == ""
    ):
        raise ValueError("Target label cannot be empty")

    false_negatives = [
        index
        for index, (actual, predicted) in enumerate(zip(y_true, y_pred))
        if actual == target_label and predicted != target_label
    ]

    return false_negatives