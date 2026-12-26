from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix
)
import numpy as np

def evaluate_classifier(y_true, y_pred, labels=None):
    if y_true is None or y_pred is None:
        raise ValueError("Actual and predicted labels cannot be None")
    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Actual and predicted labels cannot be empty")
    if any(value is None or (isinstance(value, str) and value.strip() == "") for value in y_true):
        raise ValueError("Invalid actual labels")
    if any(value is None or (isinstance(value, str) and value.strip() == "") for value in y_pred):
        raise ValueError("Invalid predicted labels")
    if len(y_true)!=len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths")
    accuracy=accuracy_score(y_true=y_true,y_pred=y_pred)
    precision,recall,fscore,support=precision_recall_fscore_support(y_pred=y_pred,y_true=y_true,labels=labels,average=None,zero_division="warn")
    matrix=confusion_matrix(y_true=y_true,y_pred=y_pred,labels=labels)
    return {"accuracy":accuracy,"precision":precision,"recall":recall,"f1_score":fscore,"support":support,"confusion_matrix":matrix}

def find_false_negatives(y_true, y_pred, target_label):
    if y_true is None or y_pred is None:
        raise ValueError("Actual and predicted labels cannot be None")

    if len(y_true) == 0 or len(y_pred) == 0:
        raise ValueError("Labels cannot be empty")

    if len(y_true) != len(y_pred):
        raise ValueError("Actual and predicted labels must have equal lengths")

    if target_label is None or (isinstance(target_label, str) and target_label.strip() == ""):
        raise ValueError("Target label cannot be empty")

    false_negatives = [
        index
        for index, (actual, predicted) in enumerate(zip(y_true, y_pred))
        if actual == target_label and predicted != target_label
    ]

    return false_negatives  
