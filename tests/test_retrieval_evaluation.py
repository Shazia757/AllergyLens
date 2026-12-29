
import pytest

from learning import retrieval_evaluation

@pytest.fixture
def dummy_lookup():
    return {"milk": {}}


@pytest.fixture
def dummy_model():
    return object()

def run_evaluation(monkeypatch, candidates, expected, hard_negatives=None):
    def mock_retrieve_candidates(query, ingredient_lookup, model, top_k=3):
        return candidates

    monkeypatch.setattr(
        retrieval_evaluation,
        "retrieve_candidates",
        mock_retrieve_candidates
    )

    cases = [{
        "query": "test ingredient",
        "expected": expected,
        "hard_negatives": hard_negatives or []
    }]

    return retrieval_evaluation.evaluate_retrieval(
        cases,
        {"milk": {}},
        object()
    )[0]


def test_correct_ingredient_ranked_first(monkeypatch):
    result = run_evaluation(
        monkeypatch,
        [{"canonical_name": "Milk"}],
        "Milk"
    )

    assert result["top_1_correct"] is True
    assert result["top_3_correct"] is True


def test_correct_ingredient_ranked_third(monkeypatch):
    result = run_evaluation(
        monkeypatch,
        [
            {"canonical_name": "Almond flour"},
            {"canonical_name": "Wheat"},
            {"canonical_name": "Milk"}
        ],
        "Milk"
    )

    assert result["top_1_correct"] is False
    assert result["top_3_correct"] is True


def test_hard_negative_ranked_first(monkeypatch):
    result = run_evaluation(
        monkeypatch,
        [
            {"canonical_name": "Almond flour"},
            {"canonical_name": "Milk"}
        ],
        "Milk",
        hard_negatives=["Almond flour"]
    )

    assert result["hard_negative_ranked_first"] is True


def test_duplicate_canonical_names_are_removed(monkeypatch):
    result = run_evaluation(
        monkeypatch,
        [
            {"canonical_name": "Milk"},
            {"canonical_name": "Milk"},
            {"canonical_name": "Almond flour"}
        ],
        "Milk"
    )

    assert result["predicted"] == ["Milk", "Almond flour"]
