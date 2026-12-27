import pytest

from utils.ingredient_processor import find_fuzzy_candidates


ingredient_lookup = {
    "milk": "milk",
    "milk powder": "milk",
    "wheat flour": "wheat flour",
    "turmeric": "turmeric",
    "sugar": "sugar"
}


def test_fuzzy_match_spelling_error():
    result = find_fuzzy_candidates(
        "turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert len(result) > 0
    assert result[0]["candidate"] == "turmeric"
    assert result[0]["canonical_name"] == "turmeric"


def test_fuzzy_match_returns_similarity_score():
    result = find_fuzzy_candidates(
        "turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert "score" in result[0]
    assert 80 <= result[0]["score"] <= 100


def test_fuzzy_match_results_are_sorted():
    result = find_fuzzy_candidates(
        "milk powde",
        ingredient_lookup,
        threshold=50
    )

    scores = [item["score"] for item in result]

    assert scores == sorted(scores, reverse=True)


def test_fuzzy_match_respects_threshold():
    result = find_fuzzy_candidates(
        "turmerik",
        ingredient_lookup,
        threshold=95
    )

    assert all(item["score"] >= 95 for item in result)


def test_fuzzy_match_no_candidates():
    result = find_fuzzy_candidates(
        "xyzabc",
        ingredient_lookup,
        threshold=80
    )

    assert result == []


def test_fuzzy_match_empty_ingredient():
    with pytest.raises(ValueError):
        find_fuzzy_candidates("", ingredient_lookup)


def test_fuzzy_match_whitespace_ingredient():
    with pytest.raises(ValueError):
        find_fuzzy_candidates("   ", ingredient_lookup)


@pytest.mark.parametrize("ingredient", [None, 123, [], {}])
def test_fuzzy_match_invalid_ingredient_type(ingredient):
    with pytest.raises(TypeError):
        find_fuzzy_candidates(ingredient, ingredient_lookup)


@pytest.mark.parametrize("lookup", [None, [], "milk", 123])
def test_fuzzy_match_invalid_lookup(lookup):
    with pytest.raises(TypeError):
        find_fuzzy_candidates("milk", lookup)


@pytest.mark.parametrize("threshold", [-1, 101])
def test_fuzzy_match_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        find_fuzzy_candidates(
            "milk",
            ingredient_lookup,
            threshold=threshold
        )


@pytest.mark.parametrize("threshold", ["80", None, True])
def test_fuzzy_match_invalid_threshold_type(threshold):
    with pytest.raises(TypeError):
        find_fuzzy_candidates(
            "milk",
            ingredient_lookup,
            threshold=threshold
        )


def test_fuzzy_match_preserves_canonical_mapping():
    result = find_fuzzy_candidates(
        "turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert result[0]["canonical_name"] == "turmeric"
    assert result[0]["match_method"] == "fuzzy"