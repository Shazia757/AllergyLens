import pytest

from utils.ingredient_processor import (
    build_ingredient_lookup,
    resolve_ingredient_with_fuzzy
)

ingredient_kb = {
    "Milk": ["Milk powder"],
    "Wheat flour": ["Atta"],
    "Turmeric": [],
    "Sugar": []
}

ingredient_lookup = build_ingredient_lookup(ingredient_kb)


def test_exact_canonical_match():
    result = resolve_ingredient_with_fuzzy(
        "Milk",
        ingredient_lookup
    )

    assert result["match_type"] == "exact_canonical"
    assert result["status"] == "matched"


def test_exact_synonym_match():
    result = resolve_ingredient_with_fuzzy(
        "Milk powder",
        ingredient_lookup
    )

    assert result["match_type"] == "exact_synonym"
    assert result["status"] == "matched"


def test_single_fuzzy_candidate():
    result = resolve_ingredient_with_fuzzy(
        "Turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert result["match_type"] == "fuzzy_candidate"
    assert result["status"] == "needs_review"
    assert len(result["candidates"]) == 1

def test_multiple_fuzzy_candidates():
    lookup = {
        "turmeric": "turmeric",
        "turmerics": "turmerics",
        "turmerik": "turmerik"
    }

    result = resolve_ingredient_with_fuzzy(
        "turmerix",
        lookup,
        threshold=80
    )

    assert result["status"] == "ambiguous"
    assert len(result["candidates"]) > 1


def test_unknown_ingredient():
    result = resolve_ingredient_with_fuzzy(
        "xyzabc",
        ingredient_lookup,
        threshold=80
    )

    assert result["status"] == "unknown"
    assert result["canonical_name"] == "Unknown"
    assert result["candidates"] == []


def test_original_input_preserved():
    result = resolve_ingredient_with_fuzzy(
        "  TURMERIK  ",
        ingredient_lookup,
        threshold=80
    )

    assert result["input"] == "  TURMERIK  "


def test_normalized_input_preserved():
    result = resolve_ingredient_with_fuzzy(
        "  TURMERIK  ",
        ingredient_lookup,
        threshold=80
    )

    assert result["normalized"] == "turmerik"


def test_fuzzy_candidate_has_score():
    result = resolve_ingredient_with_fuzzy(
        "Turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert "score" in result["candidates"][0]
    assert result["candidates"][0]["score"] >= 80


@pytest.mark.parametrize("ingredient", [None, 123, [], {}])
def test_invalid_ingredient(ingredient):
    with pytest.raises(TypeError):
        resolve_ingredient_with_fuzzy(
            ingredient,
            ingredient_lookup
        )

@pytest.mark.parametrize("ingredient", ["", "   ", "\n"])
def test_empty_ingredient(ingredient):
    with pytest.raises(ValueError):
        resolve_ingredient_with_fuzzy(
            ingredient,
            ingredient_lookup
        )

@pytest.mark.parametrize("lookup", [None, [], "milk", 123])
def test_invalid_lookup(lookup):
    with pytest.raises(TypeError):
        resolve_ingredient_with_fuzzy(
            "Milk",
            lookup
        )