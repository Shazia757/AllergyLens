import pytest

from utils.ingredient_processor import (
    build_ingredient_lookup,
    resolve_ingredient_with_fuzzy
)

ingredient_kb = {
    "Milk": {
        "synonyms": [
            {
                "name": "Milk powder",
                "language_code": "en",
                "synonym_type": "variant",
                "verification_status": "verified",
                "source_reference": "source-001"
            },
            {
                "name": "Dried milk",
                "language_code": "en",
                "synonym_type": "variant",
                "verification_status": "pending",
                "source_reference": None
            }
        ]
    },
    "Wheat flour": {
        "synonyms": [
            {
                "name": "Atta",
                "language_code": "en",
                "synonym_type": "regional_name",
                "verification_status": "verified",
                "source_reference": "source-002"
            }
        ]
    },
    "Turmeric": {
        "synonyms": []
    }
}

ingredient_lookup = build_ingredient_lookup(ingredient_kb)

def assert_result_schema(result):
    required_fields = {
        "input",
        "normalized",
        "canonical_name",
        "match_type",
        "status",
        "candidates"
    }

    assert required_fields.issubset(result.keys())
    assert isinstance(result["candidates"], list)


def test_exact_canonical_match():
    result = resolve_ingredient_with_fuzzy(
        "Milk",
        ingredient_lookup
    )

    assert result["match_type"] == "exact_canonical"
    assert result["status"] == "matched"
    assert_result_schema(result)


def test_exact_synonym_match():
    result = resolve_ingredient_with_fuzzy(
        "Milk powder",
        ingredient_lookup
    )

    assert result["match_type"] == "exact_synonym"
    assert result["status"] == "matched"
    assert_result_schema(result)


def test_single_fuzzy_candidate():
    result = resolve_ingredient_with_fuzzy(
        "Turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert result["match_type"] == "fuzzy_candidate"
    assert result["status"] == "needs_review"
    assert len(result["candidates"]) == 1
    assert_result_schema(result)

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
    assert_result_schema(result)


def test_unknown_ingredient():
    result = resolve_ingredient_with_fuzzy(
        "xyzabc",
        ingredient_lookup,
        threshold=80
    )

    assert result["status"] == "unknown"
    assert result["canonical_name"] == "Unknown"
    assert result["candidates"] == []
    assert_result_schema(result)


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

def test_similar_ingredients_are_not_auto_confirmed():
    lookup = {
        "almond": "almond",
        "almonds": "almonds"
    }

    result = resolve_ingredient_with_fuzzy(
        "almondz",
        lookup,
        threshold=80
    )

    assert result["match_type"] == "fuzzy_candidate"
    assert result["status"] in ("needs_review", "ambiguous")
    assert result["canonical_name"] is None

def test_fuzzy_candidates_have_valid_scores():
    result = resolve_ingredient_with_fuzzy(
        "Turmerik",
        ingredient_lookup,
        threshold=80
    )

    for candidate in result["candidates"]:
        assert 80 <= candidate["score"] <= 100

def test_fuzzy_match_does_not_confirm_canonical_name():
    result = resolve_ingredient_with_fuzzy(
        "Turmerik",
        ingredient_lookup,
        threshold=80
    )

    assert result["canonical_name"] is None
    assert result["status"] in ("needs_review", "ambiguous")

def test_repeated_ingredient_resolution():
    first = resolve_ingredient_with_fuzzy("Milk", ingredient_lookup)
    second = resolve_ingredient_with_fuzzy("Milk", ingredient_lookup)

    assert first == second

def test_compound_ingredient_is_not_split_automatically():
    result = resolve_ingredient_with_fuzzy(
        "milk powder",
        ingredient_lookup
    )

    assert result["match_type"] == "exact_synonym"
    assert result["status"] == "matched"