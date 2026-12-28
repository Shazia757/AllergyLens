import pytest

from utils.ingredient_processor import build_ingredient_lookup
from learning.nlp_ner_demo import extract_ingredients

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

def test_extract_multiple_ingredients():
    result = extract_ingredients(
        "Milk powder, Wheat flour, Turmeric",
        ingredient_lookup
    )

    assert len(result) == 3
    assert result[0]["canonical_name"] == "Milk"
    assert result[1]["canonical_name"] == "Wheat flour"
    assert result[2]["canonical_name"] == "Turmeric"


def test_extract_canonical_ingredient():
    result = extract_ingredients("Milk", ingredient_lookup)

    assert result[0]["canonical_name"] == "Milk"
    assert result[0]["match_type"] == "exact_canonical"


def test_extract_synonym():
    result = extract_ingredients("Dried milk", ingredient_lookup)

    assert result[0]["canonical_name"] == "Milk"
    assert result[0]["match_type"] == "exact_synonym"

def test_extract_unknown_ingredient():
    result = extract_ingredients("Pistachio", ingredient_lookup)

    assert result[0]["canonical_name"] == "Unknown"
    assert result[0]["match_type"] == "no_match"


def test_extract_with_whitespace_and_capitalization():
    result = extract_ingredients(
        "  MILK POWDER  ,  TURMERIC ",
        ingredient_lookup
    )

    assert len(result) == 2
    assert result[0]["canonical_name"] == "Milk"
    assert result[1]["canonical_name"] == "Turmeric"


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_extract_empty_input(text):
    with pytest.raises(ValueError):
        extract_ingredients(text, ingredient_lookup)


@pytest.mark.parametrize("text", [None, 123, [], {}])
def test_extract_invalid_text_type(text):
    with pytest.raises(TypeError):
        extract_ingredients(text, ingredient_lookup)

@pytest.mark.parametrize("lookup", [None, [], "milk", 123])
def test_extract_invalid_lookup_type(lookup):
    with pytest.raises(TypeError):
        extract_ingredients("Milk", lookup)