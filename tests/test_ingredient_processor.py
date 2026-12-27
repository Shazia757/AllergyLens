import pytest
from utils.ingredient_processor import (normalize_ingredient,
                                        clean_ingredients,
                                        resolve_ingredient,
                                        build_ingredient_lookup,
                                        split_ingredient_list,
                                        tokenize_ingredient,
                                        )
from learning.nlp_stemming_demo import stem_words

@pytest.mark.parametrize("ingredient,expected",[
     ("  MILK  ", "milk"),
    ("Milk   Powder", "milk powder"),
    (" WHEY PROTEIN ", "whey protein"),
    ("Milk (2%)", "milk (2%)"),
    ("E-Number 322", "e-number 322"),
])
def test_normalize_ingredient(ingredient,expected):
    assert normalize_ingredient(ingredient)==expected

@pytest.mark.parametrize("ingredient",[None,123,[],{}])
def test_normalize_ingredient_rejects_non_strings(ingredient):
    with pytest.raises(TypeError):
        normalize_ingredient(ingredient)

@pytest.mark.parametrize("ingredient", ["", "   ", "\t\n"])
def test_normalize_ingredient_rejects_empty_strings(ingredient):
    with pytest.raises(ValueError):
        normalize_ingredient(ingredient)

def test_clean_ingredients_removes_duplicates():
    ingredients = ["Milk", " MILK ", "Wheat Flour", "WHEY"]

    cleaned, duplicates = clean_ingredients(ingredients)

    assert cleaned == ["milk", "wheat flour", "whey"]
    assert duplicates == ["milk"]


def test_clean_ingredients_skips_invalid_values():
    ingredients = ["Milk", None, "", "  ", 123, "Whey"]

    cleaned, duplicates = clean_ingredients(ingredients)

    assert cleaned == ["milk", "whey"]
    assert duplicates == []

@pytest.mark.parametrize("ingredient, expected, match_type", [
    ("Milk", "Milk", "exact_canonical"),
    ("MILK POWDER", "Milk", "exact_synonym"),
    ("Rava", "Semolina", "exact_synonym"),
    ("Sooji", "Semolina", "exact_synonym"),
    ("Pistachio", "Unknown", "no_match"),
])
def test_resolve_ingredient(ingredient, expected, match_type):
    ingredient_lookup = {
        "milk": "Milk",
        "milk powder": "Milk",
        "rava": "Semolina",
        "sooji": "Semolina"
    }

    result = resolve_ingredient(ingredient, ingredient_lookup) 
    assert result["canonical_name"] == expected
    assert result["match_type"] == match_type
    assert result["input"] == ingredient

def test_build_ingredient_lookup():
    ingredient_kb = {
        "Milk": ["Milk powder", "Dried milk"],
        "Semolina": ["Rava", "Sooji"]
    }

    result = build_ingredient_lookup(ingredient_kb)

    expected = {
        "milk": "milk",
        "milk powder": "milk",
        "dried milk": "milk",
        "semolina": "semolina",
        "rava": "semolina",
        "sooji": "semolina"
    }

    assert result == expected

def test_build_ingredient_lookup_normalizes_names():
    ingredient_kb = {
        "  MILK  ": ["  MILK POWDER  ", "Dried   Milk"]
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result == {
        "milk": "milk",
        "milk powder": "milk",
        "dried milk": "milk"
    }

def test_build_ingredient_lookup_duplicate_alias_same_canonical():
    ingredient_kb = {
        "Milk": ["Milk powder", " MILK POWDER "]
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result == {
        "milk": "milk",
        "milk powder": "milk"
    }

def test_build_ingredient_lookup_raises_collision():
    ingredient_kb = {
        "Semolina": ["Rava"],
        "Wheat flour": ["Rava"]
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(ingredient_kb)

def test_build_ingredient_lookup_canonical_collision():
    ingredient_kb = {
        "Milk": ["Dairy milk"],
        " MILK ": ["Whole milk"]
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk"] == "milk"

def test_resolve_ingredient_canonical_match():
    ingredient_lookup = {
        "milk": "milk",
        "milk powder": "milk"
    }

    result = resolve_ingredient("Milk", ingredient_lookup)

    assert result == {
        "input": "Milk",
        "normalized": "milk",
        "canonical_name": "milk",
        "match_type": "exact_canonical"
    }

def test_resolve_ingredient_synonym_match():
    ingredient_lookup = {
        "milk": "milk",
        "milk powder": "milk"
    }

    result = resolve_ingredient("Milk powder", ingredient_lookup)

    assert result == {
        "input": "Milk powder",
        "normalized": "milk powder",
        "canonical_name": "milk",
        "match_type": "exact_synonym"
    }

def test_resolve_ingredient_unknown():
    ingredient_lookup = {
        "milk": "milk",
        "milk powder": "milk"
    }

    result = resolve_ingredient("Almond extract", ingredient_lookup)

    assert result == {
        "input": "Almond extract",
        "normalized": "almond extract",
        "canonical_name": "Unknown",
        "match_type": "no_match"
    }

def test_resolve_ingredient_normalization():
    ingredient_lookup = {
        "milk": "milk",
        "milk powder": "milk"
    }

    result = resolve_ingredient("  MILK   POWDER  ", ingredient_lookup)

    assert result["normalized"] == "milk powder"
    assert result["canonical_name"] == "milk"
    assert result["match_type"] == "exact_synonym"

@pytest.mark.parametrize("ingredient", [None, 123, [], {}])
def test_resolve_ingredient_invalid_input(ingredient):
    ingredient_lookup = {"milk": "milk"}

    with pytest.raises(TypeError):
        resolve_ingredient(ingredient, ingredient_lookup)

@pytest.mark.parametrize("text, expected", [
    ("Milk, Sugar, Salt", ["Milk", "Sugar", "Salt"]),
    (" Milk , Sugar ", ["Milk", "Sugar"]),
    ("Wheat flour (62%), Sugar",
     ["Wheat flour (62%)", "Sugar"]),
    ("Vegetable oil (palm oil, sunflower oil), Salt",
     ["Vegetable oil (palm oil, sunflower oil)", "Salt"]),
    ("Milk", ["Milk"]),
    ("A (B (C, D)), E", ["A (B (C, D))", "E"]),
])
def test_split_ingredient_list(text, expected):
    assert split_ingredient_list(text) == expected


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_ingredient_list(text):
    with pytest.raises(ValueError):
        split_ingredient_list(text)


@pytest.mark.parametrize("text", [None, 123, []])
def test_invalid_ingredient_list(text):
    with pytest.raises(TypeError):
        split_ingredient_list(text)

@pytest.mark.parametrize("ingredient, expected", [
    ("Whole Wheat Flour", ["whole", "wheat", "flour"]),
    ("MILK POWDER", ["milk", "powder"]),
    ("  Sugar   Syrup  ", ["sugar", "syrup"]),
    ("Milk", ["milk"]),
    ("Wheat Flour 62%", ["wheat", "flour", "62%"]),
    ("Vitamin B12", ["vitamin", "b12"]),
])
def test_tokenize_ingredient(ingredient, expected):
    assert tokenize_ingredient(ingredient) == expected

@pytest.mark.parametrize("ingredient", [
    "",
    " ",
    "   ",
    "\t",
    "\n",
])
def test_tokenize_empty_ingredient(ingredient):
    with pytest.raises(ValueError):
        tokenize_ingredient(ingredient)

@pytest.mark.parametrize("ingredient", [
    None,
    123,
    12.5,
    [],
    {},
])
def test_tokenize_invalid_ingredient(ingredient):
    with pytest.raises(TypeError):
        tokenize_ingredient(ingredient)

@pytest.mark.parametrize("words, expected", [
    (["Playing", "Played", "Studies", "Connected"],
     ["play", "play", "studi", "connect"]),
    (["MILK", "Powder"], ["milk", "powder"]),
    (["Running", "Runs"], ["run", "run"]),
    ([], []),
])
def test_stem_words(words, expected):
    assert stem_words(words) == expected