import pytest
from utils.label_pipeline import process_ingredient_text,process_ocr_text


@pytest.fixture
def ingredient_lookup():
    return {
        "milk": {
            "canonical_name": "milk",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_source_001",
            "verification_status": "verified"
        },
        "sugar": {
            "canonical_name": "sugar",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_source_002",
            "verification_status": "verified"
        },
        "whey": {
            "canonical_name": "whey",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_source_003",
            "verification_status": "verified"
        }
    }

def test_process_normal_ingredients(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Sugar, Whey",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == ["Milk", "Sugar", "Whey"]
    assert result["cleaned_ingredients"] == ["milk", "sugar", "whey"]
    assert result["duplicates"] == []
    assert len(result["matches"]) == 3

def test_process_duplicate_ingredients(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Sugar, milk",
        ingredient_lookup
    )

    assert result["cleaned_ingredients"] == ["milk", "sugar"]
    assert result["duplicates"] == ["milk"]
    assert len(result["matches"]) == 2

def test_process_unknown_ingredient(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Xanthan gum",
        ingredient_lookup
    )

    unknown = result["matches"][1]

    assert unknown["status"] == "unknown"
    assert unknown["match_type"] == "no_match"

def test_fuzzy_candidate_needs_review(ingredient_lookup):
    result = process_ingredient_text(
        "Milkk",
        ingredient_lookup
    )

    match = result["matches"][0]

    assert match["match_type"] in ("fuzzy_candidate", "no_match")

    if match["match_type"] == "fuzzy_candidate":
        assert match["status"] in ("needs_review", "ambiguous")
        assert match["canonical_name"] is None

def test_invalid_ingredient_text_type(ingredient_lookup):
    with pytest.raises(TypeError):
        process_ingredient_text(123, ingredient_lookup)

def test_empty_ingredient_text(ingredient_lookup):
    with pytest.raises(ValueError):
        process_ingredient_text("", ingredient_lookup)

def test_whitespace_ingredient_text(ingredient_lookup):
    with pytest.raises(ValueError):
        process_ingredient_text("   ", ingredient_lookup)

def test_invalid_lookup_type():
    with pytest.raises(TypeError):
        process_ingredient_text("Milk, Sugar", [])

def test_empty_lookup_dictionary():
    result = process_ingredient_text("Milk, Sugar", {})

    assert len(result["matches"]) == 2

    for match in result["matches"]:
        assert match["status"] == "unknown"

def test_nested_parentheses(ingredient_lookup):
    result = process_ingredient_text(
        "Sugar (sucrose, glucose), Milk",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == [
        "Sugar (sucrose, glucose)",
        "Milk"
    ]



@pytest.fixture
def ingredient_lookup():
    return {
        "milk": {
            "canonical_name": "milk",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_001",
            "verification_status": "verified"
        },
        "sugar": {
            "canonical_name": "sugar",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_002",
            "verification_status": "verified"
        }
    }

def test_process_valid_ocr_text(ingredient_lookup):
    ocr_text = """
    Product Name: Strawberry Milk
    Ingredients: Milk, Sugar
    Nutrition Facts:
    Calories 120
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == "Milk, Sugar"
    assert result["cleaned_ingredients"] == ["milk", "sugar"]
    assert len(result["matches"]) == 2

def test_missing_ingredient_section(ingredient_lookup):
    ocr_text = """
    Product Name: Strawberry Milk
    Nutrition Facts:
    Calories 120
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "ingredient_section_not_found"
    assert result["ingredient_section"] is None
    assert result["matches"] == []

def test_lowercase_ingredient_heading(ingredient_lookup):
    ocr_text = "ingredients: Milk, Sugar\nNutrition Facts:"

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["cleaned_ingredients"] == ["milk", "sugar"]

def test_empty_ocr_text(ingredient_lookup):
    with pytest.raises(ValueError):
        process_ocr_text("", ingredient_lookup)

def test_invalid_ocr_type(ingredient_lookup):
    with pytest.raises(TypeError):
        process_ocr_text(123, ingredient_lookup)

def test_invalid_lookup_type():
    with pytest.raises(TypeError):
        process_ocr_text("Ingredients: Milk, Sugar", [])

def test_ingredient_section_at_end(ingredient_lookup):
    ocr_text = """
    Product Name: Strawberry Milk
    Ingredients: Milk, Sugar
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == "Milk, Sugar"

def test_output_keys(ingredient_lookup):
    ocr_text = "Ingredients: Milk, Sugar"

    result = process_ocr_text(ocr_text, ingredient_lookup)

    expected_keys = {
        "status",
        "ingredient_section",
        "raw_ingredients",
        "cleaned_ingredients",
        "duplicates",
        "matches"
    }

    assert set(result.keys()) == expected_keys

def test_nutrition_information_boundary(ingredient_lookup):
    ocr_text = """
    Ingredients: Milk, Sugar
    Nutrition Information:
    Energy 120 kcal
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["ingredient_section"] == "Milk, Sugar"

def test_allergen_information_boundary(ingredient_lookup):
    ocr_text = """
    Ingredients: Milk, Sugar
    Allergen Information:
    Contains milk.
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["ingredient_section"] == "Milk, Sugar"


def test_real_ocr_text_processing(ingredient_lookup):
    ocr_text = """
    Ingredients: Whole milk, sugar, strawberry puree,
    raspberry puree, water, milk protein concentrate,
    modified corn starch, natural flavour, guar gum.

    Nutrition Facts:
    Calories 150

    Contains: milk.
    """

    result = process_ocr_text(
        ocr_text,
        ingredient_lookup
    )

    assert result["status"] == "success"
    assert "Whole milk" in result["raw_ingredients"]
    assert "sugar" in result["cleaned_ingredients"]
    assert len(result["matches"]) > 0
