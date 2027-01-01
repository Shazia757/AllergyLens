import pytest
from utils.label_pipeline import process_ingredient_text,process_ocr_text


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
        },
        "whey": {
            "canonical_name": "whey",
            "language_code": "en",
            "synonym_type": "canonical",
            "source_reference": "test_003",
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
        "ingredient_details",
        "cleaned_ingredients",
        "duplicates",
        "matches"
    }

    assert set(result.keys()) == expected_keys

def test_missing_section_has_empty_ingredient_details(ingredient_lookup):
    result = process_ocr_text(
        "Product Name: Strawberry Milk\nNutrition Facts:",
        ingredient_lookup
    )

    assert result["status"] == "ingredient_section_not_found"
    assert result["ingredient_details"] == []

def test_duplicate_components_from_compound_ingredients(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Milk (contains Milk), Sugar",
        ingredient_lookup
    )

    assert result["cleaned_ingredients"] == [
        "milk",
        "sugar"
    ]

    assert result["duplicates"] == ["milk"]

    assert len(result["ingredient_details"]) == 3


def test_declarations_preserved_when_components_are_duplicates(
    ingredient_lookup
):
    result = process_ingredient_text(
        "Milk (contains Milk), Milk (contains Milk)",
        ingredient_lookup
    )

    assert result["cleaned_ingredients"] == ["milk"]

    assert len(result["ingredient_details"]) == 2

    assert result["ingredient_details"][0][
        "declared_allergens_raw"
    ] == ["Milk"]

    assert result["ingredient_details"][1][
        "declared_allergens_raw"
    ] == ["Milk"]


def test_ingredient_with_nested_non_allergen_parentheses(
    ingredient_lookup
):
    result = process_ingredient_text(
        "Milk (Milk solids (Milk powder)), Sugar",
        ingredient_lookup
    )

    assert result["ingredient_details"][0]["components"] == [
        "Milk (Milk solids (Milk powder))"
    ]

    assert result["ingredient_details"][0][
        "declared_allergens_raw"
    ] == []


def test_multiple_compound_ingredients_preserve_declarations(
    ingredient_lookup
):
    result = process_ingredient_text(
        "Whey (contains Milk), "
        "Sugar, "
        "Milk Powder (contains Milk (from Milk)), "
        "Milk",
        ingredient_lookup
    )

    assert result["ingredient_details"][0][
        "declared_allergens_raw"
    ] == ["Milk"]

    assert result["ingredient_details"][1][
        "declared_allergens_raw"
    ] == []

    assert result["ingredient_details"][2][
        "declared_allergens_raw"
    ] == ["Milk"]

    assert result["cleaned_ingredients"] == [
        "whey",
        "sugar",
        "milk powder",
        "milk"
    ]

def test_review_required_propagates_for_explicit_allergen_declaration():
    result = process_ingredient_text(
        "Wheat Flour (contains Gluten)",
        {}
    )

    assert result["ingredient_details"][0]["review_required"] is True
    assert result["ingredient_details"][0]["declared_allergens_raw"] == [
        "Gluten"
    ]


def test_review_required_false_without_allergen_declaration():
    result = process_ingredient_text(
        "Water, Sugar",
        {}
    )

    assert result["ingredient_details"][0]["review_required"] is False
    assert result["ingredient_details"][1]["review_required"] is False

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

def test_ingredients_heading_without_colon(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Prawns, Wheatflour, Water
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == "Prawns, Wheatflour, Water"


def test_ingredients_heading_with_colon(ingredient_lookup):
    ocr_text = """
    INGREDIENTS: Milk, Sugar
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == "Milk, Sugar"


def test_multiline_ingredients_without_colon(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Milk, Sugar,
    Whey, Water
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert "Milk, Sugar" in result["ingredient_section"]
    assert "Whey, Water" in result["ingredient_section"]


def test_contains_boundary_without_colon(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Milk, Sugar
    Contains: milk
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["ingredient_section"] == "Milk, Sugar"

def test_contains_gluten_inside_ingredient_section(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Wheatflour contains Gluten
    Malted Wheatflakes (contain Gluten)
    Wheat Bran (contains Gluten)
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert "Wheatflour contains Gluten" in result["ingredient_section"]
    assert "Malted Wheatflakes" in result["ingredient_section"]
    assert "Wheat Bran (contains Gluten)" in result["ingredient_section"]


def test_for_allergens_statement_is_excluded(ingredient_lookup):
    ocr_text = (
        "INGREDIENTS Milk, Sugar\n"
        "For allergens see ingredients in bold) 7"
    )

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == "Milk, Sugar"
    assert result["raw_ingredients"] == ["Milk", "Sugar"]

def test_nutrition_facts_boundary_without_colon(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Milk, Sugar
    Nutrition Facts
    Calories 120
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["ingredient_section"] == "Milk, Sugar"


def test_internal_colon_preserved(ingredient_lookup):
    ocr_text = """
    INGREDIENTS Milk, Sugar, Emulsifier: E471
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "success"
    assert result["ingredient_section"] == (
        "Milk, Sugar, Emulsifier: E471"
    )


def test_empty_ingredient_heading(ingredient_lookup):
    ocr_text = """
    INGREDIENTS:
    Nutrition Facts:
    Calories 120
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "ingredient_section_not_found"
    assert result["ingredient_section"] is None


def test_missing_ingredient_heading_returns_none(ingredient_lookup):
    ocr_text = """
    Milk, Sugar, Whey
    Nutrition Facts:
    Calories 120
    """

    result = process_ocr_text(ocr_text, ingredient_lookup)

    assert result["status"] == "ingredient_section_not_found"
    assert result["ingredient_section"] is None

def test_process_simple_ingredient_without_declaration(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Sugar",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == ["Milk", "Sugar"]

    assert result["cleaned_ingredients"] == [
        "milk",
        "sugar"
    ]

    details = result["ingredient_details"]

    assert details[0]["original_text"] == "Milk"
    assert details[0]["components"] == ["Milk"]
    assert details[0]["declared_allergens_raw"] == []

    assert details[1]["original_text"] == "Sugar"
    assert details[1]["components"] == ["Sugar"]
    assert details[1]["declared_allergens_raw"] == []


def test_process_ingredient_with_contains_declaration(ingredient_lookup):
    result = process_ingredient_text(
        "Milk (contains Milk), Sugar",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == [
        "Milk (contains Milk)",
        "Sugar"
    ]

    assert result["cleaned_ingredients"] == [
        "milk",
        "sugar"
    ]

    details = result["ingredient_details"]

    assert details[0]["components"] == ["Milk"]
    assert details[0]["declared_allergens_raw"] == ["Milk"]
    assert details[0]["review_required"] is True

    assert details[1]["components"] == ["Sugar"]
    assert details[1]["declared_allergens_raw"] == []


def test_process_nested_allergen_declaration(ingredient_lookup):
    result = process_ingredient_text(
        "Milk Powder (contains Milk (from Milk)), Sugar",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == [
        "Milk Powder (contains Milk (from Milk))",
        "Sugar"
    ]

    details = result["ingredient_details"]

    assert details[0]["components"] == ["Milk Powder"]

    assert details[0]["declared_allergens_raw"] == [
        "Milk"
    ]

    assert details[0]["review_required"] is True

    assert details[1]["components"] == ["Sugar"]


def test_process_multiple_allergens_in_one_declaration(ingredient_lookup):
    result = process_ingredient_text(
        "Milk Powder (contains Milk, Soy), Sugar",
        ingredient_lookup
    )

    details = result["ingredient_details"]

    assert details[0]["components"] == ["Milk Powder"]

    assert details[0]["declared_allergens_raw"] == [
        "Milk, Soy"
    ]

    assert details[0]["review_required"] is True

    assert details[1]["components"] == ["Sugar"]


def test_process_multiple_ingredients_with_different_declarations(
    ingredient_lookup
):
    result = process_ingredient_text(
        "Milk, Sugar, Whey (contains Milk), "
        "Milk Powder (contains Milk (from Milk))",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == [
        "Milk",
        "Sugar",
        "Whey (contains Milk)",
        "Milk Powder (contains Milk (from Milk))"
    ]

    details = result["ingredient_details"]

    assert details[0]["components"] == ["Milk"]
    assert details[0]["declared_allergens_raw"] == []

    assert details[1]["components"] == ["Sugar"]
    assert details[1]["declared_allergens_raw"] == []

    assert details[2]["components"] == ["Whey"]
    assert details[2]["declared_allergens_raw"] == ["Milk"]

    assert details[3]["components"] == ["Milk Powder"]
    assert details[3]["declared_allergens_raw"] == ["Milk"]

    assert result["cleaned_ingredients"] == [
        "milk",
        "sugar",
        "whey",
        "milk powder"
    ]


def test_preserve_original_compound_ingredient_text(ingredient_lookup):
    original = "Whey (contains Milk)"

    result = process_ingredient_text(
        original,
        ingredient_lookup
    )

    details = result["ingredient_details"]

    assert details[0]["original_text"] == original

    assert result["raw_ingredients"][0] == original

    assert details[0]["components"] == ["Whey"]


def test_preserve_legitimate_parenthetical_ingredient_information(
    ingredient_lookup
):
    result = process_ingredient_text(
        "Sugar, Milk (Calcium Carbonate)",
        ingredient_lookup
    )

    details = result["ingredient_details"]

    assert details[1]["components"] == [
        "Milk (Calcium Carbonate)"
    ]

    assert details[1]["declared_allergens_raw"] == []


def test_compound_ingredient_review_flag(ingredient_lookup):
    result = process_ingredient_text(
        "Milk (contains Milk), Sugar",
        ingredient_lookup
    )

    details = result["ingredient_details"]

    assert details[0]["review_required"] is True

    assert details[1]["declared_allergens_raw"] == []


def test_normal_pipeline_output_is_preserved(ingredient_lookup):
    result = process_ingredient_text(
        "Milk, Sugar, Whey",
        ingredient_lookup
    )

    assert result["raw_ingredients"] == [
        "Milk",
        "Sugar",
        "Whey"
    ]

    assert result["cleaned_ingredients"] == [
        "milk",
        "sugar",
        "whey"
    ]

    assert result["duplicates"] == []

    assert len(result["matches"]) == 3