import pytest
from utils.ingredient_processor import (parse_compound_ingredient,
                                        extract_ingredient_components)

def test_parse_ingredient_without_parentheses():
    result = parse_compound_ingredient("Water")

    assert result["original_text"] == "Water"
    assert result["parent_ingredient"] == "Water"
    assert result["declared_allergens"] == []
    assert result["parenthetical_groups"] == []
    assert result["review_required"] is False

def test_parse_ingredient_with_parenthetical_group():
    result = parse_compound_ingredient(
        "Wheatflour (Wheat, Calcium Carbonate)"
    )

    assert result["parent_ingredient"] == "Wheatflour"
    assert result["parenthetical_groups"] == [
        "Wheat, Calcium Carbonate"
    ]

def test_parse_ingredient_with_contains_declaration():
    result = parse_compound_ingredient(
        "Wheatflour contains Gluten"
    )

    assert result["parent_ingredient"] == "Wheatflour"
    assert result["declared_allergens"] == ["gluten"]


def test_parse_ingredient_with_contains_and_components():
    result = parse_compound_ingredient(
        "Wheatflour contains Gluten "
        "(with Wheatflour, Calcium Carbonate, Iron)"
    )

    assert result["parent_ingredient"] == "Wheatflour"
    assert result["declared_allergens"] == ["gluten"]
    assert result["parenthetical_groups"] == [
        "with Wheatflour, Calcium Carbonate, Iron"
    ]

def test_parse_ingredient_with_nested_parentheses():
    result = parse_compound_ingredient(
        "Yeast (Yeast (Vitamin D Yeast))"
    )

    assert result["parent_ingredient"] == "Yeast"
    assert result["parenthetical_groups"] == [
        "Yeast (Vitamin D Yeast)"
    ]

def test_parse_ingredient_with_multiple_parenthetical_groups():
    result = parse_compound_ingredient(
        "Flour (Wheat) (Calcium Carbonate)"
    )

    assert result["parent_ingredient"] == "Flour"
    assert result["parenthetical_groups"] == [
        "Wheat",
        "Calcium Carbonate"
    ]

def test_parse_multiple_declared_allergens():
    result = parse_compound_ingredient(
        "Product contains Wheat, Milk, Soy"
    )

    assert result["declared_allergens"] == [
        "wheat",
        "milk",
        "soy"
    ]

def test_parse_ingredient_with_newlines():
    result = parse_compound_ingredient(
        "Wheatflour\ncontains Gluten "
        "(with Wheatflour,\nCalcium Carbonate)"
    )

    assert result["original_text"] == (
        "Wheatflour contains Gluten "
        "(with Wheatflour, Calcium Carbonate)"
    )

    assert result["parent_ingredient"] == "Wheatflour"
    assert result["declared_allergens"] == ["gluten"]

@pytest.mark.parametrize(
    "ingredient",
    ["", "   ", "\n\t"]
)
def test_parse_compound_ingredient_rejects_empty_input(
    ingredient
):
    with pytest.raises(ValueError):
        parse_compound_ingredient(ingredient)

def test_simple_ingredient_does_not_require_declaration_review():
    result = parse_compound_ingredient("Milk")

    assert result["review_required"] is False


def test_allergen_declaration_requires_review():
    result = parse_compound_ingredient(
        "Whey (contains Milk)"
    )

    assert result["review_required"] is True


def test_nested_allergen_declaration_requires_review():
    result = parse_compound_ingredient(
        "Milk Powder (contains Milk (from Milk))"
    )

    assert result["review_required"] is True


def test_legitimate_parentheses_do_not_require_declaration_review():
    result = parse_compound_ingredient(
        "Milk (Calcium Carbonate)"
    )

    assert result["review_required"] is False


def test_multiple_declarations_require_review():
    result = parse_compound_ingredient(
        "Product (contains Milk) (contains Soy)"
    )

    assert result["review_required"] is True

@pytest.mark.parametrize(
    "ingredient",
    [None, 123, [], {}, True]
)
def test_parse_compound_ingredient_rejects_non_strings(
    ingredient
):
    with pytest.raises(TypeError):
        parse_compound_ingredient(ingredient)

def test_parse_ingredient_with_unmatched_opening_parenthesis():
    with pytest.raises(ValueError):
        parse_compound_ingredient(
            "Wheatflour (Wheat, Calcium Carbonate"
        )


def test_parse_ingredient_with_unmatched_closing_parenthesis():
    with pytest.raises(ValueError):
        parse_compound_ingredient(
            "Wheatflour Wheat)"
        )

def test_parse_contains_declaration_case_insensitive():
    result = parse_compound_ingredient(
        "Product CONTAINS Milk"
    )

    assert result["declared_allergens"] == ["milk"]

def test_parse_contains_declaration_inside_parentheses():
    result = parse_compound_ingredient(
        "Wheat Bran (contains Gluten)"
    )

    assert result["declared_allergens"] == ["gluten"]

def test_parse_multiple_parenthetical_declarations():
    result = parse_compound_ingredient(
        "Product (contains Milk) (contains Soy)"
    )

    assert result["declared_allergens"] == ["milk", "soy"]

def test_parse_contains_with_trailing_text():
    result = parse_compound_ingredient(
        "Product contains Milk followed by other text"
    )

    assert result["declared_allergens"] == [
        "milk followed by other text"
    ]

def test_parse_returns_raw_allergen_declaration_field():
    result = parse_compound_ingredient(
        "Wheat Bran (contains Gluten)"
    )

    assert "declared_allergens_raw" in result
    assert result["declared_allergens_raw"] == ["Gluten"]

def test_raw_declaration_preserves_original_case():
    result = parse_compound_ingredient(
        "Wheat Bran (contains Gluten)"
    )

    assert result["declared_allergens_raw"] == ["Gluten"]


def test_raw_declaration_supports_multiple_declarations():
    result = parse_compound_ingredient(
        "Product (contains Milk) (contains Soy)"
    )

    assert result["declared_allergens_raw"] == [
        "Milk",
        "Soy"
    ]


def test_raw_declaration_preserves_trailing_text():
    result = parse_compound_ingredient(
        "Product contains Milk followed by other text"
    )

    assert result["declared_allergens_raw"] == [
        "Milk followed by other text"
    ]

def test_extract_simple_ingredients():

    parsed = parse_compound_ingredient(
        "Wheat Flour, Sugar, Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour",
        "Sugar",
        "Salt"
    ]


def test_extract_ingredients_with_allergen_declaration():

    parsed = parse_compound_ingredient(
        "Wheat Flour (contains Gluten), Sugar, Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour",
        "Sugar",
        "Salt"
    ]


def test_extract_nested_parenthetical_ingredients():

    parsed = parse_compound_ingredient(
        "Wheat Flour (Calcium Carbonate, Iron), Sugar"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour (Calcium Carbonate, Iron)",
        "Sugar"
    ]


def test_extract_multiple_allergen_declarations():

    parsed = parse_compound_ingredient(
        "Product (contains Milk), Sugar, "
        "(contains Soy), Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Product",
        "Sugar",
        "Salt"
    ]


def test_extract_preserves_original_capitalization():

    parsed = parse_compound_ingredient(
        "WHEAT FLOUR, Brown Sugar"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "WHEAT FLOUR",
        "Brown Sugar"
    ]


def test_extract_preserves_nested_parentheses():

    parsed = parse_compound_ingredient(
        "Yeast (Yeast (Vitamin D Yeast)), Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Yeast (Yeast (Vitamin D Yeast))",
        "Salt"
    ]


def test_extract_handles_extra_whitespace():

    parsed = parse_compound_ingredient(
        "Wheat Flour,    Sugar,   Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour",
        "Sugar",
        "Salt"
    ]


def test_extract_rejects_non_dictionary():

    with pytest.raises(TypeError):
        extract_ingredient_components("Wheat Flour")


def test_extract_rejects_missing_fields():

    with pytest.raises(ValueError):
        extract_ingredient_components({
            "original_text": "Wheat Flour"
        })


def test_extract_rejects_invalid_original_text():

    parsed = parse_compound_ingredient("Wheat Flour")

    parsed["original_text"] = None

    with pytest.raises(TypeError):
        extract_ingredient_components(parsed)


def test_extract_rejects_invalid_declaration_list():

    parsed = parse_compound_ingredient("Wheat Flour")

    parsed["declared_allergens_raw"] = "Gluten"

    with pytest.raises(TypeError):
        extract_ingredient_components(parsed)


def test_extract_rejects_invalid_declaration_item():

    parsed = parse_compound_ingredient("Wheat Flour")

    parsed["declared_allergens_raw"] = [123]

    with pytest.raises(TypeError):
        extract_ingredient_components(parsed)

def test_extract_nested_allergen_declaration():
    parsed = parse_compound_ingredient(
        "Wheat Flour (contains Gluten (from Wheat)), Sugar"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour",
        "Sugar"
    ]

def test_extract_nested_allergen_declaration():
    parsed = parse_compound_ingredient(
        "Wheat Flour (contains Gluten (from Wheat)), Sugar"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour",
        "Sugar"
    ]


def test_extract_nested_ingredient_and_allergen_declaration():
    parsed = parse_compound_ingredient(
        "Wheat Flour (Calcium Carbonate), "
        "Sugar (contains Milk (from Milk Powder)), Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour (Calcium Carbonate)",
        "Sugar",
        "Salt"
    ]


def test_extract_preserves_nested_non_allergen_groups():
    parsed = parse_compound_ingredient(
        "Yeast (Yeast (Vitamin D Yeast)), Sugar"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Yeast (Yeast (Vitamin D Yeast))",
        "Sugar"
    ]


def test_extract_multiple_nested_allergen_declarations():
    parsed = parse_compound_ingredient(
        "Product (contains Milk (from Milk Powder)), "
        "Sugar (contains Soy (from Soybean)), Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Product",
        "Sugar",
        "Salt"
    ]

def test_extract_nested_ingredient_and_allergen_declaration():
    parsed = parse_compound_ingredient(
        "Wheat Flour (Calcium Carbonate), "
        "Sugar (contains Milk (from Milk Powder)), Salt"
    )

    result = extract_ingredient_components(parsed)

    assert result == [
        "Wheat Flour (Calcium Carbonate)",
        "Sugar",
        "Salt"
    ]
