import pytest

from utils.label_pipeline import extract_ingredient_section

def test_normal_ingredient_section():
    text = """
    Product: Yogurt

    Ingredients: Whole milk, sugar, strawberry puree.

    Nutrition Facts:
    Calories: 120
    """

    result = extract_ingredient_section(text)

    assert result == "Whole milk, sugar, strawberry puree."

def test_lowercase_heading():
    result = extract_ingredient_section(
        "ingredients: milk, sugar, water"
    )

    assert result == "milk, sugar, water"

def test_no_ingredient_heading():
    result = extract_ingredient_section(
        "Product: Yogurt\nNutrition Facts:\nCalories: 120"
    )

    assert result is None

def test_empty_text():
    with pytest.raises(ValueError):
        extract_ingredient_section("")

def test_whitespace_text():
    with pytest.raises(ValueError):
        extract_ingredient_section("   ")

def test_invalid_type():
    with pytest.raises(TypeError):
        extract_ingredient_section(123)

def test_multiple_lines():
    text = """Ingredients: milk, sugar,
    strawberry puree, guar gum.

    Contains: Milk.
    """

    result = extract_ingredient_section(text)

    assert result == "milk, sugar,\n    strawberry puree, guar gum."

def test_no_subsequent_section():
    result = extract_ingredient_section(
        "Ingredients: milk, sugar, water"
    )

    assert result == "milk, sugar, water"