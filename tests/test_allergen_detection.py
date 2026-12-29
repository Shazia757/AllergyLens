import pytest

from learning.allergen_detection import detect_allergens


@pytest.fixture
def allergen_kb():
    return {
        "Milk": {
            "allergens": [
                {
                    "allergen": "Milk",
                    "relationship_type": "direct",
                    "verification_status": "verified",
                    "source_reference": "TEST-SOURCE-001"
                }
            ]
        },
        "Almond flour": {
            "allergens": [
                {
                    "allergen": "Tree nuts",
                    "relationship_type": "direct",
                    "verification_status": "pending",
                    "source_reference": "PLACEHOLDER"
                }
            ]
        },
        "Rice": {
            "allergens": []
        }
    }


def test_verified_allergen_match(allergen_kb):
    result = detect_allergens(
        ["Milk"],
        ["Milk"],
        allergen_kb
    )

    assert result == [
        {
            "ingredient": "Milk",
            "allergen": "Milk",
            "relationship_type": "direct",
            "status": "confirmed"
        }
    ]


def test_ingredient_without_allergens_returns_empty(allergen_kb):
    result = detect_allergens(
        ["Rice"],
        ["Milk"],
        allergen_kb
    )

    assert result == []


def test_unverified_relationship_is_ignored(allergen_kb):
    result = detect_allergens(
        ["Almond flour"],
        ["Tree nuts"],
        allergen_kb
    )

    assert result == []


def test_allergen_not_in_user_profile_returns_empty(allergen_kb):
    result = detect_allergens(
        ["Milk"],
        ["Peanuts"],
        allergen_kb
    )

    assert result == []


def test_unknown_ingredient_is_ignored(allergen_kb):
    result = detect_allergens(
        ["Unknown ingredient"],
        ["Milk"],
        allergen_kb
    )

    assert result == []

def test_rejects_non_string_ingredient():
    with pytest.raises(TypeError):
        detect_allergens([123], ["Milk"], {})


def test_rejects_non_string_user_allergen():
    with pytest.raises(TypeError):
        detect_allergens(["Milk"], [123], {})


def test_rejects_missing_allergens_field():
    with pytest.raises(ValueError):
        detect_allergens(
            ["Milk"],
            ["Milk"],
            {"Milk": {}}
        )


def test_rejects_invalid_allergen_records():
    with pytest.raises(ValueError):
        detect_allergens(
            ["Milk"],
            ["Milk"],
            {"Milk": {"allergens": ["Milk"]}}
        )