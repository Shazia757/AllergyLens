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

    assert result == {
          "detected_allergens": [
            {
                "ingredient": "Milk",
                "allergen": "Milk",
                "relationship_type": "direct",
                "source_reference": "TEST-SOURCE-001",
                "status": "confirmed"
            }
        ],
        "unverified_relationships": [],
        "unknown_ingredients": [],
        "no_recorded_relationships": [],
        "review_required": False
        }

def test_ingredient_without_allergen_records_requires_review(allergen_kb):
    result = detect_allergens(["Rice"], ["Milk"], allergen_kb)

    assert result["no_recorded_relationships"] == ["Rice"]
    assert result["review_required"] is True


def test_unverified_relationship_requires_review(allergen_kb):
    result = detect_allergens(
        ["Almond flour"],
        ["Tree nuts"],
        allergen_kb
    )

    assert result["unverified_relationships"] == [
        {
            "ingredient": "Almond flour",
            "allergen": "Tree nuts",
            "relationship_type": "direct",
            "source_reference": "PLACEHOLDER",
            "status": "needs_review"
        }
    ]
    assert result["detected_allergens"] == []
    assert result["review_required"] is True


def test_allergen_not_in_user_profile_is_not_detected(allergen_kb):
    result = detect_allergens(["Milk"], ["Peanuts"], allergen_kb)

    assert result["detected_allergens"] == []
    assert result["unverified_relationships"] == []
    assert result["review_required"] is False


def test_unknown_ingredient_requires_review(allergen_kb):
    result = detect_allergens(
        ["Unknown ingredient"],
        ["Milk"],
        allergen_kb
    )

    assert result["unknown_ingredients"] == ["Unknown ingredient"]
    assert result["review_required"] is True

def test_rejects_non_string_ingredient():
    with pytest.raises(TypeError):
        detect_allergens([123], ["Milk"], {})

def test_rejects_non_string_user_allergen():
    with pytest.raises(TypeError):
        detect_allergens(["Milk"], [123], {})

def test_duplicate_ingredients_do_not_duplicate_results(allergen_kb):
    result = detect_allergens(
        ["Milk", "Milk"],
        ["Milk"],
        allergen_kb
    )

    assert len(result["detected_allergens"]) == 1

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

def test_duplicate_allergen_relationships_do_not_duplicate_results(allergen_kb):

    allergen_kb["Milk"]["allergens"].append(
        allergen_kb["Milk"]["allergens"][0].copy()
    )

    result = detect_allergens(
        ["Milk"],
        ["Milk"],
        allergen_kb
    )

    assert len(result["detected_allergens"]) == 1

def test_accepts_verified_status(allergen_kb):
    result = detect_allergens(
        ["Milk"],
        ["Milk"],
        allergen_kb
    )

    assert len(result["detected_allergens"]) == 1


def test_accepts_pending_status(allergen_kb):
    result = detect_allergens(
        ["Almond flour"],
        ["Tree nuts"],
        allergen_kb
    )

    assert len(result["unverified_relationships"]) == 1


@pytest.mark.parametrize(
    "invalid_status",
    ["rejected", "unknown", "verifed", "VERIFIED ", "approved"]
)
def test_rejects_invalid_verification_status(allergen_kb, invalid_status):

    allergen_kb["Milk"]["allergens"][0]["verification_status"] = invalid_status

    with pytest.raises(ValueError, match="Invalid verification status"):
        detect_allergens(
            ["Milk"],
            ["Milk"],
            allergen_kb
        )


def test_rejects_empty_verification_status(allergen_kb):

    allergen_kb["Milk"]["allergens"][0]["verification_status"] = ""

    with pytest.raises(ValueError, match="verification_status cannot be empty"):
        detect_allergens(
            ["Milk"],
            ["Milk"],
            allergen_kb
        )