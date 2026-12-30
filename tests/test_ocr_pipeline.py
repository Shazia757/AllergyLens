
import cv2
import numpy as np
import pytest

from utils.ocr_processor import (
    load_image,
    preprocess_image,
    extract_text
)
from utils.label_pipeline import process_ocr_text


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


@pytest.fixture
def sample_image(tmp_path):
    image_path = tmp_path / "food_label.png"

    image = np.zeros((100, 100, 3), dtype=np.uint8)
    cv2.imwrite(str(image_path), image)

    return str(image_path)


def test_complete_ocr_to_ingredient_pipeline(
    sample_image,
    ingredient_lookup,
    monkeypatch
):
    expected_text = (
        "Product Name: Test Food\n"
        "Ingredients: milk, sugar, whey\n"
        "Nutrition Facts:\n"
        "Calories: 100"
    )

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        lambda *args, **kwargs: expected_text
    )

    image = load_image(sample_image)
    processed_image = preprocess_image(image)
    extracted_text = extract_text(processed_image)

    result = process_ocr_text(
        extracted_text,
        ingredient_lookup
    )

    assert result["status"] == "success"
    assert result["ingredient_section"] == "milk, sugar, whey"
    assert result["cleaned_ingredients"] == [
        "milk", "sugar", "whey"
    ]
    assert len(result["matches"]) == 3


def test_pipeline_handles_missing_ingredient_section(
    sample_image,
    ingredient_lookup,
    monkeypatch
):
    expected_text = (
        "Product Name: Test Food\n"
        "Nutrition Facts:\n"
        "Calories: 100"
    )

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        lambda *args, **kwargs: expected_text
    )

    image = load_image(sample_image)
    processed_image = preprocess_image(image)
    extracted_text = extract_text(processed_image)

    result = process_ocr_text(
        extracted_text,
        ingredient_lookup
    )

    assert result["status"] == "ingredient_section_not_found"
    assert result["matches"] == []
    assert result["cleaned_ingredients"] == []


def test_pipeline_handles_unknown_ingredient(
    sample_image,
    ingredient_lookup,
    monkeypatch
):
    expected_text = "Ingredients: milk, unknown ingredient"

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        lambda *args, **kwargs: expected_text
    )

    image = load_image(sample_image)
    processed_image = preprocess_image(image)
    extracted_text = extract_text(processed_image)

    result = process_ocr_text(
        extracted_text,
        ingredient_lookup
    )

    assert result["status"] == "success"
    assert len(result["matches"]) == 2
    assert result["matches"][1]["status"] == "unknown"


def test_pipeline_preserves_nested_ingredient_groups(
    sample_image,
    ingredient_lookup,
    monkeypatch
):
    expected_text = "Ingredients: milk, sugars (sugar, whey)"

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        lambda *args, **kwargs: expected_text
    )

    image = load_image(sample_image)
    processed_image = preprocess_image(image)
    extracted_text = extract_text(processed_image)

    result = process_ocr_text(
        extracted_text,
        ingredient_lookup
    )

    assert result["status"] == "success"
    assert result["ingredient_section"] == "milk, sugars (sugar, whey)"
    assert "milk" in result["cleaned_ingredients"]
