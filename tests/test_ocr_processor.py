import pytest
import numpy as np
import cv2
from unittest.mock import patch

from utils.ocr_processor import (load_image,
                                 preprocess_image,
                                 extract_text,
                                 extract_text_with_confidence)


def test_load_valid_image(tmp_path):
    image_path = tmp_path / "food_label.png"
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    cv2.imwrite(str(image_path), image)

    result = load_image(image_path)

    assert isinstance(result, np.ndarray)
    assert result.shape == (100, 100, 3)


def test_empty_path():
    with pytest.raises(ValueError):
        load_image("")


def test_whitespace_path():
    with pytest.raises(ValueError):
        load_image("   ")


def test_invalid_path_type():
    with pytest.raises(TypeError):
        load_image(123)


def test_nonexistent_file(tmp_path):
    image_path = tmp_path / "missing.png"

    with pytest.raises(FileNotFoundError):
        load_image(image_path)


def test_corrupted_image(tmp_path):
    image_path = tmp_path / "corrupted.png"
    image_path.write_text("This is not an image")

    with pytest.raises(ValueError):
        load_image(image_path)


def test_directory_instead_of_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path)

def test_preprocess_image_returns_grayscale():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = preprocess_image(image)

    assert isinstance(result, np.ndarray)
    assert result.shape == (200, 200)
    assert result.ndim == 2
    assert result.dtype == np.uint8

def test_preprocess_image_returns_numpy_array():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = preprocess_image(image)

    assert isinstance(result, np.ndarray)


def test_preprocess_image_preserves_aspect_ratio():
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = preprocess_image(image)

    assert result.shape == (400, 600)
    assert result.shape[1] / result.shape[0] == 300 / 200
    
def test_extract_text_returns_string(monkeypatch):
    image = np.zeros((100, 100), dtype=np.uint8)

    def mock_ocr(image, lang,config):
        return "Ingredients: Milk, Sugar"

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        mock_ocr
    )

    result = extract_text(image)

    assert isinstance(result, str)
    assert result == "Ingredients: Milk, Sugar"


def test_extract_text_with_malayalam(monkeypatch):
    image = np.zeros((100, 100), dtype=np.uint8)

    def mock_ocr(image, lang,config):
        assert lang == "mal"
        return "മലയാളം"

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        mock_ocr
    )

    result = extract_text(image, "mal")

    assert result == "മലയാളം"


def test_extract_text_with_both_languages(monkeypatch):
    image = np.zeros((100, 100), dtype=np.uint8)

    def mock_ocr(image, lang,config):
        assert lang == "eng+mal"
        return "Ingredients"

    monkeypatch.setattr(
        "utils.ocr_processor.pytesseract.image_to_string",
        mock_ocr
    )

    assert extract_text(image, "eng+mal") == "Ingredients"


def test_extract_text_rejects_none():
    with pytest.raises(TypeError):
        extract_text(None)


def test_extract_text_rejects_invalid_image():
    with pytest.raises(TypeError):
        extract_text("image.png")


def test_extract_text_rejects_empty_image():
    image = np.array([])

    with pytest.raises(ValueError):
        extract_text(image)


def test_extract_text_rejects_unsupported_language():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_text(image, "fra")


def test_extract_text_rejects_empty_language():
    image = np.zeros((100, 100), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_text(image, "")

def test_preprocess_image_upscales_dimensions():
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    result = preprocess_image(image)

    assert result.shape == (400, 600)

@patch("utils.ocr_processor.pytesseract.image_to_data")

def test_extract_text_with_confidence(mock_ocr):

    mock_ocr.return_value = {
        "text": ["Ingredients:", "Milk", ""],
        "conf": ["95", "90", "-1"],
        "left": [10, 100, 0],
        "top": [20, 30, 0],
        "width": [80, 40, 0],
        "height": [15, 20, 0],
        "block_num": [1, 1, 1],
"par_num": [1, 1, 1],
"line_num": [1, 1, 2],
    }

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = extract_text_with_confidence(image)

    assert result["text"] == "Ingredients: Milk"
    assert len(result["words"]) == 2
    assert result["words"][1]["text"] == "Milk"
    assert result["words"][1]["confidence"] == 90.0

def test_invalid_image_type():
    with pytest.raises(TypeError):
        extract_text_with_confidence("image.jpg")

def test_extract_text_rejects_empty_image():
    image = np.array([])

    with pytest.raises(ValueError):
        extract_text(image)

def test_unsupported_language():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_text_with_confidence(image, language="fra")

@patch("utils.ocr_processor.pytesseract.image_to_data")
def test_empty_ocr_output(mock_ocr):

    mock_ocr.return_value = {
        "text": ["", "", ""],
        "conf": ["-1", "-1", "-1"],
        "left": [0, 0, 0],
        "top": [0, 0, 0],
        "width": [0, 0, 0],
        "height": [0, 0, 0],
        "block_num": [1, 1, 1],
"par_num": [1, 1, 1],
"line_num": [1, 1, 2],
    }

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = extract_text_with_confidence(image)

    assert result["text"] == ""
    assert result["words"] == []

@patch("utils.ocr_processor.pytesseract.image_to_data")
def test_negative_confidence_is_ignored(mock_ocr):

    mock_ocr.return_value = {
        "text": ["Milk", "Unknown"],
        "conf": ["95", "-1"],
        "left": [10, 0],
        "top": [20, 0],
        "width": [40, 0],
        "height": [15, 0],
        "block_num": [1, 1, 1],
"par_num": [1, 1, 1],
"line_num": [1, 1, 2],
    }

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = extract_text_with_confidence(image)

    assert len(result["words"]) == 1
    assert result["words"][0]["text"] == "Milk"

def mock_ocr_data():
    return {
        "text": ["Milk", "Sugar", "Unknown", ""],
        "conf": ["90", "40", "60", "-1"],
        "left": [10, 20, 30, 40],
        "top": [10, 20, 30, 40],
        "width": [50, 60, 70, 80],
        "height": [15, 15, 15, 15],
        "block_num": [1, 1, 1],
"par_num": [1, 1, 1],
"line_num": [1, 1, 2],
    }

@patch("utils.ocr_processor.pytesseract.image_to_data")
def test_confidence_flags(mock_ocr):
    mock_ocr.return_value = mock_ocr_data()

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = extract_text_with_confidence(image)

    assert result["words"][0]["needs_review"] is False
    assert result["words"][1]["needs_review"] is True
    assert result["words"][2]["needs_review"] is False

@patch("utils.ocr_processor.pytesseract.image_to_data")
def test_low_confidence_word_retained(mock_ocr):
    mock_ocr.return_value = mock_ocr_data()

    image = np.zeros((100, 100, 3), dtype=np.uint8)

    result = extract_text_with_confidence(image)

    assert "Sugar" in result["text"]
    assert len(result["words"]) == 3

@pytest.mark.parametrize("threshold", [-1, 101])
def test_invalid_threshold(threshold):
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(ValueError):
        extract_text_with_confidence(
            image,
            confidence_threshold=threshold
        )

def test_string_threshold():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(TypeError):
        extract_text_with_confidence(
            image,
            confidence_threshold="60"
        )

def test_boolean_threshold():
    image = np.zeros((100, 100, 3), dtype=np.uint8)

    with pytest.raises(TypeError):
        extract_text_with_confidence(
            image,
            confidence_threshold=True
        )

def test_invalid_image():
    with pytest.raises(TypeError):
        extract_text_with_confidence("invalid")

def test_extract_text_with_confidence_rejects_empty_image():
    image = np.array([])

    with pytest.raises(ValueError):
        extract_text_with_confidence(image)