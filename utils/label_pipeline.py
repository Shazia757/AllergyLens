from utils.ingredient_processor import (
    split_ingredient_list,
    clean_ingredients,
    resolve_ingredient_with_fuzzy
)
import re

def process_ingredient_text(ingredient_text,ingredient_lookup):
    if not isinstance(ingredient_text,str):
        raise TypeError("Ingredient text must be a string")
    if not ingredient_text.strip():
        raise ValueError("Ingredient text cannot be empty")
    if not isinstance(ingredient_lookup,dict):
        raise TypeError("Ingredient lookup must be dictionary")
    raw_ingredients =split_ingredient_list(ingredient_text)

    cleaned_ingredients, duplicates = clean_ingredients(raw_ingredients)
    matches = []
    for ingredient in cleaned_ingredients:
        result = resolve_ingredient_with_fuzzy(
            ingredient,
            ingredient_lookup
        )
        matches.append(result)
    return {
        "raw_ingredients": raw_ingredients,
        "cleaned_ingredients": cleaned_ingredients,
        "duplicates": duplicates,
        "matches": matches
    }

def extract_ingredient_section(ocr_text):
    if not isinstance(ocr_text,str):
        raise TypeError("Text must be a string")
    if not ocr_text.strip():
        raise ValueError("Text cannot be empty")
    pattern = re.compile(
    r"^[ \t]*ingredients[ \t]*:[ \t]*(.*?)"
    r"(?=^[ \t]*(?:"
    r"nutrition[ \t]+facts|"
    r"nutrition[ \t]+information|"
    r"contains|"
    r"allergen[ \t]+information|"
    r"storage[ \t]+instructions"
    r")[ \t]*:|\Z)",
    re.IGNORECASE | re.MULTILINE | re.DOTALL
)

    match = pattern.search(ocr_text)

    if not match:
        return None

    ingredient_text = match.group(1).strip()

    return ingredient_text

def process_ocr_text(ocr_text, ingredient_lookup):
    if not isinstance(ocr_text, str):
        raise TypeError("OCR text must be a string")

    if not ocr_text.strip():
        raise ValueError("OCR text cannot be empty")

    if not isinstance(ingredient_lookup, dict):
        raise TypeError("Ingredient lookup must be a dictionary")

    ingredient_section = extract_ingredient_section(ocr_text)

    if ingredient_section is None or not ingredient_section.strip():
        return {
            "status": "ingredient_section_not_found",
            "ingredient_section": None,
            "raw_ingredients": [],
            "cleaned_ingredients": [],
            "duplicates": [],
            "matches": []
        }

    processing_result = process_ingredient_text(
        ingredient_section,
        ingredient_lookup
    )

    return {
        "status": "success",
        "ingredient_section": ingredient_section,
        **processing_result
    }
    
    