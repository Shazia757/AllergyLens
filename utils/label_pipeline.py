from utils.ingredient_processor import (
    split_ingredient_list,
    clean_ingredients,
    resolve_ingredient_with_fuzzy,
    parse_compound_ingredient,
    extract_ingredient_components
)
import re

def process_ingredient_text(ingredient_text, ingredient_lookup):

    if not isinstance(ingredient_text, str):
        raise TypeError("Ingredient text must be a string")

    if not ingredient_text.strip():
        raise ValueError("Ingredient text cannot be empty")

    if not isinstance(ingredient_lookup, dict):
        raise TypeError("Ingredient lookup must be dictionary")

    raw_ingredients = split_ingredient_list(ingredient_text)

    ingredient_details = []
    all_components = []

    for ingredient in raw_ingredients:

        parsed_result = parse_compound_ingredient(ingredient)

        components = extract_ingredient_components(
            parsed_result
        )

        declared_allergens_raw = parsed_result[
            "declared_allergens_raw"
        ]

        ingredient_details.append({
            "original_text": ingredient,
            "components": components,
            "declared_allergens_raw": declared_allergens_raw.copy(),
            "review_required": parsed_result["review_required"]
        })

        all_components.extend(components)

    cleaned_ingredients, duplicates = clean_ingredients(
        all_components
    )

    matches = []

    for ingredient in cleaned_ingredients:

        result = resolve_ingredient_with_fuzzy(
            ingredient,
            ingredient_lookup
        )

        matches.append(result)

    return {
        "raw_ingredients": raw_ingredients,
        "ingredient_details": ingredient_details,
        "cleaned_ingredients": cleaned_ingredients,
        "duplicates": duplicates,
        "matches": matches
    }

def extract_ingredient_section(ocr_text):

    if not isinstance(ocr_text, str):
        raise TypeError("Text must be a string")

    if not ocr_text.strip():
        raise ValueError("Text cannot be empty")

    heading_pattern = re.compile(
        r"^[ \t]*ingredients\b[ \t]*:?[ \t]*",
        re.IGNORECASE | re.MULTILINE
    )

    heading_match = heading_pattern.search(ocr_text)

    if heading_match is None:
        return None

    ingredient_text = ocr_text[heading_match.end():]

    boundary_pattern = re.compile(
        (
            r"^[ \t]*(?:nutrition[ \t]+facts|"
            r"nutrition[ \t]+information|"
            r"allergen[ \t]+information|"
            r"storage[ \t]+instructions|"
            r"preparation[ \t]+instructions|"
            r"directions)[ \t]*:?[ \t]*$"
            r"|^[ \t]*contains[ \t]*:.*$"
            r"|^[ \t]*for[ \t]+allergens?\b.*$"
        ),
        re.IGNORECASE | re.MULTILINE
    )

    boundary_match = boundary_pattern.search(ingredient_text)

    if boundary_match:
        ingredient_text = ingredient_text[:boundary_match.start()]

    ingredient_text = ingredient_text.strip()

    if not ingredient_text:
        return None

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
            "ingredient_details": [],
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