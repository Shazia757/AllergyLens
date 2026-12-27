from utils.ingredient_processor import split_ingredient_list,normalize_ingredient,resolve_ingredient_with_fuzzy

def extract_ingredients(text, ingredient_lookup):
    results=[]
    if not isinstance(text, str):
        raise TypeError("Text must be a string")

    if not text.strip():
        raise ValueError("Text cannot be empty")
    if not isinstance(ingredient_lookup, dict):
        raise TypeError("Ingredient lookup must be a dictionary")
    normalized= normalize_ingredient(text)
    split= split_ingredient_list(normalized)
    for ingredient in split:
     result=(resolve_ingredient_with_fuzzy(ingredient,ingredient_lookup))
     results.append(result)
    return results


 

    