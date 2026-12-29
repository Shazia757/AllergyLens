ALLERGEN_KB = {
    "Milk": {
        "allergens": [
            {
                "allergen": "Milk",
                "relationship_type": "direct",
                "verification_status": "verified",
                "source_reference": "PLACEHOLDER"
            }
        ]
    }
}

def detect_allergens(ingredients, user_allergens, allergen_kb):

    if not isinstance(ingredients, list):
        raise TypeError("Ingredients must be a list")

    if not isinstance(user_allergens, list):
        raise TypeError("User allergens must be a list")

    if not isinstance(allergen_kb, dict):
        raise TypeError("Allergen KB must be a dictionary")

    # Validate ingredient elements
    for ingredient in ingredients:
        if not isinstance(ingredient, str):
            raise TypeError("Each ingredient must be a string")

    # Validate user allergen elements
    for allergen in user_allergens:
        if not isinstance(allergen, str):
            raise TypeError("Each user allergen must be a string")

    results = []

    for ingredient in ingredients:

        if ingredient not in allergen_kb:
            continue

        ingredient_record = allergen_kb[ingredient]

        # Validate ingredient knowledge-base record
        if not isinstance(ingredient_record, dict):
            raise ValueError("Ingredient record must be a dictionary")

        if "allergens" not in ingredient_record:
            raise ValueError("Ingredient record is missing allergens")

        records = ingredient_record["allergens"]

        if not isinstance(records, list):
            raise ValueError("Allergens must be a list")

        for record in records:

            if not isinstance(record, dict):
                raise ValueError("Each allergen record must be a dictionary")

            required_fields = [
                "allergen",
                "relationship_type",
                "verification_status"
            ]

            for field in required_fields:
                if field not in record:
                    raise ValueError(f"Missing field: {field}")

                if not isinstance(record[field], str):
                    raise ValueError(f"{field} must be a string")

            if record["verification_status"] != "verified":
                continue

            if record["allergen"] in user_allergens:
                results.append({
                    "ingredient": ingredient,
                    "allergen": record["allergen"],
                    "relationship_type": record["relationship_type"],
                    "status": "confirmed"
                })

    return results