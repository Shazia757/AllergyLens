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

    # Step 1: Validate ingredient inputs.
    for ingredient in ingredients:
        if not isinstance(ingredient, str):
            raise TypeError("Each ingredient must be a string")

        if not ingredient.strip():
            raise ValueError("Ingredient cannot be empty")

    # Step 2: Validate user allergen inputs.
    for allergen in user_allergens:
        if not isinstance(allergen, str):
            raise TypeError("Each user allergen must be a string")

        if not allergen.strip():
            raise ValueError("User allergen cannot be empty")

    # Step 3: Initialize results.
    results = {
        "detected_allergens": [],
        "unverified_relationships": [],
        "unknown_ingredients": [],
        "no_recorded_relationships": [],
        "review_required": False
    }

    user_allergen_set = {
        allergen.strip().casefold()
        for allergen in user_allergens
    }

    seen_ingredients = set()
    seen_relationships = set()

    # Step 4: Process ingredients.
    for ingredient in ingredients:

        ingredient_key = ingredient.strip().casefold()

        if ingredient_key in seen_ingredients:
            continue

        seen_ingredients.add(ingredient_key)

        if ingredient not in allergen_kb:
            results["unknown_ingredients"].append(ingredient)
            results["review_required"] = True
            continue

        ingredient_record = allergen_kb[ingredient]

        if not isinstance(ingredient_record, dict):
            raise ValueError("Ingredient record must be a dictionary")

        if "allergens" not in ingredient_record:
            raise ValueError("Ingredient record is missing allergens")

        records = ingredient_record["allergens"]

        if not isinstance(records, list):
            raise ValueError("Allergens must be a list")

        if not records:
            results["no_recorded_relationships"].append(ingredient)
            results["review_required"] = True
            continue

        for record in records:

            if not isinstance(record, dict):
                raise ValueError("Each allergen record must be a dictionary")

            required_fields = [
                "allergen",
                "relationship_type",
                "verification_status",
                "source_reference"
            ]

            for field in required_fields:

                if field not in record:
                    raise ValueError(f"Missing field: {field}")

                if not isinstance(record[field], str):
                    raise ValueError(f"{field} must be a string")

                if not record[field].strip():
                    raise ValueError(f"{field} cannot be empty")

            verification_status = record["verification_status"].casefold()

            if verification_status not in {"verified", "pending"}:
                raise ValueError(
                    f"Invalid verification status: {record['verification_status']}"
                )

            allergen = record["allergen"]

            if allergen.strip().casefold() not in user_allergen_set:
                continue

            relationship_key = (
                ingredient_key,
                allergen.strip().casefold(),
                record["relationship_type"].strip().casefold(),
                verification_status,
                record["source_reference"].strip().casefold()
            )

            if relationship_key in seen_relationships:
                continue

            seen_relationships.add(relationship_key)

            relationship = {
                "ingredient": ingredient,
                "allergen": allergen,
                "relationship_type": record["relationship_type"],
                "source_reference": record["source_reference"]
            }

            # Step 8: Classify relationship.
            if verification_status == "verified":

                results["detected_allergens"].append({
                    **relationship,
                    "status": "confirmed"
                })

            else:

                results["unverified_relationships"].append({
                    **relationship,
                    "status": "needs_review"
                })

                results["review_required"] = True

    return results