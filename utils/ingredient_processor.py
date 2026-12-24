def clean_ingredients(ingredients):
    cleaned_ingredients = []
    seen=set()
    duplicates=[]

    for ingredient in ingredients:

        if not isinstance(ingredient, str):
            continue

        if ingredient.strip() == "":
            continue

        cleaned = ingredient.strip().lower()

        if cleaned not in seen:
         cleaned_ingredients.append(cleaned)
         seen.add(cleaned)
        else:
           duplicates.append(cleaned)
           

    return cleaned_ingredients,duplicates

