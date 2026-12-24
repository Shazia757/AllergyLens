from utils.ingredient_processor import clean_ingredients
import json

with open("data/ingredients.json","r") as file:
    data=json.load(file)
    ingredients = data["ingredients"]


unique_ingredients, duplicates = clean_ingredients(ingredients)

print("Unique:", unique_ingredients)
print("Duplicates:", duplicates)