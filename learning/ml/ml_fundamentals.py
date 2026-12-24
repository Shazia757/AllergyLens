from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from rapidfuzz.distance import Levenshtein
from rapidfuzz import fuzz

ingredients = [
    # Dairy
    "Milk powder",
    "Butter",
    "Cheese",
    "Whey",
    "Cream",
    "Yogurt",
    "Milk solids",
    "Condensed milk",
    "Skimmed milk",
    "Buttermilk",

    # Grain
    "Wheat flour",
    "Rice flour",
    "Oat flour",
    "Barley",
    "Corn flour",
    "Whole wheat",
    "Semolina",
    "Rye flour",
    "Millet flour",
    "Corn starch",

    # Oil
    "Coconut oil",
    "Olive oil",
    "Sunflower oil",
    "Palm oil",
    "Canola oil",
    "Sesame oil",
    "Soybean oil",
    "Groundnut oil",
    "Mustard oil",
    "Rice bran oil"
]

categories = [
    "Dairy", "Dairy", "Dairy", "Dairy", "Dairy",
    "Dairy", "Dairy", "Dairy", "Dairy", "Dairy",

    "Grain", "Grain", "Grain", "Grain", "Grain",
    "Grain", "Grain", "Grain", "Grain", "Grain",

    "Oil", "Oil", "Oil", "Oil", "Oil",
    "Oil", "Oil", "Oil", "Oil", "Oil"
]

# print(len(ingredients))
# print(len(categories))
# print(len(ingredients)==len(categories))
# category_count={}
# for category in categories:
#     if category in category_count:
#         category_count[category]+=1
#     else:
#         category_count[category]=1
# print(category_count)

X_train, X_test, y_train, y_test = train_test_split(ingredients,categories,test_size=0.2,random_state=42,stratify=categories)


model=Pipeline([("vectorizer", CountVectorizer()),
                ("classifier",LogisticRegression())])
model.fit(X_train,y_train)

# y_pred=model.predict(X_test)
# accuracy=accuracy_score(y_test,y_pred)
# print("Accuracy:",accuracy)
# print(classification_report(y_test,y_pred))
# cm=confusion_matrix(y_test,y_pred,labels=["Dairy","Grain","Oil"])
# print(cm)
# for ingredient, actual, predicted in zip(X_test, y_test, y_pred):
#     if actual != predicted:
#         print("Ingredient:", ingredient)
#         print("Actual:", actual)
#         print("Predicted:", predicted)

# print(model.named_steps["vectorizer"].get_feature_names_out())

# print(model.named_steps["vectorizer"].transform(["Semolina"]).toarray())

ingredient_kb = {
    "Milk": ["Milk powder", "Dried milk"],
    "Semolina": ["Rava", "Sooji"],
    "Wheat flour": ["Atta", "Wheat meal"]
}
ingredient_lookup={}

for canonical,synonyms in ingredient_kb.items():
    ingredient_lookup[canonical.lower()]=canonical
    for s in synonyms:
        ingredient_lookup[s.lower()]=canonical
        
def normalize_ingredient(ingredient):
    normalized= ingredient.strip().lower()
    return normalized

# def resolve_ingredient(ingredient):
#     ingredient= normalize_ingredient(ingredient)
#     return ingredient_lookup.get(ingredient,"Unknown")

# print(resolve_ingredient("RAVA"))
# print(resolve_ingredient("  Milk Powder  "))
# print(resolve_ingredient("Atta"))
# print(resolve_ingredient("Almond"))

# distance = Levenshtein.distance("semolina", "semolena")
# print(distance)


# def find_fuzzy_candidates(ingredient):
#     ingredient=normalize_ingredient(ingredient)
#     candidates=[]
#     for candidate in ingredient_lookup:
#         score=fuzz.ratio(ingredient,candidate)
#         if score>=80:
#             candidates.append((candidate,score))
#     return sorted(candidates, key=lambda item: item[1], reverse=True)

# results = find_fuzzy_candidates("semolena")
# print(results)

# probabilities = model.predict_proba(["Milk solids"])

# print(model.classes_)
# print(probabilities)

# def extract_features(ingredient):
#     normalized_ingredient=ingredient.strip().lower()
 
#     features={}
#     is_milk_free = "milk-free" in normalized_ingredient
#     is_may_contain = "may contain milk" in normalized_ingredient
#     features['contains_milk']=int("milk" in normalized_ingredient and not is_milk_free and not is_may_contain)
#     features["may_contain_milk"]=int(is_may_contain)
#     keywords=["powder","flour","oil"]
#     for word in keywords:
       
#             features[f"contains_{word}"]=int(word in normalized_ingredient)
   
#     features["word_count"]= len(normalized_ingredient.split())
#     return features

# print(extract_features("Milk powder"))
# print(extract_features("Milk-free chocolate"))
# print(extract_features("May contain milk"))
# print(extract_features("Wheat flour"))
# print(extract_features("COCONUT OIL"))


bow_model = Pipeline([
    ("vectorizer", CountVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# TF-IDF model
tfidf_model = Pipeline([
    ("vectorizer", TfidfVectorizer()),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train both models on the same training data
bow_model.fit(X_train, y_train)
tfidf_model.fit(X_train, y_train)

# Predictions
bow_predictions = bow_model.predict(X_test)
tfidf_predictions = tfidf_model.predict(X_test)

# Evaluation
print("BoW Accuracy:", accuracy_score(y_test, bow_predictions))
print(classification_report(y_test, bow_predictions))

print("TF-IDF Accuracy:", accuracy_score(y_test, tfidf_predictions))
print(classification_report(y_test, tfidf_predictions))

def predict_ingredient(ingredient,model):
    vectorizer = model.named_steps["vectorizer"]
    vector = vectorizer.transform([ingredient])
    if vector.nnz == 0:
        return {
            "ingredient": ingredient,
            "category": "Unknown",
            "probabilities": {}
        }
    prediction = model.predict([ingredient])[0]

    # Get probabilities
    probabilities = model.predict_proba([ingredient])[0]

    # Match probabilities with category names
    probability_dict = dict(zip(model.classes_, probabilities))

    return {
        "ingredient": ingredient,
        "category": prediction,
        "probabilities": probability_dict
    }

print(predict_ingredient("Milk powder", tfidf_model))
print(predict_ingredient("Wheat flour", tfidf_model))
print(predict_ingredient("Pistachio", tfidf_model))



  