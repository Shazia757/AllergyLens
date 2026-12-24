from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

ingredients = [
    "Milk powder",
    "Butter",
    "Cheese",
    "Whey",
    "Cream",
    "Yogurt",
    "Milk solids",

    "Wheat flour",
    "Rice flour",
    "Barley",
    "Oats",
    "Corn flour",
    "Semolina",
    "Rye",

    "Sunflower oil",
    "Coconut oil",
    "Olive oil",
    "Palm oil",
    "Sesame oil",
    "Groundnut oil",
    "Soybean oil"
]

categories = [
    # Dairy
    "Dairy",
    "Dairy",
    "Dairy",
    "Dairy",
    "Dairy",
    "Dairy",
    "Dairy",

    # Grain
    "Grain",
    "Grain",
    "Grain",
    "Grain",
    "Grain",
    "Grain",
    "Grain",

    # Oil
    "Oil",
    "Oil",
    "Oil",
    "Oil",
    "Oil",
    "Oil",
    "Oil"
]


X_train, X_test, y_train, y_test = train_test_split(
     ingredients,
    categories,
    test_size=0.33,
    random_state=42,
    stratify=categories
)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

pipeline.fit(X_train,y_train)
vectorizer = pipeline.named_steps["tfidf"]

for ingredient in ["Olive oil", "Coconut oil", "Milk powder"]:
    vector = vectorizer.transform([ingredient])

    print(f"\n{ingredient}")
    print(vectorizer.inverse_transform(vector))
predictions=pipeline.predict(X_test)

accuracy=accuracy_score(y_test,predictions)
print("Accuracy:",accuracy)
print(classification_report(y_test, predictions))
cm = confusion_matrix(
    y_test,
    predictions,
    labels=pipeline.classes_
)

print("Confusion Matrix:")
print(cm)
for actual, predicted in zip(y_test, predictions):
    print(f"Actual: {actual} | Predicted: {predicted}")

probabilities = pipeline.predict_proba(X_test)

for ingredient, actual, predicted, probs in zip(
    X_test,
    y_test,
    predictions,
    probabilities
):
    print(f"\nIngredient: {ingredient}")
    print(f"Actual: {actual}")
    print(f"Predicted: {predicted}")

    for category, probability in zip(
        pipeline.classes_,
        probs
    ):
        print(f"{category}: {probability:.2%}")

vectorizer = pipeline.named_steps["tfidf"]

for ingredient in X_test:
    vector = vectorizer.transform([ingredient])

    print(f"\nIngredient: {ingredient}")
    print("Non-zero features:")

    feature_names = vectorizer.get_feature_names_out()

    for index in vector.indices:
        print(
            feature_names[index],
            vector[0, index]
        )

    if vector.nnz == 0:
        print("No known vocabulary features!")

print("\nTraining ingredients:")

for ingredient, category in zip(X_train, y_train):
    print(f"{ingredient:20} -> {category}")

def predict_ingredient(ingredient, pipeline):

    vectorizer = pipeline.named_steps["tfidf"]

    vector = vectorizer.transform([ingredient])

    if vector.nnz == 0:
        return {
            "ingredient": ingredient,
            "status": "unknown",
            "message": "No known vocabulary features found."
        }

    prediction = pipeline.predict([ingredient])[0]

    probabilities = pipeline.predict_proba([ingredient])[0]

    return {
        "ingredient": ingredient,
        "status": "predicted",
        "category": prediction,
        "probabilities": dict(
            zip(pipeline.classes_, probabilities)
        )
    }

print(predict_ingredient("Cheese", pipeline))
print(predict_ingredient("Olive oil", pipeline))
print(predict_ingredient("Barley", pipeline))