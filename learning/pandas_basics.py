import pandas as pd
import numpy as np

data = {
    "ingredient_name": ["Milk", "Casein", "Turmeric", "Whey"],
    "category": ["Dairy", "Dairy", "Spice", "Dairy"],
    "allergen_label": [
        "needs_verification",
        "needs_verification",
        "needs_verification",
        "needs_verification"
    ],
    "verification_status": ["pending", "pending", "pending", "pending"]
}

df = pd.DataFrame(data)

print(df)
print("\nShape:", df.shape)
print("\nColumns:", df.columns)
print("\nFirst two rows:")
print(df.head(2))

print("\nData types:")
print(df.dtypes)

new_record = pd.DataFrame([{
    "ingredient_name": None,
    "category": "Spice",
    "allergen_label": "needs_verification",
    "verification_status": "pending"
}])

df = pd.concat([df, new_record], ignore_index=True)

print(df)
print(df.isna().sum())

missing_ingredients = df[df["ingredient_name"].isna()]

print(missing_ingredients)

print(df.duplicated(subset=["ingredient_name"], keep=False))

df["ingredient_name_normalized"] = (
    df["ingredient_name"].str.strip().str.lower()
)

print(df[["ingredient_name", "ingredient_name_normalized"]])


print(df["ingredient_name_normalized"].tolist())

new_row = pd.DataFrame({
    "ingredient_name": [" milk "],
    "category": ["Dairy"],
    "allergen_label": ["needs_verification"],
    "verification_status": ["pending"]
})

df = pd.concat([df, new_row], ignore_index=True)
df["ingredient_name_normalized"] = (
    df["ingredient_name"].str.strip().str.lower()
)

print(df[["ingredient_name", "ingredient_name_normalized"]])
print(df["ingredient_name_normalized"].duplicated(keep=False))


duplicates = df[
    df["ingredient_name_normalized"].duplicated(keep=False)
]

print(duplicates[
    ["ingredient_name", "ingredient_name_normalized"]
])

print(df.groupby("category")["ingredient_name"].count())

df['data_quality_status']=np.where(df["ingredient_name"].isna()| df['category'].isna(),"needs_review","complete")

print(df[["ingredient_name", "category", "data_quality_status"]])
print(df[[
    "ingredient_name",
    "category",
    "verification_status",
    "data_quality_status"
]])