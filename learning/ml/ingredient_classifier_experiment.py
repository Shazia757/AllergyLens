from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
import ast

from learning.dataset_validation import (load_dataset, 
                                         prepare_training_data, 
validate_columns,filter_df,get_training_summary,get_class_distribution,
validate_category_labels,validate_status_labels)

df = load_dataset("data/ingredients.csv")
validate_columns(df)
validate_category_labels(df)
validate_status_labels(df)
print(get_training_summary(df))
print(get_class_distribution(df))

synonym_map={}

for _,row in df.iterrows():
 synonyms=ast.literal_eval(row["synonyms"])

 for synonym in synonyms:
  normalized_synonym=synonym.strip().lower()
  if normalized_synonym not in synonym_map:
   synonym_map[normalized_synonym]=[]
  synonym_map[normalized_synonym].append(
   row["ingredient_name_normalized"]
  )
print("\nSynonym collisions:")
for synonym,ingredients in synonym_map.items():
 if len(ingredients)>1:
  print(synonym,"->",ingredients)

try:
 df=filter_df(df)
except ValueError as error:
 print(f"Training blocked:{error}")
 raise SystemExit(1)

X, y = prepare_training_data(df)

pipeline = Pipeline([
    ("tfidf", TfidfVectorizer()),
    ("classifier", LogisticRegression())
])

print("\nPipeline created successfully.")