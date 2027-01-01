import pandas as pd
import ast
from utils.ingredient_processor import normalize_ingredient,find_synonym_collisions

required_columns = [
    "ingredient_name",
    "category",
    "allergen_label",
    "verification_status",
    "ingredient_name_normalized",
    "data_quality_status",
    "synonyms"
]

def load_dataset(file_path):
        df=pd.read_csv(file_path)
        return df

def validate_columns(df):
        for col in required_columns:
            if col not in df.columns:
                raise ValueError(f"Missing required column: {col}")

def validate_status_labels(df):
    if "verification_status" not in df.columns or "data_quality_status" not in df.columns:
     raise ValueError("Status columns does not exist")
    acceptable_ver_status= df["verification_status"].isin(["verified","pending"])
    acceptable_quality_status=df["data_quality_status"].isin(["complete","incomplete"])
    if not acceptable_quality_status.all() or not acceptable_ver_status.all():
        raise ValueError("Invalid or missing value exists")
    return True

def inspect_dataset(df):
        total= len(df)
        missing=df.isnull().sum()
        category=df["category"].value_counts()
        verification_status= df["verification_status"].value_counts()
        duplicates=df["ingredient_name_normalized"].duplicated().sum()
        return {
            "total_records": total,
            "missing_values": missing,
            "categories": category,
            "verification_status": verification_status,
            "duplicate_names": duplicates
}

        
def parse_synonyms(value):
        if value is None or pd.isna(value):
         return []

        if isinstance(value, str) and not value.strip():
         return []
        try:
            result= ast.literal_eval(value)
        except (ValueError, SyntaxError):
            raise ValueError("Invalid synonym list format")
        if not isinstance(result, list):
            raise ValueError("Synonyms must be provided as a list")
        for synonym in result:
         if not isinstance(synonym, str):
            raise ValueError("Each synonym must be a string")

         if not synonym.strip():
            raise ValueError("Synonym cannot be empty")
        return result

def prepare_training_data(df):
     validate_columns(df)
     validate_ingredient_names(df)
     validate_category_labels(df)
     validate_status_labels(df)
     validate_normalized_names(df)
     filtered_df= filter_df(df)
     X=filtered_df["ingredient_name"]
     y=filtered_df["category"]
     return X,y

def filter_df(df):
   eligible=get_training_eligibility(df)
   if not eligible.any():
        raise ValueError('No verified, complete records available for training.')
   return df.loc[eligible]

def get_training_summary(df):
       total= len(df)
       verified_count= (df['verification_status']=='verified').sum()
       pending= (df['verification_status']=='pending').sum()
       complete_count= (df['data_quality_status']=='complete').sum()
       incomplete= (df['data_quality_status']=='incomplete').sum()
       verified= df['verification_status']=='verified' 
       complete=df['data_quality_status']=='complete'
       eligible = (verified & complete).sum()
       return {
             "total_records":total,
             "verified_records":verified_count,
             "pending_records":pending,
             "complete_records":complete_count,
             "incomplete_records":incomplete,
             "eligible_records":eligible
       }

def get_class_distribution(df):
      count={}
      total=len(df)
      if total == 0:
        return {}, {}
      for category in df['category']:
            if category in count:
                count[category]+=1
            else:
                count[category]=1
      percentage={}
      for category, category_count in count.items():
        percentage[category]=(category_count/total)*100
    
      return count,percentage

def validate_category_labels(df):
    if "category" not in df.columns:
         raise ValueError("Category column does not exist")
    
    missing= df['category'].isnull().any()
    if missing:
         raise ValueError("Missing category values exist")
    invalid_types=df['category'].apply(lambda value: not isinstance(value,str)).any()
    if invalid_types:
        raise ValueError("Non-string category values exist")
    empty= (df['category']=="").any()
    whitespace= df['category'].str.strip().eq("").any()
    if empty or whitespace:
          raise ValueError("Empty category values exist")
    return True

def get_training_eligibility(df):
     if 'verification_status' not in df.columns:
          raise ValueError("Verification status does not exist")

     if 'data_quality_status' not in df.columns:
          raise ValueError("Data quality status does not exist")

     verified=df['verification_status']=='verified'
     complete=df['data_quality_status']=='complete'
     eligible=verified & complete
     return eligible

def validate_ingredient_names(df):
    if "ingredient_name" not in df.columns:
        raise ValueError("Ingredient column does not exist")
    missing= df['ingredient_name'].isnull().any()
    if missing:
        raise ValueError("Missing ingredient names exist")
    invalid_types=df['ingredient_name'].apply(lambda value: not isinstance(value,str)).any()
    if invalid_types:
            raise ValueError("Non-string ingredient names exist")
    whitespace= df['ingredient_name'].str.strip().eq("").any()
    if whitespace:
        raise ValueError("Empty ingredient names exist")
    return True

def validate_normalized_names(df):
   required = ["ingredient_name", "ingredient_name_normalized"]
   for column in required:
    if column not in df.columns:
      raise ValueError(f"Missing required column: {column}")
   for index,row in df.iterrows():
      expected=normalize_ingredient(row["ingredient_name"])
      actual=row["ingredient_name_normalized"]

      if not isinstance(actual,str):
         raise ValueError(f"Invalid normalized name at row {index}")
      if expected!=actual:
        raise ValueError(f"Normalized name mismatch at row {index}")
   return True

def inspect_duplicate_conflicts(df):
    required = [
        "ingredient_name_normalized",
        "category"
    ]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    duplicate_mask = df["ingredient_name_normalized"].duplicated(
        keep=False
    )

    duplicates = df.loc[duplicate_mask].copy()

    conflicts = {}

    for name, group in duplicates.groupby(
        "ingredient_name_normalized"
    ):
        categories = group["category"].dropna().unique()

        if len(categories) > 1:
            conflicts[name] = group[
                ["ingredient_name", "category"]
            ].to_dict(orient="records")

    return {
        "duplicate_records": duplicates,
        "conflicting_categories": conflicts
    }

def build_ingredient_kb_from_dataframe(df):
    validate_columns(df)
    validate_ingredient_names(df)
    validate_category_labels(df)
    validate_status_labels(df)
    validate_normalized_names(df)

    ingredient_kb = {}

    for _, row in df.iterrows():
        canonical_name = row["ingredient_name"]

        synonyms = parse_synonyms(row["synonyms"])

        synonym_records = []

        for synonym in synonyms:
            synonym_records.append({
                "name": synonym,
                "language_code": None,
                "synonym_type": None,
                "source_reference": None,
                "verification_status": "pending"
            })

        ingredient_kb[canonical_name] = {
            "category": row["category"],
            "allergen_label": row["allergen_label"],
            "verification_status": row["verification_status"],
            "data_quality_status": row["data_quality_status"],
            "synonyms": synonym_records
        }

    return ingredient_kb

def generate_dataset_quality_report(df):
    validate_columns(df)
    validate_ingredient_names(df)
    validate_category_labels(df)
    validate_status_labels(df)
    validate_normalized_names(df)

    training_summary = get_training_summary(df)

    eligible_df = df.loc[get_training_eligibility(df)]

    category_counts, category_percentages = get_class_distribution(
        eligible_df
    )

    duplicate_report = inspect_duplicate_conflicts(df)

    ingredient_kb = build_ingredient_kb_from_dataframe(df)

    synonym_collisions = find_synonym_collisions(ingredient_kb)

    return {
        "training_summary": training_summary,
        "eligible_category_counts": category_counts,
        "eligible_category_percentages": category_percentages,
        "duplicate_records": duplicate_report["duplicate_records"],
        "conflicting_categories": duplicate_report["conflicting_categories"],
        "synonym_collisions": synonym_collisions
    }

def enforce_training_data_quality(df):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame")
    eligible_mask = get_training_eligibility(df)

    eligible_df = df.loc[eligible_mask].copy()

    if eligible_df.empty:
        raise ValueError(
            "Training blocked: no eligible verified records available"
        )

    return eligible_df

if __name__=="__main__":
      df = load_dataset("data/ingredients.csv")
      report = generate_dataset_quality_report(df)

      for key, value in report.items():
       print(f"\n--- {key} ---")
       if hasattr(value, "to_string"):
        print(value.to_string(index=False))
       else:
        print(value)