import pandas as pd
import ast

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
        try:
            result= ast.literal_eval(value)
        except (ValueError, SyntaxError):
            result = []
        if not isinstance(result, list):
            return []
        return result

def prepare_training_data(df):
     if "ingredient_name" not in df.columns:
      raise ValueError("Ingredient names does not exit")
     
     validate_category_labels(df)
     validate_status_labels(df)
     filtered_df= filter_df(df)
     missing= filtered_df['ingredient_name'].isnull().any()
     empty=filtered_df['ingredient_name'].str.strip().eq("").any()
     if missing or empty:
        raise ValueError("Invalid or missing ingredient names")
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

if __name__=="__main__":
      df=load_dataset("data/ingredients.csv")
      validate_columns(df)
      report=inspect_dataset(df)
      print(report)
      X,y=prepare_training_data(df)
      print("\nTraining features:")
      print(X)

      print("\nTraining labels:")
      print(y)
