from rapidfuzz import fuzz

def normalize_ingredient(ingredient):
   if not isinstance(ingredient,str):
      raise TypeError("Ingredient must be a string")

   normalized=" ".join(ingredient.split()).lower()

   if not normalized:
      raise ValueError("Ingredient cannot be empty")

   return normalized

def clean_ingredients(ingredients):
    cleaned_ingredients = []
    seen=set()
    duplicates=[]

    for ingredient in ingredients:

        try:
           cleaned=normalize_ingredient(ingredient)
        except (TypeError,ValueError):
           continue

        if cleaned not in seen:
         cleaned_ingredients.append(cleaned)
         seen.add(cleaned)
        else:
           duplicates.append(cleaned)
           

    return cleaned_ingredients,duplicates

def resolve_ingredient(ingredient,ingredient_lookup):
   result={}
   result['input']=ingredient
   normalized= normalize_ingredient(ingredient)
   result['normalized']=normalized
   canonical= ingredient_lookup.get(normalized,"Unknown")
   result['canonical_name']=canonical
   if canonical == "Unknown":
        match_type = "no_match"
   elif normalized == normalize_ingredient(canonical):
        match_type = "exact_canonical"
   else:
        match_type = "exact_synonym"

   result["match_type"] = match_type
   return result

def find_fuzzy_candidates(ingredient, ingredient_lookup, threshold=80):

    if not isinstance(ingredient, str):
        raise TypeError("Ingredient must be a string")

    if not ingredient.strip():
        raise ValueError("Ingredient cannot be empty")

    if not isinstance(ingredient_lookup, dict):
        raise TypeError("Ingredient lookup must be a dictionary")

    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
        raise TypeError("Threshold must be numeric")

    if not 0 <= threshold <= 100:
        raise ValueError("Threshold must be between 0 and 100")

    normalized = normalize_ingredient(ingredient)

    candidates = []

    for candidate in ingredient_lookup:

        score = fuzz.ratio(normalized, candidate)

        if score >= threshold:
            candidates.append({
                "candidate": candidate,
                "canonical_name": ingredient_lookup[candidate],
                "score": score,
                "match_method": "fuzzy"
            })

    return sorted(
        candidates,
        key=lambda item: item["score"],
        reverse=True
    )
   

def resolve_ingredient_with_fuzzy(ingredient, ingredient_lookup, threshold=80):
   if not isinstance(ingredient_lookup, dict):
    raise TypeError("Ingredient lookup must be a dictionary")
   if not isinstance(threshold, (int, float)) or isinstance(threshold, bool):
      raise TypeError("Threshold must be numeric")
   if not 0 <= threshold <= 100:
        raise ValueError("Threshold must be between 0 and 100")
   exact_result= resolve_ingredient(ingredient,ingredient_lookup)
   
   if exact_result['match_type']!="no_match":
      exact_result["status"] = "matched"
      return exact_result
   candidates=find_fuzzy_candidates(ingredient,ingredient_lookup,threshold)
   if not candidates:
      return {
            "input": ingredient,
            "normalized": normalize_ingredient(ingredient),
            "canonical_name": "Unknown",
            "match_type": "no_match",
            "status": "unknown",
            "candidates": []
        }
   status = "needs_review" if len(candidates) == 1 else "ambiguous"
   return {
        "input": ingredient,
        "normalized": normalize_ingredient(ingredient),
        "canonical_name": None,
        "match_type": "fuzzy_candidate",
        "status": status,
        "candidates": candidates
    }


def build_ingredient_lookup(ingredient_kb):
   normalized={}
   for key,values in ingredient_kb.items():
    normalized_canonical_name= normalize_ingredient(key)
    if normalized_canonical_name in normalized:
       if normalized[normalized_canonical_name]!=normalized_canonical_name:
          raise ValueError("Ingredient mapping collision detected")
    normalized[normalized_canonical_name] = normalized_canonical_name
    for value in values:
        normalized_synonym=normalize_ingredient(value)
        if normalized_synonym in normalized:
         if normalized[normalized_synonym]!=normalized_canonical_name:
           raise ValueError("Ingredient mapping collision detected")
        normalized[normalized_synonym]=normalized_canonical_name
   return normalized

def split_ingredient_list(text):
  if not isinstance(text,str):
     raise TypeError("Ingredient list must be a string")
  if not text.strip():
     raise ValueError("Ingredient list cannot be empty")
  ingredients=[]
  current=""
  depth=0
  for char in text:
     if char == "(":
        depth+=1
     elif char==")":
        depth-=1

        if depth<0:
           raise ValueError("Unmatched closing paranthesis")

     if char =="," and depth==0:
        ingredient=current.strip()

        if ingredient:
           ingredients.append(ingredient)

        current=""

     else:
        current+=char
  if depth!=0:
     raise ValueError("Unmatched opening paranthesis")
  ingredient=current.strip()

  if ingredient:
     ingredients.append(ingredient)
  
  return ingredients

def tokenize_ingredient(ingredient):
   if not isinstance(ingredient,str):
      raise TypeError("Ingredient must be string")
   if not ingredient.strip():
      raise ValueError("Ingredient cannot be empty")
   token= ingredient.lower().split()
   return token