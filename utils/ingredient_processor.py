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

def resolve_ingredient(ingredient, ingredient_lookup):
    if not isinstance(ingredient_lookup, dict):
        raise TypeError("Ingredient lookup must be a dictionary")

    normalized = normalize_ingredient(ingredient)

    result = {
        "input": ingredient,
        "normalized": normalized,
        "canonical_name": "Unknown",
        "match_type": "no_match",
        "status": "unknown",
        "language_code": None,
        "synonym_type": None,
        "source_reference": None,
        "verification_status": None,
        "provenance": None
    }

    record = ingredient_lookup.get(normalized)

    if record is None:
        return result

    if not isinstance(record, dict):
        raise TypeError("Lookup record must be a dictionary")

    required_fields = {
        "canonical_name",
        "language_code",
        "synonym_type",
        "source_reference",
        "verification_status"
    }

    if not required_fields.issubset(record):
        raise ValueError("Invalid ingredient lookup record")

    canonical_name = record["canonical_name"]

    if not isinstance(canonical_name, str) or not canonical_name.strip():
        raise ValueError("Invalid canonical ingredient name")

    result["canonical_name"] = canonical_name

    if normalized == normalize_ingredient(canonical_name):
        result.update({
            "match_type": "exact_canonical",
            "status": "matched"
        })
        return result

    verification_status = record["verification_status"]

    if verification_status not in ("verified", "pending"):
        raise ValueError("Invalid verification status")

    result.update({
        "match_type": "exact_synonym",
        "status": (
            "matched"
            if verification_status == "verified"
            else "needs_review"
        ),
        "language_code": record["language_code"],
        "synonym_type": record["synonym_type"],
        "source_reference": record["source_reference"],
        "verification_status": verification_status,
        "provenance": {
            "language_code": record["language_code"],
            "synonym_type": record["synonym_type"],
            "source_reference": record["source_reference"],
            "verification_status": verification_status
        }
    })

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
      exact_result["candidates"] = []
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
    if not isinstance(ingredient_kb, dict):
        raise TypeError("Ingredient knowledge base must be a dictionary")

    normalized = {}

    for key, values in ingredient_kb.items():

        if not isinstance(key, str):
            raise TypeError("Canonical ingredient must be a string")

        if not key.strip():
            raise ValueError("Canonical ingredient cannot be empty")

        if not isinstance(values, dict):
            raise TypeError("Canonical record must be a dictionary")

        synonyms = values.get("synonyms")

        if not isinstance(synonyms, list):
            raise TypeError("Synonyms must be provided as a list")

        normalized_canonical_name = normalize_ingredient(key)

        if normalized_canonical_name in normalized:
         raise ValueError("Ingredient mapping collision detected")

        else:
            normalized[normalized_canonical_name] = {
                "canonical_name": key.strip(),
                "language_code": None,
                "synonym_type": None,
                "source_reference": None,
                "verification_status": None
            }

        for value in synonyms:

            if not isinstance(value, dict):
                raise TypeError("Each synonym record must be a dictionary")

            synonym_name = value.get("name")

            if not isinstance(synonym_name, str):
                raise TypeError("Synonym name must be a string")

            if not synonym_name.strip():
                raise ValueError("Synonym name cannot be empty")

            language_code = value.get("language_code")
            synonym_type = value.get("synonym_type")
            verification_status = value.get("verification_status")
            source_reference = value.get("source_reference")

            if not isinstance(language_code, str) or not language_code.strip():
                raise ValueError("Language code must be a non-empty string")

            if not isinstance(synonym_type, str) or not synonym_type.strip():
                raise ValueError("Synonym type must be a non-empty string")

            if verification_status not in ("verified", "pending"):
                raise ValueError("Invalid verification status")

            if verification_status == "verified":
                if not isinstance(source_reference, str) or not source_reference.strip():
                    raise ValueError("Verified synonym requires a source reference")

            elif source_reference is not None and not isinstance(source_reference, str):
                raise TypeError("Source reference must be a string or None")

            normalized_synonym = normalize_ingredient(synonym_name)

            synonym_record = {
                "canonical_name": key.strip(),
                "language_code": language_code,
                "synonym_type": synonym_type,
                "source_reference": source_reference,
                "verification_status": verification_status
            }

            if normalized_synonym in normalized:
                existing = normalized[normalized_synonym]

                if normalize_ingredient(existing["canonical_name"]) != normalized_canonical_name:
                 raise ValueError("Ingredient mapping collision detected")

                if existing != synonym_record:
                    raise ValueError("Conflicting synonym metadata detected")

                continue

            normalized[normalized_synonym] = synonym_record

    return normalized

def find_synonym_collisions(ingredient_kb):
    if not isinstance(ingredient_kb,dict):
       raise TypeError("Ingredient kb must be a dictionary")
    normalized_synonyms={}
    for canonical,record in ingredient_kb.items():
       if not isinstance(canonical, str):
        raise TypeError("Canonical ingredient must be a string")

       if not canonical.strip():
        raise ValueError("Canonical ingredient cannot be empty")
       if not isinstance(record,dict):
          raise TypeError("Record must be dictionary")

       synonyms=record.get("synonyms",[])
       if not isinstance(synonyms,list):
          raise TypeError("Synonyms must be list")
       for synonym in synonyms:
          if not isinstance(synonym,dict):
                    raise TypeError("Each synonym must be dictionary")
          synonym_name=synonym.get("name")
          if not isinstance(synonym_name,str):
              raise TypeError("Synonym name must be string")
          if not synonym_name.strip():
              raise ValueError("Synonym must be non-empty")
          normalized_name= normalize_ingredient(synonym_name)
          if normalized_name not in normalized_synonyms:
             normalized_synonyms[normalized_name]=set()

          normalized_synonyms[normalized_name].add(canonical)
    collisions = {}
    for normalized_name, canonical_names in normalized_synonyms.items():
        if len(canonical_names)>1:
            collisions[normalized_name]=sorted(canonical_names)
    return collisions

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