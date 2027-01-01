from rapidfuzz import fuzz
import re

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

            if verification_status == "verified":
             if not isinstance(language_code, str) or not language_code.strip():
              raise ValueError("Verified synonym requires a language code")

             if not isinstance(synonym_type, str) or not synonym_type.strip():
              raise ValueError("Verified synonym requires a synonym type")

            else:
             if language_code is not None:
                if not isinstance(language_code, str) or not language_code.strip():
                   raise ValueError("Language code must be a non-empty string or None")

                if synonym_type is not None:
                  if not isinstance(synonym_type, str) or not synonym_type.strip():
                    raise ValueError("Synonym type must be a non-empty string or None")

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
    if not isinstance(text, str):
        raise TypeError("Ingredient list must be a string")

    text = " ".join(text.split())

    if not text.strip():
        raise ValueError("Ingredient list cannot be empty")

    ingredients = []
    current = []
    depth = 0
    index = 0

    while index < len(text):
        char = text[index]

        if char == "(":
            depth += 1
            current.append(char)

        elif char == ")":
            depth -= 1

            if depth < 0:
                raise ValueError("Unmatched closing parenthesis")

            current.append(char)

        elif depth == 0 and char == ",":
            ingredient = "".join(current).strip()

            if ingredient:
                ingredients.append(ingredient)

            current = []

        elif (
            depth == 0
            and char in "-–—"
            and index > 0
            and index < len(text) - 1
            and text[index - 1].isspace()
            and text[index + 1].isspace()
        ):
            ingredient = "".join(current).strip()

            if ingredient:
                ingredients.append(ingredient)

            current = []

        else:
            current.append(char)

        index += 1

    if depth != 0:
        raise ValueError("Unmatched opening parenthesis")

    ingredient = "".join(current).strip()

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

def parse_compound_ingredient(ingredient):
    if not isinstance(ingredient, str):
        raise TypeError("Ingredient must be a string")

    original_text = " ".join(ingredient.split())

    if not original_text:
        raise ValueError("Ingredient cannot be empty")

    depth = 0

    for char in original_text:

        if char == "(":
            depth += 1

        elif char == ")":
            depth -= 1

            if depth < 0:
                raise ValueError("Unmatched closing parenthesis")

    if depth != 0:
        raise ValueError("Unmatched opening parenthesis")

    parenthetical_groups = []

    group_start = None
    depth = 0

    for index, char in enumerate(original_text):

        if char == "(":
            if depth == 0:
                group_start = index

            depth += 1

        elif char == ")":
            depth -= 1

            if depth == 0:
                group_text = original_text[
                    group_start + 1:index
                ].strip()

                parenthetical_groups.append(group_text)

    first_parenthesis = (
        original_text.find("(")
        if "(" in original_text
        else len(original_text)
    )

    parent_text = original_text[:first_parenthesis].strip()

    allergen_pattern = re.compile(
        r"\bcontains\s+([^()]+)",
        re.IGNORECASE
    )

    declared_allergens = []
    declared_allergens_raw = []

    for match in allergen_pattern.finditer(original_text):

        declaration = match.group(1).strip()

        if declaration:
            declared_allergens_raw.append(declaration)
            declared_allergens.extend(
                item.strip().lower()
                for item in re.split(r"[,;]", declaration)
                if item.strip()
            )

    parent_ingredient = allergen_pattern.sub(
        "",
        parent_text
    ).strip()

    parent_ingredient = " ".join(parent_ingredient.split())

    return {
    "original_text": original_text,
    "parent_ingredient": parent_ingredient,
    "declared_allergens": declared_allergens,
    "declared_allergens_raw": declared_allergens_raw,
    "parenthetical_groups": parenthetical_groups,
    "review_required": bool(declared_allergens_raw)
}

def extract_ingredient_components(parsed_result):

    if not isinstance(parsed_result, dict):
        raise TypeError("Parsed result must be a dictionary")

    required_fields = [
        "original_text",
        "parent_ingredient",
        "declared_allergens_raw",
        "parenthetical_groups",
        "review_required"
    ]

    for field in required_fields:
        if field not in parsed_result:
            raise ValueError(
                f"Missing required field: {field}"
            )

    original_text = parsed_result["original_text"]

    if not isinstance(original_text, str):
        raise TypeError("Original text must be a string")

    if not original_text.strip():
        raise ValueError("Original text cannot be empty")

    if not isinstance(
        parsed_result["declared_allergens_raw"], list
    ):
        raise TypeError(
            "Raw allergen declarations must be a list"
        )

    for declaration in parsed_result["declared_allergens_raw"]:
        if not isinstance(declaration, str):
            raise TypeError(
                "Each allergen declaration must be a string"
            )

    def remove_declarations(text):

        cleaned = []
        index = 0

        while index < len(text):

            if text[index] == "(":

                depth = 1
                closing_index = index + 1

                while closing_index < len(text) and depth > 0:

                    if text[closing_index] == "(":
                        depth += 1

                    elif text[closing_index] == ")":
                        depth -= 1

                    closing_index += 1

                inner_text = text[
                    index + 1:closing_index - 1
                ]

                if re.match(
                    r"^\s*contains\b",
                    inner_text,
                    re.IGNORECASE
                ):
                    index = closing_index
                    continue

                cleaned.append("(")
                cleaned.append(
                    remove_declarations(inner_text)
                )
                cleaned.append(")")

                index = closing_index
                continue

            contains_match = re.match(
                r"contains\b",
                text[index:],
                re.IGNORECASE
            )

            if contains_match:

                index += len(contains_match.group())

                depth = 0

                while index < len(text):

                    char = text[index]

                    if char == "(":
                        depth += 1

                    elif char == ")":
                        depth -= 1

                    elif char == "," and depth == 0:
                        break

                    index += 1

                continue

            cleaned.append(text[index])
            index += 1

        return "".join(cleaned)

    cleaned_text = remove_declarations(original_text)

    components = []
    current_component = []
    depth = 0

    for char in cleaned_text:

        if char == "(":
            depth += 1

        elif char == ")":
            depth -= 1

        if char == "," and depth == 0:

            component = "".join(
                current_component
            ).strip()

            if component:
                components.append(component)

            current_component = []

        else:
            current_component.append(char)

    final_component = "".join(
        current_component
    ).strip()

    if final_component:
        components.append(final_component)

    cleaned_components = []

    for component in components:

        component = " ".join(component.split())

        if component:
            cleaned_components.append(component)

    return cleaned_components