import pytest
from utils.ingredient_processor import (normalize_ingredient,
                                        clean_ingredients,
                                        resolve_ingredient,
                                        build_ingredient_lookup,
                                        split_ingredient_list,
                                        tokenize_ingredient,
                                        resolve_ingredient_with_fuzzy,
                                        find_synonym_collisions,
                                        parse_compound_ingredient
                                        )
from learning.nlp_stemming_demo import stem_words

def create_ingredient_lookup():
    ingredient_kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        },
        "Semolina": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-002",
                    "verification_status": "verified"
                },
                {
                    "name": "Sooji",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-003",
                    "verification_status": "verified"
                }
            ]
        }
    }

    return build_ingredient_lookup(ingredient_kb)

@pytest.mark.parametrize("ingredient,expected",[
    ("Malted\nWheatflakes", "malted wheatflakes"),
        ("White   Wine\nVinegar", "white wine vinegar"),
        ("Wheat Bran\n(contains Gluten)",
         "wheat bran (contains gluten)"),
        ("Palm\t\tOil", "palm oil"),
        ("Cracked Black.\nPepper", "cracked black. pepper"),
])
def test_normalize_ingredient(ingredient,expected):
    assert normalize_ingredient(ingredient)==expected

@pytest.mark.parametrize("ingredient",[None,123,[],{}])
def test_normalize_ingredient_rejects_non_strings(ingredient):
    with pytest.raises(TypeError):
        normalize_ingredient(ingredient)

@pytest.mark.parametrize("ingredient", ["", "   ", "\t\n"])
def test_normalize_ingredient_rejects_empty_strings(ingredient):
    with pytest.raises(ValueError):
        normalize_ingredient(ingredient)

def test_clean_ingredients_removes_duplicates():
    ingredients = ["Milk", " MILK ", "Wheat Flour", "WHEY"]

    cleaned, duplicates = clean_ingredients(ingredients)

    assert cleaned == ["milk", "wheat flour", "whey"]
    assert duplicates == ["milk"]


def test_clean_ingredients_skips_invalid_values():
    ingredients = ["Milk", None, "", "  ", 123, "Whey"]

    cleaned, duplicates = clean_ingredients(ingredients)

    assert cleaned == ["milk", "whey"]
    assert duplicates == []

@pytest.mark.parametrize("ingredient, expected, match_type", [
    ("Milk", "Milk", "exact_canonical"),
    ("MILK POWDER", "Milk", "exact_synonym"),
    ("Rava", "Semolina", "exact_synonym"),
    ("Sooji", "Semolina", "exact_synonym"),
    ("Pistachio", "Unknown", "no_match"),
])
def test_resolve_ingredient(ingredient, expected, match_type):
    ingredient_lookup = create_ingredient_lookup()

    result = resolve_ingredient(ingredient, ingredient_lookup) 
    assert result["canonical_name"] == expected
    assert result["match_type"] == match_type
    assert result["input"] == ingredient


def test_build_ingredient_lookup():
    ingredient_kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                },
                {
                    "name": "Dried milk",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-002",
                    "verification_status": "verified"
                }
            ]
        },
        "Semolina": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-003",
                    "verification_status": "verified"
                },
                {
                    "name": "Sooji",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-004",
                    "verification_status": "verified"
                }
            ]
        }
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk"]["canonical_name"] == "Milk"
    assert result["milk powder"]["canonical_name"] == "Milk"
    assert result["milk powder"]["source_reference"] == "SOURCE-001"
    assert result["dried milk"]["canonical_name"] == "Milk"
    assert result["rava"]["canonical_name"] == "Semolina"
    assert result["sooji"]["canonical_name"] == "Semolina"


def test_build_ingredient_lookup_normalizes_names():
    ingredient_kb = {
        "  MILK  ": {
            "synonyms": [
                {
                    "name": "  MILK POWDER  ",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                },
                {
                    "name": "Dried   Milk",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-002",
                    "verification_status": "verified"
                }
            ]
        }
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert "milk" in result
    assert "milk powder" in result
    assert "dried milk" in result


def test_build_ingredient_lookup_duplicate_alias_same_canonical():
    synonym = {
        "name": "Milk powder",
        "language_code": "en",
        "synonym_type": "alternative",
        "source_reference": "SOURCE-001",
        "verification_status": "verified"
    }

    ingredient_kb = {
        "Milk": {
            "synonyms": [
                synonym,
                synonym.copy()
            ]
        }
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk powder"]["canonical_name"] == "Milk"


def test_build_ingredient_lookup_raises_collision():
    ingredient_kb = {
        "Semolina": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        },
        "Wheat flour": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-002",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(ingredient_kb)


def test_build_ingredient_lookup_canonical_collision():
    ingredient_kb = {
          "Milk": {"synonyms": []},
        " MILK ": {"synonyms": []}  }

    with pytest.raises(ValueError, match="collision"):
        build_ingredient_lookup(ingredient_kb)

@pytest.mark.parametrize("ingredient_kb", [
    None,
    [],
    "milk",
    123
])
def test_build_ingredient_lookup_invalid_input(ingredient_kb):
    with pytest.raises(TypeError):
        build_ingredient_lookup(ingredient_kb)

def test_build_ingredient_lookup_invalid_synonyms():
    ingredient_kb = {
        "Milk": "Milk powder"
    }

    with pytest.raises(TypeError):
        build_ingredient_lookup(ingredient_kb)

def test_build_ingredient_lookup_empty_canonical():
    ingredient_kb = {
        "   ": ["Milk powder"]
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(ingredient_kb)


def test_resolve_ingredient_canonical_match():
    ingredient_lookup = create_ingredient_lookup()

    result = resolve_ingredient("Milk", ingredient_lookup)

    assert result["input"] == "Milk"
    assert result["normalized"] == "milk"
    assert result["canonical_name"] == "Milk"
    assert result["match_type"] == "exact_canonical"
    assert result["status"] == "matched"
    assert result["provenance"] is None

def test_resolve_ingredient_synonym_match():
    ingredient_lookup = create_ingredient_lookup()

    result = resolve_ingredient("Milk powder", ingredient_lookup)

    assert result["input"] == "Milk powder"
    assert result["normalized"] == "milk powder"
    assert result["canonical_name"] == "Milk"
    assert result["match_type"] == "exact_synonym"
    assert result["status"] == "matched"
    assert result["verification_status"] == "verified"
    assert result["source_reference"] == "SOURCE-001"

def test_resolve_ingredient_unknown():
    ingredient_lookup = create_ingredient_lookup()

    result = resolve_ingredient("Almond extract", ingredient_lookup)

    assert result["input"] == "Almond extract"
    assert result["normalized"] == "almond extract"
    assert result["canonical_name"] == "Unknown"
    assert result["match_type"] == "no_match"
    assert result["status"] == "unknown"

def test_resolve_ingredient_normalization():
    ingredient_lookup =create_ingredient_lookup()

    result = resolve_ingredient("  MILK   POWDER  ", ingredient_lookup)

    assert result["normalized"] == "milk powder"
    assert result["canonical_name"] == "Milk"
    assert result["match_type"] == "exact_synonym"

@pytest.mark.parametrize("ingredient", [None, 123, [], {}])
def test_resolve_ingredient_invalid_input(ingredient):
    ingredient_lookup = create_ingredient_lookup()

    with pytest.raises(TypeError):
        resolve_ingredient(ingredient, ingredient_lookup)

@pytest.mark.parametrize("text, expected", [
    ("Milk, Sugar, Salt", ["Milk", "Sugar", "Salt"]),
    (" Milk , Sugar ", ["Milk", "Sugar"]),
    ("Wheat flour (62%), Sugar",
     ["Wheat flour (62%)", "Sugar"]),
    ("Vegetable oil (palm oil, sunflower oil), Salt",
     ["Vegetable oil (palm oil, sunflower oil)", "Salt"]),
    ("Milk", ["Milk"]),
    ("A (B (C, D)), E", ["A (B (C, D))", "E"]),
])
def test_split_ingredient_list(text, expected):
    assert split_ingredient_list(text) == expected


@pytest.mark.parametrize("text", ["", "   "])
def test_empty_ingredient_list(text):
    with pytest.raises(ValueError):
        split_ingredient_list(text)

def test_split_ingredient_list_normalizes_newlines():
    text = "Wheatflour\ncontains Gluten - Water"

    assert split_ingredient_list(text) == [
        "Wheatflour contains Gluten",
        "Water"
    ]


def test_split_ingredient_list_preserves_nested_components():
    text = "Wheatflour (with Wheatflour, Calcium Carbonate) - Water"

    assert split_ingredient_list(text) == [
        "Wheatflour (with Wheatflour, Calcium Carbonate)",
        "Water"
    ]


def test_split_ingredient_list_preserves_hyphen_inside_parentheses():
    text = "Yeast (Yeast - Vitamin D Yeast) - Water"

    assert split_ingredient_list(text) == [
        "Yeast (Yeast - Vitamin D Yeast)",
        "Water"
    ]

@pytest.mark.parametrize("text", [None, 123, []])
def test_invalid_ingredient_list(text):
    with pytest.raises(TypeError):
        split_ingredient_list(text)

@pytest.mark.parametrize("ingredient, expected", [
    ("Whole Wheat Flour", ["whole", "wheat", "flour"]),
    ("MILK POWDER", ["milk", "powder"]),
    ("  Sugar   Syrup  ", ["sugar", "syrup"]),
    ("Milk", ["milk"]),
    ("Wheat Flour 62%", ["wheat", "flour", "62%"]),
    ("Vitamin B12", ["vitamin", "b12"]),
])
def test_tokenize_ingredient(ingredient, expected):
    assert tokenize_ingredient(ingredient) == expected

@pytest.mark.parametrize("ingredient", [
    "",
    " ",
    "   ",
    "\t",
    "\n",
])
def test_tokenize_empty_ingredient(ingredient):
    with pytest.raises(ValueError):
        tokenize_ingredient(ingredient)

@pytest.mark.parametrize("ingredient", [
    None,
    123,
    12.5,
    [],
    {},
])
def test_tokenize_invalid_ingredient(ingredient):
    with pytest.raises(TypeError):
        tokenize_ingredient(ingredient)

@pytest.mark.parametrize("words, expected", [
    (["Playing", "Played", "Studies", "Connected"],
     ["play", "play", "studi", "connect"]),
    (["MILK", "Powder"], ["milk", "powder"]),
    (["Running", "Runs"], ["run", "run"]),
    ([], []),
])
def test_stem_words(words, expected):
    assert stem_words(words) == expected

@pytest.fixture
def ingredient_kb():
    return {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                },
                {
                    "name": "Dried milk",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-002",
                    "verification_status": "pending"
                }
            ]
        },
        "Semolina": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "regional",
                    "source_reference": "SOURCE-003",
                    "verification_status": "verified"
                }
            ]
        }
    }

def test_build_ingredient_lookup_basic(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert "milk" in result
    assert "milk powder" in result
    assert "dried milk" in result
    assert "semolina" in result
    assert "rava" in result


def test_canonical_name_is_preserved(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk"]["canonical_name"] == "Milk"
    assert result["semolina"]["canonical_name"] == "Semolina"


def test_synonym_maps_to_correct_canonical(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk powder"]["canonical_name"] == "Milk"
    assert result["rava"]["canonical_name"] == "Semolina"

def test_synonym_language_is_preserved(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk powder"]["language_code"] == "en"


def test_synonym_type_is_preserved(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["rava"]["synonym_type"] == "regional"


def test_source_reference_is_preserved(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk powder"]["source_reference"] == "SOURCE-001"


def test_verification_status_is_preserved(ingredient_kb):
    result = build_ingredient_lookup(ingredient_kb)

    assert result["milk powder"]["verification_status"] == "verified"
    assert result["dried milk"]["verification_status"] == "pending"

def test_lookup_normalizes_canonical_and_synonym_names():
    kb = {
        "  MILK  ": {
            "synonyms": [
                {
                    "name": "  MILK POWDER  ",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    result = build_ingredient_lookup(kb)

    assert "milk" in result
    assert "milk powder" in result


def test_duplicate_synonym_same_canonical():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                },
                {
                    "name": " MILK POWDER ",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    result = build_ingredient_lookup(kb)

    assert list(result).count("milk powder") == 1

def test_unverified_synonym_is_not_confirmed(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)
    result = resolve_ingredient_with_fuzzy(
        "Dried milk",lookup)

    assert result["status"] == "needs_review"
    assert result["match_type"] == "exact_synonym"
    assert result["verification_status"] == "pending"


def test_missing_source_for_verified_synonym_is_rejected():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": None,
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)


def test_pending_synonym_can_have_missing_source():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": None,
                    "verification_status": "pending"
                }
            ]
        }
    }

    result = build_ingredient_lookup(kb)

    assert result["milk powder"]["verification_status"] == "pending"
    assert result["milk powder"]["source_reference"] is None

def test_different_canonical_ingredients_cannot_share_synonym():
    kb = {
        "Semolina": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "regional",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        },
        "Wheat flour": {
            "synonyms": [
                {
                    "name": "Rava",
                    "language_code": "en",
                    "synonym_type": "regional",
                    "source_reference": "SOURCE-002",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)


def test_canonical_name_cannot_be_another_ingredients_synonym():
    kb = {
        "Milk": {
            "synonyms": []
        },
        "Wheat flour": {
            "synonyms": [
                {
                    "name": "Milk",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)

@pytest.mark.parametrize("kb", [
    None,
    [],
    "milk",
    123
])
def test_invalid_knowledge_base_type(kb):
    with pytest.raises(TypeError):
        build_ingredient_lookup(kb)


@pytest.mark.parametrize("canonical", [
    None,
    123,
    12.5,
    ("Milk",)
])
def test_invalid_canonical_name_type(canonical):
    kb = {
        canonical: {
            "synonyms": []
        }
    }

    with pytest.raises(TypeError):
        build_ingredient_lookup(kb)


def test_empty_canonical_name():
    kb = {
        "   ": {
            "synonyms": []
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)


def test_invalid_canonical_record():
    kb = {
        "Milk": "Milk powder"
    }

    with pytest.raises(TypeError):
        build_ingredient_lookup(kb)


@pytest.mark.parametrize("synonyms", [
    None,
    "Milk powder",
    123,
    {}
])
def test_invalid_synonyms_container(synonyms):
    kb = {
        "Milk": {
            "synonyms": synonyms
        }
    }

    with pytest.raises(TypeError):
        build_ingredient_lookup(kb)


def test_synonym_record_must_be_dictionary():
    kb = {
        "Milk": {
            "synonyms": ["Milk powder"]
        }
    }

    with pytest.raises(TypeError):
        build_ingredient_lookup(kb)

def test_synonym_name_cannot_be_empty():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": " ",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)

def test_missing_language_code_is_rejected():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)


def test_missing_synonym_type_is_rejected():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "source_reference": "SOURCE-001",
                    "verification_status": "verified"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)


def test_invalid_verification_status_is_rejected():
    kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk powder",
                    "language_code": "en",
                    "synonym_type": "alternative",
                    "source_reference": "SOURCE-001",
                    "verification_status": "approved"
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(kb)

def test_verified_synonym_exact_match(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)

    result = resolve_ingredient_with_fuzzy(
        "Milk powder",
        lookup
    )

    assert result["status"] == "matched"
    assert result["match_type"] == "exact_synonym"
    assert result["canonical_name"] == "Milk"


def test_pending_synonym_requires_review(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)

    result = resolve_ingredient_with_fuzzy(
        "Dried milk",
        lookup
    )

    assert result["status"] == "needs_review"
    assert result["canonical_name"] == "Milk"


def test_original_input_is_preserved(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)

    result = resolve_ingredient_with_fuzzy(
        "  MILK POWDER  ",
        lookup
    )

    assert result["input"] == "  MILK POWDER  "


def test_normalized_input_is_preserved(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)

    result = resolve_ingredient_with_fuzzy(
        "  MILK POWDER  ",
        lookup
    )

    assert result["normalized"] == "milk powder"


def test_exact_match_returns_provenance(ingredient_kb):
    lookup = build_ingredient_lookup(ingredient_kb)

    result = resolve_ingredient_with_fuzzy(
        "Milk powder",
        lookup
    )

    assert result["source_reference"] == "SOURCE-001"
    assert result["verification_status"] == "verified"
    assert result["language_code"] == "en"

def test_build_ingredient_lookup_detects_cross_canonical_collision():
    ingredient_kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Milk solids",
                    "language_code": "en",
                    "synonym_type": "common_name",
                    "verification_status": "pending",
                    "source_reference": None
                }
            ]
        },
        "Whey": {
            "synonyms": [
                {
                    "name": "Milk solids",
                    "language_code": "en",
                    "synonym_type": "common_name",
                    "verification_status": "pending",
                    "source_reference": None
                }
            ]
        }
    }

    with pytest.raises(ValueError):
        build_ingredient_lookup(ingredient_kb)


def test_build_ingredient_lookup_allows_same_canonical_duplicate():
    ingredient_kb = {
        "Milk": {
            "synonyms": [
                {
                    "name": "Dairy milk",
                    "language_code": "en",
                    "synonym_type": "common_name",
                    "verification_status": "pending",
                    "source_reference": None
                },
                {
                    "name": "Dairy milk",
                    "language_code": "en",
                    "synonym_type": "common_name",
                    "verification_status": "pending",
                    "source_reference": None
                }
            ]
        }
    }

    result = build_ingredient_lookup(ingredient_kb)

    assert result["dairy milk"]["canonical_name"] == "Milk"

def test_find_synonym_collisions_no_collisions():
    ingredient_kb = {
        "Milk": {
            "synonyms": [{"name": "Dried milk"}]
        },
        "Whey": {
            "synonyms": [{"name": "Whey protein"}]
        }
    }

    result = find_synonym_collisions(ingredient_kb)

    assert result == {}

def test_find_synonym_collisions_one_collision():
    ingredient_kb = {
        "Milk": {
            "synonyms": [{"name": "Milk solids"}]
        },
        "Whey": {
            "synonyms": [{"name": "Milk solids"}]
        }
    }

    result = find_synonym_collisions(ingredient_kb)

    assert result == {
        "milk solids": ["Milk", "Whey"]
    }

def test_find_synonym_collisions_multiple():
    ingredient_kb = {
        "Milk": {
            "synonyms": [
                {"name": "Milk solids"},
                {"name": "Dairy powder"}
            ]
        },
        "Whey": {
            "synonyms": [
                {"name": "Milk solids"},
                {"name": "Dairy powder"}
            ]
        },
        "Casein": {
            "synonyms": [
                {"name": "Milk solids"}
            ]
        }
    }

    result = find_synonym_collisions(ingredient_kb)

    assert result == {
        "milk solids": ["Casein", "Milk", "Whey"],
        "dairy powder": ["Milk", "Whey"]
    }

def test_find_synonym_collisions_case_insensitive():
    ingredient_kb = {
        "Milk": {
            "synonyms": [{"name": "MILK SOLIDS"}]
        },
        "Whey": {
            "synonyms": [{"name": "milk solids"}]
        }
    }

    result = find_synonym_collisions(ingredient_kb)

    assert result == {
        "milk solids": ["Milk", "Whey"]
    }

def test_find_synonym_collisions_empty_kb():
    assert find_synonym_collisions({}) == {}

@pytest.mark.parametrize("ingredient_kb", [
    None,
    [],
    "Milk"
])
def test_find_synonym_collisions_invalid_input(ingredient_kb):
    with pytest.raises(TypeError):
        find_synonym_collisions(ingredient_kb)

def test_find_synonym_collisions_invalid_record():
    ingredient_kb = {
        "Milk": []
    }

    with pytest.raises(TypeError):
        find_synonym_collisions(ingredient_kb)

def test_find_synonym_collisions_empty_synonym_name():
    ingredient_kb = {
        "Milk": {
            "synonyms": [{"name": "   "}]
        }
    }

    with pytest.raises(ValueError):
        find_synonym_collisions(ingredient_kb)

def test_find_synonym_collisions_does_not_modify_input():
    ingredient_kb = {
        "Milk": {
            "synonyms": [{"name": "Milk solids"}]
        },
        "Whey": {
            "synonyms": [{"name": "Milk solids"}]
        }
    }

    original = {
        "Milk": {"synonyms": [{"name": "Milk solids"}]},
        "Whey": {"synonyms": [{"name": "Milk solids"}]}
    }

    find_synonym_collisions(ingredient_kb)

    assert ingredient_kb == original

def test_find_synonym_collisions_rejects_non_list_synonyms():
    kb = {
        "Milk": {
            "synonyms": "Milk solids"
        }
    }

    with pytest.raises(TypeError):
        find_synonym_collisions(kb)


def test_find_synonym_collisions_rejects_non_dictionary_synonym():
    kb = {
        "Milk": {
            "synonyms": ["Milk solids"]
        }
    }

    with pytest.raises(TypeError):
        find_synonym_collisions(kb)


@pytest.mark.parametrize("name", [None, 123, [], {}])
def test_find_synonym_collisions_rejects_invalid_synonym_name(name):
    kb = {
        "Milk": {
            "synonyms": [{"name": name}]
        }
    }

    with pytest.raises(TypeError):
        find_synonym_collisions(kb)


def test_find_synonym_collisions_rejects_invalid_canonical_name():
    kb = {
        " ": {
            "synonyms": []
        }
    }

    with pytest.raises(ValueError):
        find_synonym_collisions(kb)


def test_split_hyphen_separated_ingredients():
    text = "Prawns - Wheatflour - Water - Rapeseed Oil"

    result = split_ingredient_list(text)

    assert result == [
        "Prawns",
        "Wheatflour",
        "Water",
        "Rapeseed Oil"
    ]


def test_split_commas_and_hyphens():
    text = "Milk, Sugar - Wheatflour, Water"

    result = split_ingredient_list(text)

    assert result == [
        "Milk",
        "Sugar",
        "Wheatflour",
        "Water"
    ]


def test_preserve_hyphen_inside_parentheses():
    text = "Yeast (Yeast - Vitamin D Yeast) - Sugar"

    result = split_ingredient_list(text)

    assert result == [
        "Yeast (Yeast - Vitamin D Yeast)",
        "Sugar"
    ]


def test_preserve_hyphenated_ingredient_name():
    text = "Semi-skimmed Milk - Sugar"

    result = split_ingredient_list(text)

    assert result == [
        "Semi-skimmed Milk",
        "Sugar"
    ]


def test_preserve_nested_commas_and_hyphens():
    text = (
        "Wheatflour (Calcium Carbonate, Iron, "
        "Niacin - Thiamin) - Sugar"
    )

    result = split_ingredient_list(text)

    assert result == [
        "Wheatflour (Calcium Carbonate, Iron, "
        "Niacin - Thiamin)",
        "Sugar"
    ]


def test_split_unicode_dash():
    text = "Milk – Sugar — Water"

    result = split_ingredient_list(text)

    assert result == ["Milk", "Sugar", "Water"]
