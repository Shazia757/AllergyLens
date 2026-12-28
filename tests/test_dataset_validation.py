import pandas as pd
import pytest
import numpy as np
from learning.dataset_validation import (validate_category_labels,parse_synonyms,
validate_status_labels,prepare_training_data,get_training_eligibility,filter_df,
validate_ingredient_names,validate_normalized_names)

def test_valid_categories():
    df=pd.DataFrame({
    "category":["Dairy","Spice","Grain"]
})
    assert validate_category_labels(df) is True

def test_missing_category_values():
    df = pd.DataFrame({
        "category": ["Dairy", None]
    })
    with pytest.raises(ValueError):
     validate_category_labels(df)

def test_empty_category():
    df = pd.DataFrame({
        "category": ["Dairy", ""]
    })

    with pytest.raises(ValueError):
        validate_category_labels(df)

def test_whitespace_category():
    df = pd.DataFrame({
        "category": ["Dairy", "   "]
    })

    with pytest.raises(ValueError):
            validate_category_labels(df)

def test_non_string_category():
    df = pd.DataFrame({
        "category": ["Dairy", 123]
    })

    with pytest.raises(ValueError):
        validate_category_labels(df)

def test_missing_category_column():
    df = pd.DataFrame({
        "ingredient_name": ["Milk", "Turmeric"]
    })

    with pytest.raises(ValueError):
        validate_category_labels(df)

def test_parse_synonyms_with_missing_value():

    result = parse_synonyms(np.nan)

    assert result == []

def test_parse_valid_synonyms():
    result = parse_synonyms("['Haldi', 'Indian saffron']")
    assert result == ['Haldi', 'Indian saffron']

@pytest.mark.parametrize("value", ["[]", None, pd.NA, ""])
def test_parse_synonyms_returns_empty_list_for_empty_or_missing_values(value):
    assert parse_synonyms(value) == []

def test_parse_malformed_synonyms():
    with pytest.raises(ValueError):
        parse_synonyms("['Haldi', ")

def test_parse_synonyms_non_list_value():
    with pytest.raises(ValueError):
        parse_synonyms('"Milk solids"')

@pytest.mark.parametrize("value",["[]",None,pd.NA])
def test_parse_synonyms_returns_empty_list_for_empty_or_missing_values(value):
    assert parse_synonyms(value)==[]

def test_parse_dictionary_value():
    with pytest.raises(ValueError):
        parse_synonyms("{'name': 'Milk'}")

def test_parse_numeric_value():
    with pytest.raises(ValueError):
        parse_synonyms("123")

def test_parse_synonyms_rejects_non_string_items():
    with pytest.raises(ValueError):
        parse_synonyms("['Haldi', 123]")


def test_parse_synonyms_rejects_empty_synonym():
    with pytest.raises(ValueError):
        parse_synonyms("['Haldi', '   ']")

@pytest.mark.parametrize(
    "value",
    [
        "[]",
        None,
        pd.NA,
        np.nan,
        ""
    ]
)
def test_empty_synonyms(value):
    assert parse_synonyms(value) == []

def test_valid_status():
    df=pd.DataFrame({
        "data_quality_status":["complete","incomplete"],
        "verification_status":['verified',"pending"]
    })
    assert validate_status_labels(df) is True

@pytest.mark.parametrize("verification,quality",[ 
    ("invalid", "complete"),
        ("verified", "invalid"),
        ("", "complete"),
        ("pending", None)])
def test_invalid_statuses(verification,quality):
    df=pd.DataFrame({"verification_status":[verification],"data_quality_status":[quality]})
    with pytest.raises(ValueError):
     validate_status_labels(df)

def test_missing_status_column():
    df=pd.DataFrame({'verification_status':['verified']})
    with pytest.raises(ValueError):
         validate_status_labels(df)

@pytest.mark.parametrize("ingredient_name,category,verification_status,data_quality_status",[("biscuit","wheat","pending","incomplete"),
                                   ("  ","wheat","verified","complete"),(None,"wheat","verified","complete"),
                                   ("biscuit","wheat","pending","complete"),("biscuit","wheat","verified","incomplete"),
                                   ])
def test_invalid_dfs(ingredient_name,category,verification_status,data_quality_status):
    df=pd.DataFrame({'ingredient_name':[ingredient_name],"category":[category],"verification_status":[verification_status],
                     "data_quality_status":[data_quality_status]})
    with pytest.raises(ValueError):
            prepare_training_data(df)

        
def test_valid_df():
    df = pd.DataFrame({
        "ingredient_name": ["bread"],
        "ingredient_name_normalized": ["bread"],
        "category": ["wheat"],
        "allergen_label": ["Wheat"],
        "verification_status": ["verified"],
        "data_quality_status": ["complete"],
        "synonyms": ["[]"]
    })

    X, y = prepare_training_data(df)

    assert X.tolist() == ["bread"]
    assert y.tolist() == ["wheat"]

def test_get_training_eligibility():
    df = pd.DataFrame({
        "verification_status": [
            "verified", "pending", "verified", "pending"
        ],
        "data_quality_status": [
            "complete", "complete", "incomplete", "incomplete"
        ]
    })
    result = get_training_eligibility(df)

    expected = pd.Series(
        [True, False, False, False],
        index=df.index
    )

    pd.testing.assert_series_equal(result, expected)

def test_get_training_eligibility_empty_dataframe():
    df = pd.DataFrame(columns=[
        "verification_status",
        "data_quality_status"
    ])

    result = get_training_eligibility(df)

    assert isinstance(result, pd.Series)
    assert len(result) == 0

def test_get_training_eligibility_missing_column():
    df = pd.DataFrame({
        "verification_status": ["verified"]
    })

    with pytest.raises(ValueError):
        get_training_eligibility(df)

def test_filter_df_returns_only_eligible_records():
    df = pd.DataFrame({
        "ingredient_name": ["Milk", "Whey", "Turmeric", "Casein"],
        "verification_status": [
            "verified", "pending", "verified", "pending"
        ],
        "data_quality_status": [
            "complete", "complete", "incomplete", "incomplete"
        ]
    })

    result = filter_df(df)

    assert result["ingredient_name"].tolist() == ["Milk"]

def test_filter_df_no_eligible_records():
    df = pd.DataFrame({
        "ingredient_name": ["Milk", "Whey"],
        "verification_status": ["pending", "verified"],
        "data_quality_status": ["complete", "incomplete"]
    })

    with pytest.raises(ValueError):
        filter_df(df)

def test_filter_df_missing_status_column():
    df = pd.DataFrame({
        "ingredient_name": ["Milk"],
        "verification_status": ["verified"]
    })

    with pytest.raises(ValueError):
        filter_df(df)

def test_filter_df_preserves_original_index():
    df = pd.DataFrame({
        "ingredient_name": ["Milk", "Whey", "Turmeric"],
        "verification_status": ["pending", "verified", "verified"],
        "data_quality_status": ["complete", "complete", "incomplete"]
    }, index=[10, 20, 30])

    result = filter_df(df)

    assert result.index.tolist() == [20]

def test_get_training_eligibility_missing_verification_column():
    df = pd.DataFrame({
        "data_quality_status": ["complete"]
    })

    with pytest.raises(ValueError):
        get_training_eligibility(df)

@pytest.mark.parametrize("ingredient", [
    "Milk",
    "Milk Powder",
    "Semolina",
])
def test_validate_ingredient_names_valid(ingredient):
    df = pd.DataFrame({
        "ingredient_name": [ingredient]
    })

    assert validate_ingredient_names(df) is True

@pytest.mark.parametrize("ingredient", [
    "",
    "   ",
    None,
    123,
])
def test_validate_ingredient_names_invalid(ingredient):
    df = pd.DataFrame({
        "ingredient_name": [ingredient]
    })

    with pytest.raises(ValueError):
        validate_ingredient_names(df)

def test_validate_ingredient_names_missing_column():
    df = pd.DataFrame({
        "category": ["Dairy"]
    })

    with pytest.raises(ValueError, match="Ingredient column does not exist"):
        validate_ingredient_names(df)

def test_validate_ingredient_names_detects_invalid_row():
    df = pd.DataFrame({
        "ingredient_name": ["Milk", "Wheat", "   "]
    })

    with pytest.raises(ValueError, match="Empty ingredient names exist"):
        validate_ingredient_names(df)

def test_validate_normalized_names_valid():
    df = pd.DataFrame({
        "ingredient_name": ["Milk Powder", "SEMOLINA", " Milk  Powder "],
        "ingredient_name_normalized": ["milk powder", "semolina", "milk powder"]
    })

    assert validate_normalized_names(df) is True

def test_validate_normalized_names_mismatch():
    df = pd.DataFrame({
        "ingredient_name": ["Milk Powder"],
        "ingredient_name_normalized": ["milk"]
    })

    with pytest.raises(ValueError, match="Normalized name mismatch"):
        validate_normalized_names(df)

def test_validate_normalized_names_missing_value():
    df = pd.DataFrame({
        "ingredient_name": ["Milk Powder"],
        "ingredient_name_normalized": [None]
    })

    with pytest.raises(ValueError):
        validate_normalized_names(df)

def test_validate_normalized_names_missing_ingredient():
    df = pd.DataFrame({
        "ingredient_name": [None],
        "ingredient_name_normalized": ["milk powder"]
    })

    with pytest.raises((ValueError, TypeError)):
        validate_normalized_names(df)

def test_validate_normalized_names_missing_column():
    df = pd.DataFrame({
        "ingredient_name": ["Milk Powder"]
    })

    with pytest.raises(ValueError, match="Missing required column"):
        validate_normalized_names(df)

def test_validate_normalized_names_empty_name():
    df = pd.DataFrame({
        "ingredient_name": ["   "],
        "ingredient_name_normalized": [""]
    })

    with pytest.raises(ValueError, match="Ingredient cannot be empty"):
        validate_normalized_names(df)