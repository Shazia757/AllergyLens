import pandas as pd
import pytest
import numpy as np
from learning.dataset_validation import (validate_category_labels,parse_synonyms,
validate_status_labels,prepare_training_data,get_training_eligibility,filter_df)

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

def test_parse_malformed_synonyms():
    result = parse_synonyms("['Haldi', ")
    assert result == []

def test_parse_synonyms_non_list_value():
    result = parse_synonyms('"Milk solids"')
    assert result == []

@pytest.mark.parametrize("value",["[]",None,pd.NA])
def test_parse_synonyms_returns_empty_list_for_empty_or_missing_values(value):
    assert parse_synonyms(value)==[]

def test_parse_dictionary_value():
    result = parse_synonyms("{'name': 'Milk'}")
    assert result == []

def test_parse_numeric_value():
    result = parse_synonyms("123")
    assert result == []

@pytest.mark.parametrize("value",[""," ","\t"])
def test_empty_synonyms(value):
    assert parse_synonyms(value)==[]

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
    df=pd.DataFrame({"ingredient_name":['bread'],"category":["wheat"],"verification_status":['verified'],"data_quality_status":["complete"]})
    X,y= prepare_training_data(df)
    assert X.tolist()==["bread"]
    assert y.tolist()==["wheat"]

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