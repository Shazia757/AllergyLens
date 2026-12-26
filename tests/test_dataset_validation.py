import pandas as pd
import pytest
import numpy as np
from learning.dataset_validation import (validate_category_labels,parse_synonyms,
validate_status_labels,prepare_training_data)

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

