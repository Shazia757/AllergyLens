import pytest
from learning.nlp_stemming_demo import stem_words
from learning.nlp_ngrams_demo import generate_ngrams
from learning.nlp_stopwords_demo import remove_stop_words

@pytest.mark.parametrize("words, expected", [
    (["Playing", "Played", "Studies", "Connected"],
     ["play", "play", "studi", "connect"]),
    (["MILK", "Powder"], ["milk", "powder"]),
    (["Running", "Runs"], ["run", "run"]),
    ([], []),
])
def test_stem_words(words, expected):
    assert stem_words(words) == expected

@pytest.mark.parametrize("words", [
    "Playing",
    None,
    123,
    {},
])
def test_stem_words_invalid_input(words):
    with pytest.raises(TypeError):
        stem_words(words)


def test_stem_words_invalid_element():
    with pytest.raises(TypeError):
        stem_words(["Playing", 123, "Studies"])

@pytest.mark.parametrize("tokens, n, expected", [
    (["whole", "wheat", "flour"], 1,
     ["whole", "wheat", "flour"]),
    (["whole", "wheat", "flour"], 2,
     ["whole wheat", "wheat flour"]),
    (["whole", "wheat", "flour"], 3,
     ["whole wheat flour"]),
    (["milk"], 2, []),
    ([], 1, []),
    (["milk", "powder"], 1, ["milk", "powder"]),
])
def test_generate_ngrams(tokens, n, expected):
    assert generate_ngrams(tokens, n) == expected


@pytest.mark.parametrize("tokens", [
    "milk powder",
    None,
    123,
    {},
])
def test_generate_ngrams_invalid_tokens(tokens):
    with pytest.raises(TypeError):
        generate_ngrams(tokens, 1)


def test_generate_ngrams_invalid_token_element():
    with pytest.raises(TypeError):
        generate_ngrams(["milk", 123], 1)

@pytest.mark.parametrize("n", [0, -1])
def test_generate_ngrams_invalid_n_value(n):
    with pytest.raises(ValueError):
        generate_ngrams(["milk"], n)


@pytest.mark.parametrize("n", [2.5, "2", True, None])
def test_generate_ngrams_invalid_n_type(n):
    with pytest.raises(TypeError):
        generate_ngrams(["milk"], n)

def test_remove_stop_words():
    tokens = ["This", "product", "contains", "milk", "and", "wheat"]
    stop_words = ["this", "and"]

    assert remove_stop_words(tokens, stop_words) == [
        "product", "contains", "milk", "wheat"
    ]

def test_remove_stop_words_case_insensitive():
    tokens = ["THE", "Milk", "AND", "WHEAT"]
    stop_words = ["the", "and"]

    assert remove_stop_words(tokens, stop_words) == ["Milk", "WHEAT"]

@pytest.mark.parametrize("protected_word", [
    "not", "no", "without", "free", "contains"
])
def test_protected_words_are_preserved(protected_word):
    tokens = [protected_word, "milk"]
    stop_words = [protected_word, "milk"]

    assert remove_stop_words(tokens, stop_words) == [protected_word]

def test_protected_words_case_insensitive():
    tokens = ["NOT", "NO", "WITHOUT", "FREE", "CONTAINS"]
    stop_words = ["not", "no", "without", "free", "contains"]

    assert remove_stop_words(tokens, stop_words) == tokens

def test_repeated_tokens():
    tokens = ["milk", "wheat", "milk"]
    stop_words = ["and", "the"]

    assert remove_stop_words(tokens, stop_words) == [
        "milk", "wheat", "milk"
    ]

def test_token_order_preserved():
    tokens = ["wheat", "milk", "sugar", "salt"]
    stop_words = ["sugar"]

    assert remove_stop_words(tokens, stop_words) == [
        "wheat", "milk", "salt"
    ]

def test_empty_tokens():
    assert remove_stop_words([], ["the", "and"]) == []

def test_empty_stop_words():
    tokens = ["milk", "wheat"]

    assert remove_stop_words(tokens, []) == tokens

def test_original_tokens_unchanged():
    tokens = ["This", "contains", "milk"]
    original = tokens.copy()

    remove_stop_words(tokens, ["this"])

    assert tokens == original

@pytest.mark.parametrize("tokens", [
    None, "milk", 123, {}
])
def test_invalid_tokens_type(tokens):
    with pytest.raises(TypeError):
        remove_stop_words(tokens, [])

@pytest.mark.parametrize("stop_words", [
    None, "the", 123, {}
])
def test_invalid_stop_words_type(stop_words):
    with pytest.raises(TypeError):
        remove_stop_words(["milk"], stop_words)

@pytest.mark.parametrize("invalid_token", [
    None, 123, [], {}
])
def test_invalid_token_element(invalid_token):
    with pytest.raises(TypeError):
        remove_stop_words(["milk", invalid_token], [])

@pytest.mark.parametrize("invalid_word", [
    None, 123, [], {}
])
def test_invalid_stop_word_element(invalid_word):
    with pytest.raises(TypeError):
        remove_stop_words(["milk"], ["the", invalid_word])