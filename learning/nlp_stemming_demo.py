import nltk

def stem_words(words):
    if not isinstance(words,list):
        raise TypeError("Words must be list")
    
    
    stem=nltk.PorterStemmer()
    stemmed_list=[]
    for word in words:
        if not isinstance(word,str):
            raise TypeError("Words must be string")
        normalized_word=word.lower()
        stemmed= stem.stem(normalized_word)
        stemmed_list.append(stemmed)
    return stemmed_list