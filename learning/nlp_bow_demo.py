from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer

documents = [
    "milk powder sugar",
    "milk wheat flour",
    "wheat flour sugar"
]

vectorizer = TfidfVectorizer()

X = vectorizer.fit_transform(documents)

print("Vocabulary:")
print(vectorizer.get_feature_names_out())

print("TF-IDF matrix:")
print(X.toarray())

bow_vectorizer = CountVectorizer()
bow_matrix = bow_vectorizer.fit_transform(documents)

tfidf_vectorizer = TfidfVectorizer()
tfidf_matrix = tfidf_vectorizer.fit_transform(documents)

print("BoW:")
print(bow_vectorizer.get_feature_names_out())
print(bow_matrix.toarray())

print("\nTF-IDF:")
print(tfidf_vectorizer.get_feature_names_out())
print(tfidf_matrix.toarray())
