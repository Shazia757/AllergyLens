from sentence_transformers import SentenceTransformer, util

model=SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

ingredients = [
    "milk",
    "milk powder",
    "പാൽ",
    "പാൽപ്പൊടി",
    "almond flour"
]

embeddings=model.encode(
    ingredients,convert_to_tensor=True,
    normalize_embeddings=True
)

similarity=util.cos_sim(embeddings,embeddings)

print("Embedding shape:", embeddings.shape)
print("\nSimilarity matrix:")
print(similarity)
