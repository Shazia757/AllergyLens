from utils.ingredient_processor import normalize_ingredient,build_ingredient_lookup
from sentence_transformers import util,SentenceTransformer

def retrieve_candidates(query,ingredient_lookup,model,top_k=3):
    if not isinstance(query,str):
        raise TypeError("Query must be a string")
    normalized_query=normalize_ingredient(query)

    if not isinstance(ingredient_lookup,dict):
        raise TypeError("Ingredient lookup must be a dictionary")

    if not isinstance(top_k,int) or isinstance(top_k,bool):
        raise TypeError("top_k must be an integer")

    if top_k<=0:
        raise ValueError("top_k must be greater than zero")

    if not callable(getattr(model,"encode",None)):
        raise TypeError("Model must provide an encode method")

    if not ingredient_lookup:
        return []
    aliases=list(ingredient_lookup.keys())

    query_embedding=model.encode(normalized_query,convert_to_tensor=True,normalize_embeddings=True)
    alias_embeddings = model.encode(
        aliases,
        convert_to_tensor=True,
        normalize_embeddings=True
    )
    similarities = util.cos_sim(
        query_embedding,
        alias_embeddings
    )[0]

    top_indices=similarities.argsort(descending=True)[:top_k]

    candidates=[]

    for index in top_indices:
        alias=aliases[index.item()]
        record=ingredient_lookup[alias]

        candidates.append({"alias":alias,"canonical_name":record["canonical_name"],
                           "similarity_score": float(similarities[index].clamp(-1.0, 1.0).item()),
            "language_code": record["language_code"],
            "verification_status": record["verification_status"],
            "source_reference": record["source_reference"],
            "decision": "candidate_only"})
    return candidates

model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)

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
                "name": "പാൽ",
                "language_code": "ml",
                "synonym_type": "translation",
                "source_reference": "SOURCE-002",
                "verification_status": "verified"
            }
        ]
    },
    "Almond flour": {
        "synonyms": [
            {
                "name": "ബദാം പൊടി",
                "language_code": "ml",
                "synonym_type": "translation",
                "source_reference": "SOURCE-003",
                "verification_status": "verified"
            }
        ]
    }
}

lookup = build_ingredient_lookup(ingredient_kb)

print("Lookup size:", len(lookup))
print("Lookup aliases:", list(lookup.keys()))

queries = [
    "പാൽപ്പൊടി",
    "milk powder",
    "ബദാം പൊടി"
]

for query in queries:
    print(f"\nQuery: {query}")
    results = retrieve_candidates(query, lookup, model, top_k=3)

    for result in results:
        print(result)