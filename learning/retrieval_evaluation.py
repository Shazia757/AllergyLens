from learning.candidate_retrieval import retrieve_candidates
from utils.ingredient_processor import build_ingredient_lookup
from sentence_transformers import SentenceTransformer

EVALUATION_CASES = [
    {
        "query": "milk powder",
        "expected": "Milk",
        "hard_negatives": ["Almond flour"]
    },
    {
        "query": "പാൽപ്പൊടി",
        "expected": "Milk",
        "hard_negatives": ["Almond flour"]
    },
    {
        "query": "ബദാം പൊടി",
        "expected": "Almond flour",
        "hard_negatives": ["Milk"]
    },
    {
        "query": "almond flour",
        "expected": "Almond flour",
        "hard_negatives": ["Milk"]
    }
]

def evaluate_retrieval(cases, ingredient_lookup, model, top_k=3):
    results = []

    for case in cases:
        candidates = retrieve_candidates(
            case["query"],
            ingredient_lookup,
            model,
            top_k=top_k
        )

        predicted = list(dict.fromkeys(
    candidate["canonical_name"]
    for candidate in candidates
))
        hard_negatives = case["hard_negatives"]

        hard_negative_ranked_first = bool(
    predicted and predicted[0] in hard_negatives
)

        expected = case["expected"]

        results.append({
            "query": case["query"],
            "expected": expected,
            "predicted": predicted,
            "hard_negative_ranked_first": hard_negative_ranked_first,
            "top_1_correct": bool(
                predicted and predicted[0] == expected
            ),
            "top_3_correct": expected in predicted[:3]
        })

    return results

def print_evaluation_report(results):
    for result in results:
        print(f"\nQuery: {result['query']}")
        print(f"Expected: {result['expected']}")
        print(f"Predicted: {result['predicted']}")
        print(f"Top-1 correct: {result['top_1_correct']}")
        print(f"Top-3 correct: {result['top_3_correct']}")
        print(
            f"Hard negative ranked first: "
            f"{result['hard_negative_ranked_first']}"
        )

if __name__=="__main__":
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
 model = SentenceTransformer(
    "paraphrase-multilingual-MiniLM-L12-v2"
)
 result= evaluate_retrieval(EVALUATION_CASES, lookup, model)
 print_evaluation_report(result)