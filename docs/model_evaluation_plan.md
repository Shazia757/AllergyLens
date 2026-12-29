Current dataset status:
There are only 4 records which have pending verification. None of them are eligible for training. 3 of them belong to dairy and one of them is spice. Their synonyms require provenance review.
Their training is blocked due to these:
- No verified ground-truth records.
- Too few examples for a meaningful split.
- Severe class imbalance.
- No credible performance claims can be made.
Future splitting strategy
- Split only after sufficient records are verified.
- Keep aliases of the same canonical ingredient in the same partition to prevent data leakage.
- Use stratification only when class counts support it.
- Fix a random seed for reproducibility.
Evaluation strategy
- Per-class precision, recall and F1.
- Confusion matrix and support.
- Explicit false-negative review.
- Evaluate allergen detection separately from ingredient category classification.
Baseline plan
- TF-IDF + Logistic Regression.
- Train only when the dataset passes the quality gate.
- Compare against a simple baseline.
