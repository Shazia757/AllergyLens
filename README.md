# AllergyLens

**An Intelligent Multilingual Food Ingredient Recognition and Allergen Detection System**

## Overview

AllergyLens is a project focused on helping users identify food ingredients and detect potential allergens from food product labels.

The system aims to combine image processing, OCR, natural language processing, machine learning, and a verified ingredient knowledge base to provide explainable ingredient and allergen information.

## Current Development Status

The project is currently in its foundational development stage.

Completed learning and experiments:
- Python-based ingredient processing and cleaning.
- Data manipulation using NumPy and Pandas.
- Ingredient normalization and synonym matching experiments.
- Fuzzy string matching using RapidFuzz.
- Text feature extraction using Bag-of-Words and TF-IDF.
- Ingredient category classification experiments using Scikit-learn.

## Planned Core Features

- Food label image upload.
- Ingredient text extraction using OCR.
- Ingredient normalization and synonym recognition.
- English and Malayalam ingredient support.
- User-defined allergen profiles.
- Knowledge-based allergen detection.
- Explainable results with uncertainty handling.

## Technology Stack

- **Language:** Python
- **Data processing:** NumPy, Pandas
- **Machine Learning:** Scikit-learn
- **Text matching:** RapidFuzz
- **Development:** Jupyter Notebook, Git

Additional technologies will be introduced as development progresses.

## Project Structure

```text
AllergyLens/
├── data/
├── learning/
│   └── ml/
├── notebooks/
├── utils/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup

Clone the repository:

```bash
git clone https://github.com/Shazia757/AllergyLens.git
cd AllergyLens
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```cmd
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Important Safety Note

AllergyLens is intended as an assistive information system, not a medical diagnostic tool.

Allergen detection must rely on verified ingredient mappings and traceable references. Machine learning predictions or language models must not independently determine whether a food product is safe for consumption.

Uncertain or ambiguous ingredient matches must be clearly identified.

## Project Status

Under active development.