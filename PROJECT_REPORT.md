# Project Report: ABSA Studio — Aspect-Based Sentiment Analysis

## Abstract
ABSA Studio is a web-based Aspect-Based Sentiment Analysis system that detects product and
service aspects inside customer reviews, separates contradictory clauses, and classifies each
aspect's sentiment as **Positive**, **Neutral**, or **Negative** with calibrated confidence
probabilities. Results are presented through an interactive five-tab analytics dashboard.

## Problem Statement
Traditional sentiment analysis assigns one polarity score to an entire review, hiding mixed
opinions. A review such as *"Battery life is excellent and the display is beautiful, but the
camera is poor"* contains both strong praise and clear criticism. Businesses need aspect-level
signals to prioritize improvements accurately.

## Objectives
1. Accurately detect eight core aspects using transparent, longest-match domain vocabularies.
2. Split multi-opinion reviews into sentiment-coherent clauses before classification.
3. Handle contractions and short-window negations (*"not good"*, *"no lag"*).
4. Support single-review inspection, batch CSV analysis across encodings, and interactive dashboards.
5. Provide honest cross-validation metrics and explainable top TF-IDF feature weights.

## Methodology
1. **Text Normalization:** URL removal, contraction expansion, and negation-token enrichment (`neg_*`).
2. **Aspect Detection:** Pre-compiled longest-match regex across 8 aspect categories, avoiding ambiguous single words that create false positives.
3. **Clause Segmentation:** Splits reviews on sentence boundaries, contrastive conjunctions (`but`, `although`, `however`, `yet`, etc.), and dual-aspect coordinating separators.
4. **Vectorization & Classification:** Paired `aspect + clause` inputs are transformed using TF-IDF (unigrams through trigrams, sublinear TF) and classified with class-balanced Logistic Regression.
5. **Evaluation & Visualization:** Stratified 5-fold cross-validation computes accuracy, macro precision/recall/F1, and confusion matrix heatmaps directly inside the Streamlit + Plotly interface.

## Tools & Technologies
Python, Scikit-learn, Pandas, NumPy, Streamlit, Plotly, and Pytest.

## Limitations
- Aspect extraction uses a curated dictionary and may miss implicit opinions or heavily misspelled words.
- Sarcasm and nuanced domain slang remain challenging for linear bag-of-n-grams classifiers.
- Metrics reflect cross-validation on the curated training dataset; real-world deployment should use an expanded, human-annotated holdout test set.

## Future Enhancements
- Expand training data with domain-specific real customer reviews.
- Add transformer-based ABSA models (e.g., DeBERTa / SetFit) for implicit aspects and sarcasm.
- Add multilingual support (e.g., Urdu and Roman Urdu).
- Integrate database persistence and scheduled review ingestion.
