# ABSA Studio — Aspect-Based Sentiment Analysis

A professional, explainable Aspect-Based Sentiment Analysis (ABSA) web application built with
Python, Scikit-learn, Pandas, Plotly, and Streamlit.

## Key Features
- **Clause-Level Mixed Sentiment Separation:** Splits contradictory reviews (e.g., *"Battery life is excellent, but the camera is poor."*) into individual aspect clauses so each aspect receives its own accurate polarity prediction.
- **Negation-Aware Preprocessing:** Expands contractions (`isn't` → `is not`) and generates negation-aware tokens (`neg_good`, `neg_lag`) to handle phrases like *"camera is not good"* and *"no lag"*.
- **8 Curated Aspect Categories:** `battery`, `camera`, `display`, `price`, `delivery`, `customer service`, `product quality`, and `performance` with longest-match regex detection that avoids cross-aspect false positives.
- **Interactive Single Review Analyzer:** Quick example buttons, XSS-safe inline highlighted review text, per-aspect probability bars, confidence scores, matched keywords, and extracted clause evidence.
- **Robust Batch CSV Analysis:** Supports UTF-8, UTF-8-SIG (Excel), CP1252, and Latin-1 encodings, automatic review-column suggestion, one-click 30-review sample demo loader, progress feedback, and CSV/JSON export.
- **Insights Dashboard:** Multi-filter analytics (aspect, sentiment, confidence, keyword search), KPI cards (Net Sentiment Score, Positive Share, Avg Confidence), 4 interactive Plotly charts, aspect performance scorecard, and downloadable reports.
- **Model & Evaluation Transparency:** Live 5-fold stratified cross-validation accuracy, macro precision/recall/F1, confusion matrix heatmap, fold-by-fold chart, dataset balance check, and top predictive TF-IDF features.

## Deploy Online (Permanent 24/7 HTTPS URL)
Ready-to-deploy configs (`Dockerfile`, `render.yaml`, `Procfile`, and GitHub Actions CI) are included. See [DEPLOY.md](DEPLOY.md) for step-by-step instructions for **Streamlit Community Cloud**, **Render**, and **Docker**.

## Quick Start (Windows)
Double-click `run_app.bat` **or** open a terminal in `ABSA_Project` and run:

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`.

## Setup (macOS / Linux)
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Run Automated Tests
```bash
pip install pytest
pytest -v
```

## Upload Your Own CSV
Upload any CSV containing a text column. The app automatically suggests common column names such as `review`, `feedback`, `comment`, or `text`, and lets you pick any column manually.

A ready-to-use 30-review demo dataset is included at `data/sample_reviews.csv` (and can also be loaded with one click inside the app).

## Training Data Format
`data/training_data.csv` contains 720 balanced labelled examples (90 per aspect × 8 aspects; 240 per sentiment) with three columns:
- `review`: customer review sentence
- `aspect`: target aspect category
- `sentiment`: `Positive`, `Neutral`, or `Negative`

## Project Structure
```text
ABSA_Project/
├── .streamlit/
│   └── config.toml          # Professional light theme & server config
├── app.py                   # 5-tab Streamlit web application
├── run_app.bat              # One-click Windows launcher
├── requirements.txt         # Runtime Python dependencies
├── README.md                # Setup & usage guide
├── PROJECT_REPORT.md        # Technical project report
├── data/
│   ├── training_data.csv    # 720 balanced labelled training examples
│   └── sample_reviews.csv   # 30 realistic mixed-sentiment demo reviews
├── src/
│   └── absa_engine.py       # Clause-aware ABSA NLP/ML engine
└── tests/
    └── test_absa_engine.py  # Automated unit & integration tests
```

## Academic & Scope Note
This application uses an explainable, supervised classical ML pipeline (Clause Segmentation + TF-IDF 1–3 grams + Balanced Logistic Regression). It requires no GPU or external API keys. Evaluation metrics shown inside the app are computed honestly using 5-fold stratified cross-validation on `data/training_data.csv`. For production deployment, validate on a separate unseen real-world test set.
