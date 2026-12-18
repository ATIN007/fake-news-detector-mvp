# Veritas — AI-Based Fake News Style Analyzer

A calibrated **writing-style analyzer** paired with live **Google Fact Check Tools (`ClaimReview`)** lookups. Veritas evaluates stylistic similarity to labelled fake vs. real news articles, highlights token-level linguistic signals, abstains on borderline cases, and surfaces published third-party fact-checks—without claiming to verify factual truth from raw text alone.

**Live Demo:** `[https://fake-news-detector-mvp-7dduxefncesgmu9zymaqeh.streamlit.app/]`

## Table of Contents

- Introduction
- Problem Definition
- Project Structure
- Dataset & Leakage Prevention
- Models & Performance
- Error Analysis & Limitations
- Visuals & Reports
- Prerequisites
- Getting Started
- Author

## Introduction

Veritas is an end-to-end NLP and machine learning project built for **ML Sprint 2026**. It combines leakage-controlled dataset engineering, a fast TF-IDF + Logistic Regression baseline, a temperature-scaled DistilBERT transformer, token-level explainability, and a live Gradio web application with URL extraction and Google Fact Check API integration.

## Problem Definition

Automated fake-news classifiers trained on static datasets cannot independently verify real-world factual truth, and naïve models often memorize publisher names or output overconfident probabilities on ambiguous text.

Veritas addresses this by separating **stylistic risk detection** from **factual verification**:

- **Calibrated Style Signals:** Temperature-scaled DistilBERT (`T = 1.4192`) and a lightweight TF-IDF + Logistic Regression baseline score linguistic style rather than outlet identity.
- **Selective Abstention:** Articles with calibrated fake probability in `[0.35, 0.65]` return **Uncertain** instead of forcing a confident guess, and inputs under **50 words** are rejected as out of distribution.
- **Token-Level Attribution:** Highlights exact phrases pushing the prediction toward Real or Fake (`Input × Gradient` for DistilBERT; `coef × tfidf` for Logistic Regression).
- **Live Fact-Check Context:** Queries the Google Fact Check Tools API (`ClaimReview`) using the article's headline/opening claim to display published fact-checker ratings with source links.

## Project Structure

```text
fake-news-mvp/
├── app.py                        # Gradio web app (UI, URL fetcher, attribution, Fact Check API)
├── models/
│   ├── distilbert_model/         # Fine-tuned DistilBERT weights & tokenizer (hosted on HF Hub for deploy)
│   ├── tfidf_vectorizer.joblib   # Fitted TF-IDF vectorizer
│   └── logreg_model.joblib       # Trained Logistic Regression baseline (2.07 MB combined)
├── reports/
│   ├── calibration_curve.png     # Reliability diagram before/after temperature scaling
│   ├── distilbert_cm.png         # DistilBERT held-out test confusion matrix
│   ├── baseline_cm.png           # TF-IDF + LR held-out test confusion matrix
│   ├── distilbert_test_metrics.json
│   ├── baseline_test_metrics.json
│   ├── distilbert_errors.csv
│   └── baseline_errors.csv
├── src/
│   └── inspect_errors.py         # Utility to inspect misclassified test articles
├── DATA_CARD.md                  # Dataset provenance, cleaning log, and licensing
├── requirements.txt              # Python dependencies
├── .gitignore                    # Excludes .env, caches, and large local artifacts
└── README.md
```

## Dataset & Leakage Prevention

- **Source:** **WELFake** dataset (CC BY 4.0) — `72,134` raw articles cleaned down to **`59,776` articles**.
- **Labels (Hand-Verified & Inverted):**
  - `0`: **Fake**
  - `1`: **Real**
- **Leakage Controls Applied Before Splitting:**
  - Stripped publisher and byline cues (`(Reuters)`, `- The New York Times`, `- Breitbart`, `Getty Images`, `@handles`) so models learn writing style instead of outlet names.
  - Removed exact duplicates and near-duplicates via **MinHash LSH (`threshold = 0.85`)** *prior* to splitting.
  - Filtered out articles shorter than **50 words** (short headlines are out of distribution).
  - Stratified **70 / 15 / 15** train/validation/test split (`seed = 42`), yielding **8,967 held-out test articles**.

See `DATA_CARD.md` for full dataset documentation.

## Models & Performance

Evaluated on the **8,967 held-out WELFake test articles**:

| Model | Accuracy | Precision (Fake) | Recall (Fake) | F1 (Fake) | Macro-F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| **TF-IDF + Logistic Regression** | 0.9587 | 0.9535 | 0.9511 | 0.9523 | 0.9580 | 0.9922 |
| **DistilBERT (`T = 1.4192`)** | **0.9903** | **0.9909** | **0.9866** | **0.9888** | **0.9901** | **0.9993** |

- **Baseline Efficiency:** TF-IDF + Logistic Regression runs in **0.72 ms/article** with a **2.07 MB** artifact footprint.
- **Temperature Scaling:** Optimal temperature `T = 1.4192` reduced validation Expected Calibration Error (ECE) from **0.0070 → 0.0026**.
- **Abstention Band:** Predictions with `P(Fake) ∈ [0.35, 0.65]` output **Uncertain** rather than forcing a binary verdict.

> **In-Domain Note:** The metrics above reflect held-out in-domain performance on WELFake. Real-world accuracy on newer or non-US news is lower due to domain and temporal shift; Veritas is designed as a writing-style aid alongside published fact-checks, not an autonomous truth oracle.

## Error Analysis & Limitations

Manual audit of **20 sampled DistilBERT test errors** (`reports/distilbert_errors.csv`):

| Failure Mode | Direction | Count | Share | Key Pattern |
|---|---|---:|---:|---|
| **Opinion, Commentary & First-Person Essays** | Real → Fake | 6 | 30% | Informal or persuasive prose mimics sensationalist style |
| **Fake Posts Embedding Real Quotes / Neutral Tone** | Fake → Real | 5 | 25% | Direct quotes from mainstream outlets (*WaPo*, *NBC NY*) mask partisan framing |
| **Non-Standard Formats & Lifestyle Content** | Real → Fake | 4 | 20% | Book reviews, how-to guides, *Factbox*, and *Timeline* layouts |
| **Political Entity / Topic Bias** | Real → Fake | 2 | 10% | Straight investigative reporting on high-frequency political figures |
| **Edge Cases (Non-English, Satire, Missing Title)** | Mixed | 3 | 15% | French *NYT* article (English-only model), satire, and missing title |

- **Abstention Catch:** 2 of the 20 sampled errors (`0.6347`, `0.6109`) are automatically caught by the `[0.35, 0.65]` **Uncertain** band in the live app.
- **Key Limitations:** English-only (`distilbert-base-uncased`), minimum 50-word input requirement, and sensitivity to opinion/commentary pieces.

## Visuals & Reports

### Web Application Interface



*(Replace `reports/app_screenshot.png` with a screenshot of the final deployed UI.)*

### Calibration Reliability Curve



### Held-Out Test Confusion Matrices





## Prerequisites

- Python **3.10+**
- Dependencies listed in `requirements.txt`
- A free **Google Fact Check Tools API** key (optional; app runs style analysis even without it)

## Getting Started

1. **Clone the repository:**

   ```bash
   git clone <https://github.com/ATIN007/fake-news-detector-mvp.git>
   cd fake-news-mvp
   ```

2. **Create and activate a virtual environment:**

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   *(On macOS/Linux: `source .venv/bin/activate`)*

3. **Install dependencies:**

   ```powershell
   pip install -r requirements.txt
   ```

4. **Configure your Google Fact Check API key:**

   Create a `.env` file in the project root (gitignored):

   ```env
   GOOGLE_FACTCHECK_API_KEY=your_api_key_here
   ```

5. **Run the web application:**

   ```powershell
   python app.py
   ```

   Open `http://127.0.0.1:7860` in your browser.

## Author

- **`ATIN KUMAR GURIA`** — `[GitHub Profile URL]`
- Built for **ML Sprint 2026**
