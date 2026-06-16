# Daily Mirror News Analyser

A Streamlit web application that classifies Sri Lankan English news articles into five categories using a fine-tuned DistilBERT model, then lets you explore the results through EDA, sentiment analysis, extractive Q&A, and keyword extraction.

[![Hugging Face Spaces](https://img.shields.io/badge/Live%20Demo-Hugging%20Face%20Spaces-orange?logo=huggingface)](https://huggingface.co/spaces/Dineth0627/Daily-mirror-news-analyser)
[![Model](https://img.shields.io/badge/Model-Dineth0627%2Fdaily--mirror--news--classifier-blue?logo=huggingface)](https://huggingface.co/Dineth0627/daily-mirror-news-classifier_)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.41-red?logo=streamlit)](https://streamlit.io/)

---

## Overview

Upload a CSV of news articles, click **Classify**, and the app runs each article through a fine-tuned DistilBERT model to predict one of five categories. Four analysis tabs then open up on the right-hand panel.

| Category | Description |
|---|---|
| Business | Economy, finance, banking, markets |
| Opinion | Editorial and commentary |
| Political Gossip | Local political news and rumour |
| Sports | Cricket, football, athletics |
| World News | International coverage |

---

## Screenshots

### App — Upload & Classify
![App view](screenshots/app_view.png)

### EDA — Word Clouds, Bar Charts & Bigrams
![EDA tab](screenshots/eda.png)

### Sentiment Analysis
![Sentiment tab](screenshots/sentiment.png)

### Question & Answer
![Q&A tab](screenshots/q&a.png)

### Keywords & NER
![Keywords tab](screenshots/keywords.png)

---

## Features

- **News Classification** — DistilBERT fine-tuned on ~1,015 Daily Mirror articles; 91.2% accuracy, 0.911 macro F1
- **EDA Tab** — Class distribution bar chart, word-count box plots, per-class word clouds, top bigrams
- **Sentiment Tab** — TextBlob polarity scoring; donut chart, histogram, scatter plot across all records, breakdown by class
- **Q&A Tab** — Select any classified article, ask a free-form question; RoBERTa-SQuAD2 highlights the answer span in the article text
- **Keywords & NER Tab** — TF-IDF keyword chips per class; rule-based Named Entity Recognition (people/orgs, dates, amounts)
- **Download** — Export classified results as `output.csv` or sentiment results as `sentiment_output.csv`

---

## Model Details

### Classifier — `Dineth0627/daily-mirror-news-classifier_`

| Setting | Value |
|---|---|
| Base model | `distilbert-base-uncased` |
| Fine-tuned on | ~1,015 Daily Mirror news excerpts |
| Train / Val / Test split | 80 / 10 / 10 (stratified) |
| Epochs | 4 (early stopping, patience = 2) |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max token length | 128 |
| **Test accuracy** | **91.18%** |
| **Macro F1** | **0.911** |

Per-class F1:

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Business | 0.895 | 0.810 | 0.850 |
| Opinion | 0.850 | 0.810 | 0.829 |
| Political Gossip | 0.955 | 1.000 | 0.977 |
| Sports | 0.944 | 0.944 | 0.944 |
| World News | 0.913 | 1.000 | 0.955 |

### Q&A — `deepset/roberta-base-squad2`

Extractive question answering — no fine-tuning needed. Given an article as context, the model locates the answer span directly in the text.

---

## Project Structure

```
├── app/
│   ├── app.py               # Streamlit application
│   └── requirements.txt     # Python dependencies
├── Data/
│   ├── Business.xlsx
│   ├── Opinion.xlsx
│   ├── Political_gossip.xlsx
│   ├── Sports.xlsx
│   ├── World_news.xlsx
│   └── evaluation.csv       # Sample file for testing
├── screenshots/
│   ├── app_view.png
│   ├── eda.png
│   ├── sentiment.png
│   ├── q&a.png
│   └── keywords.png
└── Daily_Mirror_News_.ipynb # Full training notebook (Colab)
```

---

## Training Notebook

[`Daily_Mirror_News_.ipynb`](Daily_Mirror_News_.ipynb) covers the full ML pipeline run on Google Colab (T4 GPU):

1. **Data Preparation** — Load 5 Excel files, assign labels, deduplicate (~1,015 records)
2. **EDA** — Class distribution, word clouds, n-gram frequency, text length analysis
3. **Preprocessing** — 7-step pipeline (lowercase → URL removal → HTML stripping → digit removal → punctuation removal → whitespace collapse → stopword removal); no stemming to preserve DistilBERT's WordPiece subwords
4. **Model Selection** — DistilBERT chosen over BERT-base for its 40% smaller size with 97% retained accuracy on short texts
5. **Fine-Tuning** — Stratified 80/10/10 split, AdamW + linear warmup, early stopping on macro F1
6. **Evaluation** — Classification report, confusion matrix, per-class F1 chart
7. **Hub Deployment** — Model pushed to Hugging Face Hub

---

## Running Locally

### Prerequisites

- Python 3.10+
- ~2 GB disk space (model weights downloaded on first run)

### Steps

```bash
# 1. Clone the repo
git clone https://github.com/Dineth0627/News-Classification.git
cd News-Classification

# 2. Install dependencies
pip install -r app/requirements.txt

# 3. Run the app
streamlit run app/app.py
```

The app downloads both models from Hugging Face Hub automatically on first launch and caches them for subsequent runs.

### Testing with sample data

Upload `Data/evaluation.csv` — it contains 146 pre-labelled records and is the file used in the screenshots above.

---

## Tech Stack

| Component | Library / Model |
|---|---|
| Web framework | Streamlit 1.41 |
| Classification | `Dineth0627/daily-mirror-news-classifier_` (DistilBERT) |
| Q&A | `deepset/roberta-base-squad2` (RoBERTa) |
| Sentiment | TextBlob |
| Keywords | scikit-learn TF-IDF |
| NER | Rule-based regex |
| Visualisation | Plotly, Matplotlib, WordCloud |
| Data | pandas, numpy, openpyxl |
| NLP utilities | NLTK, Hugging Face Transformers, PyTorch |

---

## Dataset

~1,015 news excerpts scraped from [Daily Mirror Online](https://www.dailymirror.lk/) (Sri Lanka), covering five editorial sections. Each record contains a short article excerpt (median ~40 words). The dataset is included in the `Data/` folder as separate Excel files per category.
