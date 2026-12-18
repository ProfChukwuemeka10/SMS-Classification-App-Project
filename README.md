# 📱 SMS Spam Classifier

An end-to-end Machine Learning web application that classifies SMS messages as **Spam** or **Ham** (safe) using a tuned Random Forest pipeline. The app consists of a **FastAPI** backend (deployed on Vercel) and a **Streamlit** frontend (deployed on Streamlit Community Cloud).

---

## 🔗 Live Demo

| Service | URL |
|---|---|
| 🚀 **Streamlit App (Frontend)** | [https://sms-classification-app-project-hnvzkcrpznxzk3aokscyrr.streamlit.app/](https://sms-classification-app-project-hnvzkcrpznxzk3aokscyrr.streamlit.app/) |
| ⚡ **FastAPI Backend (Vercel)** | [https://sms-classification-app-project-xh2b.vercel.app/](https://sms-classification-app-project-xh2b.vercel.app/) |
| 📂 **GitHub Repository** | [ProfChukwuemeka10/SMS-Classification-App-Project](https://github.com/ProfChukwuemeka10/SMS-Classification-App-Project) |

> **How to use the demo:** Open the Streamlit app, paste an SMS message, and click **Analyze Message**. You'll get a **Spam / Ham** prediction with a confidence score.

---

## 📖 Table of Contents

- [Overview](#-overview)
- [Features](#-features)
- [Architecture](#-architecture)
- [Project Structure](#-project-structure)
- [Dataset](#-dataset)
- [Machine Learning Pipeline](#-machine-learning-pipeline)
- [Model Details](#-model-details)
- [API Reference](#-api-reference)
- [Local Development Setup](#-local-development-setup)
- [Running Locally](#-running-locally)
- [Deployment](#-deployment)
- [Troubleshooting](#-troubleshooting)
- [Tech Stack](#-tech-stack)
- [Future Improvements](#-future-improvements)
- [License](#-license)

---

## 📌 Overview

SMS spam is a persistent problem — millions of scam, phishing, and promotional messages are sent every day. This project builds a complete, production-ready classifier that:

1. **Cleans and preprocesses** SMS text (lowercasing, punctuation removal, stopword removal, lemmatization).
2. **Extracts features** using a TF-IDF vectorizer.
3. **Trains a Random Forest classifier** on the spam/ham dataset.
4. **Exposes the model** through a FastAPI REST endpoint.
5. **Serves a friendly UI** through Streamlit.

The model, tokenizer/lemmatizer pipeline, and NLTK corpora are all bundled so the app works with zero external downloads at runtime.

---

## ✨ Features

- ✅ Clean and modern **Streamlit UI** with confidence score display
- ✅ **FastAPI** backend with `/` (health) and `/predict` endpoints
- ✅ **TF-IDF + Random Forest** pipeline (pickled with `scikit-learn`)
- ✅ **NLTK** text preprocessing (stopwords + WordNet lemmatization)
- ✅ **Offline-ready**: `nltk_data` is committed to the repo
- ✅ **Cloud-deployed** (Vercel + Streamlit Cloud)
- ✅ Interactive API docs at `/docs` (Swagger UI)
- ✅ Fully documented REST interface

---

## 🏗️ Architecture

```
┌────────────────────────┐        HTTP POST /predict         ┌────────────────────────┐
│  Streamlit Frontend    │ ───────────────────────────────▶ │  FastAPI Backend       │
│  (Streamlit Cloud)     │ ◀─────────────────────────────── │  (Vercel)              │
│  frontend/app.py       │        JSON {label, confidence}  │  backend/main.py       │
└────────────────────────┘                                  └───────────┬────────────┘
                                                                        │
                                                                        ▼
                                                          ┌────────────────────────┐
                                                          │  SMS Spam Pipeline     │
                                                          │  TextCleaner → TF-IDF  │
                                                          │  → Random Forest       │
                                                          │  (sms_rf_pipeline.pkl) │
                                                          └────────────────────────┘
```

---

## 📁 Project Structure

```
SMS classification/
├── README.md
├── vercel.json
├── .gitignore
│
├── backend/                        # FastAPI backend
│   ├── main.py                     # FastAPI app (routes, model loading)
│   ├── sms_rf_pipeline.pkl         # Trained model pipeline
│   ├── requirements.txt            # Python dependencies
│   ├── nltk_data/                  # NLTK corpora (committed for offline use)
│   │   └── corpora/
│   │       ├── stopwords/
│   │       ├── wordnet/
│   │       └── omw-1.4/
│   └── Sms_classification_with_Pipeline.ipynb
│
└── frontend/                       # Streamlit frontend
    ├── app.py                      # Streamlit UI
    ├── requirements.txt
    └── .streamlit.txt
```


## 📊 Dataset

The project uses a **combined SMS spam/ham dataset** (`combined_dataset.csv`) with the following characteristics:

| Metric | Value |
|---|---|
| **Total samples** | 10,961 |
| **Ham (not spam)** | 8,555 (78%) |
| **Spam** | 2,406 (22%) |
| **Features** | `target`, `text` |
| **Avg message length** | ~530 characters |
| **Avg word count** | ~118 words |

### Class Balance

```
ham  ████████████████████████████████████████████████ 8555
spam ██████████████ 2406
```

The dataset is moderately imbalanced; the pipeline handles this via stratified train/test splitting.


## 🤖 Machine Learning Pipeline

The pipeline is built as a single `scikit-learn` **`Pipeline`** object for reliable inference:

```
┌─────────────────────────────────────────────────────────────────┐
│  1. TextCleaner (custom transformer)                            │
│     • lowercase                                                 │
│     • strip punctuation / non-alphanumerics                     │
│     • collapse whitespace                                       │
│     • remove stopwords (NLTK English)                           │
│     • lemmatize (WordNet)                                       │
│     • drop 1-character tokens                                   │
├─────────────────────────────────────────────────────────────────┤
│  2. TfidfVectorizer                                             │
│     • unigrams + bigrams                                        │
│     • sublinear TF                                              │
├─────────────────────────────────────────────────────────────────┤
│  3. RandomForestClassifier                                      │
│     • tuned hyperparameters                                     │
│     • balanced class handling                                   │
└─────────────────────────────────────────────────────────────────┘
```

### Training Workflow (from `Sms_classification_with_Pipeline.ipynb`)

1. **Load dataset** → `pd.read_csv("./combined_dataset.csv")`
2. **Validate** → check for nulls, class distribution
3. **Exploratory analysis** → character/word/sentence counts
4. **Build pipeline** → `TextCleaner` + `TfidfVectorizer` + `RandomForestClassifier`
5. **Train/test split** → stratified split
6. **Train** → `pipeline.fit(X_train, y_train)`
7. **Evaluate** → accuracy, F1, precision, recall, confusion matrix
8. **Serialize** → `pickle.dump(pipeline, open("sms_rf_pipeline.pkl", "wb"))`

## 🧠 Model Details

| Item | Value |
|---|---|
| **Algorithm** | Random Forest (`RandomForestClassifier`) |
| **Feature Extractor** | `TfidfVectorizer` |
| **Preprocessing** | Custom `TextCleaner` (NLTK) |
| **Artifact** | `sms_rf_pipeline.pkl` |
| **Output** | `prediction` (0/1), `label` ("ham"/"spam"), `confidence` (0–1) |
| **Framework** | `scikit-learn` |

### Confidence Interpretation

- `confidence` = **probability of spam** (`predict_proba(...)[0][1]`)
- When `label == "spam"`, confidence is the spam probability
- When `label == "ham"`, the UI displays `100 - confidence` as ham confidence


| Field | Type | Description |
|---|---|---|
| `prediction` | int | `0` = ham, `1` = spam |
| `label` | string | `"ham"` or `"spam"` |
| `confidence` | float | Spam probability (0–1) |


## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| **Language** | Python 3.10+ |
| **ML** | scikit-learn, NLTK |
| **Data** | pandas, NumPy |
| **Backend API** | FastAPI, Uvicorn |
| **Frontend UI** | Streamlit |
| **HTTP client** | requests |
| **Backend hosting** | Vercel |
| **Frontend hosting** | Streamlit Community Cloud |
| **Version control** | Git / GitHub |

---

## 🔮 Future Improvements

- [ ] Add batch prediction endpoint (`/predict_batch`)
- [ ] Migrate `TextCleaner` to its own module and re-pickle for cleaner deployment
- [ ] Add unit tests with `pytest`
- [ ] Add input length validation and rate limiting
- [ ] Try additional models (LinearSVC, XGBoost, LightGBM) and compare metrics
- [ ] Add model monitoring and logging
- [ ] Add a confidence threshold slider on the UI
- [ ] Support multilingual SMS
- [ ] Add Dockerfile + `docker-compose` for local reproducibility
- [ ] Add GitHub Actions CI (lint + test)

---

## 📄 License

This project is licensed under the **MIT License**. See `LICENSE` for details.

---

## 🙏 Acknowledgements

- [NLTK](https://www.nltk.org/) for text preprocessing
- [scikit-learn](https://scikit-learn.org/) for the ML pipeline
- [FastAPI](https://fastapi.tiangolo.com/) for the REST backend
- [Streamlit](https://streamlit.io/) for the interactive UI
- [Vercel](https://vercel.com/) and [Streamlit Community Cloud](https://streamlit.io/cloud) for free hosting
