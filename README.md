# Natural Language Processing — ML & Deep Learning Implementations

**Practical NLP portfolio project progressing from classical Machine Learning text classification to Deep Learning sequence modeling with Keras LSTM.**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-Keras-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![NLTK](https://img.shields.io/badge/NLTK-NLP-green)](https://www.nltk.org/)
[![NLP](https://img.shields.io/badge/Focus-NLP-0A66C2)](https://github.com/SadiqCodex/NLP-Learning-Project)
[![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Implemented-success)](https://github.com/SadiqCodex/NLP-Learning-Project)
[![Deep Learning](https://img.shields.io/badge/Deep%20Learning-LSTM%20Artifacts-important)](https://github.com/SadiqCodex/NLP-Learning-Project)

---

## Overview

This repository documents a hands-on journey through **Natural Language Processing**, moving from traditional **Machine Learning** pipelines to **Deep Learning** approaches.

- **`NLP_With_ML.ipynb`** implements an end-to-end emotion text classification workflow using classical NLP features (Bag of Words / TF-IDF) and scikit-learn classifiers.
- **`models/`** stores trained Deep Learning artifacts for a quote-oriented **LSTM** model (Embedding → LSTM → Softmax), including tokenizer and sequence-length metadata.
- **`NLP_With_DL.ipynb`** is present as the intended Deep Learning notebook entry point; the notebook file is currently empty in the repository, so DL details below are reconstructed from the saved model artifacts.

The project is designed as a **learning and implementation portfolio** for recruiters, ML/NLP engineers, and GitHub reviewers who want to see practical NLP skills rather than theory alone.

---

## Objectives

- Build a complete classical NLP classification pipeline: cleaning → vectorization → training → evaluation
- Apply core text preprocessing techniques used in production-style NLP workflows
- Compare Bag of Words and TF-IDF representations with Multinomial Naive Bayes and Logistic Regression
- Progress into Deep Learning for NLP using word embeddings and LSTM sequence modeling
- Persist reusable DL artifacts (model weights, tokenizer, sequence length) for inference and further experimentation

---

## NLP Implementations

### 1. Classical NLP with Machine Learning

**Notebook:** [`NLP_With_ML.ipynb`](https://github.com/SadiqCodex/NLP-Learning-Project/blob/main/NLP_With_ML.ipynb)

| Area | Implementation (from notebook) |
|---|---|
| **Objective** | Multi-class **emotion classification** from text |
| **Dataset** | `train.txt` loaded as semicolon-separated (`sep=';'`) columns: `text`, `emotion`. Path used in the notebook: `/Workspace/Users/.../train.txt` (Databricks-style path). The dataset file is **not included** in this repository. |
| **Labels** | Emotion labels are discovered via `df['emotion'].unique()` and mapped to integers. Exact label names/counts are not stored in notebook outputs. |
| **Text preprocessing** | Lowercasing; punctuation removal; digit removal; URL removal (`http`/`www`/`https`); non-ASCII filtering (emoji/special character cleanup); English stopword removal with NLTK |
| **Feature extraction** | `CountVectorizer` (Bag of Words); `TfidfTransformer` applied on BoW features |
| **Train/test split** | `train_test_split(..., test_size=0.20, random_state=42)` |
| **Algorithms** | `MultinomialNB` on BoW; `MultinomialNB` on TF-IDF; `LogisticRegression(max_iter=1000)` on TF-IDF |
| **Training process** | Fit vectorizers on train text; transform train/test; fit each classifier on the corresponding feature matrix |
| **Evaluation** | `accuracy_score` / `model.score` on the held-out test set |
| **Results / outputs** | Notebook cells were saved **without executed outputs**, so accuracy values are not documented in the repository and are not reported here |
| **Key concepts learned** | Text cleaning, stopword filtering, BoW vs TF-IDF, probabilistic vs linear classification for text |

#### Pipeline summary

```text
Raw text;emotion
   → lowercase / clean / remove stopwords
   → CountVectorizer (BoW)
   → MultinomialNB
   → TfidfTransformer
   → MultinomialNB + LogisticRegression
   → accuracy evaluation
```

---

### 2. Deep Learning for NLP (LSTM)

**Notebook:** [`NLP_With_DL.ipynb`](https://github.com/SadiqCodex/NLP-Learning-Project/blob/main/NLP_With_DL.ipynb)

> **Repository status:** `NLP_With_DL.ipynb` is currently an empty file (0 bytes). The Deep Learning work is evidenced by the trained artifacts in [`models/`](https://github.com/SadiqCodex/NLP-Learning-Project/tree/main/models). The details below are taken from those artifacts only.

| Area | Evidence from `models/` |
|---|---|
| **Objective** | Quote-oriented sequence modeling with an LSTM (artifact name: `quote_lstm_model.h5`) |
| **Corpus signal** | Keras `Tokenizer` fit on **3,038** documents; vocabulary size **8,978**; frequent tokens include quote-like language (e.g., *love*, *life*, *people*) |
| **Text representation** | Keras `Tokenizer` (`num_words=8978`, `lower=True`) + fixed sequence length **`max_len = 745`** |
| **Model architecture** | Keras `Sequential`: `Embedding(8978 → 50)` → `LSTM(128)` → `Dense(8978, softmax)` |
| **Input shape** | `(batch_size, 745)` |
| **Training configuration** | Loss: `categorical_crossentropy`; Metric: `accuracy`; Optimizer: `Adam` (learning rate `0.001`); Keras `3.14.1` / TensorFlow backend |
| **Interpretation** | Softmax over the full vocabulary (8,978 units) is consistent with **next-token / language-modeling style** prediction rather than small-label classification |
| **Results / metrics** | Training history and final accuracy are **not stored** in the repository |
| **Key concepts demonstrated** | Tokenization, word embeddings, LSTM sequence modeling, categorical cross-entropy training, model serialization |

#### Verified architecture

```text
Input (sequence length = 745)
  → Embedding(input_dim=8978, output_dim=50)
  → LSTM(units=128, return_sequences=False)
  → Dense(units=8978, activation=softmax)
```

---

## NLP Concepts Covered

Based on what is actually present in the notebook and model artifacts:

| Category | Concepts |
|---|---|
| **Text preprocessing** | Lowercasing, punctuation removal, number removal, URL cleaning, non-ASCII/emoji filtering |
| **Tokenization** | Whitespace splitting for stopword filtering (ML); Keras `Tokenizer` (DL artifacts) |
| **Stopword handling** | NLTK English stopwords |
| **Feature representation** | Bag of Words (`CountVectorizer`), TF-IDF (`TfidfTransformer`) |
| **Word embeddings** | Trainable Keras `Embedding` layer (50-dimensional) |
| **Classification** | Multinomial Naive Bayes, Logistic Regression (emotion classification) |
| **Neural networks** | Dense output layer with softmax |
| **Sequence modeling** | LSTM (128 units) |
| **Deep Learning for NLP** | Embedding + LSTM pipeline for quote-related sequence prediction |

> Not present in the current repository code/artifacts: stemming, lemmatization, transformer models, deployment APIs, or documented production serving.

---

## Machine Learning vs Deep Learning

| Aspect | Machine Learning (`NLP_With_ML.ipynb`) | Deep Learning (`models/` artifacts) |
|---|---|---|
| **Task focus** | Emotion text classification | Quote-oriented LSTM sequence modeling |
| **Text features** | Sparse BoW / TF-IDF vectors | Learned dense embeddings |
| **Model family** | MultinomialNB, LogisticRegression | Embedding + LSTM + Softmax |
| **Label space** | Emotion classes (integer-encoded) | Vocabulary-sized softmax (8,978 tokens) |
| **Primary libraries** | scikit-learn, NLTK, pandas | TensorFlow / Keras |
| **Artifacts saved** | None in repo | `quote_lstm_model.h5`, `tokenizer.pkl`, `max_len.pkl` |
| **Documented metrics** | Not saved in notebook outputs | Not saved in repository |

---

## Models Directory

Path: [`models/`](https://github.com/SadiqCodex/NLP-Learning-Project/tree/main/models)

| File | Role |
|---|---|
| `quote_lstm_model.h5` | Trained Keras Sequential LSTM model (Embedding → LSTM → Dense/softmax) |
| `tokenizer.pkl` | Serialized Keras `Tokenizer` used to convert text to integer sequences (`num_words=8978`, fit on 3,038 documents) |
| `max_len.pkl` | Saved maximum/padded sequence length used by the model (`745`) |

These artifacts are the reproducible Deep Learning outputs of the project and can be loaded for inspection or inference once the DL notebook source is restored/shared.

---

## Technology Stack

Libraries and tools verified from notebook imports and/or model artifacts:

- **Language / environment:** Python, Jupyter Notebook
- **Data handling:** NumPy, pandas
- **Visualization (imported):** Matplotlib, Seaborn
- **Classical ML / NLP:** scikit-learn, NLTK
- **Deep Learning:** TensorFlow, Keras
- **Serialization:** pickle, HDF5 (`.h5`)

---

## Repository Structure

```text
NLP-Learning-Project/
├── NLP_With_ML.ipynb          # Classical NLP emotion classification (BoW / TF-IDF)
├── NLP_With_DL.ipynb          # Deep Learning notebook placeholder (currently empty)
├── models/
│   ├── quote_lstm_model.h5    # Trained Embedding + LSTM + Softmax model
│   ├── tokenizer.pkl          # Fitted Keras Tokenizer
│   └── max_len.pkl            # Sequence length (745)
└── README.md
```

> No `requirements.txt` or `LICENSE` file is currently included in the repository.

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/SadiqCodex/NLP-Learning-Project.git
cd NLP-Learning-Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

There is no `requirements.txt` in this repository. Install the packages used by the notebooks/artifacts:

```bash
pip install numpy pandas scikit-learn nltk matplotlib seaborn tensorflow jupyter
```

Download required NLTK resources (also done inside the ML notebook):

```python
import nltk
nltk.download("punkt")
nltk.download("stopwords")
```

### 4. Prepare the ML dataset

`NLP_With_ML.ipynb` expects a semicolon-separated text file with columns:

```text
text;emotion
```

Update the `pd.read_csv(...)` path in the notebook to point to your local `train.txt`.

### 5. Launch Jupyter and run

```bash
jupyter notebook
```

Then open:

1. `NLP_With_ML.ipynb`
2. `NLP_With_DL.ipynb` (currently empty; use `models/` to inspect the trained LSTM artifacts)

---

## How to Explore

Recommended study order:

1. **Start with [`NLP_With_ML.ipynb`](https://github.com/SadiqCodex/NLP-Learning-Project/blob/main/NLP_With_ML.ipynb)**  
   Learn classical NLP fundamentals: cleaning, BoW/TF-IDF, and baseline classifiers.

2. **Inspect [`models/`](https://github.com/SadiqCodex/NLP-Learning-Project/tree/main/models)**  
   Review the saved LSTM architecture, tokenizer vocabulary, and sequence length to understand the Deep Learning stage.

3. **Extend [`NLP_With_DL.ipynb`](https://github.com/SadiqCodex/NLP-Learning-Project/blob/main/NLP_With_DL.ipynb)**  
   Rebuild or document the training workflow that produced `quote_lstm_model.h5` for a complete ML → DL narrative.

This order mirrors the learning progression from sparse classical features to neural sequence models.

---

## Results & Observations

### Machine Learning notebook

- Implements a full preprocessing + vectorization + classification workflow for emotion detection.
- Compares three modeling setups: Naive Bayes (BoW), Naive Bayes (TF-IDF), and Logistic Regression (TF-IDF).
- **No executed metric outputs are stored** in the notebook; accuracy figures are therefore not claimed here.

### Deep Learning artifacts

- Confirmed architecture: Embedding (50-d) + LSTM (128) + Softmax over 8,978 tokens.
- Tokenizer corpus: 3,038 documents; sequence length fixed at 745.
- Training setup uses Adam + categorical cross-entropy + accuracy.
- **Final validation/test scores are not present** in the repository.

---

## Key Learnings

- End-to-end classical NLP pipeline design for text classification
- Practical text cleaning and stopword handling with NLTK
- Feature engineering trade-offs between Bag of Words and TF-IDF
- Applying Multinomial Naive Bayes and Logistic Regression to text features
- Deep Learning NLP building blocks: tokenization, embeddings, and LSTM sequence modeling
- Persisting Keras models and preprocessing artifacts for reuse

---

## Future Improvements

Proposed extensions (not yet implemented):

- Restore and publish the full source for `NLP_With_DL.ipynb` (data loading, training loop, generation/inference demos)
- Add the emotion dataset (or a public sample) and a `requirements.txt` for reproducible setup
- Persist ML model artifacts and evaluation reports (accuracy, classification report, confusion matrix)
- Add richer DL evaluation: perplexity/accuracy curves, sample quote generation, temperature sampling
- Experiment with bidirectional LSTM, dropout regularization, or pretrained embeddings (GloVe/FastText)
- Explore modern transformer baselines (e.g., DistilBERT) for emotion classification comparison
- Add a lightweight inference script that loads `models/` artifacts without needing the notebook

---

## Author

**Sadik Mohammad**

GitHub: [https://github.com/SadiqCodex](https://github.com/SadiqCodex)

Repository: [https://github.com/SadiqCodex/NLP-Learning-Project](https://github.com/SadiqCodex/NLP-Learning-Project)

---

## License

No license file is currently included in this repository. All rights remain with the author unless a license is added later.
