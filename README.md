# VeriNews — AI-Based Fake News Detection System

A Streamlit application implementing the core workflow described in the project synopsis: text preprocessing, TF-IDF feature extraction, classical ML model comparison, FAKE/REAL screening, confidence display, evaluation metrics, visualizations and prediction history.

## 1. Run in VS Code (Windows PowerShell)

Open this folder in VS Code, then run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If Python 3.12 is unavailable, use `python -m venv .venv` with a supported Python 3.10–3.12 installation.

## 2. Dataset format

The app accepts a CSV with one text column and one label column. Recognized text names include `text`, `content`, `article`, `news`, `statement`, `body`; recognized label names include `label`, `class`, `target`, `category`, `status`.

Labels accepted: `FAKE` / `REAL`, `0` / `1` (0=FAKE, 1=REAL), `FALSE` / `TRUE`, and `UNRELIABLE` / `RELIABLE`.

Example:

```csv
text,label
"Example article text with enough words for classification",FAKE
"Another example article with enough words for classification",REAL
```

The dataset must have both classes and at least 10 usable records per class. For the ISOT dataset, combine `Fake.csv` and `True.csv` into one CSV and add a label column (`FAKE` for Fake.csv and `REAL` for True.csv). Ensure the text field contains article content.

## 3. Demo mode

The built-in corpus is a small illustrative dataset so the interface can be run immediately without downloading a dataset. It is not a benchmark dataset and its metrics must not be represented as research results. Use a reputable, sufficiently large dataset for the final project evaluation.

## 4. Streamlit Community Cloud deployment

1. Create a GitHub repository and push this complete project directory.
2. Open https://share.streamlit.io/ and sign in with GitHub.
3. Select **Create app**, choose the repository, branch (usually `main`) and main file path `app.py`.
4. Deploy. Streamlit installs packages from `requirements.txt`.
5. If deployment fails, inspect the app logs and confirm the Python/package versions.

Keep datasets reasonably sized for the cloud deployment. Do not commit private, licensed or sensitive data. Streamlit Community Cloud has resource limits; avoid installing heavyweight BERT/TensorFlow/PyTorch dependencies in the default requirements.

## 5. Project structure

```text
fake_news_detection_system/
├── app.py
├── requirements.txt
├── packages-advanced.txt
├── README.md
├── .gitignore
├── .streamlit/
│   └── config.toml
├── data/
│   └── README.md
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── preprocessing.py
    ├── modeling.py
    └── database.py
```

## 6. Algorithms and evaluation

The current implementation compares:
- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine
- Random Forest

TF-IDF uses unigram and bigram features. The app reports accuracy, fake-class precision, fake-class recall and fake-class F1-score, plus a confusion matrix. A stratified 80/20 holdout split is used in this starter implementation. The synopsis proposes 70/15/15 train/validation/test; adapt the split and model-selection procedure for the final experimental report.

## 7. Responsible use and limitations

This application is a text-classification screening aid, not a fact-checking engine. It does not establish whether a claim is true, inspect source credibility, search the web, or validate evidence. Model confidence is not proof and may be uncalibrated (particularly for Linear SVM). Do not use predictions as the sole basis for consequential decisions.

## 8. Future extensions

BERT/transformer fine-tuning, XGBoost, multilingual NLP, explainable AI, external fact-checking integrations, and multimodal text-image-video analysis are intentionally left as optional extensions. They require suitable datasets, evaluation and deployment resources.
