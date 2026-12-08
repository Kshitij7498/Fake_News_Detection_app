import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

def _build_models():
    return {
      "Logistic Regression": Pipeline([("tfidf",TfidfVectorizer(max_features=30000, ngram_range=(1,2), min_df=1, max_df=0.98, sublinear_tf=True)),("clf",LogisticRegression(max_iter=1000, class_weight="balanced"))]),
      "Multinomial Naive Bayes": Pipeline([("tfidf",TfidfVectorizer(max_features=30000, ngram_range=(1,2))),("clf",MultinomialNB(alpha=0.5))]),
      "Linear SVM": Pipeline([("tfidf",TfidfVectorizer(max_features=30000, ngram_range=(1,2), sublinear_tf=True)),("clf",LinearSVC(class_weight="balanced"))]),
      "Random Forest": Pipeline([("tfidf",TfidfVectorizer(max_features=12000, ngram_range=(1,2))),("clf",RandomForestClassifier(n_estimators=160, random_state=42, class_weight="balanced", n_jobs=-1))])
    }

def train_and_compare(data):
    X = data["text"].astype(str)
    y = data["label"].astype(str)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    models = _build_models()
    rows, fitted = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        rows.append({
          "Model":name,
          "Accuracy":accuracy_score(y_test,pred),
          "Precision":precision_score(y_test,pred,pos_label="FAKE",zero_division=0),
          "Recall":recall_score(y_test,pred,pos_label="FAKE",zero_division=0),
          "F1-score":f1_score(y_test,pred,pos_label="FAKE",zero_division=0)
        })
        fitted[name] = model
    metrics = pd.DataFrame(rows).sort_values("F1-score",ascending=False).reset_index(drop=True)
    best_name = metrics.iloc[0]["Model"]
    best_pred = fitted[best_name].predict(X_test)
    cm = confusion_matrix(y_test,best_pred,labels=["FAKE","REAL"])
    return {"models":fitted,"metrics":metrics,"best_model_name":best_name,
            "confusion_matrix":cm,"dataset_size":len(data)}

def predict_text(text, model):
    label = str(model.predict([text])[0])
    probabilities = {}
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
        classes = model.named_steps["clf"].classes_
        probabilities = {str(c):float(p) for c,p in zip(classes,probs)}
        confidence = float(np.max(probs))
    elif hasattr(model.named_steps["clf"], "decision_function"):
        score = float(np.ravel(model.decision_function([text]))[0])
        # A normalized display score, not a calibrated probability.
        confidence = float(1.0 / (1.0 + np.exp(-min(abs(score), 20))))
        probabilities = {"Decision-score confidence (not calibrated)":confidence}
    return {"label":label,"confidence":confidence,"probabilities":probabilities}
