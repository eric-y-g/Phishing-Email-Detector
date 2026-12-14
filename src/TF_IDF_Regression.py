import numpy as np
import csv
from types import SimpleNamespace
from typing import Any
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, classification_report, log_loss
from pathlib import Path

#https://www.kaggle.com/code/stpeteishii/tf-idf-based-ai-detection/notebook


PROJECT_ROOT = Path.cwd()
if not (PROJECT_ROOT / "Data").is_dir():
    PROJECT_ROOT = PROJECT_ROOT.parent

DATA_DIR = PROJECT_ROOT / "Data" / "prepared" / "all"

MAX_FEATURES = 50000
NGRAM_RANGE = 3
MAX_DF = 85
ALPHA = 0.0001


def read_split(split: str) -> tuple[list, list]:
    path = DATA_DIR / f"{split}.csv"
    csv.field_size_limit(32 * 1024 * 1024)
    with path.open(encoding="utf-8", newline="") as file:
        rows = []
        labels = []
        for row in csv.DictReader(file):
            label = int(row["label"])
            subject = "" if row.get("subject", "") is None else row.get("subject", "")
            body = "" if row.get("body", "") is None else row.get("body", "")
            rows.append(subject + ("\n") + body)
            labels.append(label)
            
    return rows, labels

def tfidf_train_validation_by_batch():
    X_train, y_train = read_split("train")
    X_val, y_val = read_split("val")
    X_test, y_test = read_split("test")

    vectorizer = TfidfVectorizer(max_features = MAX_FEATURES, ngram_range = (1, NGRAM_RANGE), max_df = MAX_DF, stop_words = 'english')
    X_train_tfidf = vectorizer.fit_transform(X_train)

    X_val_tfidf = vectorizer.transform(X_val)
    X_test_tfidf = vectorizer.transform(X_test)

    epochs = 3
    model = SGDClassifier(loss='log_loss', max_iter = 10000, random_state = 67, alpha = ALPHA)

    batch_size = 512
    n_batches = (X_train_tfidf.shape[0] - 1) // batch_size + 1
    training_scores = []
    validation_scores = []
    training_loss = []
    validation_loss = []
    for epoch in range(epochs):
        for i in range(n_batches):
            start = i * batch_size
            end = min(start + batch_size, X_train_tfidf.shape[0])
            X_batch = X_train_tfidf[start:end]
            y_batch = y_train[start:end]

            model.partial_fit(X_batch, y_batch, classes=[0,1])
            training_scores.append(accuracy_score(y_train, model.predict(X_train_tfidf)))
            validation_scores.append(accuracy_score(y_val, model.predict(X_val_tfidf)))
            training_loss.append(log_loss(y_train, model.predict_proba(X_train_tfidf)))
            validation_loss.append(log_loss(y_val, model.predict_proba(X_val_tfidf)))

    print(accuracy_score(y_val, model.predict(X_val_tfidf)))
    print(classification_report(y_val, model.predict(X_val_tfidf), digits=4))
    return {"training_scores": training_scores, "validation_scores": validation_scores, "training_loss": training_loss, "validation_loss": validation_loss}