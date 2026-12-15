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

# hyperparameter possibilities
maxFeatures = [10000, 20000, 30000, 40000, 50000]
ngramRanges = [1, 2, 3]
maxDfs = [85, 90, 95, 100]
alpha = 0.0001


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

    # variables for storing the most optimized hyperparameters
    final_training_scores = []
    final_validation_scores = []
    final_training_loss = []
    final_validation_loss = []
    final_training_acc = 0
    final_validation_acc = 0
    final_test_acc = 0
    final_classification_report_training = ""
    final_classification_report_validation = ""
    final_classification_report_test = ""
    final_hyperparameters = {}


    for maxFeature in maxFeatures:
        for ngramRange in ngramRanges:
            for maxDf in maxDfs:
                # vectorize using tf idf
                vectorizer = TfidfVectorizer(max_features = maxFeature, ngram_range = (1, ngramRange), max_df = maxDf, stop_words = 'english')
                X_train_tfidf = vectorizer.fit_transform(X_train)

                X_val_tfidf = vectorizer.transform(X_val)
                X_test_tfidf = vectorizer.transform(X_test)

                epochs = 3
                model = SGDClassifier(loss='log_loss', max_iter = 10000, random_state = 67, alpha = alpha)

                batch_size = 512
                n_batches = (X_train_tfidf.shape[0] - 1) // batch_size + 1
                training_scores = []
                validation_scores = []
                training_loss = []
                validation_loss = []

                # store score per patch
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

                # save to final variables if the validation acc is higher than the current highest
                if accuracy_score(y_val, model.predict(X_val_tfidf)) > final_validation_acc:
                    final_training_scores = training_scores
                    final_validation_scores = validation_scores
                    final_training_loss = training_loss
                    final_validation_loss = validation_loss
                    final_training_acc = accuracy_score(y_train, model.predict(X_train_tfidf))
                    final_validation_acc = accuracy_score(y_val, model.predict(X_val_tfidf))
                    # stored but not looked at; allows us to not rerun once we find the best hyperparameters
                    final_test_acc = accuracy_score(y_test, model.predict(X_test_tfidf))
                    final_classification_report_training = classification_report(y_train, model.predict(X_train_tfidf), digits=4)
                    final_classification_report_validation = classification_report(y_val, model.predict(X_val_tfidf), digits=4)
                    final_classification_report_test = classification_report(y_test, model.predict(X_test_tfidf), digits=4)
                    final_hyperparameters["maxFeature"] = maxFeature
                    final_hyperparameters["ngramRange"] = ngramRange
                    final_hyperparameters["maxDf"] = maxDf

    # print out the accuracy scores and classification reports of the model with the best validation score
    print(f"Final hyperparameters: maxFeatures = {final_hyperparameters["maxFeature"]}, ngramRange = {final_hyperparameters["ngramRange"]}, maxDf = {final_hyperparameters["maxDf"]}")
    print("Training Set:")
    print(f"Accuracy: {final_training_acc}\n")
    print(final_classification_report_training + "\n")
    print("Validation Set:\n")
    print(f"Accuracy: {final_validation_acc}\n")
    print(final_classification_report_validation + "\n")
    print("Test Set:\n")
    print(f"Accuracy: {final_test_acc}\n")
    print(final_classification_report_test + "\n")
    return {"training_scores": final_training_scores, "validation_scores": final_validation_scores, "training_loss": final_training_loss, "validation_loss": final_validation_loss}