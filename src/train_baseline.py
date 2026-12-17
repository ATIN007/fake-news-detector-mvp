import os
import time
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

SEED = 42
SPLIT_DIR = "data/splits"
MODEL_DIR = "models"

def get_input_series(df: pd.DataFrame, mode: str) -> pd.Series:
    title = df["title"].fillna("").astype(str)
    text = df["text"].fillna("").astype(str)
    if mode == "title":
        return title.str.lower()
    elif mode == "body":
        return text.str.lower()
    else:
        return (title + " " + text).str.lower()

def eval_preds(y_true, y_pred, y_prob_fake=None):
    res = {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "precision_fake": round(precision_score(y_true, y_pred, pos_label=0), 4),
        "recall_fake": round(recall_score(y_true, y_pred, pos_label=0), 4),
        "f1_fake": round(f1_score(y_true, y_pred, pos_label=0), 4),
        "macro_f1": round(f1_score(y_true, y_pred, average="macro"), 4),
    }
    if y_prob_fake is not None:
        res["roc_auc"] = round(roc_auc_score((y_true == 0).astype(int), y_prob_fake), 4)
    return res

def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    train_df = pd.read_csv(f"{SPLIT_DIR}/train.csv")
    val_df = pd.read_csv(f"{SPLIT_DIR}/val.csv")
    y_train = train_df["label"].values
    y_val = val_df["label"].values

    print("=== 1. INPUT MODE COMPARISON (Validation Set, default LR) ===")
    best_mode, best_mode_f1 = None, -1.0
    for mode in ["title", "body", "title+body"]:
        vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True)
        X_tr = vec.fit_transform(get_input_series(train_df, mode))
        X_va = vec.transform(get_input_series(val_df, mode))
        clf = LogisticRegression(max_iter=1000, random_state=SEED)
        clf.fit(X_tr, y_train)
        preds = clf.predict(X_va)
        probs_fake = clf.predict_proba(X_va)[:, 0]
        metrics = eval_preds(y_val, preds, probs_fake)
        print(f"Mode={mode:10s} | {metrics}")
        if metrics["f1_fake"] > best_mode_f1:
            best_mode_f1 = metrics["f1_fake"]
            best_mode = mode

    print(f"\nSelected input mode: {best_mode}")
    X_train_raw = get_input_series(train_df, best_mode)
    X_val_raw = get_input_series(val_df, best_mode)

    print("\n=== 2. TUNING LOGISTIC REGRESSION (Validation Set) ===")
    best_lr_cfg, best_lr_f1, best_vec, best_lr = None, -1.0, None, None
    for ngram in [(1, 1), (1, 2)]:
        vec = TfidfVectorizer(max_features=50000, ngram_range=ngram, sublinear_tf=True)
        X_tr = vec.fit_transform(X_train_raw)
        X_va = vec.transform(X_val_raw)
        for C in [0.5, 1.0, 2.0, 5.0]:
            clf = LogisticRegression(C=C, max_iter=1000, random_state=SEED)
            clf.fit(X_tr, y_train)
            preds = clf.predict(X_va)
            probs_fake = clf.predict_proba(X_va)[:, 0]
            m = eval_preds(y_val, preds, probs_fake)
            print(f"LR ngram={ngram} C={C} | {m}")
            if m["f1_fake"] > best_lr_f1:
                best_lr_f1 = m["f1_fake"]
                best_lr_cfg = {"mode": best_mode, "ngram": ngram, "C": C, "val_metrics": m}
                best_vec, best_lr = vec, clf

    print("\n=== 3. PASSIVE-AGGRESSIVE COMPARISON (Validation Set) ===")
    X_tr_best = best_vec.transform(X_train_raw)
    X_va_best = best_vec.transform(X_val_raw)
    pa = PassiveAggressiveClassifier(C=1.0, max_iter=1000, random_state=SEED)
    pa.fit(X_tr_best, y_train)
    pa_metrics = eval_preds(y_val, pa.predict(X_va_best))
    print(f"Passive-Aggressive (same TF-IDF) | {pa_metrics}")

    # Save best LR + vectorizer
    joblib.dump(best_vec, f"{MODEL_DIR}/tfidf_vectorizer.joblib")
    joblib.dump(best_lr, f"{MODEL_DIR}/logreg_model.joblib")
    with open(f"{MODEL_DIR}/baseline_config.json", "w") as f:
        json.dump(best_lr_cfg, f, indent=2)

    # Measure CPU latency per article (100 articles)
    sample_texts = X_val_raw.iloc[:100].tolist()
    t0 = time.perf_counter()
    for s in sample_texts:
        v = best_vec.transform([s])
        _ = best_lr.predict_proba(v)
    avg_ms = (time.perf_counter() - t0) / len(sample_texts) * 1000

    vec_mb = os.path.getsize(f"{MODEL_DIR}/tfidf_vectorizer.joblib") / (1024 * 1024)
    clf_mb = os.path.getsize(f"{MODEL_DIR}/logreg_model.joblib") / (1024 * 1024)
    print(f"\n=== SAVED BEST BASELINE ===")
    print(f"Config: {best_lr_cfg}")
    print(f"Avg CPU latency: {avg_ms:.2f} ms/article | Total size: {vec_mb + clf_mb:.2f} MB")

if __name__ == "__main__":
    main()
