import os, json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)

os.makedirs("reports", exist_ok=True)
vec = joblib.load("models/tfidf_vectorizer.joblib")
clf = joblib.load("models/logreg_model.joblib")

val_df = pd.read_csv("data/splits/val.csv")
test_df = pd.read_csv("data/splits/test.csv")

def prep(df):
    return (df["title"].fillna("").astype(str) + " " + df["text"].fillna("").astype(str)).str.lower()

# 1. Uncertain band check on Validation Set
X_val = vec.transform(prep(val_df))
y_val = val_df["label"].values
p_fake_val = clf.predict_proba(X_val)[:, 0]

print("=== BASELINE UNCERTAIN BAND OPTIONS (Val Set) ===")
for low, high in [(0.40, 0.60), (0.35, 0.65), (0.30, 0.70), (0.25, 0.75)]:
    answered = (p_fake_val <= low) | (p_fake_val >= high)
    preds_ans = np.where(p_fake_val[answered] >= high, 0, 1)
    print(f"Band [{low:.2f}, {high:.2f}] -> Coverage: {answered.mean()*100:.2f}% | Accuracy on answered: {accuracy_score(y_val[answered], preds_ans)*100:.2f}%")

# 2. Held-out Test Set Evaluation
X_test = vec.transform(prep(test_df))
y_test = test_df["label"].values
p_fake_test = clf.predict_proba(X_test)[:, 0]
y_pred = clf.predict(X_test)

metrics = {
    "model": "TF-IDF + Logistic Regression",
    "accuracy": round(accuracy_score(y_test, y_pred), 4),
    "precision_fake": round(precision_score(y_test, y_pred, pos_label=0), 4),
    "recall_fake": round(recall_score(y_test, y_pred, pos_label=0), 4),
    "f1_fake": round(f1_score(y_test, y_pred, pos_label=0), 4),
    "f1_real": round(f1_score(y_test, y_pred, pos_label=1), 4),
    "macro_f1": round(f1_score(y_test, y_pred, average="macro"), 4),
    "roc_auc": round(roc_auc_score((y_test == 0).astype(int), p_fake_test), 4),
}
print("\n=== BASELINE HELD-OUT TEST METRICS ===")
print(json.dumps(metrics, indent=2))

with open("reports/baseline_test_metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# 3. Confusion Matrix
cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Greens", xticklabels=["Fake (0)", "Real (1)"], yticklabels=["Fake (0)", "Real (1)"])
plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("TF-IDF + LR Confusion Matrix (Test)")
plt.tight_layout()
plt.savefig("reports/baseline_cm.png", dpi=150)
plt.close()

# 4. Save 20 misclassified articles
err_mask = (y_test != y_pred)
err_df = test_df[err_mask].copy()
err_df["pred"] = y_pred[err_mask]
err_df["prob_fake"] = np.round(p_fake_test[err_mask], 4)
err_df[["title", "text", "label", "pred", "prob_fake"]].head(20).to_csv("reports/baseline_errors.csv", index=False)
print("Saved baseline reports to reports/")
