# --- Tumor Cancer Triage Agent (TCTA) -- full runnable script
import json, os, pickle, numpy as np, pandas as pd
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score, classification_report, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans

# 1) Dataset
data_bunch = load_breast_cancer()  # scikit-learn copy of the UCI tumor dataset
X = pd.DataFrame(data_bunch.data, columns=data_bunch.feature_names)
y = pd.Series(data_bunch.target, name="target")  # 0=malignant, 1=benign
target_names = list(data_bunch.target_names)

# 2) Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

# 3) Models
logreg_pipe = Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))])
rf_clf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)

# 4) Train
logreg_pipe.fit(X_train, y_train)
rf_clf.fit(X_train, y_train)

# 5) Eval helper
def evaluate_model(model, X_tr, y_tr, X_te, y_te, name):
    y_tr_pred = model.predict(X_tr)
    y_te_pred = model.predict(X_te)
    if hasattr(model, "predict_proba"):
        y_te_proba = model.predict_proba(X_te)[:, 1]
    else:
        y_te_proba = None
    metrics = {
        "model": name,
        "train_accuracy": accuracy_score(y_tr, y_tr_pred),
        "test_accuracy": accuracy_score(y_te, y_te_pred),
        "precision": precision_score(y_te, y_te_pred),
        "recall": recall_score(y_te, y_te_pred),
        "f1": f1_score(y_te, y_te_pred),
        "roc_auc": roc_auc_score(y_te, y_te_proba) if y_te_proba is not None else np.nan
    }
    return metrics, y_te_pred, y_te_proba

m1, y_pred_log, y_proba_log = evaluate_model(logreg_pipe, X_train, y_train, X_test, y_test, "LogisticRegression")
m2, y_pred_rf, y_proba_rf = evaluate_model(rf_clf, X_train, y_train, X_test, y_test, "RandomForest")

results_df = pd.DataFrame([m1, m2]).sort_values("roc_auc", ascending=False)

best_name = results_df.iloc[0]["model"]
best_model = logreg_pipe if best_name == "LogisticRegression" else rf_clf
best_proba = y_proba_log if best_name == "LogisticRegression" else y_proba_rf
best_pred = (best_proba >= 0.5).astype(int)

cv_scores = cross_val_score(best_model, X_train, y_train, cv=5, scoring="roc_auc")
cv_mean, cv_std = float(cv_scores.mean()), float(cv_scores.std())

# 6) Visuals (save images)
cm = confusion_matrix(y_test, best_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
plt.figure(); disp.plot(values_format="d"); plt.title(f"Confusion Matrix — {best_name}"); plt.tight_layout(); plt.savefig("confusion_matrix.png"); plt.close()

plt.figure(); RocCurveDisplay.from_predictions(y_test, best_proba, name=best_name); plt.title(f"ROC Curve — {best_name}"); plt.tight_layout(); plt.savefig("roc_curve.png"); plt.close()

if best_name == "RandomForest":
    importances = best_model.feature_importances_
    imp_df = pd.DataFrame({"feature": X.columns, "importance": importances}).sort_values("importance", ascending=False).head(10)
    plt.figure(); plt.barh(imp_df["feature"], imp_df["importance"]); plt.gca().invert_yaxis(); plt.title("Top 10 Feature Importances (RF)"); plt.tight_layout(); plt.savefig("top_features.png"); plt.close()
else:
    lr = best_model.named_steps["clf"]
    coefs = lr.coef_[0]
    coef_df = pd.DataFrame({"feature": X.columns, "abs_coef": np.abs(coefs), "coef": coefs}).sort_values("abs_coef", ascending=False).head(10)
    plt.figure(); plt.barh(coef_df["feature"], coef_df["abs_coef"]); plt.gca().invert_yaxis(); plt.title("Top 10 Absolute Coefficients (LogReg)"); plt.tight_layout(); plt.savefig("top_features.png"); plt.close()

# KMeans quick view on top-variance features
variances = X.var().sort_values(ascending=False)
top2 = list(variances.index[:2])
X2 = X[top2].copy()
kmeans = KMeans(n_clusters=2, random_state=42, n_init=10)
labels = kmeans.fit_predict(X2)
plt.figure(); plt.scatter(X2.iloc[:,0], X2.iloc[:,1], c=labels, alpha=0.6); plt.xlabel(top2[0]); plt.ylabel(top2[1]); plt.title("KMeans (k=2)"); plt.tight_layout(); plt.savefig("kmeans_scatter.png"); plt.close()

# 7) Agent mapping
def triage_agent(model, X_row):
    if hasattr(model, "predict_proba"):
        p_benign = model.predict_proba([X_row.values])[0,1]
    else:
        p_benign = 0.5
    malignancy_prob = 1.0 - p_benign
    if malignancy_prob >= 0.80:
        return {"malignancy_probability": float(malignancy_prob), "priority":"High", "action":"Immediate biopsy recommended."}
    elif malignancy_prob >= 0.50:
        return {"malignancy_probability": float(malignancy_prob), "priority":"Medium", "action":"Schedule diagnostic imaging."}
    else:
        return {"malignancy_probability": float(malignancy_prob), "priority":"Low", "action":"Routine follow-up."}

# Save artifacts
os.makedirs("oel_artifacts", exist_ok=True)
with open(os.path.join("oel_artifacts","best_model.pkl"), "wb") as f:
    pickle.dump(best_model, f)
with open(os.path.join("oel_artifacts","inference_guide.json"), "w") as f:
    json.dump({"features": list(X.columns)}, f, indent=2)

print("Done. Artifacts saved in ./oel_artifacts and images saved in working dir.")
