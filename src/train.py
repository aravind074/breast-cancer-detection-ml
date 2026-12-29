"""Train and compare models for breast cancer detection (Wisconsin dataset)."""
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report, RocCurveDisplay, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]

def main():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target  # 1 = benign, 0 = malignant
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=5000))]),
        "SVM (RBF)": Pipeline([("scaler", StandardScaler()), ("model", SVC(probability=True))]),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=42)
    results = {}
    for name, model in models.items():
        cv_auc = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc").mean()
        model.fit(X_train, y_train)
        pred, prob = model.predict(X_test), model.predict_proba(X_test)[:, 1]
        results[name] = {"cv_roc_auc": round(float(cv_auc), 4),
                         "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
                         "test_roc_auc": round(float(roc_auc_score(y_test, prob)), 4)}
        print(name, results[name])
    best_name = max(results, key=lambda k: results[k]["test_roc_auc"])
    best = models[best_name]
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "metrics.json").write_text(json.dumps({"best_model": best_name, "results": results,
        "classification_report": classification_report(y_test, best.predict(X_test), target_names=data.target_names, output_dict=True)}, indent=2))
    joblib.dump({"model": best, "features": list(X.columns), "target_names": list(data.target_names)}, ROOT / "reports" / "model.joblib")
    fig, ax = plt.subplots(); RocCurveDisplay.from_estimator(best, X_test, y_test, ax=ax); fig.savefig(ROOT / "reports" / "roc_curve.png", dpi=150, bbox_inches="tight")
    fig, ax = plt.subplots(); ConfusionMatrixDisplay.from_estimator(best, X_test, y_test, display_labels=data.target_names, ax=ax); fig.savefig(ROOT / "reports" / "confusion_matrix.png", dpi=150, bbox_inches="tight")
    print("Best:", best_name)

if __name__ == "__main__":
    main()
