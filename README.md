# Breast Cancer Detection — Machine Learning

Machine learning project by **Ganne Aravind** comparing classification models on the Wisconsin Breast Cancer dataset (569 samples, 30 features) to predict malignant vs benign tumours.

> Educational project only — not for medical diagnosis.

## Results (held-out test set, 20% stratified split)

| Model | CV ROC-AUC | Test Accuracy | Test ROC-AUC |
|---|---|---|---|
| **Logistic Regression** | **0.9959** | **98.25%** | **0.9954** |
| SVM (RBF) | 0.9956 | 98.25% | 0.9950 |
| Random Forest | 0.9904 | 94.74% | 0.9937 |
| Gradient Boosting | 0.9918 | 95.61% | 0.9907 |

Best model: Logistic Regression with StandardScaler pipeline. Malignant recall: 97.6%.

![ROC Curve](reports/roc_curve.png)
![Confusion Matrix](reports/confusion_matrix.png)

## Run

```bash
pip install -r requirements.txt
python src/train.py
pytest -q
streamlit run app.py
```

## Structure
- `src/train.py` — training, 5-fold CV, model comparison, metrics + charts
- `app.py` — Streamlit prediction demo
- `reports/` — metrics.json, ROC/confusion charts, saved model
- `tests/` — dataset sanity test

## Skills demonstrated
Python, scikit-learn pipelines, cross-validation, ROC-AUC evaluation, model selection, Streamlit deployment.
