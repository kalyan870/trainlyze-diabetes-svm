# Trainlyze Project 1: Diabetes Prediction with a Linear SVM

Educational classification project using the PIMA Indians Diabetes dataset, Pandas, and Scikit-learn. This model is **not a medical diagnostic tool** and must not guide health decisions.

## Model workflow

```mermaid
flowchart LR
  D[PIMA source data] --> Z[Audit invalid clinical zero values]
  Z --> S[Stratified 80/20 split]
  S --> P[Fold-local median imputation and scaling]
  P --> M[Linear SVM; stratified CV tunes C]
  M --> E[Held-out metrics and confusion matrix]
  M --> Q[Raw-measurement prediction helper]
```

## Visual results

These charts are saved outputs from the stratified holdout evaluation.

### Confusion matrix

![Diabetes SVM confusion matrix](results/confusion_matrix.png)

### Precision–recall curve

![Diabetes SVM precision-recall curve](results/precision_recall_curve.png)

## Trainlyze requirements

This project loads and explores the PIMA dataset, audits invalid clinical zero values, applies imputation and `StandardScaler` within a leakage-safe Scikit-learn pipeline, trains a linear-kernel SVM, tunes `C` using stratified cross-validation, reports training and held-out test performance, plots a confusion matrix, and exposes a raw-measurement prediction function. The public repository includes the executed notebook, a dataset sample, evaluation charts, the saved Joblib pipeline, this README, and `requirements.txt`.

## Dataset

The headerless 768-row source CSV has eight predictors and the `Outcome` label. Its documented fields are `Pregnancies`, `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`, `DiabetesPedigreeFunction`, `Age`, and `Outcome`. A 25-row preview is provided at `data/sample/pima-diabetes-sample.csv`.

The full CSV is downloaded from the [Brownlee Datasets public mirror](https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv) when running `src/train.py` if it is not already present. It is kept at `data/raw/pima-indians-diabetes.csv` and excluded from Git by `.gitignore`; the notebook also downloads it directly when needed. Verify redistribution terms before publishing the full dataset yourself. This dataset is historically associated with Pima Indian women and has population and representativeness limitations.

## Setup and reproduce

From the repository root, create an isolated environment and install the listed dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Run the pipeline scripts and input-validation checks:

```powershell
python -m src.train
python -m src.evaluate
python -m unittest discover -s tests -v
```

Execute the notebook from the repository root in Jupyter, or upload `notebooks/diabetes_prediction.ipynb` to Colab and select **Runtime > Run all**. The notebook writes its artifacts to the relative `trainlyze_diabetes_outputs/` folder in the current runtime directory and creates a ZIP bundle there. It does not rely on a machine-specific absolute path.

Training uses a stratified 80/20 split (`random_state=42`). Five-fold stratified `GridSearchCV` chooses `C` from `[0.01, 0.1, 1, 10, 100]` by F1. Zero values are changed to missing only for Glucose, BloodPressure, SkinThickness, Insulin, and BMI; zero pregnancies and outcome labels are retained. Median imputation, scaling, and the SVM all live in one pipeline, so preprocessing is fit only on training data and separately within each CV fold. The kernel remains linear as required.

## Predict from Python

```python
from src.predict import predict_patient

patient = {
    "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
    "SkinThickness": 25, "Insulin": 80, "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.45, "Age": 35,
}
print(predict_patient(patient))
```

The function requires exactly the eight named features and rejects non-numeric, missing, or infinite values. It returns the predicted class and SVM decision margin. The margin is not a calibrated probability.

## Measured results

Results below come from the fixed stratified holdout (154 test rows); they are dataset measurements, not evidence of clinical performance. Re-run the scripts to regenerate metrics and charts; do not alter these values manually.

| Metric | Test result |
| --- | ---: |
| Training accuracy | 0.7866 |
| Testing accuracy | 0.7013 |
| Precision, positive class | 0.5909 |
| Recall / sensitivity, positive class | 0.4815 |
| F1 score, positive class | 0.5306 |
| Average precision | 0.6732 |
| Five-fold CV F1 | 0.6524 |
| Selected `C` | 1 |

The confusion matrix (actual rows, predicted columns; class order `[0, 1]`) is `[[82, 18], [28, 26]]`. The model identified 26 of 54 positive cases in this test split. `results/` includes the confusion matrix, per-class precision/recall/F1 heatmap, and precision-recall curve. See `results/evaluation_metrics.json` and `results/training_summary.json` for the machine-readable metrics.

## Repository contents

```text
data/sample/       Small PIMA CSV preview
notebooks/         Executed end-to-end Jupyter notebook
src/               Preprocessing, training, evaluation, and prediction modules
tests/             Prediction validation checks (standard library unittest)
models/            Fitted preprocessing and SVM pipeline (Joblib)
results/           Metrics, confusion matrix, report plot, PR curve, and split summaries
requirements.txt   Runtime dependencies
```

## Submission checklist

- [x] PIMA dataset loading, exploration, and invalid-zero inspection
- [x] StandardScaler, linear SVM, stratified tuning, and leakage-safe preprocessing
- [x] Accuracy, precision, recall/sensitivity, F1, and confusion matrix
- [x] Raw-measurement prediction function and exported Joblib pipeline
- [x] Executed notebook, data sample, charts, README, and requirements
- [x] Public GitHub repository: <https://github.com/kalyan870/trainlyze-diabetes-svm>
- [ ] Submit that repository URL through the official Trainlyze Week 1 Google Form
