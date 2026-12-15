# Trainlyze Project 1: Diabetes Prediction with a Linear SVM

An educational, reproducible binary classification project using Python and Scikit-learn. It is **not a medical diagnostic tool** and must not be used for clinical decisions.

## Requirements from the Trainlyze task

The project follows the PDF's Project 1 requirements: inspect the PIMA Indians Diabetes dataset and zero readings, standardize features, fit and tune a linear Support Vector Classifier, create a prediction function for raw patient measurements, and submit a public repository containing an executed notebook, sample data, results, model weights, requirements, and findings. The Week 1 submission instructions additionally ask for Accuracy, Confusion Matrix, Precision, and Recall. Follow the official Google Form instructions to submit the repository URL; this project does not submit it for you.

## Dataset

The source file is `data/raw/pima-indians-diabetes.csv`, downloaded from the public Brownlee Datasets mirror at <https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv>. It contains 768 rows, eight predictors, and the `Outcome` target. `data/sample/pima-diabetes-sample.csv` contains the first 25 records for repository preview. The raw source is retained unchanged locally and is ignored by Git; verify dataset redistribution terms before publishing the complete CSV. The dataset is historically associated with Pima Indian women and has important population and representativeness limitations.

Columns: Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome.

## Method

Zeros in Glucose, BloodPressure, SkinThickness, Insulin, and BMI are treated as invalid/missing. Zero pregnancies and the 0/1 outcome are valid. A custom transformer converts only the five clinical zeros to missing values, followed by median imputation and StandardScaler. All preprocessing is inside the Scikit-learn Pipeline, so it is fitted only on each training fold. Data is split once using an 80/20 stratified split and random state 42. GridSearchCV uses stratified five-fold CV to select `C` from 0.01, 0.1, 1, 10, and 100 by F1 score. The SVC kernel is fixed to linear as required.

## Run

Activate the project environment (or create one and install `requirements.txt`), then from this directory run:

```powershell
python src/train.py
python src/evaluate.py
jupyter notebook notebooks/diabetes_prediction.ipynb
```

### Run in Google Colab

Upload `notebooks/diabetes_prediction.ipynb` to Colab and choose **Runtime → Run all** from the first cell. The notebook is self-contained: it installs only missing libraries, downloads the headerless dataset (with a file-upload fallback), defines the preprocessing/model/prediction code inline, and saves an output ZIP containing the model, metrics, chart, and data sample. Do not run isolated lower cells before the setup and dataset cells.

Run every notebook cell from top to bottom. The training script saves the complete fitted pipeline to `models/diabetes_svm_pipeline.joblib`. Evaluation metrics and the confusion matrix are written to `results/`.

For a prediction from Python:

```python
from src.predict import predict_patient

patient = {
    "Pregnancies": 2, "Glucose": 120, "BloodPressure": 70,
    "SkinThickness": 25, "Insulin": 80, "BMI": 28.5,
    "DiabetesPedigreeFunction": 0.35, "Age": 30,
}
print(predict_patient(patient))
```

The function returns the predicted class and SVM decision margin. The margin is not a calibrated probability.

## Results

Measured results from the executed workflow (seed 42, fixed stratified 80/20 holdout; 154 test rows):

| Metric | Test result |
| --- | ---: |
| Accuracy | 0.7013 |
| Precision (positive class) | 0.5909 |
| Recall / sensitivity (positive class) | 0.4815 |
| F1 score (positive class) | 0.5306 |

Confusion matrix, with rows as actual classes `[0, 1]` and columns as predicted classes `[0, 1]`: `[[82, 18], [28, 26]]`. Five-fold training CV selected `C=1` with mean F1 of 0.6524. These are measurements on this dataset split, not evidence of clinical performance. Machine-readable details are in `results/training_summary.json` and `results/evaluation_metrics.json`; the confusion matrix plot is `results/confusion_matrix.png`.

## Repository layout

```text
data/raw/       Original local dataset (ignored by Git)
data/sample/    Small CSV preview for submission
notebooks/      Executable project notebook
src/            Preprocessing, training, evaluation, prediction modules
models/         Exported Joblib pipeline
results/        Metrics, confusion matrix, split data used for evaluation
```

## Submission checklist

1. Execute all notebook cells and confirm there are no errors.
2. Review the reported metrics and charts; do not interpret them as clinical evidence.
3. Check dataset sharing terms and decide whether the complete data can be committed.
4. Create a public GitHub repository and push the notebook, sample, results, model artifact, requirements, and README.
5. Submit the public repository URL through the official Trainlyze Week 1 Google Form.
