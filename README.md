# Lung Cancer Classification (Traditional ML)

Binary classification of lung cancer (`YES` / `NO`) using patient survey data and traditional machine learning models.

## Project Structure

```text
lung-cancer-classifier/
├── README.md
├── requirements.txt
├── .gitignore
├── lung_cancer_classifier.py      # End-to-end training, evaluation & plotting script
├── data/
│   └── survey_lung_cancer.csv     # Kaggle Survey Lung Cancer dataset (309 rows × 16 cols)
└── outputs/
    ├── class_distribution.png
    ├── confusion_matrices.png
    ├── correlation_heatmap.png
    ├── feature_distributions.png
    ├── feature_importances.png
    ├── model_comparison.png
    └── roc_curves.png
```

## Dataset

- **Source:** [Lung Cancer Dataset – Kaggle](https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer)
- **Size:** 309 rows × 16 columns (15 features + `LUNG_CANCER` target), no missing values
- **Class Distribution:** `YES`: 270 | `NO`: 39 (80/20 stratified split → 247 train / 62 test)
- **Encoding:** `GENDER` (`F`→0, `M`→1), `LUNG_CANCER` (`NO`→0, `YES`→1), binary survey features coded `1` = NO / `2` = YES
- **Columns:**
  `GENDER`, `AGE`, `SMOKING`, `YELLOW_FINGERS`, `ANXIETY`, `PEER_PRESSURE`, `CHRONIC DISEASE`, `FATIGUE `, `ALLERGY `, `WHEEZING`, `ALCOHOL CONSUMING`, `COUGHING`, `SHORTNESS OF BREATH`, `SWALLOWING DIFFICULTY`, `CHEST PAIN`, `LUNG_CANCER`

## Models Used

| Model | Description |
|-------|-------------|
| Logistic Regression | Linear baseline classifier (`max_iter=1000`) |
| Random Forest | Ensemble of 200 decision trees |
| SVM (RBF Kernel) | Non-linear support vector machine |
| K-Nearest Neighbours | Instance-based learning (`k=5`) |

## Results

| Model | Test Accuracy | ROC-AUC | 5-Fold CV Accuracy |
|-------|--------------|---------|--------------------|
| **Random Forest** | **0.9194** | **0.9479** | 0.9150 ± 0.0323 |
| Logistic Regression | 0.9032 | 0.9468 | 0.9273 ± 0.0269 |
| K-Nearest Neighbours | 0.8710 | 0.8912 | 0.9069 ± 0.0416 |
| SVM (RBF Kernel) | 0.8548 | 0.9352 | 0.9109 ± 0.0518 |

- **Best model by test accuracy:** Random Forest (91.94%, ROC-AUC 0.9479)
- **Top features (Random Forest):** `AGE`, `ALLERGY `, `ALCOHOL CONSUMING`, `PEER_PRESSURE`
- **Note on class imbalance:** Because the dataset is skewed (270 `YES` vs. 39 `NO`), models achieve higher recall on cancer cases than non-cancer cases.

## Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run with default dataset path (data/survey_lung_cancer.csv)
python3 lung_cancer_classifier.py

# Or specify a custom CSV path
python3 lung_cancer_classifier.py --data /path/to/your/dataset.csv
```

## Generated Visualisations

| File | Description |
|------|-------------|
| `outputs/correlation_heatmap.png` | Feature correlation matrix |
| `outputs/class_distribution.png` | Target class balance |
| `outputs/feature_distributions.png` | Histogram of each feature |
| `outputs/model_comparison.png` | Model accuracy bar chart |
| `outputs/roc_curves.png` | ROC curves for all models |
| `outputs/confusion_matrices.png` | Confusion matrix per model |
| `outputs/feature_importances.png` | Random Forest feature ranking |

![Model Accuracy Comparison](outputs/model_comparison.png)
![ROC Curves](outputs/roc_curves.png)
![Confusion Matrices](outputs/confusion_matrices.png)
![Feature Importances](outputs/feature_importances.png)
