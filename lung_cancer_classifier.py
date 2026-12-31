"""
Lung Cancer Classification using Traditional Machine Learning
=============================================================
Classifies patients as having lung cancer (YES) or not (NO)
based on survey/symptom features from a Kaggle CSV dataset.

Models used:
  - Logistic Regression
  - Random Forest
  - Support Vector Machine (SVM)
  - K-Nearest Neighbours (KNN)

Usage:
  python lung_cancer_classifier.py --data data/survey_lung_cancer.csv
"""

import argparse
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

# ── Paths ────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 1. DATA LOADING & EXPLORATION
# ═══════════════════════════════════════════════════════════════════════════════
def load_and_explore(csv_path: str) -> pd.DataFrame:
    """Load the CSV and print basic statistics."""
    print("=" * 60)
    print("  STEP 1 : Loading & Exploring Data")
    print("=" * 60)

    df = pd.read_csv(csv_path)
    print(f"\n📂  Dataset loaded from: {csv_path}")
    print(f"    Shape : {df.shape[0]} rows × {df.shape[1]} columns\n")

    print("── First 5 rows ─────────────────────────────────────────")
    print(df.head().to_string(index=False))

    print("\n── Column types & nulls ──────────────────────────────────")
    print(df.info())

    print("\n── Summary statistics ────────────────────────────────────")
    print(df.describe().to_string())

    print("\n── Class distribution ────────────────────────────────────")
    target_col = df.columns[-1]  # assume last column is label
    print(df[target_col].value_counts().to_string())

    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 2. PREPROCESSING
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess(df: pd.DataFrame):
    """
    Encode categorical columns, scale features, and split into
    train/test sets (80/20).
    Returns X_train, X_test, y_train, y_test, feature_names, scaler
    """
    print("\n" + "=" * 60)
    print("  STEP 2 : Preprocessing")
    print("=" * 60)

    df = df.copy()

    # ── Identify target column ────────────────────────────────────────────
    target_col = df.columns[-1]
    print(f"\n🎯  Target column detected: '{target_col}'")

    # ── Encode object / string columns ────────────────────────────────────
    le = LabelEncoder()
    for col in df.columns:
        if df[col].dtype == "object":
            df[col] = le.fit_transform(df[col])
            print(f"    Encoded '{col}' → {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # ── Separate features & labels ────────────────────────────────────────
    X = df.drop(columns=[target_col])
    y = df[target_col]
    feature_names = list(X.columns)

    # ── Scale features ────────────────────────────────────────────────────
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # ── Train/test split ──────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n✂️   Train set: {X_train.shape[0]} samples")
    print(f"    Test  set: {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test, feature_names, scaler


# ═══════════════════════════════════════════════════════════════════════════════
# 3. EXPLORATORY DATA ANALYSIS (EDA) PLOTS
# ═══════════════════════════════════════════════════════════════════════════════
def plot_eda(df: pd.DataFrame):
    """Generate and save EDA visualisations."""
    print("\n" + "=" * 60)
    print("  STEP 3 : Exploratory Data Analysis (plots)")
    print("=" * 60)

    df_enc = df.copy()
    le = LabelEncoder()
    for col in df_enc.columns:
        if df_enc[col].dtype == "object":
            df_enc[col] = le.fit_transform(df_enc[col])

    # ── 3a. Correlation heatmap ───────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 10))
    corr = df_enc.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                linewidths=0.5, square=True)
    ax.set_title("Feature Correlation Heatmap", fontsize=16, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  📊  Saved {path}")

    # ── 3b. Class distribution bar chart ──────────────────────────────────
    target_col = df.columns[-1]
    fig, ax = plt.subplots(figsize=(6, 5))
    counts = df[target_col].value_counts()
    colors = ["#2ecc71", "#e74c3c"] if len(counts) == 2 else sns.color_palette("Set2", len(counts))
    counts.plot.bar(ax=ax, color=colors, edgecolor="black")
    ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xlabel(target_col)
    for i, v in enumerate(counts.values):
        ax.text(i, v + 1, str(v), ha="center", fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "class_distribution.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  📊  Saved {path}")

    # ── 3c. Feature distributions ─────────────────────────────────────────
    numeric_cols = df_enc.select_dtypes(include=[np.number]).columns.tolist()
    n = len(numeric_cols)
    ncols = 4
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3.5 * nrows))
    axes = axes.flatten()
    for i, col in enumerate(numeric_cols):
        sns.histplot(df_enc[col], kde=True, ax=axes[i], color="#3498db", edgecolor="black")
        axes[i].set_title(col, fontsize=10)
    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)
    plt.suptitle("Feature Distributions", fontsize=16, fontweight="bold", y=1.01)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "feature_distributions.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊  Saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. MODEL TRAINING & EVALUATION
# ═══════════════════════════════════════════════════════════════════════════════
def train_and_evaluate(X_train, X_test, y_train, y_test, feature_names):
    """Train four models, evaluate, and return results dict."""
    print("\n" + "=" * 60)
    print("  STEP 4 : Training & Evaluating Models")
    print("=" * 60)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest":       RandomForestClassifier(n_estimators=200, random_state=42),
        "SVM (RBF Kernel)":    SVC(kernel="rbf", probability=True, random_state=42),
        "K-Nearest Neighbours": KNeighborsClassifier(n_neighbors=5),
    }

    results = {}

    for name, model in models.items():
        print(f"\n── {name} ──────────────────────────────────────────")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_proba)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="accuracy")

        results[name] = {
            "model":    model,
            "y_pred":   y_pred,
            "y_proba":  y_proba,
            "accuracy": acc,
            "auc":      auc,
            "cv_mean":  cv_scores.mean(),
            "cv_std":   cv_scores.std(),
        }

        print(f"  Accuracy      : {acc:.4f}")
        print(f"  ROC-AUC       : {auc:.4f}")
        print(f"  5-Fold CV Acc : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        print(f"\n  Classification Report:\n{classification_report(y_test, y_pred)}")

    return results


# ═══════════════════════════════════════════════════════════════════════════════
# 5. RESULT VISUALISATIONS
# ═══════════════════════════════════════════════════════════════════════════════
def plot_results(results, X_test, y_test, feature_names):
    """Generate comparison plots and save them."""
    print("\n" + "=" * 60)
    print("  STEP 5 : Generating Result Visualisations")
    print("=" * 60)

    # ── 5a. Model accuracy comparison ─────────────────────────────────────
    fig, ax = plt.subplots(figsize=(9, 5))
    names = list(results.keys())
    accs = [results[n]["accuracy"] for n in names]
    colors = sns.color_palette("viridis", len(names))
    bars = ax.barh(names, accs, color=colors, edgecolor="black")
    for bar, acc in zip(bars, accs):
        ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                f"{acc:.2%}", va="center", fontweight="bold")
    ax.set_xlim(0, 1.1)
    ax.set_xlabel("Accuracy")
    ax.set_title("Model Accuracy Comparison", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "model_comparison.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  📊  Saved {path}")

    # ── 5b. ROC curves ───────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={res['auc']:.3f})", linewidth=2)
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Random Guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "roc_curves.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  📊  Saved {path}")

    # ── 5c. Confusion matrices ────────────────────────────────────────────
    fig, axes = plt.subplots(1, len(results), figsize=(5 * len(results), 4))
    if len(results) == 1:
        axes = [axes]
    for ax, (name, res) in zip(axes, results.items()):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=["No Cancer", "Cancer"],
                    yticklabels=["No Cancer", "Cancer"])
        ax.set_title(name, fontsize=11, fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
    plt.suptitle("Confusion Matrices", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "confusion_matrices.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  📊  Saved {path}")

    # ── 5d. Feature importance (Random Forest) ────────────────────────────
    rf_model = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_
    idx = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh([feature_names[i] for i in idx], importances[idx],
            color=sns.color_palette("magma", len(idx)), edgecolor="black")
    ax.set_xlabel("Importance")
    ax.set_title("Random Forest – Feature Importances", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "feature_importances.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  📊  Saved {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. SUMMARY TABLE
# ═══════════════════════════════════════════════════════════════════════════════
def print_summary(results):
    """Print a final comparison table."""
    print("\n" + "=" * 60)
    print("  FINAL SUMMARY")
    print("=" * 60)

    rows = []
    for name, res in results.items():
        rows.append({
            "Model": name,
            "Accuracy": f"{res['accuracy']:.4f}",
            "ROC-AUC": f"{res['auc']:.4f}",
            "CV Accuracy (5-fold)": f"{res['cv_mean']:.4f} ± {res['cv_std']:.4f}",
        })
    summary_df = pd.DataFrame(rows)
    print("\n" + summary_df.to_string(index=False))

    best = max(results, key=lambda k: results[k]["accuracy"])
    print(f"\n🏆  Best model by accuracy: {best} ({results[best]['accuracy']:.2%})")
    print(f"\n📁  All plots saved to: {OUTPUT_DIR}/")


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="Lung Cancer Classification (Traditional ML)"
    )
    parser.add_argument(
        "--data",
        type=str,
        default=os.path.join(SCRIPT_DIR, "data", "survey_lung_cancer.csv"),
        help="Path to the lung cancer CSV dataset",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.data):
        print(f"❌  CSV file not found: {args.data}")
        print("   Please place your dataset CSV in the data/ folder,")
        print("   or specify the path with --data <path>")
        sys.exit(1)

    # 1. Load & explore
    df = load_and_explore(args.data)

    # 2. Preprocess
    X_train, X_test, y_train, y_test, feature_names, scaler = preprocess(df)

    # 3. EDA plots
    plot_eda(df)

    # 4. Train & evaluate
    results = train_and_evaluate(X_train, X_test, y_train, y_test, feature_names)

    # 5. Result visualisations
    plot_results(results, X_test, y_test, feature_names)

    # 6. Print summary
    print_summary(results)


if __name__ == "__main__":
    main()
