# -*- coding: utf-8 -*-
"""
train_model.py — Training, perbandingan 6 algoritma, evaluasi, dan penyimpanan model
Proyek: Prediksi Risiko Stroke (Day-3 Bootcamp ML)

Alur:
  1. Load CSV, drop kolom leakage (Patient_ID, Stroke_Risk_Score,
     AI_Health_Recommendation, Doctor_Consultation_Needed)
  2. LabelEncoder untuk target Stroke_Risk (urutan alfabetis disimpan ke metadata)
  3. Split 80/20 stratified (random_state=42)
  4. ColumnTransformer: numerik (median impute + StandardScaler),
     kategorikal (moda impute + OneHotEncoder)
  5. ImbPipeline: preprocessor -> SMOTE (hanya di data training) -> classifier
  6. Bandingkan 6 algoritma, pilih terbaik berdasarkan Macro F1
  7. Eksperimen SMOTE vs tanpa SMOTE (model terbaik)
  8. Simpan artefak ke outputs/

Jalankan: python train_model.py
"""

import json
import os
import sys
import time
from datetime import datetime

# --- Perbaikan encoding konsol Windows (cp1252 -> utf-8) ---
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

# ============================================================
# KONFIGURASI
# ============================================================
DATASET_PATH = "stroke_risk_prediction_dataset.csv"
OUTPUT_DIR = "outputs"

DROP_COLUMNS = [
    "Patient_ID",               # identifier, tidak informatif
    "Stroke_Risk_Score",        # LEAKAGE: menentukan target secara deterministik
    "AI_Health_Recommendation", # LEAKAGE: teks turunan dari risiko
    "Doctor_Consultation_Needed",  # LEAKAGE: turunan dari risiko
]
TARGET_COL = "Stroke_Risk"

NUMERIC_FEATURES = [
    "Age", "Height_cm", "Weight_kg", "BMI",
    "Blood_Pressure_Systolic", "Blood_Pressure_Diastolic", "Heart_Rate",
    "Blood_Glucose", "HbA1c", "Total_Cholesterol", "HDL", "LDL", "Triglycerides",
    "Sleep_Hours", "Exercise_Hours_Per_Week", "Daily_Walking_Minutes",
]
CATEGORICAL_FEATURES = [
    "Gender", "Country", "Work_Type", "Residence_Type",
    "Smoking_Status", "Alcohol_Consumption", "Physical_Activity_Level",
    "Stress_Level", "Diet_Quality", "Medication_Adherence",
    "Air_Pollution_Exposure",
    "Family_History_Stroke", "Family_History_Heart_Disease",
    "Diabetes", "Hypertension", "Heart_Disease",
    "Previous_TIA", "Atrial_Fibrillation", "Chronic_Kidney_Disease",
]

RANDOM_STATE = 42

REPORT_LINES = []


def log(msg=""):
    """Cetak ke terminal dan simpan untuk ringkasan akhir."""
    print(msg)
    REPORT_LINES.append(str(msg))


def build_preprocessor():
    """ColumnTransformer: numerik & kategorikal."""
    num_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer(transformers=[
        ("num", num_pipe, NUMERIC_FEATURES),
        ("cat", cat_pipe, CATEGORICAL_FEATURES),
    ])


def build_pipeline(clf, use_smote=True):
    """Pipeline imblearn: SMOTE hanya aktif saat fit (training fold)."""
    pre = build_preprocessor()
    if use_smote:
        return ImbPipeline(steps=[
            ("preprocessor", pre),
            ("smote", SMOTE(random_state=RANDOM_STATE)),
            ("clf", clf),
        ])
    return Pipeline(steps=[("preprocessor", pre), ("clf", clf)])


def get_models():
    """6 algoritma yang dibandingkan."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Gaussian Naive Bayes": GaussianNB(),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
        "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
    }


def evaluate(pipe, X_test, y_test, label_names):
    """Hitung metrik lengkap dari pipeline yang sudah di-fit."""
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    per_class_recall = {
        label_names[i]: float(cm[i, i] / cm[i].sum()) for i in range(len(label_names))
    }
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average="macro")),
        "recall_macro": float(recall_score(y_test, y_pred, average="macro")),
        "f1_macro": float(f1_score(y_test, y_pred, average="macro")),
        "recall_per_class": per_class_recall,
        "confusion_matrix": cm.tolist(),
        "report": classification_report(y_test, y_pred, target_names=label_names),
    }


def plot_model_comparison(results, path):
    """Bar chart Macro F1 tiap algoritma."""
    names = list(results.keys())
    f1s = [results[n]["f1_macro"] for n in names]
    accs = [results[n]["accuracy"] for n in names]

    fig, ax = plt.subplots(figsize=(10, 5.5))
    x = np.arange(len(names))
    w = 0.38
    b1 = ax.bar(x - w / 2, f1s, w, label="Macro F1", color="#2e7dd1")
    b2 = ax.bar(x + w / 2, accs, w, label="Accuracy", color="#f0a04b")

    for bars in (b1, b2):
        for b in bars:
            ax.annotate(f"{b.get_height():.3f}",
                        xy=(b.get_x() + b.get_width() / 2, b.get_height()),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8)
    best_i = int(np.argmax(f1s))
    ax.get_xticklabels()
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Skor")
    ax.set_title("Perbandingan 6 Algoritma (dengan SMOTE) — Macro F1 & Accuracy")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(cm, label_names, title, path):
    """Heatmap confusion matrix."""
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(label_names)))
    ax.set_yticks(range(len(label_names)))
    ax.set_xticklabels(label_names)
    ax.set_yticklabels(label_names)
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:,}",
                    ha="center", va="center", fontsize=11,
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close(fig)


def main():
    t_start = time.time()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # --------------------------------------------------
    # 1. LOAD DATA + DROP KOLOM LEAKAGE
    # --------------------------------------------------
    log("=" * 70)
    log("TRAINING MODEL PREDIKSI RISIKO STROKE")
    log("=" * 70)
    df = pd.read_csv(DATASET_PATH)
    log(f"[1] Dataset dimuat: {df.shape[0]:,} baris x {df.shape[1]} kolom")

    y_raw = df[TARGET_COL]
    X = df.drop(columns=DROP_COLUMNS + [TARGET_COL])
    log(f"    Kolom di-drop (leakage/ID): {DROP_COLUMNS}")
    log(f"    Fitur yang dipakai: {X.shape[1]} "
        f"({len(NUMERIC_FEATURES)} numerik + {len(CATEGORICAL_FEATURES)} kategorikal)")

    # --------------------------------------------------
    # 2. ENCODE TARGET
    # --------------------------------------------------
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    label_names = list(le.classes_)  # alfabetis: ['High', 'Low', 'Moderate']
    log(f"[2] Target di-encode. Urutan kelas (LabelEncoder): {label_names}")

    # --------------------------------------------------
    # 3. SPLIT 80/20 STRATIFIED
    # --------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    log(f"[3] Split 80/20 stratified: train={len(X_train):,}, test={len(X_test):,}")
    dist = pd.Series(y_train).map(dict(enumerate(label_names))).value_counts()
    for k in label_names:
        log(f"    train {k:10s}: {dist.get(k, 0):,} ({dist.get(k, 0)/len(y_train)*100:.1f}%)")

    # --------------------------------------------------
    # 4-6. TRAINING & PERBANDINGAN 6 ALGORITMA (dengan SMOTE)
    # --------------------------------------------------
    log("")
    log("=" * 70)
    log("[4] PERBANDINGAN 6 ALGORITMA (semua dengan SMOTE di training)")
    log("=" * 70)

    results = {}
    trained_pipes = {}
    header = f"{'Algoritma':24s} {'Akurasi':>8s} {'Bal.Acc':>8s} {'MacP':>7s} {'MacR':>7s} {'MacF1':>7s} {'Rec.High':>9s} {'Rec.Low':>8s} {'Waktu':>7s}"
    log(header)
    log("-" * len(header))

    for name, clf in get_models().items():
        t0 = time.time()
        pipe = build_pipeline(clf, use_smote=True)
        pipe.fit(X_train, y_train)
        elapsed = time.time() - t0
        m = evaluate(pipe, X_test, y_test, label_names)
        results[name] = m
        trained_pipes[name] = pipe
        log(f"{name:24s} {m['accuracy']:8.4f} {m['balanced_accuracy']:8.4f} "
            f"{m['precision_macro']:7.4f} {m['recall_macro']:7.4f} {m['f1_macro']:7.4f} "
            f"{m['recall_per_class']['High']:9.4f} {m['recall_per_class']['Low']:8.4f} {elapsed:6.1f}s")

    # --------------------------------------------------
    # PILIH MODEL TERBAIK (MACRO F1)
    # --------------------------------------------------
    best_name = max(results, key=lambda n: results[n]["f1_macro"])
    best_pipe = trained_pipes[best_name]
    best_metrics = results[best_name]
    log("")
    log(f">>> MODEL TERBAIK: {best_name} (Macro F1 = {best_metrics['f1_macro']:.4f})")

    # --------------------------------------------------
    # 7. EKSPERIMEN: SMOTE vs TANPA SMOTE (model terbaik)
    # --------------------------------------------------
    log("")
    log("=" * 70)
    log(f"[5] EKSPERIMEN SMOTE vs TANPA SMOTE ({best_name})")
    log("=" * 70)
    smote_experiment = {}
    for tag, use_smote in [("dengan_smote", True), ("tanpa_smote", False)]:
        clf = get_models()[best_name]
        pipe = build_pipeline(clf, use_smote=use_smote)
        pipe.fit(X_train, y_train)
        m = evaluate(pipe, X_test, y_test, label_names)
        smote_experiment[tag] = m
        log(f"{tag:12s}: Accuracy={m['accuracy']:.4f}  MacroF1={m['f1_macro']:.4f}  "
            f"Recall High={m['recall_per_class']['High']:.4f}  "
            f"Recall Low={m['recall_per_class']['Low']:.4f}  "
            f"Recall Moderate={m['recall_per_class']['Moderate']:.4f}")
    # Ambil pipeline terbaik final (yang dengan SMOTE) untuk disimpan
    final_pipe = trained_pipes[best_name]

    # --------------------------------------------------
    # 8. SIMPAN ARTEFAK
    # --------------------------------------------------
    # 8a. model.joblib — pipeline terbaik lengkap (preprocessor + SMOTE + clf)
    joblib.dump(final_pipe, os.path.join(OUTPUT_DIR, "model.joblib"))

    # 8b. model_metadata.json
    categories = {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_FEATURES
    }
    metadata = {
        "best_algorithm": best_name,
        "target_column": TARGET_COL,
        "label_order": label_names,
        "label_counts": y_raw.value_counts().to_dict(),
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_feature_columns": list(X.columns),
        "categories": categories,
        "dropped_columns": DROP_COLUMNS,
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_rows": int(len(df)),
    }
    with open(os.path.join(OUTPUT_DIR, "model_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    # 8c. model_metrics.json
    metrics_out = {
        "best_algorithm": best_name,
        "selection_criterion": "Macro F1",
        "trained_at": metadata["trained_at"],
        "results_per_algorithm": results,
        "smote_experiment": smote_experiment,
    }
    with open(os.path.join(OUTPUT_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    # 8d. Charts
    plot_model_comparison(results, os.path.join(OUTPUT_DIR, "model_comparison.png"))
    cm_arr = np.array(best_metrics["confusion_matrix"])
    plot_confusion_matrix(
        cm_arr, label_names,
        f"Confusion Matrix — {best_name}\n(macro F1 = {best_metrics['f1_macro']:.4f})",
        os.path.join(OUTPUT_DIR, "confusion_matrix_best.png"),
    )

    # --------------------------------------------------
    # RINGKASAN
    # --------------------------------------------------
    log("")
    log("=" * 70)
    log("CLASSIFICATION REPORT MODEL TERBAIK")
    log("=" * 70)
    log(best_metrics["report"])

    log("=" * 70)
    log("SELESAI — artefak tersimpan di outputs/:")
    for fn in ["model.joblib", "model_metadata.json", "model_metrics.json",
               "model_comparison.png", "confusion_matrix_best.png"]:
        log(f"  - outputs/{fn}")
    log(f"Total waktu: {(time.time() - t_start)/60:.1f} menit")
    log("=" * 70)

    # Simpan ringkasan training ke file teks juga
    with open(os.path.join(OUTPUT_DIR, "training_summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT_LINES) + "\n")


if __name__ == "__main__":
    main()
