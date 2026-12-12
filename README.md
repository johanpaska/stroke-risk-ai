# Stroke Risk AI — End-to-End Machine Learning Prediction & Analytics

[![CI](https://github.com/johanpaska/stroke-risk-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/johanpaska/stroke-risk-ai/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-HistGradientBoosting-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-FF4B4B?logo=streamlit&logoColor=white)
![SMOTE](https://img.shields.io/badge/Imbalanced--Learn-SMOTE-2E8B57)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

An open-source, **ready-to-use** Machine Learning web application that predicts patient stroke risk (**Low**, **Moderate**, or **High**) from **35 clinical, demographic, laboratory, and lifestyle features** trained on 50,000 patient records.

Includes a pre-trained `HistGradientBoosting` pipeline (`outputs/model.joblib`, **91.23% accuracy**, **0.8509 Macro F1**), automated EDA & leakage prevention, **SMOTE** class-imbalance ablation, a 6-algorithm benchmark, and an interactive **Streamlit** dashboard with optional one-click `ngrok` public tunneling.

---

## Model Performance & Visual Insights

| 6-Algorithm Benchmark | Best Model Confusion Matrix (`n = 10,000`) |
| :---: | :---: |
| ![Model Comparison](outputs/model_comparison.png) | ![Confusion Matrix](outputs/confusion_matrix_best.png) |

| Feature Correlation Heatmap | Top Predictive Features |
| :---: | :---: |
| ![Correlation Heatmap](charts/correlation_heatmap.png) | ![Top Features](charts/top_features.png) |

---

## Key Features

- **Ready to Run Out-of-the-Box** — Ships with the pre-trained `outputs/model.joblib` (2.98 MB), evaluation artifacts, EDA plots, and dataset so you can launch the web app in under 60 seconds.
- **Interactive Patient Risk Assessment UI (`app.py`)** — Clean Streamlit form covering 35 health indicators (demographics, blood pressure, glucose, cholesterol, BMI, smoking/alcohol habits, and medical history) with real-time risk classification, probability breakdown, and actionable health guidance.
- **Strict Anti-Leakage ML Pipeline (`train_model.py`)** — Explicitly drops target-leaking columns (`Patient_ID`, `Stroke_Risk_Score`, `AI_Health_Recommendation`, `Doctor_Consultation_Needed`) and bundles median/mode imputation, scaling, and one-hot encoding inside a single reproducible `ColumnTransformer` pipeline.
- **6-Algorithm Benchmark + SMOTE Ablation** — Automatically benchmarks Logistic Regression, Gaussian Naive Bayes, K-Nearest Neighbors, Decision Tree, Random Forest, and Hist Gradient Boosting on an 80/20 stratified split (`40,000` train / `10,000` test), plus a controlled SMOTE vs. No-SMOTE experiment.
- **Automated Exploratory Data Analysis (`eda.py`)** — Generates 8 publication-ready charts under `charts/` and a full statistical report (`eda_report.txt`).
- **One-Click Public Demo (`run_app.py`)** — Optional `pyngrok` launcher to expose the local Streamlit app over a shareable HTTPS URL.

---

## Pipeline Architecture

```mermaid
flowchart LR
    DS["Dataset<br/>50,000 rows × 40 cols"] --> EDA["eda.py<br/>EDA Report + 8 Charts"]
    DS --> PREP["Leakage Drop (4 cols)<br/>ColumnTransformer<br/>(Impute + Scale + OneHot)"]
    PREP --> SMOTE["SMOTE Oversampling<br/>(Train Split Only)"]
    SMOTE --> BENCH["6-Model Benchmark<br/>HistGradientBoosting Best"]
    BENCH --> ART["outputs/model.joblib<br/>Metrics + Metadata"]
    ART --> UI["app.py<br/>Streamlit Interactive UI"]
```

---

## Benchmark Results (Held-Out Test Set, `n = 10,000`)

All 6 algorithms were trained on the same stratified 80/20 split with SMOTE applied exclusively to the training fold:

| Algorithm | Accuracy | Balanced Acc | Macro Precision | Macro Recall | **Macro F1** | High-Risk Recall |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hist Gradient Boosting (Selected)** | **91.23%** | 79.95% | **0.9324** | 0.7995 | **0.8509** | **81.46%** |
| Logistic Regression | 80.78% | **84.39%** | 0.7074 | **0.8439** | 0.7507 | 87.61% |
| Random Forest | 83.84% | 63.27% | 0.8855 | 0.6327 | 0.6968 | 60.82% |
| Decision Tree | 68.64% | 65.47% | 0.5740 | 0.6547 | 0.5964 | 60.94% |
| Gaussian Naive Bayes | 49.53% | 57.33% | 0.5110 | 0.5733 | 0.4573 | 49.01% |
| K-Nearest Neighbors | 41.32% | 66.48% | 0.4880 | 0.6648 | 0.4074 | 82.82% |

> **SMOTE Ablation on Hist Gradient Boosting:** SMOTE improved **High-Risk Recall** from `80.68%` to `81.46%` (+0.78%) while preserving `91.23%` overall accuracy — prioritizing fewer missed high-risk cases in clinical screening scenarios.

---

## Quick Start (Ready in 3 Commands)

### 1. Clone & Create Virtual Environment

```bash
git clone https://github.com/johanpaska/stroke-risk-ai.git
cd stroke-risk-ai

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch the Streamlit App

```bash
streamlit run app.py
```

Open `http://localhost:8501` in your browser. The pre-trained model (`outputs/model.joblib`) loads automatically.

### Optional: Share via Public ngrok URL

```bash
export NGROK_AUTHTOKEN="your_ngrok_token"   # PowerShell: $env:NGROK_AUTHTOKEN="your_ngrok_token"
python run_app.py
```

---

## Reproducing EDA & Model Training

```bash
# 1. Run automated EDA (generates eda_report.txt and charts/*.png)
python eda.py

# 2. Retrain all 6 algorithms, run SMOTE ablation & export best model to outputs/
python train_model.py

# 3. Run smoke tests
python test_app.py
```

---

## Project Structure

```text
stroke-risk-ai/
├── app.py                              # Streamlit web UI (patient assessment + EDA dashboard)
├── run_app.py                          # Optional Streamlit + pyngrok public tunnel launcher
├── eda.py                              # Automated EDA script & chart generator
├── train_model.py                      # 6-model benchmark, SMOTE ablation & pipeline exporter
├── test_app.py                         # Application & inference smoke tests
├── stroke_risk_prediction_dataset.csv  # 50,000-row dataset (35 features + target)
├── outputs/
│   ├── model.joblib                    # Pre-trained HistGradientBoosting pipeline (2.98 MB)
│   ├── model_metadata.json             # Feature schemas & class mapping
│   ├── model_metrics.json              # Full benchmark & SMOTE ablation metrics
│   ├── model_comparison.png            # 6-algorithm benchmark chart
│   └── confusion_matrix_best.png       # Best model confusion matrix
├── charts/                             # 8 generated EDA visualizations
├── requirements.txt                    # Python dependencies
└── LICENSE                             # MIT License
```

---

## Medical Disclaimer

This software is provided for **educational, research, and demonstration purposes only**. Its predictions are statistical outputs from a machine learning model and **must not** be used as a substitute for professional medical diagnosis, clinical advice, or treatment.

---

## License

This project is open source and available under the [MIT License](LICENSE).
