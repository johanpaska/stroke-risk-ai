# -*- coding: utf-8 -*-
"""
eda.py — Exploratory Data Analysis (EDA) untuk dataset Stroke Risk Prediction
=============================================================================
Proyek Hari-3 Bootcamp Machine Learning: Aplikasi Web Prediksi Risiko Stroke.

Output:
  - eda_report.txt  : laporan teks lengkap (dicetak juga ke terminal)
  - charts/*.png    : 8 grafik untuk presentasi & web app

Jalankan:  python eda.py
"""

import os
import io
import sys
import datetime

# Windows console default cp1252 -> paksa UTF-8 agar karakter ± ≈ — aman
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # backend non-interaktif (aman di Windows / server)
import matplotlib.pyplot as plt

# ---------------------------------------------------------------------------
# Konfigurasi
# ---------------------------------------------------------------------------
DATASET_PATH = "stroke_risk_prediction_dataset.csv"
REPORT_PATH = "eda_report.txt"
CHARTS_DIR = "charts"

# Kolom yang dibuang karena DATA LEAKAGE / identifier (bukan fitur prediktif):
#  - Stroke_Risk_Score        : skor 0-100 yang SECARA DETERMINISTIK menentukan
#                               kelas target (Low<=34, Moderate 35-64, High>=65).
#                               Jika dipakai sebagai fitur -> model "curang".
#  - AI_Health_Recommendation : teks rekomendasi turunan dari tingkat risiko.
#  - Doctor_Consultation_Needed : turunan dari tingkat risiko.
#  - Patient_ID               : identifier unik, tidak informatif.
DROP_COLUMNS = [
    "Patient_ID",
    "Stroke_Risk_Score",
    "AI_Health_Recommendation",
    "Doctor_Consultation_Needed",
]

TARGET_COL = "Stroke_Risk"

# Skema fitur FINAL (35 fitur) yang dipakai untuk modeling
NUMERIC_FEATURES = [
    "Age", "Height_cm", "Weight_kg", "BMI",
    "Blood_Pressure_Systolic", "Blood_Pressure_Diastolic", "Heart_Rate",
    "Blood_Glucose", "HbA1c", "Total_Cholesterol", "HDL", "LDL",
    "Triglycerides", "Sleep_Hours", "Exercise_Hours_Per_Week",
    "Daily_Walking_Minutes",
]
CATEGORICAL_FEATURES = [
    "Gender", "Country", "Work_Type", "Residence_Type",
    "Smoking_Status", "Alcohol_Consumption", "Physical_Activity_Level",
    "Stress_Level", "Diet_Quality", "Medication_Adherence",
    "Air_Pollution_Exposure",
    "Family_History_Stroke", "Family_History_Heart_Disease", "Diabetes",
    "Hypertension", "Heart_Disease", "Previous_TIA", "Atrial_Fibrillation",
    "Chronic_Kidney_Disease",
]

CLASS_ORDER = ["Low", "Moderate", "High"]  # urutan ordinal untuk analisis

# Kumpulan baris laporan (teks) — diprint ke terminal + disimpan ke file
REPORT_LINES: list[str] = []


def log(text: str = "") -> None:
    """Cetak ke terminal dan simpan ke laporan."""
    print(text)
    REPORT_LINES.append(text)


def header(title: str) -> None:
    log("")
    log("=" * 78)
    log(title)
    log("=" * 78)


# ---------------------------------------------------------------------------
# 1. Load data
# ---------------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATASET_PATH)
    return df


# ---------------------------------------------------------------------------
# 2. Info umum
# ---------------------------------------------------------------------------
def general_info(df: pd.DataFrame) -> None:
    header("1. INFORMASI UMUM DATASET")
    log(f"Jumlah baris  : {len(df):,}")
    log(f"Jumlah kolom  : {df.shape[1]}")
    log(f"Ukuran memori : {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
    log("")
    log("Tipe data per kolom:")
    for col in df.columns:
        n_missing = df[col].isnull().sum()
        info = f"  - {col:35s} {str(df[col].dtype):10s}"
        if n_missing > 0:
            info += f"  (missing: {n_missing})"
        log(info)


# ---------------------------------------------------------------------------
# 3. Analisis target + imbalanced data
# ---------------------------------------------------------------------------
def target_analysis(df: pd.DataFrame) -> pd.DataFrame:
    header("2. ANALISIS TARGET (Stroke_Risk) & IMBALANCED DATA")

    counts = df[TARGET_COL].value_counts()
    pcts = df[TARGET_COL].value_counts(normalize=True) * 100

    log("Distribusi kelas target:")
    for cls in CLASS_ORDER:
        log(f"  - {cls:10s}: {counts[cls]:>7,} baris  ({pcts[cls]:6.2f}%)")
    log("")
    ratio = counts.max() / counts.min()
    log(f"Rasio kelas mayoritas : minoritas = {counts.max()} : {counts.min()}"
        f" = {ratio:.2f} : 1")
    log("")
    log("KESIMPULAN: Data TIDAK SEIMBANG (imbalanced).")
    log("  - Kelas 'Moderate' mendominasi (68.75%), kelas 'Low' hanya 7.03%.")
    log("  - Implikasi untuk modeling: model yang dilatih tanpa penanganan")
    log("    cenderung bias memprediksi 'Moderate' dan mengabaikan kelas")
    log("    minoritas. Akurasi tinggi bisa menyesatkan (paradox akurasi).")
    log("  - Solusi: SMOTE (Synthetic Minority Over-sampling Technique)")
    log("    pada data training + evaluasi memakai balanced accuracy /")
    log("    macro F1 (bukan hanya accuracy).")
    return counts


def plot_target_distribution(df: pd.DataFrame) -> None:
    counts = df[TARGET_COL].value_counts().reindex(CLASS_ORDER)
    pcts = df[TARGET_COL].value_counts(normalize=True).reindex(CLASS_ORDER) * 100
    colors = {"Low": "#2eab52", "Moderate": "#f0a030", "High": "#d62728"}

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(counts.index, counts.values,
                  color=[colors[c] for c in counts.index], edgecolor="black")
    for bar, pct in zip(bars, pcts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 400,
                f"{bar.get_height():,}\n({pct:.2f}%)", ha="center", fontsize=11)
    ax.set_title("Distribusi Kelas Target: Stroke_Risk\n"
                 "(IMBALANCED — mayoritas : minoritas ≈ 10 : 1)", fontsize=13)
    ax.set_xlabel("Kelas Risiko Stroke")
    ax.set_ylabel("Jumlah Pasien")
    ax.set_ylim(0, counts.max() * 1.18)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "target_distribution.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. Kualitas data
# ---------------------------------------------------------------------------
def data_quality(df: pd.DataFrame) -> None:
    header("3. KUALITAS DATA (missing, duplikat, inkonsistensi, outlier)")

    # --- 4a. Missing values ---
    log("--- 3a. MISSING VALUES ---")
    mv = df.isnull().sum()
    mv = mv[mv > 0].sort_values(ascending=False)
    total_cells = df.size
    total_missing = int(df.isnull().sum().sum())
    if len(mv) == 0:
        log("  Tidak ada missing values.")
    else:
        log(f"  Kolom dengan missing values : {len(mv)} dari {df.shape[1]} kolom")
        log(f"  Total sel hilang            : {total_missing:,} dari "
            f"{total_cells:,} sel ({total_missing / total_cells * 100:.2f}%)")
        log("")
        log("  Rincian per kolom:")
        for col, n in mv.items():
            log(f"    - {col:30s} {n:>6,}  ({n / len(df) * 100:5.2f}%)")
        log("")
        log("  Penanganan yang dipakai:")
        log("    * Numerik    -> imputasi MEDIAN (tahan outlier).")
        log("    * Kategorikal-> imputasi MODA (nilai terbanyak).")
        log("    * Persentase kecil (<5%) -> aman diimputasi; tidak ada kolom")
        log("      yang perlu di-drop.")

    # --- 4b. Duplikat ---
    log("")
    log("--- 3b. DUPLIKAT ---")
    n_dup_full = int(df.duplicated().sum())
    n_dup_id = int(df["Patient_ID"].duplicated().sum())
    log(f"  Baris duplikat penuh : {n_dup_full} ({n_dup_full / len(df) * 100:.2f}%)")
    log(f"  Patient_ID ganda     : {n_dup_id} ({n_dup_id / len(df) * 100:.2f}%)")
    if n_dup_full == 0 and n_dup_id == 0:
        log("  KESIMPULAN: Tidak ada duplikat — data bersih, tidak perlu tindakan.")

    # --- 4c. Inkonsistensi kategori ---
    log("")
    log("--- 3c. INKONSISTENSI KATEGORI ---")
    log("  Nilai unik tiap kolom kategorikal (cek typo / kapitalisasi / label ganda):")
    inconsistent = 0
    for col in CATEGORICAL_FEATURES:
        vals = df[col].dropna().unique().tolist()
        # Cek sederhana: duplikat setelah strip+lower (indikasi inkonsistensi)
        normalized = {str(v).strip().lower() for v in vals}
        if len(normalized) != len(vals):
            inconsistent += 1
            log(f"    [!] {col}: terindikasi inkonsistensi -> {vals}")
        else:
            shown = vals if len(vals) <= 6 else vals[:6] + ["..."]
            log(f"    OK {col:30s} {shown}")
    log("")

    # Cek konsistensi BMI vs Height/Weight (logika internal data)
    mask = df["Height_cm"].notna() & df["Weight_kg"].notna() & df["BMI"].notna()
    expected_bmi = df.loc[mask, "Weight_kg"] / (df.loc[mask, "Height_cm"] / 100) ** 2
    diff = (df.loc[mask, "BMI"] - expected_bmi).abs()
    n_bad = int((diff > 2).sum())
    log(f"  Konsistensi BMI vs Height/Weight: {n_bad} baris tidak konsisten "
        f"(selisih > 2) dari {int(mask.sum()):,} baris terbanding "
        f"({n_bad / mask.sum() * 100:.2f}%)")
    log(f"  Rata-rata selisih absolut: {diff.mean():.3f} (BMI konsisten dengan "
        f"tinggi & berat badan)")
    if inconsistent == 0 and n_bad == 0:
        log("  KESIMPULAN: Tidak ada inkonsistensi kategori maupun nilai — 0%.")

    # --- 4d. Outlier ---
    log("")
    log("--- 3d. OUTLIER (metode IQR: di luar Q1-1.5*IQR .. Q3+1.5*IQR) ---")
    all_num = NUMERIC_FEATURES + ["Stroke_Risk_Score"]
    total_outlier_rows = 0
    for col in all_num:
        s = df[col].dropna()
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        total_outlier_rows += n_out
        flag = " [!]" if n_out > 0 else ""
        log(f"    - {col:28s} min={s.min():7.1f}  max={s.max():7.1f}  "
            f"outlier={n_out:>4,} ({n_out / len(s) * 100:5.2f}%){flag}")
    log("")
    log(f"  Total sel outlier: {total_outlier_rows:,} dari {len(df) * len(all_num):,}"
        f" ({total_outlier_rows / (len(df) * len(all_num)) * 100:.3f}%)")
    log("  KESIMPULAN: Hampir tidak ada outlier (hanya BMI 0.05%); semua rentang")
    log("  nilai masih masuk akal secara medis -> outlier TIDAK dibuang/di-clip,")


# ---------------------------------------------------------------------------
# 5. Korelasi fitur terhadap target
# ---------------------------------------------------------------------------
def correlation_analysis(df: pd.DataFrame) -> pd.DataFrame:
    header("4. KORELASI FITUR TERHADAP TARGET")

    # Target ordinal untuk korelasi: Low=0, Moderate=1, High=2
    tmp = df.copy()
    tmp["_risk_ord"] = tmp[TARGET_COL].map({"Low": 0, "Moderate": 1, "High": 2})

    log("Korelasi Pearson fitur NUMERIK terhadap target "
        "(Low=0, Moderate=1, High=2):")
    corr = tmp[NUMERIC_FEATURES + ["_risk_ord"]].corr(numeric_only=True)[
        "_risk_ord"].drop("_risk_ord").sort_values(ascending=False)
    for feat, r in corr.items():
        sign = "+" if r >= 0 else ""
        log(f"    - {feat:28s} {sign}{r:.3f}")
    log("")
    log("  Fitur berkorelasi TERKUAT:")
    top = corr.abs().sort_values(ascending=False).head(5).index.tolist()
    for feat in top:
        log(f"    * {feat:20s} r = {corr[feat]:+.3f}")
    log("")
    log("  Interpretasi:")
    log("    * AGE (r≈+0.30): pendorong risiko terkuat — bertambah usia ->")
    log("      risiko kelas naik. Konsisten dengan literatur medis stroke.")
    log("    * Blood_Pressure_Systolic / Glukosa / HbA1c / kolesterol (positif):")
    log("      tekanan darah dan metabolisme glukosa-lemak memperbesar risiko.")
    log("    * HDL (r≈-0.07) negatif: kolesterol 'baik' bersifat protektif.")
    log("    * Sleep_Hours, Exercise, Walking ≈ 0: sinyal lemah di dataset ini.")
    return corr


def categorical_analysis(df: pd.DataFrame) -> pd.DataFrame:
    header("4b. PENGARUH FITUR KATEGORIKAL TERHADAP RATA-RATA RISIKO")

    tmp = df.copy()
    tmp["_risk_ord"] = tmp[TARGET_COL].map({"Low": 0, "Moderate": 1, "High": 2})

    log("Rata-rata risiko ordinal (0=Low, 1=Moderate, 2=High) per kategori,")
    log("diurutkan dari selisih (spread) terbesar antar kategorinya:")
    log("")
    spreads = {}
    for col in CATEGORICAL_FEATURES:
        g = tmp.groupby(col, observed=True)["_risk_ord"].mean()
        spreads[col] = g
    spread_sorted = sorted(spreads.items(), key=lambda kv: kv[1].max() - kv[1].min(),
                           reverse=True)
    for col, g in spread_sorted:
        spread = g.max() - g.min()
        parts = " | ".join(f"{k}={v:.3f}" for k, v in g.items())
        log(f"    - {col:30s} spread={spread:.3f}   {parts}")
    log("")
    log("  Interpretasi:")
    log("    * Previous_TIA (spread 0.465): prediktor kategorikal TERKUAT —")
    log("      pasien yang pernah TIA/stroke-mini sangat condong ke High.")
    log("    * Atrial_Fibrillation (0.335): fibrilasi atrium menaikkan risiko besar.")
    log("    * Hypertension, Diabetes, Smoking_Status (≈0.19): risiko klasik.")
    log("    * Gender (≈0.006) & Work_Type (≈0.02): TIDAK ada sinyal -> tetap")
    log("      dimasukkan ke model, tapi bisa dijelaskan tidak informatif.")
    return pd.DataFrame(spreads)


# ---------------------------------------------------------------------------
# 5. Catatan leakage + rekomendasi preprocessing
# ---------------------------------------------------------------------------
def leakage_and_recommendations(df: pd.DataFrame) -> None:
    header("5. KEPUTUSAN PRE-PROCESSING & CATATAN DATA LEAKAGE")

    log("Kolom yang DI-DROP (bukan fitur prediktif):")
    log("  - Patient_ID               : identifier unik tiap pasien.")
    log("  - Stroke_Risk_Score        : DATA LEAKAGE — skor 0-100 yang secara")
    log("      deterministik menentukan kelas target:")
    log("      Low = score <= 34 | Moderate = 35-64 | High >= 65")
    log(f"      (verifikasi: {verify_score_mapping(df)})")
    log("      Jika dipakai sebagai fitur, akurasi ~100% tapi model 'curang'")
    log("      karena memakai informasi hasil/label itu sendiri.")
    log("  - AI_Health_Recommendation  : teks rekomendasi TURUNAN dari risiko.")
    log("  - Doctor_Consultation_Needed: turunan dari tingkat risiko.")
    log("")
    log(f"Jumlah fitur final untuk modeling: {len(NUMERIC_FEATURES)} numerik + "
        f"{len(CATEGORICAL_FEATURES)} kategorikal = "
        f"{len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES)} fitur")
    log("")
    log("Pipeline preprocessing (dikerjakan di train_model.py):")
    log("  1. Numerik    : SimpleImputer(median) -> StandardScaler")
    log("  2. Kategorikal: SimpleImputer(most_frequent) -> OneHotEncoder")
    log("  3. Split 80/20 stratified by target (random_state=42)")
    log("  4. SMOTE hanya pada data TRAINING (via imblearn Pipeline) agar")
    log("     tidak terjadi kebocoran data sintetis ke data test.")
    log("")
    log("Rekomendasi evaluasi: macro F1 / balanced accuracy + per-class recall")
    log("(fokus recall kelas High — false negative paling berbahaya secara medis).")


def verify_score_mapping(df: pd.DataFrame) -> str:
    """Verifikasi mapping Stroke_Risk_Score -> kelas target."""
    tmp = df.dropna(subset=[TARGET_COL, "Stroke_Risk_Score"])
    def expected(score):
        if score <= 34:
            return "Low"
        if score <= 64:
            return "Moderate"
        return "High"
    pred = tmp["Stroke_Risk_Score"].map(expected)
    match = (pred == tmp[TARGET_COL]).mean() * 100
    return f"{match:.2f}% baris cocok dengan mapping tersebut"


# ---------------------------------------------------------------------------
# 6. Grafik-grafik (matplotlib saja, tanpa seaborn)
# ---------------------------------------------------------------------------
def plot_missing_values(df: pd.DataFrame) -> None:
    mv = df.isnull().sum()
    mv = mv[mv > 0].sort_values()
    if mv.empty:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    bars = ax.barh(mv.index, mv.values, color="#4c72b0", edgecolor="black")
    for bar in bars:
        ax.text(bar.get_width() + 15, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():,} ({bar.get_width() / len(df) * 100:.2f}%)",
                va="center", fontsize=10)
    ax.set_title("Missing Values per Kolom (total 0.68% dari seluruh sel)",
                 fontsize=13)
    ax.set_xlabel("Jumlah baris kosong")
    ax.set_xlim(0, mv.max() * 1.25)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "missing_values.png"), dpi=150)
    plt.close(fig)


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    tmp = df.copy()
    tmp["_Risk_ordinal"] = tmp[TARGET_COL].map({"Low": 0, "Moderate": 1, "High": 2})
    cols = NUMERIC_FEATURES + ["_Risk_ordinal"]
    corr = tmp[cols].corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=90, fontsize=9)
    ax.set_yticks(range(len(cols)))
    ax.set_yticklabels(cols, fontsize=9)
    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                    fontsize=7, color="black" if abs(corr.values[i, j]) < 0.6 else "white")
    ax.set_title("Heatmap Korelasi Fitur Numerik + Target (Risk ordinal)", fontsize=13)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Koefisien Pearson")
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close(fig)


def plot_age_by_risk(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = {"Low": "#2eab52", "Moderate": "#f0a030", "High": "#d62728"}
    for cls in CLASS_ORDER:
        ax.hist(df.loc[df[TARGET_COL] == cls, "Age"].dropna(), bins=40,
                alpha=0.55, label=f"{cls} (mean={df.loc[df[TARGET_COL]==cls,'Age'].mean():.1f})",
                color=colors[cls], density=True)
    ax.set_title("Distribusi Umur per Kelas Risiko\n"
                 "Age = fitur berkorelasi terkuat (r ≈ +0.30)", fontsize=13)
    ax.set_xlabel("Umur (tahun)")
    ax.set_ylabel("Kepadatan (density)")
    ax.legend(title="Kelas Risiko")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "age_by_risk.png"), dpi=150)
    plt.close(fig)


def plot_bp_by_risk(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    data = [df.loc[df[TARGET_COL] == cls, "Blood_Pressure_Systolic"].dropna()
            for cls in CLASS_ORDER]
    bp = ax.boxplot(data, tick_labels=CLASS_ORDER, patch_artist=True,
                    medianprops=dict(color="black", linewidth=2))
    colors = ["#2eab52", "#f0a030", "#d62728"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.7)
    ax.set_title("Tekanan Darah Sistolik per Kelas Risiko\n"
                 "Sistolik = fitur berkorelasi terkuat ke-2 (r ≈ +0.26)", fontsize=13)
    ax.set_xlabel("Kelas Risiko Stroke")
    ax.set_ylabel("Tekanan Sistolik (mmHg)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "bp_by_risk.png"), dpi=150)
    plt.close(fig)


def plot_top_features(corr: pd.Series) -> None:
    ordered = corr.sort_values()
    colors = ["#d62728" if v < 0 else "#4c72b0" for v in ordered.values]
    fig, ax = plt.subplots(figsize=(9, 8))
    bars = ax.barh(ordered.index, ordered.values, color=colors, edgecolor="black")
    for bar, v in zip(bars, ordered.values):
        ax.text(v + (0.01 if v >= 0 else -0.01), bar.get_y() + bar.get_height() / 2,
                f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Korelasi Fitur Numerik terhadap Kelas Risiko\n"
                 "(Low=0, Moderate=1, High=2)", fontsize=13)
    ax.set_xlabel("Koefisien Korelasi Pearson")
    ax.set_xlim(ordered.min() - 0.05, ordered.max() + 0.05)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(CHARTS_DIR, "top_features.png"), dpi=150)
    plt.close(fig)


def plot_categorical_risk(df: pd.DataFrame) -> None:
    tmp = df.copy()
    tmp["_risk_ord"] = tmp[TARGET_COL].map({"Low": 0, "Moderate": 1, "High": 2})
    cols = ["Previous_TIA", "Atrial_Fibrillation", "Hypertension", "Diabetes",
            "Smoking_Status", "Stress_Level", "Gender"]
    n = len(cols)
    nrow, ncol = 2, (n + 1) // 2
    fig, axes = plt.subplots(nrow, ncol, figsize=(14, 7))
    axes = axes.flatten()
    for ax, col in zip(axes, cols):
        g = tmp.groupby(col, observed=True)["_risk_ord"].mean().sort_values()
        bars = ax.bar(g.index.astype(str), g.values,
                      color=["#2eab52" if v < 1.2 else "#d62728" for v in g.values],
                      edgecolor="black")
        ax.set_title(f"{col}\n(spread={g.max()-g.min():.3f})", fontsize=11)
        ax.set_ylabel("Rata-rata risiko")
        ax.set_ylim(0, 2)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Rata-rata Risiko (0=Low, 1=Moderate, 2=High) per Kategori —\n"
                 "Previous_TIA prediktor kategorikal terkuat; Gender tidak ada sinyal",
                 fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    fig.savefig(os.path.join(CHARTS_DIR, "categorical_risk.png"), dpi=150)
    plt.close(fig)


def plot_feature_distributions(df: pd.DataFrame) -> None:
    n = len(NUMERIC_FEATURES)
    nrow, ncol = 4, 4
    fig, axes = plt.subplots(nrow, ncol, figsize=(16, 12))
    axes = axes.flatten()
    for ax, col in zip(axes, NUMERIC_FEATURES):
        ax.hist(df[col].dropna(), bins=40, color="#4c72b0", edgecolor="white")
        ax.set_title(col, fontsize=10)
        ax.tick_params(labelsize=8)
    for ax in axes[n:]:
        ax.set_visible(False)
    fig.suptitle("Distribusi Seluruh Fitur Numerik", fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(os.path.join(CHARTS_DIR, "feature_distributions.png"), dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    os.makedirs(CHARTS_DIR, exist_ok=True)

    log("=" * 78)
    log("LAPORAN EDA — DATASET STROKE RISK PREDICTION")
    log(f"Dibuat: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"Sumber: {DATASET_PATH}")
    log("=" * 78)

    df = load_data()

    # Analisis teks
    general_info(df)
    target_analysis(df)
    data_quality(df)
    corr = correlation_analysis(df)
    categorical_analysis(df)
    leakage_and_recommendations(df)

    # Grafik
    plot_target_distribution(df)
    plot_missing_values(df)
    plot_correlation_heatmap(df)
    plot_age_by_risk(df)
    plot_bp_by_risk(df)
    plot_top_features(corr)
    plot_categorical_risk(df)
    plot_feature_distributions(df)

    # Simpan laporan
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("\n".join(REPORT_LINES))
    print("\n" + "=" * 78)
    print(f"Laporan tersimpan   : {REPORT_PATH}")
    print(f"8 grafik tersimpan  : {CHARTS_DIR}/ *.png")
    print("=" * 78)


if __name__ == "__main__":
    main()
