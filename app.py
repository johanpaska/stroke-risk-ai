# -*- coding: utf-8 -*-
"""
app.py — Aplikasi Web Prediksi Risiko Stroke (Streamlit)
UI clean & modern dengan custom CSS (kelas pro).

3 halaman (sidebar):
  1. Prediksi      : form 35 fitur pasien -> kelas + probabilitas
  2. EDA Dashboard : grafik hasil eksplorasi data (charts/*.png)
  3. Info Model    : perbandingan 6 algoritma + confusion matrix + SMOTE

Jalankan: streamlit run app.py
"""

import json
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import base64

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# ============================================================
# KONFIGURASI
# ============================================================
DATASET_PATH = "stroke_risk_prediction_dataset.csv"
MODEL_PATH = "outputs/model.joblib"
METADATA_PATH = "outputs/model_metadata.json"
METRICS_PATH = "outputs/model_metrics.json"
CHARTS_DIR = "charts"
EDA_REPORT_PATH = "eda_report.txt"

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
]
BINARY_FEATURES = [
    "Family_History_Stroke", "Family_History_Heart_Disease",
    "Diabetes", "Hypertension", "Heart_Disease",
    "Previous_TIA", "Atrial_Fibrillation", "Chronic_Kidney_Disease",
]

INT_FEATURES = {
    "Age", "Height_cm", "Weight_kg", "Blood_Pressure_Systolic",
    "Blood_Pressure_Diastolic", "Heart_Rate", "Blood_Glucose",
    "Total_Cholesterol", "HDL", "LDL", "Triglycerides", "Daily_Walking_Minutes",
}

# Label tampilan form (kolom -> teks ramah)
LABELS = {
    "Age": "Usia (tahun)",
    "Height_cm": "Tinggi Badan (cm)",
    "Weight_kg": "Berat Badan (kg)",
    "BMI": "BMI (kg/m²)",
    "Blood_Pressure_Systolic": "Tekanan Darah Sistolik (mmHg)",
    "Blood_Pressure_Diastolic": "Tekanan Darah Diastolik (mmHg)",
    "Heart_Rate": "Detak Jantung (bpm)",
    "Blood_Glucose": "Gula Darah (mg/dL)",
    "HbA1c": "HbA1c (%)",
    "Total_Cholesterol": "Kolesterol Total (mg/dL)",
    "HDL": "HDL — Kolesterol Baik (mg/dL)",
    "LDL": "LDL — Kolesterol Jahat (mg/dL)",
    "Triglycerides": "Trigliserida (mg/dL)",
    "Sleep_Hours": "Jam Tidur / Hari",
    "Exercise_Hours_Per_Week": "Jam Olahraga / Minggu",
    "Daily_Walking_Minutes": "Jalan Kaki / Hari (menit)",
    "Gender": "Jenis Kelamin",
    "Country": "Negara",
    "Work_Type": "Jenis Pekerjaan",
    "Residence_Type": "Tempat Tinggal",
    "Smoking_Status": "Status Merokok",
    "Alcohol_Consumption": "Konsumsi Alkohol",
    "Physical_Activity_Level": "Tingkat Aktivitas Fisik",
    "Stress_Level": "Tingkat Stres",
    "Diet_Quality": "Kualitas Diet",
    "Medication_Adherence": "Kepatuhan Minum Obat",
    "Air_Pollution_Exposure": "Paparan Polusi Udara",
    "Family_History_Stroke": "Riwayat Keluarga: Stroke",
    "Family_History_Heart_Disease": "Riwayat Keluarga: Penyakit Jantung",
    "Diabetes": "Diabetes",
    "Hypertension": "Hipertensi",
    "Heart_Disease": "Penyakit Jantung",
    "Previous_TIA": "Pernah TIA (Stroke Mini)",
    "Atrial_Fibrillation": "Atrial Fibrillation",
    "Chronic_Kidney_Disease": "Penyakit Ginjal Kronis",
}

# Terjemahan opsi kategori ke Bahasa Indonesia untuk tampilan UI
FEATURE_OPTION_LABELS = {
    "Gender": {
        "Female": "Perempuan",
        "Male": "Laki-laki",
        "Other": "Lainnya",
    },
    "Residence_Type": {
        "Urban": "Perkotaan",
        "Rural": "Pedesaan",
    },
    "Work_Type": {
        "Government": "PNS / Pegawai Pemerintah",
        "Private": "Karyawan Swasta",
        "Retired": "Pensiunan",
        "Self-Employed": "Wiraswasta / Mandiri",
        "Student": "Pelajar / Mahasiswa",
    },
    "Smoking_Status": {
        "Never": "Tidak Pernah",
        "Former": "Mantan Perokok",
        "Current": "Perokok Aktif",
    },
    "Alcohol_Consumption": {
        "Never": "Tidak Pernah",
        "Occasionally": "Kadang-kadang",
        "Frequently": "Sering / Rutin",
    },
    "Physical_Activity_Level": {
        "Low": "Rendah",
        "Moderate": "Sedang",
        "High": "Tinggi",
    },
    "Stress_Level": {
        "Low": "Rendah",
        "Moderate": "Sedang",
        "High": "Tinggi",
    },
    "Diet_Quality": {
        "Poor": "Buruk / Kurang Sehat",
        "Average": "Cukup / Rata-rata",
        "Healthy": "Sehat & Bergizi",
    },
    "Medication_Adherence": {
        "Poor": "Kurang Patuh / Jarang",
        "Average": "Cukup Patuh",
        "Excellent": "Sangat Patuh",
    },
    "Air_Pollution_Exposure": {
        "Low": "Rendah",
        "Medium": "Sedang",
        "High": "Tinggi",
    },
    "Country": {
        "Australia": "Australia",
        "Bangladesh": "Bangladesh",
        "Brazil": "Brasil",
        "Canada": "Kanada",
        "China": "Tiongkok",
        "France": "Prancis",
        "Germany": "Jerman",
        "India": "India",
        "Indonesia": "Indonesia",
        "Italy": "Italia",
        "Japan": "Jepang",
        "Malaysia": "Malaysia",
        "Mexico": "Meksiko",
        "Nigeria": "Nigeria",
        "Pakistan": "Pakistan",
        "Russia": "Rusia",
        "Saudi Arabia": "Arab Saudi",
        "Singapore": "Singapura",
        "South Africa": "Afrika Selatan",
        "South Korea": "Korea Selatan",
        "Spain": "Spanyol",
        "Turkey": "Turki",
        "UAE": "Uni Emirat Arab (UEA)",
        "United Kingdom": "Inggris (UK)",
        "United States": "Amerika Serikat (USA)",
    },
}


def format_option(col, val):
    """Format nilai opsi kategori menjadi teks Bahasa Indonesia untuk UI."""
    return FEATURE_OPTION_LABELS.get(col, {}).get(val, str(val))

# ============================================================
# LUCIDE ICON SET (inline SVG — no network dependency)
# ------------------------------------------------------------
# Semua ikon berasal dari lucide.dev — MIT license. Ditulis
# inline sebagai SVG agar konsisten dengan sistem warna CSS
# (currentColor) dan tidak bergantung font emoji sistem operasi.
# ============================================================
LUCIDE = {
    "brain":         '<path d="M12 5a3 3 0 1 0-5.997.125 4 4 0 0 0-2.526 5.77 4 4 0 0 0 .556 6.588A4 4 0 1 0 12 18Z"/><path d="M12 5a3 3 0 1 1 5.997.125 4 4 0 0 1 2.526 5.77 4 4 0 0 1-.556 6.588A4 4 0 1 1 12 18Z"/>',
    "activity":      '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.5.5 0 0 1-.96 0L9.68 3.18a.5.5 0 0 0-.96 0l-2.35 8.36A2 2 0 0 1 4.44 13H2"/>',
    "heart-pulse":   '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.29 1.51 4.04 3 5.5l7 7Z"/><path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/>',
    "stethoscope":   '<path d="M11 2v2"/><path d="M5 2v2"/><path d="M5 3H4a2 2 0 0 0-2 2v4a6 6 0 0 0 12 0V5a2 2 0 0 0-2-2h-1"/><path d="M8 15a6 6 0 0 0 12 0v-3"/><circle cx="20" cy="10" r="2"/>',
    "flask":         '<path d="M10 2v7.31"/><path d="M14 9.3V1.99"/><path d="M8.5 2h7"/><path d="M14 9.3a6.5 6.5 0 1 1-4 0"/>',
    "cigarette":     '<path d="M18 12H2v4h16"/><path d="M22 12v4"/><path d="M7 12v4"/><path d="M18 8c0-2.5-2-2.5-2-5"/><path d="M22 8c0-2.5-2-2.5-2-5"/>',
    "hospital":      '<path d="M12 6v4"/><path d="M14 14h-4"/><path d="M14 18h-4"/><path d="M14 8h-4"/><path d="M18 12h2a2 2 0 0 1 2 2v6a2 2 0 0 1-2 2H4a2 2 0 0 1-2-2v-6a2 2 0 0 1 2-2h2"/><path d="M18 22V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v18"/>',
    "user":          '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
    "dices":         '<rect width="12" height="12" x="2" y="10" rx="2" ry="2"/><path d="m17.92 14 3.5-3.5a2.24 2.24 0 0 0 0-3l-5-4.92a2.24 2.24 0 0 0-3 0L10 6"/><path d="M6 14h.01"/><path d="M10 18h.01"/>',
    "sparkles":      '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/><path d="M20 3v4"/><path d="M22 5h-4"/><path d="M4 17v2"/><path d="M5 18H3"/>',
    "alert-triangle":'<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" x2="12" y1="9" y2="13"/><line x1="12" x2="12.01" y1="17" y2="17"/>',
    "lightbulb":     '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "check-circle":  '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><path d="m9 11 3 3L22 4"/>',
    "x-circle":      '<circle cx="12" cy="12" r="10"/><path d="m15 9-6 6"/><path d="m9 9 6 6"/>',
    "shield-check":  '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m9 12 2 2 4-4"/>',
    "shield-alert":  '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "shield-x":      '<path d="M20 13c0 5-3.5 7.5-7.66 8.95a1 1 0 0 1-.67-.01C7.5 20.5 4 18 4 13V6a1 1 0 0 1 1-1c2 0 4.5-1.2 6.24-2.72a1.17 1.17 0 0 1 1.52 0C14.51 3.81 17 5 19 5a1 1 0 0 1 1 1z"/><path d="m14.5 9-5 5"/><path d="m9.5 9 5 5"/>',
    "bar-chart":     '<line x1="12" x2="12" y1="20" y2="10"/><line x1="18" x2="18" y1="20" y2="4"/><line x1="6" x2="6" y1="20" y2="16"/>',
    "database":      '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "layers":        '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="M2 12a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 12"/><path d="M2 17a1 1 0 0 0 .58.91l8.6 3.91a2 2 0 0 0 1.65 0l8.58-3.9A1 1 0 0 0 22 17"/>',
    "cpu":           '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "trophy":        '<path d="M6 9H4.5a2.5 2.5 0 0 1 0-5H6"/><path d="M18 9h1.5a2.5 2.5 0 0 0 0-5H18"/><path d="M4 22h16"/><path d="M10 14.66V17c0 .55-.47.98-.97 1.21C7.85 18.75 7 20.24 7 22"/><path d="M14 14.66V17c0 .55.47.98.97 1.21C16.15 18.75 17 20.24 17 22"/><path d="M18 2H6v7a6 6 0 0 0 12 0V2Z"/>',
    "clipboard":     '<rect width="8" height="4" x="8" y="2" rx="1" ry="1"/><path d="M16 4h2a2 2 0 0 1 2 2v14a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2h2"/>',
    "settings":      '<path d="M12.22 2h-.44a2 2 0 0 0-2 2v.18a2 2 0 0 1-1 1.73l-.43.25a2 2 0 0 1-2 0l-.15-.08a2 2 0 0 0-2.73.73l-.22.38a2 2 0 0 0 .73 2.73l.15.1a2 2 0 0 1 1 1.72v.51a2 2 0 0 1-1 1.74l-.15.09a2 2 0 0 0-.73 2.73l.22.38a2 2 0 0 0 2.73.73l.15-.08a2 2 0 0 1 2 0l.43.25a2 2 0 0 1 1 1.73V20a2 2 0 0 0 2 2h.44a2 2 0 0 0 2-2v-.18a2 2 0 0 1 1-1.73l.43-.25a2 2 0 0 1 2 0l.15.08a2 2 0 0 0 2.73-.73l.22-.39a2 2 0 0 0-.73-2.73l-.15-.08a2 2 0 0 1-1-1.74v-.5a2 2 0 0 1 1-1.74l.15-.09a2 2 0 0 0 .73-2.73l-.22-.38a2 2 0 0 0-2.73-.73l-.15.08a2 2 0 0 1-2 0l-.43-.25a2 2 0 0 1-1-1.73V4a2 2 0 0 0-2-2z"/><circle cx="12" cy="12" r="3"/>',
    "circle-dot":    '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="1"/>',
    "graduation":    '<path d="M21.42 10.922a1 1 0 0 0-.019-1.838L12.83 5.18a2 2 0 0 0-1.66 0L2.6 9.08a1 1 0 0 0 0 1.832l8.57 3.908a2 2 0 0 0 1.66 0z"/><path d="M22 10v6"/><path d="M6 12.5V16a6 3 0 0 0 12 0v-3.5"/>',
    "file-text":     '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "search":        '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/>',
    "grid":          '<rect width="7" height="7" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/><rect width="7" height="7" x="3" y="14" rx="1"/>',
    "gauge":         '<path d="M12 16v-4"/><path d="M12 12 9.7 9.7"/><path d="M16.24 7.76a6 6 0 0 1 .68 8.41M7.76 16.24a6 6 0 0 1-.68-8.41"/><circle cx="12" cy="12" r="10"/>',
    "target":        '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "utensils":      '<path d="M3 2v7c0 1.1.9 2 2 2h4a2 2 0 0 0 2-2V2"/><path d="M7 2v20"/><path d="M21 15V2a5 5 0 0 0-5 5v6c0 1.1.9 2 2 2h3Zm0 0v7"/>',
    "dumbbell":      '<path d="M14.4 14.4 9.6 9.6"/><path d="M18.657 21.485a2 2 0 1 1-2.829-2.828l-1.767-1.768a2 2 0 1 1-2.829-2.829l6.364-6.364a2 2 0 1 1 2.829 2.829l1.767 1.767a2 2 0 1 1 2.829 2.829z"/>',
    "wind":          '<path d="M17.7 7.7a2.5 2.5 0 1 1 1.8 4.3H2"/><path d="M9.6 4.6A2 2 0 1 1 11 8H2"/><path d="M12.6 19.4A2 2 0 1 0 14 16H2"/>',
    "droplets":      '<path d="M7 16.3c2.2 0 4-1.83 4-4.05 0-1.16-.57-2.26-1.71-3.19S7.29 6.75 7 5.3c-.29 1.45-1.14 2.84-2.29 3.76S3 11.1 3 12.25c0 2.22 1.8 4.05 4 4.05z"/><path d="M12.56 6.6A10.97 10.97 0 0 0 14 3.02c.5 2.5 2 4.9 4 6.5s3 3.5 3 5.5a6.98 6.98 0 0 1-11.91 4.97"/>',
    "thermometer":   '<path d="M14 4v10.54a4 4 0 1 1-4 0V4a2 2 0 0 1 4 0Z"/>',
    "pill":          '<path d="m10.5 20.5 10-10a4.95 4.95 0 1 0-7-7l-10 10a4.95 4.95 0 1 0 7 7Z"/><path d="m8.5 8.5 7 7"/>',
    "moon":          '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
    "trending-up":   '<polyline points="22 7 13.5 15.5 8.5 10.5 2 17"/><polyline points="16 7 22 7 22 13"/>',
    "circle-check":  '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
    "scale":         '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
    "zap":           '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
    "list-checks":   '<path d="m3 17 2 2 4-4"/><path d="m3 7 2 2 4-4"/><path d="M13 6h8"/><path d="M13 12h8"/><path d="M13 18h8"/>',
    "arrow-right":   '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
    "calendar":      '<path d="M8 2v4"/><path d="M16 2v4"/><rect width="18" height="18" x="3" y="4" rx="2"/><path d="M3 10h18"/>',
    "map-pin":       '<path d="M20 10c0 4.993-5.539 10.193-7.399 11.799a1 1 0 0 1-1.202 0C9.539 20.193 4 14.993 4 10a8 8 0 0 1 16 0"/><circle cx="12" cy="10" r="3"/>',
    "briefcase":     '<path d="M16 20V4a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/><rect width="20" height="14" x="2" y="6" rx="2"/>',
    "ruler":         '<path d="M21.3 15.3a2.4 2.4 0 0 1 0 3.4l-2.6 2.6a2.4 2.4 0 0 1-3.4 0L2.7 8.7a2.41 2.41 0 0 1 0-3.4l2.6-2.6a2.41 2.41 0 0 1 3.4 0Z"/><path d="m14.5 12.5 2-2"/><path d="m11.5 9.5 2-2"/><path d="m8.5 6.5 2-2"/><path d="m17.5 15.5 2-2"/>',
}


def icon(name, size=16, stroke=2, cls=""):
    """Render Lucide icon as inline SVG. `cls` = tambahan class CSS."""
    body = LUCIDE.get(name, "")
    return (
        f'<span class="icon {cls}"><svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round">{body}</svg></span>'
    )


CLASS_INFO = {
    "Low": {
        "css": "low", "icon": "shield-check", "judul": "Risiko Rendah",
        "rekomendasi": (
            "Risiko stroke tergolong **rendah**. Pertahankan gaya hidup sehat: "
            "olahraga teratur, diet seimbang, tidur cukup, dan hindari merokok. "
            "Tetap lakukan pemeriksaan kesehatan rutin (minimal 1× per tahun)."
        ),
    },
    "Moderate": {
        "css": "moderate", "icon": "shield-alert", "judul": "Risiko Sedang",
        "rekomendasi": (
            "Risiko stroke tergolong **sedang**. Disarankan: perbaiki gaya hidup "
            "(kurangi garam & gula, tingkatkan aktivitas fisik, kelola stres), "
            "pantau tekanan darah dan gula darah secara berkala, serta "
            "konsultasi ke dokter bila muncul gejala."
        ),
    },
    "High": {
        "css": "high", "icon": "shield-x", "judul": "Risiko Tinggi",
        "rekomendasi": (
            "Risiko stroke tergolong **TINGGI**. Segera konsultasikan ke dokter "
            "untuk evaluasi menyeluruh (tekanan darah, gula darah, kolesterol, "
            "dan kondisi jantung). Kelola faktor risiko yang ada, patuhi terapi "
            "obat bila diresepkan, dan hindari pemicu (merokok, alkohol, stres)."
        ),
    },
}

st.set_page_config(page_title="Prediksi Risiko Stroke", page_icon="🧠",
                   layout="wide")

# Muat custom CSS
try:
    with open(os.path.join(".streamlit", "style.css"), "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)
except FileNotFoundError:
    pass


# ============================================================
# HELPER UI (komponen HTML kustom)
# ============================================================
def hero(kicker, title, desc, kicker_icon=None):
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-kicker">{kicker}</div>
            <h1>{title}</h1>
            <p>{desc}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section(title, sub=None, ico=None):
    ico_html = f'<span class="st-ico">{icon(ico, 18, 2.2)}</span>' if ico else ""
    html = f'<div class="section-title">{ico_html}{title}</div>'
    if sub:
        html += f'<div class="section-sub">{sub}</div>'
    st.markdown(html, unsafe_allow_html=True)


def metric_strip(items):
    """items: list of (label, value, note, color_class)."""
    cells = ""
    for label, value, note, cls in items:
        cells += (
            f'<div class="metric-mini {cls}">'
            f'<div class="mm-label">{label}</div>'
            f'<div class="mm-value">{value}</div>'
            f'<div class="mm-note">{note}</div></div>'
        )
    st.markdown(f'<div class="metric-strip">{cells}</div>',
                unsafe_allow_html=True)


def result_banner(pred_label, algo, confidence):
    """Hero result card with SVG gauge semi-circle."""
    ci = CLASS_INFO.get(pred_label, CLASS_INFO["Moderate"])
    pct = confidence * 100

    # Gauge arc: 180° semi-circle, radius=70
    r = 70
    cx, cy = 90, 85
    circumference = 3.14159 * r  # half circle
    filled = circumference * confidence
    gap = circumference - filled
    color_map = {"low": "#059669", "moderate": "#D97706", "high": "#DC2626"}
    gauge_color = color_map.get(ci["css"], "#D97706")
    track_color = "#E2E8F0"

    gauge_svg = (
        f'<svg class="gauge-svg" viewBox="0 0 180 110" xmlns="http://www.w3.org/2000/svg">'
        # Track (background arc)
        f'<path d="M 20 85 A {r} {r} 0 0 1 160 85" '
        f'fill="none" stroke="{track_color}" stroke-width="12" stroke-linecap="round"/>'
        # Filled arc
        f'<path d="M 20 85 A {r} {r} 0 0 1 160 85" '
        f'fill="none" stroke="{gauge_color}" stroke-width="12" stroke-linecap="round" '
        f'stroke-dasharray="{filled:.1f} {gap:.1f}" '
        f'class="gauge-fill"/>'
        # Center text
        f'<text x="{cx}" y="68" text-anchor="middle" '
        f'class="gauge-pct" fill="{gauge_color}">{pct:.1f}%</text>'
        f'<text x="{cx}" y="88" text-anchor="middle" '
        f'class="gauge-label">keyakinan model</text>'
        f'</svg>'
    )

    st.markdown(
        f"""
        <div class="report-hero {ci['css']}" style="--gauge-color: {gauge_color}">
            <div class="rh-gauge">{gauge_svg}</div>
            <div class="rh-info">
                <div class="rh-kicker">Hasil Analisis Prediksi</div>
                <div class="rh-title">{ci['judul']}</div>
                <div class="rh-meta">
                    <span class="rh-algo">{icon('cpu', 13)} {algo}</span>
                    <span class="rh-conf">{icon('target', 13)} Confidence: {pct:.1f}%</span>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def prob_bars(proba, labels):
    """Donut ring chart + 3 metric cards for probability distribution."""
    order = ["Low", "Moderate", "High"]
    judul = {"Low": "Rendah", "Moderate": "Sedang", "High": "Tinggi"}
    colors = {"Low": "#059669", "Moderate": "#D97706", "High": "#DC2626"}
    bg_colors = {"Low": "#ECFDF5", "Moderate": "#FFFBEB", "High": "#FEF2F2"}
    icons_map = {"Low": "shield-check", "Moderate": "shield-alert", "High": "shield-x"}

    pred_idx = int(np.argmax(proba))
    pred_label = labels[pred_idx]

    # --- Build donut ring SVG ---
    r = 54
    cx, cy = 65, 65
    circumference = 2 * 3.14159 * r
    segments = []
    offset = 0
    for lab in order:
        i = labels.index(lab)
        p = float(proba[i])
        seg_len = circumference * p
        segments.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" '
            f'stroke="{colors[lab]}" stroke-width="14" '
            f'stroke-dasharray="{seg_len:.1f} {circumference - seg_len:.1f}" '
            f'stroke-dashoffset="{-offset:.1f}" '
            f'transform="rotate(-90 {cx} {cy})" '
            f'class="donut-seg"/>'
        )
        offset += seg_len

    donut_svg = (
        f'<svg class="donut-svg" viewBox="0 0 130 130" xmlns="http://www.w3.org/2000/svg">'
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="none" stroke="#E2E8F0" stroke-width="14"/>'
        + "".join(segments)
        + f'<text x="{cx}" y="{cy - 4}" text-anchor="middle" class="donut-big">'
        f'{float(proba[pred_idx])*100:.0f}%</text>'
        f'<text x="{cx}" y="{cy + 12}" text-anchor="middle" class="donut-sub">'
        f'{judul[pred_label]}</text>'
        f'</svg>'
    )

    # --- Build 3 metric cards ---
    cards = ""
    for lab in order:
        i = labels.index(lab)
        p = float(proba[i]) * 100
        is_active = (lab == pred_label)
        active_cls = " active" if is_active else ""
        cards += (
            f'<div class="prob-card{active_cls}" style="--pc-color:{colors[lab]}; --pc-bg:{bg_colors[lab]}">'
            f'<div class="pc-icon">{icon(icons_map[lab], 18)}</div>'
            f'<div class="pc-label">{judul[lab]}</div>'
            f'<div class="pc-value">{p:.1f}<span class="pc-unit">%</span></div>'
            f'<div class="pc-bar-track"><div class="pc-bar-fill" style="width:{max(p, 5):.0f}%"></div></div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="prob-section">'
        f'<div class="ps-donut">{donut_svg}</div>'
        f'<div class="ps-cards">{cards}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def patient_summary(payload):
    """Compact patient profile strip with key vital stats."""
    age = payload.get("Age", "-")
    gender_raw = payload.get("Gender", "-")
    gender = FEATURE_OPTION_LABELS.get("Gender", {}).get(gender_raw, gender_raw)
    bmi = payload.get("BMI", "-")
    bp_sys = payload.get("Blood_Pressure_Systolic", "-")
    bp_dia = payload.get("Blood_Pressure_Diastolic", "-")
    glucose = payload.get("Blood_Glucose", "-")
    hba1c = payload.get("HbA1c", "-")
    chol = payload.get("Total_Cholesterol", "-")

    stats = [
        ("user", "Usia", f"{int(age) if age != '-' else '-'} thn", ""),
        ("ruler", "Tinggi", f"{payload.get('Height_cm', '-')} cm", ""),
        ("scale", "BMI", f"{bmi}", "≥30 = Obesitas" if isinstance(bmi, (int, float)) and bmi >= 30 else ""),
        ("activity", "Sistolik", f"{int(bp_sys) if bp_sys != '-' else '-'} mmHg",
         "tinggi" if isinstance(bp_sys, (int, float)) and bp_sys >= 140 else ""),
        ("droplets", "Gula Darah", f"{int(glucose) if glucose != '-' else '-'} mg/dL",
         "tinggi" if isinstance(glucose, (int, float)) and glucose >= 140 else ""),
        ("thermometer", "HbA1c", f"{hba1c}%",
         "tinggi" if isinstance(hba1c, (int, float)) and hba1c >= 6.5 else ""),
        ("flask", "Kolesterol", f"{int(chol) if chol != '-' else '-'} mg/dL",
         "tinggi" if isinstance(chol, (int, float)) and chol >= 240 else ""),
    ]

    items = ""
    for ico_name, label, value, flag in stats:
        flag_cls = ' ps-flag' if flag else ''
        items += (
            f'<div class="ps-stat{flag_cls}">'
            f'<div class="ps-stat-icon">{icon(ico_name, 15)}</div>'
            f'<div class="ps-stat-label">{label}</div>'
            f'<div class="ps-stat-value">{value}</div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="patient-summary">'
        f'<div class="psm-header">'
        f'{icon("clipboard", 15)} <span>Ringkasan Profil Pasien</span>'
        f'<span class="psm-gender">{icon("user", 12)} {gender}</span>'
        f'</div>'
        f'<div class="psm-grid">{items}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


RISK_ICONS = {
    "Pernah TIA": "zap",
    "Atrial fibrillation": "activity",
    "Hipertensi": "trending-up",
    "Diabetes": "droplets",
    "Penyakit jantung": "heart-pulse",
    "Penyakit ginjal": "flask",
    "Riwayat keluarga": "user",
    "Perokok aktif": "cigarette",
    "Konsumsi alkohol": "flask",
    "Tingkat stres": "zap",
    "Kualitas diet": "utensils",
    "Aktivitas fisik": "dumbbell",
    "Paparan polusi": "wind",
    "Tekanan darah": "activity",
    "Gula darah": "droplets",
    "HbA1c": "thermometer",
    "Kolesterol": "flask",
    "Obesitas": "scale",
    "Usia lanjut": "calendar",
}


def _get_risk_icon(text):
    """Find matching icon for a risk factor text."""
    for key, ico_name in RISK_ICONS.items():
        if key.lower() in text.lower():
            return ico_name
    return "alert-triangle"


def risk_pills(risks):
    """Rich 2-column risk factor grid cards."""
    if not risks:
        return
    count = len(risks)
    cards = ""
    for r in risks:
        ico_name = _get_risk_icon(r)
        cards += (
            f'<div class="risk-card">'
            f'<div class="rc-icon">{icon(ico_name, 16)}</div>'
            f'<div class="rc-text">{r}</div>'
            f'</div>'
        )
    st.markdown(
        f'<div class="risk-section">'
        f'<div class="rs-header">'
        f'<div class="rs-title">{icon("alert-triangle", 16)} Faktor Risiko Terdeteksi</div>'
        f'<span class="rs-count">{count} faktor</span>'
        f'</div>'
        f'<div class="rs-sub">Kondisi pasien yang berkaitan dengan peningkatan risiko stroke</div>'
        f'<div class="risk-grid">{cards}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


# Rekomendasi terstruktur per kelas risiko
RECO_ITEMS = {
    "Low": [
        ("shield-check", "Pertahankan Gaya Hidup Sehat",
         "Terus jaga pola olahraga teratur, diet seimbang, dan tidur cukup."),
        ("utensils", "Nutrisi & Diet",
         "Konsumsi buah, sayur, dan makanan rendah garam. Batasi lemak jenuh."),
        ("stethoscope", "Pemeriksaan Rutin",
         "Lakukan check-up kesehatan minimal 1× per tahun untuk deteksi dini."),
    ],
    "Moderate": [
        ("activity", "Perbaiki Gaya Hidup",
         "Kurangi garam & gula, tingkatkan aktivitas fisik, dan kelola stres harian."),
        ("stethoscope", "Monitoring Berkala",
         "Pantau tekanan darah dan gula darah secara rutin setiap 3–6 bulan."),
        ("hospital", "Konsultasi Dokter",
         "Kunjungi dokter bila muncul gejala seperti sakit kepala hebat, mati rasa, atau gangguan bicara."),
        ("pill", "Patuhi Pengobatan",
         "Jika sudah diresepkan obat, jangan putus terapi tanpa konsultasi dokter."),
    ],
    "High": [
        ("hospital", "Segera ke Dokter",
         "Lakukan evaluasi menyeluruh: tekanan darah, gula darah, kolesterol, dan kondisi jantung."),
        ("pill", "Terapi & Pengobatan",
         "Patuhi terapi obat yang diresepkan. Jangan modifikasi dosis sendiri."),
        ("x-circle", "Hindari Pemicu",
         "Stop merokok, hindari alkohol, dan kelola stres secara aktif."),
        ("activity", "Aktivitas Fisik Terukur",
         "Mulai olahraga ringan 30 menit/hari dengan pengawasan. Jangan langsung berat."),
        ("utensils", "Diet Ketat",
         "Batasi garam (<5g/hari), gula, dan lemak jenuh. Perbanyak serat & sayuran."),
    ],
}


def reco_box(pred_label):
    """Structured recommendation card with icon action items."""
    ci = CLASS_INFO.get(pred_label, CLASS_INFO["Moderate"])
    items = RECO_ITEMS.get(pred_label, RECO_ITEMS["Moderate"])
    color_map = {"low": "#059669", "moderate": "#D97706", "high": "#DC2626"}
    bg_map = {"low": "#ECFDF5", "moderate": "#FFFBEB", "high": "#FEF2F2"}
    reco_color = color_map.get(ci["css"], "#D97706")
    reco_bg = bg_map.get(ci["css"], "#FFFBEB")

    items_html = ""
    for ico_name, title, desc in items:
        items_html += (
            f'<div class="reco-item">'
            f'<div class="ri-icon">{icon(ico_name, 16)}</div>'
            f'<div class="ri-body">'
            f'<div class="ri-title">{title}</div>'
            f'<div class="ri-desc">{desc}</div>'
            f'</div>'
            f'</div>'
        )

    st.markdown(
        f'<div class="reco-card" style="--reco-color:{reco_color}; --reco-bg:{reco_bg}">'
        f'<div class="rc-header">'
        f'{icon("list-checks", 16)} <span>Rekomendasi Tindakan</span>'
        f'</div>'
        f'<div class="reco-items">{items_html}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def dot_divider():
    st.markdown(
        '<div class="dot-divider"><span></span><span></span><span></span></div>',
        unsafe_allow_html=True,
    )


def chart_frame(path, caption):
    """Kartu chart: PNG di-encode base64 agar tampil di HTML custom."""
    if os.path.exists(path):
        with open(path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        st.markdown(
            f'<div class="chart-frame">'
            f'<img src="data:image/png;base64,{b64}" width="100%">'
            f'<div class="chart-cap">{caption}</div></div>',
            unsafe_allow_html=True,
        )
    else:
        st.warning(f"Grafik tidak ditemukan: {path} — jalankan `python eda.py`.")


# ============================================================
# LOADER (cached)
# ============================================================
@st.cache_data
def load_dataset():
    return pd.read_csv(DATASET_PATH)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def label_of(col):
    return LABELS.get(col, col.replace("_", " "))


def fmt_val(col, v):
    return int(round(v)) if col in INT_FEATURES else round(float(v), 1)


# ============================================================
# NILAI DEFAULT & CONTOH PASIEN
# ============================================================
def get_defaults():
    ds = load_dataset()
    defaults = {}
    for c in NUMERIC_FEATURES:
        defaults[c] = fmt_val(c, ds[c].median())
    for c in CATEGORICAL_FEATURES:
        defaults[c] = str(ds[c].mode().iloc[0])
    for c in BINARY_FEATURES:
        defaults[c] = (str(ds[c].mode().iloc[0]) == "Yes")
    return defaults


def set_random_patient():
    ds = load_dataset()
    row = ds.sample(n=1, random_state=int(np.random.randint(1_000_000))).iloc[0]
    for c in NUMERIC_FEATURES:
        if pd.notna(row[c]):
            st.session_state[c] = fmt_val(c, row[c])
    for c in CATEGORICAL_FEATURES:
        if pd.notna(row[c]):
            st.session_state[c] = str(row[c])
    for c in BINARY_FEATURES:
        st.session_state[c] = (str(row[c]) == "Yes")
    # sinkronkan juga BMI jika auto
    if st.session_state.get("bmi_auto", True):
        h = float(row["Height_cm"]) if pd.notna(row["Height_cm"]) else 170.0
        w = float(row["Weight_kg"]) if pd.notna(row["Weight_kg"]) else 70.0
        if h > 0:
            st.session_state["BMI"] = round(w / (h / 100.0) ** 2, 1)


def init_session():
    defaults = get_defaults()
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "bmi_auto" not in st.session_state:
        st.session_state["bmi_auto"] = True


# ============================================================
# HALAMAN 1 — PREDIKSI
# ============================================================
def page_predict():
    model, meta = None, None
    if os.path.exists(MODEL_PATH) and os.path.exists(METADATA_PATH):
        model = load_model()
        meta = load_metadata()
    else:
        st.error("Model belum ditemukan. Jalankan dulu: `python train_model.py` "
                 "untuk menghasilkan outputs/model.joblib.")

    hero("Sistem Prediksi Klinis", "Prediksi Risiko Stroke",
         "Isi data pasien pada form di bawah, lalu klik Prediksi Risiko Stroke. "
         "Model akan mengklasifikasikan risiko menjadi Low / Moderate / High "
         "beserta probabilitasnya, lengkap dengan rekomendasi dan faktor risiko "
         "yang terdeteksi.",
         kicker_icon="brain")

    c1, c2 = st.columns([1, 1.6])
    with c1:
        if st.button("Isi Contoh Pasien Acak", width="stretch"):
            set_random_patient()
            st.rerun()
    with c2:
        st.caption("Isi form dengan 1 pasien acak dari dataset — praktis untuk demo.")

    init_session()
    ds = load_dataset()
    ranges = {c: (ds[c].min(), ds[c].max()) for c in NUMERIC_FEATURES}
    cats = (meta["categories"] if meta else
            {c: sorted(ds[c].dropna().astype(str).unique().tolist())
             for c in CATEGORICAL_FEATURES})

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Demografi", "Vital & Fisik", "Laboratorium",
        "Gaya Hidup", "Riwayat Medis",
    ])

    # ---------- TAB 1: DEMOGRAFI ----------
    with tab1:
        c1, c2 = st.columns(2)
        with c1:
            lo, hi = ranges["Age"]
            st.slider(
                label_of("Age"),
                min_value=int(lo),
                max_value=int(hi),
                step=1,
                key="Age",
            )
            st.radio(
                label_of("Gender"),
                options=["Female", "Male", "Other"],
                horizontal=True,
                format_func=lambda v: format_option("Gender", v),
                key="Gender",
            )
            st.selectbox(
                label_of("Work_Type"),
                options=cats["Work_Type"],
                format_func=lambda v: format_option("Work_Type", v),
                key="Work_Type",
            )
        with c2:
            st.selectbox(
                label_of("Country"),
                options=cats["Country"],
                format_func=lambda v: format_option("Country", v),
                key="Country",
            )
            st.radio(
                label_of("Residence_Type"),
                options=["Urban", "Rural"],
                horizontal=True,
                format_func=lambda v: format_option("Residence_Type", v),
                key="Residence_Type",
            )

    # ---------- TAB 2: VITAL & FISIK ----------
    with tab2:
        st.checkbox("Hitung BMI otomatis dari tinggi & berat badan",
                    key="bmi_auto")
        c1, c2 = st.columns(2)
        with c1:
            for col in ["Height_cm", "Weight_kg", "Blood_Pressure_Systolic"]:
                lo, hi = ranges[col]
                st.number_input(label_of(col), min_value=float(lo),
                                max_value=float(hi), key=col,
                                step=1.0 if col in INT_FEATURES else 0.1)
        with c2:
            for col in ["Blood_Pressure_Diastolic", "Heart_Rate"]:
                lo, hi = ranges[col]
                st.number_input(label_of(col), min_value=float(lo),
                                max_value=float(hi), key=col,
                                step=1.0 if col in INT_FEATURES else 0.1)
            if st.session_state.get("bmi_auto", True):
                h = float(st.session_state.get("Height_cm", 170) or 170)
                w = float(st.session_state.get("Weight_kg", 70) or 70)
                bmi = w / (h / 100.0) ** 2 if h > 0 else 0.0
                st.metric(label_of("BMI"), f"{bmi:.1f}")
            else:
                lo, hi = ranges["BMI"]
                st.number_input(label_of("BMI"), min_value=float(lo),
                                max_value=float(hi), key="BMI", step=0.1)

    # ---------- TAB 3: LAB ----------
    with tab3:
        c1, c2 = st.columns(2)
        lab_cols = ["Blood_Glucose", "HbA1c", "Total_Cholesterol",
                    "HDL", "LDL", "Triglycerides"]
        for i, col in enumerate(lab_cols):
            lo, hi = ranges[col]
            target = c1 if i % 2 == 0 else c2
            with target:
                st.number_input(label_of(col), min_value=float(lo),
                                max_value=float(hi), key=col,
                                step=1.0 if col in INT_FEATURES else 0.1)

    # ---------- TAB 4: GAYA HIDUP ----------
    with tab4:
        c1, c2 = st.columns(2)
        with c1:
            st.select_slider(
                label_of("Smoking_Status"),
                options=["Never", "Former", "Current"],
                format_func=lambda v: format_option("Smoking_Status", v),
                key="Smoking_Status",
            )
            st.select_slider(
                label_of("Alcohol_Consumption"),
                options=["Never", "Occasionally", "Frequently"],
                format_func=lambda v: format_option("Alcohol_Consumption", v),
                key="Alcohol_Consumption",
            )
            st.select_slider(
                label_of("Diet_Quality"),
                options=["Poor", "Average", "Healthy"],
                format_func=lambda v: format_option("Diet_Quality", v),
                key="Diet_Quality",
            )
            st.select_slider(
                label_of("Medication_Adherence"),
                options=["Poor", "Average", "Excellent"],
                format_func=lambda v: format_option("Medication_Adherence", v),
                key="Medication_Adherence",
            )
            lo, hi = ranges["Sleep_Hours"]
            st.slider(
                label_of("Sleep_Hours"),
                min_value=float(lo),
                max_value=float(hi),
                step=0.5,
                key="Sleep_Hours",
            )
        with c2:
            st.select_slider(
                label_of("Physical_Activity_Level"),
                options=["Low", "Moderate", "High"],
                format_func=lambda v: format_option("Physical_Activity_Level", v),
                key="Physical_Activity_Level",
            )
            st.select_slider(
                label_of("Stress_Level"),
                options=["Low", "Moderate", "High"],
                format_func=lambda v: format_option("Stress_Level", v),
                key="Stress_Level",
            )
            st.select_slider(
                label_of("Air_Pollution_Exposure"),
                options=["Low", "Medium", "High"],
                format_func=lambda v: format_option("Air_Pollution_Exposure", v),
                key="Air_Pollution_Exposure",
            )
            lo, hi = ranges["Exercise_Hours_Per_Week"]
            st.slider(
                label_of("Exercise_Hours_Per_Week"),
                min_value=float(lo),
                max_value=float(hi),
                step=0.5,
                key="Exercise_Hours_Per_Week",
            )
            lo, hi = ranges["Daily_Walking_Minutes"]
            st.slider(
                label_of("Daily_Walking_Minutes"),
                min_value=int(lo),
                max_value=int(hi),
                step=5,
                key="Daily_Walking_Minutes",
            )

    # ---------- TAB 5: RIWAYAT MEDIS ----------
    with tab5:
        st.markdown("Centang bila pasien **memiliki** kondisi berikut:")
        c1, c2 = st.columns(2)
        for i, col in enumerate(BINARY_FEATURES):
            target = c1 if i % 2 == 0 else c2
            with target:
                st.checkbox(label_of(col), key=col)

    # ============================================================
    # PREDIKSI
    # ============================================================
    st.markdown("<div style='height: 8px;'></div>", unsafe_allow_html=True)
    if st.button("Prediksi Risiko Stroke", type="primary",
                 width="stretch"):
        if model is None:
            st.stop()

        payload = {}
        for c in NUMERIC_FEATURES:
            payload[c] = st.session_state[c]
        for c in CATEGORICAL_FEATURES:
            payload[c] = st.session_state[c]
        for c in BINARY_FEATURES:
            payload[c] = "Yes" if st.session_state[c] else "No"
        if st.session_state.get("bmi_auto", True):
            h = float(payload["Height_cm"])
            w = float(payload["Weight_kg"])
            payload["BMI"] = round(w / (h / 100.0) ** 2, 2) if h > 0 else 0.0

        X_input = pd.DataFrame([payload])
        if meta:
            X_input = X_input[meta["all_feature_columns"]]

        proba = model.predict_proba(X_input)[0]
        labels = list(meta["label_order"])
        pred_idx = int(np.argmax(proba))
        pred_label = labels[pred_idx]
        confidence = float(proba[pred_idx])

        result_banner(pred_label, meta["best_algorithm"], confidence)
        prob_bars(proba, labels)
        patient_summary(payload)
        reco_box(pred_label)
        risk_pills(deteksi_faktor_risiko(payload))

        with st.expander("Data yang dikirim ke model (35 fitur)"):
            st.dataframe(X_input.T.astype(str).rename(columns={0: "Nilai"}),
                         width="stretch")


def deteksi_faktor_risiko(p):
    out = []
    if p.get("Previous_TIA") == "Yes":
        out.append("Pernah TIA / stroke mini")
    if p.get("Atrial_Fibrillation") == "Yes":
        out.append("Atrial fibrillation")
    if p.get("Hypertension") == "Yes":
        out.append("Hipertensi")
    if p.get("Diabetes") == "Yes":
        out.append("Diabetes")
    if p.get("Heart_Disease") == "Yes":
        out.append("Penyakit jantung")
    if p.get("Chronic_Kidney_Disease") == "Yes":
        out.append("Penyakit ginjal kronis")
    if p.get("Family_History_Stroke") == "Yes":
        out.append("Riwayat keluarga stroke")
    if "current" in str(p.get("Smoking_Status", "")).lower():
        out.append("Perokok aktif")
    if any(k in str(p.get("Alcohol_Consumption", "")).lower() for k in ("heavy", "frequently")):
        out.append("Konsumsi alkohol rutin/sering")
    if str(p.get("Stress_Level", "")).lower() in ("high", "severe"):
        out.append("Tingkat stres tinggi")
    if str(p.get("Diet_Quality", "")).lower() == "poor":
        out.append("Kualitas diet buruk")
    if str(p.get("Physical_Activity_Level", "")).lower() == "low":
        out.append("Aktivitas fisik rendah (sedentari)")
    if str(p.get("Air_Pollution_Exposure", "")).lower() == "high":
        out.append("Paparan polusi udara tinggi")
    if float(p.get("Blood_Pressure_Systolic", 0) or 0) >= 140:
        out.append(f"Tekanan darah tinggi ({int(p['Blood_Pressure_Systolic'])} mmHg)")
    if float(p.get("Blood_Glucose", 0) or 0) >= 140:
        out.append(f"Gula darah tinggi ({int(p['Blood_Glucose'])} mg/dL)")
    if float(p.get("HbA1c", 0) or 0) >= 6.5:
        out.append(f"HbA1c tinggi ({p['HbA1c']}%)")
    if float(p.get("Total_Cholesterol", 0) or 0) >= 240:
        out.append(f"Kolesterol total tinggi ({int(p['Total_Cholesterol'])} mg/dL)")
    if float(p.get("BMI", 0) or 0) >= 30:
        out.append(f"Obesitas (BMI {p['BMI']})")
    if int(p.get("Age", 0) or 0) >= 65:
        out.append(f"Usia lanjut ({int(p['Age'])} tahun)")
    return out


# ============================================================
# HALAMAN 2 — EDA DASHBOARD
# ============================================================
def page_eda():
    hero("Eksplorasi Data · stroke_risk_prediction_dataset.csv",
         "Dashboard Eksplorasi Data",
         "Ringkasan hasil eda.py terhadap dataset 50.000 baris × 40 kolom — "
         "kualitas data, distribusi kelas, korelasi fitur, dan temuan penting.",
         kicker_icon="bar-chart")

    section("Kualitas Data",
            "Jawaban untuk pertanyaan kualitas data (missing, duplikat, inkonsistensi, outlier)",
            ico="database")
    metric_strip([
        ("Total Data", "50.000", "baris × 40 kolom", ""),
        ("Missing Values", "0,68%", "13 dari 40 kolom", "amber"),
        ("Data Duplikat", "0%", "0 baris duplikat", "green"),
        ("Inkonsistensi Kategori", "0%", "kategori konsisten", "green"),
        ("Outlier (IQR)", "≈0,05%", "hanya kolom BMI", "green"),
    ])

    section("Distribusi Kelas Target — Imbalanced",
            "Mayoritas vs minoritas ≈ 10 : 1 → SMOTE diperlukan",
            ico="layers")
    metric_strip([
        ("Moderate", "68,75%", "34.375 baris (mayoritas)", "amber"),
        ("High", "24,22%", "12.112 baris", "red"),
        ("Low", "7,03%", "3.513 baris (minoritas)", "green"),
        ("Rasio Imbalance", "≈ 10 : 1", "Moderate : Low", "blue"),
    ])

    section("Grafik Eksplorasi",
            "Hasil visualisasi eda.py — bisa dipakai langsung untuk presentasi",
            ico="grid")
    charts = [
        ("target_distribution.png", "Distribusi kelas target Stroke_Risk"),
        ("missing_values.png", "Missing values per kolom (13 kolom terdampak)"),
        ("correlation_heatmap.png", "Heatmap korelasi fitur numerik"),
        ("top_features.png", "Korelasi fitur numerik terkuat terhadap risiko"),
        ("age_by_risk.png", "Distribusi usia per kelas risiko"),
        ("bp_by_risk.png", "Tekanan darah sistolik per kelas risiko"),
        ("categorical_risk.png", "Rata-rata risiko per kategori (fitur kategorikal top)"),
        ("feature_distributions.png", "Distribusi seluruh fitur numerik (grid 4×4)"),
    ]
    for i in range(0, len(charts), 2):
        cols = st.columns(2)
        for j, (fn, cap) in enumerate(charts[i:i + 2]):
            with cols[j]:
                chart_frame(os.path.join(CHARTS_DIR, fn), cap)

    if os.path.exists(EDA_REPORT_PATH):
        with st.expander("Laporan EDA lengkap (eda_report.txt)"):
            with open(EDA_REPORT_PATH, "r", encoding="utf-8") as f:
                st.code(f.read(), language="text")


# ============================================================
# HALAMAN 3 — INFO MODEL
# ============================================================
def page_model_info():
    hero("Machine Learning Pipeline · 6 Algoritma",
         "Informasi Model",
         "Perbandingan 6 algoritma, pengaruh SMOTE, dan cara kerja pipeline — "
         "jawaban lengkap untuk pertanyaan presentasi seputar training.",
         kicker_icon="cpu")

    if not os.path.exists(METRICS_PATH):
        st.error("Artefak model belum ditemukan. Jalankan dulu: "
                 "`python train_model.py`")
        return
    metrics = load_metrics()
    meta = load_metadata() if os.path.exists(METADATA_PATH) else {}

    best = metrics["best_algorithm"]
    res = metrics["results_per_algorithm"]
    b = res[best]

    section("Ringkasan Model Terbaik",
            "Dipilih berdasarkan Macro F1 tertinggi (metrik adil untuk data imbalanced)",
            ico="trophy")
    metric_strip([
        ("Algoritma Terbaik", best.split()[0], best, "blue"),
        ("Macro F1 (test)", f"{b['f1_macro']:.4f}", "kriteria pemilihan", "green"),
        ("Accuracy (test)", f"{b['accuracy']:.4f}", "10.000 data test", ""),
        ("Recall High", f"{b['recall_per_class']['High']:.3f}", "deteksi risiko tinggi", "red"),
        ("Recall Low", f"{b['recall_per_class']['Low']:.3f}", "kelas minoritas", "green"),
    ])

    section("Perbandingan 6 Algoritma",
            "Semua dilatih dengan SMOTE — diurutkan berdasarkan Macro F1",
            ico="clipboard")
    rows = []
    for name, m in res.items():
        rows.append({
            "Algoritma": ("★ " if name == best else "  ") + name,
            "Accuracy": round(m["accuracy"], 4),
            "Balanced Acc": round(m["balanced_accuracy"], 4),
            "Macro P": round(m["precision_macro"], 4),
            "Macro R": round(m["recall_macro"], 4),
            "Macro F1": round(m["f1_macro"], 4),
            "Recall High": round(m["recall_per_class"].get("High", 0), 4),
            "Recall Low": round(m["recall_per_class"].get("Low", 0), 4),
        })
    df_cmp = pd.DataFrame(rows).sort_values("Macro F1", ascending=False)
    st.dataframe(df_cmp.set_index("Algoritma"), width="stretch")
    st.caption("★ = model terbaik (Macro F1 tertinggi). Macro F1 dipakai karena "
               "data imbalanced — accuracy saja bisa menyesatkan.")

    cc1, cc2 = st.columns(2)
    with cc1:
        section("Perbandingan Algoritma", ico="bar-chart")
        chart_frame(os.path.join("outputs", "model_comparison.png"),
                    "Macro F1 & Accuracy tiap algoritma")
    with cc2:
        section("Confusion Matrix Model Terbaik", ico="grid")
        chart_frame(os.path.join("outputs", "confusion_matrix_best.png"),
                    f"Confusion matrix {best} pada 10.000 data test")

    section("Eksperimen: Pengaruh SMOTE",
            "Model terbaik dilatih ulang dengan vs tanpa SMOTE",
            ico="activity")
    exp = metrics.get("smote_experiment", {})
    if exp:
        rows = []
        for tag, m in exp.items():
            rows.append({
                "Konfigurasi": "Dengan SMOTE" if tag == "dengan_smote"
                               else "Tanpa SMOTE",
                "Accuracy": round(m["accuracy"], 4),
                "Macro F1": round(m["f1_macro"], 4),
                "Recall High": round(m["recall_per_class"].get("High", 0), 4),
                "Recall Moderate": round(m["recall_per_class"].get("Moderate", 0), 4),
                "Recall Low": round(m["recall_per_class"].get("Low", 0), 4),
            })
        st.dataframe(pd.DataFrame(rows).set_index("Konfigurasi"),
                     width="stretch")
        st.caption(
            "SMOTE membuat sampel sintetis kelas minoritas **hanya pada data "
            "training** — model tidak bias ke kelas mayoritas. Bandingkan recall "
            "kelas minoritas (Low & High) pada dua konfigurasi."
        )

    section("Cara Kerja Pipeline Model",
            "Penjelasan end-to-end: preprocessing → split → SMOTE → training → evaluasi",
            ico="settings")
    with st.expander("Lihat penjelasan lengkap", expanded=True):
        st.markdown(
            """
1. **Data**: 50.000 baris, 35 fitur (16 numerik + 19 kategorikal) setelah
   menghapus 4 kolom *data leakage* (`Patient_ID`, `Stroke_Risk_Score`,
   `AI_Health_Recommendation`, `Doctor_Consultation_Needed`).
   `Stroke_Risk_Score` dibuang karena **deterministik** menentukan kelas
   target — memakainya = "kecurangan" (akurasi palsu ~100%).
2. **Preprocessing otomatis** (ColumnTransformer):
   - Numerik → imputasi **median** + **StandardScaler**
   - Kategorikal → imputasi **moda** + **OneHotEncoder**
3. **Split 80/20 stratified** — proporsi kelas dijaga sama di train & test.
4. **SMOTE** hanya pada data training (di dalam pipeline imblearn).
5. **6 algoritma dilatih & dibandingkan**; terbaik dipilih berdasarkan
   **Macro F1**.
6. Pipeline lengkap disimpan ke `outputs/model.joblib` — dipakai aplikasi ini.
            """
        )
    if meta:
        st.caption(f"Dilatih: {meta.get('trained_at', '-')} • random_state=42 • "
                   f"label order: {meta.get('label_order')}")


# ============================================================
# MAIN
# ============================================================
def main():
    with st.sidebar:
        # Brand — Brain + Cardio Lifeline Emblem
        brand_svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" '
            'viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" '
            'aria-hidden="true" focusable="false" '
            'stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">'
            '<path d="M12 2C9.5 2 7.5 3.5 7 5.5A4 4 0 0 0 3.5 10c0 1.5.7 2.8 1.8 3.6-.3.8-.3 1.7 0 2.5A4 4 0 0 0 8 19.5c.6 1.5 2 2.5 4 2.5s3.4-1 4-2.5a4 4 0 0 0 2.7-3.4c.3-.8.3-1.7 0-2.5 1.1-.8 1.8-2.1 1.8-3.6A4 4 0 0 0 17 5.5C16.5 3.5 14.5 2 12 2z"/>'
            '<path d="M8 12h2.2l1.3-2.8 2 5.6 1.5-2.8H16" stroke-width="2"/>'
            '</svg>'
        )
        st.markdown(
            f"""
            <div class="sb-brand">
                <div class="sb-mark">{brand_svg}</div>
                <div>
                    <div class="sb-name">StrokeSense</div>
                    <div class="sb-tag">AI Clinical Analytics</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        page = st.radio(
            "Navigasi utama",
            ["Prediksi", "EDA Dashboard", "Info Model"],
            key="active_page",
            label_visibility="collapsed",
        )

    if page == "Prediksi":
        page_predict()
    elif page == "EDA Dashboard":
        page_eda()
    elif page == "Info Model":
        page_model_info()

    st.markdown(
        f'<div class="app-footer"><span class="foot-mark">'
        f'{icon("activity", 13)} Sistem Deteksi Dini & Prediksi Risiko Stroke</span></div>',
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
