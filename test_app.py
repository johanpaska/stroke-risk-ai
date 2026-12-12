# -*- coding: utf-8 -*-
"""Test fungsional app.py dengan streamlit.testing.AppTest."""
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from streamlit.testing.v1 import AppTest


NAV_OPTIONS = ["Prediksi", "EDA Dashboard", "Info Model"]
REMOVED_SIDEBAR_CONTENT = [
    "Model siap",
    "Model Aktif",
    "Dataset",
    "v1.0 · Stroke Risk Prediction",
    "sb-meta",
    "sb-status",
    "sb-foot",
]


def assert_no_exception(at, context):
    assert not at.exception, f"Exception {context}: {at.exception}"


def sidebar_markup(at):
    return "\n".join(str(markdown.value) for markdown in at.sidebar.markdown)


at = AppTest.from_file("app.py", default_timeout=180)
at.run()
assert_no_exception(at, "saat load")

assert len(at.sidebar.radio) == 1, "Sidebar harus memiliki tepat satu navigasi radio"
nav = at.sidebar.radio[0]
assert list(nav.options) == NAV_OPTIONS, "Urutan menu navigasi berubah"
assert nav.value == "Prediksi", "Halaman awal harus Prediksi"

markup = sidebar_markup(at)
assert "StrokeSense" in markup, "Brand sidebar tidak dirender"
for removed_text in REMOVED_SIDEBAR_CONTENT:
    assert removed_text not in markup, f"Konten lama masih ada di sidebar: {removed_text}"

print("1. Sidebar hanya berisi brand dan tiga menu: OK")

# Isi contoh pasien lalu jalankan prediksi.
at.button[0].click()
at.run()
assert_no_exception(at, "setelah isi contoh pasien")

pred_btn = [button for button in at.button if "Prediksi Risiko" in button.label]
assert pred_btn, "Tombol Prediksi Risiko tidak ditemukan"
pred_btn[0].click()
at.run()
assert_no_exception(at, "setelah prediksi")

result = [markdown.value for markdown in at.markdown if "report-hero" in str(markdown.value)]
probabilities = [markdown.value for markdown in at.markdown if "prob-section" in str(markdown.value)]
assert result, "Kartu hasil prediksi tidak dirender"
assert probabilities, "Distribusi probabilitas tidak dirender"
print("2. Alur prediksi dan hasil: OK")

# Verifikasi setiap tujuan navbar merender tanpa exception.
for page in NAV_OPTIONS:
    at.sidebar.radio[0].set_value(page)
    at.run()
    assert_no_exception(at, f"pada halaman {page}")
    assert at.sidebar.radio[0].value == page, f"Navigasi gagal membuka {page}"
print("3. Navigasi Prediksi, EDA Dashboard, dan Info Model: OK")

# Verifikasi konten utama halaman EDA tetap tersedia.
at.sidebar.radio[0].set_value("EDA Dashboard")
at.run()
assert_no_exception(at, "pada halaman EDA")
charts = [
    markdown.value
    for markdown in at.markdown
    if "chart-frame" in str(markdown.value) and "base64" in str(markdown.value)
]
assert charts, "Grafik EDA tidak dirender"
print("4. EDA Dashboard: OK")

at.sidebar.radio[0].set_value("Info Model")
at.run()
assert_no_exception(at, "pada halaman Info Model")
print("5. Info Model: OK")
print("Semua test berhasil.")
