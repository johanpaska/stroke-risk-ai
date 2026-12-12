# -*- coding: utf-8 -*-
"""
run_app.py — Jalankan aplikasi Streamlit + buka tunnel ngrok (URL publik)

Cara pakai:
  1. Daftar gratis di https://dashboard.ngrok.com/signup
  2. Ambil authtoken dari https://dashboard.ngrok.com/get-started/your-authtoken
  3. Set token salah satu cara berikut:
     - Environment variable : set NGROK_TOKEN=isi_token_anda
     - Edit konstanta di bawah: NGROK_TOKEN = "isi_token_anda"
  4. Jalankan: python run_app.py

Tanpa token: aplikasi tetap jalan lokal di http://localhost:8501
"""

import os
import subprocess
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ================== KONFIGURASI ==================
NGROK_TOKEN = "36Wj1ZIVQ7a9mlaYEUjpQjXoTL0_NDzCLntmNQ1PTnajitvd"
PORT = 8501
APP_FILE = "app.py"
# ==================================================


def print_banner(lines):
    w = max(len(l) for l in lines) + 8
    print("+" + "-" * w + "+")
    for l in lines:
        print("|" + l.center(w) + "|")
    print("+" + "-" * w + "+")


def main():
    token = os.environ.get("NGROK_TOKEN", "").strip() or NGROK_TOKEN.strip()
    print_banner([
        "PREDIKSI RISIKO STROKE — STREAMLIT + NGROK",
        f"Port lokal : {PORT}",
        f"Ngrok token: {'tersedia (env/konstanta)' if token else 'BELUM DISET — mode lokal'}",
    ])

    # --- Cek model sudah ada ---
    if not os.path.exists("outputs/model.joblib"):
        print("\n[!] Model belum ada. Jalankan dulu: python train_model.py")
        sys.exit(1)

    # --- Cek port tidak dipakai aplikasi lain (streamlit lama) ---
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(0.5)
    port_in_use = sock.connect_ex(("127.0.0.1", PORT)) == 0
    sock.close()
    if port_in_use:
        print(f"\n[!] Port {PORT} sudah dipakai — mungkin Streamlit sudah jalan.")
        print("    Matikan dulu (Ctrl+C di terminal lain), atau lanjut tunnel ke port ini.")
        try:
            input("    Tekan Enter untuk lanjut, atau Ctrl+C untuk batal... ")
        except EOFError:
            pass

    # --- Buka tunnel ngrok (jika token tersedia) ---
    public_url = None
    if token:
        try:
            from pyngrok import ngrok
            ngrok.set_auth_token(token)
            # Matikan tunnel lama agar tidak menumpuk
            for t in ngrok.get_tunnels():
                ngrok.disconnect(t.public_url)
            tunnel = ngrok.connect(PORT, "http")
            public_url = tunnel.public_url
            print(f"\n[OK] Tunnel ngrok aktif!")
            print(f"     URL publik : {public_url}")
            print(f"     Buka dari  : HP / laptop siapa pun, tanpa VPN")
        except Exception as e:
            print(f"\n[!] Gagal membuka tunnel ngrok: {e}")
            print("    Aplikasi tetap jalan lokal. Cek token / koneksi internet.")
    else:
        print("\n[i] Token ngrok belum diset — aplikasi hanya jalan lokal.")
        print("    Untuk URL publik: set NGROK_TOKEN lalu jalankan ulang.")
        print("    Alternatif manual: ngrok http " + str(PORT))

    # --- Jalankan Streamlit (blokir di sini) ---
    print(f"\n[..] Menjalankan Streamlit di port {PORT} ...")
    cmd = [
        sys.executable, "-m", "streamlit", "run", APP_FILE,
        "--server.port", str(PORT),
        "--server.headless", "true",
    ]
    try:
        proc = subprocess.Popen(cmd)
        # Tunggu sebentar lalu tampilkan info akses
        time.sleep(5)
        print()
        print("=" * 60)
        print(f"  Aplikasi berjalan!")
        print(f"  Lokal   : http://localhost:{PORT}")
        if public_url:
            print(f"  Publik  : {public_url}  <-- buka ini di HP / laptop lain")
        print(f"  Hentikan: Ctrl+C")
        print("=" * 60)
        proc.wait()
    except KeyboardInterrupt:
        print("\n[..] Menghentikan aplikasi...")
        try:
            proc.terminate()
        except Exception:
            pass
        # Tutup tunnel
        if token:
            try:
                from pyngrok import ngrok
                ngrok.kill()
            except Exception:
                pass
        print("[OK] Selesai.")


if __name__ == "__main__":
    main()
