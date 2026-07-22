"""Melatih model SEKALI, secara offline, dari data/merged_final.csv.

Ini SATU-SATUNYA tempat model dilatih (fit). Aplikasi Streamlit (app.py)
TIDAK PERNAH melatih apa pun -- ia hanya memuat data/model_terlatih.joblib
yang dihasilkan skrip ini lalu memakainya untuk memprediksi data baru dari
API ("Update map"). Karena itu tombol "Retrain model" sudah dihapus dari
app.py; alur latih ulang sekarang HANYA lewat skrip ini.

Jalankan SEKALI di komputer/CI lokal, SEBELUM men-deploy aplikasi:

    python latih_model_awal.py

Yang terjadi:
  1. Memuat data/merged_final.csv (+ data/dataset_tambahan_api.csv kalau
     sudah ada), lalu melatih Logistic Regression (lihat core/model.py).
  2. Mencetak ke console/terminal: ringkasan fitur, split train/test,
     accuracy/precision/recall/F1/AUC/PR-AUC pada data holdout (test) yang
     JUJUR, gap train-test, dan confusion matrix (angka).
  3. Menyimpan GRAFIK confusion matrix dan kurva ROC (holdout/test) sebagai
     PNG di folder training_report/.
  4. Menyimpan model ke data/model_terlatih.joblib (mengganti file lama
     HANYA kalau training berhasil).

SETELAH skrip ini berhasil dijalankan, data/merged_final.csv boleh DIHAPUS
dari paket yang di-deploy -- app.py tidak pernah membacanya lagi saat
berjalan (ia hanya memakai model_terlatih.joblib + data API baru).
"""

import sys

import config as cfg
from core import model as mod_model

DIR_LAPORAN = "training_report"


def _progres(pesan: str, frac: float | None = None) -> None:
    if frac is not None:
        print(f"[{frac * 100:5.1f}%] {pesan}")
    else:
        print(f"         {pesan}")


def main() -> None:
    print("=" * 70)
    print("LATIH MODEL AWAL -- dari data/merged_final.csv (dijalankan sekali)")
    print("=" * 70)

    hasil = mod_model.latih_ulang_model(progress_cb=_progres)

    if not hasil["berhasil"]:
        print(f"\nGAGAL: {hasil['pesan']}")
        raise SystemExit(1)

    print(f"\n{hasil['pesan']}")
    print(
        f"Dataset gabungan: {hasil.get('n_baris_dataset', 0):,} baris "
        f"(baseline + tambahan API, dedup); "
        f"{hasil.get('n_baris_latih', 0):,} baris berlabel dipakai latih."
    )
    # _cetak_laporan_konsol (dipanggil di dalam latih_model_penuh, lewat
    # latih_ulang_model) sudah mencetak: fitur, split train/test, accuracy,
    # precision, recall, F1, AUC, PR-AUC, gap train-test, dan confusion
    # matrix (angka) -- semuanya di atas ini, di console/terminal.

    info = hasil.get("info") or {}
    gambar = mod_model.simpan_plot_evaluasi(info, DIR_LAPORAN)
    if gambar.get("confusion_matrix"):
        print(f"\nConfusion matrix (gambar) disimpan ke: {gambar['confusion_matrix']}")
    if gambar.get("roc_curve"):
        print(f"ROC curve (gambar) disimpan ke      : {gambar['roc_curve']}")
    if not gambar.get("confusion_matrix") and not gambar.get("roc_curve"):
        print(
            "\nCatatan: data terlalu sedikit untuk train/test split holdout "
            f"({info.get('pesan_split', '')}) -- confusion matrix & ROC curve "
            "holdout dilewati. Tambah lebih banyak periode di merged_final.csv "
            "untuk evaluasi yang jujur."
        )

    print(f"\nModel tersimpan ke: {cfg.FILE_MODEL}")
    print(
        "\nSelesai. data/merged_final.csv sekarang boleh dihapus dari paket "
        "yang di-deploy -- app.py tidak membutuhkannya lagi saat berjalan."
    )


if __name__ == "__main__":
    sys.exit(main())
