"""Konversi Excel sumber akomodasi pekerja -> data/akomodasi_pekerja.csv.

Jalankan skrip ini SEKALI saat file Excel "Pilbara Workforce Accommodation
Listing" (sheet "Master") diperbarui -- hasilnya (CSV bersih) yang dipakai
aplikasi (core/akomodasi.py), bukan file Excel-nya langsung, supaya
aplikasi tidak perlu dependency openpyxl saat runtime.

Jalankan dari root project (folder yang berisi app.py):
    pip install openpyxl
    python siapkan_akomodasi.py /path/ke/Pilbara_Workforce_Accommodation_Listing.xlsx
"""

import sys

from core import akomodasi


def main() -> None:
    if len(sys.argv) != 2:
        print("Pemakaian: python siapkan_akomodasi.py <path_ke_excel.xlsx>")
        raise SystemExit(1)

    path_xlsx = sys.argv[1]
    df = akomodasi.dari_excel(path_xlsx)
    n_valid = df.dropna(subset=["latitude", "longitude"]).shape[0]
    print(f"Tersimpan: {akomodasi.FILE_AKOMODASI}")
    print(f"Total baris: {len(df)}  |  Baris dengan koordinat valid: {n_valid}")
    if n_valid < len(df):
        print(
            f"Catatan: {len(df) - n_valid} baris tidak punya latitude/longitude "
            "valid (mis. entri generik tanpa alamat spesifik) -- baris itu "
            "tetap tersimpan di CSV tapi tidak akan muncul sebagai marker di peta."
        )


if __name__ == "__main__":
    main()
