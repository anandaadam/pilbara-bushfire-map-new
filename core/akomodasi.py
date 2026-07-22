"""Daftar akomodasi pekerja (workforce accommodation) wilayah Pilbara.

Dipakai untuk menampilkan marker lokasi kamp pekerja tambang (workers camp)
dan akomodasi singgah (short stay: hotel/motel/karavan) di peta -- fitur
BARU, terpisah dari core/tempat.py (nama kota & kenampakan alam).

Sumber data asli: file Excel "Pilbara Workforce Accommodation Listing"
(sheet "Master"). Sudah dibersihkan sekali jadi data/akomodasi_pekerja.csv
(lihat dari_excel() di bawah / skrip siapkan_akomodasi.py) supaya aplikasi
TIDAK butuh dependency openpyxl saat runtime -- cukup pandas.read_csv biasa.
"""

import functools
import os

import pandas as pd

import config as cfg

FILE_AKOMODASI = cfg.FILE_AKOMODASI

# Kolom akhir yang disimpan di data/akomodasi_pekerja.csv (lihat dari_excel()).
_KOLOM_AKHIR = [
    "facility", "lga", "type", "operator",
    "beds_2011", "beds_2025", "beds_planned_post_2025",
    "within_50km", "within_50_100km",
    "latitude", "longitude", "notes",
]


def _bersihkan_koordinat(v) -> float | None:
    """Bersihkan nilai lat/lon yang di sumber Excel-nya berantakan --
    beberapa baris punya simbol derajat ('-20.30°'), tab di depan
    ('\\t119.74'), atau non-breaking space ('\\xa0-22.24'). Kalau tidak bisa
    diubah jadi angka, kembalikan None (baris itu nanti dilewati saat
    menggambar marker, karena tidak ada titik koordinat yang valid)."""
    if pd.isna(v):
        return None
    s = str(v).replace("\u00a0", " ").replace("\t", " ").replace("°", "").strip()
    s = s.replace(" ", "")
    try:
        return float(s)
    except ValueError:
        return None


def dari_excel(path_xlsx: str, path_csv_output: str | None = None) -> pd.DataFrame:
    """Konversi file Excel sumber ("Pilbara Workforce Accommodation
    Listing", sheet "Master") jadi CSV bersih siap-pakai.

    Jalankan ini SEKALI (lewat siapkan_akomodasi.py) tiap kali daftar
    akomodasi sumbernya diperbarui. Butuh `pip install openpyxl` (tidak
    dipakai aplikasi utama, hanya untuk konversi ini).
    """
    path_csv_output = path_csv_output or FILE_AKOMODASI
    df = pd.read_excel(path_xlsx, sheet_name="Master")

    # Buang baris ringkasan ("Total") dan baris kosong di akhir sheet.
    df = df[
        df["Facility"].notna()
        & (df["Facility"].astype(str).str.strip().str.lower() != "total")
    ].copy()

    df["latitude"] = df["Latitude"].apply(_bersihkan_koordinat)
    df["longitude"] = df["Longitude"].apply(_bersihkan_koordinat)

    out = pd.DataFrame({
        "facility": df["Facility"].astype(str).str.strip(),
        "lga": df["LGA"].astype(str).str.strip().replace("nan", ""),
        "type": df["Type"].astype(str).str.strip().replace("nan", ""),
        "operator": df["Ownership/Operator"].astype(str).str.strip().replace("nan", ""),
        "beds_2011": df["2011 #Beds"],
        "beds_2025": df["2025 #Beds"],
        "beds_planned_post_2025": df["Planned post 2025"],
        "within_50km": df["Within 50km radius"].astype(str).str.strip().replace("nan", ""),
        "within_50_100km": df["Within 50-100km radius"].astype(str).str.strip().replace("nan", ""),
        "latitude": df["latitude"],
        "longitude": df["longitude"],
        "notes": df["Notes"].astype(str).str.strip().replace("nan", ""),
    })
    # rapikan kapitalisasi "Workers camp" vs "Workers Camp" (tidak konsisten di sumber)
    out["type"] = out["type"].replace({"Workers camp": "Workers Camp"})

    os.makedirs(os.path.dirname(path_csv_output), exist_ok=True)
    out.to_csv(path_csv_output, index=False)
    return out


@functools.lru_cache(maxsize=1)
def muat_akomodasi() -> pd.DataFrame:
    """Memuat daftar akomodasi pekerja dari data/akomodasi_pekerja.csv.

    Hanya baris dengan latitude & longitude valid yang dikembalikan (baris
    tanpa koordinat -- mis. entri "AirBNB" generik tanpa alamat spesifik --
    tidak bisa digambar sebagai marker titik). Di-cache (data statis, tidak
    berubah selama aplikasi berjalan) supaya tidak dibaca ulang dari disk
    tiap kali ada interaksi UI.

    Mengembalikan DataFrame kosong (bukan error) kalau file belum ada,
    supaya peta tetap bisa digambar tanpa layer akomodasi.
    """
    if not os.path.exists(FILE_AKOMODASI):
        return pd.DataFrame(columns=_KOLOM_AKHIR)

    df = pd.read_csv(FILE_AKOMODASI)
    return df.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
