"""Nama wilayah Pilbara: kota/permukiman dan kenampakan alam.

Dipakai untuk (1) menampilkan label nama wilayah di atas peta — label
basemap Carto tertutup lapisan choropleth, jadi sistem menggambar label
sendiri — dan (2) memberi "wilayah acuan" pada tiap kawasan prioritas
(mis. "±90 km timur laut Tom Price") supaya kawasan K1, K2, ... mudah
dikomunikasikan.

Daftar tempat disimpan di data/tempat_pilbara.csv (nama, lat, lon,
jenis). Sunting/tambahkan baris sesuai kebutuhan — misalnya nama
stasiun/shire atau lokasi penting lain — sistem otomatis memakainya.
"""

import math
import os

import pandas as pd

import config as cfg

FILE_TEMPAT = os.path.join(cfg.DIR_DATA, "tempat_pilbara.csv")

# jenis: "kota" (permukiman) atau "alam" (pegunungan, taman nasional, dll.)
_BAWAAN = [
    ("Port Hedland", -20.3107, 118.5878, "kota"),
    ("Karratha", -20.7364, 116.8464, "kota"),
    ("Roebourne", -20.7719, 117.1464, "kota"),
    ("Onslow", -21.6386, 115.1128, "kota"),
    ("Pannawonica", -21.6353, 116.3186, "kota"),
    ("Tom Price", -22.6939, 117.7930, "kota"),
    ("Paraburdoo", -23.2042, 117.6672, "kota"),
    ("Newman", -23.3566, 119.7317, "kota"),
    ("Marble Bar", -21.1705, 119.7443, "kota"),
    ("Nullagine", -21.8878, 120.1119, "kota"),
    ("Jigalong", -23.3644, 120.7794, "kota"),
    ("TN Karijini", -22.4800, 118.2700, "alam"),
    ("Peg. Hamersley", -22.2500, 117.3500, "alam"),
    ("TN Millstream-Chichester", -21.5800, 117.0600, "alam"),
]

_ARAH = [
    "N", "NE", "E", "SE",
    "S", "SW", "W", "NW",
]


def muat_tempat() -> pd.DataFrame:
    """Memuat daftar tempat; kalau file belum ada, dibuat dari daftar bawaan.

    Hanya tempat di dalam bounding box wilayah kajian yang dikembalikan.
    """
    if os.path.exists(FILE_TEMPAT):
        df = pd.read_csv(FILE_TEMPAT)
    else:
        df = pd.DataFrame(_BAWAAN, columns=["nama", "lat", "lon", "jenis"])
        os.makedirs(cfg.DIR_DATA, exist_ok=True)
        df.to_csv(FILE_TEMPAT, index=False)

    dalam = (
        (df["lon"] >= cfg.WEST) & (df["lon"] <= cfg.EAST)
        & (df["lat"] >= cfg.SOUTH) & (df["lat"] <= cfg.NORTH)
    )
    return df[dalam].reset_index(drop=True)


def jarak_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Jarak haversine (km) antara dua titik koordinat."""
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def arah_mata_angin(lat_dari: float, lon_dari: float, lat_ke: float, lon_ke: float) -> str:
    """Arah 8 mata angin dari titik `dari` menuju titik `ke`."""
    p1, p2 = math.radians(lat_dari), math.radians(lat_ke)
    dl = math.radians(lon_ke - lon_dari)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    sudut = (math.degrees(math.atan2(x, y)) + 360) % 360
    return _ARAH[int((sudut + 22.5) // 45) % 8]


def deskripsi_relatif(lat: float, lon: float, tempat_df: pd.DataFrame | None) -> str:
    """Deskripsi posisi relatif terhadap kota terdekat.

    Contoh: "sekitar Tom Price" (bila < 15 km) atau "±90 km timur laut
    Tom Price". Mengembalikan "-" bila daftar tempat kosong.
    """
    if tempat_df is None or tempat_df.empty:
        return "-"
    kota = tempat_df[tempat_df["jenis"] == "kota"]
    if kota.empty:
        kota = tempat_df

    terdekat, jarak_min = None, float("inf")
    for r in kota.itertuples():
        d = jarak_km(lat, lon, r.lat, r.lon)
        if d < jarak_min:
            terdekat, jarak_min = r, d

    if jarak_min < 15:
        return f"near {terdekat.nama}"
    arah = arah_mata_angin(terdekat.lat, terdekat.lon, lat, lon)
    return f"±{jarak_min:.0f} km {arah} of {terdekat.nama}"
