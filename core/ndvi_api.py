"""
Pilbara NDVI Pipeline (MOD13Q1, 250m -> resampled to 5km)
==========================================================

Alur:
1. Hit endpoint /dates untuk 1 titik referensi -> ambil 2 tanggal komposit terbaru.
2. Hit endpoint /subset untuk 15 titik grid yang mencakup wilayah Pilbara,
   masing-masing dengan 2 tanggal itu, band 250m_16_days_NDVI,
   kmAboveBelow=100 & kmLeftRight=100 (kotak 200x200 km per titik).
3. Reproject setiap piksel dari sinusoidal MODIS -> lat/lon (WGS84).
4. Downsample grid 250m -> 5km (rata-rata blok ~22x22 piksel, NaN-aware).
5. Gabungkan 15 tile jadi satu dataset, buang duplikasi di area overlap.
6. Simpan sebagai time series (long format + wide format) dan buat peta PNG.

PENTING: Skrip ini butuh koneksi internet ke modis.ornl.gov.
Jalankan di komputer kamu sendiri (bukan di sandbox ini).

Install dependencies:
    pip install requests pandas numpy pyproj matplotlib

Jalankan:
    python pilbara_ndvi_pipeline.py
"""

import time
import json
import numpy as np
import pandas as pd
import requests
from pyproj import Transformer
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------------
# KONFIGURASI
# ----------------------------------------------------------------------------

BASE_URL = "https://modis.ornl.gov/rst/api/v1"
PRODUCT = "MOD13Q1"
BAND = "250m_16_days_NDVI"
SCALE_FACTOR = 0.0001          # skala resmi band NDVI MOD13Q1
FILL_THRESHOLD = -2000         # nilai di bawah ini dianggap no-data/fill
VALID_MAX = 10000

KM_ABOVE_BELOW = 100            # maksimal yang diizinkan API (kotak 200x200 km)
KM_LEFT_RIGHT = 100

TARGET_RESOLUTION_M = 5000       # resolusi akhir yang diinginkan: 5 km
REQUEST_DELAY_SEC = 1.5          # jeda antar hit API biar tidak kena rate limit

REFERENCE_POINT = {"lat": -22.0, "lon": 118.0}   # titik acuan untuk cek tanggal terbaru
N_LATEST_DATES = 1

# 15 titik pusat grid yang mencakup wilayah Pilbara (3 baris x 5 kolom,
# spacing dibuat < 200 km supaya tile saling overlap sedikit, tidak ada gap)
GRID_POINTS = [
    {"tile_id": f"P{i+1:02d}", "lat": lat, "lon": lon}
    for i, (lat, lon) in enumerate(
        (lat, lon)
        for lat in (-20.5, -22.0, -23.5)
        for lon in (115, 117, 119, 121, 123)
    )
]

OUT_LONG_CSV = "pilbara_ndvi_5km_timeseries_long.csv"
OUT_WIDE_CSV = "pilbara_ndvi_5km_timeseries_wide.csv"
OUT_MAP_PREFIX = "pilbara_ndvi_map"

# Proyeksi sinusoidal MODIS (bola dengan radius 6371007.181 m)
SINUSOIDAL_PROJ4 = "+proj=sinu +lon_0=0 +x_0=0 +y_0=0 +R=6371007.181 +units=m +no_defs"
_to_wgs84 = Transformer.from_crs(SINUSOIDAL_PROJ4, "EPSG:4326", always_xy=True)


# ----------------------------------------------------------------------------
# STEP 1: Ambil tanggal komposit terbaru
# ----------------------------------------------------------------------------

def get_all_dates(lat: float, lon: float) -> list[dict]:
    """Hit /dates, kembalikan SEMUA tanggal komposit yang tersedia (urut kalender).

    Endpoint /dates memang mengembalikan seluruh riwayat tanggal komposit
    produk MOD13Q1 untuk titik tersebut; fungsi ini tidak memotongnya sama
    sekali. Dipakai alur "Perbarui peta" supaya periode yang tertinggal jauh
    (lebih dari beberapa periode) tetap terdeteksi.
    """
    url = f"{BASE_URL}/{PRODUCT}/dates"
    resp = requests.get(
        url, params={"latitude": lat, "longitude": lon},
        headers={"Accept": "application/json"}, timeout=60,
    )
    resp.raise_for_status()
    payload = resp.json()

    # Struktur respons bisa berupa {"dates": [...]} atau langsung list [...]
    dates = payload["dates"] if isinstance(payload, dict) and "dates" in payload else payload

    return sorted(dates, key=lambda d: d["calendar_date"])


def get_latest_dates(lat: float, lon: float, n: int = 1) -> list[dict]:
    """Hit /dates, kembalikan n tanggal komposit terbaru (urut kalender)."""
    return get_all_dates(lat, lon)[-n:]


# ----------------------------------------------------------------------------
# STEP 2: Hit /subset untuk satu tile, parse jadi array piksel
# ----------------------------------------------------------------------------

def fetch_subset(lat: float, lon: float, start_date: str, end_date: str) -> dict:
    url = f"{BASE_URL}/{PRODUCT}/subset"
    resp = requests.get(
        url,
        params={
            "latitude": lat,
            "longitude": lon,
            "band": BAND,
            "startDate": start_date,
            "endDate": end_date,
            "kmAboveBelow": KM_ABOVE_BELOW,
            "kmLeftRight": KM_LEFT_RIGHT,
        },
        headers={"Accept": "application/json"},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()


def pixel_centers_sinusoidal(xllcorner: float, yllcorner: float, cellsize: float,
                              nrows: int, ncols: int) -> tuple[np.ndarray, np.ndarray]:
    """
    Hitung koordinat sinusoidal (x,y) untuk tiap piksel.
    Konvensi ESRI ASCII grid: baris ke-0 = paling UTARA (paling atas).
    """
    cols = np.arange(ncols)
    rows = np.arange(nrows)
    x = xllcorner + (cols + 0.5) * cellsize                      # kiri -> kanan
    y = yllcorner + (nrows - rows[:, None] - 0.5) * cellsize      # atas -> bawah
    x_grid, _ = np.meshgrid(x, np.zeros(nrows))
    y_grid = np.repeat(y, ncols, axis=1)
    return x_grid, y_grid


def subset_to_grid(subset_json: dict) -> dict:
    """
    Ubah 1 respons /subset (1 band, bisa multi-tanggal) jadi dict:
    {modis_date: {"ndvi": 2D array, "lon": 2D array, "lat": 2D array}}
    """
    nrows = int(subset_json["nrows"])
    ncols = int(subset_json["ncols"])
    xllcorner = float(subset_json["xllcorner"])
    yllcorner = float(subset_json["yllcorner"])
    cellsize = float(subset_json["cellsize"])

    x_grid, y_grid = pixel_centers_sinusoidal(xllcorner, yllcorner, cellsize, nrows, ncols)
    lon_grid, lat_grid = _to_wgs84.transform(x_grid, y_grid)

    result = {}
    for entry in subset_json["subset"]:
        modis_date = entry["modis_date"]
        data = np.array(entry["data"], dtype=float).reshape(nrows, ncols)
        ndvi = data * SCALE_FACTOR
        ndvi[data < FILL_THRESHOLD] = np.nan
        ndvi[data > VALID_MAX] = np.nan
        result[modis_date] = {"ndvi": ndvi, "lon": lon_grid, "lat": lat_grid, "cellsize": cellsize}
    return result


# ----------------------------------------------------------------------------
# STEP 3: Downsample 250m -> 5km (rata-rata blok, NaN-aware)
# ----------------------------------------------------------------------------

def block_downsample(ndvi: np.ndarray, lon: np.ndarray, lat: np.ndarray,
                      native_cellsize_m: float, target_res_m: float = TARGET_RESOLUTION_M):
    factor = max(1, round(target_res_m / native_cellsize_m))
    nrows, ncols = ndvi.shape

    pad_r = (-nrows) % factor
    pad_c = (-ncols) % factor
    if pad_r or pad_c:
        pad_kwargs = dict(mode="constant", constant_values=np.nan)
        ndvi = np.pad(ndvi, ((0, pad_r), (0, pad_c)), **pad_kwargs)
        lon = np.pad(lon, ((0, pad_r), (0, pad_c)), **pad_kwargs)
        lat = np.pad(lat, ((0, pad_r), (0, pad_c)), **pad_kwargs)

    new_r, new_c = ndvi.shape[0] // factor, ndvi.shape[1] // factor
    ndvi_blocks = ndvi.reshape(new_r, factor, new_c, factor)
    lon_blocks = lon.reshape(new_r, factor, new_c, factor)
    lat_blocks = lat.reshape(new_r, factor, new_c, factor)

    with np.errstate(invalid="ignore"):
        ndvi_ds = np.nanmean(ndvi_blocks, axis=(1, 3))
        lon_ds = np.nanmean(lon_blocks, axis=(1, 3))
        lat_ds = np.nanmean(lat_blocks, axis=(1, 3))
        n_valid = np.sum(~np.isnan(ndvi_blocks), axis=(1, 3))

    return ndvi_ds, lon_ds, lat_ds, n_valid


# ----------------------------------------------------------------------------
# PIPELINE UTAMA
# ----------------------------------------------------------------------------

def run_pipeline():
    print("1) Mengambil tanggal komposit terbaru dari titik referensi...")
    latest_dates = get_latest_dates(REFERENCE_POINT["lat"], REFERENCE_POINT["lon"], N_LATEST_DATES)
    for d in latest_dates:
        print(f"   - {d['modis_date']}  ({d['calendar_date']})")

    start_date = latest_dates[0]["modis_date"]
    end_date = latest_dates[-1]["modis_date"]
    calendar_lookup = {d["modis_date"]: d["calendar_date"] for d in latest_dates}

    all_rows = []

    print(f"\n2) Hit /subset untuk {len(GRID_POINTS)} titik grid Pilbara...")
    for i, tile in enumerate(GRID_POINTS, start=1):
        print(f"   [{i}/{len(GRID_POINTS)}] tile={tile['tile_id']} "
              f"lat={tile['lat']} lon={tile['lon']}")
        try:
            subset_json = fetch_subset(tile["lat"], tile["lon"], start_date, end_date)
        except requests.RequestException as e:
            print(f"      GAGAL: {e} -- skip tile ini")
            time.sleep(REQUEST_DELAY_SEC)
            continue

        grid_by_date = subset_to_grid(subset_json)

        for modis_date, g in grid_by_date.items():
            ndvi_ds, lon_ds, lat_ds, n_valid = block_downsample(
                g["ndvi"], g["lon"], g["lat"], g["cellsize"]
            )
            mask = n_valid > 0
            rows, cols = np.where(mask)
            for r, c in zip(rows, cols):
                all_rows.append({
                    "tile_id": tile["tile_id"],
                    "modis_date": modis_date,
                    "calendar_date": calendar_lookup.get(modis_date, None),
                    "latitude": round(float(lat_ds[r, c]), 4),
                    "longitude": round(float(lon_ds[r, c]), 4),
                    "ndvi": round(float(ndvi_ds[r, c]), 4),
                    "n_valid_native_px": int(n_valid[r, c]),
                })

        time.sleep(REQUEST_DELAY_SEC)

    if not all_rows:
        raise RuntimeError("No data could be fetched from any tile.")

    df = pd.DataFrame(all_rows)

    print("\n3) Menggabungkan tile & membuang duplikasi area overlap...")
    # Bulatkan koordinat ke ~0.05 derajat (~5km) untuk mengelompokkan piksel
    # yang sama dari tile-tile yang overlap, lalu rata-ratakan.
    df["lat_key"] = (df["latitude"] / 0.05).round() * 0.05
    df["lon_key"] = (df["longitude"] / 0.05).round() * 0.05

    df_merged = (
        df.groupby(["lat_key", "lon_key", "modis_date", "calendar_date"], as_index=False)
        .agg(latitude=("latitude", "mean"),
             longitude=("longitude", "mean"),
             ndvi=("ndvi", "mean"),
             n_tiles=("tile_id", "nunique"))
        .drop(columns=["lat_key", "lon_key"])
    )

    df_merged.to_csv(OUT_LONG_CSV, index=False)
    print(f"   Disimpan: {OUT_LONG_CSV}  ({len(df_merged)} baris)")

    print("\n4) Membuat time series wide-format...")
    df_wide = df_merged.pivot_table(
        index=["latitude", "longitude"],
        columns="calendar_date",
        values="ndvi",
    ).reset_index()

    date_cols = [c for c in df_wide.columns if c not in ("latitude", "longitude")]
    date_cols_sorted = sorted(date_cols)
    if len(date_cols_sorted) >= 2:
        first_col, last_col = date_cols_sorted[0], date_cols_sorted[-1]
        df_wide["ndvi_delta"] = df_wide[last_col] - df_wide[first_col]

    df_wide.to_csv(OUT_WIDE_CSV, index=False)
    print(f"   Disimpan: {OUT_WIDE_CSV}  ({len(df_wide)} baris)")

    print("\n5) Membuat peta NDVI (PNG)...")
    make_maps(df_merged, date_cols_sorted if len(date_cols_sorted) >= 2 else None)

    print("\nSelesai.")
    return df_merged, df_wide


def make_maps(df_long: pd.DataFrame, delta_cols=None):
    dates = sorted(df_long["calendar_date"].unique())
    for d in dates:
        sub = df_long[df_long["calendar_date"] == d]
        plt.figure(figsize=(9, 7))
        sc = plt.scatter(sub["longitude"], sub["latitude"], c=sub["ndvi"],
                          cmap="RdYlGn", vmin=0, vmax=0.8, s=6)
        plt.colorbar(sc, label="NDVI")
        plt.title(f"NDVI Pilbara - {d} (resolusi ~5km)")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.gca().set_aspect("equal")
        fname = f"{OUT_MAP_PREFIX}_{d}.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"   Disimpan: {fname}")

    if delta_cols:
        df_wide = df_long.pivot_table(index=["latitude", "longitude"],
                                       columns="calendar_date", values="ndvi").reset_index()
        first_col, last_col = delta_cols[0], delta_cols[-1]
        df_wide["ndvi_delta"] = df_wide[last_col] - df_wide[first_col]

        plt.figure(figsize=(9, 7))
        sc = plt.scatter(df_wide["longitude"], df_wide["latitude"], c=df_wide["ndvi_delta"],
                          cmap="BrBG", vmin=-0.2, vmax=0.2, s=6)
        plt.colorbar(sc, label=f"Delta NDVI ({first_col} -> {last_col})")
        plt.title("Perubahan NDVI Pilbara antar 2 komposit terbaru")
        plt.xlabel("Longitude")
        plt.ylabel("Latitude")
        plt.gca().set_aspect("equal")
        fname = f"{OUT_MAP_PREFIX}_delta.png"
        plt.savefig(fname, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"   Disimpan: {fname}")


if __name__ == "__main__":
    run_pipeline()