"""Pengambilan data iklim ERA5 (suhu, curah hujan, angin) dari CDS API.

Dipakai Alur B (pembaruan dataset lewat API) untuk mengambil iklim satu
periode komposit 16-harian, lalu diagregasi:
  - suhu & kecepatan angin -> rata-rata seluruh jam x hari dalam periode
  - curah hujan            -> total (jumlah) seluruh jam x hari

CATATAN PENTING (pelajaran dari proyek ini):
  1. Ambil SEMUA 24 jam per hari. Satu snapshot (mis. jam 18:00 saja)
     tidak representatif untuk rata-rata harian.
  2. ERA5 tp (total_precipitation) = akumulasi 1 jam; total periode =
     JUMLAH nilai per-jam (bukan ambil satu jam).
  3. CDS punya "cost limit" per request (~ variabel x jam x hari). Request
     16 hari x 24 jam x 4 variabel sekaligus BISA ditolak (403 cost limits
     exceeded). Karena itu request dipecah per <= 5 hari (dalam bulan
     kalender yang sama) -> ~480 fields/request, aman.
  4. JANGAN minta CDS meng-interpolasi ke grid halus (mahal). Ambil di
     resolusi native (~0.25 deg), lalu interpolasi ke titik target secara
     LOKAL (dilakukan di core/live_update.py, bukan di sini).

Butuh ~/.cdsapirc berisi API key CDS. Lihat:
https://cds.climate.copernicus.eu/how-to-api

Install: pip install cdsapi xarray netCDF4 numpy
"""

import glob
import os
import zipfile
from calendar import monthrange
from datetime import date, timedelta

import numpy as np
import xarray as xr

import config as cfg

VARIABEL = [
    "2m_temperature",
    "total_precipitation",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]
JAM = [f"{h:02d}:00" for h in range(24)]   # semua 24 jam
HARI_PER_CHUNK = 5                          # <=5 hari/request -> aman dari cost limit
# area format CDS: [Utara, Barat, Selatan, Timur]
AREA = [cfg.NORTH, cfg.WEST, cfg.SOUTH, cfg.EAST]
DIR_TMP = os.path.join(cfg.DIR_DATA, "_era5_tmp")


def _chunk_hari_dalam_bulan(mulai: date, akhir: date):
    """Pecah rentang [mulai, akhir] jadi potongan <=HARI_PER_CHUNK hari yang
    TIDAK pernah lintas bulan (CDS menyilangkan month x day sebagai kombinasi,
    jadi satu request harus dalam satu bulan kalender)."""
    potongan = []
    kursor = mulai
    while kursor <= akhir:
        # batas akhir bulan ini
        hari_terakhir_bulan = date(kursor.year, kursor.month, monthrange(kursor.year, kursor.month)[1])
        batas = min(akhir, hari_terakhir_bulan)
        while kursor <= batas:
            end = min(kursor + timedelta(days=HARI_PER_CHUNK - 1), batas)
            potongan.append((kursor, end))
            kursor = end + timedelta(days=1)
    return potongan


def _download_chunk(client, mulai: date, akhir: date) -> str:
    os.makedirs(DIR_TMP, exist_ok=True)
    nama = os.path.join(DIR_TMP, f"era5_{mulai:%Y%m%d}_{akhir:%Y%m%d}.nc")
    if os.path.exists(nama):
        return nama

    hari = [f"{d:02d}" for d in range(mulai.day, akhir.day + 1)]
    tmp = nama + ".part"
    client.retrieve(
        "reanalysis-era5-single-levels",
        {
            "product_type": "reanalysis",
            "variable": VARIABEL,
            "year": str(mulai.year),
            "month": f"{mulai.month:02d}",
            "day": hari,
            "time": JAM,
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": AREA,
            # 'grid' sengaja TIDAK diisi -> native ~0.25 deg (murah)
        },
        tmp,
    )

    actual = tmp
    if zipfile.is_zipfile(tmp):
        ext = nama + "_extract"
        os.makedirs(ext, exist_ok=True)
        with zipfile.ZipFile(tmp) as z:
            z.extractall(ext)
        parts = sorted(glob.glob(os.path.join(ext, "*.nc")))
        if len(parts) == 1:
            actual = parts[0]
        else:
            # CDS memisah variabel jadi beberapa file -> gabung
            ds_list = [xr.open_dataset(p) for p in parts]
            merged = xr.merge(ds_list, compat="override")
            merged.to_netcdf(nama + ".merged")
            for d in ds_list:
                d.close()
            actual = nama + ".merged"
        for p in parts:
            try:
                os.remove(p)
            except OSError:
                pass
        try:
            os.rmdir(ext)
        except OSError:
            pass

    os.replace(actual, nama)
    if os.path.exists(tmp) and tmp != actual:
        try:
            os.remove(tmp)
        except OSError:
            pass
    return nama


def _nama_dim_waktu(ds):
    for d in ds.dims:
        if "time" in d.lower():
            return d
    raise ValueError("Time dimension not found in ERA5 NetCDF")


def _kredensial_cds() -> tuple[str | None, str | None]:
    """Cari kredensial CDS lewat beberapa jalur, urut prioritas:

      1. config.CDS_URL / config.CDS_KEY (environment variable CDS_URL/CDS_KEY).
      2. st.secrets["cds"]["url"/"key"] -- KALAU aplikasi jalan di Streamlit
         dan file secrets.toml diisi (dibungkus try/except supaya modul ini
         tetap bisa dipakai di luar Streamlit -- lihat CATATAN di bawah).
      3. None, None -> cdsapi.Client() dipanggil TANPA argumen, yang
         membuatnya otomatis membaca ~/.cdsapirc (cara resmi cdsapi).

    CATATAN (bug yang diperbaiki): versi sebelumnya memanggil `st.secrets`
    langsung di modul ini padahal `streamlit` TIDAK diimpor di sini, jadi
    setiap kali "Perbarui peta" mengambil iklim, dilempar
    `NameError: name 'st' is not defined` (ini yang muncul di UI sebagai
    "Failed to fetch data from the API: name 'st' is not defined").
    """
    if cfg.CDS_URL and cfg.CDS_KEY:
        return cfg.CDS_URL, cfg.CDS_KEY
    try:
        import streamlit as st  # import lokal -- modul ini tetap bisa dipakai tanpa Streamlit
        return st.secrets["cds"]["url"], st.secrets["cds"]["key"]
    except Exception:
        return None, None


def ambil_iklim_periode(mulai: date, akhir: date) -> "xr.Dataset":
    """Ambil ERA5 untuk periode [mulai, akhir], agregasi ke 1 nilai per titik
    grid native. Mengembalikan xarray.Dataset dengan variabel:
      temperature_mean_c, precipitation_total_mm, wind_speed_mean_ms
    (dimensi latitude x longitude, resolusi native ~0.25 deg).

    Interpolasi ke titik target 5km dilakukan di pemanggil (live_update.py).
    """
    import cdsapi

    url, key = _kredensial_cds()
    if url and key:
        client = cdsapi.Client(url=url, key=key)
    else:
        # Tidak ada kredensial eksplisit -> biarkan cdsapi baca ~/.cdsapirc sendiri.
        client = cdsapi.Client()
    files = []
    for (a, b) in _chunk_hari_dalam_bulan(mulai, akhir):
        files.append(_download_chunk(client, a, b))

    ds_list = [xr.open_dataset(f) for f in files]
    time_dim = _nama_dim_waktu(ds_list[0])
    ds = xr.concat(ds_list, dim=time_dim)

    t2m_c = ds["t2m"] - 273.15
    wind = np.sqrt(ds["u10"] ** 2 + ds["v10"] ** 2)
    precip_mm = ds["tp"] * 1000.0

    hasil = xr.Dataset({
        "temperature_mean_c": t2m_c.mean(dim=time_dim, skipna=True),
        "wind_speed_mean_ms": wind.mean(dim=time_dim, skipna=True),
        "precipitation_total_mm": precip_mm.sum(dim=time_dim, skipna=True),
    })
    for d in ds_list:
        d.close()
    return hasil


def bersihkan_tmp():
    """Hapus folder sementara NetCDF ERA5 (opsional, hemat disk)."""
    import shutil
    if os.path.isdir(DIR_TMP):
        shutil.rmtree(DIR_TMP, ignore_errors=True)
