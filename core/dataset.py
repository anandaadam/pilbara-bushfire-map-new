"""Pemuatan dataset gabungan (grid statis + NDVI + iklim + label kebakaran).

Baseline (data/merged_final.csv) adalah hasil pipeline merge di luar
aplikasi: tiap baris = satu sel grid pada satu periode komposit 16-harian,
lengkap dengan variabel statis (slope/aspect/dll), variabel dinamis
(NDVI, suhu, curah hujan, angin), dan label kebakaran (fire_occurred) yang
sudah digeser 1 periode ke depan (prediktif — kondisi periode N dipakai
memprediksi kebakaran periode N+1).

PENTING (arsitektur "train once, predict via API"): merged_final.csv HANYA
dipakai sekali secara offline lewat `latih_model_awal.py` untuk melatih &
menyimpan data/model_terlatih.joblib -- setelah itu file ini boleh DIHAPUS
dari paket aplikasi yang di-deploy (memperkecil ukuran aplikasi). Aplikasi
yang berjalan (app.py) sendiri TIDAK PERNAH melatih ulang; ia hanya memuat
model tersimpan lalu memprediksi data baru dari API (lihat core/live_update.py
dan core/pipeline.py). Karena itu `muat_dataset()` di bawah ini SENGAJA
membuat merged_final.csv opsional: kalau file itu sudah tidak ada, dataset
cukup berisi data/dataset_tambahan_api.csv (hasil klik "Update map").
"""

import numpy as np
import pandas as pd

import config as cfg
from core import grid as mod_grid

# Cache proses (bukan per-request): kunci = mtime kedua file sumber. Dataset
# gabungan bisa 461rb..1,45jt baris -- sebelum ada cache ini, muat_dataset()
# dipanggil ULANG (baca CSV besar dari disk + concat + dedup + hitung
# cell_id) setiap kali ADA interaksi UI apa pun (termasuk geser slider
# opasitas yang tidak berhubungan sama sekali dengan dataset), dan bahkan
# dipanggil 2x dalam satu alur "Perbarui peta" (sekali di app.py utk cek
# periode terakhir, sekali lagi di dalam jalankan_pipeline()). Kunci mtime
# membuat cache otomatis "basi" begitu file berubah (mis. setelah "Perbarui
# peta" menambah baris ke dataset_tambahan_api.csv), jadi tidak perlu
# di-invalidasi manual.
_cache: dict = {"kunci": None, "df": None}


def muat_dataset() -> pd.DataFrame:
    """Memuat dataset gabungan: baseline (merged_final.csv, OPSIONAL -- lihat
    catatan modul di atas) + tambahan API (dataset_tambahan_api.csv, kalau
    ada), lalu menambahkan cell_id.

    Baseline TIDAK PERNAH ditulis ulang oleh aplikasi. Baris baru dari API
    (Alur B) disimpan terpisah lalu digabung di sini. Kolom 'sumber'
    membedakan asal baris (baseline/api) untuk audit; dedup by cell_id+date
    memprioritaskan baseline.

    Melempar FileNotFoundError HANYA kalau tidak ada satu pun sumber data
    (baseline maupun tambahan API) -- ini kondisi normal untuk deployment
    baru sebelum tombol "Update map" pernah diklik sama sekali.

    PERINGATAN pemanggil: hasilnya di-cache & dikembalikan APA ADANYA (bukan
    salinan) supaya hemat memori pada dataset besar -- JANGAN mengubah
    DataFrame ini di tempat (in-place). Kalau perlu memodifikasi, buat
    salinan sendiri dulu (mis. `df.copy()` atau operasi yang sudah
    mengembalikan objek baru seperti `.dropna()`, pemfilteran `df[...]`, dst
    -- pola yang sudah dipakai di semua pemanggil saat ini).
    """
    import os

    ada_baseline = os.path.exists(cfg.FILE_DATASET_GABUNGAN)
    ada_tambahan = os.path.exists(cfg.FILE_DATASET_TAMBAHAN)

    if not ada_baseline and not ada_tambahan:
        raise FileNotFoundError(
            f"No dataset available yet: neither {cfg.FILE_DATASET_GABUNGAN} "
            f"(baseline, optional -- only needed for the one-time "
            f"`latih_model_awal.py` training run) nor {cfg.FILE_DATASET_TAMBAHAN} "
            "(built up from 'Update map' clicks) exists. Click 'Update map' "
            "to fetch the first period from the API."
        )

    kunci = (
        os.path.getmtime(cfg.FILE_DATASET_GABUNGAN) if ada_baseline else None,
        os.path.getmtime(cfg.FILE_DATASET_TAMBAHAN) if ada_tambahan else None,
    )
    if _cache["kunci"] == kunci and _cache["df"] is not None:
        return _cache["df"]

    if ada_baseline:
        df = pd.read_csv(cfg.FILE_DATASET_GABUNGAN)
        df["sumber"] = "baseline"
    else:
        df = None  # belum ada baseline -- dataset akan diisi dari tambahan API saja

    if ada_tambahan:
        tambahan = pd.read_csv(cfg.FILE_DATASET_TAMBAHAN)
        if not tambahan.empty:
            tambahan["sumber"] = "api"
            if df is not None:
                kolom_sama = [c for c in df.columns if c in tambahan.columns and c != "sumber"]
                df = pd.concat([df, tambahan[kolom_sama + ["sumber"]]], ignore_index=True)
            else:
                df = tambahan.copy()

    if df is None or df.empty:
        raise FileNotFoundError(
            f"{cfg.FILE_DATASET_TAMBAHAN} exists but is empty and there is no "
            f"{cfg.FILE_DATASET_GABUNGAN} baseline either. Click 'Update map' "
            "to fetch the first period from the API."
        )

    # Validasi kolom minimum
    wajib = {"longitude", "latitude", "date", cfg.KOLOM_TARGET}
    kurang = wajib - set(df.columns)
    if kurang:
        raise ValueError(
            f"Merged dataset is missing columns: {kurang}. "
            f"Make sure the dataset ({cfg.FILE_DATASET_GABUNGAN} and/or "
            f"{cfg.FILE_DATASET_TAMBAHAN}) is correctly formed."
        )

    # cell_id supaya bisa join ke geometri sel (peta)
    df["cell_id"] = mod_grid.cell_id_dari_lonlat(df["longitude"], df["latitude"])

    # aspect_sin/aspect_cos diturunkan dari aspect_mean di sini (bukan
    # disimpan mentah di CSV) -- formula sama dengan grid statis, lihat
    # core.grid.tambah_aspect_turunan. Ini membuat FITUR_STATIS bisa
    # ditukar (aspect_mean <-> aspect_sin+aspect_cos) tanpa menyentuh CSV.
    df = mod_grid.tambah_aspect_turunan(df)

    # Normalisasi tanggal ke string YYYY-MM-DD
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")

    # Buang duplikat cell_id+date (baris API tak sengaja tumpang tindih
    # dengan baseline) -- baseline diprioritaskan. Catatan: "baseline" >
    # "api" secara alfabetis, jadi harus diurutkan MENURUN supaya baris
    # baseline berada di depan dan dipertahankan oleh keep="first".
    df = (
        df.sort_values("sumber", ascending=False, kind="stable")
        .drop_duplicates(subset=["cell_id", "date"], keep="first")
        .reset_index(drop=True)
    )

    _cache["kunci"] = kunci
    _cache["df"] = df
    return df


def daftar_periode(df: pd.DataFrame) -> list[str]:
    """Daftar tanggal periode (YYYY-MM-DD) yang ada di dataset, terurut."""
    return sorted(df["date"].unique().tolist())


def ambil_periode(
    df: pd.DataFrame, tanggal_terpilih: list[str]
) -> pd.DataFrame:
    """Mengambil satu atau beberapa periode dan meringkasnya per sel.

    Kalau lebih dari satu periode dipilih (mode 32 hari = 2 periode):
      - fitur dinamis (NDVI, suhu, angin) dirata-rata antar periode,
      - curah hujan DIJUMLAH (konsisten dengan sifat agregasi curah hujan),
      - fitur statis diambil apa adanya (tetap sama antar periode),
      - label fire_occurred digabung secara OR (terbakar di salah satu
        periode = 1), hotspot_count dijumlah, max_frp diambil maksimum.

    Hasil: satu baris per sel (siap dipakai untuk prediksi & peta).
    """
    sub = df[df["date"].isin(tanggal_terpilih)].copy()
    if sub.empty:
        return sub

    # PENTING: jangan cuma ikutkan cfg.FITUR_STATIS yang AKTIF sekarang --
    # model yang tersimpan mungkin dilatih dengan pilihan fitur statis yang
    # berbeda (mis. aspect_mean vs aspect_sin+aspect_cos) dari konfigurasi
    # saat ini. Ikutkan SEMUA kolom statis mentah + turunan yang tersedia,
    # supaya prediksi_periode() (yang memakai fitur ASLI model tersimpan,
    # bukan cfg.FITUR_STATIS live) selalu menemukan kolom yang dibutuhkannya.
    kandidat_statis = list(dict.fromkeys(
        cfg.KOLOM_TERRAIN_MENTAH + ["aspect_sin", "aspect_cos"] + cfg.FITUR_STATIS
    ))
    statis = [c for c in kandidat_statis if c in sub.columns]
    dinamis_rata = [
        c for c in cfg.FITUR_DINAMIS
        if c in sub.columns and c != "precipitation_total_mm"
    ]
    ada_presip = "precipitation_total_mm" in sub.columns

    agg: dict[str, str] = {}
    for c in statis:
        agg[c] = "first"
    for c in dinamis_rata:
        agg[c] = "mean"
    if ada_presip:
        agg["precipitation_total_mm"] = "sum"
    # koordinat sel
    for c in ["longitude", "latitude"]:
        agg[c] = "first"
    # label & turunannya
    if cfg.KOLOM_TARGET in sub.columns:
        agg[cfg.KOLOM_TARGET] = "max"  # OR: terbakar di salah satu periode
    if "hotspot_count" in sub.columns:
        agg["hotspot_count"] = "sum"
    if "max_frp" in sub.columns:
        agg["max_frp"] = "max"

    ringkas = sub.groupby("cell_id", as_index=False).agg(agg)
    return ringkas


def data_latih_penuh(df: pd.DataFrame) -> pd.DataFrame:
    """Seluruh baris (semua periode) untuk melatih model sekali jalan.

    Model dilatih dari SEMUA periode sekaligus (baseline + tambahan API):
    tiap (sel, periode) jadi satu contoh latih, sehingga model belajar pola
    lintas-waktu antara kondisi dinamis+statis dan kejadian kebakaran.

    Catatan: baris periode terbaru dari API bisa tersimpan dengan label
    fire_occurred kosong (outcome-nya belum lengkap). Baris seperti itu
    dibuang saat pelatihan (model.latih_model_penuh melakukan dropna).
    """
    return df.copy()
