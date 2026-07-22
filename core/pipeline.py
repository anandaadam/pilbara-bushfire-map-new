"""Pipeline prediktif: dataset gabungan -> pilih periode -> prediksi -> peta.

Pembagian tanggung jawab (arsitektur "train once, predict via API"):
- jalankan_pipeline()  = alur "Update map": muat dataset, MUAT model
  tersimpan (load + predict_proba SAJA — tidak pernah fit/retrain),
  prediksi periode terbaru, klasifikasi, peta.
- latih_model_awal.py (skrip terpisah, dijalankan SEKALI secara offline)
  = melatih model dari merged_final.csv, mencetak metrik evaluasi
  (confusion matrix, ROC curve, accuracy/precision/recall/F1/AUC) ke
  konsol, lalu menyimpan data/model_terlatih.joblib. Setelah dijalankan,
  merged_final.csv boleh dihapus dari paket yang di-deploy -- aplikasi ini
  (app.py) tidak pernah membutuhkannya lagi saat berjalan.

Model prediktif memakai fitur STATIS (slope/aspect/dll) + DINAMIS (NDVI,
suhu, curah hujan, angin) per periode komposit 16-harian. Target =
fire_occurred yang sudah digeser 1 periode ke depan (prediktif, bukan
korelasi). Aplikasi selalu menampilkan periode NDVI terbaru yang tersedia.
"""

import functools

import pandas as pd

import config as cfg
from core import akomodasi as mod_akomodasi
from core import dataset as mod_data
from core import grid as mod_grid
from core import klasifikasi as mod_kelas
from core import model as mod_model
from core import peta as mod_peta
from core import pola as mod_pola
from core import tempat as mod_tempat


@functools.lru_cache(maxsize=1)
def _siapkan_geometri():
    """Muat grid statis + batas daratan + geojson sel (dipakai peta).

    Di-cache (sekali per proses): grid_ori.csv dan pilbara_daratan.geojson
    TIDAK PERNAH berubah selama aplikasi jalan, tapi sebelum ada cache ini
    fungsi ini (termasuk membentuk poligon Shapely utk tiap sel grid dan
    membangun ulang seluruh GeoJSON) dijalankan ULANG setiap kali ADA
    interaksi UI apa pun -- termasuk hal sepele seperti menggeser slider
    opasitas -- karena dipanggil tanpa syarat di awal jalankan_pipeline().
    Itu kerja berat yang sia-sia dan jadi salah satu penyebab utama
    penggunaan memori/CPU boros pada versi sebelumnya.
    """
    grid_statis = mod_grid.muat_grid_statis()
    batas = mod_grid.muat_daratan()
    if batas is not None:
        grid_statis = mod_grid.tambah_fraksi_darat(grid_statis, batas)
        grid_statis = grid_statis[grid_statis["fraksi_darat"] >= 0.05].reset_index(drop=True)
    geojson = mod_grid.grid_ke_geojson(grid_statis, batas)
    return grid_statis, batas, geojson


def _gabung_ke_geometri(grid_statis: pd.DataFrame, grid_prediksi: pd.DataFrame) -> pd.DataFrame:
    """Menempelkan hasil prediksi (per cell_id) ke geometri sel grid statis.

    grid_statis punya i_sel/j_sel/lon_c/lat_c/fraksi_darat (geometri).
    grid_prediksi punya probabilitas/jumlah_hotspot/fitur dinamis per cell_id.
    Sel geometri yang tak punya data periode (jarang) diberi probabilitas 0.
    """
    kol_bawa = ["cell_id", "probabilitas", "jumlah_hotspot"]
    for f in cfg.FITUR_DINAMIS:
        if f in grid_prediksi.columns:
            kol_bawa.append(f)
    if cfg.KOLOM_TARGET in grid_prediksi.columns:
        kol_bawa.append(cfg.KOLOM_TARGET)

    kol_bawa = [k for k in kol_bawa if k in grid_prediksi.columns]
    gabung = grid_statis.merge(grid_prediksi[kol_bawa], on="cell_id", how="left")
    gabung["probabilitas"] = gabung["probabilitas"].fillna(0.0)
    gabung["jumlah_hotspot"] = gabung["jumlah_hotspot"].fillna(0).astype(int)
    return gabung


def daftar_periode_tersedia() -> list[str]:
    """Daftar tanggal periode (untuk mengisi dropdown di app)."""
    df = mod_data.muat_dataset()
    return mod_data.daftar_periode(df)


def periode_terakhir_dataset() -> str:
    """Tanggal periode terakhir yang ada di dataset (baseline + tambahan).

    Kalau belum ada dataset lokal SAMA SEKALI (mis. merged_final.csv sudah
    dihapus untuk deployment produksi dan tombol "Update map" belum pernah
    diklik), pakai cfg.TANGGAL_AWAL_CEK_API sebagai anchor -- itu memang
    tanggal periode TERAKHIR yang datanya dipakai saat model dilatih dari
    merged_final.csv (lihat catatan di config.py), jadi pengecekan periode
    API berikutnya (core.live_update.cek_periode_tertinggal) tetap mulai
    dari titik yang benar walau file CSV-nya sendiri sudah tidak ada.
    """
    try:
        df = mod_data.muat_dataset()
        return mod_data.daftar_periode(df)[-1]
    except FileNotFoundError:
        return cfg.TANGGAL_AWAL_CEK_API


def jalankan_pipeline(
    periode_terpilih: list[str] | None = None,
    jumlah_periode: int = 1,
    tandai_pola: bool = True,
    kelas_pola: tuple[str, ...] = ("High",),
    min_sel_pola: int = cfg.MIN_SEL_KAWASAN,
    buffer_km_pola: float = cfg.BUFFER_KAWASAN_KM,
    tampil_nama_wilayah: bool = True,
    tampil_akomodasi: bool = True,
    opasitas_sel: float = 0.55,
    basemap_di_atas: bool = True,
    baris_prediksi_api: pd.DataFrame | None = None,
) -> dict:
    """Menjalankan seluruh alur prediktif dan mengembalikan hasil dalam dict.

    PENTING: alur ini TIDAK PERNAH melatih model. Model hanya dimuat dari
    file tersimpan (data/model_terlatih.joblib) lalu dipakai predict_proba.
    Model dilatih HANYA sekali secara offline lewat `latih_model_awal.py`
    (dijalankan manual, terpisah dari aplikasi ini).

    periode_terpilih: daftar tanggal periode yang ditampilkan. Kalau None,
        dipakai periode TERAKHIR yang tersedia (default aplikasi sekarang:
        selalu tampilkan periode NDVI terbaru, tanpa pilihan user).
    baris_prediksi_api: kalau diisi (dari Alur B / live_update), baris ini
        (periode NDVI terbaru hasil API) dipakai LANGSUNG untuk prediksi --
        menggantikan pengambilan dari dataset CSV. Dataset lokal (baseline
        merged_final.csv + tambahan API) TIDAK wajib ada dalam kasus ini --
        lihat catatan "train once, predict via API" di core/dataset.py.
    """
    # 1. Muat dataset gabungan (baseline + tambahan API) -- KECUALI kalau
    #    baris_prediksi_api sudah disediakan (hasil "Update map" barusan),
    #    dataset lokal tidak wajib ada sama sekali (mis. baseline sudah
    #    dihapus dan ini justru klik "Update map" yang PERTAMA setelah
    #    deploy, sebelum dataset_tambahan_api.csv sempat tersimpan).
    ada_prediksi_api = baris_prediksi_api is not None and not baris_prediksi_api.empty
    df, semua_periode = None, []
    if ada_prediksi_api:
        try:
            df = mod_data.muat_dataset()
            semua_periode = mod_data.daftar_periode(df)
        except FileNotFoundError:
            pass  # dataset lokal belum ada -- tidak masalah, baris_prediksi_api cukup
        periode_terpilih = sorted(baris_prediksi_api["date"].unique().tolist())
    else:
        df = mod_data.muat_dataset()  # di sini WAJIB ada (tidak ada baris API alternatif)
        semua_periode = mod_data.daftar_periode(df)
        if periode_terpilih is None:
            periode_terpilih = semua_periode[-jumlah_periode:]
        periode_terpilih = sorted(periode_terpilih)

    # 2. Muat model tersimpan (load + predict SAJA; tidak ada fit di sini)
    pipa, info_model = mod_model.muat_model_untuk_prediksi()

    # 3. Ambil & ringkas data periode terpilih, lalu prediksi
    if ada_prediksi_api:
        grid_periode = baris_prediksi_api.copy()
        grid_periode["cell_id"] = mod_grid.cell_id_dari_lonlat(
            grid_periode["longitude"], grid_periode["latitude"]
        )
        # baris_prediksi_api = keluaran _rakit_baris_periode APA ADANYA
        # (skema persis merged_final.csv, hanya aspect_mean); turunkan
        # aspect_sin/aspect_cos di sini kalau model memakainya.
        grid_periode = mod_grid.tambah_aspect_turunan(grid_periode)
    else:
        grid_periode = mod_data.ambil_periode(df, periode_terpilih)
    # fitur=info_model["fitur"] -> selalu daftar fitur ASLI saat model ini
    # dilatih (tersimpan bersama model), BUKAN cfg.FITUR yang mungkin sudah
    # berubah di config.py sejak model terakhir dilatih ulang. Kalau ini
    # dibiarkan default ke cfg.FITUR, mengganti FITUR_STATIS di config.py
    # (mis. aspect_mean -> aspect_sin+aspect_cos) tanpa retrain akan bikin
    # jumlah kolom X tidak cocok dengan yang diharapkan StandardScaler.
    grid_prediksi = mod_model.prediksi_periode(pipa, grid_periode, fitur=info_model.get("fitur"))

    # 4. Tempel ke geometri sel + klasifikasi natural breaks
    grid_statis, batas, geojson = _siapkan_geometri()
    grid_geo = _gabung_ke_geometri(grid_statis, grid_prediksi)
    grid_final, breaks = mod_kelas.kelas_natural_breaks(grid_geo)

    # 5. Nama wilayah + analisis pola antar-wilayah (kawasan prioritas)
    tempat = mod_tempat.muat_tempat()
    kawasan = pd.DataFrame()
    pola = None
    if tandai_pola:
        grid_final, kawasan, pola = mod_pola.kelompokkan_kawasan(
            grid_final,
            kelas_dipakai=kelas_pola,
            min_sel=min_sel_pola,
            batas=batas,
            buffer_km=buffer_km_pola,
            tempat_df=tempat,
        )

    # 6. Akomodasi pekerja (workforce accommodation) -- marker statis, sama
    #    untuk semua periode (di-cache di core/akomodasi.py).
    akomodasi = mod_akomodasi.muat_akomodasi() if tampil_akomodasi else None

    # 7. Peta. Hotspot titik untuk periode ini: tidak ditarik dari API di mode
    #    CSV -- kolom jumlah_hotspot per sel sudah mewakili. Titik hotspot
    #    kosong (DataFrame kosong) supaya peta tetap jalan.
    hotspot_titik = pd.DataFrame(columns=["latitude", "longitude"])
    fig = mod_peta.buat_peta(
        grid_final,
        geojson,
        hotspot_titik,
        pola=pola,
        tempat_df=tempat if tampil_nama_wilayah else None,
        akomodasi_df=akomodasi,
        opasitas_sel=opasitas_sel,
        basemap_di_atas=basemap_di_atas,
    )

    info_model["periode_terpilih"] = periode_terpilih
    info_model["jumlah_periode"] = jumlah_periode
    info_model["semua_periode"] = semua_periode

    return {
        "grid": grid_final,
        "info_model": info_model,
        "breaks": breaks,
        "kawasan": kawasan,
        "peta": fig,
        "periode_terpilih": periode_terpilih,
        "n_hotspot_periode": int(grid_prediksi["jumlah_hotspot"].sum()) if "jumlah_hotspot" in grid_prediksi.columns else 0,
    }
