"""Konfigurasi sistem pemetaan risiko kebakaran hutan wilayah Pilbara.

CATATAN KEAMANAN: sebaiknya API key disimpan sebagai environment variable
(NASA_FIRMS_KEY) dan JANGAN di-commit ke repository publik (GitHub, dll.).
Kalau key ini sudah pernah tersebar, buat key baru di:
https://firms.modaps.eosdis.nasa.gov/api/map_key/
"""

import os

# API key NASA FIRMS (bisa dioverride lewat environment variable)
NASA_API_KEY = os.environ.get(
    "NASA_FIRMS_KEY", "17f954a4f1abf08aff15fea283adbc55")

# Kredensial CDS/ERA5 (dipakai core/iklim_api.py). Bisa diisi lewat environment
# variable CDS_URL/CDS_KEY, ATAU cukup biarkan kosong dan sediakan file
# ~/.cdsapirc (cara resmi cdsapi, lihat https://cds.climate.copernicus.eu/how-to-api)
# -- kalau keduanya kosong, cdsapi.Client() otomatis membaca ~/.cdsapirc sendiri.
CDS_URL = os.environ.get("CDS_URL", "https://cds.climate.copernicus.eu/api")
CDS_KEY = os.environ.get("CDS_KEY", "1f0c82fe-ffac-4080-91cc-f1f60e69373b")

CARTO_API_KEY = os.environ.get(
    "CARTO_API_KEY", "cb1_5s3w_1_0e32a8453cac42500dc03614")
MAP_STYLE = f"https://basemaps.cartocdn.com/gl/positron-gl-style/style.json?key={CARTO_API_KEY}"
# Bounding box wilayah Pilbara, Australia Barat
# format FIRMS: barat,selatan,timur,utara (lon_min,lat_min,lon_max,lat_max)
# Nilai mengikuti batas terluar poligon wilayah Pilbara resmi
# (data/pilbara_daratan.geojson = gabungan LGA Ashburton, East Pilbara,
# Karratha, Port Hedland; batasnya 114.43..129.00 E, -23.89..-19.50 S),
# dibulatkan sedikit keluar. Grid sendiri sudah dipotong mengikuti poligon
# tersebut sejak di QGIS, jadi bbox ini hanya dipakai sebagai area permintaan
# hotspot ke API FIRMS dan penentu titik tengah/zoom awal peta.
WEST, SOUTH, EAST, NORTH = 114.40, -23.90, 129.05, -19.45
BBOX_STR = f"{WEST},{SOUTH},{EAST},{NORTH}"

# ---------------------------------------------------------------------------
# Kisi grid asli hasil preprocessing QGIS (data/grid_ori.csv)
# ---------------------------------------------------------------------------
# Grid dibuat sebagai fishnet pada CRS TERPROYEKSI, bukan pada derajat, jadi
# ukurannya dinyatakan dalam meter. Kolom longitude/latitude di CSV adalah
# titik tengah sel yang sudah diproyeksikan ke WGS84; core/grid.py yang
# memproyeksikan balik ke CRS di bawah untuk membentuk kotak selnya.
#
# Kalau kamu membuat ulang grid di QGIS dengan CRS atau ukuran sel berbeda,
# cukup ubah dua nilai ini — sisanya menyesuaikan sendiri.
CRS_GRID = "EPSG:32750"  # WGS 84 / UTM zone 50S
RESOLUSI_M = 5000  # sisi sel dalam meter (5 km x 5 km = 25 km2 per sel)

# Sumber satelit FIRMS yang tersedia
SUMBER_SATELIT = [
    "VIIRS_SNPP_NRT",
    "VIIRS_NOAA20_NRT",
    "VIIRS_NOAA21_NRT",
    "MODIS_NRT",
    "VIIRS_SNPP_SP",  # standard processing: untuk data > 2 bulan ke belakang
    "MODIS_SP",
]
SUMBER_DEFAULT = "VIIRS_SNPP_NRT"

# Batasan pengambilan hotspot dari API FIRMS:
# - satu request maksimum 5 hari,
# - rentang total maksimum 30 hari (dipecah/looping 6 kali @ 5 hari).
MAKS_HARI_PER_REQUEST = 5
MAKS_HARI_TOTAL = 30

# Kolom fitur (variabel independen) yang dipakai model — namanya mengikuti
# apa adanya hasil ekspor QGIS di data/grid_ori.csv:
#   slope_mean          kemiringan lereng rata-rata per sel (derajat)
#   aspect_mean         arah hadap lereng rata-rata (derajat, 0-360)
#   hillshade_mean      hillshade rata-rata (0-255)
#   road_distance       jarak ke jalan terdekat (meter)
#   townsite_distance   jarak ke townsite terdekat (meter)
#   locallity_distance  jarak ke locality terdekat (meter)
#   Fitur STATIS (dari QGIS, tidak berubah antar periode):
# FITUR_STATIS = [
#     "slope_mean",
#     "aspect_mean",
#     "hillshade_mean",
#     "road_distance",
#     "townsite_distance",
#     "locallity_distance",
# ]

FITUR_STATIS = [
    "slope_mean",
    "aspect_sin",
    "aspect_cos",
    "hillshade_mean",
    "road_distance",
    "townsite_distance",
    # "locallity_distance",
]

# Kolom terrain MENTAH yang benar-benar tersimpan di grid_ori.csv dan hasil
# merge (merged_final.csv, dataset_tambahan_api.csv) -- TIDAK ikut berubah
# walau FITUR_STATIS di atas kamu tukar (mis. aspect_mean -> aspect_sin +
# aspect_cos). aspect_sin/aspect_cos tidak pernah ditulis mentah ke CSV;
# keduanya diturunkan otomatis dari aspect_mean saat data dimuat (lihat
# core.grid.tambah_aspect_turunan, dipakai juga di core/dataset.py dan
# core/live_update.py). Dipakai core/live_update.py saat menyusun baris
# baru dari API supaya skemanya selalu sama persis dengan merged_final.csv,
# apa pun pilihan FITUR_STATIS saat itu.
KOLOM_TERRAIN_MENTAH = [
    "slope_mean",
    "aspect_mean",
    "hillshade_mean",
    "road_distance",
    "townsite_distance",
    "locallity_distance",
]

#   Fitur DINAMIS (berubah tiap periode komposit 16-harian):
#   ndvi                    indeks vegetasi (komposit 16-harian MODIS)
#   temperature_mean_c      rata-rata suhu periode (Celsius, dari ERA5)
#   precipitation_total_mm  total curah hujan periode (mm, dari ERA5)
#   wind_speed_mean_ms      rata-rata kecepatan angin periode (m/s, dari ERA5)
FITUR_DINAMIS = [
    "ndvi",
    "temperature_mean_c",
    "precipitation_total_mm",
    "wind_speed_mean_ms",
]

# Gabungan semua fitur (variabel independen) yang dipakai model.
FITUR = FITUR_STATIS + FITUR_DINAMIS

# PENTING (hindari kebocoran data / data leakage): kolom hotspot_count dan
# max_frp TIDAK boleh jadi fitur. Keduanya turunan langsung dari kejadian
# kebakaran yang sama dengan target (fire_occurred) -- memasukkannya sebagai
# fitur membuat model "curang" karena belajar dari informasi yang baru ada
# SETELAH kebakaran terjadi, bukan dari kondisi sebelum kebakaran.
KOLOM_TARGET = "fire_occurred"
# sengaja tidak dipakai sebagai fitur
KOLOM_BOCOR = ["hotspot_count", "max_frp"]

# Catatan dua variabel yang perlu kamu putuskan sendiri (lihat README):
#
# 1. aspect_mean itu variabel MELINGKAR (1 derajat dan 359 derajat sebenarnya
#    arah yang hampir sama, tapi bagi model angkanya berjauhan). aspect_sin
#    dan aspect_cos diturunkan OTOMATIS dari aspect_mean saat dataset dimuat
#    (core.grid.tambah_aspect_turunan) -- tinggal ganti "aspect_mean" di
#    FITUR_STATIS di atas dengan "aspect_sin", "aspect_cos" kapan saja,
#    TANPA perlu menarik ulang data API atau mengubah CSV apa pun (skema
#    fisik yang tersimpan tetap KOLOM_TERRAIN_MENTAH di atas).
#
# 2. locallity_distance nyaris seluruhnya bernilai 0 (poligon locality di WA
#    menutupi hampir semua daratan, jadi jarak ke locality terdekat = 0).
#    Variabel yang praktis konstan tidak memberi informasi apa pun ke model;
#    app.py akan menampilkan peringatan bila ini terdeteksi.

# Ambang untuk memperingatkan variabel yang praktis konstan: bila satu nilai
# menguasai lebih dari proporsi ini, variabelnya ditandai di app.py.
AMBANG_FITUR_KONSTAN = 0.99

# ---------------------------------------------------------------------------
# Eksperimen fitur interaksi/polinomial + evaluasi train/test jujur
# ---------------------------------------------------------------------------
# Dipakai core/model.py (latih_model_penuh). PolynomialFeatures ditaruh DI
# DALAM pipeline (sebelum StandardScaler) supaya core/model.prediksi_periode
# otomatis dapat transformasi yang sama persis setiap kali predict, tanpa
# perlu tahu-menahu soal fitur interaksi ini (menghindari bug "lupa turunkan
# fitur turunan yang sama persis saat prediksi" seperti kasus musim_sin/cos).
#
# DERAJAT_POLINOMIAL: 1 = fitur mentah saja (baseline). 2 = tambah interaksi
#   (A*B) + kuadrat (A^2, B^2).
# HANYA_INTERAKSI: True = cuma suku A*B (tanpa A^2/B^2). False = penuh.
DERAJAT_POLINOMIAL = 2
HANYA_INTERAKSI = False

# UKURAN_TEST: proporsi data yang disisihkan sebagai test set (tidak ikut
#   dilatih) untuk mengukur performa yang JUJUR (bukan angka di data yang
#   sama dipakai melatih, yang selalu optimis).
# RANDOM_STATE: seed supaya hasil split train/test bisa direproduksi.
UKURAN_TEST = 0.3
RANDOM_STATE = 42

# Lokasi file data
DIR_DATA = os.path.join(os.path.dirname(__file__), "data")
# Grid statis = hasil preprocessing QGIS (data asli, bukan simulasi).
FILE_GRID_STATIS = os.path.join(DIR_DATA, "grid_ori.csv")
# Hotspot historis = riwayat hotspot NASA FIRMS sepanjang 2023 (data asli).
FILE_HOTSPOT_HISTORIS = os.path.join(DIR_DATA, "hotspot_historis.csv")

# Daftar akomodasi pekerja (workforce accommodation) wilayah Pilbara -- dipakai
# untuk menampilkan marker di peta (core/akomodasi.py, core/peta.py). Dibuat
# sekali dari file Excel sumber lewat core.akomodasi.dari_excel() /
# siapkan_akomodasi.py, lalu disimpan sebagai CSV supaya aplikasi tidak perlu
# dependency openpyxl saat runtime.
FILE_AKOMODASI = os.path.join(DIR_DATA, "akomodasi_pekerja.csv")

# Dataset gabungan (hasil merge): grid statis + NDVI + iklim + label kebakaran,
# per sel per periode komposit 16-harian. Ini sumber data latih model
# prediktif (untuk sekarang; nanti data periode terbaru diambil dari API).
# Kolom: FITUR_STATIS + longitude,latitude,date + FITUR_DINAMIS +
#        match_distance_km, climate_match_distance_km + fire_occurred,
#        hotspot_count, max_frp
FILE_DATASET_GABUNGAN = os.path.join(DIR_DATA, "merged_final.csv")

# File TAMBAHAN hasil pembaruan lewat API (Alur B), TERPISAH dari baseline
# di atas supaya merged_final.csv aman kalau di-export ulang dari pipeline
# offline. Baris baru ditambahkan lewat core/live_update.simpan_dataset_
# tambahan(); core/dataset.muat_dataset() menggabungkan keduanya saat load.
FILE_DATASET_TAMBAHAN = os.path.join(DIR_DATA, "dataset_tambahan_api.csv")

# Titik jangkar mulai pengecekan periode API (Alur B). Pencarian periode
# baru tidak pernah mundur ke sebelum tanggal ini -- data 2025 dianggap
# baseline final, live-growth API mulai dari sini. User minta mulai
# 2025-12-19 (periode terakhir 2025, sebagai fitur untuk outcome awal 2026).
TANGGAL_AWAL_CEK_API = "2025-12-19"

# Radius pencarian hotspot di sekitar tiap titik grid (km) saat memberi
# label fire_occurred (harus konsisten dengan pipeline merge awal = 5km).
RADIUS_HOTSPOT_KM = 5.0

# File model terlatih (joblib). Pola "train once, reuse": aplikasi HANYA
# memuat model dari file ini untuk prediksi (tidak pernah melatih otomatis,
# termasuk saat "Update map"). Model dilatih/diperbarui HANYA lewat
# `latih_model_awal.py` (skrip terpisah, dijalankan manual & offline,
# lewat core/model.latih_ulang_model), yang mengganti file ini secara
# atomik bila training sukses. StandardScaler ikut tersimpan di dalam
# sklearn Pipeline pada file yang sama (tidak ada scaler.joblib terpisah).
FILE_MODEL = os.path.join(DIR_DATA, "model_terlatih.joblib")

# Panjang satu periode komposit (hari). NDVI MODIS = komposit 16-harian,
# jadi unit waktu terkecil sistem ini adalah 16 hari. Rentang yang bisa
# dipilih user = kelipatan periode ini (16 hari atau 32 hari), BUKAN
# jumlah hari bebas -- karena NDVI/iklim sudah teragregasi per periode
# dan tidak ada nilai untuk potongan hari di tengah periode.
HARI_PER_PERIODE = 16

# Label dan warna kelas risiko
KELAS = ["Low", "Medium", "High"]
WARNA_KELAS = {"Low": "#2e7d32", "Medium": "#f9a825", "High": "#c62828"}

# Warna penanda pola persebaran (batas & flag kawasan prioritas).
# Dipilih ungu tua supaya kontras terhadap merah/kuning/hijau kelas risiko.
WARNA_KAWASAN = "#4a148c"

# Warna marker akomodasi pekerja (workforce accommodation), dipilih supaya
# beda dari warna kelas risiko (hijau/kuning/merah), label kota (biru),
# label alam (hijau tua), dan kawasan prioritas (ungu) di atas.
WARNA_AKOMODASI = {
    "Workers Camp": "#5d4037",  # coklat -- kamp/camp pekerja tambang
    "Short Stay": "#00838f",    # biru kehijauan -- hotel/motel/karavan
}

# Bawaan analisis pola antar-wilayah
MIN_SEL_KAWASAN = 3  # kelompok lebih kecil dari ini dianggap sel tersebar

# Jarak buffer kawasan prioritas (km): tiap kawasan diarsir sebagai zona
# penyangga (buffer) selebar ini di sekeliling sel-selnya supaya penanda
# kawasan terlihat jelas. 0 = hanya mengarsir kawasan itu sendiri.
BUFFER_KAWASAN_KM = 15
