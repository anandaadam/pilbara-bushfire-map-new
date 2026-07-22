# Sistem Pemetaan Risiko Kebakaran Hutan — Wilayah Pilbara

Aplikasi web yang mengotomatiskan seluruh alur skripsi: mengambil hotspot NASA FIRMS lewat API, melabeli ulang grid, melatih ulang logistic regression, mengklasifikasikan probabilitas dengan natural breaks (Jenks) menjadi kelas Rendah/Sedang/Tinggi, lalu menggambar peta choropleth interaktif — semuanya dalam satu tombol.

## Pembaruan terbaru (ringkasan)

1. **Bug "Update map" gagal (`name 'st' is not defined`) — diperbaiki.** `core/iklim_api.py` memanggil `st.secrets` tanpa mengimpor `streamlit`. Sekarang kredensial CDS dicari lewat `config.CDS_URL`/`CDS_KEY` (environment variable) -> `st.secrets` (kalau ada) -> fallback ke `~/.cdsapirc` bawaan `cdsapi`.
2. **Tombol "Retrain model" dihapus dari aplikasi.** Model sekarang HANYA dilatih sekali secara offline lewat `latih_model_awal.py` (dari `merged_final.csv`), lalu disimpan ke `data/model_terlatih.joblib`. Setelah itu **`merged_final.csv` boleh dihapus** dari paket yang di-deploy — `app.py` tidak pernah membacanya lagi saat berjalan; ia hanya memuat model tersimpan dan memakainya untuk memprediksi data baru dari API. Lihat `core/dataset.muat_dataset()` untuk detail arsitekturnya.
3. **Tombol "Update map" dipindah ke posisi paling atas sidebar** (langsung di bawah header "Data update"), dengan penjelasan panjangnya dipindah ke tooltip `help=` supaya tombolnya langsung terlihat & bisa diklik.
4. **Marker akomodasi pekerja (workforce accommodation) — fitur baru.** Data dari file Excel "Pilbara Workforce Accommodation Listing" dibersihkan jadi `data/akomodasi_pekerja.csv` (lihat `core/akomodasi.py` / `siapkan_akomodasi.py`), lalu digambar sebagai marker coklat (Workers Camp) dan biru-kehijauan (Short Stay) di peta — bisa dimatikan lewat centang "Show workforce accommodation" di sidebar.
5. **Laporan evaluasi model ke console/terminal.** `latih_model_awal.py` mencetak accuracy/precision/recall/F1/AUC/PR-AUC (data holdout/test yang jujur) dan confusion matrix (angka) ke console, DAN menyimpan grafik confusion matrix + kurva ROC sebagai PNG di folder `training_report/`.

Jalankan skrip training sekali di awal (sebelum deploy / sebelum menghapus `merged_final.csv`):

```bash
python latih_model_awal.py
```

## Arsitektur

```
Grid QGIS (CSV, sekali saja)             NASA FIRMS API (hotspot, dinamis)
   slope, aspect, hillshade, jarak...       diambil setiap kali tombol
             │                              "Perbarui" ditekan
             └──────────────┬───────────────┘
                            ▼
             Pelabelan grid + logistic regression
               (scikit-learn — menggantikan Colab)
                            ▼
                Natural breaks / Jenks 3 kelas
               (jenkspy — menggantikan QGIS)
                            ▼
               Peta choropleth Plotly + Streamlit
               (menggantikan ekspor peta manual)
```

Intinya: variabel independen (kemiringan, arah lereng, hillshade, jarak ke jalan/townsite/locality) memang statis dan cukup diproses sekali di QGIS lalu diekspor sebagai CSV per sel grid. Yang dinamis hanya hotspot. Ketika hotspot baru masuk, label tiap sel berubah, sehingga koefisien model berubah, probabilitas berubah, dan petanya ikut berubah — tanpa buka Colab atau QGIS lagi.

## Struktur folder

```
sistem-peta-kebakaran/
├── app.py                  # aplikasi web Streamlit (antarmuka) -- predict-only
├── latih_model_awal.py     # skrip training SEKALI dari merged_final.csv (offline)
├── siapkan_akomodasi.py    # konversi Excel akomodasi -> data/akomodasi_pekerja.csv
├── uji_pipeline.py         # uji seluruh alur tanpa web (lewat API FIRMS)
├── config.py               # API key, bounding box Pilbara, daftar fitur
├── requirements.txt
├── core/
│   ├── grid.py             # muat grid QGIS, deteksi kisi, geometri sel
│   ├── nasa.py             # hit API FIRMS (looping otomatis per 5 hari)
│   ├── ndvi_api.py         # hit API NDVI MODIS (MOD13Q1)
│   ├── iklim_api.py        # hit API ERA5/CDS (suhu, curah hujan, angin)
│   ├── live_update.py      # orkestrator "Update map" (Alur B, lewat API)
│   ├── model.py            # pelabelan + logistic regression + laporan evaluasi
│   ├── klasifikasi.py      # natural breaks (Jenks)
│   ├── pola.py             # analisis pola antar-wilayah (kawasan prioritas)
│   ├── tempat.py           # nama wilayah + wilayah acuan kawasan
│   ├── akomodasi.py        # daftar akomodasi pekerja (marker peta) -- BARU
│   ├── peta.py             # choropleth Plotly + flag kawasan + marker
│   └── pipeline.py         # merangkai semua langkah jadi satu fungsi
└── data/
    ├── grid_ori.csv        # variabel independen per sel — hasil QGIS (data asli)
    ├── hotspot_historis.csv# riwayat hotspot NASA 2023 untuk data latih (data asli)
    ├── pilbara_daratan.geojson  # batas daratan untuk memotong tampilan sel
    ├── tempat_pilbara.csv  # nama kota & kenampakan alam untuk label peta
    ├── akomodasi_pekerja.csv    # daftar akomodasi pekerja untuk marker peta -- BARU
    ├── merged_final.csv    # baseline training (OPSIONAL saat runtime -- lihat di atas)
    ├── dataset_tambahan_api.csv# tumbuh dari klik "Update map" (dibuat otomatis)
    └── model_terlatih.joblib   # model tersimpan (dari latih_model_awal.py)
```

## Cara menjalankan

```bash
pip install -r requirements.txt

# SEKALI saja, sebelum menjalankan aplikasi (lihat "Pembaruan terbaru" di atas):
python latih_model_awal.py

streamlit run app.py
```

Browser akan terbuka di `http://localhost:8501`. Peta yang tampil adalah prediksi untuk periode NDVI terbaru yang sudah ada di dataset lokal. Di sidebar:

1. Klik **Update map** untuk mengambil periode NDVI + iklim + hotspot terbaru dari API dan memprediksinya dengan model tersimpan (tidak ada training di sini).
2. Atur parameter analisis pola antar-wilayah dan tampilan peta (nama wilayah, akomodasi pekerja, opacity, dst.) sesuai kebutuhan.

Untuk menguji alurnya tanpa web: `python uji_pipeline.py` (menghasilkan `demo_peta.html`).

## Grid statis: `data/grid_ori.csv`

Berkas ini adalah hasil preprocessing spasial di QGIS dan sudah dipakai apa adanya oleh sistem — tidak ada lagi grid simulasi.

| Kolom | Isi |
|---|---|
| `longitude`, `latitude` | titik tengah sel (derajat, WGS84) |
| `slope_mean` | kemiringan lereng rata-rata per sel (derajat) |
| `aspect_mean` | arah hadap lereng rata-rata (derajat, 0–360) |
| `hillshade_mean` | hillshade rata-rata (0–255) |
| `road_distance` | jarak ke jalan terdekat (meter) |
| `townsite_distance` | jarak ke townsite terdekat (meter) |
| `locallity_distance` | jarak ke locality terdekat (meter) |

Isinya: **20.975 sel berukuran 5 km × 5 km (25 km² per sel)**, kisi 95 baris × 304 kolom, sudah dipotong mengikuti batas wilayah Pilbara.

### Kenapa gridnya tidak diperlakukan sebagai kotak lon/lat

Grid ini dibuat sebagai fishnet pada **CRS terproyeksi** — terdeteksi `EPSG:32750` (WGS 84 / UTM zone 50S), langkah tepat 5.000 m — lalu titik tengahnya diekspor dalam lon/lat. Akibatnya kolom `longitude`/`latitude` **tidak** berada pada kisi derajat yang beraturan:

* 5 km di lapangan bukan jumlah derajat yang tetap (di bujur, lebarnya berubah menurut lintang);
* sumbu grid UTM miring terhadap arah utara sejati — di ujung timur Pilbara (± 129° BT) kemiringannya sampai ± 4,5°.

Kalau tiap sel digambar sebagai kotak `lon_min…lon_max × lat_min…lat_max` seperti versi grid lama, sel-sel di timur akan saling tumpang tindih ± 7% dan hotspot bisa jatuh ke sel yang salah. Karena itu `core/grid.py` bekerja di CRS asli grid:

1. titik tengah diproyeksikan balik ke `EPSG:32750`;
2. posisinya di-*snap* ke kisi 5 km → indeks baris/kolom `i_sel`, `j_sel` dan `cell_id` (`c{i}_{j}`) yang stabil. Titik jangkar kisi **dideteksi otomatis dari data** (median melingkar dari sisa bagi koordinat), jadi tetap benar kalau grid dibuat ulang;
3. kotak sel dibentuk di UTM (sisi tepat 5.000 m), keempat sudutnya diproyeksikan ke lon/lat. Sel bertetangga berbagi koordinat sudut yang identik, sehingga poligon kawasan bisa digabung tanpa celah maupun tumpang tindih;
4. hotspot NASA dipetakan ke sel lewat jalur yang sama (lon/lat → UTM → indeks kisi), jadi pelabelan dan geometri selalu konsisten.

Sel tepi yang terpotong batas wilayah kadang diekspor QGIS sebagai beberapa pecahan sehingga jatuh ke sel kisi yang sama; baris-baris itu digabung otomatis menjadi satu (rata-rata) agar 1 sel = 1 baris.

### Kalau grid dibuat ulang di QGIS

Ubah dua nilai di `config.py` saja:

```python
CRS_GRID = "EPSG:32750"  # CRS tempat fishnet dibuat
RESOLUSI_M = 5000        # sisi sel dalam meter
```

lalu sesuaikan daftar `FITUR` dengan nama kolom variabel independen yang baru.

## Dua catatan tentang variabel independen

**1. `locallity_distance` praktis konstan.** Poligon *locality* di Australia Barat menutupi hampir seluruh daratan, jadi "jarak ke locality terdekat" bernilai 0 di 20.961 dari 20.975 sel (99,9%). Variabel yang tidak bervariasi tidak bisa menjelaskan perbedaan risiko antar sel — koefisiennya tidak bermakna dan tidak layak ditafsirkan di bab pembahasan. Sistem mendeteksi ini otomatis (`core/model.py` → `periksa_fitur()`) dan menampilkan peringatan di aplikasi. Pertimbangkan mengeluarkannya dari `FITUR` di `config.py`, atau gantilah di QGIS dengan jarak ke *pusat* locality (centroid) alih-alih ke poligonnya.

**2. `aspect_mean` adalah variabel melingkar.** 1° dan 359° sebenarnya arah yang hampir sama, tetapi bagi regresi logistik angkanya berjauhan — hubungannya jadi tidak mungkin linier. Praktik lazimnya: pecah menjadi dua komponen, sin dan cos. `core/grid.py` sudah otomatis menyediakan kolom `aspect_sin` dan `aspect_cos`; kalau ingin dipakai, tinggal ganti di `config.py`:

```python
FITUR = [
    "slope_mean",
    "aspect_sin", "aspect_cos",   # menggantikan "aspect_mean"
    "hillshade_mean",
    "road_distance",
    "townsite_distance",
]
```

Perlu diingat juga bahwa `aspect_mean` hasil zonal statistics *mean* sendiri sudah bermasalah secara statistik (rata-rata biasa dari sudut: lereng menghadap 350° dan 10° dirata-rata jadi 180°, yaitu selatan — padahal keduanya menghadap utara). Kalau aspect penting untuk argumenmu, hitung ulang di QGIS sebagai rata-rata sin/cos per sel.

## `data/hotspot_historis.csv`

Data hotspot NASA untuk melatih model (unduh arsipnya dari https://firms.modaps.eosdis.nasa.gov/download/). Minimal ada kolom `latitude`, `longitude`, `acq_date`. File yang dipakai sekarang adalah **riwayat hotspot sepanjang 2023**. Ini penting: API FIRMS hanya memberi hotspot terbaru (maks 30 hari lewat looping), sering terlalu sedikit untuk melatih model sendirian. Sistem menggabungkan data historis 2023 + hotspot API terbaru sebagai data latih (checkbox di sidebar; bisa juga dimatikan agar model dilatih hanya dari hotspot API terbaru).

## Membangun data historis langsung dari API

`core/nasa.py` punya `ambil_hotspot_rentang()` yang otomatis memecah rentang panjang menjadi permintaan-permintaan 5 hari:

```python
from core.nasa import ambil_hotspot_rentang
df = ambil_hotspot_rentang(API_KEY, "2026-01-01", "2026-05-01", sumber="VIIRS_NOAA20_NRT")
df.to_csv("data/hotspot_historis.csv", index=False)
```

Sumber `*_NRT` hanya menyimpan ± 2 bulan terakhir; untuk periode lebih lama pakai sumber `*_SP` (standard processing) atau unduh arsip FIRMS.

## Penyaringan sumber panas statis (penting untuk Pilbara)

Data FIRMS di Pilbara mengandung deteksi panas yang **bukan** kebakaran vegetasi: suar gas (gas flare) fasilitas LNG dan tambang yang menyala terus-menerus, sehingga muncul di koordinat yang sama setiap hari. Kalau tidak disaring, sel-sel itu selalu berlabel "terbakar" dan mencemari model. `saring_sumber_statis()` membuang lokasi yang terdeteksi pada ≥ 3 tanggal berbeda dalam kisi ~500 m — di aplikasi ini bisa dinyalakan/dimatikan lewat checkbox sidebar. Layak dibahas sebagai perlakuan data di bab metodologi.

## Analisis pola antar-wilayah (kawasan prioritas)

Selain klasifikasi per sel, sistem menandai **pola persebaran** kelas risiko:

1. Sel-sel berkelas terpilih (bawaan: Tinggi; bisa Tinggi + Sedang) yang saling
   berdekatan — bersentuhan sisi atau sudut (*queen contiguity*, lazim pada
   analisis autokorelasi spasial) — dikelompokkan otomatis dengan *connected
   component labeling* (`core/pola.py`).
2. Tiap kelompok dihitung: jumlah sel, luas (km² — 25 km² per sel, dikoreksi
   fraksi daratan untuk sel pesisir), rata-rata & maksimum probabilitas, dan
   total hotspot di dalamnya.
3. Kelompok diperingkat menjadi **daftar kawasan prioritas** — jumlah sel
   Tinggi terbanyak dahulu, lalu rata-rata probabilitas, lalu jumlah sel total.

Di peta, tiap kawasan diberi **garis batas ungu** dan **flag K1, K2, ...**
sesuai peringkat (hover pada flag menampilkan ringkasannya); di bawah peta
tampil tabel kawasan prioritas yang bisa diunduh sebagai CSV. Kolom `kawasan`
juga ditambahkan ke tabel/CSV hasil per sel. Pengaturan ada di sidebar bagian
"Analisis pola antar-wilayah": aktif/nonaktif, kelas yang dikelompokkan, dan
minimum sel per kawasan (kelompok lebih kecil dianggap sel tersebar). Konsep
ini sejalan dengan identifikasi klaster spasial (hotspot mapping) pada
literatur SIG, sehingga layak dibahas di bab metodologi/analisis.

## Nama wilayah di peta

Label nama tempat dari basemap Carto tertutup lapisan choropleth (sel digambar di atasnya), sehingga peta hanya terbaca sebagai "Pilbara" tanpa konteks lokasi. Sistem karenanya menggambar **label nama wilayah sendiri di atas peta**: kota/permukiman (titik + label biru — Port Hedland, Karratha, Tom Price, Newman, Marble Bar, dst.) dan kenampakan alam (label hijau — TN Karijini, Peg. Hamersley, TN Millstream-Chichester). Daftarnya ada di `data/tempat_pilbara.csv` (kolom `nama, lat, lon, jenis`) — dibuat otomatis saat pertama dijalankan dan bebas disunting/ditambah; bisa dimati-hidupkan lewat checkbox "Tampilkan nama wilayah" di sidebar.

Nama wilayah juga dipakai untuk memberi konteks pada kawasan prioritas: kolom **"Wilayah acuan"** di tabel kawasan (dan hover flag di peta) berisi tempat yang berada di dalam kawasan ("mencakup Tom Price, Paraburdoo") atau posisi relatif terhadap kota terdekat ("±90 km timur laut Newman") — dihitung dengan jarak haversine dan arah 8 mata angin (`core/tempat.py`).

## Bentuk peta dan elemen kartografis

Peta tidak lagi berbentuk kotak: setiap sel dipotong (clip) mengikuti poligon daratan di `data/pilbara_daratan.geojson` (diturunkan dari Natural Earth 10m), dan sel yang hampir seluruhnya laut (< 5% daratan) dibuang dari model dan peta. Kalau dosenmu meminta batas resmi wilayah Pilbara (mis. IBRA bioregion atau batas administratif WA), ekspor saja poligonnya dari QGIS sebagai GeoJSON dan timpa file itu — sistem otomatis memotong grid mengikutinya. Hapus file itu kalau ingin kembali ke tampilan kotak penuh.

Peta juga dilengkapi elemen kartografis: judul, panah arah utara, skala batang 100 km (digambar dalam koordinat geografis sehingga tetap akurat saat zoom), legenda kelas, serta keterangan sumber data dan tanggal pembaruan.

## Catatan API NASA FIRMS

- Endpoint yang dipakai: `https://firms.modaps.eosdis.nasa.gov/api/area/csv/{KEY}/{SUMBER}/{114.5,-24.5,122.0,-19.5}/{HARI}`
- Batas: **maksimum 5 hari per permintaan** dan ada kuota transaksi per 10 menit. Sistem otomatis melakukan looping dengan parameter tanggal untuk rentang sampai 30 hari (6 kali permintaan @ 5 hari); untuk rentang lebih panjang, unduh arsip.
- Data NRT (near real-time) tersedia ± 3 jam setelah observasi satelit.
- **Keamanan:** API key sebaiknya disimpan sebagai environment variable `NASA_FIRMS_KEY`, bukan ditulis di kode, dan jangan di-commit ke GitHub. Kalau key sudah pernah tersebar, buat yang baru di https://firms.modaps.eosdis.nasa.gov/api/map_key/ (gratis).

## Ide pengembangan (bagus untuk bab saran)

- Penjadwalan otomatis (cron / APScheduler) agar peta diperbarui harian tanpa klik.
- Menyimpan riwayat hasil klasifikasi per tanggal ke database (SQLite) supaya perubahan risiko bisa dibandingkan antar waktu.
- Validasi model yang lebih ketat (train/test split temporal, k-fold) alih-alih akurasi data latih.
- Deploy ke Streamlit Community Cloud (gratis) supaya dosen bisa mengakses lewat tautan.

---

## Pembaruan: model prediktif berbasis periode (versi ini)

Aplikasi kini memakai **dataset gabungan** `data/merged_final.csv` (hasil pipeline merge di luar aplikasi) yang menyatukan, per sel per periode komposit 16-harian:

- variabel **statis** (slope, aspect, hillshade, jarak jalan/townsite/locality — dari QGIS),
- variabel **dinamis** (`ndvi`, `temperature_mean_c`, `precipitation_total_mm`, `wind_speed_mean_ms`),
- label kebakaran `fire_occurred` yang **sudah digeser 1 periode ke depan** (kondisi periode N dipakai memprediksi kebakaran periode N+1), plus `hotspot_count` dan `max_frp`.

### Perbedaan dari versi lama

| | Versi lama | Versi ini |
|---|---|---|
| Fitur | statis saja (terrain) | statis + dinamis (NDVI, iklim) |
| Waktu | tidak ada | per periode 16-harian |
| Model | korelasi (label = periode sama) | **prediktif** (label = periode berikutnya) |
| Kontrol | slider hari (1–30) + API | dropdown periode (16 / 32 hari) |

### Cara kerja model (opsi "latih penuh")

Model logistic regression dilatih **sekali dari seluruh periode 2025** (tiap pasangan sel-periode = satu contoh latih), lalu dipakai memprediksi periode mana pun yang dipilih user. Koefisien = pelajaran lintas-waktu dari sepanjang 2025.

**Anti-kebocoran data:** `hotspot_count` dan `max_frp` sengaja **tidak** dipakai sebagai fitur (didefinisikan di `config.KOLOM_BOCOR`) — keduanya turunan langsung dari kejadian kebakaran yang sama dengan target.

### Kenapa dropdown periode, bukan slider hari bebas

NDVI adalah komposit 16-harian, jadi unit waktu terkecil = 1 periode. Nilai untuk potongan hari di tengah periode tidak ada. Karena itu rentang yang bisa dipilih hanya kelipatan periode: **16 hari (1 periode)** atau **32 hari (2 periode)**. Pada mode 32 hari, fitur dinamis dirata-rata antar 2 periode (curah hujan dijumlah), label digabung OR.

### Rencana API (belum aktif)

Nanti tombol "Perbarui" akan menarik data dinamis terbaru (NDVI + iklim + hotspot) dari API untuk periode terkini, digabung dengan variabel statis, lalu diprediksi oleh model terlatih. Struktur sudah disiapkan: cukup ganti sumber data di `core/dataset.py` — alur model & peta tidak berubah.

### Dataset dummy

`data/merged_final.csv` yang disertakan sekarang adalah **dummy** (200 sel × 22 periode) untuk pengujian alur. Ganti dengan hasil merge asli Anda (20.975 sel × 22 periode) — kolomnya sudah sama persis.

### File model tersimpan (`data/model_terlatih.joblib`)

Model memakai pola **"train once, reuse"**: dilatih HANYA sekali secara offline lewat `python latih_model_awal.py` (dari `merged_final.csv`), yang menyimpan hasilnya ke `data/model_terlatih.joblib`. Aplikasi (`app.py`) HANYA memuat file itu untuk memprediksi — tidak pernah melatih apa pun sendiri, termasuk saat "Update map".

File model **disertakan** di paket (sudah dilatih sebelumnya). Kalau kamu mengganti `merged_final.csv` dengan dataset baru, jalankan ulang `python latih_model_awal.py` supaya model dilatih ulang dari data baru — kalau tidak, model lama akan terus dipakai. **Setelah training selesai, `merged_final.csv` boleh dihapus** dari paket yang di-deploy untuk memperkecil ukurannya; `app.py` tidak membutuhkannya lagi (lihat catatan arsitektur "train once, predict via API" di `core/dataset.py`).

---

## Pembaruan v13: integrasi API (Alur B) + selalu periode terbaru

### Perubahan utama

1. **Tidak ada lagi pilihan periode / mode 16-32 hari.** Aplikasi selalu
   menampilkan prediksi untuk **periode NDVI terbaru** yang tersedia.
2. **Tombol "Perbarui peta" terintegrasi dengan API** (opsional, lewat
   centang "Tarik data terbaru dari API"):
   - Cek `/dates` NDVI. Kalau ada periode baru yang tertinggal (mulai dari
     `config.TANGGAL_AWAL_CEK_API` = `2025-12-19`), tarik NDVI + iklim +
     hotspot.
   - Periode yang **outcome-nya (hotspot periode berikutnya) sudah lengkap**
     -> disimpan sebagai baris latih ke `data/dataset_tambahan_api.csv`
     (file TERPISAH; `merged_final.csv` tidak pernah disentuh).
   - Periode **NDVI terbaru** (outcome belum tentu lengkap) -> dipakai untuk
     prediksi/tampilan peta saja, TIDAK disimpan ke dataset latih.
   - Kalau tidak ada periode baru -> tidak hit API, cukup refresh.
3. **Retrain HANYA lewat skrip terpisah** (`python latih_model_awal.py`, dijalankan manual & offline dari `merged_final.csv`). Tombol "Retrain model" di aplikasi sudah DIHAPUS -- menambah baris latih baru lewat API ("Update map") tidak pernah otomatis melatih ulang model; `app.py` cuma memuat model tersimpan untuk memprediksi.

### File baru

- `core/live_update.py` — orkestrator Alur B (kalender periode, cek
  ketertinggalan, ambil 3 sumber API, gabung ke grid, simpan terpisah).
- `core/iklim_api.py` — DIPERBAIKI: ambil 24 jam (bukan 1), chunk <=5 hari
  per bulan (hindari cost limit CDS), grid native + interpolasi lokal ke
  titik grid 5km. Fungsi utama `ambil_iklim_periode(mulai, akhir)`.
- `core/ndvi_api.py` — dari kode Anda; `live_update` memakai
  `get_latest_dates`, `fetch_subset`, `subset_to_grid`, `block_downsample`,
  `GRID_POINTS`, `REFERENCE_POINT`.

### Bounding box (konsisten di semua sumber)

`config.py`: `WEST, SOUTH, EAST, NORTH = 114.40, -23.90, 129.05, -19.45`
dipakai FIRMS (`BBOX_STR`) dan ERA5 (`iklim_api.AREA`). NDVI memakai 15
tile `GRID_POINTS` yang menutupi area yang sama.

### Fitur statis untuk baris API

`slope_mean, aspect_mean, hillshade_mean, road_distance, townsite_distance,
locallity_distance` diambil dari `data/grid_ori.csv` yang sama untuk semua
periode (termasuk periode API), karena nilainya praktis tidak berubah antar
waktu.

### Yang perlu disiapkan sebelum pakai API

- **API key NASA FIRMS**: set environment variable `NASA_FIRMS_KEY`
  (default hardcoded di config sebaiknya diganti/dicabut).
- **CDS API key** (ERA5): buat file `~/.cdsapirc`. Lihat
  https://cds.climate.copernicus.eu/how-to-api
- Install dependency tambahan: `pip install cdsapi xarray netCDF4 scipy`

### Catatan sumber hotspot (perlu diperhatikan)

`config.SUMBER_DEFAULT = "VIIRS_SNPP_NRT"` hanya menyimpan ~2 bulan
terakhir. Untuk periode outcome yang lebih lama dari itu, FIRMS NRT tidak
punya datanya -> perlu sumber Standard Processing (mis. `VIIRS_SNPP_SP`)
atau arsip. Untuk sekarang, karena backlog biasanya diproses tak lama
setelah NDVI terbit (yang lag-nya ~1-2 bulan), NRT umumnya masih cukup —
tapi kalau backlog sangat panjang, pertimbangkan menambah logika pemilihan
sumber otomatis berdasarkan umur periode di `live_update._hotspot_periode_
ke_grid()`.
