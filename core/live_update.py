"""Alur B: pembaruan dataset lewat API (NDVI + iklim + hotspot).

Dipanggil saat user klik "Perbarui peta". Alurnya:

  1. Baca tanggal periode terakhir yang ada di dataset lokal (baseline
     merged_final.csv + dataset tambahan API).
  2. Ambil daftar SELURUH periode NDVI yang tersedia dari API MODIS
     (endpoint /dates, TANPA dibatasi n periode terakhir) -> dipakai untuk
     menentukan periode NDVI TERBARU yang tersedia (bukan panggilan API
     mahal, cuma daftar tanggal).
  3. HANYA proses periode NDVI TERBARU itu -- walau dataset lokal
     tertinggal berbulan-bulan, periode-periode di antaranya SENGAJA
     DILEWATI (tidak ditarik/disimpan sama sekali). Ambil NDVI, ambil
     iklim ERA5, ambil hotspot NASA FIRMS (periode outcome, kalau sudah
     lewat), merge dengan grid dasar (skema kolom persis merged_final.csv),
     prediksi memakai model tersimpan (load + predict_proba SAJA — TIDAK
     ADA fit/retrain di alur ini), lalu simpan ke dataset tambahan
     (cfg.FILE_DATASET_TAMBAHAN). Trade-off yang disengaja: mengejar semua
     periode tertinggal satu per satu bisa sangat lambat (NDVI+ERA5+FIRMS
     untuk seluruh grid, per periode); melompat ke yang terbaru membuat
     "Perbarui Peta" tetap cepat, dengan konsekuensi periode yang dilewati
     tidak pernah masuk data latih.
  4. Kalau outcome periode terbaru itu belum lewat, tetap disimpan ke
     dataset tambahan (label fire_occurred/hotspot_count/max_frp dibiarkan
     kosong dulu) dan dipakai untuk prediksi/tampilan peta. Label kosong itu
     dilengkapi otomatis pada pembaruan berikutnya begitu periode
     outcome-nya lewat (lihat lengkapi_label_tertunda). Baris tanpa label
     otomatis DILEWATI saat retrain.
  5. Kalau tidak ada periode yang lebih baru dari dataset lokal, tidak hit
     API data sama sekali dan user diberi tahu dataset sudah paling baru.

Baseline merged_final.csv TIDAK PERNAH disentuh; semua hasil API masuk ke
file dataset tambahan (append kalau sudah ada, buat baru kalau belum).

Label fire_occurred memakai semantik yang sama dengan merged_final.csv:
digeser 1 periode ke depan (kondisi periode N -> hotspot periode N+1),
supaya struktur & makna dataset tetap konsisten.

Fitur STATIS (slope/aspect/dll) untuk baris baru diambil dari grid QGIS
yang sama (data/grid_ori.csv) -- nilainya dianggap tidak berubah antar
periode. Kolom yang disimpan mengikuti cfg.KOLOM_TERRAIN_MENTAH (skema
fisik grid_ori.csv/merged_final.csv), bukan cfg.FITUR_STATIS (pilihan
fitur pemodelan yang bisa berisi kolom turunan seperti aspect_sin/
aspect_cos -- lihat core.grid.tambah_aspect_turunan).

CATATAN: modul ini butuh internet (ORNL, CDS, FIRMS). Tidak bisa dites di
sandbox tanpa jaringan; jalankan di komputer sendiri.
"""

import os
from datetime import date, timedelta

import numpy as np
import pandas as pd

import config as cfg
from core import grid as mod_grid
from core import nasa as mod_nasa

# ---------------------------------------------------------------------------
# Kalender periode komposit MOD13Q1 (DOY tetap tiap tahun)
# ---------------------------------------------------------------------------
_DOY_PERIODE = [1, 17, 33, 49, 65, 81, 97, 113, 129, 145, 161, 177,
                193, 209, 225, 241, 257, 273, 289, 305, 321, 337, 353]


def _periode_tahun(tahun: int) -> list[dict]:
    jan1 = date(tahun, 1, 1)
    akhir_tahun = date(tahun, 12, 31)
    hasil = []
    for i, doy in enumerate(_DOY_PERIODE):
        mulai = jan1 + timedelta(days=doy - 1)
        if i + 1 < len(_DOY_PERIODE):
            akhir = jan1 + timedelta(days=_DOY_PERIODE[i + 1] - 2)
        else:
            akhir = akhir_tahun
        hasil.append({"date": mulai.strftime("%Y-%m-%d"), "mulai": mulai, "akhir": akhir})
    return hasil


def periode_setelah(tanggal_mulai_iso: str) -> dict:
    """Periode setelah periode yang mulai di tanggal_mulai_iso (lintas tahun OK)."""
    mulai = date.fromisoformat(tanggal_mulai_iso)
    tahun_ini = _periode_tahun(mulai.year)
    idx = next((i for i, p in enumerate(tahun_ini) if p["mulai"] == mulai), None)
    if idx is None:
        raise ValueError(f"{tanggal_mulai_iso} is not a valid MOD13Q1 period start date")
    if idx + 1 < len(tahun_ini):
        return tahun_ini[idx + 1]
    return _periode_tahun(mulai.year + 1)[0]


def _periode_dari_tanggal(tanggal_iso: str) -> dict:
    """Cari objek periode {date,mulai,akhir} dari tanggal awalnya."""
    d = date.fromisoformat(tanggal_iso)
    for p in _periode_tahun(d.year):
        if p["mulai"] == d:
            return p
    raise ValueError(f"{tanggal_iso} is not a valid period start date")


def calendar_ke_modis_date(tanggal_iso: str) -> str:
    """'2026-01-01' -> 'A2026001' (format modis_date untuk endpoint /subset)."""
    d = date.fromisoformat(tanggal_iso)
    doy = (d - date(d.year, 1, 1)).days + 1
    return f"A{d.year}{doy:03d}"


# ---------------------------------------------------------------------------
# Cek ketersediaan NDVI (hit /dates asli)
# ---------------------------------------------------------------------------
def ndvi_terbaru_tersedia() -> str | None:
    """Tanggal (calendar_date) NDVI TERBARU yang tersedia di NASA, atau None."""
    from core import ndvi_api
    dates = ndvi_api.get_latest_dates(
        ndvi_api.REFERENCE_POINT["lat"], ndvi_api.REFERENCE_POINT["lon"], n=1
    )
    if not dates:
        return None
    return dates[-1]["calendar_date"]


def set_tanggal_ndvi_tersedia() -> set[str]:
    """Kumpulan SEMUA calendar_date NDVI yang tersedia di API MODIS.

    Sengaja TIDAK dibatasi n periode terakhir: kalau dataset lokal
    tertinggal jauh (mis. lebih dari 6 periode), semua periode yang belum
    diproses tetap terdeteksi dan bisa dikejar berurutan.
    """
    from core import ndvi_api
    dates = ndvi_api.get_all_dates(
        ndvi_api.REFERENCE_POINT["lat"], ndvi_api.REFERENCE_POINT["lon"]
    )
    return {d["calendar_date"] for d in dates}


# ---------------------------------------------------------------------------
# Cek periode yang tertinggal
# ---------------------------------------------------------------------------
def cek_periode_tertinggal(
    periode_terakhir_dataset: str,
    tanggal_tersedia: set[str],
    tanggal_hari_ini: date | None = None,
) -> dict:
    """Menentukan periode mana yang perlu diproses.

    tanggal_tersedia harus berisi SEMUA calendar_date NDVI yang tersedia
    (set_tanggal_ndvi_tersedia). Fungsi ini HANYA memproses periode NDVI
    TERBARU yang tersedia -- kalaupun dataset lokal tertinggal jauh (mis.
    berbulan-bulan), periode-periode di antaranya SENGAJA DILEWATI, tidak
    ikut ditarik/disimpan. Ini trade-off yang disengaja: menarik & memproses
    tiap periode tertinggal satu per satu (NDVI+ERA5+FIRMS untuk seluruh
    grid) bisa sangat lambat kalau tertinggal banyak periode; melompat
    langsung ke yang terbaru membuat "Perbarui Peta" tetap cepat, dengan
    konsekuensi periode-periode yang dilewati itu tidak pernah masuk data
    latih (kecuali kamu retrain dari data lama yang sudah ada).

    Return dict:
      - "untuk_latih": list berisi paling banyak 1 periode (dict) -- periode
        TERBARU tadi, HANYA kalau outcome-nya (periode berikutnya) sudah
        lewat -> label lengkap.
      - "untuk_prediksi": periode NDVI terbaru tersedia (dict) -> dipakai
        tampilan peta (belum tentu outcome-nya lengkap).
      - "ada_yang_hit_api": bool -> apakah perlu hit API sama sekali.
    """
    tanggal_hari_ini = tanggal_hari_ini or date.today()
    jangkar = date.fromisoformat(cfg.TANGGAL_AWAL_CEK_API)

    # kandidat pertama = periode setelah periode terakhir dataset,
    # tapi tidak mundur dari jangkar
    kandidat = periode_setelah(periode_terakhir_dataset)
    if kandidat["mulai"] < jangkar:
        kandidat = _periode_dari_tanggal(cfg.TANGGAL_AWAL_CEK_API)

    # Jalan cepat: cuma cek keanggotaan set (tidak ada panggilan API di sini)
    # sampai ketemu periode TERBARU yang tersedia -- periode di antaranya
    # sengaja tidak dikumpulkan ke mana pun (lihat docstring di atas).
    periode_prediksi = None
    kursor = kandidat
    while kursor["date"] in tanggal_tersedia:
        periode_prediksi = kursor
        kursor = periode_setelah(kursor["date"])

    untuk_latih = []
    if periode_prediksi is not None:
        outcome = periode_setelah(periode_prediksi["date"])
        # baris latih hanya valid kalau outcome-nya sudah lewat (hotspot lengkap)
        if tanggal_hari_ini > outcome["akhir"]:
            untuk_latih.append({"fitur": periode_prediksi, "outcome": outcome})

    return {
        "untuk_latih": untuk_latih,
        "untuk_prediksi": periode_prediksi,
        "ada_yang_hit_api": periode_prediksi is not None,
    }


# ---------------------------------------------------------------------------
# Ambil NDVI 1 periode -> per titik grid target (nearest-neighbor)
# ---------------------------------------------------------------------------
def _ndvi_periode_ke_grid(tanggal_iso: str, grid_lokasi: pd.DataFrame) -> pd.DataFrame:
    """Ambil NDVI 1 periode dari ORNL, downsample 5km, cocokkan ke titik grid
    target (nearest-neighbor). Return DataFrame [cell_id, ndvi, match_distance_km]."""
    from scipy.spatial import cKDTree
    from core import ndvi_api

    modis_date = calendar_ke_modis_date(tanggal_iso)
    all_rows = []
    for tile in ndvi_api.GRID_POINTS:
        try:
            subset = ndvi_api.fetch_subset(tile["lat"], tile["lon"], modis_date, modis_date)
        except Exception:
            continue
        for _, g in ndvi_api.subset_to_grid(subset).items():
            ndvi_ds, lon_ds, lat_ds, n_valid = ndvi_api.block_downsample(
                g["ndvi"], g["lon"], g["lat"], g["cellsize"]
            )
            m = n_valid > 0
            rr, cc = np.where(m)
            for r, c in zip(rr, cc):
                all_rows.append((float(lon_ds[r, c]), float(lat_ds[r, c]), float(ndvi_ds[r, c])))

    if not all_rows:
        raise RuntimeError(f"NDVI for period {tanggal_iso} is empty across all tiles")

    ndvi_pts = pd.DataFrame(all_rows, columns=["longitude", "latitude", "ndvi"])
    # dedup overlap antar tile: bulatkan ke ~0.05 derajat
    ndvi_pts["lat_k"] = (ndvi_pts["latitude"] / 0.05).round() * 0.05
    ndvi_pts["lon_k"] = (ndvi_pts["longitude"] / 0.05).round() * 0.05
    ndvi_pts = (ndvi_pts.groupby(["lat_k", "lon_k"], as_index=False)
                .agg(longitude=("longitude", "mean"),
                     latitude=("latitude", "mean"),
                     ndvi=("ndvi", "mean")))

    # nearest-neighbor ke titik grid target (unit-sphere xyz biar akurat)
    def to_xyz(lat, lon):
        la, lo = np.radians(lat), np.radians(lon)
        return np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])

    tree = cKDTree(to_xyz(ndvi_pts["latitude"].values, ndvi_pts["longitude"].values))
    d, idx = tree.query(to_xyz(grid_lokasi["lat_c"].values, grid_lokasi["lon_c"].values), k=1)
    # jarak chord unit-sphere -> km (radius bumi 6371)
    match_km = 2 * 6371.0088 * np.arcsin(np.clip(d / 2, 0, 1))

    return pd.DataFrame({
        "cell_id": grid_lokasi["cell_id"].values,
        "ndvi": ndvi_pts["ndvi"].values[idx].round(4),
        "match_distance_km": np.round(match_km, 5),
    })


# ---------------------------------------------------------------------------
# Ambil iklim 1 periode -> per titik grid target (interpolasi linear lokal)
# ---------------------------------------------------------------------------
def _iklim_periode_ke_grid(mulai: date, akhir: date, grid_lokasi: pd.DataFrame) -> pd.DataFrame:
    """Ambil ERA5 periode, interpolasi ke titik grid target. Return
    [cell_id, temperature_mean_c, precipitation_total_mm, wind_speed_mean_ms,
     climate_match_distance_km]."""
    import xarray as xr
    from core import iklim_api

    ds = iklim_api.ambil_iklim_periode(mulai, akhir)  # native grid

    lon_t = xr.DataArray(grid_lokasi["lon_c"].values, dims="titik")
    lat_t = xr.DataArray(grid_lokasi["lat_c"].values, dims="titik")

    def interp(nama):
        # Interpolasi 2-D (longitude & latitude sekaligus pada satu dim "titik")
        # dirutekan xarray ke scipy.RegularGridInterpolator, yang HANYA menerima
        # fill_value=None (=> ekstrapolasi) atau angka -- BUKAN string
        # "extrapolate" (itu hanya valid untuk interp1d 1-D). Pusat sel ERA5
        # (~0.25 deg) berada sedikit di dalam bbox, jadi titik grid di tepi bisa
        # jatuh di luar domain; fill_value=None mengisinya lewat ekstrapolasi
        # alih-alih menghasilkan NaN. bounds_error=False untuk aman lintas versi.
        return ds[nama].interp(
            longitude=lon_t, latitude=lat_t, method="linear",
            kwargs={"fill_value": None, "bounds_error": False},
        ).values

    suhu = interp("temperature_mean_c")
    # curah hujan & angin tidak boleh negatif -- ekstrapolasi tepi bisa
    # sedikit menembus nol, jadi dijepit ke >= 0.
    hujan = np.clip(interp("precipitation_total_mm"), 0.0, None)
    angin = np.clip(interp("wind_speed_mean_ms"), 0.0, None)

    return pd.DataFrame({
        "cell_id": grid_lokasi["cell_id"].values,
        "temperature_mean_c": np.round(suhu, 4),
        "precipitation_total_mm": np.round(hujan, 4),
        "wind_speed_mean_ms": np.round(angin, 4),
        "climate_match_distance_km": 0.0,  # interpolasi, bukan nearest -> 0
    })


# ---------------------------------------------------------------------------
# Ambil hotspot 1 periode outcome -> label per titik grid target (radius 5km)
# ---------------------------------------------------------------------------
def _hotspot_periode_ke_grid(mulai: date, akhir: date, grid_lokasi: pd.DataFrame) -> pd.DataFrame:
    """Ambil hotspot FIRMS periode outcome, hitung label per sel (radius 5km).
    Return [cell_id, fire_occurred, hotspot_count, max_frp]."""
    from sklearn.neighbors import BallTree

    df_hot = mod_nasa.ambil_hotspot_rentang(
        cfg.NASA_API_KEY, str(mulai), str(akhir),
        sumber=cfg.SUMBER_DEFAULT, bbox=cfg.BBOX_STR,
    )
    # buang sumber panas statis (gas flare/tambang) -> sisakan kebakaran
    if not df_hot.empty:
        df_hot, _ = mod_nasa.saring_sumber_statis(df_hot)

    n = len(grid_lokasi)
    fire = np.zeros(n, dtype=int)
    count = np.zeros(n, dtype=int)
    frp = np.full(n, np.nan)

    if df_hot is not None and not df_hot.empty and "latitude" in df_hot.columns:
        hot_rad = np.radians(df_hot[["latitude", "longitude"]].values)
        tree = BallTree(hot_rad, metric="haversine")
        grid_rad = np.radians(grid_lokasi[["lat_c", "lon_c"]].values)
        radius = cfg.RADIUS_HOTSPOT_KM / 6371.0088
        idx_list = tree.query_radius(grid_rad, r=radius)
        frp_vals = df_hot["frp"].values if "frp" in df_hot.columns else np.zeros(len(df_hot))
        for i, idx in enumerate(idx_list):
            if len(idx) > 0:
                fire[i] = 1
                count[i] = len(idx)
                if len(frp_vals):
                    frp[i] = np.nanmax(frp_vals[idx])

    return pd.DataFrame({
        "cell_id": grid_lokasi["cell_id"].values,
        "fire_occurred": fire,
        "hotspot_count": count,
        "max_frp": np.round(frp, 2),
    })


# ---------------------------------------------------------------------------
# Rakit 1 baris-periode lengkap (fitur statis + NDVI + iklim + label)
# ---------------------------------------------------------------------------
def _rakit_baris_periode(
    tanggal_fitur: str,
    grid_lokasi: pd.DataFrame,
    ndvi_df: pd.DataFrame,
    iklim_df: pd.DataFrame,
    label_df: pd.DataFrame | None,
) -> pd.DataFrame:
    """Gabung semua jadi baris dengan skema PERSIS seperti merged_final.csv.

    Sengaja pakai cfg.KOLOM_TERRAIN_MENTAH (bukan cfg.FITUR_STATIS) untuk
    kolom statis -- KOLOM_TERRAIN_MENTAH adalah skema fisik grid_ori.csv /
    merged_final.csv yang tidak berubah, sedangkan FITUR_STATIS adalah
    pilihan fitur pemodelan yang bisa berisi aspect_sin/aspect_cos (kolom
    turunan, tidak pernah disimpan mentah -- lihat core.grid.
    tambah_aspect_turunan). Kalau di sini dipakai FITUR_STATIS langsung,
    baris API bisa kehilangan aspect_mean atau menyimpan aspect_sin/cos
    mentah, dan skemanya tidak lagi persis sama dengan merged_final.csv.
    """
    statis_cols = cfg.KOLOM_TERRAIN_MENTAH
    base = grid_lokasi[["cell_id", "lon_c", "lat_c"] + statis_cols].copy()
    base = base.rename(columns={"lon_c": "longitude", "lat_c": "latitude"})
    base["date"] = tanggal_fitur

    out = (base
           .merge(ndvi_df, on="cell_id", how="left")
           .merge(iklim_df, on="cell_id", how="left"))

    if label_df is not None:
        out = out.merge(label_df, on="cell_id", how="left")
    else:
        out["fire_occurred"] = np.nan
        out["hotspot_count"] = np.nan
        out["max_frp"] = np.nan

    urutan = (statis_cols + ["longitude", "latitude", "date", "ndvi", "match_distance_km",
              "climate_match_distance_km", "temperature_mean_c",
              "precipitation_total_mm", "wind_speed_mean_ms",
              "fire_occurred", "hotspot_count", "max_frp"])
    urutan = [c for c in urutan if c in out.columns]
    return out[urutan].drop(columns=["cell_id"], errors="ignore")


# ---------------------------------------------------------------------------
# Melengkapi label periode yang tersimpan sebelum outcome-nya lengkap
# ---------------------------------------------------------------------------
def lengkapi_label_tertunda(tanggal_hari_ini: date | None = None, progress_cb=None) -> int:
    """Mengisi label kosong di dataset tambahan begitu periode outcome-nya lewat.

    Periode NDVI terbaru ikut disimpan ke dataset tambahan walau labelnya
    (hotspot periode berikutnya) belum bisa dihitung — kolom fire_occurred,
    hotspot_count, max_frp dibiarkan kosong. Fungsi ini mengecek baris-baris
    kosong tersebut; kalau periode outcome-nya kini sudah lewat, hotspot
    FIRMS untuk periode outcome ditarik dan labelnya diisi, sehingga baris
    itu ikut terpakai saat retrain berikutnya.

    Mengembalikan jumlah periode yang labelnya berhasil dilengkapi.
    """
    cb = progress_cb or (lambda pesan, frac=None: None)
    tanggal_hari_ini = tanggal_hari_ini or date.today()

    if not os.path.exists(cfg.FILE_DATASET_TAMBAHAN):
        return 0
    df = pd.read_csv(cfg.FILE_DATASET_TAMBAHAN)
    if df.empty or "fire_occurred" not in df.columns:
        return 0

    tanggal_kosong = sorted(df.loc[df["fire_occurred"].isna(), "date"].astype(str).unique())
    n_dilengkapi = 0
    for t in tanggal_kosong:
        try:
            outcome = periode_setelah(t)
        except ValueError:
            continue  # tanggal tidak valid sebagai awal periode -> lewati
        if tanggal_hari_ini <= outcome["akhir"]:
            continue  # outcome belum lengkap, coba lagi di pembaruan berikutnya

        cb("Updating pending labels...")
        mask = (df["date"].astype(str) == t) & (df["fire_occurred"].isna())
        sub = df.loc[mask]
        lokasi = pd.DataFrame({
            "cell_id": mod_grid.cell_id_dari_lonlat(sub["longitude"], sub["latitude"]),
            "lon_c": sub["longitude"].values,
            "lat_c": sub["latitude"].values,
        })
        label_df = _hotspot_periode_ke_grid(outcome["mulai"], outcome["akhir"], lokasi)
        df.loc[mask, ["fire_occurred", "hotspot_count", "max_frp"]] = (
            label_df[["fire_occurred", "hotspot_count", "max_frp"]].to_numpy()
        )
        n_dilengkapi += 1

    if n_dilengkapi:
        df.to_csv(cfg.FILE_DATASET_TAMBAHAN, index=False)
    return n_dilengkapi


# ---------------------------------------------------------------------------
# Orkestrasi utama
# ---------------------------------------------------------------------------
def perbarui_via_api(
    periode_terakhir_dataset: str,
    tanggal_hari_ini: date | None = None,
    progress_cb=None,
) -> dict:
    """Alur B lengkap (dipanggil tombol "Perbarui peta"). Return ringkasan dict:
      {"hit_api": bool, "n_periode_latih": int, "n_label_dilengkapi": int,
       "periode_prediksi": str|None, "baris_prediksi": DataFrame|None,
       "pesan": str}

    - Daftar SEMUA periode NDVI diambil dari API MODIS (murah, cuma daftar
      tanggal), lalu HANYA periode TERBARU yang tersedia yang diproses
      (NDVI -> ERA5 -> FIRMS -> merge -> prediksi -> simpan) -- periode
      tertinggal di antaranya, kalau ada, sengaja dilewati (lihat
      cek_periode_tertinggal) supaya update tetap cepat.
    - Model HANYA di-load & predict_proba (tidak pernah fit/retrain di sini).
    - Periode yang diproses disimpan ke cfg.FILE_DATASET_TAMBAHAN; baseline
      merged_final.csv tidak disentuh.
    - Kalau tidak ada periode lebih baru: tidak hit API data, pesan
      "dataset sudah paling baru".

    progress_cb: callable(pesan: str, frac: float | None) opsional untuk
    menampilkan kemajuan di UI.
    """
    cb = progress_cb or (lambda pesan, frac=None: None)
    tanggal_hari_ini = tanggal_hari_ini or date.today()

    cb("Checking for new NDVI periods...", 0.02)
    tanggal_tersedia = set_tanggal_ndvi_tersedia()

    # Lengkapi dulu label periode lama yang masih kosong (outcome kini lewat)
    n_label = lengkapi_label_tertunda(tanggal_hari_ini, progress_cb=cb)

    cb("Looking for a newer period...", 0.05)
    status = cek_periode_tertinggal(periode_terakhir_dataset, tanggal_tersedia, tanggal_hari_ini)

    if not status["ada_yang_hit_api"]:
        if n_label > 0:
            return {
                "hit_api": True,
                "n_periode_latih": 0,
                "n_label_dilengkapi": n_label,
                "periode_prediksi": None,
                "baris_prediksi": None,
                "pesan": "No newer period available. Pending labels were completed.",
            }
        return {
            "hit_api": False,
            "n_periode_latih": 0,
            "n_label_dilengkapi": 0,
            "periode_prediksi": None,
            "baris_prediksi": None,
            "pesan": "Dataset is already up to date.",
        }

    grid_lokasi = mod_grid.muat_grid_statis()

    # Model dimuat SEKALI untuk prediksi tiap periode (load + predict saja;
    # TIDAK ADA fit/retrain di alur Perbarui Peta).
    from core import model as mod_model
    pipa, _info_model = mod_model.muat_model_untuk_prediksi()
    if pipa is None:
        cb("Saved model could not be loaded — data will still be fetched, "
           "but without predictions.", None)

    p_pred = status["untuk_prediksi"]
    daftar_proses = [
        {"fitur": item["fitur"], "outcome": item["outcome"], "label_lengkap": True}
        for item in status["untuk_latih"]
    ]
    # Periode terbaru yang outcome-nya belum lengkap ikut diproses & disimpan
    # (label dikosongkan; dilengkapi otomatis di pembaruan berikutnya).
    if all(p["fitur"]["date"] != p_pred["date"] for p in daftar_proses):
        daftar_proses.append({"fitur": p_pred, "outcome": None, "label_lengkap": False})

    n_proses = len(daftar_proses)
    cb("Fetching latest period...", 0.08)

    baris_per_tanggal: dict[str, pd.DataFrame] = {}
    n_baris_latih = 0
    for i, item in enumerate(daftar_proses):
        p_fitur = item["fitur"]
        t = p_fitur["date"]
        frac_awal = 0.1 + 0.85 * i / n_proses
        langkah = 0.85 / n_proses

        cb("Fetching NDVI...", frac_awal)
        ndvi_df = _ndvi_periode_ke_grid(t, grid_lokasi)

        cb("Fetching climate data...", frac_awal + 0.35 * langkah)
        iklim_df = _iklim_periode_ke_grid(p_fitur["mulai"], p_fitur["akhir"], grid_lokasi)

        if item["label_lengkap"]:
            p_out = item["outcome"]
            cb("Fetching hotspot data...", frac_awal + 0.7 * langkah)
            label_df = _hotspot_periode_ke_grid(p_out["mulai"], p_out["akhir"], grid_lokasi)
        else:
            cb("Outcome not yet available — label left pending.",
               frac_awal + 0.7 * langkah)
            label_df = None

        baris = _rakit_baris_periode(t, grid_lokasi, ndvi_df, iklim_df, label_df)

        # Prediksi periode ini memakai model tersimpan (predict_proba saja).
        # baris disimpan APA ADANYA (skema persis merged_final.csv, hanya
        # aspect_mean); aspect_sin/aspect_cos diturunkan di sini HANYA untuk
        # keperluan prediksi, tidak ikut ditulis ke dataset_tambahan_api.csv.
        # fitur=_info_model["fitur"] -> selalu daftar fitur ASLI saat model
        # ini dilatih (bukan cfg.FITUR yang mungkin sudah berubah di config.py
        # sejak model terakhir dilatih ulang), supaya jumlah kolom X selalu
        # cocok dengan yang diharapkan StandardScaler/LogisticRegression.
        if pipa is not None:
            baris_utk_prediksi = mod_grid.tambah_aspect_turunan(baris)
            prediksi = mod_model.prediksi_periode(
                pipa, baris_utk_prediksi, fitur=_info_model.get("fitur")
            )
            cb("Running prediction...", frac_awal + 0.85 * langkah)

        simpan_dataset_tambahan(baris)
        baris_per_tanggal[t] = baris
        if item["label_lengkap"]:
            n_baris_latih += len(baris)
        cb("Saving...", frac_awal + langkah)

    baris_prediksi = baris_per_tanggal[p_pred["date"]]
    n_latih = len(status["untuk_latih"])

    cb("Done.", 1.0)
    return {
        "hit_api": True,
        "n_periode_latih": n_latih,
        "n_baris_latih": n_baris_latih,
        "n_label_dilengkapi": n_label,
        "periode_prediksi": p_pred["date"],
        "baris_prediksi": baris_prediksi,
        "pesan": "Update complete — showing the latest available period.",
    }


def simpan_dataset_tambahan(baris_baru: pd.DataFrame) -> str:
    """Append baris ke file dataset tambahan (buat baru kalau belum ada).

    Dedup by longitude+latitude+date dengan keep='last': kalau periode yang
    sama diproses ulang (mis. sebelumnya tersimpan tanpa label), baris paling
    baru yang menang. Baseline merged_final.csv TIDAK pernah disentuh.
    """
    if os.path.exists(cfg.FILE_DATASET_TAMBAHAN):
        lama = pd.read_csv(cfg.FILE_DATASET_TAMBAHAN)
        gabung = pd.concat([lama, baris_baru], ignore_index=True)
    else:
        gabung = baris_baru.copy()
    gabung = gabung.drop_duplicates(subset=["longitude", "latitude", "date"], keep="last")
    gabung.to_csv(cfg.FILE_DATASET_TAMBAHAN, index=False)
    return cfg.FILE_DATASET_TAMBAHAN
