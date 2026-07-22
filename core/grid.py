"""Pengelolaan grid statis (variabel independen) hasil preprocessing QGIS.

File data/grid_ori.csv adalah hasil ekspor QGIS: fishnet 5 km x 5 km yang
dibuat pada CRS terproyeksi (WGS 84 / UTM zone 50S, EPSG:32750), dipotong
mengikuti batas wilayah Pilbara, lalu tiap sel diisi zonal statistics
(slope, aspect, hillshade) dan jarak (jalan, townsite, locality). Yang
diekspor adalah TITIK TENGAH sel dalam lon/lat, bukan kotak sel.

Konsekuensinya kolom longitude/latitude TIDAK berada pada kisi derajat yang
beraturan: 5 km di lapangan bukan jumlah derajat yang tetap, dan sumbu grid
UTM sedikit miring terhadap arah utara sejati. Modul ini karena itu bekerja
di CRS asli grid:

1. titik tengah diproyeksikan balik ke EPSG:32750,
2. posisinya di-snap ke kisi 5 km untuk mendapat indeks baris/kolom (i, j)
   dan cell_id yang stabil,
3. kotak sel dibentuk di UTM (sisi tepat 5.000 m) lalu keempat sudutnya
   diproyeksikan ke lon/lat, sehingga sel bertetangga berbagi sudut yang
   persis sama dan bisa digabung/dipotong tanpa celah.

Titik hotspot NASA dipetakan ke sel lewat jalur yang sama (lon/lat -> UTM ->
indeks kisi), jadi pelabelan dan geometri selalu konsisten.
"""

import functools
import json
import os

import numpy as np
import pandas as pd

import config as cfg

# Kolom yang wajib ada di CSV hasil ekspor QGIS.
KOLOM_WAJIB = ["longitude", "latitude"]

# Titik jangkar kisi (offset x, y di CRS grid) — dideteksi dari data.
_JANGKAR: tuple[float, float] | None = None


# --------------------------------------------------------------------------
# Proyeksi
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _pengubah():
    """Menyiapkan pengubah koordinat lon/lat <-> CRS grid (sekali saja)."""
    from pyproj import Transformer

    ke_grid = Transformer.from_crs("EPSG:4326", cfg.CRS_GRID, always_xy=True)
    ke_geo = Transformer.from_crs(cfg.CRS_GRID, "EPSG:4326", always_xy=True)
    return ke_grid, ke_geo


def ke_koordinat_grid(lon, lat):
    """lon/lat (derajat) -> x/y (meter) pada CRS grid."""
    ke_grid, _ = _pengubah()
    return ke_grid.transform(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))


def ke_lonlat(x, y):
    """x/y (meter) pada CRS grid -> lon/lat (derajat)."""
    _, ke_geo = _pengubah()
    return ke_geo.transform(np.asarray(x, dtype=float), np.asarray(y, dtype=float))


# --------------------------------------------------------------------------
# Deteksi kisi
# --------------------------------------------------------------------------
def _jangkar_satu_sumbu(nilai: np.ndarray, langkah: float) -> float:
    """Mencari offset kisi pada satu sumbu: sisa bagi mana (0..langkah) yang
    dipakai berulang oleh titik tengah sel.

    Dipakai median melingkar supaya tahan terhadap dua hal: (a) sel tepi yang
    terpotong batas wilayah — titik tengahnya bergeser dari kisi, dan (b)
    kemungkinan offset kebetulan jatuh dekat 0 atau `langkah`, yang membuat
    nilainya terbelah ke dua ujung sehingga median biasa meleset ke tengah.
    """
    sisa = np.asarray(nilai, dtype=float) % langkah
    sudut = 2 * np.pi * sisa / langkah
    acuan = np.angle(np.exp(1j * sudut).mean()) / (2 * np.pi) * langkah
    # geser semua sisa ke jendela +-langkah/2 di sekitar acuan, lalu median
    selisih = (sisa - acuan + langkah / 2) % langkah - langkah / 2
    return float((acuan + np.median(selisih)) % langkah)


def _jangkar() -> tuple[float, float]:
    """Titik jangkar kisi; grid dimuat lebih dulu bila perlu."""
    if _JANGKAR is None:
        _grid_terproses()
    return _JANGKAR  # type: ignore[return-value]


def indeks_sel(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Mengembalikan indeks kisi (i, j) untuk sembarang titik lon/lat.

    i = indeks baris (arah utara), j = indeks kolom (arah timur), dihitung
    terhadap jangkar kisi yang sama dengan grid statis. Inilah cara titik
    hotspot dijodohkan ke sel grid.
    """
    langkah = float(cfg.RESOLUSI_M)
    off_x, off_y = _jangkar()
    x, y = ke_koordinat_grid(lon, lat)
    j = np.rint((np.asarray(x) - off_x) / langkah).astype(int)
    i = np.rint((np.asarray(y) - off_y) / langkah).astype(int)
    return i, j


def cell_id_dari_indeks(i, j) -> np.ndarray:
    i = np.asarray(i).astype(int).astype(str)
    j = np.asarray(j).astype(int).astype(str)
    return np.char.add(np.char.add(np.char.add("c", i), "_"), j)


def cell_id_dari_lonlat(lon, lat) -> np.ndarray:
    """Jalan pintas: lon/lat -> cell_id."""
    return cell_id_dari_indeks(*indeks_sel(lon, lat))


# --------------------------------------------------------------------------
# Pemuatan grid
# --------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def _grid_terproses() -> pd.DataFrame:
    """Membaca CSV QGIS sekali, lalu menambahkan indeks kisi dan cell_id."""
    global _JANGKAR

    if not os.path.exists(cfg.FILE_GRID_STATIS):
        raise FileNotFoundError(
            f"Static grid not found: {cfg.FILE_GRID_STATIS}. "
            "Export the QGIS-preprocessed grid to that location "
            "(minimum columns: longitude, latitude + independent variables)."
        )

    df = pd.read_csv(cfg.FILE_GRID_STATIS)
    kurang = [k for k in KOLOM_WAJIB if k not in df.columns]
    if kurang:
        raise ValueError(f"Required columns missing from {cfg.FILE_GRID_STATIS}: {kurang}")

    langkah = float(cfg.RESOLUSI_M)
    x, y = ke_koordinat_grid(df["longitude"], df["latitude"])
    off_x = _jangkar_satu_sumbu(x, langkah)
    off_y = _jangkar_satu_sumbu(y, langkah)
    _JANGKAR = (off_x, off_y)

    df = df.copy()
    df["i_sel"] = np.rint((y - off_y) / langkah).astype(int)
    df["j_sel"] = np.rint((x - off_x) / langkah).astype(int)
    df["cell_id"] = cell_id_dari_indeks(df["i_sel"], df["j_sel"])

    # Sel tepi yang terpotong batas wilayah kadang diekspor QGIS sebagai
    # beberapa pecahan (multipart), sehingga beberapa baris jatuh ke sel kisi
    # yang sama. Digabung menjadi satu baris (rata-rata) agar 1 sel = 1 baris.
    if df["cell_id"].duplicated().any():
        df = df.groupby("cell_id", as_index=False).mean(numeric_only=True)
        df["i_sel"] = df["i_sel"].round().astype(int)
        df["j_sel"] = df["j_sel"].round().astype(int)

    # Titik tengah sel menurut kisi (bukan centroid poligon yang terpotong),
    # supaya label peta dan tabel hasil konsisten dengan geometri sel.
    x_c = off_x + df["j_sel"].to_numpy() * langkah
    y_c = off_y + df["i_sel"].to_numpy() * langkah
    lon_c, lat_c = ke_lonlat(x_c, y_c)
    df["lon_c"] = np.round(lon_c, 5)
    df["lat_c"] = np.round(lat_c, 5)

    # Aspect adalah variabel melingkar (0 dan 360 derajat = arah yang sama),
    # jadi kurang layak dipakai mentah pada regresi logistik. Dua kolom
    # turunan berikut disediakan sebagai penggantinya bila ingin dipakai:
    # tinggal tukar "aspect_mean" dengan keduanya di daftar FITUR_STATIS
    # (config.py) -- lihat tambah_aspect_turunan() di bawah.
    df = tambah_aspect_turunan(df)

    return df.reset_index(drop=True)


def tambah_aspect_turunan(df: pd.DataFrame) -> pd.DataFrame:
    """Menambah kolom aspect_sin/aspect_cos dari aspect_mean (kalau ada).

    Dipakai di sini (grid statis, untuk prediksi/live-update) DAN di
    core/dataset.py (untuk dataset latih gabungan) -- satu formula, satu
    tempat, supaya konsisten di mana pun. aspect_mean TETAP kolom yang
    disimpan mentah di grid_ori.csv / merged_final.csv / dataset_tambahan_
    api.csv; aspect_sin/aspect_cos SELALU diturunkan saat dipakai, tidak
    pernah ditulis ke file -- jadi menukar "aspect_mean" <-> "aspect_sin"+
    "aspect_cos" di FITUR_STATIS (config.py) tidak perlu menarik ulang data
    API atau mengubah skema CSV mana pun.
    """
    if "aspect_mean" not in df.columns:
        return df
    df = df.copy()
    sudut = np.radians(df["aspect_mean"].to_numpy(dtype=float))
    df["aspect_sin"] = np.round(np.sin(sudut), 4)
    df["aspect_cos"] = np.round(np.cos(sudut), 4)
    return df


def muat_grid_statis() -> pd.DataFrame:
    """Memuat grid statis hasil preprocessing QGIS (data/grid_ori.csv)."""
    return _grid_terproses().copy()


def ringkas_grid() -> dict:
    """Info singkat grid untuk ditampilkan/di-log (jumlah sel, kisi, luas)."""
    df = _grid_terproses()
    off_x, off_y = _jangkar()
    sisi_km = float(cfg.RESOLUSI_M) / 1000.0
    return {
        "n_sel": len(df),
        "crs": cfg.CRS_GRID,
        "resolusi_m": cfg.RESOLUSI_M,
        "luas_sel_km2": round(sisi_km**2, 3),
        "jangkar": (round(off_x, 2), round(off_y, 2)),
        "baris": int(df["i_sel"].max() - df["i_sel"].min() + 1),
        "kolom": int(df["j_sel"].max() - df["j_sel"].min() + 1),
    }


# --------------------------------------------------------------------------
# Geometri sel
# --------------------------------------------------------------------------
def poligon_sel(df: pd.DataFrame) -> list:
    """Membentuk poligon tiap sel (urutannya mengikuti baris df).

    Kotak dibuat di CRS grid dengan sisi tepat RESOLUSI_M, lalu keempat
    sudutnya diproyeksikan ke lon/lat. Karena sudut dihitung dari indeks
    kisi, sel bertetangga berbagi koordinat sudut yang identik — penting
    supaya penggabungan poligon kawasan tidak menyisakan celah maupun
    tumpang tindih.
    """
    from shapely.geometry import Polygon

    langkah = float(cfg.RESOLUSI_M)
    off_x, off_y = _jangkar()
    setengah = langkah / 2

    x_c = off_x + df["j_sel"].to_numpy(dtype=float) * langkah
    y_c = off_y + df["i_sel"].to_numpy(dtype=float) * langkah
    geser_x = np.array([-setengah, setengah, setengah, -setengah])
    geser_y = np.array([-setengah, -setengah, setengah, setengah])

    xs = x_c[:, None] + geser_x[None, :]
    ys = y_c[:, None] + geser_y[None, :]
    lon, lat = ke_lonlat(xs.ravel(), ys.ravel())
    lon = np.asarray(lon).reshape(xs.shape)
    lat = np.asarray(lat).reshape(ys.shape)
    return [Polygon(zip(lon[k], lat[k])) for k in range(len(df))]


def muat_daratan():
    """Memuat poligon batas daratan (data/pilbara_daratan.geojson).

    Grid dari QGIS sudah dipotong mengikuti batas wilayah, jadi berkas ini
    dipakai untuk merapikan tampilan: sel di tepi pantai digambar terpotong
    mengikuti garis pantai, bukan sebagai kotak penuh.
    Mengembalikan None kalau file tidak ada (peta tampil kotak penuh).
    """
    path = os.path.join(cfg.DIR_DATA, "pilbara_daratan.geojson")
    if not os.path.exists(path):
        return None
    from shapely.geometry import shape
    from shapely.ops import unary_union

    with open(path) as f:
        gj = json.load(f)
    return unary_union([shape(ft["geometry"]) for ft in gj["features"]])


def tambah_fraksi_darat(df: pd.DataFrame, batas) -> pd.DataFrame:
    """Menambahkan kolom fraksi_darat (0-1): porsi sel yang berupa daratan."""
    from shapely.prepared import prep

    siap = prep(batas)
    fraksi = []
    for sel in poligon_sel(df):
        if not siap.intersects(sel):
            fraksi.append(0.0)
        elif siap.contains(sel):
            fraksi.append(1.0)
        else:
            fraksi.append(sel.intersection(batas).area / sel.area)
    out = df.copy()
    out["fraksi_darat"] = np.round(fraksi, 3)
    return out


def grid_ke_geojson(df: pd.DataFrame, batas=None) -> dict:
    """Mengubah grid menjadi GeoJSON; bila `batas` diberikan, geometri tiap
    sel dipotong mengikuti daratan sehingga peta mengikuti garis pantai."""
    from shapely.geometry import mapping
    from shapely.prepared import prep

    siap = prep(batas) if batas is not None else None
    fitur = []
    for cell_id, sel in zip(df["cell_id"], poligon_sel(df)):
        if siap is not None:
            if not siap.intersects(sel):
                continue
            if not siap.contains(sel):
                sel = sel.intersection(batas)
                if sel.is_empty:
                    continue
        fitur.append(
            {
                "type": "Feature",
                "id": cell_id,
                "properties": {"cell_id": cell_id},
                "geometry": mapping(sel),
            }
        )
    return {"type": "FeatureCollection", "features": fitur}


def simpan_geojson(df: pd.DataFrame, path: str) -> None:
    with open(path, "w") as f:
        json.dump(grid_ke_geojson(df), f)
