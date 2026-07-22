"""Analisis pola persebaran antar-wilayah (spatial clustering).

Mengelompokkan sel-sel grid berkelas risiko tertentu (mis. Tinggi) yang
saling berdekatan menjadi "kawasan prioritas", lalu memberi tanda (flag)
K1, K2, ... pada peta sesuai urutan prioritas. Ini mengimplementasikan
alur "Analisis Pola Antar-Wilayah":
1. sel dengan kelas terpilih dikelompokkan otomatis berdasarkan
   ketetanggaan (queen contiguity / 8 arah, lazim pada analisis spasial),
2. tiap kelompok dihitung luas, rata-rata probabilitas, dan jumlah
   hotspotnya,
3. kelompok diperingkat menjadi daftar kawasan prioritas.
"""

import re

import numpy as np
import pandas as pd

import config as cfg
from core import grid as mod_grid
from core import tempat as mod_tempat

_POLA_ID = re.compile(r"^c(-?\d+)_(-?\d+)$")

# 8 arah tetangga (queen contiguity): sel yang bersentuhan sisi ATAU sudut
_TETANGGA = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def _indeks_sel(cell_id: str) -> tuple[int, int] | None:
    m = _POLA_ID.match(str(cell_id))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _luas_sel_km2() -> float:
    """Luas satu sel grid dalam km persegi.

    Grid dibuat pada CRS terproyeksi (meter), jadi luas tiap sel sama di
    seluruh wilayah: (RESOLUSI_M / 1000)^2 — tidak perlu koreksi lintang
    seperti kalau grid dibuat dalam derajat.
    """
    return (float(cfg.RESOLUSI_M) / 1000.0) ** 2


def _komponen_terhubung(indeks: list[tuple[int, int]]) -> list[list[int]]:
    """Connected component labeling sederhana (BFS) pada grid beraturan."""
    posisi = {p: k for k, p in enumerate(indeks)}
    terlihat = [False] * len(indeks)
    komponen = []
    for k, p in enumerate(indeks):
        if terlihat[k]:
            continue
        antre = [k]
        terlihat[k] = True
        anggota = []
        while antre:
            kini = antre.pop()
            anggota.append(kini)
            i, j = indeks[kini]
            for di, dj in _TETANGGA:
                idx = posisi.get((i + di, j + dj))
                if idx is not None and not terlihat[idx]:
                    terlihat[idx] = True
                    antre.append(idx)
        komponen.append(anggota)
    return komponen


def _garis_batas(sub: pd.DataFrame, batas=None) -> list[list[tuple[float, float]]]:
    """Menggabungkan kotak sel-sel satu kawasan menjadi poligon, lalu
    mengembalikan daftar cincin koordinat (lon, lat) untuk digambar
    sebagai garis batas kawasan. Bila `batas` daratan diberikan, poligon
    dipotong mengikuti garis pantai (konsisten dengan choropleth)."""
    from shapely.ops import unary_union

    poli = unary_union(mod_grid.poligon_sel(sub))
    if batas is not None:
        poli = poli.intersection(batas)
    if poli.is_empty:
        return [], []

    bagian = list(poli.geoms) if poli.geom_type == "MultiPolygon" else [poli]
    cincin = []
    for p in bagian:
        cincin.append(list(p.exterior.coords))
        for lubang in p.interiors:
            cincin.append(list(lubang.coords))
    return cincin, bagian


def _buffer_kawasan(bagian, buffer_km: float, batas=None):
    """Membuat poligon buffer (zona penyangga) di sekeliling satu kawasan.

    Sel-sel kawasan digabung lalu diperlebar sejauh `buffer_km` sehingga
    penanda kawasan tampak sebagai arsiran area, bukan sekadar titik.
    Bila `batas` daratan diberikan, buffer dipotong mengikuti garis pantai
    (konsisten dengan choropleth). Mengembalikan geometry GeoJSON atau None.
    """
    from shapely.geometry import mapping
    from shapely.ops import unary_union

    if not bagian:
        return None
    poli = unary_union(bagian)
    if buffer_km and buffer_km > 0:
        # konversi km -> derajat (perkiraan, cukup akurat untuk visualisasi)
        poli = poli.buffer(float(buffer_km) / 110.57)
    if batas is not None:
        poli = poli.intersection(batas)
    if poli.is_empty:
        return None
    poli = poli.simplify(0.01, preserve_topology=True)
    return mapping(poli)


def kelompokkan_kawasan(
    grid_df: pd.DataFrame,
    kelas_dipakai: tuple[str, ...] = ("High",),
    min_sel: int = 2,
    batas=None,
    tempat_df: pd.DataFrame | None = None,
    buffer_km: float = cfg.BUFFER_KAWASAN_KM,
):
    """Mengelompokkan sel berkelas terpilih yang saling berdekatan.

    Mengembalikan (grid dengan kolom `kawasan`, DataFrame kawasan prioritas,
    dict info gambar untuk peta). Kolom `kawasan` berisi kode K1/K2/... untuk
    sel yang masuk kawasan, dan "-" untuk sel lainnya.

    Bila `tempat_df` (daftar nama wilayah dari core.tempat) diberikan, tiap
    kawasan diberi kolom "Wilayah acuan": nama tempat yang berada DI DALAM
    kawasan, atau posisi relatif terhadap kota terdekat.

    Peringkat kawasan: jumlah sel kelas Tinggi terbanyak dahulu, lalu
    rata-rata probabilitas, lalu jumlah sel total.
    """
    grid = grid_df.copy()
    grid["kawasan"] = "-"

    calon = grid[grid["kelas_risiko"].isin(kelas_dipakai)]
    if calon.empty:
        return grid, pd.DataFrame(), {"garis": [], "flag": [], "buffer": []}

    indeks, baris_asli = [], []
    for r in calon.itertuples():
        ij = _indeks_sel(r.cell_id)
        if ij is not None:
            indeks.append(ij)
            baris_asli.append(r.Index)

    komponen = _komponen_terhubung(indeks)

    kandidat = []
    for anggota in komponen:
        if len(anggota) < max(1, int(min_sel)):
            continue
        idx_baris = [baris_asli[a] for a in anggota]
        sub = grid.loc[idx_baris]
        if "fraksi_darat" in sub.columns:
            luas = float(_luas_sel_km2() * sub["fraksi_darat"].sum())
        else:
            luas = float(_luas_sel_km2() * len(sub))
        kandidat.append(
            {
                "idx_baris": idx_baris,
                "jumlah_sel": len(idx_baris),
                "sel_tinggi": int((sub["kelas_risiko"] == "High").sum()),
                "sel_sedang": int((sub["kelas_risiko"] == "Medium").sum()),
                "luas_km2": round(luas, 0),
                "rata_probabilitas": round(float(sub["probabilitas"].mean()), 4),
                "prob_maks": round(float(sub["probabilitas"].max()), 4),
                "total_hotspot": int(sub["jumlah_hotspot"].sum()),
                "lat_pusat": round(float(sub["lat_c"].mean()), 4),
                "lon_pusat": round(float(sub["lon_c"].mean()), 4),
                "sub": sub,
            }
        )

    if not kandidat:
        return grid, pd.DataFrame(), {"garis": [], "flag": [], "buffer": []}

    kandidat.sort(
        key=lambda k: (k["sel_tinggi"], k["rata_probabilitas"], k["jumlah_sel"]),
        reverse=True,
    )

    baris_tabel, garis_semua, flag_semua, buffer_semua = [], [], [], []
    for peringkat, k in enumerate(kandidat, start=1):
        kode = f"K{peringkat}"
        grid.loc[k["idx_baris"], "kawasan"] = kode

        cincin, bagian = _garis_batas(k["sub"], batas)
        for c in cincin:
            garis_semua.append(c)

        # Zona buffer kawasan: arsiran area di sekeliling sel-sel kawasan
        geom_buffer = _buffer_kawasan(bagian, buffer_km, batas)
        if geom_buffer is not None:
            buffer_semua.append({"kode": kode, "geometry": geom_buffer})

        # Titik flag ditaruh di representative point poligon terbesar agar
        # pasti berada DI DALAM kawasan (centroid bisa jatuh di luar bila
        # bentuk kawasan melengkung).
        if bagian:
            terbesar = max(bagian, key=lambda p: p.area)
            titik = terbesar.representative_point()
            lat_flag, lon_flag = float(titik.y), float(titik.x)
        else:
            lat_flag, lon_flag = k["lat_pusat"], k["lon_pusat"]

        # Nama wilayah: tempat yang berada DI DALAM poligon kawasan; kalau
        # tidak ada, deskripsi relatif terhadap kota terdekat dari pusatnya.
        wilayah = "-"
        if tempat_df is not None and not tempat_df.empty:
            from shapely.geometry import Point

            di_dalam = [
                t.nama
                for t in tempat_df.itertuples()
                if any(p.contains(Point(t.lon, t.lat)) for p in bagian)
            ]
            if di_dalam:
                wilayah = "includes " + ", ".join(di_dalam)
            else:
                wilayah = mod_tempat.deskripsi_relatif(lat_flag, lon_flag, tempat_df)

        baris_tabel.append(
            {
                "Rank": peringkat,
                "Area": kode,
                "Reference location": wilayah,
                "Cell count": k["jumlah_sel"],
                "High cells": k["sel_tinggi"],
                "Medium cells": k["sel_sedang"],
                "Area (km²)": k["luas_km2"],
                "Mean probability": k["rata_probabilitas"],
                "Max probability": k["prob_maks"],
                "Total hotspots": k["total_hotspot"],
                "Center lat": k["lat_pusat"],
                "Center lon": k["lon_pusat"],
            }
        )
        flag_semua.append(
            {
                "kode": kode,
                "lat": lat_flag,
                "lon": lon_flag,
                "wilayah": wilayah,
                "jumlah_sel": k["jumlah_sel"],
                "luas_km2": k["luas_km2"],
                "rata_prob": k["rata_probabilitas"],
                "hotspot": k["total_hotspot"],
            }
        )

    df_kawasan = pd.DataFrame(baris_tabel)
    return grid, df_kawasan, {"garis": garis_semua, "flag": flag_semua, "buffer": buffer_semua}
