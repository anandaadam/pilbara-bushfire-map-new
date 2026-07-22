"""Pengambilan data hotspot NASA FIRMS.

Sumber data hotspot terbaru hanya satu: API FIRMS sungguhan
(ambil_hotspot_terbaru / ambil_hotspot_api — butuh internet + API key).
Data latih model = hotspot API (maksimum 30 hari terakhir), opsional
digabung dengan hotspot historis 2023 (data/hotspot_historis.csv).

Dokumentasi API: https://firms.modaps.eosdis.nasa.gov/api/area/
Format CSV: /api/area/csv/{MAP_KEY}/{SUMBER}/{BBOX}/{HARI}[/{TANGGAL}]
Batasan: maksimum 5 hari per request; untuk rentang lebih panjang
(hingga 30 hari) dilakukan beberapa request berurutan — 30 hari berarti
looping 6 kali @ 5 hari.
"""

import io
from datetime import date, timedelta

import pandas as pd
import requests

import config as cfg

URL_FIRMS = "https://firms.modaps.eosdis.nasa.gov/api/area/csv/{key}/{sumber}/{bbox}/{hari}"

KOLOM_WAJIB = ["latitude", "longitude", "acq_date", "confidence"]


def ambil_hotspot_api(
    api_key: str,
    sumber: str = cfg.SUMBER_DEFAULT,
    hari: int = cfg.MAKS_HARI_PER_REQUEST,
    bbox: str = cfg.BBOX_STR,
    tanggal: str | None = None,
    timeout: int = 60,
) -> pd.DataFrame:
    """Mengambil hotspot dari API NASA FIRMS untuk bounding box Pilbara.

    tanggal (opsional, format YYYY-MM-DD) = tanggal AWAL rentang; API
    mengembalikan data sebanyak `hari` hari ke depan mulai tanggal itu.
    Tanpa tanggal, rentang dihitung mundur dari hari ini.

    Satu request maksimum 5 hari (cfg.MAKS_HARI_PER_REQUEST). Untuk
    rentang lebih panjang gunakan ambil_hotspot_terbaru() yang
    melakukan looping otomatis.

    Mengembalikan DataFrame dengan kolom standar FIRMS
    (latitude, longitude, acq_date, acq_time, confidence, frp, ...).
    Melempar RuntimeError dengan pesan jelas kalau ada masalah.
    """
    hari = max(1, min(int(hari), cfg.MAKS_HARI_PER_REQUEST))  # batas per request: 5 hari
    url = URL_FIRMS.format(key=api_key, sumber=sumber, bbox=bbox, hari=hari)
    if tanggal:
        url += f"/{tanggal}"
    try:
        resp = requests.get(url, timeout=timeout)
    except requests.RequestException as e:
        raise RuntimeError(f"Failed to connect to the FIRMS server: {e}") from e

    if resp.status_code != 200:
        raise RuntimeError(f"FIRMS returned status {resp.status_code}: {resp.text[:200]}")

    teks = resp.text.strip()
    if teks.lower().startswith("invalid"):
        raise RuntimeError(f"FIRMS rejected the API key: {teks[:200]}")

    df = pd.read_csv(io.StringIO(teks))
    if df.empty or "latitude" not in df.columns:
        # FIRMS mengembalikan header saja kalau tidak ada hotspot
        return pd.DataFrame(columns=KOLOM_WAJIB)
    return df


def ambil_hotspot_terbaru(
    api_key: str,
    sumber: str = cfg.SUMBER_DEFAULT,
    hari: int = 7,
    bbox: str = cfg.BBOX_STR,
) -> pd.DataFrame:
    """Mengambil hotspot `hari` hari terakhir (maksimum 30) dari API FIRMS.

    API FIRMS hanya melayani maksimum 5 hari per request, jadi rentang
    dipecah menjadi potongan-potongan 5 hari dan di-loop:

        hari = 30  ->  6 kali request @ 5 hari
        hari = 12  ->  3 kali request (5 + 5 + 2 hari)
        hari <= 5  ->  1 kali request

    Tiap potongan memakai parameter tanggal AWAL (format
    /{hari}/{tanggal}), berjalan maju dari (hari_ini - hari + 1) sampai
    hari ini. Hasil semua potongan digabung lalu dideduplikasi.
    """
    hari = max(1, min(int(hari), cfg.MAKS_HARI_TOTAL))  # batas total: 30 hari
    hari_ini = date.today()
    awal = hari_ini - timedelta(days=hari - 1)

    potongan = []
    kursor = awal
    while kursor <= hari_ini:  # 30 hari -> looping 6 kali
        sisa = (hari_ini - kursor).days + 1
        jatah = min(cfg.MAKS_HARI_PER_REQUEST, sisa)
        potongan.append(
            ambil_hotspot_api(
                api_key, sumber=sumber, hari=jatah, bbox=bbox, tanggal=str(kursor)
            )
        )
        kursor += timedelta(days=jatah)

    df = pd.concat(potongan, ignore_index=True)
    if df.empty:
        return pd.DataFrame(columns=KOLOM_WAJIB)
    subset = [k for k in ["latitude", "longitude", "acq_date", "acq_time"] if k in df.columns]
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def ambil_hotspot_rentang(
    api_key: str,
    tgl_awal: str,
    tgl_akhir: str,
    sumber: str = cfg.SUMBER_DEFAULT,
    bbox: str = cfg.BBOX_STR,
) -> pd.DataFrame:
    """Mengambil hotspot untuk rentang tanggal panjang (looping per <=5 hari).

    Berguna untuk membangun data latih historis langsung dari API, misalnya:
        df = ambil_hotspot_rentang(key, "2026-01-01", "2026-05-01")
        df.to_csv("data/hotspot_historis.csv", index=False)

    Catatan: sumber *_NRT hanya menyimpan ± 2 bulan terakhir. Untuk data
    lebih lama gunakan sumber standard processing (mis. VIIRS_SNPP_SP)
    atau unduh arsip dari https://firms.modaps.eosdis.nasa.gov/download/
    """
    awal = date.fromisoformat(tgl_awal)
    akhir = date.fromisoformat(tgl_akhir)
    potongan = []
    kursor = awal
    while kursor <= akhir:
        sisa = (akhir - kursor).days + 1
        hari = min(cfg.MAKS_HARI_PER_REQUEST, sisa)
        potongan.append(
            ambil_hotspot_api(
                api_key, sumber=sumber, hari=hari, bbox=bbox, tanggal=str(kursor)
            )
        )
        kursor += timedelta(days=hari)
    df = pd.concat(potongan, ignore_index=True)
    return df.drop_duplicates(subset=["latitude", "longitude", "acq_date", "acq_time"])


def saring_sumber_statis(
    hotspot_df: pd.DataFrame, presisi: float = 0.005, min_hari: int = 3
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memisahkan sumber panas statis (gas flare, industri) dari kebakaran.

    Lokasi yang terdeteksi pada >= min_hari tanggal berbeda (dibulatkan ke
    kisi `presisi` derajat, ~500 m) dianggap sumber panas permanen — di
    Pilbara ini biasanya suar gas fasilitas LNG dan tambang, bukan
    kebakaran vegetasi. Mengembalikan (hotspot_bersih, hotspot_statis).
    """
    if hotspot_df is None or hotspot_df.empty:
        return hotspot_df, pd.DataFrame(columns=KOLOM_WAJIB)
    df = hotspot_df.copy()
    kunci = (
        (df["latitude"] / presisi).round().astype(int).astype(str)
        + "|"
        + (df["longitude"] / presisi).round().astype(int).astype(str)
    )
    hari_unik = df.groupby(kunci)["acq_date"].transform("nunique")
    statis = hari_unik >= min_hari
    return df[~statis].reset_index(drop=True), df[statis].reset_index(drop=True)


def muat_hotspot_historis() -> pd.DataFrame:
    """Memuat hotspot historis (riwayat sepanjang 2023) kalau filenya ada.

    File: data/hotspot_historis.csv — dipakai sebagai data latih tambahan
    saat opsi "Gabungkan dengan hotspot historis" aktif.
    """
    import os

    if os.path.exists(cfg.FILE_HOTSPOT_HISTORIS):
        return pd.read_csv(cfg.FILE_HOTSPOT_HISTORIS)
    return pd.DataFrame(columns=KOLOM_WAJIB)
