"""Klasifikasi probabilitas menjadi kelas risiko dengan natural breaks (Jenks).

Menggantikan langkah 'symbology > graduated > natural breaks' di QGIS.
"""

import numpy as np
import pandas as pd

import config as cfg

try:
    import jenkspy

    _ADA_JENKS = True
except ImportError:  # fallback kalau jenkspy tak terpasang
    _ADA_JENKS = False


def kelas_natural_breaks(grid_df: pd.DataFrame, kolom: str = "probabilitas"):
    """Menambahkan kolom kelas_risiko (Rendah/Sedang/Tinggi) ke grid.

    Mengembalikan (grid, daftar breaks). Kalau nilai terlalu seragam untuk
    Jenks, otomatis jatuh ke kuantil sebagai cadangan.
    """
    grid = grid_df.copy()
    nilai = grid[kolom].to_numpy(dtype=float)

    breaks = None
    if _ADA_JENKS and len(np.unique(nilai)) >= 4:
        try:
            breaks = jenkspy.jenks_breaks(nilai, n_classes=3)
        except Exception:
            breaks = None

    if breaks is None or len(set(breaks)) < 4:
        # Cadangan: kuantil 33/66 (tetap 3 kelas)
        q1, q2 = np.quantile(nilai, [1 / 3, 2 / 3])
        breaks = [float(nilai.min()), float(q1), float(q2), float(nilai.max())]

    # Pastikan batas naik ketat agar pd.cut valid
    breaks = list(np.maximum.accumulate(breaks))
    for k in range(1, 4):
        if breaks[k] <= breaks[k - 1]:
            breaks[k] = breaks[k - 1] + 1e-9

    grid["kelas_risiko"] = pd.cut(
        nilai, bins=breaks, labels=cfg.KELAS, include_lowest=True
    ).astype(str)
    return grid, [round(float(b), 4) for b in breaks]
