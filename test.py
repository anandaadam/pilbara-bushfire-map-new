"""Cek distribusi kelas target (fire_occurred) pada dataset gabungan.

Sengaja memakai core.dataset.muat_dataset() -- fungsi yang SAMA PERSIS
dipakai core.model.latih_ulang_model() (dipanggil dari `latih_model_awal.py`,
skrip pelatihan sekali-jalan -- bukan lagi tombol di app.py) -- supaya
jumlah baris & pembagian kelas di sini cocok dengan angka yang dicetak ke
console/terminal saat training ("Dataset gabungan: N baris... N baris
berlabel dipakai latih").

Jalankan dari root project (folder yang berisi app.py):
    python cek_distribusi_label.py
"""
import pandas as pd

import config as cfg
from core import dataset as mod_data


def main():
    df = mod_data.muat_dataset()  # baseline + tambahan API, sudah dedup cell_id+date
    n_total = len(df)

    df_latih = df.dropna(subset=[cfg.KOLOM_TARGET])
    n_tanpa_label = n_total - len(df_latih)

    n_positif = int((df_latih[cfg.KOLOM_TARGET] == 1).sum())
    n_negatif = int((df_latih[cfg.KOLOM_TARGET] == 0).sum())
    n_latih = len(df_latih)
    persen_positif = 100 * n_positif / n_latih if n_latih else float("nan")

    print("=" * 64)
    print("DISTRIBUSI KELAS TARGET (fire_occurred)")
    print("=" * 64)
    print(f"Total baris dataset gabungan   : {n_total:,}")
    print(f"  - belum berlabel (dilewati)  : {n_tanpa_label:,}")
    print(f"  - dipakai latih              : {n_latih:,}")
    print()
    print(f"fire_occurred = 1 (kebakaran)  : {n_positif:>9,}  ({persen_positif:6.2f}%)")
    print(f"fire_occurred = 0 (tidak)      : {n_negatif:>9,}  ({100 - persen_positif:6.2f}%)")
    if n_positif:
        print(f"Rasio negatif : positif        : {n_negatif / n_positif:6.1f} : 1")
    else:
        print("PERINGATAN: tidak ada satu pun label positif di data latih.")
    print()

    # Per sumber baris (baseline vs hasil "Perbarui peta" lewat API) --
    # baseline biasanya jauh lebih besar & proporsinya beda dari data API.
    print("-" * 64)
    print("Per sumber baris:")
    for sumber, grp in df_latih.groupby("sumber"):
        n = len(grp)
        pos = int((grp[cfg.KOLOM_TARGET] == 1).sum())
        p = 100 * pos / n if n else 0.0
        print(f"  {sumber:10s}: {n:>9,} baris, {pos:>7,} positif ({p:5.2f}%)")

    # Per periode (16-harian) -- kebakaran musiman umumnya bikin sebagian
    # periode jauh lebih timpang daripada rata-rata keseluruhan.
    per_periode = (
        df_latih.groupby("date")[cfg.KOLOM_TARGET]
        .agg(n="size", positif="sum")
        .assign(persen=lambda d: 100 * d["positif"] / d["n"])
        .sort_values("persen", ascending=False)
    )
    print("-" * 64)
    print(f"Jumlah periode berbeda di data latih: {len(per_periode)}")
    print()
    print("5 periode dgn proporsi positif TERTINGGI:")
    print(per_periode.head(5).to_string(float_format=lambda x: f"{x:.2f}"))
    print()
    print("5 periode dgn proporsi positif TERENDAH:")
    print(per_periode.tail(5).to_string(float_format=lambda x: f"{x:.2f}"))


if __name__ == "__main__":
    main()