"""Uji pipeline prediktif tanpa membuka Streamlit (mode CSV, tanpa internet).

Memuat dataset gabungan (data/merged_final.csv), melatih model prediktif
dari seluruh periode 2025, memprediksi periode terakhir, lalu mengekspor
peta ke demo_peta.html supaya bisa dilihat langsung di browser.
"""

import config as cfg
from core import dataset as mod_data
from core import grid as mod_grid
from core.pipeline import jalankan_pipeline, daftar_periode_tersedia


def main():
    # 1. Grid statis (geometri)
    ringkas = mod_grid.ringkas_grid()
    print(f"Grid statis: {ringkas['n_sel']} sel @ {ringkas['resolusi_m']} m "
          f"({ringkas['luas_sel_km2']} km2/sel) pada {ringkas['crs']}, "
          f"kisi {ringkas['baris']} x {ringkas['kolom']}")

    # 2. Dataset gabungan
    df = mod_data.muat_dataset()
    periode = daftar_periode_tersedia()
    print(f"Dataset gabungan: {len(df)} baris, {len(periode)} periode "
          f"({periode[0]} .. {periode[-1]})")

    # 3. Pipeline prediktif untuk periode terakhir (otomatis, tanpa argumen)
    hasil = jalankan_pipeline()
    info = hasil["info_model"]
    print(f"\nPeriode diprediksi: {hasil['periode_terpilih']}")
    print(f"Model terlatih: {info['terlatih']} dari {info['n_contoh_latih']} contoh "
          f"({info['n_positif']} positif)")
    if info.get("fitur_bermasalah"):
        for nama, alasan in info["fitur_bermasalah"].items():
            print(f"PERINGATAN variabel '{nama}': {alasan}")
    if info["terlatih"]:
        print(f"Koefisien: {info['koefisien']}")
        print(f"Akurasi latih: {info['akurasi_latih']} | AUC latih: {info['auc_latih']}")
    print(f"Breaks Jenks: {hasil['breaks']}")
    print("Distribusi kelas:")
    print(hasil["grid"]["kelas_risiko"].value_counts().to_string())

    if hasil.get("kawasan") is not None and not hasil["kawasan"].empty:
        print(f"\nKawasan prioritas: {len(hasil['kawasan'])}")

    # 4. Ekspor peta
    hasil["peta"].write_html("demo_peta.html")
    print("\nPeta diekspor ke demo_peta.html")


if __name__ == "__main__":
    main()
