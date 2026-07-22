"""Pelabelan grid dan pelatihan logistic regression.

Alur (menggantikan langkah Google Colab):
1. Setiap hotspot dipetakan ke sel grid tempat ia jatuh. Grid beraturan di
   CRS-nya sendiri (EPSG:32750, 5 km), jadi spatial join cukup dikerjakan
   dengan memproyeksikan hotspot ke CRS itu lalu membulatkan ke indeks kisi
   — lihat core.grid.indeks_sel().
2. Sel dengan >= 1 hotspot diberi label 1 (kebakaran), lainnya 0.
3. Logistic regression dilatih pada seluruh sel, lalu memprediksi
   probabilitas kebakaran untuk setiap sel.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import config as cfg
from core import grid as mod_grid


def simpan_model(pipa, info: dict, path: str | None = None) -> str:
    """Menyimpan model terlatih + info ke file joblib secara ATOMIK.

    Disimpan sebagai satu dict {'pipa': ..., 'info': ...} supaya koefisien,
    skor, dan daftar fitur ikut tersimpan (bisa diaudit tanpa melatih ulang).

    Catatan scaler: StandardScaler TIDAK disimpan sebagai file terpisah
    (scaler.joblib) karena sudah berada DI DALAM sklearn Pipeline ('skala')
    yang disimpan bersama model di file ini — satu file, selalu konsisten.

    Keamanan: ditulis dulu ke file sementara (.tmp) lalu os.replace() ke
    path final. Kalau proses dump gagal di tengah, file model lama TIDAK
    tersentuh sama sekali.
    """
    import os

    import joblib

    path = path or cfg.FILE_MODEL
    path_tmp = path + ".tmp"
    joblib.dump({"pipa": pipa, "info": info}, path_tmp)
    os.replace(path_tmp, path)  # atomik: model lama diganti hanya bila dump sukses
    return path


def muat_model(path: str | None = None):
    """Memuat model dari file joblib. Mengembalikan (pipa, info).

    Melempar FileNotFoundError kalau file belum ada.
    """
    import joblib

    path = path or cfg.FILE_MODEL
    data = joblib.load(path)
    return data["pipa"], data["info"]


_cache_prediksi: dict = {"kunci": None, "pipa": None, "info": None}


def muat_model_untuk_prediksi(path: str | None = None):
    """Memuat model tersimpan untuk PREDIKSI SAJA — TIDAK PERNAH melatih.

    Dipakai alur "Update map": model hanya di-load lalu dipakai
    predict/predict_proba. Tidak ada fit(), fit_transform(), atau retrain
    Logistic Regression di alur ini dalam kondisi apa pun -- pelatihan
    HANYA terjadi lewat `latih_model_awal.py` (skrip terpisah, dijalankan
    manual & offline sebelum deploy, lihat modul level docstring pipeline.py).

    Di-cache berdasarkan mtime file (bukan per-request) supaya file
    joblib-nya tidak dibaca+di-unpickle ulang setiap kali ada interaksi UI
    yang tak berhubungan (mis. slider opasitas). Kalau `latih_model_awal.py`
    dijalankan ulang dan menggantikan file model secara atomik, mtime-nya
    berubah -> cache otomatis dianggap basi dan model baru dimuat pada
    pemanggilan berikutnya.

    - File model ada & valid  -> (pipa, info) dengan info['dari_file']=True.
    - File tidak ada / rusak  -> (None, info) berisi pesan yang mengarahkan
      user menjalankan `latih_model_awal.py`; aplikasi tetap jalan (peta
      memakai fallback probabilitas dari prediksi_periode).
    """
    import os

    path = path or cfg.FILE_MODEL
    info_kosong = {
        "terlatih": False,
        "dari_file": False,
        "n_contoh_latih": 0,
        "n_positif": 0,
        "fitur": list(cfg.FITUR),
    }

    if not os.path.exists(path):
        info_kosong["pesan"] = (
            "No saved model file yet. Run `python latih_model_awal.py` "
            "locally (once, from merged_final.csv) to train and save one — "
            "'Update map' deliberately never trains a model."
        )
        return None, info_kosong

    kunci = os.path.getmtime(path)
    if _cache_prediksi["kunci"] == kunci and _cache_prediksi["pipa"] is not None:
        info = dict(_cache_prediksi["info"])
        info["dari_file"] = True
        return _cache_prediksi["pipa"], info

    try:
        pipa, info = muat_model(path)
    except Exception as e:  # file rusak / versi sklearn beda
        info_kosong["pesan"] = (
            f"Saved model failed to load ({e}). The model is NOT retrained "
            "automatically — run `python latih_model_awal.py` to create a new one."
        )
        return None, info_kosong

    info = dict(info)
    info["dari_file"] = True
    _cache_prediksi["kunci"] = kunci
    _cache_prediksi["pipa"] = pipa
    _cache_prediksi["info"] = info
    return pipa, info


def latih_ulang_model(progress_cb=None) -> dict:
    """Melatih model dari nol (dipakai `latih_model_awal.py`, SEKALI di awal,
    offline -- lihat modul level docstring core/pipeline.py). Bukan lagi
    lewat tombol di app.py (dihapus): app.py hanya memuat model tersimpan
    untuk prediksi, tidak pernah melatih.

    Alur:
      1. Muat merged_final.csv (baseline) + dataset tambahan hasil API,
         digabung & di-dedup lewat dataset.muat_dataset().
      2. Buang baris yang label fire_occurred-nya masih kosong (periode yang
         outcome-nya belum lengkap ikut tersimpan di dataset tambahan).
      3. Latih ulang Logistic Regression (StandardScaler + LogReg dalam
         satu Pipeline).
      4. Simpan model baru secara ATOMIK: model lama diganti HANYA kalau
         training + penyimpanan sukses. Kalau gagal di langkah mana pun,
         file model lama tetap utuh dan tetap dipakai aplikasi.

    progress_cb: callable(pesan: str, frac: float | None) untuk menampilkan
    kemajuan di UI (opsional).

    Mengembalikan dict:
      {"berhasil": bool, "pesan": str, "info": dict|None,
       "n_baris_dataset": int, "n_baris_latih": int}
    info memuat metrik: akurasi_latih, presisi_latih, recall_latih,
    f1_latih, auc_latih, n_contoh_latih, koefisien, dst.
    """
    from core import dataset as mod_data

    cb = progress_cb or (lambda pesan, frac=None: None)

    try:
        cb("Loading dataset...", 0.1)
        df = mod_data.muat_dataset()  # gabung baseline + tambahan, dedup cell_id+date
        n_baris_dataset = len(df)

        df_latih = df.dropna(subset=[cfg.KOLOM_TARGET])
        cb("Cleaning training data...", 0.3)

        cb("Training Logistic Regression...", 0.5)
        pipa, info = latih_model_penuh(df_latih)
        if pipa is None:
            return {
                "berhasil": False,
                "pesan": info.get("pesan", "Training failed."),
                "info": info,
                "n_baris_dataset": n_baris_dataset,
                "n_baris_latih": len(df_latih),
            }

        cb("Saving new model...", 0.9)
        info["dari_file"] = False
        simpan_model(pipa, info, cfg.FILE_MODEL)  # atomik (tmp + os.replace)

        cb("Done.", 1.0)
        return {
            "berhasil": True,
            "pesan": f"New model trained from {info['n_contoh_latih']} examples and saved.",
            "info": info,
            "n_baris_dataset": n_baris_dataset,
            "n_baris_latih": len(df_latih),
        }
    except Exception as e:
        # Apa pun yang gagal: file model lama belum tersentuh (simpan atomik).
        return {
            "berhasil": False,
            "pesan": f"Training failed: {e}. Previous model is still in use.",
            "info": None,
            "n_baris_dataset": 0,
            "n_baris_latih": 0,
        }


def periksa_fitur(grid_df: pd.DataFrame, fitur: list[str]) -> dict[str, str]:
    """Mencari variabel independen yang praktis tidak informatif.

    Variabel yang konstan (atau nyaris konstan) tidak bisa menjelaskan
    perbedaan risiko antar sel: koefisiennya tidak bermakna dan hanya
    menambah derau pada tabel hasil. Contoh pada data ini: locallity_distance
    bernilai 0 di hampir semua sel.
    """
    catatan: dict[str, str] = {}
    for f in fitur:
        if f not in grid_df.columns:
            catatan[f] = "column not found in grid"
            continue
        kol = grid_df[f].astype(float)
        if len(kol) == 0:
            continue
        if float(kol.std()) == 0.0:
            catatan[f] = f"constant across all cells (value {kol.iat[0]:g})"
            continue
        porsi = kol.value_counts(normalize=True)
        if float(porsi.iat[0]) >= cfg.AMBANG_FITUR_KONSTAN:
            catatan[f] = (
                f"{porsi.iat[0]:.1%} of cells share the same value ({porsi.index[0]:g}) "
                "— practically uninformative"
            )
    return catatan


def beri_label(grid_df: pd.DataFrame, hotspot_df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom jumlah_hotspot dan kebakaran (0/1) ke grid."""
    grid = grid_df.copy()
    grid["jumlah_hotspot"] = 0

    if hotspot_df is not None and not hotspot_df.empty:
        hs = hotspot_df.copy()
        # Hotspot -> sel: lon/lat diproyeksikan ke CRS grid lalu dibulatkan
        # ke indeks kisi yang sama dengan grid statis.
        hs["cell_id"] = mod_grid.cell_id_dari_lonlat(hs["longitude"], hs["latitude"])
        jumlah = hs.groupby("cell_id").size()
        grid["jumlah_hotspot"] = grid["cell_id"].map(jumlah).fillna(0).astype(int)

    grid["kebakaran"] = (grid["jumlah_hotspot"] > 0).astype(int)
    return grid


def _bangun_pipeline(derajat_polinomial: int, hanya_interaksi: bool) -> Pipeline:
    """Pipeline SATU kesatuan: (opsional) fitur polinomial -> skala -> logreg.

    PolynomialFeatures SENGAJA ditaruh di dalam Pipeline yang sama dan disimpan
    utuh (bukan dibuat manual di dataframe) -- supaya prediksi_periode() selalu
    memakai transformasi identik dengan yang dipakai saat training, tanpa perlu
    mengulang logika turunan fitur di tempat lain.
    """
    langkah = []
    if derajat_polinomial > 1:
        langkah.append((
            "poly",
            PolynomialFeatures(
                degree=derajat_polinomial,
                interaction_only=hanya_interaksi,
                include_bias=False,
            ),
        ))
    langkah += [
        ("skala", StandardScaler()),
        ("logreg", LogisticRegression(max_iter=3000, class_weight="balanced")),
    ]
    return Pipeline(langkah)


def _metrik_ambang(y_benar, prob, ambang: float = 0.5) -> dict:
    """Metrik pada satu ambang keputusan (default 0.5) + confusion matrix."""
    pred = (prob >= ambang).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_benar, pred, labels=[0, 1]).ravel()
    return {
        "akurasi": round(float(accuracy_score(y_benar, pred)), 4),
        "presisi": round(float(precision_score(y_benar, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_benar, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_benar, pred, zero_division=0)), 4),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def _cetak_laporan_konsol(info: dict) -> None:
    """Cetak ringkasan lengkap ke console/terminal setelah training selesai.

    Ini yang muncul di terminal tempat `streamlit run app.py` dijalankan
    (bukan di browser) -- isinya angka-angka yang relevan untuk bab
    hasil/pembahasan skripsi: metrik holdout jujur, gap train-test, confusion
    matrix, dan tabel perbandingan skenario derajat fitur.
    """
    g = info.get
    print("\n" + "=" * 70)
    print("RINGKASAN TRAINING -- core/model.latih_model_penuh()")
    print("=" * 70)
    print(f"Fitur dasar ({len(g('fitur', []))})            : {g('fitur')}")
    print(f"Derajat polinomial / hanya interaksi : {g('derajat_polinomial')} / {g('hanya_interaksi')}")
    print(f"Jumlah kolom setelah ekspansi fitur   : {g('n_fitur_ekspansi')}")
    print(f"Baris dipakai latih (total, sblm split): {g('n_contoh_latih'):,}  "
          f"(positif: {g('n_positif'):,}  ->  proporsi {g('proporsi_positif'):.4%})")
    print(f"Baris dibuang (NaN)                    : {g('n_dibuang_nan'):,}")
    print()
    print(f"Split train/test  : {g('n_latih_split'):,} latih "
          f"({g('n_positif_latih_split'):,} positif)  |  "
          f"{g('n_uji_split'):,} uji ({g('n_positif_uji_split'):,} positif)  "
          f"[test_size={g('ukuran_test')}, random_state={g('random_state')}]")
    print()

    if info.get("auc_holdout") is None:
        print(f"*** {g('pesan_split', 'Split train/test dilewati.')} ***")
        print()
    else:
        print("--- AUC di data TRAIN (JANGAN dikutip sbg klaim performa -- optimis) ---")
        print(f"  AUC train        : {g('auc_train_split'):.4f}")
        print()
        print("--- Metrik di data TEST / holdout (INI yang jujur & boleh dilaporkan) ---")
        print(f"  AUC test (ROC-AUC)  : {g('auc_holdout'):.4f}")
        print(f"  PR-AUC test         : {g('pr_auc_holdout'):.4f}")
        print(f"  Akurasi test (@0.5) : {g('akurasi_holdout'):.4f}")
        print(f"  Presisi test (@0.5) : {g('presisi_holdout'):.4f}  (diagnostik ambang tetap)")
        print(f"  Recall test (@0.5)  : {g('recall_holdout'):.4f}")
        print(f"  F1 test (@0.5)      : {g('f1_holdout'):.4f}")
        cm = g("confusion_holdout", {})
        print(f"  Confusion matrix @0.5 (test) -> TN={cm.get('tn')} FP={cm.get('fp')} "
              f"FN={cm.get('fn')} TP={cm.get('tp')}")
        print()
        gap = g("gap_auc_train_test")
        print(f"Gap AUC (train - test) = {gap:+.4f}")
        if gap > 0.08:
            print("  -> gap besar: indikasi OVERFITTING. Pertimbangkan turunkan")
            print("     DERAJAT_POLINOMIAL, HANYA_INTERAKSI=True, atau C lebih kecil di LogisticRegression.")
        elif gap > 0.04:
            print("  -> gap sedang, cukup wajar untuk model dengan fitur tambahan.")
        else:
            print("  -> gap kecil, model generalisasi dengan baik pada data ini.")
        print()
    print(f"Catatan ketidakseimbangan kelas: proporsi positif hanya "
          f"{g('proporsi_positif'):.4%}. Pada data selangka ini, presisi/recall di")
    print("ambang 0.5 SECARA STRUKTURAL akan rendah walau AUC/PR-AUC bagus -- ini bukan otomatis")
    print("berarti modelnya buruk, hanya berarti ambang 0.5 bukan ambang yang tepat untuk kelas langka.")
    print("Karena output model ini dipakai sebagai SKOR RISIKO KONTINU (lalu dipotong jadi 3 kelas")
    print("dengan natural breaks/Jenks), AUC & PR-AUC -- bukan presisi/recall @0.5 -- yang paling")
    print("relevan dilaporkan sebagai ukuran utama performa model.")
    print()

    tabel = info.get("tabel_perbandingan_skenario")
    if tabel is not None and len(tabel):
        print("--- Tabel perbandingan skenario (split train/test SAMA, adil) ---")
        print("(Ini bahan langsung utk 'Tabel 4.x Perbandingan AUC berdasarkan derajat fitur')")
        try:
            print(pd.DataFrame(tabel).to_string(index=False))
        except Exception:
            for baris in tabel:
                print(" ", baris)
    print("=" * 70 + "\n")


def simpan_plot_evaluasi(info: dict, dir_output: str) -> dict[str, str | None]:
    """Menyimpan confusion matrix & ROC curve (holdout/test) sebagai PNG.

    Dipakai `latih_model_awal.py` setelah training selesai -- pelengkap
    `_cetak_laporan_konsol` (yang sudah mencetak angkanya sebagai teks):
    fungsi ini membuat VERSI GRAFIS dari confusion matrix + kurva ROC yang
    sama, supaya bisa langsung ditempel ke laporan/skripsi.

    Kalau data terlalu sedikit untuk train/test split (info['auc_holdout']
    kosong -- lihat info['pesan_split']), tidak ada yang bisa digambar
    secara jujur (holdout), jadi fungsi ini melewati keduanya dan
    mengembalikan {"confusion_matrix": None, "roc_curve": None}.

    Return dict {"confusion_matrix": path|None, "roc_curve": path|None}.
    """
    import os

    import matplotlib
    matplotlib.use("Agg")  # backend non-interaktif -- aman di server/headless
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    if info.get("auc_holdout") is None:
        return {"confusion_matrix": None, "roc_curve": None}

    os.makedirs(dir_output, exist_ok=True)
    hasil: dict[str, str | None] = {}

    # --- Confusion matrix (holdout/test, threshold 0.5) -------------------
    cm = info.get("confusion_holdout") or {}
    cm_arr = [[cm.get("tn", 0), cm.get("fp", 0)], [cm.get("fn", 0), cm.get("tp", 0)]]
    fig_cm, ax_cm = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay(
        confusion_matrix=np.array(cm_arr), display_labels=["No fire", "Fire"],
    ).plot(ax=ax_cm, cmap="Reds", colorbar=False, values_format="d")
    ax_cm.set_title("Confusion matrix @0.5 (holdout/test data)")
    fig_cm.tight_layout()
    path_cm = os.path.join(dir_output, "confusion_matrix.png")
    fig_cm.savefig(path_cm, dpi=150)
    plt.close(fig_cm)
    hasil["confusion_matrix"] = path_cm

    # --- ROC curve (holdout/test) ------------------------------------------
    fpr, tpr = info.get("roc_fpr"), info.get("roc_tpr")
    if fpr and tpr:
        fig_roc, ax_roc = plt.subplots(figsize=(5.5, 5))
        ax_roc.plot(fpr, tpr, color="#c62828", lw=2,
                    label=f"ROC (AUC = {info['auc_holdout']:.4f})")
        ax_roc.plot([0, 1], [0, 1], color="#9e9e9e", lw=1, linestyle="--", label="Random guess")
        ax_roc.set_xlabel("False Positive Rate")
        ax_roc.set_ylabel("True Positive Rate")
        ax_roc.set_title("ROC curve (holdout/test data)")
        ax_roc.legend(loc="lower right")
        fig_roc.tight_layout()
        path_roc = os.path.join(dir_output, "roc_curve.png")
        fig_roc.savefig(path_roc, dpi=150)
        plt.close(fig_roc)
        hasil["roc_curve"] = path_roc
    else:
        hasil["roc_curve"] = None

    return hasil


def _bandingkan_skenario_derajat(X_train, y_train, X_test, y_test) -> list[dict]:
    """Melatih 3 skenario derajat fitur pada split yang SAMA supaya adil:
    baseline (fitur mentah), interaksi saja (A*B), dan interaksi+kuadrat.

    Dipakai untuk tabel perbandingan AUC train vs test per skenario -- bahan
    langsung untuk bab hasil/pembahasan skripsi.
    """
    skenario = [
        (1, False, "Baseline (fitur mentah)"),
        (2, True, "Interaksi saja (A*B)"),
        (2, False, "Interaksi + kuadrat (A*B, A^2, B^2)"),
    ]
    hasil = []
    for derajat, hanya_interaksi, label in skenario:
        p = _bangun_pipeline(derajat, hanya_interaksi)
        p.fit(X_train, y_train)
        prob_tr = p.predict_proba(X_train)[:, 1]
        prob_te = p.predict_proba(X_test)[:, 1]
        n_fitur = (
            p.named_steps["poly"].transform(X_train[:1]).shape[1]
            if "poly" in p.named_steps
            else X_train.shape[1]
        )
        auc_tr = roc_auc_score(y_train, prob_tr)
        auc_te = roc_auc_score(y_test, prob_te)
        hasil.append({
            "skenario": label,
            "n_fitur": int(n_fitur),
            "auc_train": round(float(auc_tr), 4),
            "auc_test": round(float(auc_te), 4),
            "pr_auc_test": round(float(average_precision_score(y_test, prob_te)), 4),
            "gap": round(float(auc_tr - auc_te), 4),
        })
    return hasil


def latih_model_penuh(
    data_latih: pd.DataFrame,
    fitur: list[str] | None = None,
    derajat_polinomial: int | None = None,
    hanya_interaksi: bool | None = None,
    ukuran_test: float | None = None,
    random_state: int | None = None,
):
    """Melatih logistic regression dari SELURUH periode (opsi 1).

    Berbeda dari latih_dan_prediksi() (yang melatih+memprediksi pada grid
    yang sama), fungsi ini HANYA melatih dan mengembalikan model terlatih
    plus info. Model ini lalu dipakai memprediksi periode mana pun lewat
    prediksi_periode(). Target = fire_occurred (sudah digeser 1 periode).

    Sejak versi ini, fungsi juga:
    - Menambahkan fitur interaksi/polinomial (opsional, lihat
      cfg.DERAJAT_POLINOMIAL/cfg.HANYA_INTERAKSI) DI DALAM pipeline yang
      disimpan, supaya prediksi_periode() otomatis konsisten.
    - Melakukan evaluasi JUJUR: model dilatih di train split (default 70%)
      dan diuji di test split (30%) yang belum pernah dilihat model, baru
      setelah itu di-refit ke SELURUH data untuk dipakai deployment. Angka
      holdout (test) dari langkah pertama tetap disimpan di info sebagai
      estimasi performa yang jujur untuk model final.
    - Mencetak laporan lengkap ke console/terminal (classification metrics +
      confusion matrix + tabel perbandingan skenario derajat fitur) --
      dipakai sebagai bahan bab hasil/pembahasan skripsi.

    Mengembalikan (pipeline_terlatih, info_model_dict).
    """
    fitur = fitur or cfg.FITUR
    target = cfg.KOLOM_TARGET
    derajat_polinomial = cfg.DERAJAT_POLINOMIAL if derajat_polinomial is None else derajat_polinomial
    hanya_interaksi = cfg.HANYA_INTERAKSI if hanya_interaksi is None else hanya_interaksi
    ukuran_test = cfg.UKURAN_TEST if ukuran_test is None else ukuran_test
    random_state = cfg.RANDOM_STATE if random_state is None else random_state

    df = data_latih.copy()
    fitur_ada = [f for f in fitur if f in df.columns]

    # Buang baris yang fitur/targetnya kosong (mis. periode API yang label
    # outcome-nya belum lengkap, atau NDVI/iklim gagal terisi di satu sel).
    n_awal = len(df)
    df = df.dropna(subset=fitur_ada + [target])
    X = df[fitur_ada].to_numpy(dtype=float)
    y = df[target].to_numpy(dtype=int)

    info = {
        "fitur": fitur_ada,
        "n_contoh_latih": len(df),
        "n_dibuang_nan": n_awal - len(df),
        "n_positif": int(y.sum()),
        "proporsi_positif": float(y.mean()) if len(y) else 0.0,
        "fitur_bermasalah": periksa_fitur(df, fitur_ada),
        "derajat_polinomial": derajat_polinomial,
        "hanya_interaksi": hanya_interaksi,
        "ukuran_test": ukuran_test,
        "random_state": random_state,
    }

    if len(np.unique(y)) < 2:
        info.update({
            "terlatih": False,
            "pesan": "Only one class present in the label column; check the merged dataset.",
        })
        return None, info

    # Jumlah positif/negatif harus cukup untuk stratified split & holdout AUC
    # (butuh >=2 dari tiap kelas di test set, jadi minimal ~2/ukuran_test contoh
    # per kelas). Kalau tidak cukup, jalan tanpa split (evaluasi hanya di data
    # latih, seperti versi lama) supaya training tetap tidak gagal total.
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    cukup_untuk_split = min(n_pos, n_neg) >= max(2, round(2 / ukuran_test))

    pipa_expansi_contoh = _bangun_pipeline(derajat_polinomial, hanya_interaksi)
    if "poly" in pipa_expansi_contoh.named_steps:
        n_fitur_ekspansi = PolynomialFeatures(
            degree=derajat_polinomial, interaction_only=hanya_interaksi, include_bias=False,
        ).fit_transform(X[:5]).shape[1]
    else:
        n_fitur_ekspansi = len(fitur_ada)
    info["n_fitur_ekspansi"] = int(n_fitur_ekspansi)

    if not cukup_untuk_split:
        info["pesan_split"] = (
            "Not enough positive/negative examples for a reliable train/test "
            "split -- holdout metrics SKIPPED, only whole-data metrics "
            "(optimistic) are available. Add more data for an honest evaluation."
        )
        info.update({
            "n_latih_split": 0, "n_uji_split": 0,
            "n_positif_latih_split": 0, "n_positif_uji_split": 0,
            "auc_train_split": None, "auc_holdout": None, "pr_auc_holdout": None,
            "presisi_holdout": None, "recall_holdout": None, "f1_holdout": None,
            "akurasi_holdout": None, "gap_auc_train_test": None,
            "confusion_holdout": None, "roc_fpr": None, "roc_tpr": None,
            "tabel_perbandingan_skenario": None,
        })
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=ukuran_test, stratify=y, random_state=random_state,
        )
        pipa_eval = _bangun_pipeline(derajat_polinomial, hanya_interaksi)
        pipa_eval.fit(X_train, y_train)
        prob_train = pipa_eval.predict_proba(X_train)[:, 1]
        prob_test = pipa_eval.predict_proba(X_test)[:, 1]

        auc_train_split = roc_auc_score(y_train, prob_train)
        auc_holdout = roc_auc_score(y_test, prob_test)
        m_test = _metrik_ambang(y_test, prob_test, 0.5)
        fpr, tpr, _ = roc_curve(y_test, prob_test)

        info.update({
            "n_latih_split": len(X_train), "n_uji_split": len(X_test),
            "n_positif_latih_split": int(y_train.sum()), "n_positif_uji_split": int(y_test.sum()),
            "auc_train_split": round(float(auc_train_split), 4),
            "auc_holdout": round(float(auc_holdout), 4),
            "pr_auc_holdout": round(float(average_precision_score(y_test, prob_test)), 4),
            "presisi_holdout": m_test["presisi"],
            "recall_holdout": m_test["recall"],
            "f1_holdout": m_test["f1"],
            "akurasi_holdout": m_test["akurasi"],
            "gap_auc_train_test": round(float(auc_train_split - auc_holdout), 4),
            "confusion_holdout": {
                "tn": m_test["tn"], "fp": m_test["fp"], "fn": m_test["fn"], "tp": m_test["tp"],
            },
            # Titik-titik kurva ROC (holdout/test) -- disimpan sebagai list
            # (bukan array numpy) supaya ringan & mudah diserialisasi kalau
            # info ini ikut disimpan. Dipakai simpan_plot_evaluasi() untuk
            # menggambar plot ROC curve tanpa mengulang train/test split.
            "roc_fpr": fpr.tolist(),
            "roc_tpr": tpr.tolist(),
            "tabel_perbandingan_skenario": _bandingkan_skenario_derajat(X_train, y_train, X_test, y_test),
        })

    # --- Refit di SELURUH data untuk deployment (model yang benar2 disimpan) ---
    pipa = _bangun_pipeline(derajat_polinomial, hanya_interaksi)
    pipa.fit(X, y)
    prob_latih = pipa.predict_proba(X)[:, 1]
    m_latih = _metrik_ambang(y, prob_latih, 0.5)

    koefisien = None
    if "poly" not in pipa.named_steps:
        # Koefisien mentah hanya bermakna 1-ke-1 kalau tidak ada ekspansi poly
        # (dengan poly, jumlah koefisien != jumlah fitur asli).
        logreg = pipa.named_steps["logreg"]
        koefisien = dict(zip(fitur_ada, np.round(logreg.coef_[0], 4)))

    info.update({
        "terlatih": True,
        "koefisien": koefisien,
        "intersep": round(float(pipa.named_steps["logreg"].intercept_[0]), 4),
        "akurasi_latih": m_latih["akurasi"],
        "presisi_latih": m_latih["presisi"],
        "recall_latih": m_latih["recall"],
        "f1_latih": m_latih["f1"],
        "auc_latih": round(float(roc_auc_score(y, prob_latih)), 4),
        "pr_auc_latih": round(float(average_precision_score(y, prob_latih)), 4),
    })

    _cetak_laporan_konsol(info)
    return pipa, info


def prediksi_periode(pipa, grid_periode: pd.DataFrame, fitur: list[str] | None = None):
    """Memprediksi probabilitas kebakaran untuk grid satu periode terpilih.

    pipa = model hasil latih_model_penuh(). grid_periode = keluaran
    dataset.ambil_periode() (satu baris per sel). Mengembalikan grid dengan
    kolom 'probabilitas' (dan 'jumlah_hotspot' untuk kompatibilitas peta).
    """
    fitur = fitur or cfg.FITUR
    grid = grid_periode.copy()

    # kolom jumlah_hotspot dipakai peta.py & app.py (kompatibilitas):
    if "hotspot_count" in grid.columns:
        grid["jumlah_hotspot"] = grid["hotspot_count"].fillna(0).astype(int)
    else:
        grid["jumlah_hotspot"] = 0

    if pipa is None:
        # model tak terlatih -> fallback: pakai rata-rata label kalau ada
        grid["probabilitas"] = float(grid[cfg.KOLOM_TARGET].mean()) if cfg.KOLOM_TARGET in grid.columns else 0.0
        return grid

    fitur_ada = [f for f in fitur if f in grid.columns]
    X = grid[fitur_ada].to_numpy(dtype=float)
    grid["probabilitas"] = pipa.predict_proba(X)[:, 1].round(4)
    return grid
