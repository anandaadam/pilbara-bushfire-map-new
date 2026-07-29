"""Forest fire risk mapping system for the Pilbara region (predictive model).

Run with:  streamlit run app.py

PREDICTIVE model: conditions from one 16-day composite period (NDVI +
climate + terrain) are used to predict fire in the next period. The app
always shows the LATEST available NDVI period (no period picker).

Architecture ("train once, predict via API"):
  - The model is trained EXACTLY ONCE, offline, from data/merged_final.csv
    by running `python latih_model_awal.py` (prints confusion matrix, ROC
    curve, and accuracy/precision/recall/F1/AUC to the console/terminal,
    then saves data/model_terlatih.joblib). merged_final.csv can then be
    DELETED from the deployed app -- it is never read while this app runs.
  - "Update map" button (this app, NO retrain — model is only loaded +
    used to predict):
      - Reads the last local dataset period, fetches the list of ALL NDVI
        periods from the MODIS API, then processes ALL newer periods in
        sequence (NDVI + ERA5 climate + FIRMS hotspots -> merge -> predict
        with the saved model -> save to data/dataset_tambahan_api.csv).
      - If there's no new period, shows a message that the dataset is
        already up to date and just refreshes the map from existing data.
"""

import pandas as pd
import streamlit as st

import config as cfg
from core.pipeline import jalankan_pipeline, periode_terakhir_dataset

st.set_page_config(
    page_title="Bush Fire Risk Map — Pilbara",
    page_icon="🔥",
    layout="wide",
)

st.title("Bush Fire Risk Map — Pilbara region")
st.caption(
    "Predictive model · logistic regression · static features (QGIS terrain) + "
    "dynamic features (NDVI, temperature, rainfall, wind) per 16-day composite period · "
    "NASA FIRMS fire labels (shifted 1 period) · natural breaks (Jenks) · "
    "Plotly choropleth map · always shows the latest NDVI period"
)

# ---------------------------- Sidebar ------------------------------------
# "Update map" is the very first, immediately-clickable control in the
# sidebar (its explanation lives in the `help=` tooltip instead of a
# paragraph above it, so nothing pushes the button down the page).
with st.sidebar:
    pakai_api = st.checkbox(
        "Fetch latest data from API when updating",
        value=True,
        help="When checked, 'Update map' reads the list of all NDVI periods "
        "and fetches online data for every period that's missing "
        "(needs internet + API key; ERA5 can be slow, especially with many "
        "missing periods). If unchecked, it just re-renders from the "
        "existing dataset.",
    )

    st.header("Cross-area pattern analysis")
    tandai_pola = st.checkbox(
        "Flag spatial patterns (priority areas)",
        value=True,
        help="Adjacent cells of the selected class(es) are automatically "
        "grouped into areas, given a buffer, a boundary line, and a flag "
        "(K1, K2, ...) in priority order.",
    )
    pilih_kelas = st.selectbox(
        "Class(es) to group",
        ["High", "High + Medium"],
        index=0,
        disabled=not tandai_pola,
    )
    kelas_pola = ("High",) if pilih_kelas == "High" else ("High", "Medium")
    min_sel_pola = st.slider(
        "Minimum cells per area",
        1, 15, cfg.MIN_SEL_KAWASAN,
        disabled=not tandai_pola,
    )
    buffer_km_pola = st.slider(
        "Area buffer distance (km)",
        0, 50, cfg.BUFFER_KAWASAN_KM, step=5,
        disabled=not tandai_pola,
    )

    st.header("Map display")
    tampil_nama = st.checkbox("Show place names", value=True)
    tampil_akomodasi = st.checkbox(
        "Show workforce accommodation",
        value=True,
        help="Markers for workforce camps and short-stay accommodation "
        "(hotels/motels/caravan parks) in the Pilbara region, from "
        "data/akomodasi_pekerja.csv.",
    )

    basemap_atas = st.checkbox("Basemap lines & labels above cells", value=True)
    opasitas = st.slider("Grid cell opacity", 0.2, 1.0, 0.55, step=0.05)

    st.header("Data update")
    tombol = st.button(
        "Update map",
        type="primary",
        use_container_width=True,
        help="Shows the prediction for the latest available NDVI period. "
        "Reads the last local dataset period, fetches the list of ALL NDVI "
        "periods from the API, then processes every missing period in "
        "sequence (however many there are). The model is NOT retrained "
        "here — load + predict only (see latih_model_awal.py for training).",
    )

# --------------------- Alur B: pembaruan via API -------------------------
# Dijalankan hanya kalau tombol Perbarui + centang API aktif. Memproses SEMUA
# periode NDVI yang lebih baru dari dataset lokal (berurutan), lalu menyiapkan
# baris periode terbaru (baris_prediksi_api) untuk dipakai pipeline.
# TIDAK ADA training model di alur ini -- retraining hanya lewat
# `latih_model_awal.py`, dijalankan manual & terpisah dari aplikasi ini.
baris_prediksi_api = None
if tombol and pakai_api:
    kotak_status = st.status("Checking for new NDVI periods from the API...", expanded=True)
    bar_update = kotak_status.progress(0.0)

    def _progres_update(pesan: str, frac: float | None = None) -> None:
        kotak_status.write(pesan)
        if frac is not None:
            bar_update.progress(min(max(float(frac), 0.0), 1.0))

    try:
        from core import live_update as lu

        ringkasan = lu.perbarui_via_api(
            periode_terakhir_dataset(), progress_cb=_progres_update
        )
        if ringkasan["hit_api"]:
            baris_prediksi_api = ringkasan["baris_prediksi"]
            kotak_status.update(label=ringkasan["pesan"], state="complete", expanded=False)
            st.success(ringkasan["pesan"])
        else:
            kotak_status.update(label=ringkasan["pesan"], state="complete", expanded=False)
            st.info(ringkasan["pesan"])
    except Exception as e:
        kotak_status.update(label="Failed to fetch data from the API.", state="error", expanded=False)
        st.warning(f"Failed to fetch data from the API: {e}. Showing existing dataset.")

# ---------------------------- Pipeline -----------------------------------
kunci_state = (
    f"{tandai_pola}|{pilih_kelas}|{min_sel_pola}|{buffer_km_pola}"
    f"|{tampil_nama}|{tampil_akomodasi}|{basemap_atas}|{opasitas}"
)
perlu_jalan = (
    tombol
    or baris_prediksi_api is not None
    or st.session_state.get("kunci") != kunci_state
    or "hasil" not in st.session_state
)

if perlu_jalan:
    with st.spinner("Loading saved model and predicting the latest period..."):
        try:
            st.session_state["hasil"] = jalankan_pipeline(
                periode_terpilih=None,  # selalu periode terakhir
                tandai_pola=tandai_pola,
                kelas_pola=kelas_pola,
                min_sel_pola=min_sel_pola,
                buffer_km_pola=buffer_km_pola,
                tampil_nama_wilayah=tampil_nama,
                tampil_akomodasi=tampil_akomodasi,
                opasitas_sel=opasitas,
                basemap_di_atas=basemap_atas,
                baris_prediksi_api=baris_prediksi_api,
            )
            st.session_state["kunci"] = kunci_state
            st.session_state["galat"] = None
            st.session_state["galat_tipe"] = None
        except FileNotFoundError as e:
            st.session_state["galat"] = str(e)
            st.session_state["galat_tipe"] = "tidak_ada_data"
        except Exception as e:
            st.session_state["galat"] = str(e)
            st.session_state["galat_tipe"] = "lain"

if st.session_state.get("galat"):
    if st.session_state.get("galat_tipe") == "tidak_ada_data":
        st.info(
            "No data available yet — this is expected on a fresh deploy "
            "(merged_final.csv is intentionally not shipped with the app). "
            "Click **Update map** in the sidebar to fetch the first period "
            "from the API."
        )
    else:
        st.error(f"Failed to update the map: {st.session_state['galat']}")
    st.stop()

hasil = st.session_state["hasil"]
grid = hasil["grid"]
info = hasil["info_model"]
breaks = hasil["breaks"]
kawasan = hasil.get("kawasan")

# ---------------------------- Ringkasan ----------------------------------
k3, k4 = st.columns(2)
k3.metric("High risk cells", int((grid["kelas_risiko"] == "High").sum()))
k4.metric("High risk areas", 0 if kawasan is None or kawasan.empty else len(kawasan))

if not info.get("terlatih", False):
    st.warning(info.get("pesan", "Model is not trained."))

bermasalah = info.get("fitur_bermasalah") or {}
if bermasalah:
    rincian = "\n".join(f"- `{k}`: {v}" for k, v in bermasalah.items())
    st.warning(
        "The following independent variables are practically uninformative, "
        f"so their coefficients can't be meaningfully interpreted:\n{rincian}\n\n"
        "Consider removing them from the `FITUR` list in `config.py`."
    )

# ---------------------------- Peta ---------------------------------------
st.plotly_chart(hasil["peta"], use_container_width=True)
st.caption(
    f"Prediction for period: {', '.join(hasil['periode_terpilih'])}. "
    f"Natural breaks thresholds (probability): Low {breaks[0]}–{breaks[1]} · "
    f"Medium {breaks[1]}–{breaks[2]} · High {breaks[2]}–{breaks[3]}. "
    "Purple hatching, lines, and flags (K1, K2, ...) = priority areas. "
    "Blue labels = towns/settlements, green labels = natural features, "
    "brown/teal markers = workforce accommodation (camps / short-stay)."
)

# ------------------- Daftar kawasan prioritas ----------------------------
if tandai_pola:
    st.subheader("High risk areas list")
    if kawasan is None or kawasan.empty:
        st.info(
            "No adjacent cell groups meet the minimum requirement. "
            "Try lowering 'Minimum cells per area' or including the Medium class."
        )
    else:
        st.dataframe(kawasan, use_container_width=True, hide_index=True)
        st.download_button(
            "Download High risk areas list (CSV)",
            data=kawasan.to_csv(index=False).encode("utf-8"),
            file_name="high_risk_areas.csv",
            mime="text/csv",
        )

# ---------------------------- Detail model -------------------------------
kol_kiri, kol_kanan = st.columns(2)

with kol_kiri:
    st.subheader("Logistic regression model (predictive)")
    if info.get("terlatih"):
        st.caption(
            "Model status: **loaded from saved file** "
            "(`data/model_terlatih.joblib`; the scaler is stored inside "
            "the same model pipeline). This app never trains — the model "
            "is trained exactly once, offline, via `latih_model_awal.py` "
            "(from `merged_final.csv`, which can then be removed from the "
            "deployed app). 'Update map' only loads that file and predicts."
        )
        if info.get("koefisien") is not None:
            df_koef = pd.DataFrame(
                {"Variable": list(info["koefisien"].keys()), "Coefficient": list(info["koefisien"].values())}
            ).sort_values("Coefficient", key=abs, ascending=False)
            st.dataframe(df_koef, use_container_width=True, hide_index=True)
        else:
            st.caption(
                f"Features expanded to {info.get('n_fitur_ekspansi', '—')} columns via "
                f"PolynomialFeatures (degree={info.get('derajat_polinomial')}, "
                f"interaction_only={info.get('hanya_interaksi')}) — a 1-to-1 coefficient "
                "table per original variable isn't shown since it's no longer a direct mapping."
            )
        metrik_teks = (
            f"Intercept: {info['intersep']} · Accuracy (training data, whole dataset): {info['akurasi_latih']}"
        )
        if info.get("presisi_latih") is not None:
            metrik_teks += (
                f" · Precision: {info['presisi_latih']} · Recall: {info['recall_latih']}"
                f" · F1: {info['f1_latih']}"
            )
        metrik_teks += (
            f" · ROC-AUC (training data): {info['auc_latih']} · trained from "
            f"{info['n_contoh_latih']} examples."
        )
        st.caption(metrik_teks)
        st.caption(
            "⚠️ The metrics above are computed on the SAME data used for training (optimistic). "
            "For an honest performance claim (holdout/test metrics, confusion matrix, ROC "
            "curve), see the console output and `training_report/` images produced the last "
            "time `latih_model_awal.py` was run."
        )
        st.caption(
            "Note: `hotspot_count` and `max_frp` are deliberately NOT used as "
            "features (to prevent data leakage — both are derived from the same "
            "fire event as the target)."
        )

with kol_kanan:
    st.subheader("Risk class distribution")
    distribusi = grid["kelas_risiko"].value_counts().reindex(cfg.KELAS).fillna(0).astype(int)
    st.bar_chart(distribusi, color="#c62828")

with st.expander("Per-cell results table"):
    kol_tampil = ["cell_id", "lon_c", "lat_c", "probabilitas", "kelas_risiko"]
    for f in cfg.FITUR_DINAMIS:
        if f in grid.columns:
            kol_tampil.append(f)
    if "kawasan" in grid.columns:
        kol_tampil.append("kawasan")
    st.dataframe(
        grid[[c for c in kol_tampil if c in grid.columns]],
        use_container_width=True,
        hide_index=True,
    )

st.download_button(
    "Download classification results (CSV)",
    data=grid.to_csv(index=False).encode("utf-8"),
    file_name="fire_risk_results.csv",
    mime="text/csv",
)
