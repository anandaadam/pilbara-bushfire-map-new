"""Pembuatan peta choropleth risiko kebakaran dengan Plotly.

Menggantikan langkah pembuatan peta di QGIS. Peta interaktif: bisa
zoom, hover untuk melihat probabilitas dan variabel tiap sel, serta
menampilkan titik hotspot NASA di atasnya.
"""

import math
from datetime import date

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

import config as cfg

_PUSAT = {"lat": (cfg.SOUTH + cfg.NORTH) / 2, "lon": (cfg.WEST + cfg.EAST) / 2}

# Zoom awal menyesuaikan lebar bbox supaya seluruh wilayah terlihat.
# Kalibrasi: bbox selebar 7.5 derajat ~ zoom 5.1 (nilai lama).
_ZOOM = round(math.log2(360.0 / max(cfg.EAST - cfg.WEST, 1e-6)) - 0.48, 2)


def _skala_batang(fig, panjang_km: float = 100.0):
    """Menambahkan skala batang dalam koordinat geografis (tetap akurat
    saat pengguna zoom, karena panjangnya terikat ke jarak di permukaan)."""
    lat = cfg.SOUTH - 0.45
    lon0 = cfg.WEST + 0.4
    dlon = panjang_km / (111.32 * math.cos(math.radians(abs(lat))))
    tinggi = 0.08  # tinggi kait ujung, dalam derajat lintang
    lon_mid = lon0 + dlon / 2
    # garis utama berbentuk kurung [___|___] : kait kiri, batang, kait kanan,
    # lalu kait tengah (dipisah None agar tidak tersambung)
    fig.add_trace(
        go.Scattermapbox(
            lon=[lon0, lon0, lon0 + dlon, lon0 + dlon, None, lon_mid, lon_mid],
            lat=[lat + tinggi, lat, lat, lat +
                 tinggi, None, lat, lat + tinggi],
            mode="lines",
            line=dict(color="#212121", width=2),
            hoverinfo="skip",
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scattermapbox(
            lon=[lon0, lon_mid, lon0 + dlon],
            lat=[lat + 0.22] * 3,
            mode="text",
            text=["0", f"{int(panjang_km / 2)}", f"{int(panjang_km)} km"],
            textfont=dict(size=11, color="#212121"),
            hoverinfo="skip",
            showlegend=False,
        )
    )


def buat_peta(
    grid_df: pd.DataFrame,
    geojson: dict,
    hotspot_df: pd.DataFrame | None = None,
    tanggal_pembaruan: str | None = None,
    pola: dict | None = None,
    tempat_df: pd.DataFrame | None = None,
    akomodasi_df: pd.DataFrame | None = None,
    opasitas_sel: float = 0.55,
    basemap_di_atas: bool = True,
):
    """pola (opsional): hasil core.pola.kelompokkan_kawasan berupa dict
    {"garis": [...cincin koordinat...], "flag": [...penanda kawasan...]}
    untuk menandai pola persebaran kawasan prioritas di atas peta.

    tempat_df (opsional): daftar nama wilayah (core.tempat.muat_tempat)
    yang digambar sebagai label di atas choropleth.

    akomodasi_df (opsional): daftar akomodasi pekerja (core.akomodasi.
    muat_akomodasi) digambar sebagai marker workforce camp / short stay.

    opasitas_sel: tingkat kepekatan warna sel (0.2 tembus pandang - 1 pekat).

    basemap_di_atas: kalau True dan basemap Carto dengan API key aktif,
    lapisan sel diselipkan DI BAWAH layer garis peta dasar Carto Positron
    (id layer "waterway" ke atas), sehingga sungai, batas wilayah, jalan,
    dan label basemap tetap terlihat di atas sel berwarna, tidak tertutup."""
    ada_kawasan = "kawasan" in grid_df.columns
    fig = px.choropleth_mapbox(
        grid_df,
        geojson=geojson,
        locations="cell_id",
        featureidkey="properties.cell_id",
        color="kelas_risiko",
        category_orders={"kelas_risiko": cfg.KELAS},
        color_discrete_map=cfg.WARNA_KELAS,
        # URL style Carto + API key (lihat MAP_STYLE di config.py).
        # Fallback "open-street-map" kalau key belum diisi.
        mapbox_style=cfg.MAP_STYLE,
        center=_PUSAT,
        zoom=_ZOOM,
        opacity=opasitas_sel,
        hover_name="cell_id",
        hover_data={
            "probabilitas": ":.3f",
            "lat_c": ":.5f",
            "lon_c": ":.5f",
            "jumlah_hotspot": True,
            "slope_mean": ":.2f",
            "aspect_mean": ":.0f",
            "road_distance": ":,.0f",
            "townsite_distance": ":,.0f",
            "cell_id": False,
            "kelas_risiko": True,
            **({"kawasan": True} if ada_kawasan else {}),
        },
        labels={
            "kelas_risiko": "Risk class",
            "probabilitas": "Probability",
            "lat_c": "Latitude",
            "lon_c": "Longitude",
            "jumlah_hotspot": "Hotspots",
            "kawasan": "Priority area",
            "slope_mean": "Slope (°)",
            "aspect_mean": "Aspect (°)",
            "road_distance": "Distance to road (m)",
            "townsite_distance": "Distance to townsite (m)",
        },
    )

    # ---- Optimasi tampilan lapisan sel -----------------------------------
    # px membuat SATU trace per kelas risiko; sesuaikan ketiganya sekaligus.
    # 1) Garis tepi sel adaptif: pada grid halus (banyak sel), garis tepi
    #    dihilangkan supaya tidak membentuk jala gelap yang menutupi peta
    #    dasar; pada grid kasar, garis tipis dipertahankan.
    # 2) basemap_di_atas: sel diselipkan sebelum layer "waterway" milik
    #    Carto Positron, jadi semua garis (sungai, batas, jalan) dan label
    #    basemap dirender DI ATAS sel. Layer "waterway" hanya ada di style
    #    Carto, jadi hanya dipakai kalau API key tersedia.
    lebar_tepi = 0.5 if len(grid_df) <= 1200 else 0
    pakai_below = basemap_di_atas and bool(cfg.CARTO_API_KEY)
    for tr in fig.data:  # saat ini hanya berisi trace kelas risiko dari px
        tr.marker.line.width = lebar_tepi
        tr.marker.line.color = "rgba(69, 90, 100, 0.55)"
        if pakai_below:
            tr.below = "waterway"

    # ---- Penanda pola persebaran (kawasan prioritas) ---------------------
    # Buffer kawasan: arsiran area ungu transparan di sekeliling sel-sel
    # kawasan, digambar lebih dulu supaya berada DI BAWAH garis batas dan
    # flag. hoverinfo di-skip agar hover sel grid di bawahnya tetap jalan
    # dan hover detail kawasan tetap lewat flag (tidak berubah).
    if pola and pola.get("buffer"):
        buffers = pola["buffer"]
        fc = {
            "type": "FeatureCollection",
            "features": [
                {
                    "type": "Feature",
                    "properties": {"kode": b["kode"]},
                    "geometry": b["geometry"],
                }
                for b in buffers
            ],
        }
        fig.add_trace(
            go.Choroplethmapbox(
                geojson=fc,
                locations=[b["kode"] for b in buffers],
                featureidkey="properties.kode",
                z=[1] * len(buffers),
                zmin=0,
                zmax=1,
                colorscale=[[0, cfg.WARNA_KAWASAN], [1, cfg.WARNA_KAWASAN]],
                marker=dict(opacity=0.25, line=dict(
                    color=cfg.WARNA_KAWASAN, width=1)),
                showscale=False,
                showlegend=False,
                hoverinfo="skip",
                name="Priority area buffer",
            )
        )
        # Choroplethmapbox tidak tampil di legenda, jadi entri legendanya
        # dibuat lewat penanda kosong berwarna sama.
        fig.add_trace(
            go.Scattermapbox(
                lon=[None],
                lat=[None],
                mode="markers",
                marker=dict(size=12, color=cfg.WARNA_KAWASAN, opacity=0.35),
                name="Priority area buffer",
                hoverinfo="skip",
            )
        )

    if pola and pola.get("garis"):
        lon_garis, lat_garis = [], []
        for cincin in pola["garis"]:
            for lon, lat in cincin:
                lon_garis.append(lon)
                lat_garis.append(lat)
            lon_garis.append(None)
            lat_garis.append(None)
        fig.add_trace(
            go.Scattermapbox(
                lon=lon_garis,
                lat=lat_garis,
                mode="lines",
                line=dict(color=cfg.WARNA_KAWASAN, width=3),
                name="Priority area boundary",
                hoverinfo="skip",
            )
        )

    if pola and pola.get("flag"):
        flags = pola["flag"]
        fig.add_trace(
            go.Scattermapbox(
                lon=[f["lon"] for f in flags],
                lat=[f["lat"] for f in flags],
                mode="markers+text",
                marker=dict(size=26, color=cfg.WARNA_KAWASAN, opacity=0.95),
                text=[f["kode"] for f in flags],
                textfont=dict(size=12, color="#ffffff"),
                textposition="middle center",
                name="Area flags (priority order)",
                customdata=[
                    [f["jumlah_sel"], f["luas_km2"], f["rata_prob"],
                        f["hotspot"], f.get("wilayah", "-")]
                    for f in flags
                ],
                hovertemplate=(
                    "<b>Area %{text}</b><br>"
                    "Lat: %{lat:.5f} · Lon: %{lon:.5f}<br>"
                    "Location: %{customdata[4]}<br>"
                    "Cell count: %{customdata[0]}<br>"
                    "Area: %{customdata[1]:,.0f} km²<br>"
                    "Mean probability: %{customdata[2]:.3f}<br>"
                    "Total hotspots: %{customdata[3]}<extra></extra>"
                ),
            )
        )

    # ---- Label nama wilayah (kota & kenampakan alam) ---------------------
    # Digambar SETELAH choropleth supaya berada di atas sel berwarna.
    if tempat_df is not None and not tempat_df.empty:
        kota = tempat_df[tempat_df["jenis"] == "kota"]
        alam = tempat_df[tempat_df["jenis"] != "kota"]
        if not kota.empty:
            fig.add_trace(
                go.Scattermapbox(
                    lon=kota["lon"],
                    lat=kota["lat"],
                    mode="markers+text",
                    marker=dict(size=7, color="#0d47a1", opacity=0.95),
                    text=kota["nama"],
                    textposition="top center",
                    textfont=dict(size=11, color="#0d47a1"),
                    name="Towns / settlements",
                    hovertemplate="<b>%{text}</b><br>lat: %{lat:.3f} · lon: %{lon:.3f}<extra></extra>",
                )
            )
        if not alam.empty:
            fig.add_trace(
                go.Scattermapbox(
                    lon=alam["lon"],
                    lat=alam["lat"],
                    mode="text",
                    text=alam["nama"],
                    textposition="middle center",
                    textfont=dict(size=11, color="#33691e"),
                    name="Natural features",
                    hovertemplate="<b>%{text}</b><extra></extra>",
                )
            )

    # ---- Marker akomodasi pekerja (workforce accommodation) -- fitur baru --
    # Digambar per 'type' (Workers Camp / Short Stay) supaya tiap kategori
    # dapat warna & entri legenda sendiri. Hover-only (tanpa label teks
    # permanen) karena titiknya bisa ratusan -- teks permanen akan
    # membanjiri peta.
    if akomodasi_df is not None and not akomodasi_df.empty:
        for tipe, warna in cfg.WARNA_AKOMODASI.items():
            sub = akomodasi_df[akomodasi_df["type"] == tipe]
            if sub.empty:
                continue
            beds = sub["beds_2025"].fillna(sub["beds_2011"])
            fig.add_trace(
                go.Scattermapbox(
                    lon=sub["longitude"],
                    lat=sub["latitude"],
                    mode="markers",
                    marker=dict(size=8, color=warna, opacity=0.85),
                    name=f"Accommodation: {tipe}",
                    text=sub["facility"],
                    customdata=[
                        [
                            "-" if pd.isna(r.lga) else r.lga,
                            "-" if pd.isna(r.operator) else r.operator,
                            "-" if pd.isna(b) else f"{b:,.0f}",
                        ]
                        for r, b in zip(sub.itertuples(), beds)
                    ],
                    hovertemplate=(
                        "<b>%{text}</b><br>"
                        f"Type: {tipe}<br>"
                        "LGA: %{customdata[0]}<br>"
                        "Operator: %{customdata[1]}<br>"
                        "Beds (2025): %{customdata[2]}<extra></extra>"
                    ),
                )
            )

    if hotspot_df is not None and not hotspot_df.empty:
        fig.add_trace(
            go.Scattermapbox(
                lat=hotspot_df["latitude"],
                lon=hotspot_df["longitude"],
                mode="markers",
                marker=dict(size=5, color="#212121", opacity=0.75),
                name="NASA hotspot",
                hovertemplate=(
                    "Hotspot<br>lat: %{lat:.3f}<br>lon: %{lon:.3f}<extra></extra>"
                ),
            )
        )

    _skala_batang(fig, panjang_km=100)

    tanggal = tanggal_pembaruan or str(date.today())
    fig.update_layout(
        margin=dict(l=0, r=0, t=0, b=0),
        legend=dict(
            title="Fire risk class",
            orientation="h",
            yanchor="bottom",
            y=0.01,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        height=620,
        annotations=[
            # arah utara
            dict(
                x=0.985, y=0.97, xref="paper", yref="paper",
                text="▲<br><b>N</b>", showarrow=False, align="center",
                font=dict(size=16, color="#212121"),
                bgcolor="rgba(255,255,255,0.85)", borderpad=6,
                bordercolor="#9e9e9e", borderwidth=1,
            ),
            # judul peta
            dict(
                x=0.5, y=0.985, xref="paper", yref="paper",
                text="<b>Bush fire risk map — Pilbara region, Western Australia</b>",
                showarrow=False, font=dict(size=14, color="#212121"),
                bgcolor="rgba(255,255,255,0.85)", borderpad=5,
            ),
            # sumber data dan tanggal
            dict(
                x=0.985, y=0.01, xref="paper", yref="paper",
                xanchor="right", yanchor="bottom", align="right",
                text=(
                    f"Updated: {tanggal} · Hotspots: NASA FIRMS (VIIRS)<br>"
                    "Classification: logistic regression + natural breaks · "
                    "Basemap: © Carto, OpenStreetMap"
                ),
                showarrow=False, font=dict(size=10, color="#424242"),
                bgcolor="rgba(255,255,255,0.85)", borderpad=4,
            ),
        ],
    )
    return fig
