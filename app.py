"""Streamlit Web Application: Adult Census Income (EDA -> Metrics -> Live Deployment)."""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_categorical_vs_income,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_home_education_rate,
    plot_home_model_ranking,
    plot_kmeans_boxplot,
    plot_kmeans_scatter,
    plot_kmeans_silhouette,
    plot_missing_values,
    plot_model_comparison,
    plot_numeric_boxplot,
    plot_numeric_histogram,
    plot_pr_curves,
    plot_profile_benchmark,
    plot_roc_curves,
    plot_target_distribution,
)
from src.data_loader import (
    EDUCATION_ORDER,
    FEATURE_DESCRIPTIONS,
    build_single_input_df,
    get_data_quality_summary,
    load_raw_data,
    prepare_features_df,
)
from src.modeling import (
    FEATURE_COLUMNS,
    KMEANS_FEATURES,
    load_or_train_bundle,
    predict_kmeans_cluster,
    train_and_evaluate_all,
)

st.set_page_config(
    page_title="Adult Census Income | Machine Learning",
    page_icon=":material/analytics:",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 3.25rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Native sidebar polish */
[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #E2E8F0;
}

[data-testid="stSidebarNavLink"][aria-current="page"] {
    background-color: #DBEAFE;
    color: #0F172A;
    font-weight: 600;
    border-radius: 8px;
}

[data-testid="stSidebarNavLink"] {
    border-radius: 8px;
    margin: 1px 0;
}

/* Page header */
.page-eyebrow {
    display: inline-block;
    font-size: 0.72rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #2563EB;
    background-color: #EFF6FF;
    border: 1px solid #DBEAFE;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-bottom: 0.45rem;
}
.page-title {
    font-size: 1.85rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.025em;
    line-height: 1.2;
    margin: 0 0 0.3rem 0;
}
.page-desc {
    font-size: 0.94rem;
    color: #475569;
    margin: 0 0 1.25rem 0;
}

/* KPI Metric Card */
.metric-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 3px solid #2563EB;
    border-radius: 12px;
    padding: 0.95rem 1.1rem;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.metric-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
}
.metric-card.emerald {
    border-top-color: #059669;
}
.metric-card.slate {
    border-top-color: #475569;
}

/* Hero Banner on Beranda */
.hero-banner {
    background: linear-gradient(120deg, #FFFFFF 0%, #EFF6FF 65%, #ECFDF5 100%);
    border: 1px solid #DBEAFE;
    border-radius: 16px;
    padding: 1.5rem 1.75rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 2px 10px rgba(37, 99, 235, 0.05);
}
.hero-title {
    font-size: 1.95rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.025em;
    margin: 0.25rem 0 0.45rem 0;
}
.hero-sub {
    font-size: 0.96rem;
    color: #475569;
    max-width: 780px;
    margin: 0 0 0.9rem 0;
    line-height: 1.5;
}
.pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.pill-tag {
    font-size: 0.76rem;
    font-weight: 600;
    color: #1E40AF;
    background-color: #DBEAFE;
    padding: 0.25rem 0.65rem;
    border-radius: 999px;
}
.pill-tag.green {
    color: #065F46;
    background-color: #D1FAE5;
}
.step-card {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.95rem 1rem;
    min-height: 138px;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.team-card {
    display: flex;
    align-items: center;
    gap: 0.85rem;
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 12px;
    padding: 0.85rem 1rem;
    box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
}
.team-avatar {
    width: 40px;
    height: 40px;
    border-radius: 10px;
    background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
    color: #FFFFFF;
    font-weight: 700;
    font-size: 0.88rem;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}
.team-name {
    font-size: 0.93rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.25;
}
.team-nim {
    font-size: 0.8rem;
    color: #64748B;
    font-variant-numeric: tabular-nums;
    margin-top: 0.15rem;
}
.section-heading {
    font-size: 1.05rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0.35rem 0 0.65rem 0;
}
.step-num {
    font-size: 0.7rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #2563EB;
    margin-bottom: 0.25rem;
}
.step-title {
    font-size: 0.92rem;
    font-weight: 700;
    color: #0F172A;
    margin-bottom: 0.25rem;
}
.step-desc {
    font-size: 0.8rem;
    color: #64748B;
    line-height: 1.4;
}
.metric-label {
    font-size: 0.76rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.04em;
    color: #64748B;
    margin-bottom: 0.35rem;
}
.metric-value {
    font-size: 1.55rem;
    font-weight: 700;
    color: #0F172A;
    line-height: 1.15;
    font-variant-numeric: tabular-nums;
}
.metric-sub {
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 0.3rem;
}

/* White card containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0 !important;
    border-radius: 12px !important;
    box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
}

/* Tabs polish */
.stTabs [data-baseweb="tab-list"] {
    gap: 0.4rem;
    border-bottom: 1px solid #E2E8F0;
}
.stTabs [data-baseweb="tab"] {
    padding: 0.55rem 1rem;
    font-weight: 500;
    color: #64748B;
}
.stTabs [aria-selected="true"] {
    color: #2563EB !important;
    font-weight: 600;
}

/* Result highlight */
.result-card-high {
    background: linear-gradient(135deg, #ECFDF5 0%, #FFFFFF 100%);
    border: 1px solid #A7F3D0;
    border-left: 4px solid #059669;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
}
.result-card-low {
    background: linear-gradient(135deg, #F8FAFC 0%, #FFFFFF 100%);
    border: 1px solid #CBD5E1;
    border-left: 4px solid #475569;
    border-radius: 12px;
    padding: 1.1rem 1.25rem;
    margin-bottom: 1rem;
}
.result-title {
    font-size: 1.12rem;
    font-weight: 700;
    color: #0F172A;
    margin: 0 0 0.25rem 0;
}
.result-desc {
    font-size: 0.9rem;
    color: #475569;
    margin: 0;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PRESETS = {
    "Custom": {
        "age": 35,
        "education": "Bachelors",
        "workclass": "Private",
        "occupation": "Exec-managerial",
        "marital_status": "Married-civ-spouse",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "hours_per_week": 45,
        "capital_gain": 0,
        "capital_loss": 0,
        "native_country": "United-States",
    },
    "Senior Manager / Tech": {
        "age": 42,
        "education": "Masters",
        "workclass": "Private",
        "occupation": "Exec-managerial",
        "marital_status": "Married-civ-spouse",
        "relationship": "Husband",
        "race": "Asian-Pac-Islander",
        "sex": "Male",
        "hours_per_week": 50,
        "capital_gain": 15024,
        "capital_loss": 0,
        "native_country": "United-States",
    },
    "Fresh Graduate": {
        "age": 23,
        "education": "Bachelors",
        "workclass": "Private",
        "occupation": "Adm-clerical",
        "marital_status": "Never-married",
        "relationship": "Not-in-family",
        "race": "White",
        "sex": "Female",
        "hours_per_week": 40,
        "capital_gain": 0,
        "capital_loss": 0,
        "native_country": "United-States",
    },
    "Pekerja Paruh Waktu": {
        "age": 20,
        "education": "HS-grad",
        "workclass": "Private",
        "occupation": "Other-service",
        "marital_status": "Never-married",
        "relationship": "Own-child",
        "race": "White",
        "sex": "Male",
        "hours_per_week": 20,
        "capital_gain": 0,
        "capital_loss": 0,
        "native_country": "United-States",
    },
}


@st.cache_data(show_spinner=False)
def get_raw_dataset() -> pd.DataFrame:
    """Cache raw dataset loading across reruns."""
    return load_raw_data()


@st.cache_resource(show_spinner="Memuat model...")
def get_default_bundle(cache_version: str = "v3_bab3_7") -> tuple[dict, str]:
    """Load pre-trained bundle or retrain once if sklearn version differs."""
    _ = cache_version
    return load_or_train_bundle()


def get_context() -> tuple[pd.DataFrame, dict, dict]:
    """Retrieve cached raw data, quality summary, and active model bundle."""
    raw_df = get_raw_dataset()
    quality = get_data_quality_summary(raw_df)
    active = st.session_state.get("active_bundle")
    if active is None or "kmeans" not in active:
        default_bundle, default_source = get_default_bundle()
        if "kmeans" not in default_bundle:
            get_default_bundle.clear()
            default_bundle = train_and_evaluate_all(raw_df=raw_df)
            default_source = "retrained"
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = default_source
    return raw_df, quality, st.session_state["active_bundle"]


def render_page_header(eyebrow: str, title: str, description: str) -> None:
    """Render a consistent editorial page header."""
    st.markdown(
        f"""
        <div>
            <span class="page-eyebrow">{eyebrow}</span>
            <h1 class="page-title">{title}</h1>
            <p class="page-desc">{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_metric_card(label: str, value: str, sub: str = "", tone: str = "") -> None:
    """Render a crisp KPI metric card with subtle top accent."""
    tone_cls = f" {tone}" if tone else ""
    sub_html = f'<div class="metric-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="metric-card{tone_cls}">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def page_beranda() -> None:
    """Beranda: ringkasan proyek, tim penyusun, KPI utama, snapshot visual, dan alur kerja."""
    raw_df, quality, bundle = get_context()

    pos_count = int((raw_df["income"] == ">50K").sum())
    pos_pct = pos_count / len(raw_df) * 100
    best_name = bundle["best_model_name"]
    best_ev = bundle["evaluations"][best_name]
    km = bundle["kmeans"]

    st.markdown(
        f"""
        <div class="hero-banner">
            <span class="page-eyebrow">UAS Machine Learning • Streamlit Web App</span>
            <h1 class="hero-title">Adult Census Income Prediction</h1>
            <p class="hero-sub">
                Aplikasi analitik dan klasifikasi pendapatan tahunan individu (<b>&gt;50K</b> vs <b>&le;50K USD</b>)
                berdasarkan data sensus penduduk AS, mencakup tahapan EDA, Preprocessing, K-Means Clustering,
                komparasi model (Bab 3–7), hingga prediksi real-time.
            </p>
            <div class="pill-row">
                <span class="pill-tag">{quality['rows']:,} Data Sensus</span>
                <span class="pill-tag">5 Model Klasifikasi</span>
                <span class="pill-tag green">K-Means Optimal K={km['best_k']}</span>
                <span class="pill-tag green">Best ROC-AUC {best_ev['roc_auc']:.4f}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-heading">Tim Penyusun</div>', unsafe_allow_html=True)
    team_members = [
        ("KS", "Kelvin Setyawan", "241011401615"),
        ("PS", "Pikiran Sarumaha", "241011401739"),
        ("WD", "Wardino", "241011401722"),
    ]
    t_cols = st.columns(3)
    for col, (initials, name, nim) in zip(t_cols, team_members):
        with col:
            st.markdown(
                f"""
                <div class="team-card">
                    <div class="team-avatar">{initials}</div>
                    <div>
                        <div class="team-name">{name}</div>
                        <div class="team-nim">NIM: {nim}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.write("")
    st.markdown('<div class="section-heading">Ringkasan Performa & Dataset</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Total Data Sensus", f"{quality['rows']:,}", f"{quality['cols']} kolom fitur & target")
    with c2:
        render_metric_card("Proporsi >50K", f"{pos_pct:.1f}%", f"{pos_count:,} individu", tone="emerald")
    with c3:
        render_metric_card("Model Terbaik", best_name, f"Akurasi {best_ev['accuracy']*100:.2f}%")
    with c4:
        render_metric_card("Segmen K-Means", f"{km['best_k']} Klaster", f"Silhouette {km['best_silhouette']:.4f}", tone="slate")

    st.write("")
    ch_left, ch_right = st.columns(2)
    with ch_left:
        with st.container(border=True):
            st.altair_chart(plot_home_model_ranking(bundle["leaderboard"]), width="stretch")
    with ch_right:
        with st.container(border=True):
            st.altair_chart(plot_home_education_rate(raw_df), width="stretch")

    st.write("")
    st.markdown('<div class="section-heading">Alur Metodologi (Bab 3–7)</div>', unsafe_allow_html=True)
    steps = [
        ("Tahap 01", "Eksplorasi Data", "Audit missing values ('?'), distribusi fitur demografi, serta korelasi terhadap pendapatan."),
        ("Tahap 02", "Preprocessing", "Pembersihan 24 duplikat, imputasi nilai kosong, scaling numerik, dan One-Hot Encoding."),
        ("Tahap 03", "Segmentasi K-Means", "Normalisasi L2 dan evaluasi Silhouette (K=2..7) untuk memetakan klaster populasi."),
        ("Tahap 04", "Klasifikasi & Evaluasi", "Komparasi SVM, Decision Tree C4.5, Random Forest, Naive Bayes, dan HistGradientBoosting."),
        ("Tahap 05", "Prediksi & Deploy", "Simulasi prediksi individu real-time, batch CSV, dan ekspor model format pickle (.pkl)."),
    ]
    step_cols = st.columns(5)
    for col, (num, title, desc) in zip(step_cols, steps):
        with col:
            st.markdown(
                f"""
                <div class="step-card">
                    <div class="step-num">{num}</div>
                    <div class="step-title">{title}</div>
                    <div class="step-desc">{desc}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def page_tentang_dataset() -> None:
    """Tentang Dataset: eksplorasi data interaktif dan kamus fitur."""
    raw_df, quality, _ = get_context()
    render_page_header(
        "Pengantar",
        "Tentang Dataset",
        "Eksplorasi dataset UCI Adult Census Income (1994 US Census) beserta deskripsi lengkap setiap atribut.",
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Jumlah Baris", f"{quality['rows']:,}", "Rekaman sensus individu")
    with c2:
        render_metric_card("Jumlah Kolom", f"{quality['cols']}", "14 fitur input + 1 label target", tone="slate")
    with c3:
        render_metric_card("Missing Values ('?')", f"{quality['total_missing_cells']:,}", "workclass, occupation, native_country", tone="emerald")

    st.write("")
    with st.container(border=True):
        st.subheader("Filter & Pratinjau Dataset")
        f1, f2, f3, f4 = st.columns(4)
        with f1:
            income_filter = st.multiselect("Pendapatan", ["<=50K", ">50K"], default=["<=50K", ">50K"])
        with f2:
            sex_filter = st.multiselect("Jenis Kelamin", sorted(raw_df["sex"].unique()), default=sorted(raw_df["sex"].unique()))
        with f3:
            edu_options = ["Semua"] + EDUCATION_ORDER
            edu_filter = st.selectbox("Pendidikan", edu_options, index=0)
        with f4:
            max_rows = st.slider("Batas Baris", min_value=10, max_value=500, value=50, step=10)

        filtered = raw_df[raw_df["income"].isin(income_filter) & raw_df["sex"].isin(sex_filter)]
        if edu_filter != "Semua":
            filtered = filtered[filtered["education"] == edu_filter]

        st.caption(f"Menampilkan {min(max_rows, len(filtered)):,} dari {len(filtered):,} baris.")
        st.dataframe(
            filtered.head(max_rows),
            width="stretch",
            hide_index=True,
            column_config={
                "education_num": st.column_config.ProgressColumn("Edu Num", min_value=1, max_value=16, format="%d"),
                "hours_per_week": st.column_config.ProgressColumn("Jam/Minggu", min_value=1, max_value=99, format="%d jam"),
                "capital_gain": st.column_config.NumberColumn("Capital Gain", format="$%d"),
                "capital_loss": st.column_config.NumberColumn("Capital Loss", format="$%d"),
            },
        )

        col_dl, _ = st.columns([1, 3])
        with col_dl:
            st.download_button(
                "Unduh Data Terfilter (CSV)",
                data=filtered.to_csv(index=False).encode("utf-8"),
                file_name="adult_census_filtered.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )

    st.write("")
    with st.container(border=True):
        st.subheader("Kamus Data (Data Dictionary)")
        st.dataframe(pd.DataFrame(FEATURE_DESCRIPTIONS), width="stretch", hide_index=True)


def page_eda() -> None:
    """Eksplorasi Data (EDA): kualitas data, numerik, kategorikal, dan korelasi."""
    raw_df, quality, _ = get_context()
    render_page_header(
        "Pengantar",
        "Eksplorasi Data (EDA)",
        "Pemeriksaan kelengkapan data, distribusi fitur numerik & kategorikal, serta korelasi terhadap kelas pendapatan.",
    )

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Kualitas Data & Target", "Fitur Numerik", "Fitur Kategorikal", "Korelasi & Ringkasan"]
    )

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            with st.container(border=True):
                st.altair_chart(plot_target_distribution(raw_df), width="stretch")
        with col_b:
            with st.container(border=True):
                st.altair_chart(plot_missing_values(quality["missing_table"]), width="stretch")

        m1, m2, m3 = st.columns(3)
        with m1:
            render_metric_card("Total Baris Mentah", f"{quality['rows']:,}")
        with m2:
            render_metric_card("Missing Values ('?')", f"{quality['total_missing_cells']:,}", "Pada 3 kolom kategorikal", tone="slate")
        with m3:
            render_metric_card("Baris Duplikat", f"{quality['duplicates']:,}", "Dihapus saat preprocessing", tone="emerald")

        st.write("")
        with st.container(border=True):
            st.markdown("#### Ringkasan Kelengkapan Kolom")
            st.dataframe(quality["missing_table"], width="stretch", hide_index=True)

    with tab2:
        with st.container(border=True):
            num_cols = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss", "fnlwgt"]
            c_sel, c_bin = st.columns([2, 1])
            with c_sel:
                selected_num = st.selectbox("Pilih Fitur Numerik", num_cols, index=0)
            with c_bin:
                bins = st.slider("Jumlah Bins Histogram", min_value=10, max_value=50, value=25)

        c1, c2 = st.columns(2)
        with c1:
            with st.container(border=True):
                st.altair_chart(plot_numeric_histogram(raw_df, selected_num, bins=bins), width="stretch")
        with c2:
            with st.container(border=True):
                st.altair_chart(plot_numeric_boxplot(raw_df, selected_num), width="stretch")

        with st.container(border=True):
            st.markdown(f"#### Statistik Deskriptif: `{selected_num}`")
            stats_df = (
                raw_df.groupby("income")[selected_num]
                .agg(["count", "mean", "median", "std", "min", "max"])
                .round(2)
                .reset_index()
            )
            st.dataframe(stats_df, width="stretch", hide_index=True)

    with tab3:
        with st.container(border=True):
            cat_cols = ["education", "marital_status", "occupation", "workclass", "relationship", "sex", "race", "native_country"]
            c1, c2 = st.columns([2, 1])
            with c1:
                selected_cat = st.selectbox("Pilih Fitur Kategorikal", cat_cols, index=0)
            with c2:
                top_n = st.slider("Top Kategori", min_value=2, max_value=20, value=12)

        count_chart, rate_chart = plot_categorical_vs_income(raw_df, selected_cat, top_n=top_n)
        left, right = st.columns(2)
        with left:
            with st.container(border=True):
                st.altair_chart(count_chart, width="stretch")
        with right:
            with st.container(border=True):
                st.altair_chart(rate_chart, width="stretch")

        with st.container(border=True):
            st.markdown("#### Tabel Kontingensi (Crosstab)")
            ctab = pd.crosstab(
                raw_df[selected_cat].replace("?", "Unknown / ?"),
                raw_df["income"],
                margins=True,
                margins_name="Total",
            ).reset_index()
            st.dataframe(ctab, width="stretch", hide_index=True)

    with tab4:
        with st.container(border=True):
            st.altair_chart(plot_correlation_heatmap(raw_df), width="stretch")

        with st.container(border=True):
            st.markdown("#### Ringkasan Temuan Utama")
            st.markdown(
                """
                - **Ketidakseimbangan Kelas:** Sekitar 75.9% data berada pada kelas `<=50K` dan 24.1% pada kelas `>50K`, sehingga evaluasi perlu memantau Precision, Recall, F1-Score, dan ROC-AUC selain Accuracy.
                - **Pendidikan & Jam Kerja:** Tingkat pendidikan (`education_num`) dan jam kerja mingguan (`hours_per_week`) berkorelasi positif terhadap peluang pendapatan `>50K`.
                - **Status & Jabatan:** Individu dengan status `Married-civ-spouse` serta jabatan `Exec-managerial` dan `Prof-specialty` memiliki persentase `>50K` tertinggi.
                - **Capital Gain:** Nilai `capital_gain > 0` menjadi indikator kuat pendapatan tinggi.
                - **Bobot Sensus (`fnlwgt`):** Korelasinya terhadap target mendekati nol (`-0.01`), sehingga tidak digunakan dalam pemodelan prediksi individu.
                """
            )


def page_preprocessing() -> None:
    """Preprocessing: pembersihan data, seleksi fitur, dan transformasi."""
    raw_df, _, bundle = get_context()
    render_page_header(
        "Pengolahan & Model",
        "Preprocessing & Feature Engineering",
        "Tahapan pembersihan data sensus mentah, seleksi fitur, standarisasi, dan pembagian data latih/uji.",
    )

    split = bundle["split_info"]
    cfg = bundle["config"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Data Bersih", f"{split['total_cleaned_rows']:,}", "Setelah hapus duplikat")
    with c2:
        render_metric_card("Data Latih", f"{split['train_rows']:,}", f"Rasio >50K: {split['train_positive_rate']*100:.2f}%", tone="slate")
    with c3:
        render_metric_card("Data Uji", f"{split['test_rows']:,}", f"Rasio >50K: {split['test_positive_rate']*100:.2f}%", tone="emerald")
    with c4:
        render_metric_card("Fitur Encoded", f"{split['encoded_feature_count']}", "Hasil One-Hot Encoding")

    st.write("")
    st.subheader("Tahapan Pipeline")

    strategy_label = "modus kategori" if cfg["missing_strategy"] == "most_frequent" else "kategori 'Unknown'"
    step_col1, step_col2 = st.columns(2)
    with step_col1:
        with st.container(border=True):
            st.markdown("**1. Pembersihan Teks & Duplikat**")
            st.write("Menghapus spasi berlebih pada nilai teks dan membuang 24 baris duplikat persis untuk mencegah kebocoran data.")
        with st.container(border=True):
            st.markdown("**2. Penanganan Missing Values ('?')**")
            st.write(f"Nilai `'?'` dikonversi menjadi `NaN`, lalu diimputasi menggunakan median (numerik) dan {strategy_label} (kategorikal).")
        with st.container(border=True):
            st.markdown("**3. Seleksi & Rekayasa Fitur**")
            st.write("Menghapus `fnlwgt` dan `education` (duplikat 1-to-1 dengan `education_num`), serta menambahkan fitur `net_capital = capital_gain - capital_loss`.")

    with step_col2:
        with st.container(border=True):
            st.markdown("**4. Scaling & One-Hot Encoding**")
            st.write("Fitur numerik distandarisasi dengan `StandardScaler`, sedangkan fitur kategorikal di-encode menggunakan `OneHotEncoder`.")
        with st.container(border=True):
            st.markdown("**5. Stratified Train-Test Split**")
            st.write(
                f"Dataset dibagi menjadi {(1 - cfg['test_size']) * 100:.0f}% data latih dan {cfg['test_size'] * 100:.0f}% data uji "
                "dengan stratifikasi agar proporsi kelas tetap seimbang."
            )

    st.write("")
    with st.container(border=True):
        st.subheader("Pratinjau Data Sebelum & Sesudah Preprocessing")
        cleaned_preview = prepare_features_df(raw_df, missing_strategy=cfg["missing_strategy"])

        tab_before, tab_after = st.tabs(["Data Mentah (15 Kolom)", "Data Siap Model (14 Kolom)"])
        with tab_before:
            st.dataframe(raw_df.head(15), width="stretch", hide_index=True)
        with tab_after:
            st.dataframe(cleaned_preview[FEATURE_COLUMNS + ["income"]].head(15), width="stretch", hide_index=True)


def page_clustering() -> None:
    """Segmentasi K-Means: normalisasi, evaluasi Silhouette, profil & plot klaster."""
    _, _, bundle = get_context()
    render_page_header(
        "Pengolahan & Model",
        "Segmentasi K-Means Clustering",
        "Pengelompokan individu berdasarkan atribut demografi dan modal yang dinormalisasi serta evaluasi Silhouette Score (K = 2 sampai 7).",
    )

    km = bundle["kmeans"]
    profile_df = km["profile_df"].copy()

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Klaster Optimal (K)", f"{km['best_k']} Klaster", "Dipilih dari Silhouette tertinggi")
    with c2:
        render_metric_card("Silhouette Score", f"{km['best_silhouette']:.4f}", "Evaluasi rentang K = 2..7", tone="emerald")
    with c3:
        render_metric_card("Fitur Klastering", f"{len(KMEANS_FEATURES)} Fitur", "Normalisasi L2 (sklearn)", tone="slate")

    st.write("")
    col_sil, col_tbl = st.columns([1, 1.35])
    with col_sil:
        with st.container(border=True):
            st.altair_chart(plot_kmeans_silhouette(km["silhouette_df"]), width="stretch")
    with col_tbl:
        with st.container(border=True):
            st.subheader("Profil Rata-rata Tiap Klaster")
            disp = profile_df.copy().rename(
                columns={
                    "Jumlah": "Populasi",
                    "Rata_Usia": "Usia",
                    "Rata_Pendidikan": "Edu Num",
                    "Rata_Jam_Kerja": "Jam/Minggu",
                    "Rata_Capital_Gain": "Cap. Gain",
                    "Rata_Capital_Loss": "Cap. Loss",
                    "Proporsi_Over_50K": "Rasio >50K (%)",
                }
            )
            st.dataframe(
                disp.drop(columns=["cluster"]),
                width="stretch",
                hide_index=True,
                column_config={
                    "Populasi": st.column_config.NumberColumn("Populasi", format="%d"),
                    "Usia": st.column_config.NumberColumn("Usia", format="%.1f th"),
                    "Edu Num": st.column_config.NumberColumn("Edu Num", format="%.1f"),
                    "Jam/Minggu": st.column_config.NumberColumn("Jam/Minggu", format="%.1f"),
                    "Cap. Gain": st.column_config.NumberColumn("Cap. Gain", format="$%.0f"),
                    "Cap. Loss": st.column_config.NumberColumn("Cap. Loss", format="$%.0f"),
                    "Rasio >50K (%)": st.column_config.ProgressColumn("Rasio >50K", min_value=0, max_value=100, format="%.1f%%"),
                },
            )

    st.write("")
    with st.container(border=True):
        st.subheader("Visualisasi Sebaran & Distribusi Klaster")
        s1, s2 = st.columns(2)
        with s1:
            x_col = st.selectbox("Sumbu X (Scatterplot)", KMEANS_FEATURES, index=0)
        with s2:
            y_col = st.selectbox("Sumbu Y (Scatterplot & Boxplot)", KMEANS_FEATURES, index=2)

    ch1, ch2 = st.columns(2)
    with ch1:
        with st.container(border=True):
            st.altair_chart(plot_kmeans_scatter(km["scatter_sample"], x_col, y_col), width="stretch")
    with ch2:
        with st.container(border=True):
            st.altair_chart(plot_kmeans_boxplot(km["scatter_sample"], y_col), width="stretch")


def page_modeling() -> None:
    """Modelling & Evaluasi: leaderboard, metrik, kurva ROC/PR, dan ekspor .pkl."""
    raw_df, _, bundle = get_context()
    render_page_header(
        "Pengolahan & Model",
        "Modelling & Evaluasi",
        "Komparasi algoritma klasifikasi (SVM Linear, Decision Tree C4.5, Random Forest, Naive Bayes, dan HistGradientBoosting) beserta metrik evaluasi.",
    )

    with st.expander("Pengaturan Eksperimen (Latih Ulang Model)", expanded=False):
        e1, e2, e3 = st.columns(3)
        with e1:
            test_size = st.slider("Rasio Data Uji", 0.15, 0.35, float(bundle["config"]["test_size"]), 0.05)
        with e2:
            missing_strategy = st.selectbox(
                "Strategi Missing ('?')",
                ["most_frequent", "unknown"],
                index=0 if bundle["config"]["missing_strategy"] == "most_frequent" else 1,
            )
        with e3:
            balanced = st.checkbox(
                "Gunakan class_weight='balanced'",
                value=bool(bundle["config"]["use_balanced_weights"]),
                help="Meningkatkan sensitivitas (Recall) pada kelas minoritas >50K.",
            )

        b1, b2, _ = st.columns([1, 1, 2])
        with b1:
            if st.button("Latih Ulang Model", type="primary", icon=":material/play_arrow:", width="stretch"):
                with st.spinner("Melatih seluruh model..."):
                    st.session_state["active_bundle"] = train_and_evaluate_all(
                        raw_df=raw_df,
                        test_size=test_size,
                        missing_strategy=missing_strategy,
                        use_balanced_weights=balanced,
                    )
                    st.session_state["bundle_source"] = "custom"
                    st.rerun()
        with b2:
            if st.button("Reset Default", icon=":material/restart_alt:", width="stretch"):
                default_bundle, source = get_default_bundle()
                st.session_state["active_bundle"] = default_bundle
                st.session_state["bundle_source"] = source
                st.rerun()

    bundle = st.session_state["active_bundle"]
    leaderboard_df = bundle["leaderboard"].copy()
    best_name = bundle["best_model_name"]
    best_ev = bundle["evaluations"][best_name]

    st.markdown(
        f"""
        <div class="result-card-high">
            <div class="result-title">Model Terbaik: {best_name}</div>
            <p class="result-desc">
                Memperoleh skor tertinggi dengan <b>ROC-AUC {best_ev['roc_auc']:.4f}</b>,
                <b>Accuracy {best_ev['accuracy']*100:.2f}%</b>, dan <b>F1-Score {best_ev['f1_score']*100:.2f}%</b> pada data uji.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        st.subheader("Leaderboard Model")
        st.dataframe(
            leaderboard_df,
            width="stretch",
            hide_index=True,
            column_config={
                "Accuracy": st.column_config.ProgressColumn("Accuracy", min_value=0, max_value=1, format="%.4f"),
                "Precision": st.column_config.NumberColumn("Precision", format="%.4f"),
                "Recall": st.column_config.NumberColumn("Recall", format="%.4f"),
                "F1-Score": st.column_config.NumberColumn("F1-Score", format="%.4f"),
                "ROC-AUC": st.column_config.ProgressColumn("ROC-AUC", min_value=0, max_value=1, format="%.4f"),
                "PR-AUC": st.column_config.NumberColumn("PR-AUC", format="%.4f"),
                "Train Time (s)": st.column_config.NumberColumn("Waktu Latih", format="%.2f s"),
            },
        )

    with st.container(border=True):
        st.altair_chart(plot_model_comparison(leaderboard_df), width="stretch")

    st.write("")
    st.subheader("Inspeksi Detail Model")
    model_names = leaderboard_df["Model"].tolist()
    c_mod, c_pkl = st.columns([3, 1])
    with c_mod:
        selected_model = st.selectbox("Pilih Model untuk Dianalisis", model_names, index=0)
    with c_pkl:
        st.write("")
        pkl_bytes = pickle.dumps(bundle["pipelines"][selected_model])
        safe_slug = selected_model.lower().replace(" ", "_").replace("(", "").replace(")", "")
        st.download_button(
            "Unduh Model (.pkl)",
            data=pkl_bytes,
            file_name=f"{safe_slug}_model.pkl",
            mime="application/octet-stream",
            icon=":material/download:",
            width="stretch",
        )
    ev = bundle["evaluations"][selected_model]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_metric_card("Accuracy", f"{ev['accuracy']*100:.2f}%")
    with k2:
        render_metric_card("Precision", f"{ev['precision']*100:.2f}%", tone="slate")
    with k3:
        render_metric_card("Recall", f"{ev['recall']*100:.2f}%", tone="slate")
    with k4:
        render_metric_card("F1-Score", f"{ev['f1_score']*100:.2f}%", tone="emerald")
    with k5:
        render_metric_card("ROC-AUC", f"{ev['roc_auc']:.4f}", tone="emerald")

    st.write("")
    c_left, c_right = st.columns(2)
    with c_left:
        with st.container(border=True):
            st.altair_chart(plot_confusion_matrix(ev["confusion_matrix"]), width="stretch")
    with c_right:
        with st.container(border=True):
            st.markdown("#### Classification Report")
            rep_df = pd.DataFrame(ev["classification_report"]).T.reset_index().rename(columns={"index": "Kelas / Rata-rata"})
            for col in ["precision", "recall", "f1-score"]:
                if col in rep_df.columns:
                    rep_df[col] = rep_df[col].map(lambda v: f"{float(v):.4f}")
            if "support" in rep_df.columns:
                rep_df["support"] = rep_df["support"].map(lambda v: f"{int(round(float(v))):,}")
            st.dataframe(rep_df, width="stretch", hide_index=True)

    r1, r2 = st.columns(2)
    with r1:
        with st.container(border=True):
            st.altair_chart(plot_roc_curves(bundle["evaluations"]), width="stretch")
    with r2:
        with st.container(border=True):
            st.altair_chart(plot_pr_curves(bundle["evaluations"]), width="stretch")

    with st.container(border=True):
        st.altair_chart(plot_feature_importance(ev["feature_importance"], selected_model), width="stretch")


def page_prediksi_individu() -> None:
    """Prediksi Satu Individu: simulasi real-time dan profil segmen K-Means."""
    _, _, bundle = get_context()
    render_page_header(
        "Penerapan",
        "Prediksi Satu Individu",
        "Masukkan karakteristik demografi dan pekerjaan untuk memprediksi kelas pendapatan serta segmen K-Means.",
    )

    cat_opts = bundle["category_options"]
    model_names = bundle["leaderboard"]["Model"].tolist()

    with st.container(border=True):
        p1, p2 = st.columns(2)
        with p1:
            preset_choice = st.selectbox("Contoh Profil (Preset)", list(PRESETS.keys()), index=0)
        with p2:
            chosen_model = st.selectbox("Model yang Digunakan", model_names, index=0)

    preset = PRESETS[preset_choice]

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Usia (age)", min_value=17, max_value=90, value=int(preset["age"]))
            education = st.selectbox(
                "Pendidikan (education)",
                EDUCATION_ORDER,
                index=EDUCATION_ORDER.index(preset["education"]),
            )
            workclass = st.selectbox(
                "Sektor Kerja (workclass)",
                cat_opts["workclass"],
                index=cat_opts["workclass"].index(preset["workclass"])
                if preset["workclass"] in cat_opts["workclass"]
                else 0,
            )
            occupation = st.selectbox(
                "Jabatan (occupation)",
                cat_opts["occupation"],
                index=cat_opts["occupation"].index(preset["occupation"])
                if preset["occupation"] in cat_opts["occupation"]
                else 0,
            )
        with c2:
            marital_status = st.selectbox(
                "Status Pernikahan (marital_status)",
                cat_opts["marital_status"],
                index=cat_opts["marital_status"].index(preset["marital_status"])
                if preset["marital_status"] in cat_opts["marital_status"]
                else 0,
            )
            relationship = st.selectbox(
                "Peran Keluarga (relationship)",
                cat_opts["relationship"],
                index=cat_opts["relationship"].index(preset["relationship"])
                if preset["relationship"] in cat_opts["relationship"]
                else 0,
            )
            race = st.selectbox(
                "Kelompok Ras (race)",
                cat_opts["race"],
                index=cat_opts["race"].index(preset["race"]) if preset["race"] in cat_opts["race"] else 0,
            )
            sex = st.selectbox(
                "Jenis Kelamin (sex)",
                cat_opts["sex"],
                index=cat_opts["sex"].index(preset["sex"]) if preset["sex"] in cat_opts["sex"] else 0,
            )
        with c3:
            hours_per_week = st.slider(
                "Jam Kerja / Minggu",
                min_value=1,
                max_value=99,
                value=int(preset["hours_per_week"]),
            )
            capital_gain = st.number_input(
                "Capital Gain (USD)",
                min_value=0,
                max_value=100000,
                value=int(preset["capital_gain"]),
                step=500,
            )
            capital_loss = st.number_input(
                "Capital Loss (USD)",
                min_value=0,
                max_value=10000,
                value=int(preset["capital_loss"]),
                step=100,
            )
            native_country = st.selectbox(
                "Negara Asal (native_country)",
                cat_opts["native_country"],
                index=cat_opts["native_country"].index(preset["native_country"])
                if preset["native_country"] in cat_opts["native_country"]
                else 0,
            )

        threshold = st.slider(
            "Threshold Klasifikasi >50K",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )
        submitted = st.form_submit_button(
            "Jalankan Prediksi",
            type="primary",
            icon=":material/bolt:",
            width="stretch",
        )

    if submitted:
        input_df = build_single_input_df(
            age=age,
            workclass=workclass,
            education=education,
            marital_status=marital_status,
            occupation=occupation,
            relationship=relationship,
            race=race,
            sex=sex,
            capital_gain=capital_gain,
            capital_loss=capital_loss,
            hours_per_week=hours_per_week,
            native_country=native_country,
        )
        pipe = bundle["pipelines"][chosen_model]
        prob_high = float(pipe.predict_proba(input_df[FEATURE_COLUMNS])[0, 1])
        prob_low = 1.0 - prob_high
        pred_label = ">50K" if prob_high >= threshold else "<=50K"
        cluster_id, cluster_label = predict_kmeans_cluster(bundle["kmeans"], input_df)

        st.subheader("Hasil Prediksi")
        if pred_label == ">50K":
            st.markdown(
                f"""
                <div class="result-card-high">
                    <div class="result-title">Prediksi: Pendapatan &gt;$50,000 / tahun (&gt;50K)</div>
                    <p class="result-desc">
                        Model <b>{chosen_model}</b> memperkirakan probabilitas <b>&gt;50K</b> sebesar
                        <b>{prob_high*100:.2f}%</b> (melewati threshold {threshold*100:.0f}%).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="result-card-low">
                    <div class="result-title">Prediksi: Pendapatan &le;$50,000 / tahun (&lt;=50K)</div>
                    <p class="result-desc">
                        Model <b>{chosen_model}</b> memperkirakan probabilitas <b>&gt;50K</b> sebesar
                        <b>{prob_high*100:.2f}%</b> (di bawah threshold {threshold*100:.0f}%).
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            render_metric_card("Probabilitas >50K", f"{prob_high*100:.2f}%", tone="emerald")
        with m2:
            render_metric_card("Probabilitas <=50K", f"{prob_low*100:.2f}%", tone="slate")
        with m3:
            render_metric_card("Skor Pendidikan", f"{int(input_df['education_num'].iloc[0])} / 16", education)
        with m4:
            render_metric_card("Segmen K-Means", f"Klaster {cluster_id}", cluster_label)

        st.write("")
        with st.container(border=True):
            st.progress(min(max(prob_high, 0.0), 1.0), text=f"Keyakinan Kelas >50K: {prob_high*100:.1f}%")
            st.altair_chart(
                plot_profile_benchmark(input_df.iloc[0], bundle["profile_benchmarks"]),
                width="stretch",
            )


def page_prediksi_massal() -> None:
    """Prediksi Massal (CSV): unduh template, unggah data, dan unduh hasil."""
    raw_df, _, bundle = get_context()
    render_page_header(
        "Penerapan",
        "Prediksi Massal (CSV)",
        "Unggah file CSV berisi kumpulan data individu untuk melakukan prediksi pendapatan secara batch.",
    )

    model_names = bundle["leaderboard"]["Model"].tolist()

    with st.container(border=True):
        st.write("Unduh template CSV terlebih dahulu jika ingin melihat format kolom yang dibutuhkan.")
        template_cols = [
            "age",
            "workclass",
            "education",
            "education_num",
            "marital_status",
            "occupation",
            "relationship",
            "race",
            "sex",
            "capital_gain",
            "capital_loss",
            "hours_per_week",
            "native_country",
        ]
        sample_df = raw_df[template_cols].head(10).copy()
        st.download_button(
            "Unduh Template CSV (10 Baris)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="adult_batch_template.csv",
            mime="text/csv",
            icon=":material/download:",
        )

        batch_model = st.selectbox("Model Prediksi Batch", model_names, index=0, key="batch_model")
        uploaded = st.file_uploader("Pilih file CSV", type=["csv"])

    if uploaded is not None:
        try:
            batch_raw = pd.read_csv(uploaded)
            batch_prepared = prepare_features_df(
                batch_raw,
                missing_strategy=bundle["config"]["missing_strategy"],
                drop_duplicates=False,
            )
            missing_req = [c for c in FEATURE_COLUMNS if c not in batch_prepared.columns]
            if missing_req:
                st.error(f"Kolom wajib tidak ditemukan di CSV: {', '.join(missing_req)}")
            else:
                pipe = bundle["pipelines"][batch_model]
                probs = pipe.predict_proba(batch_prepared[FEATURE_COLUMNS])[:, 1]
                preds = np.where(probs >= 0.5, ">50K", "<=50K")

                result_df = batch_raw.copy()
                result_df["predicted_income"] = preds
                result_df["prob_over_50k"] = np.round(probs, 4)

                b1, b2, b3 = st.columns(3)
                with b1:
                    render_metric_card("Total Data", f"{len(result_df):,}")
                with b2:
                    render_metric_card("Prediksi >50K", f"{int((preds == '>50K').sum()):,}", tone="emerald")
                with b3:
                    render_metric_card("Prediksi <=50K", f"{int((preds == '<=50K').sum()):,}", tone="slate")

                st.write("")
                with st.container(border=True):
                    st.dataframe(result_df.head(50), width="stretch", hide_index=True)
                    st.download_button(
                        "Unduh Hasil Prediksi (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="adult_batch_predictions.csv",
                        mime="text/csv",
                        type="primary",
                        icon=":material/download:",
                    )
        except Exception as exc:
            st.error(f"Gagal memproses file CSV: {exc}")


def page_kesimpulan() -> None:
    """Kesimpulan & Saran: rangkuman hasil pemodelan dan arsitektur deployment."""
    _, _, bundle = get_context()
    render_page_header(
        "Penerapan",
        "Kesimpulan & Saran",
        "Rangkuman hasil evaluasi algoritma, temuan segmen K-Means, saran pengembangan, dan informasi deployment.",
    )

    best_name = bundle["best_model_name"]
    best_ev = bundle["evaluations"][best_name]
    km = bundle["kmeans"]

    c1, c2, c3 = st.columns(3)
    with c1:
        render_metric_card("Algoritma Terbaik", best_name, f"Accuracy {best_ev['accuracy']*100:.2f}%", tone="emerald")
    with c2:
        render_metric_card("ROC-AUC Tertinggi", f"{best_ev['roc_auc']:.4f}", f"F1-Score {best_ev['f1_score']*100:.2f}%")
    with c3:
        render_metric_card("Segmen K-Means", f"{km['best_k']} Klaster", f"Silhouette {km['best_silhouette']:.4f}", tone="slate")

    st.write("")
    col1, col2 = st.columns(2)
    with col1:
        with st.container(border=True):
            st.subheader("Kesimpulan Utama")
            st.markdown(
                f"""
                - **Performa Model:** Dari pengujian metode Bab 3–7 (*SVM Linear, Decision Tree C4.5, Random Forest, Gaussian Naïve Bayes*) serta *HistGradientBoosting*, **{best_name}** mencapai kinerja tertinggi dengan ROC-AUC **{best_ev['roc_auc']:.4f}** dan akurasi **{best_ev['accuracy']*100:.2f}%**.
                - **Fitur Paling Berpengaruh:** Status pernikahan (`marital_status`), keuntungan modal (`capital_gain`), usia (`age`), tingkat pendidikan (`education_num`), dan jabatan (`occupation`) merupakan penentu utama pendapatan `>50K`.
                - **Segmentasi K-Means:** Evaluasi Silhouette Score (`K=2..7`) menemukan **K=3** sebagai jumlah klaster optimal (**{km['best_silhouette']:.4f}**), memisahkan pekerja reguler, investor *capital gain*, dan pemilik aset *capital loss*.
                """
            )
    with col2:
        with st.container(border=True):
            st.subheader("Saran & Pengembangan")
            st.markdown(
                """
                - **Penanganan Ketidakseimbangan Kelas:** Gunakan opsi `class_weight='balanced'` atau atur *decision threshold* pada halaman prediksi apabila prioritas analisis adalah memaksimalkan Recall kelas `>50K`.
                - **Pembaruan Data Berkala:** Dataset sensus berasal dari sensus historis (1994), sehingga perlu pelatihan ulang jika diterapkan pada data ekonomi terkini.
                - **Arsitektur Deployment:** Kode dan artefak (`pickle` & `joblib`) di-hosting di GitHub (`setyawankelvin14/adult-census-income-streamlit`) dan di-deploy gratis melalui **Streamlit Community Cloud**.
                """
            )


def main() -> None:
    """Configure grouped native sidebar navigation and run active page."""
    # Ensure initial data and model bundle are cached cleanly once
    get_context()

    pages = {
        "Pengantar": [
            st.Page(page_beranda, title="Beranda", icon=":material/home:", default=True),
            st.Page(page_tentang_dataset, title="Tentang Dataset", icon=":material/database:"),
            st.Page(page_eda, title="Eksplorasi Data (EDA)", icon=":material/bar_chart:"),
        ],
        "Pengolahan & Model": [
            st.Page(page_preprocessing, title="Preprocessing", icon=":material/tune:"),
            st.Page(page_clustering, title="Segmentasi K-Means", icon=":material/bubble_chart:"),
            st.Page(page_modeling, title="Modelling & Evaluasi", icon=":material/analytics:"),
        ],
        "Penerapan": [
            st.Page(page_prediksi_individu, title="Prediksi Satu Individu", icon=":material/person_search:"),
            st.Page(page_prediksi_massal, title="Prediksi Massal (CSV)", icon=":material/upload_file:"),
            st.Page(page_kesimpulan, title="Kesimpulan & Saran", icon=":material/check_circle:"),
        ],
    }

    nav = st.navigation(pages, position="sidebar", expanded=True)

    with st.sidebar:
        st.divider()
        st.caption("UAS Machine Learning  \nAdult Census Income Classification")

    nav.run()


if __name__ == "__main__":
    main()
