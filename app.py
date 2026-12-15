"""Streamlit Web Application: Adult Census Income (EDA -> Metrics -> Live Deployment)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_categorical_vs_income,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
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
    load_or_train_bundle,
    train_and_evaluate_all,
)

st.set_page_config(
    page_title="Adult Census Income | ML App",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
.hero-box {
    padding: 1.4rem 1.6rem;
    border-radius: 14px;
    border: 1px solid rgba(37, 99, 235, 0.25);
    background: linear-gradient(135deg, rgba(37, 99, 235, 0.10), rgba(16, 185, 129, 0.08));
    margin-bottom: 1.2rem;
}
.hero-title {
    font-size: 1.75rem;
    font-weight: 700;
    margin-bottom: 0.35rem;
}
.hero-subtitle {
    font-size: 0.98rem;
    opacity: 0.88;
    margin: 0;
}
.kpi-card {
    padding: 1rem 1.1rem;
    border-radius: 12px;
    border: 1px solid rgba(148, 163, 184, 0.28);
    background: rgba(148, 163, 184, 0.07);
}
.kpi-label {
    font-size: 0.82rem;
    opacity: 0.78;
    margin-bottom: 0.25rem;
}
.kpi-value {
    font-size: 1.55rem;
    font-weight: 700;
    margin: 0;
}
.kpi-delta {
    font-size: 0.78rem;
    opacity: 0.75;
    margin-top: 0.2rem;
}
.pred-banner-high {
    padding: 1.15rem 1.3rem;
    border-radius: 12px;
    border: 1px solid rgba(16, 185, 129, 0.45);
    background: rgba(16, 185, 129, 0.14);
}
.pred-banner-low {
    padding: 1.15rem 1.3rem;
    border-radius: 12px;
    border: 1px solid rgba(100, 116, 139, 0.45);
    background: rgba(100, 116, 139, 0.12);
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
    "Senior Tech / Manager": {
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


@st.cache_resource(show_spinner="Memuat model Machine Learning...")
def get_default_bundle() -> tuple[dict, str]:
    """Load pre-trained bundle or retrain once if sklearn version differs."""
    return load_or_train_bundle()


def render_kpi_card(label: str, value: str, delta: str = "") -> None:
    """Render a clean styled KPI card."""
    delta_html = f'<div class="kpi-delta">{delta}</div>' if delta else ""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            {delta_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_overview_page(raw_df: pd.DataFrame, quality: dict, bundle: dict) -> None:
    """Render Project Overview, KPIs, Interactive Data Explorer, and Data Dictionary."""
    st.markdown(
        """
        <div class="hero-box">
            <div class="hero-title">💼 Adult Census Income Prediction</div>
            <p class="hero-subtitle">
                Aplikasi Web Machine Learning End-to-End: mulai dari <b>Exploratory Data Analysis (EDA)</b>,
                <b>Preprocessing</b>, <b>Evaluasi & Perbandingan Metrik Model</b>, hingga <b>Live Prediction & Deployment</b>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    pos_count = int((raw_df["income"] == ">50K").sum())
    pos_pct = pos_count / len(raw_df) * 100
    best_name = bundle["best_model_name"]
    best_auc = bundle["evaluations"][best_name]["roc_auc"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Total Data Sensus", f"{quality['rows']:,}", f"{quality['duplicates']} baris duplikat mentah")
    with c2:
        render_kpi_card("Jumlah Kolom", f"{quality['cols']}", "14 fitur + 1 target (income)")
    with c3:
        render_kpi_card("Proporsi >50K", f"{pos_pct:.1f}%", f"{pos_count:,} individu berpendapatan >50K")
    with c4:
        render_kpi_card("Model Terbaik", best_name, f"ROC-AUC: {best_auc:.4f}")

    st.markdown("### 🎯 Tujuan Proyek & Alur Machine Learning")
    st.info(
        "**Problem Statement:** Memprediksi apakah pendapatan tahunan seorang individu melampaui **$50,000 USD/tahun (`>50K`)** "
        "atau tidak (`<=50K`) berdasarkan data demografi dan pekerjaan dari UCI Adult Census Income Dataset."
    )

    flow_cols = st.columns(5)
    steps = [
        ("1. Data & EDA", "Memahami distribusi, missing `'?'`, & pola demografi."),
        ("2. Preprocessing", "Imputasi, hapus duplikat, scaling & One-Hot Encoding."),
        ("3. Multi-Model", "Melatih 4 algoritma klasifikasi secara terstandarisasi."),
        ("4. Evaluasi Metrik", "Accuracy, Precision, Recall, F1, ROC-AUC & Confusion Matrix."),
        ("5. Deployment", "Prediksi interaktif individu & batch CSV siap pakai."),
    ]
    for col, (title, desc) in zip(flow_cols, steps):
        with col:
            render_kpi_card(title, "✓", desc)

    st.markdown("### 🔎 Eksplorasi Dataset Interaktif")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        income_filter = st.multiselect("Filter Income", ["<=50K", ">50K"], default=["<=50K", ">50K"])
    with f2:
        sex_filter = st.multiselect("Filter Gender", sorted(raw_df["sex"].unique()), default=sorted(raw_df["sex"].unique()))
    with f3:
        edu_options = ["Semua"] + EDUCATION_ORDER
        edu_filter = st.selectbox("Filter Pendidikan", edu_options, index=0)
    with f4:
        max_rows = st.slider("Jumlah Baris Ditampilkan", min_value=10, max_value=500, value=50, step=10)

    filtered = raw_df[raw_df["income"].isin(income_filter) & raw_df["sex"].isin(sex_filter)]
    if edu_filter != "Semua":
        filtered = filtered[filtered["education"] == edu_filter]

    st.caption(f"Menampilkan **{min(max_rows, len(filtered)):,}** dari **{len(filtered):,}** baris yang cocok.")
    st.dataframe(filtered.head(max_rows), width="stretch", hide_index=True)

    csv_bytes = filtered.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Unduh Subset Dataset (CSV)",
        data=csv_bytes,
        file_name="adult_census_filtered.csv",
        mime="text/csv",
    )

    with st.expander("📖 Kamus Data (Data Dictionary)", expanded=False):
        st.dataframe(pd.DataFrame(FEATURE_DESCRIPTIONS), width="stretch", hide_index=True)


def render_eda_page(raw_df: pd.DataFrame, quality: dict) -> None:
    """Render Standard & In-Depth Exploratory Data Analysis."""
    st.title("📊 Exploratory Data Analysis (EDA)")
    st.caption("Analisis kualitas data, distribusi univariat, hubungan bivariat terhadap pendapatan, dan korelasi.")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Kualitas Data & Target", "Analisis Fitur Numerik", "Analisis Fitur Kategorikal", "Korelasi & Insight"]
    )

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.altair_chart(plot_target_distribution(raw_df), width="stretch")
        with col_b:
            st.altair_chart(plot_missing_values(quality["missing_table"]), width="stretch")

        st.markdown("#### Ringkasan Kualitas Data Mentah")
        m1, m2, m3 = st.columns(3)
        with m1:
            render_kpi_card("Total Baris Mentah", f"{quality['rows']:,}")
        with m2:
            render_kpi_card("Sel Missing ('?')", f"{quality['total_missing_cells']:,}", "Tersebar di workclass, occupation, native_country")
        with m3:
            render_kpi_card("Baris Duplikat Persis", f"{quality['duplicates']:,}", "Akan dibersihkan saat preprocessing")

        st.dataframe(quality["missing_table"], width="stretch", hide_index=True)

    with tab2:
        num_cols = ["age", "education_num", "hours_per_week", "capital_gain", "capital_loss", "fnlwgt"]
        selected_num = st.selectbox("Pilih Fitur Numerik", num_cols, index=0)
        bins = st.slider("Jumlah Bins Histogram", min_value=10, max_value=50, value=25)

        c1, c2 = st.columns(2)
        with c1:
            st.altair_chart(plot_numeric_histogram(raw_df, selected_num, bins=bins), width="stretch")
        with c2:
            st.altair_chart(plot_numeric_boxplot(raw_df, selected_num), width="stretch")

        st.markdown(f"#### Statistik Deskriptif `{selected_num}` berdasarkan Kelas Income")
        stats_df = (
            raw_df.groupby("income")[selected_num]
            .agg(["count", "mean", "median", "std", "min", "max"])
            .round(2)
            .reset_index()
        )
        st.dataframe(stats_df, width="stretch", hide_index=True)

    with tab3:
        cat_cols = ["education", "marital_status", "occupation", "workclass", "relationship", "sex", "race", "native_country"]
        c1, c2 = st.columns([2, 1])
        with c1:
            selected_cat = st.selectbox("Pilih Fitur Kategorikal", cat_cols, index=0)
        with c2:
            top_n = st.slider("Top-N Kategori", min_value=2, max_value=20, value=12)

        count_chart, rate_chart = plot_categorical_vs_income(raw_df, selected_cat, top_n=top_n)
        left, right = st.columns(2)
        with left:
            st.altair_chart(count_chart, width="stretch")
        with right:
            st.altair_chart(rate_chart, width="stretch")

        ctab = pd.crosstab(
            raw_df[selected_cat].replace("?", "Unknown / ?"),
            raw_df["income"],
            margins=True,
            margins_name="Total",
        ).reset_index()
        st.dataframe(ctab, width="stretch", hide_index=True)

    with tab4:
        st.altair_chart(plot_correlation_heatmap(raw_df), width="stretch")
        st.markdown("#### 💡 Ringkasan Temuan Utama (Key Insights)")
        st.success(
            """
            1. **Ketidakseimbangan Kelas (Class Imbalance):** Sekitar **75.9%** individu berpendapatan `<=50K` dan **24.1%** berpendapatan `>50K`. Oleh karena itu, evaluasi tidak cukup hanya memakai *Accuracy*, tetapi juga wajib memantau **Precision, Recall, F1-Score, dan ROC-AUC**.
            2. **Pendidikan & Jam Kerja Berpengaruh Kuat:** Semakin tinggi `education_num` (terutama *Bachelors, Masters, Prof-school, Doctorate*) dan semakin panjang `hours_per_week`, peluang mencapai `>50K` meningkat signifikan.
            3. **Status Pernikahan & Jabatan:** Kategori `Married-civ-spouse` serta jabatan `Exec-managerial` dan `Prof-specialty` memiliki rasio pendapatan `>50K` tertinggi.
            4. **Capital Gain Sangat Informatif:** Individu dengan `capital_gain > 0` memiliki proporsi pendapatan `>50K` yang jauh lebih tinggi dibanding rata-rata populasi.
            5. **Bobot Sensus (`fnlwgt`):** Korelasinya terhadap `income` nyaris nol (`~ -0.01`), sehingga layak di-drop saat pemodelan prediksi individu.
            """
        )


def render_preprocessing_page(raw_df: pd.DataFrame, bundle: dict) -> None:
    """Render Preprocessing & Feature Engineering pipeline walkthrough."""
    st.title("⚙️ Preprocessing & Feature Engineering")
    st.caption("Transformasi data mentah menjadi matriks fitur siap latih menggunakan scikit-learn Pipeline.")

    split = bundle["split_info"]
    cfg = bundle["config"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Data Bersih", f"{split['total_cleaned_rows']:,}", "Setelah hapus duplikat")
    with c2:
        render_kpi_card("Data Latih (Train)", f"{split['train_rows']:,}", f"Proporsi >50K: {split['train_positive_rate']*100:.2f}%")
    with c3:
        render_kpi_card("Data Uji (Test)", f"{split['test_rows']:,}", f"Proporsi >50K: {split['test_positive_rate']*100:.2f}%")
    with c4:
        render_kpi_card("Fitur Ter-encode", f"{split['encoded_feature_count']}", "Hasil ColumnTransformer")

    st.markdown("### 🔄 Tahapan Pipeline Terstandarisasi")
    steps_data = [
        {
            "Tahap": "1. Pembersihan Teks & Duplikat",
            "Detail": "Menghapus spasi berlebih pada string serta menghapus 24 baris duplikat persis agar tidak terjadi data leakage.",
        },
        {
            "Tahap": "2. Penanganan Missing Values ('?')",
            "Detail": f"Mengonversi simbol `'?'` menjadi `NaN`, lalu menangani missing dengan strategi `{cfg['missing_strategy']}` (median untuk numerik, modus/kategori untuk kategorikal).",
        },
        {
            "Tahap": "3. Seleksi & Rekayasa Fitur",
            "Detail": "Menghapus `fnlwgt` (bobot survei) dan `education` teks (karena duplikat 1-to-1 dengan `education_num`), serta menambahkan `net_capital = capital_gain - capital_loss`.",
        },
        {
            "Tahap": "4. Scaling & One-Hot Encoding",
            "Detail": "Numerik distandarisasi dengan `StandardScaler`; kategorikal diubah menjadi vektor biner menggunakan `OneHotEncoder(handle_unknown='ignore')`.",
        },
        {
            "Tahap": "5. Stratified Train-Test Split",
            "Detail": f"Membagi data menjadi {(1-cfg['test_size'])*100:.0f}% Train dan {cfg['test_size']*100:.0f}% Test secara stratified agar proporsi kelas `>50K` tetap konsisten.",
        },
    ]
    st.dataframe(pd.DataFrame(steps_data), width="stretch", hide_index=True)

    st.markdown("### 🔍 Perbandingan Data Sebelum & Sesudah Pembersihan")
    cleaned_preview = prepare_features_df(raw_df, missing_strategy=cfg["missing_strategy"])
    col_before, col_after = st.columns(2)
    with col_before:
        st.markdown("**Data Mentah (Raw)**")
        st.dataframe(raw_df.head(8), width="stretch", hide_index=True)
    with col_after:
        st.markdown("**Fitur Siap Model (`FEATURE_COLUMNS`)**")
        st.dataframe(cleaned_preview[FEATURE_COLUMNS + ["income"]].head(8), width="stretch", hide_index=True)


def render_modeling_page(raw_df: pd.DataFrame) -> None:
    """Render Model Leaderboard, Detailed Metrics, Curves, and Interactive Experiment Lab."""
    st.title("🤖 Model Training & Evaluation Metrics")
    st.caption("Perbandingan performa 4 algoritma Machine Learning serta inspeksi metrik evaluasi lengkap.")

    if "active_bundle" not in st.session_state:
        default_bundle, source = get_default_bundle()
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = source

    bundle = st.session_state["active_bundle"]

    with st.expander("🧪 Lab Eksperimen: Latih Ulang Model dengan Parameter Kustom", expanded=False):
        e1, e2, e3 = st.columns(3)
        with e1:
            test_size = st.slider("Rasio Data Uji (test_size)", 0.15, 0.35, float(bundle["config"]["test_size"]), 0.05)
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
                help="Membantu meningkatkan Recall kelas minoritas (>50K) dengan mengorbankan sedikit Precision.",
            )

        b1, b2 = st.columns([1, 1])
        with b1:
            if st.button("🚀 Jalankan Eksperimen Ulang", type="primary", width="stretch"):
                with st.spinner("Melatih 4 model dan menghitung metrik evaluasi..."):
                    st.session_state["active_bundle"] = train_and_evaluate_all(
                        raw_df=raw_df,
                        test_size=test_size,
                        missing_strategy=missing_strategy,
                        use_balanced_weights=balanced,
                    )
                    st.session_state["bundle_source"] = "custom_experiment"
                    st.rerun()
        with b2:
            if st.button("↺ Reset ke Model Default", width="stretch"):
                default_bundle, source = get_default_bundle()
                st.session_state["active_bundle"] = default_bundle
                st.session_state["bundle_source"] = source
                st.rerun()

    bundle = st.session_state["active_bundle"]
    leaderboard_df = bundle["leaderboard"].copy()
    best_name = bundle["best_model_name"]

    st.success(f"🏆 **Model Terbaik (berdasarkan ROC-AUC & F1-Score):** `{best_name}` (ROC-AUC = **{bundle['evaluations'][best_name]['roc_auc']:.4f}**, Accuracy = **{bundle['evaluations'][best_name]['accuracy']:.4f}**)")

    fmt_lb = leaderboard_df.copy()
    for col in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]:
        fmt_lb[col] = fmt_lb[col].map(lambda v: f"{v:.4f}")
    fmt_lb["Train Time (s)"] = fmt_lb["Train Time (s)"].map(lambda v: f"{v:.2f}s")

    st.markdown("### 📋 Leaderboard Perbandingan Model")
    st.dataframe(fmt_lb, width="stretch", hide_index=True)
    st.altair_chart(plot_model_comparison(leaderboard_df), width="stretch")

    st.markdown("### 🔬 Inspeksi Detail per Model")
    model_names = leaderboard_df["Model"].tolist()
    selected_model = st.selectbox("Pilih Model untuk Inspeksi Mendalam", model_names, index=0)
    ev = bundle["evaluations"][selected_model]

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Accuracy", f"{ev['accuracy']*100:.2f}%")
    with k2:
        render_kpi_card("Precision (>50K)", f"{ev['precision']*100:.2f}%")
    with k3:
        render_kpi_card("Recall (>50K)", f"{ev['recall']*100:.2f}%")
    with k4:
        render_kpi_card("F1-Score", f"{ev['f1_score']*100:.2f}%")
    with k5:
        render_kpi_card("ROC-AUC", f"{ev['roc_auc']:.4f}")

    c_left, c_right = st.columns(2)
    with c_left:
        st.altair_chart(plot_confusion_matrix(ev["confusion_matrix"]), width="stretch")
    with c_right:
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
        st.altair_chart(plot_roc_curves(bundle["evaluations"]), width="stretch")
    with r2:
        st.altair_chart(plot_pr_curves(bundle["evaluations"]), width="stretch")

    st.altair_chart(plot_feature_importance(ev["feature_importance"], selected_model), width="stretch")


def render_prediction_page(raw_df: pd.DataFrame) -> None:
    """Render Live Individual Prediction, Batch CSV Prediction, and Deployment Readiness."""
    st.title("🔮 Live Prediction & Deployment")
    st.caption("Uji model secara langsung untuk memprediksi pendapatan individu maupun batch file CSV.")

    if "active_bundle" not in st.session_state:
        default_bundle, source = get_default_bundle()
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = source

    bundle = st.session_state["active_bundle"]
    cat_opts = bundle["category_options"]
    model_names = bundle["leaderboard"]["Model"].tolist()

    tab_single, tab_batch, tab_deploy = st.tabs(
        ["Prediksi Individu (Live)", "Prediksi Batch (Upload CSV)", "Info Deployment Cloud"]
    )

    with tab_single:
        p1, p2 = st.columns([2, 1])
        with p1:
            preset_choice = st.radio(
                "Preset Cepat (Opsional untuk Pengujian)",
                list(PRESETS.keys()),
                horizontal=True,
                index=0,
            )
        with p2:
            chosen_model = st.selectbox("Model Prediksi", model_names, index=0)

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
                    "Jabatan / Pekerjaan (occupation)",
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
                    "Jam Kerja / Minggu (hours_per_week)",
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
                "Decision Threshold Probabilitas >50K",
                min_value=0.10,
                max_value=0.90,
                value=0.50,
                step=0.05,
                help="Threshold lebih rendah meningkatkan Recall; lebih tinggi meningkatkan Precision.",
            )
            submitted = st.form_submit_button("🔍 Prediksi Pendapatan", type="primary", width="stretch")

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

            st.markdown("### 🎯 Hasil Prediksi")
            if pred_label == ">50K":
                st.markdown(
                    f"""
                    <div class="pred-banner-high">
                        <h3 style="margin:0;">✅ Prediksi Pendapatan: &gt;$50,000 / tahun (&gt;50K)</h3>
                        <p style="margin:0.4rem 0 0 0;">
                            Model <b>{chosen_model}</b> memperkirakan probabilitas pendapatan <b>&gt;50K</b> sebesar
                            <b>{prob_high*100:.2f}%</b> (melebihi threshold {threshold*100:.0f}%).
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="pred-banner-low">
                        <h3 style="margin:0;">📊 Prediksi Pendapatan: &le;$50,000 / tahun (&lt;=50K)</h3>
                        <p style="margin:0.4rem 0 0 0;">
                            Model <b>{chosen_model}</b> memperkirakan probabilitas pendapatan <b>&gt;50K</b> sebesar
                            <b>{prob_high*100:.2f}%</b> (di bawah threshold {threshold*100:.0f}%).
                        </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            m1, m2, m3 = st.columns(3)
            with m1:
                render_kpi_card("Probabilitas >50K", f"{prob_high*100:.2f}%")
            with m2:
                render_kpi_card("Probabilitas <=50K", f"{prob_low*100:.2f}%")
            with m3:
                render_kpi_card("Education Num", f"{int(input_df['education_num'].iloc[0])} / 16", education)

            st.progress(min(max(prob_high, 0.0), 1.0), text=f"Skor Probabilitas >50K: {prob_high*100:.1f}%")
            st.altair_chart(
                plot_profile_benchmark(input_df.iloc[0], bundle["profile_benchmarks"]),
                width="stretch",
            )

    with tab_batch:
        st.markdown("Unggah file CSV berisi data individu untuk diprediksi secara massal.")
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
            "⬇️ Unduh Contoh Template CSV (10 Baris)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="adult_batch_template.csv",
            mime="text/csv",
        )

        batch_model = st.selectbox("Model untuk Batch Prediction", model_names, index=0, key="batch_model")
        uploaded = st.file_uploader("Upload file CSV", type=["csv"])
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
                    st.error(f"Kolom berikut tidak ditemukan di CSV Anda: {', '.join(missing_req)}")
                else:
                    pipe = bundle["pipelines"][batch_model]
                    probs = pipe.predict_proba(batch_prepared[FEATURE_COLUMNS])[:, 1]
                    preds = np.where(probs >= 0.5, ">50K", "<=50K")

                    result_df = batch_raw.copy()
                    result_df["predicted_income"] = preds
                    result_df["prob_over_50k"] = np.round(probs, 4)

                    b1, b2, b3 = st.columns(3)
                    with b1:
                        render_kpi_card("Total Baris Diprediksi", f"{len(result_df):,}")
                    with b2:
                        render_kpi_card("Prediksi >50K", f"{int((preds == '>50K').sum()):,}")
                    with b3:
                        render_kpi_card("Prediksi <=50K", f"{int((preds == '<=50K').sum()):,}")

                    st.dataframe(result_df.head(50), width="stretch", hide_index=True)
                    st.download_button(
                        "⬇️ Unduh Hasil Prediksi (CSV)",
                        data=result_df.to_csv(index=False).encode("utf-8"),
                        file_name="adult_batch_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )
            except Exception as exc:
                st.error(f"Gagal memproses CSV: {exc}")

    with tab_deploy:
        st.markdown("### 🚀 Status & Panduan Deployment Streamlit Community Cloud")
        d1, d2 = st.columns(2)
        with d1:
            render_kpi_card("Sumber Model Aktif", st.session_state.get("bundle_source", "pretrained"))
        with d2:
            render_kpi_card("Versi scikit-learn", bundle["sklearn_version"], "Otomatis fallback retrain jika versi cloud berbeda")

        st.markdown(
            """
            **Langkah Hosting Gratis ke Streamlit Community Cloud:**
            1. Push seluruh kode proyek (`app.py`, `src/`, `data/adult.csv`, `models/`, `requirements.txt`, `.streamlit/config.toml`) ke repositori **GitHub**.
            2. Buka [share.streamlit.io](https://share.streamlit.io/) dan login menggunakan akun **GitHub**.
            3. Klik **New app**, pilih repositori Anda, branch `main`, dan main file path `app.py`.
            4. Klik **Deploy!** — aplikasi akan live online secara gratis dan siap diakses via URL publik.
            """
        )


def main() -> None:
    """Application entrypoint and sidebar navigation."""
    raw_df = get_raw_dataset()
    quality = get_data_quality_summary(raw_df)
    default_bundle, default_source = get_default_bundle()

    if "active_bundle" not in st.session_state:
        st.session_state["active_bundle"] = default_bundle
        st.session_state["bundle_source"] = default_source

    active_bundle = st.session_state["active_bundle"]

    with st.sidebar:
        st.markdown("## 💼 Census Income ML")
        st.caption("UAS Machine Learning • Streamlit Web App")
        page = st.radio(
            "Navigasi Halaman",
            [
                "🏠 Overview & Dataset",
                "📊 Exploratory Data Analysis",
                "⚙️ Preprocessing & Features",
                "🤖 Model & Evaluation Metrics",
                "🔮 Live Prediction & Deploy",
            ],
            index=0,
        )
        st.divider()
        best_m = active_bundle["best_model_name"]
        best_auc = active_bundle["evaluations"][best_m]["roc_auc"]
        st.markdown("**Status Sistem**")
        st.write(f"- Dataset: `{len(raw_df):,}` baris")
        st.write(f"- Best Model: `{best_m}`")
        st.write(f"- Best ROC-AUC: `{best_auc:.4f}`")
        st.write(f"- Mode Bundle: `{st.session_state.get('bundle_source', 'pretrained')}`")
        st.divider()
        st.caption("Dataset: UCI Adult Census Income (1994 US Census)")

    if page == "🏠 Overview & Dataset":
        render_overview_page(raw_df, quality, active_bundle)
    elif page == "📊 Exploratory Data Analysis":
        render_eda_page(raw_df, quality)
    elif page == "⚙️ Preprocessing & Features":
        render_preprocessing_page(raw_df, active_bundle)
    elif page == "🤖 Model & Evaluation Metrics":
        render_modeling_page(raw_df)
    elif page == "🔮 Live Prediction & Deploy":
        render_prediction_page(raw_df)


if __name__ == "__main__":
    main()
